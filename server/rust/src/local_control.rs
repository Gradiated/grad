//! A local command can stop only the server holding this data directory's
//! lock. Never signal a PID from disk: it may belong to another process now.
use rustix::fs::{flock, FlockOperation};
use serde_json::json;
use std::{env, fs, io, path::Path, time::Duration};
use tokio::{io::AsyncReadExt, net::UnixListener};

// A child forked on another thread can briefly hold a copy of this file
// description until exec. Release the lock when the server closes its socket,
// even if that copy is still open.
struct Owner(fs::File);

impl Drop for Owner {
    fn drop(&mut self) {
        let _ = flock(&self.0, FlockOperation::Unlock);
    }
}

pub struct Control {
    root: std::path::PathBuf,
    socket: UnixListener,
    _directory: tempfile::TempDir,
    _owner: Owner,
}

impl Control {
    pub fn start(root: &Path) -> io::Result<Self> {
        fs::create_dir_all(root)?;
        let owner = fs::File::create(root.join("server.lock"))?;
        flock(&owner, FlockOperation::NonBlockingLockExclusive)
            .map_err(|_| io::Error::other("Another Grad server owns this data directory"))?;
        let owner = Owner(owner);
        // Use a short path even when XDG_DATA_HOME exceeds UNIX_PATH_MAX.
        use std::os::unix::fs::PermissionsExt;
        let directory = tempfile::Builder::new()
            .prefix("grad-local-")
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir_in("/tmp")?;
        let path = directory.path().join("control.sock");
        let socket = UnixListener::bind(&path)?;
        let state = json!({
            "pid": std::process::id(),
            "port": env::var("PORT").ok().and_then(|s| s.parse::<u16>().ok()).unwrap_or(8787),
            "device": env::var("GRAD_TRAINER_DEVICE").unwrap_or_else(|_| "auto".into()),
            "socket": path,
            "guarded_stop":true,
        });
        let file = tempfile::NamedTempFile::new_in(root)?;
        serde_json::to_writer(&file, &state)?;
        file.persist(root.join("server.json"))?;
        Ok(Self {
            root: root.into(),
            socket,
            _directory: directory,
            _owner: owner,
        })
    }

    pub async fn shutdown(&self) {
        let request = async {
            loop {
                let Ok((mut peer, _)) = self.socket.accept().await else {
                    break;
                };
                let mut bytes = [0; 8];
                if matches!(
                    tokio::time::timeout(Duration::from_secs(1), peer.read_exact(&mut bytes)).await,
                    Ok(Ok(_))
                ) {
                    if &bytes == b"shutdown" {
                        break;
                    }
                    if &bytes == b"stopidle" && peer.writable().await.is_ok() {
                        // This future and the queue run in the same select. Once
                        // idle, do not yield to another claim before shutting down.
                        let reply = match grad_server::workspace::has_pending_training(&self.root) {
                            Ok(false) => 0,
                            Ok(true) => 1,
                            Err(_) => 2,
                        };
                        if matches!(peer.try_write(&[reply]), Ok(1)) && reply == 0 {
                            break;
                        }
                    }
                }
            }
        };
        tokio::select! {
            _ = super::shutdown() => {},
            _ = request => {},
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::{io::AsyncWriteExt, net::UnixStream};

    #[tokio::test]
    async fn only_the_owner_handles_shutdown() {
        let home = tempfile::tempdir().unwrap();
        let root = home.path().join("long data path ".repeat(9));
        let control = Control::start(&root).unwrap();
        assert!(Control::start(&root).is_err());
        let addr = control.socket.local_addr().unwrap();
        let socket = addr.as_pathname().unwrap();
        assert!(socket.as_os_str().len() < 104, "Darwin socket path limit");
        for msg in ["bad", "shutdown"] {
            UnixStream::connect(socket)
                .await
                .unwrap()
                .write_all(msg.as_bytes())
                .await
                .unwrap();
        }
        tokio::time::timeout(Duration::from_secs(2), control.shutdown())
            .await
            .unwrap();
        let inherited = control._owner.0.try_clone().unwrap();
        drop(control);
        assert!(!socket.exists());
        let next = Control::start(&root).unwrap();
        drop(inherited);
        assert!(Control::start(&root).is_err());
        drop(next);
    }
}
