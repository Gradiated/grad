//! A local Valkey with a private Unix socket and a persistent append-only log.
use std::{
    env,
    fs::{self, File},
    future::Future,
    os::unix::fs::{symlink, DirBuilderExt, PermissionsExt},
    path::{Path, PathBuf},
    time::Duration,
};

use grad_server::Config;
use rustix::fs::{flock, FlockOperation};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::UnixStream,
    process::{Child, Command},
    time::{sleep, timeout},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn executable() -> Result<PathBuf> {
    let path = if let Some(path) = env::var_os("GRAD_VALKEY_BIN") {
        PathBuf::from(path)
    } else {
        let bundled = env::current_exe()?.with_file_name("grad-valkey-server");
        if bundled.is_file() {
            return Ok(bundled);
        }
        env::split_paths(&env::var_os("PATH").unwrap_or_default())
            .map(|dir| dir.join("valkey-server"))
            .find(|bin| bin.is_file())
            .ok_or(
                "Install Grad with grad-valkey-server, set GRAD_VALKEY_BIN, or provide REDIS_URL",
            )?
    };
    Ok(path.canonicalize()?)
}

// The Grad process owns one lock. Valkey holds another on its otherwise unused
// stdin so an unclean Grad exit cannot lead to two writers on the same AOF.
// Only a new owner of the first lock may ask the old child to shut down.
async fn writer_lock(dir: &Path, socket: &Path) -> Result<File> {
    let lock = File::create(dir.join("writer.lock"))?;
    timeout(Duration::from_secs(10), async {
        loop {
            match flock(&lock, FlockOperation::NonBlockingLockExclusive) {
                Ok(()) => return Ok(lock),
                Err(rustix::io::Errno::WOULDBLOCK) => {
                    if let Ok(mut stream) = UnixStream::connect(socket).await {
                        let _ = stream.write_all(b"SHUTDOWN NOSAVE\r\n").await;
                    }
                    sleep(Duration::from_millis(100)).await;
                }
                Err(error) => return Err(error.into()),
            }
        }
    })
    .await
    .map_err(|_| "The previous local Valkey is still running")?
}

struct Local {
    child: Child,
    socket: PathBuf,
    _alias: tempfile::TempDir,
    _owner: File,
}

impl Local {
    async fn start(dir: &Path) -> Result<Self> {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)?;
        let metadata = dir.symlink_metadata()?;
        if !metadata.is_dir() || metadata.permissions().mode() & 0o077 != 0 {
            return Err("Valkey requires a private data directory (mode 0700)".into());
        }
        let owner = File::create(dir.join("owner.lock"))?;
        flock(&owner, FlockOperation::NonBlockingLockExclusive)
            .map_err(|_| "Another Grad process owns this local Valkey")?;

        // Unix socket paths have a short platform limit. Bind relative to the
        // data directory and give clients a short alias independent of $HOME.
        let alias = tempfile::Builder::new()
            .prefix("grad-vk-")
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir_in("/tmp")?;
        symlink(dir.canonicalize()?, alias.path().join("data"))?;
        let socket = alias.path().join("data/valkey.sock");
        let writer = writer_lock(dir, &socket).await?;
        let child = Command::new(executable()?)
            .env_clear()
            .current_dir(dir)
            .stdin(writer)
            .process_group(0)
            .kill_on_drop(true)
            .args([
                "--port",
                "0",
                "--unixsocket",
                "valkey.sock",
                "--unixsocketperm",
                "600",
            ])
            .args([
                "--save",
                "",
                "--appendonly",
                "yes",
                "--appendfsync",
                "everysec",
            ])
            .args(["--loglevel", "warning"])
            .spawn()?;
        let mut service = Self {
            child,
            socket,
            _alias: alias,
            _owner: owner,
        };
        timeout(Duration::from_secs(60), service.ready())
            .await
            .map_err(|_| "Local Valkey did not become ready")??;
        Ok(service)
    }

    async fn ready(&mut self) -> Result<()> {
        loop {
            if let Some(status) = self.child.try_wait()? {
                return Err(format!("Local Valkey failed to start ({status})").into());
            }
            if let Ok(mut stream) = UnixStream::connect(&self.socket).await {
                let mut reply = [0; 7];
                if stream.write_all(b"PING\r\n").await.is_ok()
                    && stream.read_exact(&mut reply).await.is_ok()
                    && &reply == b"+PONG\r\n"
                {
                    return Ok(());
                }
            }
            sleep(Duration::from_millis(50)).await;
        }
    }

    async fn stop(mut self) -> Result<()> {
        use rustix::process::{kill_process, Pid, Signal};

        if let Some(pid) = self.child.id().and_then(|id| Pid::from_raw(id as i32)) {
            let _ = kill_process(pid, Signal::TERM);
        }
        let status = timeout(Duration::from_secs(10), self.child.wait())
            .await
            .map_err(|_| "Local Valkey did not stop in time")??;
        if !status.success() {
            return Err(format!("Local Valkey stopped unexpectedly ({status})").into());
        }
        Ok(())
    }
}

pub async fn serve(
    mut config: Config,
    dir: &Path,
    shutdown: impl Future<Output = ()>,
) -> Result<()> {
    tokio::pin!(shutdown);
    let mut service = tokio::select! {
        _ = &mut shutdown => return Ok(()),
        service = Local::start(dir) => service?,
    };
    config.redis_url = Some(format!("redis+unix://{}", service.socket.display()));
    let mut exited = false;
    let stop = async {
        tokio::select! {
            _ = shutdown => (),
            _ = service.child.wait() => exited = true,
        }
    };
    let result = grad_server::serve(config, stop).await;
    // Keep streams available while the server drains its workers.
    service.stop().await?;
    result?;
    if exited {
        return Err("Local Valkey exited before Grad shut down".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::MetadataExt;

    async fn exchange(service: &Local, command: &[u8], reply: &[u8]) {
        let mut stream = UnixStream::connect(&service.socket).await.unwrap();
        stream.write_all(command).await.unwrap();
        let mut out = vec![0; reply.len()];
        stream.read_exact(&mut out).await.unwrap();
        assert_eq!(out, reply);
    }

    #[tokio::test]
    async fn refuses_to_change_an_unrelated_directory() {
        let root = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let alias = root.path().join("valkey");
        symlink(other.path(), &alias).unwrap();
        assert!(Local::start(&alias).await.is_err());
        assert_eq!(other.path().read_dir().unwrap().count(), 0);
    }

    #[tokio::test]
    async fn managed_valkey_is_exclusive_private_and_persistent() {
        if env::var_os("GRAD_VALKEY_BIN").is_none()
            && env::var("GRAD_TEST_MANAGED_VALKEY").as_deref() != Ok("1")
        {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("long data path #".repeat(10));
        let mut first = Local::start(&dir).await.unwrap();
        assert_eq!(
            first._alias.path().metadata().unwrap().mode() & 0o777,
            0o700
        );
        assert_eq!(dir.metadata().unwrap().mode() & 0o777, 0o700);
        assert_eq!(first.socket.metadata().unwrap().mode() & 0o777, 0o600);
        assert!(Local::start(&dir).await.is_err());
        exchange(
            &first,
            b"CONFIG GET port\r\n",
            b"*2\r\n$4\r\nport\r\n$1\r\n0\r\n",
        )
        .await;
        exchange(&first, b"SET keep value\r\n", b"+OK\r\n").await;
        // A killed parent releases its lock but the detached writer is still running.
        flock(&first._owner, FlockOperation::Unlock).unwrap();
        let recovered = Local::start(&dir).await.unwrap();
        let status = timeout(Duration::from_secs(2), first.child.wait())
            .await
            .unwrap()
            .unwrap();
        assert!(status.success());
        exchange(&recovered, b"GET keep\r\n", b"$5\r\nvalue\r\n").await;
        recovered.stop().await.unwrap();
        assert!(!dir.join("valkey.sock").exists());
        let next = Local::start(&dir).await.unwrap();
        exchange(&next, b"GET keep\r\n", b"$5\r\nvalue\r\n").await;
        next.stop().await.unwrap();
    }
}
