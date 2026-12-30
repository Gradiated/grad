//! An OS lock, held by grad-server for its entire lifetime, distinguishes a
//! live instance from stale metadata. Only a child we just spawned may be killed.
use super::*;
use serde::Deserialize;
use std::fs::{self, File, OpenOptions};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::Duration;
use tokio::time::{sleep, Instant};

#[derive(Deserialize)]
pub(crate) struct Server {
    pub pid: u32,
    pub port: u16,
    pub device: String,
    socket: PathBuf,
    #[serde(default)]
    guarded_stop: bool,
}

impl Server {
    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    async fn ready(&self) -> bool {
        let Ok(client) = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(2))
            .build()
        else {
            return false;
        };
        client
            .get(format!("{}/health/ready", self.url()))
            .send()
            .await
            .is_ok_and(|r| r.status().is_success())
    }

    #[cfg(unix)]
    async fn stop_if_idle(&self) -> CliResult {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        if !self.guarded_stop {
            return Err(CliError::usage("An older workspace cannot check active jobs. Finish training, then use grad ui --stop --force."));
        }
        let mut peer = tokio::net::UnixStream::connect(&self.socket).await?;
        peer.write_all(b"stopidle").await?;
        let reply = tokio::time::timeout(Duration::from_secs(8), peer.read_u8())
            .await
            .map_err(|_| CliError::general("local_shutdown", "The workspace did not respond."))??;
        match reply {
            0 => Ok(()),
            1 => Err(CliError::general("workspace_busy","Local training is running or queued. Check grad runs list and wait or cancel it first. To interrupt training and lose active progress, use grad ui --stop --force.")),
            _ => Err(CliError::general("local_shutdown","Could not check active training. Retry after checking grad runs list.")),
        }
    }

    #[cfg(unix)]
    fn shutdown(&self) -> CliResult {
        use std::{io::Write, os::unix::net::UnixStream};
        let mut connection = UnixStream::connect(&self.socket)?;
        connection.write_all(b"shutdown")?;
        Ok(())
    }

    #[cfg(not(unix))]
    fn shutdown(&self) -> CliResult {
        Err(CliError::usage(
            "Local process control requires Linux or macOS",
        ))
    }
}

pub(super) async fn command_lock() -> CliResult<File> {
    let dir = root()?;
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.recursive(true).create(&dir)?;
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("command.lock"))?;
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(std::fs::TryLockError::WouldBlock) if Instant::now() < deadline => {
                sleep(Duration::from_millis(30)).await
            }
            Err(e) => {
                return Err(CliError::general(
                    "workspace_locked",
                    format!("Cannot lock the workspace ({e})"),
                ))
            }
        }
    }
}

fn state(dir: &Path) -> CliResult<Server> {
    serde_json::from_slice(&fs::read(dir.join("server.json"))?)
        .map_err(|_| CliError::general("local_state", "Invalid local server metadata"))
}

pub(crate) fn running() -> CliResult<Option<Server>> {
    running_at(&root()?)
}

pub(super) fn running_at(dir: &Path) -> CliResult<Option<Server>> {
    #[cfg(unix)]
    {
        use rustix::fs::{flock, FlockOperation};
        let file = match File::open(dir.join("server.lock")) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        match flock(&file, FlockOperation::NonBlockingLockShared) {
            Ok(()) => (),
            Err(rustix::io::Errno::AGAIN) => return Ok(Some(state(dir)?)),
            Err(e) => return Err(std::io::Error::from(e).into()),
        }
    }
    Ok(None)
}

pub(super) async fn stop_at(dir: &Path, force: bool) -> CliResult {
    let Some(active) = running_at(dir)? else {
        return Ok(());
    };
    #[cfg(unix)]
    if force {
        active.shutdown()?;
    } else {
        active.stop_if_idle().await?;
    }
    #[cfg(not(unix))]
    active.shutdown()?;
    let deadline = Instant::now() + Duration::from_secs(60);
    while running_at(dir)?.is_some_and(|s| s.pid == active.pid) {
        if Instant::now() >= deadline {
            return Err(CliError::general(
                "local_shutdown",
                "The server is still shutting down. Check `grad doctor`.",
            ));
        }
        sleep(Duration::from_millis(100)).await;
    }
    Ok(())
}

// If startup fails or is interrupted, don't leave a background copy running.
// Child::kill is safe here because this is our own unreaped child.
struct Starting(Option<Child>);
impl Drop for Starting {
    fn drop(&mut self) {
        if let Some(child) = self.0.as_mut() {
            if let Ok(Some(active)) = running() {
                if active.pid == child.id() && active.shutdown().is_ok() {
                    return;
                }
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn log_path() -> CliResult<PathBuf> {
    Ok(root()?.join("grad-server.log"))
}

pub(super) async fn launch(mut cmd: Command) -> CliResult<Server> {
    #[cfg(not(unix))]
    return Err(CliError::usage(
        "The local workspace requires Linux or macOS",
    ));
    #[cfg(unix)]
    {
        use std::os::unix::{fs::OpenOptionsExt, process::CommandExt};
        let path = log_path()?;
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(&path)?;
        cmd.process_group(0)
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log);
        let mut pending = Starting(Some(cmd.spawn()?));
        let child = pending.0.as_mut().unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            if let Some(code) = child.try_wait()? {
                let message = match check_database() {
                    Ok(()) => format!("Workspace exited ({code}). Check {}.", path.display()),
                    Err(e) => format!("{} Run `grad doctor` for recovery guidance.", e.message),
                };
                return Err(CliError::general("workspace_start", message));
            }
            if let Some(active) = running().unwrap_or(None).filter(|s| s.pid == child.id()) {
                if active.ready().await {
                    pending.0.take();
                    return Ok(active);
                }
            }
            if Instant::now() >= deadline {
                return Err(CliError::general(
                    "workspace_start",
                    format!(
                        "Local workspace startup timed out. Check {}.",
                        path.display()
                    ),
                ));
            }
            sleep(Duration::from_millis(35)).await;
        }
    }
}
