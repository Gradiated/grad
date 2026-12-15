//! An OS lock, held by grad-server for its entire lifetime, distinguishes a
//! live instance from stale metadata. Only a child we just spawned may be killed.
use super::*;
use serde::Deserialize;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::process::{Child, Command, Stdio};
use tokio::time::{sleep, Instant};

#[derive(Deserialize)]
pub(crate) struct Server {
    pub pid: u32,
    pub port: u16,
    pub device: String,
    socket: PathBuf,
    detached: bool,
    managed_database: bool,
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

pub(super) fn command_lock() -> CliResult<File> {
    let dir = data_dir()?;
    fs::create_dir_all(&dir)?;
    let file = File::create(dir.join("command.lock"))?;
    #[cfg(unix)]
    rustix::fs::flock(&file, rustix::fs::FlockOperation::NonBlockingLockExclusive)
        .map_err(|_| CliError::usage("Another grad local command is running"))?;
    Ok(file)
}

fn state() -> CliResult<Server> {
    serde_json::from_slice(&fs::read(root()?.join("server.json"))?)
        .map_err(|_| CliError::general("local_state", "Invalid local server metadata"))
}

pub(crate) fn running() -> CliResult<Option<Server>> {
    #[cfg(unix)]
    {
        use rustix::fs::{flock, FlockOperation};
        let file = match File::open(root()?.join("server.lock")) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        match flock(&file, FlockOperation::NonBlockingLockShared) {
            Ok(()) => (),
            Err(rustix::io::Errno::AGAIN) => return Ok(Some(state()?)),
            Err(e) => return Err(std::io::Error::from(e).into()),
        }
    }
    Ok(None)
}

pub(super) async fn status(ctx: &Ctx, active: Option<Server>) -> CliResult {
    let Some(server) = active else {
        ctx.out
            .line("Grad is stopped. Start it with `grad local up`.");
        return ctx
            .out
            .done(&json!({"profile":LOCAL_PROFILE,"running":false,"healthy":false}));
    };
    let healthy = server.ready().await;
    show_status(ctx, server, healthy)
}

fn show_status(ctx: &Ctx, server: Server, healthy: bool) -> CliResult {
    let url = server.url();
    let status = if healthy {
        "ready"
    } else {
        "starting or unavailable"
    };
    ctx.out.line(format!(
        "Grad {status} at {url} on {} (PID {}, profile local)",
        server.device, server.pid
    ));
    ctx.out.done(
        &json!({"profile":LOCAL_PROFILE,"running":true,"healthy":healthy,
        "url":url,"base_url":url,"port":server.port,"pid":server.pid,"device":server.device,
        "detached":server.detached}),
    )
}

pub(super) async fn stop() -> CliResult {
    let Some(active) = running()? else {
        return Ok(());
    };
    active.shutdown()?;
    let deadline = Instant::now() + Duration::from_secs(60);
    while running()?.is_some_and(|s| s.pid == active.pid) {
        if Instant::now() >= deadline {
            return Err(CliError::general(
                "local_shutdown",
                "The server is still shutting down. Check `grad local status`.",
            ));
        }
        sleep(Duration::from_millis(100)).await;
    }
    Ok(())
}

pub(super) async fn reset() -> CliResult {
    let root = root()?;
    if !root.try_exists()? {
        return Ok(());
    }
    if root.is_symlink()
        || !state()?.managed_database
        || std::env::var_os("GRAD_DATABASE_URL").is_some()
    {
        return Err(CliError::usage(
            "Can only reset a managed local database and its files",
        ));
    }
    stop().await?;
    if running()?.is_some()
        || root
            .join("database/pgdata-17/postmaster.pid")
            .try_exists()?
    {
        return Err(CliError::usage(
            "The database may still be running. Start and stop Grad normally before resetting.",
        ));
    }
    // Cache migration is best effort. A failed move must not prevent reset.
    let _ = preserve_postgres(&root, &data_dir()?.join("postgres"));
    fs::remove_dir_all(root)?;
    Ok(())
}

fn preserve_postgres(root: &std::path::Path, cache: &std::path::Path) -> std::io::Result<()> {
    let database = root.join("database");
    if database.is_dir() && !database.is_symlink() {
        for entry in fs::read_dir(database)? {
            let entry = entry?;
            let name = entry.file_name();
            if name.to_string_lossy().starts_with("pg-17.")
                && entry.file_type()?.is_dir()
                && entry.path().join("bin/pg_ctl").is_file()
                && !cache.join(&name).try_exists()?
            {
                fs::create_dir_all(cache)?;
                fs::rename(entry.path(), cache.join(name))?;
            }
        }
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

// Open a separate reader before spawning the child. Old log records never
// belong to this startup, and the server keeps its own log after we exit.
pub(super) fn startup_log() -> Option<BufReader<File>> {
    let mut file = File::open(log_path().ok()?).ok()?;
    file.seek(SeekFrom::End(0)).ok()?;
    Some(BufReader::new(file))
}

fn show_progress(ctx: &Ctx, reader: &mut BufReader<File>) {
    let mut line = Vec::new();
    while let Ok(n) = reader.read_until(b'\n', &mut line) {
        if n == 0 {
            break;
        }
        if !line.ends_with(b"\n") {
            // A write may be split across polls.
            let _ = reader.seek_relative(-(n as i64));
            break;
        }
        let decoded = String::from_utf8_lossy(&line);
        let status = decoded.trim_end();
        if status.starts_with("Downloading PostgreSQL 17 ")
            || status.starts_with("Downloading PostgreSQL 17: ")
            || matches!(
                status,
                "Waiting for another PostgreSQL 17 installer"
                    | "PostgreSQL 17 verified. Installing…"
                    | "Initializing PostgreSQL 17"
                    | "Starting PostgreSQL 17"
            )
        {
            ctx.out.note(status);
        }
        line.clear();
    }
}

pub(super) async fn launch(
    ctx: &Ctx,
    mut cmd: Command,
    no_wait: bool,
    timeout: Duration,
) -> CliResult {
    #[cfg(not(unix))]
    return Err(CliError::usage(
        "Detached local servers require Linux or macOS",
    ));
    #[cfg(unix)]
    {
        use std::os::unix::{fs::OpenOptionsExt, process::CommandExt};
        fs::create_dir_all(root()?)?;
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .mode(0o600)
            .open(log_path()?)?;
        cmd.env("GRAD_LOCAL_DETACHED", "1")
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log);
        let progress = startup_log();
        let mut pending = Starting(Some(cmd.spawn()?));
        let child = pending.0.as_mut().unwrap();
        let result = tokio::select! {
            _ = tokio::signal::ctrl_c() => return Err(CliError::silent_exit(130)),
            result = wait_for_start(ctx, child.id(), Some(child), no_wait, timeout, progress) => result,
        };
        result?;
        pending.0.take();
        Ok(())
    }
}

/// A second detached up can arrive while a --no-wait launch is still
/// provisioning. Wait for the same readiness signal in both cases.
pub(super) async fn wait_for_start(
    ctx: &Ctx,
    pid: u32,
    mut child: Option<&mut Child>,
    no_wait: bool,
    timeout: Duration,
    mut progress: Option<BufReader<File>>,
) -> CliResult {
    let mut flush_progress = || {
        if let Some(reader) = progress.as_mut().filter(|_| !ctx.out.json && !no_wait) {
            show_progress(ctx, reader);
        }
    };
    let wait = async {
        loop {
            if let Some(process) = child.as_mut() {
                if let Some(code) = process.try_wait()? {
                    return Err(CliError::general(
                        "local_start",
                        format!("grad-server exited ({code}). Check `grad local logs`."),
                    ));
                }
            }
            match running() {
                Ok(Some(server)) if server.pid == pid => {
                    if no_wait || server.ready().await {
                        return Ok(server);
                    }
                }
                // During startup the server lock can precede its metadata.
                _ if child.is_some() => (),
                _ => {
                    return Err(CliError::general(
                        "local_start",
                        "The local server stopped during startup. Check `grad local logs`.",
                    ))
                }
            }
            flush_progress();
            sleep(Duration::from_millis(100)).await;
        }
    };
    let result = tokio::time::timeout(timeout, wait).await;
    flush_progress();
    let server = result.map_err(|_| {
        CliError::general(
            "local_not_ready",
            "Local server startup timed out. Check `grad local logs`.",
        )
    })??;
    show_status(ctx, server, !no_wait)
}

pub(super) async fn logs(ctx: &Ctx, follow: bool, tail: usize) -> CliResult {
    let active = running()?;
    if active.as_ref().is_some_and(|s| !s.detached) {
        return Err(CliError::usage(
            "The local server writes logs to its foreground terminal.",
        ));
    }
    let path = log_path()?;
    let file = File::open(&path).map_err(|_| {
        CliError::usage("No background log yet. Start Grad with `grad local up -d`.")
    })?;
    let mut reader = BufReader::new(file);
    // Keep requests bounded even when a server has been running for weeks.
    let start = reader
        .get_ref()
        .metadata()?
        .len()
        .saturating_sub(4 * 1024 * 1024);
    if start > 0 {
        reader.seek(SeekFrom::Start(start))?;
        reader.skip_until(b'\n')?;
    }
    let mut lines = std::collections::VecDeque::new();
    for line in reader.by_ref().lines() {
        lines.push_back(line?);
        if lines.len() > tail {
            lines.pop_front();
        }
    }
    for line in &lines {
        ctx.out.line(line);
    }
    if follow {
        while let Some(ref server) = active {
            let alive = running()?.is_some_and(|s| s.pid == server.pid);
            for line in reader.by_ref().lines() {
                ctx.out.line(line?);
            }
            if !alive {
                break;
            }
            sleep(Duration::from_millis(250)).await;
        }
    }
    ctx.out.done(&json!({"path": path,"lines": lines}))
}
