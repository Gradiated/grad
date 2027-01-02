use crate::{config::ResolvedConfig, transport::TokenRefresher, Error};
use serde::Deserialize;
use std::{
    collections::HashMap,
    io::{self, ErrorKind},
    path::Path,
    process::Stdio,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, Command},
    sync::{watch, Semaphore},
    time::{timeout, timeout_at},
};

const PHASE_TIMEOUT: Duration = Duration::from_secs(65);
const PROACTIVE_RETRY_DELAY: Duration = Duration::from_secs(5);
const MAX_GRANT_SECONDS: u64 = 300;
pub(crate) const ERROR: &str = "Grad login unavailable. Retry the request. If it keeps failing, check grad --version, upgrade the Grad CLI on PATH if needed and run grad login.";

#[derive(Deserialize)]
struct Grant {
    access_token: String,
    expires_in: u64,
}

// A restricted ancestor may deny metadata even for a traversable install.
// Only compare canonical local paths on one drive, never aliases or shares.
fn verified_local_install(dir: &Path, resolved: &Path, cwd: &Path) -> bool {
    let local = |path: &Path| {
        let name = path.to_str()?;
        let name = name.strip_prefix(r"\\?\").unwrap_or(name);
        let bytes = name.as_bytes();
        (bytes.first()?.is_ascii_alphabetic() && bytes.get(1..3)? == br":\")
            .then(|| name.to_lowercase())
    };
    let (Some(dir), Some(resolved), Some(cwd)) = (local(dir), local(resolved), local(cwd)) else {
        return false;
    };
    dir == resolved
        && dir.as_bytes()[0] == cwd.as_bytes()[0]
        && dir
            .split('\\')
            .zip(cwd.trim_end_matches('\\').split('\\'))
            .any(|(a, b)| a != b)
}

// Unix permits traversing a directory without opening it for reading.
#[cfg(unix)]
fn directory_id(path: &Path) -> std::io::Result<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let metadata = path.metadata()?;
    Ok((metadata.dev(), metadata.ino()))
}

#[cfg(not(unix))]
fn directory_id(path: &Path) -> std::io::Result<same_file::Handle> {
    same_file::Handle::from_path(path)
}

fn allows_nested_install(cwd: &Path, home: Option<&Path>) -> bool {
    let local_root =
        cwd.parent().is_none() && !cwd.as_os_str().as_encoded_bytes().starts_with(br"\\");
    if !local_root
        && !home.is_some_and(|path| {
            path.is_absolute()
                && directory_id(path).is_ok_and(|id| directory_id(cwd).is_ok_and(|here| id == here))
        })
    {
        return false;
    }
    [".git", "grad.toml"].iter().all(|marker| {
        cwd.join(marker)
            .symlink_metadata()
            .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
    })
}

// Compare directory identities so aliases of the working directory count too.
fn start_from_path<T>(
    windows: bool,
    path: &std::ffi::OsStr,
    cwd: &Path,
    mut spawn: impl FnMut(&Path) -> std::io::Result<T>,
) -> io::Result<T> {
    const ERROR_BAD_EXE_FORMAT: i32 = 193;
    let checkout = directory_id(cwd)?;
    let outside_checkout = |dir: &Path, resolved: &Path| {
        for parent in dir.ancestors() {
            match directory_id(parent) {
                Ok(id) if id == checkout => {
                    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" });
                    return parent != dir
                        && allows_nested_install(cwd, home.as_deref().map(Path::new));
                }
                Ok(_) => {}
                Err(err) if parent != dir && err.kind() == std::io::ErrorKind::PermissionDenied => {
                    return cwd
                        .canonicalize()
                        .is_ok_and(|root| verified_local_install(dir, resolved, &root));
                }
                Err(_) => return false,
            }
        }
        true
    };
    let candidates = std::env::split_paths(path).filter_map(|dir| {
        if !dir.is_absolute() {
            return None;
        }
        // Win32 collapses .. before traversing junctions. Keep verbatim paths intact.
        let candidate =
            std::path::absolute(dir.join(if windows { "grad.exe" } else { "grad" })).ok()?;
        let dir = candidate.parent()?;
        let target = candidate.canonicalize().ok()?;
        // Check both sides of directory junctions and executable links.
        let resolved = dir.canonicalize().ok()?;
        let parent = target.parent()?;
        if !target.is_file()
            || !outside_checkout(dir, &resolved)
            || (dir != resolved && !outside_checkout(&resolved, &resolved))
            || (parent != resolved && !outside_checkout(parent, parent))
        {
            return None;
        }
        if !windows {
            return Some(target);
        }
        // Never select a batch script.
        let name = target.file_name()?.to_ascii_lowercase();
        if name.as_encoded_bytes().ends_with(b".cmd") || name.as_encoded_bytes().ends_with(b".bat")
        {
            return None;
        }
        // Launch the checked path when possible. Keep the .exe link for
        // other native targets so Command won't append a second extension.
        Some(if name.as_encoded_bytes().ends_with(b".exe") {
            target
        } else {
            candidate
        })
    });
    for candidate in candidates {
        match spawn(&candidate) {
            Err(err) if windows && err.raw_os_error() == Some(ERROR_BAD_EXE_FORMAT) => continue,
            Err(err)
                if !windows
                    && matches!(
                        err.kind(),
                        std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::NotFound
                    ) =>
            {
                continue
            }
            result => return result,
        }
    }
    Err(ErrorKind::NotFound.into())
}

#[cfg(unix)]
fn library_path(
    os: &str,
    name: &[u8],
    value: &std::ffi::OsStr,
    cwd: &Path,
) -> Option<std::ffi::OsString> {
    use std::{collections::HashSet, ffi::OsStr, os::unix::ffi::OsStrExt};

    let semicolons = match (os, name) {
        ("linux", b"LD_LIBRARY_PATH") => true,
        ("macos", b"DYLD_LIBRARY_PATH" | b"DYLD_FALLBACK_LIBRARY_PATH") => false,
        _ => return None,
    };
    // Libraries never get the executable lookup's home or root exception.
    let checkout = directory_id(cwd).ok()?;
    let outside = |dir: &Path| {
        dir.ancestors()
            .all(|parent| directory_id(parent).is_ok_and(|id| id != checkout))
    };
    let mut seen = HashSet::new();
    let dirs = value
        .as_bytes()
        .split(|&b| b == b':' || (semicolons && b == b';'))
        .filter_map(|entry| {
            let dir = Path::new(OsStr::from_bytes(entry));
            if !dir.is_absolute() || entry.contains(&b'$') {
                return None;
            }
            let resolved = dir.canonicalize().ok()?;
            // Check both sides of links, including loader syntax introduced by a target.
            if resolved
                .as_os_str()
                .as_bytes()
                .iter()
                .any(|b| b":;$".contains(b))
                || !resolved.is_dir()
                || (dir != resolved && !outside(dir))
                || !outside(&resolved)
            {
                return None;
            }
            seen.insert(resolved.clone()).then_some(resolved)
        });
    let paths = std::env::join_paths(dirs).ok()?;
    (!paths.is_empty()).then_some(paths)
}

fn start(args: [String; 2], session: String, deadline: Instant) -> io::Result<Child> {
    let cwd = std::env::current_dir()?;
    let spawn = |cli: &Path| {
        let mut command = Command::new(cli);
        for (key, _value) in std::env::vars_os() {
            let name = key.as_encoded_bytes();
            if name.starts_with(b"LD_") || name.starts_with(b"DYLD_") {
                command.env_remove(&key);
                #[cfg(unix)]
                if let Some(paths) = library_path(std::env::consts::OS, name, &_value, &cwd) {
                    command.env(key, paths);
                }
            }
        }
        if Instant::now() >= deadline {
            return Err(std::io::ErrorKind::TimedOut.into());
        }
        command
            .arg("__sdk-credential")
            .args(&args)
            .arg("--confirm")
            .env_remove("GRAD_SDK_SESSION")
            .env("GRAD_SDK_PENDING_SESSION", &session)
            // The builder already selected a saved login, including for ignore_env.
            .env_remove(crate::config::ENV_API_KEY)
            .env_remove(crate::config::ENV_API_KEY_ALT)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
    };
    start_from_path(
        cfg!(windows),
        &std::env::var_os("PATH").ok_or(ErrorKind::NotFound)?,
        &cwd,
        spawn,
    )
}

async fn probe(child: &mut Child) -> Result<(), Reply> {
    let stdin = child.stdin.as_mut().ok_or_else(Reply::unavailable)?;
    let stdout = child.stdout.as_mut().ok_or_else(Reply::unavailable)?;
    // A shim or older CLI can reject the command before reading the probe.
    // Wait for its exit code so a broken pipe doesn't mask that rejection.
    let _ = stdin.write_all(b"?").await;
    match stdout.read_u8().await {
        Ok(b'+') => Ok(()),
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => match child.wait().await {
            Ok(status) if matches!(status.code(), Some(1 | 2)) => Err(Reply::NotConfigured),
            _ => Err(Reply::unavailable()),
        },
        _ => Err(Reply::unavailable()),
    }
}

enum Reply {
    Issued { token: String, expires_at: Instant },
    Unavailable(Instant),
    NotConfigured,
}

impl Reply {
    fn unavailable() -> Self {
        Self::Unavailable(Instant::now())
    }
}

async fn exchange(
    child: &mut Child,
    deadline: Instant,
    exchange_limit: Duration,
    finish: impl FnOnce(Option<Reply>),
) {
    // The CLI has started its 60-second timer when it replies. Start a fresh
    // SDK timeout before authorizing rotation, regardless of launch latency.
    let grant = match timeout_at(deadline.into(), probe(child)).await {
        Ok(Ok(())) if Instant::now() < deadline => timeout(exchange_limit, read_grant(child))
            .await
            .unwrap_or_else(|_| Some(Reply::unavailable())),
        Ok(Err(reason)) => Some(reason),
        // The helper cannot check or rotate the session before confirmation.
        _ => Some(Reply::unavailable()),
    };
    // A completed exchange already waited for the child. Stop an incomplete one.
    if child.id().is_some() {
        let _ = child.start_kill();
    }
    finish(grant);
    // The callback consumes the reply channel. Keep the
    // private runtime alive to reap a slow child without blocking any caller.
    if child.id().is_some() {
        let _ = child.wait().await;
    }
}

async fn read_grant(child: &mut Child) -> Option<Reply> {
    let confirmed = Instant::now();
    if child.stdin.take()?.write_all(b"!").await.is_err() {
        return Some(Reply::unavailable());
    }
    let mut output = Vec::new();
    // Even on a local pipe failure, let the CLI finish saving its session.
    let read = child
        .stdout
        .take()?
        .take(65537)
        .read_to_end(&mut output)
        .await;
    if output.len() > 65536 {
        return None;
    }
    let Ok(status) = child.wait().await else {
        return Some(Reply::unavailable());
    };
    if !status.success() {
        // EX_IOERR reports a failed write of a validated grant, possibly partial.
        return (status.code() == Some(74)
            || (status.code() == Some(6) && read.is_ok() && output.is_empty()))
        .then_some(Reply::unavailable());
    }
    if read.is_err() {
        return Some(Reply::unavailable());
    }
    let grant: Grant = serde_json::from_slice(&output).ok()?;
    ((1..=MAX_GRANT_SECONDS).contains(&grant.expires_in)
        && grant.access_token.starts_with("grada_")
        && !grant.access_token.chars().any(char::is_whitespace))
    .then(|| Reply::Issued {
        token: grant.access_token,
        expires_at: confirmed + Duration::from_secs(grant.expires_in),
    })
}

type Renewal = watch::Receiver<Option<Reply>>;

#[derive(Default)]
struct Cache {
    grant: Option<(String, Instant)>,
    rejected: HashMap<String, Instant>,
    pending: Option<Renewal>,
    proactive_retry_at: Option<Instant>,
}

impl Cache {
    fn reject(&mut self, denied: &str) {
        if self
            .grant
            .as_ref()
            .is_some_and(|(token, _)| token == denied)
        {
            self.grant = None;
        }
        // A delayed 401 must not undo the rejection of a newer grant.
        self.rejected.insert(
            denied.to_owned(),
            Instant::now() + Duration::from_secs(MAX_GRANT_SECONDS),
        );
    }

    // The shared receiver never marks a reply seen. Publish its result once,
    // even if the caller that launched the exchange was cancelled.
    fn settle(&mut self) {
        let Some(rx) = self
            .pending
            .take_if(|rx| !matches!(rx.has_changed(), Ok(false)))
        else {
            return;
        };
        let reply = rx.borrow();
        // A dropped worker never published a refusal. Only an explicit
        // send(None) invalidates the previously issued grant.
        if !reply.has_changed() {
            self.proactive_retry_at = Some(Instant::now() + PROACTIVE_RETRY_DELAY);
            return;
        }
        self.proactive_retry_at = None;
        match &*reply {
            Some(Reply::Issued { token, expires_at }) => {
                // A shared exchange can reissue a grant after a concurrent 401.
                let now = Instant::now();
                self.rejected.retain(|_, until| now < *until);
                if now < *expires_at && !self.rejected.contains_key(token) {
                    self.grant = Some((token.clone(), *expires_at));
                }
            }
            Some(Reply::Unavailable(failed_at)) => {
                // A background reply may sit unread until the next request.
                self.proactive_retry_at = Some(*failed_at + PROACTIVE_RETRY_DELAY);
            }
            Some(Reply::NotConfigured) => (),
            None => self.grant = None,
        };
    }

    fn usable(&self, margin: u64) -> Option<String> {
        let (token, expires_at) = self.grant.as_ref()?;
        (Instant::now() + Duration::from_secs(margin) < *expires_at).then(|| token.clone())
    }

    fn before_renewal(&self, force: bool) -> Option<String> {
        let cooling_down = !force
            && self
                .proactive_retry_at
                .is_some_and(|at| Instant::now() < at);
        self.usable(if cooling_down { 5 } else { 30 })
    }
}

// A timed-out filesystem call may still occupy an OS thread. Bound all
// live workers across clients and release capacity only after cleanup.
static LOGIN_WORKERS: Semaphore = Semaphore::const_new(16);

fn renew(
    workers: &'static Semaphore,
    limit: Duration,
    launch: impl FnOnce(Instant) -> io::Result<Child> + Send + 'static,
) -> Option<Renewal> {
    let permit = workers.try_acquire().ok()?;
    let deadline = Instant::now() + limit;
    let (send, receive) = watch::channel(None);
    // A cancelled caller may stop driving its runtime during rotation.
    std::thread::Builder::new()
        .spawn(move || {
            let _permit = permit;
            let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            else {
                return;
            };
            runtime.block_on(async move {
                let startup = tokio::task::spawn_blocking(move || launch(deadline));
                supervise(startup, deadline, send).await;
            });
        })
        .ok()?;
    Some(receive)
}

async fn supervise(
    mut startup: tokio::task::JoinHandle<io::Result<Child>>,
    deadline: Instant,
    send: watch::Sender<Option<Reply>>,
) {
    match timeout_at(deadline.into(), &mut startup).await {
        Ok(Ok(Ok(mut child))) => {
            exchange(&mut child, deadline, PHASE_TIMEOUT, move |grant| {
                let _ = send.send(grant);
            })
            .await;
        }
        outcome => {
            let failure = match &outcome {
                Ok(Ok(Err(err))) if Instant::now() < deadline => match err.kind() {
                    ErrorKind::WouldBlock
                    | ErrorKind::Interrupted
                    | ErrorKind::TimedOut
                    | ErrorKind::OutOfMemory => Reply::unavailable(),
                    _ => Reply::NotConfigured,
                },
                _ => Reply::unavailable(),
            };
            let _ = send.send(Some(failure));
            drop(send);
            // The caller can retry now. Keep ownership of any late helper
            // until it has been stopped and reaped, without confirming it.
            if outcome.is_err() {
                if let Ok(Ok(mut child)) = startup.await {
                    let _ = child.start_kill();
                    let _ = child.wait().await;
                }
            }
        }
    }
}

async fn wait_for_grant(
    cache: &Mutex<Cache>,
    mut receive: Renewal,
    rejected: Option<&str>,
) -> Result<Option<String>, Error> {
    let mut joined_replacement = false;
    loop {
        let received = receive.changed().await.is_ok();
        let mut cached = cache.lock().map_err(|_| Error::Config(ERROR.to_owned()))?;
        cached.settle();
        let (margin, retry) = match &*receive.borrow() {
            Some(Reply::Issued { token, .. }) if rejected == Some(token.as_str()) => {
                return Ok(None); // Preserve the original 401 without replaying it.
            }
            Some(Reply::Issued { expires_at, .. }) if Instant::now() >= *expires_at => (5, false),
            Some(Reply::Issued { .. }) => (0, false),
            Some(Reply::NotConfigured) => (5, false),
            Some(Reply::Unavailable(_)) => (5, true),
            None if !received => (5, true),
            None => return Err(Error::Config(ERROR.to_owned())),
        };
        if let Some(token) = cached.usable(margin) {
            return Ok(Some(token));
        }
        if retry {
            return Err(Error::LoginUnavailable);
        }
        // Another caller may have already rejected this reply. Follow its
        // replacement once, without launching a new exchange or retrying outages.
        if joined_replacement || margin != 0 || cached.grant.is_some() {
            return Err(Error::Config(ERROR.to_owned()));
        }
        receive = cached
            .pending
            .clone()
            .ok_or_else(|| Error::Config(ERROR.to_owned()))?;
        joined_replacement = true;
    }
}

pub(crate) fn refresher(config: &ResolvedConfig, session: String) -> TokenRefresher {
    let args = [
        format!("--profile={}", config.profile),
        format!("--base-url={}", config.base_url),
    ];
    let cache = Arc::new(Mutex::new(Cache::default()));
    let grants = Arc::clone(&cache);
    let reject = move |denied: &str| {
        if let Ok(mut cached) = grants.lock() {
            cached.settle();
            cached.reject(denied);
        }
    };
    TokenRefresher {
        reject_sdk_grant: Some(Arc::new(reject)),
        refresh: Arc::new(move |force, current| {
            let (cache, args, session) = (cache.clone(), args.clone(), session.clone());
            Box::pin(async move {
                let receive = {
                    let mut cached = cache.lock().map_err(|_| Error::Config(ERROR.to_owned()))?;
                    cached.settle();
                    if let Some(token) = cached.before_renewal(force) {
                        return Ok(Some(token));
                    }
                    if cached.pending.is_none() {
                        cached.pending = renew(&LOGIN_WORKERS, PHASE_TIMEOUT, move |deadline| {
                            start(args, session, deadline)
                        });
                    }
                    // Let the worker rotate in the background while this grant is usable.
                    if let Some(token) = cached.usable(5) {
                        return Ok(Some(token));
                    }
                    cached.pending.clone().ok_or(Error::LoginUnavailable)?
                };
                let rejected = current.as_deref().filter(|_| force);
                wait_for_grant(&cache, receive, rejected).await
            })
        }),
    }
}

#[test]
fn temporary_failure_delays_only_proactive_renewals() {
    let (send, receive) = watch::channel(None);
    let mut cache = Cache {
        grant: Some(("cached".into(), Instant::now() + Duration::from_secs(25))),
        pending: Some(receive),
        ..Cache::default()
    };
    send.send(Some(Reply::unavailable())).unwrap();
    cache.settle();
    assert_eq!(cache.before_renewal(false).as_deref(), Some("cached"));
    assert!(cache.before_renewal(true).is_none());
    cache.grant.as_mut().unwrap().1 = Instant::now() + Duration::from_secs(5);
    assert!(cache.before_renewal(false).is_none());
    cache.grant.as_mut().unwrap().1 = Instant::now() + Duration::from_secs(25);
    let (send, receive) = watch::channel(None);
    cache.pending = Some(receive);
    send.send(Some(Reply::Unavailable(
        Instant::now() - PROACTIVE_RETRY_DELAY,
    )))
    .unwrap();
    cache.settle();
    assert!(cache.before_renewal(false).is_none());
}

#[test]
fn out_of_order_rejections_block_reissue_without_evicting_a_different_grant() {
    let mut cache = Cache::default();
    cache.reject("newer");
    cache.reject("older");
    let expires_at = Instant::now() + Duration::from_secs(60);
    for token in ["current", "newer", "older"] {
        let (send, receive) = watch::channel(None);
        cache.pending = Some(receive);
        send.send(Some(Reply::Issued {
            token: token.into(),
            expires_at,
        }))
        .unwrap();
        cache.settle();
        assert_eq!(cache.usable(0).as_deref(), Some("current"));
    }
}

#[test]
fn expired_replacement_preserves_usable_grant() {
    let (tx, rx) = watch::channel(None);
    let mut cache = Cache {
        grant: Some(("current".into(), Instant::now() + Duration::from_secs(20))),
        pending: Some(rx),
        ..Cache::default()
    };
    tx.send(Some(Reply::Issued {
        token: "expired".into(),
        expires_at: Instant::now(),
    }))
    .unwrap();
    cache.settle();
    assert_eq!(cache.usable(5).as_deref(), Some("current"));
}

#[cfg(test)]
#[tokio::test]
async fn dropped_worker_preserves_a_usable_grant_but_explicit_refusal_clears_it() {
    for refusal in [false, true] {
        let (send, receive) = watch::channel(None);
        let cache = Mutex::new(Cache {
            grant: Some(("cached".into(), Instant::now() + Duration::from_secs(20))),
            pending: Some(receive.clone()),
            ..Cache::default()
        });
        if refusal {
            send.send(None).unwrap();
        }
        drop(send);
        let result = wait_for_grant(&cache, receive, None).await;
        if refusal {
            assert!(result.is_err());
        } else {
            assert_eq!(result.unwrap().as_deref(), Some("cached"));
        }
        let cached = cache.lock().unwrap();
        assert!(cached.pending.is_none());
        assert_eq!(cached.grant.is_none(), refusal);
    }
}

#[cfg(test)]
#[tokio::test]
async fn startup_retries_process_pressure_but_not_a_missing_cli() {
    let root = tempfile::tempdir().unwrap();
    let cwd = root.path().join("checkout");
    std::fs::create_dir(&cwd).unwrap();
    std::fs::write(root.path().join("grad"), b"").unwrap();
    for kind in [ErrorKind::WouldBlock, ErrorKind::NotFound] {
        let result = start_from_path(false, root.path().as_os_str(), &cwd, |_| Err(kind.into()));
        let startup = tokio::task::spawn_blocking(move || result);
        let (send, pending) = watch::channel(None);
        supervise(startup, Instant::now() + PHASE_TIMEOUT, send).await;
        assert!(matches!(
            (kind, &*pending.borrow()),
            (ErrorKind::WouldBlock, Some(Reply::Unavailable(_)))
                | (ErrorKind::NotFound, Some(Reply::NotConfigured))
        ));
    }
}

#[cfg(test)]
#[tokio::test]
async fn stalled_discovery_releases_shared_renewal() {
    let (release, stalled) = std::sync::mpsc::channel();
    let (started, entered) = tokio::sync::oneshot::channel();
    let startup = tokio::task::spawn_blocking(move || {
        let _ = started.send(());
        let _ = stalled.recv();
        Err(ErrorKind::NotFound.into())
    });
    let (send, pending) = watch::channel(None);
    let cache = Mutex::new(Cache {
        pending: Some(pending.clone()),
        ..Cache::default()
    });
    timeout(Duration::from_secs(5), async {
        entered.await.unwrap();
        let owner = tokio::spawn(supervise(startup, Instant::now(), send));
        let (first, second) = tokio::join!(
            wait_for_grant(&cache, pending.clone(), None),
            wait_for_grant(&cache, pending, None)
        );
        assert!(first.is_err() && second.is_err());
        assert!(cache.lock().unwrap().pending.is_none());
        assert!(!owner.is_finished());
        release.send(()).unwrap();
        owner.await.unwrap();
    })
    .await
    .unwrap();
}

#[cfg(test)]
#[tokio::test]
async fn timed_out_worker_keeps_its_slot_until_cleanup() {
    static WORKERS: Semaphore = Semaphore::const_new(1);
    let (release, stalled) = std::sync::mpsc::channel();
    let mut pending = renew(&WORKERS, Duration::ZERO, move |_| {
        let _ = stalled.recv();
        Err(ErrorKind::NotFound.into())
    })
    .unwrap();
    timeout(Duration::from_secs(5), async {
        pending.changed().await.unwrap();
        assert!(matches!(*pending.borrow(), Some(Reply::Unavailable(_))));
        assert!(renew(&WORKERS, PHASE_TIMEOUT, |_| panic!("over capacity")).is_none());
        release.send(()).unwrap();
        let _available = WORKERS.acquire().await.unwrap();
    })
    .await
    .unwrap();
}

#[cfg(all(test, target_os = "linux"))]
#[tokio::test]
async fn late_helper_is_reaped_without_confirmation() {
    let (release, stalled) = std::sync::mpsc::channel();
    let (pid, child_id) = tokio::sync::oneshot::channel();
    let startup = tokio::task::spawn_blocking(move || {
        stalled.recv().unwrap();
        let child = Command::new("sleep")
            .arg("30")
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        pid.send(child.id().unwrap()).unwrap();
        Ok(child)
    });
    let (send, mut pending) = watch::channel(None);
    timeout(Duration::from_secs(5), async {
        let owner = tokio::spawn(supervise(startup, Instant::now(), send));
        pending.changed().await.unwrap();
        assert!(matches!(*pending.borrow(), Some(Reply::Unavailable(_))));
        release.send(()).unwrap();
        let pid = child_id.await.unwrap();
        owner.await.unwrap();
        assert!(!Path::new(&format!("/proc/{pid}")).exists());
    })
    .await
    .unwrap();
}

#[cfg(test)]
#[tokio::test]
async fn delayed_waiter_joins_replacement_after_concurrent_401() {
    let issued = |token: &str| {
        Some(Reply::Issued {
            token: token.to_owned(),
            expires_at: Instant::now() + Duration::from_secs(60),
        })
    };
    let (first, delayed) = watch::channel(None);
    first.send(issued("old")).unwrap();
    let (replacement, pending) = watch::channel(None);
    let mut cache = Cache::default();
    cache.reject("old");
    cache.pending = Some(pending);
    let cache = Mutex::new(cache);
    let waiting = wait_for_grant(&cache, delayed, None);
    tokio::pin!(waiting);
    tokio::select! {
        biased;
        _ = &mut waiting => panic!("waiter returned before replacement"),
        _ = tokio::task::yield_now() => {}
    }
    replacement.send(issued("new")).unwrap();
    assert_eq!(waiting.await.unwrap().as_deref(), Some("new"));
}

#[cfg(all(test, unix))]
#[tokio::test]
async fn probe_distinguishes_command_rejection_from_temporary_failures() {
    for (script, retry) in [
        ("exit 2", false),
        ("exit 1", false),
        ("exit 6", true),
        ("exit 0", true),
        ("printf x", true),
    ] {
        let mut child = Command::new("sh")
            .args(["-c", script])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        exchange(
            &mut child,
            Instant::now() + Duration::from_secs(2),
            PHASE_TIMEOUT,
            |reply| {
                assert!(
                    matches!(
                        (reply, retry),
                        (Some(Reply::Unavailable(_)), true) | (Some(Reply::NotConfigured), false)
                    ),
                    "{script}"
                );
            },
        )
        .await;
    }
}

#[cfg(all(test, unix))]
#[tokio::test]
async fn timed_out_login_is_reaped_before_leaving_the_runtime() {
    let mut child = Command::new("sleep")
        .arg("30")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let (send, receive) = watch::channel(None);
    let mut cache = Cache {
        grant: Some(("cached".into(), Instant::now() + Duration::from_secs(25))),
        pending: Some(receive),
        ..Cache::default()
    };
    exchange(
        &mut child,
        Instant::now() + Duration::from_millis(25),
        PHASE_TIMEOUT,
        move |grant| {
            send.send(grant).unwrap();
        },
    )
    .await;
    cache.settle();
    assert_eq!(cache.usable(5).as_deref(), Some("cached"));
    assert!(child.id().is_none());
    assert!(!child.try_wait().unwrap().unwrap().success());
}

#[cfg(all(test, unix))]
#[tokio::test]
async fn failed_output_delivery_preserves_grants_but_refusals_do_not() {
    for (exit, temporary) in [(74, true), (6, false), (1, false)] {
        let mut child = Command::new("sh")
            .args([
                "-c",
                &format!("cat >/dev/null; printf partial; exit {exit}"),
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        assert_eq!(
            matches!(read_grant(&mut child).await, Some(Reply::Unavailable(_))),
            temporary
        );
    }
}

#[cfg(all(test, unix))]
#[tokio::test]
async fn confirmed_timeout_preserves_a_usable_grant() {
    let mut child = Command::new("sh")
        .args(["-c", "printf +; cat >/dev/null; exec sleep 30"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    exchange(
        &mut child,
        Instant::now() + Duration::from_secs(5),
        Duration::from_millis(50),
        |reply| {
            assert!(matches!(reply, Some(Reply::Unavailable(_))));
        },
    )
    .await;
    assert!(child.stdin.is_none(), "must reach confirmation");
    assert!(child.id().is_none());
}

#[test]
fn restricted_parents_require_disjoint_verified_local_paths() {
    let cwd = Path::new(r"\\?\C:\work");
    let bin = Path::new(r"\\?\C:\tools\bin");
    assert!(verified_local_install(Path::new(r"C:\TOOLS\bin"), bin, cwd));
    assert!(!verified_local_install(Path::new(r"C:\alias"), bin, cwd));
    for dir in [
        r"C:\Work\bin",
        r"D:\tools",
        r"\\server\tools",
        r"\\?\UNC\server\tools",
    ] {
        assert!(!verified_local_install(Path::new(dir), Path::new(dir), cwd));
    }
    assert!(!verified_local_install(bin, bin, Path::new(r"C:\")));
}

#[test]
fn nested_installs_are_allowed_only_from_home_or_root_outside_projects() {
    let home = tempfile::tempdir().unwrap();
    let dir = home.path();
    assert!(allows_nested_install(dir, Some(dir)));
    assert!(!allows_nested_install(dir, None));
    #[cfg(unix)]
    assert!(allows_nested_install(Path::new("/"), None));
    std::fs::write(dir.join("grad.toml"), "").unwrap();
    assert!(!allows_nested_install(dir, Some(dir)));
}

#[cfg(unix)]
#[test]
fn library_paths_preserve_order_and_only_allow_platform_search_keys() {
    use std::{env::join_paths, fs, os::unix::fs::symlink};
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let cwd = root.join("checkout");
    let first = root.join("installed libs");
    let second = root.join("other");
    let alias = root.join("alias");
    for dir in [&cwd, &first, &second] {
        fs::create_dir(dir).unwrap();
    }
    symlink(&first, &alias).unwrap();
    let expected = join_paths([&first, &second]).unwrap();
    let mixed = format!(
        ":.;{};{}::{}:",
        alias.display(),
        second.display(),
        first.display()
    );
    assert_eq!(
        library_path("linux", b"LD_LIBRARY_PATH", mixed.as_ref(), &cwd).as_ref(),
        Some(&expected)
    );
    let paths = join_paths([&alias, &second, &first]).unwrap();
    for key in ["DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH"] {
        assert_eq!(
            library_path("macos", key.as_bytes(), &paths, &cwd).as_ref(),
            Some(&expected)
        );
        assert_eq!(library_path("linux", key.as_bytes(), &paths, &cwd), None);
    }
    for (os, key) in [
        ("macos", "LD_LIBRARY_PATH"),
        ("macos", "DYLD_INSERT_LIBRARIES"),
        ("linux", "LD_PRELOAD"),
        ("linux", "LD_AUDIT"),
    ] {
        assert_eq!(library_path(os, key.as_bytes(), &paths, &cwd), None);
    }
    let joined = format!("{};{}", first.display(), second.display());
    assert_eq!(
        library_path("macos", b"DYLD_LIBRARY_PATH", joined.as_ref(), &cwd),
        None
    );
    assert_eq!(
        library_path("linux", b"LD_LIBRARY_PATH", &paths, Path::new("/")),
        None
    );
}

#[cfg(unix)]
#[test]
fn library_paths_omit_unverified_checkout_and_loader_sensitive_entries() {
    use std::{env::join_paths, fs, os::unix::fs::symlink};
    let root = tempfile::tempdir().unwrap();
    let root = root.path();
    let cwd = root.join("checkout");
    let nested = cwd.join("lib");
    let external = root.join("installed");
    fs::create_dir_all(&nested).unwrap();
    fs::create_dir(&external).unwrap();
    fs::write(root.join("file"), b"").unwrap();
    symlink(&cwd, root.join("checkout-alias")).unwrap();
    symlink(&nested, root.join("nested-alias")).unwrap();
    symlink(&external, cwd.join("out")).unwrap();
    symlink(&external, root.join("$ORIGIN")).unwrap();
    let mut invalid = vec![
        "".into(),
        ".".into(),
        "lib".into(),
        cwd.clone(),
        nested,
        root.join("checkout-alias"),
        root.join("checkout-alias/out"),
        root.join("nested-alias"),
        cwd.join("out"),
        root.join("$ORIGIN"),
        root.join("file"),
        root.join("missing"),
    ];
    for (name, target) in [("colon", "a:b"), ("semicolon", "a;b"), ("dollar", "a$b")] {
        fs::create_dir(root.join(target)).unwrap();
        symlink(root.join(target), root.join(name)).unwrap();
        invalid.push(root.join(name));
    }
    let entries = join_paths(&invalid).unwrap();
    for (os, key) in [("linux", "LD_LIBRARY_PATH"), ("macos", "DYLD_LIBRARY_PATH")] {
        assert_eq!(library_path(os, key.as_bytes(), &entries, &cwd), None);
        assert_eq!(
            library_path(
                os,
                key.as_bytes(),
                external.as_os_str(),
                &root.join("missing")
            ),
            None
        );
    }
}

#[cfg(unix)]
#[test]
fn unix_cli_skips_checkout_and_relative_paths() {
    use std::{env::join_paths, fs, os::unix::fs::symlink};
    let root = tempfile::tempdir().unwrap();
    let cwd = root.path().join("checkout");
    let nested = cwd.join("tools");
    let bin = root.path().join("installed");
    let alias = root.path().join("alias");
    for dir in [&nested, &bin, &alias] {
        fs::create_dir_all(dir).unwrap();
    }
    for dir in [&cwd, &nested, &bin] {
        fs::write(dir.join("grad"), b"").unwrap();
    }
    symlink(nested.join("grad"), alias.join("grad")).unwrap();
    let path = join_paths([Path::new(""), Path::new("."), &cwd, &nested, &alias, &bin]).unwrap();
    assert_eq!(
        start_from_path(false, &path, &cwd, |p| Ok(p.to_owned())).ok(),
        Some(bin.join("grad").canonicalize().unwrap())
    );
}

#[cfg(unix)]
#[test]
fn unix_cli_accepts_search_only_ancestors() {
    use std::{fs, os::unix::fs::PermissionsExt};

    let root = tempfile::tempdir().unwrap();
    let cwd = root.path().join("checkout");
    let install = root.path().join("installed");
    let bin = install.join("bin");
    fs::create_dir(&cwd).unwrap();
    fs::create_dir_all(&bin).unwrap();
    fs::write(bin.join("grad"), b"").unwrap();
    fs::set_permissions(&install, fs::Permissions::from_mode(0o111)).unwrap();
    let chosen = start_from_path(false, bin.as_os_str(), &cwd, |p| Ok(p.to_owned()));
    fs::set_permissions(&install, fs::Permissions::from_mode(0o700)).unwrap();
    assert_eq!(chosen.ok(), Some(bin.join("grad").canonicalize().unwrap()));
}

#[test]
fn windows_cli_skips_relative_paths_working_directory_and_scripts() {
    use std::{env::join_paths, fs, path::PathBuf};

    let root = tempfile::tempdir().unwrap();
    let cwd = root.path().join("checkout");
    let bin = root.path().join("installed tools");
    fs::create_dir_all(cwd.join("nested")).unwrap();
    fs::create_dir(&bin).unwrap();
    fs::write(cwd.join("grad.exe"), b"").unwrap();
    fs::write(cwd.join("nested/grad.exe"), b"").unwrap();
    fs::write(bin.join("grad.exe"), b"").unwrap();

    let select = |path: &Path| Ok(path.to_owned());
    let mut entries = vec![
        PathBuf::new(),
        PathBuf::from("."),
        PathBuf::from("tools"),
        cwd.clone(),
        cwd.join("nested"),
        cwd.join("nested").join(".."),
        root.path().join("missing"),
    ];
    #[cfg(unix)]
    {
        let linked = root.path().join("linked");
        fs::create_dir(&linked).unwrap();
        std::os::unix::fs::symlink(cwd.join("grad.exe"), linked.join("grad.exe")).unwrap();
        entries.push(linked);
        let alias = root.path().join("alias");
        let shim = cwd.join("shim");
        fs::create_dir(&shim).unwrap();
        std::os::unix::fs::symlink(&shim, &alias).unwrap();
        std::os::unix::fs::symlink(bin.join("grad.exe"), shim.join("grad.exe")).unwrap();
        entries.push(alias);
        let local = cwd.join("local");
        std::os::unix::fs::symlink(&bin, &local).unwrap();
        entries.push(local);
        let link_helper = |name: &str| {
            let target = root.path().join(name);
            fs::write(&target, b"").unwrap();
            let shim = root.path().join(format!("{name}-bin"));
            fs::create_dir(&shim).unwrap();
            std::os::unix::fs::symlink(&target, shim.join("grad.exe")).unwrap();
            shim
        };
        entries.push(link_helper("wrapper.cmd"));
        entries.push(link_helper("wrapper.BAT"));
        let native = link_helper("grad-native.bin");
        assert_eq!(
            start_from_path(true, native.as_os_str(), &cwd, select).ok(),
            Some(native.join("grad.exe"))
        );
    }
    assert!(start_from_path(true, &join_paths(&entries).unwrap(), &cwd, select).is_err());
    #[cfg(windows)]
    assert_eq!(
        start_from_path(
            true,
            cwd.join("..").join("installed tools").as_os_str(),
            &cwd,
            select
        )
        .ok(),
        Some(bin.join("grad.exe").canonicalize().unwrap())
    );
    entries.push(bin.clone());
    assert_eq!(
        start_from_path(true, &join_paths(&entries).unwrap(), &cwd, select).ok(),
        Some(bin.join("grad.exe").canonicalize().unwrap())
    );
}

#[test]
fn windows_cli_only_retries_bad_executable_format() {
    use std::{env::join_paths, fs, io};

    let root = tempfile::tempdir().unwrap();
    let cwd = root.path().join("checkout");
    fs::create_dir(&cwd).unwrap();
    let first = root.path().join("first");
    let second = root.path().join("second");
    for dir in [&first, &second] {
        fs::create_dir(dir).unwrap();
        fs::write(dir.join("grad.exe"), b"").unwrap();
    }
    let path = join_paths([&first, &second]).unwrap();
    let first = first.canonicalize().unwrap();
    let second = second.canonicalize().unwrap();
    for (error, expected) in [(193, Some(second.join("grad.exe"))), (5, None)] {
        let launched = start_from_path(true, &path, &cwd, |candidate| {
            if candidate.starts_with(&first) {
                Err(io::Error::from_raw_os_error(error))
            } else {
                Ok(candidate.to_owned())
            }
        });
        assert_eq!(launched.ok(), expected);
    }
}
