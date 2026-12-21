use crate::{config::ResolvedConfig, transport::TokenRefresher};
use serde::Deserialize;
use std::{
    process::Stdio,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, Command},
    sync::watch,
    time::timeout,
};

const ERROR: &str = "Grad login unavailable. Retry the request. If it keeps failing, check that grad is on PATH and run grad login.";

#[derive(Deserialize)]
struct Grant {
    access_token: String,
    expires_in: u64,
}

fn start(args: [String; 2], session: String) -> Option<Child> {
    Command::new("grad")
        .arg("__sdk-credential")
        .args(args)
        .arg("--confirm")
        .env_remove("GRAD_SDK_SESSION")
        .env("GRAD_SDK_PENDING_SESSION", session)
        // The builder already selected a saved login, including for ignore_env.
        .env_remove(crate::config::ENV_API_KEY)
        .env_remove(crate::config::ENV_API_KEY_ALT)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .ok()
}

async fn probe(child: &mut Child) -> Option<()> {
    child.stdin.as_mut()?.write_all(b"?").await.ok()?;
    (child.stdout.as_mut()?.read_u8().await.ok()? == b'+').then_some(())
}

async fn exchange(child: &mut Child, limit: Duration, finish: impl FnOnce(Option<Grant>)) {
    // The CLI has started its 60-second timer when it replies. Start a fresh
    // SDK timeout before authorizing rotation, regardless of launch latency.
    let grant = match timeout(limit, probe(child)).await {
        Ok(Some(())) => timeout(limit, read_grant(child)).await.ok().flatten(),
        _ => None,
    };
    if grant.is_none() {
        let _ = child.start_kill();
    }
    finish(grant);
    // The callback consumes the reply channel. Keep the
    // private runtime alive to reap a slow child without blocking any caller.
    if child.id().is_some() {
        let _ = child.wait().await;
    }
}

async fn read_grant(child: &mut Child) -> Option<Grant> {
    child.stdin.take()?.write_all(b"!").await.ok()?;
    let mut output = Vec::new();
    child
        .stdout
        .take()?
        .take(65537)
        .read_to_end(&mut output)
        .await
        .ok()?;
    if output.len() > 65536 || !child.wait().await.ok()?.success() {
        return None;
    }
    let grant: Grant = serde_json::from_slice(&output).ok()?;
    ((1..=300).contains(&grant.expires_in)
        && grant.access_token.starts_with("grada_")
        && !grant.access_token.chars().any(char::is_whitespace))
    .then_some(grant)
}

type Renewal = watch::Receiver<Option<(String, Instant)>>;

fn reusable(rx: &Renewal, force: bool, current: Option<&str>) -> bool {
    // Check for closure first. If the sender already exited, the following
    // borrow sees its final value, even if it finished during this call.
    let active = rx.has_changed().is_ok();
    match &*rx.borrow() {
        Some((token, renew_at)) => Instant::now() < *renew_at && (!force || current != Some(token)),
        None => active,
    }
}

// The worker owns the only sender. Closing it without a grant fails all
// current waiters, even on a spawn error. The next request can then retry.
fn renew(args: [String; 2], session: String) -> Result<Renewal, String> {
    let (send, receive) = watch::channel(None);
    let started = Instant::now();
    // A cancelled caller may stop driving its runtime during rotation.
    std::thread::Builder::new()
        .spawn(move || {
            let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            else {
                return;
            };
            runtime.block_on(async move {
                let Some(mut child) = start(args, session) else {
                    return;
                };
                exchange(&mut child, Duration::from_secs(65), move |grant| {
                    if let Some(grant) = grant {
                        let renew_at =
                            started + Duration::from_secs(grant.expires_in.saturating_sub(30));
                        let _ = send.send(Some((grant.access_token, renew_at)));
                    }
                })
                .await;
            });
        })
        .map_err(|_| ERROR.to_owned())?;
    Ok(receive)
}

pub(crate) fn refresher(config: &ResolvedConfig, session: String) -> TokenRefresher {
    let args = [
        format!("--profile={}", config.profile),
        format!("--base-url={}", config.base_url),
    ];
    let cache = Arc::new(Mutex::new(None::<Renewal>));
    TokenRefresher(Arc::new(move |force, current| {
        let (cache, args, session) = (cache.clone(), args.clone(), session.clone());
        Box::pin(async move {
            let mut receive = {
                let mut cached = cache.lock().map_err(|_| ERROR.to_owned())?;
                match cached.as_ref() {
                    Some(rx) if reusable(rx, force, current.as_deref()) => rx.clone(),
                    _ => cached.insert(renew(args, session)?).clone(),
                }
            };
            // Only clones mark the result seen. Every caller observes the
            // same outcome, including a helper that finished before this await.
            receive.changed().await.map_err(|_| ERROR.to_owned())?;
            let token = receive.borrow().as_ref().map(|(token, _)| token.clone());
            Ok(token)
        })
    }))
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
    let (send, receive) = tokio::sync::oneshot::channel();
    exchange(&mut child, Duration::from_millis(25), move |grant| {
        send.send(grant.is_none()).unwrap();
    })
    .await;
    assert!(receive.await.unwrap());
    assert!(child.id().is_none());
    assert!(!child.try_wait().unwrap().unwrap().success());
}
