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

enum Reply {
    Issued { token: String, expires_at: Instant },
    Unavailable,
}

async fn exchange(child: &mut Child, limit: Duration, finish: impl FnOnce(Option<Reply>)) {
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

async fn read_grant(child: &mut Child) -> Option<Reply> {
    let confirmed = Instant::now();
    child.stdin.take()?.write_all(b"!").await.ok()?;
    let mut output = Vec::new();
    child
        .stdout
        .take()?
        .take(65537)
        .read_to_end(&mut output)
        .await
        .ok()?;
    if output.len() > 65536 {
        return None;
    }
    let status = child.wait().await.ok()?;
    if !status.success() {
        return (status.code() == Some(6) && output.is_empty()).then_some(Reply::Unavailable);
    }
    let grant: Grant = serde_json::from_slice(&output).ok()?;
    ((1..=300).contains(&grant.expires_in)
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
    pending: Option<Renewal>,
}

impl Cache {
    // The shared receiver never marks a reply seen. Publish its result once,
    // even if the caller that launched the exchange was cancelled.
    fn settle(&mut self) {
        let Some(rx) = self
            .pending
            .take_if(|rx| !matches!(rx.has_changed(), Ok(false)))
        else {
            return;
        };
        match &*rx.borrow() {
            Some(Reply::Issued { token, expires_at }) => {
                self.grant = Some((token.clone(), *expires_at))
            }
            Some(Reply::Unavailable) => (),
            None => self.grant = None,
        };
    }

    fn usable(&self, margin: u64) -> Option<String> {
        let (token, expires_at) = self.grant.as_ref()?;
        (Instant::now() + Duration::from_secs(margin) < *expires_at).then(|| token.clone())
    }
}

// The worker owns the only sender. Closing it without a grant fails all
// current waiters, even on a spawn error. The next request can then retry.
fn renew(args: [String; 2], session: String) -> Result<Renewal, String> {
    let (send, receive) = watch::channel(None);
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
                    let _ = send.send(grant);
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
    let cache = Arc::new(Mutex::new(Cache::default()));
    let grants = Arc::clone(&cache);
    let reject = move |denied: &str| {
        if let Ok(mut cached) = grants.lock() {
            cached.settle();
            if cached
                .grant
                .as_ref()
                .is_some_and(|(token, _)| token == denied)
            {
                cached.grant = None;
            }
        }
    };
    TokenRefresher {
        reject: Some(Arc::new(reject)),
        refresh: Arc::new(move |_, _| {
            let (cache, args, session) = (cache.clone(), args.clone(), session.clone());
            Box::pin(async move {
                let mut receive = {
                    let mut cached = cache.lock().map_err(|_| ERROR.to_owned())?;
                    cached.settle();
                    if let Some(token) = cached.usable(30) {
                        return Ok(Some(token));
                    }
                    match &cached.pending {
                        Some(rx) => rx.clone(),
                        None => cached.pending.insert(renew(args, session)?).clone(),
                    }
                };
                receive.changed().await.map_err(|_| ERROR.to_owned())?;
                let reply = receive.borrow();
                match &*reply {
                    Some(Reply::Issued { token, .. }) => Ok(Some(token.clone())),
                    Some(Reply::Unavailable) => {
                        drop(reply);
                        // A concurrent 401 or a subsequent refusal wins over fallback.
                        let mut cached = cache.lock().map_err(|_| ERROR.to_owned())?;
                        cached.settle();
                        cached.usable(5).map(Some).ok_or_else(|| ERROR.to_owned())
                    }
                    None => Err(ERROR.to_owned()),
                }
            })
        }),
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
    let (send, receive) = tokio::sync::oneshot::channel();
    exchange(&mut child, Duration::from_millis(25), move |grant| {
        send.send(grant.is_none()).unwrap();
    })
    .await;
    assert!(receive.await.unwrap());
    assert!(child.id().is_none());
    assert!(!child.try_wait().unwrap().unwrap().success());
}
