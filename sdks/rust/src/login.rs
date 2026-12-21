use crate::{config::ResolvedConfig, transport::TokenRefresher};
use serde::Deserialize;
use std::{
    process::Stdio,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{
    io::AsyncReadExt,
    process::{Child, Command},
    sync::Mutex,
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
        .env("GRAD_SDK_SESSION", session)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .ok()
}

async fn exchange(child: &mut Child, limit: Duration, finish: impl FnOnce(Option<Grant>)) {
    finish(read_grant(child, limit).await);
    // The callback consumes the reply channel and cache guard. Keep the
    // private runtime alive to reap a slow child without blocking any caller.
    if child.id().is_some() {
        let _ = child.wait().await;
    }
}

async fn read_grant(child: &mut Child, limit: Duration) -> Option<Grant> {
    let mut output = Vec::new();
    let result = timeout(limit, async {
        let stdout = child.stdout.take()?;
        stdout.take(65537).read_to_end(&mut output).await.ok()?;
        if output.len() > 65536 {
            return None;
        }
        child.wait().await.ok()
    })
    .await;
    let Ok(Some(status)) = result else {
        let _ = child.start_kill();
        return None;
    };
    if !status.success() {
        return None;
    }
    let grant: Grant = serde_json::from_slice(&output).ok()?;
    ((1..=300).contains(&grant.expires_in)
        && grant.access_token.starts_with("grada_")
        && !grant.access_token.chars().any(char::is_whitespace))
    .then_some(grant)
}

pub(crate) fn refresher(config: &ResolvedConfig, session: String) -> TokenRefresher {
    let args = [
        format!("--profile={}", config.profile),
        format!("--base-url={}", config.base_url),
    ];
    let cache = Arc::new(Mutex::new(None::<(String, Instant)>));
    TokenRefresher(Arc::new(move |force, current| {
        let (cache, args, session) = (cache.clone(), args.clone(), session.clone());
        Box::pin(async move {
            let mut cached = cache.lock_owned().await;
            let now = Instant::now();
            if let Some((token, renew_at)) = &*cached {
                if now < *renew_at && (!force || current.as_ref() != Some(token)) {
                    return Ok(Some(token.clone()));
                }
            }
            *cached = None;
            // A cancelled caller may stop driving its runtime. Keep rotation,
            // its timeout and the cache lock together on an independent worker.
            let (send, receive) = tokio::sync::oneshot::channel();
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
                                    now + Duration::from_secs(grant.expires_in.saturating_sub(30));
                                *cached = Some((grant.access_token.clone(), renew_at));
                                let _ = send.send(grant.access_token);
                            }
                        })
                        .await;
                    });
                })
                .map_err(|_| ERROR.to_owned())?;
            receive.await.map(Some).map_err(|_| ERROR.to_owned())
        })
    }))
}

#[cfg(all(test, unix))]
#[tokio::test]
async fn timed_out_login_is_reaped_before_leaving_the_runtime() {
    let mut child = Command::new("sleep")
        .arg("30")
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
