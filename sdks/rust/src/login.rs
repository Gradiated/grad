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

const ERROR: &str = "Grad login unavailable. Set GRADIATED_API_KEY to continue.";

#[derive(Deserialize)]
struct Grant {
    access_token: String,
    expires_in: u64,
}

async fn exchange(args: [String; 2], session: String) -> Option<Grant> {
    let mut child = Command::new("grad")
        .arg("__sdk-credential")
        .args(args)
        .env("GRAD_SDK_SESSION", session)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .ok()?;
    read_grant(&mut child, Duration::from_secs(65)).await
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
        // The private runtime exits after this exchange. Reap the child here
        // instead of leaving cleanup to the next tick of that runtime.
        let _ = child.start_kill();
        let _ = child.wait().await;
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
                    let Some(grant) = runtime.block_on(exchange(args, session)) else {
                        return;
                    };
                    let renew_at = now + Duration::from_secs(grant.expires_in.saturating_sub(30));
                    *cached = Some((grant.access_token.clone(), renew_at));
                    let _ = send.send(grant.access_token);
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
    assert!(read_grant(&mut child, Duration::from_millis(25))
        .await
        .is_none());
    assert!(child.id().is_none());
    assert!(!child.try_wait().unwrap().unwrap().success());
}
