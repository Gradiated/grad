use crate::{config::ResolvedConfig, transport::TokenRefresher};
use serde::Deserialize;
use std::{
    process::Stdio,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{process::Command, sync::Mutex, time::timeout};

const ERROR: &str = "Grad login unavailable. Set GRADIATED_API_KEY to continue.";

#[derive(Deserialize)]
struct Grant {
    access_token: String,
    expires_in: u64,
}

async fn exchange(args: [String; 2], session: String) -> Option<Grant> {
    let output = Command::new("grad")
        .arg("__sdk-credential")
        .args(args)
        .env("GRAD_SDK_SESSION", session)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .output()
        .await
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let grant: Grant = serde_json::from_slice(&output.stdout).ok()?;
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
                    let Ok(Some(grant)) = runtime.block_on(async {
                        timeout(Duration::from_secs(65), exchange(args, session)).await
                    }) else {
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
