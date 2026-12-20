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
            // Dropping the request detaches the exchange. Keep the lock until
            // the CLI has saved the rotated login and the grant is cached.
            tokio::spawn(async move {
                let grant = timeout(Duration::from_secs(65), exchange(args, session))
                    .await
                    .ok()
                    .flatten()
                    .ok_or_else(|| ERROR.to_owned())?;
                let renew_at = now + Duration::from_secs(grant.expires_in.saturating_sub(30));
                *cached = Some((grant.access_token.clone(), renew_at));
                Ok(Some(grant.access_token))
            })
            .await
            .map_err(|_| ERROR.to_owned())?
        })
    }))
}
