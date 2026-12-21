// The SDK sends profile coordinates, never a bearer. Only return the downscoped
// result through the pipe, outside telemetry, JSON envelopes and error output.
use crate::{commands::Ctx, oauth};
use serde::Deserialize;
use std::{
    io::{IsTerminal, Read},
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Deserialize, serde::Serialize)]
struct Credential {
    access_token: String,
    expires_in: u64,
}

// Only an explicit token rejection warrants rotating the CLI login. A proxy
// can also return 401, including an empty body or a bare Bearer challenge.
async fn invalid_token(response: reqwest::Response) -> bool {
    let challenge = regex::Regex::new(
        r#"(?ix)
        # Skip preceding challenges and parameters, keeping quoted commas intact.
        ^ (?: (?: [^",] | "(?:[^"\\]|\\.)*" )* , )* \s*Bearer\s+
        (?: [\w.-]+ \s*=\s* (?:"(?:[^"\\]|\\.)*"|[^\s,"]+) \s*,\s* )*
        error\s*=\s* (?-i:"invalid_token"|invalid_token) \s*(?:,|$)
        "#,
    )
    .expect("valid Bearer challenge pattern");
    if response
        .headers()
        .get_all(reqwest::header::WWW_AUTHENTICATE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .any(|value| challenge.is_match(value))
    {
        return true;
    }

    response
        .json::<serde_json::Value>()
        .await
        .is_ok_and(|body| body["error"] == "invalid_token" || body["code"] == "invalid_token")
}

// Use the same host clock as Python's _confirmation_clock_ms. Neither
// Instant's epoch nor a wall-clock timestamp is suitable across processes.
#[cfg(unix)]
fn confirmation_clock_ms() -> u64 {
    use rustix::time::{clock_gettime, ClockId};
    let ts = clock_gettime(ClockId::Monotonic);
    ts.tv_sec as u64 * 1000 + ts.tv_nsec as u64 / 1_000_000
}

#[cfg(windows)]
fn confirmation_clock_ms() -> u64 {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetTickCount64() -> u64;
    }
    // SAFETY: this takes no arguments and returns a system-wide millisecond count.
    unsafe { GetTickCount64() }
}

// A forked sibling can hold the pipe open after the SDK exits. A native
// thread lets this one-shot command exit on timeout without Tokio waiting
// for a blocking stdin read during runtime shutdown.
async fn confirm_launch(
    mut input: impl Read + Send + 'static,
    limit: Duration,
) -> Result<Instant, ()> {
    let legacy_deadline = Instant::now() + Duration::from_secs(60);
    let (send, receive) = tokio::sync::oneshot::channel();
    std::thread::Builder::new()
        .spawn(move || {
            // Version 1 was just a start byte. Version 2 requires the full
            // deadline and cannot fall back to v1 on a truncated write.
            let mut version = [0];
            if input.read_exact(&mut version).is_err() {
                return;
            }
            match version[0] {
                b'1' => {
                    let _ = send.send(None);
                }
                b'2' => {
                    let mut stop = [0; 20];
                    if input.read_exact(&mut stop).is_ok() {
                        let _ = send.send(Some(stop));
                    }
                }
                _ => {}
            }
        })
        .map_err(|_| ())?;
    let Some(stop) = tokio::time::timeout(limit, receive)
        .await
        .map_err(|_| ())?
        .map_err(|_| ())?
    else {
        return Ok(legacy_deadline);
    };
    let stop_ms = std::str::from_utf8(&stop)
        .map_err(|_| ())?
        .parse::<u64>()
        .map_err(|_| ())?;
    // Both processes run on the same host. Convert once, keeping the five
    // seconds for the profile save even when the pipe was read late.
    let now = Instant::now();
    let left_ms = stop_ms.checked_sub(confirmation_clock_ms()).ok_or(())?;
    let budget_ms = left_ms.checked_sub(5000).ok_or(())?;
    Ok(now + Duration::from_millis(budget_ms.min(60_000)))
}

pub async fn issue(ctx: &Ctx) -> Result<(), ()> {
    if std::io::stdout().is_terminal() || ctx.global.api_key.is_some() {
        return Err(());
    }
    let (id, deadline) = if let Ok(id) = std::env::var("GRAD_SDK_SESSION") {
        (id, Instant::now() + Duration::from_secs(60))
    } else {
        // Python can abandon a stalled spawn. Wait for confirmation
        // before touching the profile so a superseded child cannot rotate it.
        let id = std::env::var("GRAD_SDK_PENDING_SESSION").map_err(|_| ())?;
        let input = std::io::stdin();
        if input.is_terminal() {
            return Err(());
        }
        (id, confirm_launch(input, Duration::from_secs(70)).await?)
    };
    let (mut token, mut binding) = ctx.login_session().map_err(|_| ())?.ok_or(())?;
    if id.is_empty()
        || binding.session_id.as_deref() != Some(&id)
        || ctx.global.profile.is_none()
        || ctx.global.base_url.as_deref() != Some(&binding.base_url)
    {
        return Err(());
    }
    let url = grad_sdk::config::validate_base_url(&binding.base_url).map_err(|_| ())?;
    if url.scheme() != "https" && !grad_sdk::config::is_loopback(&binding.base_url) {
        return Err(());
    }
    let endpoint = format!("{}/api/auth/grad/sdk-token", binding.base_url);
    binding.refresh_deadline = Some(deadline);
    let binding = Arc::new(binding);
    let grant_timeout = Duration::from_secs(15);
    let http = oauth::build_http(grant_timeout);
    for force in [false, true] {
        match oauth::refresh_login_token(
            ctx.global.clone(),
            binding.clone(),
            force,
            Some(token.clone()),
        )
        .await
        {
            Ok(Some(fresh)) => token = fresh,
            Ok(None) if !force => (),
            // A transient proactive refresh failure can leave a usable
            // access token. The exchange still checks its validity.
            Err(err)
                if !force
                    && err.code == "oauth_refresh_failed"
                    && err.exit == crate::output::EXIT_ERROR => {}
            _ => return Err(()),
        }
        let remaining = deadline.checked_duration_since(Instant::now()).ok_or(())?;
        let response = http
            .post(&endpoint)
            .timeout(remaining.min(grant_timeout))
            .bearer_auth(&token)
            .send()
            .await
            .map_err(|_| ())?;
        if response.status() == reqwest::StatusCode::UNAUTHORIZED && !force {
            if invalid_token(response).await {
                continue;
            }
            return Err(());
        }
        if response.status() != reqwest::StatusCode::OK {
            return Err(());
        }
        let grant = response.json::<Credential>().await.map_err(|_| ())?;
        if !(1..=300).contains(&grant.expires_in)
            || !grant.access_token.starts_with("grada_")
            || grant.access_token == token
            || grant.access_token.chars().any(char::is_whitespace)
        {
            return Err(());
        }
        return serde_json::to_writer(std::io::stdout().lock(), &grant).map_err(|_| ());
    }
    Err(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn accepts_legacy_confirmation_without_eof_and_bounds_the_new_budget() {
        use std::io::Write;
        let (reader, mut writer) = std::io::pipe().unwrap();
        writer.write_all(b"1").unwrap();
        let limit = Duration::from_secs(2);
        assert!(confirm_launch(reader, limit).await.is_ok());
        drop(writer);

        let stop = confirmation_clock_ms() + 15_000;
        let input = std::io::Cursor::new(format!("2{stop:020}"));
        let deadline = confirm_launch(input, limit).await.unwrap();
        let left = deadline.saturating_duration_since(Instant::now());
        assert!(left > Duration::ZERO && left <= Duration::from_secs(10));
    }

    #[tokio::test]
    async fn inherited_writer_cannot_keep_confirmation_open() {
        let (reader, writer) = std::io::pipe().unwrap();
        assert!(confirm_launch(reader, Duration::from_millis(25))
            .await
            .is_err());
        drop(writer);
    }
}
