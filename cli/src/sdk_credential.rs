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

pub async fn issue(ctx: &Ctx) -> Result<(), ()> {
    // The SDK allows 65 seconds for the whole process. Leave headroom for
    // startup, saving a rotated token and writing the response.
    let deadline = Instant::now() + Duration::from_secs(60);
    if std::io::stdout().is_terminal() || ctx.global.api_key.is_some() {
        return Err(());
    }
    let id = if let Ok(id) = std::env::var("GRAD_SDK_SESSION") {
        id
    } else {
        // Python can abandon a stalled spawn. Wait for a single start byte
        // before touching the profile so a superseded child cannot rotate it.
        let id = std::env::var("GRAD_SDK_PENDING_SESSION").map_err(|_| ())?;
        let mut start = [0];
        let mut input = std::io::stdin().lock();
        if input.is_terminal() || input.read_exact(&mut start).is_err() || start != *b"1" {
            return Err(());
        }
        id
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
