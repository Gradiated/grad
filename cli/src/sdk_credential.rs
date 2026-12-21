// The SDK sends profile coordinates, never a bearer. Only return the downscoped
// result through the pipe, outside telemetry, JSON envelopes and error output.
use crate::{commands::Ctx, oauth};
use serde::Deserialize;
use std::{
    io::{IsTerminal, Read, Write},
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

// Only the pre-release v2 sender used an absolute host monotonic timestamp.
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

fn read_byte(input: &mut impl Read) -> Result<u8, ()> {
    let mut byte = [0];
    input.read_exact(&mut byte).map_err(|_| ())?;
    Ok(byte[0])
}

fn legacy_deadline(mut input: impl Read) -> Result<Instant, ()> {
    // Both legacy SDKs use one unbuffered pipe write, either b"1" or a
    // 21-byte frame. Read the whole write at once. Waiting for EOF after
    // b"1" would block if another process inherited the write end.
    let mut frame = [0; 21];
    let count = input.read(&mut frame).map_err(|_| ())?;
    match (frame[0], count) {
        (b'1', 1) => return Ok(Instant::now() + Duration::from_secs(60)),
        (b'1' | b'2', 21) => {}
        _ => return Err(()),
    }
    let stop = &frame[1..];
    if !stop.iter().all(u8::is_ascii_digit) {
        return Err(());
    }
    let stop_ms = std::str::from_utf8(stop)
        .map_err(|_| ())?
        .parse::<u64>()
        .map_err(|_| ())?;
    let now = Instant::now();
    let clock_ms = if frame[0] == b'1' {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|_| ())?
            .as_millis() as u64
    } else {
        confirmation_clock_ms()
    };
    let left_ms = stop_ms.checked_sub(clock_ms).ok_or(())?;
    if !(5_001..=65_000).contains(&left_ms) {
        return Err(());
    }
    Ok(now + Duration::from_millis(left_ms - 5000))
}

// Start the CLI timer before replying. Python starts its longer timer
// after seeing the reply, then confirms that this launch is still current.
// Neither process needs to know the other's clock or when it was spawned.
fn handshake(mut input: impl Read, mut output: impl Write) -> Result<Instant, ()> {
    if read_byte(&mut input)? != b'?' {
        return Err(());
    }
    let deadline = Instant::now() + Duration::from_secs(60);
    output.write_all(b"+").map_err(|_| ())?;
    output.flush().map_err(|_| ())?;
    if read_byte(&mut input)? != b'!' || Instant::now() >= deadline {
        return Err(());
    }
    Ok(deadline)
}

// A forked sibling can hold the pipe open after the SDK exits. A native
// thread lets this one-shot command exit on timeout without Tokio waiting
// for a blocking stdin read during runtime shutdown.
async fn confirm_launch(
    input: impl Read + Send + 'static,
    confirm: bool,
    limit: Duration,
) -> Result<Instant, ()> {
    let (send, receive) = tokio::sync::oneshot::channel();
    std::thread::Builder::new()
        .spawn(move || {
            let result = if confirm {
                handshake(input, std::io::stdout())
            } else {
                legacy_deadline(input)
            };
            let _ = send.send(result);
        })
        .map_err(|_| ())?;
    tokio::time::timeout(limit, receive)
        .await
        .map_err(|_| ())?
        .map_err(|_| ())?
}

pub async fn issue(ctx: &Ctx, confirm: bool) -> Result<(), ()> {
    if std::io::stdout().is_terminal() || ctx.global.api_key.is_some() {
        return Err(());
    }
    let (id, deadline) = if let Ok(id) = std::env::var("GRAD_SDK_SESSION") {
        if confirm {
            return Err(());
        }
        (id, Instant::now() + Duration::from_secs(60))
    } else {
        // Python can abandon a stalled spawn. Wait for confirmation
        // before touching the profile so a superseded child cannot rotate it.
        let id = std::env::var("GRAD_SDK_PENDING_SESSION").map_err(|_| ())?;
        let input = std::io::stdin();
        if input.is_terminal() {
            return Err(());
        }
        (
            id,
            confirm_launch(input, confirm, Duration::from_secs(70)).await?,
        )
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

    #[test]
    fn only_a_confirmed_handshake_can_authorize_refresh() {
        for request in [b"".as_slice(), b"!", b"?", b"?x", b"1"] {
            assert!(handshake(request, Vec::new()).is_err());
        }
        let mut reply = Vec::new();
        assert!(handshake(b"?!".as_slice(), &mut reply).is_ok());
        assert_eq!(reply, b"+");
    }

    #[test]
    fn legacy_confirmation_honors_both_deadline_formats() {
        let start = Instant::now();
        assert!(legacy_deadline(b"1".as_slice()).unwrap() >= start + Duration::from_secs(60));
        let wall = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;
        for (version, now) in [(1, wall), (2, confirmation_clock_ms())] {
            let read = |stop| legacy_deadline(format!("{version}{stop:020}").as_bytes());
            assert!(read(now).is_err());
            assert!(read(now + 90_000).is_err());
            let left = read(now + 15_000)
                .unwrap()
                .saturating_duration_since(Instant::now());
            assert!(left > Duration::ZERO && left <= Duration::from_secs(10));
        }
    }

    #[tokio::test]
    async fn legacy_frames_do_not_need_eof_from_an_inherited_writer() {
        for (frame, accepted) in [
            ("1", true),
            ("100000000000000000000", false),
            ("100", false),
            ("2", false),
        ] {
            let (reader, mut writer) = std::io::pipe().unwrap();
            let sibling = writer.try_clone().unwrap();
            writer.write_all(frame.as_bytes()).unwrap();
            drop(writer);
            let result = confirm_launch(reader, false, Duration::from_secs(2)).await;
            drop(sibling);
            assert_eq!(result.is_ok(), accepted, "{frame}");
        }
    }

    #[tokio::test]
    async fn inherited_writer_cannot_keep_confirmation_open() {
        let (reader, writer) = std::io::pipe().unwrap();
        assert!(confirm_launch(reader, false, Duration::from_millis(25))
            .await
            .is_err());
        drop(writer);
    }
}
