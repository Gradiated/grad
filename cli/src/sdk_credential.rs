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

fn legacy_deadline(frame: &[u8; 21]) -> Result<Instant, ()> {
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

// A legacy b"1" was both a complete message and the prefix of a
// timestamped one. A forwarding process can split the SDK's single write.
// Allow a short gap, but never downgrade a partial timestamp to a bare "1".
const LEGACY_GAP: Duration = Duration::from_millis(500);

enum Confirmation {
    Bare(Instant),
    ExpectDeadline,
    Finished(Result<Instant, ()>),
}

fn legacy_confirmation(
    mut input: impl Read,
    events: &tokio::sync::mpsc::UnboundedSender<Confirmation>,
) -> Result<Instant, ()> {
    let mut frame = [0; 21];
    let mut used = 0;
    let mut bare = None;
    while used < frame.len() {
        let n = match input.read(&mut frame[used..]) {
            Ok(0) => return bare.ok_or(()),
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return Err(()),
        };
        used += n;
        if !matches!(frame[0], b'1' | b'2') {
            return Err(());
        }
        if used == frame.len() {
            break;
        }
        let event = if used == 1 && frame[0] == b'1' {
            let deadline = Instant::now() + Duration::from_secs(60);
            bare = Some(deadline);
            Confirmation::Bare(deadline)
        } else {
            bare = None;
            Confirmation::ExpectDeadline
        };
        events.send(event).map_err(|_| ())?;
    }
    legacy_deadline(&frame)
}

// A forked sibling can hold the pipe open after the SDK exits. A native
// thread lets this one-shot command exit on timeout without Tokio waiting
// for a blocking stdin read during runtime shutdown.
async fn confirm_launch(
    input: impl Read + Send + 'static,
    confirm: bool,
    limit: Duration,
) -> Result<Instant, ()> {
    // At most one event per byte plus the final result.
    let (send, mut receive) = tokio::sync::mpsc::unbounded_channel();
    std::thread::Builder::new()
        .spawn(move || {
            let result = if confirm {
                handshake(input, std::io::stdout())
            } else {
                legacy_confirmation(input, &send)
            };
            let _ = send.send(Confirmation::Finished(result));
        })
        .map_err(|_| ())?;
    tokio::time::timeout(limit, async {
        let mut event = receive.recv().await.ok_or(())?;
        loop {
            let on_gap = match event {
                Confirmation::Finished(result) => return result,
                Confirmation::Bare(deadline) => Ok(deadline),
                Confirmation::ExpectDeadline => Err(()),
            };
            event = match tokio::time::timeout(LEGACY_GAP, receive.recv()).await {
                Err(_) => return on_gap,
                Ok(next) => next.ok_or(())?,
            };
        }
    })
    .await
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
            let result = tokio::time::timeout(
                Duration::from_secs(2),
                confirm_launch(reader, false, Duration::from_secs(70)),
            )
            .await
            .expect("legacy parsing must finish before the launch timeout");
            drop(sibling);
            assert_eq!(result.is_ok(), accepted, "{frame}");
        }
    }

    #[tokio::test]
    async fn split_deadlines_are_never_treated_as_bare_confirmations() {
        let wall = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;
        for (version, now) in [(1, wall), (2, confirmation_clock_ms())] {
            for (stop, accepted) in [(now, false), (now + 90_000, false), (now + 15_000, true)] {
                let frame = format!("{version}{stop:020}").into_bytes();
                let chunks = std::io::Cursor::new(frame[..1].to_vec())
                    .chain(std::io::Cursor::new(frame[1..4].to_vec()))
                    .chain(std::io::Cursor::new(frame[4..].to_vec()));
                let result = confirm_launch(chunks, false, Duration::from_secs(2)).await;
                assert_eq!(result.is_ok(), accepted);
                if let Ok(deadline) = result {
                    let left = deadline.saturating_duration_since(Instant::now());
                    assert!(left > Duration::ZERO && left <= Duration::from_secs(10));
                }
            }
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
