// The SDK sends profile coordinates, never a bearer. Only return the downscoped
// result through the pipe, outside telemetry, JSON envelopes and error output.
use crate::{cli::Global, oauth};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use serde::Deserialize;
use std::{
    collections::HashMap,
    error::Error,
    io::{ErrorKind, IsTerminal, Read, Write},
    process::ExitCode,
    sync::{Arc, LazyLock},
    time::{Duration, Instant},
};

#[derive(Deserialize, serde::Serialize)]
struct Credential {
    access_token: String,
    expires_in: u64,
}

// Check what the exchange is about to disclose. The training server verifies
// the signature, issuer, audience and lifetime when the grant is used.
fn validate_grant_token(grant: &Credential) -> Result<(), Failure> {
    #[derive(Deserialize)]
    struct Header {
        alg: String,
        typ: String,
        kid: String,
        #[serde(flatten)]
        other: HashMap<String, serde::de::IgnoredAny>,
    }

    #[derive(Deserialize)]
    struct Claims {
        client_id: String,
        scope: String,
        iat: f64,
        exp: f64,
        #[serde(flatten)]
        other: HashMap<String, serde::de::IgnoredAny>,
    }

    // Match the access-token size limit and compact ES256 format in auth/rust.
    let token = &grant.access_token;
    if token.len() > 8192 {
        return Err(Refused);
    }
    let jwt = token.strip_prefix("grada_").ok_or(Refused)?;
    let (header, rest) = jwt.split_once('.').ok_or(Refused)?;
    let (payload, signature) = rest.split_once('.').ok_or(Refused)?;
    let decode = |part: &str| URL_SAFE_NO_PAD.decode(part).map_err(|_| Refused);
    let header: Header = serde_json::from_slice(&decode(header)?).map_err(|_| Refused)?;
    let claims: Claims = serde_json::from_slice(&decode(payload)?).map_err(|_| Refused)?;
    // Match auth/rust's NumericDate range and allow whole-valued decimals.
    let seconds = |n: f64| {
        if (0.0..=9_007_199_254_740_991.0).contains(&n) && n.fract() == 0.0 {
            Ok(n as u64)
        } else {
            Err(Refused)
        }
    };
    let lifetime = seconds(claims.exp)?.saturating_sub(seconds(claims.iat)?);
    if header.alg != "ES256"
        || header.typ != "at+jwt"
        || header.kid.is_empty()
        || header.other.contains_key("crit")
        || decode(signature)?.len() != 64
        || claims.client_id != "grad-sdk"
        || claims.scope != "training:sdk"
        || claims.other.contains_key("act")
        || lifetime > 300
        || !(1..=lifetime).contains(&grant.expires_in)
    {
        return Err(Refused);
    }
    Ok(())
}

pub(crate) fn temporary_status(status: reqwest::StatusCode) -> bool {
    matches!(status.as_u16(), 408 | 429 | 500 | 502 | 503 | 504)
}

// Request and body errors also include malformed HTTP. Only allow cached
// grants for known transport interruptions, never for a protocol error.
pub(crate) fn interrupted(err: &reqwest::Error) -> bool {
    if err.is_timeout() {
        return true;
    }
    let mut cause = err.source();
    while let Some(error) = cause {
        if error
            .downcast_ref::<hyper::Error>()
            .is_some_and(hyper::Error::is_incomplete_message)
        {
            return true;
        }
        if let Some(io) = error.downcast_ref::<std::io::Error>() {
            // reqwest also marks TLS handshake errors as connection errors.
            // tokio-rustls wraps certificate and protocol failures in InvalidData.
            if io.kind() == ErrorKind::InvalidData {
                return false;
            }
            if matches!(
                io.kind(),
                ErrorKind::UnexpectedEof
                    | ErrorKind::ConnectionReset
                    | ErrorKind::ConnectionAborted
                    | ErrorKind::BrokenPipe
                    | ErrorKind::TimedOut
            ) {
                return true;
            }
            // io::Error::source skips the wrapped error itself. reqwest
            // can nest the TLS error inside another io::Error.
            cause = io.get_ref().map(|inner| inner as &dyn Error);
            continue;
        }
        cause = error.source();
    }
    err.is_connect()
}

// Only an explicit token rejection warrants rotating the CLI login. A proxy
// can also return 401, including an empty body or a bare Bearer challenge.
async fn invalid_token(response: reqwest::Response) -> bool {
    static CHALLENGE: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(
            r#"(?ix)
        # Skip preceding challenges and parameters, keeping quoted commas intact.
        ^ (?: (?: [^",] | "(?:[^"\\]|\\.)*" )* , )* \s*Bearer\s+
        (?: [\w.-]+ \s*=\s* (?:"(?:[^"\\]|\\.)*"|[^\s,"]+) \s*,\s* )*
        error\s*=\s* (?-i:"invalid_token"|invalid_token) \s*(?:,|$)
        "#,
        )
        .expect("valid Bearer challenge pattern")
    });
    if response
        .headers()
        .get_all(reqwest::header::WWW_AUTHENTICATE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .any(|value| CHALLENGE.is_match(value))
    {
        return true;
    }

    response
        .json::<serde_json::Value>()
        .await
        .is_ok_and(|body| body["error"] == "invalid_token" || body["code"] == "invalid_token")
}

fn read_byte(input: &mut impl Read) -> Result<u8, Failure> {
    let mut byte = [0];
    input.read_exact(&mut byte).map_err(|_| Unavailable)?;
    Ok(byte[0])
}

// Start the CLI timer before replying. The SDK starts its longer timer
// after seeing the reply, then confirms that this launch is still current.
// Neither process needs to know the other's clock or when it was spawned.
fn handshake(mut input: impl Read, mut output: impl Write) -> Result<Instant, Failure> {
    if read_byte(&mut input)? != b'?' {
        return Err(Refused);
    }
    let deadline = Instant::now() + Duration::from_secs(60);
    output.write_all(b"+").map_err(|_| Unavailable)?;
    output.flush().map_err(|_| Unavailable)?;
    if read_byte(&mut input)? != b'!' {
        return Err(Refused);
    }
    if Instant::now() >= deadline {
        return Err(Unavailable);
    }
    Ok(deadline)
}

// A sibling can hold stdin open or another process can hold the profile
// lock. Tokio waits for spawn_blocking tasks at shutdown, so use a native
// thread for these waits in the one-shot helper. Never run rotation here.
pub(crate) async fn wait_for_io<T: Send + 'static>(
    limit: Duration,
    operation: impl FnOnce() -> T + Send + 'static,
) -> Result<T, ()> {
    let (send, receive) = tokio::sync::oneshot::channel();
    std::thread::Builder::new()
        .spawn(move || {
            let _ = send.send(operation());
        })
        .map_err(|_| ())?;
    tokio::time::timeout(limit, receive)
        .await
        .map_err(|_| ())?
        .map_err(|_| ())
}

async fn confirm_launch(
    input: impl Read + Send + 'static,
    output: impl Write + Send + 'static,
    limit: Duration,
) -> Result<Instant, Failure> {
    wait_for_io(limit, move || handshake(input, output))
        .await
        .map_err(|_| Unavailable)?
}

enum Failure {
    Refused,
    Unavailable,
}
use Failure::{Refused, Unavailable};

// Missing profiles and invalid config are definitive. A local read failure
// doesn't establish that the saved login changed.
fn profile_failure(err: crate::output::CliError) -> Failure {
    if err.code == "io_error" {
        Unavailable
    } else {
        Refused
    }
}

// Rotation changes the access token without changing the login. Check both
// sides of the network exchange so logout or profile replacement wins.
fn saved_access(
    path: &std::path::Path,
    binding: &oauth::LoginSessionBinding,
) -> Result<String, Failure> {
    let (saved, current) = oauth::saved_login(path, &binding.profile_name)
        .map_err(profile_failure)?
        .ok_or(Refused)?;
    if current.session_id != binding.session_id
        || current.base_url != binding.base_url
        || current.identity != binding.identity
    {
        return Err(Refused);
    }
    Ok(saved)
}

pub async fn issue(global: Global, confirm: bool) -> ExitCode {
    match exchange(global, confirm).await {
        Ok(code) => code,
        Err(Refused) => ExitCode::FAILURE,
        Err(Unavailable) => ExitCode::from(crate::output::EXIT_UNAVAILABLE as u8),
    }
}

async fn exchange(global: Global, confirm: bool) -> Result<ExitCode, Failure> {
    if !confirm || std::io::stdout().is_terminal() || oauth::has_api_key(&global) {
        return Err(Refused);
    }
    // Require a live caller before accessing the profile. A session hint
    // from an abandoned launch cannot authorize a refresh on its own.
    let id = std::env::var("GRAD_SDK_PENDING_SESSION").map_err(|_| Unavailable)?;
    let input = std::io::stdin();
    if input.is_terminal() || std::env::var_os("GRAD_SDK_SESSION").is_some() {
        return Err(Refused);
    }
    let deadline = confirm_launch(input, std::io::stdout(), Duration::from_secs(70)).await?;

    // This one-shot helper can share the caller's terminal. Once rotation
    // starts, let the bounded exchange save the replacement even if the
    // caller exits. Register only here so normal CLI commands still cancel.
    #[cfg(unix)]
    let _signals = {
        use tokio::signal::unix::{signal, SignalKind};
        [
            signal(SignalKind::interrupt()).map_err(|_| Unavailable)?,
            signal(SignalKind::terminate()).map_err(|_| Unavailable)?,
        ]
    };
    #[cfg(windows)]
    let _signals = (
        tokio::signal::windows::ctrl_c().map_err(|_| Unavailable)?,
        tokio::signal::windows::ctrl_break().map_err(|_| Unavailable)?,
    );

    // The SDK already resolved the target. An inherited URL must neither
    // replace the profile owner nor change the path by normalizing it again.
    let requested = global.base_url.as_deref().ok_or(Refused)?;
    let profile = global
        .profile
        .as_deref()
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .ok_or(Refused)?;
    let path = grad_sdk::ConfigFile::default_path().ok_or(Unavailable)?;
    let (mut token, mut binding) = oauth::saved_login(&path, profile)
        .map_err(profile_failure)?
        .ok_or(Refused)?;
    let (scheme, address) = requested.split_once(':').ok_or(Refused)?;
    let (owner_scheme, owner_address) = binding.base_url.split_once(':').ok_or(Refused)?;
    if id.is_empty()
        || binding.session_id.as_deref() != Some(&id)
        || !scheme.eq_ignore_ascii_case(owner_scheme)
        || address != owner_address
    {
        return Err(Refused);
    }
    let url = grad_sdk::config::validate_base_url(&binding.base_url).map_err(|_| Refused)?;
    if url.scheme() != "https" && !grad_sdk::config::is_loopback(&binding.base_url) {
        return Err(Refused);
    }
    let endpoint = format!("{}/api/auth/grad/sdk-token", binding.base_url);
    binding.refresh_deadline = Some(deadline);
    let binding = Arc::new(binding);
    let grant_timeout = Duration::from_secs(15);
    // Match the standalone CLI even when Cargo unifies reqwest features with
    // the server. A single grant exchange needs no HTTP/2 stream retries.
    let http = oauth::http_builder(grant_timeout)
        .http1_only()
        .build()
        .map_err(|_| Unavailable)?;
    // EXIT_UNAVAILABLE lets the SDK keep an unexpired grant. A logout or
    // profile switch during the request must still be a definitive refusal.
    let unavailable = || {
        saved_access(&path, &binding)?;
        Err(Unavailable)
    };
    for force in [false, true] {
        match oauth::refresh_login_token(
            global.clone(),
            binding.clone(),
            force,
            Some(token.clone()),
        )
        .await
        {
            Ok(Some(_)) => (),
            Ok(None) if !force => (),
            // A transient proactive refresh failure can leave a usable
            // access token. The exchange still checks its validity.
            Err(err)
                if !force
                    && matches!(
                        err.code.as_str(),
                        "oauth_refresh_failed" | "oauth_lock_failed"
                    )
                    && matches!(
                        err.exit,
                        crate::output::EXIT_ERROR | crate::output::EXIT_UNAVAILABLE
                    ) => {}
            Err(err) if err.exit == crate::output::EXIT_UNAVAILABLE || err.code == "io_error" => {
                return unavailable()
            }
            _ => return Err(Refused),
        }
        // A concurrent refresh can replace the bearer. Use the latest
        // saved one only while it belongs to the original login.
        token = saved_access(&path, &binding)?;
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return unavailable();
        }
        let response = match http
            .post(&endpoint)
            .timeout(remaining.min(grant_timeout))
            .bearer_auth(&token)
            .send()
            .await
        {
            Ok(response) => response,
            Err(err) if interrupted(&err) => return unavailable(),
            Err(_) => return Err(Refused),
        };
        if temporary_status(response.status()) {
            return unavailable();
        }
        if response.status() == reqwest::StatusCode::UNAUTHORIZED && !force {
            if invalid_token(response).await {
                continue;
            }
            return Err(Refused);
        }
        if response.status() != reqwest::StatusCode::OK {
            return Err(Refused);
        }
        let grant = match response.json::<Credential>().await {
            Ok(grant) => grant,
            Err(err) if interrupted(&err) => return unavailable(),
            Err(_) => return Err(Refused),
        };
        if grant.access_token == token || grant.access_token.chars().any(char::is_whitespace) {
            return Err(Refused);
        }
        validate_grant_token(&grant)?;
        if grant.access_token == saved_access(&path, &binding)? {
            return Err(Refused);
        }
        return Ok(write_grant(std::io::stdout().lock(), &grant));
    }
    Err(Refused)
}

// EX_IOERR is private to the helper protocol. A validated grant may be
// partially written before the reader disappears. Never consume that prefix.
fn write_grant(mut output: impl Write, grant: &Credential) -> ExitCode {
    if serde_json::to_writer(&mut output, grant).is_err() || output.flush().is_err() {
        return ExitCode::from(74);
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_grant_delivery_is_distinct_from_login_refusal() {
        let grant = Credential {
            access_token: "fixture".into(),
            expires_in: 30,
        };
        let mut short = [0; 4];
        assert_eq!(write_grant(&mut short[..], &grant), ExitCode::from(74));
        assert_eq!(write_grant(Vec::new(), &grant), ExitCode::SUCCESS);
    }

    #[tokio::test]
    async fn tls_validation_failures_are_not_outages() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut peer, _) = listener.accept().unwrap();
            let mut header = [0; 5];
            peer.read_exact(&mut header).unwrap();
            let len = u16::from_be_bytes([header[3], header[4]]);
            peer.read_exact(&mut vec![0; usize::from(len)]).unwrap();
            // TLS alert, fatal unknown_ca.
            peer.write_all(&[21, 3, 3, 0, 2, 2, 48]).unwrap();
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let err = client
            .get(format!("https://{addr}"))
            .send()
            .await
            .unwrap_err();
        server.join().unwrap();
        assert!(err.is_connect());
        assert!(!interrupted(&err));
    }

    #[test]
    fn only_a_confirmed_handshake_can_authorize_refresh() {
        for request in [b"".as_slice(), b"?"] {
            assert!(matches!(handshake(request, Vec::new()), Err(Unavailable)));
        }
        for request in [b"!".as_slice(), b"?x", b"1"] {
            assert!(matches!(handshake(request, Vec::new()), Err(Refused)));
        }
        let mut reply = Vec::new();
        assert!(handshake(b"?!".as_slice(), &mut reply).is_ok());
        assert_eq!(reply, b"+");
    }

    #[tokio::test]
    async fn confirmation_waits_for_the_reply_but_never_for_eof() {
        let (reader, mut writer) = std::io::pipe().unwrap();
        let sibling = writer.try_clone().unwrap();
        writer.write_all(b"?").unwrap();
        let mut launch = Box::pin(confirm_launch(reader, Vec::new(), Duration::from_secs(5)));
        assert!(
            tokio::time::timeout(Duration::from_millis(650), &mut launch)
                .await
                .is_err()
        );
        writer.write_all(b"!").unwrap();
        drop(writer);
        assert!(tokio::time::timeout(Duration::from_secs(2), launch)
            .await
            .expect("an inherited writer must not block confirmation")
            .is_ok());
        drop(sibling);
    }

    #[tokio::test]
    async fn inherited_writer_cannot_keep_an_incomplete_handshake_open() {
        for prefix in [b"".as_slice(), b"?"] {
            let (reader, mut writer) = std::io::pipe().unwrap();
            writer.write_all(prefix).unwrap();
            assert!(matches!(
                confirm_launch(reader, Vec::new(), Duration::from_millis(25)).await,
                Err(Failure::Unavailable)
            ));
            drop(writer);
        }
    }
}
