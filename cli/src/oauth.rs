//! OAuth 2.1 login (Authorization Code + PKCE loopback & RFC 8628 Device Code),
//! automatic refresh-token rotation, and RFC 7009 logout revocation.

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use grad_sdk::config::{self, ConfigFile, Profile, DEFAULT_BASE_URL, DEFAULT_PROFILE};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use subtle::ConstantTimeEq;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use url::Url;

use crate::cli::LoginArgs;
use crate::commands::Ctx;
use crate::output::{CliError, CliResult, EXIT_AUTH};

/// Default public client_id for Device Authorization Grant (RFC 8628) or
/// servers without RFC 7591 dynamic client registration.
pub const DEFAULT_CLIENT_ID: &str = "grad-cli";

const DISCOVERY_TIMEOUT: Duration = Duration::from_secs(5);
const TOKEN_TIMEOUT: Duration = Duration::from_secs(30);
const REVOCATION_TIMEOUT: Duration = Duration::from_secs(5);
const DEFAULT_CALLBACK_TIMEOUT: Duration = Duration::from_secs(300);
const REFRESH_LEEWAY_SECS: u64 = 60;
const DEFAULT_DEVICE_INTERVAL_SECS: u64 = 5;
const DEFAULT_SLOW_DOWN_MS: u64 = 5_000;
const MAX_CALLBACK_REQUEST_BYTES: usize = 16 * 1024;

/// RFC 8414 OAuth Authorization Server Metadata.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct OAuthMetadata {
    #[serde(default)]
    pub issuer: Option<String>,
    #[serde(default)]
    pub authorization_endpoint: Option<String>,
    pub token_endpoint: String,
    #[serde(default)]
    pub registration_endpoint: Option<String>,
    #[serde(default)]
    pub revocation_endpoint: Option<String>,
    #[serde(default)]
    pub device_authorization_endpoint: Option<String>,
    #[serde(default)]
    pub scopes_supported: Option<Vec<String>>,
    #[serde(default)]
    pub grant_types_supported: Option<Vec<String>>,
}

/// Outcome of probing `GET {base_url}/.well-known/oauth-authorization-server`.
#[derive(Debug)]
pub enum DiscoveryResult {
    Supported(OAuthMetadata),
    Unavailable(String),
}

/// Selected OAuth 2.1 login flow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OAuthFlow {
    PkceLoopback {
        open_browser: bool,
    },
    /// RFC 8628, with the verification page opened in a browser when there is one.
    DeviceCode {
        open_browser: bool,
    },
}

/// OAuth token endpoint response (RFC 6749 §5.1).
#[derive(Clone, Deserialize)]
pub struct TokenResponse {
    pub access_token: String,
    #[serde(default)]
    #[allow(dead_code)]
    pub token_type: Option<String>,
    #[serde(default)]
    pub expires_in: Option<u64>,
    #[serde(default)]
    pub refresh_token: Option<String>,
    #[serde(default)]
    pub scope: Option<String>,
}

impl std::fmt::Debug for TokenResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenResponse")
            .field("access_token", &"[REDACTED]")
            .field(
                "refresh_token",
                &self.refresh_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("expires_in", &self.expires_in)
            .field("scope", &self.scope)
            .finish()
    }
}

/// Result of a completed OAuth login flow.
#[derive(Debug, Clone)]
pub struct LoginOutcome {
    pub tokens: TokenResponse,
    pub client_id: String,
    pub scope: String,
    pub resource: String,
    pub expires_at: Option<String>,
}

/// Result of checking/refreshing an OAuth profile before a command runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefreshOutcome {
    NotApplicable,
    StillValid,
    Refreshed,
}

#[derive(Debug, Deserialize)]
struct OAuthErrorResponse {
    error: String,
    #[serde(default)]
    error_description: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RegistrationResponse {
    client_id: String,
}

#[derive(Debug, Deserialize)]
struct DeviceAuthorizationResponse {
    device_code: String,
    user_code: String,
    verification_uri: String,
    #[serde(default)]
    verification_uri_complete: Option<String>,
    expires_in: u64,
    #[serde(default)]
    interval: Option<u64>,
}

pub(crate) fn http_builder(timeout: Duration) -> reqwest::ClientBuilder {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(5))
        .timeout(timeout)
        .user_agent(concat!("grad-cli/", env!("CARGO_PKG_VERSION")))
}

fn build_http(timeout: Duration) -> reqwest::Client {
    http_builder(timeout)
        .build()
        .expect("reqwest client with rustls builds")
}

fn validate_endpoint_url(label: &str, raw: &str) -> Result<(), String> {
    let parsed = Url::parse(raw).map_err(|e| format!("invalid {}: {}", label, e))?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return Err(format!("invalid {} '{}': expected http(s) URL", label, raw));
    }
    Ok(())
}

fn non_empty(s: Option<&str>) -> Option<&str> {
    s.map(str::trim).filter(|v| !v.is_empty())
}

/// Probe `GET {base_url}/.well-known/oauth-authorization-server` (RFC 8414).
pub async fn discover(base_url: &str) -> DiscoveryResult {
    let normalized = config::normalize_base_url(base_url);
    let url = format!("{}/.well-known/oauth-authorization-server", normalized);
    let http = build_http(DISCOVERY_TIMEOUT);
    let resp = match http
        .get(&url)
        .header(reqwest::header::ACCEPT, "application/json")
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            return DiscoveryResult::Unavailable(format!("could not reach {}: {}", url, e));
        }
    };
    let status = resp.status();
    if status != reqwest::StatusCode::OK {
        return DiscoveryResult::Unavailable(format!("{} returned HTTP {}", url, status.as_u16()));
    }
    let meta: OAuthMetadata = match resp.json().await {
        Ok(m) => m,
        Err(e) => {
            return DiscoveryResult::Unavailable(format!(
                "{} did not return valid RFC 8414 JSON: {}",
                url, e
            ));
        }
    };
    if let Err(e) = validate_endpoint_url("token_endpoint", &meta.token_endpoint) {
        return DiscoveryResult::Unavailable(e);
    }
    let has_auth = non_empty(meta.authorization_endpoint.as_deref()).is_some();
    let has_device = non_empty(meta.device_authorization_endpoint.as_deref()).is_some();
    if !has_auth && !has_device {
        return DiscoveryResult::Unavailable(
            "OAuth metadata has neither authorization_endpoint nor device_authorization_endpoint"
                .into(),
        );
    }
    if let Some(ep) = non_empty(meta.authorization_endpoint.as_deref()) {
        if let Err(e) = validate_endpoint_url("authorization_endpoint", ep) {
            return DiscoveryResult::Unavailable(e);
        }
    }
    if let Some(ep) = non_empty(meta.device_authorization_endpoint.as_deref()) {
        if let Err(e) = validate_endpoint_url("device_authorization_endpoint", ep) {
            return DiscoveryResult::Unavailable(e);
        }
    }
    if let Some(ep) = non_empty(meta.registration_endpoint.as_deref()) {
        if let Err(e) = validate_endpoint_url("registration_endpoint", ep) {
            return DiscoveryResult::Unavailable(e);
        }
    }
    if let Some(ep) = non_empty(meta.revocation_endpoint.as_deref()) {
        if let Err(e) = validate_endpoint_url("revocation_endpoint", ep) {
            return DiscoveryResult::Unavailable(e);
        }
    }
    DiscoveryResult::Supported(meta)
}

/// Resolve the OAuth scope to request.
pub fn resolve_scope(requested: Option<&str>, metadata: &OAuthMetadata) -> String {
    if let Some(s) = non_empty(requested) {
        return s.to_string();
    }
    if let Some(supported) = &metadata.scopes_supported {
        let has_training = supported.iter().any(|s| s == "training");
        if has_training {
            let has_offline = supported.iter().any(|s| s == "offline_access");
            return if has_offline {
                "training offline_access".to_string()
            } else {
                "training".to_string()
            };
        }
    }
    "training offline_access".to_string()
}

/// True when running over SSH or on headless Linux (no DISPLAY/WAYLAND_DISPLAY).
pub fn is_headless() -> bool {
    if std::env::var_os("SSH_CONNECTION").is_some_and(|v| !v.is_empty())
        || std::env::var_os("SSH_TTY").is_some_and(|v| !v.is_empty())
        || std::env::var_os("SSH_CLIENT").is_some_and(|v| !v.is_empty())
    {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        let has_display = std::env::var_os("DISPLAY").is_some_and(|v| !v.is_empty());
        let has_wayland = std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty());
        if !has_display && !has_wayland {
            return true;
        }
    }
    false
}

/// Decide between RFC 8628 Device Code and Browser PKCE Loopback.
///
/// The device flow comes first whenever the server offers it: Gradiated Cloud
/// registers the first-party client `grad-cli` for the device and refresh
/// grants only, and grad-server accepts user tokens from first-party clients
/// only, so a PKCE login (a dynamically registered client) would be refused.
/// PKCE stays for servers without a device endpoint, or an explicit
/// `--client-id` whose client allows it.
pub fn select_flow(
    args: &LoginArgs,
    metadata: &OAuthMetadata,
    headless: bool,
) -> CliResult<OAuthFlow> {
    let has_auth = non_empty(metadata.authorization_endpoint.as_deref()).is_some();
    let has_device = non_empty(metadata.device_authorization_endpoint.as_deref()).is_some();

    if args.device {
        if has_device {
            return Ok(OAuthFlow::DeviceCode {
                open_browser: !headless && !args.no_browser,
            });
        }
        return Err(CliError::general(
            "oauth_device_unsupported",
            "this server does not advertise a device_authorization_endpoint",
        )
        .hint("Run `grad login` without --device to use browser login, or pass --api-key."));
    }

    if has_device && non_empty(args.client_id.as_deref()).is_none() {
        return Ok(OAuthFlow::DeviceCode {
            open_browser: !headless && !args.no_browser,
        });
    }

    if args.no_browser {
        if has_device {
            return Ok(OAuthFlow::DeviceCode {
                open_browser: false,
            });
        }
        if has_auth {
            return Ok(OAuthFlow::PkceLoopback {
                open_browser: false,
            });
        }
    }

    if headless && has_device {
        return Ok(OAuthFlow::DeviceCode {
            open_browser: false,
        });
    }

    if has_auth {
        Ok(OAuthFlow::PkceLoopback { open_browser: true })
    } else if has_device {
        Ok(OAuthFlow::DeviceCode {
            open_browser: !headless,
        })
    } else {
        Err(CliError::general(
            "oauth_unsupported",
            "server OAuth metadata did not advertise a supported login flow",
        )
        .hint("Sign in with an API key using `--api-key` or `--api-key-stdin`."))
    }
}

/// Generate `n_bytes` of OS CSPRNG entropy encoded as unpadded base64url.
pub fn random_base64url(n_bytes: usize) -> String {
    let mut buf = vec![0u8; n_bytes];
    getrandom::getrandom(&mut buf).expect("OS random number generator unavailable");
    URL_SAFE_NO_PAD.encode(buf)
}

/// Compute RFC 7636 PKCE `S256` code_challenge for `verifier`.
pub fn pkce_challenge(verifier: &str) -> String {
    let digest = Sha256::digest(verifier.as_bytes());
    URL_SAFE_NO_PAD.encode(digest)
}

/// Constant-time equality for OAuth `state` validation.
pub fn constant_time_eq(a: &str, b: &str) -> bool {
    a.as_bytes().ct_eq(b.as_bytes()).into()
}

fn browser_opener() -> (String, Vec<String>) {
    if let Some(b) = std::env::var("BROWSER")
        .ok()
        .filter(|b| !b.trim().is_empty())
    {
        let mut parts = b.split_whitespace().map(String::from);
        let cmd = parts.next().unwrap_or_default();
        return (cmd, parts.collect());
    }
    if cfg!(target_os = "macos") {
        ("open".into(), vec![])
    } else if cfg!(windows) {
        (
            "cmd".into(),
            vec!["/C".into(), "start".into(), String::new()],
        )
    } else {
        ("xdg-open".into(), vec![])
    }
}

fn spawn_browser(url: &str) -> Result<(), String> {
    let (cmd, args) = browser_opener();
    std::process::Command::new(&cmd)
        .args(&args)
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("{}: {}", cmd, e))
}

fn callback_timeout() -> Duration {
    std::env::var("GRAD_OAUTH_CALLBACK_TIMEOUT_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|s| *s > 0)
        .map(Duration::from_secs)
        .unwrap_or(DEFAULT_CALLBACK_TIMEOUT)
}

fn slow_down_step() -> Duration {
    // Test-only knob mirroring GRAD_RETRY_BASE_MS; defaults to RFC 8628's 5 seconds.
    std::env::var("GRAD_OAUTH_SLOW_DOWN_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(Duration::from_millis)
        .unwrap_or(Duration::from_millis(DEFAULT_SLOW_DOWN_MS))
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn callback_html(title: &str, body: &str) -> String {
    format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>grad CLI</title></head>\
         <body style=\"font-family:system-ui,-apple-system,sans-serif;max-width:460px;margin:64px auto;padding:0 16px;color:#111\">\
         <h2>{}</h2><p>{}</p></body></html>",
        html_escape(title),
        html_escape(body)
    )
}

async fn write_http_response(
    stream: &mut tokio::net::TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &str,
) {
    let resp = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nCache-Control: no-store\r\nPragma: no-cache\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        status,
        reason,
        content_type,
        body.len(),
        body
    );
    let _ = stream.write_all(resp.as_bytes()).await;
    let _ = stream.flush().await;
    let _ = stream.shutdown().await;
}

async fn read_request_line(stream: &mut tokio::net::TcpStream) -> Option<(String, String)> {
    let mut buf = Vec::with_capacity(1024);
    let mut tmp = [0u8; 1024];
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return None;
        }
        let n = match tokio::time::timeout(remaining, stream.read(&mut tmp)).await {
            Ok(Ok(0)) => break,
            Ok(Ok(n)) => n,
            _ => return None,
        };
        buf.extend_from_slice(&tmp[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") || buf.len() >= MAX_CALLBACK_REQUEST_BYTES {
            break;
        }
    }
    let text = String::from_utf8_lossy(&buf);
    let first_line = text.lines().next()?;
    let mut parts = first_line.split_whitespace();
    let method = parts.next()?.to_string();
    let target = parts.next()?.to_string();
    Some((method, target))
}

async fn await_pkce_callback(
    listener: TcpListener,
    expected_state: &str,
    timeout: Duration,
) -> CliResult<String> {
    let deadline = Instant::now() + timeout;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(CliError::new(
                EXIT_AUTH,
                "oauth_timeout",
                "timed out waiting for browser authorization callback",
            )
            .hint("Run `grad login` again, or use `grad login --device` on headless machines."));
        }
        let (mut stream, _) = match tokio::time::timeout(remaining, listener.accept()).await {
            Ok(Ok(conn)) => conn,
            Ok(Err(e)) => {
                return Err(CliError::general(
                    "oauth_listener_error",
                    format!("local callback listener failed: {}", e),
                ));
            }
            Err(_) => {
                return Err(CliError::new(
                    EXIT_AUTH,
                    "oauth_timeout",
                    "timed out waiting for browser authorization callback",
                )
                .hint(
                    "Run `grad login` again, or use `grad login --device` on headless machines.",
                ));
            }
        };

        let Some((method, target)) = read_request_line(&mut stream).await else {
            continue;
        };

        let parsed = match Url::parse(&format!("http://127.0.0.1{}", target)) {
            Ok(u) => u,
            Err(_) => {
                write_http_response(
                    &mut stream,
                    400,
                    "Bad Request",
                    "text/plain; charset=utf-8",
                    "Bad request",
                )
                .await;
                continue;
            }
        };

        if parsed.path() != "/callback" {
            write_http_response(
                &mut stream,
                404,
                "Not Found",
                "text/plain; charset=utf-8",
                "Not found",
            )
            .await;
            continue;
        }

        if method != "GET" {
            write_http_response(
                &mut stream,
                405,
                "Method Not Allowed",
                "text/plain; charset=utf-8",
                "Method not allowed",
            )
            .await;
            continue;
        }

        let mut code: Option<String> = None;
        let mut state: Option<String> = None;
        let mut error: Option<String> = None;
        let mut error_description: Option<String> = None;

        for (k, v) in parsed.query_pairs() {
            match k.as_ref() {
                "code" => code = Some(v.into_owned()),
                "state" => state = Some(v.into_owned()),
                "error" => error = Some(v.into_owned()),
                "error_description" => error_description = Some(v.into_owned()),
                _ => {}
            }
        }

        let state_ok = state
            .as_deref()
            .is_some_and(|s| constant_time_eq(s, expected_state));
        if !state_ok {
            let html = callback_html(
                "Sign-in failed",
                "Invalid OAuth state parameter. You can close this tab and run `grad login` again.",
            );
            write_http_response(
                &mut stream,
                400,
                "Bad Request",
                "text/html; charset=utf-8",
                &html,
            )
            .await;
            return Err(CliError::new(
                EXIT_AUTH,
                "oauth_state_mismatch",
                "OAuth callback state did not match the login request",
            )
            .hint("Run `grad login` again and complete sign-in in the newly opened tab."));
        }

        if let Some(err_code) = error {
            let desc = error_description
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(&err_code);
            let html = callback_html(
                "Sign-in cancelled or denied",
                &format!("Authorization failed: {}. You can close this tab.", desc),
            );
            write_http_response(
                &mut stream,
                400,
                "Bad Request",
                "text/html; charset=utf-8",
                &html,
            )
            .await;
            return Err(CliError::new(
                EXIT_AUTH,
                "oauth_error",
                format!("authorization failed ({}): {}", err_code, desc),
            )
            .hint("Run `grad login` to try again."));
        }

        let Some(auth_code) = code.filter(|c| !c.trim().is_empty()) else {
            let html = callback_html(
                "Sign-in failed",
                "Missing authorization code in callback. You can close this tab.",
            );
            write_http_response(
                &mut stream,
                400,
                "Bad Request",
                "text/html; charset=utf-8",
                &html,
            )
            .await;
            return Err(CliError::new(
                EXIT_AUTH,
                "oauth_missing_code",
                "OAuth callback did not include an authorization code",
            ));
        };

        let html = callback_html(
            "Signed in to grad",
            "Signed in to grad — you can close this tab and return to your terminal.",
        );
        write_http_response(&mut stream, 200, "OK", "text/html; charset=utf-8", &html).await;
        return Ok(auth_code);
    }
}

async fn register_dynamic_client(
    http: &reqwest::Client,
    registration_endpoint: &str,
    redirect_uri: &str,
    scope: &str,
) -> CliResult<String> {
    let body = json!({
        "client_name": "grad CLI",
        "redirect_uris": [redirect_uri],
        "token_endpoint_auth_method": "none",
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "scope": scope,
    });
    let resp = http
        .post(registration_endpoint)
        .header(reqwest::header::ACCEPT, "application/json")
        .json(&body)
        .send()
        .await
        .map_err(|e| {
            CliError::general(
                "oauth_registration_failed",
                format!("OAuth client registration failed: {}", e),
            )
        })?;
    let status = resp.status();
    if status != reqwest::StatusCode::OK && status != reqwest::StatusCode::CREATED {
        let text = resp.text().await.unwrap_or_default();
        return Err(CliError::general(
            "oauth_registration_failed",
            format!(
                "OAuth client registration failed (HTTP {}): {}",
                status.as_u16(),
                extract_oauth_error(&text)
            ),
        )
        .hint(
            "Pass --client-id or use `grad login --device` if dynamic registration is disabled.",
        ));
    }
    let reg: RegistrationResponse = resp.json().await.map_err(|e| {
        CliError::general(
            "oauth_registration_failed",
            format!("invalid client registration response: {}", e),
        )
    })?;
    if reg.client_id.trim().is_empty() {
        return Err(CliError::general(
            "oauth_registration_failed",
            "OAuth server returned an empty client_id",
        ));
    }
    Ok(reg.client_id)
}

fn extract_oauth_error(body: &str) -> String {
    if let Ok(err) = serde_json::from_str::<OAuthErrorResponse>(body) {
        match err.error_description.filter(|d| !d.trim().is_empty()) {
            Some(desc) => format!("{}: {}", err.error, desc),
            None => err.error,
        }
    } else {
        let trimmed = body.trim();
        if trimmed.is_empty() {
            "unexpected error".into()
        } else {
            trimmed.chars().take(300).collect()
        }
    }
}

fn compute_expires_at(expires_in: Option<u64>) -> Option<String> {
    expires_in.map(|secs| format_rfc3339_utc(SystemTime::now() + Duration::from_secs(secs)))
}

/// Flow A: OAuth 2.1 Authorization Code + PKCE (`S256`) on `127.0.0.1:0`.
pub async fn run_pkce_flow(
    metadata: &OAuthMetadata,
    base_url: &str,
    scope: &str,
    client_id_override: Option<&str>,
    open_browser: bool,
) -> CliResult<LoginOutcome> {
    let auth_endpoint = non_empty(metadata.authorization_endpoint.as_deref()).ok_or_else(|| {
        CliError::general(
            "oauth_unsupported",
            "server OAuth metadata does not include authorization_endpoint",
        )
    })?;

    let listener = TcpListener::bind("127.0.0.1:0").await.map_err(|e| {
        CliError::general(
            "oauth_listener_error",
            format!(
                "could not bind loopback callback listener on 127.0.0.1: {}",
                e
            ),
        )
        .hint("Try `grad login --device` instead.")
    })?;
    let port = listener
        .local_addr()
        .map_err(|e| CliError::general("oauth_listener_error", e.to_string()))?
        .port();
    let redirect_uri = format!("http://127.0.0.1:{}/callback", port);
    let resource = config::normalize_base_url(base_url);
    let http = build_http(TOKEN_TIMEOUT);

    let client_id = if let Some(cid) = non_empty(client_id_override) {
        cid.to_string()
    } else if let Some(reg_url) = non_empty(metadata.registration_endpoint.as_deref()) {
        register_dynamic_client(&http, reg_url, &redirect_uri, scope).await?
    } else {
        DEFAULT_CLIENT_ID.to_string()
    };

    let code_verifier = random_base64url(32);
    let code_challenge = pkce_challenge(&code_verifier);
    let state = random_base64url(16);

    let mut auth_url = Url::parse(auth_endpoint).map_err(|e| {
        CliError::general(
            "oauth_invalid_metadata",
            format!("invalid authorization_endpoint: {}", e),
        )
    })?;
    auth_url
        .query_pairs_mut()
        .append_pair("response_type", "code")
        .append_pair("client_id", &client_id)
        .append_pair("redirect_uri", &redirect_uri)
        .append_pair("scope", scope)
        .append_pair("state", &state)
        .append_pair("code_challenge", &code_challenge)
        .append_pair("code_challenge_method", "S256")
        .append_pair("resource", &resource);

    eprintln!("Open this URL in your browser to sign in to {}:", resource);
    eprintln!("  {}", auth_url);
    if open_browser {
        if let Err(e) = spawn_browser(auth_url.as_str()) {
            eprintln!("Could not open a browser automatically ({}).", e);
            if non_empty(metadata.device_authorization_endpoint.as_deref()).is_some() {
                eprintln!(
                    "Open the URL above manually, or press Ctrl-C and run `grad login --device`."
                );
            } else {
                eprintln!("Open the URL above manually to continue.");
            }
        }
    }
    eprintln!("Waiting for sign-in callback on {}...", redirect_uri);

    let code = await_pkce_callback(listener, &state, callback_timeout()).await?;

    let resp = http
        .post(&metadata.token_endpoint)
        .header(reqwest::header::ACCEPT, "application/json")
        .form(&[
            ("grant_type", "authorization_code"),
            ("code", code.as_str()),
            ("redirect_uri", redirect_uri.as_str()),
            ("client_id", client_id.as_str()),
            ("code_verifier", code_verifier.as_str()),
            ("resource", resource.as_str()),
        ])
        .send()
        .await
        .map_err(|e| {
            CliError::general(
                "oauth_token_exchange_failed",
                format!("OAuth token exchange failed: {}", e),
            )
        })?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(CliError::new(
            EXIT_AUTH,
            "oauth_token_exchange_failed",
            format!(
                "OAuth token exchange failed (HTTP {}): {}",
                status.as_u16(),
                extract_oauth_error(&text)
            ),
        )
        .hint("Run `grad login` to try again."));
    }
    let tokens: TokenResponse = serde_json::from_str(&text).map_err(|e| {
        CliError::general(
            "oauth_token_exchange_failed",
            format!("invalid token response from server: {}", e),
        )
    })?;
    if tokens.access_token.trim().is_empty() {
        return Err(CliError::general(
            "oauth_token_exchange_failed",
            "OAuth server returned an empty access_token",
        ));
    }
    let expires_at = compute_expires_at(tokens.expires_in);
    Ok(LoginOutcome {
        tokens,
        client_id,
        scope: scope.to_string(),
        resource,
        expires_at,
    })
}

// A resource matching the profile was normalized at login. Stripping a
// second /v1 or slash could change the identifier authorized by the issuer.
fn refresh_resource<'a>(server: &'a str, saved: Option<&'a str>) -> &'a str {
    let Some(resource) = non_empty(saved) else {
        return server;
    };
    if matches_resource(server, resource) {
        return resource;
    }
    // A legacy profile can contain the API URL instead of the login resource.
    // Normalize only if the result identifies this profile's server.
    let trimmed = resource.trim_end_matches('/');
    if matches_resource(server, trimmed) {
        return trimmed;
    }
    if let Some(root) = trimmed.strip_suffix("/v1") {
        if matches_resource(server, root) || matches_resource(server, &trimmed[..root.len() + 1]) {
            return root;
        }
    }
    resource
}

fn inference_resource(server: &str, saved: Option<&str>) -> String {
    let resource = refresh_resource(server, saved);
    // Device login appends /inference to the once-normalized server. A
    // legacy API URL may have lost the separator that //v1 left behind.
    if server.ends_with('/') && matches_resource(&server[..server.len() - 1], resource) {
        return format!("{resource}//inference");
    }
    format!("{resource}/inference")
}

/// Flow B: RFC 8628 Device Authorization Grant.
pub async fn run_device_flow(
    metadata: &OAuthMetadata,
    base_url: &str,
    scope: &str,
    client_id_override: Option<&str>,
    open_browser: bool,
) -> CliResult<LoginOutcome> {
    let device_endpoint =
        non_empty(metadata.device_authorization_endpoint.as_deref()).ok_or_else(|| {
            CliError::general(
                "oauth_device_unsupported",
                "server OAuth metadata does not include device_authorization_endpoint",
            )
        })?;

    let client_id = non_empty(client_id_override)
        .unwrap_or(DEFAULT_CLIENT_ID)
        .to_string();
    let resource = config::normalize_base_url(base_url);
    let http = build_http(TOKEN_TIMEOUT);

    let inference = inference_resource(&resource, None);
    let mut fields = vec![
        ("client_id", client_id.as_str()),
        ("scope", scope),
        ("resource", resource.as_str()),
    ];
    if scope.split_whitespace().any(|s| s == "inference") {
        fields.push(("resource", inference.as_str()));
    }
    let resp = http
        .post(device_endpoint)
        .header(reqwest::header::ACCEPT, "application/json")
        .form(&fields)
        .send()
        .await
        .map_err(|e| {
            CliError::general(
                "oauth_device_auth_failed",
                format!("device authorization request failed: {}", e),
            )
        })?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        return Err(CliError::new(
            EXIT_AUTH,
            "oauth_device_auth_failed",
            format!(
                "device authorization failed (HTTP {}): {}",
                status.as_u16(),
                extract_oauth_error(&text)
            ),
        ));
    }
    let dev: DeviceAuthorizationResponse = serde_json::from_str(&text).map_err(|e| {
        CliError::general(
            "oauth_device_auth_failed",
            format!("invalid device authorization response: {}", e),
        )
    })?;

    eprintln!("Sign in to {} using a browser on any device:", resource);
    if let Some(complete) = non_empty(dev.verification_uri_complete.as_deref()) {
        eprintln!("  Direct link: {}", complete);
    }
    eprintln!("  URL:         {}", dev.verification_uri);
    eprintln!("  Code:        {}", dev.user_code);
    if open_browser {
        let page = non_empty(dev.verification_uri_complete.as_deref())
            .unwrap_or(dev.verification_uri.as_str());
        // Best effort: the URL and code above work from any device.
        let _ = spawn_browser(page);
    }
    eprintln!("Waiting for authorization...");

    let tokens = poll_device_tokens(
        &http,
        &metadata.token_endpoint,
        &dev.device_code,
        &client_id,
        &resource,
        Duration::from_secs(dev.interval.unwrap_or(DEFAULT_DEVICE_INTERVAL_SECS)),
        slow_down_step(),
        Duration::from_secs(dev.expires_in),
    )
    .await?;

    let expires_at = compute_expires_at(tokens.expires_in);
    Ok(LoginOutcome {
        tokens,
        client_id,
        scope: scope.to_string(),
        resource,
        expires_at,
    })
}

#[allow(clippy::too_many_arguments)]
async fn poll_device_tokens(
    http: &reqwest::Client,
    token_endpoint: &str,
    device_code: &str,
    client_id: &str,
    resource: &str,
    initial_interval: Duration,
    slow_down_increment: Duration,
    expires_in: Duration,
) -> CliResult<TokenResponse> {
    let mut interval = initial_interval;
    let deadline = Instant::now() + expires_in;

    loop {
        let now = Instant::now();
        if now >= deadline {
            return Err(CliError::new(
                EXIT_AUTH,
                "oauth_expired_token",
                "Device code expired. Run `grad login` to try again.",
            ));
        }
        let sleep_for = interval.min(deadline.saturating_duration_since(now));
        if !sleep_for.is_zero() {
            tokio::time::sleep(sleep_for).await;
        }
        if Instant::now() >= deadline {
            return Err(CliError::new(
                EXIT_AUTH,
                "oauth_expired_token",
                "Device code expired. Run `grad login` to try again.",
            ));
        }

        let resp = http
            .post(token_endpoint)
            .header(reqwest::header::ACCEPT, "application/json")
            .form(&[
                ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
                ("device_code", device_code),
                ("client_id", client_id),
                ("resource", resource),
            ])
            .send()
            .await
            .map_err(|e| {
                CliError::general(
                    "oauth_token_poll_failed",
                    format!("device token poll failed: {}", e),
                )
            })?;

        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if status.is_success() {
            let tokens: TokenResponse = serde_json::from_str(&text).map_err(|e| {
                CliError::general(
                    "oauth_token_poll_failed",
                    format!("invalid token response from server: {}", e),
                )
            })?;
            if tokens.access_token.trim().is_empty() {
                return Err(CliError::general(
                    "oauth_token_poll_failed",
                    "OAuth server returned an empty access_token",
                ));
            }
            return Ok(tokens);
        }

        if let Ok(err) = serde_json::from_str::<OAuthErrorResponse>(&text) {
            match err.error.as_str() {
                "authorization_pending" => continue,
                "slow_down" => {
                    interval += slow_down_increment;
                    continue;
                }
                "access_denied" => {
                    return Err(CliError::new(
                        EXIT_AUTH,
                        "oauth_access_denied",
                        "Authorization denied.",
                    ));
                }
                "expired_token" => {
                    return Err(CliError::new(
                        EXIT_AUTH,
                        "oauth_expired_token",
                        "Device code expired. Run `grad login` to try again.",
                    ));
                }
                _ => {
                    return Err(CliError::new(
                        EXIT_AUTH,
                        "oauth_error",
                        format!("authorization failed: {}", extract_oauth_error(&text)),
                    ));
                }
            }
        }

        return Err(CliError::new(
            EXIT_AUTH,
            "oauth_token_poll_failed",
            format!(
                "device token poll failed (HTTP {}): {}",
                status.as_u16(),
                extract_oauth_error(&text)
            ),
        ));
    }
}

/// True if the OAuth profile has no usable access token or expires within 60 s.
pub fn needs_refresh(profile: &Profile, now: SystemTime) -> bool {
    if non_empty(profile.access_token.as_deref()).is_none() {
        return true;
    }
    let Some(expires_str) = non_empty(profile.expires_at.as_deref()) else {
        return true;
    };
    let Some(expires) = parse_rfc3339(expires_str) else {
        return true;
    };
    let threshold = now + Duration::from_secs(REFRESH_LEEWAY_SECS);
    expires <= threshold
}

/// Exchange a refresh token for a fresh access token (and optional rotated refresh token).
pub async fn refresh_tokens(
    token_endpoint: &str,
    refresh_token: &str,
    client_id: &str,
    resource: &str,
    sdk_login: bool,
) -> CliResult<TokenResponse> {
    let http = build_http(TOKEN_TIMEOUT);
    let resp = http
        .post(token_endpoint)
        .header(reqwest::header::ACCEPT, "application/json")
        .form(&[
            ("grant_type", "refresh_token"),
            ("refresh_token", refresh_token),
            ("client_id", client_id),
            ("resource", resource),
        ])
        .send()
        .await
        .map_err(|e| {
            let exit = if sdk_login && crate::sdk_credential::interrupted(&e) {
                crate::output::EXIT_UNAVAILABLE
            } else {
                crate::output::EXIT_ERROR
            };
            CliError::new(
                exit,
                "oauth_refresh_failed",
                format!("could not refresh OAuth token: {}", e),
            )
            .hint("Check network connectivity or run `grad login`.")
        })?;
    let status = resp.status();
    if sdk_login && crate::sdk_credential::temporary_status(status) {
        return Err(CliError::new(
            crate::output::EXIT_UNAVAILABLE,
            "oauth_refresh_failed",
            "OAuth issuer temporarily unavailable.",
        ));
    }
    let text = match resp.text().await {
        Ok(text) => text,
        Err(err)
            if sdk_login && status.is_success() && crate::sdk_credential::interrupted(&err) =>
        {
            return Err(CliError::new(
                crate::output::EXIT_UNAVAILABLE,
                "oauth_refresh_failed",
                "OAuth refresh response interrupted.",
            ));
        }
        Err(_) => String::new(),
    };
    if status.is_success() {
        let tokens: TokenResponse = serde_json::from_str(&text).map_err(|e| {
            CliError::general(
                "oauth_refresh_failed",
                format!("invalid refresh response from server: {}", e),
            )
        })?;
        if tokens.access_token.trim().is_empty() {
            return Err(CliError::general(
                "oauth_refresh_failed",
                "OAuth server returned an empty access_token during refresh",
            ));
        }
        return Ok(tokens);
    }

    if status == reqwest::StatusCode::BAD_REQUEST {
        if let Ok(err) = serde_json::from_str::<OAuthErrorResponse>(&text) {
            if matches!(err.error.as_str(), "invalid_target" | "invalid_scope") {
                return Err(CliError::new(
                    EXIT_AUTH,
                    &err.error,
                    "The issuer denied the requested OAuth resource or scope.",
                )
                .hint("Run `grad login` to grant access."));
            }
            if err.error == "invalid_grant" {
                return Err(CliError::new(
                    EXIT_AUTH,
                    "invalid_grant",
                    format!(
                        "OAuth session refresh rejected ({})",
                        extract_oauth_error(&text)
                    ),
                )
                .hint("Session expired or revoked. Run `grad login` to sign in again."));
            }
        }
    }

    let exit = if status.is_client_error() {
        EXIT_AUTH
    } else {
        crate::output::EXIT_ERROR
    };
    Err(CliError::new(
        exit,
        "oauth_refresh_failed",
        format!(
            "OAuth token refresh failed (HTTP {}): {}",
            status.as_u16(),
            extract_oauth_error(&text)
        ),
    )
    .hint("Run `grad login` to sign in again."))
}

fn env_non_empty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn tighten_config_dir(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Some(dir) = path.parent().filter(|p| p.is_dir()) {
            if let Ok(meta) = std::fs::metadata(dir) {
                if meta.permissions().mode() & 0o077 != 0 {
                    let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
                }
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
}

/// Identity claims extracted from a `grada_` (or bare) JWT access token payload.
/// Used only to ensure mid-command refreshes never switch users, workspaces, or orgs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenIdentity {
    pub sub: Option<String>,
    pub ws: Option<String>,
    pub org: Option<String>,
}

fn token_payload(token: &str) -> Option<serde_json::Value> {
    let jwt = token.strip_prefix("grada_").unwrap_or(token);
    let mut parts = jwt.split('.');
    let _header = parts.next()?;
    let payload_b64 = parts.next()?;
    let _sig = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let payload_b64 = payload_b64.trim_end_matches('=');
    let bytes = URL_SAFE_NO_PAD.decode(payload_b64).ok()?;
    serde_json::from_slice(&bytes).ok()
}

// Both the resolved server and the issuer's audience may have a lowercase
// HTTP scheme. Match the rest of the saved identifier byte for byte.
fn matches_resource(candidate: &str, resource: &str) -> bool {
    if candidate == resource {
        return true;
    }
    match (candidate.split_once(':'), resource.split_once(':')) {
        (Some((scheme @ ("http" | "https"), actual)), Some((saved, expected))) => {
            scheme.eq_ignore_ascii_case(saved) && actual == expected
        }
        _ => false,
    }
}

fn is_inference_token(token: &str, resource: &str) -> bool {
    token_payload(token).is_some_and(|claims| {
        let audience = match &claims["aud"] {
            serde_json::Value::Array(items) if items.len() == 1 => &items[0],
            value => value,
        };
        audience
            .as_str()
            .is_some_and(|aud| matches_resource(aud, resource))
            && claims["scope"]
                .as_str()
                .is_some_and(|scope| scope.split_whitespace().any(|s| s == "inference"))
    })
}

/// Extract `(sub, ws, org)` from a `grada_` (or bare) JWT access token payload without
/// verifying the signature; returns `None` for opaque non-JWT tokens.
pub fn extract_token_identity(token: &str) -> Option<TokenIdentity> {
    let val = token_payload(token)?;
    let obj = val.as_object()?;
    let field = |k: &str| {
        obj.get(k)
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    };
    let sub = field("sub");
    let ws = field("ws");
    let org = field("org");
    if sub.is_none() && ws.is_none() && org.is_none() {
        return None;
    }
    Some(TokenIdentity { sub, ws, org })
}

/// Key inside `Profile::extra` storing the random CLI login session identifier so
/// mid-command OAuth refreshes stay bound to one `grad login` without changing the SDK struct.
pub const INFERENCE_SESSION_KEY: &str = "oauth_inference_session_id";
pub const OAUTH_SESSION_ID_KEY: &str = "oauth_session_id";

pub(crate) fn has_inference_grant(profile: &Profile) -> bool {
    profile_session_id(profile).is_some_and(|id| {
        profile
            .extra
            .get(INFERENCE_SESSION_KEY)
            .and_then(|v| v.as_str())
            == Some(id)
    })
}

fn profile_session_id(profile: &Profile) -> Option<&str> {
    profile
        .extra
        .get(OAUTH_SESSION_ID_KEY)
        .and_then(|v| v.as_str())
        .and_then(|s| non_empty(Some(s)))
}

static IN_FLIGHT_REFRESH_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
static IN_FLIGHT_REFRESH_NOTIFY: std::sync::LazyLock<tokio::sync::Notify> =
    std::sync::LazyLock::new(tokio::sync::Notify::new);

struct InFlightRefreshGuard;

impl InFlightRefreshGuard {
    fn enter() -> Self {
        IN_FLIGHT_REFRESH_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Self
    }
}

impl Drop for InFlightRefreshGuard {
    fn drop(&mut self) {
        if IN_FLIGHT_REFRESH_COUNT.fetch_sub(1, std::sync::atomic::Ordering::SeqCst) == 1 {
            IN_FLIGHT_REFRESH_NOTIFY.notify_waiters();
        }
    }
}

/// Wait for any in-flight OAuth refresh-and-persist tasks to finish saving rotated
/// credentials to `config.json` before the CLI exits (for example after Ctrl-C).
pub async fn drain_in_flight_refreshes() {
    let _ = tokio::time::timeout(TOKEN_TIMEOUT + Duration::from_secs(2), async {
        loop {
            let notified = IN_FLIGHT_REFRESH_NOTIFY.notified();
            if IN_FLIGHT_REFRESH_COUNT.load(std::sync::atomic::Ordering::SeqCst) == 0 {
                return;
            }
            notified.await;
        }
    })
    .await;
}

/// Captures the server, login session ID, JWT identity, and next proactive refresh time of
/// the OAuth session that started a command so mid-command refreshes stay bound to the
/// original server, user, and workspace and never loop when expiry is unknown or short-lived.
#[derive(Debug)]
pub struct LoginSessionBinding {
    pub base_url: String,
    pub session_id: Option<String>,
    pub request_inference: bool,
    pub(crate) refresh_deadline: Option<Instant>,
    pub(crate) profile_name: String,
    pub identity: Option<TokenIdentity>,
    /// Fallback positive binding for legacy opaque-token profiles that have neither
    /// `oauth_session_id` nor JWT identity claims.
    expected_refresh_token: std::sync::Mutex<Option<String>>,
    proactive_refresh_at: std::sync::Mutex<Option<SystemTime>>,
    disabled: std::sync::atomic::AtomicBool,
    refresh_gate: tokio::sync::Mutex<()>,
}

fn profile_owner(profile: &Profile) -> String {
    config::normalize_base_url(non_empty(profile.base_url.as_deref()).unwrap_or(DEFAULT_BASE_URL))
}

/// Read the bearer and owner from one snapshot. The caller checks the owner
/// against the target already selected by the CLI or SDK.
pub(crate) fn saved_login(
    path: &Path,
    name: &str,
) -> CliResult<Option<(String, LoginSessionBinding)>> {
    let file = ConfigFile::load(path)?;
    let Some(profile) = file.profiles.get(name) else {
        return Ok(None);
    };
    if non_empty(profile.api_key.as_deref()).is_some() {
        return Ok(None);
    }
    let Some(token) = profile
        .access_token
        .as_ref()
        .filter(|t| !t.trim().is_empty())
    else {
        return Ok(None);
    };
    let binding =
        LoginSessionBinding::from_profile(profile_owner(profile), name.to_owned(), profile, token);
    Ok(Some((token.clone(), binding)))
}

pub(crate) fn has_api_key(global: &crate::cli::Global) -> bool {
    global.api_key.is_some()
        || env_non_empty(config::ENV_API_KEY).is_some()
        || env_non_empty(config::ENV_API_KEY_ALT).is_some()
}

impl LoginSessionBinding {
    pub fn from_profile(
        base_url: String,
        profile_name: String,
        profile: &Profile,
        token: &str,
    ) -> Self {
        let refresh_at = non_empty(profile.expires_at.as_deref())
            .and_then(parse_rfc3339)
            .map(|exp| {
                exp.checked_sub(Duration::from_secs(REFRESH_LEEWAY_SECS))
                    .unwrap_or(SystemTime::UNIX_EPOCH)
            });
        Self {
            base_url,
            profile_name,
            refresh_deadline: None,
            request_inference: has_inference_grant(profile),
            session_id: profile_session_id(profile).map(str::to_string),
            identity: extract_token_identity(token),
            expected_refresh_token: std::sync::Mutex::new(
                non_empty(profile.refresh_token.as_deref()).map(str::to_string),
            ),
            proactive_refresh_at: std::sync::Mutex::new(refresh_at),
            disabled: std::sync::atomic::AtomicBool::new(false),
            refresh_gate: tokio::sync::Mutex::new(()),
        }
    }

    fn is_disabled(&self) -> bool {
        self.disabled.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn disable(&self) {
        self.disabled
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.record_expires_at(None);
    }

    fn record_refresh_token(&self, rt: &str) {
        if let Ok(mut guard) = self.expected_refresh_token.lock() {
            *guard = Some(rt.to_string());
        }
    }

    fn matches_session_id(&self, profile: &Profile) -> bool {
        self.session_id.as_deref() == profile_session_id(profile)
    }

    fn matches_token_identity(&self, candidate_token: &str) -> bool {
        match &self.identity {
            Some(expected) => extract_token_identity(candidate_token).as_ref() == Some(expected),
            None => true,
        }
    }

    fn matches_profile(&self, profile: &Profile) -> bool {
        if !self.matches_session_id(profile) {
            return false;
        }
        if let Some(disk_tok) = non_empty(profile.access_token.as_deref()) {
            if !self.matches_token_identity(disk_tok) {
                return false;
            }
        }
        // When neither `oauth_session_id` nor JWT identity claims exist (legacy opaque-token
        // profile), require the on-disk refresh token to still match our session's refresh token
        // so a re-login from an older CLI into another workspace is never adopted.
        if self.session_id.is_none() && self.identity.is_none() {
            let expected = self
                .expected_refresh_token
                .lock()
                .ok()
                .and_then(|g| g.clone());
            let disk_rt = non_empty(profile.refresh_token.as_deref());
            if expected.is_none() || disk_rt != expected.as_deref() {
                return false;
            }
        }
        true
    }

    fn needs_proactive_refresh(&self, now: SystemTime) -> bool {
        let refresh_at = self.proactive_refresh_at.lock().ok().and_then(|g| *g);
        match refresh_at {
            // Only refresh proactively when the scheduled refresh time is known and reached;
            // when expiry is unknown (e.g. token endpoint omitted `expires_in`), reuse the
            // token and fall back to refreshing on 401.
            Some(at) => now >= at,
            None => false,
        }
    }

    fn record_expires_at(&self, expires_at: Option<&str>) {
        let refresh_at = expires_at.and_then(parse_rfc3339).map(|exp| {
            exp.checked_sub(Duration::from_secs(REFRESH_LEEWAY_SECS))
                .unwrap_or(SystemTime::UNIX_EPOCH)
        });
        if let Ok(mut guard) = self.proactive_refresh_at.lock() {
            *guard = refresh_at;
        }
    }

    fn record_lifetime(&self, expires_in: Option<u64>, now: SystemTime) {
        let refresh_at = expires_in.and_then(|secs| {
            if secs == 0 {
                return None;
            }
            // Scale the margin to at most half the token's lifetime so short-lived tokens
            // (<= 60 s) do not immediately re-enter proactive refresh on every request.
            let margin = (secs / 2).min(REFRESH_LEEWAY_SECS);
            Some(now + Duration::from_secs(secs.saturating_sub(margin)))
        });
        if let Ok(mut guard) = self.proactive_refresh_at.lock() {
            *guard = refresh_at;
        }
    }

    fn defer_proactive_refresh(&self, now: SystemTime, delay: Duration) {
        if let Ok(mut guard) = self.proactive_refresh_at.lock() {
            *guard = Some(now + delay);
        }
    }
}

/// Transparently refresh an expiring OAuth profile before making API calls.
///
/// Skips refresh when an explicit `--api-key` or `GRADIATED_API_KEY` / `GRAD_API_KEY`
/// env override is active, when the profile uses an API key, when targeting a different
/// `--base-url`, or when the current access token has more than 60 s remaining.
pub async fn ensure_fresh_token(ctx: &Ctx) -> CliResult<RefreshOutcome> {
    let global = ctx.global.clone();
    let guard = InFlightRefreshGuard::enter();
    let handle = tokio::spawn(async move {
        let _guard = guard;
        ensure_fresh_token_for(&global, None, false, None, None)
            .await
            .map(|(outcome, _)| outcome)
    });
    match handle.await {
        Ok(res) => res,
        Err(e) => Err(CliError::general(
            "oauth_refresh_failed",
            format!("OAuth refresh task panicked: {}", e),
        )),
    }
}

/// Refresh the active OAuth profile's access token if expiring (or unconditionally when `force`
/// is true, e.g. after a 401), bound strictly to `binding` (server, login session ID, and JWT
/// user/workspace/org identity) so a profile re-bound to another server, user, or workspace
/// mid-command never leaks or switches identities.
///
/// Runs the refresh-and-persist step in a tracked detached Tokio task (drained on CLI exit)
/// so cancelling the caller's request future (e.g. Ctrl-C or `tokio::select!`) never discards
/// a rotated single-use refresh token before it reaches `config.json`.
pub async fn refresh_login_token(
    global: crate::cli::Global,
    binding: std::sync::Arc<LoginSessionBinding>,
    force: bool,
    current_token: Option<String>,
) -> CliResult<Option<String>> {
    if binding.is_disabled() {
        return Ok(None);
    }
    if !force && !binding.needs_proactive_refresh(SystemTime::now()) {
        return Ok(None);
    }
    let guard = InFlightRefreshGuard::enter();
    let handle = tokio::spawn(async move {
        let _guard = guard;
        let _gate = binding.refresh_gate.lock().await;
        if binding.is_disabled() {
            return Ok(None);
        }
        if !force && !binding.needs_proactive_refresh(SystemTime::now()) {
            return Ok(None);
        }
        let result = ensure_fresh_token_for(
            &global,
            Some(&binding),
            force,
            current_token.as_deref(),
            None,
        )
        .await;
        match result {
            Ok((RefreshOutcome::Refreshed, token)) => Ok(token),
            Ok((RefreshOutcome::StillValid, token)) => {
                if token.is_some() && token != current_token {
                    Ok(token)
                } else {
                    Ok(None)
                }
            }
            Ok((RefreshOutcome::NotApplicable, _)) => {
                binding.disable();
                Ok(None)
            }
            Err(err) => {
                if matches!(
                    err.code.as_str(),
                    "invalid_grant" | "oauth_missing_token_endpoint"
                ) {
                    binding.disable();
                } else {
                    binding.defer_proactive_refresh(SystemTime::now(), Duration::from_secs(30));
                }
                Err(err)
            }
        }
    });
    match handle.await {
        Ok(res) => res,
        Err(e) => Err(CliError::general(
            "oauth_refresh_task_failed",
            format!("OAuth refresh task panicked: {}", e),
        )),
    }
}

#[derive(Default)]
struct ChatState {
    token: InferenceCache,
    retry_after: Option<Instant>,
    invalid_response: bool,
    disabled: bool,
}

impl ChatState {
    fn failed(&mut self, code: &str) {
        match code {
            "invalid_grant"
            | "invalid_scope"
            | "invalid_target"
            | "oauth_missing_token_endpoint"
            | "inference_login_required" => self.disabled = true,
            // Allow one recovery from a malformed issuer response. An issuer
            // consistently ignoring resource must not rotate on every message.
            "invalid_inference_response" if self.invalid_response => self.disabled = true,
            "invalid_inference_response" => self.invalid_response = true,
            _ => {}
        }
        self.retry_after = Some(Instant::now() + Duration::from_secs(10));
    }
}

fn inference_login_required() -> CliError {
    CliError::general(
        "inference_login_required",
        "Run grad login to authorize inference.",
    )
}

/// A credential for inference only. Training tokens never enter this type.
#[derive(Clone)]
pub enum InferenceAuth {
    Login(std::sync::Arc<InferenceSession>),
    ApiKey(String),
}

impl InferenceAuth {
    pub async fn token(&self) -> CliResult<String> {
        match self {
            Self::Login(session) => session.clone().token().await,
            Self::ApiKey(key) => Ok(key.clone()),
        }
    }
}

/// Chat keeps its separate access token in memory. Only the rotated refresh
/// token is shared with the training profile, under the same cross-process lock.
pub struct InferenceSession {
    global: crate::cli::Global,
    binding: std::sync::Arc<LoginSessionBinding>,
    state: tokio::sync::Mutex<ChatState>,
}

impl InferenceSession {
    pub fn new(global: crate::cli::Global, binding: std::sync::Arc<LoginSessionBinding>) -> Self {
        Self {
            global,
            binding,
            state: Default::default(),
        }
    }

    pub async fn invalidate(&self, rejected: &str) {
        let mut state = self.state.lock().await;
        if state
            .token
            .as_ref()
            .is_some_and(|(_, bearer)| bearer == rejected)
        {
            state.token = None;
        }
    }

    pub async fn token(self: std::sync::Arc<Self>) -> CliResult<String> {
        let guard = InFlightRefreshGuard::enter();
        tokio::spawn(async move {
            let _guard = guard;
            let _gate = self.binding.refresh_gate.lock().await;
            let mut state = self.state.lock().await;
            if self.binding.is_disabled() || state.disabled {
                return Err(inference_login_required());
            }
            if state.retry_after.is_some_and(|at| Instant::now() < at) {
                return Err(CliError::general(
                    "inference_retry_later",
                    "Retry inference in a few seconds.",
                ));
            }
            let result = ensure_fresh_token_for(
                &self.global,
                Some(&self.binding),
                true,
                None,
                Some(&mut state.token),
            )
            .await;
            let error = match result {
                Ok((_, Some(token))) => {
                    state.invalid_response = false;
                    state.retry_after = None;
                    return Ok(token);
                }
                // No bearer may be used while this profile is missing or changed.
                // Recheck the same binding on retry if the profile is restored.
                Ok((_, None)) => return Err(inference_login_required()),
                Err(err) => err,
            };
            state.failed(&error.code);
            if state.disabled {
                Err(inference_login_required())
            } else {
                Err(error)
            }
        })
        .await
        .map_err(|_| CliError::general("oauth_refresh_failed", "Inference refresh interrupted"))?
    }
}

// Fresh tokens have issuer-relative lifetimes. Prefer the issuer's clock
// for both endpoints of the interval, and cache against monotonic time.
// None means unknown lifetime, Some(0) means expired.
fn inference_cache_seconds(token: &str, expires_in: Option<u64>, now: SystemTime) -> Option<u64> {
    let claims = token_payload(token)?;
    let seconds = |name: &str| {
        claims[name]
            .as_f64()
            .filter(|v| *v >= 0.0 && v.fract() == 0.0 && *v <= 9_007_199_254_740_991.0)
            .map(|v| v as u64)
    };
    let issued_at = seconds("iat");
    let local_now = now
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let remaining = seconds("exp").map(|exp| {
        // Without expires_in an issuer may be reusing an older bearer.
        // Do not restart its original lifetime on receipt.
        let start = match (issued_at, expires_in) {
            (Some(iat), Some(_)) => iat,
            (Some(iat), None) => iat.max(local_now),
            _ => local_now,
        };
        exp.saturating_sub(start)
    });
    // If only the local clock contradicts the issuer, limit reuse to a
    // brief interval. A gateway rejection immediately evicts the bearer.
    if issued_at.is_none() && remaining == Some(0) && expires_in.is_some_and(|s| s > 0) {
        return None;
    }
    let ttl = expires_in.into_iter().chain(remaining).min()?.min(600);
    Some(ttl - REFRESH_LEEWAY_SECS.min(ttl / 2))
}

type InferenceCache = Option<(Instant, String)>;

async fn refresh_lock(path: &Path, deadline: Option<Instant>) -> CliResult<config::ConfigLock> {
    let target = path.to_owned();
    let acquire = move || ConfigFile::lock(&target);
    if let Some(deadline) = deadline {
        // Leave time for an entire rotation. A late lock cannot start one.
        let limit = deadline
            .saturating_duration_since(Instant::now())
            .saturating_sub(TOKEN_TIMEOUT);
        return Ok(crate::sdk_credential::wait_for_io(limit, acquire)
            .await
            .map_err(|_| {
                CliError::new(
                    crate::output::EXIT_UNAVAILABLE,
                    "oauth_lock_failed",
                    "Could not acquire the OAuth config lock within the refresh budget.",
                )
            })??);
    }
    Ok(tokio::task::spawn_blocking(acquire).await.map_err(|e| {
        CliError::general(
            "oauth_lock_failed",
            format!("could not acquire OAuth config lock: {e}"),
        )
    })??)
}

async fn ensure_fresh_token_for(
    global: &crate::cli::Global,
    binding: Option<&LoginSessionBinding>,
    force: bool,
    sent_token: Option<&str>,
    inference: Option<&mut InferenceCache>,
) -> CliResult<(RefreshOutcome, Option<String>)> {
    if has_api_key(global) {
        return Ok((RefreshOutcome::NotApplicable, None));
    }

    let Some(path) = ConfigFile::default_path() else {
        return Ok((RefreshOutcome::NotApplicable, None));
    };
    let mut file = ConfigFile::load(&path)?;
    let explicit_profile = global
        .profile
        .as_deref()
        .and_then(|s| non_empty(Some(s)))
        .map(str::to_string)
        .or_else(|| env_non_empty(config::ENV_PROFILE));
    let profile_name = binding
        .map(|b| b.profile_name.clone())
        .or_else(|| explicit_profile.clone())
        .or_else(|| non_empty(file.default_profile.as_deref()).map(str::to_string))
        .unwrap_or_else(|| DEFAULT_PROFILE.to_string());

    let Some(profile) = file.profiles.get(&profile_name).cloned() else {
        return Ok((RefreshOutcome::NotApplicable, None));
    };

    // API-key profiles do not refresh.
    if non_empty(profile.api_key.as_deref()).is_some() {
        return Ok((RefreshOutcome::NotApplicable, None));
    }
    if non_empty(profile.refresh_token.as_deref()).is_none() {
        return Ok((RefreshOutcome::NotApplicable, None));
    };

    // Compute the effective target base_url using the exact same precedence as grad_sdk::config.
    let profile_url = non_empty(profile.base_url.as_deref()).map(str::to_string);
    let effective_base_url = binding.map(|b| b.base_url.clone()).unwrap_or_else(|| {
        config::normalize_base_url(
            &global
                .base_url
                .as_deref()
                .and_then(|s| non_empty(Some(s)))
                .map(str::to_string)
                .or_else(|| {
                    if explicit_profile.is_some() {
                        profile_url.clone()
                    } else {
                        None
                    }
                })
                .or_else(|| env_non_empty(config::ENV_BASE_URL))
                .or_else(|| profile_url.clone())
                .unwrap_or_else(|| DEFAULT_BASE_URL.to_string()),
        )
    });
    if profile_owner(&profile) != effective_base_url {
        return Ok((RefreshOutcome::NotApplicable, None));
    }
    if let Some(b) = binding {
        if !b.matches_profile(&profile) {
            return Ok((RefreshOutcome::NotApplicable, None));
        }
    }

    let now = SystemTime::now();
    // A cached bearer belongs to this login. Recheck the selected profile
    // before every use so logout and profile replacement take effect at once.
    if let Some(Some((until, token))) = inference.as_deref() {
        if Instant::now() < *until {
            return Ok((RefreshOutcome::StillValid, Some(token.clone())));
        }
    }
    let initial_access_token = non_empty(profile.access_token.as_deref()).map(str::to_string);
    if !force && !needs_refresh(&profile, now) {
        if let Some(b) = binding {
            b.record_expires_at(profile.expires_at.as_deref());
        }
        return Ok((RefreshOutcome::StillValid, initial_access_token));
    }
    if force
        && sent_token.is_some()
        && initial_access_token.is_some()
        && initial_access_token.as_deref() != sent_token
        && non_empty(profile.expires_at.as_deref())
            .and_then(parse_rfc3339)
            .is_none_or(|exp| exp > now)
    {
        if let Some(b) = binding {
            b.record_expires_at(profile.expires_at.as_deref());
        }
        return Ok((RefreshOutcome::Refreshed, initial_access_token));
    }

    // Serialize refreshes across processes sharing this config.json via a sibling OS flock.
    let refresh_deadline = binding.and_then(|b| b.refresh_deadline);
    let _lock = refresh_lock(&path, refresh_deadline).await?;

    // Re-read config.json under the lock: another process may already have refreshed, rotated,
    // or re-bound this profile to another server, user, or workspace.
    file = ConfigFile::load(&path)?;
    let Some(profile) = file.profiles.get(&profile_name).cloned() else {
        return Ok((RefreshOutcome::NotApplicable, None));
    };
    if non_empty(profile.api_key.as_deref()).is_some() {
        return Ok((RefreshOutcome::NotApplicable, None));
    }
    if profile_owner(&profile) != effective_base_url {
        return Ok((RefreshOutcome::NotApplicable, None));
    }
    if let Some(b) = binding {
        if !b.matches_profile(&profile) {
            return Ok((RefreshOutcome::NotApplicable, None));
        }
    }
    let Some(refresh_token) = non_empty(profile.refresh_token.as_deref()).map(str::to_string)
    else {
        return Ok((RefreshOutcome::NotApplicable, None));
    };

    let now = SystemTime::now();
    let current_access_token = non_empty(profile.access_token.as_deref()).map(str::to_string);
    if !force && !needs_refresh(&profile, now) {
        if let Some(b) = binding {
            b.record_expires_at(profile.expires_at.as_deref());
        }
        let outcome = if current_access_token != initial_access_token {
            RefreshOutcome::Refreshed
        } else {
            RefreshOutcome::StillValid
        };
        return Ok((outcome, current_access_token));
    }
    // Inference can rotate the refresh token without replacing training access.
    let disk_rotated_usable = force
        && current_access_token.as_deref() != sent_token.or(initial_access_token.as_deref())
        && current_access_token.is_some()
        && non_empty(profile.expires_at.as_deref())
            .and_then(parse_rfc3339)
            .is_none_or(|exp| exp > now);
    if inference.is_none() && disk_rotated_usable {
        if let Some(b) = binding {
            b.record_expires_at(profile.expires_at.as_deref());
        }
        return Ok((RefreshOutcome::Refreshed, current_access_token));
    }

    let Some(token_endpoint) = non_empty(profile.token_endpoint.as_deref()).map(str::to_string)
    else {
        return Err(CliError::new(
            EXIT_AUTH,
            "oauth_missing_token_endpoint",
            "OAuth token expired and profile has no token_endpoint",
        )
        .hint("Session expired or revoked. Run `grad login` to sign in again."));
    };
    let client_id = non_empty(profile.oauth_client_id.as_deref())
        .unwrap_or(DEFAULT_CLIENT_ID)
        .to_string();
    // The issuer can match the original resource identifier byte for byte.
    let saved_resource = profile.oauth_resource.as_deref();
    let resource = if inference.is_some() {
        inference_resource(&effective_base_url, saved_resource)
    } else {
        refresh_resource(&effective_base_url, saved_resource).to_owned()
    };
    let requested = Instant::now();
    // Check under the profile lock. A different process may have used most
    // of the SDK helper's budget while we waited to rotate this session.
    if refresh_deadline
        .is_some_and(|deadline| deadline.saturating_duration_since(requested) < TOKEN_TIMEOUT)
    {
        return Err(CliError::new(
            crate::output::EXIT_UNAVAILABLE,
            "oauth_refresh_failed",
            "Too little time left to refresh the login safely.",
        ));
    }
    let refreshed = refresh_tokens(
        &token_endpoint,
        &refresh_token,
        &client_id,
        &resource,
        refresh_deadline.is_some(),
    )
    .await?;
    let refresh_now = SystemTime::now();
    let new_access_token = refreshed.access_token.clone();
    let new_expires_at = compute_expires_at(refreshed.expires_in);

    // Reload right before writing to avoid clobbering unrelated concurrent profile updates
    // or resurrecting a profile removed/cleared by `grad logout`. Persist rotated credentials
    // before checking identity so a spent single-use refresh token is never discarded on disk.
    file = ConfigFile::load(&path)?;
    let still_same_session = file.profiles.get(&profile_name).is_some_and(|existing| {
        non_empty(existing.api_key.as_deref()).is_none()
            && existing.has_oauth()
            && profile_owner(existing) == effective_base_url
            && binding.is_none_or(|b| b.matches_profile(existing))
    });
    if !still_same_session {
        if let Some(b) = binding {
            b.disable();
        }
        return Ok((RefreshOutcome::NotApplicable, None));
    }

    let mut saved_refresh_token = None;
    if let Some(entry) = file.profiles.get_mut(&profile_name) {
        if inference.is_none() {
            entry.access_token = Some(refreshed.access_token);
            entry.expires_at = new_expires_at;
            if let Some(sc) = non_empty(refreshed.scope.as_deref()) {
                entry.oauth_scope = Some(sc.to_string());
            }
        }
        // Keep existing refresh_token if the server omits one per RFC 6749 §6.
        if let Some(rt) = non_empty(refreshed.refresh_token.as_deref()) {
            entry.refresh_token = Some(rt.to_string());
            saved_refresh_token = Some(rt.to_string());
        }
        file.save(&path)?;
        tighten_config_dir(&path);
    }

    if let Some(b) = binding {
        if let Some(rt) = saved_refresh_token.as_deref() {
            b.record_refresh_token(rt);
        }
        if !b.matches_token_identity(&new_access_token) {
            // Stop further mid-command refreshes on this client rather than switching
            // identities or repeatedly rotating tokens.
            if inference.is_some() {
                return Err(inference_login_required());
            }
            b.disable();
            return Ok((RefreshOutcome::NotApplicable, None));
        }
        if let Some(cache) = inference {
            // Older issuers may ignore the resource parameter. Keep their rotated
            // refresh token, but never send a training token to the chat endpoint.
            let ttl = inference_cache_seconds(&new_access_token, refreshed.expires_in, refresh_now);
            if !is_inference_token(&new_access_token, &resource) || ttl == Some(0) {
                return Err(CliError::general(
                    "invalid_inference_response",
                    "Issuer returned an unusable inference token.",
                ));
            }
            // The product always issues exp, iat and expires_in. Bound reuse
            // for other issuers without rotating on every rapid chat message.
            *cache = Some((
                requested + Duration::from_secs(ttl.unwrap_or(10)),
                new_access_token.clone(),
            ));
        } else {
            b.record_lifetime(refreshed.expires_in, refresh_now);
        }
    }

    Ok((RefreshOutcome::Refreshed, Some(new_access_token)))
}

/// Best-effort RFC 7009 token revocation on `grad logout`.
pub async fn revoke_token(
    revocation_endpoint: &str,
    token: &str,
    token_type_hint: &str,
    client_id: &str,
) -> Result<(), String> {
    let http = build_http(REVOCATION_TIMEOUT);
    let resp = http
        .post(revocation_endpoint)
        .header(reqwest::header::ACCEPT, "application/json")
        .form(&[
            ("token", token),
            ("token_type_hint", token_type_hint),
            ("client_id", client_id),
        ])
        .send()
        .await
        .map_err(|e| format!("could not reach revocation endpoint: {}", e))?;
    if resp.status().is_success() {
        Ok(())
    } else {
        Err(format!(
            "revocation endpoint returned HTTP {}",
            resp.status().as_u16()
        ))
    }
}

/// Format a `SystemTime` as RFC 3339 UTC (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn format_rfc3339_utc(time: SystemTime) -> String {
    let secs = time
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;

    // Howard Hinnant's civil_from_days algorithm.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z", y, m, d, hh, mm, ss)
}

fn is_leap_year(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Parse an RFC 3339 timestamp (`YYYY-MM-DDTHH:MM:SS(.frac)?(Z|±HH:MM)`) into `SystemTime`.
pub fn parse_rfc3339(s: &str) -> Option<SystemTime> {
    let s = s.trim();
    if s.len() < 20 {
        return None;
    }
    let bytes = s.as_bytes();
    if bytes[4] != b'-'
        || bytes[7] != b'-'
        || !matches!(bytes[10], b'T' | b't' | b' ')
        || bytes[13] != b':'
        || bytes[16] != b':'
    {
        return None;
    }
    let year: i64 = s[0..4].parse().ok()?;
    let month: u32 = s[5..7].parse().ok()?;
    let day: u32 = s[8..10].parse().ok()?;
    let hour: i64 = s[11..13].parse().ok()?;
    let minute: i64 = s[14..16].parse().ok()?;
    let second: i64 = s[17..19].parse().ok()?;

    if !(1..=12).contains(&month)
        || day == 0
        || day > days_in_month(year, month)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&minute)
        || !(0..=60).contains(&second)
    {
        return None;
    }

    let mut rest = &s[19..];
    if let Some(after_dot) = rest.strip_prefix('.') {
        let digits = after_dot.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits == 0 {
            return None;
        }
        rest = &after_dot[digits..];
    }

    let offset_secs: i64 = if rest == "Z" || rest == "z" {
        0
    } else if rest.len() == 6 && rest.as_bytes()[3] == b':' {
        let sign = match rest.as_bytes()[0] {
            b'+' => 1i64,
            b'-' => -1i64,
            _ => return None,
        };
        let oh: i64 = rest[1..3].parse().ok()?;
        let om: i64 = rest[4..6].parse().ok()?;
        if !(0..=23).contains(&oh) || !(0..=59).contains(&om) {
            return None;
        }
        sign * (oh * 3600 + om * 60)
    } else {
        return None;
    };

    // Howard Hinnant's days_from_civil algorithm.
    let m = month as i64;
    let d = day as i64;
    let y = if m <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    let local_secs = days * 86_400 + hour * 3600 + minute * 60 + second;
    let utc_secs = local_secs - offset_secs;
    Some(UNIX_EPOCH + Duration::from_secs(u64::try_from(utc_secs).ok()?))
}

/// Human-readable expiry status for `grad config show` and `grad doctor`.
pub fn expiry_summary(profile: &Profile, now: SystemTime) -> String {
    let has_refresh = non_empty(profile.refresh_token.as_deref()).is_some();
    match non_empty(profile.expires_at.as_deref()) {
        None => {
            if has_refresh {
                "unknown (will refresh automatically)".into()
            } else {
                "unknown".into()
            }
        }
        Some(ts) => match parse_rfc3339(ts) {
            None => format!("{} (unparseable; will refresh)", ts),
            Some(exp) if exp <= now => {
                if has_refresh {
                    format!("{} (expired; will refresh automatically)", ts)
                } else {
                    format!("{} (expired; run `grad login`)", ts)
                }
            }
            Some(exp) => {
                let rem = exp.duration_since(now).unwrap_or_default().as_secs();
                if rem < 60 {
                    format!("{} (expires in {}s)", ts, rem)
                } else if rem < 3600 {
                    format!("{} (valid for {}m)", ts, rem / 60)
                } else {
                    format!("{} (valid for {}h {}m)", ts, rem / 3600, (rem % 3600) / 60)
                }
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(unix, windows))]
    #[tokio::test]
    async fn sdk_lock_wait_reserves_the_rotation_budget() {
        let home = tempfile::tempdir().unwrap();
        let path = home.path().join("config.json");
        let held = ConfigFile::lock(&path).unwrap();
        let deadline = Instant::now() + TOKEN_TIMEOUT + Duration::from_millis(50);
        let result =
            tokio::time::timeout(Duration::from_secs(2), refresh_lock(&path, Some(deadline))).await;
        drop(held);
        let error = result.unwrap().unwrap_err();
        assert_eq!(error.code, "oauth_lock_failed");
        assert_eq!(error.exit, crate::output::EXIT_UNAVAILABLE);
        let deadline = Instant::now() + TOKEN_TIMEOUT + Duration::from_secs(2);
        assert!(refresh_lock(&path, Some(deadline)).await.is_ok());
    }

    fn meta(auth: bool, device: bool, scopes: Option<&[&str]>) -> OAuthMetadata {
        OAuthMetadata {
            issuer: Some("https://api.gradiated.com".into()),
            authorization_endpoint: auth
                .then(|| "https://api.gradiated.com/oauth/authorize".into()),
            token_endpoint: "https://api.gradiated.com/oauth/token".into(),
            registration_endpoint: Some("https://api.gradiated.com/oauth/register".into()),
            revocation_endpoint: Some("https://api.gradiated.com/oauth/revoke".into()),
            device_authorization_endpoint: device
                .then(|| "https://api.gradiated.com/oauth/device".into()),
            scopes_supported: scopes.map(|s| s.iter().map(|v| (*v).to_string()).collect()),
            grant_types_supported: None,
        }
    }

    #[test]
    fn rfc3339_roundtrip_and_parsing() {
        assert_eq!(format_rfc3339_utc(UNIX_EPOCH), "1970-01-01T00:00:00Z");
        let t = parse_rfc3339("2026-11-30T20:15:30Z").unwrap();
        assert_eq!(format_rfc3339_utc(t), "2026-11-30T20:15:30Z");

        // Leap day 2024-02-29 is valid; 2025-02-29 is not.
        let leap = parse_rfc3339("2024-02-29T12:00:00.123Z").unwrap();
        assert_eq!(format_rfc3339_utc(leap), "2024-02-29T12:00:00Z");
        assert!(parse_rfc3339("2025-02-29T12:00:00Z").is_none());

        // Timezone offsets adjust to UTC properly.
        let plus = parse_rfc3339("2026-11-30T22:15:30+02:00").unwrap();
        assert_eq!(format_rfc3339_utc(plus), "2026-11-30T20:15:30Z");
        let minus = parse_rfc3339("2026-11-30T15:15:30-05:00").unwrap();
        assert_eq!(format_rfc3339_utc(minus), "2026-11-30T20:15:30Z");

        // Reject malformed timestamps.
        assert!(parse_rfc3339("not-a-timestamp").is_none());
        assert!(parse_rfc3339("2026-13-01T00:00:00Z").is_none());
        assert!(parse_rfc3339("2026-11-30T25:00:00Z").is_none());
    }

    #[test]
    fn refresh_normalizes_legacy_profiles_only_once() {
        let server = "https://training.example/TeamA";
        let saved = Some(" HTTPS://training.example/TeamA/v1/ ");
        assert_eq!(
            refresh_resource(server, saved),
            "HTTPS://training.example/TeamA"
        );
        assert_eq!(
            inference_resource(server, saved),
            "HTTPS://training.example/TeamA/inference"
        );
        let granted = config::normalize_base_url("https://training.example/TeamA/v1/v1");
        assert_eq!(refresh_resource(&granted, Some(&granted)), granted);
        assert_eq!(refresh_resource(server, Some("  ")), server);
    }

    #[test]
    fn refresh_preserves_independent_issuer_resources() {
        let server = "https://training.example/TeamA";
        for saved in [
            "https://issuer.example/TeamA/",
            "https://issuer.example/TeamA/v1",
            "https://issuer.example/TeamA/v1/",
            "https://training.example/Other/v1",
        ] {
            assert_eq!(refresh_resource(server, Some(saved)), saved);
            assert_eq!(
                inference_resource(server, Some(saved)),
                format!("{saved}/inference")
            );
        }
    }

    #[test]
    fn inference_keeps_the_device_grant_separator() {
        let server = "https://training.example/TeamA";
        let saved = "HTTPS://training.example/TeamA/";
        assert_eq!(
            refresh_resource(server, Some(saved)),
            "HTTPS://training.example/TeamA"
        );
        assert_eq!(
            inference_resource(server, Some(saved)),
            "HTTPS://training.example/TeamA/inference"
        );
        let granted = config::normalize_base_url("https://training.example/TeamA//v1");
        assert_eq!(
            inference_resource(&granted, None),
            "https://training.example/TeamA//inference"
        );
        assert_eq!(
            inference_resource(&granted, Some(saved)),
            "HTTPS://training.example/TeamA//inference"
        );
        assert_eq!(
            refresh_resource(&granted, Some("HTTPS://training.example/TeamA/v1/")),
            "HTTPS://training.example/TeamA"
        );
        assert_eq!(
            inference_resource(&granted, Some("HTTPS://training.example/TeamA/v1/")),
            "HTTPS://training.example/TeamA//inference"
        );
        for independent in [
            "https://issuer.example/TeamA/",
            "https://training.example/teama/",
        ] {
            assert_eq!(
                inference_resource(&granted, Some(independent)),
                format!("{independent}/inference")
            );
        }
    }

    #[tokio::test]
    async fn inference_rotates_only_the_refresh_token() {
        // Isolate the profile environment from parallel CLI tests.
        if std::env::var_os("GRAD_TEST_CHAT_CHILD").is_none() {
            let home = tempfile::tempdir().unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "oauth::tests::inference_rotates_only_the_refresh_token",
                ])
                .env("GRAD_TEST_CHAT_CHILD", home.path())
                .env("XDG_CONFIG_HOME", home.path())
                .env_remove(config::ENV_API_KEY)
                .env_remove(config::ENV_API_KEY_ALT)
                .env_remove(config::ENV_PROFILE)
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let profile = Profile {
            base_url: Some(format!("{base}//v1")),
            oauth_resource: Some(format!("{}/", base.replace("http:", "HtTp:"))),
            token_endpoint: Some(format!("{base}/token")),
            access_token: Some("training".into()),
            refresh_token: Some("rotation0".into()),
            oauth_scope: Some("training".into()),
            expires_at: Some("2099-01-01T00:00:00Z".into()),
            ..Default::default()
        };
        let path = ConfigFile::default_path().unwrap();
        assert!(path.starts_with(std::env::var_os("GRAD_TEST_CHAT_CHILD").unwrap()));
        assert!(!path.exists());
        let mut file = ConfigFile::default();
        file.profiles
            .insert(DEFAULT_PROFILE.into(), profile.clone());
        // A different terminal can change the default without replacing this login.
        file.default_profile = Some("other".into());
        file.profiles.insert("other".into(), Profile::default());
        file.save(&path).unwrap();
        let login = std::sync::Arc::new(InferenceSession::new(
            Default::default(),
            LoginSessionBinding::from_profile(
                config::normalize_base_url(profile.base_url.as_deref().unwrap()),
                DEFAULT_PROFILE.into(),
                &profile,
                "training",
            )
            .into(),
        ));
        let server = tokio::spawn(async move {
            use tokio::io::{AsyncBufReadExt, BufReader};
            for n in 0..5 {
                let (socket, _) = listener.accept().await.unwrap();
                let mut stream = BufReader::new(socket);
                let mut size = 0;
                loop {
                    let mut line = String::new();
                    assert!(stream.read_line(&mut line).await.unwrap() > 0);
                    if line.trim().is_empty() {
                        break;
                    }
                    if let Some(v) = line.to_lowercase().strip_prefix("content-length:") {
                        size = v.trim().parse().unwrap();
                    }
                }
                let mut body = vec![0; size];
                stream.read_exact(&mut body).await.unwrap();
                let form: std::collections::HashMap<_, _> =
                    url::form_urlencoded::parse(&body).collect();
                // The device flow appended /inference to the original grant,
                // including the slash left after stripping /v1.
                let resource = if n == 4 {
                    format!("{base}/")
                } else {
                    format!("{base}//inference")
                };
                assert_eq!(form["resource"], resource.replace("http:", "HtTp:"));
                assert_eq!(form["refresh_token"], format!("rotation{n}"));
                let payload = json!({"aud": resource, "scope": if n == 1 || n == 4 {"training"} else {"inference"}});
                let token = format!(
                    "grada_h.{}.sig{n}",
                    URL_SAFE_NO_PAD.encode(payload.to_string())
                );
                assert!(!is_inference_token(&token, &base));
                let response = json!({
                    "access_token": token,
                    "expires_in": 600,
                    "refresh_token": format!("rotation{}", n+1),
                    "scope": "inference"
                })
                .to_string();
                stream
                    .write_all(
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{response}",
                            response.len()
                        )
                        .as_bytes(),
                    )
                    .await
                    .unwrap();
            }
        });
        assert!(login.clone().token().await.unwrap().ends_with(".sig0"));
        assert!(login.clone().token().await.unwrap().ends_with(".sig0"));
        login.invalidate("older-token").await;
        let rejected = login.clone().token().await.unwrap();
        assert!(rejected.ends_with(".sig0"));
        login.invalidate(&rejected).await;
        // A bad issuer response must not permanently disable chat or training.
        assert!(login.clone().token().await.is_err());
        assert!(!login.binding.is_disabled());
        assert_eq!(
            login.clone().token().await.unwrap_err().code,
            "inference_retry_later"
        );
        login.state.lock().await.retry_after = None;
        assert!(login.clone().token().await.unwrap().ends_with(".sig2"));
        login.state.lock().await.token.as_mut().unwrap().0 = Instant::now();
        assert!(login.clone().token().await.unwrap().ends_with(".sig3"));
        let saved = ConfigFile::load(&path).unwrap();
        let mut expected = profile;
        expected.refresh_token = Some("rotation4".into());
        assert_eq!(saved.profiles[DEFAULT_PROFILE], expected);
        // The original training client must accept the rotated opaque
        // profile, then replace the rejected training token on a forced refresh.
        let renewed = refresh_login_token(
            Default::default(),
            login.binding.clone(),
            true,
            Some("training".into()),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(renewed.ends_with(".sig4"));
        ConfigFile::default().save(&path).unwrap();
        assert_eq!(
            login.clone().token().await.unwrap_err().code,
            "inference_login_required"
        );
        assert!(!login.binding.is_disabled());
        login.binding.disable();
        assert_eq!(
            login.token().await.unwrap_err().code,
            "inference_login_required"
        );
        server.await.unwrap();
    }

    #[test]
    fn inference_accepts_only_the_requested_audience_and_scales_renewal() {
        let jwt = |aud: serde_json::Value| {
            format!(
                "h.{}.s",
                URL_SAFE_NO_PAD.encode(
                    json!({
                        "scope": "inference", "aud": aud, "exp": 90
                    })
                    .to_string()
                )
            )
        };
        let saved = "HTTPS://training.example/TeamA/inference";
        let canonical = "https://training.example/TeamA/inference";
        assert!(is_inference_token(&jwt(json!(saved)), saved));
        assert!(is_inference_token(&jwt(json!([canonical])), saved));
        for other in [
            "https://training.example/teama/inference",
            "https://other.example/TeamA/inference",
            "http://training.example/TeamA/inference",
            "https://training.example/TeamA/inference/",
        ] {
            assert!(!is_inference_token(&jwt(json!(other)), saved));
        }
        let single = jwt(json!(["chat"]));
        assert!(is_inference_token(&single, "chat"));
        assert!(!is_inference_token(
            &jwt(json!(["chat", "training"])),
            "chat"
        ));
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(30);
        assert_eq!(inference_cache_seconds(&single, None, now), Some(30));
        assert_eq!(inference_cache_seconds(&single, Some(600), now), Some(30));
        assert_eq!(
            inference_cache_seconds(&single, None, now + Duration::from_secs(61)),
            Some(0)
        );
        assert_eq!(inference_cache_seconds(&single, Some(10), now), Some(5));
        let jwt = |claims: &str| format!("h.{}.s", URL_SAFE_NO_PAD.encode(claims));
        let issued = jwt(r#"{"iat":30.0,"exp":150.0}"#);
        assert_eq!(
            inference_cache_seconds(&issued, None, now + Duration::from_secs(110)),
            Some(5)
        );
        let fast_clock = now + Duration::from_secs(600);
        assert_eq!(
            inference_cache_seconds(&single, Some(600), fast_clock),
            None
        );
        assert_eq!(
            inference_cache_seconds(&issued, Some(600), fast_clock),
            Some(60)
        );
        assert_eq!(
            inference_cache_seconds(&issued, Some(90), fast_clock),
            Some(45)
        );
        assert_eq!(inference_cache_seconds(&jwt("{}"), None, now), None);
        assert_eq!(inference_cache_seconds(&jwt("{}"), Some(0), now), Some(0));
    }

    #[test]
    fn chat_refresh_failures_are_bounded_and_isolated() {
        let mut state = ChatState::default();
        state.failed("oauth_refresh_failed");
        assert!(!state.disabled && state.retry_after.is_some());
        state.failed("invalid_inference_response");
        assert!(!state.disabled);
        state.failed("invalid_inference_response");
        assert!(state.disabled);
        for code in [
            "invalid_grant",
            "invalid_target",
            "invalid_scope",
            "inference_login_required",
        ] {
            let mut state = ChatState::default();
            state.failed(code);
            assert!(state.disabled);
        }
    }

    #[test]
    fn scope_selection_rules() {
        assert_eq!(
            resolve_scope(Some("custom:read"), &meta(true, true, Some(&["training"]))),
            "custom:read"
        );
        assert_eq!(
            resolve_scope(
                None,
                &meta(true, true, Some(&["training", "offline_access"]))
            ),
            "training offline_access"
        );
        assert_eq!(
            resolve_scope(None, &meta(true, true, Some(&["training"]))),
            "training"
        );
        assert_eq!(
            resolve_scope(None, &meta(true, true, None)),
            "training offline_access"
        );
    }

    #[test]
    fn flow_selection_rules() {
        let base_args = LoginArgs {
            api_key_stdin: false,
            no_verify: false,
            oauth: false,
            device: false,
            no_browser: false,
            scope: None,
            client_id: None,
        };
        let both = meta(true, true, None);
        let auth_only = meta(true, false, None);
        let device_only = meta(false, true, None);

        // Device Code first whenever offered (grad-cli is device-only on Cloud),
        // opening the browser on a desktop.
        assert_eq!(
            select_flow(&base_args, &both, false).unwrap(),
            OAuthFlow::DeviceCode { open_browser: true }
        );
        assert_eq!(
            select_flow(&base_args, &both, true).unwrap(),
            OAuthFlow::DeviceCode {
                open_browser: false
            }
        );
        // An explicit --client-id keeps PKCE on a desktop when the server offers it.
        let with_client = LoginArgs {
            client_id: Some("my-pkce-client".into()),
            ..LoginArgs {
                api_key_stdin: false,
                no_verify: false,
                oauth: false,
                device: false,
                no_browser: false,
                scope: None,
                client_id: None,
            }
        };
        assert_eq!(
            select_flow(&with_client, &both, false).unwrap(),
            OAuthFlow::PkceLoopback { open_browser: true }
        );
        assert_eq!(
            select_flow(&base_args, &auth_only, true).unwrap(),
            OAuthFlow::PkceLoopback { open_browser: true }
        );
        // --no-browser uses Device Code if available, else PKCE without browser launch.
        let no_browser = LoginArgs {
            no_browser: true,
            ..LoginArgs {
                api_key_stdin: false,
                no_verify: false,
                oauth: false,
                device: false,
                no_browser: false,
                scope: None,
                client_id: None,
            }
        };
        assert_eq!(
            select_flow(&no_browser, &both, false).unwrap(),
            OAuthFlow::DeviceCode {
                open_browser: false
            }
        );
        assert_eq!(
            select_flow(&no_browser, &auth_only, false).unwrap(),
            OAuthFlow::PkceLoopback {
                open_browser: false
            }
        );
        // --device forces Device Code or errors when unsupported.
        let force_device = LoginArgs {
            device: true,
            api_key_stdin: false,
            no_verify: false,
            oauth: false,
            no_browser: false,
            scope: None,
            client_id: None,
        };
        assert_eq!(
            select_flow(&force_device, &device_only, false).unwrap(),
            OAuthFlow::DeviceCode { open_browser: true }
        );
        assert!(select_flow(&force_device, &auth_only, false).is_err());
    }

    #[test]
    fn pkce_challenge_matches_rfc7636_test_vector() {
        // RFC 7636 Appendix B test vector.
        let verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
        assert_eq!(
            pkce_challenge(verifier),
            "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
        );
        assert!(constant_time_eq("abc123", "abc123"));
        assert!(!constant_time_eq("abc123", "abc124"));
        assert!(!constant_time_eq("abc123", "abc1234"));
    }

    #[test]
    fn needs_refresh_checks_60s_leeway() {
        let now = parse_rfc3339("2026-11-30T20:00:00Z").unwrap();
        let mut p = Profile {
            access_token: Some("tok".into()),
            expires_at: Some("2026-11-30T20:05:00Z".into()),
            ..Default::default()
        };
        assert!(!needs_refresh(&p, now));

        p.expires_at = Some("2026-11-30T20:00:59Z".into());
        assert!(needs_refresh(&p, now));

        p.expires_at = Some("2026-11-30T19:59:00Z".into());
        assert!(needs_refresh(&p, now));

        p.expires_at = Some("garbage".into());
        assert!(needs_refresh(&p, now));

        p.expires_at = Some("2026-11-30T20:05:00Z".into());
        p.access_token = None;
        assert!(needs_refresh(&p, now));
    }

    #[tokio::test]
    async fn callback_rejects_state_mismatch_and_ignores_favicon() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            await_pkce_callback(listener, "expected_state_123", Duration::from_secs(5)).await
        });

        let http = build_http(Duration::from_secs(5));
        // /favicon.ico is ignored (404) while listener keeps waiting.
        let fav = http
            .get(format!("http://127.0.0.1:{}/favicon.ico", port))
            .send()
            .await
            .unwrap();
        assert_eq!(fav.status(), reqwest::StatusCode::NOT_FOUND);
        assert_eq!(fav.headers().get("cache-control").unwrap(), "no-store");

        // Wrong state fails immediately with 400 + EXIT_AUTH.
        let bad = http
            .get(format!(
                "http://127.0.0.1:{}/callback?code=abc&state=wrong_state",
                port
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(bad.status(), reqwest::StatusCode::BAD_REQUEST);
        assert_eq!(bad.headers().get("cache-control").unwrap(), "no-store");
        let err = server.await.unwrap().unwrap_err();
        assert_eq!(err.exit, EXIT_AUTH);
        assert_eq!(err.code, "oauth_state_mismatch");
    }

    #[tokio::test]
    async fn callback_accepts_matching_state() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            await_pkce_callback(listener, "good_state_xyz", Duration::from_secs(5)).await
        });

        let http = build_http(Duration::from_secs(5));
        let ok = http
            .get(format!(
                "http://127.0.0.1:{}/callback?code=auth_code_99&state=good_state_xyz",
                port
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(ok.status(), reqwest::StatusCode::OK);
        assert_eq!(ok.headers().get("cache-control").unwrap(), "no-store");
        let html = ok.text().await.unwrap();
        assert!(html.contains("Signed in to grad"), "{html}");
        let code = server.await.unwrap().unwrap();
        assert_eq!(code, "auth_code_99");
    }

    #[test]
    fn login_session_binding_checks_identity_session_and_unknown_expiry() {
        let make_jwt = |sub: &str, ws: &str, org: &str| {
            let hdr = URL_SAFE_NO_PAD.encode(br#"{"alg":"ES256"}"#);
            let payload = URL_SAFE_NO_PAD.encode(
                serde_json::json!({ "sub": sub, "ws": ws, "org": org })
                    .to_string()
                    .as_bytes(),
            );
            format!("grada_{hdr}.{payload}.sig")
        };

        let tok_a = make_jwt("user_1", "ws_a", "org_1");
        let tok_a_rotated = make_jwt("user_1", "ws_a", "org_1");
        let tok_b = make_jwt("user_1", "ws_b", "org_1");

        let mut profile_a = Profile {
            base_url: Some("https://api.example".into()),
            access_token: Some(tok_a.clone()),
            expires_at: None, // unknown expiry
            ..Default::default()
        };
        profile_a.extra.insert(
            OAUTH_SESSION_ID_KEY.to_string(),
            serde_json::Value::String("sess_1".into()),
        );
        let binding = LoginSessionBinding::from_profile(
            "https://api.example".into(),
            DEFAULT_PROFILE.into(),
            &profile_a,
            &tok_a,
        );
        // Unknown expiry must NOT trigger proactive refresh on every request.
        assert!(!binding.needs_proactive_refresh(SystemTime::now()));
        assert!(binding.matches_token_identity(&tok_a_rotated));
        assert!(!binding.matches_token_identity(&tok_b));

        // Same session + same workspace/user identity passes.
        assert!(binding.matches_profile(&profile_a));

        // Different workspace JWT fails even with the same session ID.
        let mut diff_ws = profile_a.clone();
        diff_ws.access_token = Some(tok_b);
        assert!(!binding.matches_profile(&diff_ws));

        // Re-login with a new session ID fails even with the same workspace JWT.
        let mut diff_sess = profile_a.clone();
        diff_sess.extra.insert(
            OAUTH_SESSION_ID_KEY.to_string(),
            serde_json::Value::String("sess_2".into()),
        );
        assert!(!binding.matches_profile(&diff_sess));

        // Short-lived tokens (<= 60 s) scale the refresh margin so they do not refresh immediately.
        let now = SystemTime::now();
        binding.record_lifetime(Some(30), now);
        assert!(!binding.needs_proactive_refresh(now));
        assert!(binding.needs_proactive_refresh(now + Duration::from_secs(16)));

        // Recording a near-expiry time enables proactive refresh; clearing back to None disables it.
        binding.record_expires_at(Some("2020-01-01T00:00:00Z"));
        assert!(binding.needs_proactive_refresh(SystemTime::now()));
        binding.record_expires_at(None);
        assert!(!binding.needs_proactive_refresh(SystemTime::now()));

        // Legacy opaque-token profile without session_id requires the refresh token to match.
        let legacy = Profile {
            base_url: Some("https://api.example".into()),
            access_token: Some("grada_opaque_a".into()),
            refresh_token: Some("gradr_legacy_a".into()),
            ..Default::default()
        };
        let legacy_binding = LoginSessionBinding::from_profile(
            "https://api.example".into(),
            DEFAULT_PROFILE.into(),
            &legacy,
            "grada_opaque_a",
        );
        assert!(legacy_binding.matches_profile(&legacy));
        let mut legacy_relogged = legacy.clone();
        legacy_relogged.access_token = Some("grada_opaque_b".into());
        legacy_relogged.refresh_token = Some("gradr_legacy_b".into());
        assert!(!legacy_binding.matches_profile(&legacy_relogged));
    }
}
