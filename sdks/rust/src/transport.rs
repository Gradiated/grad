//! HTTP transport: auth, retries with backoff, redirect policy, timeouts and
//! problem+json error mapping.
//!
//! - Idempotent requests (GET/HEAD/PUT/DELETE, and every POST, which carries one
//!   `Idempotency-Key` across its retries to avoid duplicate work) are
//!   retried on 408, 429, 500, 502, 503, 504, timeouts and
//!   connection errors; a keyed POST also on 409 with `Retry-After` (the first
//!   attempt still running). Unkeyed POSTs (internal worker endpoints) only on
//!   429 and on connection failures where the request never left the client.
//!   A 429 `queue_limit` (the workspace's queued-jobs cap) is never retried:
//!   it returns `Error::QueueLimit` at once.
//! - A replay of `POST /v1/runs` returns the existing run in its current state.
//!   Its status may have changed since the first attempt.
//! - `Retry-After` (seconds or an HTTP date) and `Retry-After-Ms` are honoured; one above 60 s returns the error at once.
//! - Redirects are followed by hand: only same-origin GET/HEAD redirects are
//!   followed, so a bearer token never reaches another origin and a POST is
//!   never silently turned into a GET.
//! - JSON calls have a total per-request timeout; streaming downloads and SSE
//!   only have connect and read-idle timeouts.

use reqwest::header::{HeaderMap, HeaderValue, ACCEPT, AUTHORIZATION, CONTENT_TYPE, LOCATION};
use reqwest::{Method, StatusCode, Url};
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, LazyLock, RwLock};
use std::time::{Duration, Instant, SystemTime};

use crate::error::{ApiErrorBody, Error, Result};
use crate::util;

const MAX_REDIRECTS: usize = 5;
const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);

fn allows_login_redirect(path: &str) -> bool {
    static RULES: LazyLock<Vec<(bool, regex_lite::Regex)>> = LazyLock::new(|| {
        crate::generated::LOGIN_REDIRECTS
            .iter()
            .map(|&(allow, pattern)| {
                (
                    allow,
                    regex_lite::Regex::new(pattern).expect("generated redirect pattern"),
                )
            })
            .collect()
    });
    RULES
        .iter()
        .find(|(_, pattern)| pattern.is_match(path))
        .is_some_and(|(allow, _)| *allow)
}

/// Request body.
pub(crate) enum Body {
    None,
    Json(Value),
    /// Stream a file from disk (re-opened on every attempt).
    File {
        path: PathBuf,
        len: u64,
    },
}

/// Per-request timeout policy.
#[derive(Clone, Copy)]
pub(crate) enum Deadline {
    /// The client's default total timeout.
    Default,
    /// No total timeout (streaming); connect and read-idle timeouts still apply.
    Streaming,
}

/// One logical API request.
pub(crate) struct Req {
    pub method: Method,
    /// Path relative to the base URL (`/v1/...`), or an absolute URL when `absolute`.
    pub path: String,
    pub absolute: bool,
    pub query: Vec<(String, String)>,
    pub body: Body,
    pub accept: Option<&'static str>,
    pub headers: Vec<(String, String)>,
    pub deadline: Deadline,
    /// Send the bearer token (never for presigned upload URLs).
    pub auth: bool,
    /// `Idempotency-Key` sent with every attempt of this request.
    pub idempotency_key: Option<String>,
    /// Resend once, at once, if writing the request failed on a connection the server had closed
    /// (see [`lost_while_writing`]) and this instant hasn't passed.
    pub retry_lost_until: Option<Instant>,
}

impl Req {
    pub fn new(method: Method, path: impl Into<String>) -> Self {
        Req {
            method,
            path: path.into(),
            absolute: false,
            query: Vec::new(),
            body: Body::None,
            accept: Some("application/json"),
            headers: Vec::new(),
            deadline: Deadline::Default,
            auth: true,
            idempotency_key: None,
            retry_lost_until: None,
        }
    }

    pub fn get(path: impl Into<String>) -> Self {
        Self::new(Method::GET, path)
    }

    /// A POST with a fresh UUIDv4 `Idempotency-Key`, so it retries like a GET.
    pub fn post(path: impl Into<String>) -> Self {
        Req {
            idempotency_key: Some(crate::util::new_idempotency_key()),
            ..Self::new(Method::POST, path)
        }
    }

    /// Use the caller's `Idempotency-Key` (to retry a call across processes) when given.
    pub fn key(mut self, key: Option<&str>) -> Self {
        if let Some(k) = key {
            self.idempotency_key = Some(k.to_string());
        }
        self
    }

    fn retry_safe(&self) -> bool {
        self.idempotency_key.is_some() || idempotent(&self.method)
    }

    /// Resend once, immediately, when writing the request failed because the server had already
    /// closed or reset the connection (an idle keep-alive connection it timed out as the request
    /// went out), while `deadline` hasn't passed. For deployed models' inference calls.
    pub fn retry_lost_connection(mut self, deadline: Instant) -> Self {
        self.retry_lost_until = Some(deadline);
        self
    }

    pub fn json(mut self, body: Value) -> Self {
        self.body = Body::Json(body);
        self
    }

    pub fn query(mut self, q: Vec<(String, String)>) -> Self {
        self.query.extend(q);
        self
    }

    pub fn param(mut self, k: &str, v: impl ToString) -> Self {
        self.query.push((k.to_string(), v.to_string()));
        self
    }

    pub fn opt_param<T: ToString>(self, k: &str, v: Option<T>) -> Self {
        match v {
            Some(v) => self.param(k, v),
            None => self,
        }
    }
}

pub(crate) type TokenRefreshFuture = Pin<Box<dyn Future<Output = Result<Option<String>>> + Send>>;

pub(crate) type TokenRefreshFn = dyn Fn(bool, Option<String>) -> TokenRefreshFuture + Send + Sync;

/// Async callback used by the CLI to refresh an expiring OAuth login token
/// before requests or after a 401. Arguments are `(force, current_token)`.
#[derive(Clone)]
pub(crate) struct TokenRefresher {
    pub refresh: Arc<TokenRefreshFn>,
    pub reject_sdk_grant: Option<Arc<TokenRejectFn>>,
}

type TokenRejectFn = dyn Fn(&str) + Send + Sync;

impl std::fmt::Debug for TokenRefresher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TokenRefresher(..)")
    }
}

/// Transport settings.
#[derive(Clone)]
pub(crate) struct Transport {
    pub http: reqwest::Client,
    pub base: Option<Url>,
    pub base_url: String,
    pub api_key: Option<String>,
    /// Shared live OAuth access token for CLI sessions; updated in place when refreshed.
    pub live_token: Option<Arc<RwLock<String>>>,
    /// True when `api_key` came from `ClientBuilder::cli_login_token` (bound to one server).
    pub is_login_token: bool,
    /// Optional OAuth refresher for long-running CLI commands.
    pub token_refresher: Option<TokenRefresher>,
    pub timeout: Duration,
    pub max_retries: u32,
    /// A final poll may invalidate a rejected grant but cannot replay the request.
    pub allow_login_replay: bool,
    pub retry_base: Duration,
    /// Configuration error surfaced on the first request (from `Client::new()`).
    pub deferred: Option<String>,
    /// Extra hint appended to 401 errors (why no key was sent).
    pub auth_hint: Option<String>,
    /// The caller passed an empty key on purpose (a server without authentication).
    pub no_auth: bool,
}

/// Whether `err` is writing the request failing on a connection the server had already closed or
/// reset (a broken pipe, or a reset while writing): the server can't have read the request, so
/// resending it is safe. Not a connect error or a timeout, and not a server that read the request
/// and closed without answering (`IncompleteMessage`, or a reset while reading the answer): it may
/// have acted on it.
///
/// hyper-util already resends, by itself, a request whose pooled connection was seen closed before
/// the request was written (`retry_canceled_requests`). hyper has no public predicate for a write
/// failure: it reports one as its `BodyWrite` kind, displayed as "error writing a body to
/// connection" (head and body alike), with the io error as its cause.
pub(crate) fn lost_while_writing(err: &reqwest::Error) -> bool {
    use std::error::Error as _;
    if err.is_connect() || err.is_timeout() {
        return false;
    }
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = source {
        if let Some(h) = e.downcast_ref::<hyper::Error>() {
            if !h.to_string().starts_with("error writing") {
                return false;
            }
            let mut cause = h.source();
            while let Some(c) = cause {
                if let Some(io) = c.downcast_ref::<std::io::Error>() {
                    return matches!(
                        io.kind(),
                        std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset
                    );
                }
                cause = c.source();
            }
            return false;
        }
        source = e.source();
    }
    false
}

/// How long an idle pooled connection is kept for a self-hosted server: below grad-server's
/// (Node) 5 s keep-alive, so a pooled connection is never reused just as the server closes it.
pub(crate) const POOL_IDLE_SELF_HOSTED: Duration = Duration::from_secs(4);

/// How long an idle pooled connection is kept for Gradiated Cloud: below the most common
/// client-side NAT idle timeout (Azure's 4 min) and well under the public load balancer's 660 s
/// idle timeout, so calls a few minutes apart reuse a warm connection instead of paying a new
/// TCP and TLS handshake.
pub(crate) const POOL_IDLE_CLOUD: Duration = Duration::from_secs(235);

/// The idle keep-alive for connections to `base_url`.
pub(crate) fn pool_idle_timeout(base_url: &str) -> Duration {
    match Url::parse(base_url) {
        Ok(url) if url.host_str() == Some("api.gradiated.com") => POOL_IDLE_CLOUD,
        _ => POOL_IDLE_SELF_HOSTED,
    }
}

pub(crate) fn build_http(
    connect_timeout: Duration,
    read_timeout: Duration,
    pool_idle: Duration,
) -> reqwest::Client {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(connect_timeout)
        .read_timeout(read_timeout)
        .pool_idle_timeout(pool_idle)
        .user_agent(concat!("grad-sdk-rust/", env!("CARGO_PKG_VERSION")))
        .build()
        .expect("reqwest client with rustls builds")
}

fn idempotent(m: &Method) -> bool {
    matches!(
        *m,
        Method::GET | Method::HEAD | Method::PUT | Method::DELETE
    )
}

fn retryable_status(req: &Req, s: StatusCode, retry_after: Option<Duration>) -> bool {
    match s.as_u16() {
        429 => true,
        408 | 500 | 502 | 503 | 504 => req.retry_safe(),
        // The first attempt with this key is still running server-side.
        409 => req.idempotency_key.is_some() && retry_after.is_some(),
        _ => false,
    }
}

fn same_origin(a: &Url, b: &Url) -> bool {
    a.scheme() == b.scheme()
        && a.host_str() == b.host_str()
        && a.port_or_known_default() == b.port_or_known_default()
}

/// Human cause of a transport error, innermost first ("Connection refused (os error 111)").
fn cause_of(err: &reqwest::Error) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut src: Option<&(dyn std::error::Error + 'static)> = std::error::Error::source(err);
    while let Some(s) = src {
        let msg = s.to_string();
        if !msg.is_empty() && !parts.iter().any(|p| p.contains(&msg)) {
            parts.push(msg);
        }
        src = s.source();
    }
    // The innermost cause is the most specific ("Connection refused (os error 111)",
    // "failed to lookup address information: ..."); hyper's wrappers add nothing.
    match parts.pop() {
        Some(inner) => {
            let outer = parts
                .iter()
                .find(|p| p.contains("dns error") || p.contains("invalid peer certificate"));
            match outer {
                Some(o) if !o.contains(&inner) => format!("{}: {}", o, inner),
                _ => inner,
            }
        }
        None => err.to_string(),
    }
}

impl Transport {
    pub fn current_token(&self) -> Option<String> {
        if let Some(live) = &self.live_token {
            if let Ok(guard) = live.read() {
                if !guard.is_empty() {
                    return Some(guard.clone());
                }
            }
        }
        self.api_key.clone()
    }

    fn set_live_token(&self, token: String) {
        if let Some(live) = &self.live_token {
            if let Ok(mut guard) = live.write() {
                *guard = token;
            }
        }
    }

    pub(crate) fn require_workspace_key(&self) -> Result<()> {
        if self
            .token_refresher
            .as_ref()
            .is_some_and(|r| r.reject_sdk_grant.is_some())
        {
            return Err(Error::Config(
                "Inference and workspace operations require a workspace API key. Set GRADIATED_API_KEY.".into(),
            ));
        }
        Ok(())
    }

    fn check_grant_destination(&self, req: &Req, url: &Url, redirected: bool) -> Result<()> {
        if !req.auth || req.absolute || self.token_refresher.is_none() {
            return Ok(());
        }
        // The root includes the separator used to construct the request URL.
        let Some(root) = self.base.as_ref() else {
            return self.require_workspace_key();
        };
        let route = url.path().strip_prefix(root.path());
        if route.is_none_or(|path| {
            path.starts_with("api/")
                || path.starts_with("v1/systemone")
                || (redirected && !allows_login_redirect(path))
        }) {
            self.require_workspace_key()?;
        }
        Ok(())
    }

    pub fn url_for(&self, req: &Req) -> Result<Url> {
        if let Some(msg) = &self.deferred {
            return Err(Error::Config(msg.clone()));
        }
        if req.auth
            && !req.absolute
            && self.current_token().is_none()
            && self.token_refresher.is_none()
            && !self.no_auth
            && !crate::config::is_loopback(&self.base_url)
        {
            let mut msg = crate::config::missing_key_message(&self.base_url);
            if let Some(h) = &self.auth_hint {
                msg.push_str(&format!(" ({})", h));
            }
            return Err(Error::Config(msg));
        }
        if req.absolute {
            return Url::parse(&req.path).map_err(|e| Error::Decode {
                method: req.method.to_string(),
                url: req.path.clone(),
                message: format!("server returned an invalid URL: {}", e),
            });
        }
        let base = self
            .base
            .as_ref()
            .ok_or_else(|| Error::Config(format!("invalid base URL '{}'", self.base_url)))?;
        let joined = format!("{}{}", self.base_url, req.path);
        let mut url = Url::parse(&joined)
            .map_err(|e| Error::Config(format!("cannot build URL from '{}': {}", joined, e)))?;
        if url.origin() != base.origin() {
            return Err(Error::InvalidInput(format!(
                "path '{}' escapes the base URL",
                req.path
            )));
        }
        if !req.query.is_empty() {
            let mut pairs = url.query_pairs_mut();
            for (k, v) in &req.query {
                pairs.append_pair(k, v);
            }
        }
        self.check_grant_destination(req, &url, false)?;
        Ok(url)
    }

    /// `req`'s URL as errors show it.
    pub(crate) fn shown_url(&self, req: &Req) -> String {
        match self.url_for(req) {
            Ok(url) => Self::display_url(&url),
            Err(_) => req.path.clone(),
        }
    }

    fn display_url(url: &Url) -> String {
        let mut u = url.clone();
        // Presigned URLs carry their credentials in the query string.
        if u.query()
            .is_some_and(|q| q.contains("sig=") || q.contains("Signature") || q.contains("X-Amz-"))
        {
            u.set_query(Some("<redacted>"));
        }
        u.to_string()
    }

    async fn build(
        &self,
        req: &Req,
        url: &Url,
        method: &Method,
        sent_token: Option<&str>,
    ) -> Result<reqwest::RequestBuilder> {
        let mut rb = self.http.request(method.clone(), url.clone());
        if let Some(key) = sent_token {
            let mut v = HeaderValue::from_str(&format!("Bearer {}", key)).map_err(|_| {
                Error::Config(
                    "API key contains characters that are not valid in an HTTP header".into(),
                )
            })?;
            v.set_sensitive(true);
            rb = rb.header(AUTHORIZATION, v);
        }
        if let Some(accept) = req.accept {
            rb = rb.header(ACCEPT, accept);
        }
        for (k, v) in &req.headers {
            rb = rb.header(k.as_str(), v.as_str());
        }
        if let Some(key) = &req.idempotency_key {
            rb = rb.header("Idempotency-Key", key.as_str());
        }
        if let Deadline::Default = req.deadline {
            rb = rb.timeout(self.timeout);
        }
        match &req.body {
            Body::None => {}
            Body::Json(v) => {
                rb = rb.header(CONTENT_TYPE, "application/json").json(v);
            }
            Body::File { path, len } => {
                let file = tokio::fs::File::open(path)
                    .await
                    .map_err(|e| Error::io(path, e))?;
                let stream = tokio_util::io::ReaderStream::with_capacity(file, 256 * 1024);
                // Presigned upload tickets already include a signed `content-length` header.
                // `RequestBuilder::header` appends rather than replaces, and duplicate
                // `content-length` headers fail AWS S3 SigV4 verification (SignatureDoesNotMatch).
                if !req
                    .headers
                    .iter()
                    .any(|(k, _)| k.eq_ignore_ascii_case("content-length"))
                {
                    rb = rb.header(reqwest::header::CONTENT_LENGTH, len.to_string());
                }
                rb = rb.body(reqwest::Body::wrap_stream(stream));
            }
        }
        Ok(rb)
    }

    fn map_transport(&self, err: reqwest::Error, method: &Method, url: &Url) -> Error {
        let shown = Self::display_url(url);
        if err.is_timeout() {
            let after = match () {
                _ if err.is_connect() => None,
                _ => Some(self.timeout),
            };
            return Error::Timeout {
                method: method.to_string(),
                url: shown,
                after,
            };
        }
        if err.is_decode() || err.is_body() {
            return Error::Decode {
                method: method.to_string(),
                url: shown,
                message: cause_of(&err),
            };
        }
        let mut cause = cause_of(&err);
        if err.is_connect() {
            let host = url.host_str().unwrap_or("");
            if matches!(host, "127.0.0.1" | "localhost" | "::1" | "[::1]") {
                cause.push_str(". Is grad-server running? Start it with `grad --profile local ui --no-open`, or point GRADIATED_BASE_URL / --base-url at your server");
            } else {
                cause.push_str(
                    ". Check the base URL (GRADIATED_BASE_URL / --base-url) and your network",
                );
            }
        }
        Error::Connection {
            method: method.to_string(),
            url: shown,
            cause,
        }
    }

    async fn problem(&self, resp: reqwest::Response, req: &Req, url: &Url) -> Error {
        let method = &req.method;
        let status = resp.status().as_u16();
        let headers = resp.headers().clone();
        let header_rid = headers
            .get("x-request-id")
            .or_else(|| headers.get("x-typesafe-request-id"))
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let retry_after = parse_retry_after(&headers);
        let text = resp.text().await.unwrap_or_default();
        let parsed: Option<Value> = serde_json::from_str(&text).ok();
        let obj = parsed.as_ref().and_then(Value::as_object);
        // Gradiated Cloud's inference gateway answers OpenAI-style {"error": {"code", "message"}}.
        let nested = obj
            .filter(|o| !o.contains_key("detail"))
            .and_then(|o| o.get("error"))
            .and_then(Value::as_object);
        let field = |k: &str| {
            obj.and_then(|o| o.get(k))
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| {
                    let nested_key = match k {
                        "detail" => "message",
                        "code" => "code",
                        _ => return None,
                    };
                    nested
                        .and_then(|n| n.get(nested_key))
                        .and_then(Value::as_str)
                        .filter(|v| !v.is_empty())
                        .map(str::to_string)
                })
        };
        let reason = StatusCode::from_u16(status)
            .ok()
            .and_then(|s| s.canonical_reason())
            .unwrap_or("error");
        let s3_xml = parse_s3_xml_error(&text);
        let external_storage = !req.auth
            && (s3_xml.is_some()
                || (obj.is_none()
                    && (req.absolute || self.base.as_ref().is_some_and(|b| !same_origin(b, url)))));
        let mut detail = if let Some((s3_code, s3_msg)) = &s3_xml {
            match s3_msg {
                Some(m) => format!("{}: {}", s3_code, m),
                None => s3_code.clone(),
            }
        } else {
            field("detail")
                .or_else(|| obj.and_then(extract_fallback_json_detail))
                .or_else(|| parse_html_error_summary(&text))
                .unwrap_or_else(|| {
                    let t = text.trim();
                    if t.is_empty() || obj.is_some() {
                        reason.to_string()
                    } else {
                        t.chars().take(500).collect()
                    }
                })
        };
        if status == 401 && req.auth {
            if self.current_token().is_none() {
                detail.push_str(" No API key was sent: set GRADIATED_API_KEY, pass --api-key, or run `grad login`.");
            }
            if let Some(h) = &self.auth_hint {
                detail.push_str(&format!(" Note: {}.", h));
            }
        }
        let mut code = if external_storage {
            if *method == Method::PUT {
                "storage_upload_failed".into()
            } else {
                "storage_error".into()
            }
        } else {
            field("code")
                .or_else(|| obj.and_then(extract_fallback_json_code))
                .unwrap_or_else(|| format!("http_{}", status))
        };
        if is_cloud_bare_404(status, obj, url) {
            code = "cloud_training_unavailable".into();
            detail = crate::error::CLOUD_TRAINING_UNAVAILABLE.into();
        } else if let Some(hint) = code_hint(&code) {
            if !detail.contains(hint) {
                detail.push(' ');
                detail.push_str(hint);
            }
        }
        let title = if external_storage {
            "Storage error".to_string()
        } else {
            field("title").unwrap_or_else(|| reason.to_string())
        };
        let body = ApiErrorBody {
            status,
            code,
            title,
            detail,
            request_id: field("request_id").or(header_rid),
            errors: obj.and_then(|o| o.get("errors")).cloned(),
            method: method.to_string(),
            url: Self::display_url(url),
            retry_after,
            problem: obj.map(|o| Value::Object(o.clone())),
        };
        Error::from_status(body)
    }

    // A concurrent request can update the live CLI token between selection
    // and dispatch. Always send the bearer chosen for this attempt.
    async fn request_token(&self, replay: Option<String>) -> Result<Option<String>> {
        if replay.is_some() {
            return Ok(replay);
        }
        if let Some(refresher) = &self.token_refresher {
            match (refresher.refresh)(false, self.current_token()).await {
                Ok(Some(fresh)) => {
                    self.set_live_token(fresh.clone());
                    return Ok(Some(fresh));
                }
                Err(error) if self.api_key.is_none() => return Err(error),
                _ => (),
            }
        }
        Ok(self.current_token())
    }

    /// Send with retries and the redirect policy; returns a 2xx response.
    pub async fn send(&self, req: &Req) -> Result<reqwest::Response> {
        let mut url = self.url_for(req)?;
        let method = req.method.clone();
        let mut attempt: u32 = 0;
        let mut redirects = 0usize;
        let mut resent_lost = false;
        let mut refreshed_after_401 = false;
        let mut replay_token = None;
        loop {
            let sent_token = if req.auth && !req.absolute {
                self.request_token(replay_token.take()).await?
            } else {
                None
            };
            let rb = self
                .build(req, &url, &method, sent_token.as_deref())
                .await?;
            let outcome = rb.send().await;
            let wait = match outcome {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        return Ok(resp);
                    }
                    if status == StatusCode::UNAUTHORIZED {
                        if let (Some(reject), Some(token)) = (
                            self.token_refresher
                                .as_ref()
                                .and_then(|r| r.reject_sdk_grant.as_ref()),
                            sent_token.as_deref(),
                        ) {
                            reject(token);
                        }
                    }
                    if status == StatusCode::UNAUTHORIZED
                        && req.auth
                        && !req.absolute
                        && !refreshed_after_401
                    {
                        if let Some(refresher) = &self.token_refresher {
                            if !self.allow_login_replay {
                                // Only a renewable bearer could benefit from replay.
                                // A rejected fallback key remains an authentication error.
                                if sent_token.is_some()
                                    && (self.is_login_token || sent_token != self.api_key)
                                {
                                    return Err(Error::LoginUnavailable);
                                }
                                return Err(self.problem(resp, req, &url).await);
                            }
                            refreshed_after_401 = true;
                            match (refresher.refresh)(true, sent_token.clone()).await {
                                Ok(Some(fresh))
                                    if Some(fresh.as_str()) != sent_token.as_deref() =>
                                {
                                    self.set_live_token(fresh.clone());
                                    replay_token = Some(fresh);
                                    continue;
                                }
                                Err(error) if self.api_key.is_none() => return Err(error),
                                _ => (),
                            }
                        }
                    }
                    if status.is_redirection() {
                        let target = resp
                            .headers()
                            .get(LOCATION)
                            .and_then(|v| v.to_str().ok())
                            .and_then(|loc| url.join(loc).ok());
                        let Some(target) = target else {
                            return Err(self.problem(resp, req, &url).await);
                        };
                        let refuse = |reason: &str| Error::Redirect {
                            method: method.to_string(),
                            from: Self::display_url(&url),
                            to: Self::display_url(&target),
                            reason: reason.to_string(),
                        };
                        if !matches!(method, Method::GET | Method::HEAD) {
                            return Err(refuse("only GET and HEAD requests follow redirects"));
                        }
                        if !same_origin(&url, &target) {
                            return Err(refuse("cross-origin redirect; credentials are never sent to another origin"));
                        }
                        redirects += 1;
                        if redirects > MAX_REDIRECTS {
                            return Err(refuse("too many redirects"));
                        }
                        self.check_grant_destination(req, &target, true)?;
                        url = target;
                        continue;
                    }
                    let err = self.problem(resp, req, &url).await;
                    let ra = err.api().and_then(|b| b.retry_after);
                    // 429 queue_limit is the workspace's queued-jobs cap, not rate limiting.
                    let capped = matches!(err, Error::QueueLimit(_));
                    // A Retry-After longer than a call should block returns the error at once.
                    let too_long = ra.is_some_and(|d| d > MAX_RETRY_AFTER);
                    if !capped
                        && !too_long
                        && attempt < self.max_retries
                        && retryable_status(req, status, ra)
                    {
                        Some(ra)
                    } else {
                        return Err(err);
                    }
                }
                Err(e) => {
                    if !resent_lost
                        && req
                            .retry_lost_until
                            .is_some_and(|until| Instant::now() < until)
                        && lost_while_writing(&e)
                    {
                        resent_lost = true;
                        continue;
                    }
                    let never_sent = e.is_connect();
                    let retry = attempt < self.max_retries
                        && (never_sent || (req.retry_safe() && (e.is_timeout() || e.is_request())));
                    if retry {
                        Some(None)
                    } else {
                        return Err(self.map_transport(e, &method, &url));
                    }
                }
            };
            let delay = wait
                .flatten()
                .unwrap_or_else(|| util::backoff(attempt, self.retry_base, Duration::from_secs(8)));
            tokio::time::sleep(delay).await;
            attempt += 1;
        }
    }

    /// Send and decode a JSON response body (body-read failures of idempotent
    /// requests are retried like transport errors).
    ///
    /// Intentionally ignores the response `Content-Type` so presigned S3
    /// `result_url` spills served as `application/octet-stream` (or without a
    /// `Content-Type` header) always decode as JSON.
    pub async fn json<T: DeserializeOwned>(&self, req: Req) -> Result<T> {
        self.json_with_metadata(req, |_| ())
            .await
            .map(|(body, ())| body)
    }

    /// Return metadata from the same attempt as the successfully read body.
    pub(crate) async fn json_with_metadata<T: DeserializeOwned, M>(
        &self,
        req: Req,
        metadata: impl Fn(&HeaderMap) -> M,
    ) -> Result<(T, M)> {
        let method = req.method.clone();
        let mut attempt = 0u32;
        let (status, url, bytes, meta) = loop {
            let resp = self.send(&req).await?;
            let url = Self::display_url(resp.url());
            let status = resp.status();
            let meta = metadata(resp.headers());
            match resp.bytes().await {
                Ok(b) => break (status, url, b, meta),
                Err(e) => {
                    let err = if e.is_timeout() {
                        Error::Timeout {
                            method: method.to_string(),
                            url: url.clone(),
                            after: Some(self.timeout),
                        }
                    } else {
                        Error::Connection {
                            method: method.to_string(),
                            url: url.clone(),
                            cause: format!("the response body was cut off: {}", cause_of(&e)),
                        }
                    };
                    if req.retry_safe() && attempt < self.max_retries {
                        tokio::time::sleep(util::backoff(
                            attempt,
                            self.retry_base,
                            Duration::from_secs(8),
                        ))
                        .await;
                        attempt += 1;
                        continue;
                    }
                    return Err(err);
                }
            }
        };
        let stripped = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(&bytes);
        let slice: &[u8] = if stripped.iter().all(|b| b.is_ascii_whitespace())
            || status == StatusCode::NO_CONTENT
        {
            b"{}"
        } else {
            stripped
        };
        let body = serde_json::from_slice(slice).map_err(|e| Error::Decode {
            method: method.to_string(),
            url,
            message: format!(
                "{} (body starts with {:?})",
                e,
                String::from_utf8_lossy(&bytes[..bytes.len().min(120)])
            ),
        })?;
        Ok((body, meta))
    }
}

fn parse_retry_after(h: &HeaderMap) -> Option<Duration> {
    retry_after_at(h, SystemTime::now())
}

/// `Retry-After-Ms`, else `Retry-After` in seconds or as an HTTP date (a
/// proxy's), as the other SDKs read them.
fn retry_after_at(h: &HeaderMap, now: SystemTime) -> Option<Duration> {
    let header = |name: &str| Some(h.get(name)?.to_str().ok()?.trim().to_string());
    let seconds = |v: &str| v.parse::<f64>().ok().filter(|s| s.is_finite() && *s >= 0.0);
    if let Some(ms) = header("retry-after-ms").as_deref().and_then(seconds) {
        return Some(Duration::from_secs_f64(ms / 1000.0));
    }
    let v = header("retry-after")?;
    if let Some(s) = seconds(&v) {
        return Some(Duration::from_secs_f64(s));
    }
    let at = util::parse_http_date(&v)?;
    Some(at.duration_since(now).unwrap_or(Duration::ZERO))
}

/// Actionable hint for known error codes when the server detail does not already carry it.
fn code_hint(code: &str) -> Option<&'static str> {
    match code {
        "checkpoint_expired" => Some("Checkpoint expired; pass a longer ttl_s or call checkpoints.update(id, ttl_s=None) to keep it permanent."),
        "uncalibrated_model" => Some("Pass an explicit learning rate, e.g. AdamW::new(3e-5)."),
        "unsupported_modality" => Some("Use a multimodal model such as 'qwen/qwen3.5-2b' (vision) or 'google/gemma-4-e2b-it' (vision + audio)."),
        "sample_only_trainer" => Some("This session was opened in mode='sample'; open a training session with client.trainers().create(...) to run training ops."),
        _ => None,
    }
}

/// Extract a human-readable detail from non-RFC-7807 JSON error bodies
/// (OAuth `error_description`, generic `message`/`msg`/`reason`/`error`, or FastAPI `detail` list).
fn extract_fallback_json_detail(obj: &serde_json::Map<String, Value>) -> Option<String> {
    for key in ["error_description", "message", "msg", "reason"] {
        if let Some(s) = obj
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Some(s.to_string());
        }
    }
    if let Some(s) = obj
        .get("error")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(s.to_string());
    }
    if let Some(list) = obj.get("detail").and_then(Value::as_array) {
        let items: Vec<String> = list
            .iter()
            .take(5)
            .filter_map(|item| {
                if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    return Some(s.to_string());
                }
                let m = item.as_object()?;
                let msg = m
                    .get("msg")
                    .or_else(|| m.get("message"))
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())?;
                let loc = m
                    .get("loc")
                    .or_else(|| m.get("path"))
                    .and_then(Value::as_array)
                    .map(|parts| {
                        parts
                            .iter()
                            .map(|p| match p {
                                Value::String(s) => s.clone(),
                                other => other.to_string(),
                            })
                            .collect::<Vec<_>>()
                            .join(".")
                    })
                    .filter(|s| !s.is_empty());
                Some(match loc {
                    Some(l) => format!("{}: {}", l, msg),
                    None => msg.to_string(),
                })
            })
            .collect();
        if !items.is_empty() {
            return Some(items.join("; "));
        }
    }
    None
}

/// Extract a machine-readable code from OAuth-style `{"error": "invalid_grant"}` bodies.
fn extract_fallback_json_code(obj: &serde_json::Map<String, Value>) -> Option<String> {
    let err = obj.get("error")?.as_str()?.trim();
    if !err.is_empty()
        && err.len() <= 64
        && err
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        Some(err.to_string())
    } else {
        None
    }
}

/// Extract a concise summary from an HTML error page (e.g. nginx/ALB/Cloudflare 502/504).
fn parse_html_error_summary(body: &str) -> Option<String> {
    let trimmed = body.trim();
    let lower = trimmed.to_ascii_lowercase();
    if !(lower.starts_with("<!doctype html")
        || lower.starts_with("<html")
        || lower.contains("<head"))
    {
        return None;
    }
    for tag in ["title", "h1"] {
        let open = format!("<{}", tag);
        let close = format!("</{}>", tag);
        if let Some(start_tag) = lower.find(&open) {
            let after_open = lower[start_tag..].find('>')? + start_tag + 1;
            if let Some(rel_end) = lower[after_open..].find(&close) {
                let raw = trimmed[after_open..after_open + rel_end].trim();
                let collapsed: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
                if !collapsed.is_empty() {
                    return Some(collapsed);
                }
            }
        }
    }
    None
}

/// Extract `<Code>` and `<Message>` from an S3-compatible XML error body.
fn parse_s3_xml_error(body: &str) -> Option<(String, Option<String>)> {
    let trimmed = body.trim();
    if !trimmed.contains("<Error") || !trimmed.contains("<Code>") {
        return None;
    }
    let tag = |name: &str| -> Option<String> {
        let open = format!("<{}>", name);
        let close = format!("</{}>", name);
        let start = trimmed.find(&open)? + open.len();
        let end = trimmed[start..].find(&close)?;
        let value = trimmed[start..start + end].trim();
        (!value.is_empty()).then(|| value.to_string())
    };
    let code = tag("Code")?;
    let message = tag("Message");
    Some((code, message))
}

/// Gradiated Cloud doesn't route grad's `/v1` API yet: its bare 404 (no problem `code`) means
/// Cloud training isn't available, not that a resource is missing.
fn is_cloud_bare_404(
    status: u16,
    problem: Option<&serde_json::Map<String, Value>>,
    url: &Url,
) -> bool {
    status == 404
        && !problem.is_some_and(|o| o.contains_key("code"))
        && url.host_str() == Some("api.gradiated.com")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_grants_are_never_sent_to_workspace_or_inference_routes() {
        let mut client = crate::Client::builder()
            .base_url("https://training.example")
            .api_key("")
            .build()
            .unwrap();
        client.transport.token_refresher = Some(TokenRefresher {
            refresh: Arc::new(|_, _| panic!("must not renew")),
            reject_sdk_grant: Some(Arc::new(|_| panic!("must not evict"))),
        });
        for path in ["/api/v1/credentials/current", "/v1/systemone"] {
            let err = client
                .t()
                .url_for(&Req::new(Method::POST, path))
                .unwrap_err();
            assert!(err.to_string().contains("GRADIATED_API_KEY"));
        }
        assert!(client
            .t()
            .url_for(&Req::new(Method::GET, "/v1/runs"))
            .is_ok());
    }

    #[test]
    fn login_redirects_match_training_reads_under_the_normalized_root() {
        let mut client = crate::Client::builder()
            .base_url("https://training.example/team/.")
            .api_key("")
            .build()
            .unwrap();
        client.transport.token_refresher = Some(TokenRefresher {
            refresh: Arc::new(|_, _| panic!("must not renew")),
            reject_sdk_grant: Some(Arc::new(|_| panic!("must not evict"))),
        });
        let req = Req::get("/v1/base-models");
        let url = client.t().url_for(&req).unwrap();
        assert_eq!(url.path(), "/team/v1/base-models");
        for (path, allowed) in [
            ("/team/v1/runs", true),
            ("/team/v1/runs/run-1/metrics", true),
            ("/team/v1/keys", false),
            ("/team/v1/deployments/identity", false),
            ("/team/v1/runs/plan", false),
            ("/team/v1/evals/plan", false),
            ("/team/v1/trainers/t1/ops/wait", false),
            ("/team/v1/artifacts/model@latest", true),
            ("/team/v1/artifacts/model%40latest", true),
            ("/team/v1/artifacts/a%2Fb%40latest", false),
            ("/team/v1/runs/plan-1", true),
            ("/team/v1/trainers/t1/ops/wait-1", true),
            ("/team/v1/runs/x/unlisted", false),
            ("/team/v1/runs/a%2Fb", false),
            ("/team-other/v1/runs", false),
        ] {
            let target = url.join(path).unwrap();
            assert_eq!(
                client
                    .t()
                    .check_grant_destination(&req, &target, true)
                    .is_ok(),
                allowed,
                "{path}"
            );
        }
    }

    #[tokio::test]
    async fn replay_keeps_its_bearer_when_another_request_publishes_an_older_grant() {
        let client = crate::Client::builder()
            .base_url("https://training.example")
            .cli_login_token("grada_old")
            .cli_login_token_refresher(|_, _| async { Ok(Some("grada_old".into())) })
            .build()
            .unwrap();
        let transport = client.t();
        let replay = "grada_new".to_owned();
        transport.set_live_token(replay.clone());
        // A delayed proactive refresh finishes before the replay is built.
        transport.request_token(None).await.unwrap();
        assert_eq!(transport.current_token().as_deref(), Some("grada_old"));
        assert_eq!(
            transport
                .request_token(Some(replay))
                .await
                .unwrap()
                .as_deref(),
            Some("grada_new")
        );
    }

    #[test]
    fn a_bare_404_from_cloud_means_cloud_training_is_unavailable() {
        let cloud = Url::parse("https://api.gradiated.com/v1/datasets").unwrap();
        let other = Url::parse("https://grad.example.com/v1/datasets").unwrap();
        let problem = serde_json::json!({"code": "dataset_not_found"});
        assert!(is_cloud_bare_404(404, None, &cloud));
        assert!(!is_cloud_bare_404(404, problem.as_object(), &cloud));
        assert!(!is_cloud_bare_404(404, None, &other));
        assert!(!is_cloud_bare_404(502, None, &cloud));
    }

    #[test]
    fn actionable_code_hints_cover_known_codes() {
        assert!(code_hint("checkpoint_expired")
            .unwrap()
            .contains("ttl_s=None"));
        assert!(code_hint("uncalibrated_model").unwrap().contains("3e-5"));
        assert!(code_hint("unsupported_modality")
            .unwrap()
            .contains("qwen/qwen3.5-2b"));
        assert!(code_hint("sample_only_trainer")
            .unwrap()
            .contains("trainers().create"));
        assert!(code_hint("unknown_code").is_none());
    }

    #[test]
    fn retry_rules_follow_the_contract() {
        let get = Req::get("/v1/runs");
        let keyed = Req::post("/v1/runs");
        let mut unkeyed = Req::post("/v1/raw");
        unkeyed.idempotency_key = None;
        let hint = Some(Duration::from_secs(1));
        assert!(retryable_status(
            &get,
            StatusCode::SERVICE_UNAVAILABLE,
            None
        ));
        assert!(retryable_status(
            &Req::new(Method::DELETE, "/x"),
            StatusCode::BAD_GATEWAY,
            None
        ));
        assert!(retryable_status(
            &keyed,
            StatusCode::SERVICE_UNAVAILABLE,
            None
        ));
        assert!(!retryable_status(
            &unkeyed,
            StatusCode::SERVICE_UNAVAILABLE,
            None
        ));
        assert!(retryable_status(
            &unkeyed,
            StatusCode::TOO_MANY_REQUESTS,
            None
        ));
        assert!(retryable_status(&keyed, StatusCode::CONFLICT, hint));
        assert!(!retryable_status(&keyed, StatusCode::CONFLICT, None));
        assert!(!retryable_status(&get, StatusCode::CONFLICT, hint));
        assert!(!retryable_status(&get, StatusCode::NOT_FOUND, None));
    }

    #[test]
    fn posts_carry_one_uuid_v4_key() {
        let a = Req::post("/v1/runs").idempotency_key.unwrap();
        let b = Req::post("/v1/runs").idempotency_key.unwrap();
        assert_ne!(a, b);
        assert_eq!(a.len(), 36);
        assert_eq!(&a[14..15], "4");
        assert!(matches!(&a[19..20], "8" | "9" | "a" | "b"));
        assert!(Req::get("/v1/runs").idempotency_key.is_none());
        let mine = Req::post("/v1/runs").key(Some("mine")).idempotency_key;
        assert_eq!(mine.as_deref(), Some("mine"));
        assert_ne!(
            Req::post("/v1/runs").key(None).idempotency_key.as_deref(),
            Some("mine")
        );
    }

    #[test]
    fn origins_compare_scheme_host_and_port() {
        let a = Url::parse("http://h:8787/a").unwrap();
        assert!(same_origin(&a, &Url::parse("http://h:8787/b").unwrap()));
        assert!(!same_origin(&a, &Url::parse("https://h:8787/b").unwrap()));
        assert!(!same_origin(
            &a,
            &Url::parse("http://other:8787/b").unwrap()
        ));
        assert!(same_origin(
            &Url::parse("https://h/a").unwrap(),
            &Url::parse("https://h:443/b").unwrap()
        ));
    }

    #[test]
    fn presigned_queries_are_redacted() {
        let u = Url::parse("http://h/blobs/x?exp=1&sig=abc").unwrap();
        assert!(!Transport::display_url(&u).contains("abc"));
        let plain = Url::parse("http://h/v1/runs?limit=5").unwrap();
        assert!(Transport::display_url(&plain).contains("limit=5"));
    }

    #[test]
    fn retry_after_seconds() {
        let mut h = HeaderMap::new();
        h.insert("retry-after", HeaderValue::from_static("2"));
        assert_eq!(parse_retry_after(&h), Some(Duration::from_secs(2)));
        h.insert("retry-after", HeaderValue::from_static("soon"));
        assert_eq!(parse_retry_after(&h), None);

        // An HTTP date (a proxy's), relative to now; a past one is no wait.
        let now = SystemTime::UNIX_EPOCH + Duration::from_secs(1_445_412_470);
        h.insert(
            "retry-after",
            HeaderValue::from_static("Wed, 21 Oct 2015 07:28:00 GMT"),
        );
        assert_eq!(retry_after_at(&h, now), Some(Duration::from_secs(10)));
        let later = now + Duration::from_secs(60);
        assert_eq!(retry_after_at(&h, later), Some(Duration::ZERO));

        // Retry-After-Ms wins.
        h.insert("retry-after-ms", HeaderValue::from_static("250"));
        assert_eq!(retry_after_at(&h, now), Some(Duration::from_millis(250)));
    }

    #[test]
    fn fallback_error_parsing_extracts_structured_messages_and_html_titles() {
        let oauth = serde_json::json!({
            "error": "invalid_grant",
            "error_description": "The subject token has expired."
        });
        assert_eq!(
            extract_fallback_json_detail(oauth.as_object().unwrap()).as_deref(),
            Some("The subject token has expired.")
        );
        assert_eq!(
            extract_fallback_json_code(oauth.as_object().unwrap()).as_deref(),
            Some("invalid_grant")
        );

        let generic = serde_json::json!({"message": "Upstream overloaded"});
        assert_eq!(
            extract_fallback_json_detail(generic.as_object().unwrap()).as_deref(),
            Some("Upstream overloaded")
        );

        let fastapi = serde_json::json!({
            "detail": [{"loc": ["body", "model"], "msg": "field required"}]
        });
        assert_eq!(
            extract_fallback_json_detail(fastapi.as_object().unwrap()).as_deref(),
            Some("body.model: field required")
        );

        let html = "<!DOCTYPE html><html><head><title>502 Bad Gateway</title></head><body><h1>502 Bad Gateway</h1></body></html>";
        assert_eq!(
            parse_html_error_summary(html).as_deref(),
            Some("502 Bad Gateway")
        );
        assert_eq!(parse_html_error_summary("plain unparseable error"), None);
    }
}
