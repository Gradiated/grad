//! Trained routers served on Gradiated Cloud: ask which model to call, then call it yourself.
//!
//! ```no_run
//! # async fn run() -> grad::Result<()> {
//! let client = grad::Client::new();
//! let router = client.router("acme/support-router", grad::RouterOptions::new("openai/gpt-5.5"));
//! let messages = vec![serde_json::json!({"role": "user", "content": "I was charged twice."})];
//! let pick = router.select(&messages, grad::SelectOptions::default()).await?; // never fails unless strict
//! // call pick.model with your own LLM client
//! # Ok(()) }
//! ```

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use reqwest::Method;
use serde_json::{json, Map, Value};
use std::sync::Mutex;
use std::time::Instant;
use tokio::sync::watch;

use crate::error::{Error, Result};
use crate::transport::{Req, Transport};

/// How long `select` waits for the router before falling back.
pub const DEFAULT_ROUTER_TIMEOUT: Duration = Duration::from_millis(300);

/// How long a router's metadata (its production version's candidates) is reused.
pub const ROUTER_INFO_TTL: Duration = Duration::from_secs(300);

/// How long a background metadata load may take; it never counts against a select's timeout.
pub const ROUTER_INFO_LOAD_TIMEOUT: Duration = Duration::from_secs(5);

type InfoLoad = watch::Receiver<Option<std::result::Result<RouterInfo, String>>>;

#[derive(Default)]
struct InfoState {
    info: Option<(RouterInfo, Instant)>,
    loading: Option<InfoLoad>,
}

const QUESTION: &str = "model";
const GENERATION_ID_HEADER: &str = "x-gradiated-generation-id";

/// Options for [`crate::Client::router`].
#[derive(Debug, Clone)]
pub struct RouterOptions {
    /// The model `select` returns when the router cannot answer; required so failing open needs
    /// no network call.
    pub fallback: String,
    /// Candidates to offer (default: the router's trained candidates, read once from the API).
    pub candidates: Option<Vec<String>>,
    /// Bounds each `select` (default [`DEFAULT_ROUTER_TIMEOUT`]).
    pub timeout: Duration,
}

impl RouterOptions {
    /// Options with this fallback model and the default timeout.
    pub fn new(fallback: impl Into<String>) -> Self {
        RouterOptions {
            fallback: fallback.into(),
            candidates: None,
            timeout: DEFAULT_ROUTER_TIMEOUT,
        }
    }

    /// Offer these candidates instead of reading the trained ones from the API.
    pub fn candidates<I: IntoIterator<Item = S>, S: Into<String>>(mut self, names: I) -> Self {
        self.candidates = Some(names.into_iter().map(Into::into).collect());
        self
    }

    /// How long `select` waits before falling back.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

/// Options for one [`Router::select`].
#[derive(Debug, Clone, Default)]
pub struct SelectOptions {
    /// Restrict this call to some trained candidates (e.g. while a provider is down).
    pub candidates: Option<Vec<String>>,
    /// Bounds the whole call (default the router's).
    pub timeout: Option<Duration>,
    /// Return [`Error::Router`] instead of falling back.
    pub strict: bool,
    /// The model to return on a failure for this call (default the router's, or the first of
    /// `candidates` when they leave it out).
    pub fallback: Option<String>,
}

/// The model to call for one prompt.
///
/// `probabilities` are each offered candidate's calibrated success probability: independent
/// estimates, not a distribution. `decision_id` (the gateway's generation ID) and `router_version`
/// can tag your LLM call's metadata to join decisions to traces. On a fallback, `fallback` is
/// true and the other fields are empty.
#[derive(Debug, Clone, PartialEq)]
pub struct RouterSelection {
    pub model: String,
    pub confidence: Option<f64>,
    pub probabilities: BTreeMap<String, f64>,
    pub decision_id: Option<String>,
    pub router_version: Option<String>,
    pub fallback: bool,
}

/// A published router's production version: its candidates and trained fallback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouterInfo {
    pub name: String,
    pub version_id: String,
    pub version_name: String,
    pub candidates: Vec<String>,
    pub fallback_model: String,
}

/// A router published on Gradiated Cloud. Create it with [`crate::Client::router`].
#[derive(Clone)]
pub struct Router {
    pub name: String,
    pub fallback: String,
    pub candidates: Option<Vec<String>>,
    pub timeout: Duration,
    transport: Transport,
    info: Arc<Mutex<InfoState>>,
}

impl std::fmt::Debug for Router {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Router")
            .field("name", &self.name)
            .field("fallback", &self.fallback)
            .finish()
    }
}

impl Router {
    pub(crate) fn new(transport: &Transport, name: &str, options: RouterOptions) -> Self {
        // No retries: a router answer is only useful before the LLM call it precedes.
        let mut transport = transport.clone();
        transport.max_retries = 0;
        Router {
            name: name.trim().to_string(),
            fallback: options.fallback.trim().to_string(),
            candidates: options.candidates,
            timeout: options.timeout,
            transport,
            info: Arc::new(Mutex::new(InfoState::default())),
        }
    }

    /// The model to call for `messages` (exactly as you will send them to the LLM).
    ///
    /// On any router failure it returns the fallback with `fallback: true` and logs a warning
    /// (`log::warn!`); with `strict` it returns [`Error::Router`] instead. Invalid arguments
    /// are always [`Error::InvalidInput`].
    pub async fn select(
        &self,
        messages: &[Value],
        options: SelectOptions,
    ) -> Result<RouterSelection> {
        self.check()?;
        if messages.is_empty() || messages.iter().any(|m| !m.is_object()) {
            return Err(Error::InvalidInput(
                "messages must be a non-empty list of chat message objects".into(),
            ));
        }
        for list in [&options.candidates, &self.candidates]
            .into_iter()
            .flatten()
        {
            check_candidates(list)?;
        }
        let fallback = call_fallback(
            options.fallback.as_deref(),
            &self.fallback,
            options.candidates.as_deref(),
        )?;
        let timeout = options.timeout.unwrap_or(self.timeout);
        let outcome = match tokio::time::timeout(
            timeout,
            self.select_once(messages, options.candidates.as_deref()),
        )
        .await
        {
            Ok(result) => result,
            Err(_) => Err(Error::Router("timed out".into())),
        };
        match outcome {
            Ok(selection) => Ok(selection),
            Err(err) => {
                let from_info = options.candidates.is_none() && self.candidates.is_none();
                let rejected = matches!(err.status(), 400 | 404 | 409 | 422)
                    || matches!(&err, Error::Router(m) if m.starts_with("HTTP 404"));
                if from_info && rejected {
                    // A promoted version can change the candidates: the next call re-reads them.
                    self.info.lock().unwrap().info = None;
                }
                let why = reason(&err);
                if options.strict {
                    return Err(Error::Router(format!(
                        "router {} failed: {}",
                        self.name, why
                    )));
                }
                log::warn!(
                    "router {} failed ({}); using fallback {}",
                    self.name,
                    why,
                    fallback
                );
                Ok(RouterSelection {
                    model: fallback,
                    confidence: None,
                    probabilities: BTreeMap::new(),
                    decision_id: None,
                    router_version: None,
                    fallback: true,
                })
            }
        }
    }

    /// The production version's candidates and trained fallback (cached for [`ROUTER_INFO_TTL`]
    /// and dropped after the router rejects a request; `refresh` re-reads).
    /// Logs a warning when the trained fallback differs from this handle's.
    pub async fn info(&self, refresh: bool) -> Result<RouterInfo> {
        self.check()?;
        if refresh {
            self.info.lock().unwrap().info = None;
        }
        match self.refresh() {
            None => Ok(self.cached().expect("fresh metadata is cached")),
            Some(load) => tokio::time::timeout(
                ROUTER_INFO_LOAD_TIMEOUT + Duration::from_secs(1),
                wait(load),
            )
            .await
            .unwrap_or_else(|_| {
                Err(Error::Router(
                    "timed out loading the router's metadata".into(),
                ))
            }),
        }
    }

    fn cached(&self) -> Option<RouterInfo> {
        self.info
            .lock()
            .unwrap()
            .info
            .as_ref()
            .map(|(info, _)| info.clone())
    }

    /// Starts a background metadata load under its own budget unless the cached copy is fresh
    /// or a load is running; returns the running load, or `None` when the cache is fresh.
    fn refresh(&self) -> Option<InfoLoad> {
        let mut state = self.info.lock().unwrap();
        if state
            .info
            .as_ref()
            .is_some_and(|(_, at)| at.elapsed() < ROUTER_INFO_TTL)
        {
            return None;
        }
        if let Some(load) = &state.loading {
            return Some(load.clone());
        }
        let (tx, rx) = watch::channel(None);
        state.loading = Some(rx.clone());
        let this = self.clone();
        tokio::spawn(async move {
            let result =
                match tokio::time::timeout(ROUTER_INFO_LOAD_TIMEOUT, this.fetch_info()).await {
                    Ok(Ok(info)) => Ok(info),
                    Ok(Err(err)) => Err(reason(&err)),
                    Err(_) => Err("timed out loading the router's metadata".to_string()),
                };
            {
                let mut state = this.info.lock().unwrap();
                if let Ok(info) = &result {
                    state.info = Some((info.clone(), Instant::now()));
                }
                state.loading = None;
            }
            let _ = tx.send(Some(result));
        });
        Some(rx)
    }

    /// The cached metadata (stale too, while a refresh runs), or else the running load. The
    /// caller's own timeout bounds the wait; the load goes on for later calls.
    async fn current_info(&self) -> Result<RouterInfo> {
        let load = self.refresh();
        if let Some(info) = self.cached() {
            return Ok(info);
        }
        wait(load.expect("a load runs when nothing is cached")).await
    }

    /// `org/name/version`: the version whose candidates are offered (a production alias moves).
    fn pinned(&self, info: &RouterInfo) -> String {
        if self.name.split('/').count() == 2 && !info.version_name.is_empty() {
            format!("{}/{}", self.name, info.version_name)
        } else {
            self.name.clone()
        }
    }

    fn check(&self) -> Result<()> {
        if self.name.is_empty() {
            return Err(Error::InvalidInput(
                "router name is required, e.g. \"acme/support-router\"".into(),
            ));
        }
        if self.fallback.is_empty() {
            return Err(Error::InvalidInput(
                "RouterOptions::fallback is required: the model select returns when the router cannot answer".into(),
            ));
        }
        Ok(())
    }

    async fn select_once(
        &self,
        messages: &[Value],
        per_call: Option<&[String]>,
    ) -> Result<RouterSelection> {
        let (offered, model): (Vec<String>, String) = match per_call.or(self.candidates.as_deref())
        {
            Some(list) => (list.to_vec(), self.name.clone()),
            None => {
                let info = self.current_info().await?;
                let model = self.pinned(&info);
                (info.candidates, model)
            }
        };
        let body = json!({
            "model": model,
            "state": messages,
            "questions": {QUESTION: {"type": "choice", "criteria": offered}},
        });
        let req = Req::new(Method::POST, "/v1/systemone").json(body);
        let resp = match self.transport.send(&req).await {
            Ok(resp) => resp,
            Err(Error::NotFound(_)) => {
                return Err(Error::Router(
                    "HTTP 404 from /v1/systemone: the router was not found, or this server is not Gradiated Cloud (routers are served on Gradiated Cloud only)".into(),
                ))
            }
            Err(err) => return Err(err),
        };
        let decision_id = resp
            .headers()
            .get(GENERATION_ID_HEADER)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);
        let data: Value = resp
            .json()
            .await
            .map_err(|_| Error::Router("invalid JSON from /v1/systemone".into()))?;
        let answer = data
            .get("answers")
            .and_then(|a| a.get(QUESTION))
            .and_then(Value::as_object)
            .ok_or_else(|| Error::Router("the router's answer is missing".into()))?;
        let choice = answer
            .get("choice")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if !offered.iter().any(|m| m == choice) {
            return Err(Error::Router(format!(
                "the router chose {:?}, which was not offered",
                choice
            )));
        }
        let probabilities = answer
            .get("probabilities")
            .and_then(Value::as_object)
            .and_then(probabilities)
            .ok_or_else(|| Error::Router("the router's probabilities are invalid".into()))?;
        let confidence = answer
            .get("confidence")
            .and_then(Value::as_f64)
            .filter(|p| (0.0..=1.0).contains(p))
            .ok_or_else(|| Error::Router("the router's confidence is invalid".into()))?;
        Ok(RouterSelection {
            model: choice.to_string(),
            confidence: Some(confidence),
            probabilities,
            decision_id,
            router_version: data
                .get("model")
                .and_then(Value::as_str)
                .map(str::to_string),
            fallback: false,
        })
    }

    async fn fetch_info(&self) -> Result<RouterInfo> {
        let parts: Vec<&str> = self.name.split('/').collect();
        if !(parts.len() == 2 || parts.len() == 3) || parts.iter().any(|p| p.is_empty()) {
            return Err(Error::Router(format!(
                "router name {:?} must be \"org/name\" or \"org/name/version\"",
                self.name
            )));
        }
        let whoami: Value = self.transport.json(Req::get("/v1/whoami")).await?;
        if whoami.get("deployment_mode").and_then(Value::as_str) == Some("self-hosted") {
            return Err(Error::Router(
                "routers are served on Gradiated Cloud only".into(),
            ));
        }
        let workspace = whoami
            .get("workspace_id")
            .and_then(Value::as_str)
            .filter(|w| !w.is_empty())
            .ok_or_else(|| {
                Error::Router("could not resolve the workspace for this API key".into())
            })?;
        let base = format!(
            "/api/v1/workspaces/{}/tasks/{}",
            crate::util::encode_segment(workspace),
            crate::util::encode_segment(parts[1])
        );
        let reference = match parts.get(2) {
            Some(version) => version.to_string(),
            None => {
                let task: Value = self.transport.json(Req::get(base.clone())).await?;
                task.get("production_version_id")
                    .and_then(Value::as_str)
                    .filter(|v| !v.is_empty())
                    .map(str::to_string)
                    .ok_or_else(|| {
                        Error::Router(format!("router {} has no production version", self.name))
                    })?
            }
        };
        let version: Value = self
            .transport
            .json(Req::get(format!(
                "{}/versions/{}",
                base,
                crate::util::encode_segment(&reference)
            )))
            .await?;
        let adapter = version.get("adapter").cloned().unwrap_or(Value::Null);
        if adapter.get("format").and_then(Value::as_str) != Some("router_bundle") {
            return Err(Error::Router(format!("{} is not a router", self.name)));
        }
        let candidates: Vec<String> = adapter
            .get("candidates")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        if candidates.is_empty() {
            return Err(Error::Router(format!(
                "router {} lists no candidates",
                self.name
            )));
        }
        check_candidates(&candidates)?;
        let text = |v: &Value, k: &str| {
            v.get(k)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string()
        };
        let info = RouterInfo {
            name: self.name.clone(),
            version_id: text(&version, "id"),
            version_name: text(&version, "name"),
            candidates,
            fallback_model: text(&adapter, "fallback_model"),
        };
        if info.fallback_model != self.fallback {
            log::warn!(
                "router {} was trained with fallback {}; this handle falls back to {}",
                self.name,
                info.fallback_model,
                self.fallback
            );
        }
        Ok(info)
    }
}

/// A fallback this call allows: an explicit one, else the router's, else the first offered candidate.
fn call_fallback(
    explicit: Option<&str>,
    fallback: &str,
    offered: Option<&[String]>,
) -> Result<String> {
    if let Some(name) = explicit.map(str::trim) {
        if name.is_empty() || offered.is_some_and(|list| !list.iter().any(|m| m == name)) {
            return Err(Error::InvalidInput(
                "fallback must be one of this call's candidates".into(),
            ));
        }
        return Ok(name.to_string());
    }
    Ok(match offered {
        Some(list) if !list.iter().any(|m| m == fallback) => list[0].clone(),
        _ => fallback.to_string(),
    })
}

async fn wait(mut load: InfoLoad) -> Result<RouterInfo> {
    let outcome = load
        .wait_for(Option::is_some)
        .await
        .map_err(|_| Error::Router("the router's metadata load stopped".into()))?;
    match outcome.as_ref().expect("waited for a result") {
        Ok(info) => Ok(info.clone()),
        Err(message) => Err(Error::Router(message.clone())),
    }
}

fn probabilities(map: &Map<String, Value>) -> Option<BTreeMap<String, f64>> {
    map.iter()
        .map(|(k, v)| {
            v.as_f64()
                .filter(|p| (0.0..=1.0).contains(p))
                .map(|p| (k.clone(), p))
        })
        .collect()
}

fn check_candidates(list: &[String]) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    if list.is_empty()
        || list
            .iter()
            .any(|n| n.is_empty() || !seen.insert(n.as_str()))
    {
        return Err(Error::InvalidInput(
            "candidates must be a non-empty list of distinct model names".into(),
        ));
    }
    Ok(())
}

fn reason(err: &Error) -> String {
    match err {
        Error::Timeout { .. } => "timed out".into(),
        Error::Router(msg) => msg.clone(),
        other => match other.api() {
            Some(body) => {
                // The gateway answers `{error: {message}}`, the product API problem+json.
                let gateway = body
                    .problem
                    .as_ref()
                    .and_then(|p| p.get("error"))
                    .and_then(|e| e.get("message"))
                    .and_then(Value::as_str)
                    .filter(|m| !m.is_empty());
                match gateway.or(Some(body.detail.as_str()).filter(|d| !d.is_empty())) {
                    Some(detail) => format!("HTTP {}: {}", body.status, detail),
                    None => format!("HTTP {}", body.status),
                }
            }
            None => other.to_string(),
        },
    }
}
