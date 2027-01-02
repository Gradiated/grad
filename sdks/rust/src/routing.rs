//! Trained routers served on Gradiated Cloud: ask which model to call, then call it yourself.
//!
//! ```no_run
//! # async fn run() -> grad::Result<()> {
//! let client = grad::Client::new();
//! let router = client.router::<String>("support-router", grad::RouterOptions::new("openai/gpt-5.5"))?;
//! let messages = vec![serde_json::json!({"role": "user", "content": "I was charged twice."})];
//! let pick = router.select(&messages, grad::SelectOptions::default()).await?; // never fails unless strict
//! // call pick.model with your own LLM client
//! # Ok(()) }
//! ```

use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::sync::Arc;
use std::time::Duration;

use reqwest::Method;
use serde_json::{json, Map, Value};
use std::sync::Mutex;
use std::time::Instant;
use tokio::sync::watch;

use schemars::JsonSchema;
use serde::de::DeserializeOwned;

use crate::contracts::{check_router, contract_from_version, Contract, ContractCheck};
use crate::deployed::ModelRef;
use crate::error::{Error, Result};
use crate::transport::{Req, Transport};

/// How long `select` waits for the router before falling back.
pub const DEFAULT_ROUTER_TIMEOUT: Duration = Duration::from_secs(3);

/// How long a router's metadata (its production version's candidates) is reused.
pub const ROUTER_INFO_TTL: Duration = Duration::from_secs(300);

/// How long a background metadata load may take; it never counts against a select's timeout.
pub const ROUTER_INFO_LOAD_TIMEOUT: Duration = Duration::from_secs(5);

/// After a failed metadata load, calls fall back at once for this long before another load is tried.
pub const ROUTER_INFO_FAILURE_BACKOFF: Duration = Duration::from_secs(30);

type InfoLoad = watch::Receiver<Option<std::result::Result<RouterInfo, String>>>;

#[derive(Default)]
struct InfoState {
    info: Option<(RouterInfo, Instant)>,
    loading: Option<InfoLoad>,
    /// The last metadata load's failure, while backing off.
    failed: Option<(String, Instant)>,
}

const QUESTION: &str = "model";
const GENERATION_ID_HEADER: &str = "x-gradiated-generation-id";

/// A router's candidate type: `String` (untyped) or a `#[derive(Deserialize, JsonSchema)]` enum of
/// model IDs (`#[serde(rename = "openai/gpt-5.5")]`), whose variants are the candidates.
pub trait Candidate:
    DeserializeOwned + serde::Serialize + JsonSchema + Clone + Send + Sync + 'static
{
}
impl<T: DeserializeOwned + serde::Serialize + JsonSchema + Clone + Send + Sync + 'static> Candidate
    for T
{
}

/// A candidate's model id: how it serializes (`#[serde(rename = "openai/gpt-5.5")]`).
fn model_id<M: serde::Serialize>(model: &M) -> Result<String> {
    match serde_json::to_value(model) {
        Ok(Value::String(id)) => Ok(id),
        _ => Err(Error::InvalidInput(
            "a router candidate must serialize to its model id (a string)".into(),
        )),
    }
}

/// The candidates an enum type lists (none for `String`).
pub fn candidates_of<M: JsonSchema>() -> Option<Vec<String>> {
    let schema = schemars::schema_for!(M).to_value();
    let strings = |list: &Value| -> Option<Vec<String>> {
        list.as_array()?
            .iter()
            .map(|v| v.as_str().map(str::to_string))
            .collect()
    };
    if let Some(list) = schema.get("enum").and_then(strings) {
        return Some(list);
    }
    let one_of = schema.get("oneOf")?.as_array()?;
    one_of
        .iter()
        .map(|v| {
            v.get("const")
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| {
                    v.get("enum")
                        .and_then(strings)
                        .and_then(|l| l.into_iter().next())
                })
        })
        .collect()
}

/// Options for [`crate::Client::router`].
#[derive(Debug, Clone)]
pub struct RouterOptions {
    /// The model `select` returns when the router cannot answer (default: the router's trained
    /// fallback once its metadata has loaded, else the first candidate).
    pub fallback: Option<String>,
    /// Candidates to offer (default: the candidate type's variants, else the router's trained
    /// candidates). Checked against the deployed router's.
    pub candidates: Option<Vec<String>>,
    /// Bounds each `select` (default [`DEFAULT_ROUTER_TIMEOUT`]).
    pub timeout: Duration,
}

impl Default for RouterOptions {
    fn default() -> Self {
        RouterOptions {
            fallback: None,
            candidates: None,
            timeout: DEFAULT_ROUTER_TIMEOUT,
        }
    }
}

impl RouterOptions {
    /// Options with this fallback model and the default timeout.
    pub fn new(fallback: impl Into<String>) -> Self {
        RouterOptions {
            fallback: Some(fallback.into()),
            ..RouterOptions::default()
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

/// Options for one [`Router::select`], typed by the router's candidate type `M`.
#[derive(Debug, Clone)]
pub struct SelectOptions<M = String> {
    /// Restrict this call to some trained candidates (e.g. while a provider is down).
    pub candidates: Option<Vec<M>>,
    /// Bounds the whole call (default the router's).
    pub timeout: Option<Duration>,
    /// Return the error ([`Error::Router`], or [`Error::Model`] for a contract mismatch) instead
    /// of falling back.
    pub strict: bool,
    /// The model to return on a failure for this call (default the router's, or the first of
    /// `candidates` when they leave it out).
    pub fallback: Option<M>,
}

impl<M> Default for SelectOptions<M> {
    fn default() -> Self {
        SelectOptions {
            candidates: None,
            timeout: None,
            strict: false,
            fallback: None,
        }
    }
}

/// The model to call for one prompt.
///
/// `probabilities` are each offered candidate's calibrated success probability: independent
/// estimates, not a distribution. `id` (the gateway's generation ID) and `version` can tag your
/// LLM call's metadata to join decisions to traces. On a fallback, `fallback` is true and the
/// other fields are empty.
#[derive(Debug, Clone, PartialEq)]
pub struct RouterSelection<M = String> {
    pub model: M,
    pub confidence: Option<f64>,
    pub probabilities: BTreeMap<String, f64>,
    pub id: Option<String>,
    /// The router version that answered (its name).
    pub version: Option<String>,
    /// Same as `id`.
    pub decision_id: Option<String>,
    /// `org/name/version` of the router that answered.
    pub router_version: Option<String>,
    pub fallback: bool,
    pub fallback_reason: Option<String>,
    pub request_id: Option<String>,
    pub usage: Option<crate::deployed::Usage>,
    pub server_latency_ms: Option<f64>,
}

/// A deployed router version: its candidates, trained fallback and fingerprint.
#[derive(Debug, Clone, PartialEq)]
pub struct RouterInfo {
    pub name: String,
    pub version_id: String,
    pub version_name: String,
    pub candidates: Vec<String>,
    pub fallback_model: String,
    pub fingerprint: String,
    pub contract: Contract,
}

/// A router deployed on Gradiated Cloud, typed by its candidate type `M`. Create it with
/// [`crate::Client::router`].
pub struct Router<M = String> {
    pub name: String,
    pub reference: ModelRef,
    pub fallback: Option<String>,
    pub candidates: Option<Vec<String>>,
    pub timeout: Duration,
    transport: Transport,
    info: Arc<Mutex<InfoState>>,
    identity: Arc<Mutex<Option<crate::deployed::Identity>>>,
    drain: crate::deployed::Drain,
    _m: PhantomData<fn() -> M>,
}

impl<M> Clone for Router<M> {
    fn clone(&self) -> Self {
        Router {
            name: self.name.clone(),
            reference: self.reference.clone(),
            fallback: self.fallback.clone(),
            candidates: self.candidates.clone(),
            timeout: self.timeout,
            transport: self.transport.clone(),
            info: self.info.clone(),
            identity: self.identity.clone(),
            drain: self.drain.clone(),
            _m: PhantomData,
        }
    }
}

impl<M> std::fmt::Debug for Router<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Router")
            .field("name", &self.name)
            .field("fallback", &self.fallback)
            .finish()
    }
}

impl<M: Candidate> Router<M> {
    pub(crate) fn new(transport: &Transport, name: &str, options: RouterOptions) -> Result<Self> {
        // No retries: a router answer is only useful before the LLM call it precedes.
        let mut transport = transport.clone();
        transport.max_retries = 0;
        let reference = ModelRef::parse(name)?;
        let candidates = options.candidates.or_else(candidates_of::<M>);
        if let Some(list) = &candidates {
            check_candidates(list)?;
        }
        let fallback = options.fallback.map(|f| f.trim().to_string());
        if let (Some(f), Some(list)) = (&fallback, &candidates) {
            if f.is_empty() || !list.contains(f) {
                return Err(Error::InvalidInput(
                    "the fallback must be one of the router's candidates".into(),
                ));
            }
        }
        Ok(Router {
            name: name.trim().to_string(),
            reference,
            fallback: fallback.filter(|f| !f.is_empty()),
            candidates,
            timeout: options.timeout,
            transport,
            info: Arc::new(Mutex::new(InfoState::default())),
            identity: Arc::default(),
            drain: crate::deployed::drain(),
            _m: PhantomData,
        })
    }

    fn typed(&self, model: &str) -> Result<M> {
        serde_json::from_value(Value::String(model.to_string())).map_err(|_| {
            Error::Router(format!(
                "the router chose {:?}, which isn't one of your candidates",
                model
            ))
        })
    }

    /// The model to call for `messages` (exactly as you will send them to the LLM).
    ///
    /// A training-only CLI login returns [`Error::Config`] even with a fallback.
    /// On router failures, or when your candidates don't match the deployed router's, it
    /// returns the fallback with `fallback: true` and logs a warning (`log::warn!`); with
    /// `strict` it returns the error instead. Invalid arguments are always [`Error::InvalidInput`].
    pub async fn select(
        &self,
        messages: &[Value],
        options: SelectOptions<M>,
    ) -> Result<RouterSelection<M>> {
        let candidates = match &options.candidates {
            Some(list) => Some(list.iter().map(model_id).collect::<Result<Vec<_>>>()?),
            None => None,
        };
        let fallback = options.fallback.as_ref().map(model_id).transpose()?;
        let options = SelectOptions::<String> {
            candidates,
            timeout: options.timeout,
            strict: options.strict,
            fallback,
        };
        self.select_ids(messages, options).await
    }

    /// Select using a native provider request or history that implements `serde::Serialize`.
    /// Use [`crate::RouterInput`] when contents and instructions are passed separately.
    pub async fn select_request<T: serde::Serialize + ?Sized>(
        &self,
        request: &T,
        format: crate::RouterFormat,
        options: SelectOptions<M>,
    ) -> Result<RouterSelection<M>> {
        let input = crate::RouterInput::new(request, format)?;
        self.select(&input, options).await
    }

    /// `select` restricted to `candidates` (type-checked as `M`), e.g. while a provider is down.
    pub async fn select_among(
        &self,
        messages: &[Value],
        candidates: &[M],
        options: SelectOptions<M>,
    ) -> Result<RouterSelection<M>> {
        self.select(
            messages,
            SelectOptions {
                candidates: Some(candidates.to_vec()),
                ..options
            },
        )
        .await
    }

    async fn select_ids(
        &self,
        messages: &[Value],
        options: SelectOptions<String>,
    ) -> Result<RouterSelection<M>> {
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
        if let (Some(mine), Some(per_call)) = (&self.candidates, &options.candidates) {
            if let Some(c) = per_call.iter().find(|c| !mine.contains(c)) {
                return Err(Error::InvalidInput(format!(
                    "candidate {:?} isn't among the router's candidates {:?}",
                    c, mine
                )));
            }
        }
        let mut fallback = match (&options.fallback, &self.fallback) {
            (None, None) => None,
            (explicit, handle) => Some(call_fallback(
                explicit.as_deref(),
                handle.as_deref().unwrap_or_default(),
                options.candidates.as_deref(),
            )?),
        };
        self.transport.require_workspace_key()?;
        if fallback.is_none() && self.cached().is_none() {
            // No fallback known yet: the first metadata load (the trained fallback) gets its own
            // budget before selecting, so failing open never has nothing to fall back to.
            if let Some(load) = self.refresh() {
                let _ = tokio::time::timeout(ROUTER_INFO_LOAD_TIMEOUT, wait(load)).await;
            }
        }
        let timeout = options.timeout.unwrap_or(self.timeout);
        let outcome = match tokio::time::timeout(
            timeout,
            self.select_once(
                messages,
                options.candidates.as_deref(),
                Instant::now() + timeout,
            ),
        )
        .await
        {
            Ok(result) => result,
            Err(_) => Err((Error::Router("timed out".into()), false)),
        };
        let (err, used_info) = match outcome {
            Ok(selection) => return Ok(selection),
            Err(e) => e,
        };
        let rejected = matches!(err.status(), 400 | 404 | 409 | 422)
            || matches!(&err, Error::Router(m) if m.starts_with("HTTP 404"));
        if used_info && rejected {
            // A promoted version can change the candidates: the next call re-reads them.
            self.info.lock().unwrap().info = None;
        }
        let mismatch = matches!(&err, Error::Model(m) if m.kind == crate::contracts::ModelErrorKind::ContractMismatch);
        if options.strict && mismatch {
            return Err(err);
        }
        let why = reason(&err);
        if options.strict {
            return Err(Error::Router(format!(
                "router {} failed: {}",
                self.name, why
            )));
        }
        if fallback.is_none() {
            fallback =
                self.trained_fallback(options.candidates.as_deref().or(self.candidates.as_deref()));
        }
        let Some(fallback) = fallback else {
            return Err(Error::Router(format!("router {} failed ({}) before its trained fallback was known: set RouterOptions::fallback to fail open", self.name, why)));
        };
        log::warn!(
            "router {} failed ({}); using fallback {}",
            self.name,
            why,
            fallback
        );
        Ok(RouterSelection {
            model: self.typed(&fallback)?,
            confidence: None,
            probabilities: BTreeMap::new(),
            id: None,
            version: None,
            decision_id: None,
            router_version: None,
            fallback: true,
            fallback_reason: Some(why),
            request_id: err.request_id().map(str::to_owned),
            usage: None,
            server_latency_ms: None,
        })
    }

    /// Compare this handle's candidates with the deployed router's (what `grad check` runs).
    pub async fn check(&self) -> Result<ContractCheck> {
        let info = self.info(false).await?;
        Ok(check_router(
            self.candidates.as_deref(),
            &info.contract,
            self.fallback.as_deref(),
        ))
    }

    /// The deployed version's candidates and trained fallback (cached for [`ROUTER_INFO_TTL`]
    /// and dropped after the router rejects a request; `refresh` re-reads).
    pub async fn info(&self, refresh: bool) -> Result<RouterInfo> {
        if refresh {
            self.info.lock().unwrap().info = None;
        }
        match self.load(true) {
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

    fn trained_fallback(&self, offered: Option<&[String]>) -> Option<String> {
        match self.cached() {
            Some(info) if !info.fallback_model.is_empty() => {
                call_fallback(None, &info.fallback_model, offered).ok()
            }
            _ => offered.and_then(|l| l.first().cloned()),
        }
    }

    /// Starts a background metadata load under its own budget unless the cached copy is fresh
    /// or a load is running; returns the running load, or `None` when the cache is fresh. Within
    /// [`ROUTER_INFO_FAILURE_BACKOFF`] of a failed load it returns that failure at once instead.
    fn refresh(&self) -> Option<InfoLoad> {
        self.load(false)
    }

    /// [`Self::refresh`]; `force` ignores the failure backoff.
    fn load(&self, force: bool) -> Option<InfoLoad> {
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
        if let Some((why, at)) = &state.failed {
            if !force && at.elapsed() < ROUTER_INFO_FAILURE_BACKOFF {
                let (_, failed) = watch::channel(Some(Err(why.clone())));
                return Some(failed);
            }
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
                match &result {
                    Ok(info) => {
                        state.info = Some((info.clone(), Instant::now()));
                        state.failed = None;
                    }
                    Err(why) => state.failed = Some((why.clone(), Instant::now())),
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

    /// The model to send without reading metadata, when the name gives the organization.
    fn direct(&self) -> Option<String> {
        let org = self.reference.org.as_ref()?;
        Some(match &self.reference.version {
            Some(v) => format!("{}/{}/{}", org, self.reference.model, v),
            None => format!("{}/{}", org, self.reference.model),
        })
    }

    async fn select_once(
        &self,
        messages: &[Value],
        per_call: Option<&[String]>,
        deadline: Instant,
    ) -> std::result::Result<RouterSelection<M>, (Error, bool)> {
        let mut offered = per_call
            .or(self.candidates.as_deref())
            .map(<[String]>::to_vec);
        let mut model = self.direct();
        let used_info = offered.is_none() || model.is_none();
        if used_info {
            let info = self.current_info().await.map_err(|e| (e, true))?;
            offered.get_or_insert(info.candidates);
            model = Some(info.contract.served_as.clone());
        } else if self.candidates.is_some() {
            self.refresh(); // Load the contract in the background, to check the candidates.
        }
        if let (Some(mine), Some(info)) = (&self.candidates, self.cached()) {
            check_router(Some(mine), &info.contract, self.fallback.as_deref())
                .into_result()
                .map_err(|e| (e, used_info))?;
        }
        let offered = offered.unwrap_or_default();
        let body = json!({
            "model": model,
            "state": messages,
            "questions": {QUESTION: {"type": "choice", "criteria": offered}},
        });
        let fail = |e: Error| (e, used_info);
        let req = Req::new(Method::POST, "/v1/systemone")
            .json(body)
            .retry_lost_connection(deadline);
        let transport = self.transport.clone();
        let url = transport.shown_url(&req);
        let sent = crate::deployed::outliving(&self.drain, &Method::POST, url, async move {
            let resp = transport.send(&req).await?;
            let id = resp
                .headers()
                .get(GENERATION_ID_HEADER)
                .and_then(|v| v.to_str().ok())
                .map(str::to_string);
            let headers = resp.headers().clone();
            // The whole body is read, so the connection goes back to the pool.
            Ok((id, headers, resp.bytes().await.ok()))
        });
        let (decision_id, headers, body) = match sent.await {
            Ok(sent) => sent,
            Err(Error::NotFound(_)) => return Err(fail(Error::Router("HTTP 404 from /v1/systemone: the router was not found, or this server is not Gradiated Cloud (routers are served on Gradiated Cloud only)".into()))),
            Err(err) => return Err(fail(err)),
        };
        let data: Value = body
            .and_then(|b| serde_json::from_slice(&b).ok())
            .ok_or_else(|| fail(Error::Router("invalid JSON from /v1/systemone".into())))?;
        let answer = data
            .get("answers")
            .and_then(|a| a.get(QUESTION))
            .and_then(Value::as_object)
            .ok_or_else(|| fail(Error::Router("the router's answer is missing".into())))?;
        let choice = answer
            .get("choice")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if !offered.iter().any(|m| m == choice) {
            return Err(fail(Error::Router(format!(
                "the router chose {:?}, which was not offered",
                choice
            ))));
        }
        let probabilities = answer
            .get("probabilities")
            .and_then(Value::as_object)
            .and_then(probabilities)
            .ok_or_else(|| {
                fail(Error::Router(
                    "the router's probabilities are invalid".into(),
                ))
            })?;
        let confidence = answer
            .get("confidence")
            .and_then(Value::as_f64)
            .filter(|p| (0.0..=1.0).contains(p))
            .ok_or_else(|| fail(Error::Router("the router's confidence is invalid".into())))?;
        let router_version = data
            .get("model")
            .and_then(Value::as_str)
            .map(str::to_string);
        Ok(RouterSelection {
            model: self.typed(choice).map_err(fail)?,
            confidence: Some(confidence),
            probabilities,
            id: decision_id.clone(),
            version: router_version.as_deref().and_then(|m| {
                (m.split('/').count() == 3)
                    .then(|| m.rsplit('/').next().unwrap_or_default().to_string())
            }),
            decision_id,
            router_version,
            fallback: false,
            fallback_reason: None,
            request_id: crate::deployed::system_one_request_id(&headers),
            usage: data
                .get("usage")
                .and_then(|value| serde_json::from_value(value.clone()).ok()),
            server_latency_ms: crate::deployed::system_one_latency(&data, &headers),
        })
    }

    async fn get(&self, path: &str) -> Result<Value> {
        self.transport.require_workspace_key()?;
        self.transport.json(Req::get(path)).await
    }

    async fn fetch_info(&self) -> Result<RouterInfo> {
        let cached_identity = self.identity.lock().unwrap().clone();
        let identity = match cached_identity {
            Some(id) => id,
            None => {
                let whoami = self.get("/v1/whoami").await?;
                if whoami.get("deployment_mode").and_then(Value::as_str) != Some("cloud") {
                    return Err(Error::Router(
                        "routers are served on Gradiated Cloud only".into(),
                    ));
                }
                let cred = self.get("/api/v1/credentials/current").await?;
                let text = |v: &Value, k: &str| {
                    v.get(k)
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                };
                let (Some(workspace_id), Some(org)) = (
                    text(&cred, "workspace_id").or_else(|| text(&whoami, "workspace_id")),
                    text(&cred, "organization_slug"),
                ) else {
                    return Err(Error::Router(
                        "could not resolve the workspace and organization for this API key".into(),
                    ));
                };
                let id = crate::deployed::Identity { workspace_id, org };
                *self.identity.lock().unwrap() = Some(id.clone());
                id
            }
        };
        if let Some(org) = self.reference.org.as_ref().filter(|o| **o != identity.org) {
            return Err(Error::Router(format!(
                "router {} belongs to another organization ({}) than this API key ({})",
                self.name, org, identity.org
            )));
        }
        let base = format!(
            "/api/v1/workspaces/{}/models/{}",
            crate::util::encode_segment(&identity.workspace_id),
            crate::util::encode_segment(&self.reference.model)
        );
        let reference = match &self.reference.version {
            Some(version) => version.clone(),
            None => {
                let task = self.get(&base).await?;
                task.get("production_version_id")
                    .and_then(Value::as_str)
                    .filter(|v| !v.is_empty())
                    .map(str::to_string)
                    .ok_or_else(|| {
                        Error::Router(format!("router {} has no production version", self.name))
                    })?
            }
        };
        let version = self
            .get(&format!(
                "{}/versions/{}",
                base,
                crate::util::encode_segment(&reference)
            ))
            .await?;
        let is_router = version
            .get("adapter")
            .and_then(|a| a.get("format"))
            .and_then(Value::as_str)
            == Some("router_bundle")
            || version
                .get("contract")
                .and_then(|c| c.get("kind"))
                .and_then(Value::as_str)
                == Some("router");
        if !is_router {
            return Err(Error::Router(format!("{} is not a router", self.name)));
        }
        let contract = contract_from_version(&self.reference.model, &identity.org, &version, None)
            .map_err(Error::Router)?;
        check_candidates(&contract.candidates)?;
        let info = RouterInfo {
            name: self.name.clone(),
            version_id: contract.version_id.clone(),
            version_name: contract.version.clone(),
            candidates: contract.candidates.clone(),
            fallback_model: contract.fallback.clone().unwrap_or_default(),
            fingerprint: contract.fingerprint.clone(),
            contract,
        };
        if let Some(fallback) = self
            .fallback
            .as_ref()
            .filter(|f| **f != info.fallback_model)
        {
            log::warn!(
                "router {} was trained with fallback {}; this handle falls back to {}",
                self.name,
                info.fallback_model,
                fallback
            );
        }
        if self.candidates.is_some() {
            for w in check_router(
                self.candidates.as_deref(),
                &info.contract,
                self.fallback.as_deref(),
            )
            .warnings
            {
                log::warn!("router {}: {}", self.name, w);
            }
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
        Error::Model(m) => m.message.clone(),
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
