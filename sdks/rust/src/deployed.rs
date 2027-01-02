//! The base every deployed-model handle shares (docs/MODEL_CONTRACTS.md): name and version
//! resolution, the cached contract, retries under a hard deadline, typed errors and batching.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use reqwest::{header::HeaderMap, Method};
use serde_json::Value;

use crate::contracts::{
    contract_from_version, model_error, Contract, ContractCheck, ModelErrorKind,
};
use crate::error::{Error, Result};
use crate::transport::{Req, Transport};
use crate::util::encode_segment as seg;

/// How long a contract is reused before it is refreshed in the background.
pub const CONTRACT_TTL: Duration = Duration::from_secs(300);
/// Default bound of a deployed-model call (the first contract load and retries included).
pub const DEFAULT_MODEL_TIMEOUT: Duration = Duration::from_secs(30);
/// How many calls a `*_many` batch runs at once.
pub const DEFAULT_CONCURRENCY: usize = 8;
const GENERATION_ID_HEADER: &str = "x-gradiated-generation-id";

/// A parsed model name: `name`, `name@version`, `name@live`, `org/name`, `org/name/version`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelRef {
    pub model: String,
    pub org: Option<String>,
    /// `None`: the production version.
    pub version: Option<String>,
}

impl ModelRef {
    pub fn parse(name: &str) -> Result<ModelRef> {
        let text = name.trim();
        let bad = || {
            Error::InvalidInput(format!("model name {:?} must be \"name\", \"name@version\", \"org/name\" or \"org/name/version\"", name))
        };
        if text.is_empty() {
            return Err(Error::InvalidInput(
                "model name is required, e.g. \"support-triage\" or \"support-triage@v3\"".into(),
            ));
        }
        let (text, mut pinned) = match text.split_once('@') {
            Some((t, v)) => (t, Some(v.to_string())),
            None => (text, None),
        };
        let mut parts: Vec<&str> = text.split('/').collect();
        if parts.len() == 3 && pinned.is_none() {
            pinned = Some(parts[2].to_string());
            parts.truncate(2);
        }
        if parts.len() > 2
            || parts.iter().any(|p| p.is_empty())
            || pinned
                .as_ref()
                .is_some_and(|v| v.is_empty() || v.contains('/'))
        {
            return Err(bad());
        }
        Ok(ModelRef {
            model: parts[parts.len() - 1].to_string(),
            org: (parts.len() == 2).then(|| parts[0].to_string()),
            version: pinned.filter(|v| v != "live"),
        })
    }
}

impl std::fmt::Display for ModelRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(org) = &self.org {
            write!(f, "{}/", org)?;
        }
        f.write_str(&self.model)?;
        if let Some(v) = &self.version {
            write!(f, "@{}", v)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Identity {
    pub workspace_id: String,
    pub org: String,
}

/// The typed error for an HTTP or transport failure of a deployed-model call.
pub(crate) fn typed(err: Error, what: &str) -> Error {
    let (kind, message) = match &err {
        Error::Model(_) => return err,
        Error::Timeout { .. } => (
            ModelErrorKind::DeadlineExceeded,
            format!("{} didn't answer within the timeout", what),
        ),
        Error::Connection { .. } => (
            ModelErrorKind::Unavailable,
            format!("{} is unreachable: {}", what, err),
        ),
        _ => {
            let Some(body) = err.api() else { return err };
            let detail = if body.detail.is_empty() {
                body.title.clone()
            } else {
                body.detail.clone()
            };
            match body.status {
                404 => (
                    ModelErrorKind::NotFound,
                    format!(
                        "{} was not found ({}). Deployed models are served on Gradiated Cloud only",
                        what, detail
                    ),
                ),
                429 => (
                    ModelErrorKind::RateLimited,
                    format!("{} is rate limited: {}", what, detail),
                ),
                400 | 413 | 422 => (
                    ModelErrorKind::InvalidInput,
                    format!("{} rejected the request: {}", what, detail),
                ),
                s if s >= 500 || s == 408 || s == 409 => (
                    ModelErrorKind::Unavailable,
                    format!("{} is unavailable: {}", what, detail),
                ),
                _ => return err,
            }
        }
    };
    let code = err.code();
    model_error(kind, &code, message, Some(err))
}

/// How long a request may run past its caller's deadline to finish, so its connection goes back
/// to the pool instead of being torn down: a new connection's TCP and TLS handshakes can take
/// longer than a whole router deadline, so tearing one down could make every later call time
/// out too.
pub const DRAIN_GRACE: Duration = Duration::from_secs(2);

/// Requests per handle that may run past their deadline at once; the rest stop at it.
pub const MAX_DRAINING: usize = 8;

/// A handle's places for requests that may outlive their caller (shared by its clones).
pub(crate) type Drain = Arc<tokio::sync::Semaphore>;

pub(crate) fn drain() -> Drain {
    Arc::new(tokio::sync::Semaphore::new(MAX_DRAINING))
}

/// Run `request` (one request that reads its whole body; `method` and `url` describe it) as its
/// own task, for a caller that may stop waiting at its deadline. When the caller gives up, the
/// request may finish for [`DRAIN_GRACE`] more if one of the handle's [`MAX_DRAINING`] places is
/// free then, so its connection returns to the pool warm, and is stopped after that; without a
/// place it's stopped at once.
pub(crate) async fn outliving<T: Send + 'static>(
    drain: &Drain,
    method: &Method,
    url: String,
    request: impl std::future::Future<Output = Result<T>> + Send + 'static,
) -> Result<T> {
    let mut task = Detached {
        task: Some(tokio::spawn(request)),
        drain: drain.clone(),
    };
    let joined = task.task.as_mut().expect("the task is set").await;
    task.task = None;
    match joined {
        Ok(result) => result,
        Err(err) if err.is_panic() => std::panic::resume_unwind(err.into_panic()),
        Err(err) => Err(Error::Connection {
            method: method.to_string(),
            url,
            cause: err.to_string(),
        }),
    }
}

/// A request task whose caller may stop waiting for it (dropped before it finished).
struct Detached<T: Send + 'static> {
    task: Option<tokio::task::JoinHandle<T>>,
    drain: Drain,
}

impl<T: Send + 'static> Drop for Detached<T> {
    fn drop(&mut self) {
        let Some(task) = self.task.take() else { return };
        if task.is_finished() {
            return;
        }
        // The caller gave up: a place is taken now, not at the start, so calls that finished in
        // time never keep a slow one from draining.
        let abort = task.abort_handle();
        match (
            self.drain.clone().try_acquire_owned(),
            tokio::runtime::Handle::try_current(),
        ) {
            (Ok(place), Ok(runtime)) => {
                runtime.spawn(async move {
                    let _place = place;
                    if tokio::time::timeout(DRAIN_GRACE, task).await.is_err() {
                        abort.abort();
                    }
                });
            }
            _ => abort.abort(),
        }
    }
}

/// A model deployed on Gradiated Cloud. [`crate::Client::model`] returns one for discovery; the
/// shape handles build on it. Creating one makes no network call.
#[derive(Clone)]
pub struct DeployedModel {
    pub reference: ModelRef,
    pub timeout: Duration,
    pub max_retries: u32,
    pub(crate) shape: Option<&'static str>,
    transport: Transport,
    state: Arc<Mutex<State>>,
    drain: Drain,
}

#[derive(Default)]
struct State {
    identity: Option<Identity>,
    contract: Option<(Contract, Instant)>,
    checked: Option<String>,
    refreshing: bool,
}

impl std::fmt::Debug for DeployedModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeployedModel")
            .field("reference", &self.reference.to_string())
            .finish()
    }
}

impl DeployedModel {
    pub(crate) fn new(
        transport: &Transport,
        name: &str,
        shape: Option<&'static str>,
    ) -> Result<Self> {
        let mut transport = transport.clone();
        let max_retries = transport.max_retries;
        transport.max_retries = 0;
        Ok(DeployedModel {
            reference: ModelRef::parse(name)?,
            timeout: DEFAULT_MODEL_TIMEOUT,
            max_retries,
            shape,
            transport,
            state: Arc::default(),
            drain: drain(),
        })
    }

    /// The deployed version's contract (cached for [`CONTRACT_TTL`]; `refresh` re-reads it).
    pub async fn contract(&self, refresh: bool) -> Result<Contract> {
        if refresh {
            self.forget();
        }
        self.with_timeout(None, self.current_contract()).await
    }

    /// The deployed version's shape: `decision`, `router`, `chat`, ...
    pub async fn kind(&self) -> Result<String> {
        Ok(self.contract(false).await?.kind)
    }

    /// The model's versions, newest first (the Cloud API's version records).
    pub async fn versions(&self) -> Result<Vec<crate::deploy::ModelVersion>> {
        let identity = self.identity().await?;
        let data: Value = self
            .get(&format!("{}/versions", self.model_path(&identity)))
            .await?;
        Ok(
            serde_json::from_value(data.get("data").cloned().unwrap_or(Value::Array(vec![])))
                .unwrap_or_default(),
        )
    }

    pub(crate) fn forget(&self) {
        let mut s = self.state.lock().unwrap();
        s.contract = None;
        s.checked = None;
    }

    pub(crate) async fn with_timeout<T>(
        &self,
        timeout: Option<Duration>,
        work: impl std::future::Future<Output = Result<T>>,
    ) -> Result<T> {
        match tokio::time::timeout(timeout.unwrap_or(self.timeout), work).await {
            Ok(result) => result,
            Err(_) => Err(model_error(
                ModelErrorKind::DeadlineExceeded,
                "timeout",
                format!("{} didn't answer within the timeout", self.reference),
                None,
            )),
        }
    }

    /// The cached contract (stale too, while a background refresh runs), else a load.
    pub(crate) async fn current_contract(&self) -> Result<Contract> {
        let cached = {
            let mut s = self.state.lock().unwrap();
            match &s.contract {
                Some((c, at)) if at.elapsed() < CONTRACT_TTL => return Ok(c.clone()),
                Some((c, _)) => {
                    let c = c.clone();
                    if !s.refreshing {
                        s.refreshing = true;
                        let this = self.clone();
                        tokio::spawn(async move {
                            let _ = this.load().await;
                            this.state.lock().unwrap().refreshing = false;
                        });
                    }
                    Some(c)
                }
                None => None,
            }
        };
        match cached {
            Some(c) => Ok(c),
            None => self.load().await,
        }
    }

    async fn load(&self) -> Result<Contract> {
        let contract = self.fetch_contract().await?;
        self.state.lock().unwrap().contract = Some((contract.clone(), Instant::now()));
        Ok(contract)
    }

    /// The contract checked against the local typing once per version: structural drift is
    /// `ContractMismatch`, wording drift a logged warning.
    pub(crate) async fn checked_contract(
        &self,
        check: impl Fn(&Contract) -> ContractCheck,
    ) -> Result<Contract> {
        let contract = self.current_contract().await?;
        if let Some(shape) = self.shape {
            if contract.kind != shape {
                return Err(model_error(
                    ModelErrorKind::NotFound,
                    &format!("not_a_{}", shape),
                    format!(
                        "{} is a {} model, not a {} model",
                        self.reference, contract.kind, shape
                    ),
                    None,
                ));
            }
        }
        let key = format!("{}{}", contract.fingerprint, contract.version_id);
        if self.state.lock().unwrap().checked.as_deref() != Some(&key) {
            let result = check(&contract).into_result()?;
            for w in &result.warnings {
                log::warn!("{}@{}: {}", contract.model, contract.version, w);
            }
            self.state.lock().unwrap().checked = Some(key);
        }
        Ok(contract)
    }

    pub(crate) async fn identity(&self) -> Result<Identity> {
        if let Some(id) = self.state.lock().unwrap().identity.clone() {
            return Ok(id);
        }
        let whoami: Value = self.get("/v1/whoami").await?;
        let mode = whoami
            .get("deployment_mode")
            .and_then(Value::as_str)
            .unwrap_or("self-hosted");
        if mode != "cloud" {
            return Err(model_error(ModelErrorKind::NotFound, "cloud_only", format!("deployed models are served on Gradiated Cloud only; this is a {} grad server. Download the artifact and use the reference loaders in docs/ARTIFACT_FORMATS.md instead", mode), None));
        }
        let credential: Value = self.get("/api/v1/credentials/current").await?;
        let text = |v: &Value, k: &str| {
            v.get(k)
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        };
        let (Some(workspace_id), Some(org)) = (
            text(&credential, "workspace_id").or_else(|| text(&whoami, "workspace_id")),
            text(&credential, "organization_slug"),
        ) else {
            return Err(model_error(
                ModelErrorKind::NotFound,
                "cloud_only",
                "could not resolve the workspace and organization of this API key".into(),
                None,
            ));
        };
        let id = Identity { workspace_id, org };
        self.state.lock().unwrap().identity = Some(id.clone());
        Ok(id)
    }

    async fn fetch_contract(&self) -> Result<Contract> {
        let identity = self.identity().await?;
        if let Some(org) = self.reference.org.as_ref().filter(|o| **o != identity.org) {
            return Err(model_error(
                ModelErrorKind::NotFound,
                "not_found",
                format!(
                    "{} belongs to another organization ({}) than this API key ({})",
                    self.reference, org, identity.org
                ),
                None,
            ));
        }
        let base = self.model_path(&identity);
        let reference = match &self.reference.version {
            Some(v) => v.clone(),
            None => {
                let task: Value = self.get(&base).await?;
                task.get("production_version_id").and_then(Value::as_str).filter(|v| !v.is_empty()).map(str::to_string).ok_or_else(|| {
                    model_error(ModelErrorKind::NotFound, "no_production_version", format!("{} has no production version: deploy one (Client::deploy or `grad deploy`) or pin a version", self.reference), None)
                })?
            }
        };
        let version: Value = self
            .get(&format!("{}/versions/{}", base, seg(&reference)))
            .await?;
        let adapter = version.get("adapter").cloned().unwrap_or(Value::Null);
        let mut definitions = None;
        // Versions published before the wording was kept have type and options only: the
        // trained wording comes from the source artifact's manifest.
        let questions = version
            .get("contract")
            .and_then(|c| c.get("decision"))
            .and_then(|d| d.get("questions"))
            .or_else(|| {
                (adapter.get("format").and_then(Value::as_str) == Some("decision_bundle"))
                    .then(|| adapter.get("questions"))
                    .flatten()
            })
            .and_then(Value::as_object);
        if let Some(questions) = questions {
            let worded = questions.values().all(|v| v.get("criteria").is_some());
            if !worded {
                if let Some(artifact) = adapter
                    .get("source")
                    .and_then(|s| s.get("artifact_id"))
                    .and_then(Value::as_str)
                {
                    let manifest: Option<Value> = self
                        .get(&format!("/v1/artifacts/{}", seg(artifact)))
                        .await
                        .ok();
                    definitions = manifest
                        .and_then(|m| m.get("manifest").and_then(|m| m.get("questions")).cloned());
                }
            }
        }
        contract_from_version(
            &self.reference.model,
            &identity.org,
            &version,
            definitions.as_ref(),
        )
        .map_err(|e| model_error(ModelErrorKind::Unavailable, "invalid_contract", e, None))
    }

    fn model_path(&self, identity: &Identity) -> String {
        format!(
            "/api/v1/workspaces/{}/models/{}",
            seg(&identity.workspace_id),
            seg(&self.reference.model)
        )
    }

    async fn get(&self, path: &str) -> Result<Value> {
        self.transport.require_workspace_key()?;
        let mut t = self.transport.clone();
        t.max_retries = self.max_retries;
        t.json(Req::get(path))
            .await
            .map_err(|e| typed(e, &self.reference.to_string()))
    }

    /// One inference request (idempotent): transient failures are retried with backoff (the
    /// caller's timeout bounds them); failures are typed. A 4xx drops the cached contract.
    pub(crate) async fn post(
        &self,
        path: &str,
        body: Value,
        deadline: Instant,
    ) -> Result<(Value, Option<String>, HeaderMap)> {
        let mut attempt = 0;
        loop {
            let transport = self.transport.clone();
            let req = Req::new(Method::POST, path)
                .json(body.clone())
                .retry_lost_connection(deadline);
            let url = transport.shown_url(&req);
            let result = outliving(&self.drain, &Method::POST, url, async move {
                let resp = transport.send(&req).await?;
                let id = resp
                    .headers()
                    .get(GENERATION_ID_HEADER)
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string);
                let headers = resp.headers().clone();
                // The whole body is read, so the connection goes back to the pool.
                Ok((id, headers, resp.bytes().await.ok()))
            })
            .await;
            let err = match result {
                Ok((id, headers, body)) => {
                    let data = body
                        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
                        .ok_or_else(|| {
                            model_error(
                                ModelErrorKind::Unavailable,
                                "invalid_response",
                                format!("{} answered with invalid JSON", self.reference),
                                None,
                            )
                        })?;
                    return Ok((data, id, headers));
                }
                Err(err) => err,
            };
            let status = err.status();
            let transient = matches!(status, 408 | 429 | 500 | 502 | 503 | 504)
                || matches!(err, Error::Connection { .. });
            if transient && attempt < self.max_retries {
                let hinted = err.api().and_then(|b| b.retry_after);
                let backoff = hinted.unwrap_or_else(|| {
                    Duration::from_millis((500u64 << attempt.min(4)).min(8_000))
                });
                if backoff <= Duration::from_secs(60) {
                    tokio::time::sleep(backoff).await;
                    attempt += 1;
                    continue;
                }
            }
            if (400..500).contains(&status) && status != 429 {
                self.forget();
            }
            return Err(typed(err, &self.reference.to_string()));
        }
    }
}

/// `call` over `items` with at most `concurrency` in flight; results in input order, the first
/// failure (in input order) returned after every call has finished.
pub(crate) async fn run_many<T, R, F, Fut>(
    items: Vec<T>,
    concurrency: usize,
    call: F,
) -> Result<Vec<R>>
where
    F: Fn(T) -> Fut,
    Fut: std::future::Future<Output = Result<R>>,
{
    let semaphore = Arc::new(tokio::sync::Semaphore::new(concurrency.max(1)));
    let futures = items.into_iter().map(|item| {
        let semaphore = semaphore.clone();
        let fut = call(item);
        async move {
            let _permit = semaphore
                .acquire()
                .await
                .expect("semaphore is never closed");
            fut.await
        }
    });
    let mut out = Vec::new();
    let results = join_all(futures).await;
    for r in results {
        out.push(r?);
    }
    Ok(out)
}

async fn join_all<F: std::future::Future>(futures: impl IntoIterator<Item = F>) -> Vec<F::Output> {
    let pinned: Vec<std::pin::Pin<Box<F>>> = futures.into_iter().map(Box::pin).collect();
    let mut slots: Vec<Option<F::Output>> = pinned.iter().map(|_| None).collect();
    let mut pending = pinned.into_iter().map(Some).collect::<Vec<_>>();
    std::future::poll_fn(move |cx| {
        let mut done = true;
        for (i, slot) in pending.iter_mut().enumerate() {
            if let Some(fut) = slot {
                match fut.as_mut().poll(cx) {
                    std::task::Poll::Ready(v) => {
                        slots[i] = Some(v);
                        *slot = None;
                    }
                    std::task::Poll::Pending => done = false,
                }
            }
        }
        if done {
            std::task::Poll::Ready(
                std::mem::take(&mut slots)
                    .into_iter()
                    .map(|s| s.expect("every future finished"))
                    .collect(),
            )
        } else {
            std::task::Poll::Pending
        }
    })
    .await
}

/// Input tokens a call used.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(default)]
pub struct Usage {
    pub input_tokens: u64,
    pub cached_input_tokens: u64,
    pub output_tokens: u64,
}

pub(crate) fn system_one_request_id(headers: &reqwest::header::HeaderMap) -> Option<String> {
    headers
        .get("x-request-id")
        .or_else(|| headers.get("x-typesafe-request-id"))
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned)
}

pub(crate) fn system_one_latency(
    data: &Value,
    headers: &reqwest::header::HeaderMap,
) -> Option<f64> {
    if let Some(ms) = data["latency_ms"]
        .as_f64()
        .filter(|ms| ms.is_finite() && *ms >= 0.0)
    {
        return Some(ms);
    }
    let timing = headers.get("server-timing")?.to_str().ok()?;
    timing.split(',').find_map(|metric| {
        let (name, params) = metric.split_once(';')?;
        if name.trim() != "systemone" {
            return None;
        }
        params.split(';').find_map(|param| {
            let (key, value) = param.split_once('=')?;
            if key.trim() != "dur" {
                return None;
            }
            value
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|ms| ms.is_finite() && *ms >= 0.0)
        })
    })
}
