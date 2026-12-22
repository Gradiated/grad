#![doc = include_str!("../README.md")]

#[doc(hidden)]
pub mod agent_tools;
pub mod config;
pub mod contracts;
pub mod decisions;
pub mod deploy;
pub mod deployed;
pub mod deploying;
pub mod download;
pub mod error;
pub mod events;
mod format;
mod login;
#[rustfmt::skip]
pub mod generated;
pub mod models;
pub mod recipes;
mod resources;
pub mod router_input;
mod routing;
pub mod schemas;
pub mod sse;
pub mod trainer;
mod transport;
pub mod usage;
mod util;

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, RwLock};
use std::time::Duration;

pub use config::{
    ConfigFile, ConfigInputs, ConfigLock, Profile, ResolvedConfig, Source as ConfigSource,
};
pub use contracts::{
    canonical_json, check_router, fingerprint, Contract, ContractCheck, ContractQuestion,
    ModelError, ModelErrorKind,
};
pub use decisions::{check_decision, Answer, DecideOptions, DecisionModel, DecisionResult};
pub use deploy::{
    CloudCredential, Deployments, ModelVersion, Published, Qualification, ServedModel,
};
pub use deployed::{DeployedModel, ModelRef, Usage as ModelUsage, DEFAULT_MODEL_TIMEOUT};
pub use deploying::{DeployOptions, Deployment};
pub use download::{DownloadOptions, DownloadedArtifact, ExtractLimits};
pub use error::{ApiErrorBody, Error, Result};
pub use events::{
    AttemptEvent, AttemptKind, CheckpointEvent, CompletedEvent, EventMeta, GpuInfo, MessageEvent,
    PhaseEvent, RunEvent, RunEventStream, RunEventsPage, RunMetricEvent, MAX_EVENT_RECONNECTS,
};
pub use models::*;
pub use recipes::GRPORecipe;
pub use resources::*;
pub use router_input::{RouterFormat, RouterInput};
pub use routing::{
    candidates_of, Candidate, Router, RouterInfo, RouterOptions, RouterSelection, SelectOptions,
    DEFAULT_ROUTER_TIMEOUT, ROUTER_INFO_LOAD_TIMEOUT, ROUTER_INFO_TTL,
};
pub use schemars;
pub use schemas::{DecisionSchemaError, LocalQuestion};
pub use sse::{SseEvent, SseParser};
pub use trainer::{
    audio_part, audio_part_from_file, decode_float32, decode_int32, extract_media, float32_tensor,
    image_part, image_part_from_file, int32_tensor, media_audio_part, media_image_part, AdamW,
    Datum, DecodedSessionSegment, DecodedSessionTrajectory, EndpointOptions, ForwardOutput, Loss,
    OpFuture, OpOptions, OpOutput, Prompt, Rendered, Sample, SampleDelta, SampleFuture,
    SampleGroup, SampleOptions, SampleStream, SamplingClient, SaveStateOptions,
    SessionTrajectoryUsage, Snapshot, SnapshotInfo, SnapshotOutput, SnapshotSampleOptions,
    TrainerEndpoint, TrainerOptions, TrainerSession,
};
pub use usage::{UsageBound, UsageQuery, UsageSummaryQuery};
pub use util::sha256_hex;

/// Default timeout for one JSON HTTP attempt.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);
/// Default number of retries for retryable failures.
pub const DEFAULT_MAX_RETRIES: u32 = 2;

/// Client for the grad API. Cheap to clone; clones share one connection pool.
#[derive(Clone)]
pub struct Client {
    transport: transport::Transport,
    resolved: ResolvedConfig,
}

impl std::fmt::Debug for Client {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Client")
            .field("base_url", &self.transport.base_url)
            .field(
                "api_key",
                &self.transport.api_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("timeout", &self.transport.timeout)
            .field("max_retries", &self.transport.max_retries)
            .finish()
    }
}

impl Default for Client {
    fn default() -> Self {
        Self::new()
    }
}

/// Builder for [`Client`] with eager validation.
#[derive(Debug, Clone, Default)]
pub struct ClientBuilder {
    inputs: ConfigInputs,
    timeout: Option<Duration>,
    connect_timeout: Option<Duration>,
    read_timeout: Option<Duration>,
    max_retries: Option<u32>,
    retry_base: Option<Duration>,
    login_token: bool,
    disable_sdk_login: bool,
    token_refresher: Option<transport::TokenRefresher>,
}

impl ClientBuilder {
    /// Base URL (default: env `GRADIATED_BASE_URL`, then config file, then `https://api.gradiated.com`).
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.inputs.base_url = Some(url.into());
        self
    }

    /// API key (default: env `GRADIATED_API_KEY`, then config file).
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.inputs.api_key = Some(key.into());
        self
    }

    /// The CLI owns its own login, including when its profile is incomplete.
    #[doc(hidden)]
    pub fn without_sdk_login(mut self) -> Self {
        self.disable_sdk_login = true;
        self
    }

    /// The `grad` CLI's own login: send `token` (a `grada_` access token) as the bearer.
    #[doc(hidden)]
    pub fn cli_login_token(mut self, token: impl Into<String>) -> Self {
        self.inputs.api_key = Some(token.into());
        self.login_token = true;
        self
    }

    /// The `grad` CLI's OAuth refresher for long-running commands: called before
    /// authenticated requests (`force = false`) and once after a 401 (`force = true`),
    /// receiving the currently held/sent access token so tokens rotated by another
    /// process can be reused without another exchange.
    #[doc(hidden)]
    pub fn cli_login_token_refresher<F, Fut>(mut self, refresher: F) -> Self
    where
        F: Fn(bool, Option<String>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = std::result::Result<Option<String>, String>> + Send + 'static,
    {
        self.token_refresher = Some(transport::TokenRefresher {
            refresh: Arc::new(move |force, current| {
                Box::pin(refresher(force, current)) as Pin<Box<dyn Future<Output = _> + Send>>
            }),
            reject_sdk_grant: None,
        });
        self
    }

    /// Use a named profile from the config file (wins over the environment).
    pub fn profile(mut self, name: impl Into<String>) -> Self {
        self.inputs.profile = Some(name.into());
        self
    }

    /// Read the config file from `path` instead of the default location.
    pub fn config_path(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.inputs.config_path = Some(path.into());
        self
    }

    /// Ignore `GRADIATED_*` environment variables.
    pub fn ignore_env(mut self, yes: bool) -> Self {
        self.inputs.ignore_env = yes;
        self
    }

    /// Ignore the config file.
    pub fn ignore_config_file(mut self, yes: bool) -> Self {
        self.inputs.ignore_file = yes;
        self
    }

    /// Timeout for one JSON HTTP attempt (default 60 s). CLI login renewal
    /// runs before the attempt and has a separate timeout. Downloads and SSE use idle timeouts.
    pub fn timeout(mut self, d: Duration) -> Self {
        self.timeout = Some(d);
        self
    }

    /// TCP/TLS connect timeout (default 10 s).
    pub fn connect_timeout(mut self, d: Duration) -> Self {
        self.connect_timeout = Some(d);
        self
    }

    /// Maximum idle time between reads of a response body (default 120 s).
    pub fn read_timeout(mut self, d: Duration) -> Self {
        self.read_timeout = Some(d);
        self
    }

    /// Retries for retryable failures (default 2).
    pub fn max_retries(mut self, n: u32) -> Self {
        self.max_retries = Some(n);
        self
    }

    /// Base delay of the retry backoff (default 500 ms).
    pub fn retry_base_delay(mut self, d: Duration) -> Self {
        self.retry_base = Some(d);
        self
    }

    /// Resolve configuration and build the client.
    pub fn build(self) -> Result<Client> {
        let (resolved, session) = config::resolve_with_login(&self.inputs)?;
        let token_refresher = self.token_refresher.or_else(|| {
            session
                .filter(|_| !self.disable_sdk_login && !self.login_token)
                .map(|id| login::refresher(&resolved, id))
        });
        if !self.login_token {
            config::refuse_login_tokens(resolved.api_key.as_deref())?;
        }
        let base = config::request_base_url(&resolved.base_url)?;
        let http = transport::build_http(
            self.connect_timeout.unwrap_or(Duration::from_secs(10)),
            self.read_timeout.unwrap_or(Duration::from_secs(120)),
            transport::pool_idle_timeout(&resolved.base_url),
        );
        let live_token = token_refresher
            .as_ref()
            .map(|_| Arc::new(RwLock::new(resolved.api_key.clone().unwrap_or_default())));
        Ok(Client {
            transport: transport::Transport {
                http,
                base: Some(base),
                base_url: resolved.base_url.clone(),
                api_key: resolved.api_key.clone(),
                live_token,
                is_login_token: self.login_token,
                token_refresher,
                timeout: self.timeout.unwrap_or(DEFAULT_TIMEOUT),
                max_retries: self.max_retries.unwrap_or(DEFAULT_MAX_RETRIES),
                retry_base: self.retry_base.unwrap_or(Duration::from_millis(500)),
                deferred: None,
                auth_hint: resolved.note.clone(),
                no_auth: resolved.api_key.is_none()
                    && resolved.api_key_source == ConfigSource::Argument,
            },
            resolved,
        })
    }
}

impl Client {
    /// A client configured from the environment and the config file.
    ///
    /// Configuration problems (a malformed config file, an invalid
    /// `GRADIATED_BASE_URL`) are reported by the first request; use
    /// [`Client::builder`] to get them eagerly.
    pub fn new() -> Self {
        match Client::builder().build() {
            Ok(c) => c,
            Err(e) => Client::broken(e.to_string()),
        }
    }

    /// A builder for explicit configuration.
    pub fn builder() -> ClientBuilder {
        ClientBuilder::default()
    }

    fn broken(msg: String) -> Self {
        Client {
            transport: transport::Transport {
                http: transport::build_http(
                    Duration::from_secs(10),
                    Duration::from_secs(120),
                    transport::pool_idle_timeout(config::DEFAULT_BASE_URL),
                ),
                base: None,
                base_url: config::DEFAULT_BASE_URL.into(),
                api_key: None,
                live_token: None,
                is_login_token: false,
                token_refresher: None,
                timeout: DEFAULT_TIMEOUT,
                max_retries: DEFAULT_MAX_RETRIES,
                retry_base: Duration::from_millis(500),
                deferred: Some(msg),
                auth_hint: None,
                no_auth: false,
            },
            resolved: ResolvedConfig {
                base_url: config::DEFAULT_BASE_URL.into(),
                base_url_source: ConfigSource::Default,
                api_key: None,
                api_key_source: ConfigSource::Unset,
                profile: config::DEFAULT_PROFILE.into(),
                config_path: None,
                note: None,
            },
        }
    }

    /// Use this API key.
    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        let key = key.into();
        self.transport.api_key = Some(key.clone());
        self.transport.live_token = None;
        self.transport.is_login_token = false;
        self.transport.token_refresher = None;
        self.transport.auth_hint = None;
        self.resolved.api_key = Some(key);
        self.resolved.api_key_source = ConfigSource::Argument;
        self
    }

    /// Use this base URL.
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        let url = config::normalize_base_url(&url.into());
        match config::request_base_url(&url) {
            Ok(base) => {
                // A profile key or CLI login token/refresher stays bound to the server it was configured for.
                if url != self.resolved.base_url {
                    self.transport.live_token = None;
                    self.transport.token_refresher = None;
                    if matches!(self.resolved.api_key_source, ConfigSource::Profile(_))
                        || self.transport.is_login_token
                    {
                        self.transport.api_key = None;
                        self.transport.is_login_token = false;
                        self.resolved.api_key = None;
                        self.resolved.api_key_source = ConfigSource::Unset;
                    }
                }
                if self
                    .transport
                    .deferred
                    .as_deref()
                    .is_some_and(|m| m.contains("base URL"))
                {
                    self.transport.deferred = None;
                }
                self.transport.base = Some(base);
            }
            Err(e) => self.transport.deferred = Some(e.to_string()),
        }
        self.transport.base_url = url.clone();
        self.resolved.base_url = url;
        self.resolved.base_url_source = ConfigSource::Argument;
        self
    }

    /// Timeout for one JSON HTTP attempt, excluding CLI login renewal.
    pub fn with_timeout(mut self, d: Duration) -> Self {
        self.transport.timeout = d;
        self
    }

    /// Retries for retryable failures.
    pub fn with_max_retries(mut self, n: u32) -> Self {
        self.transport.max_retries = n;
        self
    }

    /// The base URL requests go to.
    pub fn base_url(&self) -> &str {
        &self.transport.base_url
    }

    /// Whether an API key is configured. A CLI login grant is separate.
    pub fn has_api_key(&self) -> bool {
        self.transport.api_key.is_some()
    }

    /// How the configuration was resolved (sources, profile, config path).
    pub fn resolved_config(&self) -> &ResolvedConfig {
        &self.resolved
    }

    /// The current bearer token in use (the live refreshed OAuth token for CLI
    /// login sessions, otherwise the configured API key).
    #[doc(hidden)]
    pub fn current_token(&self) -> Option<String> {
        self.transport.current_token()
    }

    pub(crate) fn t(&self) -> &transport::Transport {
        &self.transport
    }

    /// `GET /health/ready`: whether the server and its database are ready.
    pub async fn health(&self) -> Result<serde_json::Value> {
        let mut req = transport::Req::get("/health/ready");
        req.auth = false;
        self.transport.json(req).await
    }

    /// A router deployed on Gradiated Cloud (`name`, `name@version`, or `org/name[/version]`),
    /// typed by its candidate type `M`: `String`, or a `#[derive(Deserialize, JsonSchema)]` enum
    /// of model IDs whose variants are the candidates (checked against the deployed router's).
    /// [`Router::select`] fails open to `options.fallback` (default the trained fallback). Makes
    /// no network call.
    ///
    /// ```no_run
    /// # async fn run() -> grad::Result<()> {
    /// let client = grad::Client::new();
    /// let router = client.router::<String>("support-router", grad::RouterOptions::new("openai/gpt-5.5"))?;
    /// let pick = router.select(&[serde_json::json!({"role": "user", "content": "hi"})], Default::default()).await?;
    /// # Ok(()) }
    /// ```
    pub fn router<M: Candidate>(&self, name: &str, options: RouterOptions) -> Result<Router<M>> {
        Router::new(&self.transport, name, options)
    }

    /// A decision model deployed on Gradiated Cloud (`name`, `name@version`), typed by `T`: a
    /// serde + schemars type whose fields are its questions (see [`schemas`]). Makes no network
    /// call. The first `decide` checks `T` against the deployed version. Field descriptions are
    /// optional when the deployed version provides the trained wording.
    pub fn decision<
        T: schemars::JsonSchema + serde::de::DeserializeOwned + serde::Serialize + Clone,
    >(
        &self,
        name: &str,
    ) -> Result<DecisionModel<T>> {
        let questions =
            schemas::questions_for_inference::<T>().map_err(|e| Error::InvalidInput(e.message))?;
        Ok(DecisionModel::new(
            DeployedModel::new(&self.transport, name, Some("decision"))?,
            questions,
        ))
    }

    /// Any deployed model, untyped: its `kind`, `contract` and `versions`.
    pub fn model(&self, name: &str) -> Result<DeployedModel> {
        DeployedModel::new(&self.transport, name, None)
    }

    /// Compare decision schema `T` with a deployed version, as `grad check` does.
    pub async fn check_decision<T: schemars::JsonSchema>(
        &self,
        name: &str,
    ) -> Result<ContractCheck> {
        let questions =
            schemas::questions_for_inference::<T>().map_err(|e| Error::InvalidInput(e.message))?;
        let contract = self.model(name)?.contract(false).await?;
        Ok(check_decision(&questions, &contract))
    }

    /// `GET /v1/whoami`: identify the authenticated workspace, auth kind, and deployment mode.
    pub async fn whoami(&self) -> Result<WhoamiResponse> {
        self.transport.json(transport::Req::get("/v1/whoami")).await
    }

    /// Small training state archives for self-hosted administrators.
    pub async fn export_state(&self, id: &str) -> Result<serde_json::Value> {
        util::check_path_param("id", id)?;
        self.transport
            .json(transport::Req::get(format!(
                "/v1/checkpoints/{}/state",
                util::encode_segment(id)
            )))
            .await
    }

    /// Create a project or resolve the same slug and origin.
    pub async fn create_project(&self, slug: &str) -> Result<serde_json::Value> {
        self.transport
            .json(transport::Req::post("/v1/projects").json(serde_json::json!({"slug":slug})))
            .await
    }

    pub async fn projects(&self) -> Result<serde_json::Value> {
        self.transport
            .json(transport::Req::get("/v1/projects"))
            .await
    }

    /// The selected execution includes its private launch inputs.
    pub async fn project_runs(
        &self,
        project: &str,
        run: Option<&str>,
    ) -> Result<serde_json::Value> {
        util::check_path_param("project", project)?;
        let path = format!("/v1/projects/{}/runs", util::encode_segment(project));
        let mut req = transport::Req::get(path);
        if let Some(id) = run {
            req = req.param("run_id", id);
        }
        self.transport.json(req).await
    }

    pub fn models(&self) -> Models<'_> {
        Models { c: self }
    }
    pub fn keys(&self) -> Keys<'_> {
        Keys { c: self }
    }
    pub fn datasets(&self) -> Datasets<'_> {
        Datasets { c: self }
    }
    /// Versioned Harbor and sandbox environment registry (`/v1/environments`).
    pub fn environments(&self) -> Environments<'_> {
        Environments { c: self }
    }
    pub fn imports(&self) -> Imports<'_> {
        Imports { c: self }
    }
    pub fn runs(&self) -> Runs<'_> {
        Runs { c: self }
    }
    pub fn checkpoints(&self) -> Checkpoints<'_> {
        Checkpoints { c: self }
    }
    pub fn artifacts(&self) -> Artifacts<'_> {
        Artifacts { c: self }
    }
    pub fn evals(&self) -> Evals<'_> {
        Evals { c: self }
    }
    /// Billed usage records (`GET /v1/usage`).
    pub fn usage(&self) -> UsageLedger<'_> {
        UsageLedger { c: self }
    }
    /// Integrations: connections to Langfuse, Hugging Face, W&B, ... used by sources, HF
    /// imports and loggers. Credentials are write-only.
    pub fn integrations(&self) -> Integrations<'_> {
        Integrations { c: self }
    }
    /// Observability sources that sync traces and feedback into datasets.
    pub fn sources(&self) -> Sources<'_> {
        Sources { c: self }
    }
    /// Content-addressed multimodal media uploads (`POST /v1/media`).
    pub fn media(&self) -> Media<'_> {
        Media { c: self }
    }
    /// Trainers: LoRAs a client drives op by op.
    pub fn trainers(&self) -> Trainers<'_> {
        Trainers { c: self }
    }
    /// Open a decoupled sample-only client (`mode: "sample"`) on a base model or artifact.
    pub async fn open_sampler(
        &self,
        model: &str,
        o: &TrainerOptions,
    ) -> Result<SamplingClient<'_>> {
        self.trainers().open_sampler(model, o).await
    }
}

pub(crate) fn enc(e: serde_json::Error) -> Error {
    Error::InvalidInput(format!("could not encode request: {}", e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_never_prints_the_key() {
        let builder = Client::builder()
            .ignore_env(true)
            .ignore_config_file(true)
            .base_url("http://127.0.0.1:1")
            .api_key("grad_super_secret");
        let builder_dbg = format!("{:?}", builder);
        assert!(
            !builder_dbg.contains("grad_super_secret"),
            "{}",
            builder_dbg
        );
        assert!(builder_dbg.contains("REDACTED"));
        let c = builder.build().unwrap();
        let dbg = format!("{:?} {:?}", c, c.resolved_config());
        assert!(!dbg.contains("grad_super_secret"), "{}", dbg);
        assert!(dbg.contains("REDACTED"));
    }

    #[test]
    fn invalid_base_url_reports_the_input_without_a_request_separator() {
        for url in ["localhost:8080", "https://example.test?query"] {
            let client = Client::builder().ignore_env(true).ignore_config_file(true);
            let error = client.base_url(url).build().unwrap_err().to_string();
            assert!(error.contains(&format!("'{url}'")), "{error}");
            let updated = Client::new().with_base_url(url);
            assert_eq!(updated.transport.deferred.as_deref(), Some(error.as_str()));
        }
    }

    #[test]
    fn new_defers_configuration_errors() {
        let c = Client::new().with_base_url("not a url");
        assert!(c.transport.deferred.is_some());
        let c = c.with_base_url("http://127.0.0.1:9");
        assert!(c.transport.deferred.is_none());
        assert_eq!(c.base_url(), "http://127.0.0.1:9");
    }

    #[test]
    fn with_base_url_clears_cli_login_token_and_refresher() {
        let c = Client::builder()
            .ignore_env(true)
            .ignore_config_file(true)
            .base_url("https://api.a.example")
            .cli_login_token("grada_secret_for_a")
            .cli_login_token_refresher(|_, _| async { Ok(Some("grada_other".into())) })
            .build()
            .unwrap();
        assert_eq!(
            c.resolved_config().api_key.as_deref(),
            Some("grada_secret_for_a")
        );
        assert!(c.transport.live_token.is_some());
        assert!(c.transport.token_refresher.is_some());

        // Switching to a different server drops the CLI login token, live token, and refresher.
        let moved = c.with_base_url("https://evil.example");
        assert!(moved.resolved_config().api_key.is_none());
        assert!(moved.transport.api_key.is_none());
        assert!(moved.transport.live_token.is_none());
        assert!(moved.transport.token_refresher.is_none());
        assert_eq!(moved.resolved_config().api_key_source, ConfigSource::Unset);
    }
}
