//! Request and response models: the generated OpenAPI models (`crate::generated`)
//! plus the few helpers and façade-only types the SDK adds on top.

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use crate::generated::*;

/// One locally computed score for `POST /v1/evals/{id}/scores`.
pub type LocalScore = PostEvalScoresRequestScoresItem;

/// Token/cost usage reported on one client-posted env-eval output.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ClientEvalOutputUsage {
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
}

/// One client-posted rollout output for `POST /v1/evals/{id}/outputs`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ClientEvalOutputInput {
    /// Confirm the settings used for this rollout when the evaluation pins them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<EvalEnvConfigThinking>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preserve_thinking: Option<bool>,
    pub model: String,
    pub task_index: i64,
    pub task_id: String,
    pub sample_index: i64,
    pub record: serde_json::Map<String, Value>,
    pub input: Vec<serde_json::Map<String, Value>>,
    pub output: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expected_output: Option<Value>,
    pub scores: std::collections::BTreeMap<String, f64>,
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trajectory: Option<EvalTrajectory>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<ClientEvalOutputUsage>,
}

/// Response from `POST /v1/evals/{id}/outputs`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PostEvalOutputsResponse {
    pub accepted: i64,
    pub generated: i64,
}

/// Content-addressed media metadata returned by `POST /v1/media` and `GET /v1/media/{id}`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MediaObject {
    pub id: String,
    pub kind: MediaItemKind,
    pub mime: MediaItemMime,
    pub size_bytes: i64,
    pub sha256: String,
    pub created_at: String,
}

/// JSON request body for `POST /v1/media`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct UploadMediaRequest {
    pub kind: MediaItemKind,
    pub mime: MediaItemMime,
    pub data: String,
}

impl RunStatus {
    /// `completed`, `failed`, `cancelled`, `stopped_budget` or `stopped_balance`.
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            RunStatus::Completed
                | RunStatus::Failed
                | RunStatus::Cancelled
                | RunStatus::StoppedBudget
                | RunStatus::StoppedBalance
        )
    }
}

impl EvalStatus {
    /// `completed`, `failed` or `cancelled`.
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            EvalStatus::Completed | EvalStatus::Failed | EvalStatus::Cancelled
        )
    }
}

impl ImportStatus {
    /// `completed` or `failed`.
    pub fn is_terminal(&self) -> bool {
        matches!(self, ImportStatus::Completed | ImportStatus::Failed)
    }
}

/// A page of results with an opaque cursor for the next page.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Page<T> {
    #[serde(default = "Vec::new")]
    pub data: Vec<T>,
    #[serde(default)]
    pub next_cursor: Option<String>,
}

impl<T> Default for Page<T> {
    fn default() -> Self {
        Page {
            data: Vec::new(),
            next_cursor: None,
        }
    }
}

/// `limit`/`cursor` query for list endpoints.
#[derive(Debug, Clone, Default)]
pub struct ListParams {
    pub limit: Option<u32>,
    pub cursor: Option<String>,
}

impl ListParams {
    pub(crate) fn query(&self) -> Vec<(String, String)> {
        let mut q = Vec::new();
        if let Some(l) = self.limit {
            q.push(("limit".into(), l.to_string()));
        }
        if let Some(c) = &self.cursor {
            q.push(("cursor".into(), c.clone()));
        }
        q
    }
}

/// List filters on the wire: `status` comma-separated, absent when empty, then the set options.
fn filter_query(status: Vec<&str>, opts: &[(&str, &Option<String>)]) -> Vec<(String, String)> {
    let mut q = Vec::new();
    if !status.is_empty() {
        q.push(("status".into(), status.join(",")));
    }
    for (k, v) in opts {
        if let Some(v) = v {
            q.push(((*k).into(), v.clone()));
        }
    }
    q
}

/// Filters of [`Runs::list`](crate::Runs::list); the default lists every run.
#[derive(Debug, Clone, Default)]
pub struct RunFilter {
    /// Only runs in these statuses.
    pub status: Vec<RunStatus>,
    /// Only runs whose name contains this (any case), or whose id is exactly this.
    pub search: Option<String>,
}

impl RunFilter {
    pub(crate) fn query(&self) -> Vec<(String, String)> {
        let status = self.status.iter().map(RunStatus::as_str).collect();
        filter_query(status, &[("q", &self.search)])
    }
}

/// Filters of [`Evals::list`](crate::Evals::list); the default lists every eval.
#[derive(Debug, Clone, Default)]
pub struct EvalFilter {
    /// Only evals in these statuses.
    pub status: Vec<EvalStatus>,
    /// Only evals whose name contains this (any case), or whose id is exactly this.
    pub search: Option<String>,
}

impl EvalFilter {
    pub(crate) fn query(&self) -> Vec<(String, String)> {
        let status = self.status.iter().map(EvalStatus::as_str).collect();
        filter_query(status, &[("q", &self.search)])
    }
}

/// Filters of [`Imports::list`](crate::Imports::list); the default lists every import job.
#[derive(Debug, Clone, Default)]
pub struct ImportFilter {
    /// Only jobs in these statuses.
    pub status: Vec<ImportStatus>,
    /// Only jobs importing into this dataset.
    pub dataset: Option<String>,
}

impl ImportFilter {
    pub(crate) fn query(&self) -> Vec<(String, String)> {
        let status = self.status.iter().map(ImportStatus::as_str).collect();
        filter_query(status, &[("dataset", &self.dataset)])
    }
}

/// Filters of [`Artifacts::list`](crate::Artifacts::list); the default lists every artifact.
#[derive(Debug, Clone, Default)]
pub struct ArtifactFilter {
    /// Only this name's versions.
    pub name: Option<String>,
    /// Only artifacts whose name contains this (any case), or whose id is exactly this.
    pub search: Option<String>,
}

impl ArtifactFilter {
    pub(crate) fn query(&self) -> Vec<(String, String)> {
        filter_query(vec![], &[("name", &self.name), ("q", &self.search)])
    }
}

/// Filters of [`Runs::examples`](crate::Runs::examples): `filter` is `disagree`, `cheap`,
/// `strong`, `quality_lost` (router) or `wrong`, `low_confidence` (decision); `question` and
/// `class` narrow a decision run to one question and label; `search` looks in the messages.
#[derive(Debug, Clone, Default)]
pub struct ExamplesFilter {
    pub filter: Option<String>,
    pub search: Option<String>,
    pub question: Option<String>,
    pub class: Option<String>,
    /// A router run's examples sent to this model.
    pub pick: Option<String>,
}

impl ExamplesFilter {
    pub(crate) fn query(&self) -> Vec<(String, String)> {
        filter_query(
            vec![],
            &[
                ("filter", &self.filter),
                ("q", &self.search),
                ("question", &self.question),
                ("class", &self.class),
                ("pick", &self.pick),
            ],
        )
    }
}

/// Query for `GET /v1/runs/{id}/metrics`.
#[derive(Debug, Clone, Default)]
pub struct MetricsQuery {
    pub cursor: Option<String>,
    pub after_step: Option<i64>,
    pub limit: Option<u32>,
}

/// A newly created key; `secret` is shown once and never printed by `Debug`.
#[derive(Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CreatedApiKey {
    pub key: ApiKey,
    pub secret: String,
}

impl std::fmt::Debug for CreatedApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CreatedApiKey")
            .field("key", &self.key)
            .field("secret", &"[REDACTED]")
            .finish()
    }
}

impl HfColumnMapping {
    /// Set a column by its mapping name (`messages`, `system`, `prompt`, ...).
    pub fn set(&mut self, key: &str, column: String) -> Result<(), String> {
        let slot = match key {
            "messages" => &mut self.messages,
            "system" => &mut self.system,
            "prompt" => &mut self.prompt,
            "completion" => &mut self.completion,
            "input" => &mut self.input,
            "output" => &mut self.output,
            "chosen" => &mut self.chosen,
            "rejected" => &mut self.rejected,
            "answer" => &mut self.answer,
            "expected_output" => &mut self.expected_output,
            "tools" => &mut self.tools,
            "query" => &mut self.query,
            "positive" => &mut self.positive,
            "negatives" => &mut self.negatives,
            "scores" => &mut self.scores,
            "label" => &mut self.label,
            "id" => &mut self.id,
            "group_id" => &mut self.group_id,
            "session_id" => &mut self.session_id,
            other => {
                return Err(format!(
                    "unknown column mapping '{}' (expected messages, system, prompt, completion, input, output, chosen, rejected, answer, expected_output, tools, query, positive, negatives, scores, label, id, group_id or session_id)",
                    other
                ))
            }
        };
        *slot = Some(column);
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self == &HfColumnMapping::default()
    }
}

impl RecipeSpec {
    /// A recipe of `kind` with every parameter at its server default.
    pub fn new(kind: RecipeKind) -> Self {
        RecipeSpec {
            kind,
            ..Default::default()
        }
    }

    /// Set the base model: a catalog id, or an artifact (`name@version`) to keep training.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Decision models: train `T`'s questions, the serde + schemars type you'll call the
    /// deployed model with (`client.decision::<T>(name)`). Records then need only a state and
    /// `expected_output` keyed by field name, checked against the schema at plan time.
    pub fn schema<T: schemars::JsonSchema>(mut self) -> crate::Result<Self> {
        let questions = crate::schemas::questions_of::<T>()
            .map_err(|e| crate::Error::InvalidInput(e.message))?;
        let mut out = std::collections::BTreeMap::new();
        for q in questions {
            let mut value = q.to_json();
            if q.kind == "score" {
                // Each level's native value: labels map by value.
                value["levels"] = Value::Array(q.values.clone());
            }
            out.insert(
                q.name.clone(),
                serde_json::from_value::<crate::generated::RecipeSpecQuestionsValue>(value)
                    .map_err(|e| crate::Error::InvalidInput(e.to_string()))?,
            );
        }
        self.questions = Some(out);
        Ok(self)
    }

    /// Routers: the candidates are `M`'s variants (a `#[derive(Deserialize, JsonSchema)]` enum
    /// of model IDs), the type `client.router::<M>(name)` checks against the trained router.
    pub fn candidates<M: schemars::JsonSchema>(mut self) -> crate::Result<Self> {
        let list = crate::routing::candidates_of::<M>().ok_or_else(|| {
            crate::Error::InvalidInput(
                "candidates need an enum of model IDs; set `models` for a list".into(),
            )
        })?;
        self.models = Some(list);
        Ok(self)
    }
}

impl PlanRunRequest {
    /// Train `recipe` on `dataset` as run `name`.
    pub fn new(dataset: impl Into<String>, name: impl Into<String>, recipe: RecipeSpec) -> Self {
        PlanRunRequest {
            dataset: dataset.into(),
            name: name.into(),
            recipe,
            ..Default::default()
        }
    }

    /// Cap the run's spend (it stops with `stopped_budget` and keeps a checkpoint).
    pub fn max_cost_usd(mut self, cap: f64) -> Self {
        self.max_cost_usd = Some(cap);
        self
    }
}

impl EvalReport {
    /// The value of the selection metric (`metric_name`).
    pub fn metric(&self) -> Option<f64> {
        match self.metric_name.as_str() {
            "eval_loss" => self.eval_loss,
            "preference_accuracy" => self.preference_accuracy,
            "eval_kl" => self.eval_kl,
            "recall_at_10" => self.recall_at_10,
            _ => None,
        }
    }
}

impl Artifact {
    /// `name@version`.
    pub fn reference(&self) -> String {
        format!("{}@{}", self.name, self.version)
    }
}

impl ChatMessage {
    pub fn user(content: impl Into<String>) -> Self {
        ChatMessage {
            role: ChatMessageRole::User,
            content: Some(Value::String(content.into())),
            ..Default::default()
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        ChatMessage {
            role: ChatMessageRole::Assistant,
            content: Some(Value::String(content.into())),
            ..Default::default()
        }
    }
}

/// A connection to a provider (Langfuse, Hugging Face, W&B, ...) used by sources, HF
/// imports and training loggers. Its credentials are never returned.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Integration {
    /// `int_` and 24 hex characters.
    pub id: String,
    pub workspace_id: String,
    /// Unique per workspace; how sources, imports and loggers refer to it.
    pub name: String,
    /// `langfuse`, `langsmith`, `braintrust`, `posthog`, `huggingface`, `wandb` or
    /// `mlflow`.
    pub provider: String,
    /// Where its credentials go: the provider's base URL.
    pub host: String,
    /// `pending` (not verified yet), `active` (the last test passed) or `failing`
    /// (`last_error` says why).
    pub status: String,
    pub last_error: Option<String>,
    pub last_checked_at: Option<String>,
    pub used_by: IntegrationUsage,
    pub created_at: String,
    pub updated_at: String,
}

impl Integration {
    /// A reference by name, without asking the server.
    pub fn named(name: impl Into<String>) -> Self {
        Integration {
            name: name.into(),
            ..Default::default()
        }
    }
}

/// What references an integration (at most 100 of each kind listed; `count` is the total).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct IntegrationUsage {
    /// Sources, plus imports and runs that have not finished.
    pub count: u64,
    pub sources: Vec<IntegrationSourceUse>,
    /// Queued or running HF imports.
    pub imports: Vec<IntegrationImportUse>,
    /// Queued or running runs logging through it.
    pub runs: Vec<IntegrationRunUse>,
}

/// A source in [`IntegrationUsage`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct IntegrationSourceUse {
    pub id: String,
    pub dataset: String,
}

/// An import in [`IntegrationUsage`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct IntegrationImportUse {
    pub id: String,
}

/// A run in [`IntegrationUsage`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct IntegrationRunUse {
    pub id: String,
    pub name: String,
}

/// Anything that names an integration: an [`Integration`] or the name itself.
pub trait IntegrationName {
    fn integration_name(&self) -> String;
}

impl IntegrationName for Integration {
    fn integration_name(&self) -> String {
        self.name.clone()
    }
}

impl IntegrationName for &Integration {
    fn integration_name(&self) -> String {
        self.name.clone()
    }
}

impl IntegrationName for &str {
    fn integration_name(&self) -> String {
        (*self).to_string()
    }
}

impl IntegrationName for String {
    fn integration_name(&self) -> String {
        self.clone()
    }
}

impl IntegrationName for &String {
    fn integration_name(&self) -> String {
        (*self).clone()
    }
}

/// An integration's write-only keys; set the fields the provider takes: Langfuse
/// `public_key` and `secret_key`; LangSmith, Braintrust and W&B `api_key`; PostHog
/// `personal_api_key`; Hugging Face `token`; MLflow `token` (optional). `Debug` never
/// prints them.
#[derive(Clone, Default, PartialEq, Serialize)]
pub struct Credentials {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub public_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub secret_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub personal_api_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token: Option<String>,
}

impl Credentials {
    /// Langfuse: the public and the secret key.
    pub fn langfuse(public_key: impl Into<String>, secret_key: impl Into<String>) -> Self {
        Credentials {
            public_key: Some(public_key.into()),
            secret_key: Some(secret_key.into()),
            ..Default::default()
        }
    }

    /// LangSmith, Braintrust or W&B: an API key.
    pub fn api_key(key: impl Into<String>) -> Self {
        Credentials {
            api_key: Some(key.into()),
            ..Default::default()
        }
    }

    /// PostHog: a personal API key.
    pub fn personal_api_key(key: impl Into<String>) -> Self {
        Credentials {
            personal_api_key: Some(key.into()),
            ..Default::default()
        }
    }

    /// Hugging Face (or an MLflow tracking server): a token.
    pub fn token(token: impl Into<String>) -> Self {
        Credentials {
            token: Some(token.into()),
            ..Default::default()
        }
    }
}

impl std::fmt::Debug for Credentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let set = |v: &Option<String>| v.as_ref().map(|_| "[REDACTED]");
        f.debug_struct("Credentials")
            .field("public_key", &set(&self.public_key))
            .field("secret_key", &set(&self.secret_key))
            .field("api_key", &set(&self.api_key))
            .field("personal_api_key", &set(&self.personal_api_key))
            .field("token", &set(&self.token))
            .finish()
    }
}

/// A new integration ([`Integrations::create`](crate::Integrations::create)).
///
/// ```
/// use grad::{CreateIntegration, Credentials};
/// let req = CreateIntegration::new("langfuse")
///     .name("langfuse-prod")
///     .credentials(Credentials::langfuse("pk-lf-...", "sk-lf-..."));
/// assert_eq!(req.provider, "langfuse");
/// ```
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct CreateIntegration {
    pub provider: String,
    /// Default: the provider (`langfuse`), then `langfuse-2`, ...
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The provider's base URL (default: its public host). Required for MLflow (the tracking
    /// URI).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub credentials: Option<Credentials>,
}

impl CreateIntegration {
    pub fn new(provider: impl Into<String>) -> Self {
        CreateIntegration {
            provider: provider.into(),
            ..Default::default()
        }
    }

    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    pub fn host(mut self, host: impl Into<String>) -> Self {
        self.host = Some(host.into());
        self
    }

    pub fn credentials(mut self, credentials: Credentials) -> Self {
        self.credentials = Some(credentials);
        self
    }
}

/// A change to an integration ([`Integrations::update`](crate::Integrations::update)):
/// `None` keeps a field; `host: Some(None)` resets it to the provider's public host.
/// `credentials` rotates the fields set (the others keep their value) and resumes every
/// paused source using the integration. Changing the host of an integration that holds
/// credentials needs every credential again. The status returns to `pending`.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct IntegrationUpdate {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host: Option<Option<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub credentials: Option<Credentials>,
}

impl IntegrationUpdate {
    /// Rotate these credential fields.
    pub fn credentials(credentials: Credentials) -> Self {
        IntegrationUpdate {
            credentials: Some(credentials),
            ..Default::default()
        }
    }
}

/// An observability provider and how to reach it (`SourceProvider` on the wire).
///
/// The host and credentials live on the integration; the kind can come from it too.
///
/// ```
/// use grad::SourceProvider;
/// let p = SourceProvider::from_integration("langfuse-prod").filter("tags", vec!["prod"]);
/// assert_eq!(p.integration.as_deref(), Some("langfuse-prod"));
/// // Or by provider, using the workspace's only Langfuse integration:
/// let p = SourceProvider::langfuse();
/// assert_eq!(p.kind, "langfuse");
/// ```
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SourceProvider {
    /// `langfuse`, `langsmith`, `braintrust`, `posthog` or `gradiated`; empty
    /// with an `integration` (its provider).
    #[serde(skip_serializing_if = "String::is_empty")]
    pub kind: String,
    /// The integration to read through (its host and credentials). Optional with a `kind`
    /// when the workspace has exactly one integration of that provider (several: 422
    /// `integration_ambiguous`, see [`Error::integration_choices`](crate::Error::integration_choices)).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub integration: Option<String>,
    /// Required for braintrust (project id or name) and posthog (numeric id).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    #[serde(skip_serializing_if = "serde_json::Map::is_empty")]
    pub filters: serde_json::Map<String, Value>,
}

impl SourceProvider {
    /// A provider of any `kind` (the server answers 422 `source_provider_unsupported` for unknown ones).
    pub fn new(kind: impl Into<String>) -> Self {
        SourceProvider {
            kind: kind.into(),
            ..Default::default()
        }
    }

    /// Through an integration; the source's kind is the integration's provider.
    pub fn from_integration(integration: impl IntegrationName) -> Self {
        SourceProvider {
            integration: Some(integration.integration_name()),
            ..Default::default()
        }
    }

    /// Langfuse traces and scores.
    pub fn langfuse() -> Self {
        Self::new("langfuse")
    }

    /// LangSmith runs and feedback, including corrections.
    pub fn langsmith() -> Self {
        Self::new("langsmith")
    }

    /// Braintrust project logs, scores and `expected` answers (needs `project`).
    pub fn braintrust() -> Self {
        Self::new("braintrust")
    }

    /// PostHog LLM analytics events and survey feedback (needs `project`).
    pub fn posthog() -> Self {
        Self::new("posthog")
    }

    /// Gradiated Cloud gateway traces and feedback (Cloud only; no integration).
    pub fn gradiated() -> Self {
        Self::new("gradiated")
    }

    /// The integration to read through.
    pub fn integration(mut self, integration: impl IntegrationName) -> Self {
        self.integration = Some(integration.integration_name());
        self
    }

    pub fn project(mut self, project: impl Into<String>) -> Self {
        self.project = Some(project.into());
        self
    }

    /// One filter (`.filter("tags", json!(["prod"]))`). Every provider takes `tags`,
    /// `environment`, `model`, `version`, `release`, `name`, `user_id`, `session_id`,
    /// `metadata`, `from`/`to`, `has_feedback` and `min_score` (LangSmith also `filter`);
    /// the server answers 422 `source_filter_unsupported` for any other key.
    pub fn filter(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.filters.insert(key.into(), value.into());
        self
    }

    /// `gradiated`: only these served models.
    pub fn models<S: Into<String>>(self, models: impl IntoIterator<Item = S>) -> Self {
        self.list_filter("models", models)
    }

    /// `gradiated`: only these tasks.
    pub fn tasks<S: Into<String>>(self, tasks: impl IntoIterator<Item = S>) -> Self {
        self.list_filter("tasks", tasks)
    }

    /// `gradiated`: only these served versions.
    pub fn versions<S: Into<String>>(self, versions: impl IntoIterator<Item = S>) -> Self {
        self.list_filter("versions", versions)
    }

    fn list_filter<S: Into<String>>(self, key: &str, items: impl IntoIterator<Item = S>) -> Self {
        let values: Vec<Value> = items.into_iter().map(|s| Value::String(s.into())).collect();
        if values.is_empty() {
            self
        } else {
            self.filter(key, Value::Array(values))
        }
    }
}

/// The most recent sync of a [`Source`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SourceSync {
    pub import_id: String,
    pub status: ImportStatus,
    pub full: bool,
    pub dataset_version: Option<i64>,
    pub error: Option<String>,
    pub created_at: String,
    pub finished_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sync: Option<SourceSyncStats>,
}

/// An observability provider synced into a dataset.
///
/// A source feeds exactly one dataset; a dataset can have several sources, and deleting the
/// dataset deletes them. A source starts at most one sync a minute.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Source {
    pub id: String,
    pub workspace_id: String,
    pub dataset: String,
    pub provider: SourceProvider,
    pub schedule: Option<String>,
    /// The share of traces synced (1: all), chosen by a hash of the trace id.
    #[serde(default = "all_traces")]
    pub sample_rate: f64,
    /// Caps on new traces taken per sync and per UTC day (None: no cap).
    pub max_records_per_sync: Option<u64>,
    pub max_records_per_day: Option<u64>,
    /// New traces synced so far this UTC day (what `max_records_per_day` counts).
    pub records_today: u64,
    /// Publish interval in seconds for legacy scheduled workers.
    pub version_interval: u64,
    /// Records scheduled syncs fetched that wait for the next dataset version.
    pub pending_records: u64,
    /// Null without a schedule or while paused; backs off after failed syncs.
    pub next_sync_at: Option<String>,
    /// `active`, or `paused` after 10 failed syncs in a row (a manual sync, or rotating its
    /// integration's credentials, resumes it).
    pub status: String,
    pub paused_reason: Option<String>,
    /// The last failed sync's error (provider keys redacted); cleared by a successful sync.
    pub last_error: Option<String>,
    pub last_error_at: Option<String>,
    /// Failed syncs since the last successful one.
    pub consecutive_failures: u32,
    /// A full sync asked for while another ran; it starts when that one ends.
    pub pending_full: bool,
    /// Seconds of recent provider history to reconcile automatically.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reconciliation_seconds: Option<i64>,
    pub last_synced_at: Option<String>,
    pub last_sync: Option<SourceSync>,
    pub created_at: String,
    pub updated_at: String,
}

fn all_traces() -> f64 {
    1.0
}

impl Source {
    /// The effective filters, as the server validated them (single values as lists).
    pub fn filters(&self) -> &serde_json::Map<String, Value> {
        &self.provider.filters
    }
}

/// Schedule, sampling and record caps for [`Sources::create_with`].
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct SourceOptions {
    /// Five-field UTC cron (at most once a minute); None syncs only on request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schedule: Option<String>,
    /// Your own key, to retry the call without connecting a second source (not sent in the body).
    #[serde(skip)]
    pub idempotency_key: Option<String>,
    /// The share of traces to sync, in (0, 1], chosen by a hash of the trace id.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<f64>,
    /// At most this many new traces per sync. Feedback on synced traces always lands.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_records_per_sync: Option<u64>,
    /// At most this many new traces per UTC day.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_records_per_day: Option<u64>,
    /// Seconds between scheduled syncs' dataset versions (None: 900; 0: every sync).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version_interval: Option<u64>,
}

/// A change to a source from its next sync ([`Sources::update`]): `None` keeps a field,
/// `Some(None)` clears the schedule or a cap. `filters` replaces them all (an empty map
/// clears them).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct SourceUpdate {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filters: Option<serde_json::Map<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schedule: Option<Option<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_records_per_sync: Option<Option<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_records_per_day: Option<Option<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version_interval: Option<u64>,
}
