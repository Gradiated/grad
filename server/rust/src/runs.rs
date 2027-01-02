use std::future::Future;
use std::{convert::Infallible, time::Duration};

use axum::{
    body::Bytes,
    extract::{Path, Query, RawQuery, Request, State},
    http::{header, HeaderMap, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    Extension, Json, RequestExt,
};
use grad_store::{DatasetRecords, Store, StoreError};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::{
    common::{check_slug, cursor, idempotency, List},
    console::Resource,
    error::{Problem, Result},
    evals::Labeling,
    AppState, Principal,
};

pub(super) async fn list(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Query(query): Query<List>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:read")?;
    Ok(Resource::Run.json(state.store.runs(ws, &query.run_query()?).await?))
}

pub(super) async fn trainers(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Query(query): Query<List>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:read")?;
    Ok(Resource::Trainer.json(state.store.trainers(ws, &query.run_query()?).await?))
}

pub(super) async fn evals(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Query(query): Query<List>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:read")?;
    let filter = query.query()?;
    if filter.status.iter().any(|v| {
        !matches!(
            v.as_str(),
            "queued"
                | "running"
                | "awaiting_outputs"
                | "awaiting_scores"
                | "completed"
                | "failed"
                | "cancelled"
        )
    }) {
        return Err(Problem::invalid("Unknown evaluation status."));
    }
    Ok(Resource::Eval.json(state.store.evals(ws, &filter).await?))
}

pub(super) async fn checkpoints(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    Query(query): Query<List>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:read")?;
    Ok(Resource::Checkpoint.json(
        state
            .store
            .run_checkpoints(ws, &id, &query.query()?)
            .await?
            .ok_or_else(|| missing(&id))?,
    ))
}

pub(super) async fn counts(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Query(query): Query<List>,
) -> Result<Json<Value>> {
    Ok(Json(
        state
            .store
            .run_counts(user.require("runs:read")?, query.q.as_deref())
            .await?,
    ))
}

fn missing(id: &str) -> Problem {
    Problem::missing("run", "run_not_found", id)
}

pub(super) async fn get(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    Ok(Resource::Run.json(
        state
            .store
            .run(user.require("runs:read")?, &id)
            .await?
            .ok_or_else(|| missing(&id))?,
    ))
}

pub(super) async fn cancel(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:write")?;
    if state
        .store
        .request_device_cancel(ws, &id, &user.execution_identity())
        .await?
    {
        return Ok(Resource::Run.json(
            state
                .store
                .run(ws, &id)
                .await?
                .ok_or_else(|| missing(&id))?,
        ));
    }
    if state
        .store
        .run(ws, &id)
        .await?
        .is_some_and(|r| r["compute"] == "local" && r["status"] == "running")
    {
        return Err(Problem::new(
            StatusCode::FORBIDDEN,
            "execution_owner_required",
            "Forbidden",
            "Sign in as the account or API key that started this local run to cancel it.",
        ));
    }
    Ok(Resource::Run.json(
        state
            .store
            .cancel_owned_run(ws, &id, Some(&user.execution_identity()))
            .await?
            .ok_or_else(|| missing(&id))?,
    ))
}

// Managed workers do not advertise the CUDA extension needed for NF4.
// The shared planner still supports it for direct execution.
pub(super) fn check_managed_adapter(adapter: &Value) -> Result<()> {
    if !adapter["quantization"].is_null() {
        return Err(Problem::invalid(
            "Managed runs do not support quantized adapters. For NF4 QLoRA, use `grad train --qlora` directly on a CUDA device.",
        ));
    }
    Ok(())
}

/// A slug alone is mutable. Check the immutable identity before using a saved version.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DatasetSnapshot {
    id: String,
    pub version: u64,
}

impl DatasetSnapshot {
    pub fn take(request: &mut Value) -> Result<Option<Self>> {
        let Some(pin) = request
            .as_object_mut()
            .and_then(|r| r.remove("dataset_snapshot"))
        else {
            return Ok(None);
        };
        let pin: Self = serde_json::from_value(pin)
            .map_err(|_| Problem::invalid("Expected dataset_snapshot with id and version."))?;
        if pin.id.is_empty() || pin.version == 0 {
            return Err(Problem::invalid(
                "A dataset snapshot needs an ID and a positive version.",
            ));
        }
        Ok(Some(pin))
    }

    pub fn check_id(&self, id: &str) -> Result<()> {
        if self.id != id {
            return Err(StoreError::DatasetSnapshotMismatch.into());
        }
        Ok(())
    }
}

// Plan outside the HTTP reactor. Creation must pin this exact dataset version,
// even when another upload finishes while the CPU-bound planner is running.
pub(super) enum Execution<'a> {
    Managed,
    Private,
    Requote(&'a str),
    Replay((u64, String)),
}

pub(super) async fn resolve(
    state: &AppState,
    ws: &str,
    mut request: Value,
    execution: Execution<'_>,
) -> Result<(DatasetRecords, Value, Option<Labeling>)> {
    let private = matches!(execution, Execution::Private);
    let (legacy, expected_id) = match execution {
        Execution::Replay(version) => (Some(version), None),
        Execution::Requote(id) => (None, Some(id)),
        _ => (None, None),
    };
    check_managed_adapter(&request["recipe"]["adapter"])?;
    let pin = DatasetSnapshot::take(&mut request)?;
    let name = request["dataset"]
        .as_str()
        .ok_or_else(|| Problem::invalid("A dataset name is required."))?;
    check_slug(name)?;
    if !request["recipe"].is_object() {
        return Err(Problem::invalid("A recipe is required."));
    }
    // Replays use the stored identity even if the workspace gained projects.
    let project = if legacy.is_none() {
        crate::projects::resolve(state, ws, request.get("project")).await?
    } else {
        None
    };
    let version = legacy.as_ref().map(|(version, _)| *version);
    let (expected_id, version) = if let Some(pin) = &pin {
        if version.is_some_and(|version| version != pin.version) {
            return Err(Problem::invalid(
                "The saved dataset version is unavailable.",
            ));
        }
        (Some(pin.id.as_str()), Some(pin.version))
    } else {
        (expected_id, version)
    };
    let dataset = match expected_id {
        Some(id) => state.store.snapshot_records(ws, name, id, version).await?,
        None => state.store.dataset_records(ws, name, version).await?,
    }
    .ok_or_else(|| Problem::missing("dataset", "dataset_not_found", name))?;
    // Project selection is metadata, outside the executable recipe.
    if let Some(fields) = request.as_object_mut() {
        fields.remove("project");
    }
    let budget = request["max_cost_usd"].as_f64();
    let recipe = request["recipe"]
        .as_object_mut()
        .ok_or_else(|| Problem::invalid("A recipe is required."))?;
    let base = crate::continuation::pin(state, ws, recipe).await?;
    let loggers = recipe.remove("loggers");
    let evals = recipe.remove("evals");
    let labels = Labeling::prepare(state, ws, &request, dataset.version).await?;
    let labelled = labels.is_some();
    let catalog = state.catalog.clone();
    let replay = legacy.is_some();
    let saved_rule = legacy.map(|(_, rule)| rule);
    let (dataset, plan) = tokio::task::spawn_blocking(move || {
        let plan = if labelled {
            catalog.plan_with_labels_and_rule(
                request,
                &dataset.records,
                dataset.version,
                saved_rule.as_deref(),
            )
        } else {
            catalog.plan_with_rule(
                &request,
                &dataset.records,
                dataset.version,
                saved_rule.as_deref(),
            )
        };
        (dataset, plan)
    })
    .await
    .map_err(|_| Problem::internal())?;
    let mut plan = plan.map_err(|e| {
        if e.is_unsupported() {
            Problem::unsupported(e.to_string())
        } else {
            Problem::invalid(e.to_string())
        }
    })?;
    if !state
        .models
        .iter()
        .any(|m| m["id"] == plan["resolved_config"]["model"])
    {
        return Err(Problem::invalid(
            "This model is unavailable on this server.",
        ));
    }
    // Billing estimates are not part of a legacy run's resolved identity.
    if private {
        plan["price_per_million_tokens"] = Value::from(0.0);
        plan["estimated_cost_usd"] = Value::from(0.0);
        plan["cost_breakdown"] =
            serde_json::json!({"train_usd":0.0,"teacher_usd":0.0,"eval_usd":0.0});
    } else if !replay {
        state.billing.prices().await?.training(&mut plan, budget)?;
        if let Some(labels) = &labels {
            labels.add_cost(&mut plan)?;
        }
    }
    if let Some(base) = base {
        plan["resolved_config"]["base_artifact"] = base;
    }
    if let Some(loggers) = loggers {
        if let Some(warning) = cloud_logger_warning(state.cloud.is_some(), &loggers) {
            plan["warnings"]
                .as_array_mut()
                .ok_or_else(Problem::internal)?
                .push(Value::from(warning));
        }
        plan["resolved_config"]["loggers"] = loggers;
        crate::sources::bind_loggers(&state.store, ws, &mut plan["resolved_config"]).await?;
    }
    if let Some(specs) = evals {
        checkpoint_evals(state, ws, &mut plan, specs).await?;
    }
    if let Some(notice) = state.local_notice.as_deref().filter(|_| !private) {
        let warnings = plan["warnings"]
            .as_array_mut()
            .ok_or_else(Problem::internal)?;
        warnings.insert(0, Value::from(notice));
    }
    if let Some(project) = project {
        plan["project_id"] = project.into();
    }
    Ok((dataset, plan, labels))
}

pub(super) async fn plan(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    RawQuery(query): RawQuery,
    req: Request,
) -> axum::response::Result<Json<Value>> {
    // Keep the exact create body for replay while preserving the JSON
    // extractor's content type checks and the route's request size limit.
    let (parts, body) = req.into_parts();
    let raw: Bytes = Request::from_parts(parts.clone(), body).extract().await?;
    let key = idempotency(&parts.headers)?.map(str::to_owned);
    let Json(request): Json<Value> = Request::from_parts(parts, raw.clone().into())
        .extract()
        .await?;
    let ws = user.require("runs:read")?;
    let existing = match key {
        Some(key) => replay(&state, ws, &key, &run_digest(query, &raw), &raw).await?,
        None => None,
    };
    // Even a create by name pinned a dataset ID. Quote its latest version
    // when no version was requested, but never read a replacement's parts.
    let execution = match &existing {
        Some(run) => Execution::Requote(run["dataset_id"].as_str().ok_or_else(Problem::internal)?),
        None => Execution::Managed,
    };
    let quote = resolve(&state, ws, request, execution).await;
    let mut plan = match (quote, existing) {
        (Ok((_, mut plan, _)), existing) => {
            if let Some(mut run) = existing {
                plan["existing_run_config"] = run["resolved_config"].take();
            }
            plan
        }
        (Err(error), Some(run)) => {
            // Project or model validation may fail before the dataset lookup.
            // Only a verified replay whose original dataset is gone can skip the quote.
            let id = run["dataset_id"].as_str().ok_or_else(Problem::internal)?;
            let dataset = state.store.dataset(ws, id).await.map_err(Problem::from)?;
            if dataset.is_some_and(|d| d["id"] == id) {
                return Err(error.into());
            }
            // This endpoint replays managed /v1/runs only. Private submissions
            // use /v1/workers/{id}/runs and a separate, owner-bound digest.
            replay_plan(&run, state.cloud.is_some(), state.local_notice.as_deref())
        }
        (Err(error), _) => return Err(error.into()),
    };
    redact_plan_loggers(&mut plan);
    let fields = plan.as_object_mut().ok_or_else(Problem::internal)?;
    fields.remove("project_id");
    fields.remove("price_version");
    Ok(Json(plan))
}

fn cloud_logger_warning(cloud: bool, loggers: &Value) -> Option<&'static str> {
    (cloud && loggers.as_array().is_some_and(|entries| !entries.is_empty())).then_some(
        "Cloud training reports metrics to Grad only. W&B and MLflow export is paused to keep integration credentials off GPU workers.",
    )
}

fn redact_plan_loggers(plan: &mut Value) {
    for field in ["resolved_config", "existing_run_config"] {
        if let Some(loggers) = plan
            .get_mut(field)
            .and_then(|config| config.get_mut("loggers"))
            .and_then(Value::as_array_mut)
        {
            for entry in loggers {
                if let Some(spec) = entry.as_object_mut() {
                    spec.remove("integration_id");
                }
            }
        }
    }
}

#[test]
fn plans_omit_internal_logger_bindings_without_mutating_the_run() {
    use serde_json::json;
    let run = json!({"resolved_config":{"loggers":[{"kind":"wandb","integration_id":"old"}]}});
    let mut plan = replay_plan(&run, true, None);
    let warnings = plan["warnings"].as_array().unwrap();
    assert_eq!(warnings.len(), 2);
    assert!(warnings[0].as_str().unwrap().contains("pinned dataset"));
    assert!(warnings[1].as_str().unwrap().contains("export is paused"));
    let local = replay_plan(&run, false, Some("Local training"));
    assert_eq!(local["warnings"], json!(["Local training", warnings[0]]));
    for other in [
        replay_plan(&run, false, None),
        replay_plan(&json!({"resolved_config":{}}), true, None),
    ] {
        assert_eq!(other["warnings"], json!([warnings[0]]));
    }
    redact_plan_loggers(&mut plan);
    for field in ["existing_run_config", "resolved_config"] {
        assert_eq!(plan[field]["loggers"], json!([{"kind":"wandb"}]));
    }
    assert_eq!(
        run["resolved_config"]["loggers"][0]["integration_id"],
        "old"
    );
    let mut quote = json!({"resolved_config":run["resolved_config"]});
    redact_plan_loggers(&mut quote);
    assert!(quote.get("existing_run_config").is_none());
    assert_eq!(quote["resolved_config"], plan["resolved_config"]);
}

// A replay starts no training. The zero estimates describe additional work,
// never the historical cost or the price of training on a different dataset.
fn replay_plan(run: &Value, cloud: bool, local_notice: Option<&str>) -> Value {
    let mut warnings = Vec::new();
    warnings.extend(local_notice);
    warnings.push("The pinned dataset is gone. This key can only replay the accepted run. No new training cost is estimated.");
    warnings.extend(cloud_logger_warning(
        cloud,
        &run["resolved_config"]["loggers"],
    ));
    serde_json::json!({
        "replay_only": true,
        "existing_run_config": run["resolved_config"],
        "resolved_config": run["resolved_config"],
        "dataset_version": run["dataset_version"],
        "usable_records": 0, "total_records": 0, "estimated_steps": 0, "estimated_tokens": 0,
        "estimated_cost_usd": 0, "estimated_duration_s": 0, "min_gpu_memory_gb": null,
        "price_per_million_tokens": 0, "trained_token_fraction": 0, "labeling": null, "teacher": null,
        "cost_breakdown": {"train_usd":0,"teacher_usd":0,"eval_usd":0},
        "warnings": warnings
    })
}

fn run_digest(query: Option<String>, raw: &[u8]) -> String {
    // Match the request hashes already persisted by the previous server, including
    // query and original JSON bytes, not a reserialized or resolved training plan.
    let suffix = query
        .filter(|q| !q.is_empty())
        .map(|q| format!("?{q}"))
        .unwrap_or_default();
    hex::encode(
        Sha256::new()
            .chain_update(format!("POST /v1/runs{suffix}\n"))
            .chain_update(raw)
            .finalize(),
    )
}

pub(super) async fn create(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
    raw: Bytes,
) -> Result<(StatusCode, HeaderMap, Json<Value>)> {
    let ws = user.require("runs:write")?;
    let key = idempotency(&headers)?;
    let digest = run_digest(query, &raw);
    let accepted = |run, replayed| {
        let headers = crate::common::replay_headers(replayed);
        (StatusCode::ACCEPTED, headers, Resource::Run.json(run))
    };
    if let Some(key) = key {
        if let Some(run) = replay(&state, ws, key, &digest, &raw).await? {
            return Ok(accepted(run, true));
        }
    }
    let Json(request) = Json::<Value>::from_bytes(&raw)
        .map_err(|_| Problem::invalid("Expected a JSON run request."))?;
    match submit(&state, ws, request, (key, Some(&digest))).await {
        Ok((run, replayed)) => Ok(accepted(run, replayed)),
        Err(error) => {
            // Another replica may have committed while we were planning or checking balance.
            if let Some(key) = key {
                if let Some(run) = replay(&state, ws, key, &digest, &raw).await? {
                    return Ok(accepted(run, true));
                }
            }
            Err(error)
        }
    }
}

async fn replay(
    state: &AppState,
    ws: &str,
    key: &str,
    digest: &str,
    raw: &[u8],
) -> Result<Option<Value>> {
    match state.store.replay_run(ws, key, digest).await {
        Err(StoreError::IdempotencyReused) => (),
        other => return Ok(other?),
    }
    // Older native servers hashed the resolved plan. Reconstruct only that
    // identity, without admitting another job or publishing label artifacts.
    let conflict = || Problem::from(StoreError::IdempotencyReused);
    let Json(request) = Json::<Value>::from_bytes(raw).map_err(|_| conflict())?;
    if !request["project"].is_null() {
        return Err(conflict());
    }
    let versions = state
        .store
        .legacy_run_versions(ws, key, &request)
        .await?
        .ok_or_else(conflict)?;
    let budget = request["max_cost_usd"].as_f64();
    // The pinned fields match. A server outage during verification does not
    // establish a conflict, and the caller must be able to retry the same key.
    let (dataset, plan, labels) = resolve(state, ws, request, Execution::Replay(versions))
        .await
        .map_err(|error| {
            if error.status.is_client_error()
                && !matches!(error.status.as_u16(), 408 | 425 | 429)
                && error.retry_after_seconds().is_none()
            {
                conflict()
            } else {
                error
            }
        })?;
    let legacy =
        Store::resolved_run_hash(&dataset, &plan, budget, labels.as_ref().map(Labeling::spec));
    Ok(state.store.replay_run(ws, key, &legacy).await?)
}

async fn submit(
    state: &AppState,
    ws: &str,
    request: Value,
    identity: (Option<&str>, Option<&str>),
) -> Result<(Value, bool)> {
    let budget = request["max_cost_usd"].as_f64();
    let (dataset, plan, labels) = resolve(state, ws, request, Execution::Managed).await?;
    let eval = plan["cost_breakdown"]["eval_usd"]
        .as_f64()
        .unwrap_or_default();
    let train = (plan["estimated_cost_usd"]
        .as_f64()
        .ok_or_else(Problem::internal)?
        - eval)
        .max(0.);
    state
        .billing
        .start_job(ws, train.min(budget.unwrap_or(train)) + eval)
        .await?;
    let labels = match labels {
        Some(labels) => Some(labels.publish(ws).await?),
        None => None,
    };
    Ok(state
        .store
        .create_run_once(ws, &dataset, &plan, budget, identity, labels.as_ref())
        .await?)
}

#[derive(Deserialize, Default)]
pub(super) struct History {
    pub cursor: Option<String>,
    pub limit: Option<u32>,
    pub after_step: Option<i64>,
    pub max_points: Option<u32>,
}

impl History {
    pub fn sampling(&self) -> Result<Option<u32>> {
        if self.after_step.is_some_and(|s| s < -1) {
            return Err(Problem::invalid("after_step must be >= -1."));
        }
        match self.max_points {
            Some(2..=5000) | None => Ok(self.max_points),
            Some(_) => Err(Problem::invalid("max_points must be between 2 and 5000.")),
        }
    }

    pub fn limit(&self) -> Result<u32> {
        match self.limit {
            None => Ok(1000),
            Some(0) => Err(Problem::invalid("limit must be positive.")),
            Some(l) => Ok(l.min(5000)),
        }
    }
}

pub(super) async fn metrics(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    Query(q): Query<History>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:read")?;
    let cursor = q.cursor.as_deref();
    let page = match q.sampling()? {
        Some(points) => {
            state
                .store
                .metric_curve(ws, &id, cursor, points, q.after_step)
                .await?
        }
        None => {
            state
                .store
                .run_metrics(ws, &id, cursor, q.limit()?, q.after_step)
                .await?
        }
    };
    Ok(Json(page.ok_or_else(|| missing(&id))?))
}

pub(super) async fn events(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    Query(q): Query<History>,
    headers: HeaderMap,
) -> Result<Response> {
    let ws = user.require("runs:read")?;
    let limit = q.limit()?;
    if !headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.contains("text/event-stream"))
    {
        let page = state
            .store
            .run_events(ws, &id, q.cursor.as_deref(), limit)
            .await?
            .ok_or_else(|| missing(&id))?;
        return Ok(Json(page).into_response());
    }
    let seq = headers
        .get("last-event-id")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or_default();
    let page = state
        .store
        .run_events(ws, &id, Some(&cursor(seq)), 256)
        .await?
        .ok_or_else(|| missing(&id))?;
    let store = state.store;
    let updates = store.updates(&id);
    Ok(follow(
        page,
        HostedEvents {
            store,
            updates,
            workspace: user.workspace,
            id,
        },
    ))
}

/// Drives the same SSE framing and resumption rules for either storage engine.
pub(crate) trait EventFeed: Send + 'static {
    fn next_page(&mut self, cursor: &str, wait: bool)
        -> impl Future<Output = Option<Value>> + Send;
}

struct HostedEvents {
    store: Store,
    updates: grad_store::Updates,
    workspace: String,
    id: String,
}

impl EventFeed for HostedEvents {
    async fn next_page(&mut self, cursor: &str, wait: bool) -> Option<Value> {
        if wait {
            self.updates.wait(Duration::from_millis(500)).await;
        }
        self.store
            .run_events(&self.workspace, &self.id, Some(cursor), 256)
            .await
            .ok()
            .flatten()
    }
}

// Each store appends the terminal event after the remaining history has drained.
pub(crate) fn follow(mut page: Value, mut feed: impl EventFeed) -> Response {
    let stream = async_stream::stream! {

        while let Some(events) = page["data"].as_array() {
            for event in events {
                let Some(kind) = event["type"].as_str() else { continue; };
                let frame = Event::default().event(kind).data(event.to_string());
                if kind == "completed" {
                    yield Ok::<_,Infallible>(frame);
                    return;
                }
                yield Ok(frame.id(event["seq"].to_string()));
            }
            let Some(tail) = page["tail_cursor"].as_str() else { break; };
            let Some(next) = feed.next_page(tail, page["next_cursor"].is_null()).await else { break; };
            page = next;
        }
    };
    (
        [("x-accel-buffering", "no")],
        Sse::new(stream).keep_alive(KeepAlive::default()),
    )
        .into_response()
}

async fn checkpoint_evals(
    state: &AppState,
    ws: &str,
    plan: &mut Value,
    specs: Value,
) -> Result<()> {
    use serde_json::json;
    let specs = specs
        .as_array()
        .filter(|v| !v.is_empty() && v.len() <= 16)
        .ok_or_else(|| Problem::invalid("Expected checkpoint evaluations."))?;
    if state.cloud.is_some() || state.billing.enabled() {
        return Err(Problem::unsupported(
            "Cloud evaluations require a published artifact.",
        ));
    }
    let mut pinned = Vec::new();
    let mut names = std::collections::HashSet::new();
    let mut cost = 0.;
    for spec in specs {
        let name = spec
            .get("name")
            .unwrap_or(&spec["dataset"])
            .as_str()
            .ok_or_else(|| Problem::invalid("Expected an evaluation dataset."))?;
        if !names.insert(name) {
            return Err(Problem::invalid(
                "Checkpoint evaluation names must be unique.",
            ));
        }
        let request = json!({"name":name,"models":[plan["resolved_config"]["model"]],"dataset":spec["dataset"],
            "dataset_version":spec["version"],"rubric":spec["rubric"],"limit":spec["limit"],"samples":1,"temperature":0});
        let (estimate, config) = crate::evals::plan::prepare(state, ws, request, false).await?;
        if config["local_scorers"]
            .as_array()
            .is_some_and(|v| !v.is_empty())
            || estimate["estimated_tasks"] == 0
        {
            return Err(Problem::invalid(
                "Checkpoint evaluations need records and server-side scorers.",
            ));
        }
        pinned.push(json!({"name":name,"dataset":config["dataset_name"],"dataset_version":config["dataset_version"],"rubric":config["rubric"],"limit":spec["limit"]}));
        cost += estimate["estimated_cost_usd"].as_f64().unwrap_or_default();
    }
    let every = plan["resolved_config"]["eval_every_steps"]
        .as_u64()
        .unwrap_or(1)
        .max(1);
    let points = plan["estimated_steps"]
        .as_u64()
        .unwrap_or_default()
        .div_ceil(every)
        .max(1);
    let add = |v: &Value| {
        json!(((v.as_f64().unwrap_or_default() + cost * points as f64) * 1e6).round() / 1e6)
    };
    plan["cost_breakdown"]["eval_usd"] = add(&plan["cost_breakdown"]["eval_usd"]);
    plan["estimated_cost_usd"] = add(&plan["estimated_cost_usd"]);
    plan["warnings"].as_array_mut().ok_or_else(Problem::internal)?.push(json!(format!("Evaluating about {points} checkpoints at an estimated ${cost:.4} each. Evaluations are billed separately from max_cost_usd.")));
    plan["resolved_config"]["checkpoint_evals"] = Value::Array(pinned);
    Ok(())
}
