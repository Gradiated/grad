//! Interactive training routes. User requests, scoped sampling tokens and
//! worker leases enter through separate authentication boundaries.
mod endpoint;
mod operation;
mod worker;

use axum::{
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    routing::{delete, get, post},
    Extension, Json, Router,
};
use grad_store::{trainers::TrainerTask, StoreError};
use serde::Deserialize;
use serde_json::{json, Value};
use time::{format_description::well_known::Rfc3339, OffsetDateTime};

use crate::{
    auth::Principal,
    common::idempotency,
    error::{Problem, Result},
    AppState,
};

pub(crate) fn reasoning_effort(body: &Value) -> Result<Option<&str>> {
    parse_effort(&body["reasoning_effort"])
}

fn parse_effort(value: &Value) -> Result<Option<&str>> {
    match value {
        Value::Null => Ok(None),
        Value::String(s) if matches!(s.as_str(), "low" | "medium" | "xhigh") => Ok(Some(s)),
        _ => Err(Problem::invalid(
            "Expected low, medium, or xhigh for reasoning_effort.",
        )),
    }
}

#[derive(Default)]
pub(crate) struct Cache {
    endpoint: endpoint::Sessions,
}

pub(crate) fn routes() -> Router<AppState> {
    let mut api = Router::new()
        .route("/trainers", post(create))
        .route("/trainers/{id}", get(get_trainer))
        .route("/trainers/{id}/metrics", post(metrics))
        .route("/trainers/{id}/close", post(close))
        .route("/trainers/{id}/ops", get(operation::ops))
        .route("/trainers/{id}/ops/{op}", get(operation::op))
        .route("/trainers/{id}/ops/{op}/stream", get(worker::stream))
        .route("/trainers/{id}/ops/wait", post(operation::wait))
        .route("/trainers/{id}/snapshots", get(snapshots))
        .route("/trainers/{id}/snapshots/{seq}", delete(release))
        .route(
            "/trainers/{id}/snapshots/{seq}/sample",
            post(operation::sample),
        )
        .merge(endpoint::management());
    for kind in [
        "forward_backward",
        "forward",
        "optim_step",
        "sample",
        "render",
        "save_state",
        "export",
        "snapshot",
    ] {
        api = api.route(
            &format!("/trainers/{{id}}/{kind}"),
            post(operation::submit).layer(Extension(kind)),
        );
    }
    api
}

pub(crate) fn internal() -> Router<AppState> {
    worker::routes()
}
pub(crate) fn endpoints() -> Router<AppState> {
    endpoint::routes()
}

fn invalid(code: &'static str, detail: impl Into<String>) -> Problem {
    Problem::new(
        StatusCode::UNPROCESSABLE_ENTITY,
        code,
        "Invalid trainer request",
        detail,
    )
}

fn conflict(code: &'static str, detail: impl Into<String>) -> Problem {
    Problem::new(StatusCode::CONFLICT, code, "Trainer conflict", detail)
}

fn number(input: &Value, key: &str, min: i32, max: i32, default: Option<i32>) -> Result<i32> {
    if input.get(key).is_none() {
        if let Some(value) = default {
            return Ok(value);
        }
    }
    input[key]
        .as_i64()
        .and_then(|n| i32::try_from(n).ok())
        .filter(|n| (min..=max).contains(n))
        .ok_or_else(|| {
            Problem::invalid(format!("{key} must be an integer between {min} and {max}."))
        })
}

fn trainer_rank(entry: &Value, adapter: &Value) -> Result<i32> {
    let max = if entry["template_revision"] == "inkling2@1" {
        32
    } else {
        256
    };
    number(adapter, "rank", 1, max, Some(32))
}

#[test]
fn inkling_trainer_rank_is_checked_before_queueing() {
    let inkling = json!({"template_revision":"inkling2@1"});
    assert_eq!(trainer_rank(&inkling, &Value::Null).unwrap(), 32);
    assert_eq!(trainer_rank(&inkling, &json!({"rank":32})).unwrap(), 32);
    assert!(trainer_rank(&inkling, &json!({"rank":64})).is_err());
    assert_eq!(
        trainer_rank(
            &json!({"template_revision":"qwen3@3"}),
            &json!({"rank":256})
        )
        .unwrap(),
        256
    );
}

fn fields(input: &Value, allowed: &[&str]) -> Result<()> {
    let object = input
        .as_object()
        .ok_or_else(|| Problem::invalid("Expected a JSON object."))?;
    if let Some(key) = object.keys().find(|k| !allowed.contains(&k.as_str())) {
        let field: String = key.chars().take(80).collect();
        let hint = if allowed.is_empty() {
            "This operation accepts no additional fields.".to_owned()
        } else {
            format!("Supported fields are {}.", allowed.join(", "))
        };
        return Err(Problem::invalid(format!(
            "Unknown trainer field {field:?}. {hint}"
        )));
    }
    Ok(())
}

fn enrich(state: &AppState, mut trainer: Value) -> Value {
    if let Some(model) = state.models.iter().find(|m| m["id"] == trainer["model"]) {
        for key in ["calibrated_lrs", "modalities"] {
            if !model[key].is_null() {
                trainer[key] = model[key].clone();
            }
        }
    }
    crate::console::Resource::Trainer.decorate(trainer)
}

async fn load(state: &AppState, ws: &str, id: &str) -> Result<Value> {
    state
        .store
        .trainer(ws, id)
        .await
        .map(|t| enrich(state, t))
        .map_err(|error| match error {
            StoreError::NotFound => Problem::missing("trainer", "trainer_not_found", id),
            other => other.into(),
        })
}

async fn get_trainer(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    Ok(Json(load(&state, user.require("runs:read")?, &id).await?))
}

async fn create(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Json(mut body): Json<Value>,
) -> Result<(StatusCode, Json<Value>)> {
    let ws = user.require("runs:write")?;
    fields(
        &body,
        &[
            "name",
            "project",
            "model",
            "from_artifact",
            "from_checkpoint",
            "task",
            "mode",
            "adapter",
            "max_cost_usd",
            "idle_timeout_s",
            "max_snapshots",
            "snapshot_ttl_s",
            "checkpoint_ttl_s",
            "autosave_every",
            "total_steps",
        ],
    )?;
    // The task is a precondition. Do not mix it into the normalized request
    // hash: an existing language client must be able to replay a saved start.
    let expected_task = body.as_object_mut().and_then(|b| b.remove("task"));
    let saved = body.get("model").is_none();
    let legacy_encoder = body["adapter"] == json!({"kind": "encoder_full"});
    if ["model", "from_artifact", "from_checkpoint"]
        .iter()
        .filter(|k| body.get(**k).is_some())
        .count()
        != 1
        || (saved && body.get("adapter").is_some() && !legacy_encoder)
    {
        return Err(Problem::invalid(
            "Choose one model, artifact or checkpoint. Saved adapters keep their settings.",
        ));
    }
    if !body["max_cost_usd"].as_f64().is_some_and(|n| n > 0.) {
        return Err(Problem::invalid("Provide a positive max_cost_usd."));
    }
    if body.get("name").is_some_and(|v| {
        !v.as_str().is_some_and(|s| {
            (1..=128).contains(&s.chars().count()) && !s.contains(char::is_control)
        })
    }) {
        return Err(Problem::invalid(
            "Expected a name with 1 to 128 characters.",
        ));
    }
    for (key, min, max, default) in [
        ("idle_timeout_s", 30, 900, 300),
        ("max_snapshots", 1, 8, 4),
        ("snapshot_ttl_s", 30, 86400, 600),
    ] {
        body[key] = number(&body, key, min, max, Some(default))?.into();
    }
    for (key, min, max) in [
        ("autosave_every", 1, 1_000_000),
        ("total_steps", 1, 10_000_000),
        ("checkpoint_ttl_s", 300, 7_776_000),
    ] {
        if body.get(key).is_some() {
            number(&body, key, min, max, None)?;
        }
    }
    let mode = match body.get("mode").map(Value::as_str) {
        None | Some(Some("train")) => "train",
        Some(Some("sample")) => "sample",
        _ => return Err(Problem::invalid("Choose train or sample mode.")),
    };
    body["mode"] = mode.into();
    body["step"] = 0.into();
    if let Some(reference) = body["from_artifact"].as_str() {
        let artifact = state
            .store
            .training_artifact(ws, reference)
            .await
            .map_err(|e| match e {
                StoreError::Unsupported => invalid(
                    "artifact_not_trainable",
                    "This artifact cannot be delivered to a trainer worker.",
                ),
                _ => e.into(),
            })?
            .ok_or_else(|| Problem::missing("artifact", "artifact_not_found", reference))?;
        if !matches!(
            artifact["format"].as_str(),
            Some("peft_lora" | "encoder_safetensors")
        ) {
            return Err(invalid(
                "artifact_not_trainable",
                "Expected a PEFT LoRA adapter or encoder.",
            ));
        }
        if artifact["format"] == "encoder_safetensors"
            && (artifact["manifest"]["adapter"]["kind"] != "encoder_full"
                || !matches!(
                    artifact["provenance"]["source"].as_str(),
                    Some("run" | "trainer")
                ))
        {
            return Err(invalid(
                "artifact_not_trainable",
                "Use an encoder exported by a Grad run or Trainer.",
            ));
        }
        body["from_artifact"] = artifact["id"].clone();
        body["model"] = artifact["base_model"].clone();
        body["adapter"] = artifact["manifest"]["adapter"].clone();
        if artifact["format"] == "encoder_safetensors" {
            body["adapter"]["pooling"] = artifact["manifest"]["pooling"].clone();
        }
    } else if let Some(reference) = body["from_checkpoint"].as_str() {
        let checkpoint = state
            .store
            .trainer_checkpoint(ws, reference)
            .await
            .map_err(|e| match e {
                StoreError::Unsupported => invalid(
                    "incompatible_adapter",
                    "This checkpoint cannot be delivered to a trainer worker.",
                ),
                _ => crate::checkpoints::problem(reference, e),
            })?;
        for key in ["model", "adapter", "step"] {
            body[key] = checkpoint[key].clone();
        }
        body["from_artifact"] = checkpoint["from_artifact_id"].clone();
    }
    let entry = state
        .models
        .iter()
        .find(|m| {
            m["id"] == body["model"]
                && (m["family"] == "encoder"
                    || (m["family"] == "llm"
                        && (mode == "sample"
                            || m["recipes"]
                                .as_array()
                                .is_some_and(|list| list.iter().any(|v| v == "sft")))))
        })
        .ok_or_else(|| {
            invalid(
                "unknown_model",
                "Select a compatible model from /v1/base-models.",
            )
        })?;
    let task = match entry["family"].as_str() {
        Some("encoder") => TrainerTask::Embedding,
        Some("llm") => TrainerTask::Language,
        _ => return Err(Problem::invalid("Unsupported trainer model family.")),
    };
    // Existing language clients omit task. The preview encoder client
    // asserted its task with an adapter, including on saved starts.
    let expected = match expected_task.as_ref().and_then(Value::as_str) {
        Some("embedding") => TrainerTask::Embedding,
        Some("language") if !legacy_encoder => TrainerTask::Language,
        None if expected_task.is_none() && legacy_encoder => TrainerTask::Embedding,
        None if expected_task.is_none() => TrainerTask::Language,
        _ => {
            return Err(Problem::invalid(
                "Invalid trainer task or conflicting adapter.",
            ))
        }
    };
    if expected != task {
        return Err(Problem::invalid(format!(
            "Requested task {}, but this model requires task {}.",
            expected.as_str(),
            task.as_str()
        )));
    }
    if task == TrainerTask::Embedding && !saved && body["adapter"].is_null() {
        body["adapter"] = json!({"kind": "encoder_full"});
    }
    let adapter = &body["adapter"];
    if task == TrainerTask::Embedding {
        if mode != "train" || adapter["kind"] != "encoder_full" {
            return Err(Problem::invalid(
                "Use train mode with adapter kind encoder_full for an encoder model.",
            ));
        }
        if body["from_checkpoint"].is_null() && body["from_artifact"].is_null() {
            fields(adapter, &["kind"])?;
        }
        if adapter["pooling"].is_null() {
            body["adapter"]["pooling"] = json!(entry["default_pooling"].as_str().unwrap_or("mean"));
        }
    } else {
        if !adapter.is_null()
            && body["from_artifact"].is_null()
            && body["from_checkpoint"].is_null()
        {
            fields(
                adapter,
                &["kind", "rank", "alpha", "train_multimodal_projector"],
            )?;
        }
        if adapter.get("kind").is_some_and(|v| v != "lora")
            || adapter
                .get("train_multimodal_projector")
                .is_some_and(|v| !v.is_boolean())
        {
            return Err(Problem::invalid(
                "Expected a LoRA adapter with a boolean projector setting.",
            ));
        }
        let mut config = json!({"kind":"lora","rank":trainer_rank(entry, adapter)?,"alpha":number(adapter,"alpha",1,512,Some(32))?});
        if adapter["train_multimodal_projector"] == true {
            if entry["modalities"] == json!(["text"]) {
                return Err(invalid(
                    "unsupported_modality",
                    "A text-only model has no multimodal projector.",
                ));
            }
            config["train_multimodal_projector"] = true.into();
        }
        body["adapter"] = config;
    }
    let prices = state.billing.prices().await?;
    if let Some(version) = prices.version() {
        body["price_version"] = json!(version);
        body["price_per_million_tokens"] = json!(prices
            .usd("train", entry["id"].as_str().ok_or_else(Problem::internal)?)
            .ok_or_else(|| Problem::invalid("This model is unavailable for training."))?);
    } else {
        body["price_per_million_tokens"] = entry["price_per_million_tokens_usd"].clone();
    }
    body["max_seq_len"] = entry["max_context_tokens"].clone();
    body["min_gpu_memory_gb"] = entry["min_gpu_memory_gb"].clone();
    if body["name"].is_null() {
        let short = entry["id"]
            .as_str()
            .unwrap_or_default()
            .rsplit('/')
            .next()
            .unwrap_or_default();
        body["name"] = format!(
            "{short}-{}",
            if mode == "train" {
                "trainer"
            } else {
                "sampler"
            }
        )
        .into();
    }
    let key = idempotency(&headers)?;
    if let Some(key) = key {
        if let Some(existing) = state.store.replay_trainer(ws, key, &body).await? {
            return Ok((StatusCode::ACCEPTED, Json(enrich(&state, existing))));
        }
    }
    match submit_trainer(&state, ws, &body, task, key).await {
        Ok(trainer) => Ok((StatusCode::ACCEPTED, Json(enrich(&state, trainer)))),
        Err(error) => {
            // A concurrent submission can commit before project resolution or the insert trigger.
            if let Some(key) = key {
                if let Some(existing) = state.store.replay_trainer(ws, key, &body).await? {
                    return Ok((StatusCode::ACCEPTED, Json(enrich(&state, existing))));
                }
            }
            Err(error)
        }
    }
}

async fn submit_trainer(
    state: &AppState,
    ws: &str,
    body: &Value,
    task: TrainerTask,
    key: Option<&str>,
) -> Result<Value> {
    let project = crate::projects::resolve(state, ws, body.get("project")).await?;
    state
        .billing
        .start_job(
            ws,
            body["max_cost_usd"]
                .as_f64()
                .ok_or_else(Problem::internal)?,
        )
        .await?;
    Ok(state
        .store
        .create_trainer(ws, body, task, key, project.as_deref())
        .await?)
}

async fn metrics(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> Result<(StatusCode, Json<Value>)> {
    let ws = user.require("runs:write")?;
    fields(&body, &["step", "metrics", "timestamp"])?;
    let step = number(&body, "step", 0, i32::MAX, None)?;
    let metrics = &body["metrics"];
    if !metrics.as_object().is_some_and(|m| {
        (1..=64).contains(&m.len())
            && m.iter().all(|(k, v)| {
                !k.trim().is_empty()
                    && k.chars().count() <= 128
                    && !k.contains(char::is_control)
                    && v.is_number()
            })
    }) {
        return Err(Problem::invalid("Provide 1 to 64 named numeric metrics."));
    }
    let at = body["timestamp"].as_str();
    if body.get("timestamp").is_some()
        && !at.is_some_and(|s| OffsetDateTime::parse(s, &Rfc3339).is_ok())
    {
        return Err(Problem::invalid("Expected an RFC3339 timestamp."));
    }
    Ok((
        StatusCode::CREATED,
        Json(
            state
                .store
                .log_trainer_metrics(ws, &id, step, metrics, at)
                .await?,
        ),
    ))
}

async fn close(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    body: Option<Json<Value>>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:write")?;
    let body = body.map(|v| v.0).unwrap_or_else(|| json!({}));
    fields(&body, &["abort"])?;
    if body.get("abort").is_some_and(|v| !v.is_boolean()) {
        return Err(Problem::invalid("abort must be a boolean."));
    }
    Ok(Json(enrich(
        &state,
        state
            .store
            .close_trainer(ws, &id, body["abort"] == true)
            .await?,
    )))
}

async fn snapshots(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    Ok(Json(
        state
            .store
            .trainer_snapshots(user.require("runs:read")?, &id, None)
            .await?,
    ))
}

async fn release(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path((id, seq)): Path<(String, i32)>,
) -> Result<Json<Value>> {
    Ok(Json(
        state
            .store
            .trainer_snapshots(user.require("runs:write")?, &id, Some(seq))
            .await?,
    ))
}
