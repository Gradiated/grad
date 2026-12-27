//! An authenticated writer can report its own training. It has no worker
//! authority and cannot submit jobs or claim leases through this endpoint.
use crate::{
    common::check_slug,
    error::{Problem, Result},
    AppState, Principal,
};
use axum::{extract::State, Extension, Json};
use grad_store::device::DeviceReport;
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Report {
    run_id: String,
    execution_identity: String,
    project: Option<String>,
    dataset_sha256: String,
    config: Value,
    total_steps: i32,
    status: String,
    offset: i64,
    metrics: Vec<Value>,
}
fn hex(value: &str, size: usize) -> bool {
    value.len() == size
        && value
            .bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}
fn valid_point(point: &Value) -> bool {
    point.as_object().is_some_and(|o| {
        o.iter().all(|(k, v)| {
            matches!(
                k.as_str(),
                "step" | "tokens" | "loss" | "lr" | "eval_loss" | "tokens_per_sec"
            ) && v.is_number()
        })
    }) && point["step"]
        .as_i64()
        .is_some_and(|s| (0..=i64::from(i32::MAX)).contains(&s))
        && point["tokens"].as_i64().is_some_and(|t| t >= 0)
        && point["loss"].is_number()
}

pub(super) async fn report(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Json(body): Json<Report>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:write")?;
    let identity = user.execution_identity();
    if identity != body.execution_identity {
        return Err(Problem::invalid(
            "This execution belongs to another identity or workspace.",
        ));
    }
    if !body
        .run_id
        .strip_prefix("run_")
        .is_some_and(|id| hex(id, 24))
        || !hex(&body.dataset_sha256, 64)
        || body.total_steps <= 0
        || !(0..=i64::from(i32::MAX)).contains(&body.offset)
        || !matches!(
            body.status.as_str(),
            "running" | "completed" | "failed" | "cancelled"
        )
        || body.metrics.len() > 128
        || !body.metrics.iter().all(valid_point)
    {
        return Err(Problem::invalid("Invalid device run or metrics."));
    }
    let config = grad_core::device_config(&body.config)
        .ok_or_else(|| Problem::invalid("Expected a text SFT plan."))?;
    if !valid_config(&config) {
        return Err(Problem::invalid("Invalid SFT settings."));
    }
    check_slug(config["name"].as_str().unwrap_or_default())?;
    if !state
        .catalog
        .recognizes_device_model(config["model"].as_str().unwrap_or_default())
        // An existing run keeps its immutable settings even if an operator
        // removes the model while the device is offline.
        && state.store.run(ws, &body.run_id).await?.is_none()
    {
        return Err(Problem::invalid("Expected a catalog model."));
    }
    Ok(Json(
        state
            .store
            .report_device(
                ws,
                DeviceReport {
                    id: &body.run_id,
                    identity: &identity,
                    project: body.project.as_deref(),
                    config: &config,
                    digest: &body.dataset_sha256,
                    steps: body.total_steps,
                    offset: body.offset,
                    metrics: &body.metrics,
                    status: &body.status,
                },
            )
            .await?,
    ))
}

// A report is an observation, so we never ask the scheduler to plan it.
// Reject incompatible field types before a single report can break decoding
// of an entire page of runs.
fn valid_config(c: &Value) -> bool {
    [
        "rule_version",
        "template_revision",
        "lr_source",
        "schedule",
        "train_on",
        "thinking",
        "reduction",
        "select",
    ]
    .iter()
    .all(|k| c[k].is_string())
        && [
            "epochs",
            "batch_size",
            "eval_every_steps",
            "checkpoint_every_steps",
            "checkpoint_ttl_days",
        ]
        .iter()
        .all(|k| c[k].as_i64().is_some())
        && matches!(
            c["schedule"].as_str(),
            Some("linear" | "cosine" | "constant")
        )
        && ["epochs", "batch_size"]
            .iter()
            .all(|k| c[k].as_u64().is_some_and(|v| v > 0))
        && c["lr"].as_f64().is_some_and(|v| v > 0.0)
        && c["warmup"].is_number()
        && c["preserve_thinking"].is_boolean()
        && (c["reasoning_effort"].is_null() || c["reasoning_effort"].is_string())
        && c["adapter"]["kind"] == "lora"
        && ["rank", "alpha"]
            .iter()
            .all(|k| c["adapter"][k].as_i64().is_some())
        && ["merge_on_export", "train_multimodal_projector"]
            .iter()
            .all(|k| c["adapter"][k].is_boolean())
        && c["split"]["strategy"].is_string()
        && c["split"]["eval_fraction"].is_number()
        && ["seed", "train_records", "eval_records"]
            .iter()
            .all(|k| c["split"][k].as_i64().is_some())
        && c["optimizer"]["kind"] == "adamw"
        && ["weight_decay", "grad_clip"]
            .iter()
            .all(|k| c["optimizer"][k].is_number())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Model {
    execution_identity: String,
    run_id: String,
    upload_id: String,
}

/// Device bundles use the same untrusted-input validation as manual uploads.
/// The client cannot choose a different workspace, name, or base model.
pub(super) async fn save_model(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Json(input): Json<Model>,
) -> Result<(axum::http::StatusCode, Json<Value>)> {
    let ws = user.require("artifacts:write")?;
    user.require("runs:write")?;
    if user.execution_identity() != input.execution_identity
        || !input
            .run_id
            .strip_prefix("run_")
            .is_some_and(|s| hex(s, 24))
    {
        return Err(Problem::invalid("The model belongs to another execution."));
    }
    let key = crate::uploads::staging(ws, &input.upload_id)?;
    let bytes = state.store.objects()?.head(&key).await?;
    let result = state
        .store
        .save_device_model(
            ws,
            &input.execution_identity,
            &input.run_id,
            &input.upload_id,
            &key,
            bytes,
        )
        .await?;
    Ok((axum::http::StatusCode::ACCEPTED, Json(result)))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Backup {
    execution_identity: String,
    run_id: String,
    upload_id: String,
    step: i32,
}

pub(super) async fn backup(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Json(input): Json<Backup>,
) -> Result<Json<Value>> {
    let ws = user.require("artifacts:write")?;
    user.require("runs:write")?;
    if user.execution_identity() != input.execution_identity || input.step < 1 {
        return Err(Problem::invalid(
            "Check the signed-in workspace and checkpoint step.",
        ));
    }
    let staged = crate::uploads::staging(ws, &input.upload_id)?;
    Ok(Json(
        state
            .store
            .save_device_checkpoint(
                ws,
                &input.execution_identity,
                &input.run_id,
                input.step,
                &input.upload_id,
                &staged,
            )
            .await?,
    ))
}

pub(super) async fn restore(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Result<axum::response::Response> {
    let ws = user.require("artifacts:read")?;
    user.require("runs:read")?;
    let (mut meta, key) = state
        .store
        .device_checkpoint(ws, &user.execution_identity(), &id)
        .await?;
    meta["name"] = Value::from("recovery");
    meta["version"] = Value::from(id);
    crate::artifacts::Download::new(&meta, key, state.store.objects()?.clone())?
        .stream()
        .await
}
