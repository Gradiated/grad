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
fn valid_point(point: &Value, steps: i32) -> bool {
    point.as_object().is_some_and(|o| {
        o.iter().all(|(k, v)| {
            matches!(
                k.as_str(),
                "step" | "tokens" | "loss" | "lr" | "eval_loss" | "tokens_per_sec"
            ) && v.is_number()
        })
    }) && point["step"]
        .as_i64()
        .is_some_and(|s| (0..=i64::from(steps)).contains(&s))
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
        || !body
            .metrics
            .iter()
            .all(|m| valid_point(m, body.total_steps))
    {
        return Err(Problem::invalid("Invalid device run or metrics."));
    }
    let config = grad_core::device_config(&body.config)
        .ok_or_else(|| Problem::invalid("Expected a text SFT plan."))?;
    check_slug(config["name"].as_str().unwrap_or_default())?;
    if grad_core::model_size(config["model"].as_str().unwrap_or_default()).is_none() {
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
