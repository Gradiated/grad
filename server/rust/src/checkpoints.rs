use crate::{
    auth::Principal,
    common::check_slug,
    error::{Problem, Result},
    AppState,
};
use axum::{
    body::Bytes,
    extract::{Path, State},
    http::StatusCode,
    routing::{get, post},
    Extension, Json, Router,
};
use grad_store::StoreError;
use serde_json::{json, Value};

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/checkpoints/{id}", get(read).patch(update))
        .route("/checkpoints/{id}/promote", post(promote))
}

pub(crate) fn problem(id: &str, error: StoreError) -> Problem {
    match error{
        StoreError::NotFound=>Problem::missing("checkpoint","checkpoint_not_found",id),
        StoreError::Conflict=>Problem::new(StatusCode::GONE,"checkpoint_expired","Checkpoint expired",format!("Checkpoint '{id}' has expired.")),
        StoreError::Unsupported=>Problem::new(StatusCode::CONFLICT,"checkpoint_not_exportable","Checkpoint cannot be promoted",
            format!("Checkpoint '{id}' holds training state only. Use the trainer's export or a checkpoint with exported weights.")),
        _=>error.into()
    }
}

async fn read(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    s.store
        .checkpoint(user.require("runs:read")?, &id, None)
        .await
        .map(|row| crate::console::Resource::Checkpoint.json(row))
        .map_err(|e| problem(&id, e))
}

async fn update(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> Result<Json<Value>> {
    let ws = user.require("artifacts:write")?;
    if !body.as_object().is_some_and(|o| {
        !o.is_empty() && o.keys().all(|k| matches!(k.as_str(), "ttl_s" | "metadata"))
    }) {
        return Err(Problem::invalid("Provide ttl_s, metadata, or both."));
    }
    if !body["ttl_s"].is_null()
        && !body["ttl_s"]
            .as_u64()
            .is_some_and(|s| (300..=7776000).contains(&s))
    {
        return Err(Problem::invalid(
            "ttl_s must be null or an integer from 300 to 7776000.",
        ));
    }
    if body
        .get("metadata")
        .is_some_and(|v| !v.is_object() || v.to_string().len() > 16384)
    {
        return Err(Problem::invalid(
            "metadata must be an object of at most 16 KiB.",
        ));
    }
    s.store
        .checkpoint(ws, &id, Some(&body))
        .await
        .map(|row| crate::console::Resource::Checkpoint.json(row))
        .map_err(|e| problem(&id, e))
}

async fn promote(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    body: Bytes,
) -> Result<(StatusCode, Json<Value>)> {
    let ws = user.require("artifacts:write")?;
    let invalid = || Problem::invalid("Provide an optional artifact name using a lowercase slug.");
    let input = if body.is_empty() {
        json!({})
    } else {
        serde_json::from_slice(&body).map_err(|_| invalid())?
    };
    let obj = input
        .as_object()
        .filter(|o| o.keys().all(|k| k == "name"))
        .ok_or_else(invalid)?;
    let name = obj
        .get("name")
        .map(|v| v.as_str().ok_or_else(invalid))
        .transpose()?;
    if let Some(name) = name {
        check_slug(name).map_err(|_| invalid())?;
    }
    let release = s
        .store
        .promote_checkpoint(ws, &id, name)
        .await
        .map_err(|e| problem(&id, e))?;
    Ok((
        StatusCode::CREATED,
        crate::console::Resource::Artifact.json(release),
    ))
}

/// Dispatch only after checkpoint registration commits. Retried worker requests
/// reuse the same evaluation for this checkpoint and pinned specification.
pub(crate) async fn dispatch(
    state: &AppState,
    lease: &grad_store::Claim,
    checkpoint: &Value,
) -> Result<()> {
    let Some(specs) = lease.config["checkpoint_evals"].as_array() else {
        return Ok(());
    };
    let format = checkpoint["format"].as_str().unwrap_or("none");
    for spec in specs {
        let error = if matches!(format, "none" | "trainer_state" | "reference") {
            format!("The inference endpoint can't serve checkpoint format '{format}'.")
        } else if queue_eval(state, lease, checkpoint, spec).await.is_err() {
            "Could not queue the checkpoint evaluation. Check the pinned dataset and inference configuration.".to_owned()
        } else {
            continue;
        };
        let result = json!({"name":spec["name"],"step":checkpoint["step"],"checkpoint_id":checkpoint["id"],
             "eval_id":null,"dataset":spec["dataset"],"dataset_version":spec["dataset_version"],
             "status":"failed","score":null,"cost_usd":0,"error":error});
        state
            .store
            .checkpoint_eval_failed(&lease.id, &result)
            .await?;
    }
    Ok(())
}

async fn queue_eval(
    state: &AppState,
    lease: &grad_store::Claim,
    checkpoint: &Value,
    spec: &Value,
) -> Result<()> {
    use sha2::{Digest, Sha256};
    let ws = &lease.workspace_id;
    let id = checkpoint["id"].as_str().ok_or_else(Problem::internal)?;
    let digest = hex::encode(Sha256::digest(json!([id, spec]).to_string()));
    let key = format!("checkpoint-eval:{digest}");
    if state.store.eval_replay(ws, &key, &digest).await?.is_some() {
        return Ok(());
    }
    // Checkpoints share the base model's price and supported modalities.
    // Replace the target only after validating the pinned dataset and rubric.
    let model = lease.config["model"]
        .as_str()
        .ok_or_else(Problem::internal)?;
    let request = json!({"name":spec["name"],"dataset":spec["dataset"],"dataset_version":spec["dataset_version"],
        "models":[model],"rubric":spec["rubric"],"limit":spec["limit"],"samples":1,"temperature":0});
    let (_, mut config) = crate::evals::plan::prepare(state, ws, request, false).await?;
    if config["total_outputs"] == 0
        || config["local_scorers"]
            .as_array()
            .is_some_and(|s| !s.is_empty())
    {
        return Err(Problem::invalid(
            "This checkpoint evaluation requires tasks and server-side scoring.",
        ));
    }
    let mut target = config["model_targets"][model].take();
    target["inference_model"] = id.into();
    config["models"] = json!([id]);
    config["model_targets"] = json!({(id):target});
    config["run_id"] = lease.id.clone().into();
    config["run_step"] = checkpoint["step"].clone();
    state
        .store
        .create_eval(ws, &config, Some(&key), &digest)
        .await?;
    Ok(())
}
