//! Only a signed-in owner can manage a registration and submit its work.
//! The private worker token is accepted solely on the training protocol.
use crate::{
    auth::Worker,
    common::{check_slug, idempotency},
    error::{Problem, Result},
    AppState, Principal,
};
use axum::{
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    Extension, Json,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Registration {
    name: String,
    token_sha256: String,
}

pub(super) async fn register(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Json(input): Json<Registration>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:write")?;
    check_slug(&input.name)?;
    if matches!(input.name.as_str(), "cloud" | "local" | "auto")
        || input.token_sha256.len() != 64
        || !input
            .token_sha256
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err(Problem::invalid(
            "Choose a private worker name and provide its token digest.",
        ));
    }
    let mut worker = state
        .store
        .register_worker(
            ws,
            &user.execution_identity(),
            &input.name,
            &input.token_sha256,
        )
        .await?;
    // Route support on the server alone says nothing about the gateway.
    if state.advertise_registered_job_api {
        worker["dedicated_job_api"] = json!(true);
    }
    Ok(Json(worker))
}

pub(super) async fn list(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
) -> Result<Json<Value>> {
    let data = state
        .store
        .registered_workers(user.require("runs:read")?, &user.execution_identity())
        .await?;
    Ok(Json(json!({"data":data})))
}

pub(super) async fn revoke(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Result<StatusCode> {
    state
        .store
        .revoke_worker(user.require("runs:write")?, &user.execution_identity(), &id)
        .await?;
    Ok(StatusCode::NO_CONTENT)
}

pub(super) async fn authenticate(state: &AppState, token: &str) -> Result<Worker> {
    let hash = hex::encode(Sha256::digest(token.as_bytes()));
    let id = state
        .store
        .registered_key(&hash)
        .await?
        .ok_or_else(crate::auth::unauthorized)?;
    Ok(Worker {
        key: format!("registered:{id}"),
        host: Some(id),
        gpu_memory_gb: None,
        grant_fingerprint: None,
        kinds: vec!["train".into()],
    })
}

pub(super) async fn submit(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    headers: HeaderMap,
    raw: axum::body::Bytes,
) -> Result<(StatusCode, HeaderMap, Json<Value>)> {
    let ws = user.require("runs:write")?;
    user.require("datasets:read")?;
    user.require("artifacts:write")?;
    let owner = user.execution_identity();
    let key = idempotency(&headers)?;
    let hash = hex::encode(
        Sha256::new()
            .chain_update(format!("POST /v1/workers/{id}/runs\n{owner}\n"))
            .chain_update(&raw)
            .finalize(),
    );
    let accepted = |run: Value, replayed: bool| {
        (
            StatusCode::ACCEPTED,
            crate::common::replay_headers(replayed),
            crate::console::Resource::Run.json(run),
        )
    };
    if let Some(key) = key {
        if let Some(run) = state.store.replay_run(ws, key, &hash).await? {
            return Ok(accepted(run, true));
        }
    }
    if !state
        .store
        .registered_workers(ws, &owner)
        .await?
        .iter()
        .any(|w| w["id"] == id)
    {
        return Err(Problem::missing("worker", "worker_not_found", &id));
    }
    let request: Value = serde_json::from_slice(&raw)
        .map_err(|_| Problem::invalid("Expected a JSON run request."))?;
    let recipe = &request["recipe"];
    if recipe["kind"] != "sft"
        || !request["max_cost_usd"].is_null()
        || [
            "base_artifact",
            "loggers",
            "evals",
            "teacher",
            "environment",
        ]
        .iter()
        .any(|key| !recipe[*key].is_null())
    {
        return Err(Problem::invalid("Private machines accept catalog SFT without integrations, evaluations or a managed spending limit."));
    }
    let (dataset, mut plan, labels) =
        crate::runs::resolve(&state, ws, request, crate::runs::Execution::Private).await?;
    let config = &plan["resolved_config"];
    if labels.is_some()
        || !config["base_artifact"].is_null()
        || ["loggers", "checkpoint_evals"]
            .iter()
            .any(|k| config[*k].as_array().is_some_and(|items| !items.is_empty()))
        || config["recipe_kind"] != "sft"
        || config["adapter"]["kind"] != "lora"
        || config["adapter"]["merge_on_export"] == true
    {
        return Err(Problem::invalid("Expected catalog LoRA SFT."));
    }
    plan["assignment"] = json!(id);
    plan["owner"] = json!(owner);
    let (run, replayed) = state
        .store
        .create_run_once(ws, &dataset, &plan, None, (key, Some(&hash)), None)
        .await?;
    Ok(accepted(run, replayed))
}
