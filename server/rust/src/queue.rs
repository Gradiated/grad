//! Shared trainer protocol. Credential scopes and the leased attempt are
//! checked before emitting any dataset URL or accepting a worker write.
use crate::{
    auth::Worker,
    datasets,
    error::{Problem, Result},
    evals, uploads, AppState,
};
use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    routing::{get, post},
    Extension, Json, Router,
};
use futures_util::TryStreamExt;
use grad_store::{
    queue::{job_blob, reported_tokens},
    Claim,
};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/trainer-jobs/claim", post(claim))
        .route("/trainer-jobs/{id}/heartbeat", post(heartbeat))
        .route("/trainer-jobs/{id}/events", post(event))
        .route("/trainer-jobs/{id}/progress", post(progress))
        .route("/trainer-jobs/{id}/uploads", post(upload))
        .route("/trainer-jobs/{id}/checkpoints", post(checkpoint))
        .route("/trainer-jobs/{id}/complete", post(complete))
        .route("/trainer-jobs/{id}/dataset", get(dataset))
}

fn job_kind(id: &str) -> Result<&'static str> {
    match id.split_once('_').map(|v| v.0) {
        Some("run") => Ok("train"),
        Some("eval") => Ok("eval"),
        Some("trn") => Ok("trainer"),
        Some("imp") => Ok("import"),
        Some("dsj") => Ok("dataset"),
        _ => Err(Problem::missing("job", "job_not_found", id)),
    }
}
fn validate(worker: &Worker, body: &mut Value, id: Option<&str>) -> Result<()> {
    if !body["worker_id"]
        .as_str()
        .is_some_and(|s| !s.trim().is_empty() && s.len() <= 256)
    {
        return Err(Problem::invalid("Expected a worker_id."));
    }
    if let Some(id) = id {
        worker.require(job_kind(id)?)?;
        attempt(body)?;
    }
    if let Some(sec) = body.get("lease_seconds") {
        if !sec.as_i64().is_some_and(|n| (30..=3600).contains(&n)) {
            return Err(Problem::invalid(
                "Lease must be between 30 and 3600 seconds.",
            ));
        }
    }
    body["worker_key"] = json!(worker.key);
    Ok(())
}
fn attempt(req: &Value) -> Result<i32> {
    req["attempt"]
        .as_u64()
        .and_then(|n| i32::try_from(n).ok())
        .filter(|n| *n > 0)
        .ok_or_else(|| Problem::invalid("Expected an attempt number."))
}

async fn claim(
    State(s): State<AppState>,
    Extension(w): Extension<Worker>,
    Json(mut body): Json<Value>,
) -> Result<Json<Value>> {
    validate(&w, &mut body, None)?;
    // A grant's memory ceiling may fill in an omitted report for placement.
    // Only the worker's own GPU observation establishes rollout readiness.
    let reported_gpu = body["gpu"]["memory_gb"].as_f64().is_some_and(|n| n > 0.);
    w.check_claim(&mut body)?;
    if body.get("lease_seconds").is_none() {
        body["lease_seconds"] = json!(180);
    }
    let kinds: Vec<String> = serde_json::from_value(
        body.get("kinds")
            .cloned()
            .unwrap_or(json!(["train", "import"])),
    )
    .map_err(|_| Problem::invalid("Invalid worker kinds."))?;
    let withdrawing = kinds.is_empty();
    let mut allowed: Vec<_> = kinds.into_iter().filter(|k| w.allows(k)).collect();
    if !withdrawing && allowed.is_empty() {
        return Err(Problem::new(
            StatusCode::FORBIDDEN,
            "job_kind_forbidden",
            "Forbidden",
            "No requested kind is allowed.",
        ));
    }
    // A fold reads provider-pending rows and snapshot scores: a worker that
    // doesn't declare it handles them is not a dataset worker at all.
    if !body["capabilities"]
        .as_array()
        .is_some_and(|c| c.iter().any(|c| c == "dataset_provider_snapshots"))
    {
        allowed.retain(|k| k != "dataset");
    }
    let mut claim = s.store.worker_claim(&body)?;
    if reported_gpu {
        claim.gpu_grant = w.grant_fingerprint.clone();
    }
    if !claim.capabilities.interactive {
        allowed.retain(|kind| kind != "trainer");
    }
    if !w.registered() {
        s.store.observe_worker(&claim, &allowed).await;
    }
    // A retry must recover its held lease even if an earlier kind now has work.
    if allowed.len() > 1 {
        if let Some(kind) = s.store.held_kind(claim.worker, claim.key, &allowed).await? {
            allowed.retain(|k| *k == kind);
        }
    }
    // Folds and imports share workers: the older claimable job goes first.
    // Only those two trade places; the other kinds keep their order.
    if let (Some(i), Some(d)) = (
        allowed.iter().position(|k| k == "import"),
        allowed.iter().position(|k| k == "dataset"),
    ) {
        let fold_first = s.store.fold_first().await?;
        if (d > i) == fold_first {
            let (from, to) = if fold_first { (d, i) } else { (i, d) };
            let kind = allowed.remove(from);
            allowed.insert(to, kind);
        }
    }
    let mut job = None;
    for kind in allowed {
        job = match kind.as_str() {
            "trainer" => s.store.claim_trainer(&claim).await?,
            "train" => s.store.claim_training(&claim).await?,
            "eval" => evals::claim_worker(&s, &body).await?,
            "import" => datasets::claim_import(&s, &body).await?,
            "dataset" => s.store.claim_fold(&body).await?,
            _ => None,
        };
        if let Some(ref mut job) = job {
            if let Err(error) = prepare_job(&s, job, &kind, &w).await {
                // URL signing and logger lookup can fail after commit. Only
                // release this exact attempt, even if a retry raced us.
                let id = job["id"].as_str().ok_or_else(Problem::internal)?;
                let outcome = json!({"worker_id":claim.worker,"worker_key":claim.key,
                    "attempt":job["attempt"],"status":"abandoned",
                    "error":"Unable to prepare the job for the worker."});
                match kind.as_str() {
                    "train" => s.store.interrupt_training_claim(id, &outcome).await?,
                    "trainer" => {
                        s.store.trainer_complete(id, &outcome).await?;
                    }
                    "dataset" => s.store.fold_unclaim(id, &outcome).await?,
                    _ => (),
                }
                return Err(error);
            }
            break;
        }
    }
    Ok(Json(
        json!({"protocol":"grad.trainer-protocol/1","job":job}),
    ))
}

// Apply the same boundary to claims, normal completions and cancellation retries.
// Only the response copy changes. The workspace keeps its integration references.
fn strip_worker_loggers(response: &mut Value, cloud: bool, worker: &Worker) {
    if cloud || worker.registered() {
        if let Some(fields) = response.as_object_mut() {
            fields.remove("loggers");
        }
        if let Some(config) = response
            .pointer_mut("/run/resolved_config")
            .and_then(Value::as_object_mut)
        {
            config.remove("loggers");
        }
    }
}

async fn prepare_loggers(
    store: &grad_store::Store,
    job: &mut Value,
    cloud: bool,
    worker: &Worker,
) -> Result<()> {
    if cloud || worker.registered() {
        strip_worker_loggers(job, cloud, worker);
        return Ok(());
    }

    let ws = job["run"]["workspace_id"]
        .as_str()
        .ok_or_else(Problem::internal)?;
    let loggers = crate::sources::loggers(store, ws, &job["run"]["resolved_config"]).await?;
    if loggers.as_array().is_some_and(|a| !a.is_empty()) {
        job["loggers"] = loggers;
    }
    Ok(())
}

async fn prepare_job(s: &AppState, job: &mut Value, kind: &str, worker: &Worker) -> Result<()> {
    if kind == "train" {
        prepare_loggers(&s.store, job, s.cloud.is_some(), worker).await?;
    }
    if kind == "dataset" {
        return datasets::sign_fold_links(s, &mut job["dataset_job"], &["base", "delta", "parts"])
            .await;
    }
    for field in ["resume", "base"] {
        if let Some(path) = job[field]
            .as_object_mut()
            .and_then(|obj| obj.remove("storage_key"))
        {
            job[field]["download_url"] =
                json!(uploads::get_url(s, path.as_str().ok_or_else(Problem::internal)?).await?);
        }
    }
    Ok(())
}

async fn heartbeat(
    State(s): State<AppState>,
    Extension(w): Extension<Worker>,
    Path(id): Path<String>,
    Json(mut req): Json<Value>,
) -> Result<Json<Value>> {
    validate(&w, &mut req, Some(&id))?;
    let kind = job_kind(&id)?;
    let mut result = match kind {
        "trainer" => s.store.trainer_heartbeat(&id, &req).await?,
        "eval" => evals::heartbeat_worker(&s.store, &id, &req).await?,
        "import" => s.store.import_heartbeat(&id, &req).await?,
        "dataset" => s.store.fold_heartbeat(&id, &req).await?,
        _ => s.store.training_heartbeat(&id, &req).await?,
    };
    s.store.record_heartbeat(&id, &req).await;
    if !w.registered()
        && s.billing.enabled()
        && matches!(kind, "trainer" | "train")
        && result["should_stop"] != true
    {
        let ws = s.store.billing_workspace(&id).await?;
        if !s.billing.can_continue(&ws).await {
            result["should_stop"] = json!(true);
            result["stop_reason"] = json!("insufficient_balance");
        }
    }
    Ok(Json(result))
}
#[derive(Deserialize)]
struct Attempt {
    attempt: i32,
}
async fn dataset(
    State(s): State<AppState>,
    Extension(w): Extension<Worker>,
    Path(id): Path<String>,
    Query(q): Query<Attempt>,
) -> Result<Json<Value>> {
    let kind = job_kind(&id)?;
    w.require(kind)?;
    if kind == "dataset" {
        // A long major fold signs its base again.
        let mut plan = s.store.fold_inputs(&id, q.attempt, &w.key).await?;
        datasets::sign_fold_links(&s, &mut plan, &["base", "deltas"]).await?;
        return Ok(Json(plan));
    }
    let (ws, dataset, version, labels) = s.store.pinned_input(&id, q.attempt, &w.key).await?;
    Ok(Json(
        datasets::dataset_plan(&s, &ws, &dataset, version as u64, labels.as_deref()).await?,
    ))
}
async fn event(
    State(s): State<AppState>,
    Extension(w): Extension<Worker>,
    Path(id): Path<String>,
    Json(mut req): Json<Value>,
) -> Result<StatusCode> {
    validate(&w, &mut req, Some(&id))?;
    if job_kind(&id)? != "train" {
        return Err(Problem::invalid("Only training jobs can report events."));
    }
    s.store.training_event(&id, &req).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn progress(
    State(s): State<AppState>,
    Extension(w): Extension<Worker>,
    Path(id): Path<String>,
    Json(mut req): Json<Value>,
) -> Result<Json<Value>> {
    validate(&w, &mut req, Some(&id))?;
    let lease = s.store.training_lease(&id, &req).await?;
    let metric = &req["metric"];
    if !metric["step"]
        .as_u64()
        .is_some_and(|step| step <= i32::MAX as u64)
        || !metric["tokens"].as_i64().is_some_and(|tokens| tokens >= 0)
    {
        return Err(Problem::invalid(
            "A metric requires a step and token count.",
        ));
    }
    // A replay can duplicate an already accepted step. Account for current
    // work independently of metric deduplication, before checking balance.
    if let Some(tokens) = reported_tokens(&req)? {
        s.store.flush_training_usage(&lease, tokens).await?;
    }
    s.store.metric(&lease, metric).await?;
    let run = s
        .store
        .run(&lease.workspace_id, &id)
        .await?
        .ok_or_else(Problem::internal)?;
    let stop = lease
        .max_cost_usd
        .zip(run["cost_usd"].as_f64())
        .is_some_and(|(budget, cost)| cost >= budget);
    let reason = if stop {
        Some("budget")
    } else if !w.registered() && !s.billing.can_continue(&lease.workspace_id).await {
        Some("insufficient_balance")
    } else {
        None
    };
    Ok(Json(
        json!({"status":run["status"],"should_stop":reason.is_some(),"stop_reason":reason,"cost_usd":run["cost_usd"]}),
    ))
}

fn digest<'a>(req: &'a Value, field: &str) -> Result<&'a str> {
    req[field]
        .as_str()
        .filter(|sha| {
            sha.len() == 64
                && sha
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        })
        .ok_or_else(|| Problem::invalid("Expected a SHA-256 digest."))
}

// Registered training results are untrusted import inputs. The managed
// importer requests its own ticket for the repacked artifact.
fn published_bundle(job: &str, kind: &str, registered: bool) -> bool {
    match kind {
        "checkpoint" => true,
        "artifact" => !(registered && job == "train"),
        _ => false,
    }
}

async fn upload(
    State(s): State<AppState>,
    Extension(w): Extension<Worker>,
    Path(id): Path<String>,
    Json(mut req): Json<Value>,
) -> Result<Json<Value>> {
    validate(&w, &mut req, Some(&id))?;
    let job = job_kind(&id)?;
    let kind = req["kind"].as_str().unwrap_or_default();
    let ws = match (job, kind) {
        ("trainer", "checkpoint" | "artifact") => s.store.trainer_lease(&id, &req).await?,
        ("import", "records" | "artifact") => s.store.import_lease(&id, &req).await?,
        ("dataset", "records") => s.store.fold_lease(&id, &req).await?,
        ("train", "checkpoint" | "artifact") => {
            s.store.training_lease(&id, &req).await?.workspace_id
        }
        _ => return Err(Problem::invalid("Upload kind does not match the job.")),
    };
    let sha = digest(&req, "sha256")?;
    let size = req["size_bytes"]
        .as_u64()
        .filter(|n| *n > 0)
        .ok_or_else(|| Problem::invalid("Expected a positive size."))?;
    if published_bundle(job, kind, w.registered()) {
        s.store.check_model_upload_size(size)?;
    }
    let key = job_blob(&ws, &id, attempt(&req)?, sha);
    Ok(Json(uploads::put_url(&s, &key, sha, size).await?))
}

async fn verified(
    s: &AppState,
    lease: &Claim,
    req: &Value,
    mut output: Option<tokio::fs::File>,
) -> Result<(String, i64)> {
    let sha = digest(req, "upload_id")?;
    let key = job_blob(&lease.workspace_id, &lease.id, lease.attempt, sha);
    let mut chunks = s.store.objects()?.stream(&key).await?;
    let mut hash = Sha256::new();
    let mut size = 0;
    while let Some(chunk) = chunks
        .try_next()
        .await
        .map_err(|_| Problem::unavailable())?
    {
        hash.update(&chunk);
        size += chunk.len() as i64;
        if let Some(file) = &mut output {
            file.write_all(&chunk)
                .await
                .map_err(|_| Problem::internal())?;
        }
    }
    if let Some(file) = &mut output {
        file.flush().await.map_err(|_| Problem::internal())?;
    }
    if size == 0 || hex::encode(hash.finalize()) != sha {
        return Err(Problem::invalid("Invalid worker upload."));
    }
    Ok((key, size))
}

async fn checkpoint(
    State(s): State<AppState>,
    Extension(w): Extension<Worker>,
    Path(id): Path<String>,
    Json(mut req): Json<Value>,
) -> Result<Json<Value>> {
    validate(&w, &mut req, Some(&id))?;
    let lease = s.store.training_lease(&id, &req).await?;
    // Fence stale attempts first, then validate before reading the upload.
    reported_tokens(&req)?;
    let (key, bytes) = if s.store.writes_encrypted_models() {
        // The store verifies the exact bytes it encrypts after checking for
        // a replay. A prior upload may already have left staging.
        let sha = digest(&req, "upload_id")?;
        (
            job_blob(&lease.workspace_id, &lease.id, lease.attempt, sha),
            None,
        )
    } else {
        let (key, bytes) = verified(&s, &lease, &req, None).await?;
        (key, Some(bytes))
    };
    // A private checkpoint can resume only on its assigned machine. It
    // cannot bypass validation by being promoted into a serving release.
    if w.registered() {
        req["format"] = Value::Null;
        req["metadata"] = json!({});
    }
    let checkpoint = s.store.record_checkpoint(&lease, &req, &key, bytes).await?;
    if !w.registered() {
        crate::checkpoints::dispatch(&s, &lease, &checkpoint).await?;
    }
    Ok(Json(checkpoint))
}

async fn complete(
    State(s): State<AppState>,
    Extension(w): Extension<Worker>,
    Path(id): Path<String>,
    Json(mut req): Json<Value>,
) -> Result<Json<Value>> {
    validate(&w, &mut req, Some(&id))?;
    match job_kind(&id)? {
        "trainer" => return Ok(Json(s.store.trainer_complete(&id, &req).await?)),
        "import" => return Ok(Json(s.store.import_complete(&id, &req).await?)),
        "dataset" => {
            if !matches!(
                req["status"].as_str(),
                Some("completed" | "failed" | "abandoned")
            ) {
                return Err(Problem::new(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "unsupported_completion",
                    "Unsupported completion",
                    "A fold must be completed, failed or abandoned.",
                ));
            }
            return Ok(Json(s.store.fold_complete(&id, &req).await?));
        }
        "eval" => {
            return Ok(Json(
                evals::complete_worker(&s.store, &w.key, &id, &req).await?,
            ))
        }
        _ => (),
    }
    let lease = match s.store.training_lease(&id, &req).await {
        Ok(lease) => lease,
        Err(grad_store::StoreError::Conflict) => {
            let run = s.store.acknowledge_cancel(&id, &req).await?;
            let mut response = json!({"job_id":id,"kind":"train","status":"cancelled",
                "run":run,"artifact":null,"import":null,"eval":null,"trainer":null});
            strip_worker_loggers(&mut response, s.cloud.is_some(), &w);
            return Ok(Json(response));
        }
        Err(error) => return Err(error.into()),
    };
    let tokens = reported_tokens(&req)?;
    let status = req["status"]
        .as_str()
        .ok_or_else(|| Problem::invalid("Expected a completion status."))?;
    if !matches!(
        status,
        "completed" | "stopped_budget" | "failed" | "cancelled" | "interrupted" | "abandoned"
    ) {
        return Err(Problem::invalid("Invalid training completion status."));
    }
    let private = w.registered();
    if private && status == "stopped_budget" {
        return Err(Problem::invalid("Private training has no managed budget."));
    }
    let bundle =
        if status == "completed" || (status == "stopped_budget" && !req["upload_id"].is_null()) {
            let file = tempfile::NamedTempFile::new().map_err(|_| Problem::internal())?;
            let (handle, path) = file.into_parts();
            verified(&s, &lease, &req, Some(tokio::fs::File::from_std(handle))).await?;
            Some(path)
        } else {
            None
        };
    if let Some(tokens) = tokens {
        s.store.flush_training_usage(&lease, tokens).await?;
    }
    match status {
        "completed" if private => {
            let path = bundle.as_deref().ok_or_else(Problem::internal)?;
            let bytes = tokio::fs::metadata(path)
                .await
                .map_err(|_| Problem::internal())?
                .len();
            let sha = digest(&req, "upload_id")?;
            let key = uploads::staging(&lease.workspace_id, sha)?;
            s.store
                .objects()?
                .put_file_verified(&key, path, bytes, sha)
                .await?;
            s.store.complete_private(&lease, sha, &key, bytes).await?;
        }
        "completed" => {
            let examples = crate::history::bounded_examples(&req["examples"]);
            s.store
                .complete_with_examples(
                    &lease,
                    Ok(bundle.as_deref().ok_or_else(Problem::internal)?),
                    examples.as_ref(),
                )
                .await?;
        }
        "stopped_budget" => {
            s.store
                .stop_training(
                    &lease,
                    req["stop_reason"] == "insufficient_balance",
                    bundle.as_deref(),
                )
                .await?
        }
        "failed" => {
            s.store
                .complete(
                    &lease,
                    Err(req["error"].as_str().unwrap_or("Training failed")),
                )
                .await?
        }
        _ => s.store.interrupt_training(&id, &req).await?,
    }
    let run = s
        .store
        .run(&lease.workspace_id, &id)
        .await?
        .ok_or_else(Problem::internal)?;
    let artifact = match run["artifact_id"].as_str() {
        Some(artifact) => s.store.artifact(&lease.workspace_id, artifact).await?,
        None => None,
    };
    let mut response = json!({"job_id":id,"kind":"train","status":run["status"],"run":run,
        "artifact":artifact,"import":null,"eval":null,"trainer":null});
    strip_worker_loggers(&mut response, s.cloud.is_some(), &w);
    Ok(Json(response))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_raw_registered_training_archives_defer_the_model_limit() {
        assert!(!published_bundle("train", "artifact", true));
        assert!(published_bundle("train", "artifact", false));
        assert!(published_bundle("train", "checkpoint", true));
        assert!(published_bundle("import", "artifact", false));
        assert!(published_bundle("trainer", "artifact", false));
        assert!(!published_bundle("import", "records", false));
    }

    #[tokio::test]
    async fn cloud_and_registered_claims_never_resolve_or_send_loggers() {
        let store =
            grad_store::Store::connect_lazy("postgres://127.0.0.1:1/grad?sslmode=disable").unwrap();
        for (cloud, key) in [
            (true, "static"),
            (true, "lease"),
            (false, "registered:private"),
        ] {
            let worker = Worker {
                key: key.into(),
                kinds: vec!["train".into()],
                host: None,
                gpu_memory_gb: None,
                grant_fingerprint: None,
            };
            let mut job = json!({
                "attempt": 2,
                "loggers": [{"api_key":"synthetic"}],
                "run": {"workspace_id":"ws", "resolved_config":{
                    "model":"base",
                    "loggers":[{"kind":"wandb","integration_id":"one"},
                               {"kind":"mlflow","integration_id":"two","api_key":"synthetic"}]
                }}
            });

            let mut completion = json!({"status":"cancelled","run":job["run"]});
            strip_worker_loggers(&mut completion, cloud, &worker);
            assert_eq!(
                completion,
                json!({"status":"cancelled","run":{
                    "workspace_id":"ws","resolved_config":{"model":"base"}
                }})
            );
            for _ in 0..2 {
                prepare_loggers(&store, &mut job, cloud, &worker)
                    .await
                    .unwrap();
                assert_eq!(
                    job,
                    json!({"attempt":2,"run":{"workspace_id":"ws","resolved_config":{"model":"base"}}})
                );
            }
        }
    }
}
