use super::{aggregate, api, array, conflict, text, Result};
use crate::{auth::Worker, AppState, Problem};
use axum::{
    extract::{Path, State},
    Extension, Json,
};
use grad_store::{
    evals::{Guard, Lease, Page},
    Store, StoreError,
};
use serde_json::{json, Value};

fn lease(key: &str, request: &Value) -> Result<Lease> {
    let worker = text(request, "worker_id");
    let attempt = request["attempt"]
        .as_i64()
        .and_then(|n| i32::try_from(n).ok())
        .filter(|n| *n > 0);
    if key.is_empty() || worker.is_empty() || attempt.is_none() {
        return Err(Problem::invalid(
            "Expected a worker and a positive attempt.",
        ));
    }
    Ok(Lease {
        key: key.into(),
        worker: worker.into(),
        attempt: attempt.unwrap(),
    })
}

fn lost(e: StoreError) -> Problem {
    if matches!(e, StoreError::Conflict) {
        conflict("lease_lost", "The worker lease is no longer active.")
    } else {
        e.into()
    }
}

fn duration(request: &Value) -> Result<Option<i32>> {
    request
        .get("lease_seconds")
        .map(|v| {
            v.as_i64()
                .filter(|n| (1..=3600).contains(n))
                .map(|n| n as i32)
                .ok_or_else(|| Problem::invalid("Invalid eval lease duration."))
        })
        .transpose()
}

pub(crate) async fn claim_worker(state: &AppState, request: &Value) -> Result<Option<Value>> {
    let worker = text(request, "worker_id");
    let key = text(request, "worker_key");
    if key.is_empty() || worker.is_empty() {
        return Err(Problem::invalid("Missing evaluation worker."));
    }
    let Some(spec) = state
        .store
        .claim_eval(worker, key, duration(request)?.unwrap_or(180))
        .await?
    else {
        return Ok(None);
    };
    let id = text(&spec, "id");
    let attempt = spec["attempt"].as_i64().unwrap() as i32;
    let lease = Lease {
        key: key.to_owned(),
        worker: worker.to_owned(),
        attempt,
    };
    let mut targets = json!({});
    if let Some(models) = spec["model_targets"].as_object() {
        for (name, target) in models {
            targets[name] = json!({"inference_model": target["inference_model"]});
        }
    }
    let mut judges = spec["judge_targets"].clone();
    if let Some(models) = judges.as_object_mut() {
        for target in models.values_mut() {
            target
                .as_object_mut()
                .unwrap()
                .remove("price_per_million_tokens");
        }
    }
    let done = if spec["mode"] == "env" {
        json!({})
    } else {
        state.store.eval_done(id, &lease).await?
    };
    Ok(Some(json!({
        "id":id,"kind":"eval","attempt":attempt,"lease_seconds":spec["lease_seconds"],"lease_expires_at":spec["lease_expires_at"],
        "run":null,"import":null,"price_per_million_tokens":null,"max_cost_usd":null,"resume":null,"base":null,
        "dataset":{"version":spec["dataset_version"],"record_count":spec["record_count"],
            "download_url":format!("/v1/trainer-jobs/{id}/dataset?attempt={attempt}")},
        "eval":{"id":id,"workspace_id":spec["workspace_id"],"name":spec["name"],"mode":spec["mode"],
            "models":spec["models"],"model_targets":targets,"judge_targets":judges,
            "rubric":spec["rubric"],"samples":spec["samples"],"temperature":spec["temperature"],
            "max_tokens":spec["max_tokens"],"limit":spec["limit"],"done":done}
    })))
}

pub(crate) async fn heartbeat_worker(store: &Store, id: &str, request: &Value) -> Result<Value> {
    let lease = lease(text(request, "worker_key"), request)?;
    store
        .heartbeat_eval(id, &lease, duration(request)?)
        .await
        .map_err(lost)
}

pub(crate) async fn complete_worker(
    store: &Store,
    key: &str,
    id: &str,
    body: &Value,
) -> Result<Value> {
    let lease = lease(key, body)?;
    let spec = match store.eval_for_worker(id, &lease).await {
        Ok(spec) => spec,
        Err(StoreError::Conflict) => {
            let ws = store.eval_closed_by(id, &lease).await.map_err(lost)?;
            return completion_response(store, &ws, id).await;
        }
        Err(e) => return Err(e.into()),
    };
    let ws = text(&spec, "workspace_id");
    let guard = Guard::Worker(&lease);
    if spec["status"] != "cancelled" {
        match text(body, "status") {
            "completed" => aggregate::finish(store, ws, id, &guard).await?,
            "abandoned" => {
                let delay = match body.get("retry_after_seconds") {
                    None => 0,
                    Some(value) => value.as_u64().filter(|s| {
                        *s <= 86_400 && matches!(text(body, "reason"), "worker_error" | "compute_reclaimed")
                    }).ok_or_else(|| Problem::invalid("Expected retry_after_seconds between 0 and 86400 for worker_error or compute_reclaimed."))?,
                };
                store
                    .abandon_eval_after(
                        id,
                        &lease,
                        body["reason"] == "compute_reclaimed",
                        body["error"].as_str(),
                        delay,
                    )
                    .await?
            }
            "failed" => {
                store
                    .transition_eval(
                        id,
                        &guard,
                        "failed",
                        Some(
                            body["error"]
                                .as_str()
                                .unwrap_or("Evaluation worker failed."),
                        ),
                        None,
                    )
                    .await?
            }
            _ => return Err(Problem::invalid("Invalid evaluation completion status.")),
        }
    }
    if spec["status"] == "cancelled" {
        store.release_cancelled_eval(id, &lease).await?;
    }
    completion_response(store, ws, id).await
}

async fn completion_response(store: &Store, ws: &str, id: &str) -> Result<Value> {
    let eval = api::load(store, ws, id).await?;
    Ok(
        json!({"job_id":id,"kind":"eval","status":eval["status"],"run":null,"artifact":null,"import":null,"eval":eval}),
    )
}

pub(super) async fn post(
    State(state): State<AppState>,
    Extension(worker): Extension<Worker>,
    Path(id): Path<String>,
    Json(mut body): Json<Value>,
) -> Result<Json<Value>> {
    worker.require("eval")?;
    let lease = lease(&worker.key, &body)?;
    let spec = state
        .store
        .eval_for_worker(&id, &lease)
        .await
        .map_err(lost)?;
    if spec["status"] == "cancelled" {
        return Ok(Json(
            json!({"accepted":0,"generated":spec["generated"],"should_stop":true}),
        ));
    }
    let Some(Value::Array(rows)) = body.get_mut("outputs").map(Value::take) else {
        return Err(Problem::invalid("Expected an outputs array."));
    };
    let (accepted, generated) = api::insert(
        &state.store,
        text(&spec, "workspace_id"),
        &spec,
        &Guard::Worker(&lease),
        rows,
    )
    .await?;
    Ok(Json(
        json!({"accepted":accepted,"generated":generated,"should_stop":false}),
    ))
}

pub(super) async fn page(
    store: &Store,
    spec: &Value,
    cursor: Option<&str>,
    limit: usize,
) -> Result<Value> {
    let mut page = store
        .eval_outputs(
            text(spec, "workspace_id"),
            text(spec, "id"),
            &Page {
                limit,
                cursor,
                for_judging: true,
                ..Page::default()
            },
        )
        .await?;
    for row in page["data"].as_array_mut().unwrap() {
        if let Some(Value::String(key)) = row.as_object_mut().unwrap().remove("trajectory_key") {
            let raw = store.objects()?.get(&key).await?;
            row["trajectory"] = serde_json::from_slice(&raw).unwrap_or_default();
        }
    }
    Ok(page)
}

pub(super) async fn outputs(
    State(state): State<AppState>,
    Extension(worker): Extension<Worker>,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> Result<Json<Value>> {
    worker.require("eval")?;
    let lease = lease(&worker.key, &body)?;
    let spec = state
        .store
        .eval_for_worker(&id, &lease)
        .await
        .map_err(lost)?;
    Ok(Json(
        page(
            &state.store,
            &spec,
            body["cursor"].as_str(),
            body["limit"].as_u64().unwrap_or(50) as usize,
        )
        .await?,
    ))
}

pub(super) async fn scores(
    State(state): State<AppState>,
    Extension(worker): Extension<Worker>,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> Result<Json<Value>> {
    worker.require("eval")?;
    let lease = lease(&worker.key, &body)?;
    let spec = state
        .store
        .eval_for_worker(&id, &lease)
        .await
        .map_err(lost)?;
    if spec["status"] == "cancelled" {
        return Ok(Json(json!({"accepted":0,"should_stop":true})));
    }
    let mut batch = Vec::new();
    for entry in array(&body["scores"]) {
        let (tokens, cost) = api::judge_cost(&spec, &entry["judge_tokens"])?;
        if !entry["scores"].is_object() {
            return Err(Problem::invalid("Expected scorer values."));
        }
        batch.push(
            json!({"output_id":entry["output_id"],"scores":entry["scores"],"error":entry["error"],
            "judge_tokens":tokens,"judge_cost_usd":cost}),
        );
    }
    let accepted = state
        .store
        .set_eval_judgments(&id, &lease, &Value::Array(batch))
        .await?;
    Ok(Json(json!({"accepted":accepted,"should_stop":false})))
}

use super::{
    plan,
    scoring::{Admission, Scorers},
};
use futures_util::{
    stream::{self, FuturesUnordered},
    StreamExt,
};

#[derive(Clone)]
pub(super) struct Settings {
    pub lease: i32,
    pub poll: Duration,
    pub concurrency: usize,
    pub capacity_wait: Duration,
}
impl Settings {
    pub fn from_env() -> std::result::Result<Self, &'static str> {
        let get = |key, default: &str| std::env::var(key).unwrap_or_else(|_| default.to_owned());
        let lease = get("GRAD_LEASE_SECONDS", "180")
            .parse()
            .ok()
            .filter(|n| (30..=3600).contains(n))
            .ok_or("GRAD_LEASE_SECONDS must be between 30 and 3600")?;
        let poll = get("GRAD_POLL_INTERVAL_S", "1")
            .parse::<f64>()
            .ok()
            .filter(|n| (0.05..=60.).contains(n))
            .ok_or("GRAD_POLL_INTERVAL_S must be between 0.05 and 60")?;
        let concurrency = get("EVAL_CONCURRENCY", "8")
            .parse()
            .ok()
            .filter(|n| (1..=256).contains(n))
            .ok_or("EVAL_CONCURRENCY must be between 1 and 256")?;
        let capacity = get("GRAD_EVAL_CAPACITY_WAIT_SECONDS", "720")
            .parse::<u64>()
            .ok()
            .filter(|n| *n <= 86_400)
            .ok_or("GRAD_EVAL_CAPACITY_WAIT_SECONDS must be between 0 and 86400")?;
        Ok(Self {
            lease,
            capacity_wait: Duration::from_secs(capacity),
            poll: Duration::from_secs_f64(poll),
            concurrency,
        })
    }
    pub fn renew(&self) -> Duration {
        Duration::from_secs((self.lease as u64 / 3).min(30))
    }
}
use std::{collections::BTreeSet, future::Future, time::Duration};
use tokio_util::{sync::CancellationToken, task::AbortOnDropHandle};

// Leave time within Compose's 30s grace period to flush completed rows and
// hand back the lease, even if a model endpoint or the API stops responding.
pub(super) const DRAIN_LIMIT: Duration = Duration::from_secs(25);

const GENERATION_GRACE: Duration = Duration::from_secs(5);
const JUDGE_GRACE: Duration = Duration::from_secs(120);
const SHUTDOWN_GRACE: Duration = Duration::from_secs(10);

fn drain_grace(spec: &Value) -> Duration {
    if spec["mode"] != "score"
        && array(&spec["rubric"])
            .iter()
            .any(|item| item["kind"] == "judge")
    {
        GENERATION_GRACE + JUDGE_GRACE
    } else {
        GENERATION_GRACE
    }
}

async fn cutoff(signal: &CancellationToken, grace: Duration) {
    signal.cancelled().await;
    tokio::time::sleep(grace).await;
}

pub(super) enum Attempt {
    Finished(Result<()>),
    Reclaimed { retry_after: Option<u64> },
}

pub(super) async fn attempt(
    stop: &CancellationToken,
    work: impl Future<Output = Result<()>>,
) -> Attempt {
    if stop.is_cancelled() {
        return Attempt::Reclaimed { retry_after: None };
    }
    tokio::pin!(work);
    tokio::select! {
        biased;
        _ = stop.cancelled() => {
            // A restart spends the preemption budget even if the last
            // in-flight response also establishes a quota reset.
            let retry_after = match tokio::time::timeout(Duration::from_secs(15), work).await {
                Ok(Err(e)) => e.retry_after_seconds(),
                _ => None,
            };
            Attempt::Reclaimed { retry_after }
        }
        result = &mut work => Attempt::Finished(result),
    }
}

pub struct Evaluator {
    stop: CancellationToken,
    task: AbortOnDropHandle<()>,
}

impl Evaluator {
    pub async fn drain(self) {
        self.stop.cancel();
        if tokio::time::timeout(DRAIN_LIMIT, self.task).await.is_err() {
            eprintln!("Local evaluation worker did not drain before its deadline.");
        }
    }
}

pub fn start(store: Store) -> Evaluator {
    let settings = Settings::from_env().unwrap_or_else(|error| {
        eprintln!("{error}. Using embedded evaluation worker defaults.");
        Settings {
            lease: 180,
            poll: Duration::from_secs(1),
            concurrency: 8,
            capacity_wait: Duration::from_secs(720),
        }
    });
    let worker = format!("eval-{}", uuid::Uuid::new_v4());
    let key = uuid::Uuid::new_v4().to_string();
    let stop = CancellationToken::new();
    let shutdown = stop.clone();
    let task = tokio::spawn(async move {
        while !shutdown.is_cancelled() {
            match store.claim_eval(&worker, &key, settings.lease).await {
                Ok(Some(spec)) => {
                    let id = text(&spec, "id");
                    let lease = Lease {
                        worker: worker.clone(),
                        key: key.clone(),
                        attempt: spec["attempt"].as_i64().unwrap() as i32,
                    };
                    let work = execute(&store, &lease, &spec, &settings, &shutdown);
                    match attempt(&shutdown, work).await {
                        Attempt::Finished(Ok(())) => {}
                        Attempt::Finished(Err(e)) if super::scoring::capacity_expired(&e) => {
                            let message =
                                super::scoring::capacity_message(&e, settings.capacity_wait);
                            if store
                                .transition_eval(
                                    id,
                                    &Guard::Worker(&lease),
                                    "failed",
                                    Some(&message),
                                    None,
                                )
                                .await
                                .is_err()
                            {
                                eprintln!("Could not finish an evaluation after its capacity wait expired.");
                            }
                        }
                        Attempt::Finished(Err(e))
                            if e.status == axum::http::StatusCode::SERVICE_UNAVAILABLE =>
                        {
                            // Match the standalone worker: retry the uncommitted cells
                            // under a fresh lease, bounded by the job's failure budget.
                            if store
                                .abandon_eval_after(
                                    id,
                                    &lease,
                                    false,
                                    Some(super::scoring::retry_message(&e)),
                                    e.retry_after_seconds().unwrap_or_default(),
                                )
                                .await
                                .is_err()
                            {
                                eprintln!(
                                    "Could not release a retryable local evaluation attempt."
                                );
                            }
                        }
                        Attempt::Finished(Err(_)) => {
                            let _=store.transition_eval(id,&Guard::Worker(&lease),"failed",Some("Evaluation worker failed to read inputs, score outputs or commit the evaluation."),None).await;
                        }
                        Attempt::Reclaimed { retry_after } => {
                            if store
                                .abandon_eval_after(
                                    id,
                                    &lease,
                                    true,
                                    None,
                                    retry_after.unwrap_or_default(),
                                )
                                .await
                                .is_err()
                            {
                                eprintln!(
                                    "Could not release the local evaluation lease during shutdown."
                                );
                            }
                        }
                    }
                    continue;
                }
                Ok(None) => {}
                Err(e) => eprintln!("Cannot claim evaluation job: {e}"),
            }
            shutdown
                .run_until_cancelled(tokio::time::sleep(settings.poll))
                .await;
        }
    });
    Evaluator {
        stop,
        task: AbortOnDropHandle::new(task),
    }
}

async fn execute(
    store: &Store,
    lease: &Lease,
    spec: &Value,
    settings: &Settings,
    stop: &CancellationToken,
) -> Result<()> {
    let id = text(spec, "id");
    let mut renew = tokio::time::interval(settings.renew());
    let run = async {
        let scorers = Scorers::new(array(&spec["rubric"]), settings.capacity_wait)?;
        perform(
            Delivery::Embedded(store, lease),
            spec,
            &scorers,
            settings.concurrency,
            stop,
        )
        .await?;
        if stop.is_cancelled() {
            return Ok(());
        }
        aggregate::finish_with_retry(
            store,
            text(spec, "workspace_id"),
            id,
            &Guard::Worker(lease),
            true,
        )
        .await
    };
    tokio::pin!(run);
    loop {
        tokio::select! {
            result=&mut run=>return result,
            _=renew.tick()=>{
                if store.heartbeat_eval(id,lease,None).await?["should_stop"]==true{
                    store.release_cancelled_eval(id,lease).await?;
                    return Ok(());
                }
            }
        }
    }
}

pub(super) enum Delivery<'a> {
    Embedded(&'a Store, &'a Lease),
    Remote(&'a super::remote::Remote, &'a Value),
}

impl Delivery<'_> {
    async fn insert(&self, spec: &Value, rows: Vec<Value>) -> Result<()> {
        match self {
            Self::Embedded(store, lease) => {
                api::insert(
                    store,
                    text(spec, "workspace_id"),
                    spec,
                    &Guard::Worker(lease),
                    rows,
                )
                .await?;
            }
            Self::Remote(client, job) => {
                if client.post(job, "outputs", json!({"outputs":rows})).await?["should_stop"]
                    == true
                {
                    return Err(Problem::unavailable());
                }
            }
        }
        Ok(())
    }
}

// A failed endpoint must not erase the other cells already in flight.
// Commit the successful ones before handing the attempt back for a retry.
#[derive(Default)]
struct Batch {
    rows: Vec<Value>,
    outage: Option<Problem>,
    // Closing admission stops new rows and generation retries. A quota
    // reset or a failed shared judge also stops new judgments.
    admission: CancellationToken,
    quota: CancellationToken,
    shutdown: CancellationToken,
    capacity_expired: bool,
}

impl Batch {
    fn new(stop: &CancellationToken) -> Self {
        Self {
            admission: stop.child_token(),
            shutdown: stop.clone(),
            ..Self::default()
        }
    }

    fn push(&mut self, cell: Result<Value>) -> Result<()> {
        match cell {
            Ok(row) => self.rows.push(row),
            Err(error) if super::scoring::capacity_expired(&error) => {
                self.capacity_expired = true;
                self.outage.get_or_insert(error);
            }
            Err(error) if error.status == axum::http::StatusCode::SERVICE_UNAVAILABLE => {
                self.admission.cancel();
                // A concurrent gateway failure can carry a longer delay than
                // the first outage. Keep the quota signal and the longest wait.
                let previous = self.outage.take();
                let delay = error
                    .retry_after_seconds()
                    .max(previous.as_ref().and_then(Problem::retry_after_seconds));
                let cause = if error.code() == "rate_limited" {
                    self.quota.cancel();
                    error
                } else {
                    previous.unwrap_or(error)
                };
                self.outage = Some(cause.retry_after(delay));
            }
            Err(error) => return Err(error),
        }
        Ok(())
    }

    // Own the stream so returning drops both in-flight calls and any queued
    // judgments before the caller persists the final partial batch.
    async fn drain(
        &mut self,
        pending: impl futures_util::Stream<Item = Result<Value>>,
        outputs: Option<(&Delivery<'_>, &Value, usize)>,
    ) -> Result<()> {
        let admission = self.admission.clone();
        let shutdown = self.shutdown.clone();
        // Keep renewing the lease while accepted generations are being
        // graded. On SIGTERM leave five seconds for the final output flush.
        let grace = outputs.map_or(GENERATION_GRACE, |(_, spec, _)| drain_grace(spec));
        let pending = pending
            .take_until(cutoff(&admission, grace))
            .take_until(cutoff(&shutdown, SHUTDOWN_GRACE));
        tokio::pin!(pending);
        while !self.capacity_expired {
            let Some(row) = pending.next().await else {
                break;
            };
            let completed = row.is_ok();
            self.push(row)?;
            if let Some((delivery, spec, size)) = outputs.filter(|_| completed) {
                self.flush(delivery, spec, size).await?;
            }
        }
        Ok(())
    }

    async fn flush(&mut self, delivery: &Delivery<'_>, spec: &Value, size: usize) -> Result<()> {
        if self.rows.len() >= size {
            delivery
                .insert(spec, std::mem::take(&mut self.rows))
                .await?;
        }
        Ok(())
    }
}

pub(super) async fn perform(
    delivery: Delivery<'_>,
    spec: &Value,
    scorers: &Scorers,
    concurrency: usize,
    stop: &CancellationToken,
) -> Result<()> {
    if spec["mode"] == "env" {
        return judge_env(&delivery, spec, scorers, concurrency, stop).await;
    }
    let (mut records, done) = match delivery {
        Delivery::Embedded(store, lease) => (
            super::remote::embedded_records(store, spec).await?,
            store.eval_done(text(spec, "id"), lease).await?,
        ),
        Delivery::Remote(client, job) => (client.records(job).await?, spec["done"].clone()),
    };
    let score = spec["mode"] == "score";
    let samples = spec["samples"].as_u64().unwrap_or(1);
    let mut index = 0;
    let mut seen = BTreeSet::new();
    if let Some(done) = done.as_object() {
        for (model, cells) in done {
            for n in array(cells).iter().filter_map(Value::as_u64) {
                seen.insert((model.as_str(), n));
            }
        }
    }
    // Bound live records and HTTP calls. Dropping this collection cancels
    // pending work immediately when the worker loses its lease.
    let mut batch = Batch::new(stop);
    let admission = &batch.admission.clone();
    let quota = batch.quota.clone();
    let dedicated = CancellationToken::new();
    let judge_admission = if score {
        Admission::new(admission)
    } else if super::scoring::separate_judge() {
        Admission {
            start: &dedicated,
            retry: stop,
        }
    } else {
        Admission {
            start: &quota,
            retry: admission,
        }
    };
    let mut pending = FuturesUnordered::new();
    let batch_size = if score { 32 } else { 1 };
    // The done bitmap indexes eligible tasks in snapshot order. Both delivery
    // modes read the pinned bucket/file order, including delta replacements.
    let limit = spec["limit"].as_u64().unwrap_or(u64::MAX);
    'records: while (index as u64) < limit {
        let Some(Some(record)) = stop.run_until_cancelled(records.next()).await else {
            break;
        };
        let record = record?;
        let Some(task) = plan::task(&record, index) else {
            continue;
        };
        if score
            && (task.answer.is_none()
                || text(&record, "id").is_empty()
                || plan::already_scored(&record, array(&spec["rubric"])))
        {
            continue;
        }
        for model in array(&spec["models"]).iter().filter_map(Value::as_str) {
            for sample in 0..samples {
                if seen.contains(&(model, index as u64 * samples + sample)) {
                    continue;
                }
                let mut row = json!({
                    "model": model, "task_index": index, "task_id": task.id, "sample_index": sample,
                    "record": record, "input": task.prompt, "expected_output": record["expected_output"],
                    "output": null, "error": null, "scores": {},
                    "prompt_tokens": 0, "completion_tokens": 0,
                });
                if score {
                    row["output"] = json!(task.answer);
                }
                let reference = task.reference(score).map(str::to_owned);
                if !score && row["expected_output"].is_null() {
                    row["expected_output"] = json!(reference);
                }
                pending.push(async move {
                    if !score {
                        tokio::select! {
                            result = scorers.generate(spec, &mut row, admission) => result?,
                            _ = cutoff(admission, GENERATION_GRACE) => return Err(super::scoring::inference_outage()),
                        }
                    }
                    scorers
                        .score(spec, &mut row, reference.as_deref(), judge_admission)
                        .await?;
                    if score {
                        // Older API replicas bill the explicit usage fields.
                        let (tokens, _) = api::judge_cost(spec, &row["judge_tokens"])?;
                        row["prompt_tokens"] = json!(tokens);
                    }
                    Ok::<Value, Problem>(row)
                });
                if pending.len() >= concurrency {
                    let Some(next) = stop.run_until_cancelled(pending.next()).await else {
                        break 'records;
                    };
                    batch.push(next.ok_or_else(Problem::internal)?)?;
                    if batch.outage.is_some() {
                        break 'records;
                    }
                    batch.flush(&delivery, spec, batch_size).await?;
                }
            }
        }
        index += 1;
    }
    batch
        .drain(pending, Some((&delivery, spec, batch_size)))
        .await?;
    batch.flush(&delivery, spec, 1).await?;
    batch.outage.map_or(Ok(()), Err)
}

async fn judge_env(
    delivery: &Delivery<'_>,
    spec: &Value,
    scorers: &Scorers,
    concurrency: usize,
    stop: &CancellationToken,
) -> Result<()> {
    let id = text(spec, "id");
    loop {
        if stop.is_cancelled() {
            return Ok(());
        }
        let mut page = match delivery {
            Delivery::Embedded(store, _) => page(store, spec, None, 32).await?,
            Delivery::Remote(client, job) => {
                client
                    .post(job, "eval-outputs", json!({"limit":32}))
                    .await?
            }
        };
        let rows = page["data"].as_array_mut().ok_or_else(Problem::internal)?;
        if rows.is_empty() {
            return Ok(());
        }
        let embedded = matches!(delivery, Delivery::Embedded(..));
        let mut batch = Batch::new(stop);
        let admission = &batch.admission.clone();
        let pending = stream::iter(std::mem::take(rows))
            .take_until(admission.cancelled())
            .map(|mut row| async move {
                let target = &row["expected_output"];
                let reference = (!target.is_null()).then(|| {
                    target
                        .as_str()
                        .map_or_else(|| target.to_string(), str::to_owned)
                });
                scorers
                    .score(
                        spec,
                        &mut row,
                        reference.as_deref(),
                        Admission::new(admission),
                    )
                    .await?;
                let mut entry = json!({
                    "output_id": row["id"], "scores": row["scores"],
                    "error": row["error"], "judge_tokens": row["judge_tokens"],
                });
                if embedded {
                    let (count, cost) = api::judge_cost(spec, &row["judge_tokens"])?;
                    entry["judge_tokens"] = json!(count);
                    entry["judge_cost_usd"] = json!(cost);
                }
                Ok::<Value, Problem>(entry)
            })
            .buffer_unordered(concurrency);
        batch.drain(pending, None).await?;
        if batch.rows.is_empty() {
            return batch.outage.map_or(Ok(()), Err);
        }
        match delivery {
            Delivery::Embedded(store, lease) => {
                store
                    .set_eval_judgments(id, lease, &Value::Array(batch.rows))
                    .await?;
            }
            Delivery::Remote(client, job) => {
                if client
                    .post(job, "eval-scores", json!({"scores": batch.rows}))
                    .await?["should_stop"]
                    == true
                {
                    return Ok(());
                }
            }
        }
        if let Some(error) = batch.outage {
            return Err(error);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::StatusCode;

    use super::super::scoring::{capacity_expired, capacity_timeout};

    #[test]
    fn only_generated_rows_get_extra_grading_time() {
        let mut spec = json!({"mode":"score","rubric":[{"kind":"judge"}]});
        assert_eq!(drain_grace(&spec), GENERATION_GRACE);
        spec["mode"] = json!("eval");
        assert_eq!(drain_grace(&spec), GENERATION_GRACE + JUDGE_GRACE);
    }

    #[tokio::test]
    async fn shutdown_preserves_a_quota_reset_reported_during_drain() {
        for delay in [Some(180), None] {
            let stop = CancellationToken::new();
            let work = async {
                stop.cancel();
                tokio::task::yield_now().await;
                Err(capacity_timeout("rate_limited").retry_after(delay))
            };
            let Attempt::Reclaimed { retry_after } = attempt(&stop, work).await else {
                panic!("shutdown charged as a failed attempt");
            };
            assert_eq!(retry_after, delay);
        }
    }

    #[test]
    fn expired_rate_limit_stops_admission_and_retries_the_lease() {
        let mut batch = Batch::default();
        batch.push(Err(capacity_timeout("rate_limited"))).unwrap();
        assert!(batch.admission.is_cancelled());
        assert!(!batch.capacity_expired);
        let failure = batch.outage.unwrap();
        assert_eq!(failure.status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(!capacity_expired(&failure));
    }

    #[test]
    fn concurrent_gateway_errors_keep_the_quota_and_longest_delay() {
        let mut batch = Batch::default();
        for error in [
            super::super::scoring::inference_outage(),
            capacity_timeout("rate_limited").retry_after(Some(30)),
            super::super::scoring::inference_outage().retry_after(Some(60)),
        ] {
            batch.push(Err(error)).unwrap();
        }
        assert!(batch.quota.is_cancelled());
        let error = batch.outage.unwrap();
        assert_eq!(error.code(), "rate_limited");
        assert_eq!(error.retry_after_seconds(), Some(60));
    }

    #[tokio::test]
    async fn cooldown_drains_only_admitted_judgments_and_keeps_the_longest_delay() {
        let mut batch = Batch::default();
        let calls = stream::iter(0..10)
            .take_until(batch.admission.clone().cancelled_owned())
            .map(|i| async move {
                match i {
                    0 => Err(capacity_timeout("rate_limited").retry_after(Some(180))),
                    1 => Err(capacity_timeout("rate_limited").retry_after(Some(60))),
                    2 => {
                        tokio::task::yield_now().await;
                        Ok(json!({"output_id":"accepted"}))
                    }
                    _ => panic!("admitted new judgments after cooldown"),
                }
            })
            .buffer_unordered(3);
        batch.drain(calls, None).await.unwrap();
        assert_eq!(batch.rows, [json!({"output_id":"accepted"})]);
        assert_eq!(batch.outage.unwrap().retry_after_seconds(), Some(180));
    }

    #[tokio::test]
    async fn generation_timeout_drops_pending_calls_before_the_final_flush() {
        let mut batch = Batch::default();
        batch.push(Ok(json!({"task_id":"completed"}))).unwrap();
        batch
            .push(Err(capacity_timeout("capacity_unavailable")))
            .unwrap();
        let (sender, receiver) = tokio::sync::oneshot::channel::<Value>();
        let pending = stream::once(async move { Ok(receiver.await.unwrap()) });
        tokio::time::timeout(Duration::from_secs(1), batch.drain(pending, None))
            .await
            .unwrap()
            .unwrap();
        assert!(sender.is_closed());
        assert_eq!(batch.rows, [json!({"task_id":"completed"})]);
        assert_eq!(batch.outage.unwrap().code(), "capacity_unavailable");
    }

    #[tokio::test]
    async fn outage_stops_queued_judgments() {
        let mut batch = Batch::default();
        let calls = stream::iter(0..32)
            .take_until(batch.admission.clone().cancelled_owned())
            .map(|i| async move {
                assert_eq!(i, 0, "started a judgment after an outage");
                Err(Problem::unavailable())
            })
            .buffer_unordered(1);
        batch.drain(calls, None).await.unwrap();
        assert!(batch.outage.is_some());
    }

    #[tokio::test]
    async fn expired_judge_stops_admission_without_overwriting_an_earlier_outage() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let started = &AtomicUsize::new(0);
        let mut batch = Batch::default();
        let calls = stream::iter(0..32)
            .map(|i| async move {
                started.fetch_add(1, Ordering::SeqCst);
                match i {
                    0 => Ok(json!({"output_id":"completed"})),
                    1 => Err(Problem::unavailable()),
                    2 => Err(capacity_timeout("capacity_unavailable")),
                    _ => panic!("admitted more judgments after capacity expired"),
                }
            })
            .buffer_unordered(1);
        batch.drain(calls, None).await.unwrap();
        assert_eq!(started.load(Ordering::SeqCst), 3);
        assert_eq!(batch.rows, [json!({"output_id":"completed"})]);
        assert_eq!(
            batch.outage.unwrap().status,
            StatusCode::SERVICE_UNAVAILABLE
        );
    }
}
