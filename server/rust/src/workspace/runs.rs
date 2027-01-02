use super::{
    datasets,
    store::{self, Identity},
    Workspace,
};
use crate::artifacts::{download_ticket, Download};
use crate::runs::History;
use crate::{
    common::{self, List},
    error::{Problem, Result},
};
use axum::{
    extract::{Path, Query, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::sync::Notify;

pub(super) fn routes() -> Router<Workspace> {
    Router::new()
        .route("/runs", get(index).post(create))
        .route("/runs/plan", post(plan))
        .route("/runs/counts", get(counts))
        .route("/runs/{id}", get(show))
        .route("/runs/{id}/cancel", post(cancel))
        .route("/runs/{id}/metrics", get(metrics))
        .route("/runs/{id}/events", get(events))
        .route("/artifacts", get(artifacts))
        .route("/artifacts/{reference}", get(artifact))
        .route("/artifacts/{reference}/download", get(download))
        .route("/artifacts/{reference}/download-url", get(download_url))
        .route("/runs/{id}/checkpoints", get(empty))
        .route("/checkpoints", get(empty))
        .route("/trainers", get(empty))
        .route("/evals", get(empty))
}

async fn empty() -> Json<Value> {
    Json(json!({"data":[],"next_cursor":null}))
}

fn select_project(db: &Connection, name: Option<&Value>) -> Result<Option<String>> {
    if let Some(name) = name.filter(|v| !v.is_null()) {
        let name = name
            .as_str()
            .ok_or_else(|| Problem::invalid("Expected project to be a string."))?;
        return db
            .query_row("SELECT id FROM projects WHERE name=?", [name], |r| r.get(0))
            .optional()?
            .map(Some)
            .ok_or_else(|| Problem::invalid("Unknown project. Check grad projects list."));
    }
    let mut stmt = db.prepare("SELECT id FROM projects LIMIT 2")?;
    let ids = stmt
        .query_map([], |r| r.get::<_, String>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    match ids.as_slice() {
        [id] => Ok(Some(id.clone())),
        [] => Ok(None),
        _ => Err(Problem::invalid(
            "Specify a project when the workspace has more than one.",
        )),
    }
}

pub(super) fn project(db: &Connection, name: Option<&Value>) -> Result<String> {
    if let Some(id) = select_project(db, name)? {
        return Ok(id);
    }
    let id = store::id("prj");
    db.execute("INSERT INTO projects VALUES(?,'default-project')", [&id])?;
    Ok(id)
}

fn resolve(db: &Connection, mut req: Value) -> Result<(Value, Value)> {
    let pin = crate::runs::DatasetSnapshot::take(&mut req)?;
    let name = req["dataset"]
        .as_str()
        .ok_or_else(|| Problem::invalid("A dataset name is required."))?;
    let data = datasets::dataset(db, name)?;
    let latest = data["version"].as_u64().ok_or_else(Problem::internal)?;
    let version = if let Some(pin) = pin {
        if pin.version > latest {
            return Err(Problem::invalid("Unknown dataset snapshot version."));
        }
        pin.check_id(data["id"].as_str().ok_or_else(Problem::internal)?)?;
        pin.version
    } else {
        latest
    };
    let rows = datasets::snapshot(db, name, version)?;
    req.as_object_mut()
        .ok_or_else(Problem::internal)?
        .remove("project");
    let mut plan =
        grad_core::plan(&req, &rows, version).map_err(|e| Problem::invalid(e.to_string()))?;
    // The catalog throughput assumes a hosted H100. Local hardware varies.
    plan["estimated_duration_s"] = 0.into();
    plan["price_per_million_tokens"] = 0.into();
    plan["estimated_cost_usd"] = 0.into();
    plan["cost_breakdown"] = json!({"train_usd":0,"teacher_usd":0,"eval_usd":0});
    Ok((data, plan))
}

async fn plan(
    State(s): State<Workspace>,
    headers: HeaderMap,
    Json(req): Json<Value>,
) -> Result<Json<Value>> {
    let identity = Identity::new(&headers, "run", &req)?;
    s.db.transaction(move |db| {
        let existing = identity.replay(db)?;
        select_project(db, req.get("project"))?;
        let (_, mut plan) = resolve(db, req)?;
        if let Some(cached) = existing {
            plan["existing_run_config"] = current_run(db, &cached)?["resolved_config"].take();
        }
        Ok(Json(plan))
    })
    .await
}

async fn create(
    State(s): State<Workspace>,
    headers: HeaderMap,
    Json(req): Json<Value>,
) -> Result<(StatusCode, HeaderMap, Json<Value>)> {
    let identity = Identity::new(&headers, "run", &req)?;
    let (run, replayed) = submit(&s.db, s.wake, identity, req).await?;
    Ok((
        StatusCode::ACCEPTED,
        common::replay_headers(replayed),
        Json(run),
    ))
}

// The cached create response predates progress and artifacts.
fn current_run(db: &Connection, cached: &Value) -> Result<Value> {
    find(db, cached["id"].as_str().ok_or_else(Problem::internal)?)
}

async fn submit(
    db: &store::Store,
    wake: Arc<Notify>,
    identity: Identity,
    req: Value,
) -> Result<(Value, bool)> {
    db.transaction(move |db| {
        let (mut run, replayed) = identity.write(db, |db| enqueue(db, req))?;
        if replayed {
            run = current_run(db, &run)?;
        }
        // The blocking task outlives a disconnected client. The worker takes
        // the same connection lock, so it only sees committed work.
        wake.notify_one();
        Ok((run, replayed))
    })
    .await
}

#[tokio::test]
async fn replay_wakes_the_worker_after_a_lost_submission() {
    use futures_util::FutureExt;
    let root = tempfile::tempdir().unwrap();
    let db = store::Store::open(root.path()).unwrap();
    let wake = Arc::new(Notify::new());
    let mut headers = HeaderMap::new();
    headers.insert("idempotency-key", "retry".parse().unwrap());
    let req = json!({"name":"example"});
    let identity = || Identity::new(&headers, "run", &req).unwrap();
    // The first request committed but the worker never got its notification.
    let (original, _) = db
        .write(identity(), |db| {
            let run = json!({"id":"run_1","status":"queued"});
            db.execute("INSERT INTO runs VALUES('run_1',?)", [&run])?;
            Ok(run)
        })
        .await
        .unwrap();
    let (run, replayed) = submit(&db, wake.clone(), identity(), req).await.unwrap();
    assert!(replayed);
    assert_eq!(run, original);
    assert!(wake.notified().now_or_never().is_some());
}

fn enqueue(db: &Connection, req: Value) -> Result<Value> {
    let project_id = project(db, req.get("project"))?;
    let max_cost = req["max_cost_usd"].clone();
    let (data, plan) = resolve(db, req)?;
    let config = &plan["resolved_config"];
    let id = store::id("run");
    let now = store::now();
    let run = json!({"id":id,"workspace_id":"local","local_workspace":true,"name":config["name"],"project_id":project_id,
            "dataset_name":data["name"],"dataset_id":data["id"],"dataset_version":plan["dataset_version"],
            "recipe_kind":config["recipe_kind"],"resolved_config":config,"created_at":now,"updated_at":now,
            "status":"queued","phase":"queued","phase_since":now,"attempt":0,"max_attempts":1,
            "max_cost_usd":max_cost,"last_interruption":null,"workers_online":null,
            "autoscaling":null,"queue_position":null,"queue_message":null,"latest_metric":null,
            "eval_report":null,"artifact_id":null,"error":null,"finished_at":null,
            "price_per_million_tokens":0,"cost_usd":0,"tokens_processed":0,"current_step":0,
            "total_steps":plan["estimated_steps"],"checkpoint_evals":[],"min_gpu_memory_gb":plan["min_gpu_memory_gb"]});
    db.execute("INSERT INTO runs VALUES(?,?)", params![id, run])?;
    event(db, &id, json!({"type":"phase","phase":"queued","step":0}))?;
    Ok(run)
}

pub(super) fn event(db: &Connection, id: &str, mut value: Value) -> Result<()> {
    value["timestamp"] = store::now().into();
    value["run_id"] = id.into();
    value["attempt"] = 1.into();
    db.execute(
        "INSERT INTO events(run,body) VALUES(?,?)",
        params![id, value],
    )?;
    Ok(())
}

pub(super) fn find(db: &Connection, id: &str) -> Result<Value> {
    db.query_row("SELECT body FROM runs WHERE id=?", [id], |r| r.get(0))
        .optional()?
        .ok_or_else(|| Problem::missing("run", "run_not_found", id))
}

pub(super) fn save(db: &Connection, id: &str, run: &mut Value) -> Result<()> {
    if run["phase"].is_null() {
        run["phase_since"] = Value::Null;
    }
    run["updated_at"] = store::now().into();
    db.execute("UPDATE runs SET body=? WHERE id=?", params![&*run, id])?;
    Ok(())
}

async fn index(State(s): State<Workspace>, Query(q): Query<List>) -> Result<Json<Value>> {
    s.db.transaction(move |db| store::list(db, "runs", q).map(Json))
        .await
}

async fn counts(State(s): State<Workspace>, Query(q): Query<List>) -> Result<Json<Value>> {
    s.db.transaction(move |db| {
        let mut counts = json!({
            "queued":0,"running":0,"completed":0,"failed":0,
            "cancelled":0,"stopped_budget":0,"stopped_balance":0
        });
        let mut total = 0;
        let mut stmt = db.prepare(
            "SELECT body->>'status',count(*) FROM runs
             WHERE (instr(lower(body->>'name'),lower(?1)) OR id=?1)
             AND (?2 IS NULL OR body->>'project_id'=?2) GROUP BY 1",
        )?;
        let mut rows = stmt.query(params![q.q.unwrap_or_default(), q.project_id])?;
        while let Some(row) = rows.next()? {
            let n = row.get::<_, i64>(1)?;
            counts[row.get::<_, String>(0)?] = n.into();
            total += n;
        }
        Ok(Json(json!({"by_status":counts,"total":total})))
    })
    .await
}

async fn show(State(s): State<Workspace>, Path(id): Path<String>) -> Result<Json<Value>> {
    s.db.transaction(move |db| find(db, &id).map(Json)).await
}

async fn cancel(State(s): State<Workspace>, Path(id): Path<String>) -> Result<Json<Value>> {
    let run =
        s.db.transaction(move |db| {
            let mut run = find(db, &id)?;
            if run["finished_at"].is_null() {
                run["status"] = "cancelled".into();
                run["phase"] = Value::Null;
                run["finished_at"] = store::now().into();
                save(db, &id, &mut run)?;
            }
            Ok(Json(run))
        })
        .await?;
    s.wake.notify_one();
    Ok(run)
}

async fn history(s: Workspace, id: String, q: History, metrics: bool) -> Result<Value> {
    let start = i64::try_from(common::position(q.cursor.as_deref())?)
        .map_err(|_| grad_store::StoreError::InvalidCursor)?;
    let sample = if metrics { q.sampling()? } else { None };
    let after = q.after_step.unwrap_or(-1);
    s.db.transaction(move |db| {
        let run = find(db, &id)?;
        let mut stmt;
        let (mut rows, limit) = if let Some(points) = sample {
            stmt = db.prepare(include_str!("metric_curve.sql"))?;
            (stmt.query(params![id, start, points, after])?, None)
        } else {
            let limit = q.limit()?;
            stmt = db.prepare(
                "SELECT seq,body FROM events WHERE run=?1 AND seq>?2
             AND (NOT ?3 OR (body->>'type'='metric' AND body->>'step'>?4))
             ORDER BY seq LIMIT ?5",
            )?;
            (
                stmt.query(params![id, start, metrics, after, limit + 1])?,
                Some(limit as usize),
            )
        };
        let mut data = Vec::new();
        let mut seq = start;
        let mut more = false;
        while let Some(row) = rows.next()? {
            if Some(data.len()) == limit {
                more = true;
                break;
            }
            seq = row.get(0)?;
            let mut item = row.get::<_, Value>(1)?;
            item["seq"] = seq.into();
            if item["type"] == "metric" {
                item["metric"]["seq"] = seq.into();
                if metrics {
                    item = item["metric"].take()
                }
            }
            data.push(item);
        }
        if !metrics && !more && !run["finished_at"].is_null() {
            data.push(json!({
                "type":"completed","run_id":id,"seq":seq,"attempt":1,
                "timestamp":run["finished_at"],"status":run["status"],"run":run
            }));
        }
        let tail = common::cursor(seq as u64);
        Ok(json!({
            "run_id":id,"status":run["status"],"data":data,
            "next_cursor":more.then_some(&tail),"tail_cursor":tail
        }))
    })
    .await
}

async fn metrics(
    State(s): State<Workspace>,
    Path(id): Path<String>,
    Query(q): Query<History>,
) -> Result<Json<Value>> {
    history(s, id, q, true).await.map(Json)
}

async fn events(
    State(s): State<Workspace>,
    Path(id): Path<String>,
    Query(mut q): Query<History>,
    headers: HeaderMap,
) -> Result<Response> {
    if !headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.contains("text/event-stream"))
    {
        return Ok(Json(history(s, id, q, false).await?).into_response());
    }
    if let Some(seq) = headers
        .get("last-event-id")
        .and_then(|h| h.to_str().ok()?.parse().ok())
    {
        q.cursor = Some(common::cursor(seq));
    }
    let page = history(s.clone(), id.clone(), q, false).await?;
    Ok(crate::runs::follow(page, LocalEvents { workspace: s, id }))
}

struct LocalEvents {
    workspace: Workspace,
    id: String,
}

impl crate::runs::EventFeed for LocalEvents {
    async fn next_page(&mut self, cursor: &str, wait: bool) -> Option<Value> {
        if wait {
            tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        }
        let q = History {
            cursor: Some(cursor.into()),
            ..Default::default()
        };
        history(self.workspace.clone(), self.id.clone(), q, false)
            .await
            .ok()
    }
}

async fn artifacts(State(s): State<Workspace>, Query(q): Query<List>) -> Result<Json<Value>> {
    s.db.transaction(move |db| store::list(db, "artifacts", q).map(Json))
        .await
}

async fn lookup(s: &Workspace, reference: String) -> Result<Value> {
    s.db.transaction(move |db| {
        let name = reference.strip_suffix("@latest").unwrap_or(&reference);
        let row = db
            .query_row(
                "SELECT body FROM artifacts WHERE id=?1 OR body->>'name'=?2
             ORDER BY rowid DESC LIMIT 1",
                params![reference, name],
                |r| r.get(0),
            )
            .optional()?;
        row.ok_or_else(|| Problem::missing("artifact", "artifact_not_found", &reference))
    })
    .await
}

async fn artifact(
    State(s): State<Workspace>,
    Path(reference): Path<String>,
) -> Result<Json<Value>> {
    lookup(&s, reference).await.map(Json)
}

async fn grant(s: &Workspace, reference: String) -> Result<Download> {
    let data = lookup(s, reference).await?;
    let run = data["run_id"].as_str().ok_or_else(Problem::internal)?;
    Download::new(
        &data,
        format!("runs/{run}/artifact.grad.tar.gz"),
        grad_store::Objects::local(s.root.as_ref().clone()),
    )
}

async fn download_url(
    State(s): State<Workspace>,
    Path(reference): Path<String>,
) -> Result<Json<Value>> {
    download_ticket(&s.downloads, &s.origin, grant(&s, reference).await?)
}

async fn download(State(s): State<Workspace>, Path(reference): Path<String>) -> Result<Response> {
    grant(&s, reference).await?.stream().await
}

pub(super) async fn receive(
    State(s): State<Workspace>,
    Path(token): Path<String>,
) -> Result<Response> {
    s.downloads.resolve(&token)?.stream().await
}
