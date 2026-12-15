use std::{convert::Infallible, time::Duration};

use axum::{
    extract::{Path, Query, State},
    http::{header, HeaderMap, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    Extension, Json,
};
use grad_store::{DatasetRecords, Store};
use serde::Deserialize;
use serde_json::Value;

use crate::{
    common::{check_slug, cursor, idempotency, List},
    error::{Problem, Result},
    AppState, Principal,
};

pub(super) async fn list(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Query(query): Query<List>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:read")?;
    Ok(Json(state.store.runs(ws, &query.query()?).await?))
}

pub(super) async fn trainers(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Query(query): Query<List>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:read")?;
    Ok(Json(state.store.trainers(ws, &query.query()?).await?))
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
    Ok(Json(state.store.evals(ws, &filter).await?))
}

pub(super) async fn checkpoints(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    Query(query): Query<List>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:read")?;
    Ok(Json(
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
    Ok(Json(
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
    Ok(Json(
        state
            .store
            .cancel_run(user.require("runs:write")?, &id)
            .await?
            .ok_or_else(|| missing(&id))?,
    ))
}

// Plan outside the HTTP reactor. Creation must pin this exact dataset version,
// even when another upload finishes while the CPU-bound planner is running.
async fn resolve(state: &AppState, ws: &str, request: Value) -> Result<(DatasetRecords, Value)> {
    let name = request["dataset"]
        .as_str()
        .ok_or_else(|| Problem::invalid("A dataset name is required."))?;
    check_slug(name)?;
    let dataset = state
        .store
        .dataset_records(ws, name, None)
        .await?
        .ok_or_else(|| Problem::missing("dataset", "dataset_not_found", name))?;
    let (dataset, plan) = tokio::task::spawn_blocking(move || {
        let plan = grad_core::plan(&request, &dataset.records, dataset.version);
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
    if let Some(notice) = &state.local_notice {
        let warnings = plan["warnings"]
            .as_array_mut()
            .ok_or_else(Problem::internal)?;
        warnings.insert(0, Value::from(notice.as_ref()));
    }
    Ok((dataset, plan))
}

pub(super) async fn plan(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Json(request): Json<Value>,
) -> Result<Json<Value>> {
    let (_, plan) = resolve(&state, user.require("runs:read")?, request).await?;
    Ok(Json(plan))
}

pub(super) async fn create(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Json(request): Json<Value>,
) -> Result<(StatusCode, Json<Value>)> {
    let ws = user.require("runs:write")?;
    let key = idempotency(&headers)?;
    let budget = request["max_cost_usd"].as_f64();
    let (dataset, plan) = resolve(&state, ws, request).await?;
    let run = state
        .store
        .create_run(ws, &dataset, &plan, budget, key)
        .await?;
    Ok((StatusCode::ACCEPTED, Json(run)))
}

#[derive(Deserialize)]
pub(super) struct History {
    cursor: Option<String>,
    limit: Option<u32>,
    after_step: Option<i64>,
    max_points: Option<u32>,
}

impl History {
    fn limit(&self) -> Result<u32> {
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
    if q.after_step.is_some_and(|s| s < -1) {
        return Err(Problem::invalid("after_step must be >= -1."));
    }
    let cursor = q.cursor.as_deref();
    let page = match q.max_points {
        Some(points @ 2..=5000) => {
            state
                .store
                .metric_curve(ws, &id, cursor, points, q.after_step)
                .await?
        }
        Some(_) => return Err(Problem::invalid("max_points must be between 2 and 5000.")),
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
    Ok(follow(state.store, user.workspace, id, page))
}

// Resume at the last persisted event. Each store page already appends the
// terminal event only after the remaining history has been drained.
fn follow(store: Store, ws: String, id: String, mut page: Value) -> Response {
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
            if page["next_cursor"].is_null() {
                tokio::time::sleep(Duration::from_millis(500)).await;
            }
            let Some(tail) = page["tail_cursor"].as_str() else { break; };
            let Ok(Some(next)) = store.run_events(&ws, &id, Some(tail), 256).await else { break; };
            page = next;
        }
    };
    (
        [("x-accel-buffering", "no")],
        Sse::new(stream).keep_alive(KeepAlive::default()),
    )
        .into_response()
}
