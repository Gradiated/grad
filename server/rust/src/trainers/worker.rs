use super::*;
use crate::{auth::Worker, uploads::get_url};
use axum::response::{
    sse::{Event, KeepAlive, Sse},
    IntoResponse, Response,
};
use std::{
    convert::Infallible,
    time::{Duration, Instant},
};

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/trainer-jobs/{id}/ready", post(ready))
        .route("/trainer-jobs/{id}/ops/next", post(next))
        .route("/trainer-jobs/{id}/ops/{seq}/result", post(result))
        .route("/trainer-jobs/{id}/ops/{op}/chunks", post(chunks))
        .route("/trainer-jobs/{id}/samples/claim", post(samples))
        .route(
            "/trainer-jobs/{id}/samples/{op}/result",
            post(sample_result),
        )
        .route("/trainer-jobs/{id}/states", post(save))
        .route("/trainer-jobs/{id}/park", post(park))
}

fn bind(worker: Worker, body: &mut Value) -> Result<()> {
    worker.require("trainer")?;
    number(body, "attempt", 1, i32::MAX, None)?;
    if !body["worker_id"]
        .as_str()
        .is_some_and(|v| (1..=160).contains(&v.len()))
    {
        return Err(Problem::invalid("Expected worker_id."));
    }
    body["worker_key"] = worker.key.into();
    Ok(())
}

fn lease(e: StoreError) -> Problem {
    if matches!(e, StoreError::Conflict) {
        conflict("lease_lost", "The trainer lease changed or expired.")
    } else {
        e.into()
    }
}

async fn ready(
    State(state): State<AppState>,
    Extension(worker): Extension<Worker>,
    Path(id): Path<String>,
    Json(mut body): Json<Value>,
) -> Result<StatusCode> {
    bind(worker, &mut body)?;
    if !body["template_revision"]
        .as_str()
        .is_some_and(|r| !r.is_empty())
        || !body["stop_token_ids"]
            .as_array()
            .is_some_and(|a| a.len() <= 64 && a.iter().all(Value::is_u64))
    {
        return Err(Problem::invalid(
            "Provide the loaded template revision and stop token IDs.",
        ));
    }
    if body.get("max_seq_len").is_some() {
        number(&body, "max_seq_len", 1, i32::MAX, None)?;
    }
    state.store.trainer_ready(&id, &body).await.map_err(lease)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn hydrate(state: &AppState, id: &str, body: &Value, op: &mut Value) -> Result<()> {
    let Some(fields) = op.as_object_mut() else {
        return Ok(());
    };
    if let Some(Value::String(key)) = fields.remove("request_key") {
        fields.insert("request_url".into(), get_url(state, &key).await?.into());
    }
    if let Some(Value::Array(raw)) = fields.remove("media_ids") {
        if !raw.is_empty() {
            let ids: Vec<String> =
                serde_json::from_value(Value::Array(raw)).map_err(|_| Problem::internal())?;
            let ws = state.store.trainer_lease(id, body).await.map_err(lease)?;
            let mut urls = state.store.trainer_media(&ws, &ids).await?;
            for key in ids {
                if let Some(value) = urls[&key]["storage_key"].as_str() {
                    urls[&key] = get_url(state, value).await?.into();
                }
            }
            fields.insert("media_urls".into(), urls);
        }
    }
    if let Some(adapter) = fields.remove("adapter_ref") {
        if let Some(key) = adapter["storage_key"].as_str() {
            // Previously queued requests use the same unavailable-adapter
            // response as an expired checkpoint. Keep the adapter identity.
            let unavailable = if key.starts_with('/') {
                true
            } else if let Some(reference) = adapter["checkpoint_id"].as_str() {
                let ws = state.store.trainer_lease(id, body).await.map_err(lease)?;
                match state.store.trainer_adapter(&ws, reference, true).await {
                    Ok(_) => false,
                    Err(StoreError::NotFound | StoreError::Conflict | StoreError::Unsupported) => {
                        true
                    }
                    Err(e) => return Err(e.into()),
                }
            } else {
                false
            };
            let url = if unavailable {
                Value::Null
            } else {
                get_url(state, key).await?.into()
            };
            fields.insert("adapter_url".into(), url);
            fields.insert("adapter_key".into(), adapter["key"].clone());
            fields.insert("adapter_format".into(), adapter["format"].clone());
        }
    }
    Ok(())
}

async fn next(
    State(state): State<AppState>,
    Extension(worker): Extension<Worker>,
    Path(id): Path<String>,
    Json(mut body): Json<Value>,
) -> Result<Json<Value>> {
    bind(worker, &mut body)?;
    let end = operation::deadline(body["wait_s"].as_f64().unwrap_or(20.))?;
    let mut updates = state.store.updates(&id);
    loop {
        let mut reply = state
            .store
            .next_trainer_op(&id, &body)
            .await
            .map_err(lease)?;
        if reply["close"] == true
            || !reply["op"].is_null()
            || reply["samples"] != 0
            || Instant::now() >= end
        {
            hydrate(&state, &id, &body, &mut reply["op"]).await?;
            return Ok(Json(reply));
        }
        updates
            .wait(
                end.saturating_duration_since(Instant::now())
                    .min(Duration::from_millis(500)),
            )
            .await;
    }
}

async fn samples(
    State(state): State<AppState>,
    Extension(worker): Extension<Worker>,
    Path(id): Path<String>,
    Json(mut body): Json<Value>,
) -> Result<Json<Value>> {
    bind(worker, &mut body)?;
    let gather = number(&body, "gather_ms", 0, 500, Some(50))?;
    if gather > 0 {
        tokio::time::sleep(Duration::from_millis(gather as u64)).await;
    }
    let mut reply = state
        .store
        .trainer_samples(&id, &body)
        .await
        .map_err(lease)?;
    if let Some(ops) = reply["ops"].as_array_mut() {
        for op in ops {
            hydrate(&state, &id, &body, op).await?;
        }
    }
    Ok(Json(reply))
}

async fn result(
    State(state): State<AppState>,
    Extension(worker): Extension<Worker>,
    Path((id, seq)): Path<(String, i32)>,
    Json(mut body): Json<Value>,
) -> Result<Json<Value>> {
    bind(worker, &mut body)?;
    Ok(Json(
        state
            .store
            .trainer_result(&id, Some(seq), None, &body)
            .await
            .map_err(lease)?,
    ))
}

async fn sample_result(
    State(state): State<AppState>,
    Extension(worker): Extension<Worker>,
    Path((id, op)): Path<(String, String)>,
    Json(mut body): Json<Value>,
) -> Result<Json<Value>> {
    bind(worker, &mut body)?;
    Ok(Json(
        state
            .store
            .trainer_result(&id, None, Some(&op), &body)
            .await
            .map_err(lease)?,
    ))
}

async fn save(
    State(state): State<AppState>,
    Extension(worker): Extension<Worker>,
    Path(id): Path<String>,
    Json(mut body): Json<Value>,
) -> Result<Json<Value>> {
    bind(worker, &mut body)?;
    Ok(Json(
        state
            .store
            .save_trainer_state(&id, &body)
            .await
            .map_err(lease)?,
    ))
}

async fn park(
    State(state): State<AppState>,
    Extension(worker): Extension<Worker>,
    Path(id): Path<String>,
    Json(mut body): Json<Value>,
) -> Result<Json<Value>> {
    bind(worker, &mut body)?;
    Ok(Json(
        state.store.park_trainer(&id, &body).await.map_err(lease)?,
    ))
}

async fn chunks(
    State(state): State<AppState>,
    Extension(worker): Extension<Worker>,
    Path((id, op)): Path<(String, String)>,
    Json(mut body): Json<Value>,
) -> Result<Json<Value>> {
    bind(worker, &mut body)?;
    let batch = body["chunks"]
        .as_array()
        .filter(|a| (1..=64).contains(&a.len()))
        .ok_or_else(|| Problem::invalid("Send 1 to 64 chunks."))?;
    for chunk in batch {
        if !chunk["delta_tokens"]
            .as_array()
            .is_some_and(|a| a.len() <= 512 && a.iter().all(Value::is_u64))
            || !chunk["delta_text"]
                .as_str()
                .is_some_and(|s| s.len() <= 16384)
            || !chunk["index"].is_u64()
        {
            return Err(Problem::invalid("Invalid token stream chunk."));
        }
    }
    let start = body
        .get("start_seq")
        .map(|_| number(&body, "start_seq", 1, 32768, None))
        .transpose()?;
    let accepted = state
        .store
        .append_trainer_chunks(&id, &op, &body, start, batch)
        .await
        .map_err(|e| match e {
            StoreError::InvalidCursor => {
                conflict("invalid_chunk_seq", "A streaming batch is missing.")
            }
            StoreError::InvalidFilter => Problem::invalid("Stream buffer limit exceeded."),
            _ => lease(e),
        })?;
    Ok(Json(json!({"accepted":accepted})))
}

/// Poll the replay buffer independently of the durable operation. The final
/// read must happen *after* observing completion so the last delta isn't lost.
pub(super) struct Replay {
    row: Value,
    check_at: Instant,
    delay: Duration,
}

impl Replay {
    pub(super) fn new(row: Value) -> Self {
        Self {
            row,
            check_at: Instant::now() + Duration::from_millis(250),
            delay: Duration::ZERO,
        }
    }

    pub(super) async fn poll(
        &mut self,
        state: &AppState,
        ws: &str,
        id: &str,
        op: &str,
        after: i32,
    ) -> Result<(Vec<Value>, Option<Value>)> {
        if !self.delay.is_zero() {
            tokio::time::sleep(self.delay).await;
        }
        if Instant::now() >= self.check_at && !operation::finished(&self.row) {
            self.row = state.store.trainer_op(ws, id, op).await?;
            self.check_at = Instant::now() + Duration::from_millis(250);
        }
        let entries = match state.store.trainer_chunks(ws, id, op, after).await {
            Ok(entries) => entries,
            // A cache outage can interrupt deltas, but the client must still
            // receive the complete sample stored by the worker.
            Err(StoreError::Valkey) => Vec::new(),
            Err(e) => return Err(e.into()),
        };
        if !entries.is_empty() {
            self.delay = Duration::ZERO;
            return Ok((entries, None));
        }
        let terminal = operation::finished(&self.row).then(|| self.row.take());
        self.delay = (self.delay * 2).clamp(Duration::from_millis(30), Duration::from_millis(150));
        Ok((entries, terminal))
    }
}

pub(super) async fn stream(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path((id, op)): Path<(String, String)>,
    headers: HeaderMap,
) -> Result<Response> {
    let ws = user.require("runs:read")?.to_owned();
    let row = state.store.trainer_op(&ws, &id, &op).await?;
    if row["type"] != "sample" {
        return Err(Problem::invalid(
            "Only sample operations support streaming.",
        ));
    }
    let mut index = headers
        .get("last-event-id")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.split('-').next()?.parse::<i32>().ok())
        .filter(|n| (0..=32768).contains(n))
        .unwrap_or(0);
    let events = async_stream::stream! {
        let mut replay = Replay::new(row);
        while let Ok((entries, terminal)) = replay.poll(&state, &ws, &id, &op, index).await {
            for entry in entries {
                index += 1;
                yield Ok::<_, Infallible>(Event::default().event("delta").id(format!("{index}-0")).data(entry.to_string()));
            }
            if let Some(mut row) = terminal {
                let frame = if row["status"] == "failed" {
                    Event::default().event("error").data(row["error"].to_string())
                } else {
                    if operation::resolve(&state, &mut row).await.is_err() { break }
                    Event::default().event("done").data(row.to_string())
                };
                yield Ok(frame);
                break;
            }
        }
    };
    Ok((
        [("x-accel-buffering", "no")],
        Sse::new(events).keep_alive(KeepAlive::default()),
    )
        .into_response())
}
