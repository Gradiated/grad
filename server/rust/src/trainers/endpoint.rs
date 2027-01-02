//! Compatibility endpoints use the same operation queue as the native SDKs.
//! Endpoints may use a workspace key or a short-lived sampling-only grant.
mod protocol;
mod trajectory;
use super::*;
use axum::{
    extract::DefaultBodyLimit,
    http::header,
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
};
use grad_store::trainers::{Conversation, Grant};
use protocol::{Protocol, Turn};
use sha2::{Digest, Sha256};
use std::{convert::Infallible, sync::Arc, time::Duration};
use tokio::sync::Semaphore;
use trajectory::History;
use uuid::Uuid;

// Only concurrent request admission is local to this replica.
pub(super) struct Sessions {
    slots: Arc<Semaphore>,
}
impl Default for Sessions {
    fn default() -> Self {
        Self {
            slots: Arc::new(Semaphore::new(64)),
        }
    }
}

pub(super) fn management() -> Router<AppState> {
    Router::new()
        .route("/trainers/{id}/endpoint-tokens", post(mint))
        .route("/trainers/{id}/sessions", get(list).delete(clear))
        .route("/trainers/{id}/sessions/{session}/trajectories", get(list))
        .route("/trainers/{id}/sessions/{session}", delete(clear))
}

pub(super) fn routes() -> Router<AppState> {
    let mut api = Router::new();
    for prefix in ["/trainers/{id}", "/trainers/{id}/snapshots/{seq}"] {
        api = api
            .route(&format!("{prefix}/openai/v1/models"), get(models))
            .route(
                &format!("{prefix}/openai/v1/chat/completions"),
                post(chat).layer(Extension(Protocol::Chat)),
            )
            .route(
                &format!("{prefix}/anthropic/v1/messages"),
                post(chat).layer(Extension(Protocol::Messages)),
            );
    }
    api.layer(DefaultBodyLimit::max(32 * 1024 * 1024))
}

#[derive(Deserialize)]
struct Route {
    id: String,
    seq: Option<i32>,
    session: Option<String>,
}
#[derive(Deserialize)]
struct Filter {
    session: Option<String>,
}

async fn list(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(path): Path<Route>,
    Query(q): Query<Filter>,
) -> Result<crate::access_audit::Page> {
    let ws = user.require("runs:read")?;
    load(&state, ws, &path.id).await?;
    let data = state
        .store
        .trajectories(ws, &path.id, path.session.or(q.session).as_deref())
        .await?;
    Ok(crate::access_audit::page(
        Json(json!({"data":data})),
        "data",
    ))
}

async fn clear(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(path): Path<Route>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:write")?;
    load(&state, ws, &path.id).await?;
    let cleared = state
        .store
        .clear_trajectories(ws, &path.id, path.session.as_deref())
        .await?;
    Ok(Json(json!({"cleared":cleared})))
}

async fn active(state: &AppState, ws: &str, id: &str, seq: Option<i32>) -> Result<Value> {
    let trainer = load(state, ws, id).await?;
    if matches!(trainer["status"].as_str(), Some("closed" | "failed")) || trainer["closing"] == true
    {
        return Err(conflict("trainer_closed", "The trainer is closed."));
    }
    if let Some(seq) = seq {
        let snapshots = state.store.trainer_snapshots(ws, id, None).await?;
        if !snapshots["data"]
            .as_array()
            .is_some_and(|s| s.iter().any(|r| r["seq"] == seq))
        {
            return Err(Problem::missing(
                "snapshot",
                "snapshot_not_found",
                &seq.to_string(),
            ));
        }
    }
    Ok(trainer)
}

fn origin(configured: Option<&str>, headers: &HeaderMap) -> Result<String> {
    if let Some(base) = configured {
        return Ok(base.to_owned());
    }
    // Fall back to the request authority for a direct, wildcard-bound server.
    // Proxies terminating TLS should set GRAD_PUBLIC_URL explicitly.
    let authority = headers
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .and_then(|h| h.parse::<axum::http::uri::Authority>().ok())
        .filter(|a| !a.as_str().contains('@') && !a.host().is_empty())
        .ok_or_else(|| Problem::invalid("Set GRAD_PUBLIC_URL to mint endpoint URLs."))?;
    let base = reqwest::Url::parse(&format!("http://{authority}"))
        .map_err(|_| Problem::invalid("Invalid request authority."))?;
    Ok(base.origin().ascii_serialization())
}

async fn mint(
    State(state): State<AppState>,
    headers: HeaderMap,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    body: Option<Json<Value>>,
) -> Result<(StatusCode, Json<Value>)> {
    let ws = user.require("runs:write")?;
    let body = body.map(|v| v.0).unwrap_or_else(|| json!({}));
    fields(
        &body,
        &[
            "snapshot_seq",
            "ttl_s",
            "thinking",
            "preserve_thinking",
            "reasoning_effort",
        ],
    )?;
    let snapshot = body
        .get("snapshot_seq")
        .map(|_| number(&body, "snapshot_seq", 1, i32::MAX, None))
        .transpose()?;
    let ttl = number(&body, "ttl_s", 60, 86400, Some(3600))?;
    let effort = reasoning_effort(&body)?;
    let thinking = body["thinking"].as_str().unwrap_or("auto");
    if !matches!(thinking, "auto" | "on" | "off") {
        return Err(Problem::invalid("Invalid thinking setting."));
    }
    active(&state, ws, &id, snapshot).await?;
    let suffix = snapshot
        .map(|s| format!("/snapshots/{s}"))
        .unwrap_or_default();
    let base = origin(state.public_url.as_deref(), &headers)?;
    let prefix = format!("{base}/v1/trainers/{id}{suffix}");
    let token = format!(
        "grad_ep_{}{}",
        Uuid::new_v4().simple(),
        Uuid::new_v4().simple()
    );
    let age = Duration::from_secs(ttl as u64);
    let grant = Grant {
        ws: ws.into(),
        trainer: id.clone(),
        snapshot,
        thinking: thinking.into(),
        reasoning_effort: effort.map(str::to_owned),
        preserve: body["preserve_thinking"] == true,
    };
    state
        .store
        .issue_endpoint_grant(&Sha256::digest(&token), &grant, ttl)
        .await?;
    let expires = crate::tickets::timestamp(OffsetDateTime::now_utc() + age)?;
    Ok((
        StatusCode::CREATED,
        Json(
            json!({"token":token,"expires_at":expires,"trainer_id":id,"snapshot_seq":snapshot,
        "openai_base_url":format!("{prefix}/openai/v1"),"anthropic_base_url":format!("{prefix}/anthropic")}),
        ),
    ))
}

async fn authorize(
    state: &AppState,
    headers: &HeaderMap,
    path: &Route,
    scope: &'static str,
) -> Result<(Grant, Value)> {
    let denied = || {
        Problem::new(
            StatusCode::UNAUTHORIZED,
            "unauthorized",
            "Authentication required",
            "Use a valid API key or endpoint token.",
        )
    };
    let mut auth = headers.get_all(header::AUTHORIZATION).iter();
    let mut keys = headers.get_all("x-api-key").iter();
    let raw = match (auth.next(), keys.next()) {
        (Some(v), None) => v.to_str().ok().and_then(|s| s.strip_prefix("Bearer ")),
        (None, Some(v)) => v.to_str().ok(),
        (None, None) if state.local_unauthed => Some(""),
        _ => None,
    }
    .filter(|_| auth.next().is_none() && keys.next().is_none())
    .ok_or_else(denied)?;
    let grant = if raw.starts_with("grad_ep_") {
        let hash: [u8; 32] = Sha256::digest(raw).into();
        let grant = state
            .store
            .endpoint_grant(&hash)
            .await?
            .ok_or_else(denied)?;
        if grant.trainer != path.id || (grant.snapshot.is_some() && grant.snapshot != path.seq) {
            return Err(Problem::new(
                StatusCode::FORBIDDEN,
                "forbidden",
                "Invalid endpoint scope",
                "This token is bound to another trainer or snapshot.",
            ));
        }
        grant
    } else {
        let mut bearer = HeaderMap::new();
        if !raw.is_empty() {
            bearer.insert(
                header::AUTHORIZATION,
                format!("Bearer {raw}").parse().map_err(|_| denied())?,
            );
        }
        let user = crate::auth::principal(state, &bearer).await?;
        Grant {
            ws: user.require(scope)?.into(),
            trainer: path.id.clone(),
            snapshot: path.seq,
            thinking: "auto".into(),
            reasoning_effort: None,
            preserve: false,
        }
    };
    let trainer = active(state, &grant.ws, &path.id, path.seq)
        .await
        .map_err(|err| {
            if raw.starts_with("grad_ep_") {
                denied()
            } else {
                err
            }
        })?;
    Ok((grant, trainer))
}

async fn models(
    State(state): State<AppState>,
    Path(path): Path<Route>,
    headers: HeaderMap,
) -> Response {
    match authorize(&state, &headers, &path, "runs:read").await {
        Err(e) => Protocol::Chat.error(e),
        Ok((_, t)) => {
            let mut ids = vec![t["model"].clone()];
            if let Some(seq) = path.seq {
                ids.push(format!("snapshot:{seq}").into());
            }
            let created = OffsetDateTime::now_utc().unix_timestamp();
            let data: Vec<_> = ids
                .iter()
                .map(|id| json!({"id":id,"object":"model","owned_by":"grad","created":created}))
                .collect();
            Json(json!({"object":"list","data":data})).into_response()
        }
    }
}

async fn chat(
    State(state): State<AppState>,
    Extension(protocol): Extension<Protocol>,
    Path(path): Path<Route>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    match run(state, protocol, path, &headers, body).await {
        Ok(response) => response,
        Err(e) => protocol.error(e),
    }
}

async fn run(
    state: AppState,
    protocol: Protocol,
    path: Route,
    headers: &HeaderMap,
    body: Value,
) -> Result<Response> {
    let (grant, trainer) = authorize(&state, headers, &path, "runs:write").await?;
    let session = ["x-grad-session", "x-grad-session-id", "x-session-id"]
        .iter()
        .find_map(|k| headers.get(*k).and_then(|v| v.to_str().ok()))
        .map(str::trim)
        .filter(|s| !s.is_empty());
    // A caller opts into shared history with an explicit session header.
    // Headerless requests still emit retrievable, independent trajectories.
    let name = session
        .map(str::to_owned)
        .unwrap_or_else(|| format!("request_{}", Uuid::new_v4().simple()));
    if name.len() > 200 {
        return Err(Problem::invalid("Session name too long."));
    }
    let mut turn = Turn::new(protocol, &trainer, &grant, &body, &name, path.seq)?;
    let busy = || {
        Problem::new(
            StatusCode::TOO_MANY_REQUESTS,
            "busy",
            "Busy",
            "Sampling capacity reached or this session already has an active turn.",
        )
    };
    // Never queue behind a long-running generation, or consume a sampling
    // slot while another replica owns the same conversation.
    let (mut lease, rows) = tokio::time::timeout(
        Duration::from_secs(3),
        state.store.conversation(&grant.ws, &path.id, &name),
    )
    .await
    .map_err(|_| busy())??
    .ok_or_else(busy)?;
    let permit = state
        .trainer_cache
        .endpoint
        .slots
        .clone()
        .try_acquire_owned()
        .map_err(|_| busy())?;
    let mut history = History::from_rows(rows);
    let request = history.prepare(&mut turn, session.is_some());
    let (_, Json(op)) = operation::enqueue(
        &state,
        &grant.ws,
        &path.id,
        operation::Submission::Endpoint,
        path.seq,
        request,
    )
    .await?;
    let op_id = op["id"].as_str().ok_or_else(Problem::internal)?.to_owned();
    if !turn.streaming() {
        let _slot = permit;
        loop {
            lease.renew().await?;
            let op = state.store.trainer_op(&grant.ws, &path.id, &op_id).await?;
            if operation::finished(&op) {
                let answer = finish(&state, &op, &mut turn, &mut history, &mut lease).await?;
                return Ok(Json(answer).into_response());
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
    let stream = async_stream::stream! {
        let _slot = permit;
        let mut replay = worker::Replay::new(op);
        let mut offset = 0;
        for event in turn.start() { yield Ok::<_, Infallible>(event); }
        loop {
            if lease.renew().await.is_err() { yield Ok(protocol.stream_error()); break }
            let Ok((entries, terminal)) = replay.poll(&state, &grant.ws, &path.id, &op_id, offset).await else {
                yield Ok(protocol.stream_error());
                break;
            };
            for entry in entries {
                offset += 1;
                for event in turn.delta(&entry) { yield Ok(event); }
            }
            if let Some(op) = terminal {
                match finish(&state, &op, &mut turn, &mut history, &mut lease).await {
                    Ok(reply) => for event in turn.end(&reply) { yield Ok(event); },
                    Err(_) => yield Ok(protocol.stream_error()),
                }
                break;
            }
        }
    };
    Ok((
        [("x-accel-buffering", "no")],
        Sse::new(stream).keep_alive(KeepAlive::default()),
    )
        .into_response())
}

async fn finish(
    state: &AppState,
    op: &Value,
    turn: &mut Turn,
    history: &mut History,
    lease: &mut Conversation,
) -> Result<Value> {
    let group = group(state, op).await?;
    let reply = turn.finish(&group)?;
    history.record(turn, op, &group)?;
    lease.save(std::mem::take(&mut history.rows)).await?;
    Ok(reply)
}

async fn group(state: &AppState, op: &Value) -> Result<Value> {
    if op["status"] != "done" {
        return Err(Problem::new(
            StatusCode::BAD_GATEWAY,
            "op_failed",
            "Sampling failed",
            "The worker could not complete this sample.",
        ));
    }
    let result = if let Some(key) = op["result_key"].as_str() {
        let bytes = state.store.objects()?.get(key).await?;
        serde_json::from_slice::<Value>(&bytes).map_err(|_| Problem::internal())?
    } else {
        op["result"].clone()
    };
    result["results"]
        .get(0)
        .filter(|v| v["samples"].as_array().is_some_and(|a| !a.is_empty()))
        .cloned()
        .ok_or_else(Problem::internal)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn public_origin_keeps_proxy_configuration_authoritative() {
        let mut headers = HeaderMap::new();
        assert!(origin(None, &headers).is_err());
        headers.insert(header::HOST, "[::1]:8787".parse().unwrap());
        headers.insert("x-forwarded-host", "elsewhere.example".parse().unwrap());
        assert_eq!(origin(None, &headers).unwrap(), "http://[::1]:8787");
        headers.insert(header::HOST, "user@untrusted.example".parse().unwrap());
        assert!(origin(None, &headers).is_err());
        assert_eq!(
            origin(Some("https://trusted.example"), &headers).unwrap(),
            "https://trusted.example"
        );
    }
}
