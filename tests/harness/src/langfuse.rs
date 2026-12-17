//! Cursor-paginated source fixtures controlled by the live source-sync suites.
use crate::{listen, Result};
use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, Query, State},
    http::{HeaderMap, Method, StatusCode, Uri},
    response::{IntoResponse, Response},
    Json, Router,
};
use base64::{
    engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
    Engine,
};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};
use time::{format_description::well_known::Rfc3339, OffsetDateTime};

pub const SECRET: &str = "pk-lf-fake:sk-lf-fake-secret";
type Params = HashMap<String, String>;

struct Failure {
    path: String,
    status: StatusCode,
    count: u64,
}

#[derive(Default)]
struct Fixture {
    traces: HashMap<String, Value>,
    scores: HashMap<String, Value>,
    requests: Vec<Value>,
    failures: Vec<Failure>,
}

pub async fn start() -> Result<String> {
    listen(
        Router::new()
            .fallback(handle)
            .layer(DefaultBodyLimit::disable())
            .with_state(Arc::new(Mutex::new(Fixture::default()))),
    )
    .await
}

async fn handle(
    State(state): State<Arc<Mutex<Fixture>>>,
    uri: Uri,
    method: Method,
    headers: HeaderMap,
    Query(query): Query<Params>,
    bytes: Bytes,
) -> Response {
    let path = uri.path();
    let mut f = state.lock().unwrap();
    if path.starts_with("/_control/") {
        let body: Value = serde_json::from_slice(&bytes).unwrap_or_default();
        return match path {
            "/_control/requests" => Json(&f.requests).into_response(),
            "/_control/reset" => {
                *f = Fixture::default();
                Json(json!({"ok":true})).into_response()
            }
            "/_control/fail" => {
                f.failures.push(Failure {
                    path: body["path"].as_str().unwrap_or("/").into(),
                    status: body["status"]
                        .as_u64()
                        .and_then(|s| StatusCode::from_u16(s as u16).ok())
                        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
                    count: body["count"].as_u64().unwrap_or(1),
                });
                Json(json!({"ok":true})).into_response()
            }
            "/_control/traces" | "/_control/scores" => {
                let (name, store) = if path.ends_with("traces") {
                    ("traces", &mut f.traces)
                } else {
                    ("scores", &mut f.scores)
                };
                if let Value::Array(values) = body {
                    for item in values {
                        if let Some(id) = item["id"].as_str() {
                            store.insert(id.to_owned(), item);
                        }
                    }
                }
                Json(json!({name:store.len()})).into_response()
            }
            _ => StatusCode::NOT_FOUND.into_response(),
        };
    }
    let authorized = headers
        .get("authorization")
        .is_some_and(|v| v == &format!("Basic {}", STANDARD.encode(SECRET)));
    f.requests
        .push(json!({"path":path,"method":method.as_str(),"authorized":authorized,"query":query}));
    if !authorized {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({"message":"Invalid credentials"})),
        )
            .into_response();
    }
    if let Some(failure) = f
        .failures
        .iter_mut()
        .find(|f| f.count > 0 && path.starts_with(&f.path))
    {
        failure.count -= 1;
        return (failure.status, Json(json!({"message":"injected failure"}))).into_response();
    }
    if method != Method::GET {
        return StatusCode::METHOD_NOT_ALLOWED.into_response();
    }
    match path {
        "/api/public/projects" => {
            Json(json!({"data":[{"id":"fake-project","name":"fake"}]})).into_response()
        }
        "/api/public/v2/observations" => page(&f.traces, &query, true),
        "/api/public/v3/scores" => page(&f.scores, &query, false),
        _ => StatusCode::NOT_FOUND.into_response(),
    }
}

fn timestamp(s: &str) -> Option<OffsetDateTime> {
    OffsetDateTime::parse(s, &Rfc3339).ok()
}

fn page(source: &HashMap<String, Value>, query: &Params, observations: bool) -> Response {
    let max = if observations { 1000 } else { 100 };
    let limit = query
        .get("limit")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(50)
        .clamp(1, max);
    let offset = query
        .get("cursor")
        .and_then(|s| URL_SAFE_NO_PAD.decode(s).ok())
        .and_then(|v| String::from_utf8(v).ok())
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let field = if observations {
        "StartTime"
    } else {
        "Timestamp"
    };
    let start = query
        .get(&format!("from{field}"))
        .and_then(|s| timestamp(s));
    let end = query.get(&format!("to{field}")).and_then(|s| timestamp(s));
    let mut rows: Vec<_> = source
        .iter()
        .filter_map(|(id, item)| {
            let at = timestamp(item["timestamp"].as_str()?)?;
            if start.is_some_and(|v| at < v) || end.is_some_and(|v| at >= v) {
                return None;
            }
            if observations
                && query
                    .get("isRootObservation")
                    .is_some_and(|v| root(item) != (v == "true"))
            {
                return None;
            }
            Some((at, id, item))
        })
        .collect();
    rows.sort_unstable_by_key(|(at, id, _)| (*at, *id));
    if observations {
        rows.reverse()
    }
    let mut meta = json!({"limit":limit});
    if offset.saturating_add(limit) < rows.len() {
        meta["cursor"] = json!(URL_SAFE_NO_PAD.encode((offset + limit).to_string()));
    }
    let data: Vec<_> = rows
        .into_iter()
        .skip(offset)
        .take(limit)
        .map(|(_, _, item)| {
            if observations {
                observation(item)
            } else {
                score(item)
            }
        })
        .collect();
    Json(json!({"data":data,"meta":meta})).into_response()
}

fn root(t: &Value) -> bool {
    t["isRootObservation"]
        .as_bool()
        .unwrap_or(t["parentObservationId"].is_null())
}

fn observation(t: &Value) -> Value {
    let stringify = |v: &Value| (!v.is_null()).then(|| v.to_string());
    let mut result = json!({
        "id":t["observationId"].as_str().map(str::to_owned).unwrap_or_else(||format!("obs_{}",t["id"].as_str().unwrap_or_default())),
        "traceId":t["traceId"].as_str().or(t["id"].as_str()),"startTime":t["timestamp"],"endTime":t["timestamp"],"projectId":"proj_fake",
        "parentObservationId":t["parentObservationId"],"type":t["type"].as_str().unwrap_or("GENERATION"),"name":t["name"].as_str().unwrap_or("generation"),
        "level":"DEFAULT","version":t["version"],"environment":t["environment"].as_str().unwrap_or("default"),"userId":t["userId"],"sessionId":t["sessionId"],
        "isRootObservation":root(t),"input":stringify(&t["input"]),"output":stringify(&t["output"]),"metadata":t["metadata"],
        "model":t["model"].as_str().or(t["metadata"]["model"].as_str()),"createdAt":t.get("createdAt").unwrap_or(&t["timestamp"]),
        "updatedAt":t.get("updatedAt").unwrap_or(&t["timestamp"]),"tags":t.get("tags").cloned().unwrap_or(json!([])),
        "release":t["release"],"traceName":t["name"],
    });
    for key in ["inputUsage", "outputUsage", "totalCost"] {
        if let Some(value) = t.get(key) {
            result[key] = value.clone();
        }
    }
    result
}

fn score(s: &Value) -> Value {
    let subject = if let Some(id) = s["observationId"].as_str() {
        json!({"kind":"observation","id":id,"traceId":s["traceId"]})
    } else {
        json!({"kind":"trace","id":s["traceId"]})
    };
    json!({"id":s["id"],"projectId":"proj_fake","name":s["name"],"dataType":s["dataType"].as_str().unwrap_or("NUMERIC"),
        "value":s["value"],"source":s["source"].as_str().unwrap_or("API"),"comment":s["comment"],"metadata":s["metadata"],
        "configId":null,"environment":"default","timestamp":s["timestamp"],"createdAt":s.get("createdAt").unwrap_or(&s["timestamp"]),
        "updatedAt":s.get("updatedAt").unwrap_or(&s["timestamp"]),"subject":subject})
}
