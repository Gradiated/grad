//! Loopback-only test proxies. Force SDK retries after upstream commit and
//! distribute worker requests across replicas, including a killed replica.
use crate::{listen, Result};
use axum::{
    body::{to_bytes, Body, Bytes},
    extract::{Request, State},
    http::{HeaderMap, Method, StatusCode},
    response::{IntoResponse, Response},
    Json, Router,
};
use serde::Serialize;
use serde_json::json;
use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
};

#[derive(Default, Serialize)]
#[serde(rename_all = "camelCase")]
struct Stats {
    dropped: usize,
    replayed: usize,
    dropped_worker_acks: usize,
    failovers: usize,
    #[serde(skip)]
    worker_posts: usize,
    #[serde(skip)]
    next: usize,
    #[serde(skip)]
    seen: HashSet<String>,
}

struct Proxy {
    client: reqwest::Client,
    replicas: Vec<String>,
    drop_every: usize,
    stats: Mutex<Stats>,
}

pub async fn start(replicas: Vec<String>, drop_every: usize) -> Result<String> {
    let proxy = Proxy {
        client: reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()?,
        replicas,
        drop_every,
        stats: Mutex::default(),
    };
    listen(Router::new().fallback(forward).with_state(Arc::new(proxy))).await
}

fn filtered(mut headers: HeaderMap) -> HeaderMap {
    for name in [
        "host",
        "connection",
        "keep-alive",
        "content-length",
        "transfer-encoding",
    ] {
        headers.remove(name);
    }
    headers
}

async fn forward(State(proxy): State<Arc<Proxy>>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let path = parts.uri.path_and_query().map_or("/", |v| v.as_str());
    if path == "/__fault/stats" {
        return Json(&*proxy.stats.lock().unwrap()).into_response();
    }
    let Ok(data) = to_bytes(body, usize::MAX).await else {
        return StatusCode::BAD_REQUEST.into_response();
    };
    let first = {
        let mut stats = proxy.stats.lock().unwrap();
        let first = stats.next;
        stats.next = (first + 1) % proxy.replicas.len();
        first
    };
    let headers = filtered(parts.headers);
    for i in 0..proxy.replicas.len() {
        let target = &proxy.replicas[(first + i) % proxy.replicas.len()];
        let response = proxy
            .client
            .request(parts.method.clone(), format!("{target}{path}"))
            .headers(headers.clone())
            .body(data.clone())
            .send()
            .await;
        let Ok(response) = response else {
            proxy.stats.lock().unwrap().failovers += 1;
            continue;
        };
        if parts.method == Method::POST {
            let drop_ack = if proxy.drop_every != 0 && path.starts_with("/v1/trainer-jobs/") {
                let mut stats = proxy.stats.lock().unwrap();
                stats.worker_posts += 1;
                stats.worker_posts.is_multiple_of(proxy.drop_every)
            } else {
                false
            };
            if drop_ack {
                let _ = response.bytes().await;
                proxy.stats.lock().unwrap().dropped_worker_acks += 1;
                // Abort the HTTP message instead of returning a retryable status.
                return Body::from_stream(futures_util::stream::once(async {
                    Err::<Bytes, _>(std::io::Error::other("dropped worker acknowledgement"))
                }))
                .into_response();
            }
            let drop_key = headers
                .get("idempotency-key")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|key| proxy.stats.lock().unwrap().seen.insert(key.into()));
            if drop_key {
                let _ = response.bytes().await;
                proxy.stats.lock().unwrap().dropped += 1;
                let body = Json(json!({
                    "type": "https://gradiated.com/problems/injected_fault",
                    "title": "Injected fault",
                    "status": 503,
                    "code": "injected_fault",
                    "detail": "Response dropped after commit.",
                    "request_id": "req_fault_proxy",
                }));
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    [("content-type", "application/problem+json")],
                    body,
                )
                    .into_response();
            }
        }
        if response
            .headers()
            .get("idempotent-replayed")
            .is_some_and(|v| v == "true")
        {
            proxy.stats.lock().unwrap().replayed += 1;
        }
        return (
            response.status(),
            filtered(response.headers().clone()),
            Body::from_stream(response.bytes_stream()),
        )
            .into_response();
    }
    StatusCode::BAD_GATEWAY.into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::post;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn failures_happen_after_commit_and_once_per_key() {
        let commits = Arc::new(AtomicUsize::new(0));
        let counter = commits.clone();
        let server = listen(Router::new().route(
            "/post",
            post(move || async move {
                counter.fetch_add(1, Ordering::SeqCst);
                [("idempotent-replayed", "true")]
            }),
        ))
        .await
        .unwrap();
        let proxy = start(vec![server], 0).await.unwrap();
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        for (i, key) in ["a", "a", "b"].iter().enumerate() {
            let response = client
                .post(format!("{proxy}/post"))
                .header("idempotency-key", *key)
                .send()
                .await
                .unwrap();
            let expected = if i == 1 {
                StatusCode::OK
            } else {
                StatusCode::SERVICE_UNAVAILABLE
            };
            assert_eq!(response.status(), expected);
            assert_eq!(commits.load(Ordering::SeqCst), i + 1);
        }
        let stats = client
            .get(format!("{proxy}/__fault/stats"))
            .send()
            .await
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .unwrap();
        assert_eq!(stats["dropped"], 2);
        assert_eq!(stats["replayed"], 1);
    }
}
