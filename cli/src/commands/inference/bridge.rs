//! A temporary, single-model connection for one coding client.
use super::connection::Connection;
use crate::{
    native::{err, protocol_error},
    output::CliResult,
};
use axum::body::{Body, Bytes};
use serde_json::Value;
pub struct Bridge {
    pub url: String,
    pub key: String,
    task: tokio::task::JoinHandle<()>,
}
impl Drop for Bridge {
    fn drop(&mut self) {
        self.task.abort()
    }
}
pub(super) async fn bridge(connection: Connection, id: &str) -> CliResult<Bridge> {
    use axum::{
        http::{HeaderMap, Uri},
        response::Response,
        routing::post,
        Json, Router,
    };
    let mut random = [0u8; 32];
    getrandom::getrandom(&mut random).map_err(err)?;
    let key = hex::encode(random);
    let auth = format!("Bearer {key}");
    let secret = key.clone();
    let model = id.to_owned();
    let handler = move |uri: Uri, headers: HeaderMap, Json(mut body): Json<Value>| {
        let connection = connection.clone();
        let allowed = headers
            .get("authorization")
            .is_some_and(|v| v == auth.as_str())
            || headers
                .get("x-api-key")
                .is_some_and(|v| v == secret.as_str());
        let model = model.clone();
        let cloud = matches!(connection, Connection::Cloud(..));
        let matches = body["model"] == model
            || (cloud
                && body["model"]
                    .as_str()
                    .is_some_and(|id| id.eq_ignore_ascii_case(&model)));
        async move {
            let path = uri.path();
            if !allowed || !matches {
                return protocol_error(path, 403, "Invalid session or model");
            }
            if !cloud {
                body["model"] = connection.address(&model);
            }
            let mut req = connection
                .client()
                .post(format!("{}{path}", connection.base()))
                .json(&body);
            match connection.token().await {
                Ok(Some(key)) => req = req.bearer_auth(key),
                Ok(None) => (),
                Err(_) => return protocol_error(path, 401, "Login required"),
            }
            let Ok(res) = req.send().await else {
                return protocol_error(path, 502, "Inference endpoint unavailable");
            };
            let mut builder = Response::builder().status(res.status());
            if let Some(t) = res.headers().get("content-type") {
                builder = builder.header("content-type", t);
            }
            let body = if cloud && res.status().is_success() {
                cloud_body(res, model)
            } else {
                Body::from_stream(res.bytes_stream())
            };
            builder.body(body).unwrap()
        }
    };
    let app = Router::new()
        .route("/v1/responses", post(handler.clone()))
        .route("/v1/messages", post(handler.clone()))
        .route("/v1/chat/completions", post(handler))
        .layer(axum::extract::DefaultBodyLimit::max(8 * 1024 * 1024));
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await?;
    let url = format!("http://{}", listener.local_addr()?);
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Ok(Bridge { url, key, task })
}

// Only canonicalize protocol metadata. Tool arguments, message content and
// unrelated provider model IDs must remain untouched.
fn normalize(data: &[u8], model: &str) -> Option<Vec<u8>> {
    let mut value: Value = serde_json::from_slice(data).ok()?;
    for pointer in ["/model", "/message/model", "/response/model"] {
        if let Some(field) = value.pointer_mut(pointer) {
            if field
                .as_str()
                .is_some_and(|id| id != model && id.eq_ignore_ascii_case(model))
            {
                *field = Value::String(model.to_owned());
                return serde_json::to_vec(&value).ok();
            }
        }
    }
    None
}

fn cloud_body(mut response: reqwest::Response, model: String) -> Body {
    let kind = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    if kind.starts_with("application/json") {
        return Body::from_stream(futures_util::stream::once(async move {
            response
                .bytes()
                .await
                .map(|body| normalize(&body, &model).map(Bytes::from).unwrap_or(body))
        }));
    }
    if !kind.starts_with("text/event-stream") {
        return Body::from_stream(response.bytes_stream());
    }
    let events = async_stream::stream! {
        let mut line = Vec::new();
        loop {
            let chunk = match response.chunk().await {
                Ok(Some(chunk)) => chunk,
                Ok(None) => break,
                Err(error) => {
                    yield Err(std::io::Error::other(error));
                    return;
                }
            };
            for part in chunk.split_inclusive(|b| *b == b'\n') {
                // Use the same frame limit as the local protocol translator.
                if line.len() + part.len() > 8 * 1024 * 1024 {
                    yield Err(std::io::Error::other("SSE frame too large"));
                    return;
                }
                line.extend_from_slice(part);
                if line.ends_with(b"\n") {
                    yield Ok(normalize_line(std::mem::take(&mut line), &model));
                }
            }
        }
        if !line.is_empty() {
            yield Ok(normalize_line(line, &model));
        }
    };
    Body::from_stream(events)
}

fn normalize_line(line: Vec<u8>, model: &str) -> Bytes {
    let Some(data) = line
        .strip_prefix(b"data:")
        .and_then(|d| normalize(d, model))
    else {
        return line.into();
    };
    let ending = &line[line.trim_ascii_end().len()..];
    [b"data: ", data.as_slice(), ending].concat().into()
}

#[test]
fn cloud_model_normalization_preserves_user_payloads() {
    let raw = br#"{"response":{"model":"Qwen/Small","output":[{"model":"Qwen/Small"}]}}"#;
    let bytes = normalize(raw, "qwen/small").unwrap();
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["response"]["model"], "qwen/small");
    assert_eq!(v["response"]["output"][0]["model"], "Qwen/Small");
    assert!(normalize(raw, "other").is_none());
    let line = b"data: {\"message\":{\"model\":\"Qwen/Small\"}}\r\n";
    assert_eq!(
        normalize_line(line.to_vec(), "qwen/small"),
        "data: {\"message\":{\"model\":\"qwen/small\"}}\r\n"
    );
    assert_eq!(
        normalize_line(b"data: [DONE]\n".to_vec(), "m"),
        "data: [DONE]\n"
    );
}
