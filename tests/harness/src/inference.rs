//! Deterministic chat completions for the live eval worker.
use crate::{listen, Result};
use axum::{routing::post, Json, Router};
use serde_json::{json, Value};
use std::time::Duration;

pub async fn start() -> Result<String> {
    let url = listen(Router::new().route("/v1/chat/completions", post(completion))).await?;
    Ok(format!("{url}/v1"))
}

async fn completion(Json(body): Json<Value>) -> Json<Value> {
    let messages = body["messages"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let judge = messages.first().is_some_and(|m| {
        m["role"] == "system"
            && m["content"]
                .as_str()
                .is_some_and(|s| s.starts_with("You are an evaluation judge"))
    });
    let content = if judge {
        json!({"score":0.9}).to_string()
    } else {
        let text = messages
            .iter()
            .rev()
            .find(|m| m["role"] == "user")
            .and_then(|m| m["content"].as_str())
            .unwrap_or_default();
        if let Some(ms) = text
            .split_once("[delay ")
            .and_then(|(_, s)| s.split_once("ms]"))
            .and_then(|(ms, _)| ms.parse::<u64>().ok())
            .filter(|ms| *ms < 100000)
        {
            tokio::time::sleep(Duration::from_millis(ms)).await;
        }
        format!("answer: {text}")
    };
    let tokens = content.encode_utf16().count().div_ceil(4).max(1);
    Json(
        json!({"id":format!("chatcmpl-{}",uuid::Uuid::new_v4()), "object":"chat.completion","model":body["model"],
        "choices":[{"index":0,"message":{"role":"assistant","content":content},"finish_reason":"stop"}],
        "usage":{"prompt_tokens":10,"completion_tokens":tokens,"total_tokens":10+tokens}}),
    )
}
