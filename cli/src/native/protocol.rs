//! Only this module knows the external wire formats. Workers use Chat Completions.
#[cfg(unix)]
use super::manager::Handle;
use super::*;
use axum::{
    body::Body,
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use std::sync::{Arc, LazyLock};
use switchyard_translation::{
    StreamTranslationState, TranslationEngine, TranslationPolicy, WireFormat as Wire,
};
static ENGINE: LazyLock<TranslationEngine> = LazyLock::new(TranslationEngine::default);

pub fn error(path: &str, status: u16, message: &str) -> Response {
    let code = match status {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        400 => "invalid_request_error",
        _ => "api_error",
    };
    let mut body = json!({"error":{"type":code,"message":message}});
    if path == "/v1/messages" {
        body["type"] = json!("error")
    }
    (StatusCode::from_u16(status).unwrap(), Json(body)).into_response()
}
fn frame(wire: Wire, value: Value) -> String {
    let name = value["type"].as_str().unwrap_or("message");
    if wire == Wire::OpenAiChat {
        format!("data: {value}\n\n")
    } else {
        format!("event: {name}\ndata: {value}\n\n")
    }
}
fn request(wire: Wire, input: Value) -> Result<Value, &'static str> {
    if input
        .get("previous_response_id")
        .is_some_and(|v| !v.is_null())
        || input["store"] == true
        || input["background"] == true
    {
        return Err("Local serving is stateless. Send conversation history with each request.");
    }
    let mut body = if wire == Wire::OpenAiChat {
        input
    } else {
        ENGINE
            .translate_request(
                wire,
                Wire::OpenAiChat,
                &input,
                &TranslationPolicy::default(),
            )
            .map_err(|_| "Unsupported request fields")?
            .body
    };
    // Qwen's template accepts exactly one leading system message. Agent clients
    // can supply several developer instructions throughout the conversation.
    let messages = body["messages"]
        .as_array_mut()
        .ok_or("Expected chat messages")?;
    let mut system = Vec::new();
    for message in messages.iter_mut() {
        if let Some(parts) = message["content"].as_array() {
            let text = parts
                .iter()
                .map(|p| {
                    if p["type"] != "text" {
                        return Err("Only text and tool messages are supported");
                    }
                    p["text"].as_str().ok_or("Invalid text message")
                })
                .collect::<Result<Vec<_>, _>>()?
                .join("\n");
            message["content"] = Value::String(text);
        }
        if matches!(message["role"].as_str(), Some("developer" | "system")) {
            system.push(
                message["content"]
                    .as_str()
                    .ok_or("Invalid instruction")?
                    .to_owned(),
            );
        }
    }
    if !system.is_empty() {
        messages.retain(|m| !matches!(m["role"].as_str(), Some("developer" | "system")));
        messages.insert(0, json!({"role":"system","content":system.join("\n\n")}));
    }
    if wire != Wire::OpenAiChat && body["stream"] == true {
        body["stream_options"] = json!({"include_usage":true});
    }
    if body.get("chat_template_kwargs").is_none() {
        body["chat_template_kwargs"] = json!({"enable_thinking":false})
    }
    Ok(body)
}
#[cfg(unix)]
pub(super) async fn generate(
    handle: Arc<Handle>,
    path: &str,
    input: Value,
    key: String,
) -> Response {
    // Translate the alias at the Chat Completions boundary so all frontends
    // see the requested name and only the worker sees its immutable ID.
    let alias = input["model"]
        .as_str()
        .filter(|name| *name != key)
        .map(str::to_owned);
    let restore_alias = move |value: &mut Value| {
        if let (Some(name), Some(field)) = (&alias, value.get_mut("model")) {
            *field = json!(name);
        }
    };
    let wire = match path {
        "/v1/messages" => Wire::AnthropicMessages,
        "/v1/responses" => Wire::OpenAiResponses,
        _ => Wire::OpenAiChat,
    };
    let mut body = match request(wire, input) {
        Ok(v) => v,
        Err(e) => return error(path, 400, e),
    };
    body["model"] = Value::String(key);
    let stream = body["stream"] == true;
    let slot = handle.slot.clone().acquire_owned().await.unwrap();
    let mut res = match handle.client.chat(body).await {
        Ok(response) => response,
        Err((code, message)) => return error(path, code, message),
    };
    if !res.status().is_success() {
        return error(
            path,
            res.status().as_u16(),
            "Worker rejected generation. Check input, context and model capabilities.",
        );
    }
    if !stream {
        let Ok(mut value) = res.json::<Value>().await else {
            return error(path, 502, "Invalid worker output");
        };
        restore_alias(&mut value);
        if wire == Wire::OpenAiChat {
            return Json(value).into_response();
        }
        return match ENGINE.translate_response(
            Wire::OpenAiChat,
            wire,
            &value,
            &TranslationPolicy::default(),
        ) {
            Ok(output) => Json(output.body).into_response(),
            Err(_) => error(path, 502, "Unsupported model output"),
        };
    }
    let events = async_stream::try_stream! {
        let _keep=(slot,handle);
        let mut state=StreamTranslationState::new(Wire::OpenAiChat,wire);
        let mut buffer=Vec::new();
        let mut done=false;
        while let Some(bytes)=res.chunk().await.map_err(std::io::Error::other)?{
            buffer.extend_from_slice(&bytes);
            if buffer.len()>8*1024*1024{Err(std::io::Error::other("SSE frame too large"))?}
            while let Some(index)=buffer.iter().position(|b|*b==b'\n'){
                let line:Vec<u8>=buffer.drain(..=index).collect();
                let Some(data)=line.strip_prefix(b"data:") else{continue};
                if data.trim_ascii()==b"[DONE]" { done=true;break }
                let mut chunk:Value=serde_json::from_slice(data).map_err(std::io::Error::other)?;
                restore_alias(&mut chunk);
                if wire==Wire::OpenAiChat{yield frame(wire,chunk)}
                else{
                    let frames=ENGINE.translate_event(&mut state,Wire::OpenAiChat,wire,&chunk).map_err(std::io::Error::other)?;
                    for v in frames{yield frame(wire,v)}
                }
            }
            if done{break}
        }
        if !done{Err(std::io::Error::other("Truncated generation stream"))?}
        if wire==Wire::OpenAiChat{yield "data: [DONE]\n\n".to_string()}
        else{
            let frames=ENGINE.finish_stream(&mut state,wire).map_err(std::io::Error::other)?;
            for v in frames{yield frame(wire,v)}
        }
    };
    fn stream_body(
        s: impl futures_util::Stream<Item = std::io::Result<String>> + Send + 'static,
    ) -> Body {
        Body::from_stream(s)
    }
    Response::builder()
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .body(stream_body(events))
        .unwrap()
}

#[test]
fn template_combines_agent_instructions_and_preserves_tool_results() {
    let req = request(
        Wire::OpenAiChat,
        json!({"messages":[
            {"role":"system","content":"first"},
            {"role":"user","content":[{"type":"text","text":"question"}]},
            {"role":"developer","content":"second"},
            {"role":"tool","tool_call_id":"call_1","content":"result"}
        ]}),
    )
    .unwrap();
    assert_eq!(req["messages"][0]["content"], "first\n\nsecond");
    assert_eq!(req["messages"][1]["content"], "question");
    assert_eq!(req["messages"][2]["tool_call_id"], "call_1");
    assert!(request(Wire::OpenAiResponses, json!({"store":true})).is_err());
}

#[cfg(unix)]
#[test]
fn mlx_accepts_plain_text_from_all_frontends() {
    for (wire, input) in [
        (
            Wire::OpenAiChat,
            json!({"messages":[{"role":"user","content":"Hi"}]}),
        ),
        (
            Wire::AnthropicMessages,
            json!({"messages":[{"role":"user","content":"Hi"}],"max_tokens":24}),
        ),
        (
            Wire::OpenAiResponses,
            json!({"input":"Hi", "max_output_tokens":24}),
        ),
    ] {
        for stream in [true, false] {
            let mut input = input.clone();
            input["model"] = json!("test");
            input["stream"] = json!(stream);
            let mut normalized = request(wire, input).unwrap();
            assert!(
                transport::prepare_mlx(&mut normalized).is_ok(),
                "{normalized}"
            );
            if wire != Wire::OpenAiChat {
                assert_eq!(normalized["max_tokens"], 24);
            }
            normalized["tools"] = json!([{"type":"function"}]);
            assert!(transport::prepare_mlx(&mut normalized).is_err());
        }
    }
}
