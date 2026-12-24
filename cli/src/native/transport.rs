//! Workers expose one private chat interface to the manager. Neither engine
//! binds a TCP port or handles Cloud credentials.
use super::*;
use std::io;
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    net::UnixStream,
};

pub(super) enum Client {
    Llama(reqwest::Client),
    Mlx(PathBuf),
}

impl Client {
    pub fn new(execution: Execution, path: &Path) -> CliResult<Self> {
        match execution {
            Execution::Mlx => Ok(Self::Mlx(path.to_owned())),
            _ => Ok(Self::Llama(client_at(path)?)),
        }
    }

    pub async fn ready(&self) -> bool {
        match self {
            Self::Llama(http) => http
                .get("http://localhost/health")
                .timeout(Duration::from_secs(1))
                .send()
                .await
                .is_ok_and(|r| r.status().is_success()),
            Self::Mlx(path) => UnixStream::connect(path).await.is_ok(),
        }
    }

    pub async fn chat(&self, body: Value) -> Result<reqwest::Response, (u16, &'static str)> {
        let unavailable = (502, "Model worker unavailable");
        match self {
            Self::Llama(http) => http
                .post("http://localhost/v1/chat/completions")
                .json(&body)
                .send()
                .await
                .map_err(|_| unavailable),
            Self::Mlx(path) => {
                let mut body = body;
                prepare_mlx(&mut body).map_err(|msg| (400, msg))?;
                let mut socket = UnixStream::connect(path).await.map_err(|_| unavailable)?;
                socket
                    .write_all(body.to_string().as_bytes())
                    .await
                    .map_err(|_| unavailable)?;
                socket.shutdown().await.map_err(|_| unavailable)?;
                mlx_response(socket, body).await
            }
        }
    }
}

pub(super) fn prepare_mlx(body: &mut Value) -> Result<(), &'static str> {
    // Switchyard uses the newer token limit spelling for Responses and Messages.
    let fields = body.as_object_mut().ok_or("Expected a chat request")?;
    if let Some(limit) = fields.remove("max_completion_tokens") {
        if fields.contains_key("max_tokens") {
            return Err("Supply only one token limit");
        }
        fields.insert("max_tokens".into(), limit);
    }
    const TEXT: &str =
        "MLX supports plain text chat only. Use --engine llama-cpp for tools or advanced sampling.";
    if body.as_object().is_none_or(|o| {
        o.keys().any(|k| {
            !matches!(
                k.as_str(),
                "model"
                    | "messages"
                    | "stream"
                    | "stream_options"
                    | "max_tokens"
                    | "temperature"
                    | "top_p"
                    | "seed"
                    | "chat_template_kwargs"
            )
        })
    }) || body["chat_template_kwargs"] != json!({"enable_thinking":false})
        || body["messages"].as_array().is_none_or(|list| {
            list.is_empty()
                || list.iter().any(|m| {
                    !matches!(m["role"].as_str(), Some("user" | "system" | "assistant"))
                        || !m["content"].is_string()
                        || m.as_object().is_none_or(|o| o.len() != 2)
                })
        })
    {
        return Err(TEXT);
    }
    if body
        .get("max_tokens")
        .is_some_and(|v| !matches!(v.as_u64(), Some(1..=262144)))
        || body.get("seed").is_some_and(|v| !v.is_u64())
        || body
            .get("temperature")
            .is_some_and(|v| !v.as_f64().is_some_and(|t| (0.0..=2.0).contains(&t)))
        || body
            .get("top_p")
            .is_some_and(|v| !v.as_f64().is_some_and(|p| p > 0. && p <= 1.))
    {
        return Err("Invalid MLX sampling options");
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Event {
    Text {
        text: String,
    },
    Done {
        finish: String,
        prompt: u64,
        generated: u64,
        prompt_ms: f64,
        generation_ms: f64,
    },
    Rejected {
        error: String,
    },
}
type Lines = tokio::io::Lines<BufReader<UnixStream>>;
async fn event(lines: &mut Lines) -> io::Result<Event> {
    let line = lines
        .next_line()
        .await?
        .ok_or_else(|| io::Error::other("Incomplete MLX generation"))?;
    Ok(serde_json::from_str(&line)?)
}

async fn mlx_response(
    socket: UnixStream,
    body: Value,
) -> Result<reqwest::Response, (u16, &'static str)> {
    let stream = body["stream"] == true;
    let include_usage = body["stream_options"]["include_usage"] == true;
    let mut lines = BufReader::new(socket).lines();
    let first = event(&mut lines)
        .await
        .map_err(|_| (502, "MLX generation failed"))?;
    if let Event::Rejected { error } = first {
        return Err(if error.starts_with("Prompt exceeds") {
            (400, "Prompt exceeds the configured context")
        } else {
            (502, "Unsupported MLX model event")
        });
    }
    let now = std::time::UNIX_EPOCH.elapsed().unwrap_or_default();
    let id = format!("chatcmpl-{}", now.as_nanos());
    let model = body["model"].clone();
    let chunks = async_stream::try_stream! {
        let mut current=first;
        let mut text=String::new();
        let mut start=true;
        loop {
            let mut item=json!({"model":model,"id":id,"created":now.as_secs(),"object":if stream {"chat.completion.chunk"}else{"chat.completion"}});
            match current {
                Event::Text{text:chunk} if stream=>{
                    let mut delta=json!({"content":chunk});
                    if start {delta["role"]=json!("assistant");start=false;}
                    item["choices"]=json!([{"index":0,"delta":delta,"finish_reason":null}]);
                    yield format!("data: {item}\n\n");
                }
                Event::Text{text:chunk}=>text.push_str(&chunk),
                Event::Rejected{..}=>Err(io::Error::other("Rejected MLX event"))?,
                Event::Done{finish,prompt,generated,prompt_ms,generation_ms}=>{
                    let usage=json!({"prompt_tokens":prompt,"completion_tokens":generated,"total_tokens":prompt+generated});
                    item["timings"]=json!({"prompt_n":prompt,"prompt_ms":prompt_ms,"predicted_n":generated,"predicted_ms":generation_ms});
                    if stream {
                        item["choices"]=json!([{"index":0,"delta":{},"finish_reason":finish}]);
                        yield format!("data: {item}\n\n");
                        if include_usage {
                            item["choices"]=json!([]);
                            item["usage"]=usage;
                            yield format!("data: {item}\n\n");
                        }
                        yield "data: [DONE]\n\n".to_string();
                    } else {
                        item["choices"]=json!([{"index":0,"message":{"role":"assistant","content":text},"finish_reason":finish}]);
                        item["usage"]=usage;
                        yield item.to_string();
                    }
                    break;
                }
            }
            current=event(&mut lines).await?;
        }
    };
    fn wrap(
        s: impl futures_util::Stream<Item = io::Result<String>> + Send + 'static,
    ) -> reqwest::Body {
        reqwest::Body::wrap_stream(s)
    }
    Ok(axum::http::Response::new(wrap(chunks)).into())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn mlx_preserves_stream_and_complete_usage() {
        for stream in [true, false] {
            let (mut writer, reader) = UnixStream::pair().unwrap();
            writer
                .write_all(
                    br#"{"text":"hel"}
{"text":"lo"}
{"finish":"stop","prompt":12,"generated":2,"prompt_ms":2,"generation_ms":4}
"#,
                )
                .await
                .unwrap();
            writer.shutdown().await.unwrap();
            let reply = mlx_response(
                reader,
                json!({"model":"test","stream":stream,"stream_options":{"include_usage":true}}),
            )
            .await
            .unwrap();
            if stream {
                let s = reply.text().await.unwrap();
                assert!(
                    s.contains("assistant")
                        && s.contains("completion_tokens")
                        && s.ends_with("data: [DONE]\n\n")
                );
            } else {
                let v: Value = reply.json().await.unwrap();
                assert_eq!(v["choices"][0]["message"]["content"], "hello");
                assert_eq!(v["usage"]["total_tokens"], 14);
            }
        }
    }
    #[tokio::test]
    async fn mlx_never_completes_truncated_generations() {
        let (mut writer, reader) = UnixStream::pair().unwrap();
        writer.write_all(b"{\"text\":\"partial\"}\n").await.unwrap();
        drop(writer);
        let reply = mlx_response(reader, json!({"stream":true})).await.unwrap();
        assert!(reply.text().await.is_err());
    }
}
