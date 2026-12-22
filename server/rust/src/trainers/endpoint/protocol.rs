mod answer;
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Protocol {
    Chat,
    Messages,
}

impl Protocol {
    pub fn error(self, error: Problem) -> Response {
        let status = if error.status == StatusCode::UNPROCESSABLE_ENTITY {
            StatusCode::BAD_REQUEST
        } else {
            error.status
        };
        let (kind, message) = match status {
            StatusCode::UNAUTHORIZED => ("authentication_error", "Invalid or expired API key."),
            StatusCode::FORBIDDEN => (
                "permission_error",
                "The credential does not permit this operation.",
            ),
            StatusCode::NOT_FOUND => ("not_found_error", "Trainer or snapshot unavailable."),
            StatusCode::TOO_MANY_REQUESTS => {
                ("rate_limit_error", "Too many active sampling requests.")
            }
            s if s.is_server_error() => {
                ("api_error", "The worker could not complete this request.")
            }
            _ => (
                "invalid_request_error",
                "Invalid or unsupported sampling request.",
            ),
        };
        let mut body = json!({"error":{"type":kind,"message":message}});
        if self == Self::Messages {
            body["type"] = "error".into();
        }
        (status, Json(body)).into_response()
    }

    pub fn stream_error(self) -> Event {
        Event::default().event("error").data(
            json!({"type":"error","error":{"type":"api_error","message":"Sampling failed."}})
                .to_string(),
        )
    }
}

pub(super) struct Turn {
    protocol: Protocol,
    pub name: String,
    pub messages: Vec<Value>,
    pub tools: Value,
    pub policy: Value,
    pub request: Value,
    pub thinking: String,
    pub reasoning_effort: Option<String>,
    pub preserve: bool,
    pub answers: Vec<Value>,
    model: Value,
    id: String,
    created: i64,
    emitted: Vec<String>,
    deferred: Vec<bool>,
    starts_in_think: bool,
    pub(super) inkling: bool,
}

// Normalize compatibility API spellings only. Grad-native requests stay strict.
fn endpoint_effort(protocol: Protocol, body: &Value) -> Result<Option<&str>> {
    let value = match protocol {
        Protocol::Messages if !body["output_config"]["effort"].is_null() => {
            &body["output_config"]["effort"]
        }
        _ => &body["reasoning_effort"],
    };
    match value.as_str() {
        Some("high" | "max") => Ok(Some("xhigh")),
        Some("none" | "minimal") => Ok(Some("low")),
        _ => super::super::parse_effort(value),
    }
}

// Clients may omit empty thinking blocks when replaying an answer.
// A bare closing tag is literal. Leave paired inline reasoning and explicit
// reasoning fields alone, including in caller-authored few-shot examples.
pub(super) fn normalize_inkling_literal(message: &mut Value) {
    if message["role"] == "assistant"
        && message["reasoning_content"].is_null()
        && message["reasoning"].is_null()
        && message["content"]
            .as_str()
            .and_then(|s| s.split_once("</think>"))
            .is_some_and(|(before, _)| !before.contains("<think>"))
    {
        message["reasoning_content"] = json!("");
    }
}

impl Turn {
    pub fn new(
        protocol: Protocol,
        trainer: &Value,
        grant: &Grant,
        body: &Value,
        name: &str,
        snapshot: Option<i32>,
    ) -> Result<Self> {
        let inkling = trainer["template_revision"] == "inkling2@1"
            || trainer["model"] == "thinkingmachines/inkling-2-mini";
        let mut messages = messages(protocol, body, inkling)?;
        let tools = tools(body)?;
        let model = body
            .get("model")
            .filter(|v| v.is_string())
            .unwrap_or(&trainer["model"])
            .clone();
        let thinking = match body["thinking"]
            .as_str()
            .or_else(|| body["thinking"]["type"].as_str())
            .unwrap_or(&grant.thinking)
        {
            "enabled" | "on" => "on",
            "disabled" | "off" => "off",
            "auto" | "adaptive" => "auto",
            _ => return Err(Problem::invalid("Invalid thinking setting.")),
        };
        let mut request = json!({"max_tokens":body.get("max_completion_tokens").or_else(||body.get("max_tokens")).cloned().unwrap_or(json!(1024)),
            "num_samples":body.get("n").cloned().unwrap_or(json!(1))});
        let n = number(
            &request,
            "num_samples",
            1,
            if protocol == Protocol::Chat { 64 } else { 1 },
            None,
        )? as usize;
        for key in [
            "temperature",
            "top_p",
            "top_k",
            "seed",
            "stream",
            "top_logprobs",
        ] {
            if let Some(value) = body.get(key).filter(|v| !v.is_null()) {
                request[key] = value.clone();
            }
        }
        if let Some(value) = body
            .get("stop")
            .or_else(|| body.get("stop_sequences"))
            .filter(|v| !v.is_null())
        {
            request["stop"] = if value.is_string() {
                json!([value])
            } else {
                value.clone()
            };
        }
        let label = if let Some(seq) = snapshot {
            format!("{}@{seq}", grant.trainer)
        } else {
            grant.trainer.clone()
        };
        let mut policy = json!({"label":label,"trainer_id":grant.trainer,"model":trainer["model"],"step":trainer["step"]});
        if let Some(seq) = snapshot {
            policy["snapshot_seq"] = seq.into();
        }
        let prefix = if protocol == Protocol::Chat {
            "chatcmpl-"
        } else {
            "msg_"
        };
        let starts_in_think = thinking != "off"
            && trainer["template_revision"].as_str().is_some_and(|rev| {
                ["qwen3.5@", "qwen3.6@", "qwen3.8@"]
                    .iter()
                    .any(|tag| rev.starts_with(tag))
            });
        // Inkling deltas have already lost their channel markers. Only the
        // final parsed message can separate reasoning from answer text.
        if inkling {
            for message in &mut messages {
                normalize_inkling_literal(message);
            }
        }
        let defer = inkling
            || starts_in_think
            || request["stop"]
                .as_array()
                .is_some_and(|stops| stops.iter().any(Value::is_string));
        Ok(Self {
            protocol,
            name: name.into(),
            messages,
            tools,
            policy,
            request,
            thinking: thinking.into(),
            reasoning_effort: endpoint_effort(protocol, body)?
                .or(grant.reasoning_effort.as_deref())
                .map(str::to_owned),
            preserve: body["preserve_thinking"]
                .as_bool()
                .unwrap_or(grant.preserve),
            answers: vec![],
            model,
            id: format!("{prefix}{}", Uuid::new_v4().simple()),
            created: OffsetDateTime::now_utc().unix_timestamp(),
            emitted: vec![String::new(); n],
            deferred: vec![defer; n],
            starts_in_think,
            inkling,
        })
    }

    pub fn streaming(&self) -> bool {
        self.request["stream"] == true
    }

    pub fn finish(&mut self, group: &Value) -> Result<Value> {
        let inputs = trajectory::count(&group["prompt_tokens"])?;
        let mut outputs = 0;
        let mut choices = Vec::new();
        for (i, sample) in group["samples"]
            .as_array()
            .ok_or_else(Problem::internal)?
            .iter()
            .enumerate()
        {
            outputs += trajectory::count(&sample["tokens"])?;
            // Marker-free fallback text can contain private reasoning. Preserve
            // the other choices and trajectory without echoing that raw text.
            let answer =
                if self.inkling && (sample["parsed"] == false || !sample["message"].is_object()) {
                    json!({"role":"assistant","content":""})
                } else {
                    answer::normalize(self, sample)
                };
            let reason = if answer["tool_calls"]
                .as_array()
                .is_some_and(|tools| !tools.is_empty())
            {
                "tool_calls"
            } else if sample["finish_reason"] == "stop" {
                "stop"
            } else {
                "length"
            };
            choices
                .push(json!({"index":i,"message":answer,"finish_reason":reason,"logprobs":null}));
            self.answers.push(answer);
        }
        if self.protocol == Protocol::Chat {
            return Ok(
                json!({"id":self.id,"object":"chat.completion","created":self.created,"model":self.model,
                "choices":choices,"usage":{"prompt_tokens":inputs,"completion_tokens":outputs,"total_tokens":inputs+outputs}}),
            );
        }
        let message = self.answers.first().ok_or_else(Problem::internal)?;
        let mut content = Vec::new();
        // The explicit empty block distinguishes literal Inkling tag pairs
        // from client-authored inline reasoning, even without session history.
        if let Some(reasoning) = message["reasoning_content"]
            .as_str()
            .filter(|s| self.inkling || !s.is_empty())
        {
            content.push(json!({"type":"thinking","thinking":reasoning,"signature":""}));
        }
        if let Some(text) = message["content"].as_str().filter(|s| !s.is_empty()) {
            content.push(json!({"type":"text","text":text}));
        }
        if let Some(calls) = message["tool_calls"].as_array() {
            for c in calls {
                let args = &c["function"]["arguments"];
                let input = if let Some(raw) = args.as_str() {
                    serde_json::from_str::<Value>(raw).unwrap_or_else(|_| json!({}))
                } else {
                    args.clone()
                };
                content.push(json!({"type":"tool_use","id":c["id"],"name":c["function"]["name"],"input":input}));
            }
        }
        let reason = match choices[0]["finish_reason"].as_str() {
            Some("tool_calls") => "tool_use",
            Some("length") => "max_tokens",
            _ => "end_turn",
        };
        Ok(
            json!({"id":self.id,"model":self.model,"role":"assistant","type":"message","content":content,"stop_reason":reason,
            "stop_sequence":null,"usage":{"input_tokens":inputs,"output_tokens":outputs}}),
        )
    }

    fn chunk(&self, index: usize, delta: Value, finish: Value) -> Event {
        Event::default().data(json!({"id":self.id,"object":"chat.completion.chunk","model":self.model,"created":self.created,
            "choices":[{"index":index,"delta":delta,"finish_reason":finish}]}).to_string())
    }

    pub fn start(&self) -> Vec<Event> {
        if self.protocol == Protocol::Chat {
            (0..self.emitted.len())
                .map(|i| self.chunk(i, json!({"role":"assistant","content":""}), Value::Null))
                .collect()
        } else {
            vec![named(
                json!({"type":"message_start","message":{"id":self.id,"model":self.model,"role":"assistant","type":"message","content":[],
                "stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":0,"output_tokens":0}}}),
            )]
        }
    }

    pub fn delta(&mut self, chunk: &Value) -> Vec<Event> {
        let Some(index) = chunk["index"]
            .as_u64()
            .map(|n| n as usize)
            .filter(|i| *i < self.emitted.len())
        else {
            return vec![];
        };
        let Some(text) = chunk["delta_text"].as_str().filter(|s| !s.is_empty()) else {
            return vec![];
        };
        // Replies containing model markup require the worker's parsed message.
        self.deferred[index] |=
            self.tools.is_array() || self.thinking == "on" || text.contains('<');
        if self.deferred[index] {
            return vec![];
        }
        let mut frames = Vec::new();
        if self.protocol == Protocol::Chat {
            frames.push(self.chunk(index, json!({"content":text}), Value::Null));
        } else {
            if self.emitted[index].is_empty() {
                frames.push(start_text(index));
            }
            frames.push(delta_text(index, text));
        }
        self.emitted[index].push_str(text);
        frames
    }

    pub fn end(&self, reply: &Value) -> Vec<Event> {
        let mut frames = Vec::new();
        if self.protocol == Protocol::Chat {
            for (index, choice) in reply["choices"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
            {
                let mut tail = choice["message"].clone();
                if let Some(fields) = tail.as_object_mut() {
                    fields.remove("role");
                }
                if let Some(content) = tail["content"].as_str() {
                    let prefix = self
                        .emitted
                        .get(index)
                        .map(String::as_str)
                        .unwrap_or_default();
                    tail["content"] = content.strip_prefix(prefix).unwrap_or("").into();
                }
                if let Some(calls) = tail["tool_calls"].as_array_mut() {
                    for (n, item) in calls.iter_mut().enumerate() {
                        if item.is_object() {
                            item["index"] = n.into();
                        }
                    }
                }
                frames.push(self.chunk(index, tail, choice["finish_reason"].clone()));
            }
            frames.push(Event::default().data("[DONE]"));
        } else {
            for (i, block) in reply["content"]
                .as_array()
                .into_iter()
                .flatten()
                .enumerate()
            {
                if block["type"] == "text" {
                    let prefix = if i == 0 { self.emitted[0].as_str() } else { "" };
                    if prefix.is_empty() {
                        frames.push(start_text(i));
                    }
                    let tail = block["text"]
                        .as_str()
                        .unwrap_or_default()
                        .strip_prefix(prefix)
                        .unwrap_or("");
                    if !tail.is_empty() {
                        frames.push(delta_text(i, tail));
                    }
                } else {
                    frames.push(named(
                        json!({"type":"content_block_start","index":i,"content_block":block}),
                    ));
                }
                frames.push(named(json!({"type":"content_block_stop","index":i})));
            }
            frames.push(named(json!({"type":"message_delta","delta":{"stop_reason":reply["stop_reason"],"stop_sequence":null},"usage":reply["usage"]})));
            frames.push(named(json!({"type":"message_stop"})));
        }
        frames
    }
}

fn named(value: Value) -> Event {
    Event::default()
        .event(value["type"].as_str().unwrap())
        .data(value.to_string())
}
fn start_text(index: usize) -> Event {
    named(
        json!({"type":"content_block_start","index":index,"content_block":{"type":"text","text":""}}),
    )
}
fn delta_text(index: usize, text: &str) -> Event {
    named(
        json!({"type":"content_block_delta","index":index,"delta":{"type":"text_delta","text":text}}),
    )
}

fn text_content(value: &Value) -> String {
    if let Some(text) = value.as_str() {
        return text.into();
    }
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|v| v["text"].as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

fn messages(protocol: Protocol, body: &Value, inkling: bool) -> Result<Vec<Value>> {
    let source = body["messages"]
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or_else(|| Problem::invalid("Missing messages."))?;
    let mut messages = Vec::new();
    if protocol == Protocol::Messages && body.get("system").is_some() {
        messages.push(json!({"role":"system","content":text_content(&body["system"])}));
    }
    for raw in source {
        let role = raw["role"]
            .as_str()
            .ok_or_else(|| Problem::invalid("Missing message role."))?;
        let mut row = raw.clone();
        if role == "developer" {
            row["role"] = "system".into();
        }
        if let Some(parts) = raw["content"].as_array() {
            if protocol == Protocol::Messages {
                let mut calls = Vec::new();
                for part in parts {
                    match part["type"].as_str(){
                        Some("tool_result")=>messages.push(json!({"role":"tool","tool_call_id":part["tool_use_id"],"content":text_content(&part["content"])})),
                        Some("tool_use")=>calls.push(json!({"type":"function","id":part["id"],"function":{"name":part["name"],"arguments":part["input"].to_string()}})),
                        Some("thinking")=>row["reasoning_content"]=part["thinking"].clone(),
                        Some("text")=>(),
                        _=>return Err(Problem::invalid("Unsupported message block.")),
                    }
                }
                if !calls.is_empty() {
                    row["tool_calls"] = Value::Array(calls);
                }
                if (!inkling || role != "assistant" || !parts.is_empty())
                    && parts.iter().all(|p| p["type"] == "tool_result")
                {
                    continue;
                }
                row["content"] = text_content(&raw["content"]).into();
            } else if parts.iter().all(|p| p["type"] == "text") {
                row["content"] = text_content(&raw["content"]).into();
            }
        }
        messages.push(row);
    }
    Ok(messages)
}

fn tools(body: &Value) -> Result<Value> {
    if body["tools"].is_null() {
        return Ok(Value::Null);
    }
    let mut tools = Vec::new();
    for tool in body["tools"]
        .as_array()
        .ok_or_else(|| Problem::invalid("Expected a list of tools."))?
    {
        if tool["type"] == "function" && tool["function"].is_object() {
            tools.push(tool.clone());
        } else if tool["name"].is_string() {
            tools.push(json!({"type":"function","function":{"name":tool["name"],"description":tool["description"],"parameters":tool["input_schema"]}}));
        } else {
            return Err(Problem::invalid("Invalid tool definition."));
        }
    }
    Ok(Value::Array(tools))
}

#[cfg(test)]
mod tests;
