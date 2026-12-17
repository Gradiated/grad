//! Gemma 4 emits adjacent assistant calls and tool responses in one model turn.
use super::{array, invalid, reasoning, text, Renderer, Result, Tokens, Value};
use std::fmt::Write;

const QUOTE: &str = r#"<|"|>"#;

fn sorted(value: &Value) -> Vec<(&String, &Value)> {
    let mut fields: Vec<_> = value.as_object().into_iter().flatten().collect();
    fields.sort_by_cached_key(|(name, _)| name.to_lowercase());
    fields
}

fn quote(s: &str) -> String {
    format!("{QUOTE}{s}{QUOTE}")
}

fn argument(value: &Value, quote_keys: bool) -> String {
    match value {
        Value::String(s) => quote(s),
        Value::Array(values) => format!(
            "[{}]",
            values
                .iter()
                .map(|v| argument(v, quote_keys))
                .collect::<Vec<_>>()
                .join(",")
        ),
        Value::Object(_) => format!(
            "{{{}}}",
            sorted(value)
                .into_iter()
                .map(|(key, value)| {
                    let key = if quote_keys {
                        quote(key)
                    } else {
                        key.to_owned()
                    };
                    format!("{key}:{}", argument(value, quote_keys))
                })
                .collect::<Vec<_>>()
                .join(",")
        ),
        other => other.to_string(),
    }
}

fn properties(schema: &Value) -> String {
    sorted(schema)
        .into_iter()
        .map(|(name, field)| {
            let kind = field["type"].as_str().unwrap_or_default().to_uppercase();
            let mut attrs = vec![];
            if let Some(desc) = field["description"].as_str().filter(|s| !s.is_empty()) {
                attrs.push(format!("description:{}", quote(desc)));
            }
            if kind == "STRING" && !array(&field["enum"]).is_empty() {
                attrs.push(format!("enum:{}", argument(&field["enum"], true)));
            }
            if kind == "ARRAY" && field["items"].as_object().is_some_and(|o| !o.is_empty()) {
                let items = sorted(&field["items"])
                    .into_iter()
                    .filter(|(_, v)| !v.is_null())
                    .map(|(key, v)| {
                        let item = match key.as_str() {
                            "properties" => format!("{{{}}}", properties(v)),
                            "type" => argument(v, true).to_uppercase(),
                            _ => argument(v, true),
                        };
                        format!("{key}:{item}")
                    })
                    .collect::<Vec<_>>()
                    .join(",");
                attrs.push(format!("items:{{{items}}}"));
            }
            if field["nullable"] == true {
                attrs.push("nullable:true".into());
            }
            if kind == "OBJECT" {
                attrs.push(format!(
                    "properties:{{{}}}",
                    properties(&field["properties"])
                ));
                if !array(&field["required"]).is_empty() {
                    attrs.push(format!("required:{}", argument(&field["required"], true)));
                }
            }
            attrs.push(format!("type:{}", quote(&kind)));
            format!("{name}:{{{}}}", attrs.join(","))
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn tool(tool: &Value) -> String {
    let f = &tool["function"];
    let name = f["name"].as_str().unwrap_or_default();
    let description = quote(f["description"].as_str().unwrap_or_default());
    let mut out = format!("<|tool>declaration:{name}{{description:{description}");
    let params = &f["parameters"];
    if params.as_object().is_some_and(|o| !o.is_empty()) {
        out.push_str(",parameters:{");
        if params["properties"]
            .as_object()
            .is_some_and(|o| !o.is_empty())
        {
            write!(out, "properties:{{{}}},", properties(&params["properties"])).unwrap();
        }
        if !array(&params["required"]).is_empty() {
            write!(out, "required:{},", argument(&params["required"], true)).unwrap();
        }
        if let Some(kind) = params["type"].as_str() {
            write!(out, "type:{}}}", quote(&kind.to_uppercase())).unwrap();
        }
    }
    if let Some(response) = f.get("response") {
        out.push_str(",response:{");
        if let Some(desc) = response["description"].as_str() {
            write!(out, "description:{},", quote(desc)).unwrap();
        }
        if response["type"]
            .as_str()
            .is_some_and(|s| s.eq_ignore_ascii_case("object"))
        {
            write!(out, "type:{}}}", quote("OBJECT")).unwrap();
        }
    }
    out.push_str("}<tool|>");
    out
}

fn content(message: &Value, small: bool, media_only: bool) -> (String, Option<usize>) {
    if let Some(plain) = message["content"].as_str() {
        return (
            if media_only {
                String::new()
            } else {
                plain.trim().to_owned()
            },
            None,
        );
    }
    let mut body = String::new();
    let mut media_end = None;
    for part in array(&message["content"]) {
        match part["type"].as_str() {
            Some("text") if !media_only => {
                body.push_str(part["text"].as_str().unwrap_or_default().trim());
                continue;
            }
            Some("image_url") => body.push_str("<|image|>"),
            Some("input_audio") if small => body.push_str("<|audio|>"),
            _ => continue,
        }
        media_end = Some(body.len());
    }
    (body, media_end)
}

fn function(call: &Value) -> &Value {
    call.get("function").unwrap_or(call)
}

fn calls_text(calls: &[Value]) -> Result<String> {
    let mut out = String::new();
    for call in calls {
        if !call.is_object() {
            return Err(invalid("tool_calls entries must be objects"));
        }
        let f = function(call);
        let name = f["name"].as_str().unwrap_or_default();
        let parsed;
        let args = match &f["arguments"] {
            Value::String(s) if !s.trim().is_empty() => {
                parsed = serde_json::from_str(s)
                    .map_err(|_| invalid("Tool call arguments are not JSON"))?;
                &parsed
            }
            args => args,
        };
        let body = match args {
            Value::Null => "{}".to_owned(),
            Value::Object(_) => argument(args, false),
            _ => return Err(invalid("Tool call arguments must be a JSON object")),
        };
        write!(out, "<|tool_call>call:{name}{body}<tool_call|>").unwrap();
    }
    Ok(out)
}

impl Renderer<'_> {
    pub(super) fn gemma(
        &self,
        messages: &[Value],
        tools: &[Value],
        preview: bool,
        small: bool,
    ) -> Result<Tokens> {
        let mut tokens = self.tokens(preview);
        let mut multimodal = false;
        let mut emit = |s: &str, train: bool, mut end: Option<usize>| {
            multimodal |= end.is_some();
            // Once real media is present, the trainer also checks special token
            // IDs in the discarded tail, even when they came from literal text.
            if multimodal && tokens.train_limit.is_some() {
                let images = ["<|image>", "<|image|>", "<image|>"];
                let audio = ["<|audio>", "<|audio|>", "<audio|>"];
                for marker in images.iter().chain(audio.iter().filter(|_| small)) {
                    if let Some(start) = s.rfind(marker) {
                        end = end.max(Some(start + marker.len()));
                    }
                }
            }
            let before = tokens.trained;
            self.emit_piece(&mut tokens, s, train, end);
            tokens.trained > before
        };
        let thinking = self.recipe.thinking.as_deref().unwrap_or("auto");
        let preserve = self.recipe.preserve_thinking.unwrap_or(false);
        let all = self.recipe.train_on.as_deref() == Some("all_assistant")
            && !matches!(self.recipe.kind.as_str(), "grpo" | "router");
        let last = messages.iter().rposition(|m| m["role"] == "assistant");
        let trained = |i: usize| {
            messages[i]["role"] == "assistant"
                && messages[i]["train"]
                    .as_bool()
                    .unwrap_or(all || Some(i) == last)
        };
        let final_trained = (0..messages.len()).rfind(|&i| trained(i));
        let last_user = messages.iter().rposition(|m| m["role"] == "user");
        let first_system = messages.first().is_some_and(|m| m["role"] == "system");
        let mut reasoning_on = thinking == "on";
        let mut assistants = 0;
        let mut has_thought = false;
        let mut empty_answer = false;
        for (i, m) in messages.iter().enumerate() {
            if m["role"] != "assistant" {
                if m["train"] == true {
                    return Err(invalid("Only assistant turns can be trained"));
                }
                continue;
            }
            assistants += 1;
            let body = text(m);
            let reason = !reasoning(m, &body).0.trim().is_empty();
            has_thought |= reason;
            if trained(i) {
                if (thinking == "on" && !reason) || (thinking == "off" && reason) {
                    return Err(invalid(format!(
                        "Message {i} reasoning conflicts with thinking='{thinking}'"
                    )));
                }
                reasoning_on |= reason;
            }
        }
        emit("<bos>", false, None);
        if first_system || reasoning_on || !tools.is_empty() {
            let mut prefix = String::from("<|turn>system\n");
            if reasoning_on {
                prefix.push_str("<|think|>\n");
            }
            if first_system {
                prefix.push_str(text(&messages[0]).trim());
            }
            prefix.extend(tools.iter().map(tool));
            prefix.push_str("<turn|>\n");
            emit(&prefix, false, None);
        }
        let mut previous_model = false;
        let mut turn_has_content = false;
        for (i, m) in messages.iter().enumerate().skip(usize::from(first_system)) {
            let model = match m["role"].as_str() {
                Some("assistant") => true,
                Some("user") => false,
                Some("tool") => continue,
                Some("system") => return Err(invalid("A system message must come first")),
                _ => return Err(invalid("Unknown role")),
            };
            let train = trained(i);
            if !model {
                emit("<|turn>user\n", false, None);
            } else if !previous_model {
                turn_has_content = false;
                emit("<|turn>model\n", false, None);
            }
            let calls = if model { array(&m["tool_calls"]) } else { &[] };
            let (body, media_end) = if model {
                let source = text(m);
                let (thought, answer) = reasoning(m, &source);
                let thought = thought.trim();
                if !thought.is_empty() && (Some(i) > last_user || (preserve && !calls.is_empty())) {
                    turn_has_content = true;
                    emit(
                        &format!("<|channel>thought\n{thought}\n<channel|>"),
                        train,
                        None,
                    );
                } else if thought.is_empty()
                    && Some(i) == final_trained
                    && !small
                    && !previous_model
                {
                    emit("<|channel>thought\n<channel|>", false, None);
                }
                (
                    answer
                        .split("<channel|>")
                        .map(|s| s.split("<|channel>").next().unwrap())
                        .collect::<String>()
                        .trim()
                        .to_owned(),
                    None,
                )
            } else {
                content(m, small, false)
            };
            let mut following = messages[i + 1..].iter().peekable();
            let mut answered = false;
            if !calls.is_empty() {
                emit(&calls_text(calls)?, train, None);
            }
            while let Some(response) = following.next_if(|r| r["role"] == "tool") {
                if calls.is_empty() {
                    continue;
                }
                let name = calls
                    .iter()
                    .rev()
                    .find(|call| call["id"] == response["tool_call_id"])
                    .and_then(|call| function(call)["name"].as_str())
                    .or_else(|| response["name"].as_str())
                    .unwrap_or("unknown");
                emit("<|tool_response>", train, None);
                let value = quote(&text(response).replace(crate::media::IMAGE, ""));
                let (media, _) = content(response, small, true);
                let piece = format!("response:{name}{{value:{value}}}<tool_response|>{media}");
                emit(&piece, false, (!media.is_empty()).then_some(piece.len()));
                answered = true;
            }
            turn_has_content |= !body.is_empty() || !calls.is_empty();
            emit(&body, train, media_end);
            let next = following.next();
            if !calls.is_empty() && !answered {
                emit("<|tool_response>", train, None);
            } else if !(model && next.is_some_and(|m| m["role"] == "assistant")
                || answered && body.is_empty() && next.is_none())
            {
                // Adjacent assistant messages share a single end-of-turn token.
                let trained_stop = emit("<turn|>", train, None);
                empty_answer |= trained_stop && !turn_has_content;
                emit("\n", false, None);
            }
            previous_model = model;
        }
        tokens.assistants = assistants;
        tokens.reasoning = has_thought;
        tokens.empty_answer = empty_answer;
        Ok(tokens)
    }
}
