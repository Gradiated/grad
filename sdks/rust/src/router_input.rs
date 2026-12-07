//! Adapt serde-compatible provider request types to router state.

use std::collections::BTreeMap;
use std::ops::Deref;

use serde::Serialize;
use serde_json::{json, Value};

use crate::{Error, Result};

/// The format of the conversation history passed to a router.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouterFormat {
    OpenAiChat,
    OpenAiResponses,
    Anthropic,
    Gemini,
}

/// Provider request history normalized for `Router::select`. The original typed request stays
/// available for generation. Provider crates only need to implement [`Serialize`].
#[derive(Debug, Clone, PartialEq)]
pub struct RouterInput(Vec<Value>);

impl RouterInput {
    /// Accepts a full provider request or just its message/input/contents field.
    pub fn new<T: Serialize + ?Sized>(request: &T, format: RouterFormat) -> Result<Self> {
        let value = serde_json::to_value(request)
            .map_err(|_| invalid("provider request must be JSON serializable"))?;
        let mut state = State::default();
        let value = state.request(&value, format)?;
        let start = state.messages.len();
        match format {
            RouterFormat::OpenAiResponses => state.responses(value)?,
            RouterFormat::Gemini => state.gemini(value)?,
            RouterFormat::OpenAiChat | RouterFormat::Anthropic => {
                for message in list(value, "messages")? {
                    if !message.is_object() {
                        return Err(invalid("message must be an object"));
                    }
                    if format == RouterFormat::OpenAiChat {
                        state.chat(message)?;
                        continue;
                    }
                    let role = text(&message["role"], "message role")?;
                    if !matches!(role, "assistant" | "user" | "system") {
                        return Err(invalid("unsupported Anthropic message role"));
                    }
                    match message["content"].as_str() {
                        Some(content) => state.text(role, vec![content]),
                        None => state.blocks(
                            role,
                            list(&message["content"], "Anthropic content")?,
                            format,
                        )?,
                    }
                }
            }
        }
        if state.messages.len() == start {
            return Err(invalid("conversation must not be empty"));
        }
        Ok(Self(state.messages))
    }

    /// Wraps typed Responses input and its optional separate instructions.
    pub fn responses<T: Serialize + ?Sized>(input: &T, instructions: Option<&str>) -> Result<Self> {
        #[derive(Serialize)]
        struct Request<'a, T: ?Sized> {
            input: &'a T,
            instructions: Option<&'a str>,
        }
        Self::new(
            &Request {
                input,
                instructions,
            },
            RouterFormat::OpenAiResponses,
        )
    }

    /// Wraps typed Anthropic messages and their separate system instruction.
    pub fn anthropic<T: Serialize + ?Sized, S: Serialize + ?Sized>(
        messages: &T,
        system: &S,
    ) -> Result<Self> {
        #[derive(Serialize)]
        struct Request<'a, T: ?Sized, S: ?Sized> {
            messages: &'a T,
            system: &'a S,
        }
        Self::new(&Request { messages, system }, RouterFormat::Anthropic)
    }

    /// Wraps typed Gemini contents and their GenerateContentConfig.
    pub fn gemini<T: Serialize + ?Sized, C: Serialize + ?Sized>(
        contents: &T,
        config: &C,
    ) -> Result<Self> {
        #[derive(Serialize)]
        struct Request<'a, T: ?Sized, C: ?Sized> {
            contents: &'a T,
            config: &'a C,
        }
        Self::new(&Request { contents, config }, RouterFormat::Gemini)
    }
}

impl Deref for RouterInput {
    type Target = [Value];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

fn invalid(detail: impl std::fmt::Display) -> Error {
    Error::InvalidInput(format!("invalid router input: {detail}"))
}

fn text<'a>(value: &'a Value, label: &str) -> Result<&'a str> {
    value
        .as_str()
        .ok_or_else(|| invalid(format!("{label} must be text")))
}

fn id<'a>(value: &'a Value, label: &str) -> Result<&'a str> {
    let value = text(value, label)?;
    if value.trim().is_empty() {
        return Err(invalid(format!("{label} must not be empty")));
    }
    Ok(value)
}

fn list<'a>(value: &'a Value, label: &str) -> Result<&'a [Value]> {
    value
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| invalid(format!("{label} must be a list")))
}

fn parts<'a>(value: &'a Value, label: &str) -> Result<Vec<&'a str>> {
    if let Some(value) = value.as_str() {
        return Ok(vec![value]);
    }
    list(value, label)?
        .iter()
        .map(|part| {
            if !matches!(
                part["type"].as_str(),
                Some("text" | "input_text" | "output_text")
            ) {
                return Err(invalid(format!(
                    "unsupported {label} block {}; only text can be routed",
                    part["type"]
                )));
            }
            text(&part["text"], label)
        })
        .collect()
}

fn json_object(value: &Value, label: &str) -> Result<String> {
    if !value.is_object() {
        return Err(invalid(format!("{label} must be a JSON object")));
    }
    let mut value = value.clone();
    value.sort_all_objects();
    serde_json::to_string(&value).map_err(|_| invalid(format!("{label} must be a JSON object")))
}

fn present<'a>(values: &[&'a Value]) -> &'a Value {
    values
        .iter()
        .copied()
        .find(|value| !value.is_null())
        .unwrap_or(&Value::Null)
}

fn gemini_text(part: &Value) -> bool {
    part["text"].is_string()
        && part["thought"] != true
        && part.as_object().is_some_and(|obj| {
            obj.keys().all(|key| {
                matches!(
                    key.as_str(),
                    "text" | "thought" | "thoughtSignature" | "thought_signature"
                )
            })
        })
}

#[derive(Default)]
struct State {
    messages: Vec<Value>,
    calls: BTreeMap<String, String>,
    pending: BTreeMap<String, String>,
}

impl State {
    fn text(&mut self, role: &str, parts: Vec<&str>) {
        let content = match parts.as_slice() {
            [] => json!(""),
            [text] => json!(text),
            _ => Value::Array(
                parts
                    .iter()
                    .map(|text| json!({"type":"text", "text":text}))
                    .collect(),
            ),
        };
        self.messages.push(json!({"role":role, "content":content}));
    }

    fn call(&mut self, call_id: &Value, name: &Value, arguments: String) -> Result<()> {
        let call_id = id(call_id, "tool call ID")?;
        let name = id(name, "tool name")?;
        if self.calls.contains_key(call_id) {
            return Err(invalid("duplicate tool call ID"));
        }
        self.calls.insert(call_id.into(), name.into());
        self.pending.insert(call_id.into(), name.into());
        if !self
            .messages
            .last()
            .is_some_and(|message| message["role"] == "assistant")
        {
            self.messages
                .push(json!({"role":"assistant", "content":null}));
        }
        let assistant = self
            .messages
            .last_mut()
            .expect("there is an assistant message");
        let calls = assistant
            .as_object_mut()
            .expect("message is an object")
            .entry("tool_calls")
            .or_insert_with(|| json!([]));
        calls
            .as_array_mut()
            .expect("tool calls are a list")
            .push(json!({
                "id":call_id, "type":"function", "function":{"name":name, "arguments":arguments}
            }));
        Ok(())
    }

    fn result(&mut self, call_id: &Value, parts: Vec<&str>, name: Option<&str>) -> Result<()> {
        let call_id = id(call_id, "tool result call ID")?;
        let pending = self
            .pending
            .get(call_id)
            .ok_or_else(|| invalid("tool result does not match an earlier unresolved tool call"))?;
        if name.is_some_and(|name| pending != name) {
            return Err(invalid(
                "tool result does not match an earlier unresolved tool call",
            ));
        }
        self.pending.remove(call_id);
        self.text("tool", parts);
        self.messages.last_mut().expect("tool result was added")["tool_call_id"] = json!(call_id);
        Ok(())
    }

    fn chat(&mut self, message: &Value) -> Result<()> {
        let role = text(&message["role"], "Chat Completions message role")?;
        if !matches!(
            role,
            "system" | "developer" | "user" | "assistant" | "tool" | "function"
        ) {
            return Err(invalid("unsupported Chat Completions message role"));
        }
        if !message["audio"].is_null()
            || !message["function_call"].is_null()
            || message["refusal"]
                .as_str()
                .is_some_and(|value| !value.is_empty())
        {
            return Err(invalid("unsupported Chat Completions message content"));
        }
        if role == "tool" {
            return self.result(
                &message["tool_call_id"],
                parts(&message["content"], "tool result")?,
                None,
            );
        }
        let calls = if message["tool_calls"].is_null() {
            &[]
        } else {
            list(&message["tool_calls"], "tool calls")?
        };
        if message["content"].is_null() && !calls.is_empty() {
            self.messages.push(json!({"role":role,"content":null}));
        } else {
            self.text(role, parts(&message["content"], "message content")?);
        }
        if let Some(name) = message["name"].as_str() {
            self.messages.last_mut().expect("message was added")["name"] = json!(name);
        }
        for call in calls {
            if role != "assistant" || call["type"] != "function" {
                return Err(invalid("unsupported Chat Completions tool call"));
            }
            let function = &call["function"];
            self.call(
                &call["id"],
                &function["name"],
                text(&function["arguments"], "tool arguments")?.into(),
            )?;
        }
        Ok(())
    }

    fn responses(&mut self, value: &Value) -> Result<()> {
        if let Some(value) = value.as_str() {
            self.text("user", vec![value]);
            return Ok(());
        }
        for item in list(value, "Responses input")? {
            match item["type"].as_str().unwrap_or("message") {
                "message" => {
                    let role = text(&item["role"], "Responses message role")?;
                    if !matches!(role, "user" | "assistant" | "system" | "developer") {
                        return Err(invalid("unsupported Responses message role"));
                    }
                    self.text(role, parts(&item["content"], "Responses message content")?);
                }
                "input_text" => self.text("user", vec![text(&item["text"], "input text")?]),
                "function_call" => self.call(
                    &item["call_id"],
                    &item["name"],
                    text(&item["arguments"], "tool arguments")?.into(),
                )?,
                "function_call_output" => self.result(
                    &item["call_id"],
                    parts(&item["output"], "function call output")?,
                    None,
                )?,
                kind => {
                    return Err(invalid(format!(
                        "unsupported Responses input item {kind:?}"
                    )))
                }
            }
        }
        Ok(())
    }

    fn blocks(&mut self, role: &str, values: &[Value], format: RouterFormat) -> Result<()> {
        let mut pending = Vec::new();
        for part in values {
            if format == RouterFormat::Gemini && part.is_string() {
                pending.push(text(part, "text block")?);
                continue;
            }
            let kind = part["type"].as_str();
            let call = present(&[&part["functionCall"], &part["function_call"]]);
            let result = present(&[&part["functionResponse"], &part["function_response"]]);
            if format == RouterFormat::Gemini {
                let payloads = [&part["text"], call, result]
                    .iter()
                    .filter(|value| !value.is_null())
                    .count();
                let opaque = [
                    "inlineData",
                    "fileData",
                    "executableCode",
                    "codeExecutionResult",
                    "toolCall",
                    "toolResponse",
                    "inline_data",
                    "file_data",
                    "executable_code",
                    "code_execution_result",
                    "tool_call",
                    "tool_response",
                ];
                if payloads != 1 || opaque.iter().any(|key| !part[key].is_null()) {
                    return Err(invalid("unsupported Gemini block; expected exactly one text, function call, or function response"));
                }
                if role == "tool" && result.is_null() {
                    return Err(invalid("Gemini tool role requires a function response"));
                }
            }
            if (format == RouterFormat::Anthropic && kind == Some("text"))
                || (format == RouterFormat::Gemini && gemini_text(part))
            {
                pending.push(text(&part["text"], "text block")?);
                continue;
            }
            if !pending.is_empty() {
                self.text(role, std::mem::take(&mut pending));
            }
            match (format, role, kind) {
                (RouterFormat::Anthropic, "assistant", Some("tool_use")) => self.call(
                    &part["id"],
                    &part["name"],
                    json_object(&part["input"], "tool input")?,
                )?,
                (RouterFormat::Anthropic, "user", Some("tool_result")) => {
                    let mut body = if part["content"].is_null() {
                        vec![""]
                    } else {
                        parts(&part["content"], "tool result")?
                    };
                    let error;
                    if part["is_error"] == true {
                        error = format!("Tool error: {}", body.first().copied().unwrap_or(""));
                        if body.is_empty() {
                            body.push(&error);
                        } else {
                            body[0] = &error;
                        }
                    }
                    self.result(&part["tool_use_id"], body, None)?;
                }
                (RouterFormat::Gemini, "assistant", _)
                    if !call.is_null() && part["thought"] != true =>
                {
                    if !present(&[&call["partialArgs"], &call["partial_args"]]).is_null()
                        || present(&[&call["willContinue"], &call["will_continue"]]) == true
                    {
                        return Err(invalid("Gemini streaming function calls are not supported"));
                    }
                    let generated = json!(format!("gemini_call_{}", self.calls.len() + 1));
                    let call_id = if call["id"].as_str().is_none_or(str::is_empty) {
                        &generated
                    } else {
                        &call["id"]
                    };
                    let empty = json!({});
                    self.call(
                        call_id,
                        &call["name"],
                        json_object(present(&[&call["args"], &empty]), "function arguments")?,
                    )?;
                }
                (RouterFormat::Gemini, "user" | "tool", _)
                    if !result.is_null() && part["thought"] != true =>
                {
                    self.gemini_result(result)?
                }
                _ => return Err(invalid(format!("unsupported {format:?} message block"))),
            }
        }
        if !pending.is_empty() {
            self.text(role, pending);
        }
        Ok(())
    }

    fn gemini_result(&mut self, value: &Value) -> Result<()> {
        if value["parts"]
            .as_array()
            .is_some_and(|parts| !parts.is_empty())
            || present(&[&value["willContinue"], &value["will_continue"]]) == true
        {
            return Err(invalid(
                "Gemini multipart or streaming function responses are not supported",
            ));
        }
        let name = id(&value["name"], "tool name")?;
        let inferred;
        let call_id = if value["id"].as_str().is_none_or(str::is_empty) {
            let mut candidates = self
                .pending
                .iter()
                .filter(|(_, pending)| pending.as_str() == name);
            let (call_id, _) = candidates.next().ok_or_else(|| invalid("Gemini function response needs an ID or a unique pending call with the same name"))?;
            if candidates.next().is_some() {
                return Err(invalid("Gemini function response needs an ID or a unique pending call with the same name"));
            }
            inferred = json!(call_id);
            &inferred
        } else {
            &value["id"]
        };
        let response = json_object(&value["response"], "function response")?;
        self.result(call_id, vec![&response], Some(name))
    }

    fn gemini(&mut self, value: &Value) -> Result<()> {
        let values = value
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_else(|| std::slice::from_ref(value));
        let mut group = 0;
        let mut role = "user";
        for (index, content) in values.iter().enumerate() {
            if !content["parts"].is_null() {
                self.blocks(role, &values[group..index], RouterFormat::Gemini)?;
                let content_role = match content["role"].as_str().unwrap_or("user") {
                    "" | "user" => "user",
                    "model" => "assistant",
                    "tool" => "tool",
                    _ => return Err(invalid("unsupported Gemini content role")),
                };
                self.blocks(
                    content_role,
                    list(&content["parts"], "Gemini content parts")?,
                    RouterFormat::Gemini,
                )?;
                group = index + 1;
                continue;
            }
            let part_role =
                if present(&[&content["functionCall"], &content["function_call"]]).is_null() {
                    "user"
                } else {
                    "assistant"
                };
            if part_role != role {
                self.blocks(role, &values[group..index], RouterFormat::Gemini)?;
                group = index;
                role = part_role;
            }
        }
        self.blocks(role, &values[group..], RouterFormat::Gemini)
    }

    fn request<'a>(&mut self, value: &'a Value, format: RouterFormat) -> Result<&'a Value> {
        let Some(object) = value.as_object() else {
            return Ok(value);
        };
        // A single Gemini Content or Part is also a valid contents value.
        if format == RouterFormat::Gemini
            && !object.contains_key("contents")
            && (object.contains_key("parts") || gemini_text(value))
        {
            return Ok(value);
        }
        let field = match format {
            RouterFormat::OpenAiChat | RouterFormat::Anthropic => "messages",
            RouterFormat::OpenAiResponses => "input",
            RouterFormat::Gemini => "contents",
        };
        let data = object
            .get(field)
            .ok_or_else(|| invalid("request field does not match format"))?;
        if ["messages", "input", "contents"]
            .iter()
            .filter(|key| object.contains_key(**key))
            .count()
            != 1
        {
            return Err(invalid("pass exactly one of messages, input, or contents"));
        }
        match format {
            RouterFormat::OpenAiResponses => {
                if ["previous_response_id", "conversation", "prompt"]
                    .iter()
                    .any(|key| !value[key].is_null())
                {
                    return Err(invalid(
                        "stateful Responses references need the full input history",
                    ));
                }
                if !value["instructions"].is_null() {
                    self.text(
                        "system",
                        parts(&value["instructions"], "system instruction")?,
                    );
                }
            }
            RouterFormat::Anthropic if !value["system"].is_null() => {
                self.text("system", parts(&value["system"], "system instruction")?)
            }
            RouterFormat::Gemini => {
                let config = &value["config"];
                if !present(&[
                    &config["cachedContent"],
                    &config["cached_content"],
                    &value["cachedContent"],
                    &value["cached_content"],
                ])
                .is_null()
                {
                    return Err(invalid(
                        "Gemini cached content needs the full input history",
                    ));
                }
                let instruction = present(&[
                    &config["systemInstruction"],
                    &config["system_instruction"],
                    &value["systemInstruction"],
                    &value["system_instruction"],
                ]);
                if !instruction.is_null() {
                    let instruction = present(&[&instruction["parts"], instruction]);
                    let items = instruction
                        .as_array()
                        .map(Vec::as_slice)
                        .unwrap_or_else(|| std::slice::from_ref(instruction));
                    let text = items
                        .iter()
                        .map(|part| {
                            if let Some(str) = part.as_str() {
                                return Ok(str);
                            }
                            if gemini_text(part) {
                                return text(&part["text"], "system instruction");
                            }
                            Err(invalid("Gemini system instruction must contain only text"))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    self.text("system", text);
                }
            }
            _ => {}
        }
        Ok(data)
    }
}
