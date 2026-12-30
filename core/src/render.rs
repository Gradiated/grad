//! Estimate tokens from emitted chat-template pieces. The trainer tokenizes
//! the original records at execution time.
mod gemma;

use crate::{invalid, request::Recipe, unsupported, Result};
use regex::Regex;
use serde_json::{json, Value};
use std::fmt::Write;
use std::sync::LazyLock;

const QWEN35_TOOLS: &str = concat!(
    "# Tools\n\nYou have access to the following functions:\n\n<tools>{tools}\n</tools>\n\nIf you choose to call a ",
    "function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n",
    "<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for ",
    "the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\n",
    "Reminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be ",
    "nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide ",
    "optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If ",
    "there is no function call available, answer the question like normal with your current knowledge and do not ",
    "tell the user about function calls\n</IMPORTANT>",
);
const QWEN38_REASONING: &str = concat!(
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider ",
    "plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.",
);

pub fn array(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or_default()
}

pub fn text_tokens(text: &str, cpt: f64) -> usize {
    // The existing planning contract counts UTF-16 code units.
    (text.trim().encode_utf16().count() as f64 / cpt).ceil() as usize
}

pub fn text(m: &Value) -> String {
    if let Some(plain) = m["content"].as_str() {
        return plain.to_owned();
    }
    let mut body = String::new();
    for part in array(&m["content"]) {
        if part["type"] == "image_url" {
            body.push_str(crate::media::IMAGE);
        } else if let Some(s) = part["text"].as_str() {
            body.push_str(s);
        }
    }
    body
}

fn reasoning<'a>(message: &'a Value, content: &'a str) -> (&'a str, &'a str) {
    if let Some(s) = message["reasoning_content"]
        .as_str()
        .or_else(|| message["reasoning"].as_str())
    {
        return (s, content);
    }
    let Some((before, _)) = content.split_once("</think>") else {
        return ("", content);
    };
    let thought = before
        .trim_end_matches('\n')
        .rsplit("<think>")
        .next()
        .unwrap();
    let answer = content.rsplit("</think>").next().unwrap();
    (
        thought.trim_start_matches('\n'),
        answer.trim_start_matches('\n'),
    )
}

pub(super) fn json_text(v: &Value) -> String {
    json_text_with(v, Value::to_string)
}

pub(super) fn json_text_with(v: &Value, scalar: fn(&Value) -> String) -> String {
    match v {
        Value::Array(values) => format!(
            "[{}]",
            values
                .iter()
                .map(|val| json_text_with(val, scalar))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Object(object) => format!(
            "{{{}}}",
            object
                .iter()
                .map(|(key, value)| format!(
                    "{}: {}",
                    Value::from(key.as_str()),
                    json_text_with(value, scalar)
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        _ => scalar(v),
    }
}

fn tools_intro(tools: &[Value], modern: bool) -> String {
    let listed = tools
        .iter()
        .map(|t| format!("\n{}", json_text(t)))
        .collect::<String>();
    if modern {
        QWEN35_TOOLS.replace("{tools}", &listed)
    } else {
        format!(concat!(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n",
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>{}\n</tools>\n\n",
            "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n",
            "<tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>"
        ),listed)
    }
}

fn emit_calls(body: &mut String, calls: &[Value], version: u8) -> Result<()> {
    for (i, call) in calls.iter().enumerate() {
        if !call.is_object() {
            return Err(invalid("tool_calls entries must be objects"));
        }
        let f = call.get("function").unwrap_or(call);
        let name = f["name"].as_str().unwrap_or_default();
        let args = &f["arguments"];
        if !body.is_empty() {
            body.push('\n');
            if version >= 35 && i == 0 {
                body.push('\n')
            }
        }
        if version < 35 {
            let args = match args {
                Value::String(s) => s.clone(),
                Value::Null => "{}".to_owned(),
                v => json_text(v),
            };
            write!(
                body,
                "<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {args}}}\n</tool_call>"
            )
            .unwrap();
        } else {
            let parsed;
            let args = match args.as_str() {
                Some(t) if !t.trim().is_empty() => {
                    parsed = serde_json::from_str::<Value>(t)
                        .map_err(|_| invalid("Tool call arguments are not JSON"))?;
                    &parsed
                }
                _ => args,
            };
            writeln!(body, "<tool_call>\n<function={name}>").unwrap();
            if let Some(object) = args.as_object() {
                for (key, value) in object {
                    let shown = match value {
                        Value::String(v) => v.to_owned(),
                        Value::Bool(v) if version == 35 => if *v { "True" } else { "False" }.into(),
                        Value::Null if version == 35 => "None".into(),
                        v => json_text(v),
                    };
                    writeln!(body, "<parameter={key}>\n{shown}\n</parameter>").unwrap();
                }
            }
            body.push_str("</function>\n</tool_call>");
        }
    }
    Ok(())
}

enum Template {
    Inkling,
    Qwen(u8),
    Gemma { small: bool },
    Encoder,
}

pub struct Renderer<'a> {
    template: Template,
    revision: &'a str,
    pub cpt: f64,
    recipe: &'a Recipe,
    pub train_limit: Option<usize>,
}

#[derive(Default)]
pub struct Tokens {
    pub total: usize,
    pub trained: usize,
    pub has_loss: bool,
    pub(super) has_media: bool,
    pub media_cut: bool,
    pub empty_answer: bool,
    pub(super) train_limit: Option<usize>,
    pub assistants: usize,
    pub reasoning: bool,
    pub segments: Option<Vec<Value>>,
}

impl Tokens {
    fn emit(&mut self, text: &str, n: usize, train: bool) {
        if let Some(segments) = &mut self.segments {
            segments.push(json!({"text":text,"estimated_tokens":n,"train":train}));
        }
        if train {
            self.has_loss |= n > 0;
            // Training right-truncates the sequence, including its loss mask.
            // Keep the full length for reporting and the surviving loss tokens for SFT.
            self.trained += self
                .train_limit
                .map_or(n, |limit| n.min(limit.saturating_sub(self.total)));
        }
        self.total += n;
    }
}

impl<'a> Renderer<'a> {
    pub fn new(recipe: &'a Recipe, model: &'a Value) -> Result<Self> {
        let template = match model["template_revision"].as_str() {
            Some("inkling2@1") => Template::Inkling,
            Some("qwen3@3") => Template::Qwen(3),
            Some("qwen3.5@1") => Template::Qwen(35),
            Some("qwen3.6@1") => Template::Qwen(36),
            Some("qwen3.8@1") => Template::Qwen(38),
            Some("gemma4@1") => Template::Gemma { small: false },
            Some("gemma4-e@1") => Template::Gemma { small: true },
            Some("bge@1") if recipe.kind == "embedding" => Template::Encoder,
            _ => {
                return Err(unsupported(format!(
                    "Unsupported template {}",
                    model["template_revision"]
                )))
            }
        };
        Ok(Self {
            template,
            revision: model["template_revision"].as_str().unwrap(),
            cpt: model["chars_per_token"].as_f64().unwrap(),
            recipe,
            train_limit: None,
        })
    }

    fn tokens(&self, preview: bool) -> Tokens {
        Tokens {
            segments: preview.then(Vec::new),
            train_limit: self.train_limit,
            ..Tokens::default()
        }
    }

    fn piece(&self, s: &str) -> usize {
        static SPECIAL: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(
                r#"<\|[a-z_"]*\|?>|<[a-z_]+\|>|<bos>|</?think>|</?tool_call>|</?tool_response>"#,
            )
            .unwrap()
        });
        SPECIAL.find_iter(s).count() + text_tokens(&SPECIAL.replace_all(s, ""), self.cpt)
    }

    // Qwen3 adds these as individual tokens. Count the intervening text
    // separately so tagged prompts do not use up the estimated context.
    fn qwen3_text(&self, text: &str) -> usize {
        if !self.recipe.sft_v3 || !text.contains('<') {
            return text_tokens(text, self.cpt);
        }
        static MARK: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"<\|(?:endoftext|im_start|im_end|vision_pad|fim_pad)\|>|</?(?:think|tool_call|tool_response)>").unwrap()
        });
        let mut start = 0;
        let mut n = 0;
        for marker in MARK.find_iter(text) {
            let between = &text[start..marker.start()];
            n += text_tokens(between, self.cpt).max(usize::from(!between.is_empty())) + 1;
            start = marker.end();
        }
        n + text_tokens(&text[start..], self.cpt)
    }

    fn emit_piece(&self, tokens: &mut Tokens, text: &str, train: bool, parts: &[Value]) {
        // piece() already counts one token per marker. Only structured
        // media expands, except when replaying the old text-based rule.
        let extra = if self.recipe.sft_v3 || self.recipe.image_grid {
            parts
                .iter()
                .map(|part| match part["type"].as_str() {
                    Some("image_url") if self.recipe.image_grid => {
                        // Gemma expands its single marker to BOI, patches and EOI.
                        let boundaries = if matches!(self.template, Template::Gemma { .. }) {
                            2
                        } else {
                            0
                        };
                        crate::ImageEstimate::from_part(part).tokens(self.revision) + boundaries - 1
                    }
                    Some("image_url") => 511,
                    Some("input_audio") => 255,
                    _ => 0,
                })
                .sum::<usize>()
        } else {
            511 * (text.matches("<|image_pad|>").count() + text.matches("<|image|>").count())
                + 255 * text.matches("<|audio|>").count()
        };
        let n = self.piece(text) + extra;
        tokens.has_media |= extra > 0;
        // tokenize_multimodal checks every media token ID in the discarded
        // tail, including literal markers after the last actual media part.
        if let Some(limit) = tokens
            .train_limit
            .filter(|&limit| tokens.has_media && tokens.total + n > limit)
        {
            let markers: &[&str] = match self.template {
                Template::Qwen(_) => &["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"],
                Template::Gemma { small: true } => &[
                    "<|image>",
                    "<|image|>",
                    "<image|>",
                    "<|audio>",
                    "<|audio|>",
                    "<audio|>",
                ],
                Template::Gemma { small: false } => &["<|image>", "<|image|>", "<image|>"],
                Template::Inkling | Template::Encoder => &[],
            };
            if let Some(end) = markers
                .iter()
                .filter_map(|m| text.rfind(m).map(|pos| pos + m.len()))
                .max()
            {
                tokens.media_cut |= tokens.total + self.piece(&text[..end]) + extra > limit;
            }
        }
        tokens.emit(text, n, train);
    }

    pub fn chat(&self, messages: &[Value], tools: &[Value]) -> Result<Tokens> {
        self.render(messages, tools, false)
    }

    fn inkling(&self, messages: &[Value], tools: &[Value], preview: bool) -> Result<Tokens> {
        let mut tokens = self.tokens(preview);
        let last = messages.iter().rposition(|m| m["role"] == "assistant");
        let all = self.recipe.train_on.as_deref() == Some("all_assistant")
            && !matches!(self.recipe.kind.as_str(), "grpo" | "router");
        let thinking = self.recipe.thinking.as_deref().unwrap_or("auto");
        let effort = match (thinking, self.recipe.reasoning_effort.as_deref()) {
            ("off", _) => "0",
            (_, Some("low")) => "0.2",
            (_, Some("medium")) => "0.7",
            (_, Some("xhigh")) => "0.99",
            _ => "0.9",
        };
        let prefix = format!(
            "<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
        );
        let mut emitted = false;
        for (i, m) in messages.iter().enumerate() {
            let role = m["role"].as_str().unwrap_or_default();
            if !tools.is_empty()
                || !array(&m["tool_calls"]).is_empty()
                || !matches!(role, "system" | "assistant" | "user")
                || !(m["content"].is_string()
                    || (role == "assistant"
                        && m["content"].is_null()
                        && !reasoning(m, "").0.trim().is_empty())
                    || m["content"].as_array().is_some_and(|parts| {
                        parts.iter().all(|part| {
                            matches!(part["type"].as_str(), Some("text" | "input_text"))
                                && part["text"].is_string()
                        })
                    }))
            {
                return Err(unsupported("Inkling supports plain text messages only"));
            }
            if !emitted && role != "system" {
                tokens.emit(&prefix, self.piece(&prefix), false);
                emitted = true;
            }
            let content = text(m);
            if role != "assistant" {
                if m["train"] == true {
                    return Err(invalid("Only assistant turns can be trained"));
                }
                let piece = format!("<|message_{role}|><|content_text|>{content}<|end_message|>");
                tokens.emit(&piece, self.piece(&piece), false);
                continue;
            }
            let train = m["train"].as_bool().unwrap_or(all || last == Some(i));
            let (reason, answer) = reasoning(m, &content);
            let has_reason = !reason.trim().is_empty();
            if train && ((thinking == "on" && !has_reason) || (thinking == "off" && has_reason)) {
                return Err(invalid("Inkling reasoning does not match thinking mode"));
            }
            tokens.assistants += 1;
            tokens.reasoning |= has_reason;
            tokens.empty_answer |= train && !has_reason && answer.trim().is_empty();
            let name = m["name"].as_str().unwrap_or_default();
            // Match _valid_inkling_name without relying on Unicode table versions.
            if (!m["name"].is_null() && !m["name"].is_string())
                || name.trim() != name
                || name.chars().any(|c| {
                    matches!(c,
                        '<' | '>' | '\x00'..='\x1f' | '\u{7f}'..='\u{9f}' | '\u{61c}'
                        | '\u{200b}' | '\u{200e}'..='\u{200f}' | '\u{2028}'..='\u{202e}'
                        | '\u{2060}'..='\u{206f}' | '\u{feff}'
                    )
                })
            {
                return Err(invalid("Invalid Inkling assistant name"));
            }
            let header = format!("<|message_model|>{name}");
            let mut piece = String::new();
            if !reason.is_empty() {
                write!(piece, "{header}<|content_thinking|>{reason}<|end_message|>").unwrap();
            }
            if !answer.is_empty() || reason.is_empty() {
                write!(piece, "{header}<|content_text|>{answer}<|end_message|>").unwrap();
            }
            piece.push_str("<|content_model_end_sampling|>");
            tokens.emit(&piece, self.piece(&piece), train);
        }
        if !emitted {
            tokens.emit(&prefix, self.piece(&prefix), false);
        }
        Ok(tokens)
    }

    pub fn render(&self, messages: &[Value], tools: &[Value], preview: bool) -> Result<Tokens> {
        let version = match self.template {
            Template::Inkling => return self.inkling(messages, tools, preview),
            Template::Qwen(version) => version,
            Template::Gemma { small } => return self.gemma(messages, tools, preview, small),
            Template::Encoder => {
                return Err(unsupported("Encoder models do not use chat templates"))
            }
        };
        let modern = version >= 35;
        let thinking = self.recipe.thinking.as_deref().unwrap_or("auto");
        let preserve = self.recipe.preserve_thinking.unwrap_or(false);
        let all = self.recipe.train_on.as_deref() == Some("all_assistant")
            && !matches!(self.recipe.kind.as_str(), "grpo" | "router");
        let last = messages.iter().rposition(|m| m["role"] == "assistant");
        let train_turn = |i, m: &Value| m["train"].as_bool().unwrap_or(all || last == Some(i));
        let mut tokens = self.tokens(preview);
        let mut thinking_on = thinking == "on";
        let mut last_query = None;
        let mut contents = Vec::with_capacity(messages.len());
        for (i, m) in messages.iter().enumerate() {
            let s = text(m);
            if version >= 38 && !thinking_on && m["role"] == "assistant" && train_turn(i, m) {
                thinking_on = !reasoning(m, &s).0.trim().is_empty();
            }
            if m["role"] == "user" && (modern || m["content"].is_string()) {
                let t = if modern { s.trim() } else { &s };
                if !(t.starts_with("<tool_response>") && t.ends_with("</tool_response>")) {
                    last_query = Some(i);
                }
            }
            contents.push(s);
        }
        if modern && last_query.is_none() {
            return Err(invalid("Record has no user message"));
        }
        let last_query = last_query.unwrap_or_else(|| messages.len().saturating_sub(1));
        // The system/tool prefix consumes context before any assistant loss.
        let system = messages
            .first()
            .filter(|m| m["role"] == "system")
            .map(|_| contents[0].as_str());
        self.qwen_prefix(&mut tokens, version, system, tools, thinking_on);
        for (i, m) in messages.iter().enumerate() {
            let role = m["role"].as_str().unwrap_or_default();
            if m["train"] == true && role != "assistant" {
                return Err(invalid("Only assistant turns can be trained"));
            }
            let content = &contents[i];
            let message = if modern { content.trim() } else { content };
            match role {
                "system" if i == 0 => {}
                "system" if modern => return Err(invalid("A system message must come first")),
                "user" | "system" => {
                    let piece = format!("<|im_start|>{role}\n{message}<|im_end|>\n");
                    if modern {
                        self.emit_piece(&mut tokens, &piece, false, array(&m["content"]));
                    } else {
                        tokens.emit(&piece, 5 + self.qwen3_text(message), false);
                    }
                }
                "tool" => {
                    if (i == 0 && !modern) || (i > 0 && messages[i - 1]["role"] != "tool") {
                        tokens.emit(
                            "<|im_start|>user",
                            if modern {
                                self.piece("<|im_start|>user")
                            } else {
                                2
                            },
                            false,
                        );
                    }
                    let piece = format!("\n<tool_response>\n{message}\n</tool_response>");
                    if modern {
                        self.emit_piece(&mut tokens, &piece, false, array(&m["content"]));
                    } else {
                        tokens.emit(&piece, 5 + self.qwen3_text(message), false);
                    }
                    if messages
                        .get(i + 1)
                        .is_none_or(|next| next["role"] != "tool")
                    {
                        tokens.emit("<|im_end|>\n", if modern { 1 } else { 2 }, false);
                    }
                }
                "assistant" => {
                    let train = train_turn(i, m);
                    let (reason, answer) = reasoning(m, content);
                    let has_reason = !reason.trim().is_empty();
                    tokens.assistants += 1;
                    tokens.reasoning |=
                        has_reason || content.contains("<think>") || content.contains("</think>");
                    if train && thinking == "off" && has_reason {
                        return Err(invalid(format!(
                            "Message {i} contains reasoning but thinking='off'"
                        )));
                    }
                    if train && thinking == "on" && !has_reason {
                        return Err(invalid(format!(
                            "Message {i} has no <think> reasoning but thinking='on'"
                        )));
                    }
                    let calls = array(&m["tool_calls"]);
                    let show = if modern {
                        i > last_query || preserve || version >= 38
                    } else {
                        (i > last_query && (i + 1 == messages.len() || !reason.is_empty()))
                            || (preserve && has_reason)
                    };
                    tokens.empty_answer |= train
                        && !(show && has_reason)
                        && answer.trim().is_empty()
                        && calls.is_empty();
                    if modern {
                        tokens.emit(
                            "<|im_start|>assistant\n",
                            self.piece("<|im_start|>assistant\n"),
                            false,
                        );
                        if show {
                            if train && has_reason {
                                tokens.emit("<think>\n", 1, false);
                                let piece = format!("{}\n</think>\n\n", reason.trim());
                                self.emit_piece(&mut tokens, &piece, true, &[]);
                            } else {
                                let piece = format!("<think>\n{}\n</think>\n\n", reason.trim());
                                self.emit_piece(&mut tokens, &piece, false, &[]);
                            }
                        }
                        let mut body = answer.trim().to_owned();
                        emit_calls(&mut body, calls, version)?;
                        body.push_str("<|im_end|>");
                        self.emit_piece(&mut tokens, &body, train, &[]);
                        tokens.emit("\n", 0, false);
                    } else {
                        tokens.emit("<|im_start|>assistant\n", 3, false);
                        if show {
                            tokens.emit(
                                &format!("<think>\n{reason}\n</think>\n\n"),
                                4 + self.qwen3_text(reason),
                                train && has_reason,
                            );
                        }
                        let mut body = if show {
                            answer.trim_start_matches('\n')
                        } else {
                            answer
                        }
                        .to_owned();
                        emit_calls(&mut body, calls, version)?;
                        let n = self.qwen3_text(&body) + 1;
                        body.push_str("<|im_end|>");
                        tokens.emit(&body, n, train);
                        tokens.emit("\n", 1, false);
                    }
                }
                _ => return Err(invalid(format!("Unknown role '{role}'"))),
            }
        }
        Ok(tokens)
    }

    fn qwen_prefix(
        &self,
        tokens: &mut Tokens,
        version: u8,
        system: Option<&str>,
        tools: &[Value],
        thinking_on: bool,
    ) {
        let modern = version >= 35;
        let first_is_system = system.is_some();
        let mut system = system.unwrap_or_default().to_owned();
        if modern {
            system = system.trim().to_owned();
        }
        let mut blocks = Vec::new();
        if version >= 38 && thinking_on {
            match self.recipe.reasoning_effort.as_deref() {
                Some("low") => blocks.push(
                    concat!(
                        "Reasoning effort is set to low. Keep your thinking brief and focused, ",
                        "moving directly to the conclusion without unnecessary elaboration."
                    )
                    .to_owned(),
                ),
                // The pinned template adds no instruction at medium effort.
                Some("medium") => {}
                _ => blocks.push(QWEN38_REASONING.to_owned()),
            }
        }
        if !tools.is_empty() && modern {
            blocks.push(tools_intro(tools, true));
        }
        if !system.is_empty() {
            blocks.push(system);
        }
        if !tools.is_empty() && !modern {
            blocks.push(tools_intro(tools, false));
        }
        if !blocks.is_empty() || (first_is_system && version < 38) {
            let body = blocks.join("\n\n");
            let piece = format!("<|im_start|>system\n{body}<|im_end|>\n");
            if modern {
                self.emit_piece(tokens, &piece, false, &[]);
            } else {
                tokens.emit(&piece, 5 + self.qwen3_text(&body), false);
            }
        }
    }
}

#[cfg(test)]
mod tests;
