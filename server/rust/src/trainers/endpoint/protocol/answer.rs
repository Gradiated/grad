//! Preserve the worker's parsed answer when available. Truncated generations
//! can lack a parsed message, so split their remaining markup before delivery.
use super::*;

fn xml_call(value: &str) -> Option<Value> {
    let (name, mut rest) = value
        .strip_prefix("<function=")?
        .strip_suffix("</function>")?
        .split_once('>')?;
    if name.is_empty() {
        return None;
    }
    let mut args = json!({});
    while !rest.trim().is_empty() {
        let (key, body) = rest
            .trim_start()
            .strip_prefix("<parameter=")?
            .split_once('>')?;
        let (raw, tail) = body.split_once("</parameter>")?;
        if key.is_empty() {
            return None;
        }
        let raw = raw.trim_matches('\n');
        args[key] = serde_json::from_str(raw).unwrap_or_else(|_| raw.into());
        rest = tail;
    }
    Some(json!({"name":name,"arguments":args}))
}

fn tool(protocol: Protocol, body: &Value) -> Option<Value> {
    let name = body["name"].as_str().filter(|n| !n.is_empty())?;
    let args = &body["arguments"];
    let args = if let Some(s) = args.as_str() {
        s.to_owned()
    } else if args.is_object() {
        args.to_string()
    } else {
        return None;
    };
    let prefix = match protocol {
        Protocol::Chat => "call_",
        Protocol::Messages => "toolu_",
    };
    let id = format!("{prefix}{}", Uuid::new_v4().simple());
    Some(json!({"id":id,"type":"function","function":{"name":name,"arguments":args}}))
}

pub(super) fn normalize(turn: &Turn, sample: &Value) -> Value {
    let mut out = json!({"role":"assistant"});
    let mut calls = Vec::new();
    let mut text = String::new();
    let mut reasoning = String::new();
    if let Some(msg) = sample
        .get("message")
        .filter(|m| m.is_object() && sample["parsed"] != false)
    {
        if turn.inkling && msg["name"].is_string() {
            out["name"] = msg["name"].clone();
        }
        text = text_content(&msg["content"]);
        reasoning = msg["reasoning_content"].as_str().unwrap_or_default().into();
        for call in msg["tool_calls"].as_array().into_iter().flatten() {
            if let Some(call) = tool(turn.protocol, &call["function"]) {
                calls.push(call)
            }
        }
    } else {
        let mut raw = sample["text"].as_str().unwrap_or_default();
        let mut thinking = turn.starts_in_think;
        const TAGS: [&str; 10] = [
            "<think>",
            "</think>",
            "<|channel>thought",
            "<channel|>",
            "<tool_call>",
            "</tool_call>",
            "<|im_end|>",
            "<|endoftext|>",
            "<turn|>",
            "<|tool_response>",
        ];
        while !raw.is_empty() {
            let (before, tail) = raw.split_at(raw.find('<').unwrap_or(raw.len()));
            let target = if thinking { &mut reasoning } else { &mut text };
            target.push_str(before);
            if tail.is_empty() {
                break;
            }
            let Some(tag) = TAGS.iter().find(|tag| tail.starts_with(**tag)) else {
                if TAGS.iter().any(|tag| tag.starts_with(tail)) {
                    break;
                }
                target.push('<');
                raw = &tail[1..];
                continue;
            };
            raw = &tail[tag.len()..];
            match *tag {
                "<think>" | "<|channel>thought" => thinking = true,
                "</think>" | "<channel|>" => thinking = false,
                "<tool_call>" => {
                    let Some((body, rest)) = raw.split_once("</tool_call>") else {
                        break;
                    };
                    let body = body.trim();
                    if let Some(call) = serde_json::from_str(body)
                        .ok()
                        .or_else(|| xml_call(body))
                        .and_then(|v| tool(turn.protocol, &v))
                    {
                        calls.push(call);
                    }
                    raw = rest;
                }
                "</tool_call>" => (),
                _ => break,
            }
        }
        text = text.trim_matches('\n').to_owned();
        reasoning = reasoning.trim_matches('\n').to_owned();
    }
    for stop in turn.request["stop"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
    {
        if let Some(prefix) = text.strip_suffix(stop) {
            text.truncate(prefix.len());
            break;
        }
    }
    out["content"] = text.into();
    // An explicit empty channel keeps literal </think> text in the answer on replay.
    if !reasoning.is_empty() || (turn.inkling && sample["message"]["reasoning_content"].is_string())
    {
        out["reasoning_content"] = reasoning.into();
    }
    if !calls.is_empty() {
        out["tool_calls"] = calls.into();
    }
    out
}
