//! Standard file layouts accepted by auto import, before DatasetRecord validation.
//! Keep these consistent with grad_trainer.formats.detect_standard_layout.
use serde_json::{json, Value};

fn text(value: &Value) -> Option<&str> {
    value.as_str().filter(|v| !v.trim().is_empty())
}

fn has_action(value: &Value) -> bool {
    match value {
        Value::Array(calls) => !calls.is_empty(),
        Value::Object(call) => !call.is_empty(),
        Value::String(reason) => !reason.trim().is_empty(),
        _ => false,
    }
}

fn chat(turns: &mut [Value]) {
    for turn in turns {
        let Some(fields) = turn.as_object_mut() else {
            continue;
        };
        let from = fields.remove("from").unwrap_or_default();
        let role = fields.get("role").and_then(text).or_else(|| text(&from));
        if let Some(role) = role {
            let normalized = role.trim().to_ascii_lowercase();
            let role = match normalized.as_str() {
                "human" => "user",
                "gpt" | "model" | "bot" | "chatgpt" | "bing" | "bard" | "function_call"
                | "tool_call" => "assistant",
                "observation" | "function_response" => "tool",
                other => other,
            };
            fields.insert("role".into(), role.into());
        }
        // A blank tool call or refusal is intentional. Its value may be
        // an annotation rather than text for the assistant to learn.
        let action = ["tool_calls", "function_call", "refusal"]
            .iter()
            .any(|key| fields.get(*key).is_some_and(has_action));
        let blank = fields
            .get("content")
            .is_none_or(|v| v.is_null() || v.as_str().is_some_and(|s| s.trim().is_empty()));
        if blank && !action {
            if let Some(value) = fields.remove("value") {
                if value.is_number() && !fields.contains_key("content") {
                    fields.insert("content".into(), value.to_string().into());
                } else if !value.is_number() && !value.is_null() {
                    fields.insert("content".into(), value);
                }
            }
        }
    }
}

pub(super) fn normalize(row: &mut Value) {
    if !row.is_object() || row["schema"] == "grad.trajectory/1" {
        return;
    }
    for key in ["id", "group_id", "session_id"] {
        if row[key].is_number() {
            row[key] = row[key].to_string().into();
        }
    }
    if let Some(messages) = row.get_mut("messages").and_then(Value::as_array_mut) {
        chat(messages);
        return;
    }
    if [
        "messages",
        "prompt",
        "completion",
        "chosen",
        "rejected",
        "query",
        "positive",
        "state",
        "questions",
    ]
    .iter()
    .any(|key| !row[*key].is_null())
    {
        return;
    }
    let system = text(&row["system"]);
    let mut record = if row["conversations"].is_array() {
        let prefix = system.map(|s| json!({"role":"system","content":s}));
        let mut messages = row["conversations"].take();
        let turns = messages.as_array_mut().expect("checked array");
        chat(turns);
        if let Some(first) = prefix.filter(|_| turns.first().is_none_or(|m| m["role"] != "system"))
        {
            turns.insert(0, first);
        }
        json!({"messages":messages})
    } else if let (Some(instruction), Some(output)) =
        (row["instruction"].as_str(), row["output"].as_str())
    {
        let prompt = match text(&row["input"]) {
            Some(input) => format!("{instruction}\n\n{input}"),
            None => instruction.to_owned(),
        };
        match system {
            Some(s) => {
                json!({"messages":[{"role":"system","content":s},{"role":"user","content":prompt},{"role":"assistant","content":output}]})
            }
            None => json!({"prompt":prompt,"completion":output}),
        }
    } else if !row["question"].is_null() && !row["answer"].is_null() {
        json!({"prompt":row["question"],"expected_output":row["answer"]})
    } else if !row["problem"].is_null() && !row["solution"].is_null() {
        json!({"prompt":row["problem"],"expected_output":row["solution"]})
    } else {
        return;
    };
    // Preserve the typed expected output, which can be any JSON value.
    if record["prompt"].is_number() {
        record["prompt"] = record["prompt"].to_string().into();
    }
    for key in [
        "id",
        "session_id",
        "group_id",
        "tools",
        "negatives",
        "scores",
        "metrics",
        "metadata",
        "expected_output",
        "role",
        "source",
        "timestamp",
        "raw",
    ] {
        if !row[key].is_null() && record[key].is_null() {
            record[key] = row[key].take();
        }
    }
    *row = record;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_populated_actions_suppress_chat_text_fallback() {
        let mut row = json!({"messages":[
            {"role":"assistant","content":null,"value":"Hello","tool_calls":[]},
            {"role":"assistant","content":"","value":"Hi","function_call":{},"refusal":""},
            {"role":"assistant","content":null,"value":"label","tool_calls":[{"id":"c1"}]},
            {"role":"assistant","content":null,"value":"label","function_call":{"name":"lookup"}},
            {"role":"assistant","content":"","value":"label","refusal":"No"}
        ]});
        normalize(&mut row);
        let turns = row["messages"].as_array().unwrap();
        let content: Vec<_> = turns.iter().map(|turn| turn["content"].as_str()).collect();
        assert_eq!(content, [Some("Hello"), Some("Hi"), None, None, Some("")]);
        grad_core::validate_record(&row).unwrap();
    }
}
