use crate::tui::playground::ReasoningReplay;
use grad_sdk::{Artifact, ArtifactFormat};
use serde_json::{json, Map, Value};

const ROUTER_PROMPT: &str = "Replace with the conversation to route.";
const UNKNOWN_STATE: &str = "Save input in the shape used for training to state.json. This artifact does not record its state shape.";

pub(super) fn questions(artifact: &Artifact) -> Value {
    match artifact.format {
        ArtifactFormat::DecisionBundle => {
            let mut questions = Map::new();
            if let Some(trained) = artifact
                .manifest
                .get("questions")
                .and_then(Value::as_object)
            {
                for (name, question) in trained {
                    let asked: Map<String, Value> = ["type", "instructions", "criteria"]
                        .into_iter()
                        .filter_map(|key| {
                            question
                                .get(key)
                                .filter(|value| !value.is_null())
                                .map(|value| (key.to_owned(), value.clone()))
                        })
                        .collect();
                    questions.insert(name.clone(), Value::Object(asked));
                }
            }
            Value::Object(questions)
        }
        ArtifactFormat::RouterBundle => {
            let candidates = artifact
                .manifest
                .get("candidates")
                .cloned()
                .unwrap_or(Value::Null);
            json!({"model": {"type": "choice", "criteria": candidates}})
        }
        _ => Value::Null,
    }
}

/// The manifest records structure only. Turn each type into a synthetic placeholder.
fn example_state(shape: &Value, path: &str, depth: usize) -> Option<Value> {
    if depth > 6 {
        return None;
    }
    match shape {
        Value::String(kind) => match kind.as_str() {
            "string" => Some(json!(format!("Replace with the input at {path}."))),
            "number" => Some(json!(0)),
            "boolean" => Some(json!(false)),
            "null" => Some(Value::Null),
            "chat" => Some(
                json!([{"role": "user", "content": "Replace with the conversation to decide on."}]),
            ),
            _ => None,
        },
        Value::Array(values) => match values.as_slice() {
            [] => Some(json!([])),
            [item] => {
                example_state(item, &format!("{path}[0]"), depth + 1).map(|state| json!([state]))
            }
            _ => None,
        },
        Value::Object(fields) => {
            let result: Option<Map<String, Value>> = fields
                .iter()
                .map(|(key, value)| {
                    example_state(value, &format!("{path}.{key}"), depth + 1)
                        .map(|value| (key.clone(), value))
                })
                .collect();
            result.map(Value::Object)
        }
        _ => None,
    }
}

fn shell_literal(text: &str) -> String {
    format!("'{}'", text.replace('\'', "'\\''"))
}

fn shell_url(url: &str) -> String {
    if !url.is_empty()
        && url.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b':' | b'/' | b'.' | b'-' | b'_' | b'~')
        })
    {
        url.to_string()
    } else {
        shell_literal(url)
    }
}

fn curl_json(url: &str, data: &str) -> String {
    let flag = if !data.contains('\n') && data.starts_with('\'') {
        "-d"
    } else {
        "--data-binary"
    };
    format!(
        "curl {} \\\n  -H \"Authorization: Bearer $GRADIATED_API_KEY\" \\\n  -H \"Content-Type: application/json\" \\\n  {flag} {data}",
        shell_url(url)
    )
}

pub(super) fn endpoint_url(base: &str, artifact: &Artifact) -> String {
    let base = base.trim_end_matches('/');
    match artifact.format {
        ArtifactFormat::DecisionBundle | ArtifactFormat::RouterBundle => {
            format!("{base}/v1/systemone")
        }
        _ => format!("{base}/v1/chat/completions"),
    }
}

fn decision_snippets(base: &str, model: &str, artifact: &Artifact) -> (String, String) {
    let url = format!("{base}/v1/systemone");
    let mut body = json!({"model": model, "questions": questions(artifact)});
    let state = artifact
        .manifest
        .get("state_shape")
        .and_then(|shape| example_state(shape, "state", 0));
    let (curl, prelude, prepare) = if let Some(state) = state {
        body["state"] = state;
        let data = serde_json::to_string_pretty(&body).unwrap_or_default();
        (
            curl_json(&url, &shell_literal(&data)),
            String::new(),
            String::new(),
        )
    } else {
        let data = serde_json::to_string(&body).unwrap_or_default();
        let loader = "import json, sys; from pathlib import Path; body = json.loads(sys.argv[1]); body['state'] = json.loads(Path('state.json').read_text(encoding='utf-8')); print(json.dumps(body))";
        let curl = format!(
            "# {UNKNOWN_STATE}\nbody=$(python3 -c {} {}) &&\n{}",
            shell_literal(loader),
            shell_literal(&data),
            curl_json(&url, "\"$body\"")
        );
        (
            curl,
            format!("import json\nfrom pathlib import Path\n\n# {UNKNOWN_STATE}\n"),
            "body[\"state\"] = json.loads(Path(\"state.json\").read_text(encoding=\"utf-8\"))\n"
                .to_owned(),
        )
    };
    let python = format!(
        "import os, httpx\n{prelude}\nbody = {}\n{prepare}answers = httpx.post(\n    {},\n    headers={{\"Authorization\": f\"Bearer {{os.environ['GRADIATED_API_KEY']}}\"}},\n    json=body,\n    timeout=60,\n).raise_for_status().json()[\"answers\"]\nprint(answers)",
        python_literal(&body, 0),
        python_literal(&json!(url), 0)
    );
    (curl, python)
}

/// The compatibility client in the example accepts `provider/model` IDs.
fn provider_model(candidate: &str) -> Option<String> {
    if let Some((provider, model)) = candidate.split_once('/') {
        return match provider {
            "openai" | "anthropic" | "deepseek" | "gemini" => Some(candidate.to_owned()),
            "google" if model.starts_with("gemini-") => Some(format!("gemini/{model}")),
            _ => None,
        };
    }
    [
        ("claude-", "anthropic"),
        ("gemini-", "gemini"),
        ("gpt-", "openai"),
    ]
    .into_iter()
    .find(|(prefix, _)| candidate.starts_with(prefix))
    .map(|(_, provider)| format!("{provider}/{candidate}"))
}

fn router_snippets(base: &str, model: &str, artifact: &Artifact) -> (String, String) {
    let trained = questions(artifact);
    let candidates: Vec<_> = trained["model"]["criteria"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let body = json!({
        "model": model,
        "state": [{"role": "user", "content": ROUTER_PROMPT}],
        "questions": trained,
    });
    let curl = curl_json(
        &format!("{base}/v1/systemone"),
        &shell_literal(&serde_json::to_string_pretty(&body).unwrap_or_default()),
    );
    let provider_models: Map<String, Value> = candidates
        .iter()
        .filter_map(|candidate| {
            provider_model(candidate).map(|provider| ((*candidate).to_owned(), json!(provider)))
        })
        .collect();
    let (imports, models, candidate_argument) = if candidates.is_empty() {
        ("", String::new(), "")
    } else {
        let literals: Vec<_> = candidates
            .iter()
            .map(|candidate| python_literal(&json!(candidate), 0))
            .collect();
        (
            "from typing import Literal, get_args\n",
            format!("Models = Literal[{}]\n", literals.join(", ")),
            ", candidates=get_args(Models)",
        )
    };
    let fallback_argument = artifact
        .manifest
        .get("fallback_model")
        .filter(|value| value.is_string())
        .map(|fallback| format!(", fallback={}", python_literal(fallback, 0)))
        .unwrap_or_default();
    let python = format!(
        "# Requires grad-sdk and litellm.\n{imports}from grad import Grad\nfrom litellm import completion\n\n{models}client = Grad(base_url={})\nrouter = client.router({}{candidate_argument}{fallback_argument})\nmessages = {}\npick = router.select(messages)\n\n# Map trained candidate IDs to your generation provider's model IDs.\nprovider_models = {}\nif pick.model not in provider_models:\n    raise ValueError(f\"Add {{pick.model!r}} to provider_models as a 'provider/model' ID.\")\nreply = completion(model=provider_models[pick.model], messages=messages)\nprint(reply.choices[0].message.content)",
        python_literal(&json!(base), 0),
        python_literal(&json!(model), 0),
        python_literal(&body["state"], 0),
        python_literal(&Value::Object(provider_models), 0),
    );
    (curl, python)
}

pub(super) struct ChatOptions {
    pub kwargs: Option<Value>,
    pub replay_reasoning: ReasoningReplay,
    pub preserve_whitespace: bool,
}

fn legacy_template(base_model: &str) -> String {
    let base = base_model.trim().to_ascii_lowercase();
    if let Some(revision) = grad_core::models(true)
        .into_iter()
        .find(|m| m["id"] == base)
        .and_then(|m| m["template_revision"].as_str().map(str::to_owned))
    {
        return revision;
    }
    // Retired bases remain loadable by the trainer (models.py LEGACY_MODELS).
    match base.as_str() {
        "qwen/qwen3.6-35b-a3b" => "qwen3.6@1",
        "google/gemma-4-e2b-it" | "google/gemma-4-e4b-it" => "gemma4-e@1",
        "google/gemma-4-12b-it" | "google/gemma-4-26b-a4b-it" | "google/gemma-4-31b-it" => {
            "gemma4@1"
        }
        // Match the trainer's causal-LM fallback, including retired Qwen3 bases.
        _ => "qwen3@3",
    }
    .into()
}

pub(super) fn chat_options(artifact: &Artifact) -> ChatOptions {
    let manifest = &artifact.manifest;
    let mode = manifest.get("thinking").and_then(Value::as_str);
    let mut kwargs = Map::new();
    if let Some(explicit @ ("on" | "off")) = mode {
        kwargs.insert("enable_thinking".into(), json!(explicit == "on"));
    }
    let revision = manifest
        .get("template_revision")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| legacy_template(&artifact.base_model));
    let template = revision
        .split_once('@')
        .map_or(revision.as_str(), |(name, _)| name);
    let preserve = manifest.get("preserve_thinking").and_then(Value::as_bool) == Some(true);
    // The trainer can preserve earlier reasoning on these revisions, but their
    // upstream Jinja templates only render it after the last user message.
    let strips_history_reasoning = matches!(template, "qwen3" | "systemone" | "qwen3.5");
    if preserve && !strips_history_reasoning {
        kwargs.insert("preserve_thinking".into(), json!(true));
    }
    // Qwen3.8 keeps prior reasoning by default. Gemma only keeps it on tool calls,
    // which the playground does not send.
    let replay_reasoning = match template {
        "qwen3.8" => ReasoningReplay::Always,
        "gemma4" | "gemma4-e" => ReasoningReplay::Never,
        _ if preserve && strips_history_reasoning => ReasoningReplay::WithAnswer,
        _ if preserve => ReasoningReplay::Always,
        _ => ReasoningReplay::Never,
    };
    if template == "qwen3.8" && mode != Some("off") {
        if let Some(effort @ ("low" | "medium" | "xhigh")) =
            manifest.get("reasoning_effort").and_then(Value::as_str)
        {
            kwargs.insert("reasoning_effort".into(), json!(effort));
        }
    }
    ChatOptions {
        kwargs: (!kwargs.is_empty()).then_some(Value::Object(kwargs)),
        replay_reasoning,
        // Plain ChatML inserts the prior answer verbatim. Later Qwen and Gemma trim it.
        preserve_whitespace: matches!(template, "qwen3" | "systemone"),
    }
}

pub(super) fn call_snippets(base: &str, model: &str, artifact: &Artifact) -> (String, String) {
    let base = base.trim_end_matches('/');
    match artifact.format {
        ArtifactFormat::DecisionBundle => decision_snippets(base, model, artifact),
        ArtifactFormat::RouterBundle => router_snippets(base, model, artifact),
        _ => {
            let mut body =
                json!({"model": model, "messages": [{"role": "user", "content": "Hello"}]});
            let extra = if let Some(kwargs) = chat_options(artifact).kwargs {
                let extra_body = json!({"chat_template_kwargs": kwargs});
                body["chat_template_kwargs"] = kwargs;
                format!("    extra_body={},\n", python_literal(&extra_body, 1))
            } else {
                String::new()
            };
            let curl = curl_json(
                &format!("{base}/v1/chat/completions"),
                &shell_literal(&body.to_string()),
            );
            let base_url = python_literal(&json!(format!("{base}/v1")), 0);
            let model = python_literal(&json!(model), 0);
            let python = format!(
                r#"import os
from openai import OpenAI

client = OpenAI(base_url={base_url}, api_key=os.environ["GRADIATED_API_KEY"])
reply = client.chat.completions.create(
    model={model},
    messages=[{{"role": "user", "content": "Hello"}}],
{extra})
print(reply.choices[0].message.content)"#
            );
            (curl, python)
        }
    }
}

/// JSON strings escape the same characters in Python. Its booleans and null use different literals.
fn python_literal(value: &Value, depth: usize) -> String {
    let pad = "    ".repeat(depth + 1);
    let end = "    ".repeat(depth);
    match value {
        Value::Null => "None".into(),
        Value::Bool(value) => if *value { "True" } else { "False" }.into(),
        Value::Array(items) if items.is_empty() => "[]".into(),
        Value::Array(items) => format!(
            "[\n{}\n{end}]",
            items
                .iter()
                .map(|item| format!("{pad}{},", python_literal(item, depth + 1)))
                .collect::<Vec<_>>()
                .join("\n")
        ),
        Value::Object(items) if items.is_empty() => "{}".into(),
        Value::Object(items) => format!(
            "{{\n{}\n{end}}}",
            items
                .iter()
                .map(|(key, value)| format!(
                    "{pad}{}: {},",
                    json!(key),
                    python_literal(value, depth + 1)
                ))
                .collect::<Vec<_>>()
                .join("\n")
        ),
        _ => value.to_string(),
    }
}
