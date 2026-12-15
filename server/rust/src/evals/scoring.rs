use super::{text, Result};
use crate::Problem;
use serde_json::Value;

pub(super) fn gateway() -> Option<String> {
    std::env::var("GRAD_CLOUD_GATEWAY_URL")
        .ok()
        .filter(|s| !s.trim().is_empty())
}

pub(super) async fn resolve_artifacts(ws: &str, spec: &mut Value) -> Result<()> {
    let base = std::env::var("CLOUD_INTERNAL_API_URL").map_err(|_| Problem::unavailable())?;
    let url = format!(
        "{}/api/internal/v1/training/eval-versions",
        base.trim_end_matches('/')
    );
    let mut resolved = BTreeMap::new();
    for field in ["model_targets", "judge_targets"] {
        let targets = spec[field].as_object_mut().ok_or_else(Problem::internal)?;
        for target in targets.values_mut() {
            let Some(id) = target["artifact_id"].as_str() else {
                continue;
            };
            if !resolved.contains_key(id) {
                let payload = json!({"workspace_id":ws,"artifact_id":id});
                let mut answer = None;
                for attempt in 0..3 {
                    match crate::cloud::channel(
                        "eval_versions",
                        reqwest::Method::POST,
                        &url,
                        Some(&payload),
                    )
                    .await
                    {
                        Ok(v) => {
                            answer = v["model"]
                                .as_str()
                                .filter(|s| !s.trim().is_empty())
                                .map(str::to_owned);
                            break;
                        }
                        Err(e) if matches!(e.status.as_u16(), 404 | 409 | 422) => {
                            return Err(super::invalid(
                                "artifact_not_servable",
                                "The artifact cannot be served for evaluation.",
                            ))
                        }
                        Err(_) if attempt < 2 => {
                            tokio::time::sleep(Duration::from_secs(1 << attempt)).await
                        }
                        Err(_) => break,
                    }
                }
                resolved.insert(id.to_owned(), answer.ok_or_else(Problem::unavailable)?);
            }
            target["inference_model"] = json!(resolved[id]);
        }
    }
    Ok(())
}

pub(super) fn endpoint(judge: bool) -> Option<String> {
    if let Some(url) = gateway() {
        return crate::cloud::base(&url).map(|_| url);
    }
    let get = |key| std::env::var(key).ok().filter(|v| !v.trim().is_empty());
    judge
        .then(|| get("GRAD_JUDGE_BASE_URL"))
        .flatten()
        .or_else(|| get("GRAD_INFERENCE_BASE_URL"))
}

pub(super) fn compile(item: &Value) -> Result<regex::Regex> {
    let pattern = text(item, "pattern");
    let flags = text(item, "flags");
    if !(1..=256).contains(&pattern.chars().count())
        || flags.len() > 4
        || !flags.chars().all(|c| "imsu".contains(c))
    {
        return Err(Problem::invalid(
            "A regex needs a pattern of 1–256 characters and valid flags.",
        ));
    }
    regex::RegexBuilder::new(pattern)
        .case_insensitive(flags.contains('i'))
        .multi_line(flags.contains('m'))
        .dot_matches_new_line(flags.contains('s'))
        .size_limit(1024 * 1024)
        .build()
        .map_err(|_| Problem::invalid("Invalid or unsupported regular expression."))
}

use super::array;
use serde_json::json;
use std::{collections::BTreeMap, process::Stdio, time::Duration};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines},
    process::{Child, ChildStdin, ChildStdout, Command},
};

struct Graders {
    _directory: tempfile::TempDir,
    _process: Child,
    input: ChildStdin,
    output: Lines<BufReader<ChildStdout>>,
}

impl Graders {
    async fn start() -> std::io::Result<Self> {
        let directory = tempfile::tempdir()?;
        let root = directory.path().join("graders");
        std::fs::create_dir(&root)?;
        for (name, bytes) in [
            (
                "sdk.py",
                include_str!("../../../../sdks/python/grad/validators.py"),
            ),
            (
                "_errors.py",
                include_str!("../../../../sdks/python/grad/_errors.py"),
            ),
            (
                "trainer.py",
                include_str!("../../../trainer/grad_trainer/validators.py"),
            ),
            (
                "errors.py",
                include_str!("../../../trainer/grad_trainer/errors.py"),
            ),
            (
                "grade.py",
                include_str!("../../../trainer/grad_trainer/evals/grade.py"),
            ),
            ("__init__.py", ""),
        ] {
            std::fs::write(root.join(name), bytes)?;
        }
        let spawn = |mut command: Command| {
            command
                .args(["-I", "-S", "-B"])
                .arg(root.join("grade.py"))
                .arg(directory.path())
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .spawn()
        };
        let mut process = if std::env::var_os("GRAD_TRAINER_PYTHON").is_some() {
            spawn(Self::runtime().await?)?
        } else {
            let mut command = Command::new("python3");
            command
                .env_clear()
                .env("PATH", std::env::var_os("PATH").unwrap_or_default());
            match spawn(command) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    spawn(Self::runtime().await?)?
                }
                result => result?,
            }
        };
        let input = process.stdin.take().unwrap();
        let output = BufReader::new(process.stdout.take().unwrap()).lines();
        Ok(Self {
            _directory: directory,
            _process: process,
            input,
            output,
        })
    }
    async fn runtime() -> std::io::Result<Command> {
        let path = std::path::PathBuf::from(
            std::env::var_os("GRAD_STORAGE_DIR").unwrap_or_else(|| ".grad-data".into()),
        )
        .join("runtime");
        Ok(Command::from(
            tokio::task::spawn_blocking(move || grad_runtime::python(&path)).await??,
        ))
    }
    async fn evaluate(
        &mut self,
        validator: &str,
        output: &str,
        reference: Option<&str>,
    ) -> Option<f64> {
        let request = format!("{}\n", json!([validator, output, reference]));
        self.input.write_all(request.as_bytes()).await.ok()?;
        self.output
            .next_line()
            .await
            .ok()??
            .parse::<f64>()
            .ok()
            .filter(|n| (0.0..=1.0).contains(n))
    }
}

pub(super) struct Scorers {
    http: reqwest::Client,
    patterns: BTreeMap<String, regex::Regex>,
    python: tokio::sync::Mutex<Option<Graders>>,
}

fn strip_think(mut response: &str) -> &str {
    while let Some((_, answer)) = response
        .trim_start()
        .strip_prefix("<think>")
        .and_then(|v| v.split_once("</think>"))
    {
        response = answer.trim_start();
    }
    response
}

fn score_reply(s: &str) -> Option<f64> {
    let s = s.trim();
    let value = s.parse::<f64>().ok().or_else(|| {
        s.match_indices('{').take(32).find_map(|(i, _)| {
            let value = serde_json::Deserializer::from_str(&s[i..])
                .into_iter::<Value>()
                .next()?
                .ok()?;
            value["score"].as_f64()
        })
    })?;
    value.is_finite().then(|| value.clamp(0., 1.))
}

fn transcript(messages: &[Value]) -> String {
    messages
        .iter()
        .map(|m| {
            let content = &m["content"];
            let shown = content.as_str().map_or_else(
                || {
                    array(content)
                        .iter()
                        .filter_map(|s| s["text"].as_str())
                        .collect()
                },
                str::to_owned,
            );
            let calls = m
                .get("tool_calls")
                .map(Value::to_string)
                .unwrap_or_default();
            format!("{}: {shown}{calls}", text(m, "role"))
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn truncated(s: &str) -> String {
    let count = s.chars().count();
    if count <= 16_384 {
        return s.into();
    }
    format!(
        "{}\n... [truncated] ...\n{}",
        s.chars().take(8176).collect::<String>(),
        s.chars().skip(count - 8176).collect::<String>()
    )
}

fn judge_messages(item: &Value, row: &Value, reference: Option<&str>, target: &Value) -> Value {
    let criteria = item["prompt"]
        .as_str()
        .unwrap_or("Rate how correct, complete and helpful the response is for the conversation.");
    let messages = array(&row["trajectory"]["messages"]);
    let answer = if messages.is_empty() {
        text(row, "output").to_owned()
    } else {
        transcript(messages)
    };
    let prompt = array(&row["input"]);
    let request = format!(
        "Criteria:\n{criteria}\n\nConversation:\n{}\n\nResponse:\n{}\n\nReference answer:\n{}",
        transcript(prompt),
        truncated(&answer),
        reference.unwrap_or("(none)")
    );
    let mut parts = vec![json!({"type":"text","text":request})];
    for part in prompt.iter().flat_map(|m| array(&m["content"])) {
        let modality = match text(part, "type") {
            "image_url" => "image",
            "input_audio" => "audio",
            _ => continue,
        };
        if array(&target["modalities"]).iter().any(|m| m == modality) {
            parts.push(part.clone());
        }
    }
    let content = if parts.len() > 1 {
        Value::Array(parts)
    } else {
        json!(request)
    };
    json!([
        {"role":"system","content":"You are an evaluation judge. Score the response against the criteria. Reply with only a JSON object of the form {\"score\": <number from 0 to 1>}."},
        {"role":"user","content":content}
    ])
}

impl Scorers {
    pub fn new(rubric: &[Value]) -> Result<Self> {
        let http = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(90))
            .build()
            .map_err(|_| Problem::internal())?;
        let mut patterns = BTreeMap::new();
        for item in rubric.iter().filter(|i| i["kind"] == "regex") {
            patterns.insert(text(item, "name").to_owned(), compile(item)?);
        }
        Ok(Self {
            http,
            patterns,
            python: Default::default(),
        })
    }

    async fn complete(
        &self,
        spec: &Value,
        body: Value,
        judge: bool,
    ) -> std::result::Result<(String, u64, u64), &'static str> {
        let url = endpoint(judge).ok_or("Inference unavailable")?;
        let separate =
            judge && std::env::var("GRAD_JUDGE_BASE_URL").is_ok_and(|s| !s.trim().is_empty());
        let cloud = gateway().is_some();
        let key = std::env::var(if cloud {
            "GRAD_CLOUD_GATEWAY_TOKEN"
        } else if separate {
            "GRAD_JUDGE_API_KEY"
        } else {
            "GRAD_INFERENCE_API_KEY"
        })
        .ok();
        if cloud && key.as_deref().is_none_or(|s| s.trim().is_empty()) {
            return Err("Gateway credentials unavailable");
        }
        let attempts = if cloud { 6 } else { 3 };
        for attempt in 0..attempts {
            let mut request = self
                .http
                .post(format!("{}/chat/completions", url.trim_end_matches('/')))
                .json(&body);
            if cloud {
                request = request
                    .header("X-Gradiated-Workspace", text(spec, "workspace_id"))
                    .header("X-Gradiated-Source", "eval")
                    .header("X-Gradiated-Eval-Id", text(spec, "id"))
                    .timeout(Duration::from_secs(120));
            }
            if let Some(key) = &key {
                request = request.bearer_auth(key);
            }
            let reply = request.send().await;
            if reply.as_ref().is_ok_and(|r| r.status().is_success()) {
                let mut reply = reply.unwrap();
                let mut bytes = Vec::new();
                while let Some(chunk) = reply
                    .chunk()
                    .await
                    .map_err(|_| "Inference stream interrupted")?
                {
                    if bytes.len() + chunk.len() > 8 * 1024 * 1024 {
                        return Err("Inference response too large");
                    }
                    bytes.extend_from_slice(&chunk);
                }
                let data: Value =
                    serde_json::from_slice(&bytes).map_err(|_| "Malformed inference response")?;
                let message = &data["choices"][0]["message"];
                let answer = message["content"]
                    .as_str()
                    .map(str::to_owned)
                    .or_else(|| {
                        message
                            .get("tool_calls")
                            .filter(|c| c.is_array())
                            .map(Value::to_string)
                    })
                    .ok_or("Missing chat completion")?;
                return Ok((
                    answer,
                    data["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
                    data["usage"]["completion_tokens"].as_u64().unwrap_or(0),
                ));
            }
            let retry = reply
                .as_ref()
                .ok()
                .and_then(|r| r.headers().get(reqwest::header::RETRY_AFTER))
                .and_then(|h| h.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok())
                .map(|n| Duration::from_secs(n.min(120)));
            if reply.is_ok_and(|r| {
                !matches!(r.status().as_u16(), 408 | 425 | 429 | 500 | 502 | 503 | 504)
            }) {
                return Err("Inference request rejected");
            }
            if attempt + 1 < attempts {
                let base = if cloud { 1000 } else { 200 };
                tokio::time::sleep(retry.unwrap_or_else(|| Duration::from_millis(base << attempt)))
                    .await;
            }
        }
        Err("Inference endpoint unreachable")
    }

    pub async fn generate(&self, spec: &Value, row: &mut Value) {
        let target = &spec["model_targets"][text(row, "model")];
        let mut body = json!({"model":target.get("inference_model").unwrap_or(target),
            "messages":row["input"],"temperature":spec["temperature"],"max_tokens":spec["max_tokens"]});
        if let Some(tools) = row["record"].get("tools").filter(|v| v.is_array()) {
            body["tools"] = tools.clone();
        }
        match self.complete(spec, body, false).await {
            Ok((output, prompt, completion)) => {
                row["output"] = json!(output);
                row["prompt_tokens"] = json!(prompt);
                row["completion_tokens"] = json!(completion);
            }
            Err(error) => row["error"] = json!(error),
        }
    }

    async fn validator(&self, name: &str, response: &str, reference: Option<&str>) -> Result<f64> {
        let stripped = if reference.is_some_and(|s| s.contains("<think>")) {
            response
        } else {
            strip_think(response)
        };
        let check = match name {
            "non_empty" => !response.trim().is_empty(),
            "json" => serde_json::from_str::<Value>(strip_think(response)).is_ok(),
            "exact_match" => reference.is_some_and(|want| stripped.trim() == want.trim()),
            _ => {
                // Only this line-oriented subprocess needs serialization. Model and
                // judge HTTP requests share the connection pool and can overlap.
                let mut python = self.python.lock().await;
                if python.is_none() {
                    *python = Some(Graders::start().await.map_err(|_| Problem::internal())?);
                }
                let call = python.as_mut().unwrap().evaluate(name, stripped, reference);
                return tokio::time::timeout(Duration::from_secs(10), call)
                    .await
                    .ok()
                    .flatten()
                    .ok_or_else(Problem::internal);
            }
        };
        Ok(if check { 1. } else { 0. })
    }

    pub async fn score(
        &self,
        spec: &Value,
        row: &mut Value,
        reference: Option<&str>,
    ) -> Result<()> {
        if !row["error"].is_null() {
            return Ok(());
        }
        let mut scores = json!({});
        let mut tokens = json!({});
        let mut errors = Vec::new();
        for item in array(&spec["rubric"]) {
            let name = text(item, "name");
            let output = text(row, "output");
            let kind = text(item, "kind");
            if spec["mode"] == "env" && kind != "judge" {
                continue;
            }
            let value = match kind {
                "code" => continue,
                "validator" => {
                    self.validator(text(item, "validator"), output, reference)
                        .await?
                }
                "regex" => {
                    if self.patterns[name].is_match(&output.chars().take(16384).collect::<String>())
                    {
                        1.
                    } else {
                        0.
                    }
                }
                "judge" => {
                    let model = text(item, "model");
                    let target = &spec["judge_targets"][model];
                    let request = json!({"model":target["inference_model"],"messages":judge_messages(item,row,reference,target),
                        "temperature":0,"max_tokens":256});
                    let result = match self.complete(spec, request, true).await {
                        Ok((reply, p, c)) => {
                            tokens[model] = json!(tokens[model].as_u64().unwrap_or(0) + p + c);
                            score_reply(&reply).ok_or("Invalid judge score")
                        }
                        Err(e) => Err(e),
                    };
                    match result {
                        Ok(score) => score,
                        Err(e) => {
                            errors.push(format!("judge '{name}': {e}"));
                            if spec["mode"] == "score" {
                                continue;
                            }
                            0.
                        }
                    }
                }
                _ => return Err(Problem::invalid("Unknown rubric kind.")),
            };
            scores[name] = json!(value);
        }
        if !errors.is_empty() {
            row["error"] = json!(errors.join("; "));
        }
        row["scores"] = scores;
        row["judge_tokens"] = tokens;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn judge_filters_unsupported_media_and_preserves_tool_calls() {
        let image = json!({"type":"image_url","image_url":{"url":"fixture"}});
        let row = json!({"input":[{"role":"user","content":[{"type":"text","text":"Look"},image,
            {"type":"input_audio","input_audio":{}}]}],
            "trajectory":{"messages":[{"role":"assistant","content":"reply","tool_calls":[{"id":"call1"}]}]}});
        let messages = judge_messages(
            &json!({"prompt":"Be precise"}),
            &row,
            Some("gold"),
            &json!({"modalities":["image"]}),
        );
        let parts = messages[1]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[1], image);
        for fragment in ["Be precise", "Look", "reply", "call1", "gold"] {
            assert!(parts[0]["text"].as_str().unwrap().contains(fragment));
        }
        let text_only = judge_messages(&Value::Null, &row, None, &Value::Null);
        assert!(text_only[1]["content"].is_string());
        let long = truncated(&format!("first{}last", "日".repeat(20000)));
        assert!(
            long.starts_with("first") && long.ends_with("last") && long.contains("[truncated]")
        );
    }

    #[test]
    fn scores_ignore_reasoning_and_malformed_replies() {
        let reply = "<think>0.1</think> <think>0.2</think> ```json\n{\"score\":0.7}\n```";
        assert_eq!(score_reply(strip_think(reply)), Some(0.7));
        assert_eq!(score_reply("1.2"), Some(1.0));
        assert_eq!(score_reply("-0.8"), Some(0.0));
        for invalid in ["NaN", "inf", "not a number", r#"{"score":"1"}"#] {
            assert!(score_reply(invalid).is_none());
        }
    }
}
