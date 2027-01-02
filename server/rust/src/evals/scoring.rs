use super::{text, Result};
use crate::Problem;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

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

// Shared gateways and equivalent base URLs share a quota. A dedicated
// judge can still finish grading an accepted generation during the drain.
pub(super) fn separate_judge() -> bool {
    let target = |judge| {
        let base = endpoint(judge)?;
        reqwest::Url::parse(&format!("{}/chat/completions", base.trim_end_matches('/'))).ok()
    };
    matches!((target(false), target(true)), (Some(a), Some(b)) if a != b)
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
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
};

struct Graders {
    _directory: tempfile::TempDir,
    _process: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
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
                .arg("--ready")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .kill_on_drop(true)
                .spawn()
        };
        let process = if std::env::var_os("GRAD_TRAINER_PYTHON").is_some() {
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
        // The managed launcher may need to download Python on first use.
        // Start the per-row deadline only after the interpreter is ready.
        let mut grader = Self::from_process(directory, process);
        let mut ready = String::new();
        tokio::time::timeout(
            Duration::from_secs(180),
            grader.output.read_line(&mut ready),
        )
        .await??;
        if !matches!(ready.as_str(), "ready\n" | "ready\r\n") {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        Ok(grader)
    }

    fn from_process(directory: tempfile::TempDir, mut process: Child) -> Self {
        Self {
            _directory: directory,
            input: process.stdin.take().unwrap(),
            output: BufReader::new(process.stdout.take().unwrap()),
            _process: process,
        }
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
    ) -> std::io::Result<Option<f64>> {
        let request = format!("{}\n", json!([validator, output, reference]));
        self.input.write_all(request.as_bytes()).await?;
        let mut line = String::new();
        self.output.read_line(&mut line).await?;
        if !line.ends_with('\n') {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        // A JSON null reports a single failed check. Anything else outside
        // the score range is a protocol failure and invalidates the process.
        let score: Option<f64> = serde_json::from_str(&line)?;
        if score.is_some_and(|n| !(0.0..=1.0).contains(&n)) {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        Ok(score)
    }
}

pub(super) struct Scorers {
    http: reqwest::Client,
    capacity_wait: Duration,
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

// A task-specific rejection is a result. An outage says nothing about
// the response and must never become a stored evaluation cell.
enum InferenceFailure {
    Outage,
    Unavailable(Problem),
    Rejected(&'static str),
}

pub(super) fn capacity_expired(problem: &Problem) -> bool {
    problem.code() == "capacity_unavailable"
}

pub(super) fn retry_message(problem: &Problem) -> &'static str {
    if problem.code() == "rate_limited" {
        "Evaluation endpoint rate limited"
    } else if problem.status == axum::http::StatusCode::SERVICE_UNAVAILABLE {
        "Evaluation service unavailable"
    } else {
        "Evaluation worker could not finish this attempt"
    }
}

pub(super) fn capacity_message(problem: &Problem, wait: Duration) -> String {
    format!(
        "{} for {} s: evaluation capacity wait expired.",
        problem.code(),
        wait.as_secs()
    )
}

pub(super) fn capacity_timeout(reason: &'static str) -> Problem {
    // Both timeouts stop the batch. A rate limit remains retryable on a new lease.
    let status = if reason == "rate_limited" {
        axum::http::StatusCode::SERVICE_UNAVAILABLE
    } else {
        axum::http::StatusCode::TOO_MANY_REQUESTS
    };
    Problem::new(
        status,
        reason,
        "Evaluation capacity wait expired",
        "The endpoint did not have capacity for this evaluation.",
    )
}

const HTTP_RETRY_LIMIT: Duration = Duration::from_secs(120);

// Preserve the provider's instructions when another lease must retry the call.
#[derive(Clone, Copy)]
struct Retry {
    rate_limited: bool,
    after: Option<Duration>,
}

impl Retry {
    fn handoff(self) -> InferenceFailure {
        let (error, limit) = if self.rate_limited {
            (capacity_timeout("rate_limited"), 86_400)
        } else {
            (inference_outage(), HTTP_RETRY_LIMIT.as_secs())
        };
        InferenceFailure::Unavailable(error.retry_after(self.after.map(|d| d.as_secs().min(limit))))
    }
}

// A drain may allow a first judgment for an accepted generation while
// prohibiting retries. The batch bounds how long sent requests can drain.
#[derive(Clone, Copy)]
pub(super) struct Admission<'a> {
    pub start: &'a CancellationToken,
    pub retry: &'a CancellationToken,
}

impl<'a> Admission<'a> {
    pub fn new(token: &'a CancellationToken) -> Self {
        Self {
            start: token,
            retry: token,
        }
    }

    async fn backoff(
        self,
        delay: Duration,
        retry: Retry,
    ) -> std::result::Result<(), InferenceFailure> {
        let started = tokio::time::Instant::now();
        tokio::select! {
            biased;
            _ = self.start.cancelled() => (),
            _ = self.retry.cancelled() => (),
            _ = tokio::time::sleep(delay) => return Ok(()),
        }
        // Do not restart the entire backoff when a drain interrupts it.
        let elapsed = Duration::from_secs(started.elapsed().as_secs());
        Err(Retry {
            after: retry.after.map(|d| d.saturating_sub(elapsed)),
            ..retry
        }
        .handoff())
    }
}

fn retry_delay(value: &str, now: std::time::SystemTime) -> Option<Duration> {
    let seconds = if let Ok(seconds) = value.parse::<u64>() {
        seconds
    } else {
        let reset = httpdate::parse_http_date(value).ok()?;
        let delay = reset.duration_since(now).ok()?;
        // Never hand a lease back before a future reset time.
        delay.as_secs() + u64::from(delay.subsec_nanos() != 0)
    };
    // Clock skew and zero hints must not disable exponential backoff.
    (seconds > 0).then(|| Duration::from_secs(seconds))
}

// Reserve one final probe for local backoff and oversized cold-pool estimates.
// Respect a cold pool's explicit hint up to five minutes, even if it leaves
// no time for another request. Longer estimates use our bounded probe policy.
fn capacity_delay(backoff: Duration, retry: Option<Duration>, left: Duration) -> Option<Duration> {
    let minimum = Duration::from_millis(100);
    let cap = Duration::from_secs(300);
    let delay = match retry {
        Some(hint) if hint <= cap => hint,
        _ => retry
            .unwrap_or(backoff)
            .min(cap)
            .min(left.saturating_sub(minimum)),
    }
    .max(minimum);
    (delay < left).then_some(delay)
}

// A cold pool can return either a gateway problem or an OpenAI error envelope.
// Do not retain or propagate untrusted endpoint error text.
async fn capacity_error(mut reply: reqwest::Response) -> Option<&'static str> {
    match reply.status().as_u16() {
        429 => Some("rate_limited"),
        503 => {
            let mut bytes = Vec::new();
            while let Ok(Some(chunk)) = reply.chunk().await {
                let length = chunk.len().min(16_384 - bytes.len());
                bytes.extend_from_slice(&chunk[..length]);
                if bytes.len() == 16_384 {
                    break;
                }
            }
            let problem = serde_json::from_slice::<Value>(&bytes).ok()?;
            (problem["code"] == "capacity_unavailable"
                || problem["error"]["code"] == "capacity_unavailable"
                || problem["error"]["type"] == "capacity_unavailable")
                .then_some("capacity_unavailable")
        }
        _ => None,
    }
}

pub(super) fn inference_outage() -> Problem {
    Problem::new(
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        "inference_unavailable",
        "Inference unavailable",
        "The evaluation endpoint is temporarily unavailable.",
    )
}

async fn decode_completion(
    mut reply: reqwest::Response,
) -> std::result::Result<(String, u64, u64), InferenceFailure> {
    use InferenceFailure::{Outage, Rejected};
    let mut bytes = Vec::new();
    while let Some(chunk) = reply.chunk().await.map_err(|_| Outage)? {
        if bytes.len() + chunk.len() > 8 * 1024 * 1024 {
            return Err(Rejected("Inference response too large"));
        }
        bytes.extend_from_slice(&chunk);
    }
    let data: Value =
        serde_json::from_slice(&bytes).map_err(|_| Rejected("Malformed inference response"))?;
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
        .ok_or(Rejected("Missing chat completion"))?;
    Ok((
        answer,
        data["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
        data["usage"]["completion_tokens"].as_u64().unwrap_or(0),
    ))
}

fn generation_request(spec: &Value, row: &Value) -> Value {
    let target = &spec["model_targets"][text(row, "model")];
    let mut body = json!({"model":target.get("inference_model").unwrap_or(target),
            "messages":row["input"],"temperature":spec["temperature"],"max_tokens":spec["max_tokens"]});
    let record = &row["record"];
    if let Some(tools) = record["tools"]
        .as_array()
        .or_else(|| record["input"]["tools"].as_array())
    {
        body["tools"] = json!(tools);
    }
    body
}

impl Scorers {
    pub fn new(rubric: &[Value], capacity_wait: Duration) -> Result<Self> {
        let http = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|_| Problem::internal())?;
        let mut patterns = BTreeMap::new();
        for item in rubric.iter().filter(|i| i["kind"] == "regex") {
            patterns.insert(text(item, "name").to_owned(), compile(item)?);
        }
        Ok(Self {
            http,
            capacity_wait,
            patterns,
            python: Default::default(),
        })
    }

    async fn complete(
        &self,
        spec: &Value,
        body: Value,
        judge: bool,
        admission: Admission<'_>,
    ) -> std::result::Result<(String, u64, u64), InferenceFailure> {
        use InferenceFailure::{Outage, Rejected};
        let url = endpoint(judge).ok_or(Outage)?;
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
            return Err(Outage);
        }
        let attempts = if cloud { 6 } else { 3 };
        let mut attempt = 0;
        let mut backoff = Duration::from_secs(2);
        let mut deadline = None;
        let mut last_capacity = None;
        loop {
            let mut request = self
                .http
                .post(format!("{}/chat/completions", url.trim_end_matches('/')))
                .json(&body);
            if cloud {
                request = request
                    .header("X-Gradiated-Workspace", text(spec, "workspace_id"))
                    .header("X-Gradiated-Source", "eval")
                    .header("X-Gradiated-Eval-Id", text(spec, "id"));
            }
            if let Some(key) = &key {
                request = request.bearer_auth(key);
            }
            if admission.start.is_cancelled()
                || ((attempt > 0 || deadline.is_some()) && admission.retry.is_cancelled())
            {
                return Err(Outage);
            }
            // The window limits when a retry can start. Non-streaming
            // providers may withhold headers until the whole answer is ready.
            if deadline.is_some_and(|end| tokio::time::Instant::now() >= end) {
                return Err(match last_capacity {
                    Some(reason) => InferenceFailure::Unavailable(capacity_timeout(reason)),
                    None => Outage,
                });
            }
            let reply = request
                .timeout(Duration::from_secs(if cloud { 120 } else { 90 }))
                .send()
                .await;
            let after = reply
                .as_ref()
                .ok()
                .and_then(|r| r.headers().get(reqwest::header::RETRY_AFTER))
                .and_then(|h| h.to_str().ok())
                .and_then(|s| retry_delay(s, std::time::SystemTime::now()));
            let retry = Retry {
                rate_limited: reply.as_ref().is_ok_and(|r| r.status().as_u16() == 429),
                after,
            };
            if let Ok(response) = reply {
                if response.status().is_success() {
                    // A reset while reading a response is as retryable as
                    // one while connecting to the endpoint.
                    match decode_completion(response).await {
                        Err(Outage) => (),
                        result => return result,
                    }
                } else if !matches!(
                    response.status().as_u16(),
                    408 | 425 | 429 | 500 | 502 | 503 | 504
                ) {
                    return Err(Rejected("Inference request rejected"));
                } else if let Some(reason) = capacity_error(response).await {
                    let now = tokio::time::Instant::now();
                    let end = deadline.unwrap_or(now + self.capacity_wait);
                    let left = end.saturating_duration_since(now);
                    let rate_limited = retry.rate_limited;
                    // The five-minute cap on cold-pool estimates never applies to quota resets.
                    // Give the worker other work if this lease cannot wait that long.
                    if rate_limited {
                        // Zero disables cold-pool waiting, but ordinary HTTP retries
                        // can still honor a short Retry-After within this lease.
                        let defer = |hint: &Duration| {
                            if self.capacity_wait.is_zero() {
                                *hint > HTTP_RETRY_LIMIT || attempt + 1 == attempts
                            } else {
                                *hint >= left
                            }
                        };
                        if after.as_ref().is_some_and(defer) {
                            return Err(retry.handoff());
                        }
                    }
                    if !rate_limited || !self.capacity_wait.is_zero() {
                        deadline = Some(end);
                        last_capacity = Some(reason);
                        let delay = if rate_limited && after.is_some() {
                            after
                                .map(|d| d.max(Duration::from_millis(100)))
                                .filter(|d| *d < left)
                        } else {
                            capacity_delay(backoff, after, left)
                        };
                        if let Some(delay) = delay {
                            admission.backoff(delay, retry).await?;
                            backoff = (backoff * 2).min(Duration::from_secs(30));
                            continue;
                        }
                        admission.backoff(left, retry).await?;
                        return Err(InferenceFailure::Unavailable(capacity_timeout(reason)));
                    }
                }
            }
            // A reset or generic 5xx supersedes an earlier cold-pool
            // response. Exhausting HTTP retries never proves a pool is cold.
            last_capacity = None;
            attempt += 1;
            if attempt == attempts {
                return Err(retry.handoff());
            }
            let base = if cloud { 1000 } else { 200 };
            let delay = after.unwrap_or_else(|| Duration::from_millis(base << (attempt - 1)));
            let delay = delay.min(HTTP_RETRY_LIMIT);
            if deadline.is_some_and(|end| tokio::time::Instant::now() + delay >= end) {
                return Err(retry.handoff());
            }
            admission.backoff(delay, retry).await?;
        }
    }

    pub async fn generate(
        &self,
        spec: &Value,
        row: &mut Value,
        admission: &CancellationToken,
    ) -> Result<()> {
        let body = generation_request(spec, row);
        match self
            .complete(spec, body, false, Admission::new(admission))
            .await
        {
            Ok((output, prompt, completion)) => {
                row["output"] = json!(output);
                row["prompt_tokens"] = json!(prompt);
                row["completion_tokens"] = json!(completion);
            }
            Err(InferenceFailure::Rejected(error)) => row["error"] = json!(error),
            Err(InferenceFailure::Unavailable(error)) => return Err(error),
            Err(InferenceFailure::Outage) => return Err(inference_outage()),
        }
        Ok(())
    }

    async fn python_score(
        &self,
        name: &str,
        response: &str,
        reference: Option<&str>,
        timeout: Duration,
    ) -> Result<f64> {
        // Keep the process out of the cache until a complete reply arrives.
        // On cancellation, timeout or protocol failure, kill_on_drop discards
        // the outstanding request so its reply cannot score a later row.
        let mut slot = self.python.lock().await;
        let mut grader = match slot.take() {
            Some(grader) => grader,
            None => Graders::start().await.map_err(|_| Problem::internal())?,
        };
        let score = tokio::time::timeout(timeout, grader.evaluate(name, response, reference))
            .await
            .map_err(|_| Problem::internal())?
            .map_err(|_| Problem::internal())?;
        *slot = Some(grader);
        score.ok_or_else(Problem::internal)
    }

    async fn validator(&self, name: &str, response: &str, reference: Option<&str>) -> Result<f64> {
        // The Python choice and numeric graders handle both complete and
        // prompt-opened traces. Stripping twice can cut into the answer.
        let stripped = if matches!(name, "choice" | "math_equivalence" | "final_number")
            || reference.is_some_and(|s| s.contains("<think>"))
        {
            response
        } else {
            strip_think(response)
        };
        let check = match name {
            "non_empty" => !response.trim().is_empty(),
            "json" => serde_json::from_str::<Value>(strip_think(response)).is_ok(),
            "json_fenced" => is_valid_json_fenced(strip_think(response)),
            "exact_match" => reference.is_some_and(|want| stripped.trim() == want.trim()),
            _ => {
                return self
                    .python_score(name, stripped, reference, Duration::from_secs(10))
                    .await;
            }
        };
        Ok(if check { 1. } else { 0. })
    }

    pub async fn score(
        &self,
        spec: &Value,
        row: &mut Value,
        reference: Option<&str>,
        admission: Admission<'_>,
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
                    let result = match self.complete(spec, request, true, admission).await {
                        Ok((reply, p, c)) => {
                            tokens[model] = json!(tokens[model].as_u64().unwrap_or(0) + p + c);
                            score_reply(&reply).ok_or("Invalid judge score")
                        }
                        Err(InferenceFailure::Rejected(e)) => Err(e),
                        Err(InferenceFailure::Unavailable(error)) => {
                            admission.start.cancel();
                            return Err(error);
                        }
                        Err(InferenceFailure::Outage) => {
                            if !admission.retry.is_cancelled() {
                                admission.start.cancel();
                            }
                            return Err(inference_outage());
                        }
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

fn is_valid_json_fenced(raw: &str) -> bool {
    let text = raw.trim();
    if text.is_empty() {
        return false;
    }
    let candidate = if let Some(rest) = text.strip_prefix("```") {
        let Some(nl_pos) = rest.find('\n') else {
            return false;
        };
        let lang = rest[..nl_pos]
            .strip_suffix('\r')
            .unwrap_or(&rest[..nl_pos])
            .trim_matches([' ', '\t']);
        if !lang.is_empty() && !lang.eq_ignore_ascii_case("json") {
            return false;
        }
        // A second fence or trailing prose makes the body invalid JSON, so no extra fence check is
        // needed, and backticks inside JSON strings stay allowed.
        let Some(body) = rest[nl_pos + 1..].strip_suffix("```") else {
            return false;
        };
        if !body.trim_end_matches([' ', '\t']).ends_with('\n') {
            return false;
        }
        body.trim()
    } else {
        text
    };
    serde_json::from_str::<Value>(candidate).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_drain_preserves_the_shared_judges_quota_reset() {
        let start = CancellationToken::new();
        let retry = CancellationToken::new();
        let admission = Admission {
            start: &start,
            retry: &retry,
        };
        let result = tokio::time::timeout(Duration::from_secs(1), async {
            tokio::join!(
                admission.backoff(
                    Duration::from_secs(60),
                    Retry {
                        rate_limited: true,
                        after: Some(Duration::from_secs(60))
                    }
                ),
                async { retry.cancel() }
            )
            .0
        })
        .await
        .unwrap();
        let Err(InferenceFailure::Unavailable(error)) = result else {
            panic!("lost rate limit")
        };
        assert_eq!(error.code(), "rate_limited");
        assert_eq!(error.retry_after_seconds(), Some(60));
        assert!(!start.is_cancelled());
    }

    #[test]
    fn retry_after_accepts_seconds_and_http_dates() {
        use std::time::SystemTime;
        let reset = SystemTime::UNIX_EPOCH + Duration::from_secs(1_800_000_000);
        let date = httpdate::fmt_http_date(reset);
        let now = reset - Duration::from_millis(19_500);
        assert_eq!(retry_delay(&date, now), Some(Duration::from_secs(20)));
        assert_eq!(retry_delay(&date, reset), None);
        assert_eq!(retry_delay(&date, reset + Duration::from_secs(2)), None);
        assert_eq!(retry_delay("0", now), None);
        assert_eq!(retry_delay("20", now), Some(Duration::from_secs(20)));
        assert_eq!(retry_delay("unknown", now), None);
    }

    #[test]
    fn backoff_leaves_one_final_probe_but_respects_retry_after() {
        let backoff = Duration::from_secs(8);
        let left = Duration::from_secs(4);
        let delay = capacity_delay(backoff, None, left).unwrap();
        assert!(delay > Duration::from_secs(2) && delay < left);
        assert_eq!(capacity_delay(backoff, None, left - delay), None);
        assert_eq!(capacity_delay(backoff, Some(left), left), None);
        assert_eq!(capacity_delay(backoff, Some(backoff), left), None);
        assert_eq!(capacity_delay(backoff, None, Duration::ZERO), None);
        let long = Some(Duration::from_secs(900));
        let probe = capacity_delay(backoff, long, left).unwrap();
        assert_eq!(probe, left - Duration::from_millis(100));
        assert_eq!(
            capacity_delay(backoff, None, Duration::from_secs(4)),
            Some(Duration::from_millis(3900))
        );
        assert_eq!(capacity_delay(backoff, long, left - probe), None);
        assert_eq!(
            capacity_delay(
                backoff,
                Some(Duration::from_secs(900)),
                Duration::from_secs(720)
            ),
            Some(Duration::from_secs(300))
        );
    }

    #[tokio::test]
    async fn graders_consume_the_reasoning_prefix_once() {
        let scorers = Scorers::new(&[], Duration::ZERO).unwrap();
        for (name, output, reference, expected) in [
            ("choice", "Answer: B\n</think>\n\nAnswer: C", "C", 1.),
            ("choice", "Answer: B\n</think>\n\nAnswer: C", "B", 0.),
            ("final_number", "42\n</think>\n", "42", 0.),
            ("math_equivalence", "\\boxed{7}\n</think>\n4", "4", 1.),
            ("choice", "Answer: A ...</think> Answer: B", "B", 0.),
            (
                "choice",
                "B. Note the </think> tag closes reasoning.",
                "B",
                1.,
            ),
            ("choice", "<think>Answer: B", "B", 0.),
            (
                "math_equivalence",
                r"\boxed{4}. The tag </think> closes reasoning.",
                "4",
                1.,
            ),
            ("choice", "Answer: B</think>C", "work</think>C", 1.),
            ("choice", "Answer: C</think>B", "work</think>C", 0.),
            (
                "math_equivalence",
                r"<think>work</think>\boxed{4}. The tag </think> closes reasoning.",
                "4",
                1.,
            ),
        ] {
            assert_eq!(
                scorers
                    .validator(name, output, Some(reference))
                    .await
                    .unwrap(),
                expected
            );
        }
    }

    #[tokio::test]
    async fn grader_reports_a_bad_row_and_keeps_the_next_reply_aligned() {
        let scorers = Scorers::new(&[], Duration::ZERO).unwrap();
        assert!(scorers.validator("unknown", "bad row", None).await.is_err());
        let pid = scorers.python.lock().await.as_ref().unwrap()._process.id();
        assert_eq!(
            scorers
                .validator("final_number", "42", Some("42"))
                .await
                .unwrap(),
            1.
        );
        assert_eq!(
            scorers
                .validator("choice", "Answer: B", Some("A"))
                .await
                .unwrap(),
            0.
        );
        assert_eq!(
            scorers.python.lock().await.as_ref().unwrap()._process.id(),
            pid
        );
    }

    #[tokio::test]
    async fn a_broken_grader_cannot_score_later_rows() {
        let scorers = Scorers::new(&[], Duration::ZERO).unwrap();
        for (script, timeout) in [
            (
                "import time; input(); time.sleep(2); print(0)",
                Duration::from_millis(50),
            ),
            ("input()", Duration::from_secs(5)),
            ("input(); print('1', end='')", Duration::from_secs(5)),
            ("input(); print('malformed')", Duration::from_secs(5)),
            ("input(); print('1.5')", Duration::from_secs(5)),
            ("", Duration::from_secs(5)),
        ] {
            let process = Command::new("python3")
                .args(["-I", "-S", "-c", script])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .unwrap();
            let mut grader = Graders::from_process(tempfile::tempdir().unwrap(), process);
            if script.is_empty() {
                // A definite write failure, distinct from EOF after a successful write.
                grader._process.wait().await.unwrap();
            }
            *scorers.python.lock().await = Some(grader);
            assert!(
                scorers
                    .python_score("final_number", "3", Some("2"), timeout)
                    .await
                    .is_err(),
                "{script}"
            );
            assert!(scorers.python.lock().await.is_none());
            assert_eq!(
                scorers
                    .validator("final_number", "4", Some("4"))
                    .await
                    .unwrap(),
                1.
            );
        }
    }

    #[test]
    fn replay_uses_nested_tools_unless_the_record_overrides_them() {
        let spec = json!({"model_targets":{"m":{"inference_model":"served"}}});
        let mut row = json!({"model":"m","record":{"input":{"tools":[{"name":"lookup"}]}}});
        let body = generation_request(&spec, &row);
        assert_eq!(body["model"], "served");
        assert_eq!(body["tools"], row["record"]["input"]["tools"]);
        row["record"]["tools"] = json!([]);
        assert_eq!(generation_request(&spec, &row)["tools"], json!([]));
        row["record"] = json!({});
        assert!(generation_request(&spec, &row).get("tools").is_none());
    }

    #[test]
    fn judge_requests_match_the_development_service() {
        let cases: Vec<Value> = serde_json::from_str(include_str!(
            "../../../../tests/fixtures/wire/judge-prompts.json"
        ))
        .unwrap();
        let item = json!({"prompt": "Is it right?"});
        let row = json!({"input":[{"role":"user","content":"Reset my password"}],"output":"Open"});
        for case in cases {
            assert_eq!(
                judge_messages(&item, &row, case["reference"].as_str(), &json!({})),
                case["messages"]
            );
        }
    }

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

    #[test]
    fn json_fenced_validator_accepts_plain_or_single_json_fence_only() {
        for ok in [
            r#"{"a": 1}"#,
            "  [1, 2, 3]  ",
            "\u{a0}<think>x</think>\n```json\n1e308\n  ```",
            "```json\n{\"a\": 1}\n```",
            "```JSON\n{\"a\": 1}\n```",
            "```\n{\"a\": 1}\n```",
            "```  json  \r\n{\"a\": 1}\r\n```",
            "```json\n{\"snippet\": \"```py\\nprint(1)\\n```\"}\n```",
            "<think>plan</think>\n```json\n{\"a\": 1}\n```",
        ] {
            assert!(
                is_valid_json_fenced(strip_think(ok)),
                "expected valid: {ok:?}"
            );
        }
        let duplicate = format!(r#"{{"x":{}0{},"x":0}}"#, "[".repeat(127), "]".repeat(127));
        for bad in [
            duplicate.as_str(),
            "```json\n{} ```",
            r#"{"amount":1e309}"#,
            "\u{1c}{}",
            "<think>x</think>\u{1c}{}",
            r#""\ud800""#,
            r#"{"\ud800":0}"#,
            "Here is JSON:\n```json\n{\"a\": 1}\n```",
            "```json\n{\"a\": 1}\n```\nDone.",
            "```json\n{\"a\": 1}\n```\n```json\n{\"b\": 2}\n```",
            "```json\n{\"a\": 1}",
            "```python\n{\"a\": 1}\n```",
            "```json\n{bad}\n```",
            "```\u{a0}json\n{\"a\": 1}\n```",
            "{\"score\": NaN}",
            "   ",
        ] {
            assert!(
                !is_valid_json_fenced(strip_think(bad)),
                "expected invalid: {bad:?}"
            );
        }
        // Match Python's 127-level container depth cap against serde_json's default remaining_depth=128.
        let arr_127 = format!("```json\n{}0{}\n```", "[".repeat(127), "]".repeat(127));
        let arr_128 = format!("```json\n{}0{}\n```", "[".repeat(128), "]".repeat(128));
        let obj_127 = format!(
            "```json\n{}0{}\n```",
            r#"{"a":"#.repeat(127),
            "}".repeat(127)
        );
        let obj_128 = format!(
            "```json\n{}0{}\n```",
            r#"{"a":"#.repeat(128),
            "}".repeat(128)
        );
        assert!(is_valid_json_fenced(strip_think(&arr_127)));
        assert!(!is_valid_json_fenced(strip_think(&arr_128)));
        assert!(is_valid_json_fenced(strip_think(&obj_127)));
        assert!(!is_valid_json_fenced(strip_think(&obj_128)));
    }
}
