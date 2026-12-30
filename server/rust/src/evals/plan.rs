use std::collections::BTreeSet;

use axum::http::StatusCode;
use futures_util::TryStreamExt;
use serde::Deserialize;
use serde_json::{json, Value};

use super::{array, invalid, text, Result};
use crate::{common::check_slug, AppState, Problem};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    #[serde(default = "default_name")]
    name: String,
    models: Vec<String>,
    dataset: String,
    dataset_version: Option<u64>,
    env: Option<Value>,
    gate: Option<Value>,
    baseline: Option<String>,
    baseline_eval: Option<Value>,
    samples: Option<u32>,
    temperature: Option<f64>,
    max_tokens: Option<u32>,
    limit: Option<u32>,
    rubric: Option<Vec<Value>>,
    pass_threshold: Option<f64>,
}

fn default_name() -> String {
    "eval-run".into()
}

pub(super) fn score_request(name: &str, mut body: Value) -> Result<Value> {
    if !body["rubric"].is_array()
        || body.as_object().is_none_or(|o| {
            o.keys()
                .any(|k| !matches!(k.as_str(), "rubric" | "version" | "name" | "limit"))
        })
    {
        return Err(Problem::invalid(
            "A scoring request needs a rubric and optional name, version and limit.",
        ));
    }
    let obj = body.as_object_mut().unwrap();
    if let Some(version) = obj.remove("version") {
        obj.insert("dataset_version".into(), version);
    }
    obj.entry("name").or_insert_with(|| {
        json!(format!(
            "{}-score",
            name.chars().take(58).collect::<String>()
        ))
    });
    body["dataset"] = json!(name);
    body["models"] = json!(["record"]);
    body["temperature"] = json!(0);
    body["max_tokens"] = json!(1);
    Ok(body)
}

pub(crate) fn rubric(items: &mut [Value]) -> Result<()> {
    if !(1..=32).contains(&items.len()) {
        return Err(Problem::invalid("Provide 1 to 32 rubric items."));
    }
    let mut names = BTreeSet::new();
    for item in items {
        let name = text(item, "name");
        if !(1..=80).contains(&name.len())
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b))
        {
            return Err(Problem::invalid("Invalid rubric item name."));
        }
        if !names.insert(name.to_owned()) {
            return Err(invalid(
                "duplicate_scorer",
                "Rubric item names must be unique.",
            ));
        }
        let fields = item.as_object_mut().unwrap();
        if fields.keys().any(|k| {
            !matches!(
                k.as_str(),
                "name"
                    | "kind"
                    | "weight"
                    | "validator"
                    | "model"
                    | "prompt"
                    | "runtime"
                    | "flags"
                    | "pattern"
            )
        }) {
            return Err(Problem::invalid("Unexpected rubric item field."));
        }
        fields.entry("weight").or_insert(json!(1));
        if item["weight"].as_f64().is_none_or(|n| n <= 0.)
            || item.get("runtime").is_some_and(|v| v != "local")
            || text(item, "prompt").chars().count() > 8000
        {
            return Err(Problem::invalid(
                "Invalid rubric item weight, prompt or runtime.",
            ));
        }
        match text(item, "kind") {
            "validator"
                if matches!(
                    text(item, "validator"),
                    "json"
                        | "json_fenced"
                        | "non_empty"
                        | "exact_match"
                        | "final_number"
                        | "choice"
                        | "math_equivalence"
                        | "ifeval"
                ) => {}
            "regex" => {
                super::scoring::compile(item)?;
            }
            "judge" => {
                if text(item, "model").trim().is_empty() {
                    return Err(Problem::invalid(format!(
                        "Judge rubric item '{}' requires a model.",
                        text(item, "name")
                    )));
                }
            }
            "code" => {}
            _ => {
                return Err(Problem::invalid(
                    "Invalid rubric item. Specify a valid validator, regex, code scorer or judge.",
                ))
            }
        }
    }
    Ok(())
}

pub(super) struct Task {
    pub id: String,
    pub prompt: Vec<Value>,
    pub answer: Option<String>,
    expected: Option<String>,
}

fn generation_tool_tokens(row: &Value) -> usize {
    row["tools"]
        .as_array()
        .or_else(|| row["input"]["tools"].as_array())
        .filter(|tools| !tools.is_empty())
        .map_or(0, |tools| {
            Value::Array(tools.clone())
                .to_string()
                .encode_utf16()
                .count()
                .div_ceil(4)
        })
}

fn content(m: &Value) -> String {
    m["content"].as_str().map_or_else(
        || {
            array(&m["content"])
                .iter()
                .filter_map(|p| p["text"].as_str())
                .collect()
        },
        str::to_owned,
    )
}

pub(super) fn task(row: &Value, index: usize) -> Option<Task> {
    let id = row["id"]
        .as_str()
        .map_or_else(|| format!("task_{}", index + 1), str::to_owned);
    let input = array(&row["input"]["messages"]);
    let (prompt, answer) = if !input.is_empty() {
        (
            input.to_vec(),
            array(&row["output"]["turns"])
                .iter()
                .rev()
                .find(|m| m["role"] == "assistant")
                .map(content),
        )
    } else if let Some(raw) = row.get("prompt") {
        let prompt = if let Some(s) = raw.as_str() {
            vec![json!({"role":"user","content":s})]
        } else {
            array(raw).to_vec()
        };
        let answer = match &row["completion"] {
            Value::String(s) => Some(s.clone()),
            Value::Array(turns) => Some(turns.iter().map(content).collect()),
            _ => None,
        };
        (prompt, answer)
    } else {
        let messages = array(&row["messages"]);
        let index = messages.iter().rposition(|m| m["role"] == "assistant");
        let prompt = &messages[..index.unwrap_or(messages.len())];
        if !prompt.iter().any(|m| m["role"] == "user") {
            return None;
        }
        (prompt.to_vec(), index.map(|i| content(&messages[i])))
    };
    if prompt.is_empty() {
        return None;
    }
    let target = &row["expected_output"];
    let expected = target
        .as_str()
        .or_else(|| target["content"].as_str())
        .or_else(|| target["label"].as_str())
        .map(str::to_owned);
    Some(Task {
        id,
        prompt,
        answer,
        expected,
    })
}

impl Task {
    // A generation can be graded against the dataset completion. In a score
    // job that same completion is the candidate and cannot be its own answer key.
    pub(super) fn reference(&self, score: bool) -> Option<&str> {
        if score {
            self.expected.as_deref()
        } else {
            self.expected.as_deref().or(self.answer.as_deref())
        }
    }
}

pub(super) fn already_scored(row: &Value, rubric: &[Value]) -> bool {
    rubric
        .iter()
        .all(|item| row["scores"].get(text(item, "name")).is_some())
}

async fn target(
    state: &AppState,
    ws: &str,
    name: &str,
    judge: bool,
    prices: &crate::billing::Prices,
) -> Result<(Value, String)> {
    let id = name.trim().to_lowercase();
    let mut catalog = state.models.iter().find(|m| m["id"] == id).cloned();
    let mut serving = id.clone();
    if judge {
        let judges = std::env::var("GRAD_JUDGE_MODELS_JSON")
            .ok()
            .and_then(|v| serde_json::from_str::<Vec<Value>>(&v).ok())
            .unwrap_or_default();
        if let Some(model) = judges.into_iter().find(|m| m["id"] == id) {
            catalog = Some(model);
        }
    }
    if judge && !name.contains('@') && prices.usd("inference", &id).is_some() {
        catalog.get_or_insert_with(|| json!({"id":id}));
    }
    let mut artifact_id = None;
    if catalog.is_none() && name.contains('@') {
        if let Some(artifact) = state.store.artifact(ws, name).await? {
            if !matches!(
                text(&artifact, "format"),
                "peft_lora" | "merged_safetensors"
            ) {
                return Err(invalid(
                    "artifact_not_servable",
                    "This artifact cannot serve chat completions.",
                ));
            }
            serving = text(&artifact, "id").to_owned();
            artifact_id = Some(serving.clone());
            catalog = state
                .models
                .iter()
                .find(|m| m["id"] == artifact["base_model"])
                .cloned();
        }
    }
    let model = catalog.ok_or_else(|| {
        invalid(
            if judge {
                "unknown_judge_model"
            } else {
                "unknown_model"
            },
            format!("Unknown evaluation model '{name}'."),
        )
    })?;
    let price = if prices.version().is_some() {
        let base = text(&model, "id");
        let value = prices.usd("inference", base).or_else(|| {
            if !judge || artifact_id.is_some() {
                prices.usd("train", base)
            } else {
                None
            }
        });
        json!(value.ok_or_else(|| invalid(
            if judge {
                "unknown_judge_model"
            } else {
                "unknown_model"
            },
            "This evaluation model has no Cloud price."
        ))?)
    } else {
        model["price_per_million_tokens_usd"].clone()
    };
    // A judge override may only supply pricing/modalities. Artifacts use
    // the base model's processor, never the artifact's serving alias.
    let revision = model["template_revision"]
        .as_str()
        .or_else(|| {
            state.models.iter().find(|m| m["id"] == model["id"])?["template_revision"].as_str()
        })
        .unwrap_or_default();
    Ok((
        json!({"inference_model":serving,"artifact_id":artifact_id,"price_per_million_tokens":price,
        "modalities":model.get("modalities").cloned().unwrap_or(json!(["text"]))}),
        revision.to_owned(),
    ))
}

// Text is shared. Only charge each judge for the modalities judge_messages
// actually forwards. Rates are per million tokens, including repeated rubrics.
#[derive(Default)]
struct Rates {
    text: f64,
    audio: f64,
    images: Vec<(String, f64)>,
}

impl Rates {
    fn add(&mut self, target: &Value, revision: String, calls: usize) {
        let price = target["price_per_million_tokens"].as_f64().unwrap_or(0.) * calls as f64;
        self.text += price;
        let modalities = array(&target["modalities"]);
        if modalities.iter().any(|m| m == "audio") {
            self.audio += price;
        }
        if modalities.iter().any(|m| m == "image") {
            self.images.push((revision, price));
        }
    }

    fn image_cost(&self, image: &grad_core::ImageEstimate) -> f64 {
        self.images
            .iter()
            .map(|(revision, price)| image.tokens(revision) as f64 * price)
            .sum()
    }
}

fn comparable(rubric: &Value) -> Vec<Value> {
    let mut items = array(rubric).to_vec();
    for item in &mut items {
        if item["kind"] == "code" {
            item["runtime"] = json!("local");
        }
        if let Some(flags) = item["flags"].as_str() {
            item["flags"] = json!(flags
                .chars()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<String>());
        }
        if let Some(model) = item["model"].as_str() {
            item["model"] = json!(model.trim().to_lowercase());
        }
    }
    items.sort_by(|a, b| text(a, "name").cmp(text(b, "name")));
    items
}

fn inference_unavailable(cloud: bool) -> Problem {
    Problem::new(
        StatusCode::SERVICE_UNAVAILABLE,
        "inference_unavailable",
        "Inference unavailable",
        if cloud {
            "Hosted inference is unavailable. Try again later or contact support with the request ID."
        } else {
            "Configure GRAD_INFERENCE_BASE_URL or GRAD_JUDGE_BASE_URL for server-side inference."
        },
    )
}

pub(crate) async fn prepare(
    state: &AppState,
    ws: &str,
    body: Value,
    score: bool,
) -> Result<(Value, Value)> {
    let mut request: Request =
        serde_json::from_value(body).map_err(|e| Problem::invalid(e.to_string()))?;
    check_slug(&request.name)?;
    check_slug(&request.dataset)?;
    let env = request.env.is_some();
    let mode = if env {
        "env"
    } else if score {
        "score"
    } else {
        "eval"
    };
    let samples = request.samples.unwrap_or(1);
    let temperature = request.temperature.unwrap_or(0.7);
    let max_tokens = request.max_tokens.unwrap_or(1024);
    if !(1..=16).contains(&request.models.len())
        || request
            .models
            .iter()
            .any(|s| s.is_empty() || s.chars().count() > 200)
        || !(1..=32).contains(&samples)
        || !(0.0..=2.0).contains(&temperature)
        || !(1..=32768).contains(&max_tokens)
        || request.limit.is_some_and(|n| !(1..=100_000).contains(&n))
        || request.dataset_version == Some(0)
        || request
            .pass_threshold
            .is_some_and(|t| !(0.0..=1.0).contains(&t))
    {
        return Err(Problem::invalid("Invalid evaluation model count, sampling parameters, limit, version or pass threshold."));
    }
    if request.models.iter().collect::<BTreeSet<_>>().len() != request.models.len() {
        return Err(invalid("duplicate_model", "Eval models must be unique."));
    }
    if request.baseline.is_some() && request.baseline_eval.is_some() {
        return Err(invalid("invalid_baseline", "Provide only one baseline."));
    }
    if let Some(config) = &mut request.env {
        crate::trainers::reasoning_effort(config)?;
        if !valid_thinking_fields(config) {
            return Err(Problem::invalid(
                "Expected thinking to be auto, on, or off and preserve_thinking to be a boolean.",
            ));
        }
        if text(config, "name").is_empty()
            || config["max_turns"]
                .as_u64()
                .is_none_or(|n| !(1..=256).contains(&n))
        {
            return Err(Problem::invalid(
                "An environment needs a name and 1 to 256 maximum turns.",
            ));
        }
        if let Some((mode, preserve)) = thinking_settings(config) {
            config["thinking"] = json!(mode);
            config["preserve_thinking"] = json!(preserve);
        }
        if request.models.iter().any(|id| {
            !id.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.:@/-".contains(&b))
        }) {
            return Err(invalid(
                "invalid_model_label",
                "Invalid environment policy label.",
            ));
        }
    }
    let hosted = state.cloud.is_some() || state.billing.enabled();
    if mode == "eval" && super::scoring::endpoint(false).is_none() {
        return Err(inference_unavailable(hosted));
    }
    let dataset = state
        .store
        .dataset(ws, &request.dataset)
        .await?
        .ok_or_else(|| Problem::missing("Dataset", "dataset_not_found", &request.dataset))?;
    let ready = dataset["ready_version"]
        .as_u64()
        .ok_or_else(Problem::internal)?;
    let version = request.dataset_version.unwrap_or(ready);
    if version > ready {
        return Err(Problem::missing(
            "Dataset version",
            "dataset_version_not_found",
            &request.dataset,
        ));
    }
    let dataset_id = text(&dataset, "id");
    let dataset_name = text(&dataset, "name");
    let mut items = request
        .rubric
        .or_else(|| dataset["metadata"]["rubric"].as_array().cloned())
        .unwrap_or_else(|| {
            vec![json!({"kind":"validator","validator":"non_empty","name":"non_empty"})]
        });
    rubric(&mut items)?;
    let mut local = Vec::new();
    let prices = state.billing.prices().await?;
    let mut judges = Vec::new();
    let mut judge_targets = json!({});
    let mut judge_rates = Rates::default();
    let mut judge_count = 0;
    for item in &items {
        if item["kind"] == "code" {
            local.push(item["name"].clone());
        }
        if item["kind"] == "judge" {
            if super::scoring::endpoint(true).is_none() {
                return Err(inference_unavailable(hosted));
            }
            let name = text(item, "model");
            if judge_targets.get(name).is_none() {
                judges.push(name.to_owned());
                let (judge, revision) = target(state, ws, name, true, &prices).await?;
                let calls = items
                    .iter()
                    .filter(|i| i["kind"] == "judge" && i["model"] == name)
                    .count();
                judge_rates.add(&judge, revision, calls);
                judge_targets[name] = judge;
            }
            judge_count += 1;
        }
    }
    let mut targets = json!({});
    let mut model_rates = Rates::default();
    if score {
        targets["record"] = json!({"inference_model":"record","price_per_million_tokens":0});
    } else if !env {
        for name in &request.models {
            let (model, revision) = target(state, ws, name, false, &prices).await?;
            model_rates.add(&model, revision, 1);
            targets[name] = model;
        }
    }
    let mut count = 0usize;
    let mut skipped = 0;
    let mut scored = 0;
    let mut tokens = 0;
    let mut media_cost = 0.;
    let mut tool_tokens = 0usize;
    let model_count = request.models.len() as f64;
    let estimate = |s: &str| s.trim().encode_utf16().count().div_ceil(4);
    let mut rows =
        super::remote::snapshot_records(&state.store, ws, dataset_id, Some(version)).await?;
    while count < request.limit.unwrap_or(u32::MAX) as usize {
        let Some(record) = rows.try_next().await? else {
            break;
        };
        let row = &record;
        let Some(t) = task(row, count) else {
            if env {
                count += 1;
                tokens += 512;
            } else {
                skipped += 1;
            }
            continue;
        };
        if score {
            if text(row, "id").is_empty() || t.answer.is_none() {
                skipped += 1;
                continue;
            }
            if already_scored(row, &items) {
                scored += 1;
                continue;
            }
        }
        for part in t
            .prompt
            .iter()
            .flat_map(|message| array(&message["content"]))
        {
            let kind = match text(part, "type") {
                "image_url"
                    if part["image_url"]["url"]
                        .as_str()
                        .is_some_and(|url| url.starts_with("data:image/")) =>
                {
                    "image"
                }
                "input_audio" if part["input_audio"]["data"].is_string() => "audio",
                "text" | "" => continue,
                _ => {
                    return Err(invalid(
                        "invalid_media",
                        "Evaluation media inputs must be inline image or audio data.",
                    ))
                }
            };
            if !score
                && !env
                && request.models.iter().any(|model| {
                    !array(&targets[model]["modalities"])
                        .iter()
                        .any(|m| m == kind)
                })
            {
                return Err(invalid(
                    "unsupported_modality",
                    "The requested model cannot handle this input modality.",
                ));
            }
            media_cost += if kind == "image" {
                let image = grad_core::ImageEstimate::from_part(part);
                model_rates.image_cost(&image) + model_count * judge_rates.image_cost(&image)
            } else {
                256. * (model_rates.audio + model_count * judge_rates.audio)
            };
        }
        // generation_request forwards tools to the model, not to the judge.
        if !score && !env {
            tool_tokens += generation_tool_tokens(row);
        }
        tokens += estimate(&t.prompt.iter().map(content).collect::<Vec<_>>().join("\n"));
        tokens += if score {
            t.answer.as_deref()
        } else {
            t.reference(false)
        }
        .map_or(256, estimate);
        count += 1;
    }
    let mut paired = count;
    if let Some(base) = &request.baseline_eval {
        let mismatch = || {
            invalid("baseline_mismatch","Expected a completed evaluation with matching dataset version, model, rubric, sampling and environment.")
        };
        let other = state
            .store
            .eval_by_id(ws, text(base, "id"), Some(dataset_id))
            .await
            .map_err(|e| match e {
                grad_store::StoreError::NotFound => mismatch(),
                _ => e.into(),
            })?;
        if other["status"] != "completed"
            || other["mode"] != mode
            || other["task_source"]["version"] != version
            || !array(&other["models"]).contains(&base["model"])
            || comparable(&other["rubric"]) != comparable(&json!(items))
            || other["samples"] != samples
            || other["temperature"].as_f64() != Some(temperature)
            || !same_environment(&other["env"], request.env.as_ref().unwrap_or(&Value::Null))
        {
            return Err(mismatch());
        }
        paired = paired.min(
            array(&other["summary"])
                .iter()
                .find(|m| m["model"] == base["model"])
                .and_then(|m| m["tasks"].as_u64())
                .unwrap_or(0) as usize,
        );
    }
    let mut gate = Value::Null;
    if let Some(settings) = &request.gate {
        let rule = settings["rule"].as_str().unwrap_or("significant");
        let drop = settings["max_drop"].as_f64().unwrap_or(0.);
        if !settings.is_object()
            || !matches!(rule, "significant" | "delta")
            || !(0.0..=1.).contains(&drop)
            || (request.baseline_eval.is_none()
                && !request
                    .baseline
                    .as_ref()
                    .is_some_and(|b| request.models.contains(b) && request.models.len() > 1))
        {
            return Err(invalid(
                "invalid_gate",
                "A regression gate needs a baseline and at least one candidate.",
            ));
        }
        if paired < if rule == "significant" { 30 } else { 1 } {
            return Err(invalid(
                "insufficient_paired_tasks",
                "Insufficient tasks for this regression gate.",
            ));
        }
        gate = json!({"rule":rule,"max_drop":drop,"passed":null,"regressed":[],"paired_tasks":null,"min_detectable_drop":null});
    }
    let threshold = request.pass_threshold.unwrap_or(
        if items
            .iter()
            .all(|i| i["kind"] == "regex" || i["kind"] == "validator")
        {
            1.
        } else {
            0.5
        },
    );
    let outputs = count * request.models.len() * samples as usize;
    if outputs > i32::MAX as usize {
        return Err(Problem::invalid("Too many evaluation outputs."));
    }
    let cost = ((tokens + tool_tokens) as f64 * model_rates.text
        + (tokens + count * 400) as f64 * model_count * judge_rates.text
        + media_cost)
        * samples as f64
        / 1e6;
    let mut warnings = Vec::new();
    if skipped > 0 {
        warnings.push(format!(
            "{skipped} record(s) without usable inputs were skipped."
        ));
    }
    if scored > 0 {
        warnings.push(format!(
            "{scored} record(s) already have every score and were skipped."
        ));
    }
    if count == 0 && !score {
        warnings.push("The dataset has no usable tasks.".into());
    }
    if samples == 1 && !score {
        warnings.push(
            "samples=1 is fine for a quick check; use samples>=3 for decisions you will act on."
                .into(),
        );
    }
    if !local.is_empty() && !env {
        warnings.push("Code scorers run in your SDK process. The evaluation waits in 'awaiting_scores' until scores are posted.".into());
    }
    if let Some(b) = request
        .baseline
        .as_ref()
        .filter(|b| !request.models.contains(b))
    {
        warnings.push(format!(
            "baseline '{b}' is not in models; paired vs_baseline diff will be omitted."
        ));
    }
    let response = json!({
        "task_source_kind":"dataset","dataset_version":version,"estimated_tasks":count,
        "estimated_model_calls":if env||score{0}else{outputs},"estimated_judge_calls":outputs*judge_count,
        "estimated_cost_usd":(cost*1e6).round()/1e6,"judge_models":judges,
        "local_scorers":local,"pass_threshold":threshold,"warnings":warnings
    });
    let config = json!({
        "billing":{"price_version":prices.version(),"billed_by":if super::scoring::gateway().is_some(){"gateway"}else{"grad"}},
        "name":request.name,"models":request.models,"model_targets":targets,"baseline":request.baseline,
        "baseline_eval":request.baseline_eval,"gate":gate,"env":request.env,"mode":mode,
        "dataset_id":dataset_id,"dataset_name":dataset_name,"dataset_version":version,"rubric":items,
        "samples":samples,"temperature":temperature,"max_tokens":max_tokens,"limit":request.limit,
        "pass_threshold":threshold,"judge_models":judges,"judge_targets":judge_targets,
        "local_scorers":local,"total_outputs":outputs
    });
    Ok((response, config))
}

pub(super) fn valid_thinking_fields(value: &Value) -> bool {
    value
        .get("thinking")
        .is_none_or(|mode| matches!(mode.as_str(), Some("auto" | "on" | "off")))
        && value.get("preserve_thinking").is_none_or(Value::is_boolean)
}

// Old raw clients could store nulls. Only null or absent counterparts
// take the default. An invalid value makes the entire protocol unverified.
pub(super) fn thinking_settings(env: &Value) -> Option<(&str, bool)> {
    let mode = &env["thinking"];
    let preserve = &env["preserve_thinking"];
    if mode.is_null() && preserve.is_null() {
        return None;
    }
    let mode = match mode {
        Value::Null => "auto",
        Value::String(s) if matches!(s.as_str(), "auto" | "on" | "off") => s.as_str(),
        _ => return None,
    };
    let preserve = match preserve {
        Value::Null => false,
        Value::Bool(b) => *b,
        _ => return None,
    };
    Some((mode, preserve))
}

fn same_environment(a: &Value, b: &Value) -> bool {
    // Legacy uploads can finish without confirmations, but malformed
    // protocols cannot establish a baseline, even for an unpinned caller.
    let unpinned = |env: &Value| env["thinking"].is_null() && env["preserve_thinking"].is_null();
    ["fingerprint", "max_turns", "reasoning_effort"]
        .iter()
        .all(|key| a[*key] == b[*key])
        && match (thinking_settings(a), thinking_settings(b)) {
            (None, None) => unpinned(a) && unpinned(b),
            (left, right) => left == right,
        }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn judge_requires_a_nonblank_model() {
        let mut judge = json!({"kind":"judge","name":"quality","prompt":"Score the response."});
        for model in [
            None,
            Some(json!(null)),
            Some(json!("")),
            Some(json!("  ")),
            Some(json!(42)),
        ] {
            if let Some(value) = model {
                judge["model"] = value;
            }
            let err = rubric(std::slice::from_mut(&mut judge)).unwrap_err();
            assert_eq!(err.status, StatusCode::UNPROCESSABLE_ENTITY);
            assert_eq!(err.code(), "validation_error");
            assert!(err.detail().contains("quality"));
            assert!(err.detail().contains("model"));
        }
        judge["model"] = json!("qwen/qwen3.5-9b");
        rubric(&mut [judge]).unwrap();
    }

    #[test]
    fn judge_model_schema_recognizes_blank_names_in_byte_mode() {
        let api: Value =
            serde_json::from_str(include_str!(concat!(env!("OUT_DIR"), "/openapi.json"))).unwrap();
        let pattern = &api["components"]["schemas"]["EvalRubricItem"]["then"]["properties"]
            ["model"]["not"]["pattern"];
        let blank = regex::bytes::RegexBuilder::new(pattern.as_str().unwrap())
            .unicode(false)
            .build()
            .unwrap();
        for name in [
            "тест",
            "quality",
            "\u{85}\u{200a} ",
            "\u{2028}тест\n",
            "\u{feff}",
        ] {
            assert_eq!(
                blank.is_match(name.as_bytes()),
                name.trim().is_empty(),
                "{name:?}"
            );
        }
    }

    #[test]
    fn inference_guidance_matches_the_deployment() {
        let hosted = inference_unavailable(true);
        assert_eq!(hosted.status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(hosted.code(), "inference_unavailable");
        assert!(!hosted.detail().contains("GRAD_"));
        assert!(hosted.detail().contains("support"));
        let local = inference_unavailable(false);
        assert!(local.detail().contains("GRAD_INFERENCE_BASE_URL"));
        assert!(local.detail().contains("GRAD_JUDGE_BASE_URL"));
    }

    #[test]
    fn generation_tools_use_the_same_precedence_as_the_teacher_request() {
        let tools = json!([{"type":"function","function":{"name":"lookup"}}]);
        let direct = generation_tool_tokens(&json!({"tools":tools}));
        assert!(direct > 0);
        assert_eq!(
            direct,
            generation_tool_tokens(&json!({"input":{"tools":tools}}))
        );
        assert_eq!(
            0,
            generation_tool_tokens(&json!({"tools":[],"input":{"tools":tools}}))
        );
    }

    #[test]
    fn rates_charge_only_forwarded_media_at_each_targets_grid_and_price() {
        let part = json!({"image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAABQAAAAjACAIAAADnuRfUAAAg"}});
        let image = grad_core::ImageEstimate::from_part(&part);
        let mut rates = Rates::default();
        rates.add(
            &json!({"modalities":["text"],"price_per_million_tokens":9.}),
            "qwen3.5@1".into(),
            1,
        );
        assert_eq!(rates.image_cost(&image), 0.);
        rates.add(
            &json!({"modalities":["image"],"price_per_million_tokens":2.}),
            "qwen3.5@1".into(),
            1,
        );
        rates.add(
            &json!({"modalities":["image","audio"],"price_per_million_tokens":3.}),
            "gemma4@1".into(),
            2,
        );
        // 40x70 Qwen patches and 12x22 Gemma pooled patches.
        assert_eq!(rates.image_cost(&image), 2. * 2800. + 6. * 264.);
        assert_eq!(rates.text, 17.);
        assert_eq!(rates.audio, 6.);
        assert_eq!(image.tokens("unknown"), 512);
    }

    #[test]
    fn partial_environment_pins_use_the_missing_fields_default() {
        let off = json!({"thinking":"off"});
        let keep = json!({"preserve_thinking":true});
        assert!(same_environment(
            &off,
            &json!({"thinking":"off","preserve_thinking":false})
        ));
        assert!(same_environment(
            &keep,
            &json!({"thinking":"auto","preserve_thinking":true})
        ));
        assert!(!same_environment(&off, &keep));
        assert!(!same_environment(&off, &json!({})));
    }

    #[test]
    fn legacy_environment_matches_only_unpinned_settings() {
        let legacy = json!({"max_turns": 2});
        let mut explicit = json!({"max_turns": 2, "thinking": "auto", "preserve_thinking": false});
        assert!(same_environment(&legacy, &legacy));
        assert!(!same_environment(&legacy, &explicit));
        assert!(!same_environment(&explicit, &legacy));
        for env in [
            json!({"max_turns":2, "thinking":null}),
            json!({"max_turns":2, "preserve_thinking":null}),
            json!({"max_turns":2, "thinking":null, "preserve_thinking":null}),
        ] {
            assert!(same_environment(&env, &legacy));
            assert!(!same_environment(&env, &explicit));
            assert!(!same_environment(&explicit, &env));
        }
        for env in [
            json!({"max_turns":2, "thinking":true, "preserve_thinking":"false"}),
            json!({"max_turns":2, "thinking":"high", "preserve_thinking":false}),
            json!({"max_turns":2, "thinking":"auto", "preserve_thinking":"false"}),
        ] {
            assert!(!same_environment(&env, &legacy));
            assert!(!same_environment(&legacy, &env));
            assert!(!same_environment(&env, &env));
            assert!(!same_environment(&env, &explicit));
            assert!(!same_environment(&explicit, &env));
        }
        explicit["thinking"] = json!("off");
        assert!(!same_environment(&legacy, &explicit));
        explicit["thinking"] = json!("auto");
        explicit["preserve_thinking"] = json!(true);
        assert!(!same_environment(&legacy, &explicit));
    }

    #[test]
    fn record_score_uses_dataset_version_and_never_accepts_model_overrides() {
        let request = score_request("demo", json!({"version":4,"rubric":[]})).unwrap();
        assert_eq!(request["dataset_version"], 4);
        assert!(request.get("version").is_none());
        assert_eq!(request["name"], "demo-score");
        assert_eq!(request["models"], json!(["record"]));
        for body in [
            json!({"models":["other"], "rubric":[]}),
            json!({}),
            json!({"rubric":null}),
        ] {
            assert!(score_request("demo", body).is_err());
        }
    }

    #[test]
    fn equivalent_rubrics_ignore_order_and_normalize_defaults() {
        let mut items = [
            json!({"name":"z","kind":"judge","model":" Demo "}),
            json!({"name":"a","kind":"regex","pattern":"^a","flags":"mi"}),
            json!({"name":"c","kind":"code"}),
            json!({"name":"v","kind":"validator","validator":"json"}),
        ];
        rubric(&mut items).unwrap();
        assert!(items.iter().all(|v| v["weight"] == 1));
        let result = comparable(&json!(items));
        items[0]["model"] = json!("demo");
        items[1]["flags"] = json!("im");
        items[2]["runtime"] = json!("local");
        items.reverse();
        assert_eq!(result, comparable(&json!(items)));
        assert!(rubric(&mut []).is_err());
        assert!(rubric(&mut [items[0].clone(), items[0].clone()]).is_err());
        for changes in [
            json!({"weight":0}),
            json!({"runtime":"unknown"}),
            json!({"unexpected":1}),
            json!({"name":"bad name"}),
            json!({"kind":"judge","model":""}),
            json!({"kind":"regex","pattern":"["}),
            json!({"kind":"regex","flags":"x","pattern":"a"}),
        ] {
            let mut item = json!({"name":"v","kind":"validator","validator":"json"});
            item.as_object_mut()
                .unwrap()
                .extend(changes.as_object().unwrap().clone());
            assert!(rubric(&mut [item]).is_err());
        }
    }

    #[test]
    fn task_inputs_do_not_leak_the_answer_to_the_model() {
        let input = json!({"role":"user","content":"question"});
        let reply = json!({"role":"assistant","content":[{"type":"text","text":"answer"}]});
        for row in [
            json!({"input":{"messages":[input]},"output":{"turns":[reply]}}),
            json!({"prompt":[input],"completion":[reply]}),
            json!({"messages":[input,reply]}),
            json!({"prompt":"question","completion":"answer"}),
        ] {
            let task = task(&row, 4).unwrap();
            assert_eq!(task.id, "task_5");
            assert_eq!(task.prompt, vec![input.clone()]);
            assert_eq!(task.answer.as_deref(), Some("answer"));
            assert_eq!(task.reference(false), task.answer.as_deref());
            assert_eq!(task.reference(true), None);
        }
        let row = json!({"prompt":"p","expected_output":{"label":"ref"},"scores":{"a":0.0}});
        assert_eq!(task(&row, 0).unwrap().reference(true), Some("ref"));
        assert!(already_scored(&row, &[json!({"name":"a"})]));
        assert!(!already_scored(&row, &[json!({"name":"b"})]));
        for row in [json!({"messages":[reply]}), json!({"prompt":[]}), json!({})] {
            assert!(task(&row, 0).is_none());
        }
    }
}
