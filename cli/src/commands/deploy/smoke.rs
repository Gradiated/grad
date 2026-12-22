use std::path::Path;
use std::time::Instant;

use grad_sdk::{Artifact, ArtifactFormat};
use serde_json::{json, Value};

use super::examples;
use crate::output::{CliError, CliResult, EXIT_ERROR, EXIT_USAGE};

pub(super) struct Smoke {
    state: Value,
    questions: Value,
    dimensions: Option<u64>,
}

fn usage(message: impl Into<String>) -> CliError {
    CliError::new(EXIT_USAGE, "invalid_deploy_smoke", message)
}

fn failed(message: impl Into<String>) -> CliError {
    CliError::new(EXIT_ERROR, "deploy_smoke_failed", message)
}

impl Smoke {
    pub(super) fn prepare(path: &Path, artifact: &Artifact) -> CliResult<Self> {
        if !matches!(
            artifact.format,
            ArtifactFormat::DecisionBundle
                | ArtifactFormat::RouterBundle
                | ArtifactFormat::EncoderSafetensors
        ) {
            return Err(usage(
                "--smoke-state requires a decision, router or encoder artifact.",
            ));
        }
        let data = std::fs::read(path)
            .map_err(|error| usage(format!("Could not read the smoke state file: {error}")))?;
        let state: Value = serde_json::from_slice(&data)
            .map_err(|error| usage(format!("Invalid JSON in the smoke state file: {error}")))?;
        if !matches!(state, Value::String(_) | Value::Object(_) | Value::Array(_)) {
            return Err(usage(
                "The smoke state must be a JSON string, object or array.",
            ));
        }
        if artifact.format == ArtifactFormat::RouterBundle
            && !state
                .as_array()
                .is_some_and(|messages| !messages.is_empty())
        {
            return Err(usage(
                "The router smoke state must be a non-empty array of Chat Completions messages.",
            ));
        }
        if artifact.format == ArtifactFormat::EncoderSafetensors {
            if !state.as_str().is_some_and(|s| !s.trim().is_empty()) {
                return Err(usage(
                    "Encoder smoke input must be a non-empty JSON string.",
                ));
            }
            let dimensions = artifact
                .manifest
                .get("dimensions")
                .and_then(Value::as_u64)
                .filter(|n| *n > 0)
                .ok_or_else(|| usage("Missing encoder dimensions."))?;
            return Ok(Self {
                state,
                questions: Value::Null,
                dimensions: Some(dimensions),
            });
        }
        let questions = examples::questions(artifact);
        if !questions.as_object().is_some_and(|questions| {
            !questions.is_empty() && questions.values().all(valid_question)
        }) {
            return Err(usage(
                "The artifact doesn't contain the trained questions needed for a smoke check.",
            ));
        }
        Ok(Self {
            state,
            questions,
            dimensions: None,
        })
    }

    pub(super) async fn run(
        self,
        base: &str,
        key: &str,
        model: &str,
        deadline: Instant,
    ) -> CliResult<Value> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(failed(
                "The deploy timeout elapsed before the smoke request.",
            ));
        }
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|_| failed("Could not initialize the smoke HTTP client."))?;
        let (endpoint, body) = if self.dimensions.is_some() {
            ("embeddings", json!({"model":model,"input":self.state}))
        } else {
            (
                "systemone",
                json!({"model": model, "state": self.state, "questions": self.questions}),
            )
        };
        let url = format!("{}/v1/{endpoint}", base.trim_end_matches('/'));
        let response = client
            .post(url)
            .timeout(remaining)
            .bearer_auth(key)
            .json(&body)
            .send()
            .await
            .map_err(|error| {
                failed(if error.is_timeout() {
                    "The pinned smoke request timed out."
                } else {
                    "The pinned smoke request could not reach serving."
                })
            })?;
        if !response.status().is_success() {
            return Err(failed(format!(
                "Pinned inference returned HTTP {}.",
                response.status().as_u16()
            )));
        }
        let decision_id = response
            .headers()
            .get("x-gradiated-generation-id")
            .and_then(|id| id.to_str().ok())
            .map(str::to_owned);
        let result: Value = response
            .json()
            .await
            .map_err(|_| failed("Pinned inference returned an invalid response."))?;
        if result.get("model").and_then(Value::as_str) != Some(model) {
            return Err(failed(format!(
                "Serving didn't report the requested version {model}."
            )));
        }
        if let Some(n) = self.dimensions {
            let vector = result["data"][0]["embedding"]
                .as_array()
                .filter(|v| v.len() as u64 == n && v.iter().all(Value::is_number))
                .ok_or_else(|| failed("Invalid embedding vector."))?;
            let norm = vector
                .iter()
                .filter_map(Value::as_f64)
                .map(|x| x * x)
                .sum::<f64>()
                .sqrt();
            if (norm - 1.).abs() > 0.001 {
                return Err(failed("Expected a unit vector."));
            }
            return Ok(json!({"model":model,"dimensions":n}));
        }
        let asked = body["questions"].as_object().expect("validated questions");
        let answers = result["answers"]
            .as_object()
            .filter(|answers| answers.len() == asked.len())
            .ok_or_else(|| failed("Serving did not return one answer per trained question."))?;
        for (name, question) in asked {
            if !answers
                .get(name)
                .is_some_and(|answer| valid_answer(question, answer))
            {
                return Err(failed(format!(
                    "Serving returned an invalid answer for question {name:?}."
                )));
            }
        }
        Ok(json!({"model": model, "decision_id": decision_id, "answers": answers}))
    }
}

fn valid_question(question: &Value) -> bool {
    match question["type"].as_str() {
        Some("noul") => true,
        Some("choice") => {
            choice_options(&question["criteria"]).is_some_and(|options| !options.is_empty())
        }
        Some("score") => question["criteria"]
            .as_array()
            .is_some_and(|levels| !levels.is_empty()),
        _ => false,
    }
}

fn choice_options(criteria: &Value) -> Option<Vec<&str>> {
    if let Some(options) = criteria.as_object() {
        return Some(options.keys().map(String::as_str).collect());
    }
    criteria.as_array()?.iter().map(Value::as_str).collect()
}

fn probability(value: &Value) -> bool {
    value
        .as_f64()
        .is_some_and(|value| (0.0..=1.0).contains(&value))
}

fn valid_answer(question: &Value, answer: &Value) -> bool {
    if question["type"] != answer["type"] {
        return false;
    }
    let kind = question["type"].as_str();
    if kind == Some("noul") {
        return probability(&answer["noul"]);
    }
    let Some(probabilities) = answer["probabilities"].as_object() else {
        return false;
    };
    if !probability(&answer["confidence"]) || !probabilities.values().all(probability) {
        return false;
    }
    let criteria = &question["criteria"];
    if kind == Some("choice") {
        let Some(options) = choice_options(criteria) else {
            return false;
        };
        return answer["choice"]
            .as_str()
            .is_some_and(|choice| options.contains(&choice))
            && probabilities.len() == options.len()
            && options
                .iter()
                .all(|option| probabilities.contains_key(*option));
    }
    criteria.as_array().is_some_and(|levels| {
        answer["score"].as_f64().is_some_and(f64::is_finite)
            && probabilities.len() == levels.len()
            && (0..levels.len()).all(|index| probabilities.contains_key(&index.to_string()))
    })
}
