//! Decision models served on Gradiated Cloud, typed by your own serde + schemars type.
//!
//! ```no_run
//! # async fn run() -> grad::Result<()> {
//! #[derive(Clone, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
//! struct Triage {
//!     /// Does this ticket need a human right now?
//!     escalate: bool,
//!     /// How urgent is it?
//!     #[schemars(range(min = 1, max = 5))]
//!     urgency: u8,
//! }
//! let client = grad::Client::new();
//! let triage = client.decision::<Triage>("support-triage")?;
//! let r = triage.decide(&serde_json::json!({"subject": "Refund"}), grad::DecideOptions::default()).await?;
//! if r.data.as_ref().is_some_and(|t| t.escalate) { /* page a human */ }
//! # Ok(()) }
//! ```

use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::time::{Duration, Instant};

use serde::de::DeserializeOwned;
use serde_json::{json, Map, Value};

use crate::contracts::{model_error, Contract, ContractCheck, ContractQuestion, ModelErrorKind};
use crate::deployed::{
    run_many, system_one_latency, system_one_request_id, DeployedModel, Usage, DEFAULT_CONCURRENCY,
};
use crate::error::{Error, Result};
use crate::schemas::{local_fingerprint, LocalQuestion};

/// One question's answer.
#[derive(Debug, Clone, PartialEq)]
pub enum Answer {
    /// `value` is true when `probability` meets or exceeds the question's threshold
    /// (0.5 by default).
    YesNo { value: bool, probability: f64 },
    /// `value` is the most likely option, `confidence` its probability.
    Choice {
        value: String,
        confidence: f64,
        probabilities: BTreeMap<String, f64>,
    },
    /// `value` is the most likely level (your levels' value), `expected` the probability-weighted
    /// mean level when levels are numbers.
    Score {
        value: Value,
        expected: Option<f64>,
        confidence: f64,
        probabilities: BTreeMap<String, f64>,
    },
}

/// One decision. `value` is your type built from the answers (`None` when `only` left out a
/// required field); `values` holds each asked field's answer as JSON.
#[derive(Debug, Clone)]
pub struct DecisionResult<T> {
    pub data: Option<T>,
    pub values: Map<String, Value>,
    pub answers: BTreeMap<String, Answer>,
    /// The gateway's generation ID: log it beside your own outcome.
    pub id: Option<String>,
    /// The inference request's ID, when reported by the server.
    pub request_id: Option<String>,
    /// The inference server's reported latency in milliseconds.
    pub server_latency_ms: Option<f64>,
    /// The version that answered.
    pub version: Option<String>,
    pub model: String,
    pub usage: Usage,
    /// True when `default` answered because the call failed.
    pub fallback: bool,
    /// The reason the call used its default result.
    pub fallback_reason: Option<String>,
}

/// Options for one [`DecisionModel::decide`].
#[derive(Debug, Clone)]
pub struct DecideOptions<T> {
    /// Ask only these fields.
    pub only: Option<Vec<String>>,
    /// Returned (with `fallback: true` and a warning) when the call fails; without it failures
    /// are [`Error::Model`].
    pub default: Option<T>,
    /// Bounds the whole call (default the handle's, 30 s).
    pub timeout: Option<Duration>,
}

impl<T> Default for DecideOptions<T> {
    fn default() -> Self {
        DecideOptions {
            only: None,
            default: None,
            timeout: None,
        }
    }
}

/// A decision model deployed on Gradiated Cloud, typed by `T`. Create it with
/// [`crate::Client::decision`].
#[derive(Debug, Clone)]
pub struct DecisionModel<T> {
    pub base: DeployedModel,
    pub questions: Vec<LocalQuestion>,
    thresholds: BTreeMap<String, f64>,
    _t: PhantomData<fn() -> T>,
}

impl<T: DeserializeOwned + serde::Serialize + Clone> DecisionModel<T> {
    pub(crate) fn new(base: DeployedModel, questions: Vec<LocalQuestion>) -> Self {
        DecisionModel {
            base,
            questions,
            thresholds: BTreeMap::new(),
            _t: PhantomData,
        }
    }

    /// Set per-question yes/no cutoffs using the schema's question names.
    /// Values must be between 0 and 1 inclusive. Omitted questions use 0.5.
    /// The cutoffs are validated locally and only affect the boolean answers.
    pub fn with_thresholds<I, K>(mut self, thresholds: I) -> Result<Self>
    where
        I: IntoIterator<Item = (K, f64)>,
        K: Into<String>,
    {
        let invalid = |message| {
            model_error(
                ModelErrorKind::InvalidInput,
                "invalid_threshold",
                message,
                None,
            )
        };
        let mut configured = BTreeMap::new();
        for (name, threshold) in thresholds {
            let name = name.into();
            if !self
                .questions
                .iter()
                .any(|q| q.name == name && q.shape == "yes_no")
            {
                return Err(invalid(format!(
                    "threshold {name:?} must name a yes/no question in the schema"
                )));
            }
            if !(0.0..=1.0).contains(&threshold) {
                return Err(invalid(format!(
                    "threshold for {name:?} must be between 0 and 1 inclusive"
                )));
            }
            configured.insert(name, threshold);
        }
        self.thresholds = configured;
        Ok(self)
    }

    /// Answer `T`'s questions about `state`: text, a JSON object or an array such as chat messages.
    pub async fn decide(
        &self,
        state: &Value,
        options: DecideOptions<T>,
    ) -> Result<DecisionResult<T>> {
        let asked = self.asked(options.only.as_deref())?;
        if state.is_null() {
            return Err(model_error(
                ModelErrorKind::InvalidInput,
                "invalid_state",
                "decide needs a state: text, a JSON object or an array".into(),
                None,
            ));
        }
        let result = self
            .base
            .with_timeout(
                options.timeout,
                self.decide_once(
                    state,
                    &asked,
                    Instant::now() + options.timeout.unwrap_or(self.base.timeout),
                ),
            )
            .await;
        match (result, options.default) {
            // Only an outage falls back: ContractMismatch and argument errors are bugs a default would hide.
            (Err(err @ Error::Model(_)), Some(default)) if is_outage(&err) => {
                log::warn!(
                    "decision model {} failed ({}); using default",
                    self.base.reference,
                    err
                );
                let values = match serde_json::to_value(&default) {
                    Ok(Value::Object(m)) => m
                        .into_iter()
                        .filter(|(k, _)| asked.iter().any(|q| &q.name == k))
                        .collect(),
                    _ => Map::new(),
                };
                Ok(DecisionResult {
                    data: Some(default),
                    values,
                    answers: BTreeMap::new(),
                    id: None,
                    request_id: None,
                    server_latency_ms: None,
                    version: None,
                    model: self.base.reference.model.clone(),
                    usage: Usage::default(),
                    fallback: true,
                    fallback_reason: Some(err.to_string()),
                })
            }
            (result, _) => result,
        }
    }

    /// `decide` for each state, `concurrency` at a time; results in input order.
    pub async fn decide_many(
        &self,
        states: &[Value],
        options: DecideOptions<T>,
        concurrency: Option<usize>,
    ) -> Result<Vec<DecisionResult<T>>> {
        run_many(
            states.to_vec(),
            concurrency.unwrap_or(DEFAULT_CONCURRENCY),
            |s| {
                let options = options.clone();
                async move { self.decide(&s, options).await }
            },
        )
        .await
    }

    /// Compare `T` with the deployed version's contract (what `grad check` runs).
    pub async fn check(&self) -> Result<ContractCheck> {
        Ok(check_decision(
            &self.questions,
            &self.base.contract(false).await?,
        ))
    }

    fn asked(&self, only: Option<&[String]>) -> Result<Vec<LocalQuestion>> {
        let Some(only) = only else {
            return Ok(self.questions.clone());
        };
        let mut out = Vec::new();
        for name in only {
            match self.questions.iter().find(|q| &q.name == name) {
                Some(q) if !out.iter().any(|o: &LocalQuestion| &o.name == name) => {
                    out.push(q.clone())
                }
                _ => {
                    return Err(model_error(
                        ModelErrorKind::InvalidInput,
                        "invalid_only",
                        format!(
                            "only must name distinct fields of the schema; got {:?}",
                            only
                        ),
                        None,
                    ))
                }
            }
        }
        if out.is_empty() {
            return Err(model_error(
                ModelErrorKind::InvalidInput,
                "invalid_only",
                "only must name at least one field".into(),
                None,
            ));
        }
        Ok(out)
    }

    fn invalid(&self, what: String) -> Error {
        model_error(
            ModelErrorKind::Unavailable,
            "invalid_answer",
            format!("{} answered invalidly: {}", self.base.reference, what),
            None,
        )
    }

    async fn decide_once(
        &self,
        state: &Value,
        asked: &[LocalQuestion],
        deadline: Instant,
    ) -> Result<DecisionResult<T>> {
        let contract = self
            .base
            .checked_contract(|c| check_decision(&self.questions, c))
            .await?;
        let mut questions = Map::new();
        for q in asked {
            let trained = contract
                .question(&q.name)
                .expect("the check found every question");
            let wording = if trained.defined {
                let mut w = json!({"type": trained.kind});
                if !trained.instructions.is_null() {
                    w["instructions"] = trained.instructions.clone();
                }
                if !trained.criteria.is_null() {
                    w["criteria"] = trained.criteria.clone();
                }
                w
            } else {
                if q.instructions.trim().is_empty() {
                    return Err(model_error(
                        ModelErrorKind::InvalidInput,
                        "missing_question_description",
                        format!("the deployed version does not provide trained wording for question {:?}. Add a doc comment to the field or redeploy a version with its trained wording.", q.name),
                        None,
                    ));
                }
                log::warn!(
                    "{}: the trained wording of '{}' is unavailable; sending your schema's",
                    self.base.reference,
                    q.name
                );
                q.to_json()
            };
            questions.insert(q.name.clone(), wording);
        }
        let (data, id, headers) = self
            .base
            .post(
                "/v1/systemone",
                json!({"model": contract.served_as, "state": state, "questions": questions}),
                deadline,
            )
            .await?;
        let answers = data
            .get("answers")
            .and_then(Value::as_object)
            .ok_or_else(|| self.invalid("the answers are missing".into()))?;
        let mut result = DecisionResult {
            data: None,
            values: Map::new(),
            answers: BTreeMap::new(),
            id,
            request_id: system_one_request_id(&headers),
            server_latency_ms: system_one_latency(&data, &headers),
            version: Some(contract.version.clone()),
            model: contract.model.clone(),
            usage: data
                .get("usage")
                .cloned()
                .and_then(|u| serde_json::from_value(u).ok())
                .unwrap_or_default(),
            fallback: false,
            fallback_reason: None,
        };
        for q in asked {
            let answer = self.answer(
                q,
                contract.question(&q.name).expect("checked"),
                answers.get(&q.name),
            )?;
            let value = match &answer {
                Answer::YesNo { value, .. } => json!(value),
                Answer::Choice { value, .. } => json!(value),
                Answer::Score { value, .. } => value.clone(),
            };
            result.values.insert(q.name.clone(), value);
            result.answers.insert(q.name.clone(), answer);
        }
        result.data = serde_json::from_value(Value::Object(result.values.clone())).ok();
        Ok(result)
    }

    fn answer(
        &self,
        local: &LocalQuestion,
        trained: &ContractQuestion,
        raw: Option<&Value>,
    ) -> Result<Answer> {
        let bad = |what: &str| self.invalid(format!("{}'s {} is invalid", local.name, what));
        let raw = raw
            .filter(|a| a.get("type").and_then(Value::as_str) == Some(trained.kind.as_str()))
            .ok_or_else(|| bad("answer type"))?;
        let prob = |v: Option<&Value>| {
            v.and_then(Value::as_f64)
                .filter(|p| (0.0..=1.0).contains(p))
        };
        if trained.kind == "noul" {
            let p = prob(raw.get("noul")).ok_or_else(|| bad("probability"))?;
            let threshold = self.thresholds.get(&local.name).copied().unwrap_or(0.5);
            return Ok(Answer::YesNo {
                value: p >= threshold,
                probability: p,
            });
        }
        let confidence = prob(raw.get("confidence")).ok_or_else(|| bad("probabilities"))?;
        let probs = raw
            .get("probabilities")
            .and_then(Value::as_object)
            .filter(|m| !m.is_empty())
            .ok_or_else(|| bad("probabilities"))?;
        let mut probabilities = BTreeMap::new();
        for (k, v) in probs {
            let p = prob(Some(v))
                .filter(|_| trained.options.contains(k))
                .ok_or_else(|| bad("probabilities"))?;
            probabilities.insert(k.clone(), p);
        }
        if trained.kind == "choice" {
            let choice = raw
                .get("choice")
                .and_then(Value::as_str)
                .filter(|c| {
                    trained.options.iter().any(|o| o == c) && local.options.iter().any(|o| o == c)
                })
                .ok_or_else(|| bad("choice"))?;
            return Ok(Answer::Choice {
                value: choice.into(),
                confidence,
                probabilities,
            });
        }
        let mut levels: Vec<(usize, f64)> = probabilities
            .iter()
            .filter_map(|(k, p)| k.parse().ok().map(|i| (i, *p)))
            .collect();
        levels.sort_by_key(|(i, _)| *i);
        if levels.iter().any(|(i, _)| *i >= local.values.len()) {
            return Err(bad("levels"));
        }
        let best = levels
            .iter()
            .fold(levels[0], |best, l| if l.1 > best.1 { *l } else { best });
        let numeric = local.values.iter().all(Value::is_number);
        let total: f64 = levels.iter().map(|(_, p)| p).sum();
        let expected = (numeric && total > 0.0).then(|| {
            levels
                .iter()
                .map(|(i, p)| p * local.values[*i].as_f64().unwrap_or(0.0))
                .sum::<f64>()
                / total
        });
        let by_value = levels
            .iter()
            .map(|(i, p)| (value_key(&local.values[*i]), *p))
            .collect();
        Ok(Answer::Score {
            value: local.values[best.0].clone(),
            expected,
            confidence,
            probabilities: by_value,
        })
    }
}

fn value_key(v: &Value) -> String {
    v.as_str()
        .map(str::to_string)
        .unwrap_or_else(|| v.to_string())
}

/// Your questions compared with a decision contract: structural differences are errors, harmless
/// ones (wording, order, questions you don't ask) warnings.
pub fn check_decision(local: &[LocalQuestion], contract: &Contract) -> ContractCheck {
    let mut errors = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut warn = |w: String| {
        if !warnings.contains(&w) {
            warnings.push(w)
        }
    };
    let names: Vec<&str> = contract.questions.iter().map(|q| q.name.as_str()).collect();
    for q in local {
        let Some(trained) = contract.question(&q.name) else {
            errors.push(format!(
                "{}: not a question the deployed model was trained on (trained: {})",
                q.name,
                names.join(", ")
            ));
            continue;
        };
        if trained.kind != q.kind {
            let kind = if trained.kind == "noul" {
                "yes_no"
            } else {
                trained.kind.as_str()
            };
            errors.push(format!(
                "{}: trained as {}, your schema makes it {}",
                q.name, kind, q.shape
            ));
            continue;
        }
        if q.kind == "choice" {
            let extra: Vec<&String> = q
                .options
                .iter()
                .filter(|o| !trained.options.contains(o))
                .collect();
            let missing: Vec<&String> = trained
                .options
                .iter()
                .filter(|o| !q.options.contains(o))
                .collect();
            errors.extend(extra.iter().map(|o| {
                format!(
                    "{}: '{}' is not an option the deployed model was trained on",
                    q.name, o
                )
            }));
            errors.extend(missing.iter().map(|o| {
                format!(
                    "{}: the deployed model can answer '{}', which your schema doesn't allow",
                    q.name, o
                )
            }));
            if extra.is_empty() && missing.is_empty() && q.options != trained.options {
                warn(format!(
                    "{}: options are in another order than training (harmless)",
                    q.name
                ));
            }
            if trained.defined && wording_differs(q, trained) {
                warn(format!(
                    "{}: the wording differs from training; the trained wording is sent",
                    q.name
                ));
            }
        } else if q.kind == "score" && q.options.len() != trained.options.len() {
            errors.push(format!(
                "{}: trained with {} levels, your schema has {}",
                q.name,
                trained.options.len(),
                q.options.len()
            ));
        } else if let Some(scale) = (q.kind == "score")
            .then(|| scale_error(q, trained))
            .flatten()
        {
            errors.push(scale);
        } else if trained.defined && wording_differs(q, trained) {
            warn(format!(
                "{}: the wording differs from training; the trained wording is sent",
                q.name
            ));
        }
    }
    for name in names {
        if !local.iter().any(|q| q.name == name) {
            warn(format!(
                "{}: trained, but not in your schema (never asked)",
                name
            ));
        }
    }
    ContractCheck {
        contract: contract.clone(),
        local_fingerprint: local_fingerprint(local),
        errors,
        warnings,
    }
}

/// The deployed model couldn't answer: the only failures `default` covers. ContractMismatch and
/// argument errors (InvalidInput raised locally, status 0) always return.
fn is_outage(err: &Error) -> bool {
    match err {
        Error::Model(m) => match m.kind {
            ModelErrorKind::NotFound
            | ModelErrorKind::RateLimited
            | ModelErrorKind::Unavailable
            | ModelErrorKind::DeadlineExceeded => true,
            ModelErrorKind::InvalidInput => m.status != 0,
            ModelErrorKind::ContractMismatch => false,
        },
        _ => false,
    }
}

/// A level value compared across languages: numbers by value, everything else as text.
fn level_key(v: &Value) -> String {
    let number = |f: f64| format!("n:{}", f);
    match v {
        Value::Number(n) => number(n.as_f64().unwrap_or_default()),
        Value::String(s) if is_number_name(s) => number(s.parse().unwrap_or_default()),
        Value::String(s) => format!("s:{}", s),
        other => format!("s:{}", other),
    }
}

fn is_number_name(s: &str) -> bool {
    let digits = s.strip_prefix('-').unwrap_or(s);
    let (int, frac) = digits.split_once('.').unwrap_or((digits, "0"));
    !int.is_empty()
        && !frac.is_empty()
        && int.bytes().all(|b| b.is_ascii_digit())
        && frac.bytes().all(|b| b.is_ascii_digit())
}

/// A score whose levels mean other values than your schema's (renumbered, reversed, shifted) maps
/// every answer to the wrong level. Trained values come from `levels` (a schema-trained model),
/// else from undescribed numeric level names.
fn level_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// The number a level name gives its level: "2", "1 - calm", "3: furious", "1. low" (not "1-2 issues").
fn numbered(name: &str) -> Option<&str> {
    let name = name.trim();
    let bytes = name.as_bytes();
    let mut end = usize::from(bytes.first() == Some(&b'-'));
    let int_start = end;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    if end == int_start {
        return None;
    }
    if end + 1 < bytes.len() && bytes[end] == b'.' && bytes[end + 1].is_ascii_digit() {
        end += 1;
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
        }
    }
    let (number, rest) = name.split_at(end);
    if rest.is_empty() {
        return Some(number);
    }
    let after_space = rest.trim_start();
    if let Some(sep) = after_space
        .chars()
        .next()
        .filter(|c| matches!(c, '-' | '\u{2013}' | '\u{2014}' | ':' | '.' | ')'))
    {
        let tail = &after_space[sep.len_utf8()..];
        if tail.starts_with(char::is_whitespace) && !tail.trim_start().is_empty() {
            return Some(number);
        }
    }
    (after_space.len() < rest.len() && !after_space.is_empty()).then_some(number)
}

/// A score whose levels mean other values than your schema's (renumbered, reversed, shifted) maps
/// every answer to the wrong level: an error, not a wording difference.
///
/// With `levels` (a schema-trained model) the trained values are compared with yours. Without
/// them, the trained level names are: identical wording in order is the same scale; numeric names,
/// or names that start with a number ("1 - calm"), must number the levels as your values do; the
/// same names in another order is a reordered scale; and an undescribed string ordinal's values
/// are its level names, so they must match in order.
fn scale_error(local: &LocalQuestion, trained: &ContractQuestion) -> Option<String> {
    let mismatch = |values: Value| {
        format!(
            "{}: trained on levels {}, your schema's are {} (a renumbered or reordered scale maps answers to the wrong level)",
            local.name,
            values,
            Value::Array(local.values.clone())
        )
    };
    if let Some(levels) = &trained.levels {
        let same = levels.len() == local.values.len()
            && levels
                .iter()
                .zip(&local.values)
                .all(|(a, b)| level_key(a) == level_key(b));
        return (!same).then(|| mismatch(Value::Array(levels.clone())));
    }
    let Value::Array(criteria) = &trained.criteria else {
        return None;
    };
    if !trained.defined || criteria.len() != local.values.len() {
        return None;
    }
    let names: Vec<String> = criteria.iter().map(level_text).collect();
    let as_value = || Value::Array(names.iter().cloned().map(Value::String).collect());
    let local_names: Option<Vec<String>> = local
        .criteria
        .as_array()
        .map(|c| c.iter().map(level_text).collect());
    if local_names.as_ref() == Some(&names) {
        return None;
    }
    let numbers: Vec<Option<&str>> = names.iter().map(|n| numbered(n)).collect();
    if numbers.iter().any(Option::is_some) {
        let same = numbers
            .iter()
            .zip(&local.values)
            .all(|(n, v)| n.is_none_or(|n| level_key(&Value::String(n.into())) == level_key(v)));
        return (!same).then(|| mismatch(as_value()));
    }
    let local_names = local_names?;
    let (mut a, mut b) = (names.clone(), local_names.clone());
    a.sort();
    b.sort();
    if a == b {
        return Some(mismatch(as_value()));
    }
    let undescribed = local_names == local.values.iter().map(level_text).collect::<Vec<_>>();
    (undescribed && local.values.iter().all(Value::is_string)).then(|| mismatch(as_value()))
}

fn wording_differs(local: &LocalQuestion, trained: &ContractQuestion) -> bool {
    if local.instructions.trim().is_empty() {
        return false;
    }
    if Value::String(local.instructions.clone()) != trained.instructions {
        return true;
    }
    if local.kind == "choice" {
        return trained.options.iter().any(|o| {
            local.criteria.get(o).unwrap_or(&Value::Null)
                != trained.criteria.get(o).unwrap_or(&Value::Null)
        });
    }
    local.criteria != trained.criteria
}
