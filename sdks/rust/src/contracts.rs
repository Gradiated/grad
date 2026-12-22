//! Deployed-model contracts (docs/MODEL_CONTRACTS.md): what a deployed version takes and
//! answers, its fingerprint, and the check of your local typing against it.

use std::fmt;

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::error::Error;
use crate::ArtifactFormat;

/// What went wrong with a deployed-model call ([`ModelError::kind`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelErrorKind {
    /// The model or version doesn't exist, isn't this shape, has no production version, or the
    /// server isn't Gradiated Cloud (code `cloud_only`).
    NotFound,
    /// Your schema or candidates differ structurally from the deployed version.
    ContractMismatch,
    /// 429 after retries.
    RateLimited,
    /// 5xx, connection failures or invalid answers after retries.
    Unavailable,
    /// The call's timeout passed (also "unavailable").
    DeadlineExceeded,
    /// The request was rejected (400/422) or the arguments don't fit the model.
    InvalidInput,
}

/// A deployed-model handle's error ([`Error::Model`]).
#[derive(Debug)]
pub struct ModelError {
    pub kind: ModelErrorKind,
    pub code: String,
    pub message: String,
    pub status: u16,
    /// The underlying error, when there is one.
    pub cause: Option<Box<Error>>,
    /// Set for [`ModelErrorKind::ContractMismatch`].
    pub check: Option<Box<ContractCheck>>,
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

pub(crate) fn model_error(
    kind: ModelErrorKind,
    code: &str,
    message: String,
    cause: Option<Error>,
) -> Error {
    let status = cause.as_ref().map(Error::status).unwrap_or(0);
    Error::Model(Box::new(ModelError {
        kind,
        code: code.to_string(),
        message,
        status,
        cause: cause.map(Box::new),
        check: None,
    }))
}

/// A trained decision question: its type, options in trained order, and the trained wording
/// (`defined` is false when the wording couldn't be read).
#[derive(Debug, Clone, PartialEq)]
pub struct ContractQuestion {
    pub name: String,
    pub kind: String,
    pub options: Vec<String>,
    pub instructions: Value,
    pub criteria: Value,
    pub defined: bool,
    /// score trained from a schema: each level's native value, in level order; labels and
    /// answers map by value.
    pub levels: Option<Vec<Value>>,
}

/// A deployed version's contract.
#[derive(Debug, Clone, PartialEq)]
pub struct Contract {
    pub kind: String,
    pub model: String,
    pub version: String,
    pub version_id: String,
    pub fingerprint: String,
    pub input: String,
    /// decision: the trained questions, in trained order.
    pub questions: Vec<ContractQuestion>,
    /// router: the candidates in trained order, and the trained fallback.
    pub candidates: Vec<String>,
    pub fallback: Option<String>,
    pub base_model: Option<String>,
    pub embedding: Option<Value>,
    /// The grad artifact the version serves (`name@version`), when known.
    pub artifact: Option<String>,
    /// The gateway model id of this version: `org/model/version`.
    pub served_as: String,
}

impl Contract {
    pub fn question(&self, name: &str) -> Option<&ContractQuestion> {
        self.questions.iter().find(|q| q.name == name)
    }

    /// The contract in its documented JSON form.
    pub fn to_json(&self) -> Value {
        let mut out = json!({"kind": self.kind, "model": self.model, "version": self.version, "version_id": self.version_id, "fingerprint": self.fingerprint, "input": self.input});
        match self.kind.as_str() {
            "decision" => {
                let mut qs = Map::new();
                for q in &self.questions {
                    let mut question = json!({"type": q.kind, "options": q.options, "instructions": q.instructions, "criteria": q.criteria});
                    if let Some(levels) = &q.levels {
                        question["levels"] = json!(levels);
                    }
                    qs.insert(q.name.clone(), question);
                }
                out["decision"] = json!({"questions": qs});
            }
            "router" => {
                out["router"] = json!({"candidates": self.candidates, "fallback": self.fallback})
            }
            "embedding" => out["embedding"] = json!(self.embedding),
            _ => out["chat"] = json!({"base_model": self.base_model}),
        }
        out
    }
}

/// Your typing compared with a contract: `errors` are structural, `warnings` harmless.
#[derive(Debug, Clone, PartialEq)]
pub struct ContractCheck {
    pub contract: Contract,
    pub local_fingerprint: String,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

impl ContractCheck {
    pub fn ok(&self) -> bool {
        self.errors.is_empty()
    }

    /// One line per difference, as `grad check` prints it.
    pub fn report(&self) -> String {
        let fp: String = self.contract.fingerprint.chars().take(12).collect();
        let mut lines = vec![format!(
            "{} {}@{} ({}, fingerprint {})",
            if self.ok() { "✓" } else { "✗" },
            self.contract.model,
            self.contract.version,
            self.contract.kind,
            fp
        )];
        lines.extend(self.errors.iter().map(|e| format!("  error: {}", e)));
        lines.extend(self.warnings.iter().map(|w| format!("  warning: {}", w)));
        lines.join("\n")
    }

    /// `Err(ContractMismatch)` when there are structural differences.
    pub fn into_result(self) -> Result<ContractCheck, Error> {
        if self.ok() {
            return Ok(self);
        }
        let lines: Vec<String> = self.errors.iter().map(|e| format!("  - {}", e)).collect();
        Err(Error::Model(Box::new(ModelError {
            kind: ModelErrorKind::ContractMismatch,
            code: "contract_mismatch".into(),
            message: format!(
                "{}@{} doesn't match your {} typing:\n{}",
                self.contract.model,
                self.contract.version,
                self.contract.kind,
                lines.join("\n")
            ),
            status: 0,
            cause: None,
            check: Some(Box::new(self)),
        })))
    }
}

/// Sorted keys (by code point), no whitespace, only `"`, `\` and control characters escaped:
/// what `JSON.stringify` and Python's `json.dumps(..., ensure_ascii=False)` produce.
pub fn canonical_json(value: &Value) -> String {
    let mut out = String::new();
    write_canonical(&mut out, value);
    out
}

fn write_canonical(out: &mut String, value: &Value) {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push(':');
                write_canonical(out, &map[k.as_str()]);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(out, item);
            }
            out.push(']');
        }
        other => out.push_str(&serde_json::to_string(other).unwrap_or_default()),
    }
}

/// The lowercase hex SHA-256 of `structure`'s canonical JSON.
pub fn fingerprint(structure: &Value) -> String {
    hex::encode(Sha256::digest(canonical_json(structure).as_bytes()))
}

pub(crate) fn decision_structure<'a>(
    questions: impl Iterator<Item = (&'a str, &'a str, &'a [String])>,
) -> Value {
    let mut out = Map::new();
    for (name, kind, options) in questions {
        out.insert(name.to_string(), json!({"type": kind, "options": options}));
    }
    Value::Object(out)
}

pub(crate) fn router_structure(candidates: &[String], fallback: Option<&str>) -> Value {
    let mut sorted = candidates.to_vec();
    sorted.sort();
    json!({"candidates": sorted, "fallback": fallback})
}

fn text(v: &Value, key: &str) -> String {
    v.get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string()
}

fn strings(v: Option<&Value>) -> Vec<String> {
    v.and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .map(|x| {
                    x.as_str()
                        .map(str::to_string)
                        .unwrap_or_else(|| x.to_string())
                })
                .collect()
        })
        .unwrap_or_default()
}

impl ArtifactFormat {
    pub(crate) fn model_kind(&self) -> &'static str {
        match self {
            Self::DecisionBundle => "decision",
            Self::RouterBundle => "router",
            Self::EncoderSafetensors => "embedding",
            _ => "chat",
        }
    }
}

/// A version's contract: its `contract` field when the server sends one, else derived from its
/// adapter (and `definitions`: the artifact manifest's question wording).
pub fn contract_from_version(
    model: &str,
    org: &str,
    version: &Value,
    definitions: Option<&Value>,
) -> Result<Contract, String> {
    let mut name = text(version, "name");
    if name.is_empty() {
        name = text(version, "id");
    }
    let adapter = version.get("adapter").cloned().unwrap_or(Value::Null);
    let sent = version
        .get("contract")
        .filter(|c| c.get("kind").and_then(Value::as_str).is_some());
    let artifact = adapter
        .get("source")
        .and_then(|s| s.get("artifact_id"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let kind = match sent {
        Some(c) => text(c, "kind"),
        None => ArtifactFormat::from(adapter["format"].as_str().unwrap_or_default())
            .model_kind()
            .into(),
    };
    let mut contract = Contract {
        kind: kind.clone(),
        model: model.to_string(),
        version: sent
            .map(|c| text(c, "version"))
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| name.clone()),
        version_id: sent
            .map(|c| text(c, "version_id"))
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| text(version, "id")),
        fingerprint: String::new(),
        input: if kind == "decision" {
            "state"
        } else if kind == "embedding" {
            "text"
        } else {
            "messages"
        }
        .into(),
        questions: vec![],
        candidates: vec![],
        fallback: None,
        base_model: None,
        embedding: None,
        artifact,
        served_as: format!("{}/{}/{}", org, model, name),
    };
    match kind.as_str() {
        "decision" => {
            let raw = match sent {
                Some(c) => c.get("decision").and_then(|d| d.get("questions")),
                None => adapter.get("questions"),
            };
            let raw = raw
                .and_then(Value::as_object)
                .filter(|m| !m.is_empty())
                .ok_or_else(|| {
                    format!("{}'s version {} lists no trained questions", model, name)
                })?;
            for (q, v) in raw {
                let def = definitions.and_then(|d| d.get(q));
                contract.questions.push(contract_question(q, v, def)?);
            }
            contract.fingerprint = fingerprint(&decision_structure(
                contract
                    .questions
                    .iter()
                    .map(|q| (q.name.as_str(), q.kind.as_str(), q.options.as_slice())),
            ));
        }
        "router" => {
            let (candidates, fallback) = match sent {
                Some(c) => (
                    c.get("router").and_then(|r| r.get("candidates")),
                    c.get("router").map(|r| text(r, "fallback")),
                ),
                None => (
                    adapter.get("candidates"),
                    Some(text(&adapter, "fallback_model")),
                ),
            };
            contract.candidates = strings(candidates);
            if contract.candidates.is_empty() {
                return Err(format!(
                    "{}'s version {} lists no router candidates",
                    model, name
                ));
            }
            contract.fallback = fallback.filter(|f| !f.is_empty());
            contract.fingerprint = fingerprint(&router_structure(
                &contract.candidates,
                contract.fallback.as_deref(),
            ));
        }
        "embedding" => {
            let (fields, base) = match sent {
                Some(c) => (&c["embedding"], text(&c["embedding"], "base_model")),
                None => (&adapter, text(version, "base_model_id")),
            };
            contract.base_model = Some(base).filter(|b| !b.is_empty());
            let shape = json!({
                "base_model": contract.base_model,
                "dimensions": fields["dimensions"],
                "max_seq_length": fields["max_seq_length"],
                "normalize": fields["normalize"],
                "pooling": fields["pooling"],
            });
            contract.fingerprint = fingerprint(&shape);
            contract.embedding = Some(shape);
        }
        _ => {
            let base = match sent {
                Some(c) => c.get("chat").map(|ch| text(ch, "base_model")),
                None => Some(text(version, "base_model_id")),
            };
            contract.base_model = base.filter(|b| !b.is_empty());
            contract.fingerprint = fingerprint(&json!({"base_model": contract.base_model}));
        }
    }
    Ok(contract)
}

fn contract_question(
    name: &str,
    raw: &Value,
    definition: Option<&Value>,
) -> Result<ContractQuestion, String> {
    let kind = text(raw, "type");
    let options = strings(raw.get("options"));
    if !matches!(kind.as_str(), "choice" | "noul" | "score") || options.is_empty() {
        return Err(format!("the deployed question {:?} is malformed", name));
    }
    let wording = if raw.get("criteria").is_some() {
        Some(raw)
    } else {
        definition.filter(|d| d.get("criteria").is_some())
    };
    let levels = match raw
        .get("levels")
        .filter(|l| !l.is_null())
        .or_else(|| definition.and_then(|d| d.get("levels")).filter(|l| !l.is_null()))
    {
        None => None,
        // A malformed scale can't be checked; dropping it would pass a mismatch silently.
        Some(Value::Array(l)) if kind == "score" && l.len() == options.len() => Some(l.clone()),
        Some(_) => {
            return Err(format!(
                "the deployed question {:?} has malformed levels (one per option, score questions only)",
                name
            ))
        }
    };
    Ok(match wording {
        Some(w) => ContractQuestion {
            name: name.into(),
            kind,
            options,
            instructions: w.get("instructions").cloned().unwrap_or(Value::Null),
            criteria: w.get("criteria").cloned().unwrap_or(Value::Null),
            defined: true,
            levels,
        },
        None => ContractQuestion {
            name: name.into(),
            kind,
            options,
            instructions: Value::Null,
            criteria: Value::Null,
            defined: false,
            levels,
        },
    })
}

/// Your router candidates compared with the deployed router's: one it can't choose is an error;
/// trained ones you leave out are a warning (never offered).
pub fn check_router(
    local: Option<&[String]>,
    contract: &Contract,
    fallback: Option<&str>,
) -> ContractCheck {
    let mine = local.unwrap_or(&contract.candidates);
    let errors = mine
        .iter()
        .filter(|c| !contract.candidates.contains(c))
        .map(|c| {
            format!(
                "'{}' is not a candidate the deployed router was trained on (trained: {})",
                c,
                contract.candidates.join(", ")
            )
        })
        .collect();
    let mut warnings: Vec<String> = contract
        .candidates
        .iter()
        .filter(|c| !mine.contains(c))
        .map(|c| {
            format!(
                "'{}' is a trained candidate your candidates leave out (never offered)",
                c
            )
        })
        .collect();
    if let (Some(f), Some(trained)) = (fallback, contract.fallback.as_deref()) {
        if f != trained {
            warnings.push(format!(
                "the router was trained with fallback '{}'; this handle falls back to '{}'",
                trained, f
            ));
        }
    }
    let fb = fallback.or(contract.fallback.as_deref());
    ContractCheck {
        contract: contract.clone(),
        local_fingerprint: fingerprint(&router_structure(mine, fb)),
        errors,
        warnings,
    }
}
