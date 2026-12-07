//! Your decision schema (a serde + schemars type) as decision questions.
//!
//! Each field is one question. For training, its doc comment (the JSON Schema `description`)
//! supplies the question's wording. Inference schemas can reuse the deployed wording.
//! Through JSON Schema, as every SDK converts it (tests/fixtures/contracts):
//!
//! - `bool` is a yes/no question (SystemOne `noul`);
//! - an enum of unit variants (serialized as strings) is a `choice`;
//! - an integer with `#[schemars(range(min = 1, max = 5))]` is a `score`;
//! - `#[schemars(extend("x-grad-ordinal" = true))]` makes string levels a score, and
//!   `#[schemars(extend("x-grad-options" = {"billing": "Charges, refunds"}))]` describes options.
//!
//! Anything else is a [`DecisionSchemaError`] naming the field.
//!
//! ```
//! #[derive(serde::Deserialize, schemars::JsonSchema)]
//! #[serde(rename_all = "snake_case")]
//! enum Team { Billing, Technical, Account }
//!
//! #[derive(serde::Deserialize, schemars::JsonSchema)]
//! struct Triage {
//!     /// Does this ticket need a human right now?
//!     escalate: bool,
//!     /// Which team should handle it?
//!     category: Team,
//!     /// How urgent is it?
//!     #[schemars(range(min = 1, max = 5))]
//!     urgency: u8,
//! }
//! let questions = grad::schemas::questions_of::<Triage>().unwrap();
//! assert_eq!(questions[1].kind, "choice");
//! ```

use std::fmt;

use schemars::JsonSchema;
use serde_json::{json, Map, Value};

use crate::contracts::{decision_structure, fingerprint};

const MAX_QUESTIONS: usize = 64;
const MAX_OPTIONS: usize = 255;
/// Field names a decision result keeps for its metadata in the SDKs that read answers as
/// attributes (Python, TypeScript); every SDK rejects them so a schema works in all four.
pub const RESERVED_NAMES: [&str; 9] = [
    "answers", "data", "fallback", "id", "model", "usage", "value", "values", "version",
];

/// A schema field can't be a decision question (`field` names it).
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionSchemaError {
    pub field: Option<String>,
    pub message: String,
}

impl fmt::Display for DecisionSchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for DecisionSchemaError {}

/// One question from your schema: SystemOne type, option keys, wording, and each option's value.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalQuestion {
    pub name: String,
    /// `yes_no`, `choice` or `score`.
    pub shape: String,
    /// `noul`, `choice` or `score`.
    pub kind: String,
    pub options: Vec<String>,
    pub instructions: String,
    pub criteria: Value,
    pub values: Vec<Value>,
}

impl LocalQuestion {
    /// The question as SystemOne takes it (what training with a schema sends).
    pub fn to_json(&self) -> Value {
        let mut out = json!({"type": self.kind, "instructions": self.instructions});
        if !self.criteria.is_null() {
            out["criteria"] = self.criteria.clone();
        }
        out
    }
}

/// `T`'s fields as decision questions (its JSON Schema from schemars).
pub fn questions_of<T: JsonSchema>() -> Result<Vec<LocalQuestion>, DecisionSchemaError> {
    let schema = schemars::schema_for!(T);
    decision_questions(&schema.to_value())
}

pub(crate) fn questions_for_inference<T: JsonSchema>(
) -> Result<Vec<LocalQuestion>, DecisionSchemaError> {
    let schema = schemars::schema_for!(T);
    inference_questions(&schema.to_value())
}

/// A JSON Schema document's fields as decision questions, in field order.
pub fn decision_questions(root: &Value) -> Result<Vec<LocalQuestion>, DecisionSchemaError> {
    decision_questions_impl(root, false)
}

/// Parse an inference schema, where a deployed model can supply the trained wording.
pub fn inference_questions(root: &Value) -> Result<Vec<LocalQuestion>, DecisionSchemaError> {
    decision_questions_impl(root, true)
}

fn decision_questions_impl(
    root: &Value,
    allow_missing_description: bool,
) -> Result<Vec<LocalQuestion>, DecisionSchemaError> {
    let title = root
        .get("title")
        .and_then(Value::as_str)
        .unwrap_or("schema")
        .to_string();
    let resolved = resolve(root, root, 0);
    let props = resolved
        .get("properties")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let kind = resolved.get("type");
    if (kind.is_some() && kind != Some(&json!("object"))) || props.is_empty() {
        return Err(DecisionSchemaError {
            field: None,
            message: format!(
                "{}: a decision schema is an object with at least one field.",
                title
            ),
        });
    }
    if props.len() > MAX_QUESTIONS {
        return Err(DecisionSchemaError {
            field: None,
            message: format!(
                "{} has {} fields; a decision model answers at most {} questions.",
                title,
                props.len(),
                MAX_QUESTIONS
            ),
        });
    }
    props
        .iter()
        .map(|(name, prop)| question(name, prop, root, allow_missing_description))
        .collect()
}

/// The fingerprint of your questions (docs/MODEL_CONTRACTS.md).
pub fn local_fingerprint(questions: &[LocalQuestion]) -> String {
    fingerprint(&decision_structure(
        questions
            .iter()
            .map(|q| (q.name.as_str(), q.kind.as_str(), q.options.as_slice())),
    ))
}

fn levels(n: usize) -> Vec<String> {
    (0..n).map(|i| i.to_string()).collect()
}

fn question(
    name: &str,
    prop: &Value,
    root: &Value,
    allow_missing_description: bool,
) -> Result<LocalQuestion, DecisionSchemaError> {
    let fail = |message: String| DecisionSchemaError {
        field: Some(name.to_string()),
        message,
    };
    if name.is_empty() || name.chars().count() > 200 || name.contains('.') {
        return Err(fail(format!(
            "Field '{}': question names are 1 to 200 characters without '.'.",
            name
        )));
    }
    if RESERVED_NAMES.contains(&name) {
        return Err(fail(format!(
            "Field '{}' is reserved for a decision's metadata ({}); rename the field.",
            name,
            RESERVED_NAMES.join(", ")
        )));
    }
    let schema = resolve(prop, root, 0);
    let description = schema
        .get("description")
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or_default()
        .to_string();
    if !allow_missing_description && description.is_empty() {
        return Err(fail(format!(
            "Field '{}' needs a description: it is the question the model answers (a doc comment).",
            name
        )));
    }
    let described = schema
        .get("x-grad-options")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let kind = schema.get("type").and_then(Value::as_str);
    let values: Option<Vec<Value>> = schema
        .get("enum")
        .and_then(Value::as_array)
        .cloned()
        .or_else(|| schema.get("const").map(|c| vec![c.clone()]));
    let known = |keys: &[String]| -> Result<(), DecisionSchemaError> {
        let unknown: Vec<&String> = described.keys().filter(|k| !keys.contains(k)).collect();
        if unknown.is_empty() {
            Ok(())
        } else {
            Err(fail(format!(
                "Field '{}': grad options name {:?}, which aren't its options {:?}.",
                name, unknown, keys
            )))
        }
    };

    if kind == Some("boolean") && values.is_none() {
        known(&["true".into(), "false".into()])?;
        let mut criteria = Map::new();
        for k in ["true", "false"] {
            if let Some(v) = described.get(k) {
                criteria.insert(k.into(), v.clone());
            }
        }
        let criteria = if criteria.is_empty() {
            Value::Null
        } else {
            Value::Object(criteria)
        };
        return Ok(LocalQuestion {
            name: name.into(),
            shape: "yes_no".into(),
            kind: "noul".into(),
            options: vec!["true".into(), "false".into()],
            instructions: description,
            criteria,
            values: vec![json!(true), json!(false)],
        });
    }
    if let Some(values) = values
        .as_ref()
        .filter(|v| !v.is_empty() && v.iter().all(Value::is_string))
    {
        let strs: Vec<String> = values
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        let mut unique = strs.clone();
        unique.sort();
        unique.dedup();
        if unique.len() != strs.len() || !(2..=MAX_OPTIONS).contains(&strs.len()) {
            return Err(fail(format!(
                "Field '{}': a choice needs 2 to {} distinct options.",
                name, MAX_OPTIONS
            )));
        }
        known(&strs)?;
        if schema.get("x-grad-ordinal") == Some(&json!(true)) {
            let criteria = strs
                .iter()
                .map(|s| {
                    described
                        .get(s)
                        .and_then(Value::as_str)
                        .filter(|d| !d.is_empty())
                        .unwrap_or(s)
                        .to_string()
                })
                .collect::<Vec<_>>();
            return Ok(LocalQuestion {
                name: name.into(),
                shape: "score".into(),
                kind: "score".into(),
                options: levels(strs.len()),
                instructions: description,
                criteria: json!(criteria),
                values: values.clone(),
            });
        }
        let mut criteria = Map::new();
        for s in &strs {
            criteria.insert(s.clone(), described.get(s).cloned().unwrap_or(Value::Null));
        }
        return Ok(LocalQuestion {
            name: name.into(),
            shape: "choice".into(),
            kind: "choice".into(),
            options: strs,
            instructions: description,
            criteria: Value::Object(criteria),
            values: values.clone(),
        });
    }
    if let Some(values) = values.as_ref().filter(|v| !v.is_empty()) {
        let mut ints: Vec<i64> = values
            .iter()
            .map(integer)
            .collect::<Option<_>>()
            .ok_or_else(|| {
                fail(format!(
                    "Field '{}': enum values must all be strings or all integers.",
                    name
                ))
            })?;
        ints.sort();
        ints.dedup();
        return score(name, description, ints, &described, &known);
    }
    if kind == Some("integer") {
        let low = bound(&schema, "minimum", "exclusiveMinimum", 1);
        let high = bound(&schema, "maximum", "exclusiveMaximum", -1);
        let (Some(low), Some(high)) = (low, high) else {
            return Err(fail(format!("Field '{}': an integer is a score question only with bounds (#[schemars(range(min = 1, max = 5))]) or as an enum of integers.", name)));
        };
        // Checked before building the levels: an unbounded int has billions.
        let count = high as i128 - low as i128 + 1;
        if !(2..=MAX_OPTIONS as i128).contains(&count) {
            return Err(fail(format!(
                "Field '{}': a score needs 2 to {} levels, got {}.",
                name, MAX_OPTIONS, count
            )));
        }
        return score(
            name,
            description,
            (low..=high).collect(),
            &described,
            &known,
        );
    }
    let shown = kind.map(str::to_string).unwrap_or_else(|| {
        if schema.get("properties").is_some() {
            "object".into()
        } else {
            "this type".into()
        }
    });
    Err(fail(format!("Field '{}' ({}) can't be a decision question: use bool (yes/no), an enum (choice), or a bounded integer (score).", name, shown)))
}

fn score(
    name: &str,
    description: String,
    values: Vec<i64>,
    described: &Map<String, Value>,
    known: &dyn Fn(&[String]) -> Result<(), DecisionSchemaError>,
) -> Result<LocalQuestion, DecisionSchemaError> {
    if !(2..=MAX_OPTIONS).contains(&values.len()) {
        return Err(DecisionSchemaError {
            field: Some(name.into()),
            message: format!(
                "Field '{}': a score needs 2 to {} levels, got {}.",
                name,
                MAX_OPTIONS,
                values.len()
            ),
        });
    }
    let keys: Vec<String> = values.iter().map(i64::to_string).collect();
    known(&keys)?;
    let criteria: Vec<String> = keys
        .iter()
        .map(|k| {
            described
                .get(k)
                .and_then(Value::as_str)
                .filter(|d| !d.is_empty())
                .unwrap_or(k)
                .to_string()
        })
        .collect();
    Ok(LocalQuestion {
        name: name.into(),
        shape: "score".into(),
        kind: "score".into(),
        options: levels(values.len()),
        instructions: description,
        criteria: json!(criteria),
        values: values.into_iter().map(Value::from).collect(),
    })
}

fn integer(v: &Value) -> Option<i64> {
    v.as_i64()
        .or_else(|| v.as_f64().filter(|f| f.fract() == 0.0).map(|f| f as i64))
}

fn bound(schema: &Map<String, Value>, inclusive: &str, exclusive: &str, step: i64) -> Option<i64> {
    schema
        .get(inclusive)
        .and_then(integer)
        // Checked: an exclusive bound at i64::MAX/MIN has no integer beyond it (no bound).
        .or_else(|| {
            schema
                .get(exclusive)
                .and_then(integer)
                .and_then(|n| n.checked_add(step))
        })
}

/// `schema` with `$ref`s, single `allOf` wrappers and nullable `anyOf`/`oneOf` unwrapped; outer keys win.
fn resolve(schema: &Value, root: &Value, depth: usize) -> Map<String, Value> {
    let Some(s) = schema.as_object().filter(|_| depth <= 16) else {
        return Map::new();
    };
    let mut out = Map::new();
    if let Some(r) = s.get("$ref").and_then(Value::as_str) {
        out = resolve(&pointer(root, r), root, depth + 1);
    }
    let mut union = false;
    for key in ["allOf", "anyOf", "oneOf"] {
        if let Some(parts) = s.get(key).and_then(Value::as_array) {
            let real: Vec<&Value> = parts
                .iter()
                .filter(|p| p.get("type") != Some(&json!("null")))
                .collect();
            if real.len() == 1 {
                out = resolve(real[0], root, depth + 1);
            } else if !real.is_empty() {
                union = true;
            }
        }
    }
    for (k, v) in s {
        if !matches!(k.as_str(), "$ref" | "allOf" | "anyOf" | "oneOf") {
            out.insert(k.clone(), v.clone());
        }
    }
    if let Some(types) = out.get("type").and_then(Value::as_array).cloned() {
        let kept: Vec<Value> = types.into_iter().filter(|t| t != "null").collect();
        out.insert(
            "type".into(),
            if kept.len() == 1 {
                kept[0].clone()
            } else {
                json!("union")
            },
        );
    }
    if union {
        out.insert("type".into(), json!("union"));
    }
    out
}

fn pointer(root: &Value, reference: &str) -> Value {
    reference
        .strip_prefix('#')
        .and_then(|p| root.pointer(p))
        .cloned()
        .unwrap_or(Value::Null)
}
