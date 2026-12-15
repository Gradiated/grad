//! Decision models fit one head per question. Question shape must agree
//! across a recipe schema and all records that supply their own wording.
use crate::{
    invalid,
    records::{Counts, Split},
    render::{array, text_tokens},
    Result,
};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

fn label(v: &Value) -> String {
    v.as_str().map_or_else(|| v.to_string(), str::to_owned)
}

fn level(v: &Value) -> Result<String> {
    if v.is_number() || v.is_string() {
        let text = label(v);
        if let Ok(n) = text.trim().parse::<f64>() {
            if n.is_finite() {
                return Ok(format!("n:{}", n + 0.));
            }
        } else {
            return Ok(format!("s:{text}"));
        }
    }
    Err(invalid("Score levels must be strings or finite numbers"))
}

#[derive(PartialEq)]
enum Question {
    Noul,
    Choice(Vec<String>),
    Score {
        names: Vec<String>,
        levels: Vec<String>,
        range: Option<(i64, i64)>,
    },
}

impl Question {
    fn parse(name: &str, q: &Value) -> Result<Self> {
        if name.contains('.') || !(1..=200).contains(&name.encode_utf16().count()) {
            return Err(invalid(
                "Expected a question name with 1–200 characters without periods",
            ));
        }
        let kind = q
            .get("type")
            .or_else(|| q.get("kind"))
            .and_then(Value::as_str);
        if kind != Some("score") && q.get("levels").is_some() {
            return Err(invalid("Only score questions accept levels"));
        }
        let criteria = &q["criteria"];
        let names = || array(criteria).iter().map(label).collect::<Vec<_>>();
        let count = |n| {
            if (2..=255).contains(&n) {
                Ok(())
            } else {
                Err(invalid(format!("Question '{name}' needs 2–255 options")))
            }
        };
        match kind {
            Some("noul") => {
                if !criteria.is_null()
                    && !criteria
                        .as_object()
                        .is_some_and(|o| o.keys().all(|k| k == "true" || k == "false"))
                {
                    return Err(invalid("Yes/no criteria may describe only true and false"));
                }
                Ok(Self::Noul)
            }
            Some("choice") => {
                let choices = criteria
                    .as_object()
                    .map_or_else(names, |o| o.keys().cloned().collect());
                count(choices.len())?;
                Ok(Self::Choice(choices))
            }
            Some("score") => {
                let mut names = names();
                let mut range = None;
                if let Some(raw) = q.get("score_range") {
                    let bounds = serde_json::from_value::<[i64; 2]>(raw.clone())
                        .map_err(|_| invalid("Expected an integer score range"))?;
                    let [min, max] = bounds;
                    if max <= min || min.abs_diff(max) > 100 {
                        return Err(invalid("Score range needs 2–101 levels"));
                    }
                    if names.is_empty() {
                        names = (min..=max).map(|i| i.to_string()).collect();
                    }
                    if names.len() != min.abs_diff(max) as usize + 1 {
                        return Err(invalid("Criteria do not match score_range"));
                    }
                    range = Some((min, max));
                }
                count(names.len())?;
                let mut levels = Vec::new();
                if let Some(raw) = q.get("levels") {
                    levels = array(raw).iter().map(level).collect::<Result<_>>()?;
                    if range.is_some()
                        || levels.len() != names.len()
                        || levels.iter().collect::<BTreeSet<_>>().len() != levels.len()
                    {
                        return Err(invalid(
                            "Provide one distinct level per score criterion and omit score_range",
                        ));
                    }
                }
                Ok(Self::Score {
                    names,
                    levels,
                    range,
                })
            }
            _ => Err(invalid(format!(
                "Question '{name}' needs type choice, noul or score"
            ))),
        }
    }

    fn accepts(&self, value: &Value) -> bool {
        match self {
            Self::Noul => {
                value.is_boolean() || value.as_f64().is_some_and(|n| (0.0..=1.0).contains(&n))
            }
            Self::Choice(choices) => choices.contains(&label(value)),
            Self::Score {
                names,
                levels,
                range,
            } => {
                if !levels.is_empty() {
                    return level(value).is_ok_and(|key| levels.contains(&key));
                }
                if let (Some((min, max)), Some(n)) = (range, value.as_i64()) {
                    return (*min..=*max).contains(&n);
                }
                names.contains(&label(value))
                    || (!names.iter().any(|s| s.trim().parse::<f64>().is_ok())
                        && value.as_u64().is_some_and(|n| n < names.len() as u64))
            }
        }
    }
}

pub fn normalize(raw: &Value) -> Result<Value> {
    let questions = raw
        .as_object()
        .filter(|o| (1..=64).contains(&o.len()))
        .ok_or_else(|| invalid("recipe.questions must contain 1–64 questions"))?;
    let mut result = json!({});
    for (name, q) in questions {
        let fields = q
            .as_object()
            .ok_or_else(|| invalid("Expected question object"))?;
        if fields
            .keys()
            .any(|k| !matches!(k.as_str(), "type" | "instructions" | "criteria" | "levels"))
        {
            return Err(invalid(format!("Unknown field in question '{name}'")));
        }
        let mut normalized = json!({"type":q["type"]});
        if let Some(v) = q.get("instructions") {
            normalized["instructions"] = v.clone();
        }
        if !q["criteria"].is_null() {
            normalized["criteria"] = if q["type"] == "choice" && q["criteria"].is_array() {
                Value::Object(
                    array(&q["criteria"])
                        .iter()
                        .map(|k| (label(k), Value::Null))
                        .collect(),
                )
            } else {
                q["criteria"].clone()
            };
        }
        if let Some(v) = q.get("levels") {
            normalized["levels"] = v.clone();
        }
        Question::parse(name, &normalized)?;
        result[name] = normalized;
    }
    Ok(result)
}

pub fn measure(
    params: &Value,
    model: &Value,
    records: &[Value],
    split: &Split,
    warnings: &mut Vec<String>,
) -> Result<Counts> {
    let mut counts = Counts::new(params["max_seq_len"].as_u64().unwrap() as usize);
    let mut shapes = BTreeMap::new();
    let mut wording = Map::new();
    let mut missing = 0;
    let cpt = model["chars_per_token"].as_f64().unwrap();
    let tokens = |v: &Value| text_tokens(&label(v), cpt);
    let schema = params["questions"].as_object();
    for q in schema
        .into_iter()
        .chain(records.iter().filter_map(|r| r["questions"].as_object()))
    {
        for (name, spec) in q {
            let shape = Question::parse(name, spec)?;
            if shapes.get(name).is_some_and(|prior| prior != &shape) {
                return Err(invalid(format!(
                    "Inconsistent question definition for '{name}'"
                )));
            }
            shapes.insert(name, shape);
            wording.entry(name).or_insert_with(
                || json!({"instructions":spec["instructions"],"criteria":spec["criteria"]}),
            );
        }
    }
    if shapes.len() > 64 || Value::Object(wording).to_string().len() > 256 * 1024 {
        return Err(invalid(
            "Decision questions exceed the 64 question or 256 KiB wording limit",
        ));
    }
    for (record, &eval) in records.iter().zip(&split.held) {
        let Some(q) = record["questions"].as_object().or(schema) else {
            continue;
        };
        let answers = &record["expected_output"];
        if !answers.is_null() && !answers.is_object() {
            return Err(invalid(
                "expected_output must map question names to answers",
            ));
        }
        if let Some(fields) = answers.as_object() {
            if fields.keys().any(|k| !q.contains_key(k)) {
                return Err(invalid("Answer names an unknown decision question"));
            }
        }
        let Some(state) = record
            .get("state")
            .or_else(|| record.get("messages").filter(|v| !array(v).is_empty()))
        else {
            continue;
        };
        let state = tokens(state);
        let mut blocks = Vec::new();
        let mut once = state;
        for (name, spec) in q {
            let block = 64 + tokens(spec);
            once += block;
            if answers[name].is_null() {
                if !record["questions"].is_object() {
                    missing += 1;
                }
                continue;
            }
            if !shapes[name].accepts(&answers[name]) {
                return Err(invalid(format!(
                    "Invalid answer for decision question '{name}'"
                )));
            }
            blocks.push(state + block);
        }
        if blocks.is_empty() {
            continue;
        }
        counts.usable += 1;
        let reads = if once <= 3000 { 2 } else { 1 };
        if blocks.iter().any(|b| b * reads > counts.limit) {
            counts.truncated += usize::from(!eval);
            continue;
        }
        let total = blocks.iter().sum::<usize>() * reads;
        if eval {
            counts.eval_tokens += total;
        } else {
            counts.tokens += total;
            counts.trained += total;
            counts.items += blocks.len();
        }
    }
    if counts.items == 0 {
        return Err(invalid(
            "No trainable decision questions fit the selected context",
        ));
    }
    if missing > 0 {
        warnings.push(format!("{missing} answers are missing across the sampled records (a question a record doesn't answer is masked out of training)."));
    }
    split.warn_if_empty(warnings);
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_labels_match_trainer() {
        let table: Value =
            serde_json::from_str(include_str!("../../spec/fixtures/score_labels.json")).unwrap();
        for row in array(&table["cases"]) {
            let question = Question::parse("score", &row["question"]).unwrap();
            assert_eq!(
                question.accepts(&row["answer"]),
                !row["index"].is_null(),
                "{row}"
            );
        }
    }
}
