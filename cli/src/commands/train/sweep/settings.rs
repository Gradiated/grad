//! Combine the saved settings a run reports at submission and on later polls.
use grad_sdk::ResolvedRunConfig;
use serde::Deserialize;
use serde_json::Value;

// Inherit omitted object fields without interpreting lists. In recipe
// parameters, only interim nulls can also stand for an earlier value.
fn merge_object_fields(latest: &mut Value, previous: &Value, terminal: bool) {
    if latest.is_null() && !terminal {
        latest.clone_from(previous);
        return;
    }
    if let (Value::Object(fields), Value::Object(old)) = (latest, previous) {
        for (key, value) in old {
            if let Some(new) = fields.get_mut(key) {
                merge_object_fields(new, value, terminal);
            } else {
                fields.insert(key.clone(), value.clone());
            }
        }
    }
}

fn has_text(value: &Value) -> bool {
    value.as_str().is_some_and(|s| !s.trim().is_empty())
}

fn compatible(item: &Value, old: &Value) -> bool {
    ["dataset", "kind"]
        .iter()
        .all(|&key| old[key].is_null() || item[key].is_null() || old[key] == item[key])
}

// An unnamed partial entry can still be identified by a unique remaining
// dataset (evaluation) or kind (rubric entry).
fn matching_item(item: &Value, available: &[Option<&Value>]) -> Option<usize> {
    let identity = ["name", "dataset", "kind"]
        .into_iter()
        .find(|&key| has_text(&item[key]))?;
    let mut matches = available.iter().enumerate().filter_map(|(index, slot)| {
        let old = (*slot)?;
        (old[identity] == item[identity] && compatible(item, old)).then_some(index)
    });
    let first = matches.next()?;
    matches.next().is_none().then_some(first)
}

// A mixed list with holes can hide evaluations or rubric rules. Keep one
// copy of the last known list while it is incomplete. Only an explicit
// name can recover a hidden item, never a position or a shared dataset.
#[derive(Default)]
pub(super) struct EvalHistory(Value);

impl EvalHistory {
    pub fn reconcile(&mut self, latest: &mut Value, previous: &Value, terminal: bool) {
        if self.0.is_null() {
            if terminal || !incomplete_evals(latest) {
                return;
            }
            self.0.clone_from(&previous["checkpoint_evals"]);
        }
        if let Some(items) = latest.get_mut("checkpoint_evals") {
            recover_named(items, &mut self.0, terminal);
        }
        if terminal || !incomplete_evals(latest) {
            self.0 = Value::Null;
        }
    }
}

fn recover_named(latest: &mut Value, history: &mut Value, terminal: bool) {
    let (Some(items), Some(saved)) = (latest.as_array_mut(), history.as_array_mut()) else {
        return;
    };
    for item in items.iter_mut().filter(|item| has_text(&item["name"])) {
        let Some(old) = saved.iter_mut().find(|old| old["name"] == item["name"]) else {
            continue;
        };
        if !compatible(item, old) {
            old.clone_from(item);
            continue;
        }
        // A null limit on a reappearing evaluation is a placeholder until
        // the final response, just as it is for a continuously visible one.
        merge_object_fields(item, old, terminal);
        if let (Some(rules), Some(prior)) = (item.get_mut("rubric"), old.get_mut("rubric")) {
            recover_named(rules, prior, terminal);
        }
        if !item["rubric"].is_array() || complete_rubric(&item["rubric"]) {
            old.clone_from(item);
        }
    }
}

// Match known entries first. A null can reuse the old slot only if that
// entry has not moved elsewhere. One remaining entry is unambiguous.
fn merge_list(items: &mut [Value], prior: &[Value], final_config: Option<&Value>) {
    let mut available: Vec<_> = prior.iter().map(Some).collect();
    // Reserve named matches before using weaker identifiers, regardless of
    // response order. Merge in wire order to keep the typed view aligned.
    let mut matched = vec![None; items.len()];
    for named in [true, false] {
        for (item, slot) in items.iter().zip(&mut matched) {
            if has_text(&item["name"]) == named {
                *slot = matching_item(item, &available).and_then(|i| available[i].take());
            }
        }
    }
    // The SDK omits null objects. Only consume a typed entry for a non-null one.
    let mut typed = final_config.and_then(Value::as_array).into_iter().flatten();
    for (item, old) in items.iter_mut().zip(matched) {
        if !item.is_null() && !merge(item, old.unwrap_or(&Value::Null), typed.next()) {
            *item = Value::Null;
        }
    }
    if prior.len() == items.len() {
        for (item, slot) in items.iter_mut().zip(&mut available) {
            if item.is_null() {
                if let Some(old) = slot.take() {
                    item.clone_from(old);
                }
            }
        }
        let mut unused = available.into_iter().flatten();
        let mut missing = items.iter_mut().filter(|item| item.is_null());
        if let (Some(old), None, Some(item), None) =
            (unused.next(), unused.next(), missing.next(), missing.next())
        {
            item.clone_from(old);
        }
    }
}

// Return false for a placeholder so the parent keeps the previous value
// (including its absence). Never manufacture an artifact from an empty object.
pub(super) fn merge(latest: &mut Value, previous: &Value, final_config: Option<&Value>) -> bool {
    if let Value::Array(items) = latest {
        let prior = previous.as_array().map(Vec::as_slice).unwrap_or_default();
        merge_list(items, prior, final_config);
        // A shorter or longer list of placeholders in a progress response
        // supplies no new information. Keep the saved list, including its
        // order. Without a saved list, retain the holes as incomplete.
        if final_config.is_none()
            && !prior.is_empty()
            && !items.is_empty()
            && items.iter().all(Value::is_null)
        {
            return false;
        }
        return true;
    }
    let Some(fields) = latest.as_object_mut() else {
        return !latest.is_null();
    };
    fields.retain(|key, field| {
        let resolved = final_config.map(|config| &config[key]);
        if field.is_null() {
            // A pinned evaluation always includes its nullable limit.
            if key == "limit" && previous.get(key).is_none() {
                return true;
            }
            return resolved.is_some_and(Value::is_null);
        }
        if key == "recipe_params" {
            merge_object_fields(field, &previous[key], final_config.is_some());
            return true;
        }
        // Each optimizer beta has a fixed position. Keep a known sibling
        // in the comparison key even when the other slot is still unknown.
        if key == "betas" {
            if let Some(betas) = field.as_array_mut() {
                // An omitted trailing slot is equivalent to an explicit null.
                if betas.len() < 2 {
                    betas.resize(2, Value::Null);
                }
                for (i, beta) in betas.iter_mut().enumerate() {
                    if beta.is_null() {
                        beta.clone_from(&previous[key][i]);
                    }
                }
                return betas.iter().any(|beta| !beta.is_null());
            }
        }
        // Optimizer and adapter options can be omitted but their members
        // are non-nullable on the wire. In particular zero disables clipping.
        let clearable = resolved.filter(|_| !matches!(key.as_str(), "optimizer" | "adapter"));
        merge(field, &previous[key], clearable)
    });
    if let Some(old) = previous.as_object() {
        for (key, value) in old {
            if !fields.contains_key(key) {
                fields.insert(key.clone(), value.clone());
            }
        }
    }
    fields.values().any(|field| !field.is_null())
        || previous.as_object().is_some_and(|old| !old.is_empty())
}

// Check the wire fields before the SDK supplies defaults for omissions.
fn complete_rule(rule: &Value) -> bool {
    has_text(&rule["name"])
        && match rule["kind"].as_str() {
            Some("regex") => rule["pattern"].as_str().is_some_and(|s| !s.is_empty()),
            Some("validator") => has_text(&rule["validator"]),
            Some("judge") => has_text(&rule["model"]),
            Some("code") => true,
            _ => false,
        }
}

fn complete_rubric(rubric: &Value) -> bool {
    rubric
        .as_array()
        .is_some_and(|rules| !rules.is_empty() && rules.iter().all(complete_rule))
}

pub(super) fn incomplete_evals(raw: &Value) -> bool {
    raw["checkpoint_evals"].as_array().is_some_and(|items| {
        items.iter().any(|eval| {
            !has_text(&eval["name"])
                || !has_text(&eval["dataset"])
                || !eval["dataset_version"].as_u64().is_some_and(|v| v > 0)
                || !eval
                    .get("limit")
                    .is_some_and(|v| v.is_null() || v.as_u64().is_some_and(|n| n > 0))
                || !complete_rubric(&eval["rubric"])
        })
    })
}

// Keep unresolved list slots in the raw view for subsequent polls. We can
// still read seeds and other settings, but cannot compare this run yet.
pub(super) fn decode(raw: &Value) -> Result<(ResolvedRunConfig, bool), serde_json::Error> {
    if !incomplete_evals(raw) {
        return Ok((ResolvedRunConfig::deserialize(raw)?, true));
    }
    let mut partial = raw.clone();
    partial["checkpoint_evals"] = Value::Null;
    Ok((ResolvedRunConfig::deserialize(&partial)?, false))
}
