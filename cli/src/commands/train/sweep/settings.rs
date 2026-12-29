//! Combine the saved settings a run reports at submission and on later polls.
use grad_sdk::ResolvedRunConfig;
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;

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

// Keep the last shape of each evaluation, including unresolved rubric
// slots. A later poll can recover a hidden rule by name, but cannot infer
// the whole rubric just because the evaluation itself reappeared.
#[derive(Default)]
pub(super) struct EvalHistory(BTreeMap<String, SavedEval>);

#[derive(Default)]
struct SavedEval {
    latest: Value,
    rules: BTreeMap<String, SavedRule>,
}

#[derive(Default)]
struct SavedRule {
    current: Value,
    replacement: Option<Value>,
}

impl EvalHistory {
    pub fn reconcile(&mut self, latest: &mut Value, previous: &Value, terminal: bool) {
        if self.0.is_empty() {
            if terminal || !incomplete_evals(latest) {
                return;
            }
            self.remember(previous);
        }
        if let Some(items) = latest
            .get_mut("checkpoint_evals")
            .and_then(Value::as_array_mut)
        {
            for item in items {
                if let Some(saved) = item["name"].as_str().and_then(|name| self.0.get_mut(name)) {
                    saved.recover(item, terminal);
                }
            }
        }
        if terminal || !incomplete_evals(latest) {
            self.0.clear();
        } else {
            self.remember(latest);
        }
    }

    fn remember(&mut self, config: &Value) {
        remember_named(&config["checkpoint_evals"], &mut self.0, |saved, item| {
            if !compatible(item, &saved.latest) {
                saved.rules.clear();
            }
            remember_named(&item["rubric"], &mut saved.rules, |saved, rule| {
                saved.current.clone_from(rule);
                saved.replacement = None;
            });
            // An incomplete rubric never rolls back a confirmed limit or version.
            saved.latest.clone_from(item);
        });
    }
}

// A fully named list establishes membership even when some details are
// missing. Only a hole can still refer to a name outside the current list.
fn remember_named<T: Default>(
    list: &Value,
    saved: &mut BTreeMap<String, T>,
    update: impl Fn(&mut T, &Value),
) {
    let Some(items) = list.as_array() else {
        return;
    };
    if !items.is_empty() && items.iter().all(|item| has_text(&item["name"])) {
        saved.retain(|name, _| items.iter().any(|item| item["name"] == name.as_str()));
    }
    for item in items {
        if let Some(name) = item["name"].as_str().filter(|s| !s.trim().is_empty()) {
            update(saved.entry(name.to_owned()).or_default(), item);
        }
    }
}

impl SavedEval {
    fn recover(&mut self, item: &mut Value, terminal: bool) {
        if !compatible(item, &self.latest) {
            return;
        }
        merge_object_fields(item, &self.latest, terminal);
        if let Some(rules) = item.get_mut("rubric").and_then(Value::as_array_mut) {
            // As in merge(), an all-placeholder progress list says nothing
            // about membership or length. A hidden eval has no slot to inherit.
            if !terminal && rules.iter().all(Value::is_null) {
                if let Some(prior) = self.latest["rubric"].as_array() {
                    rules.clone_from(prior);
                }
            }
            for rule in rules {
                if let Some(saved) = rule["name"]
                    .as_str()
                    .and_then(|name| self.rules.get_mut(name))
                {
                    saved.recover(rule, terminal);
                }
            }
        }
    }
}

impl SavedRule {
    fn recover(&mut self, rule: &mut Value, terminal: bool) {
        if let Some(replacement) = &self.replacement {
            // Until the kind is settled, a standalone weight applies to both
            // candidates. A weight reported with a kind belongs only to it.
            let shared = !terminal && shared_rule_fields(rule);
            if shared && !rule["weight"].is_null() {
                self.current["weight"].clone_from(&rule["weight"]);
            }
            if shared || continues_replacement(rule, replacement) {
                merge_object_fields(rule, replacement, terminal);
            }
        }
        if compatible(rule, &self.current) {
            merge_object_fields(rule, &self.current, terminal);
        } else if !terminal && !complete_rule(rule) && complete_rule(&self.current) {
            // Preserve the new kind's fields without counting this unresolved
            // slot or overwriting the last complete rule of the same name.
            self.replacement = Some(rule.take());
        }
    }
}

fn shared_rule_fields(rule: &Value) -> bool {
    rule.as_object().is_some_and(|fields| {
        fields
            .iter()
            .all(|(key, value)| value.is_null() || matches!(key.as_str(), "name" | "weight"))
    })
}

fn continues_replacement(rule: &Value, replacement: &Value) -> bool {
    if has_text(&rule["kind"]) {
        return rule["kind"] == replacement["kind"];
    }
    match replacement["kind"].as_str() {
        Some("regex") => !rule["pattern"].is_null() || !rule["flags"].is_null(),
        Some("judge") => !rule["model"].is_null() || !rule["prompt"].is_null(),
        Some("validator") => !rule["validator"].is_null(),
        _ => false,
    }
}

// Match known entries first. A null can reuse the old slot only if that
// entry has not moved elsewhere. One remaining entry is unambiguous.
fn merge_list(items: &mut [Value], prior: &[Value], confirmed: Option<&Value>) {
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
    let mut typed = confirmed.and_then(Value::as_array).into_iter().flatten();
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
pub(super) fn merge(latest: &mut Value, previous: &Value, confirmed: Option<&Value>) -> bool {
    if let Value::Array(items) = latest {
        let prior = previous.as_array().map(Vec::as_slice).unwrap_or_default();
        merge_list(items, prior, confirmed);
        // An empty or all-null progress list cannot replace a saved list.
        // Without prior data, retain any holes as incomplete.
        return confirmed.is_some() || prior.is_empty() || items.iter().any(|item| !item.is_null());
    }
    let Some(fields) = latest.as_object_mut() else {
        return !latest.is_null();
    };
    fields.retain(|key, field| {
        let resolved = confirmed.map(|config| &config[key]);
        if field.is_null() {
            return resolved.is_some_and(Value::is_null);
        }
        if key == "recipe_params" {
            merge_object_fields(field, &previous[key], confirmed.is_some());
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
