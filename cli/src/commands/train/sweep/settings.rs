//! Combine the saved settings a run reports at submission and on later polls.
use grad_sdk::ResolvedRunConfig;
use serde::Deserialize;
use serde_json::Value;

// Recipe lists are opaque. In objects, interim nulls preserve saved values
// while explicit final nulls are part of the recipe.
fn merge_recipe_params(latest: &mut Value, previous: &Value, terminal: bool) {
    if latest.is_null() && !terminal {
        latest.clone_from(previous);
        return;
    }
    if let (Value::Object(fields), Value::Object(old)) = (latest, previous) {
        for (key, value) in old {
            if let Some(new) = fields.get_mut(key) {
                merge_recipe_params(new, value, terminal);
            } else {
                fields.insert(key.clone(), value.clone());
            }
        }
    }
}

// Evals and rubric entries have names. An unnamed partial eval or logger
// can still be identified by a unique dataset or kind, respectively.
fn matching_item(item: &Value, prior: &[Value]) -> Option<usize> {
    let identity = ["name", "dataset", "kind"]
        .into_iter()
        .find(|&key| item[key].as_str().is_some_and(|s| !s.is_empty()))?;
    let mut matches = prior.iter().enumerate().filter(|(_, old)| {
        old[identity] == item[identity]
            && ["dataset", "kind"]
                .iter()
                .all(|&key| old[key].is_null() || item[key].is_null() || old[key] == item[key])
    });
    let (first, _) = matches.next()?;
    matches.next().is_none().then_some(first)
}

// Match known entries first. A null can reuse the old slot only if that
// entry has not moved elsewhere. One remaining entry is unambiguous.
fn merge_list(items: &mut [Value], prior: &[Value], final_config: Option<&Value>) -> bool {
    let mut available: Vec<_> = prior.iter().map(Some).collect();
    // The SDK omits null objects. Only consume a typed entry for a non-null one.
    let mut typed = final_config.and_then(Value::as_array).into_iter().flatten();
    for item in items.iter_mut().filter(|item| !item.is_null()) {
        let old = matching_item(item, prior)
            .and_then(|i| available[i].take())
            .unwrap_or(&Value::Null);
        if !merge(item, old, typed.next()) {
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
    items.is_empty() || items.iter().any(|item| !item.is_null())
}

// Return false for a placeholder so the parent keeps the previous value
// (including its absence). Never manufacture an artifact from an empty object.
pub(super) fn merge(latest: &mut Value, previous: &Value, final_config: Option<&Value>) -> bool {
    if let Value::Array(items) = latest {
        let prior = previous.as_array().map(Vec::as_slice).unwrap_or_default();
        return merge_list(items, prior, final_config);
    }
    let Some(fields) = latest.as_object_mut() else {
        return !latest.is_null();
    };
    fields.retain(|key, field| {
        let resolved = final_config.map(|config| &config[key]);
        if field.is_null() {
            return resolved.is_some_and(Value::is_null);
        }
        if key == "recipe_params" {
            merge_recipe_params(field, &previous[key], final_config.is_some());
            return true;
        }
        // Each optimizer beta has a fixed position. Keep a known sibling
        // in the comparison key even when the other slot is still unknown.
        if key == "betas" {
            if let Some(betas) = field.as_array_mut() {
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

pub(super) fn incomplete_lists(raw: &Value) -> bool {
    fn missing(list: &Value) -> bool {
        list.as_array().is_some_and(|items| {
            items
                .iter()
                .any(|item| item.is_null() || missing(&item["rubric"]))
        })
    }
    missing(&raw["checkpoint_evals"]) || missing(&raw["loggers"])
}

// Keep unresolved list slots in the raw view for subsequent polls. We can
// still read seeds and other settings, but cannot compare this run yet.
pub(super) fn decode(raw: &Value) -> Result<(ResolvedRunConfig, bool), serde_json::Error> {
    if !incomplete_lists(raw) {
        return Ok((ResolvedRunConfig::deserialize(raw)?, true));
    }
    let mut partial = raw.clone();
    partial["checkpoint_evals"] = Value::Null;
    partial["loggers"] = Value::Null;
    Ok((ResolvedRunConfig::deserialize(&partial)?, false))
}
