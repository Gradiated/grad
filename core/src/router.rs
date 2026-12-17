//! Router groups are prompts, not rows. Keep model replies together across
//! folds and average repeated observations within each group before scoring.
use crate::{
    invalid,
    records::{prompt, Counts, Split},
    render::{json_text, Renderer},
    request::Recipe,
    schedule::round,
    Result,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

fn group_id(r: &Value) -> String {
    if let Some(id) = r["group_id"].as_str() {
        return id.to_owned();
    }
    let mut turns = Value::Array(prompt(r));
    turns.sort_all_objects();
    let digest = Sha256::digest(json_text(&turns));
    format!("prompt:{}", &format!("{digest:x}")[..24])
}

fn session(r: &Value) -> Option<&str> {
    r["session_id"].as_str().filter(|s| !s.is_empty())
}

pub fn keys(records: &[Value], strategy: &str) -> Vec<String> {
    let mut keys: Vec<_> = records.iter().map(group_id).collect();
    if strategy == "by_session" {
        let mut sessions: BTreeMap<String, BTreeSet<&str>> = BTreeMap::new();
        for (r, key) in records.iter().zip(&keys) {
            if let Some(s) = session(r) {
                sessions.entry(key.clone()).or_default().insert(s);
            }
        }
        for key in &mut keys {
            if let Some(names) = sessions.get(key).filter(|names| names.len() == 1) {
                *key = names.first().unwrap().to_string();
            }
        }
    }
    keys
}

#[derive(Default)]
struct Group {
    sessions: BTreeSet<String>,
    scores: BTreeMap<String, Vec<f64>>,
    length: usize,
}

#[derive(Default)]
struct Model {
    records: usize,
    missing: usize,
    priced: bool,
    means: Vec<f64>,
    train: Vec<f64>,
}

impl Model {
    fn quality(&self) -> f64 {
        if self.train.is_empty() {
            -1.
        } else {
            self.train.iter().sum::<f64>() / self.train.len() as f64
        }
    }
}

fn model_name(raw: &str) -> String {
    raw.trim().to_lowercase()
}

fn scores(record: &Value, r: &Recipe) -> Result<Vec<(String, f64)>> {
    let Some(scores) = record["scores"].as_object() else {
        return Ok(vec![]);
    };
    let names = r.candidates.as_ref().or(r.models.as_ref());
    let mut obs = Vec::new();
    if let Some(id) = record["metadata"]["model"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
    {
        let score = if let Some(key) = &r.rubric {
            scores.get(key)
        } else if scores.len() == 1 {
            scores.values().next()
        } else {
            None
        };
        if let Some(value) = score {
            obs.push((id, value));
        }
    } else {
        obs.extend(
            scores
                .iter()
                .filter(|(k, _)| names.is_some() || k.contains(['/', '@']))
                .map(|(k, v)| (k.as_str(), v)),
        );
    }
    let [min, max] = r.score_range.unwrap_or([0., 1.]);
    obs.into_iter()
        .filter(|(id, _)| {
            names.is_none_or(|ns| {
                ns.iter()
                    .any(|name| name.trim().eq_ignore_ascii_case(id.trim()))
            })
        })
        .map(|(id, v)| {
            let value = v
                .as_f64()
                .or_else(|| v.as_bool().map(|b| if b { 1. } else { 0. }))
                .ok_or_else(|| invalid("Invalid router score"))?;
            let score = (value - min) / (max - min);
            if !(0.0..=1.0).contains(&score) {
                return Err(invalid(format!("Router scores must be in [{min}, {max}]")));
            }
            Ok((model_name(id), score))
        })
        .collect()
}

fn prompt_tokens(renderer: &Renderer<'_>, prompt: &[Value]) -> Result<usize> {
    Ok(renderer.chat(prompt, &[])?.total + 3)
}

/// The router consumes a prompt once per group. A preview may contain just
/// one candidate, so the set of model IDs is checked only by dataset planning.
pub(super) fn preview(record: &Value, recipe: &Recipe, model: &Value) -> Result<usize> {
    let chat = prompt(record);
    if chat.is_empty() || (!recipe.labelled && scores(record, recipe)?.is_empty()) {
        return Err(invalid("Router records need a prompt and model scores"));
    }
    let limit = recipe.params(model)?["max_seq_len"].as_u64().unwrap() as usize;
    Ok(prompt_tokens(&Renderer::new(recipe, model)?, &chat)?.min(limit))
}

pub fn measure(
    r: &Recipe,
    model: &Value,
    records: &[Value],
    split: &Split,
    params: &mut Value,
    warnings: &mut Vec<String>,
) -> Result<Counts> {
    let mut counts = Counts::new(params["max_seq_len"].as_u64().unwrap() as usize);
    let render = Renderer::new(r, model)?;
    let mut summary_renderer = Renderer::new(r, model)?;
    summary_renderer.cpt = 4.;
    let mut sessions = BTreeMap::new();
    let mut groups: BTreeMap<(bool, String), Group> = BTreeMap::new();
    let mut models: BTreeMap<String, Model> = BTreeMap::new();
    let mut missing = 0;
    if r.candidates.is_some() && r.models.is_some() && r.candidates != r.models {
        return Err(invalid("recipe.candidates and recipe.models differ"));
    }
    if r.labelled && r.score_range.is_some() {
        return Err(invalid(
            "Omit recipe.score_range when a rubric labels scores in [0, 1].",
        ));
    }
    if r.score_range.is_some_and(|[min, max]| min >= max) {
        return Err(invalid("Expected an increasing recipe.score_range"));
    }
    if let Some([min, max]) = r.score_range.filter(|v| *v != [0., 1.]) {
        params["score_range"] = json!([min, max]);
    }
    if let Some(drop) = r.max_quality_drop {
        if !(0.0..=0.5).contains(&drop) {
            return Err(invalid("Expected 0 <= max_quality_drop <= 0.5"));
        }
        params["max_quality_drop"] = json!(drop);
    }
    if let Some(key) = &r.rubric {
        params["rubric"] = json!(key);
    }
    for (record, &eval) in records.iter().zip(&split.held) {
        let session = session(record);
        if let Some(id) = session {
            *sessions.entry(id).or_insert(0usize) += 1;
        }
        let prompt = prompt(record);
        let observations = if r.labelled {
            Vec::new()
        } else {
            scores(record, r)?
        };
        if (!r.labelled && observations.is_empty()) || prompt.is_empty() {
            continue;
        }
        counts.usable += 1;
        let group = groups.entry((eval, group_id(record))).or_default();
        if group.length == 0 {
            group.length = prompt_tokens(&summary_renderer, &prompt)?;
            let len = prompt_tokens(&render, &prompt)?;
            if eval {
                counts.eval_tokens += len.min(counts.limit);
            } else {
                counts.items += 1;
                counts.truncated += usize::from(len > counts.limit);
                counts.tokens += len.min(counts.limit);
            }
        }
        if let Some(id) = session {
            group.sessions.insert(id.to_owned());
        }
        if r.labelled {
            continue;
        }
        let priced = record["metrics"]["cost_usd"].is_number();
        missing += usize::from(!priced);
        for (id, score) in observations {
            let m = models.entry(id.clone()).or_default();
            m.records += 1;
            m.missing += usize::from(!priced);
            m.priced |= priced
                && record["metadata"]["model"]
                    .as_str()
                    .is_some_and(|s| model_name(s) == id);
            group.scores.entry(id).or_default().push(score);
        }
    }
    counts.trained = counts.tokens;
    if counts.items == 0 {
        return Err(invalid(
            "Router training needs scored prompt groups in the training split",
        ));
    }
    let names: Vec<_> = r.candidates.as_ref().or(r.models.as_ref()).map_or_else(
        || models.keys().cloned().collect(),
        |ids| ids.iter().map(|s| model_name(s)).collect(),
    );
    if names.len() < 2
        || names
            .iter()
            .any(|s| s.is_empty() || s.encode_utf16().count() > 160)
        || names.iter().collect::<BTreeSet<_>>().len() != names.len()
    {
        return Err(invalid(
            "Router training needs at least two distinct model ids",
        ));
    }
    for name in &names {
        models.entry(name.clone()).or_default();
    }
    params["models"] = json!(&names);
    if let Some(pricing) = &r.pricing {
        let mut prices = json!({});
        for (key, price) in pricing {
            let id = model_name(key);
            let Some(m) = models.get_mut(&id) else {
                return Err(invalid("recipe.pricing names a non-candidate model"));
            };
            if *price < 0. {
                return Err(invalid("Model price cannot be negative"));
            }
            m.priced = true;
            prices[id] = json!(price);
        }
        params["pricing"] = prices;
    }
    split.warn_if_empty(warnings);
    let mut lengths = Vec::new();
    let mut complete = 0;
    let mut selection = 0;
    let mut heldout = 0;
    for ((eval, id), group) in &groups {
        lengths.push(group.length);
        complete += usize::from(r.labelled || group.scores.len() == names.len());
        for (name, values) in &group.scores {
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            let acc = models.get_mut(name).unwrap();
            acc.means.push(mean);
            if !eval {
                acc.train.push(mean);
            }
        }
        if *eval {
            let key = if split.strategy == "by_session" && group.sessions.len() == 1 {
                group.sessions.first().unwrap()
            } else {
                id
            };
            if Sha256::digest(format!("{}:{key}", split.seed + 1))[0] < 128 {
                selection += 1
            } else {
                heldout += 1
            }
        }
    }
    if selection == 0 {
        std::mem::swap(&mut selection, &mut heldout);
    }
    let fallback = if let Some(name) = &r.fallback {
        let name = model_name(name);
        if !names.contains(&name) {
            return Err(invalid("recipe.fallback must name a candidate model"));
        }
        params["fallback"] = json!(&name);
        name
    } else if r.labelled {
        names.last().unwrap().clone()
    } else {
        names
            .iter()
            .max_by(|a, b| {
                models[*a]
                    .quality()
                    .total_cmp(&models[*b].quality())
                    .then(a.cmp(b))
            })
            .unwrap()
            .clone()
    };
    let total = groups.len();
    let partial = total - complete;
    let absent = groups
        .values()
        .filter(|g| !r.labelled && !g.scores.contains_key(&fallback))
        .count();
    let unpriced: Vec<_> = names
        .iter()
        .filter(|m| !r.labelled && !models[*m].priced)
        .cloned()
        .collect();
    let mut per_model = json!({});
    for name in &names {
        let m = &models[name];
        if r.labelled {
            per_model[name] =
                json!({"records":total,"groups":total,"mean_score":null,"missing_cost_records":0});
            continue;
        }
        let mean = (!m.means.is_empty())
            .then(|| round(m.means.iter().sum::<f64>() / m.means.len() as f64, 6));
        per_model[name] = json!({"records":m.records,"groups":m.means.len(),"mean_score":mean,"missing_cost_records":m.missing});
    }
    let top = sessions.values().max().copied().unwrap_or_default();
    let share = round(
        top as f64 / sessions.values().sum::<usize>().max(1) as f64,
        4,
    );
    let skew=(top>0).then(||json!({"unique_sessions":sessions.len(),"max_session_records":top,"top_session_share":share}));
    lengths.sort_unstable();
    let truncated = lengths.iter().filter(|&&n| n > counts.limit).count();
    counts.router_summary = json!({
        "sampled":false,"total_groups":total,"complete_groups":complete,"partial_groups":partial,
        "fallback_model":fallback,"missing_fallback_groups":absent,"missing_cost_records":missing,
        "all_candidates_priced":unpriced.is_empty(),"per_model":per_model,"session_skew":skew,
        "split_counts":{"train_groups":counts.items,"selection_groups":selection,"heldout_groups":heldout},
        "estimated_prompt_tokens":{"p50":lengths[(total-1)/2],"p95":lengths[(total-1)*95/100],"max":lengths.last(),
            "estimated_truncated_groups":truncated,"max_seq_len":counts.limit,"truncation_side":"left","estimation_method":"chars_div_4"}
    });
    let pct = |n: usize| format!("{:.1}%", n as f64 / total as f64 * 100.);
    if absent > 0 {
        warnings.push(format!("{absent} of {total} prompt groups ({}) are missing a score for fallback model '{fallback}'; groups without the fallback model cannot be used for calibration or Pareto evaluation.",pct(absent)));
    }
    if partial > 0 {
        warnings.push(format!("{partial} of {total} prompt groups ({}) have incomplete candidate coverage (missing scores for at least one candidate model); only complete groups are used for threshold calibration and Pareto evaluation.",pct(partial)));
    }
    if !unpriced.is_empty() {
        warnings.push(format!("No per-request serving price for {} (pass recipe.pricing, or log metrics.cost_usd on your records): cost-aware routing falls back to an offload-only threshold and cost_savings_pct is null.",unpriced.join(", ")));
    }
    if selection < 30 || heldout < 30 {
        warnings.push(format!("Router held-out calibration/evaluation folds are small ({selection} selection groups, {heldout} held-out groups; recommend at least 30 each). Add more scored prompt groups or raise split.eval_fraction."));
    }
    if sessions.len() >= 2 && share > 0.25 {
        warnings.push(format!("Severe session skew: the top session accounts for {:.1}% of records ({top} records across {} unique sessions), which may skew calibration or evaluation.",share*100.,sessions.len()));
    }
    if truncated * 20 > total {
        warnings.push(format!("Estimated prompt truncation affects {truncated} of {total} prompt groups ({}) at max_seq_len={} (heuristic chars/4; router prompts are left-truncated).",pct(truncated),counts.limit));
    }
    Ok(counts)
}
