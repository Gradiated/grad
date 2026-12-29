use super::super::compact_json;
use crate::output::{num, opt, usd, CliError, CliResult, Out};
use crate::tui::inline::sanitize_inline_text;
use grad_sdk::{
    DatasetSnapshot, PlanRunRequest, PlanRunResponse, ResolvedRunConfig, Run, RunStatus,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

fn amount(value: f64) -> String {
    if value > 0.0 && value < 0.0001 {
        format!("${value:.9}")
    } else {
        usd(value)
    }
}

#[derive(Serialize)]
pub(super) struct Report {
    dataset: String,
    dataset_snapshot: DatasetSnapshot,
    model: Option<String>,
    run_count: usize,
    estimated_cost_usd: f64,
    max_cost_usd: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry_key: Option<String>,
    pub runs: Vec<Trial>,
    metrics: Vec<Summary>,
}

#[derive(Default, Serialize)]
pub(super) struct Trial {
    name: String,
    parameters: Value,
    estimated_cost_usd: f64,
    max_cost_usd: Option<f64>,
    split_seed: i64,
    training_seed: i64,
    #[serde(skip)]
    planned_seed: Option<i64>,
    #[serde(skip)]
    planned_split_seed: i64,
    #[serde(skip)]
    used_planned_seed: bool,
    #[serde(skip)]
    saved: Value,
    #[serde(skip)]
    config: ResolvedRunConfig,
    #[serde(skip)]
    summary: Option<SummaryParameters>,
    pub run_id: Option<String>,
    pub status: Option<RunStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    cost_usd: Option<f64>,
    artifact_id: Option<String>,
    metric_name: Option<String>,
    metric_value: Option<f64>,
}

#[derive(Serialize)]
struct Summary {
    parameters: Value,
    run_ids: Vec<String>,
    metric_name: String,
    count: usize,
    mean: f64,
    stddev: Option<f64>,
}

#[derive(PartialEq)]
struct SummaryParameters {
    reported: Value,
    // Distinguish requests when a saved setting is unavailable, without
    // presenting a requested value as the one that was used for training.
    fallback: Value,
}

fn field<'a>(object: &'a Value, axis: &str) -> &'a Value {
    match axis.split_once('.') {
        Some((parent, key)) => &object[parent][key],
        None => &object[axis],
    }
}

fn summary_parameters(
    config: &ResolvedRunConfig,
    raw: &Value,
    req: &PlanRunRequest,
    axes: &BTreeSet<String>,
) -> SummaryParameters {
    let resolved = json!(config);
    let requested = std::cell::LazyCell::new(|| json!(req.recipe));
    let mut reported = json!({});
    let mut fallback = json!({});
    for axis in axes.iter().map(String::as_str) {
        let value = match axis {
            "beta" => &resolved["recipe_params"]["loss"]["beta"],
            "group_size" | "temperature" | "kl_coef" => &resolved["recipe_params"][axis],
            _ => field(&resolved, axis),
        };
        // The SDK defaults absent required numbers to zero. Do not report
        // that as an actual setting for fields that must be positive.
        let known = match axis {
            "schedule" => raw[axis].is_string(),
            "warmup" => raw[axis].is_number(),
            "split.seed" => raw["split"]["seed"].is_i64(),
            "epochs" | "batch_size" | "lr" => value.as_f64().is_some_and(|n| n > 0.0),
            _ => value.is_number(),
        };
        if known {
            reported[axis] = value.clone();
        } else {
            reported[axis] = Value::Null;
            // Use inherited settings and normalized numbers from the request.
            let recipe = &req.recipe;
            fallback[axis] = match axis {
                "beta" => json!(recipe.beta.or_else(|| recipe.loss.as_ref()?.beta)),
                "split.seed" => json!(req.split.as_ref().and_then(|s| s.seed)),
                _ => field(&requested, axis).clone(),
            };
        }
    }
    if config.lr <= 0.0 {
        // Even a seed-only study can use automatic calibration. Keep the
        // request, calibration and evidence of the split in the comparison
        // key, without presenting any of them as a measured rate.
        reported["lr"] = Value::Null;
        // An omitted rate and "auto" both request calibration. Normalize
        // numeric spellings and the wire default for the multiplier too.
        fallback["lr"] = json!([
            req.recipe.lr.as_ref().and_then(Value::as_f64),
            req.recipe.lr_scale.unwrap_or(1.0),
            raw["rule_version"],
            raw["lr_source"],
            raw["split"]["seed"]
        ]);
    }
    SummaryParameters { reported, fallback }
}

// Recipe parameters are arbitrary JSON. Inherit omitted object keys, but
// preserve explicit nulls, empty objects and lists exactly as supplied.
fn merge_recipe_params(latest: &mut Value, previous: &Value) {
    if let (Value::Object(fields), Value::Object(old)) = (latest, previous) {
        for (key, value) in old {
            if let Some(new) = fields.get_mut(key) {
                merge_recipe_params(new, value);
            } else {
                fields.insert(key.clone(), value.clone());
            }
        }
    }
}

// Return false for a placeholder so the parent keeps the previous value
// (including its absence). Never manufacture an artifact from an empty object.
fn merge_settings(latest: &mut Value, previous: &Value, final_config: Option<&Value>) -> bool {
    if let Value::Array(items) = latest {
        // Keep array positions intact. A missing beta cannot shift its sibling.
        let prior = previous.as_array().filter(|old| old.len() == items.len());
        let typed = final_config
            .and_then(Value::as_array)
            .filter(|v| v.len() == items.len());
        for (i, item) in items.iter_mut().enumerate() {
            let old = prior.map_or(&Value::Null, |values| &values[i]);
            if !merge_settings(item, old, typed.map(|v| &v[i])) {
                if old.is_null() {
                    return false;
                }
                item.clone_from(old);
            }
        }
        return true;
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
            merge_recipe_params(field, &previous[key]);
            return true;
        }
        // Optimizer and adapter options can be omitted but their members
        // are non-nullable on the wire. In particular zero disables clipping.
        let clearable = resolved.filter(|_| !matches!(key.as_str(), "optimizer" | "adapter"));
        merge_settings(field, &previous[key], clearable)
    });
    if let Some(old) = previous.as_object() {
        for (key, value) in old {
            if !fields.contains_key(key) {
                fields.insert(key.clone(), value.clone());
            }
        }
    }
    !fields.is_empty()
}

impl Trial {
    fn can_group_without_rate(&self) -> bool {
        let has_text = |key: &str| {
            self.saved[key]
                .as_str()
                .is_some_and(|s| !s.trim().is_empty())
        };
        self.saved["split"]["seed"].is_i64()
            && !self.config.model.trim().is_empty()
            && self.config.epochs > 0
            && self.config.batch_size > 0
            && (has_text("rule_version") || has_text("lr_source"))
    }

    fn set_config(&mut self, mut config: ResolvedRunConfig) {
        // Compare effective settings independently of trial name, learning
        // rate provenance and training seed. Keep the split in the group.
        config.name.clear();
        config.lr_source.clear();
        config.rule_version.clear();
        config.loggers = None;
        self.split_seed = config.split.seed;
        self.training_seed = config.seed.take().unwrap_or(self.split_seed);
        self.config = config;
    }

    pub fn record(
        &mut self,
        mut run: Run,
        mut raw: Value,
        req: &PlanRunRequest,
        axes: &BTreeSet<String>,
    ) -> CliResult {
        if self.run_id.as_ref().is_some_and(|id| id != &run.id) {
            return Err(CliError::general(
                "run_mismatch",
                format!(
                    "The server returned a different run while polling {}.",
                    self.name
                ),
            ));
        }
        let resolved = std::mem::take(&mut run.resolved_config);
        let terminal = run.status.is_terminal();
        // Retain the run ID even if the server returned contradictory seeds.
        self.record_status(run);
        if raw == self.saved {
            return Ok(());
        }
        let Some(fields) = raw.as_object_mut().filter(|fields| !fields.is_empty()) else {
            return Ok(());
        };
        // The training seed is fixed once assigned, even if a final response
        // serializes the optional seed as null.
        if fields.get("seed").is_some_and(Value::is_null) {
            fields.remove("seed");
        }
        let final_config = terminal.then(|| json!(resolved));
        if !merge_settings(&mut raw, &self.saved, final_config.as_ref()) || raw == self.saved {
            return Ok(());
        }
        self.summary = None;
        let mut saved = ResolvedRunConfig::deserialize(&raw).map_err(|_| {
            CliError::general(
                "invalid_config",
                format!("Could not read the saved configuration for {}.", self.name),
            )
        })?;
        self.saved = raw;
        self.used_planned_seed = false;
        let split = self.saved["split"]["seed"].as_i64();
        if req.recipe.seed.zip(saved.seed).is_some_and(|(a, b)| a != b)
            || req
                .split
                .as_ref()
                .and_then(|s| s.seed)
                .zip(split)
                .is_some_and(|(a, b)| a != b)
        {
            let id = sanitize_inline_text(self.run_id.as_deref().unwrap_or_default());
            return Err(CliError::general(
                "seed_mismatch",
                format!(
                    "The saved training or split seed for {} differs from the request.",
                    self.name
                ),
            ).hint(format!(
                "Inspect the accepted run {id} and resolve the seed mismatch on the server before resubmitting. The same key replays that run. A new key can create duplicate paid runs."
            )));
        }
        // A replay can predate today's split default. An implicit training
        // seed follows the saved split if it differs from the checked plan.
        saved.split.seed = split.unwrap_or(self.planned_split_seed);
        self.used_planned_seed = split.is_none();
        if saved.seed.is_none()
            && (req.recipe.seed.is_some() || saved.split.seed == self.planned_split_seed)
        {
            saved.seed = self.planned_seed;
            self.used_planned_seed |= saved.seed.is_some();
        }
        self.set_config(saved);
        self.summary = Some(summary_parameters(&self.config, &self.saved, req, axes));
        Ok(())
    }

    fn record_status(&mut self, run: Run) {
        self.run_id = Some(run.id);
        self.status = Some(run.status);
        self.error = run.error;
        self.artifact_id = run.artifact_id;
        // A missing progress field decodes as zero. Cost is cumulative over
        // attempts, so a partial response must not erase a reported charge.
        self.cost_usd = Some(run.cost_usd.max(self.cost_usd.unwrap_or_default()));
        if let Some(report) = &run.eval_report {
            self.metric_name = Some(report.metric_name.clone());
            self.metric_value = match report.metric_name.as_str() {
                "mrr" => report.mrr,
                "eval_reward" => report.eval_reward,
                _ => report.metric(),
            };
        }
    }
}

impl Report {
    pub fn new(
        dataset: String,
        dataset_snapshot: DatasetSnapshot,
        model: Option<String>,
        max_cost_usd: Option<f64>,
    ) -> Self {
        Self {
            dataset,
            dataset_snapshot,
            model,
            run_count: 0,
            max_cost_usd,
            estimated_cost_usd: 0.0,
            runs: vec![],
            metrics: vec![],
            retry_key: None,
        }
    }

    pub fn add(
        &mut self,
        req: &PlanRunRequest,
        parameters: Value,
        plan: PlanRunResponse,
    ) -> CliResult {
        let mut trial = Trial {
            name: req.name.clone(),
            parameters,
            estimated_cost_usd: plan.estimated_cost_usd,
            planned_seed: plan.resolved_config.seed,
            planned_split_seed: plan.resolved_config.split.seed,
            max_cost_usd: req.max_cost_usd,
            ..Default::default()
        };
        trial.set_config(plan.resolved_config);
        if let Some(row) = self
            .runs
            .iter()
            .find(|r| r.config == trial.config && r.training_seed == trial.training_seed)
        {
            return Err(CliError::usage(format!(
                "{} resolves to the same configuration as {}. Remove the duplicate. No runs were submitted.",
                req.name, row.name
            )));
        }
        self.run_count += 1;
        self.estimated_cost_usd += plan.estimated_cost_usd;
        self.runs.push(trial);
        Ok(())
    }

    pub fn retry_hint(&self, key: &str) -> String {
        let dataset = json!(self.dataset);
        let pin = json!(self.dataset_snapshot);
        let model = self
            .model
            .as_ref()
            .map(|m| format!(" Also set `model: {}`.", json!(m)))
            .unwrap_or_default();
        format!("Submitted runs keep going. For recovery, keep {key} and the same settings. Set `dataset: {dataset}` and `dataset_snapshot: {pin}` in the run file.{model} Then remove --dataset and any model overrides.")
    }

    // Wait until the last response before warning. A poll can supply values
    // left out of the initial create, or a later poll can omit them again.
    pub fn warn_incomplete(&self, out: &Out) {
        for row in self.runs.iter().filter(|r| r.run_id.is_some()) {
            if row.saved.is_null() {
                out.warn(format!(
                    "{}: no saved configuration was returned. Showing planned seeds. Group statistics require saved settings.", row.name
                ));
                continue;
            }
            if row.used_planned_seed {
                out.warn(format!(
                    "{}: the server omitted seed information. Using the plan for missing values.",
                    row.name
                ));
            }
        }
    }

    pub fn error(&self, out: &Out, mut err: CliError) -> CliError {
        self.warn_incomplete(out);
        let mut details = json!(self);
        let warnings = out.pending_warnings();
        if !warnings.is_empty() {
            details["warnings"] = json!(warnings);
        }
        err.data = Some(details);
        err
    }

    pub fn axes(&self) -> BTreeSet<String> {
        // Use the same axes for every group, including settings that some
        // rows inherit from the base recipe instead of specifying explicitly.
        self.runs
            .iter()
            .filter_map(|row| row.parameters.as_object())
            .flat_map(|params| params.keys())
            .filter_map(|key| match key.as_str() {
                "seed" => None,
                "lr_scale" => Some("lr".to_owned()),
                _ => Some(key.clone()),
            })
            .collect()
    }

    // Only pool repetitions of the same configuration. A split.seed axis
    // describes different evaluation examples and remains a grouping key.
    pub fn aggregate(&mut self, out: &Out) {
        let mut groups = BTreeMap::new();
        let mut seen = BTreeSet::new();
        let mut unknown_rate = false;
        let mut unverified = 0;
        for row in &self.runs {
            let (Some(RunStatus::Completed), Some(id), Some(metric), Some(value), Some(params)) = (
                &row.status,
                &row.run_id,
                &row.metric_name,
                row.metric_value,
                &row.summary,
            ) else {
                continue;
            };
            let Some(group) = self.runs.iter().position(|r| {
                r.config == row.config
                    && r.summary == row.summary
                    && r.parameters.get("seed").is_some()
            }) else {
                continue;
            };
            if row.config.lr <= 0.0 {
                if !row.can_group_without_rate() {
                    unverified += 1;
                    continue;
                }
                unknown_rate = true;
            }
            if !seen.insert((metric, group, row.training_seed)) {
                out.warn(format!(
                    "{} repeats training seed {} for the same saved settings. Only the first result for this seed contributes to the summary.",
                    row.name, row.training_seed
                ));
                continue;
            }
            let (_, ids, values) = groups
                .entry((metric, group))
                .or_insert_with(|| (params.reported.clone(), Vec::new(), Vec::new()));
            ids.push(id.clone());
            values.push(value);
        }
        if unverified > 0 {
            out.warn(format!(
                "Results excluded from group statistics due to a missing learning rate and incomplete training settings or calibration: {unverified}."
            ));
        }
        if unknown_rate {
            out.warn("Some saved learning rates are unavailable. Groups with lr=null use matching requests, saved training settings and calibration information. Actual rates may differ.");
        }
        // Recalibration can distinguish even seed-only groups. Compare only
        // groups that actually contributed a metric.
        let mut rates = groups.keys().map(|(_, i)| self.runs[*i].config.lr);
        let show_rate = rates
            .next()
            .is_some_and(|first| rates.any(|lr| lr != first));
        self.metrics = groups
            .into_iter()
            .map(|((metric, group), (mut parameters, run_ids, values))| {
                if show_rate && self.runs[group].config.lr > 0.0 {
                    parameters["lr"] = json!(self.runs[group].config.lr);
                }
                let count = values.len();
                let mean = values.iter().sum::<f64>() / count as f64;
                let stddev = (count > 1).then(|| {
                    (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (count - 1) as f64)
                        .sqrt()
                });
                Summary {
                    parameters,
                    run_ids,
                    metric_name: metric.clone(),
                    count,
                    mean,
                    stddev,
                }
            })
            .collect();
    }

    pub fn print_plan(&self, out: &Out) {
        if let Some(model) = &self.model {
            out.line(format!("Model · {}", sanitize_inline_text(model)));
        }
        out.line(format!(
            "Sweep · {} runs · dataset {} v{} · estimated {}{}",
            self.runs.len(),
            sanitize_inline_text(&self.dataset_snapshot.id),
            self.dataset_snapshot.version,
            amount(self.estimated_cost_usd),
            self.max_cost_usd
                .map(|cap| format!(" · total limit {}", amount(cap)))
                .unwrap_or_default()
        ));
        out.table(
            &["NAME", "PARAMETERS", "ESTIMATE", "LIMIT"],
            self.runs
                .iter()
                .map(|r| {
                    vec![
                        r.name.clone(),
                        compact_json(&r.parameters),
                        amount(r.estimated_cost_usd),
                        opt(&r.max_cost_usd.map(amount)),
                    ]
                })
                .collect(),
        );
    }

    pub fn print_results(&self, out: &Out) {
        out.table(
            &["NAME", "STATUS", "COST", "METRIC", "VALUE", "ARTIFACT"],
            self.runs
                .iter()
                .map(|r| {
                    vec![
                        r.name.clone(),
                        sanitize_inline_text(&opt(&r.status)),
                        opt(&r.cost_usd.map(amount)),
                        sanitize_inline_text(&opt(&r.metric_name)),
                        opt(&r.metric_value.map(num)),
                        sanitize_inline_text(&opt(&r.artifact_id)),
                    ]
                })
                .collect(),
        );
        for r in &self.runs {
            if let Some(error) = &r.error {
                out.note(format!("{} · {}", r.name, sanitize_inline_text(error)));
            }
        }
        for m in &self.metrics {
            let params = sanitize_inline_text(&compact_json(&m.parameters));
            out.line(format!(
                "{}{} (n={})  {}{}",
                sanitize_inline_text(&m.metric_name),
                if params.is_empty() {
                    String::new()
                } else {
                    format!(" · {params}")
                },
                m.count,
                num(m.mean),
                m.stddev
                    .map(|sd| format!(" ± {}", num(sd)))
                    .unwrap_or_default()
            ));
            let incomplete = m
                .parameters
                .as_object()
                .is_some_and(|p| p.values().any(Value::is_null));
            let ambiguous = self.metrics.iter().any(|other| {
                other.metric_name == m.metric_name
                    && other.parameters == m.parameters
                    && other.run_ids != m.run_ids
            });
            if incomplete || ambiguous {
                out.line(format!(
                    "  Runs · {}",
                    sanitize_inline_text(&m.run_ids.join(", "))
                ));
            }
        }
    }
}
