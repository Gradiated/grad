use super::super::compact_json;
use super::settings;
use crate::output::{num, opt, usd, CliError, CliResult, Out};
use crate::tui::inline::sanitize_inline_text;
use grad_sdk::{
    DatasetSnapshot, PlanRunRequest, PlanRunResponse, RecipeKind, ResolvedRunConfig, RunStatus,
    RunWithRawConfig,
};
use serde::Serialize;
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
    pub(super) model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    project: Option<String>,
    run_count: usize,
    estimated_cost_usd: Option<f64>,
    estimated_new_cost_usd: f64,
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
    estimated_cost_usd: Option<f64>,
    max_cost_usd: Option<f64>,
    split_seed: i64,
    training_seed: i64,
    #[serde(skip)]
    planned_seed: Option<i64>,
    #[serde(rename = "already_accepted")]
    accepted: bool,
    #[serde(skip)]
    planned_split_seed: i64,
    #[serde(skip)]
    used_planned_seed: bool,
    #[serde(skip)]
    saved: Value,
    #[serde(skip)]
    eval_history: settings::EvalHistory,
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
    #[serde(skip)]
    metric_step: Option<i64>,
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
    if req.recipe.kind == RecipeKind::Dpo || config.recipe_kind == RecipeKind::Dpo {
        reported["rule_version"] = raw["rule_version"].clone();
    }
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
        // DPO rules also determine which preference pairs are eligible.
        if config.recipe_kind != RecipeKind::Dpo {
            config.rule_version.clear();
        }
        config.loggers = None;
        self.split_seed = config.split.seed;
        self.training_seed = config.seed.take().unwrap_or(self.split_seed);
        self.config = config;
    }

    pub fn record(
        &mut self,
        mut response: RunWithRawConfig,
        req: &PlanRunRequest,
        axes: &BTreeSet<String>,
    ) -> CliResult {
        let fresh = self.run_id.is_none() && !response.replayed;
        let terminal = response.run.status.is_terminal();
        let mut raw = response.raw_config.take();
        let resolved = std::mem::take(&mut response.run.resolved_config);
        // Retain the run ID even if the server returned contradictory seeds.
        self.record_status(response);
        if raw == self.saved {
            return Ok(());
        }
        let Some(fields) = raw.as_object_mut().filter(|fields| !fields.is_empty()) else {
            return Ok(());
        };
        // Loggers do not affect training or metric selection. Ignore partial
        // logger entries just as set_config ignores complete ones.
        fields.remove("loggers");
        // The training seed is fixed once assigned, even if a final response
        // serializes the optional seed as null.
        if fields.get("seed").is_some_and(Value::is_null) {
            fields.remove("seed");
        }
        // A replay returns the run's current state, which may be partial.
        // Only a fresh submission or a terminal run confirms null settings.
        let confirmed = (fresh || terminal).then(|| json!(resolved));
        if !settings::merge(&mut raw, &self.saved, confirmed.as_ref()) {
            return Ok(());
        }
        self.eval_history.reconcile(&mut raw, &self.saved, terminal);
        if raw == self.saved {
            return Ok(());
        }
        self.summary = None;
        let (mut saved, complete_evals) = settings::decode(&raw).map_err(|_| {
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
        if complete_evals {
            self.summary = Some(summary_parameters(&self.config, &self.saved, req, axes));
        }
        Ok(())
    }

    fn record_status(&mut self, response: RunWithRawConfig) {
        let run = response.run;
        self.run_id = Some(run.id);
        if response.error_reported || run.status.is_terminal() {
            self.error = run.error;
        }
        self.status = Some(run.status);
        match run.artifact_id {
            Some(id) if !id.trim().is_empty() => self.artifact_id = Some(id),
            _ if response.status_reported && response.artifact_id_reported => {
                self.artifact_id = None;
            }
            _ => {}
        }
        // The run's token count is cumulative across attempts at a fixed
        // price. A stale poll cannot reduce a previously reported cost.
        if let Some(cost) = response.reported_cost_usd {
            self.cost_usd = Some(self.cost_usd.map_or(cost, |previous| previous.max(cost)));
        }
        if let Some(report) = run.eval_report {
            // A score without a step cannot be attributed to a checkpoint
            // identified later. Only bind steps supplied with the score.
            let changed_step =
                response.selected_step.is_some() && response.selected_step != self.metric_step;
            if response.metric_value_reported
                || changed_step
                || self.metric_name.as_ref() != Some(&report.metric_name)
            {
                self.metric_value = match report.metric_name.as_str() {
                    "mrr" => report.mrr,
                    "eval_reward" => report.eval_reward,
                    _ => report.metric(),
                };
                self.metric_step = response.selected_step;
            }
            self.metric_name = Some(report.metric_name);
        }
    }
}

impl Report {
    pub fn new(
        dataset: String,
        dataset_snapshot: DatasetSnapshot,
        model: Option<String>,
        project: Option<String>,
        max_cost_usd: Option<f64>,
    ) -> Self {
        Self {
            dataset,
            dataset_snapshot,
            model,
            project,
            run_count: 0,
            max_cost_usd,
            estimated_cost_usd: Some(0.0),
            estimated_new_cost_usd: 0.0,
            runs: vec![],
            metrics: vec![],
            retry_key: None,
        }
    }

    pub fn add(
        &mut self,
        out: &Out,
        req: &PlanRunRequest,
        parameters: Value,
        plan: PlanRunResponse,
    ) -> CliResult {
        let accepted = plan.existing_run_config.is_some();
        let config = plan.existing_run_config.unwrap_or(plan.resolved_config);
        let mut trial = Trial {
            name: req.name.clone(),
            parameters,
            estimated_cost_usd: (plan.replay_only != Some(true)).then_some(plan.estimated_cost_usd),
            accepted,
            planned_seed: config.seed,
            planned_split_seed: config.split.seed,
            max_cost_usd: req.max_cost_usd,
            ..Default::default()
        };
        // A matched plan contains the run's saved rule. A partial replay
        // can omit it, and today's fresh plan may use a different rule.
        if accepted && config.recipe_kind == RecipeKind::Dpo && !config.rule_version.is_empty() {
            trial.saved = json!({"rule_version": config.rule_version});
        }
        trial.set_config(config);
        // Two existing runs can be replayed safely even if their saved
        // settings coincide. Never create a new duplicate of either one.
        if let Some(row) = self
            .runs
            .iter()
            .find(|r| r.config == trial.config && r.training_seed == trial.training_seed)
        {
            if !row.accepted || !accepted {
                return Err(CliError::usage(format!(
                    "{} resolves to the same configuration as {}. No runs were submitted. Remove duplicates before a new sweep. On retry, keep the original trials in order.",
                    req.name, row.name
                )));
            }
            out.warn(format!(
                "{} and {} were already accepted with the same settings and training seed {}.",
                row.name, trial.name, trial.training_seed
            ));
        }
        self.run_count += 1;
        // A replay adds no new work even if the server can also quote a
        // fresh run. Preserve the full-sweep quote separately when available.
        if !accepted {
            self.estimated_new_cost_usd += plan.estimated_cost_usd;
        }
        self.estimated_cost_usd = self
            .estimated_cost_usd
            .zip(trial.estimated_cost_usd)
            .map(|(total, cost)| total + cost);
        self.runs.push(trial);
        Ok(())
    }

    pub fn retry_project_flag(&self) -> String {
        match &self.project {
            Some(name) => format!("--project {name}"),
            None => "--omit-project".into(),
        }
    }

    pub fn retry_hint(&self, key: &str) -> String {
        let dataset = json!(self.dataset);
        let pin = json!(self.dataset_snapshot);
        let model = self
            .model
            .as_ref()
            .map(|m| format!(" Also set `model: {}`.", json!(m)))
            .unwrap_or_default();
        let project = self.retry_project_flag();
        format!("Submitted runs keep going. For recovery, keep {key} and the same settings. Pass {project}. Set `dataset: {dataset}` and `dataset_snapshot: {pin}` in the run file.{model} Then remove --dataset and any model overrides.")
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
            // Only completed runs are eligible for group statistics. An
            // active replay can still confirm its evaluation on a later poll.
            if row.status == Some(RunStatus::Completed) && settings::incomplete_evals(&row.saved) {
                out.warn(format!(
                    "{}: the server returned an incomplete checkpoint evaluation or rubric. This run is excluded from group statistics.", row.name
                ));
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
        if let Some(project) = &self.project {
            out.line(format!("Project · {}", sanitize_inline_text(project)));
        } else {
            out.line(
                "Project · omitted. Use --omit-project with the same --idempotency-key on retry.",
            );
        }
        if let Some(model) = &self.model {
            out.line(format!("Model · {}", sanitize_inline_text(model)));
        }
        out.line(format!(
            "Sweep · {} runs · dataset {} v{} · full estimate {}{}",
            self.runs.len(),
            sanitize_inline_text(&self.dataset_snapshot.id),
            self.dataset_snapshot.version,
            self.estimated_cost_usd
                .map(amount)
                .unwrap_or_else(|| "unavailable".into()),
            self.max_cost_usd
                .map(|cap| format!(" · total limit {}", amount(cap)))
                .unwrap_or_default()
        ));
        let accepted = self.runs.iter().filter(|r| r.accepted).count();
        if accepted > 0 {
            out.line(format!(
                "Retry · {accepted} already accepted · {} for new runs",
                amount(self.estimated_new_cost_usd)
            ));
        }
        out.table(
            &["NAME", "PARAMETERS", "ESTIMATE", "LIMIT"],
            self.runs
                .iter()
                .map(|r| {
                    vec![
                        r.name.clone(),
                        compact_json(&r.parameters),
                        match r.estimated_cost_usd {
                            Some(cost) if r.accepted => format!("{} (accepted)", amount(cost)),
                            Some(cost) => amount(cost),
                            None => "replay only".into(),
                        },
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
