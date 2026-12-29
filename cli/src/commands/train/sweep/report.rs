use super::super::compact_json;
use crate::output::{num, opt, usd, CliError, CliResult, Out};
use crate::tui::inline::sanitize_inline_text;
use grad_sdk::{
    DatasetSnapshot, PlanRunRequest, PlanRunResponse, ResolvedRunConfig, Run, RunStatus,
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
    config: ResolvedRunConfig,
    #[serde(skip)]
    missing: BTreeSet<&'static str>,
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

fn summary_parameters(trial: &Trial, axes: &BTreeSet<&str>) -> SummaryParameters {
    let resolved = json!(trial.config);
    let mut reported = json!({});
    let mut fallback = json!({});
    for &axis in axes {
        let value = match axis {
            "beta" => &resolved["recipe_params"]["loss"]["beta"],
            "group_size" | "temperature" | "kl_coef" => &resolved["recipe_params"][axis],
            _ => match axis.split_once('.') {
                Some((parent, field)) => &resolved[parent][field],
                None => &resolved[axis],
            },
        };
        // The SDK defaults absent required numbers to zero. Do not report
        // that as an actual setting for fields that must be positive.
        let known = match axis {
            "schedule" => value.is_string(),
            "epochs" | "batch_size" | "lr" => value.as_f64().is_some_and(|n| n > 0.0),
            _ => value.is_number(),
        };
        if known && !trial.missing.contains(axis) {
            reported[axis] = value.clone();
        } else {
            reported[axis] = Value::Null;
            let key = if axis == "lr" && trial.parameters.get("lr_scale").is_some() {
                "lr_scale"
            } else {
                axis
            };
            let requested = &trial.parameters[key];
            // A numeric 1 and 1.0 are the same request. Keep the key so a
            // scale of 1 remains different from an explicit rate of 1.
            fallback[key] = match requested.as_f64() {
                Some(n) => json!(n),
                None => requested.clone(),
            };
        }
    }
    SummaryParameters { reported, fallback }
}

impl Trial {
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

    pub fn submitted(
        &mut self,
        mut run: Run,
        raw: Value,
        req: &PlanRunRequest,
        out: &Out,
    ) -> CliResult {
        let mut saved = std::mem::take(&mut run.resolved_config);
        // Retain the run ID even if the server returned contradictory seeds.
        self.record(run);
        let split = raw["split"]["seed"].as_i64();
        if req.recipe.seed.zip(saved.seed).is_some_and(|(a, b)| a != b)
            || req
                .split
                .as_ref()
                .and_then(|s| s.seed)
                .zip(split)
                .is_some_and(|(a, b)| a != b)
        {
            return Err(CliError::general(
                "seed_mismatch",
                format!(
                    "The saved training or split seed for {} differs from the request.",
                    self.name
                ),
            ));
        }
        // A replay can predate today's calibration. Use the saved settings
        // when available, preserving checked seeds on partial responses.
        if split.is_none() || (req.recipe.seed.is_some() && saved.seed.is_none()) {
            out.warn(format!(
                "{}: the server omitted seed information. Using the plan for missing values.",
                self.name
            ));
        }
        if raw.as_object().is_none_or(|fields| fields.is_empty()) {
            return Ok(());
        }
        saved.seed = saved.seed.or(req.recipe.seed);
        if split.is_none() {
            saved.split.seed = self.split_seed;
        }
        // These SDK defaults are valid user settings, so only the wire
        // response distinguishes an omission from e.g. explicit warmup=0.
        for axis in ["schedule", "warmup"] {
            if raw.get(axis).is_none() {
                self.missing.insert(axis);
            }
        }
        self.set_config(saved);
        Ok(())
    }

    pub fn record(&mut self, run: Run) {
        self.run_id = Some(run.id);
        self.status = Some(run.status);
        self.error = run.error;
        self.artifact_id = run.artifact_id;
        self.cost_usd = Some(run.cost_usd);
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
        format!("Submitted runs keep going. Set `dataset: {dataset}` and `dataset_snapshot: {pin}` in the run file.{model} Then remove --dataset and any model overrides. Retry with {key} and the same settings.")
    }

    pub fn error(&self, mut err: CliError) -> CliError {
        err.data = Some(json!(self));
        err
    }

    // Only pool repetitions of the same configuration. A split.seed axis
    // describes different evaluation examples and remains a grouping key.
    pub fn aggregate(&mut self, out: &Out) {
        // Use the same axes for every group, including settings that some
        // rows inherit from the base recipe instead of specifying explicitly.
        let mut axes: BTreeSet<_> = self
            .runs
            .iter()
            .filter_map(|row| row.parameters.as_object())
            .flat_map(|params| params.keys())
            .filter_map(|key| match key.as_str() {
                "seed" => None,
                "lr_scale" => Some("lr"),
                axis => Some(axis),
            })
            .collect();
        // Recalibration can change an implicit learning rate even in a
        // seed-only sweep. Make those groups distinguishable in the output.
        let mut rates = self
            .runs
            .iter()
            .filter(|r| r.status == Some(RunStatus::Completed) && r.metric_value.is_some())
            .map(|r| r.config.lr)
            .filter(|&lr| lr > 0.0);
        if rates
            .next()
            .is_some_and(|first| rates.any(|lr| lr != first))
        {
            axes.insert("lr");
        }
        let parameters: Vec<_> = self
            .runs
            .iter()
            .map(|r| summary_parameters(r, &axes))
            .collect();
        let mut groups = BTreeMap::new();
        let mut seen = BTreeSet::new();
        for (i, row) in self.runs.iter().enumerate() {
            let (Some(RunStatus::Completed), Some(id), Some(metric), Some(value)) =
                (&row.status, &row.run_id, &row.metric_name, row.metric_value)
            else {
                continue;
            };
            let Some(group) = self.runs.iter().enumerate().position(|(j, r)| {
                r.config == row.config
                    && parameters[i] == parameters[j]
                    && r.parameters.get("seed").is_some()
            }) else {
                continue;
            };
            if !seen.insert((metric, group, row.training_seed)) {
                out.warn(format!(
                    "{} repeats training seed {} for the same saved settings. Only the first result for this seed contributes to the summary.",
                    row.name, row.training_seed
                ));
                continue;
            }
            let (ids, values) = groups
                .entry((metric, group))
                .or_insert_with(|| (Vec::new(), Vec::new()));
            ids.push(id.clone());
            values.push(value);
        }
        self.metrics = groups
            .into_iter()
            .map(|((metric, group), (run_ids, values))| {
                let count = values.len();
                let mean = values.iter().sum::<f64>() / count as f64;
                let stddev = (count > 1).then(|| {
                    (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (count - 1) as f64)
                        .sqrt()
                });
                Summary {
                    parameters: parameters[group].reported.clone(),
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
