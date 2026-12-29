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

// Project resolved settings. Equivalent requests can use different numeric
// spellings, spell out a default, or arrive at the same rate through lr_scale.
fn resolved_parameters(config: &ResolvedRunConfig, axes: &BTreeSet<&str>) -> Value {
    let resolved = json!(config);
    let mut parameters = json!({});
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
        parameters[axis] = if known { value.clone() } else { Value::Null };
    }
    parameters
}

impl Trial {
    fn set_config(&mut self, mut config: ResolvedRunConfig) {
        // Compare effective settings independently of trial name, learning
        // rate provenance and training seed. Keep the split in the group.
        config.name.clear();
        config.lr_source.clear();
        self.split_seed = config.split.seed;
        self.training_seed = config.seed.take().unwrap_or(self.split_seed);
        self.config = config;
    }

    pub fn record(&mut self, run: Run) {
        // Create can replay an older run whose defaults differ from today's
        // plan. The saved settings are fixed for the lifetime of that run.
        if self.run_id.is_none() {
            self.set_config(run.resolved_config);
        }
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
    pub fn aggregate(&mut self) {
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
        if self
            .runs
            .windows(2)
            .any(|w| w[0].config.lr != w[1].config.lr)
        {
            axes.insert("lr");
        }
        let mut groups = BTreeMap::new();
        for row in &self.runs {
            let (Some(RunStatus::Completed), Some(id), Some(metric), Some(value)) =
                (&row.status, &row.run_id, &row.metric_name, row.metric_value)
            else {
                continue;
            };
            let Some(group) = self
                .runs
                .iter()
                .position(|r| r.config == row.config && r.parameters.get("seed").is_some())
            else {
                continue;
            };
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
                    parameters: resolved_parameters(&self.runs[group].config, &axes),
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
