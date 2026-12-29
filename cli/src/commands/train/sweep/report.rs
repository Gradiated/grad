use super::super::compact_json;
use crate::output::{num, opt, usd, CliError, Out};
use grad_sdk::{DatasetSnapshot, PlanRunRequest, PlanRunResponse, Run, RunStatus};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Serialize)]
pub(super) struct Report {
    dataset_snapshot: DatasetSnapshot,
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
    pub run_id: Option<String>,
    pub status: Option<RunStatus>,
    cost_usd: Option<f64>,
    artifact_id: Option<String>,
    metric_name: Option<String>,
    metric_value: Option<f64>,
}

#[derive(Serialize)]
struct Summary {
    parameters: Value,
    metric_name: String,
    count: usize,
    mean: f64,
    stddev: Option<f64>,
}

impl Trial {
    pub fn record(&mut self, run: &Run) {
        self.run_id = Some(run.id.clone());
        self.status = Some(run.status.clone());
        self.artifact_id = run.artifact_id.clone();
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
    pub fn new(dataset_snapshot: DatasetSnapshot, max_cost_usd: Option<f64>) -> Self {
        Self {
            dataset_snapshot,
            run_count: 0,
            max_cost_usd,
            estimated_cost_usd: 0.0,
            runs: vec![],
            metrics: vec![],
            retry_key: None,
        }
    }

    pub fn add(&mut self, req: &PlanRunRequest, parameters: Value, plan: &PlanRunResponse) {
        self.run_count += 1;
        self.estimated_cost_usd += plan.estimated_cost_usd;
        self.runs.push(Trial {
            name: req.name.clone(),
            parameters,
            estimated_cost_usd: plan.estimated_cost_usd,
            max_cost_usd: req.max_cost_usd,
            split_seed: plan.resolved_config.split.seed,
            ..Default::default()
        });
    }

    pub fn error(&self, mut err: CliError) -> CliError {
        err.data = Some(json!(self));
        err
    }

    // Only pool repetitions of the same configuration. A split.seed axis
    // describes different evaluation examples and remains a grouping key.
    pub fn aggregate(&mut self) {
        let mut groups = BTreeMap::new();
        for row in &self.runs {
            let (Some(RunStatus::Completed), Some(metric), Some(value)) =
                (&row.status, &row.metric_name, row.metric_value)
            else {
                continue;
            };
            let mut params = row.parameters.clone();
            if params
                .as_object_mut()
                .and_then(|p| p.remove("seed"))
                .is_none()
            {
                continue;
            }
            params.sort_all_objects();
            let (_, values) = groups
                .entry((metric, params.to_string()))
                .or_insert_with(|| (params, Vec::new()));
            values.push(value);
        }
        self.metrics = groups
            .into_iter()
            .map(|((metric, _), (parameters, values))| {
                let count = values.len();
                let mean = values.iter().sum::<f64>() / count as f64;
                let stddev = (count > 1).then(|| {
                    (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (count - 1) as f64)
                        .sqrt()
                });
                Summary {
                    parameters,
                    metric_name: metric.clone(),
                    count,
                    mean,
                    stddev,
                }
            })
            .collect();
    }

    pub fn print_plan(&self, out: &Out) {
        out.line(format!(
            "Sweep · {} runs · dataset {} v{} · estimated {}{}",
            self.runs.len(),
            self.dataset_snapshot.id,
            self.dataset_snapshot.version,
            usd(self.estimated_cost_usd),
            self.max_cost_usd
                .map(|cap| format!(" · total limit {}", usd(cap)))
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
                        usd(r.estimated_cost_usd),
                        opt(&r.max_cost_usd.map(usd)),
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
                        opt(&r.status),
                        opt(&r.cost_usd.map(usd)),
                        opt(&r.metric_name),
                        opt(&r.metric_value.map(num)),
                        opt(&r.artifact_id),
                    ]
                })
                .collect(),
        );
        for m in &self.metrics {
            let params = compact_json(&m.parameters);
            out.line(format!(
                "{}{} (n={})  {}{}",
                m.metric_name,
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
        }
    }
}
