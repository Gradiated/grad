//! Evaluation statistics are computed per task, with samples grouped before
//! pairing a candidate and baseline. Keep the bootstrap seeded across workers.
use super::{array, text, Result};
use grad_store::{evals::Guard, Store};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn round(n: f64) -> f64 {
    (n * 10000.).round() / 10000.
}

pub(super) fn combine(items: &[Value], scores: &Value) -> f64 {
    let (mut weighted, mut total) = (0., 0.);
    for item in items {
        let weight = item["weight"].as_f64().unwrap_or(1.);
        total += weight;
        weighted += weight * scores[text(item, "name")].as_f64().unwrap_or(0.);
    }
    if total > 0. {
        round(weighted / total)
    } else {
        0.
    }
}

fn bootstrap(values: &[f64], mut seed: u32) -> [f64; 3] {
    if values.is_empty() {
        return [0.; 3];
    }
    let mean = round(values.iter().sum::<f64>() / values.len() as f64);
    if values.len() == 1 {
        return [mean; 3];
    }
    let mut draws = [0.; 1000];
    for draw in &mut draws {
        let mut sum = 0.;
        for _ in values {
            // Mulberry32. Match the existing reproducible percentile sampling.
            seed = seed.wrapping_add(0x6d2b79f5);
            let mut t = (seed ^ (seed >> 15)).wrapping_mul(1 | seed);
            t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t));
            let index = ((t ^ (t >> 14)) as u64 * values.len() as u64) >> 32;
            sum += values[index as usize];
        }
        *draw = sum / values.len() as f64;
    }
    draws.sort_unstable_by(f64::total_cmp);
    [mean, round(draws[24]), round(draws[975])]
}

#[derive(Default)]
struct Model {
    means: Vec<f64>,
    diffs: Vec<f64>,
    tokens: u64,
    cost: f64,
    errors: usize,
    any_pass: usize,
    pass_fraction: f64,
    turns: (f64, usize),
    by_scorer: BTreeMap<String, (f64, usize)>,
}

pub(super) fn summarize(spec: &Value, rows: &[Value], baseline: &Value) -> Value {
    let mut totals: BTreeMap<&str, Model> = BTreeMap::new();
    let mut scores = Vec::new();
    let mut patches = Vec::new();
    let threshold = spec["pass_threshold"].as_f64().unwrap_or(1.);
    let external = spec["baseline_eval"].is_object();
    let samples = spec["samples"].as_u64().unwrap_or(1);
    let mut cost = 0.;
    let base = text(spec, "baseline");
    for task in rows.chunk_by(|a, b| a["task_index"] == b["task_index"]) {
        let mut means = BTreeMap::new();
        for group in task.chunk_by(|a, b| a["model"] == b["model"]) {
            let model = text(&group[0], "model");
            let stats = totals.entry(model).or_default();
            let (mut sum, mut passed) = (0., 0);
            for row in group {
                let score = if row["answered"] == true {
                    if spec["mode"] == "score"
                        && row["scores"].as_object().is_some_and(|s| !s.is_empty())
                    {
                        patches.push(json!({"id":row["task_id"],"scores":row["scores"],"metadata":{"score_update":true}}));
                    }
                    combine(array(&spec["rubric"]), &row["scores"])
                } else {
                    0.
                };
                scores.push(json!({"id":row["id"],"score":score}));
                sum += score;
                passed += usize::from(score >= threshold);
                stats.tokens += row["tokens"].as_u64().unwrap_or(0);
                stats.errors += usize::from(row["error"] == true);
                let price = row["cost"].as_f64().unwrap_or(0.);
                cost += price;
                stats.cost += price;
                if let Some(turns) = row["turns"].as_f64() {
                    stats.turns.0 += turns;
                    stats.turns.1 += 1;
                }
                if let Some(values) = row["scores"].as_object() {
                    for (key, value) in values {
                        if let Some(n) = value.as_f64() {
                            let item = stats.by_scorer.entry(key.clone()).or_default();
                            item.0 += n;
                            item.1 += 1;
                        }
                    }
                }
            }
            // The public report asks for k=1 and k=samples. Their unbiased
            // estimators simplify to a fraction and an any-pass indicator.
            stats.pass_fraction += round(passed as f64 / group.len() as f64);
            stats.any_pass += usize::from(passed > 0);
            let mean = round(sum / group.len() as f64);
            stats.means.push(mean);
            means.insert(model, mean);
        }
        let reference = if external {
            baseline[text(&task[0], "task_id")].as_f64().map(round)
        } else {
            means.get(base).copied()
        };
        if let Some(reference) = reference {
            for (model, value) in means {
                if external || model != base {
                    totals
                        .entry(model)
                        .or_default()
                        .diffs
                        .push(value - reference);
                }
            }
        }
    }
    let mut summary = Vec::new();
    let mut gate = spec["gate"].clone();
    let significant = gate["rule"] == "significant";
    let mut paired = None;
    let mut half_width: Option<f64> = None;
    let mut regressions = Vec::new();
    for (index, model) in array(&spec["models"])
        .iter()
        .filter_map(Value::as_str)
        .enumerate()
    {
        let stats = totals.remove(model).unwrap_or_default();
        let tasks = stats.means.len();
        let denominator = tasks.max(1) as f64;
        let [overall, low, high] = bootstrap(&stats.means, 42 + index as u32);
        let mut pass = json!({"pass@1":round(stats.pass_fraction/denominator)});
        pass[format!("pass@{samples}")] = json!(round(stats.any_pass as f64 / denominator));
        let mut delta = Value::Null;
        if external || model != base {
            paired = Some(paired.unwrap_or(usize::MAX).min(stats.diffs.len()));
            if !stats.diffs.is_empty() {
                let [mean, lo, hi] = bootstrap(&stats.diffs, 1000 + index as u32);
                delta = json!({"delta":mean,"ci_low":lo,"ci_high":hi});
                half_width = Some(half_width.unwrap_or(0.).max(round((hi - lo) / 2.)));
                if (if significant { hi } else { mean }) < -gate["max_drop"].as_f64().unwrap_or(0.)
                {
                    regressions.push(model);
                }
            }
        }
        let priced =
            spec["model_targets"][model]["price_per_million_tokens"].is_number() && tasks > 0;
        let mut item = json!({"model":model,"tasks":tasks,"overall":overall,"ci_low":low,"ci_high":high,
            "pass_at_k":pass,"errors":stats.errors,"vs_baseline":delta,"tokens_per_task":round(stats.tokens as f64/denominator),
            "cost_per_1k_tasks_usd":priced.then(||round(stats.cost*1000./denominator))});
        for (key, (sum, count)) in stats.by_scorer {
            item["by_scorer"][key] = json!(round(sum / count as f64));
        }
        if stats.turns.1 > 0 {
            item["mean_turns"] = json!(round(stats.turns.0 / stats.turns.1 as f64));
        }
        summary.push(item);
    }
    if gate.is_object() {
        let paired = paired.unwrap_or_default();
        gate["paired_tasks"] = json!(paired);
        gate["min_detectable_drop"] = json!(half_width);
        if paired >= if significant { 30 } else { 1 } {
            gate["passed"] = json!(regressions.is_empty());
            gate["regressed"] = json!(regressions);
        }
    }
    json!({"summary":summary,"gate":gate,"total_cost_usd":(cost*1e6).round()/1e6,"scores":scores,"patches":patches})
}

pub(super) async fn finish(store: &Store, ws: &str, id: &str, guard: &Guard<'_>) -> Result<()> {
    finish_with_retry(store, ws, id, guard, false).await
}

pub(super) async fn finish_with_retry(
    store: &Store,
    ws: &str,
    id: &str,
    guard: &Guard<'_>,
    embedded: bool,
) -> Result<()> {
    let (spec, rows) = store.eval_summary_rows(id, guard).await?;
    if spec["mode"] == "eval" && !rows.is_empty() && rows.iter().all(|r| r["answered"] != true) {
        store
            .transition_eval(id, guard, "failed", Some("Every model call failed."), None)
            .await?;
        return Ok(());
    }
    let local = array(&spec["local_scorers"]);
    if spec["mode"] != "env"
        && rows.iter().any(|r| {
            r["error"] != true
                && local
                    .iter()
                    .filter_map(Value::as_str)
                    .any(|s| r["scores"].get(s).is_none())
        })
    {
        store
            .transition_eval(id, guard, "awaiting_scores", None, None)
            .await?;
        return Ok(());
    }
    let baseline = if let Some(base) = spec.get("baseline_eval").filter(|b| b.is_object()) {
        store
            .baseline_scores(ws, text(base, "id"), text(base, "model"))
            .await?
    } else {
        Value::Null
    };
    let report = tokio::task::spawn_blocking(move || summarize(&spec, &rows, &baseline))
        .await
        .map_err(|_| crate::Problem::internal())?;
    // The embedded worker renews the lease while waiting. Each failed
    // transaction releases its locks before sleeping. Keep the computed report.
    loop {
        match store
            .transition_eval(id, guard, "completed", None, Some(&report))
            .await
        {
            Err(grad_store::StoreError::DatasetBusy) if embedded => {
                tokio::time::sleep(std::time::Duration::from_secs(5)).await;
            }
            result => return Ok(result?),
        }
    }
}
