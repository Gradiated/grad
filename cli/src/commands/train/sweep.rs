//! A sweep is a client-side batch of ordinary workspace runs. Finish all
//! planning before the first create, and keep the exact requests for submission.
mod report;

use super::{dataset_file, push_first_hint, trainfile, RunFile, TrainArgs};
use crate::cli::{RunSpecArgs, TrainingCompute};
use crate::commands::{cloud_endpoint, on_interrupt, positive, projects, Ctx};
use crate::output::{self, CliError, CliResult};
use crate::tui::inline::sanitize_inline_text;
use grad_sdk::{
    Client, CreateOptions, DatasetSnapshot, Error, PlanRunRequest, RunStatus, WaitOptions,
};
use report::Report;
use serde_json::{json, Value};
use std::time::Duration;

/// A flag targeting a swept field would silently change which runs get paid for.
pub(super) fn merge_axes(args: &RunSpecArgs, file: &mut RunFile) -> CliResult {
    let Some(grid) = &mut file.sweep else {
        if let Some(seeds) = &args.seeds {
            if args
                .set
                .iter()
                .any(|s| s.split_once('=').is_some_and(|(k, _)| k.trim() == "seed"))
            {
                return Err(CliError::usage("Choose either --seeds or --set seed."));
            }
            file.sweep = Some(json!({"seed": seeds}));
        }
        return Ok(());
    };
    let groups = match grid {
        Value::Array(groups) => groups.as_mut_slice(),
        _ => std::slice::from_mut(grid),
    };
    for group in groups {
        let Some(fields) = group.as_object_mut().filter(|m| !m.is_empty()) else {
            return Err(CliError::usage(
                "Each sweep group must be a non-empty mapping.",
            ));
        };
        if let Some(seeds) = &args.seeds {
            if fields.contains_key("seed") {
                return Err(CliError::usage("Choose either sweep.seed or --seeds."));
            }
            fields.insert("seed".into(), json!(seeds));
        }
        for key in fields.keys() {
            let key = if key == "learning_rate" {
                "lr"
            } else {
                key.as_str()
            };
            let flagged = match key {
                "lr" => args.lr.is_some(),
                "lr_scale" => args.lr_scale.is_some(),
                "epochs" => args.epochs.is_some(),
                "batch_size" => args.batch_size.is_some(),
                "adapter.rank" => args.adapter_rank.is_some(),
                "beta" => args.beta.is_some(),
                "temperature" => args.temperature.is_some(),
                "group_size" => args.group_size.is_some(),
                "kl_coef" => args.kl_coef.is_some(),
                _ => false,
            };
            if flagged
                || args
                    .set
                    .iter()
                    .any(|s| s.split_once('=').is_some_and(|(k, _)| k.trim() == key))
            {
                return Err(CliError::usage(format!(
                    "'{key}' is set by both a flag and the sweep. Remove one of them."
                )));
            }
        }
    }
    Ok(())
}

fn per_run_limit(total: f64, count: usize) -> CliResult<f64> {
    // Billing rounds each run to nano-USD. Leave any remainder unallocated.
    let nanos = (total * 1e9 / count as f64).floor();
    if nanos < 1.0 || !nanos.is_finite() {
        return Err(CliError::usage(
            "The sweep budget must allow at least one nano-USD per run.",
        ));
    }
    Ok(nanos / 1e9)
}

async fn snapshot(client: &Client, req: &PlanRunRequest) -> CliResult<DatasetSnapshot> {
    if let Some(pin) = &req.dataset_snapshot {
        return Ok(pin.clone());
    }
    let dataset = client.datasets().get(&req.dataset).await?;
    if dataset.ready_version < 1 {
        return Err(CliError::usage(
            "This dataset has no readable version yet. Retry when the import completes.",
        ));
    }
    Ok(DatasetSnapshot {
        id: dataset.id,
        version: dataset.ready_version,
    })
}

pub(super) async fn run(ctx: &Ctx, args: &TrainArgs, file: RunFile, grid: Value) -> CliResult {
    let total = positive(file.max_cost_usd, "max_cost_usd")?;
    let mut trials = trainfile::sweep::expand(file, grid)?;
    let limit = total
        .map(|cap| per_run_limit(cap, trials.len()))
        .transpose()?;
    if args.count {
        ctx.out.line(trials.len().to_string());
        let runs: Vec<_> = trials.iter().map(|(parameters, req)| {
            json!({"name":req.name, "parameters":parameters, "max_cost_usd":limit})
        }).collect();
        return ctx
            .out
            .done(&json!({"run_count":runs.len(), "runs":runs, "max_cost_usd":total}));
    }
    if matches!(
        args.compute(),
        Some(TrainingCompute::Local | TrainingCompute::Worker(_))
    ) || args.progress_jsonl
    {
        return Err(CliError::usage(
            "Sweeps use queued workspace runs. Omit --local, private compute and --progress-jsonl.",
        ));
    }
    args.validate_mode(false)?;
    let first = &trials[0].1;
    let path = args.spec.file.as_deref();
    let run_file = path.filter(|_| args.spec.dataset.is_none());
    if let Some(input) = dataset_file(ctx, first, run_file, true)? {
        return Err(CliError::usage(push_first_hint(
            &ctx.global,
            &input.path,
            Some(&input.name),
            run_file,
        )));
    }
    if first
        .recipe
        .evals
        .as_ref()
        .is_some_and(|evals| !evals.is_empty())
    {
        return Err(CliError::usage(
            "Sweeps do not support separately billed checkpoint evals. Remove recipe.evals.",
        ));
    }
    let client = ctx.client().await?;
    let cloud = cloud_endpoint(client.base_url());
    if !cloud && args.compute() == Some(TrainingCompute::Cloud) {
        return Err(CliError::usage(
            "The selected endpoint changed. Retry with --profile.",
        ));
    }
    if cloud && !args.plan && total.is_none() {
        return Err(CliError::usage("Set --max-cost-usd for the whole sweep before starting Cloud training. Use --plan to preview it."));
    }

    let project = projects::submission(ctx, &client, args.spec.project.clone(), path).await?;
    let pin = snapshot(&client, first).await?;
    let model = match &first.recipe.model {
        Some(reference) if reference.ends_with("@latest") => {
            Some(client.artifacts().get(reference).await?.id)
        }
        other => other.clone(),
    };
    let mut warnings = std::collections::BTreeMap::<String, Vec<String>>::new();
    let mut report = Report::new(pin.clone(), total);
    for (parameters, req) in &mut trials {
        req.project = project.clone();
        req.recipe.model = model.clone();
        req.dataset_snapshot = Some(pin.clone());
        req.max_cost_usd = limit;
        let plan = client.runs().plan(req).await.map_err(|e| {
            CliError::from(e).hint(format!(
                "Could not plan {}. No runs were submitted.",
                req.name
            ))
        })?;
        if plan.dataset_version != pin.version
            || (req.recipe.seed.is_some() && req.recipe.seed != plan.resolved_config.seed)
        {
            return Err(CliError::usage(format!(
                "The server did not honor the dataset version or training seed for {}. Update the server before running this sweep.",
                req.name
            )));
        }
        if plan.labeling.is_some() || plan.cost_breakdown.eval_usd > 0.0 {
            return Err(CliError::usage("Sweeps do not support separate labeling or evaluation charges. Use an already labeled dataset."));
        }
        for warning in &plan.warnings {
            warnings
                .entry(sanitize_inline_text(warning))
                .or_default()
                .push(req.name.clone());
        }
        report.add(req, parameters.take(), &plan);
    }
    for (warning, names) in warnings {
        let scope = if names.len() == trials.len() {
            "All runs".to_owned()
        } else {
            names.join(", ")
        };
        ctx.out.warn(format!("{scope} · {warning}"));
    }
    report.print_plan(&ctx.out);
    if args.plan {
        return ctx.out.done(&report);
    }

    submit(ctx, &client, args, trials, report).await
}

async fn submit(
    ctx: &Ctx,
    client: &Client,
    args: &TrainArgs,
    trials: Vec<(Value, PlanRunRequest)>,
    mut report: Report,
) -> CliResult {
    let key = match &args.idempotency_key {
        Some(key)
            if key.is_empty() || key.len() > 255 || !key.bytes().all(|b| b.is_ascii_graphic()) =>
        {
            return Err(CliError::usage(
                "--idempotency-key must be 1 to 255 visible ASCII characters.",
            ));
        }
        Some(key) => key.clone(),
        None => {
            let key = format!("sweep-{}", crate::oauth::random_base64url(16));
            ctx.out
                .note(format!("To retry this sweep, use --idempotency-key {key}"));
            report.retry_key = Some(key.clone());
            key
        }
    };
    let retry = match &report.retry_key {
        Some(key) => format!("--idempotency-key {key}"),
        None => "the same --idempotency-key".into(),
    };
    let hint = format!("Submitted runs keep going. Retry the unchanged sweep with {retry}.");
    on_interrupt(&hint);
    // Keep the index stable across retries. A changed request for an existing
    // slot must hit the server's conflict check instead of becoming a new job.
    let prefix = grad_sdk::sha256_hex(key.as_bytes());
    for (i, (_, req)) in trials.iter().enumerate() {
        let options = CreateOptions {
            idempotency_key: Some(format!("sweep-{prefix}-{i}")),
        };
        let run = client.runs().create(req, &options).await.map_err(|e| {
            report.error(
                CliError::from(e).hint(format!("Submission stopped at {}. {hint}", req.name)),
            )
        })?;
        ctx.out
            .line(format!("{}  {}  {}", req.name, run.id, run.status));
        report.runs[i].record(&run);
    }

    if args.wait {
        let timeout = Duration::from_secs(args.timeout.unwrap_or(86_400));
        match tokio::time::timeout(timeout, wait(client, &mut report)).await {
            Err(_) => {
                return Err(report.error(
                    CliError::general("timeout", "Timed out waiting for sweep results.").hint(hint),
                ))
            }
            Ok(Err(err)) => return Err(report.error(err.hint(hint))),
            Ok(Ok(())) => {}
        }
        report.print_results(&ctx.out);
        if report
            .runs
            .iter()
            .any(|r| r.status != Some(RunStatus::Completed))
        {
            return Err(report.error(CliError::new(
                output::EXIT_RUN_FAILED,
                "sweep_failed",
                "One or more sweep runs did not complete.",
            )));
        }
    }
    ctx.out.done(&report)
}

async fn wait(client: &Client, report: &mut Report) -> CliResult {
    let opts = WaitOptions {
        timeout: None,
        ..Default::default()
    };
    for trial in &mut report.runs {
        if trial.status.as_ref().is_some_and(RunStatus::is_terminal) {
            continue;
        }
        let Some(id) = &trial.run_id else { continue };
        match client.runs().wait(id, &opts).await {
            Ok(run) => trial.record(&run),
            Err(Error::RunFailed(run)) => trial.record(&run),
            Err(e) => return Err(e.into()),
        }
    }
    report.aggregate();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budgets_round_down_at_billing_precision() {
        assert_eq!(per_run_limit(1.0, 6).unwrap(), 0.166666666);
        assert!(per_run_limit(1e-9, 2).is_err());
    }
}
