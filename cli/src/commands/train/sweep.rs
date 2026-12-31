//! A sweep is a client-side batch of ordinary workspace runs. Finish all
//! planning before the first create, and keep the exact requests for submission.
mod report;
mod settings;

use super::{dataset_file, push_first_hint, trainfile, RunFile, TrainArgs};
use crate::cli::{RunSpecArgs, TrainingCompute};
use crate::commands::{cloud_endpoint, on_interrupt, positive, projects, Ctx};
use crate::output::{self, CliError, CliResult};
use crate::tui::inline::sanitize_inline_text;
use futures_util::{stream::FuturesUnordered, StreamExt};
use grad_sdk::{
    Client, CreateOptions, DatasetSnapshot, PlanRunRequest, PlanRunResponse, PlanWithRawFields,
    RunStatus, WaitOptions,
};
use report::Report;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

/// A flag targeting a swept field would silently change which runs get paid for.
pub(super) fn merge_axes(args: &RunSpecArgs, file: &mut RunFile) -> CliResult {
    let seeds_only = file.sweep.is_none();
    if seeds_only && args.seeds.is_none() {
        return Ok(());
    }
    let grid = file.sweep.get_or_insert_with(|| json!({}));
    let groups = match grid {
        Value::Array(groups) => groups.as_mut_slice(),
        _ => std::slice::from_mut(grid),
    };
    // Bound the expansion before copying a potentially long seed list into every group.
    let max = trainfile::sweep::MAX_RUNS;
    if groups
        .len()
        .saturating_mul(args.seeds.as_ref().map_or(1, Vec::len))
        > max
    {
        return Err(CliError::usage(format!(
            "A sweep can contain at most {max} runs"
        )));
    }
    for group in groups {
        let Some(fields) = group
            .as_object_mut()
            .filter(|m| seeds_only || !m.is_empty())
        else {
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
            let overridden = args.set.iter().any(|s| {
                let Some((flag, _)) = s.split_once('=') else {
                    return false;
                };
                let flag = flag.trim();
                let path = if key == "beta" { "loss.beta" } else { key };
                flag == key
                    || flag == path
                    || flag
                        .split_once('.')
                        .is_some_and(|(parent, _)| parent == key)
                    || path.split_once('.').is_some_and(|(parent, field)| {
                        flag == parent
                            && file.params.get(parent).and_then(|v| v.get(field)).is_some()
                    })
            });
            if flagged || overridden {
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
    // Decimal whole-nano totals like $2.01 can land just below an integer
    // after multiplication. Snap only if the integer represents the same cap.
    let scaled = total * 1e9;
    let whole = scaled.round();
    let budget = if whole / 1e9 == total {
        whole
    } else {
        scaled.floor()
    };
    let nanos = (budget / count as f64).floor();
    if nanos < 1.0 || !nanos.is_finite() {
        return Err(CliError::usage(
            "The sweep budget must allow at least one nano-USD per run.",
        ));
    }
    Ok(nanos / 1e9)
}

struct Estimate {
    usd: f64,
    minimum_nanos: f64,
}

impl Estimate {
    fn exceeds_share(&self, cap: f64) -> bool {
        self.minimum_nanos > (cap * 1e9).round()
    }
}

// A six-decimal estimate may be rounded up by half a micro-USD.
// Compare at billing precision so adding decimal amounts cannot erase the tolerance.
fn minimum_nanos(usd: f64) -> f64 {
    let nanos = (usd * 1e9).round();
    if nanos > 0.0 && nanos % 1_000.0 == 0.0 {
        nanos - 500.0
    } else {
        nanos
    }
}

fn estimate(plan: &PlanRunResponse, quoted: Option<f64>, cloud: bool) -> Estimate {
    let costs = &plan.cost_breakdown;
    let token_cost = plan.estimated_tokens as f64 * plan.price_per_million_tokens / 1e6;
    let token_nanos = (token_cost * 1e9).round();
    // Both the planner and Cloud round to six decimals. Only refine a price
    // when token billing reproduces that amount at the same precision.
    let precise = |usd: f64| {
        if usd > 0.0 && (token_cost * 1e6).round() / 1e6 == usd {
            token_nanos
        } else {
            minimum_nanos(usd)
        }
    };
    // The billed quote takes precedence, including a zero. Cloud reprices
    // weighted tokens but can leave the teacher's catalog cost in the breakdown.
    if let Some(usd) = quoted {
        // Cloud uses six decimals. Older standalone planners (e.g. the
        // four-decimal v0.2 API) may send a coarser total without a breakdown.
        // Test the rounding interval in nano-USD, including midpoint ties.
        // A possible rounding loss can raise a warning, never lower a quote.
        let quoted_nanos = (usd * 1e9).round();
        let legacy_rounding = !cloud
            && usd > 0.0
            && token_cost > usd
            && plan.teacher.is_none()
            && costs.train_usd == 0.0
            && costs.teacher_usd == 0.0
            && [1e7, 1e6, 1e5, 1e4]
                .into_iter()
                .any(|unit| quoted_nanos % unit == 0.0 && token_nanos - quoted_nanos <= unit / 2.0);
        return Estimate {
            usd,
            minimum_nanos: if legacy_rounding {
                token_nanos
            } else {
                precise(usd)
            },
        };
    }
    let usd = costs.train_usd + costs.teacher_usd;
    if usd == 0.0 {
        return Estimate {
            usd: token_cost,
            minimum_nanos: token_nanos,
        };
    }
    // Weighted tokens cannot disambiguate two independently rounded components.
    let minimum_nanos = if plan.teacher.is_none() && costs.teacher_usd == 0.0 {
        precise(costs.train_usd)
    } else {
        minimum_nanos(costs.train_usd) + minimum_nanos(costs.teacher_usd)
    };
    Estimate { usd, minimum_nanos }
}

async fn snapshot(client: &Client, req: &PlanRunRequest) -> CliResult<DatasetSnapshot> {
    if let Some(pin) = &req.dataset_snapshot {
        return Ok(pin.clone());
    }
    let dataset = client
        .datasets()
        .get(&req.dataset)
        .await
        .map_err(|e| response_error(e, "the dataset lookup"))?;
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

// Planning already resolves aliases with runs:read. Do not require a separate
// artifacts:read grant, or let a later plan silently switch starting weights.
fn planned_artifact(reference: &str, plan: &PlanRunResponse) -> CliResult<String> {
    let pinned = plan.resolved_config.base_artifact.as_ref().filter(|base| {
        let Some((name, version)) = base.id.split_once('@') else {
            return false;
        };
        !name.is_empty()
            && (reference == base.id || reference.strip_suffix("@latest") == Some(name))
            && !version.is_empty()
            && version != "latest"
            && version
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
    });
    pinned.map(|base| base.id.clone()).ok_or_else(|| {
        CliError::usage(
            "The server did not pin the requested starting artifact. No runs were submitted.",
        )
    })
}

// Keep the slot stable even when defaults change between attempts. Planning
// can check a previously accepted request without reserving the key.
fn trial_options(key: &str, index: usize) -> CreateOptions {
    let prefix = grad_sdk::sha256_hex(key.as_bytes());
    CreateOptions {
        idempotency_key: Some(format!("sweep-{prefix}-{index}")),
    }
}

async fn plan_trial(
    client: &Client,
    req: &mut PlanRunRequest,
    options: &CreateOptions,
) -> CliResult<PlanWithRawFields> {
    let alias = req
        .recipe
        .model
        .as_deref()
        .filter(|s| options.idempotency_key.is_some() && s.ends_with("@latest"));
    let recovery = if alias.is_some() {
        " On retry, replace @latest with the original versioned model from data.model or the retry hint, and keep the original dataset_snapshot."
    } else {
        ""
    };
    let failure = |e| {
        response_error(e, &req.name).hint(format!(
            "Could not plan {}. No runs were submitted.{recovery}",
            req.name
        ))
    };
    // The creation request uses the pinned ID. Resolve a moving alias
    // before comparing the exact request bytes with an earlier submission.
    if let Some(alias) = alias {
        let initial = client.runs().plan(req).await.map_err(failure)?;
        req.recipe.model = Some(planned_artifact(alias, &initial)?);
    }
    let response = client
        .runs()
        .plan_with_raw_fields(req, options)
        .await
        .map_err(failure)?;
    if let Some(reference) = req.recipe.model.as_deref().filter(|s| s.contains('@')) {
        req.recipe.model = Some(planned_artifact(reference, &response.plan)?);
    }
    if response.plan.replay_only == Some(true) && response.plan.existing_run_config.is_none() {
        return Err(CliError::usage(format!(
            "The replay-only plan for {} omitted the saved configuration. No runs were submitted.",
            req.name
        )));
    }
    if let Some(saved) = &response.plan.existing_run_config {
        // Generated defaults (especially split seed zero) must not turn a
        // partial response into evidence that a new trial is distinct.
        let current = &response.plan.resolved_config;
        if options.idempotency_key.is_none()
            || saved.name != req.name
            || saved.dataset != req.dataset
            || saved.dataset_version != response.plan.dataset_version
            || saved.recipe_kind != req.recipe.kind
            || saved.model.is_empty()
            || saved.epochs <= 0
            || saved.batch_size <= 0
            || saved.lr <= 0.0
            || (req.recipe.seed.is_some() && saved.seed != req.recipe.seed)
            || response.existing_split_seed.is_none()
            || req
                .split
                .as_ref()
                .and_then(|s| s.seed)
                .is_some_and(|seed| seed != saved.split.seed)
            || saved.base_artifact.as_ref().map(|b| &b.id)
                != current.base_artifact.as_ref().map(|b| &b.id)
        {
            return Err(CliError::usage(format!(
                "Could not verify the saved configuration for {}. No runs were submitted.",
                req.name
            )));
        }
    }
    Ok(response)
}

// A run's idempotency hash includes the project name. Resolve it once for
// the whole batch, even when the server could infer a sole project today.
enum SweepProject {
    Named(String),
    EmptyWorkspace,
    Omitted,
}

const DEFAULT_PROJECT: &str = "default-project";

impl SweepProject {
    async fn resolve(client: &Client, selected: Option<String>) -> CliResult<Self> {
        if let Some(name) = selected {
            return Ok(Self::Named(name));
        }
        let index = match client.projects().list().await {
            Ok(index) => index,
            // Older servers and restricted tokens may not expose the index.
            Err(e) if matches!(e.status(), 403 | 404 | 501) => return Ok(Self::Omitted),
            Err(e) => return Err(response_error(e, "the project lookup")),
        };
        match index.projects.as_slice() {
            [] => Ok(Self::EmptyWorkspace),
            [only] => {
                grad_core::validate_project_slug(&only.name).map_err(CliError::usage)?;
                Ok(Self::Named(only.name.clone()))
            }
            _ => Err(CliError::usage(
                "This workspace has multiple projects. Select one with --project NAME.",
            )),
        }
    }

    fn name(&self) -> Option<String> {
        match self {
            Self::Named(name) => Some(name.clone()),
            Self::EmptyWorkspace => Some(DEFAULT_PROJECT.to_owned()),
            Self::Omitted => None,
        }
    }
}

pub(super) async fn run(ctx: &Ctx, args: &TrainArgs, file: RunFile, grid: Value) -> CliResult {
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
    if args.idempotency_key.as_deref().is_some_and(|key| {
        key.is_empty() || key.len() > 255 || !key.bytes().all(|b| b.is_ascii_graphic())
    }) {
        return Err(CliError::usage(
            "--idempotency-key must be 1 to 255 visible ASCII characters.",
        ));
    }
    let total = positive(file.max_cost_usd, "max_cost_usd")?;
    let base_seed = file.params.contains_key("seed");
    let mut trials = trainfile::sweep::expand(file, grid)?;
    if base_seed
        && trials
            .iter()
            .any(|(params, _)| params.get("seed").is_some())
    {
        ctx.out
            .warn("Swept training seeds override the base seed in the run file for those trials.");
    }
    let limit = total
        .map(|cap| per_run_limit(cap, trials.len()))
        .transpose()?;
    let first = &trials[0].1;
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
    if args.count {
        super::dataset_path(ctx, first)?;
        ctx.out.line(trials.len().to_string());
        let runs: Vec<_> = trials.iter().map(|(parameters, req)| {
            json!({"name":req.name, "parameters":parameters, "max_cost_usd":limit})
        }).collect();
        return ctx
            .out
            .done(&json!({"run_count":runs.len(), "runs":runs, "max_cost_usd":total}));
    }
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

    let project = if args.omit_project {
        SweepProject::Omitted
    } else {
        // A replay must send the original project name even if it is no
        // longer listed. The keyed planner validates every unaccepted slot.
        let selected = if args.idempotency_key.is_some()
            && (args.spec.project.is_some() || first.dataset_snapshot.is_some())
        {
            projects::selection(args.spec.project.clone(), path)?
        } else {
            projects::submission(ctx, &client, args.spec.project.clone(), path).await?
        };
        SweepProject::resolve(&client, selected).await?
    };
    let pin = snapshot(&client, first).await?;
    let mut warnings = BTreeMap::<String, Vec<String>>::new();
    let mut report = Report::new(
        first.dataset.clone(),
        pin.clone(),
        first.recipe.model.clone(),
        project.name(),
        total,
    );
    // The first submission into an empty workspace will name a project
    // that does not exist yet, so its plan cannot match a previous create.
    let key = args
        .idempotency_key
        .as_deref()
        .filter(|_| !matches!(project, SweepProject::EmptyWorkspace));
    for (i, (parameters, req)) in trials.iter_mut().enumerate() {
        if let SweepProject::Named(name) = &project {
            req.project = Some(name.clone());
        }
        req.recipe.model.clone_from(&report.model);
        req.dataset_snapshot = Some(pin.clone());
        req.max_cost_usd = limit;
        let options = key.map(|key| trial_options(key, i)).unwrap_or_default();
        let response = plan_trial(&client, req, &options).await?;
        report.model.clone_from(&req.recipe.model);
        let mut plan = response.plan;
        if plan.dataset_version != pin.version
            || (req.recipe.seed.is_some() && req.recipe.seed != plan.resolved_config.seed)
            || req
                .split
                .as_ref()
                .and_then(|s| s.seed)
                .is_some_and(|seed| Some(seed) != response.split_seed)
        {
            return Err(CliError::usage(format!(
                "The server did not honor the dataset version, training seed or split seed for {}. No runs were submitted.",
                req.name
            )));
        }
        if plan.labeling.is_some() || plan.cost_breakdown.eval_usd > 0.0 {
            return Err(CliError::usage("Sweeps do not support separate labeling or evaluation charges. Use an already labeled dataset."));
        }
        let cost = estimate(&plan, response.estimated_cost_usd, cloud);
        plan.estimated_cost_usd = cost.usd;
        // A matched key replays the original job. Today's quote cannot
        // predict whether that job will stop at its original budget.
        let accepted = plan.existing_run_config.is_some();
        let budget_warning = |w: &String| w.starts_with("Estimated training cost (");
        if accepted {
            plan.warnings.retain(|w| !budget_warning(w));
        }
        let check_share = !accepted && !plan.warnings.iter().any(budget_warning);
        if let Some(cap) = limit.filter(|&cap| check_share && cost.exceeds_share(cap)) {
            let warning = if (cost.usd * 1e9).round() <= (cap * 1e9).round() {
                "The token cost exceeds this run's budget share even though the displayed estimate fits. Training may stop early."
            } else {
                "The estimate exceeds this run's share of the budget. Training may stop early."
            };
            warnings
                .entry(warning.into())
                .or_default()
                .push(req.name.clone());
        }
        for warning in &plan.warnings {
            warnings
                .entry(sanitize_inline_text(warning))
                .or_default()
                .push(req.name.clone());
        }
        report.add(&ctx.out, req, parameters.take(), plan)?;
    }
    for (warning, mut names) in warnings {
        // Each trial appends its warnings together. Several may have the
        // same visible text after terminal control sequences are removed.
        names.dedup();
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

    submit(ctx, &client, args, project, trials, report).await
}

async fn submit(
    ctx: &Ctx,
    client: &Client,
    args: &TrainArgs,
    project: SweepProject,
    mut trials: Vec<(Value, PlanRunRequest)>,
    mut report: Report,
) -> CliResult {
    if matches!(project, SweepProject::EmptyWorkspace) {
        // The first job normally creates this project implicitly. Do it only
        // after successful preflight so the first POST and retries can name it.
        match client.projects().create(DEFAULT_PROJECT).await {
            Ok(_) => {}
            Err(e) if e.status() == 409 && e.code() == "project_exists" => {}
            Err(e) => return Err(response_error(e, "default project creation")),
        }
        for (_, req) in &mut trials {
            req.project = project.name();
        }
    }
    // Only recommend a project flag once the project exists. No run has
    // been submitted yet, so a failed project setup needs no retry key.
    let key = match &args.idempotency_key {
        Some(key) => key.clone(),
        None => {
            let key = format!("sweep-{}", crate::oauth::random_base64url(16));
            ctx.out.note(format!(
                "To retry this sweep, use --idempotency-key {key} {}",
                report.retry_project_flag()
            ));
            report.retry_key = Some(key.clone());
            key
        }
    };
    let retry = match &report.retry_key {
        Some(key) => format!("--idempotency-key {key}"),
        None => "the same --idempotency-key".into(),
    };
    let hint = report.retry_hint(&retry);
    on_interrupt(&hint);
    let with_recovery = |mut err: CliError| {
        let advice = match err.hint.take() {
            Some(specific) => format!("{specific} {hint}"),
            None => hint.clone(),
        };
        err.hint(advice)
    };
    let axes = report.axes();
    for (i, (_, req)) in trials.iter().enumerate() {
        let options = trial_options(&key, i);
        let response = client
            .runs()
            .create_with_raw_config(req, &options)
            .await
            .map_err(|e| {
                report.error(
                    &ctx.out,
                    response_error(e, &req.name)
                        .hint(format!("Submission stopped at {}. {hint}", req.name)),
                )
            })?;
        ctx.out.line(format!(
            "{}  {}  {}",
            req.name,
            sanitize_inline_text(&response.run.id),
            sanitize_inline_text(response.run.status.as_str())
        ));
        if let Err(err) = report.runs[i].record(response, req, &axes) {
            return Err(report.error(&ctx.out, with_recovery(err)));
        }
    }

    if args.wait {
        let timeout = Duration::from_secs(args.timeout.unwrap_or(86_400));
        // Keep errors already observed if the deadline interrupts the drain.
        let mut failures = BTreeMap::new();
        let polling = poll_runs(client, &mut report, &trials, &axes, &mut failures);
        let timed_out = tokio::time::timeout(timeout, polling).await.is_err();
        report.aggregate(&ctx.out);
        report.print_results(&ctx.out);
        // Keep the first failure in sweep order as the exit status. Preserve
        // other observed errors and their recovery advice even on timeout.
        if let Some((_, err)) = failures.pop_first() {
            for (i, other) in failures {
                let name = &trials[i].1.name;
                let id = sanitize_inline_text(report.runs[i].run_id.as_deref().unwrap_or_default());
                let code = sanitize_inline_text(&other.code);
                let detail = other.human.map(|(text, _)| text).unwrap_or(other.message);
                let message = sanitize_inline_text(&detail);
                let mut warning = format!("{name} ({id}) also failed ({code}): {message}");
                if let Some(hint) = other.hint {
                    warning.push(' ');
                    warning.push_str(&sanitize_inline_text(&hint));
                }
                ctx.out.warn(warning);
            }
            return Err(report.error(&ctx.out, with_recovery(err)));
        }
        if timed_out {
            return Err(report.error(
                &ctx.out,
                CliError::general("timeout", "Timed out waiting for sweep results.").hint(hint),
            ));
        }
        if report
            .runs
            .iter()
            .any(|r| r.status != Some(RunStatus::Completed))
        {
            return Err(report.error(
                &ctx.out,
                CliError::new(
                    output::EXIT_RUN_FAILED,
                    "sweep_failed",
                    "One or more sweep runs did not complete.",
                ),
            ));
        }
    }
    report.warn_incomplete(&ctx.out);
    ctx.out.done(&report)
}

// Both the decoder's explanation and its body excerpt can contain server
// values. Report the operation without the body, credentials or query string.
fn response_error(error: grad_sdk::Error, context: &str) -> CliError {
    match error {
        grad_sdk::Error::RunMismatch { .. } => CliError::general(
            "run_mismatch",
            format!("The server returned a different run while polling {context}."),
        ),
        grad_sdk::Error::Decode { method, url, .. } => {
            let endpoint = url::Url::parse(&url)
                .map(|url| format!("{method} {}", url.path()))
                .unwrap_or(method);
            CliError::general(
                "decode_error",
                format!("Could not decode the {endpoint} response for {context}."),
            )
        }
        other => other.into(),
    }
}

async fn poll_runs(
    client: &Client,
    report: &mut Report,
    trials: &[(Value, PlanRunRequest)],
    axes: &BTreeSet<String>,
    failures: &mut BTreeMap<usize, CliError>,
) {
    // Poll in bounded rounds so a slow run cannot hide completed siblings.
    // Record each response immediately, including when the overall wait expires.
    let opts = WaitOptions::default();
    let mut interval = opts.interval;
    let mut errors = vec![0; report.runs.len()];
    loop {
        let pending: Vec<_> = report
            .runs
            .iter()
            .enumerate()
            .filter(|(_, row)| !row.status.as_ref().is_some_and(RunStatus::is_terminal))
            .filter_map(|(i, row)| Some((i, row.run_id.clone()?, row.status.clone()?)))
            .collect();
        let mut requests = pending.into_iter().map(|(i, id, status)| async move {
            (i, client.runs().poll_with_raw_config(&id, &status).await)
        });
        let mut responses: FuturesUnordered<_> = requests.by_ref().take(5).collect();
        let mut waiting = false;
        while let Some((i, result)) = responses.next().await {
            let result = match result {
                Ok(response) => {
                    // A partial poll can still supply cost and saved settings.
                    // Only a reported status resets the per-run retry count.
                    if response.status_reported {
                        errors[i] = 0;
                    } else {
                        errors[i] += 1;
                    }
                    waiting |= !response.run.status.is_terminal();
                    let recorded = report.runs[i].record(response, &trials[i].1, axes);
                    if recorded.is_ok() && errors[i] > opts.max_transient_errors {
                        Err(CliError::general(
                            "missing_status",
                            format!(
                                "The server repeatedly omitted the status of {}.",
                                trials[i].1.name
                            ),
                        ))
                    } else {
                        recorded
                    }
                }
                Err(e) if e.is_transient() && errors[i] < opts.max_transient_errors => {
                    errors[i] += 1;
                    waiting = true;
                    Ok(())
                }
                Err(e) => Err(response_error(e, &trials[i].1.name)),
            };
            // After a permanent failure drain only the in-flight requests.
            if let Err(err) = result {
                failures.insert(i, err);
            } else if failures.is_empty() {
                if let Some(next) = requests.next() {
                    responses.push(next);
                }
            }
        }
        if !failures.is_empty() || !waiting {
            return;
        }
        tokio::time::sleep(interval).await;
        interval = (interval * 2).min(opts.max_interval);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exceeds_share(plan: &PlanRunResponse, cap: f64) -> bool {
        estimate(plan, Some(plan.estimated_cost_usd), false).exceeds_share(cap)
    }

    #[test]
    fn budget_fallback_respects_rounded_totals_and_exact_token_costs() {
        let cap = per_run_limit(1.0, 6).unwrap();
        let mut plan = PlanRunResponse {
            estimated_cost_usd: 0.166667,
            ..Default::default()
        };
        assert!(!exceeds_share(&plan, cap));
        assert!(exceeds_share(&plan, 0.166666499));
        plan.estimated_cost_usd = 0.166666667;
        assert!(exceeds_share(&plan, cap));
        plan.estimated_cost_usd = 0.166667;
        plan.estimated_tokens = 1_000_000;
        plan.price_per_million_tokens = 0.166666666;
        assert!(!exceeds_share(&plan, cap));
        plan.price_per_million_tokens = 0.166666667;
        assert!(exceeds_share(&plan, cap));
        assert!(estimate(&plan, None, false).exceeds_share(cap));
        plan.estimated_cost_usd = 0.167;
        plan.price_per_million_tokens = 0.167;
        assert!(exceeds_share(&plan, 0.1669996));
        plan.estimated_cost_usd = 0.17;
        plan.price_per_million_tokens = 0.1666;
        assert!(exceeds_share(&plan, cap));
        plan.price_per_million_tokens = 0.166;
        assert!(exceeds_share(&plan, 0.168));
        assert!(!exceeds_share(&plan, 0.17));
    }

    #[test]
    fn cloud_uses_six_decimals_even_without_a_breakdown() {
        let mut plan = PlanRunResponse {
            estimated_tokens: 1_000_000,
            estimated_cost_usd: 0.1234,
            price_per_million_tokens: 0.123403,
            ..Default::default()
        };
        let cloud = estimate(&plan, Some(0.1234), true);
        assert!(!cloud.exceeds_share(0.1234));
        assert!(cloud.exceeds_share(0.12339));
        plan.price_per_million_tokens = 0.1234001;
        assert!(estimate(&plan, Some(0.1234), true).exceeds_share(0.1234));
    }

    #[test]
    fn older_planners_may_round_to_three_four_or_five_decimal_places() {
        for (quote, token_cost) in [(0.123, 0.12349), (0.1234, 0.12345), (0.12345, 0.123454)] {
            let plan = PlanRunResponse {
                estimated_tokens: 1_000_000,
                estimated_cost_usd: quote,
                price_per_million_tokens: token_cost,
                ..Default::default()
            };
            assert!(exceeds_share(&plan, quote), "{quote}");
            assert!(!exceeds_share(&plan, token_cost), "{quote}");
        }
    }

    #[test]
    fn legacy_quote_can_hide_a_higher_token_cost_when_rounded_to_cents() {
        let mut plan = PlanRunResponse {
            estimated_tokens: 1_000_000,
            estimated_cost_usd: 0.17,
            price_per_million_tokens: 0.1704,
            ..Default::default()
        };
        assert!(exceeds_share(&plan, 0.17));
        assert!(!exceeds_share(&plan, 0.1704));
        assert_eq!(estimate(&plan, Some(0.17), false).usd, 0.17);
        plan.cost_breakdown.train_usd = 0.17;
        assert!(!exceeds_share(&plan, 0.17));
        plan.cost_breakdown.train_usd = 0.0;
        plan.teacher = Some(Default::default());
        assert!(!exceeds_share(&plan, 0.17));
    }

    #[test]
    fn unquoted_training_only_breakdown_uses_matching_token_precision() {
        let cap = per_run_limit(1.0, 6).unwrap();
        let mut plan = PlanRunResponse {
            estimated_tokens: 1_000_000,
            price_per_million_tokens: 0.1666669,
            ..Default::default()
        };
        plan.cost_breakdown.train_usd = 0.166667;
        let cost = estimate(&plan, None, false);
        assert_eq!(cost.usd, 0.166667);
        assert!(cost.exceeds_share(cap));
        plan.price_per_million_tokens = 0.1666666;
        assert!(!estimate(&plan, None, false).exceeds_share(cap));
        plan.price_per_million_tokens = 1.0;
        assert!(!estimate(&plan, None, false).exceeds_share(cap));
    }

    #[test]
    fn distillation_uses_the_total_without_double_charging_weighted_tokens() {
        let mut plan = PlanRunResponse {
            estimated_cost_usd: 5.5,
            estimated_tokens: 1_000_000,
            price_per_million_tokens: 1.0,
            teacher: Some(Default::default()),
            ..Default::default()
        };
        plan.cost_breakdown.train_usd = 0.5;
        plan.cost_breakdown.teacher_usd = 5.0;
        assert!(exceeds_share(&plan, 2.0));
        plan.estimated_cost_usd = 0.0;
        assert!(!exceeds_share(&plan, 2.0));
        plan.estimated_cost_usd = 5.5;
        plan.estimated_tokens = 5_500_000;
        assert!(!exceeds_share(&plan, 5.5));
        assert!(exceeds_share(&plan, 5.499999999));
    }

    #[test]
    fn independently_rounded_parts_allow_for_both_rounding_errors() {
        let mut plan = PlanRunResponse::default();
        plan.cost_breakdown.train_usd = 0.1;
        plan.cost_breakdown.teacher_usd = 0.2;
        let fallback = estimate(&plan, None, false);
        assert!(!fallback.exceeds_share(0.2999991));
        assert!(fallback.exceeds_share(0.2999989));
        // A quoted total has only one rounding error, even if the parts add up.
        assert!(estimate(&plan, Some(0.3), false).exceeds_share(0.2999991));
        // A coincidental match between token cost and the sum of two
        // rounded parts is not an independent quote.
        plan.cost_breakdown.teacher_usd = 0.1;
        plan.estimated_tokens = 1_000_000;
        plan.price_per_million_tokens = 0.2;
        assert!(!estimate(&plan, None, false).exceeds_share(0.1999991));
        assert!(estimate(&plan, Some(0.2), false).exceeds_share(0.1999991));
    }

    #[test]
    fn budgets_round_down_at_billing_precision() {
        assert_eq!(per_run_limit(1.0, 6).unwrap(), 0.166666666);
        assert_eq!(per_run_limit(2.01, 3).unwrap(), 0.67);
        assert_eq!(per_run_limit(15e-9, 15).unwrap(), 1e-9);
        assert!(per_run_limit(14.99e-9, 15).is_err());
        assert!(per_run_limit(1e-9, 2).is_err());
    }
}
