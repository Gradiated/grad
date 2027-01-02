//! `grad train` and `grad runs`.

mod examples;
mod input;
mod inspection;
mod sweep;

use grad_sdk::{
    Artifact, ArtifactFormat, AttemptKind, CheckpointUpdate, Client, CreateOptions,
    Error as SdkError, EvalReport, ListParams, MetricPoint, MetricsQuery, Page, PhaseEvent,
    PlanRunRequest, PlanRunResponse, RecipeKind, Run, RunEvent, RunFilter, RunPhase, RunStatus,
    Trainer, TrainerMode, TrainerStatus, WaitOptions,
};
use serde::Serialize;
use serde_json::{json, Value};
use std::io::{IsTerminal, Write};
use std::time::{Duration, Instant};

use super::{
    cmp_created_newest_first, in_range, more_hint_with_args, on_interrupt, page, positive,
    resolve_run, resolve_run_or_trainer, resolve_run_or_trainer_to_change, resolve_run_to_change,
    Ctx, ResolvedTarget,
};
use crate::cli::{CheckpointsCmd, RunListKind, RunSpecArgs, RunsCmd, TrainArgs};
use crate::output::{
    self, bytes, compact, num, opt, pct, thousands, trainer_status_label, usd, when, CliError,
    CliResult, Out,
};
use crate::trainfile::{self, RunFile};
use crate::tui;
use crate::tui::inline::{kv_lines, sanitize_inline_text, Paint, Spinner};

/// Merge `-f FILE` with flags before resolving one or more requests.
fn run_file(a: &RunSpecArgs) -> CliResult<RunFile> {
    let mut rf = match &a.file {
        Some(p) => trainfile::parse(p)?,
        None => RunFile::default(),
    };
    if a.dataset.is_some() {
        rf.dataset = a.dataset.clone();
        rf.dataset_snapshot = None;
    } else if rf.dataset_snapshot.is_none() {
        if let (Some(p), Some(d)) = (&a.file, &rf.dataset) {
            rf.dataset = Some(run_file_dataset(p, d));
        }
    }
    if a.name.is_some() {
        rf.name = a.name.clone();
    }
    if a.recipe.is_some() {
        rf.recipe = a.recipe.clone();
    }
    if let Some(c) = positive(a.max_cost_usd, "--max-cost-usd")? {
        rf.max_cost_usd = Some(c);
    }
    let p = &mut rf.params;
    let mut set = |k: &str, v: Option<Value>| {
        if let Some(v) = v {
            p.insert(k.to_string(), v);
        }
    };
    set("model", a.model.clone().map(Value::String));
    set(
        "models",
        a.models.clone().map(|m| {
            json!(m
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>())
        }),
    );
    if let Some(lr) = &a.lr {
        let v = if lr == "auto" {
            json!("auto")
        } else {
            let x: f64 = lr.parse().map_err(|_| {
                CliError::usage(format!("--lr must be \"auto\" or a number, got '{}'", lr))
            })?;
            positive(Some(x), "--lr")?;
            json!(x)
        };
        set("lr", Some(v));
    }
    set(
        "lr_scale",
        positive(a.lr_scale, "--lr-scale")?.map(|x| json!(x)),
    );
    set("epochs", a.epochs.map(|x| json!(x)));
    set("batch_size", a.batch_size.map(|x| json!(x)));
    set("train_on", a.train_on.clone().map(Value::String));
    set("thinking", a.thinking.clone().map(Value::String));
    set(
        "reasoning_effort",
        a.reasoning_effort.clone().map(Value::String),
    );
    set("beta", positive(a.beta, "--beta")?.map(|x| json!(x)));
    set(
        "max_quality_drop",
        in_range(a.max_quality_drop, "--max-quality-drop", 0.0, 1.0)?.map(|x| json!(x)),
    );
    set("num_tokens", a.num_tokens.map(|x| json!(x)));
    set("pool", a.pool.as_ref().map(|k| json!({ "kind": k })));
    set("temp", positive(a.temp, "--temp")?.map(|x| json!(x)));
    set("validator", a.validator.clone().map(Value::String));
    set(
        "validator_pattern",
        a.validator_pattern.clone().map(Value::String),
    );
    set("system_prompt", a.system_prompt.clone().map(Value::String));
    if let Some(g) = a.group_size {
        if g < 2 {
            return Err(CliError::usage(format!(
                "--group-size must be >= 2, got {}",
                g
            )));
        }
        set("group_size", Some(json!(g)));
    }
    if let Some(m) = a.max_tokens {
        if m < 1 {
            return Err(CliError::usage(format!(
                "--max-tokens must be >= 1, got {}",
                m
            )));
        }
        set("max_tokens", Some(json!(m)));
    }
    if let Some(t) = a.temperature {
        if !t.is_finite() || t <= 0.0 || t > 2.0 {
            return Err(CliError::usage(format!(
                "--temperature must be in (0, 2], got {}",
                t
            )));
        }
        set("temperature", Some(json!(t)));
    }
    set("advantage", a.advantage.clone().map(Value::String));
    set(
        "kl_coef",
        in_range(a.kl_coef, "--kl-coef", 0.0, 10.0)?.map(|x| json!(x)),
    );
    set(
        "clip_low",
        in_range(a.clip_low, "--clip-low", 0.0, 1.0)?.map(|x| json!(x)),
    );
    set(
        "clip_high",
        in_range(a.clip_high, "--clip-high", 0.0, 1.0)?.map(|x| json!(x)),
    );
    set("skip_zero_var", a.skip_zero_var.map(|x| json!(x)));
    if let Some(s) = a.max_steps {
        if s < 1 {
            return Err(CliError::usage(format!(
                "--max-steps must be >= 1, got {}",
                s
            )));
        }
        set("max_steps", Some(json!(s)));
    }
    set("teacher", a.teacher.clone().map(Value::String));
    set(
        "rollout",
        a.rollout.as_ref().map(|r| {
            let mut v = json!({"kind": r.replace('-', "_")});
            if let Some(n) = a.max_new_tokens {
                v["max_new_tokens"] = json!(n);
            }
            v
        }),
    );
    set("rubric", a.score.clone().map(Value::String));
    if let Some(r) = &a.rubric {
        let path = std::path::Path::new(r);
        let v = if path.is_file() {
            serde_json::to_value(super::eval::load_rubric(path)?)
                .map_err(|e| CliError::usage(e.to_string()))?
        } else {
            Value::String(r.clone())
        };
        set("rubric", Some(v));
    }
    if let Some(path) = &a.context_file {
        let text = std::fs::read_to_string(path)
            .map_err(|e| CliError::usage(format!("--context-file {}: {}", path.display(), e)))?;
        set("context_text", Some(Value::String(text)));
    }
    if let Some(rank) = a.adapter_rank {
        let mut adapter = p
            .get("adapter")
            .cloned()
            .filter(|v| v.get("kind").and_then(Value::as_str) == Some("lora"))
            .unwrap_or_else(|| json!({"kind": "lora"}));
        adapter["rank"] = json!(rank);
        p.insert("adapter".into(), adapter);
    }
    for s in &a.set {
        let (k, v) = trainfile::parse_set(s)?;
        trainfile::apply_set(&mut rf, &k, v)?;
    }
    if a.split.is_some() || a.eval_fraction.is_some() {
        let mut split = rf.split.take().unwrap_or_else(|| json!({}));
        if !split.is_object() {
            return Err(CliError::usage("Expected a mapping for 'split'"));
        }
        if let Some(s) = &a.split {
            split["strategy"] = json!(s);
        }
        if let Some(f) = in_range(a.eval_fraction, "--eval-fraction", 0.0, 0.9)? {
            split["eval_fraction"] = json!(f);
        }
        rf.split = Some(split);
    }
    sweep::merge_axes(a, &mut rf)?;
    Ok(rf)
}

#[cfg(test)]
fn build_request(a: &RunSpecArgs) -> CliResult<PlanRunRequest> {
    trainfile::build_request(run_file(a)?)
}

/// A local file passed as `--dataset`, which takes a pushed dataset's name.
struct DatasetFile {
    path: std::path::PathBuf,
    name: String,
}

/// Validate explicit paths and unsupported sources without requiring an upload.
fn dataset_path(ctx: &Ctx, request: &PlanRunRequest) -> CliResult<Option<std::path::PathBuf>> {
    // A snapshot always names server data, even if a local file has the same name.
    if request.dataset_snapshot.is_some() {
        return Ok(None);
    }
    let dataset = request.dataset.as_str();
    if let Some(repo) = dataset.strip_prefix("hf://") {
        return Err(CliError::usage(format!(
            "Only `grad train --local` reads hf:// datasets directly. To train on a server, import it first:\n  {}\nthen pass --dataset with that name{}",
            grad_command(&ctx.global, &["datasets", "import", "hf", repo]),
            key_note(&ctx.global)
        )));
    }
    if !looks_like_file(dataset) {
        return Ok(None);
    }
    let path = std::path::PathBuf::from(dataset);
    if !path.is_file() {
        return Err(CliError::usage(format!(
            "--dataset takes a pushed dataset name, and there is no file at {dataset}."
        )));
    }
    Ok(Some(path))
}

/// Runs before any request. Scripts, `--json` and `--progress-jsonl` get the
/// push command instead of a prompt.
fn dataset_file(
    ctx: &Ctx,
    request: &PlanRunRequest,
    run_file: Option<&std::path::Path>,
    inspect_only: bool,
) -> CliResult<Option<DatasetFile>> {
    let Some(path) = dataset_path(ctx, request)? else {
        return Ok(None);
    };
    let name = dataset_name_for(&path);
    let interactive = !ctx.global.is_non_interactive()
        && std::io::stdin().is_terminal()
        && std::io::stderr().is_terminal();
    match name {
        Some(name) if interactive || inspect_only => Ok(Some(DatasetFile { path, name })),
        name => Err(CliError::usage(push_first_hint(
            &ctx.global,
            &path,
            name.as_deref(),
            run_file,
        ))),
    }
}

/// Dataset names never contain a path separator. A bare `x.jsonl` is a file
/// only when it exists, so a dataset named `x.jsonl` still works.
fn looks_like_file(dataset: &str) -> bool {
    dataset.contains(['/', '\\'])
        || (has_json_suffix(dataset) && std::path::Path::new(dataset).is_file())
}

fn has_json_suffix(dataset: &str) -> bool {
    let lower = dataset.to_ascii_lowercase();
    lower.ends_with(".jsonl") || lower.ends_with(".json")
}

/// A relative file path in a run file is read next to the run file, like
/// `context.file`, when that file exists; otherwise from the working
/// directory, as before. Applies to server and `--local` runs alike. Dataset
/// names and `hf://` URLs pass through unchanged.
fn run_file_dataset(run_file: &std::path::Path, dataset: &str) -> String {
    let path = std::path::Path::new(dataset);
    let Some(dir) = run_file.parent() else {
        return dataset.to_owned();
    };
    if dataset.contains("://") || path.is_absolute() {
        return dataset.to_owned();
    }
    let joined = dir.join(path);
    if !(dataset.contains(['/', '\\']) || has_json_suffix(dataset)) {
        return dataset.to_owned();
    }
    if joined.is_file() {
        return joined.to_string_lossy().into_owned();
    }
    if path.is_file() {
        // Older run files used working-directory paths; keep them working,
        // but say which file is used so a stray copy can't be picked silently.
        eprintln!(
            "warning: {} is not next to {}; using {dataset} from the working directory",
            joined.display(),
            run_file.display()
        );
    }
    dataset.to_owned()
}

async fn confirmed() -> CliResult<bool> {
    // A detached thread keeps Ctrl-C working: the signal handler can end the
    // command, and exiting the process does not wait for this read.
    let (tx, rx) = tokio::sync::oneshot::channel();
    std::thread::spawn(move || {
        let mut answer = String::new();
        let _ = tx.send(std::io::stdin().read_line(&mut answer).map(|_| answer));
    });
    let answer = rx.await.map_err(std::io::Error::other)??;
    Ok(matches!(answer.trim(), "y" | "Y" | "yes"))
}

/// Ask, push, wait until the new version is ready, and return its name.
async fn push_dataset_file(
    ctx: &Ctx,
    c: &Client,
    file: DatasetFile,
    run_file: Option<&std::path::Path>,
) -> CliResult<grad_sdk::Dataset> {
    let DatasetFile { path, name } = file;
    let target = match c.datasets().get(&name).await {
        Ok(_) => "adds a version to the existing dataset",
        Err(SdkError::NotFound(_)) => "new dataset",
        Err(e) => return Err(e.into()),
    };
    write!(
        std::io::stderr().lock(),
        "--dataset takes a pushed dataset name, and {} is a file.\nPush it to {} as \"{}\" ({})? [y/N] ",
        path.display(),
        c.base_url(),
        name,
        target
    )?;
    if !confirmed().await? {
        return Err(CliError::usage(push_first_hint(
            &ctx.global,
            &path,
            Some(&name),
            run_file,
        )));
    }
    let d = crate::commands::data::push_file(&ctx.out, c, &name, &path, 1000).await?;
    if d.ready_version < d.version {
        ctx.out
            .note(format!("Waiting for version {} to be ready", d.version));
        c.datasets()
            .wait_ready(&name, d.version, &WaitOptions::default())
            .await?;
    }
    ctx.out.note(match run_file {
        Some(rf) => format!(
            "Next time, set `dataset: \"{name}\"` in {} to skip the push.",
            rf.display()
        ),
        None => format!("Next time, pass `--dataset {name}` to skip the push."),
    });
    Ok(d)
}

/// The file's stem as a dataset name: lowercase letters, digits, dots,
/// underscores and hyphens, starting with a letter or digit, at most 64.
fn dataset_name_for(file: &std::path::Path) -> Option<String> {
    let stem = file.file_stem()?.to_str()?.to_lowercase();
    let name: String = stem
        .chars()
        .map(|c| match c {
            'a'..='z' | '0'..='9' | '.' | '_' | '-' => c,
            _ => '-',
        })
        .skip_while(|c| !c.is_ascii_alphanumeric())
        .take(64)
        .collect();
    let name = name.trim_end_matches(['-', '.', '_']);
    (!name.is_empty()).then(|| name.to_owned())
}

/// Tells the user to fill in the `KEY` placeholder `grad_command` printed.
fn key_note(global: &crate::cli::Global) -> &'static str {
    match global.api_key.as_deref() {
        Some(k) if !k.is_empty() => "\n(replace KEY with the API key you passed to this command)",
        _ => "",
    }
}

/// A copyable `grad` command that targets the same server as this one.
fn grad_command(global: &crate::cli::Global, args: &[&str]) -> String {
    let mut words = vec!["grad".to_string()];
    if let Some(profile) = &global.profile {
        words.extend(["--profile".into(), super::deploy::shell_quote(profile)]);
    }
    if let Some(url) = &global.base_url {
        words.extend(["--base-url".into(), super::deploy::shell_quote(url)]);
    }
    // Keep an explicit empty key (no auth). Never print a real key, and never
    // substitute an ambient one: the user fills in KEY themselves.
    match global.api_key.as_deref() {
        Some("") => words.extend(["--api-key".into(), "''".into()]),
        Some(_) => words.extend(["--api-key".into(), "KEY".into()]),
        None => {}
    }
    words.extend(args.iter().map(|a| super::deploy::shell_quote(a)));
    words.join(" ")
}

fn push_first_hint(
    global: &crate::cli::Global,
    file: &std::path::Path,
    name: Option<&str>,
    run_file: Option<&std::path::Path>,
) -> String {
    let name = name.unwrap_or("NAME");
    let next = match run_file {
        Some(rf) => format!("then set `dataset: \"{name}\"` in {}", rf.display()),
        None => format!("then pass --dataset {name}"),
    };
    format!(
        "--dataset takes a pushed dataset name, and {} is a file. Push it first:\n  {}\n{next}{}",
        file.display(),
        grad_command(global, &["datasets", "push", name, &file.to_string_lossy()]),
        key_note(global),
    )
}

fn print_plan(
    out: &Out,
    plain: bool,
    req: &PlanRunRequest,
    plan: &PlanRunResponse,
    from_flag: bool,
) {
    let paint = Paint::for_out(out, plain);
    let rc = &plan.resolved_config;
    out.line("");
    out.line(format!(
        "  {} {}",
        paint.bold(format!("Plan for {}", req.name)),
        paint.dim(format!(
            "({} on {}, dataset {} v{})",
            rc.recipe_kind, rc.model, req.dataset, plan.dataset_version
        ))
    ));
    out.line("");
    let mut rows = vec![
        (
            "records",
            format!(
                "{} usable {}",
                thousands(plan.usable_records),
                paint.dim(format!("of {}", thousands(plan.total_records)))
            ),
        ),
        (
            "split",
            format!(
                "{} train / {} eval {}",
                thousands(rc.split.train_records),
                thousands(rc.split.eval_records),
                paint.dim(format!(
                    "({}, {:.0}% held out)",
                    rc.split.strategy,
                    rc.split.eval_fraction * 100.0
                ))
            ),
        ),
        (
            "steps",
            format!(
                "{} {}",
                thousands(plan.estimated_steps),
                paint.dim(format!(
                    "(batch {}, {} epoch{})",
                    rc.batch_size,
                    rc.epochs,
                    if rc.epochs == 1 { "" } else { "s" }
                ))
            ),
        ),
        (
            "lr",
            format!(
                "{} {}",
                num(rc.lr),
                paint.dim(format!("({})", rc.lr_source))
            ),
        ),
        (
            "tokens",
            format!(
                "~{} {}",
                compact(plan.estimated_tokens),
                paint.dim(format!("({} trained)", pct(plan.trained_token_fraction)))
            ),
        ),
        (
            "est. cost",
            format!(
                "{} {}",
                paint.cyan_bold(usd(plan.estimated_cost_usd)),
                paint.dim(format!(
                    "at {}/1M tokens{}",
                    usd(plan.price_per_million_tokens),
                    req.max_cost_usd
                        .map(|c| format!(" (cap {})", usd(c)))
                        .unwrap_or_default()
                ))
            ),
        ),
        (
            "breakdown",
            paint.dim(format!(
                "train {} · teacher {} · evals {} (held-out evals during training aren't billed)",
                usd(plan.cost_breakdown.train_usd),
                usd(plan.cost_breakdown.teacher_usd),
                usd(plan.cost_breakdown.eval_usd)
            )),
        ),
    ];
    if plan.estimated_duration_s > 0 {
        rows.push((
            "duration",
            format!("~{}", fmt_duration(plan.estimated_duration_s)),
        ));
    }
    if let Ok(adapter) = serde_json::to_value(&rc.adapter) {
        rows.push(("adapter", compact_json(&adapter)));
    }
    if !rc.recipe_params.is_empty() {
        rows.push(("params", format_recipe_params(&rc.recipe_params)));
    }
    if let Some(t) = &plan.teacher {
        rows.push((
            "teacher",
            format!(
                "{}: ~{} tokens, {} at {}/1M (included above)",
                t.model,
                compact(t.estimated_tokens),
                usd(t.estimated_cost_usd),
                usd(t.price_per_million_tokens)
            ),
        ));
    }
    if let Some(l) = &plan.labeling {
        rows.push((
            "labeling",
            format!(
                "{} model + {} judge calls, {} (billed as an eval, included above)",
                thousands(l.estimated_model_calls),
                thousands(l.estimated_judge_calls),
                usd(l.estimated_cost_usd)
            ),
        ));
    }
    for line in kv_lines(&rows, paint) {
        out.line(line);
    }
    if !plan.warnings.is_empty() {
        out.line("");
        for w in &plan.warnings {
            out.line(format!("    {} {}", paint.yellow("!"), w));
        }
    }
    out.line("");
    if from_flag {
        out.line(format!(
            "  {}",
            paint.dim("Start it by re-running without --plan (add --wait to follow it).")
        ));
    } else {
        out.line(format!(
            "  {}",
            paint
                .dim("Start it with `grad runs create` or `grad train` (add --wait to follow it).")
        ));
    }
}

fn compact_json(v: &Value) -> String {
    match v {
        Value::Object(m) => m
            .iter()
            .map(|(k, v)| {
                format!(
                    "{}={}",
                    k,
                    match v {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    }
                )
            })
            .collect::<Vec<_>>()
            .join(", "),
        other => other.to_string(),
    }
}

fn format_recipe_param_value(v: &Value) -> String {
    match v {
        Value::String(s) => {
            let trimmed: String = s.chars().take(60).collect();
            if s.chars().count() > 60 {
                format!("{trimmed}…")
            } else {
                s.clone()
            }
        }
        Value::Object(m) if m.len() == 1 && m.contains_key("kind") => m
            .get("kind")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| compact_json(v)),
        Value::Object(_) => format!("{{{}}}", compact_json(v)),
        Value::Array(items) => format!(
            "[{}]",
            items
                .iter()
                .map(format_recipe_param_value)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => other.to_string(),
    }
}

fn format_recipe_params(params: &std::collections::BTreeMap<String, Value>) -> String {
    params
        .iter()
        .map(|(k, v)| format!("{k}={}", format_recipe_param_value(v)))
        .collect::<Vec<_>>()
        .join(", ")
}

// A file has no server snapshot yet. Even asking the server to resolve it
// by stem could estimate a different dataset with the same name.
fn plan_file(
    ctx: &Ctx,
    req: &PlanRunRequest,
    file: DatasetFile,
    worker: Option<&str>,
) -> CliResult {
    let size = file.path.metadata()?.len();
    let local = ctx.workspace && crate::local::selected(&ctx.global)?;
    let (compute, destination) = if local {
        ("local", "local workspace".to_owned())
    } else {
        let c = ctx.client_sync()?;
        let url = c.base_url().trim_end_matches('/');
        let compute = if super::cloud_endpoint(url) {
            "cloud"
        } else {
            "server"
        };
        (compute, url.to_owned())
    };
    if !local
        && req.recipe.kind == RecipeKind::Sft
        && !req.recipe.model.as_deref().is_some_and(|s| s.contains('@'))
    {
        let mut snapshot = input::Snapshot::prepare(req, &file.path)?;
        if worker.is_some() {
            snapshot.plan["estimated_cost_usd"] = json!(0.0);
        }
        return snapshot.preview(ctx, req, &destination, worker.unwrap_or(compute), size);
    }
    let count = super::data::rows(&file.path)?.try_fold(0_u64, |n, row| row.map(|_| n + 1))?;
    if count == 0 {
        return Err(CliError::usage("The file contains no records"));
    }
    ctx.out.line(format!(
        "{} records · {} · destination {}",
        count,
        bytes(size as i64),
        sanitize_inline_text(&destination)
    ));
    ctx.out.line(
        "File validated locally. Push the dataset first for a full estimate. Nothing uploaded.",
    );
    ctx.out.done(&json!({
        "compute": compute, "name":req.name, "records":count,
        "input":{"bytes":size, "destination":destination, "uploaded":false},
        "estimated_cost_usd":null, "max_cost_usd":req.max_cost_usd, "requires_snapshot":true
    }))
}

async fn plan(
    ctx: &Ctx,
    spec: RunSpecArgs,
    mut req: PlanRunRequest,
    from_flag: bool,
    worker: Option<&str>,
) -> CliResult {
    let run_file = spec.file.as_deref().filter(|_| spec.dataset.is_none());
    if let Some(file) = dataset_file(ctx, &req, run_file, true)? {
        return plan_file(ctx, &req, file, worker);
    }
    let c = ctx.client().await?;
    req.project = super::projects::submission(ctx, &c, spec.project, spec.file.as_deref()).await?;
    let out = &ctx.out;
    let spinner = Spinner::start(
        out,
        ctx.global.plain,
        format!("Planning {}", sanitize_inline_text(&req.name)),
    );
    let mut plan = c.runs().plan(&req).await?;
    if plan.estimated_duration_s > 0
        && plan.price_per_million_tokens == 0.0
        && crate::local::legacy_workspace(&c).await
    {
        plan.estimated_duration_s = 0;
    }
    if worker.is_some() {
        plan.estimated_cost_usd = 0.0;
        plan.price_per_million_tokens = 0.0;
        plan.cost_breakdown = Default::default();
    }
    spinner.finish();
    print_plan(out, ctx.global.plain, &req, &plan, from_flag);
    out.done(&plan)
}

pub async fn train(ctx: &Ctx, a: TrainArgs) -> CliResult {
    use crate::cli::TrainingCompute;
    if !a.count
        && a.compute() == Some(TrainingCompute::Cloud)
        && !super::cloud_endpoint(ctx.client_sync()?.base_url())
    {
        return Err(CliError::usage(
            "The selected endpoint is not Grad Cloud. Select a Cloud profile with --profile.",
        ));
    }
    let mut file = run_file(&a.spec)?;
    if let Some(grid) = file.sweep.take() {
        return sweep::run(ctx, &a, file, grid).await;
    }
    if a.count {
        return Err(CliError::usage(
            "--count requires a sweep in the run file or --seeds.",
        ));
    }
    if a.omit_project {
        return Err(CliError::usage(
            "--omit-project is only for retrying a sweep. Use a sweep in the run file or --seeds.",
        ));
    }
    let mut req = trainfile::build_request(file)?;
    let worker = match a.compute() {
        Some(TrainingCompute::Worker(name)) => Some(name.to_owned()),
        _ => None,
    };
    if let Some(name) = &worker {
        super::worker::validate_name(name)?;
        if req.recipe.kind != RecipeKind::Sft || req.max_cost_usd.is_some() {
            return Err(CliError::usage(
                "Private machines accept SFT without --max-cost-usd.",
            ));
        }
        ctx.out.note(format!(
            "Compute {name} · no managed training charge. Your provider may charge for hardware."
        ));
    }
    // A standalone file can run directly. Named datasets and pinned snapshots
    // stay on the queue, as do explicitly selected workspace profiles.
    let direct = match a.compute() {
        Some(TrainingCompute::Local) => true,
        Some(TrainingCompute::Cloud | TrainingCompute::Worker(_)) => false,
        None => {
            ctx.global.profile.is_none()
                && a.validate_mode(true).is_ok()
                && req.max_cost_usd.is_none()
                && req.dataset_snapshot.is_none()
                && (looks_like_file(&req.dataset) || req.dataset.starts_with("hf://"))
                && crate::local::selected(&ctx.global)?
        }
    };
    a.validate_mode(direct)?;
    if direct {
        if a.engine.is_some() && !matches!(a.device.as_deref(), None | Some("auto" | "mps")) {
            return Err(CliError::usage(
                "Use --device mps or auto for MLX training.",
            ));
        }
        let request = req;
        if request.dataset_snapshot.is_some() {
            return Err(CliError::usage("Use a workspace for the pinned dataset or override it with --dataset FILE for direct training."));
        }
        let d = &request.dataset;
        if !d.starts_with("hf://") && !std::path::Path::new(d).is_file() {
            return Err(CliError::usage(
                if d.contains(['/', '\\']) || has_json_suffix(d) {
                    format!("--local trains on a local file, and there is no file at {d}.")
                } else {
                    format!("--local trains on a JSONL file or hf:// dataset. To train on the pushed dataset '{d}', leave out --local.")
                },
            ));
        }
        if request.max_cost_usd.is_some() {
            return Err(CliError::usage("Direct runs cannot enforce a Cloud budget"));
        }
        let project = super::projects::selection(a.spec.project, a.spec.file.as_deref())?;
        return crate::direct::run(
            ctx,
            json!({"action":"train","project":project,"engine":a.engine,"mlx_bits":a.mlx_bits,"micro_batch_tokens":a.micro_batch_tokens,"device":a.device,"qlora":a.qlora,"resume":a.resume,"request":request,"plan":a.plan,"export":a.export}),
        ).await;
    }
    if a.plan {
        return plan(ctx, a.spec, req, true, worker.as_deref()).await;
    }
    let run_file = a.spec.file.as_deref().filter(|_| a.spec.dataset.is_none());
    let explicit_remote = worker.is_some() || a.compute() == Some(TrainingCompute::Cloud);
    let stage = req.recipe.kind == RecipeKind::Sft
        && (explicit_remote || !crate::local::selected(&ctx.global)?);
    let file = dataset_file(ctx, &req, run_file, stage && explicit_remote)?;
    if a.progress_jsonl && !stage {
        if let Some(input) = &file {
            return Err(CliError::usage(push_first_hint(
                &ctx.global,
                &input.path,
                Some(&input.name),
                run_file,
            )));
        }
    }
    let c = ctx.client().await?;
    let cloud = super::cloud_endpoint(c.base_url());
    if !cloud && a.compute() == Some(TrainingCompute::Cloud) {
        return Err(CliError::usage(
            "The selected endpoint changed. Retry with --profile.",
        ));
    }
    let worker = match worker {
        Some(name) => {
            let machine = super::worker::lookup(&c, &name).await?;
            if machine.last_seen_at.is_none() {
                ctx.out.warn(format!(
                    "{name} has not polled for work yet. The run will queue until the worker is ready. Check `grad worker list` for updates."
                ));
            }
            Some(machine)
        }
        None => None,
    };
    if cloud
        && worker.is_none()
        && !req
            .max_cost_usd
            .is_some_and(|cap| cap.is_finite() && cap > 0.0)
    {
        return Err(CliError::usage("Set --max-cost-usd to a positive spending limit before starting Cloud training. Use --plan to preview the run."));
    }
    req.project =
        super::projects::submission(ctx, &c, a.spec.project, a.spec.file.as_deref()).await?;
    let pushed = file.is_some();
    if let Some(file) = file {
        let (name, snapshot) = if stage {
            let estimate = input::estimate_request(&c, &req).await?;
            input::Snapshot::prepare(&estimate, &file.path)?
                .stage(ctx, &c, explicit_remote, req.max_cost_usd, worker.is_some())
                .await?
        } else {
            let d = push_dataset_file(ctx, &c, file, run_file).await?;
            (
                d.name,
                grad_sdk::DatasetSnapshot {
                    id: d.id,
                    version: d.version,
                },
            )
        };
        req.dataset = name;
        req.dataset_snapshot = Some(snapshot);
    }
    let out = &ctx.out;
    let will_use_tui =
        a.wait && !a.progress_jsonl && tui::enabled(out.json, ctx.global.is_non_interactive());
    if a.wait
        && !out.json
        && !a.progress_jsonl
        && !will_use_tui
        && !pushed
        && req.dataset_snapshot.is_none()
    {
        match c.datasets().get(&req.dataset).await {
            Ok(d) => out.line(format!(
                "✓ Dataset {}: {} records (version {})",
                d.name,
                thousands(d.record_count),
                d.version
            )),
            Err(SdkError::NotFound(_)) => {}
            Err(e) => return Err(e.into()),
        }
    }
    let spinner = if will_use_tui {
        Some(Spinner::start(
            out,
            ctx.global.plain,
            format!("Starting {}", sanitize_inline_text(&req.name)),
        ))
    } else {
        None
    };
    let opts = CreateOptions {
        idempotency_key: a.idempotency_key.clone(),
    };
    let run = match worker {
        Some(worker) => c.runs().create_on_worker(&worker.id, &req, &opts).await?,
        None => c.runs().create(&req, &opts).await?,
    };
    if let Some(s) = spinner {
        s.finish();
    }
    // The plan's warnings (e.g. "run X is already running"); --wait shows them as events.
    if !a.wait || out.json {
        for w in run.warnings.iter().flatten() {
            out.warn(w.clone());
        }
    }
    if !a.wait {
        out.line(format!(
            "✓ Started run {} ({} on {}, {} steps)",
            run.id, run.recipe_kind, run.resolved_config.model, run.total_steps
        ));
        out.line(format!("  Follow it: grad runs watch {}", run.id));
        return out.done(&run);
    }
    follow_and_report(
        ctx,
        &c,
        &run,
        Duration::from_secs(a.timeout.unwrap_or(86_400)),
        a.progress_jsonl,
    )
    .await
}

struct Live {
    tty: bool,
    json: bool,
    progress_jsonl: bool,
    last_print: Option<Instant>,
    total: i64,
    open_line: bool,
    /// While queued for compute: the phase event and when it began (epoch seconds).
    waiting: Option<(PhaseEvent, Option<i64>)>,
    /// The last phase line printed, so repeats stay quiet.
    last_phase: Option<(i64, RunPhase)>,
    /// Held-out eval losses observed on the active attempt (step, eval_loss), truncated on replay.
    eval_losses: Vec<(i64, f64)>,
}

/// Epoch seconds now (for "waiting since" readouts).
fn now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// "Queued", "Waiting for a worker (none online)" or, with scale-from-zero, "Starting a worker (autoscaling)".
pub(crate) fn waiting_line(p: &PhaseEvent, waited: Option<i64>) -> String {
    // The server's reason (queue position, a workspace cap, a GPU nobody has) first.
    let what = if let Some(message) = &p.message {
        message.clone()
    } else if p.autoscaling == Some(true) && p.workers_online.unwrap_or(0) == 0 {
        "Starting a worker (autoscaling)…".to_string()
    } else if matches!(p.phase, RunPhase::Queued) {
        // An idle worker claims within a poll; the server says waiting_for_compute after ~30 s.
        "Queued".to_string()
    } else {
        match p.workers_online.unwrap_or(0) {
            0 => "Waiting for a worker (none online)".to_string(),
            n => format!("Waiting for a worker ({} online, all busy)", n),
        }
    };
    match waited {
        Some(s) => format!("  {} — {}", what, fmt_wait(s)),
        None => format!("  {}", what),
    }
}

fn fmt_wait(s: i64) -> String {
    if s < 60 {
        format!("{}s", s)
    } else if s < 3600 {
        format!("{}m {:02}s", s / 60, s % 60)
    } else {
        format!("{}h {:02}m", s / 3600, (s % 3600) / 60)
    }
}

/// The plain-text line for a lifecycle event, if it gets one.
pub(crate) fn event_line(ev: &RunEvent) -> Option<String> {
    match ev {
        RunEvent::Phase(p) => match p.phase {
            RunPhase::Starting => Some(match &p.gpu {
                Some(g) => format!("  ▸ {}", tui::gpu_starting_label(&g.name, g.memory_gb)),
                None => "  ▸ Starting".to_string(),
            }),
            RunPhase::LoadingModel => Some("  ▸ Loading the model".into()),
            RunPhase::Training => Some("  ▸ Training".into()),
            RunPhase::Uploading => Some("  ▸ Uploading the artifact".into()),
            RunPhase::Completing => Some("  ▸ Completing".into()),
            RunPhase::Stopping => Some("  ▸ Cancelled: waiting for the worker to stop".into()),
            _ => None,
        },
        RunEvent::Attempt(a) => match a.event {
            AttemptKind::Started if a.meta.attempt > 1 => Some(format!("  ▸ {}", a.message)),
            AttemptKind::Interrupted | AttemptKind::GaveUp => Some(format!("⚠ {}", a.message)),
            _ => None,
        },
        RunEvent::Warning(w) => Some(format!("⚠ {}", w.message)),
        RunEvent::Log(l) => Some(format!("  · {}", l.message)),
        _ => None,
    }
}

impl Live {
    fn clear(&mut self) {
        if self.open_line {
            output::stdout(format_args!("\r\x1b[2K"));
            self.open_line = false;
        }
    }

    fn print(&mut self, line: &str) {
        self.clear();
        output::stdout(format_args!("{}\n", line));
    }

    /// Redraw the in-place waiting line (TTY only).
    fn tick(&mut self) {
        if self.json || !self.tty {
            return;
        }
        if let Some((p, since)) = &self.waiting {
            let line = waiting_line(p, since.map(|s| (now_secs() - s).max(0)));
            output::stdout(format_args!("\r\x1b[2K{}", line));
            self.open_line = true;
        }
    }

    fn event(&mut self, ev: &RunEvent) {
        if self.progress_jsonl {
            output::jsonl(ev);
            return;
        }
        if self.json {
            return;
        }
        if let RunEvent::Metric(m) = ev {
            self.metric(&m.metric);
            return;
        }
        if let RunEvent::Phase(p) = ev {
            if matches!(p.phase, RunPhase::Queued | RunPhase::WaitingForCompute) {
                let since = parse_ts(&p.meta.timestamp);
                let changed = self.waiting.as_ref().is_none_or(|(w, _)| {
                    w.phase != p.phase
                        || w.workers_online != p.workers_online
                        || w.autoscaling != p.autoscaling
                        || w.message != p.message
                });
                self.waiting = Some((p.clone(), since));
                if self.tty {
                    self.tick();
                } else if changed {
                    let line = waiting_line(p, since.map(|s| (now_secs() - s).max(0)));
                    output::stdout(format_args!("{}\n", line));
                }
                return;
            }
            if self.waiting.take().is_some() {
                self.clear();
            }
            // Training resumes after every eval and checkpoint: say it once per attempt.
            let key = (p.meta.attempt, p.phase.clone());
            if p.phase == RunPhase::Training && self.last_phase.as_ref() == Some(&key) {
                return;
            }
            if let Some(line) = event_line(ev) {
                self.last_phase = Some(key);
                self.print(&line);
            }
            return;
        }
        if let Some(line) = event_line(ev) {
            self.print(&line);
        }
    }

    fn record_eval_loss(&mut self, m: &MetricPoint) {
        // Mirror `tui::Model::push_metric`: a worker restart from an earlier checkpoint
        // replays steps >= m.step, so discard overlapping samples from the old attempt.
        self.eval_losses.retain(|&(s, _)| s < m.step);
        let eval_loss = m
            .eval_loss
            .or_else(|| {
                m.eval_metrics
                    .as_ref()
                    .and_then(|e| e.get("eval_loss").copied().flatten())
            })
            .filter(|v| v.is_finite() && *v > 0.0);
        if let Some(v) = eval_loss {
            self.eval_losses.push((m.step, v));
        }
    }

    fn initial_eval_loss(&self) -> Option<(i64, f64)> {
        self.eval_losses.first().copied()
    }

    fn metric(&mut self, m: &MetricPoint) {
        self.record_eval_loss(m);
        if self.json {
            return;
        }
        let line = format!(
            "  step {:>5}/{:<5} loss {:<8} {}{}tokens {:<7} {}",
            m.step,
            self.total,
            num(m.loss),
            m.eval_loss
                .map(|x| format!("eval {:<8} ", num(x)))
                .unwrap_or_default(),
            m.lr.map(|x| format!("lr {:<7} ", num(x)))
                .unwrap_or_default(),
            compact(m.tokens),
            usd(m.cost_usd)
        );
        if self.tty {
            output::stdout(format_args!("\r\x1b[2K{}", line));
            self.open_line = true;
        } else {
            let every = (self.total / 10).max(1);
            let due = self
                .last_print
                .is_none_or(|t| t.elapsed() >= Duration::from_secs(5));
            if due || m.step % every == 0 || m.step == self.total || m.eval_loss.is_some() {
                output::stdout(format_args!("{}\n", line));
                self.last_print = Some(Instant::now());
            }
        }
    }

    fn end(&mut self) {
        self.waiting = None;
        if self.open_line {
            output::stdout(format_args!("\n"));
            self.open_line = false;
        }
    }
}

// Only workspace queue runs support the resume endpoint.
fn resume_guidance(run: &Run) -> Option<String> {
    match run.compute.as_deref()? {
        "cloud" => None,
        "local" => Some("On the training machine, repeat the original command and add --resume RUN_DIR. Keep --compute local or --local if already present, otherwise add --local.".into()),
        name => Some(format!(
            "Private runs cannot be resumed manually. Check `grad worker list` and start a new run with `grad train --compute {name}` and the original training options."
        )),
    }
}

fn failure_hint(run: &Run) -> String {
    let id = &run.id;
    let (detail, action) = match run.status {
        RunStatus::StoppedBudget => (
            format!("The run hit its cost cap ({} spent).", usd(run.cost_usd)),
            format!("Raise it and continue: grad runs resume {id} --max-cost-usd <USD>"),
        ),
        RunStatus::StoppedBalance => (
            format!(
                "The workspace ran out of balance ({} spent).",
                usd(run.cost_usd)
            ),
            format!("Top up, then continue: grad runs resume {id}"),
        ),
        RunStatus::Cancelled => {
            return resume_guidance(run)
                .unwrap_or_else(|| format!("Resume it with: grad runs resume {id}"))
        }
        _ => (
            format!("Inspect it with `grad runs get {id}`."),
            format!("Resume from the last checkpoint with `grad runs resume {id}`."),
        ),
    };
    format!("{detail} {}", resume_guidance(run).unwrap_or(action))
}

/// Follow a run until it finishes: the full-screen view on a terminal, metric
/// lines otherwise. Returns the terminal run and earliest observed held-out eval loss.
async fn follow_run(
    ctx: &Ctx,
    c: &Client,
    run: &Run,
    timeout: Duration,
    progress_jsonl: bool,
) -> CliResult<(Run, Option<(i64, f64)>)> {
    let res = if run.status.is_terminal() {
        if run.status == RunStatus::Completed {
            Ok((run.clone(), None))
        } else {
            Err(SdkError::RunFailed(Box::new(run.clone())))
        }
    } else if !progress_jsonl && tui::enabled(ctx.out.json, ctx.global.is_non_interactive()) {
        match tui::follow(c, run, timeout).await? {
            tui::Outcome::Finished(r, initial_eval_loss) if r.status == RunStatus::Completed => {
                Ok((r, initial_eval_loss))
            }
            tui::Outcome::Finished(r, _) => Err(SdkError::RunFailed(Box::new(r))),
            tui::Outcome::Detached(r) => {
                return Err(CliError::interrupted(format!(
                    "detached; run {} keeps going on the server",
                    r.id
                ))
                .hint(format!(
                    "Reattach with `grad runs watch {}`; stop it with `grad runs cancel {}`",
                    r.id, r.id
                )))
            }
            tui::Outcome::TimedOut(r) => Err(SdkError::WaitTimeout {
                what: "run".into(),
                id: r.id.clone(),
                status: r.status.to_string(),
                after: timeout,
            }),
        }
    } else {
        follow_lines(ctx, c, run, timeout, progress_jsonl).await
    };
    match res {
        Ok(r) => Ok(r),
        Err(SdkError::RunFailed(r)) => {
            let mut err = CliError::from(SdkError::RunFailed(r.clone()));
            err.hint = Some(failure_hint(&r));
            Err(err)
        }
        Err(e) => Err(e.into()),
    }
}

/// The headless readout, or the plain readout (rewritten in place on a TTY).
async fn follow_lines(
    ctx: &Ctx,
    c: &Client,
    run: &Run,
    timeout: Duration,
    progress_jsonl: bool,
) -> Result<(Run, Option<(i64, f64)>), SdkError> {
    let out = &ctx.out;
    on_interrupt(format!(
        "stopped following; run {} keeps going on the server (`grad runs watch {}` to follow it, `grad runs cancel {}` to stop)",
        run.id, run.id, run.id
    ));
    if !progress_jsonl {
        let split = &run.resolved_config.split;
        if split.train_records + split.eval_records > 0 {
            out.line(format!(
                "✓ Split: {} train / {} eval ({})",
                thousands(split.train_records),
                thousands(split.eval_records),
                split.strategy.as_str().replace('_', " ")
            ));
        }
        out.line(format!(
            "  Run {}: {} on {}, {} steps",
            run.id, run.recipe_kind, run.resolved_config.model, run.total_steps
        ));
    }
    let mut live = Live {
        tty: out.tty && !ctx.global.plain,
        json: out.json || progress_jsonl,
        progress_jsonl,
        last_print: None,
        total: run.total_steps,
        open_line: false,
        waiting: None,
        last_phase: None,
        eval_losses: Vec::new(),
    };
    let res = follow_events(c, &run.id, timeout, &mut live).await;
    live.end();
    res.map(|finished| (finished, live.initial_eval_loss()))
}

/// Follow the run's event stream into `live` until `completed` (ticking the
/// waiting line once a second on a TTY); the terminal run, or a typed error.
async fn follow_events(
    c: &Client,
    id: &str,
    timeout: Duration,
    live: &mut Live,
) -> Result<Run, SdkError> {
    let started = Instant::now();
    let mut stream = c.runs().events(id, true);
    let mut ticker = tokio::time::interval(Duration::from_secs(1));
    let deadline = tokio::time::sleep(timeout);
    tokio::pin!(deadline);
    loop {
        // One read stays in flight across ticks, so the ticker never cancels it.
        let next = stream.next();
        tokio::pin!(next);
        let ev = loop {
            tokio::select! {
                ev = &mut next => break ev,
                _ = ticker.tick() => live.tick(),
                _ = &mut deadline => {
                    let status = c.runs().get(id).await.map(|r| r.status.as_str().to_string());
                    return Err(SdkError::WaitTimeout {
                        what: "run".into(),
                        id: id.into(),
                        status: status.unwrap_or_else(|_| "unknown".into()),
                        after: started.elapsed(),
                    });
                }
            }
        };
        match ev {
            Some(Ok(ev)) => {
                live.event(&ev);
                if let RunEvent::Completed(done) = ev {
                    return if done.run.status == RunStatus::Completed {
                        Ok(done.run)
                    } else {
                        Err(SdkError::RunFailed(Box::new(done.run)))
                    };
                }
            }
            Some(Err(e)) => return Err(e),
            // The stream ends only after `completed` or an error; re-read to be sure.
            None => {
                let run = c.runs().get(id).await?;
                return match run.status {
                    RunStatus::Completed => Ok(run),
                    _ => Err(SdkError::RunFailed(Box::new(run))),
                };
            }
        }
    }
}

async fn follow_and_report(
    ctx: &Ctx,
    c: &Client,
    run: &Run,
    timeout: Duration,
    progress_jsonl: bool,
) -> CliResult {
    if progress_jsonl {
        output::jsonl(&json!({"type": "snapshot", "run_id": run.id, "run": run}));
    }
    let (finished, initial_eval_loss) = match follow_run(ctx, c, run, timeout, progress_jsonl).await
    {
        Ok(res) => res,
        Err(err) => {
            if progress_jsonl {
                output::jsonl(&json!({
                    "type": "error", "run_id": run.id, "error": err.envelope()["error"]
                }));
            }
            return Err(err);
        }
    };
    let mut finished = finished;
    if finished
        .compute
        .as_deref()
        .is_some_and(|v| !matches!(v, "local" | "cloud"))
        && finished.artifact_id.is_none()
    {
        // Private adapters are validated by a trusted import worker after training.
        ctx.out
            .note("Training complete · waiting for workspace model validation");
        let synced = tokio::time::timeout(Duration::from_secs(30), async {
            loop {
                let fresh = c.runs().get(&finished.id).await.ok()?;
                if fresh.artifact_id.is_some() {
                    return Some(fresh);
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        })
        .await;
        if let Ok(Some(run)) = synced {
            finished = run;
        } else {
            ctx.out.warn(format!(
                "Model not yet available. Check grad runs get {} and grad artifacts list-imports.",
                finished.id
            ));
        }
    }
    let artifact = match &finished.artifact_id {
        Some(id) => c.artifacts().get(id).await.ok(),
        None => None,
    };
    if progress_jsonl {
        output::jsonl(&json!({
            "type": "result", "run_id": finished.id, "run": finished, "artifact": artifact
        }));
        return Ok(());
    }
    print_finished(ctx, &finished, artifact.as_ref(), initial_eval_loss);
    ctx.out
        .done(&json!({ "run": finished, "artifact": artifact }))
}

fn format_initial_loss(v: f64) -> String {
    if v >= 1.0 {
        format!("{:.2}", v)
    } else {
        num(v)
    }
}

/// Keys already rendered in the primary summary lines or purely bookkeeping.
const SUMMARY_HANDLED_KEYS: &[&str] = &[
    "metric_name",
    "metric_mode",
    "selected_step",
    "best_step",
    "final_step",
    "warnings",
    "train_records",
    "eval_records",
    "train_examples",
    "eval_examples",
    "train_pairs",
    "eval_pairs",
    "trained_token_fraction",
    "eval_loss",
    "eval_token_accuracy",
    "preference_accuracy",
    "reward_margin",
    "eval_kl",
    "mrr",
    "eval_reward",
];

/// Align the optional parenthetical notes of metric rows vertically (matching demo.gif).
fn build_metric_rows(
    entries: Vec<(String, String, usize, Option<String>)>,
    paint: Paint,
) -> Vec<(String, String)> {
    let align_width = entries
        .iter()
        .filter(|(_, _, _, note)| note.is_some())
        .map(|(_, _, plain_len, _)| *plain_len)
        .max()
        .unwrap_or(0);
    entries
        .into_iter()
        .map(|(label, styled_val, plain_len, note)| match note {
            Some(detail) => {
                let pad = " ".repeat(align_width.saturating_sub(plain_len) + 1);
                (label, format!("{styled_val}{pad}{}", paint.dim(detail)))
            }
            None => (label, styled_val),
        })
        .collect()
}

struct ExtraReportDetails {
    scalars: Vec<(String, String)>,
    groups: Vec<(String, Vec<(String, String)>)>,
}

fn extra_eval_report_details(report: &EvalReport) -> ExtraReportDetails {
    let Ok(Value::Object(map)) = serde_json::to_value(report) else {
        return ExtraReportDetails {
            scalars: Vec::new(),
            groups: Vec::new(),
        };
    };
    let label = |k: &str| k.replace('_', " ");
    let mut scalars = Vec::new();
    let mut groups = Vec::new();
    for (k, v) in &map {
        if SUMMARY_HANDLED_KEYS.contains(&k.as_str()) {
            continue;
        }
        match v {
            Value::Null => {}
            Value::Number(n)
                if (matches!(k.as_str(), "truncated" | "dropped_records")
                    || k.starts_with("skipped_"))
                    && n.as_i64() == Some(0) => {}
            Value::Object(inner) => {
                let rows: Vec<_> = inner
                    .iter()
                    .filter_map(|(ik, iv)| Some((label(ik), report_value(iv)?)))
                    .collect();
                if !rows.is_empty() {
                    groups.push((label(k), rows));
                }
            }
            _ => {
                if let Some(shown) = report_value(v) {
                    scalars.push((label(k), shown));
                }
            }
        }
    }
    ExtraReportDetails { scalars, groups }
}

fn format_finished_summary(
    run: &Run,
    artifact: Option<&Artifact>,
    initial_eval_loss: Option<(i64, f64)>,
    paint: Paint,
) -> (Vec<String>, bool) {
    let mut lines = Vec::new();
    let steps = if run.current_step > 0 {
        run.current_step
    } else {
        run.total_steps
    };
    let header_meta = format!(
        "({} · {} · {} steps · {})",
        run.resolved_config.model,
        run.recipe_kind,
        thousands(steps),
        usd(run.cost_usd)
    );
    lines.push(String::new());
    lines.push(format!(
        "  {} {} {}",
        paint.green("✓"),
        paint.bold(format!("Trained {}", run.name)),
        paint.dim(header_meta)
    ));
    lines.push(String::new());

    let structured_recipe = matches!(run.recipe_kind, RecipeKind::Router | RecipeKind::Decision)
        && run.eval_report.is_some();

    let mut entries: Vec<(String, String, usize, Option<String>)> = Vec::new();
    let mut extra_scalars: Vec<(String, String)> = Vec::new();
    let mut extra_groups: Vec<(String, Vec<(String, String)>)> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    if !structured_recipe {
        if let Some(report) = &run.eval_report {
            let held_out = if report.eval_records > 0 {
                Some(report.eval_records)
            } else {
                report.eval_examples.filter(|&n| n > 0)
            };
            if report.selected_step != report.final_step && !report.metric_name.is_empty() {
                let step_text = format!("step {}", thousands(report.selected_step));
                let len = step_text.chars().count();
                entries.push((
                    "selected".into(),
                    step_text,
                    len,
                    Some(format!(
                        "(best {}; final step {})",
                        report.metric_name,
                        thousands(report.final_step)
                    )),
                ));
            }
            if let Some(loss) = report.eval_loss {
                let text = num(loss);
                let note = initial_eval_loss
                    .filter(|&(init_step, init_loss)| {
                        init_step < report.selected_step
                            && init_loss.is_finite()
                            && init_loss > loss + 1e-6
                    })
                    .map(|(_, i)| format!("(down from {})", format_initial_loss(i)));
                let len = text.chars().count();
                entries.push(("eval loss".into(), paint.green_bold(text), len, note));
            }
            if let Some(acc) = report.eval_token_accuracy {
                let text = pct(acc);
                let note = held_out.map(|n| format!("({} held-out eval records)", thousands(n)));
                let len = text.chars().count();
                entries.push(("token accuracy".into(), paint.cyan_bold(text), len, note));
            }
            if let Some(pref) = report.preference_accuracy {
                let text = pct(pref);
                let note = report
                    .eval_pairs
                    .filter(|&n| n > 0)
                    .map(|n| format!("({} held-out eval pairs)", thousands(n)));
                let len = text.chars().count();
                entries.push((
                    "preference accuracy".into(),
                    paint.cyan_bold(text),
                    len,
                    note,
                ));
            }
            if let Some(margin) = report.reward_margin {
                let text = num(margin);
                let len = text.chars().count();
                entries.push(("reward margin".into(), text, len, None));
            }
            if let Some(kl) = report.eval_kl {
                let text = num(kl);
                let len = text.chars().count();
                entries.push(("eval kl".into(), paint.green_bold(text), len, None));
            }
            if let Some(mrr) = report.mrr {
                let text = num(mrr);
                let len = text.chars().count();
                entries.push(("mrr".into(), paint.cyan_bold(text), len, None));
            }
            if let Some(rew) = report.eval_reward {
                let text = num(rew);
                let len = text.chars().count();
                entries.push(("eval reward".into(), paint.cyan_bold(text), len, None));
            }
            let details = extra_eval_report_details(report);
            extra_scalars = details.scalars;
            extra_groups = details.groups;
            warnings.extend(report.warnings.iter().cloned());
        } else if let Some(metric) = &run.latest_metric {
            let text = num(metric.loss);
            let len = text.chars().count();
            entries.push((
                "loss".into(),
                text,
                len,
                Some(format!("(step {})", thousands(metric.step))),
            ));
        }
    }

    let mut rows = build_metric_rows(entries, paint);
    rows.extend(extra_scalars);
    if let Some(a) = artifact {
        let value = if a.format == ArtifactFormat::Reference {
            format!(
                "{} {}",
                a.reference(),
                paint.dim("(reference test artifact; cannot be deployed)")
            )
        } else {
            a.reference()
        };
        rows.push(("artifact".into(), value));
    } else if let Some(id) = &run.artifact_id {
        rows.push(("artifact".into(), id.clone()));
    }

    let borrowed: Vec<(&str, String)> = rows.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    lines.extend(kv_lines(&borrowed, paint));

    for (name, group_rows) in &extra_groups {
        lines.push(format!("    {}:", paint.dim(name)));
        let w = group_rows
            .iter()
            .map(|(k, _)| k.chars().count())
            .max()
            .unwrap_or(0);
        for (k, v) in group_rows {
            let pad = " ".repeat(w.saturating_sub(k.chars().count()));
            lines.push(format!("      {}{}  {}", paint.dim(k), pad, v));
        }
    }

    if run
        .eval_report
        .as_ref()
        .is_some_and(|report| report.routes_any_traffic == Some(false))
    {
        lines.push(String::new());
        lines.push(format!(
            "  {} {}",
            paint.yellow("!"),
            "The router sends every request to the fallback model. Add records, or raise --max-quality-drop."
        ));
    }
    for w in &warnings {
        lines.push(format!("    {} {}", paint.yellow("!"), w));
    }

    (lines, structured_recipe)
}

fn format_finished_next(run: &Run, artifact: Option<&Artifact>, paint: Paint) -> Vec<String> {
    let deployable =
        run.artifact_id.is_some() && artifact.is_none_or(|a| a.format != ArtifactFormat::Reference);
    let art_ref = artifact
        .map(Artifact::reference)
        .or_else(|| run.artifact_id.clone());
    let output_dir = artifact
        .map(|a| a.name.as_str())
        .unwrap_or(run.name.as_str());
    let mut lines = vec![String::new()];
    if deployable {
        if let Some(art_ref) = art_ref {
            lines.push(format!(
                "  {}  grad deploy {} {}  {}  {}",
                paint.dim("Next"),
                paint.cyan(&art_ref),
                paint.dim("(Cloud)"),
                paint.dim("·"),
                paint.dim(format!("grad runs view {}", run.id))
            ));
            lines.push(format!(
                "        {}",
                paint.dim(format!(
                    "grad artifacts download {art_ref} --output ./{output_dir}"
                ))
            ));
        }
    } else {
        lines.push(format!(
            "  {}  {}  {}  {}",
            paint.dim("Next"),
            paint.dim(format!("grad runs view {}", run.id)),
            paint.dim("·"),
            paint.dim(format!("grad runs get {}", run.id))
        ));
    }
    lines
}

fn print_finished(
    ctx: &Ctx,
    run: &Run,
    artifact: Option<&Artifact>,
    initial_eval_loss: Option<(i64, f64)>,
) {
    let out = &ctx.out;
    let plain = ctx.global.plain;
    if out.json {
        return;
    }
    let paint = Paint::for_out(out, plain);
    let (lines, structured_recipe) =
        format_finished_summary(run, artifact, initial_eval_loss, paint);
    for line in lines {
        out.line(line);
    }
    if structured_recipe {
        inspection::write_results(out, run);
    }
    if ctx.workspace && crate::local::selected(&ctx.global).unwrap_or(false) {
        let next = artifact.and_then(|a| super::local_model::for_version(&a.reference()));
        out.line("");
        if let Some(lines) = next {
            for line in lines {
                out.line(line);
            }
        } else if let Some(a) = artifact.filter(|a| a.format != ArtifactFormat::Reference) {
            out.line(format!(
                "  Download grad --profile local artifacts download {} --output {}",
                super::deploy::shell_quote(&a.reference()),
                super::deploy::shell_quote(&format!("./{}", a.name))
            ));
        }
        out.line(format!(
            "  Inspect  grad --profile local runs get {}",
            run.id
        ));
        return;
    }
    for line in format_finished_next(run, artifact, paint) {
        out.line(line);
    }
}

/// Bookkeeping keys the report's "selected" line sums up.
const SELECTION_KEYS: [&str; 5] = [
    "metric_name",
    "metric_mode",
    "selected_step",
    "best_step",
    "final_step",
];

fn report_value(v: &Value) -> Option<String> {
    match v {
        Value::Number(n) if n.is_i64() || n.is_u64() => {
            Some(thousands(n.as_f64().unwrap_or(0.0) as i64))
        }
        Value::Number(n) => Some(num(n.as_f64().unwrap_or(0.0))),
        Value::String(s) => Some(s.clone()),
        Value::Bool(b) => Some(if *b { "yes" } else { "no" }.to_string()),
        _ => None,
    }
}

fn print_report(out: &Out, report: &EvalReport) {
    let Ok(Value::Object(m)) = serde_json::to_value(report) else {
        return;
    };
    let label = |k: &str| k.replace('_', " ");
    let mut scalars: Vec<(String, String)> = Vec::new();
    let mut groups: Vec<(String, Vec<(String, String)>)> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    for (k, v) in &m {
        match v {
            Value::Array(a) if k == "warnings" => warnings.extend(a.iter().map(|w| {
                w.as_str()
                    .map(str::to_string)
                    .unwrap_or_else(|| w.to_string())
            })),
            Value::Object(inner) => {
                let rows: Vec<_> = inner
                    .iter()
                    .filter_map(|(ik, iv)| Some((label(ik), report_value(iv)?)))
                    .collect();
                if !rows.is_empty() {
                    groups.push((label(k), rows));
                }
            }
            _ if SELECTION_KEYS.contains(&k.as_str()) => {}
            _ => {
                if let Some(shown) = report_value(v) {
                    scalars.push((label(k), shown));
                }
            }
        }
    }
    // "step 4 (best eval_loss, lower is better; final step 4)"
    let metric = m
        .get("metric_name")
        .and_then(Value::as_str)
        .filter(|n| !n.is_empty());
    let selected = metric
        .and(m.get("selected_step"))
        .and_then(report_value)
        .map(|step| {
            let better = match m.get("metric_mode").and_then(Value::as_str) {
                Some("min") => ", lower is better",
                Some("max") => ", higher is better",
                _ => "",
            };
            let fin = m.get("final_step").and_then(report_value);
            let mut why = metric
                .map(|n| format!("best {}{}", n, better))
                .unwrap_or_default();
            if let Some(f) = fin.filter(|f| *f != step) {
                why = if why.is_empty() {
                    format!("final step {}", f)
                } else {
                    format!("{}; final step {}", why, f)
                };
            }
            if why.is_empty() {
                format!("step {}", step)
            } else {
                format!("step {} ({})", step, why)
            }
        });
    if selected.is_some() {
        scalars.insert(0, ("selected".to_string(), selected.unwrap_or_default()));
    }
    if scalars.is_empty() && groups.is_empty() && warnings.is_empty() {
        return;
    }
    // Values line up: group rows are indented two more than the top-level ones.
    let w = scalars
        .iter()
        .map(|(k, _)| k.chars().count())
        .chain(
            groups
                .iter()
                .flat_map(|(_, rows)| rows.iter().map(|(k, _)| k.chars().count() + 2)),
        )
        .max()
        .unwrap_or(0);
    let gw = w.saturating_sub(2);
    out.line("");
    out.line("  Eval report:");
    for (k, v) in &scalars {
        out.line(format!("    {:<w$}  {}", k, v, w = w));
    }
    for (name, rows) in &groups {
        out.line(format!("    {}:", name));
        for (k, v) in rows {
            out.line(format!("      {:<w$}  {}", k, v, w = gw));
        }
    }
    for warning in &warnings {
        out.line(format!("    ! {}", warning));
    }
    out.line("");
}

pub(crate) fn parse_ts(ts: &str) -> Option<i64> {
    // RFC 3339 "YYYY-MM-DDTHH:MM:SS(.sss)Z" -> seconds since epoch (UTC only).
    let b = ts.as_bytes();
    if b.len() < 19 {
        return None;
    }
    let n = |r: std::ops::Range<usize>| ts.get(r)?.parse::<i64>().ok();
    let (y, mo, d, h, mi, s) = (
        n(0..4)?,
        n(5..7)?,
        n(8..10)?,
        n(11..13)?,
        n(14..16)?,
        n(17..19)?,
    );
    let y2 = if mo <= 2 { y - 1 } else { y };
    let era = y2.div_euclid(400);
    let yoe = y2 - era * 400;
    let mp = (mo + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(days * 86_400 + h * 3600 + mi * 60 + s)
}

#[cfg(test)]
fn elapsed_secs(start: &str, end: Option<&str>) -> Option<i64> {
    let s = parse_ts(start)?;
    let e = parse_ts(end?)?;
    Some((e - s).max(0))
}

pub(crate) fn fmt_duration(s: i64) -> String {
    if s < 60 {
        format!("{}s", s)
    } else if s < 3600 {
        format!("{}m{:02}s", s / 60, s % 60)
    } else {
        format!("{}h{:02}m", s / 3600, (s % 3600) / 60)
    }
}

const EVENT_HEADERS: [&str; 4] = ["seq", "attempt", "type", "detail"];

/// A `grad runs events` line. Rows stream (with `--follow`), so the columns have fixed widths:
/// a seq up to five digits, the ATTEMPT header, and the longest type (`checkpoint`).
fn event_columns(cells: &[String]) -> String {
    const WIDTHS: [usize; 3] = [5, 7, 10];
    let mut line = String::new();
    for (i, cell) in cells.iter().enumerate() {
        match WIDTHS.get(i) {
            Some(w) => line.push_str(&format!("{:<w$}  ", cell, w = *w)),
            None => line.push_str(cell),
        }
    }
    line.trim_end().to_string()
}

/// One `grad runs events` row: seq, attempt, type and a one-line summary.
fn event_row(ev: &RunEvent) -> Vec<String> {
    let detail = match ev {
        RunEvent::Phase(p) => match p.phase {
            RunPhase::Queued if p.message.is_none() => "queued".to_string(),
            RunPhase::Queued | RunPhase::WaitingForCompute => {
                format!(
                    "{}: {}",
                    p.phase.as_str(),
                    waiting_line(p, None).trim_start()
                )
            }
            _ => match &p.gpu {
                Some(g) => format!("{} on {} ({:.0} GB)", p.phase.as_str(), g.name, g.memory_gb),
                None => format!("{} at step {}", p.phase.as_str(), p.step),
            },
        },
        RunEvent::Metric(m) => format!(
            "step {} loss {}{}",
            m.step,
            num(m.metric.loss),
            m.metric
                .eval_loss
                .map(|x| format!(" eval {}", num(x)))
                .unwrap_or_default()
        ),
        RunEvent::Checkpoint(k) => format!(
            "step {} {}{}",
            k.step,
            k.checkpoint_id,
            k.eval_score
                .map(|x| format!(" score {}", num(x)))
                .unwrap_or_default()
        ),
        RunEvent::Attempt(a) => a.message.clone(),
        RunEvent::Warning(w) => w.message.clone(),
        RunEvent::Log(l) => l.message.clone(),
        RunEvent::Completed(d) => d.status.as_str().to_string(),
        RunEvent::Unknown => String::new(),
    };
    let meta = ev.meta().cloned().unwrap_or_default();
    vec![
        meta.seq.to_string(),
        meta.attempt.to_string(),
        ev.type_name().to_string(),
        detail,
    ]
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum UnifiedListItem {
    Managed(Box<Run>),
    Interactive(Box<Trainer>),
}

impl UnifiedListItem {
    fn created_at(&self) -> &str {
        match self {
            UnifiedListItem::Managed(r) => &r.created_at,
            UnifiedListItem::Interactive(t) => &t.created_at,
        }
    }
}

#[derive(Debug, Serialize)]
struct UnifiedListResponse {
    data: Vec<UnifiedListItem>,
    next_cursor: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    trainers_next_cursor: Option<String>,
}

fn is_trainer_only_status(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "loading" | "ready" | "parked" | "paused" | "closed"
    )
}

fn is_managed_only_status(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "cancelled" | "stopped_budget" | "stopped_balance"
    )
}

/// Returns `Some(vec![])` when unfiltered, `Some(statuses)` for managed runs to query,
/// or `None` when every requested `--status` is trainer-only (so `/v1/runs` can be skipped).
fn managed_status_filters(status: &[String]) -> Option<Vec<RunStatus>> {
    if status.is_empty() {
        return Some(Vec::new());
    }
    let mapped: Vec<RunStatus> = status
        .iter()
        .filter(|s| !is_trainer_only_status(s))
        .map(|s| s.as_str().into())
        .collect();
    if mapped.is_empty() {
        None
    } else {
        Some(mapped)
    }
}

fn statuses_could_match_trainer(status: &[String]) -> bool {
    status.is_empty() || status.iter().any(|s| !is_managed_only_status(s))
}

fn trainer_matches_statuses(t: &Trainer, status: &[String]) -> bool {
    if status.is_empty() {
        return true;
    }
    status
        .iter()
        .any(|raw| match raw.trim().to_ascii_lowercase().as_str() {
            "queued" => t.status == TrainerStatus::Queued,
            "running" => matches!(t.status, TrainerStatus::Loading | TrainerStatus::Ready),
            "loading" => t.status == TrainerStatus::Loading,
            "ready" => t.status == TrainerStatus::Ready,
            "paused" | "parked" => t.status == TrainerStatus::Parked,
            "completed" | "closed" => t.status == TrainerStatus::Closed,
            "failed" => t.status == TrainerStatus::Failed,
            other => matches!(&t.status, TrainerStatus::Other(x) if x.eq_ignore_ascii_case(other)),
        })
}

fn trainer_matches_search(t: &Trainer, search: Option<&str>) -> bool {
    let Some(q) = search.map(str::trim).filter(|q| !q.is_empty()) else {
        return true;
    };
    let ql = q.to_ascii_lowercase();
    t.id.to_ascii_lowercase().contains(&ql) || t.name.to_ascii_lowercase().contains(&ql)
}

fn filter_trainers(
    trainers: Vec<Trainer>,
    samples: bool,
    status: &[String],
    search: Option<&str>,
) -> (Vec<Trainer>, usize) {
    let mut visible = Vec::new();
    let mut hidden_samples = 0usize;
    for t in trainers {
        if !trainer_matches_statuses(&t, status) || !trainer_matches_search(&t, search) {
            continue;
        }
        if !samples && t.mode == TrainerMode::Sample {
            hidden_samples += 1;
            continue;
        }
        visible.push(t);
    }
    (visible, hidden_samples)
}

fn merge_unified_items(
    runs: Vec<Run>,
    trainers: Vec<Trainer>,
    limit: Option<u32>,
) -> Vec<UnifiedListItem> {
    let mut items: Vec<UnifiedListItem> = runs
        .into_iter()
        .map(|r| UnifiedListItem::Managed(Box::new(r)))
        .chain(
            trainers
                .into_iter()
                .map(|t| UnifiedListItem::Interactive(Box::new(t))),
        )
        .collect();
    items.sort_by(|a, b| cmp_created_newest_first(a.created_at(), b.created_at()));
    if let Some(n) = limit {
        items.truncate(n as usize);
    }
    items
}

fn unified_rows(items: &[UnifiedListItem]) -> Vec<Vec<String>> {
    items
        .iter()
        .map(|item| match item {
            UnifiedListItem::Managed(r) => vec![
                r.id.clone(),
                r.name.clone(),
                r.compute.as_ref().map_or_else(
                    || r.recipe_kind.to_string(),
                    |name| format!("{} · {name}", r.recipe_kind),
                ),
                if r.cancel_requested == Some(true) {
                    "cancelling".into()
                } else {
                    r.status.to_string()
                },
                format!("{}/{}", r.current_step, r.total_steps),
                usd(r.cost_usd),
                when(&r.created_at),
            ],
            UnifiedListItem::Interactive(t) => {
                let kind_label = if t.mode == TrainerMode::Sample {
                    "sample"
                } else {
                    "interactive"
                };
                let step = match t.total_steps {
                    Some(tot) if tot > 0 => format!("{}/{}", t.step, tot),
                    _ => t.step.to_string(),
                };
                vec![
                    t.id.clone(),
                    t.name.clone(),
                    kind_label.to_string(),
                    trainer_status_label(&t.status),
                    step,
                    usd(t.usage.cost_usd),
                    when(&t.created_at),
                ]
            }
        })
        .collect()
}

/// `3/10`, or just `12` once reclaimed GPUs (which don't count) pass the cap.
/// A run not yet started is on attempt 1, as its events and the console say.
pub(crate) fn attempt_of(r: &Run) -> String {
    let attempt = r.attempt.max(1);
    if attempt <= r.max_attempts {
        format!("{}/{}", attempt, r.max_attempts)
    } else {
        attempt.to_string()
    }
}

fn metric_rows(points: &[MetricPoint]) -> Vec<Vec<String>> {
    points
        .iter()
        .map(|m| {
            vec![
                m.step.to_string(),
                num(m.loss),
                m.eval_loss.map(num).unwrap_or_else(|| "-".into()),
                eval_metrics_cell(m),
                m.lr.map(num).unwrap_or_else(|| "-".into()),
                compact(m.tokens),
                usd(m.cost_usd),
            ]
        })
        .collect()
}

/// `name=value` pairs of an eval step's metrics, or `-` between evals.
fn eval_metrics_cell(m: &MetricPoint) -> String {
    let cell = m
        .eval_metrics
        .iter()
        .flatten()
        .filter_map(|(k, v)| v.map(|v| format!("{}={}", k, num(v))))
        .collect::<Vec<_>>()
        .join(",");
    if cell.is_empty() {
        "-".into()
    } else {
        cell
    }
}

const METRIC_HEADERS: [&str; 7] = [
    "step",
    "loss",
    "eval_loss",
    "eval_metrics",
    "lr",
    "tokens",
    "cost",
];

pub async fn runs(ctx: &Ctx, action: RunsCmd) -> CliResult {
    match action {
        RunsCmd::Plan(spec) => {
            let mut file = run_file(&spec)?;
            if let Some(grid) = file.sweep.take() {
                return sweep::run(ctx, &TrainArgs::plan(*spec), file, grid).await;
            }
            let req = trainfile::build_request(file)?;
            return plan(ctx, *spec, req, false, None).await;
        }
        RunsCmd::Create(args) => return train(ctx, *args).await,
        _ => {}
    }
    let c = ctx.client().await?;
    let out = &ctx.out;
    match action {
        RunsCmd::Plan(_) | RunsCmd::Create(_) => unreachable!(),
        RunsCmd::Import {
            directory,
            project,
            yes,
        } => crate::direct::tracking::historical(ctx, &c, &directory, project, yes).await,
        RunsCmd::Sync {
            run_id,
            dataset_sha256,
            discard_unsynced_metrics,
        } => {
            use crate::direct::tracking::{sync, Replay};
            let replay = match run_id.as_deref() {
                Some(id) => Replay::Run {
                    id,
                    digest: dataset_sha256.as_deref(),
                    discard: discard_unsynced_metrics,
                },
                None => Replay::All,
            };
            let results = sync(ctx, &c, replay).await?;
            let count = results.len();
            for run in &results {
                if let Some(id) = run["model_import_id"].as_str() {
                    out.line(format!(
                        "Check model validation with grad artifacts get-import {id}"
                    ));
                }
            }
            out.line(format!("Delivered {count} pending local run(s)."));
            out.done(&serde_json::json!({"delivered":count,"runs":results}))
        }
        RunsCmd::List {
            project,
            all_projects,
            kind,
            samples,
            status,
            search,
            page: p,
        } => {
            crate::direct::tracking::retry(ctx, &c).await;
            let explicit = project.is_some();
            let selected = if all_projects {
                None
            } else {
                super::projects::listing_selection(ctx, project)?
            };
            let project_id =
                super::projects::listing_project_id(ctx, &c, selected.as_deref(), explicit).await?;
            let mut project_id = project_id.as_deref();
            let (runs_page, trainers_page, fetched_runs, fetched_trainers_primary) = loop {
                let mut runs_page: Page<Run> = Page::default();
                let mut trainers_page: Page<Trainer> = Page::default();
                let mut fetched_runs = false;
                let mut fetched_trainers_primary = false;

                if matches!(kind, RunListKind::All | RunListKind::Managed) {
                    if let Some(managed_statuses) = managed_status_filters(&status) {
                        let filter = RunFilter {
                            status: managed_statuses,
                            search: search.clone(),
                        };
                        runs_page = c
                            .runs()
                            .list_in_project(&filter, &page(&p), project_id)
                            .await?;
                        fetched_runs = true;
                    }
                }

                if matches!(kind, RunListKind::All | RunListKind::Interactive)
                    && statuses_could_match_trainer(&status)
                {
                    let primary = kind == RunListKind::Interactive || !fetched_runs;
                    if primary {
                        trainers_page = c
                            .trainers()
                            .list_in_project(search.as_deref(), &page(&p), project_id)
                            .await?;
                        fetched_trainers_primary = true;
                    } else if p.cursor.is_none() {
                        let tp = ListParams {
                            limit: p.limit,
                            cursor: None,
                        };
                        match c
                            .trainers()
                            .list_in_project(search.as_deref(), &tp, project_id)
                            .await
                        {
                            Ok(pg) => trainers_page = pg,
                            Err(
                                SdkError::NotFound(_)
                                | SdkError::PermissionDenied(_)
                                | SdkError::FeatureUnavailable(_),
                            ) => {}
                            Err(e) => return Err(e.into()),
                        }
                    }
                }

                if let Some(expected) = project_id {
                    let mut projects = runs_page
                        .data
                        .iter()
                        .map(|run| run.project_id.as_deref())
                        .chain(
                            trainers_page
                                .data
                                .iter()
                                .map(|trainer| trainer.project_id.as_deref()),
                        );
                    if projects.any(|id| id != Some(expected)) {
                        if explicit {
                            return Err(CliError::general("project_filter_unsupported", "The server did not honor the project filter. Retry after the upgrade or use --all-projects to list the workspace."));
                        }
                        out.warn("The server did not honor the project filter. Showing all runs.");
                        // Either endpoint can be on an older replica. Refetch both
                        // pages so a filtered page is never mixed with an unfiltered one.
                        project_id = None;
                        continue;
                    }
                }

                break (
                    runs_page,
                    trainers_page,
                    fetched_runs,
                    fetched_trainers_primary,
                );
            };
            let raw_runs_len = runs_page.data.len();
            let raw_trainers_len = trainers_page.data.len();
            let (visible_trainers, hidden_samples) =
                filter_trainers(trainers_page.data, samples, &status, search.as_deref());
            let limit = if kind == RunListKind::All {
                p.limit
            } else {
                None
            };
            let items = merge_unified_items(runs_page.data, visible_trainers, limit);

            // Keep the effective scope even if discovery fell back to the workspace.
            let project_args: &[&str] = match (selected.as_deref(), project_id) {
                (Some(name), Some(_)) => &["--project", name],
                _ if all_projects || selected.is_some() => &["--all-projects"],
                _ => &[],
            };
            let (next_cursor, trainers_next_cursor) = if fetched_trainers_primary {
                more_hint_with_args(
                    out,
                    "/v1/trainers",
                    &p,
                    raw_trainers_len,
                    trainers_page.next_cursor.as_deref(),
                    project_args,
                )?;
                (trainers_page.next_cursor, None)
            } else {
                if fetched_runs {
                    more_hint_with_args(
                        out,
                        "/v1/runs",
                        &p,
                        raw_runs_len,
                        runs_page.next_cursor.as_deref(),
                        project_args,
                    )?;
                }
                if let Some(tc) = &trainers_page.next_cursor {
                    let mut args = vec!["runs", "list", "--kind", "interactive", "--cursor", tc];
                    args.extend_from_slice(project_args);
                    out.note(format!(
                        "more interactive sessions: {}",
                        grad_command(&ctx.global, &args)
                    ));
                }
                (runs_page.next_cursor, trainers_page.next_cursor)
            };

            out.table(
                &["id", "name", "type", "status", "step", "cost", "created"],
                unified_rows(&items),
            );
            if hidden_samples > 0 && !samples {
                out.note(format!(
                    "hid {} sample session{}; pass --samples to include",
                    hidden_samples,
                    if hidden_samples == 1 { "" } else { "s" }
                ));
            }
            out.done(&UnifiedListResponse {
                data: items,
                next_cursor,
                trainers_next_cursor,
            })
        }
        RunsCmd::Counts { search } => {
            let n = c.runs().counts(search.as_deref()).await?;
            let s = &n.by_status;
            out.table(
                &["status", "runs"],
                [
                    ("queued", s.queued),
                    ("running", s.running),
                    ("completed", s.completed),
                    ("failed", s.failed),
                    ("cancelled", s.cancelled),
                    ("stopped_budget", s.stopped_budget),
                    ("stopped_balance", s.stopped_balance),
                    ("total", n.total),
                ]
                .iter()
                .map(|(k, v)| vec![k.to_string(), thousands(*v)])
                .collect(),
            );
            out.done(&n)
        }
        RunsCmd::View { run, open } => crate::commands::ui::view_run(ctx, &c, &run, &open).await,
        RunsCmd::Get { run, yaml, ops } => match resolve_run_or_trainer(&c, out, &run).await? {
            ResolvedTarget::Run(r) => {
                if ops.is_some() {
                    return Err(CliError::usage(
                        "--ops is only supported for interactive trainers (`trn_...`), not managed runs",
                    ));
                }
                if yaml {
                    let text = trainfile::export(&r)?;
                    if out.json {
                        return out.done(&json!({ "yaml": text, "run_id": r.id }));
                    }
                    output::stdout(format_args!("{}", text));
                    return Ok(());
                }
                inspection::show(out, &r)
            }
            ResolvedTarget::Trainer(t) => {
                if yaml {
                    return Err(CliError::usage(
                        "--yaml is only supported for managed runs (`run_...`), not interactive trainers",
                    ));
                }
                super::trainers::show_trainer(out, &c, *t, ops.unwrap_or(20)).await
            }
        },
        RunsCmd::Examples(args) => examples::show(&c, out, args).await,
        RunsCmd::Deployments {
            run,
            model,
            all_models,
        } => {
            let r = resolve_run(&c, out, &run).await?;
            inspection::deployments(ctx, &c, &r, model, all_models).await
        }
        RunsCmd::Metrics {
            run,
            follow,
            after_step,
        } => {
            let r = resolve_run(&c, out, &run).await?;
            if !follow {
                let pg = c
                    .runs()
                    .metrics(
                        &r.id,
                        &MetricsQuery {
                            after_step,
                            ..Default::default()
                        },
                    )
                    .await?;
                out.table(&METRIC_HEADERS, metric_rows(&pg.data));
                out.note(format!("run {} is {}", r.id, pg.status));
                return out.done(&pg);
            }
            on_interrupt(format!("stopped following run {}", r.id));
            let mut stream = c.runs().events(&r.id, true);
            let mut collected = Vec::new();
            if !out.json {
                out.line(METRIC_HEADERS.map(|h| h.to_uppercase()).join("  "));
            }
            while let Some(ev) = stream.next().await {
                match ev? {
                    RunEvent::Metric(m) => {
                        let m = m.metric;
                        if after_step.is_some_and(|a| m.step <= a) {
                            continue;
                        }
                        if !out.json {
                            out.line(metric_rows(std::slice::from_ref(&m))[0].join("  "));
                        }
                        collected.push(m);
                    }
                    RunEvent::Completed(done) => {
                        out.note(format!("run {} {}", done.run.id, done.run.status));
                        return out.done(&json!({ "run": done.run, "metrics": collected }));
                    }
                    _ => {}
                }
            }
            out.done(&json!({ "metrics": collected }))
        }
        RunsCmd::Events { run, follow, limit } => {
            // An id needs no lookup; a name resolves to the newest run with it.
            let id = if run.starts_with("run_") {
                run
            } else {
                resolve_run(&c, out, &run).await?.id
            };
            if follow {
                on_interrupt(format!("stopped following run {}", id));
            }
            let mut stream = c.runs().events(&id, follow);
            if let Some(n) = in_range(limit.map(|n| n as f64), "--limit", 1.0, 5000.0)? {
                stream = stream.limit(n as i64);
            }
            let mut collected = Vec::new();
            if !out.json {
                out.line(event_columns(&EVENT_HEADERS.map(|h| h.to_uppercase())));
            }
            while let Some(ev) = stream.next().await {
                let ev = ev?;
                if !out.json {
                    out.line(event_columns(&event_row(&ev)));
                }
                collected.push(ev);
            }
            out.done(&json!({ "run_id": id, "events": collected }))
        }
        RunsCmd::Wait {
            run,
            timeout,
            progress_jsonl,
        }
        | RunsCmd::Watch {
            run,
            timeout,
            progress_jsonl,
        } => {
            let timeout = Duration::from_secs(timeout);
            match resolve_run_or_trainer(&c, out, &run).await? {
                ResolvedTarget::Run(r) => {
                    follow_and_report(ctx, &c, &r, timeout, progress_jsonl).await
                }
                ResolvedTarget::Trainer(t) => {
                    super::trainers::watch_trainer(ctx, &c, *t, timeout, progress_jsonl).await
                }
            }
        }
        RunsCmd::Cancel { run, latest, abort } => {
            match resolve_run_or_trainer_to_change(&c, &run, latest, "cancel").await? {
                ResolvedTarget::Run(r) => {
                    if abort {
                        return Err(CliError::usage(
                            "--abort is only supported when closing an interactive trainer (`trn_...`), not a managed run",
                        ));
                    }
                    let r = c.runs().cancel(&r.id).await?;
                    if r.cancel_requested == Some(true) && r.status.as_str() == "running" {
                        out.line(format!(
                            "Cancellation requested for {}. Waiting for the device.",
                            r.id
                        ));
                    } else {
                        out.line(format!("✓ Run {} is {}", r.id, r.status));
                    }
                    out.done(&r)
                }
                ResolvedTarget::Trainer(t) => {
                    super::trainers::close_trainer(out, &c, *t, abort).await
                }
            }
        }
        RunsCmd::Resume {
            run,
            latest,
            max_cost_usd,
            wait,
            timeout,
            progress_jsonl,
        } => {
            let cap = positive(max_cost_usd, "--max-cost-usd")?;
            let r = resolve_run_to_change(&c, &run, latest, "resume", |r| {
                // Resolve by status before checking the executor. Skipping a
                // local or private match could resume an older paid run.
                r.status.is_terminal() && r.status != RunStatus::Completed
            })
            .await?;
            if let Some(hint) = resume_guidance(&r) {
                return Err(CliError::usage(format!(
                    "Run {} cannot be resumed with `grad runs resume`.",
                    r.id
                ))
                .hint(hint));
            }
            let r = c.runs().resume(&r.id, cap).await?;
            // The next claim starts a new attempt; `attempt` is still the last one.
            if !progress_jsonl {
                out.line(format!(
                    "✓ Resumed run {} ({}; next attempt {})",
                    r.id,
                    r.status,
                    r.attempt + 1
                ));
            }
            if !wait {
                return out.done(&r);
            }
            follow_and_report(ctx, &c, &r, Duration::from_secs(timeout), progress_jsonl).await
        }
        RunsCmd::Checkpoints { run, page: p } => {
            let r = resolve_run(&c, out, &run).await?;
            let res = c.runs().checkpoints(&r.id, &page(&p)).await?;
            out.table(
                &[
                    "id",
                    "step",
                    "eval_score",
                    "best",
                    "final",
                    "format",
                    "expires",
                ],
                res.data
                    .iter()
                    .map(|k| {
                        vec![
                            k.id.clone(),
                            k.step.to_string(),
                            k.eval_score.map(num).unwrap_or_else(|| "-".into()),
                            if k.best { "yes".into() } else { "".into() },
                            if k.r#final { "yes".into() } else { "".into() },
                            opt(&k.format),
                            k.expires_at
                                .as_deref()
                                .map(when)
                                .unwrap_or_else(|| "never".into()),
                        ]
                    })
                    .collect(),
            );
            out.done(&res)
        }
        RunsCmd::Snapshots { action } => super::trainers::snapshots(out, &c, action).await,
    }
}

pub async fn checkpoints(ctx: &Ctx, action: CheckpointsCmd) -> CliResult {
    let c = ctx.client().await?;
    let out = &ctx.out;
    match action {
        CheckpointsCmd::Restore { checkpoint, output } => {
            if output.try_exists()? {
                return Err(CliError::usage(
                    "Choose a new directory for the checkpoint.",
                ));
            }
            let saved = c.checkpoints().restore(&checkpoint, &output).await?;
            out.line(format!("Restored {checkpoint}. Repeat the original local training command with --resume {} and the same dataset.", output.display()));
            out.done(&json!({"checkpoint":checkpoint,"directory":output,"sha256":saved.sha256,"requires_dataset":true}))
        }
        CheckpointsCmd::View { checkpoint, open } => {
            crate::commands::ui::view_checkpoint(ctx, &c, &checkpoint, &open).await
        }
        CheckpointsCmd::Get { checkpoint } => {
            let ck = c.checkpoints().get(&checkpoint).await?;
            let mut rows = vec![
                ("id", ck.id.clone()),
                ("step", ck.step.to_string()),
                ("size", bytes(ck.size_bytes)),
                (
                    "expires",
                    ck.expires_at
                        .as_deref()
                        .map(when)
                        .unwrap_or_else(|| "never".into()),
                ),
                ("created", when(&ck.created_at)),
            ];
            if let Some(run_id) = &ck.run_id {
                rows.insert(1, ("run", run_id.clone()));
            }
            if let Some(trainer_id) = &ck.trainer_id {
                rows.insert(1, ("trainer", trainer_id.clone()));
            }
            if let Some(url) = &ck.console_url {
                rows.push(("console", url.clone()));
            }
            out.kv(&rows);
            out.done(&ck)
        }
        CheckpointsCmd::Update {
            checkpoint,
            ttl_s,
            permanent,
            metadata,
        } => {
            let parsed_meta =
                match metadata {
                    Some(raw) => {
                        let val: Value = serde_json::from_str(&raw).map_err(|e| {
                            CliError::usage(format!("--metadata must be valid JSON: {e}"))
                        })?;
                        match val {
                            Value::Object(map) => Some(map),
                            _ => return Err(CliError::usage(
                                "--metadata must be a JSON object (e.g. '{\"stage\":\"gold\"}')",
                            )),
                        }
                    }
                    None => None,
                };
            let ttl = if permanent {
                Some(None)
            } else {
                ttl_s.map(Some)
            };
            if ttl.is_none() && parsed_meta.is_none() {
                return Err(CliError::usage(
                    "pass at least one of --ttl-s, --permanent or --metadata",
                ));
            }
            let updated = c
                .checkpoints()
                .update(
                    &checkpoint,
                    &CheckpointUpdate {
                        ttl_s: ttl,
                        metadata: parsed_meta,
                    },
                )
                .await?;
            let mut rows = vec![
                ("id", updated.id.clone()),
                ("step", updated.step.to_string()),
                (
                    "expires",
                    updated
                        .expires_at
                        .as_deref()
                        .map(when)
                        .unwrap_or_else(|| "never".into()),
                ),
            ];
            if let Some(url) = &updated.console_url {
                rows.push(("console", url.clone()));
            }
            out.kv(&rows);
            out.done(&updated)
        }
        CheckpointsCmd::Promote { checkpoint, name } => {
            let a = c
                .checkpoints()
                .promote(&checkpoint, name.as_deref())
                .await?;
            out.line(format!(
                "✓ Promoted {} to artifact {}",
                checkpoint,
                a.reference()
            ));
            out.line(format!(
                "  Next: grad artifacts download {} --output ./{}",
                a.reference(),
                a.name
            ));
            out.done(&a)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dataset_name_for_a_file_follows_the_server_rules() {
        let name = |p: &str| dataset_name_for(std::path::Path::new(p));
        assert_eq!(name("./doodles.jsonl").as_deref(), Some("doodles"));
        assert_eq!(
            name("data/My Train Set v2.jsonl").as_deref(),
            Some("my-train-set-v2")
        );
        assert_eq!(name("_.hidden-set.jsonl").as_deref(), Some("hidden-set"));
        assert_eq!(
            name(&format!("{}.jsonl", "a".repeat(80))).unwrap().len(),
            64
        );
        assert_eq!(name("./+++.jsonl"), None);
    }

    #[test]
    fn only_paths_and_existing_json_files_count_as_files() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("Train.JSONL");
        std::fs::write(&file, "{}\n").unwrap();
        assert!(looks_like_file("./missing.jsonl"));
        assert!(looks_like_file(file.to_str().unwrap()));
        assert!(!looks_like_file("support.jsonl"));
        assert!(!looks_like_file("support-prod"));
    }

    #[test]
    fn run_file_dataset_paths_resolve_against_the_run_file() {
        let dir = tempfile::tempdir().unwrap();
        let rf = dir.path().join("run.yaml");
        std::fs::write(dir.path().join("d.jsonl"), "{}\n").unwrap();
        let joined = |d: &str| dir.path().join(d).to_string_lossy().into_owned();
        std::fs::create_dir(dir.path().join("data")).unwrap();
        std::fs::write(dir.path().join("data/t.jsonl"), "{}\n").unwrap();
        assert_eq!(
            run_file_dataset(&rf, "data/t.jsonl"),
            joined("data/t.jsonl")
        );
        // Not next to the run file: keep the working-directory path.
        assert_eq!(run_file_dataset(&rf, "./x.jsonl"), "./x.jsonl");
        assert_eq!(run_file_dataset(&rf, "d.jsonl"), joined("d.jsonl"));
        assert_eq!(run_file_dataset(&rf, "support.jsonl"), "support.jsonl");
        assert_eq!(run_file_dataset(&rf, "support-prod"), "support-prod");
        assert_eq!(run_file_dataset(&rf, "hf://org/data"), "hf://org/data");
        assert_eq!(run_file_dataset(&rf, "/abs/d.jsonl"), "/abs/d.jsonl");
    }

    #[test]
    fn push_hint_keeps_the_auth_override_without_the_key() {
        let mut global = crate::cli::Global {
            base_url: Some("http://h:1".into()),
            api_key: Some(String::new()),
            ..Default::default()
        };
        assert_eq!(
            grad_command(&global, &["datasets"]),
            "grad --base-url http://h:1 --api-key '' datasets"
        );
        global.api_key = Some("secret".into());
        let cmd = grad_command(&global, &["datasets"]);
        assert!(!cmd.contains("secret"), "{cmd}");
        assert!(cmd.contains("--api-key KEY"), "{cmd}");
        let hint = push_first_hint(&global, std::path::Path::new("./d.jsonl"), Some("d"), None);
        assert!(
            hint.ends_with("(replace KEY with the API key you passed to this command)"),
            "{hint}"
        );
        assert!(key_note(&global).contains("replace KEY"));
        assert!(!cmd.contains('$'), "{cmd}");
    }

    #[test]
    fn push_first_hint_targets_the_same_server_and_quotes() {
        let global = crate::cli::Global {
            profile: Some("local".into()),
            ..Default::default()
        };
        let hint = push_first_hint(
            &global,
            std::path::Path::new("./My Set.jsonl"),
            Some("my-set"),
            None,
        );
        assert_eq!(
            hint,
            "--dataset takes a pushed dataset name, and ./My Set.jsonl is a file. Push it first:\n  grad --profile local datasets push my-set './My Set.jsonl'\nthen pass --dataset my-set"
        );
        let hint = push_first_hint(
            &global,
            std::path::Path::new("./123.jsonl"),
            Some("123"),
            Some(std::path::Path::new("run.yaml")),
        );
        assert!(
            hint.ends_with("then set `dataset: \"123\"` in run.yaml"),
            "{hint}"
        );
    }

    #[test]
    fn eval_metrics_cell_lists_set_metrics() {
        let mut m = MetricPoint::default();
        assert_eq!(eval_metrics_cell(&m), "-");
        m.eval_metrics = Some(
            [
                ("eval_loss".to_string(), Some(0.5)),
                ("x".to_string(), None),
            ]
            .into_iter()
            .collect(),
        );
        assert_eq!(eval_metrics_cell(&m), format!("eval_loss={}", num(0.5)));
    }

    #[test]
    fn resume_guidance_matches_the_executor() {
        let mut run = Run::default();
        assert_eq!(resume_guidance(&run), None);
        run.compute = Some("cloud".into());
        assert_eq!(resume_guidance(&run), None);
        run.compute = Some("local".into());
        let hint = resume_guidance(&run).unwrap();
        assert!(hint.contains("add --resume RUN_DIR"));
        assert!(hint.contains("Keep --compute local or --local"));
        run.compute = Some("lab".into());
        assert!(resume_guidance(&run).unwrap().contains("--compute lab"));
        run.status = RunStatus::StoppedBudget;
        let hint = failure_hint(&run);
        assert!(hint.contains("cost cap") && hint.contains("--compute lab"));
        assert!(!hint.contains("grad runs resume"));
        run.status = RunStatus::Failed;
        assert!(failure_hint(&run).contains("grad runs get"));
    }

    #[test]
    fn attempt_counts_from_one_like_the_console() {
        let mut r = Run {
            max_attempts: 10,
            ..Default::default()
        };
        assert_eq!(attempt_of(&r), "1/10");
        r.attempt = 3;
        assert_eq!(attempt_of(&r), "3/10");
        r.attempt = 12;
        assert_eq!(attempt_of(&r), "12");
    }

    #[test]
    fn waiting_and_event_lines() {
        let mut p = PhaseEvent {
            phase: RunPhase::WaitingForCompute,
            workers_online: Some(0),
            autoscaling: Some(false),
            ..Default::default()
        };
        assert_eq!(
            waiting_line(&p, Some(130)),
            "  Waiting for a worker (none online) — 2m 10s"
        );
        p.workers_online = Some(1);
        assert_eq!(
            waiting_line(&p, None),
            "  Waiting for a worker (1 online, all busy)"
        );
        p.workers_online = Some(0);
        p.autoscaling = Some(true);
        assert_eq!(
            waiting_line(&p, Some(5)),
            "  Starting a worker (autoscaling)… — 5s"
        );
        // The server's reason wins: queue position, a workspace cap, a GPU nobody has.
        p.message = Some("Queued: workspace concurrency limit (8 running)".into());
        assert_eq!(
            waiting_line(&p, Some(5)),
            "  Queued: workspace concurrency limit (8 running) — 5s"
        );
        assert_eq!(fmt_wait(3 * 3600 + 120), "3h 02m");
        let attempt = |kind: AttemptKind, attempt: i64| {
            RunEvent::Attempt(grad_sdk::AttemptEvent {
                meta: grad_sdk::EventMeta {
                    attempt,
                    ..Default::default()
                },
                event: kind,
                message: "m".into(),
                ..Default::default()
            })
        };
        assert_eq!(
            event_line(&attempt(AttemptKind::Interrupted, 1)).unwrap(),
            "⚠ m"
        );
        assert_eq!(event_line(&attempt(AttemptKind::GaveUp, 3)).unwrap(), "⚠ m");
        assert_eq!(
            event_line(&attempt(AttemptKind::Started, 2)).unwrap(),
            "  ▸ m"
        );
        assert!(event_line(&attempt(AttemptKind::Started, 1)).is_none());
        for (phase, line) in [
            (RunPhase::Starting, "  ▸ Starting"),
            (RunPhase::LoadingModel, "  ▸ Loading the model"),
            (RunPhase::Uploading, "  ▸ Uploading the artifact"),
            (RunPhase::Completing, "  ▸ Completing"),
            (
                RunPhase::Stopping,
                "  ▸ Cancelled: waiting for the worker to stop",
            ),
        ] {
            let ev = RunEvent::Phase(PhaseEvent {
                phase,
                ..Default::default()
            });
            assert_eq!(event_line(&ev).unwrap(), line);
        }
        let quiet = RunEvent::Phase(PhaseEvent {
            phase: RunPhase::Evaluating,
            ..Default::default()
        });
        assert!(event_line(&quiet).is_none());
        let mut live = Live {
            tty: true,
            json: false,
            progress_jsonl: false,
            last_print: None,
            total: 2,
            open_line: false,
            waiting: None,
            last_phase: None,
            eval_losses: Vec::new(),
        };
        live.event(&RunEvent::Phase(p.clone()));
        assert!(live.waiting.is_some() && live.open_line);
        live.tick();
        live.event(&RunEvent::Phase(PhaseEvent {
            phase: RunPhase::Training,
            ..Default::default()
        }));
        assert!(live.waiting.is_none());
        live.event(&RunEvent::Phase(PhaseEvent {
            phase: RunPhase::Training,
            ..Default::default()
        }));
        live.event(&RunEvent::Log(grad_sdk::MessageEvent {
            message: "x".into(),
            ..Default::default()
        }));
        live.end();
    }

    #[test]
    fn timestamps_and_durations() {
        assert_eq!(parse_ts("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(
            parse_ts("2026-11-27T00:00:42.123Z").unwrap()
                - parse_ts("2026-11-27T00:00:00Z").unwrap(),
            42
        );
        assert_eq!(parse_ts("2000-03-01T00:00:00Z"), Some(951_868_800));
        assert_eq!(parse_ts("bad"), None);
        assert_eq!(
            elapsed_secs("2026-11-27T00:00:00Z", Some("2026-11-27T00:01:05Z")),
            Some(65)
        );
        assert_eq!(elapsed_secs("2026-11-27T00:00:00Z", None), None);
        assert_eq!(fmt_duration(42), "42s");
        assert_eq!(fmt_duration(65), "1m05s");
        assert_eq!(fmt_duration(3720), "1h02m");
    }

    #[test]
    fn flags_override_the_run_file() {
        let a = RunSpecArgs {
            dataset: Some("d".into()),
            name: Some("n".into()),
            recipe: Some("router".into()),
            models: Some(vec!["a".into(), " b ".into()]),
            lr: Some("0.001".into()),
            adapter_rank: Some(16),
            thinking: Some("off".into()),
            reasoning_effort: Some("low".into()),
            split: Some("random".into()),
            eval_fraction: Some(0.2),
            set: vec!["warmup=0.1".into()],
            max_cost_usd: Some(3.0),
            ..Default::default()
        };
        let req = build_request(&a).unwrap();
        let v = serde_json::to_value(&req).unwrap();
        assert_eq!(v["recipe"]["reasoning_effort"], "low");
        assert_eq!(v["recipe"]["models"], json!(["a", "b"]));
        assert_eq!(v["recipe"]["lr"], json!(0.001));
        assert_eq!(v["recipe"]["adapter"], json!({"kind": "lora", "rank": 16}));
        assert_eq!(
            v["recipe"]["thinking"],
            json!("off"),
            "the server takes auto/on/off"
        );
        assert_eq!(v["recipe"]["warmup"], json!(0.1));
        assert_eq!(
            v["split"],
            json!({"strategy": "random", "eval_fraction": 0.2})
        );
        assert_eq!(v["max_cost_usd"], json!(3.0));
        // --rubric takes a score name, or a rubric file (as grad eval does).
        let named = RunSpecArgs {
            rubric: Some("resolved".into()),
            ..RunSpecArgs {
                dataset: a.dataset.clone(),
                name: a.name.clone(),
                recipe: a.recipe.clone(),
                ..Default::default()
            }
        };
        assert_eq!(
            serde_json::to_value(build_request(&named).unwrap()).unwrap()["recipe"]["rubric"],
            json!("resolved")
        );
        let file =
            std::env::temp_dir().join(format!("grad-train-rubric-{}.yaml", std::process::id()));
        std::fs::write(
            &file,
            "- name: ok\n  kind: validator\n  validator: non_empty\n",
        )
        .unwrap();
        let filed = RunSpecArgs {
            rubric: Some(file.display().to_string()),
            ..RunSpecArgs {
                dataset: a.dataset.clone(),
                name: a.name.clone(),
                recipe: a.recipe.clone(),
                ..Default::default()
            }
        };
        let v = serde_json::to_value(build_request(&filed).unwrap()).unwrap();
        let _ = std::fs::remove_file(&file);
        assert_eq!(
            v["recipe"]["rubric"][0]["validator"],
            json!("non_empty"),
            "{}",
            v
        );
        let bad = RunSpecArgs {
            lr: Some("fast".into()),
            ..a
        };
        assert!(build_request(&bad).is_err());
        let neg = RunSpecArgs {
            dataset: Some("d".into()),
            name: Some("n".into()),
            recipe: Some("sft".into()),
            max_cost_usd: Some(-1.0),
            ..Default::default()
        };
        assert!(build_request(&neg)
            .unwrap_err()
            .message
            .contains("--max-cost-usd"));
    }

    #[test]
    fn embedding_pool_and_temp_flags_wire_into_recipe_and_plan_params() {
        let a = RunSpecArgs {
            dataset: Some("pairs".into()),
            name: Some("docs-embed".into()),
            recipe: Some("embedding".into()),
            pool: Some("last_token".into()),
            temp: Some(0.05),
            ..Default::default()
        };
        let req = build_request(&a).unwrap();
        let v = serde_json::to_value(&req).unwrap();
        assert_eq!(v["recipe"]["pool"], json!({"kind": "last_token"}));
        assert_eq!(v["recipe"]["temp"], json!(0.05));

        let bad_temp = RunSpecArgs {
            temp: Some(0.0),
            ..a
        };
        assert!(build_request(&bad_temp)
            .unwrap_err()
            .message
            .contains("--temp"));

        let mut params = std::collections::BTreeMap::new();
        params.insert("pool".into(), json!({"kind": "last_token"}));
        params.insert("temp".into(), json!(0.05));
        params.insert("matryoshka_dims".into(), json!([128, 256]));
        assert_eq!(
            format_recipe_params(&params),
            "matryoshka_dims=[128, 256], pool=last_token, temp=0.05"
        );
    }

    #[test]
    fn unified_runs_list_filtering_merging_and_formatting() {
        let mk_run = |id: &str, name: &str, created_at: &str| -> Run {
            serde_json::from_value(json!({
                "id": id,
                "name": name,
                "recipe_kind": "sft",
                "status": "completed",
                "current_step": 10,
                "total_steps": 10,
                "cost_usd": 1.25,
                "created_at": created_at
            }))
            .unwrap()
        };
        let mk_trainer =
            |id: &str, name: &str, mode: &str, status: &str, created_at: &str| -> Trainer {
                serde_json::from_value(json!({
                    "id": id,
                    "name": name,
                    "model": "qwen/qwen3-8b",
                    "mode": mode,
                    "status": status,
                    "step": 4,
                    "total_steps": 20,
                    "usage": { "tokens": 1000, "cost_usd": 0.5 },
                    "created_at": created_at
                }))
                .unwrap()
            };

        let trainers = vec![
            mk_trainer(
                "trn_ready",
                "grpo-math",
                "train",
                "ready",
                "2026-11-30T12:00:00Z",
            ),
            mk_trainer(
                "trn_load",
                "grpo-load",
                "train",
                "loading",
                "2026-11-30T11:30:00Z",
            ),
            mk_trainer(
                "trn_parked",
                "grpo-idle",
                "train",
                "parked",
                "2026-11-30T11:00:00Z",
            ),
            mk_trainer(
                "trn_closed",
                "grpo-done",
                "train",
                "closed",
                "2026-11-30T10:30:00Z",
            ),
            mk_trainer(
                "trn_sample",
                "playground",
                "sample",
                "ready",
                "2026-11-30T13:00:00Z",
            ),
        ];

        // Status mapping checks.
        assert!(trainer_matches_statuses(&trainers[0], &["running".into()]));
        assert!(trainer_matches_statuses(&trainers[1], &["running".into()]));
        assert!(trainer_matches_statuses(&trainers[1], &["loading".into()]));
        assert!(trainer_matches_statuses(&trainers[0], &["ready".into()]));
        assert!(trainer_matches_statuses(&trainers[2], &["paused".into()]));
        assert!(trainer_matches_statuses(&trainers[2], &["parked".into()]));
        assert!(trainer_matches_statuses(
            &trainers[3],
            &["completed".into()]
        ));
        assert!(trainer_matches_statuses(&trainers[3], &["closed".into()]));
        assert!(!trainer_matches_statuses(
            &trainers[0],
            &["cancelled".into()]
        ));

        // Managed status filter splitting.
        assert_eq!(managed_status_filters(&[]), Some(vec![]));
        assert_eq!(managed_status_filters(&["paused".into()]), None);
        assert_eq!(
            managed_status_filters(&["parked".into(), "loading".into()]),
            None
        );
        assert_eq!(
            managed_status_filters(&["running".into(), "paused".into()]),
            Some(vec![RunStatus::Running])
        );
        assert!(!statuses_could_match_trainer(&["cancelled".into()]));
        assert!(statuses_could_match_trainer(&["running".into()]));

        // Default hides mode="sample" trainers; --samples reveals them.
        let (vis, hidden) = filter_trainers(trainers.clone(), false, &[], None);
        assert_eq!(hidden, 1);
        assert_eq!(vis.len(), 4);
        assert!(vis.iter().all(|t| t.id != "trn_sample"));

        let (vis_all, hidden_all) = filter_trainers(trainers.clone(), true, &[], None);
        assert_eq!(hidden_all, 0);
        assert_eq!(vis_all.len(), 5);

        // Search filter matches name or id case-insensitively.
        let (searched, _) = filter_trainers(trainers.clone(), true, &[], Some("IDLE"));
        assert_eq!(searched.len(), 1);
        assert_eq!(searched[0].id, "trn_parked");

        // Chronological merge (newest first) + table formatting + raw JSON preservation.
        let runs = vec![mk_run("run_mid", "support-sft", "2026-11-30T11:45:00Z")];
        let merged = merge_unified_items(runs, vis_all, None);
        let ids: Vec<&str> = merged
            .iter()
            .map(|i| match i {
                UnifiedListItem::Managed(r) => r.id.as_str(),
                UnifiedListItem::Interactive(t) => t.id.as_str(),
            })
            .collect();
        assert_eq!(
            ids,
            vec![
                "trn_sample",
                "trn_ready",
                "run_mid",
                "trn_load",
                "trn_parked",
                "trn_closed",
            ]
        );

        let rows = unified_rows(&merged);
        assert_eq!(rows[0][2], "sample");
        assert_eq!(rows[1][2], "interactive");
        assert_eq!(rows[2][2], "sft");
        assert_eq!(rows[4][3], "Paused ($0/hr)");
        assert_eq!(rows[4][4], "4/20");

        // JSON preserves raw `"parked"` status and adds `"kind"` tag.
        let j = serde_json::to_value(&merged).unwrap();
        assert_eq!(j[0]["kind"], "interactive");
        assert_eq!(j[2]["kind"], "managed");
        assert_eq!(j[4]["kind"], "interactive");
        assert_eq!(j[4]["status"], "parked");
    }

    #[test]
    fn build_request_maps_grpo_flags() {
        let a = RunSpecArgs {
            dataset: Some("gsm8k".into()),
            name: Some("grpo-gsm8k".into()),
            recipe: Some("grpo".into()),
            model: Some("qwen/qwen3-8b".into()),
            validator: Some("math".into()),
            system_prompt: Some("Solve step by step.".into()),
            group_size: Some(8),
            max_tokens: Some(512),
            temperature: Some(0.9),
            advantage: Some("dr_grpo".into()),
            kl_coef: Some(0.04),
            clip_low: Some(0.2),
            clip_high: Some(0.28),
            skip_zero_var: Some(false),
            max_steps: Some(25),
            max_cost_usd: Some(10.0),
            ..Default::default()
        };
        let req = build_request(&a).unwrap();
        assert_eq!(req.dataset, "gsm8k");
        assert_eq!(req.name, "grpo-gsm8k");
        assert_eq!(req.max_cost_usd, Some(10.0));
        assert_eq!(req.recipe.kind, grad_sdk::RecipeKind::Grpo);
        assert_eq!(req.recipe.model.as_deref(), Some("qwen/qwen3-8b"));
        assert_eq!(
            req.recipe.validator,
            Some(grad_sdk::RecipeSpecValidator::Math)
        );
        assert_eq!(
            req.recipe.system_prompt.as_deref(),
            Some("Solve step by step.")
        );
        assert_eq!(req.recipe.group_size, Some(8));
        assert_eq!(req.recipe.max_tokens, Some(512));
        assert_eq!(req.recipe.temperature, Some(0.9));
        assert_eq!(
            req.recipe.advantage,
            Some(grad_sdk::RecipeSpecAdvantage::DrGrpo)
        );
        assert_eq!(req.recipe.kl_coef, Some(0.04));
        assert_eq!(req.recipe.clip_low, Some(0.2));
        assert_eq!(req.recipe.clip_high, Some(0.28));
        assert_eq!(req.recipe.skip_zero_var, Some(false));
        assert_eq!(req.recipe.max_steps, Some(25));

        // Reject invalid GRPO bounds eagerly.
        let mut bad_group = a.clone();
        bad_group.group_size = Some(1);
        assert!(build_request(&bad_group).is_err());

        let mut bad_temp = a.clone();
        bad_temp.temperature = Some(0.0);
        assert!(build_request(&bad_temp).is_err());
    }

    #[test]
    fn finished_summary_matches_demo_layout() {
        let mut run: Run = serde_json::from_value(json!({
            "id": "run_8f3a1c2e9b4d7a0f6e5c3b1a",
            "name": "yoda",
            "status": "completed",
            "recipe_kind": "sft",
            "dataset_name": "yoda_sentences",
            "dataset_version": 1,
            "current_step": 243,
            "total_steps": 243,
            "cost_usd": 0.01,
            "artifact_id": "yoda@2026-12-08-1",
            "resolved_config": {
                "model": "qwen/qwen3-0.6b",
                "recipe_kind": "sft"
            },
            "eval_report": {
                "metric_name": "eval_loss",
                "selected_step": 243,
                "final_step": 243,
                "train_records": 645,
                "eval_records": 75,
                "eval_loss": 0.3224,
                "eval_token_accuracy": 0.911,
                "warnings": []
            }
        }))
        .unwrap();
        let artifact: Artifact = serde_json::from_value(json!({
            "id": "yoda@2026-12-08-1",
            "name": "yoda",
            "version": "2026-12-08-1",
            "base_model": "qwen/qwen3-0.6b",
            "recipe_kind": "sft",
            "format": "peft_lora"
        }))
        .unwrap();

        let (plain_lines, structured) =
            format_finished_summary(&run, Some(&artifact), Some((61, 2.85)), Paint::plain());
        assert!(!structured);
        let plain = [
            plain_lines,
            format_finished_next(&run, Some(&artifact), Paint::plain()),
        ]
        .concat()
        .join("\n");
        assert!(
            plain.contains("  ✓ Trained yoda (qwen/qwen3-0.6b · sft · 243 steps · $0.01)"),
            "{plain}"
        );
        assert!(
            plain.contains("    eval loss       0.3224 (down from 2.85)"),
            "{plain}"
        );
        assert!(
            plain.contains("    token accuracy  91.1%  (75 held-out eval records)"),
            "{plain}"
        );
        assert!(
            plain.contains("    artifact        yoda@2026-12-08-1"),
            "{plain}"
        );
        assert!(plain.contains("grad deploy yoda@2026-12-08-1"), "{plain}");
        assert!(
            plain.contains("grad artifacts download yoda@2026-12-08-1 --output ./yoda"),
            "{plain}"
        );

        // Same-step eval loss does not claim "(down from ...)".
        let (same_step_lines, _) =
            format_finished_summary(&run, Some(&artifact), Some((243, 2.85)), Paint::plain());
        assert!(!same_step_lines.join("\n").contains("down from"));

        let (colored_lines, _) =
            format_finished_summary(&run, Some(&artifact), Some((61, 2.85)), Paint::colored());
        let colored = colored_lines.join("\n");
        assert!(colored.contains("\x1b[1;32m0.3224\x1b[0m"), "{colored}");
        assert!(colored.contains("\x1b[1;36m91.1%\x1b[0m"), "{colored}");

        // Early best checkpoint + extra recipe metrics (distill / reward) stay visible.
        let distill_run: Run = serde_json::from_value(json!({
            "id": "run_distill",
            "name": "student",
            "status": "completed",
            "recipe_kind": "distill",
            "current_step": 200,
            "total_steps": 200,
            "cost_usd": 0.42,
            "artifact_id": "student@2026-12-08-1",
            "resolved_config": {"model": "qwen/qwen3-4b", "recipe_kind": "distill"},
            "eval_report": {
                "metric_name": "eval_kl",
                "selected_step": 140,
                "final_step": 200,
                "train_records": 500,
                "eval_records": 50,
                "eval_kl": 0.12,
                "base_kl": 0.85,
                "kl_reduction": 0.73,
                "warnings": []
            }
        }))
        .unwrap();
        let (distill_lines, _) = format_finished_summary(&distill_run, None, None, Paint::plain());
        let distill_text = distill_lines.join("\n");
        assert!(
            distill_text.contains("step 140 (best eval_kl; final step 200)"),
            "{distill_text}"
        );
        assert!(distill_text.contains("base kl"), "{distill_text}");
        assert!(distill_text.contains("kl reduction"), "{distill_text}");

        // Preference accuracy reports held-out eval pairs, not total eval records.
        let reward_run: Run = serde_json::from_value(json!({
            "id": "run_reward",
            "name": "rm",
            "status": "completed",
            "recipe_kind": "reward",
            "current_step": 50,
            "total_steps": 50,
            "cost_usd": 0.15,
            "resolved_config": {"model": "qwen/qwen3-4b", "recipe_kind": "reward"},
            "eval_report": {
                "metric_name": "preference_accuracy",
                "selected_step": 50,
                "final_step": 50,
                "train_records": 400,
                "eval_records": 100,
                "eval_pairs": 40,
                "preference_accuracy": 0.825,
                "pointwise_brier": 0.14,
                "warnings": []
            }
        }))
        .unwrap();
        let (reward_lines, _) = format_finished_summary(&reward_run, None, None, Paint::plain());
        let reward_text = reward_lines.join("\n");
        assert!(
            reward_text.contains("82.5% (40 held-out eval pairs)"),
            "{reward_text}"
        );
        assert!(reward_text.contains("pointwise brier"), "{reward_text}");

        // Reference artifacts cannot be deployed.
        let mut ref_artifact = artifact.clone();
        ref_artifact.format = ArtifactFormat::Reference;
        run.artifact_id = Some(ref_artifact.id.clone());
        let (ref_lines, _) =
            format_finished_summary(&run, Some(&ref_artifact), None, Paint::plain());
        let ref_text = [
            ref_lines,
            format_finished_next(&run, Some(&ref_artifact), Paint::plain()),
        ]
        .concat()
        .join("\n");
        assert!(ref_text.contains("cannot be deployed"), "{ref_text}");
        assert!(!ref_text.contains("grad deploy"), "{ref_text}");
    }

    #[test]
    fn line_follow_discards_replayed_eval_loss_baselines() {
        let mut live = Live {
            tty: false,
            json: true,
            progress_jsonl: false,
            last_print: None,
            total: 100,
            open_line: false,
            waiting: None,
            last_phase: None,
            eval_losses: Vec::new(),
        };
        let point = |step: i64, eval_loss: Option<f64>| MetricPoint {
            step,
            loss: 1.0,
            eval_loss,
            ..Default::default()
        };
        live.metric(&point(10, Some(2.9)));
        assert_eq!(live.initial_eval_loss(), Some((10, 2.9)));
        // Worker restarts from checkpoint before step 10 and replays step 5 without eval_loss.
        live.metric(&point(5, None));
        assert_eq!(live.initial_eval_loss(), None);
        // New attempt records its first held-out eval at step 10.
        live.metric(&point(10, Some(1.4)));
        live.metric(&point(20, Some(0.9)));
        assert_eq!(live.initial_eval_loss(), Some((10, 1.4)));
    }
}
