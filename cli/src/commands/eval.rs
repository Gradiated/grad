//! `grad evals` and the `grad eval` shortcut.

use grad_sdk::{
    CreateOptions, EvalBaselineRef, EvalFilter, EvalGateInput, EvalGateResult, EvalGateRule,
    EvalOutput, EvalRubricItem, EvalRubricItemKind, EvalRun, EvalStatus, ListParams, Page,
    PlanEvalRequest, PlanEvalResponse, WaitOptions,
};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::time::Duration;

use super::{in_range, on_interrupt, page, resolve_eval, Ctx};
use crate::cli::{EvalRunArgs, EvalTop, EvalsCmd};
use crate::output::{
    num, opt, pct, thousands, usd, when, CliError, CliResult, Out, EXIT_REGRESSION,
};

/// Load a YAML/JSON rubric: a list of items, or `{items: [...]}` / `{rubric: [...]}`.
pub fn load_rubric(path: &Path) -> CliResult<Vec<EvalRubricItem>> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| CliError::usage(format!("--rubric {}: {}", path.display(), e)))?;
    let v: serde_norway::Value = serde_norway::from_str(&raw).map_err(|e| {
        CliError::usage(format!(
            "--rubric {}: invalid YAML/JSON: {}",
            path.display(),
            e
        ))
    })?;
    let v: Value = serde_json::to_value(v).map_err(|e| CliError::usage(e.to_string()))?;
    let items = match v {
        Value::Array(a) => Value::Array(a),
        Value::Object(mut m) => m
            .remove("items")
            .or_else(|| m.remove("rubric"))
            .ok_or_else(|| {
                CliError::usage(format!(
                    "--rubric {}: expected a list of rubric items",
                    path.display()
                ))
            })?,
        _ => {
            return Err(CliError::usage(format!(
                "--rubric {}: expected a list of rubric items",
                path.display()
            )))
        }
    };
    let typed: Vec<EvalRubricItem> = serde_json::from_value(items.clone())
        .map_err(|e| CliError::usage(format!("--rubric {}: {}", path.display(), e)))?;
    crate::trainfile::check_kept("rubric", &items, &typed, EvalRubricItem::FIELDS)
        .map_err(|e| CliError::usage(format!("--rubric {}: {}", path.display(), e.message)))?;
    let items = typed;
    for it in &items {
        match &it.kind {
            EvalRubricItemKind::Regex | EvalRubricItemKind::Validator | EvalRubricItemKind::Judge => {}
            EvalRubricItemKind::Code => {
                return Err(CliError::usage(format!(
                    "--rubric {}: '{}' is a code scorer; code scorers run in your process, so use the Python SDK (client.evals.create(rubric=Rubric([...])))",
                    path.display(),
                    it.name
                )))
            }
            other => {
                return Err(CliError::usage(format!(
                    "--rubric {}: item '{}' has unknown kind '{}' (expected regex, validator or judge)",
                    path.display(),
                    it.name,
                    other
                )))
            }
        }
    }
    Ok(items)
}

pub fn build_request(
    a: &EvalRunArgs,
    baseline_eval: Option<EvalBaselineRef>,
) -> CliResult<PlanEvalRequest> {
    let models: Vec<String> = a
        .models
        .iter()
        .map(|m| m.trim().to_string())
        .filter(|m| !m.is_empty())
        .collect();
    if models.is_empty() {
        return Err(CliError::usage("--models needs at least one model"));
    }
    let gate = match in_range(a.max_drop, "--max-drop", 0.0, 1.0)? {
        Some(max_drop) => {
            if a.baseline.is_none() && baseline_eval.is_none() {
                return Err(CliError::usage(
                    "--max-drop gates against a baseline: pass --baseline MODEL or --baseline-eval ID[@MODEL]",
                ));
            }
            let rule = match a.gate_rule.as_deref() {
                Some("delta") => EvalGateRule::Delta,
                _ => EvalGateRule::Significant,
            };
            Some(EvalGateInput {
                max_drop: Some(max_drop),
                rule: Some(rule),
            })
        }
        None => None,
    };
    let rubric = match &a.rubric {
        Some(p) => Some(load_rubric(p)?),
        None => None,
    };
    let dataset = a
        .dataset
        .clone()
        .ok_or_else(|| CliError::usage("--dataset is required"))?;
    Ok(PlanEvalRequest {
        name: a.name.clone(),
        models,
        baseline: a.baseline.clone(),
        baseline_eval,
        gate,
        dataset,
        dataset_version: a.dataset_version,
        rubric,
        samples: a.samples,
        temperature: in_range(a.temperature, "--temperature", 0.0, 2.0)?,
        max_tokens: a.max_tokens,
        limit: a.limit,
        pass_threshold: in_range(a.pass_threshold, "--pass-threshold", 0.0, 1.0)?,
        ..Default::default()
    })
}

/// Resolve `--baseline-eval ID[@MODEL]` or `name:NAME[@MODEL]` against the server.
async fn resolve_baseline_eval(c: &grad_sdk::Client, raw: &str) -> CliResult<EvalBaselineRef> {
    let (id_part, model_part) = match raw.split_once('@') {
        Some((i, m)) if !i.is_empty() && !m.is_empty() => (i, Some(m.to_string())),
        Some(_) => {
            return Err(CliError::usage(format!(
                "--baseline-eval {raw}: expected ID[@MODEL] or name:NAME[@MODEL]"
            )))
        }
        None => (raw, None),
    };
    let eval_id = if let Some(wanted) = id_part.strip_prefix("name:") {
        let filter = EvalFilter {
            status: vec!["completed".into()],
            search: Some(wanted.to_string()),
        };
        let all = c.evals().list_all(&filter).await?;
        let found = all.into_iter().find(|e| e.name == wanted).ok_or_else(|| {
            CliError::new(
                crate::output::EXIT_NOT_FOUND,
                "baseline_not_found",
                format!("No completed eval named '{wanted}' to use as --baseline-eval"),
            )
        })?;
        found.id
    } else {
        id_part.to_string()
    };
    let model = match model_part {
        Some(m) => m,
        None => {
            let base = c.evals().get(&eval_id).await?;
            if base.models.len() != 1 {
                return Err(CliError::usage(format!(
                    "--baseline-eval {raw}: that eval has models {:?}; specify which with {raw}@MODEL",
                    base.models
                )));
            }
            base.models[0].clone()
        }
    };
    Ok(EvalBaselineRef { id: eval_id, model })
}

fn print_plan(out: &Out, p: &PlanEvalResponse) {
    out.line(format!("Eval plan (dataset version {})", p.dataset_version));
    out.kv(&[
        ("tasks", thousands(p.estimated_tasks)),
        ("model calls", thousands(p.estimated_model_calls)),
        ("judge calls", thousands(p.estimated_judge_calls)),
        ("est. cost", usd(p.estimated_cost_usd)),
        ("pass threshold", num(p.pass_threshold)),
        (
            "judges",
            if p.judge_models.is_empty() {
                "-".into()
            } else {
                p.judge_models.join(", ")
            },
        ),
    ]);
    for w in &p.warnings {
        out.line(format!("  ! {}", w));
    }
}

fn print_summary(out: &Out, ev: &EvalRun) {
    out.line(format!(
        "Eval {} ({}): {}  · {} samples/task · threshold {} · cost {}",
        ev.name,
        ev.id,
        ev.status,
        ev.samples,
        num(ev.pass_threshold),
        usd(ev.total_cost_usd)
    ));
    if let Some(url) = &ev.console_url {
        out.line(format!("  console: {url}"));
    }
    if ev.summary.is_empty() {
        if ev.status == EvalStatus::AwaitingOutputs {
            out.line(format!(
                "  awaiting client outputs ({} of {} posted)",
                ev.progress.generated, ev.progress.total_outputs
            ));
        } else if ev.status == EvalStatus::AwaitingScores {
            out.line(format!(
                "  waiting for {} local scores from the SDK process that created this eval",
                ev.progress.pending_local_scores
            ));
        } else {
            out.line(format!(
                "  {} of {} outputs generated",
                ev.progress.generated, ev.progress.total_outputs
            ));
        }
        return;
    }
    out.table(
        &[
            "model",
            "overall",
            "95% ci",
            "vs baseline",
            "pass@k",
            "tasks",
            "errors",
            "$/1k tasks",
        ],
        ev.summary
            .iter()
            .map(|s| {
                let vs = s
                    .vs_baseline
                    .as_ref()
                    .map(|b| format!("{:+.1}%", b.delta * 100.0))
                    .unwrap_or_else(|| "-".into());
                let pass = s
                    .pass_at_k
                    .iter()
                    .map(|(k, v)| format!("{}={}", k, pct(*v)))
                    .collect::<Vec<_>>()
                    .join(" ");
                vec![
                    s.model.clone(),
                    pct(s.overall),
                    format!("[{}, {}]", pct(s.ci_low), pct(s.ci_high)),
                    vs,
                    if pass.is_empty() { "-".into() } else { pass },
                    s.tasks.to_string(),
                    s.errors.to_string(),
                    opt(&s.cost_per_1k_tasks_usd.map(usd)),
                ]
            })
            .collect(),
    );
    if let Some(g) = &ev.gate {
        let verdict = match g.passed {
            Some(true) => "passed",
            Some(false) => "regressed",
            None => "not evaluated (<30 paired tasks)",
        };
        out.line(format!(
            "Gate: {} ({}, max drop {}, paired tasks {}, min detectable drop {})",
            verdict,
            g.rule,
            num(g.max_drop),
            opt(&g.paired_tasks),
            opt(&g.min_detectable_drop.map(num)),
        ));
    }
}

fn escape_md_inline(text: &str) -> String {
    text.replace(['\r', '\n'], " ").replace('`', "'")
}

fn escape_md_cell(text: &str) -> String {
    text.replace(['\r', '\n'], " ")
        .replace('|', r"\|")
        .replace('`', "'")
}

fn format_step_summary(ev: &EvalRun, gate: &EvalGateResult) -> String {
    let verdict = match gate.passed {
        Some(true) => "passed",
        Some(false) => "**regressed**",
        None => "not evaluated",
    };
    let mut md = format!(
        "### Eval `{}` ({})\n\nGate: {} ({}, max drop {}; paired tasks {}; min detectable drop {})\n\n| model | overall | 95% CI | vs baseline | tasks | errors |\n| --- | --- | --- | --- | --- | --- |\n",
        escape_md_inline(&ev.name),
        escape_md_inline(&ev.id),
        verdict,
        gate.rule,
        num(gate.max_drop),
        opt(&gate.paired_tasks),
        opt(&gate.min_detectable_drop.map(num)),
    );
    for s in &ev.summary {
        let vs = s
            .vs_baseline
            .as_ref()
            .map(|b| {
                format!(
                    "{:+.1}% [{:+.1}, {:+.1}]",
                    b.delta * 100.0,
                    b.ci_low * 100.0,
                    b.ci_high * 100.0
                )
            })
            .unwrap_or_else(|| "-".into());
        let mark = if gate.regressed.contains(&s.model) {
            " ✗"
        } else {
            ""
        };
        md.push_str(&format!(
            "| {}{} | {} | {}–{} | {} | {} | {} |\n",
            escape_md_cell(&s.model),
            mark,
            pct(s.overall),
            pct(s.ci_low),
            pct(s.ci_high),
            vs,
            s.tasks,
            s.errors
        ));
    }
    md
}

fn write_step_summary(ev: &EvalRun, gate: &EvalGateResult) {
    let Ok(path) = std::env::var("GITHUB_STEP_SUMMARY") else {
        return;
    };
    if path.is_empty() {
        return;
    }
    let md = format_step_summary(ev, gate);
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _ = f.write_all(md.as_bytes());
    }
}

fn check_gate(out: &Out, ev: &EvalRun) -> CliResult {
    let Some(gate) = &ev.gate else {
        return out.done(ev);
    };
    write_step_summary(ev, gate);
    if gate.passed == Some(false) || !gate.regressed.is_empty() {
        let mut err = CliError::new(
            EXIT_REGRESSION,
            "eval_regressed",
            format!(
                "Eval {} ({}) regressed against the baseline: {}",
                ev.name,
                ev.id,
                gate.regressed.join(", ")
            ),
        );
        err.data = Some(json!({ "regressed": gate.regressed, "eval": ev }));
        return Err(err);
    }
    out.done(ev)
}

pub(crate) async fn wait_eval(
    ctx: &Ctx,
    c: &grad_sdk::Client,
    id: &str,
    timeout: u64,
) -> CliResult<EvalRun> {
    on_interrupt(format!(
        "stopped waiting; eval {} keeps running (`grad evals get {}`)",
        id, id
    ));
    let json_mode = ctx.out.json;
    let mut last = String::new();
    let opts = WaitOptions::default().timeout(Duration::from_secs(timeout));
    let ev = c
        .evals()
        .wait(id, &opts, |e| {
            let line = format!(
                "  {}: {}/{} outputs, {} local scores pending",
                e.status,
                e.progress.generated,
                e.progress.total_outputs,
                e.progress.pending_local_scores
            );
            if !json_mode && line != last {
                eprintln!("{}", line);
                last = line;
            }
        })
        .await?;
    Ok(ev)
}

/// The Python runner's arguments for `grad eval --env` (the same flags, minus the Rust-only ones).
pub fn env_eval_args(ctx: &Ctx, a: &EvalRunArgs) -> CliResult<Vec<String>> {
    if a.plan || a.rubric.is_some() || a.pass_threshold.is_some() {
        return Err(CliError::usage(
            "--env runs an agent eval: its rubric is the environment's (no --rubric, --pass-threshold or --plan)",
        ));
    }
    let mut args: Vec<String> = vec!["-m".into(), "grad.cli".into(), "env-eval".into()];
    let mut flag = |name: &str, value: Option<String>| {
        if let Some(v) = value {
            args.push(format!("--{name}"));
            args.push(v);
        }
    };
    flag("env", a.env.clone());
    flag("models", Some(a.models.join(",")));
    flag("dataset", a.dataset.clone());
    flag("dataset-version", a.dataset_version.map(|v| v.to_string()));
    flag("inference-url", a.inference_url.clone());
    flag("reasoning-effort", a.reasoning_effort.clone());
    flag("inference-key-env", a.inference_key_env.clone());
    flag("name", a.name.clone());
    flag("baseline", a.baseline.clone());
    flag("baseline-eval", a.baseline_eval.clone());
    flag("max-drop", a.max_drop.map(|v| v.to_string()));
    flag("gate-rule", a.gate_rule.clone());
    flag("max-error-rate", a.max_error_rate.map(|v| v.to_string()));
    flag("samples", a.samples.map(|v| v.to_string()));
    flag("max-turns", a.max_turns.map(|v| v.to_string()));
    flag("max-tokens", a.max_tokens.map(|v| v.to_string()));
    flag("temperature", a.temperature.map(|v| v.to_string()));
    flag("limit", a.limit.map(|v| v.to_string()));
    flag("max-concurrency", a.max_concurrency.map(|v| v.to_string()));
    flag("timeout-s", a.timeout_s.map(|v| v.to_string()));
    flag("seed", a.seed.map(|v| v.to_string()));
    flag("resume", a.resume.clone());
    flag("idempotency-key", a.idempotency_key.clone());
    if ctx.out.json {
        args.push("--json".into());
    }
    Ok(args)
}

/// Validate `--env` before invoking the Python runner so users who passed a Harbor directory
/// or registry ref get a clear actionable hint.
pub fn validate_env_spec(raw: &str) -> CliResult<()> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CliError::usage(
            "--env requires a Python spec 'module:attr' or 'path/to/env.py:attr'",
        ));
    }
    let path = Path::new(trimmed);
    if path.is_dir() {
        return Err(CliError::usage(format!(
            "--env expects a Python environment spec 'module:attr' or 'path/to/env.py:attr', not directory '{}'",
            trimmed
        ))
        .hint(format!(
            "To verify a local Harbor/sandbox directory with Docker, run:\n  grad envs verify {} --oracle\nOr load it in Python with `HarborEnvironment.from_source({:?})` and pass `--env path/to/eval_env.py:env`.",
            trimmed, trimmed
        )));
    }
    if !trimmed.contains(':') {
        return Err(CliError::usage(format!(
            "--env expects a Python environment spec 'module:attr' or 'path/to/env.py:attr' (got '{}')",
            trimmed
        ))
        .hint(format!(
            "To pull a registered environment bundle locally, run `grad envs pull {}` (or load it in Python with `client.environments.load({:?})`).",
            trimmed, trimmed
        )));
    }
    Ok(())
}

/// `grad eval --env`: the environment is Python, so the Python SDK's runner runs it here
/// (`${GRAD_PYTHON:-python3} -m grad.cli env-eval ...`) with this CLI's credentials; its exit code
/// (0, 8 regressed, 9 too many failed rollouts) is this command's.
fn env_eval(ctx: &Ctx, a: &EvalRunArgs) -> CliResult {
    if let Some(raw) = a.env.as_deref() {
        validate_env_spec(raw)?;
    }
    let python = std::env::var("GRAD_PYTHON").unwrap_or_else(|_| "python3".into());
    let args = env_eval_args(ctx, a)?;
    let probe = std::process::Command::new(&python)
        .args(["-c", "import grad.cli"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
    if !matches!(probe, Ok(s) if s.success()) {
        return Err(CliError::usage(format!(
            "--env runs your environment with the Python SDK, which {python} can't import:\n  pip install grad-sdk (or set GRAD_PYTHON to a Python that has it)"
        )));
    }
    let mut cmd = std::process::Command::new(&python);
    cmd.args(&args);
    if let Some(u) = &ctx.global.base_url {
        cmd.env("GRADIATED_BASE_URL", u);
    }
    if let Some(k) = &ctx.global.api_key {
        cmd.env("GRADIATED_API_KEY", k);
    }
    if let Some(p) = &ctx.global.profile {
        cmd.env("GRADIATED_PROFILE", p);
    }
    let status = cmd
        .status()
        .map_err(|e| CliError::usage(format!("could not run {python}: {e}")))?;
    let code = status.code().unwrap_or_else(|| {
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            status
                .signal()
                .map(|s| 128 + s)
                .unwrap_or(crate::output::EXIT_INTERRUPTED)
        }
        #[cfg(not(unix))]
        {
            crate::output::EXIT_INTERRUPTED
        }
    });
    if code == 0 {
        Ok(())
    } else {
        // Clamp out-of-range codes (e.g. negative Windows NTSTATUS crash codes)
        // to EXIT_ERROR so a non-zero child exit never maps to 0.
        let exit = if (1..=255).contains(&code) {
            code
        } else {
            crate::output::EXIT_ERROR
        };
        Err(CliError::silent_exit(exit))
    }
}

/// Imported protocols can request a bounded sampler instead of a separately
/// deployed inference endpoint. Both paths persist an ordinary Grad eval.
async fn sampler_eval(
    ctx: &Ctx,
    c: &grad_sdk::Client,
    a: &EvalRunArgs,
    req: PlanEvalRequest,
    budget: f64,
    source: Value,
) -> CliResult {
    let out = &ctx.out;
    if req.rubric.is_some()
        || req.gate.is_some()
        || req.baseline_eval.is_some()
        || req.pass_threshold.is_some()
    {
        return Err(CliError::usage("Sampler benchmarks use the imported answer check. Use --dataset for custom rubric, threshold or gate options."));
    }
    let mut preview = req.clone();
    preview.env = Some(grad_sdk::generated::EvalEnvConfig {
        name: "Environment".into(),
        max_turns: 1,
        ..Default::default()
    });
    let plan = c.evals().plan(&preview).await.map_err(|err| {
        let error = CliError::from(err);
        if error.code == "dataset_not_found"
            && serde_json::from_value::<grad_sdk::generated::ImportSourceBenchmark>(json!(
                req.dataset
            ))
            .is_ok()
        {
            error.hint(format!(
                "Import it once in the same workspace with grad datasets import benchmark {}.",
                req.dataset
            ))
        } else {
            error
        }
    })?;
    if !source.is_null() && plan.dataset_version != 1 {
        return Err(CliError::usage("Pinned benchmarks require a clean first import. Use --dataset-version 1 for the original benchmark or import it into a fresh dataset."));
    }
    if a.plan {
        if !source.is_null() {
            out.line("The sampler will verify the pinned import before allocating a model.");
        }
        out.line(format!(
            "{} · {} tasks · {} models · dataset version {}",
            req.dataset,
            plan.estimated_tasks,
            req.models.len(),
            plan.dataset_version
        ));
        out.line(format!(
            "Sampler budget: ${budget:.2} total. Run with --wait and keep this terminal open."
        ));
        return out.done(&json!({
            "request": req,
            "dataset_version": plan.dataset_version,
            "source": source, "interaction": "direct", "aggregation": "mean",
            "tasks": plan.estimated_tasks,
            "sampler_max_cost_usd": budget,
        }));
    }
    if !a.wait {
        return Err(CliError::usage(
            "Sampler benchmarks run in this terminal. Add --wait, or --plan to preview.",
        ));
    }
    let mut input = serde_json::to_value(req).unwrap();
    input["dataset_version"] = json!(plan.dataset_version);
    input["benchmark_source"] = source;
    run_sampler(ctx, c, a, input, budget, Value::Null).await
}

async fn run_sampler(
    ctx: &Ctx,
    c: &grad_sdk::Client,
    a: &EvalRunArgs,
    mut input: Value,
    budget: f64,
    harbor: Value,
) -> CliResult {
    let out = &ctx.out;
    if let Some(key) = &a.idempotency_key {
        input["idempotency_key"] = json!(key);
    }
    let result = super::library::run_python(
        ctx,
        super::library::Driver::Benchmark(c),
        json!({"request":input,"budget":budget,"timeout":a.timeout,"harbor":harbor}),
    )
    .await?;
    let id = result["id"]
        .as_str()
        .ok_or_else(|| CliError::usage("Missing benchmark evaluation id"))?;
    let ev = c.evals().get(id).await?;
    // Keep reproducibility inputs in the result. Do not copy credentials,
    // retry keys, local paths or the contents of hidden tests into it.
    let protocol = json!({
        "interaction": if harbor.is_null() { "direct" } else { "harbor" },
        "aggregation": "mean", "source": input["benchmark_source"],
        // Harbor uploads selected instructions under a fresh dataset name.
        "dataset":ev.task_source.dataset, "dataset_version":ev.task_source.version,
        "tasks_sha256": harbor["tasks_sha256"], "max_turns": harbor["max_turns"],
        "tools": harbor["tools"], "samples": input["samples"], "limit": input["limit"],
        "temperature": input["temperature"], "max_tokens": input["max_tokens"],
        "thinking": "off",
    });
    print_summary(out, &ev);
    out.line(format!(
        "Sampler cost: {}",
        usd(result["cost_usd"].as_f64().unwrap_or_default())
    ));
    if ev.summary.iter().any(|m| m.errors > 0) {
        return Err(CliError::general(
            "benchmark_failed",
            format!("Some answers failed. See grad evals get {id}"),
        ));
    }
    out.done(&json!({"eval":ev,"protocol":protocol,"sampler_cost_usd":result["cost_usd"]}))
}

// A UTF-8 symlink can resolve to a non-UTF-8 directory. Validate the
// resolved path before serializing it for the Python driver.
fn harbor_path(path: &Path) -> CliResult<String> {
    path.canonicalize()?
        .into_os_string()
        .into_string()
        .map_err(|_| {
            CliError::usage(format!(
                "Use UTF-8 task paths. {} resolves to a non-UTF-8 directory.",
                path.display()
            ))
        })
}

#[derive(serde::Serialize)]
struct HarborInputs {
    root: String,
    selection: Vec<Value>,
    tasks_sha256: String,
    compose_path_variables: Vec<String>,
    requires_compose_imports: bool,
    requires_compose_env_filter: bool,
    min_compose_env_filter_version: u8,
}

// The bundled Python driver calls this same offline planner after sampler
// startup. No credentials, model resolution or Python execution are needed.
pub(crate) fn recheck_harbor(root: &Path, limit: &str) -> CliResult {
    let limit = match limit {
        "all" => None,
        n => Some(
            n.parse()
                .map_err(|_| CliError::usage("Invalid task limit"))?,
        ),
    };
    let inputs = harbor_inputs(root, limit)?;
    println!(
        "{}",
        json!({"tasks_sha256": inputs.tasks_sha256, "selection": inputs.selection})
    );
    Ok(())
}

fn harbor_inputs(root: &Path, limit: Option<usize>) -> CliResult<HarborInputs> {
    let (mut tasks, _) = super::envs_verify::validate_directory_native(root)?;
    if tasks.is_empty()
        || tasks.iter().any(|t| {
            !t.has_tests
                || !t.path.join("task.toml").is_file()
                || !t.path.join("instruction.md").is_file()
        })
    {
        return Err(CliError::usage(
            "Each Harbor task needs task.toml, instruction.md and tests/test.sh.",
        ));
    }
    // Select once. The driver loads exactly these directories and verifies
    // their IDs instead of rediscovering, sorting and limiting the suite.
    tasks.sort_by(|a, b| (&a.name, &a.path).cmp(&(&b.name, &b.path)));
    if let Some(limit) = limit {
        tasks.truncate(limit);
    }
    let count = tasks.len();
    if let Some(pair) = tasks.windows(2).find(|pair| pair[0].name == pair[1].name) {
        return Err(CliError::usage(format!(
            "Duplicate Harbor task name: {}",
            pair[0].name
        )));
    }
    let mut selection = Vec::with_capacity(count);
    for task in &tasks {
        selection.push(json!({
            "name": task.name,
            "path": harbor_path(&task.path)?,
            "manifest_sha256": task.manifest_sha256,
        }));
    }
    let digest = super::library::task_digest(root, &tasks)?;
    Ok(HarborInputs {
        root: harbor_path(root)?,
        selection,
        tasks_sha256: digest.sha256,
        compose_path_variables: digest.compose_variables,
        requires_compose_imports: digest.compose_imports,
        requires_compose_env_filter: digest.min_compose_policy > 0,
        min_compose_env_filter_version: digest.min_compose_policy,
    })
}

async fn harbor_eval(
    ctx: &Ctx,
    selected: Option<grad_sdk::Client>,
    a: &EvalRunArgs,
    root: &std::path::Path,
    turns: u32,
    tools: &str,
    budget: f64,
) -> CliResult {
    let req = build_request(a, None)?;
    if req.rubric.is_some()
        || req.gate.is_some()
        || a.baseline_eval.is_some()
        || req.pass_threshold.is_some()
        || [a.limit, a.max_tokens, a.samples]
            .into_iter()
            .flatten()
            .any(|v| v < 1)
    {
        return Err(CliError::usage("Harbor uses task verifiers. Use positive limits, samples and token budgets without rubric or gate overrides."));
    }
    let inputs = harbor_inputs(root, a.limit.map(|n| n as usize))?;
    let mut harbor = json!(inputs);
    harbor["interaction"] = json!("harbor");
    harbor["aggregation"] = json!("mean");
    harbor["max_turns"] = json!(turns);
    harbor["tools"] = json!(tools);
    if a.plan {
        let count = inputs.selection.len();
        ctx.out.line(format!(
            "{} · {count} local Harbor tasks · {tools} · up to {turns} turns · ${budget:.2} sampler cap",
            req.dataset
        ));
        let variables = &inputs.compose_path_variables;
        if !variables.is_empty() {
            ctx.out
                .line(format!("Compose path variables: {}", variables.join(", ")));
        }
        ctx.out
            .line(format!("Task files SHA-256: {}", inputs.tasks_sha256));
        ctx.out.line("Review the Docker builds, services and tests before --wait. Task instructions and eval outputs go to your workspace.");
        return ctx.out.done(
            &json!({"request":req,"harbor":harbor,"tasks":count,"sampler_max_cost_usd":budget}),
        );
    }
    if !a.wait {
        return Err(CliError::usage(
            "Review the local Harbor tasks with --plan, then run with --wait.",
        ));
    }
    let c = match selected {
        Some(c) => c,
        None => ctx.client().await?,
    };
    harbor["planner"] = json!(std::env::current_exe()?);
    run_sampler(
        ctx,
        &c,
        a,
        serde_json::to_value(req).unwrap(),
        budget,
        harbor,
    )
    .await
}

async fn create_eval(ctx: &Ctx, mut a: EvalRunArgs) -> CliResult {
    let selected = if a.latest {
        Some(super::library::latest::select(ctx, &mut a).await?)
    } else {
        None
    };
    let sampler = if let Some(path) = a.benchmark.take() {
        use super::library::BenchmarkRun;
        match super::library::apply_benchmark(&path, &mut a)? {
            BenchmarkRun::Imported(budget, source) => budget.map(|cap| (cap, source)),
            BenchmarkRun::Harbor {
                root,
                turns,
                tools,
                budget,
            } => return harbor_eval(ctx, selected, &a, &root, turns, &tools, budget).await,
        }
    } else {
        None
    };
    if a.env.is_some() {
        return env_eval(ctx, &a);
    }
    let out = &ctx.out;
    let c = match selected {
        Some(c) => c,
        None => ctx.client().await?,
    };
    let baseline_eval = match &a.baseline_eval {
        Some(raw) => Some(resolve_baseline_eval(&c, raw).await?),
        None => None,
    };
    let req = build_request(&a, baseline_eval)?;
    if let Some((budget, source)) = sampler {
        return sampler_eval(ctx, &c, &a, req, budget, source).await;
    }
    if a.plan {
        let plan = c.evals().plan(&req).await?;
        print_plan(out, &plan);
        return out.done(&plan);
    }
    let ev = c
        .evals()
        .create(
            &req,
            &CreateOptions {
                idempotency_key: a.idempotency_key.clone(),
            },
        )
        .await?;
    if !a.wait {
        out.line(format!(
            "✓ Queued eval {} ({} models)",
            ev.id,
            ev.models.len()
        ));
        out.line(format!("  Check it with: grad evals get {}", ev.id));
        return out.done(&ev);
    }
    out.note(format!("Eval {} queued; waiting for results", ev.id));
    let ev = wait_eval(ctx, &c, &ev.id, a.timeout).await?;
    print_summary(out, &ev);
    check_gate(out, &ev)
}

/// Per-model mean score for each scorer name found in `outputs`.
fn compute_by_scorer(
    outputs: &[EvalOutput],
    models: &[String],
) -> (Vec<String>, BTreeMap<String, BTreeMap<String, f64>>) {
    let mut scorers = BTreeSet::new();
    let mut sums: BTreeMap<String, BTreeMap<String, (f64, usize)>> = BTreeMap::new();
    for m in models {
        sums.entry(m.clone()).or_default();
    }
    for o in outputs {
        let model_entry = sums.entry(o.model.clone()).or_default();
        for (name, val) in &o.scores {
            if val.is_finite() {
                scorers.insert(name.clone());
                let acc = model_entry.entry(name.clone()).or_insert((0.0, 0));
                acc.0 += *val;
                acc.1 += 1;
            }
        }
    }
    let means = sums
        .into_iter()
        .map(|(m, map)| {
            let m_means = map
                .into_iter()
                .filter_map(|(k, (sum, n))| (n > 0).then(|| (k, sum / n as f64)))
                .collect();
            (m, m_means)
        })
        .collect();
    (scorers.into_iter().collect(), means)
}

fn print_by_scorer(
    out: &Out,
    models: &[String],
    scorers: &[String],
    means: &BTreeMap<String, BTreeMap<String, f64>>,
) {
    if scorers.is_empty() {
        out.note("No per-scorer breakdown available on outputs yet.");
        return;
    }
    out.line("");
    out.line("Scores by scorer:");
    let mut headers: Vec<&str> = Vec::with_capacity(scorers.len() + 1);
    headers.push("model");
    for s in scorers {
        headers.push(s.as_str());
    }
    let mut ordered_models: Vec<String> = models.to_vec();
    for m in means.keys() {
        if !ordered_models.contains(m) {
            ordered_models.push(m.clone());
        }
    }
    let rows: Vec<Vec<String>> = ordered_models
        .iter()
        .map(|m| {
            let mut row = Vec::with_capacity(scorers.len() + 1);
            row.push(m.clone());
            let map = means.get(m);
            for s in scorers {
                let cell = map
                    .and_then(|mm| mm.get(s))
                    .map(|v| pct(*v))
                    .unwrap_or_else(|| "-".into());
                row.push(cell);
            }
            row
        })
        .collect();
    out.table(&headers, rows);
}

fn resolved_output_score(o: &EvalOutput) -> Option<f64> {
    if let Some(s) = o.score {
        return Some(s);
    }
    let vals: Vec<f64> = o
        .scores
        .values()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if vals.is_empty() {
        None
    } else {
        Some(vals.iter().sum::<f64>() / vals.len() as f64)
    }
}

fn is_failed_output(o: &EvalOutput, threshold: f64) -> bool {
    if o.error.is_some() {
        return true;
    }
    resolved_output_score(o).is_some_and(|s| s < threshold)
}

fn format_scores_inline(scores: &BTreeMap<String, f64>) -> String {
    if scores.is_empty() {
        return "-".into();
    }
    scores
        .iter()
        .map(|(k, v)| format!("{k}={}", num(*v)))
        .collect::<Vec<_>>()
        .join(", ")
}

fn truncate_single_line(s: &str, max_chars: usize) -> String {
    let cleaned = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if cleaned.chars().count() <= max_chars {
        cleaned
    } else {
        let cut: String = cleaned.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{cut}…")
    }
}

fn format_output_preview(o: &EvalOutput) -> String {
    if let Some(err) = &o.error {
        return format!("ERR: {}", truncate_single_line(err, 72));
    }
    if let Some(text) = o.output.as_deref().filter(|s| !s.trim().is_empty()) {
        return truncate_single_line(text, 80);
    }
    if let Some(tr) = &o.trajectory {
        if let Some(err) = &tr.error {
            return format!("ERR: {}", truncate_single_line(err, 72));
        }
        for msg in tr.messages.iter().rev() {
            if msg.get("role").and_then(Value::as_str) == Some("assistant") {
                if let Some(c) = msg.get("content").and_then(Value::as_str) {
                    if !c.trim().is_empty() {
                        return truncate_single_line(c, 80);
                    }
                }
            }
        }
    }
    "-".into()
}

fn format_trajectory_col(o: &EvalOutput) -> String {
    let Some(tr) = &o.trajectory else {
        return "-".into();
    };
    if tr.finish_reason.is_empty() {
        format!("{}t", tr.turns)
    } else {
        format!("{}t ({})", tr.turns, tr.finish_reason)
    }
}

fn print_outputs_table(out: &Out, outputs: &[EvalOutput]) {
    out.table(
        &[
            "task",
            "model",
            "sample",
            "score",
            "scores",
            "turns",
            "output / error",
        ],
        outputs
            .iter()
            .map(|o| {
                vec![
                    o.task_id.clone(),
                    o.model.clone(),
                    o.sample_index.to_string(),
                    resolved_output_score(o)
                        .map(num)
                        .unwrap_or_else(|| "-".into()),
                    format_scores_inline(&o.scores),
                    format_trajectory_col(o),
                    format_output_preview(o),
                ]
            })
            .collect(),
    );
}

pub async fn eval(ctx: &Ctx, top: EvalTop) -> CliResult {
    match top.action {
        None => create_eval(ctx, top.run).await,
        Some(cmd) => evals(ctx, cmd.into()).await,
    }
}

pub async fn evals(ctx: &Ctx, cmd: EvalsCmd) -> CliResult {
    let out = &ctx.out;
    match cmd {
        EvalsCmd::Create(a) => create_eval(ctx, *a).await,
        EvalsCmd::Plan(a) => create_eval(ctx, (*a).into()).await,
        EvalsCmd::View { id, open } => {
            let c = ctx.client().await?;
            crate::commands::ui::view_eval(ctx, &c, &id, &open).await
        }
        EvalsCmd::Get { id, by_scorer } => {
            let c = ctx.client().await?;
            let id = resolve_eval(&c, out, &id).await?;
            let ev = c.evals().get(&id).await?;
            print_summary(out, &ev);
            if by_scorer {
                let outputs = c.evals().outputs_all(&id, None).await?;
                let (scorers, means) = compute_by_scorer(&outputs, &ev.models);
                print_by_scorer(out, &ev.models, &scorers, &means);
                return out.done(&json!({ "eval": ev, "by_scorer": means }));
            }
            out.done(&ev)
        }
        EvalsCmd::List {
            status,
            search,
            page: p,
        } => {
            let c = ctx.client().await?;
            let filter = EvalFilter {
                status: status.iter().map(|s| s.as_str().into()).collect(),
                search,
            };
            let res = c.evals().list(&filter, &page(&p)).await?;
            out.table(
                &["id", "name", "status", "models", "cost", "created"],
                res.data
                    .iter()
                    .map(|e| {
                        vec![
                            e.id.clone(),
                            e.name.clone(),
                            e.status.to_string(),
                            e.models.join(","),
                            usd(e.total_cost_usd),
                            when(&e.created_at),
                        ]
                    })
                    .collect(),
            );
            out.done(&res)
        }
        EvalsCmd::Wait { id, timeout } => {
            let c = ctx.client().await?;
            let id = resolve_eval(&c, out, &id).await?;
            let ev = wait_eval(ctx, &c, &id, timeout).await?;
            print_summary(out, &ev);
            check_gate(out, &ev)
        }
        EvalsCmd::Results { id, model, page: p } => {
            let c = ctx.client().await?;
            let id = resolve_eval(&c, out, &id).await?;
            let res = c.evals().results(&id, model.as_deref(), &page(&p)).await?;
            out.table(
                &["task", "model", "score", "passed"],
                res.data
                    .iter()
                    .map(|r| {
                        vec![
                            r.task_id.clone(),
                            r.model.clone(),
                            num(r.score),
                            r.passed.to_string(),
                        ]
                    })
                    .collect(),
            );
            out.done(&res)
        }
        EvalsCmd::Outputs {
            id,
            model,
            failed_only,
            page: p,
        } => {
            let c = ctx.client().await?;
            let id = resolve_eval(&c, out, &id).await?;
            let res = if !failed_only {
                c.evals()
                    .outputs(&id, model.as_deref(), None, &page(&p))
                    .await?
            } else {
                let ev = c.evals().get(&id).await?;
                let target = p.limit.unwrap_or(50) as usize;
                let mut collected = Vec::new();
                let mut cursor = p.cursor.clone();
                let mut next_cursor = None;
                for _ in 0..100 {
                    let batch = c
                        .evals()
                        .outputs(
                            &id,
                            model.as_deref(),
                            None,
                            &ListParams {
                                limit: Some(100),
                                cursor: cursor.clone(),
                            },
                        )
                        .await?;
                    for item in batch.data {
                        if is_failed_output(&item, ev.pass_threshold) {
                            collected.push(item);
                            if collected.len() >= target {
                                break;
                            }
                        }
                    }
                    next_cursor = batch.next_cursor;
                    if collected.len() >= target || next_cursor.is_none() {
                        break;
                    }
                    cursor = next_cursor.clone();
                }
                Page {
                    data: collected,
                    next_cursor,
                }
            };
            print_outputs_table(out, &res.data);
            out.done(&res)
        }
        EvalsCmd::Failures {
            id,
            model,
            threshold,
            page: p,
        } => {
            let threshold = in_range(threshold, "--threshold", 0.0, 1.0)?;
            let c = ctx.client().await?;
            let id = resolve_eval(&c, out, &id).await?;
            let res = c
                .evals()
                .failures(&id, model.as_deref(), threshold, &page(&p))
                .await?;
            out.table(
                &["task", "model", "score", "judge"],
                res.data
                    .iter()
                    .map(|r| {
                        vec![
                            r.task_id.clone(),
                            r.model.clone(),
                            num(r.score),
                            opt(&r.judge_model),
                        ]
                    })
                    .collect(),
            );
            out.done(&res)
        }
        EvalsCmd::Cancel { id } => {
            let c = ctx.client().await?;
            let id = resolve_eval(&c, out, &id).await?;
            let ev = c.evals().cancel(&id).await?;
            out.line(format!("✓ Eval {} is {}", ev.id, ev.status));
            out.done(&ev)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rubric_files_refuse_a_misspelled_field() {
        let dir = std::env::var_os("TMPDIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = dir.join(format!("grad-rubric-{}.yaml", std::process::id()));
        std::fs::write(&path, "- {name: a, kind: regex, pattern: x, flag: i}\n").unwrap();
        let e = load_rubric(&path).unwrap_err();
        std::fs::remove_file(&path).unwrap();
        assert!(
            e.message
                .ends_with("unknown rubric field '0.flag' (did you mean '0.flags'?)"),
            "{}",
            e.message
        );
    }

    #[test]
    fn step_summary_escapes_markdown_pipes_backticks_and_newlines() {
        let ev: EvalRun = serde_json::from_value(json!({
            "id": "ev_1",
            "name": "eval`name\ninject",
            "status": "completed",
            "models": ["a|b\nc`d"],
            "summary": [{
                "model": "a|b\nc`d",
                "overall": 0.75,
                "ci_low": 0.65,
                "ci_high": 0.85,
                "tasks": 40,
                "errors": 0,
                "pass_at_k": {}
            }]
        }))
        .unwrap();
        let gate: EvalGateResult = serde_json::from_value(json!({
            "max_drop": 0.02,
            "rule": "significant",
            "passed": true,
            "regressed": [],
            "paired_tasks": 40,
            "min_detectable_drop": 0.03
        }))
        .unwrap();
        let md = format_step_summary(&ev, &gate);
        assert!(
            md.starts_with("### Eval `eval'name inject` (ev_1)\n"),
            "{md}"
        );
        assert!(!md.contains("a|b"), "{md}");
        assert!(md.contains(r"| a\|b c'd |"), "{md}");
    }

    #[test]
    fn by_scorer_and_failed_outputs_aggregate_and_filter_cleanly() {
        let outputs: Vec<EvalOutput> = serde_json::from_value(json!([
            {
                "id": "out_1",
                "eval_id": "eval_1",
                "task_index": 0,
                "task_id": "t1",
                "model": "m1",
                "sample_index": 0,
                "output": "answer one",
                "score": 1.0,
                "scores": {"correct": 1.0, "format": 1.0}
            },
            {
                "id": "out_2",
                "eval_id": "eval_1",
                "task_index": 1,
                "task_id": "t2",
                "model": "m1",
                "sample_index": 0,
                "output": null,
                "score": 0.0,
                "scores": {"correct": 0.0, "format": 0.5},
                "trajectory": {
                    "turns": 3,
                    "finish_reason": "stop",
                    "messages": [{"role": "assistant", "content": "final env reply"}]
                }
            },
            {
                "id": "out_3",
                "eval_id": "eval_1",
                "task_index": 0,
                "task_id": "t1",
                "model": "m2",
                "sample_index": 0,
                "error": "timeout",
                "scores": {}
            }
        ]))
        .unwrap();

        let (scorers, means) = compute_by_scorer(&outputs, &["m1".into(), "m2".into()]);
        assert_eq!(scorers, vec!["correct", "format"]);
        assert!((means["m1"]["correct"] - 0.5).abs() < 1e-9);
        assert!((means["m1"]["format"] - 0.75).abs() < 1e-9);
        assert!(means["m2"].is_empty());

        assert!(!is_failed_output(&outputs[0], 0.5));
        assert!(is_failed_output(&outputs[1], 0.5));
        assert!(is_failed_output(&outputs[2], 0.5));
        assert_eq!(format_output_preview(&outputs[1]), "final env reply");
        assert_eq!(format_output_preview(&outputs[2]), "ERR: timeout");
        assert_eq!(format_trajectory_col(&outputs[1]), "3t (stop)");
    }

    #[test]
    fn validate_env_spec_gives_actionable_hints_for_dirs_and_bad_refs() {
        let tmp = std::env::temp_dir().join(format!("grad-eval-envspec-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let err = validate_env_spec(&tmp.to_string_lossy()).unwrap_err();
        assert!(err.message.contains("directory"), "{}", err.message);
        assert!(
            err.hint
                .as_deref()
                .unwrap_or("")
                .contains("grad envs verify"),
            "{:?}",
            err.hint
        );
        let _ = std::fs::remove_dir_all(&tmp);

        let err2 = validate_env_spec("my-env@v1").unwrap_err();
        assert!(err2.message.contains("module:attr"), "{}", err2.message);
        assert!(
            err2.hint
                .as_deref()
                .unwrap_or("")
                .contains("grad envs pull"),
            "{:?}",
            err2.hint
        );

        assert!(validate_env_spec("agent/env.py:env").is_ok());
        assert!(validate_env_spec("pkg.mod:build_env").is_ok());
    }
}
