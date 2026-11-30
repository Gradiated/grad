//! `grad eval` and its subcommands.

use grad_sdk::{
    CreateOptions, EvalBaselineRef, EvalFilter, EvalGateInput, EvalGateResult, EvalGateRule,
    EvalRubricItem, EvalRubricItemKind, EvalRun, EvalStatus, PlanEvalRequest, PlanEvalResponse,
    WaitOptions,
};
use serde_json::{json, Value};
use std::io::Write;
use std::path::Path;
use std::time::Duration;

use super::{in_range, on_interrupt, page, resolve_eval, Ctx};
use crate::cli::{EvalCmd, EvalRunArgs, EvalTop};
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
    Ok(PlanEvalRequest {
        name: a.name.clone(),
        models,
        baseline: a.baseline.clone(),
        baseline_eval,
        gate,
        dataset: a
            .dataset
            .clone()
            .ok_or_else(|| CliError::usage("--dataset is required"))?,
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
        "stopped waiting; eval {} keeps running (`grad eval status {}`)",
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
    if a.dry_run || a.rubric.is_some() || a.pass_threshold.is_some() {
        return Err(CliError::usage(
            "--env runs an agent eval: its rubric is the environment's (no --rubric, --pass-threshold or --dry-run)",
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

/// `grad eval --env`: the environment is Python, so the Python SDK's runner runs it here
/// (`${GRAD_PYTHON:-python3} -m grad.cli env-eval ...`) with this CLI's credentials; its exit code
/// (0, 8 regressed, 9 too many failed rollouts) is this command's.
fn env_eval(ctx: &Ctx, a: &EvalRunArgs) -> CliResult {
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
    std::process::exit(code);
}

pub async fn eval(ctx: &Ctx, top: EvalTop) -> CliResult {
    let out = &ctx.out;
    match top.action {
        None if top.run.env.is_some() => env_eval(ctx, &top.run),
        None => {
            let a = top.run;
            let c = ctx.client().await?;
            let baseline_eval = match &a.baseline_eval {
                Some(raw) => Some(resolve_baseline_eval(&c, raw).await?),
                None => None,
            };
            let req = build_request(&a, baseline_eval)?;
            if a.dry_run {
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
                out.line(format!("  Check it with: grad eval status {}", ev.id));
                return out.done(&ev);
            }
            out.note(format!("Eval {} queued; waiting for results", ev.id));
            let ev = wait_eval(ctx, &c, &ev.id, a.timeout).await?;
            print_summary(out, &ev);
            check_gate(out, &ev)
        }
        Some(cmd) => {
            let c = ctx.client().await?;
            match cmd {
                EvalCmd::Plan(a) => {
                    if a.env.is_some() {
                        return Err(CliError::usage(
                            "--env runs an agent eval locally and cannot be used with `grad eval plan`",
                        ));
                    }
                    let baseline_eval = match &a.baseline_eval {
                        Some(raw) => Some(resolve_baseline_eval(&c, raw).await?),
                        None => None,
                    };
                    let plan = c.evals().plan(&build_request(&a, baseline_eval)?).await?;
                    print_plan(out, &plan);
                    out.done(&plan)
                }
                EvalCmd::Status { id } => {
                    let id = resolve_eval(&c, out, &id).await?;
                    let ev = c.evals().get(&id).await?;
                    print_summary(out, &ev);
                    out.done(&ev)
                }
                EvalCmd::List {
                    status,
                    search,
                    page: p,
                } => {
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
                EvalCmd::Wait { id, timeout } => {
                    let id = resolve_eval(&c, out, &id).await?;
                    let ev = wait_eval(ctx, &c, &id, timeout).await?;
                    print_summary(out, &ev);
                    check_gate(out, &ev)
                }
                EvalCmd::Results { id, model, page: p } => {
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
                EvalCmd::Failures {
                    id,
                    model,
                    threshold,
                    page: p,
                } => {
                    let threshold = in_range(threshold, "--threshold", 0.0, 1.0)?;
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
                EvalCmd::Cancel { id } => {
                    let id = resolve_eval(&c, out, &id).await?;
                    let ev = c.evals().cancel(&id).await?;
                    out.line(format!("✓ Eval {} is {}", ev.id, ev.status));
                    out.done(&ev)
                }
            }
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
}
