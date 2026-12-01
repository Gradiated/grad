//! `grad envs`: scaffold, push, manage, verify, shell and import Harbor & sandbox environments.

use grad_sdk::{Environment, EnvironmentFilter, EnvironmentFormat};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use super::envs_scaffold;
use super::envs_shell;
use super::envs_verify::{
    download_registered_env, resolve_sandboxd_config, validate_directory_native,
    verify_tasks_remote, ParsedTask, SandboxdHttpClient, StructuralTaskSummary, TempEnvDir,
};
use super::{more_hint, page, Ctx};
use crate::cli::{
    EnvDeleteArgs, EnvGetArgs, EnvImportCmd, EnvImportHarborArgs, EnvListArgs, EnvPushArgs,
    EnvVerifyArgs, EnvsCmd,
};
use crate::output::{bytes, when, CliError, CliResult, Out, EXIT_ERROR};

pub async fn envs(ctx: &Ctx, cmd: EnvsCmd) -> CliResult {
    match cmd {
        EnvsCmd::Init(a) => envs_scaffold::init(ctx, a),
        EnvsCmd::FromGit(a) => envs_scaffold::from_git(ctx, a),
        EnvsCmd::Push(a) => push(ctx, a).await,
        EnvsCmd::List(a) => list(ctx, a).await,
        EnvsCmd::Get(a) => get_env(ctx, a).await,
        EnvsCmd::Delete(a) => delete_env(ctx, a).await,
        EnvsCmd::Verify(a) => verify(ctx, a).await,
        EnvsCmd::Shell(a) => envs_shell::shell(ctx, a).await,
        EnvsCmd::Import { action } => match action {
            EnvImportCmd::Harbor(a) => import_harbor(ctx, a).await,
        },
    }
}

pub(crate) fn validate_slug(name: &str) -> CliResult<()> {
    let ok = !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-'));
    if !ok {
        return Err(CliError::usage(format!(
            "invalid environment name '{}': use 1-64 lowercase letters, digits, '.', '_' or '-', starting with a letter or digit",
            name
        )));
    }
    Ok(())
}

pub(crate) fn slug_from_source(source: &str) -> String {
    let tail = source
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or(source)
        .rsplit(':')
        .next()
        .unwrap_or(source)
        .trim_end_matches(".git");
    let mut slug = String::new();
    for ch in tail.chars() {
        let c = ch.to_ascii_lowercase();
        if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
            slug.push(c);
        } else if !slug.ends_with('-') {
            slug.push('-');
        }
    }
    let trimmed: String = slug
        .trim_matches(|c: char| matches!(c, '-' | '.' | '_'))
        .chars()
        .take(64)
        .collect();
    if trimmed.is_empty() {
        "harbor-env".into()
    } else {
        trimmed
    }
}

pub(crate) fn write_file(path: &Path, content: &str, executable: bool) -> CliResult<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| {
            CliError::new(
                EXIT_ERROR,
                "io_error",
                format!("{}: {}", parent.display(), e),
            )
        })?;
    }
    std::fs::write(path, content)
        .map_err(|e| CliError::new(EXIT_ERROR, "io_error", format!("{}: {}", path.display(), e)))?;
    #[cfg(unix)]
    if executable {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).map_err(|e| {
            CliError::new(EXIT_ERROR, "io_error", format!("{}: {}", path.display(), e))
        })?;
    }
    #[cfg(not(unix))]
    let _ = executable;
    Ok(())
}

async fn push(ctx: &Ctx, a: EnvPushArgs) -> CliResult {
    validate_slug(&a.name)?;
    let path: PathBuf = a.path;
    let format = match a.format.as_deref() {
        Some("harbor") => Some(EnvironmentFormat::Harbor),
        Some("sandbox") => Some(EnvironmentFormat::Sandbox),
        Some(other) => {
            return Err(CliError::usage(format!(
                "invalid --format '{}' (expected harbor or sandbox)",
                other
            )))
        }
        None => None,
    };

    let c = ctx.client().await?;
    let created = c
        .environments()
        .push(&path, &a.name, a.version, format, None)
        .await?;

    print_environment(&ctx.out, &created);
    ctx.out.note(format!(
        "eval: grad evals create --environment {}@{} --models <MODEL>",
        created.name, created.version
    ));
    ctx.out.done(&created)
}

async fn list(ctx: &Ctx, a: EnvListArgs) -> CliResult {
    let c = ctx.client().await?;
    let filter = EnvironmentFilter {
        name: a.name,
        q: a.q,
    };
    let p = c.environments().list(&filter, &page(&a.page)).await?;
    if !ctx.out.json {
        if p.data.is_empty() {
            ctx.out.line("No environments registered.");
            ctx.out.note(
                "create one: grad envs init my-task && grad envs push ./my-task --name my-task",
            );
        } else {
            let rows: Vec<Vec<String>> = p
                .data
                .iter()
                .map(|e| {
                    vec![
                        format!("{}@{}", e.name, e.version),
                        e.id.clone(),
                        e.format.as_str().to_string(),
                        e.task_count.to_string(),
                        if e.requires_compose { "yes" } else { "no" }.into(),
                        bytes(e.bundle_bytes),
                        when(&e.created_at),
                    ]
                })
                .collect();
            ctx.out.table(
                &[
                    "ENVIRONMENT",
                    "ID",
                    "FORMAT",
                    "TASKS",
                    "COMPOSE",
                    "SIZE",
                    "CREATED",
                ],
                rows,
            );
            more_hint(
                &ctx.out,
                "/v1/environments",
                &a.page,
                p.data.len(),
                p.next_cursor.as_deref(),
            )?;
        }
    }
    ctx.out.done(&p)
}

async fn get_env(ctx: &Ctx, a: EnvGetArgs) -> CliResult {
    let c = ctx.client().await?;
    let env = c
        .environments()
        .get(&a.reference, a.include_bundle_url)
        .await?;
    if !ctx.out.json {
        print_environment(&ctx.out, &env);
        if !env.tasks_meta.is_empty() {
            ctx.out.line("");
            let rows: Vec<Vec<String>> = env
                .tasks_meta
                .iter()
                .map(|t| {
                    vec![
                        t.name.clone(),
                        format!("{}s", t.timeout_s as i64),
                        format!("{}", t.cpus),
                        format!("{} MB", t.memory_mb),
                        if t.requires_compose { "yes" } else { "no" }.into(),
                    ]
                })
                .collect();
            ctx.out
                .table(&["TASK", "TIMEOUT", "CPUS", "MEMORY", "COMPOSE"], rows);
        }
    }
    ctx.out.done(&env)
}

async fn delete_env(ctx: &Ctx, a: EnvDeleteArgs) -> CliResult {
    let c = ctx.client().await?;
    let res = c.environments().delete(&a.reference).await?;
    ctx.out.line(format!("Deleted environment {}", res.id));
    ctx.out.done(&res)
}

fn print_environment(out: &Out, e: &Environment) {
    out.line(format!("{}@{}", e.name, e.version));
    let mut fields = vec![
        ("id", e.id.clone()),
        ("format", e.format.as_str().to_string()),
        ("tasks", e.task_count.to_string()),
        (
            "compose",
            if e.requires_compose { "yes" } else { "no" }.to_string(),
        ),
        ("size", bytes(e.bundle_bytes)),
        ("sha256", e.bundle_sha256.clone()),
        ("created", when(&e.created_at)),
    ];
    if let Some(url) = &e.bundle_url {
        fields.push(("bundle_url", url.clone()));
    }
    out.kv(&fields);
}

fn python_bin() -> String {
    std::env::var("GRAD_PYTHON").unwrap_or_else(|_| "python3".into())
}

fn probe_python_sdk(python: &str) -> CliResult<()> {
    let check = Command::new(python)
        .args(["-c", "import grad.cli"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|e| {
            CliError::new(
                EXIT_ERROR,
                "python_sdk_unavailable",
                format!("Failed to launch '{}': {}", python, e),
            )
            .hint("Install the Python SDK (`pip install grad-sdk`) or set GRAD_PYTHON.")
        })?;
    if !check.success() {
        return Err(CliError::new(
            EXIT_ERROR,
            "python_sdk_unavailable",
            format!("Python SDK `grad` is not importable by '{}'", python),
        )
        .hint("Install the Python SDK (`pip install grad-sdk`) or set GRAD_PYTHON, or pass `--remote` to verify via grad-sandboxd without Python."));
    }
    Ok(())
}

fn run_python_envs(
    ctx: &Ctx,
    args: &[String],
    extra_env: &[(&str, String)],
    failure_code: &str,
) -> CliResult {
    let python = python_bin();
    probe_python_sdk(&python)?;

    let mut cmd = Command::new(&python);
    cmd.args(["-m", "grad.cli", "envs"]).args(args);
    if let Ok(c) = ctx.client_sync() {
        cmd.env("GRADIATED_BASE_URL", c.base_url());
        if let Some(key) = &c.resolved_config().api_key {
            cmd.env("GRADIATED_API_KEY", key);
        }
    }
    for (k, v) in extra_env {
        cmd.env(k, v);
    }

    if ctx.out.json {
        let out = cmd.output().map_err(|e| {
            CliError::new(
                EXIT_ERROR,
                "python_sdk_unavailable",
                format!("Failed to launch '{}': {}", python, e),
            )
        })?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let parsed = serde_json::from_str::<Value>(stdout.trim()).ok();

        if out.status.success() {
            if let Some(val) = parsed {
                return ctx.out.done(&val);
            }
            return ctx.out.done(&json!({ "ok": true }));
        }

        let code = out.status.code().unwrap_or(EXIT_ERROR);
        let msg = parsed
            .as_ref()
            .and_then(|v| v.get("error").and_then(|e| e.as_str()).map(str::to_string))
            .filter(|s| !s.is_empty())
            .or_else(|| {
                let s = stderr.trim();
                if s.is_empty() {
                    None
                } else {
                    Some(s.to_string())
                }
            })
            .unwrap_or_else(|| {
                format!(
                    "`{} -m grad.cli envs {}` exited with status {}",
                    python,
                    args.first().map(String::as_str).unwrap_or(""),
                    code
                )
            });
        let mut err = CliError::new(code, failure_code, msg);
        err.data = parsed;
        return Err(err);
    }

    let status = cmd.status().map_err(|e| {
        CliError::new(
            EXIT_ERROR,
            "python_sdk_unavailable",
            format!("Failed to launch '{}': {}", python, e),
        )
    })?;
    if !status.success() {
        let code = status.code().unwrap_or(EXIT_ERROR);
        return Err(CliError::new(
            code,
            failure_code,
            format!(
                "`{} -m grad.cli envs {}` exited with status {}",
                python,
                args.first().map(String::as_str).unwrap_or(""),
                code
            ),
        ));
    }
    Ok(())
}

fn filter_tasks(tasks: Vec<ParsedTask>, task_filter: Option<&str>) -> CliResult<Vec<ParsedTask>> {
    let Some(name) = task_filter else {
        return Ok(tasks);
    };
    let filtered: Vec<ParsedTask> = tasks.into_iter().filter(|t| t.name == name).collect();
    if filtered.is_empty() {
        return Err(CliError::usage(format!("task '{}' not found", name)));
    }
    Ok(filtered)
}

async fn verify(ctx: &Ctx, a: EnvVerifyArgs) -> CliResult {
    let run_exec = a.oracle || a.check_baseline;
    let is_remote = a.remote || a.provider.as_deref() == Some("remote") || a.sandbox_url.is_some();

    let local_path = Path::new(&a.path);
    let (_tmp_download, root): (Option<TempEnvDir>, PathBuf) = if local_path.exists() {
        (None, local_path.to_path_buf())
    } else if is_remote {
        let tmp = download_registered_env(ctx, &a.path).await?;
        let unwrapped = tmp.unwrapped_root();
        (Some(tmp), unwrapped)
    } else {
        return Err(CliError::usage(format!(
            "path '{}' does not exist (pass `--remote` to verify a registered environment ref)",
            a.path
        )));
    };

    // Always run pure-Rust structural validation first (zero Python needed).
    let (all_tasks, warnings) = validate_directory_native(&root)?;
    let tasks = filter_tasks(all_tasks, a.task.as_deref())?;

    if !ctx.out.json {
        for w in &warnings {
            eprintln!("warning: {}", w);
        }
    }

    if !run_exec {
        let summaries: Vec<StructuralTaskSummary> = tasks
            .iter()
            .map(|t| StructuralTaskSummary {
                name: t.name.clone(),
                path: t.path.display().to_string(),
                mode: t.mode.clone(),
                has_tests: t.has_tests,
                has_solution: t.has_solution,
            })
            .collect();
        if !ctx.out.json {
            for t in &summaries {
                ctx.out.line(format!(
                    "OK   {} (mode={}, tests={}, solution={})",
                    t.name,
                    t.mode,
                    if t.has_tests { "yes" } else { "no" },
                    if t.has_solution { "yes" } else { "no" },
                ));
            }
        }
        return ctx.out.done(&json!({
            "ok": true,
            "tasks": summaries,
            "warnings": warnings,
        }));
    }

    // Remote verification runs natively in Rust directly against `grad-sandboxd` v1 HTTP API.
    if is_remote {
        let (base_url, token) =
            resolve_sandboxd_config(ctx, a.sandbox_url.as_deref(), a.sandbox_token.as_deref())?;
        let client = SandboxdHttpClient::new(base_url, token)?;
        let results = verify_tasks_remote(&client, &tasks, a.oracle, a.check_baseline).await;
        let all_ok = results.iter().all(|r| r.passed);

        if !ctx.out.json {
            for r in &results {
                let status = if r.passed { "PASS" } else { "FAIL" };
                let baseline_note = match (r.baseline_reward, r.baseline_passed) {
                    (Some(br), Some(bp)) => {
                        format!(" baseline={:.3}({})", br, if bp { "ok" } else { "FAIL" })
                    }
                    _ => String::new(),
                };
                ctx.out.line(format!(
                    "{} {} reward={:.3}{} duration={:.1}s",
                    status, r.task_name, r.reward, baseline_note, r.duration_s
                ));
                if !r.passed {
                    if let Some(err) = &r.error {
                        eprintln!("  error: {}", err);
                    }
                    if !r.solve_output.trim().is_empty() {
                        eprintln!("  solve_output (exit={}):", r.solve_exit_code);
                        for line in r.solve_output.trim().lines() {
                            eprintln!("    {}", line);
                        }
                    }
                    if !r.verifier_output.trim().is_empty() {
                        eprintln!("  verifier_output (exit={}):", r.verifier_exit_code);
                        for line in r.verifier_output.trim().lines() {
                            eprintln!("    {}", line);
                        }
                    }
                }
            }
        }

        let payload = json!({
            "ok": all_ok,
            "provider": "remote",
            "warnings": warnings,
            "results": results,
        });
        if all_ok {
            return ctx.out.done(&payload);
        }
        let mut err = CliError::new(
            EXIT_ERROR,
            "oracle_failed",
            "one or more environment verification checks failed",
        );
        err.data = Some(payload);
        return Err(err);
    }

    // Local Docker verification delegates to Python SDK `grad.cli envs verify` with single-envelope JSON & no misleading hints.
    let mut args = vec!["verify".to_string(), root.to_string_lossy().into_owned()];
    if a.oracle {
        args.push("--oracle".into());
    }
    if a.check_baseline {
        args.push("--check-baseline".into());
    }
    if let Some(task) = a.task {
        args.push("--task".into());
        args.push(task);
    }
    if let Some(provider) = a.provider.as_deref() {
        if provider != "auto" {
            args.push("--provider".into());
            args.push(provider.into());
        }
    }
    let mut extra_env = Vec::new();
    if let Some(url) = a.sandbox_url {
        args.push("--sandbox-url".into());
        args.push(url.clone());
        extra_env.push(("GRAD_SANDBOX_URL", url));
    }
    if let Some(tok) = a.sandbox_token {
        extra_env.push(("GRAD_SANDBOX_TOKEN", tok));
    }
    if ctx.out.json {
        args.push("--json".into());
    }
    run_python_envs(ctx, &args, &extra_env, "oracle_failed")
}

async fn import_harbor(ctx: &Ctx, a: EnvImportHarborArgs) -> CliResult {
    let local_path = Path::new(&a.source);
    if a.push && local_path.exists() {
        let name = a.name.unwrap_or_else(|| slug_from_source(&a.source));
        return push(
            ctx,
            EnvPushArgs {
                path: local_path.to_path_buf(),
                name,
                version: None,
                format: Some("harbor".into()),
            },
        )
        .await;
    }

    let mut args = vec!["import-harbor".to_string(), a.source];
    if let Some(ds) = a.dataset.or(a.name) {
        args.push("--dataset".into());
        args.push(ds);
    }
    if a.push {
        args.push("--push".into());
    }
    if let Some(r) = a.ref_name {
        args.push("--ref".into());
        args.push(r);
    }
    if let Some(sub) = a.subdir {
        args.push("--subdir".into());
        args.push(sub);
    }
    if ctx.out.json {
        args.push("--json".into());
    }
    run_python_envs(ctx, &args, &[], "import_harbor_failed")
}
