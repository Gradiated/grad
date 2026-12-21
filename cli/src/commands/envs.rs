//! `grad envs`: scaffold, push, manage, verify, shell and import Harbor & sandbox environments.

use grad_sdk::{Environment, EnvironmentFilter, EnvironmentFormat};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use super::envs_scaffold;
use super::envs_shell;
use super::envs_verify::{
    download_registered_env, download_registered_env_to, validate_directory_native, ParsedTask,
    StructuralTaskSummary, TempEnvDir,
};
use super::{more_hint, page, Ctx};
use crate::cli::{
    EnvDeleteArgs, EnvGetArgs, EnvImportCmd, EnvImportHarborArgs, EnvListArgs, EnvPullArgs,
    EnvPushArgs, EnvVerifyArgs, EnvsCmd,
};
use crate::output::{bytes, when, CliError, CliResult, Out, EXIT_ERROR};

pub async fn envs(ctx: &Ctx, cmd: EnvsCmd) -> CliResult {
    match cmd {
        EnvsCmd::Init(a) => envs_scaffold::init(ctx, a),
        EnvsCmd::FromGit(a) => envs_scaffold::from_git(ctx, a),
        EnvsCmd::Push(a) => push(ctx, a).await,
        EnvsCmd::Pull(a) => pull(ctx, a).await,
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
        "pull & verify locally: grad envs pull {}@{} && grad envs verify ./{} --oracle",
        created.name, created.version, created.name
    ));
    ctx.out.done(&created)
}

async fn pull(ctx: &Ctx, a: EnvPullArgs) -> CliResult {
    if a.reference.starts_with("grad/") || a.reference.starts_with("openfrontier/") {
        return super::library::pull(
            ctx,
            super::library::Resource::Environment,
            crate::cli::LibraryPull {
                name: a.reference,
                out: a.out,
                library: a.library,
            },
        );
    }
    if a.library.source.is_some() {
        return Err(CliError::usage(
            "Use --source with a public openfrontier/NAME environment.",
        ));
    }
    let default_name = a
        .reference
        .split('@')
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("environment");
    let dest = a.out.unwrap_or_else(|| PathBuf::from(default_name));
    let env = download_registered_env_to(ctx, &a.reference, &dest).await?;
    ctx.out.line(format!(
        "Pulled {}@{} to {}",
        env.name,
        env.version,
        dest.display()
    ));
    ctx.out.note(format!(
        "verify locally: grad envs verify {} --oracle",
        dest.display()
    ));
    ctx.out.done(&json!({
        "id": env.id,
        "name": env.name,
        "version": env.version,
        "format": env.format.as_str(),
        "path": dest.display().to_string(),
        "sha256": env.bundle_sha256,
    }))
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

pub(super) fn python_bin() -> String {
    std::env::var("GRAD_PYTHON").unwrap_or_else(|_| "python3".into())
}

fn probe_python_sdk(python: &str, min_policy: u8) -> CliResult<()> {
    let probe = if min_policy > 0 {
        "import grad.cli, grad, sys
version = getattr(getattr(grad, 'DockerProvider', None), 'compose_env_filter_version', None)
sys.exit(0 if isinstance(version, int) and version >= int(sys.argv[1]) else 42)"
    } else {
        "import grad.cli"
    };
    let check = Command::new(python)
        .args(["-c", probe, &min_policy.to_string()])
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
    if min_policy > 0 && check.code() == Some(42) {
        return Err(CliError::usage(format!(
            "This task needs Compose environment policy v{min_policy} or newer. Set GRAD_PYTHON to an updated Grad SDK or rename the affected [environment.env] keys."
        )));
    }
    if !check.success() {
        return Err(CliError::new(
            EXIT_ERROR,
            "python_sdk_unavailable",
            format!("Python SDK `grad` is not importable by '{}'", python),
        )
        .hint("Install the Python SDK (`pip install grad-sdk`) or set GRAD_PYTHON."));
    }
    Ok(())
}

fn run_python_envs(ctx: &Ctx, args: &[String], min_policy: u8, failure_code: &str) -> CliResult {
    let python = python_bin();
    probe_python_sdk(&python, min_policy)?;

    let mut cmd = Command::new(&python);
    cmd.args(["-m", "grad.cli", "envs"]).args(args);
    if let Ok(c) = ctx.client_sync() {
        cmd.env("GRADIATED_BASE_URL", c.base_url());
        if let Some(key) = c.current_token() {
            cmd.env("GRADIATED_API_KEY", key);
        }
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

pub(super) fn named_task<'a>(tasks: &'a [ParsedTask], name: &str) -> CliResult<&'a ParsedTask> {
    let mut matches = tasks.iter().filter(|task| task.name == name);
    let Some(task) = matches.next() else {
        let available: Vec<_> = tasks.iter().map(|t| t.name.as_str()).collect();
        return Err(CliError::usage(format!(
            "task '{name}' not found (available: {})",
            available.join(", ")
        )));
    };
    if matches.next().is_some() {
        return Err(CliError::usage(format!(
            "Ambiguous Harbor task name: {name}. Pass the task directory directly."
        )));
    }
    Ok(task)
}

async fn verify(ctx: &Ctx, a: EnvVerifyArgs) -> CliResult {
    let run_exec = a.oracle || a.check_baseline;

    let local_path = Path::new(&a.path);
    let (download, root): (Option<TempEnvDir>, PathBuf) = if local_path.exists() {
        (None, local_path.to_path_buf())
    } else if a.path.contains('@') || a.path.starts_with("env_") {
        let tmp = download_registered_env(ctx, &a.path).await?;
        let unwrapped = tmp.unwrapped_root();
        (Some(tmp), unwrapped)
    } else {
        return Err(CliError::usage(format!("path '{}' does not exist", a.path)));
    };

    // Report paths as they appear after "envs pull", including a single
    // wrapper directory that unwrapped_root skips for execution.
    let display = |message: String| {
        let Some(tmp) = &download else { return message };
        let prefix = tmp.path.to_string_lossy();
        let Some((before, rest)) = message.split_once(prefix.as_ref()) else {
            return message;
        };
        let (path, after) = rest.split_at(rest.find(':').unwrap_or(rest.len()));
        let path = path.replace(std::path::MAIN_SEPARATOR, "/");
        format!("{before}{}{path}{after}", a.path)
    };

    let (all_tasks, warnings) = validate_directory_native(&root).map_err(|mut err| {
        err.message = display(err.message);
        err
    })?;
    let warnings: Vec<_> = warnings.into_iter().map(display).collect();
    let selected = a
        .task
        .as_deref()
        .map(|name| named_task(&all_tasks, name))
        .transpose()?;
    let tasks = selected.map(std::slice::from_ref).unwrap_or(&all_tasks);

    if !ctx.out.json {
        for w in &warnings {
            eprintln!("warning: {}", w);
        }
    }

    let mut min_policy = 0;
    let mut failures = Vec::new();
    let mut summaries = Vec::new();
    for task in tasks {
        let error = match task.compose_env_policy() {
            Ok(minimum) => {
                min_policy = min_policy.max(minimum);
                None
            }
            Err(err) => {
                let message = format!(
                    "{}: {}",
                    display(task.path.join("task.toml").display().to_string()),
                    err.message
                );
                failures.push(message.clone());
                Some(message)
            }
        };
        if !run_exec && !ctx.out.json {
            if let Some(message) = &error {
                ctx.out.line(format!("FAIL {message}"));
            } else {
                ctx.out.line(format!(
                    "OK   {} (mode={}, tests={}, solution={})",
                    task.name,
                    task.mode,
                    if task.has_tests { "yes" } else { "no" },
                    if task.has_solution { "yes" } else { "no" },
                ));
            }
        }
        summaries.push(StructuralTaskSummary {
            name: task.name.clone(),
            path: display(task.path.display().to_string()),
            mode: task.mode.clone(),
            has_tests: task.has_tests,
            has_solution: task.has_solution,
            error,
        });
    }
    if !failures.is_empty() {
        let mut err = CliError::usage(if run_exec || ctx.out.json {
            failures.join("\n")
        } else {
            format!(
                "Compose settings failed verification in {} task(s).",
                failures.len()
            )
        });
        err.data = Some(json!({"tasks": summaries, "warnings": warnings}));
        return Err(err);
    }
    if !run_exec {
        return ctx.out.done(&json!({
            "ok": true,
            "tasks": summaries,
            "warnings": warnings,
        }));
    }

    // Local Docker verification delegates to Python SDK `grad.cli envs verify` with single-envelope JSON & no misleading hints.
    // Select once by CLI ID. Python can format typed TOML names differently.
    let target = if let Some(task) = selected {
        task.path.canonicalize()?
    } else {
        root
    };
    let path = target
        .into_os_string()
        .into_string()
        .map_err(|_| CliError::usage("Use UTF-8 task paths"))?;
    let mut args = vec!["verify".to_string(), path];
    if a.oracle {
        args.push("--oracle".into());
    }
    if a.check_baseline {
        args.push("--check-baseline".into());
    }
    if ctx.out.json {
        args.push("--json".into());
    }
    run_python_envs(ctx, &args, min_policy, "oracle_failed")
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
    run_python_envs(ctx, &args, 0, "import_harbor_failed")
}
