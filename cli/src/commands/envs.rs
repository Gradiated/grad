//! `grad envs`: scaffold, push, manage, verify and import Harbor & sandbox environments.

use base64::Engine as _;
use grad_sdk::{
    pack_environment_dir, CreateEnvironmentRequest, Environment, EnvironmentFilter,
    EnvironmentFormat,
};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::Command;

use super::{more_hint, page, Ctx};
use crate::cli::{
    EnvDeleteArgs, EnvGetArgs, EnvImportCmd, EnvImportHarborArgs, EnvInitArgs, EnvListArgs,
    EnvPushArgs, EnvVerifyArgs, EnvsCmd,
};
use crate::output::{bytes, when, CliError, CliResult, Out, EXIT_ERROR};

pub async fn envs(ctx: &Ctx, cmd: EnvsCmd) -> CliResult {
    match cmd {
        EnvsCmd::Init(a) => init(ctx, a),
        EnvsCmd::Push(a) => push(ctx, a).await,
        EnvsCmd::List(a) => list(ctx, a).await,
        EnvsCmd::Get(a) => get_env(ctx, a).await,
        EnvsCmd::Delete(a) => delete_env(ctx, a).await,
        EnvsCmd::Verify(a) => verify(ctx, a).await,
        EnvsCmd::Import { action } => match action {
            EnvImportCmd::Harbor(a) => import_harbor(ctx, a).await,
        },
    }
}

fn validate_slug(name: &str) -> CliResult<()> {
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

fn slug_from_source(source: &str) -> String {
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

fn write_file(path: &Path, content: &str, executable: bool) -> CliResult<()> {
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

fn init(ctx: &Ctx, a: EnvInitArgs) -> CliResult {
    validate_slug(&a.name)?;
    let task_dir = a.dir.join(&a.name);
    if task_dir.exists() {
        return Err(CliError::usage(format!(
            "directory '{}' already exists",
            task_dir.display()
        )));
    }

    let task_toml = format!(
        "[metadata]\nname = \"{}\"\n\n[agent]\ntimeout_sec = 600\n\n[verifier]\ntimeout_sec = 300\n\n[environment]\ncpus = 2\nmemory_mb = 2048\nallow_internet = false\n",
        a.name
    );
    let instruction_md = format!(
        "# {}\n\nImplement the required solution in `/workspace/app.py` so that `solve()` returns `42`.\n",
        a.name
    );
    let dockerfile = "FROM python:3.12-slim\nWORKDIR /workspace\nRUN printf 'def solve():\\n    return 0\\n' > /workspace/app.py\n";
    let compose_yaml = "services:\n  main:\n    build: .\n    command: [\"sleep\", \"infinity\"]\n    working_dir: /workspace\n";
    let solve_sh = "#!/usr/bin/env bash\nset -euo pipefail\nprintf 'def solve():\\n    return 42\\n' > /workspace/app.py\n";
    let test_sh = "#!/usr/bin/env bash\nset -euo pipefail\nmkdir -p /logs/verifier\nif python3 -c 'import sys; sys.path.insert(0, \"/workspace\"); import app; assert app.solve() == 42'; then\n  printf '{\"reward\": 1.0}\\n' > /logs/verifier/reward.json\nelse\n  printf '{\"reward\": 0.0}\\n' > /logs/verifier/reward.json\n  exit 1\nfi\n";

    write_file(&task_dir.join("task.toml"), &task_toml, false)?;
    write_file(&task_dir.join("instruction.md"), &instruction_md, false)?;
    write_file(&task_dir.join("environment/Dockerfile"), dockerfile, false)?;
    if a.compose {
        write_file(
            &task_dir.join("environment/docker-compose.yaml"),
            compose_yaml,
            false,
        )?;
    }
    write_file(&task_dir.join("solution/solve.sh"), solve_sh, true)?;
    write_file(&task_dir.join("tests/test.sh"), test_sh, true)?;

    let kind = if a.compose {
        "Harbor (Compose)"
    } else {
        "Harbor"
    };
    ctx.out.line(format!(
        "Created {} environment '{}' at {}",
        kind,
        a.name,
        task_dir.display()
    ));
    ctx.out.note(format!(
        "push: grad envs push {} --name {}",
        task_dir.display(),
        a.name
    ));
    ctx.out.done(&json!({
        "name": a.name,
        "path": task_dir,
        "compose": a.compose,
    }))
}

async fn push(ctx: &Ctx, a: EnvPushArgs) -> CliResult {
    validate_slug(&a.name)?;
    let path: PathBuf = a.path;
    let raw = pack_environment_dir(&path)?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(&raw);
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
        .create(&CreateEnvironmentRequest {
            name: a.name,
            version: a.version,
            format,
            bundle_tar_gz_b64: b64,
            default_spec: None,
        })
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

fn run_python_envs(ctx: &Ctx, args: &[String], extra_env: &[(&str, String)]) -> CliResult {
    let python = std::env::var("GRAD_PYTHON").unwrap_or_else(|_| "python3".into());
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

    let status = cmd.status().map_err(|e| {
        CliError::new(
            EXIT_ERROR,
            "python_sdk_unavailable",
            format!("Failed to launch '{}': {}", python, e),
        )
        .hint("Install the Python SDK (`pip install grad-sdk`) or set GRAD_PYTHON.")
    })?;
    if !status.success() {
        let code = status.code().unwrap_or(EXIT_ERROR);
        return Err(CliError::new(
            code,
            "envs_python_failed",
            format!(
                "`{} -m grad.cli envs {}` exited with status {}",
                python,
                args.first().map(String::as_str).unwrap_or(""),
                code
            ),
        )
        .hint(
            "Ensure `grad-sdk` is installed in this Python environment (`pip install grad-sdk`).",
        ));
    }
    Ok(())
}

async fn verify(ctx: &Ctx, a: EnvVerifyArgs) -> CliResult {
    let mut args = vec!["verify".to_string(), a.path.to_string_lossy().into_owned()];
    if a.oracle {
        args.push("--oracle".into());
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
        args.push("--sandbox-token".into());
        args.push(tok.clone());
        extra_env.push(("GRAD_SANDBOX_TOKEN", tok));
    }
    if ctx.out.json {
        args.push("--json".into());
    }
    run_python_envs(ctx, &args, &extra_env)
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
    run_python_envs(ctx, &args, &[])
}
