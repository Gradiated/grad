//! `grad envs shell`: launch an interactive shell inside a local Docker or remote
//! `grad-sandboxd` environment sandbox, with guaranteed cleanup on exit.

use serde_json::json;
use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use super::envs_verify::{
    download_registered_env, resolve_sandboxd_config, validate_directory_native, ParsedTask,
    SandboxdHttpClient, TempEnvDir,
};
use super::Ctx;
use crate::cli::EnvShellArgs;
use crate::output::{CliError, CliResult, EXIT_ERROR};

/// Launch an interactive shell into a local or remote environment sandbox.
pub async fn shell(ctx: &Ctx, a: EnvShellArgs) -> CliResult {
    let target_path = Path::new(&a.target);
    let (_tmp_download, root): (Option<TempEnvDir>, PathBuf) = if target_path.exists() {
        (None, target_path.to_path_buf())
    } else {
        let tmp = download_registered_env(ctx, &a.target).await?;
        let unwrapped = tmp.unwrapped_root();
        (Some(tmp), unwrapped)
    };

    let (tasks, warnings) = validate_directory_native(&root)?;
    if !ctx.out.json {
        for w in &warnings {
            eprintln!("warning: {}", w);
        }
    }

    let task = select_task(tasks, a.task.as_deref())?;

    if a.remote || a.sandbox_url.is_some() {
        run_remote_shell(ctx, &task, &a).await
    } else {
        run_local_docker_shell(ctx, &task, &a)
    }
}

fn select_task(tasks: Vec<ParsedTask>, requested: Option<&str>) -> CliResult<ParsedTask> {
    if let Some(name) = requested {
        if let Some(found) = tasks.iter().find(|t| t.name == name) {
            return Ok(found.clone());
        }
        let avail: Vec<&str> = tasks.iter().map(|t| t.name.as_str()).collect();
        return Err(CliError::usage(format!(
            "task '{}' not found (available: {})",
            name,
            avail.join(", ")
        )));
    }
    if tasks.len() == 1 {
        return Ok(tasks.into_iter().next().unwrap());
    }
    let avail: Vec<&str> = tasks.iter().map(|t| t.name.as_str()).collect();
    Err(CliError::usage(format!(
        "multiple tasks found ({}); pass `--task <name>` to select one",
        avail.join(", ")
    )))
}

async fn run_remote_shell(ctx: &Ctx, task: &ParsedTask, a: &EnvShellArgs) -> CliResult {
    let (base_url, token) =
        resolve_sandboxd_config(ctx, a.sandbox_url.as_deref(), a.sandbox_token.as_deref())?;
    let client = SandboxdHttpClient::new(base_url.clone(), token)?;
    let rollout_id = format!("shell_{}_{}", task.name, random_hex(4));

    if !ctx.out.json {
        eprintln!(
            "Starting remote sandbox for '{}' via {} ...",
            task.name, base_url
        );
    }
    let sbx_id = client.create_sandbox(task, &rollout_id).await?;
    if !ctx.out.json {
        eprintln!(
            "Connected to remote sandbox {} (workdir: {}). Type commands or 'exit' / Ctrl-D to quit.",
            sbx_id, task.workdir
        );
    }

    let is_tty = std::io::stdin().is_terminal();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            match line {
                Ok(l) => {
                    if tx.send(l).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });
    let mut commands_run: u64 = 0;

    loop {
        if is_tty && !ctx.out.json {
            eprint!("grad-shell:{}$ ", task.workdir);
            let _ = std::io::stderr().flush();
        }
        let next_line = tokio::select! {
            res = rx.recv() => res,
            _ = tokio::signal::ctrl_c() => {
                if !ctx.out.json {
                    eprintln!();
                }
                None
            }
        };
        let Some(line) = next_line else {
            break;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "exit" | "quit") {
            break;
        }
        commands_run += 1;
        match client
            .exec(&sbx_id, trimmed, Some(&task.workdir), task.agent_timeout_s)
            .await
        {
            Ok(res) => {
                if !res.stdout.is_empty() {
                    print!("{}", res.stdout);
                    let _ = std::io::stdout().flush();
                }
                if !res.stderr.is_empty() {
                    eprint!("{}", res.stderr);
                    let _ = std::io::stderr().flush();
                }
                if res.exit_code != 0 && !ctx.out.json {
                    eprintln!("[exit {}]", res.exit_code);
                }
            }
            Err(e) => {
                eprintln!("error: {}", e.message);
            }
        }
    }

    client.delete_sandbox(&sbx_id).await;
    if !ctx.out.json {
        eprintln!("Destroyed remote sandbox {}.", sbx_id);
    }
    ctx.out.done(&json!({
        "task": task.name,
        "mode": "remote",
        "sandbox_id": sbx_id,
        "commands_run": commands_run,
    }))
}

fn docker_bin() -> String {
    std::env::var("GRAD_DOCKER")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "docker".into())
}

struct LocalContainerGuard {
    docker: String,
    container_id: Option<String>,
    temp_image: Option<String>,
    compose_project: Option<(String, PathBuf)>,
}

impl Drop for LocalContainerGuard {
    fn drop(&mut self) {
        if let Some(cid) = self.container_id.take() {
            let _ = Command::new(&self.docker)
                .args(["rm", "-f", &cid])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
        if let Some(img) = self.temp_image.take() {
            let _ = Command::new(&self.docker)
                .args(["rmi", "-f", &img])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
        if let Some((project, file)) = self.compose_project.take() {
            let _ = Command::new(&self.docker)
                .args([
                    "compose",
                    "-p",
                    &project,
                    "-f",
                    &file.to_string_lossy(),
                    "down",
                    "-v",
                    "--remove-orphans",
                    "--rmi",
                    "local",
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
}

fn run_local_docker_shell(ctx: &Ctx, task: &ParsedTask, a: &EnvShellArgs) -> CliResult {
    let docker = docker_bin();
    let mut guard = LocalContainerGuard {
        docker: docker.clone(),
        container_id: None,
        temp_image: None,
        compose_project: None,
    };
    let suffix = random_hex(6);

    if task.mode == "compose" {
        let Some(compose_file) = &task.compose_file else {
            return Err(CliError::general(
                "missing_compose_file",
                "compose task is missing compose file path",
            ));
        };
        let project = format!("grad-shell-{}", suffix);
        guard.compose_project = Some((project.clone(), compose_file.clone()));

        let up = Command::new(&docker)
            .args([
                "compose",
                "-p",
                &project,
                "-f",
                &compose_file.to_string_lossy(),
                "up",
                "-d",
                "--build",
            ])
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .status()
            .map_err(|e| {
                CliError::new(
                    EXIT_ERROR,
                    "docker_unavailable",
                    format!("failed to run docker compose: {}", e),
                )
            })?;
        if !up.success() {
            return Err(CliError::new(
                up.code().unwrap_or(EXIT_ERROR),
                "docker_compose_failed",
                "docker compose up failed",
            ));
        }

        let service = task.primary_service.as_deref().unwrap_or("main");
        let shell_bin = a.shell.clone().unwrap_or_else(|| "sh".into());
        let mut cmd = Command::new(&docker);
        cmd.args([
            "compose",
            "-p",
            &project,
            "-f",
            &compose_file.to_string_lossy(),
            "exec",
        ]);
        if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
            cmd.arg("-T");
        }
        cmd.args(["-w", &task.workdir, service, &shell_bin]);
        let status = cmd
            .stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .status()
            .map_err(|e| {
                CliError::new(
                    EXIT_ERROR,
                    "docker_exec_failed",
                    format!("docker compose exec failed: {}", e),
                )
            })?;
        drop(guard);
        return ctx.out.done(&json!({
            "task": task.name,
            "mode": "compose",
            "exit_code": status.code().unwrap_or(0),
        }));
    }

    let image = if let Some(df) = &task.dockerfile {
        let tag = format!("grad-shell-img-{}", suffix);
        let ctx_dir = df.parent().unwrap_or(&task.path);
        if !ctx.out.json {
            eprintln!("Building image {} from {} ...", tag, df.display());
        }
        let build = Command::new(&docker)
            .args([
                "build",
                "-t",
                &tag,
                "-f",
                &df.to_string_lossy(),
                &ctx_dir.to_string_lossy(),
            ])
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .status()
            .map_err(|e| {
                CliError::new(
                    EXIT_ERROR,
                    "docker_unavailable",
                    format!("failed to run docker build: {}", e),
                )
            })?;
        if !build.success() {
            return Err(CliError::new(
                build.code().unwrap_or(EXIT_ERROR),
                "docker_build_failed",
                format!("docker build failed for {}", df.display()),
            ));
        }
        guard.temp_image = Some(tag.clone());
        tag
    } else if let Some(img) = &task.image {
        img.clone()
    } else {
        return Err(CliError::general(
            "invalid_task",
            "task defines neither a Dockerfile nor a base image",
        ));
    };

    let mut run = Command::new(&docker);
    run.args([
        "run",
        "-d",
        "--init",
        "--cpus",
        &format!("{}", task.cpus),
        "--memory",
        &format!("{}m", task.memory_mb),
        "--network",
        if task.network == "none" {
            "none"
        } else {
            "bridge"
        },
        "-w",
        &task.workdir,
    ]);
    if let Some(shm) = task.shm_size_mb {
        run.args(["--shm-size", &format!("{}m", shm)]);
    }
    for (k, v) in &task.env {
        run.args(["-e", &format!("{}={}", k, v)]);
    }
    run.args([&image, "sleep", "infinity"]);
    let out = run.output().map_err(|e| {
        CliError::new(
            EXIT_ERROR,
            "docker_run_failed",
            format!("failed to run docker container: {}", e),
        )
    })?;
    if !out.status.success() {
        return Err(CliError::new(
            EXIT_ERROR,
            "docker_run_failed",
            format!(
                "docker run failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ),
        ));
    }
    let cid = String::from_utf8_lossy(&out.stdout).trim().to_string();
    guard.container_id = Some(cid.clone());

    let shell_bin = match &a.shell {
        Some(s) => s.clone(),
        None => {
            let has_bash = Command::new(&docker)
                .args(["exec", &cid, "sh", "-c", "command -v bash >/dev/null 2>&1"])
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if has_bash {
                "bash".into()
            } else {
                "sh".into()
            }
        }
    };

    let mut exec_cmd = Command::new(&docker);
    exec_cmd.arg("exec");
    if std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
        exec_cmd.arg("-it");
    } else {
        exec_cmd.arg("-i");
    }
    exec_cmd.args(["-w", &task.workdir, &cid, &shell_bin]);
    let status = exec_cmd
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .map_err(|e| {
            CliError::new(
                EXIT_ERROR,
                "docker_exec_failed",
                format!("docker exec failed: {}", e),
            )
        })?;

    drop(guard);
    ctx.out.done(&json!({
        "task": task.name,
        "mode": "docker",
        "exit_code": status.code().unwrap_or(0),
    }))
}

fn random_hex(bytes_len: usize) -> String {
    let mut buf = vec![0u8; bytes_len];
    let _ = getrandom::getrandom(&mut buf);
    hex::encode(buf)
}
