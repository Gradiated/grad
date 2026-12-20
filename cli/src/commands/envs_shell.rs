//! `grad envs shell`: launch an interactive shell inside a local Docker
//! environment sandbox, with guaranteed cleanup on exit.

use serde_json::json;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use super::envs_verify::{
    download_registered_env, harbor_scalar, validate_directory_native, ParsedTask, TempEnvDir,
};
use super::Ctx;
use crate::cli::EnvShellArgs;
use crate::output::{CliError, CliResult, EXIT_ERROR};

/// Launch an interactive shell into a local Docker environment sandbox.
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

    let task = if let Some(name) = a.task.as_deref() {
        super::envs::named_task(&tasks, name)?
    } else if let [only] = tasks.as_slice() {
        only
    } else {
        let avail: Vec<_> = tasks.iter().map(|t| t.name.as_str()).collect();
        return Err(CliError::usage(format!(
            "multiple tasks found ({}); pass `--task <name>` to select one",
            avail.join(", ")
        )));
    };
    task.compose_env_policy()?;
    run_local_docker_shell(ctx, task, &a, &root)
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
    }
}

struct ComposeProject<'a> {
    docker: &'a str,
    name: String,
    file: &'a Path,
    env: Vec<(&'a str, String)>,
}

impl ComposeProject<'_> {
    fn command(&self, action: &str) -> Command {
        // Compose re-interpolates the project on every invocation, even down.
        let mut cmd = Command::new(self.docker);
        cmd.envs(self.env.iter().map(|(key, value)| (key, value)))
            .args(["compose", "-p", &self.name, "-f"])
            .arg(self.file)
            .arg(action);
        cmd
    }
}

impl Drop for ComposeProject<'_> {
    fn drop(&mut self) {
        let _ = self
            .command("down")
            .args(["-v", "--remove-orphans", "--rmi", "local"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

fn run_local_docker_shell(
    ctx: &Ctx,
    task: &ParsedTask,
    a: &EnvShellArgs,
    root: &Path,
) -> CliResult {
    let docker = docker_bin();
    let mut env = Vec::new();
    // Compose can ignore unrelated structured settings. The planner checks
    // path dependencies, while docker run needs a string for every -e flag.
    for (name, value) in &task.env {
        if let Some(text) = harbor_scalar(value) {
            env.push((name.as_str(), text));
        } else if task.mode != "compose" {
            return Err(CliError::usage(format!(
                "Quote environment.env.{name} in task.toml to specify its exact shell value"
            )));
        }
    }

    let suffix = random_hex(6);

    if task.mode == "compose" {
        let Some(compose_file) = &task.compose_file else {
            return Err(CliError::general(
                "missing_compose_file",
                "compose task is missing compose file path",
            ));
        };
        let name = format!("grad-shell-{suffix}");
        if env.len() != task.env.len() {
            // Compose supplies the -p value during interpolation.
            let mut vars = task.env.clone();
            vars.insert(
                "COMPOSE_PROJECT_NAME".into(),
                toml::Value::String(name.clone()),
            );
            super::library::check_compose_shell(compose_file, &root.canonicalize()?, &vars)?;
        }
        let project = ComposeProject {
            docker: &docker,
            name,
            file: compose_file,
            env,
        };
        let up = project
            .command("up")
            .args(["-d", "--build"])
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
        let mut cmd = project.command("exec");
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
        drop(project);
        return ctx.out.done(&json!({
            "task": task.name,
            "mode": "compose",
            "exit_code": status.code().unwrap_or(0),
        }));
    }

    let mut guard = LocalContainerGuard {
        docker: docker.clone(),
        container_id: None,
        temp_image: None,
    };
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
    for (name, value) in env {
        run.args(["-e", &format!("{name}={value}")]);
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
