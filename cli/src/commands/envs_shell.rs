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
    run_local_docker_shell(ctx, task, &a)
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

// No task setting may disappear: Compose can read it indirectly via
// COMPOSE_ENV_FILES, an imported service or a config source.
fn shell_environment(task: &ParsedTask) -> CliResult<Vec<(&str, String)>> {
    let mut env = Vec::new();
    let mut unsupported = Vec::new();
    for (name, value) in &task.env {
        let text = if task.mode == "compose" {
            compose_value(value, false)
        } else {
            harbor_scalar(value)
        };
        match text {
            Some(text) => env.push((name.as_str(), text)),
            None => unsupported.push(format!("environment.env.{name}")),
        }
    }
    if unsupported.is_empty() {
        return Ok(env);
    }
    let keys = unsupported.join(", ");
    if task.mode != "compose" {
        return Err(CliError::usage(format!(
            "Quote {keys} in task.toml to specify their exact shell values"
        )));
    }
    compose_environment(task, &keys)
}

// Python str(list) and str(dict) use repr for their contents. Limit native
// rendering to spellings that do not depend on Python's Unicode tables or
// datetime repr. For all other inputs use the same conversion as Harbor.
fn compose_value(value: &toml::Value, nested: bool) -> Option<String> {
    use toml::Value;
    match value {
        Value::Array(items) => {
            let parts = items
                .iter()
                .map(|v| compose_value(v, true))
                .collect::<Option<Vec<_>>>()?;
            Some(format!("[{}]", parts.join(", ")))
        }
        Value::Table(items) => {
            let parts = items
                .iter()
                .map(|(key, value)| {
                    Some(format!(
                        "{}: {}",
                        quoted_ascii(key)?,
                        compose_value(value, true)?
                    ))
                })
                .collect::<Option<Vec<_>>>()?;
            Some(format!("{{{}}}", parts.join(", ")))
        }
        Value::String(s) if nested => quoted_ascii(s),
        Value::Float(n) if n.is_nan() => Some("nan".into()),
        Value::Float(n) if n.is_infinite() => Some(n.to_string()),
        Value::Datetime(d) if !nested => {
            let mut text = d.date.map(|date| date.to_string()).unwrap_or_default();
            if let Some(t) = d.time {
                if d.date.is_some() {
                    text.push(' ');
                }
                text.push_str(&format!("{:02}:{:02}:{:02}", t.hour, t.minute, t.second));
                let micros = t.nanosecond / 1000;
                if micros != 0 {
                    text.push_str(&format!(".{micros:06}"));
                }
            }
            if let Some(offset) = d.offset {
                text.push_str(&offset.to_string().replace('Z', "+00:00"));
            }
            Some(text)
        }
        _ => harbor_scalar(value),
    }
}

fn quoted_ascii(s: &str) -> Option<String> {
    if !s.bytes().all(|c| (b' '..=b'~').contains(&c)) {
        return None;
    }
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let escaped = s
        .replace('\\', "\\\\")
        .replace(quote, &format!("\\{quote}"));
    Some(format!("{quote}{escaped}{quote}"))
}

fn compose_environment<'a>(task: &'a ParsedTask, keys: &str) -> CliResult<Vec<(&'a str, String)>> {
    // Read the same bytes as structural validation and only accept the keys
    // approved by compose_env_policy. Never put task values in argv or errors.
    let script = r#"
import hashlib, json, sys, tomllib
raw = sys.stdin.buffer.read()
if hashlib.sha256(raw).hexdigest() != sys.argv[1]:
    sys.exit(42)
try:
    env = tomllib.loads(raw.decode("utf-8-sig"))["environment"]["env"]
except (tomllib.TOMLDecodeError, KeyError, TypeError):
    sys.exit(43)
print(json.dumps({key: str(value) for key, value in env.items()}))
"#;
    let invalid = || {
        CliError::usage(format!(
            "Compose requires an exact value for every setting, including indirect references. \
             Quote {keys} in task.toml or set GRAD_PYTHON to Python 3.11 or newer."
        ))
    };
    let manifest = std::fs::File::open(task.path.join("task.toml"))?;
    let hash = task.manifest_sha256.as_deref().ok_or_else(invalid)?;
    let output = Command::new(super::envs::python_bin())
        .args(["-I", "-S", "-c", script, hash])
        .stdin(manifest)
        .stderr(Stdio::null())
        .output()
        .map_err(|_| invalid())?;
    if output.status.code() == Some(42) {
        return Err(CliError::usage(
            "task.toml changed during validation. Retry the shell command.",
        ));
    }
    if output.status.code() == Some(43) {
        return Err(CliError::usage(
            "Python could not parse task.toml. Check the TOML syntax and [environment.env] table.",
        ));
    }
    if !output.status.success() {
        return Err(invalid());
    }
    let mut values: std::collections::BTreeMap<String, String> =
        serde_json::from_slice(&output.stdout).map_err(|_| invalid())?;
    task.env
        .keys()
        .map(|name| {
            let value = values.remove(name).ok_or_else(invalid)?;
            Ok((name.as_str(), value))
        })
        .collect()
}

fn run_local_docker_shell(ctx: &Ctx, task: &ParsedTask, a: &EnvShellArgs) -> CliResult {
    let docker = docker_bin();
    let env = shell_environment(task)?;
    let suffix = random_hex(6);

    if task.mode == "compose" {
        let Some(compose_file) = &task.compose_file else {
            return Err(CliError::general(
                "missing_compose_file",
                "compose task is missing compose file path",
            ));
        };
        let project = ComposeProject {
            docker: &docker,
            name: format!("grad-shell-{suffix}"),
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
            "ignored_environment_keys": [],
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
        "ignored_environment_keys": [],
        "exit_code": status.code().unwrap_or(0),
    }))
}

fn random_hex(bytes_len: usize) -> String {
    let mut buf = vec![0u8; bytes_len];
    let _ = getrandom::getrandom(&mut buf);
    hex::encode(buf)
}
