//! Run a trusted Python file. Keep its working directory, stdio and exit status.
use crate::output::{CliError, CliResult};
use std::{env, path::Path, process::Command};

fn interpreter(root: &Path) -> std::path::PathBuf {
    root.join(if cfg!(windows) {
        "Scripts/python.exe"
    } else {
        "bin/python"
    })
}

fn python(script: &Path) -> CliResult<Command> {
    if let Some(executable) = env::var_os("GRAD_PYTHON") {
        return Ok(Command::new(executable));
    }
    // A PEP 723 script owns its dependencies even in a larger project.
    let mut uv = Command::new("uv");
    uv.arg("run");
    if std::fs::read(script)?
        .split(|&b| b == b'\n')
        .any(|line| line.trim_ascii_end() == b"# /// script")
    {
        uv.arg("--script");
        return Ok(uv);
    }
    let mut uv_settings = None;
    for dir in script.ancestors().skip(1) {
        if dir.join("pyproject.toml").is_file() {
            uv.arg("--project").arg(dir).arg("python");
            return Ok(uv);
        }
        let requirements = dir.join("requirements.txt");
        if requirements.is_file() {
            uv.args(["--no-project", "--with-requirements"])
                .arg(requirements)
                .arg("--project")
                .arg(script.parent().unwrap_or(dir))
                .arg("python");
            return Ok(uv);
        }
        let local = interpreter(&dir.join(".venv"));
        if local.is_file() {
            return Ok(Command::new(local));
        }
        // A standalone uv.toml configures uv but doesn't declare dependencies.
        // Keep looking for a containing project or virtual environment.
        if uv_settings.is_none() && dir.join("uv.toml").is_file() {
            uv_settings = Some(dir);
        }
        if dir.join(".git").exists() {
            break;
        }
    }
    if let Some(active) = env::var_os("VIRTUAL_ENV") {
        return Ok(Command::new(interpreter(Path::new(&active))));
    }
    if let Some(dir) = uv_settings {
        uv.args(["--no-project", "--project"])
            .arg(dir)
            .arg("python");
        return Ok(uv);
    }
    Ok(Command::new(if cfg!(windows) {
        "python"
    } else {
        "python3"
    }))
}

pub fn run(ctx: &super::Ctx, project: Option<String>, file: &Path, args: &[String]) -> CliResult {
    if !file.is_file() || file.extension().is_none_or(|ext| ext != "py") {
        return Err(CliError::usage(
            "Expected a Python file. Use grad run train.py or grad runs to manage existing runs.",
        ));
    }
    if ctx.global.api_key.is_some() || ctx.global.base_url.is_some() {
        return Err(CliError::usage(
            "Use a profile or the SDK environment variables for script authentication.",
        ));
    }
    let script = std::path::absolute(file)?;
    let mut cmd = python(&script)?;
    let explicit = project.is_some();
    let (root, selected) = super::projects::launch(project, &script)?;
    if let Some(root) = root.as_ref() {
        cmd.current_dir(root).env("GRAD_PROJECT_ROOT", root);
    } else {
        cmd.env_remove("GRAD_PROJECT_ROOT");
    }
    if let Some(profile) = &ctx.global.profile {
        cmd.env("GRADIATED_PROFILE", profile);
    }
    cmd.env("GRAD_LAUNCH_SCRIPT", &script)
        .env("GRAD_LAUNCH_ID", crate::oauth::random_base64url(16));
    if let Some(name) = selected {
        cmd.env("GRAD_PROJECT_EXPLICIT", if explicit { "1" } else { "0" });
        cmd.env("GRAD_PROJECT", name);
    }
    cmd.arg(script).args(args);
    // Replace ourselves so signals reach the same process as a direct invocation.
    #[cfg(unix)]
    let error = std::os::unix::process::CommandExt::exec(&mut cmd);
    #[cfg(not(unix))]
    let error = match cmd.status() {
        Ok(status) => std::process::exit(status.code().unwrap_or(1)),
        Err(error) => error,
    };
    Err(CliError::usage(format!(
        "Cannot start {}: {error}. Install the runner or set GRAD_PYTHON.",
        cmd.get_program().to_string_lossy()
    )))
}
