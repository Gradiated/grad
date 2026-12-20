use std::process::Stdio;

use tokio::io::AsyncWriteExt;

use super::{CliError, CliResult, Ctx, PAPER_DRIVER};

pub(crate) enum Driver<'a> {
    Paper { torch: bool },
    Benchmark(&'a grad_sdk::Client),
}

impl Driver<'_> {
    fn uv_command(&self, local_teacher: bool) -> tokio::process::Command {
        let mut cmd = tokio::process::Command::new("uv");
        cmd.args(["run", "--no-project", "--python", ">=3.11"]);
        match self {
            Self::Benchmark(_) => {
                cmd.args([
                    "--no-config",
                    "--isolated",
                    "--no-env-file",
                    "--with",
                    concat!("grad-sdk>=0.7.0,<=", env!("CARGO_PKG_VERSION")),
                ]);
            }
            Self::Paper { torch } => {
                cmd.args(["--with-requirements", "requirements.txt"]);
                if local_teacher {
                    cmd.args(["--with", "torch>=2.2", "--with", "transformers>=5.23,<6"]);
                }
                if *torch {
                    cmd.args(["--with", "numpy", "--with", "torch>=2.2"]);
                }
            }
        }
        cmd.arg("python");
        cmd
    }
}

fn benchmark_api_key(config: &grad_sdk::ResolvedConfig) -> CliResult<&str> {
    let key = config.api_key.as_deref();
    grad_sdk::config::refuse_login_tokens(key)?;
    // The SDK resolves an explicit --api-key '' to None with source Argument.
    if key.is_none()
        && config.api_key_source != grad_sdk::ConfigSource::Argument
        && !grad_sdk::config::is_loopback(&config.base_url)
    {
        return Err(CliError::usage(
            "Run `grad login` or set GRADIATED_API_KEY before --wait.",
        ));
    }
    Ok(key.unwrap_or_default())
}

pub(crate) async fn run_python(
    ctx: &Ctx,
    driver: Driver<'_>,
    mut plan: serde_json::Value,
) -> CliResult<serde_json::Value> {
    let scratch;
    let interpreter = std::env::var_os("GRAD_PYTHON");
    let mut cmd = if let Some(py) = interpreter {
        tokio::process::Command::new(py)
    } else {
        let mut cmd = driver.uv_command(plan["local_teacher"].is_string());
        // uv resolves dependencies before Python's isolated mode takes effect.
        if matches!(driver, Driver::Benchmark(_)) {
            scratch = tempfile::tempdir()?;
            cmd.current_dir(scratch.path());
        }
        cmd
    };
    // Bind the driver to the same login, even if the default profile changes
    // while uv installs packages. Never forward the CLI's own bearer.
    let mut use_login = false;
    if plan["target"] != "local" && ctx.global.api_key.is_none() {
        if let Some((token, binding)) = ctx.login_session()? {
            if let Driver::Benchmark(client) = &driver {
                if client.base_url() != binding.base_url
                    || client.current_token().as_ref() != Some(&token)
                {
                    return Err(CliError::usage("The login changed. Retry the evaluation."));
                }
            }
            let session = binding.session_id.ok_or_else(|| {
                CliError::usage("Grad login unavailable. Set GRADIATED_API_KEY to continue.")
            })?;
            plan["sdk_session"] = session.into();
            cmd.env("GRADIATED_PROFILE", binding.profile_name);
            let exe = std::env::current_exe()?;
            let path = std::env::var_os("PATH").unwrap_or_default();
            let paths = exe
                .parent()
                .map(std::path::Path::to_path_buf)
                .into_iter()
                .chain(std::env::split_paths(&path));
            cmd.env(
                "PATH",
                std::env::join_paths(paths)
                    .map_err(|_| CliError::usage("Cannot add Grad to PATH."))?,
            );
            use_login = true;
        }
    }
    let script = match driver {
        Driver::Benchmark(client) => {
            // Use the exact client selection that planned the eval. Pass it only
            // over stdin to the isolated, bundled evaluator, never to paper code.
            plan["base_url"] = client.base_url().into();
            if !use_login {
                plan["api_key"] = benchmark_api_key(client.resolved_config())?.into();
                cmd.env_remove("GRADIATED_PROFILE");
            }
            cmd.args([
                "-I",
                "-c",
                concat!(
                    include_str!("supervise.py"),
                    "\n",
                    include_str!("../benchmark.py")
                ),
            ]);
            "benchmark.py"
        }
        Driver::Paper { .. } => {
            if let Some(profile) = &ctx.global.profile {
                cmd.env("GRADIATED_PROFILE", profile);
            }
            cmd.args(["-c", include_str!("supervise.py"), PAPER_DRIVER]);
            PAPER_DRIVER
        }
    };
    #[cfg(unix)]
    let hangup = {
        cmd.process_group(0);
        hangup_listener()?
    };
    let shutdown = ctx.shutdown.subscribe();
    let child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| {
            CliError::usage(format!(
                "Cannot start Python driver: {e}. Install uv or set GRAD_PYTHON to a virtual environment with grad-sdk installed."
            ))
        })?;
    // One JSON line, then keep the pipe open until the driver exits. If the
    // CLI disappears unexpectedly Python sees EOF and can close paid sessions.
    let line = format!("{plan}\n");
    #[cfg(not(unix))]
    let output = {
        // Console children also receive Ctrl+C. Keep the command subscribed
        // until Python finishes closing its sessions.
        let _shutdown = shutdown;
        let mut child = child;
        let mut input = child.stdin.take().unwrap();
        let write = input.write_all(line.as_bytes()).await;
        if write.is_err() {
            drop(input);
        }
        let output = child.wait_with_output().await?;
        if output.status.success() {
            write?;
        }
        output
    };
    #[cfg(unix)]
    let output = wait_for_driver(child, shutdown, hangup, line.as_bytes()).await?;
    if !output.status.success() {
        return Err(CliError::general(
            if matches!(driver, Driver::Benchmark(_)) {
                "benchmark_failed"
            } else {
                "paper_failed"
            },
            format!("{script} exited with {}", output.status),
        ));
    }
    let last = output
        .stdout
        .rsplit(|c| *c == b'\n')
        .find(|line| !line.trim_ascii().is_empty())
        .unwrap_or_default();
    let result: serde_json::Value = serde_json::from_slice(last).map_err(|_| {
        CliError::usage("Expected a JSON result from the Python driver. Log progress to stderr.")
    })?;
    Ok(result)
}

#[cfg(unix)]
fn hangup_listener() -> std::io::Result<Option<tokio::signal::unix::Signal>> {
    use tokio::signal::unix::{signal, SignalKind};

    // Respect an inherited ignore disposition (e.g. nohup). Tokio's registration
    // would otherwise replace it even if the command has no controlling terminal.
    let mut previous = std::mem::MaybeUninit::uninit();
    // SAFETY: a null action only queries the disposition. On success sigaction
    // initializes the supplied output before we read its handler.
    unsafe {
        if libc::sigaction(libc::SIGHUP, std::ptr::null(), previous.as_mut_ptr()) != 0 {
            return Err(std::io::Error::last_os_error());
        }
        if previous.assume_init().sa_sigaction == libc::SIG_IGN {
            return Ok(None);
        }
    }
    signal(SignalKind::hangup()).map(Some)
}

#[cfg(unix)]
async fn wait_for_driver(
    mut child: tokio::process::Child,
    mut shutdown: tokio::sync::broadcast::Receiver<rustix::process::Signal>,
    hangup: Option<tokio::signal::unix::Signal>,
    line: &[u8],
) -> CliResult<std::process::Output> {
    use rustix::process::{kill_process_group, Pid, Signal};

    let pid = Pid::from_raw(child.id().unwrap() as i32).unwrap();
    let mut input = child.stdin.take().unwrap();
    let wait = child.wait_with_output();
    let stop = async {
        tokio::select! {
            signal = shutdown.recv() => if signal == Ok(Signal::TERM) { 143 } else { 130 },
            _ = async {
                match hangup {
                    Some(mut signal) => { signal.recv().await; }
                    None => std::future::pending().await,
                }
            } => 129,
        }
    };
    tokio::pin!(wait, stop);

    // Poll stdout, signals and the plan write together. uv can spend minutes
    // resolving dependencies before a reader starts draining the pipe.
    let mut write = None;
    let error = loop {
        tokio::select! {
            biased;
            result = input.write_all(line), if write.is_none() => {
                match result {
                    Err(e) if e.kind() != std::io::ErrorKind::BrokenPipe => break e.into(),
                    result => write = Some(result),
                }
            }
            result = &mut wait => {
                let output = result?;
                // Prefer the interpreter's exit status to a broken pipe.
                if output.status.success() {
                    write.ok_or_else(|| CliError::usage("Driver exited before reading the plan"))??;
                }
                return Ok(output);
            }
            code = &mut stop => break CliError::silent_exit(code),
        }
    };
    drop(input);
    // Before delivery the Python supervisor cannot receive an EOF interrupt.
    // Once running, let it unwind paid sessions before forcing group cleanup.
    if !matches!(write, Some(Ok(())))
        || tokio::time::timeout(std::time::Duration::from_secs(30), &mut wait)
            .await
            .is_err()
    {
        let _ = kill_process_group(pid, Signal::KILL);
        let _ = tokio::time::timeout(std::time::Duration::from_secs(2), &mut wait).await;
    }
    Err(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolve(url: &str, key: Option<&str>) -> grad_sdk::ResolvedConfig {
        grad_sdk::config::resolve(&grad_sdk::ConfigInputs {
            base_url: Some(url.into()),
            api_key: key.map(str::to_owned),
            ignore_env: true,
            ignore_file: true,
            ..Default::default()
        })
        .unwrap()
    }

    #[test]
    fn benchmark_respects_explicit_no_auth_on_remote_servers() {
        let remote = "https://grad.example.test";
        assert_eq!(benchmark_api_key(&resolve(remote, Some(""))).unwrap(), "");
        assert!(benchmark_api_key(&resolve(remote, None)).is_err());
        assert_eq!(
            benchmark_api_key(&resolve("http://127.0.0.1:8000", None)).unwrap(),
            ""
        );
        assert_eq!(
            benchmark_api_key(&resolve(remote, Some("test-key"))).unwrap(),
            "test-key"
        );
        for key in ["grada_test", "gradr_test"] {
            assert!(benchmark_api_key(&resolve(remote, Some(key))).is_err());
        }
    }
}
