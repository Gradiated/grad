use std::process::Stdio;

use tokio::io::AsyncWriteExt;

use super::{CliError, CliResult, Ctx};

pub(crate) enum Driver<'a> {
    Paper { script: &'a str, torch: bool },
    Benchmark(&'a grad_sdk::Client),
}

pub(crate) async fn run_python(
    ctx: &Ctx,
    driver: Driver<'_>,
    mut plan: serde_json::Value,
) -> CliResult<serde_json::Value> {
    let mut cmd = if let Some(py) = std::env::var_os("GRAD_PYTHON") {
        tokio::process::Command::new(py)
    } else {
        let mut c = tokio::process::Command::new("uv");
        c.args(["run", "--no-project", "--python", ">=3.11"]);
        if matches!(driver, Driver::Benchmark(_)) {
            // The evaluator ships with the CLI. Development builds may be
            // ahead of the latest published SDK.
            c.args([
                "--with",
                concat!("grad-sdk>=0.7.0,<=", env!("CARGO_PKG_VERSION")),
            ]);
        } else {
            // Paper dependencies travel with the source revision, including
            // when a newer CLI opens an old fork.
            c.args(["--with-requirements", "requirements.txt"]);
        }
        if plan["local_teacher"].is_string() {
            c.args(["--with", "torch>=2.2", "--with", "transformers>=5.23,<6"]);
        }
        if matches!(driver, Driver::Paper { torch: true, .. }) {
            c.args(["--with", "numpy", "--with", "torch>=2.2"]);
        }
        c.arg("python");
        c
    };
    let script = match driver {
        Driver::Benchmark(client) => {
            // Use the exact client selection that planned the eval. Pass it only
            // over stdin to the isolated, bundled evaluator, never to paper code.
            let key = client.resolved_config().api_key.as_deref();
            grad_sdk::config::refuse_login_tokens(key)?;
            plan["base_url"] = client.base_url().into();
            plan["api_key"] = key.unwrap_or_default().into();
            cmd.env_remove("GRADIATED_PROFILE")
                .args(["-I", "-c", include_str!("../benchmark.py")]);
            "benchmark.py"
        }
        Driver::Paper { script, .. } => {
            if let Some(profile) = &ctx.global.profile {
                cmd.env("GRADIATED_PROFILE", profile);
            }
            cmd.arg(script);
            script
        }
    };
    #[cfg(unix)]
    cmd.process_group(0);
    #[cfg(unix)]
    let mut shutdown = ctx.shutdown.subscribe();
    #[cfg(not(unix))]
    let _shutdown = ctx.shutdown.subscribe();
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| {
            CliError::usage(format!(
                "Cannot start Python driver: {e}. Install uv or set GRAD_PYTHON to a Python with grad-sdk."
            ))
        })?;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(plan.to_string().as_bytes())
        .await?;
    #[cfg(not(unix))]
    let output = child.wait_with_output().await?;
    #[cfg(unix)]
    let output = {
        use rustix::process::{kill_process, kill_process_group, Pid, Signal};
        let pid = Pid::from_raw(child.id().unwrap() as i32).unwrap();
        let wait = child.wait_with_output();
        tokio::pin!(wait);
        tokio::select! {
            result=&mut wait => result?,
            signal=shutdown.recv()=>{
                // Let Python unwind the trainer and sampler context managers.
                // uv forwards SIGINT, so only signal its own process.
                let _=kill_process(pid, Signal::INT);
                tokio::select!{
                    _=&mut wait=>{},
                    _=tokio::time::sleep(std::time::Duration::from_secs(30))=>{
                        let _=kill_process_group(pid,Signal::KILL);
                    }
                }
                return Err(CliError::silent_exit(if signal==Ok(Signal::TERM){143}else{130}));
            }
        }
    };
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
