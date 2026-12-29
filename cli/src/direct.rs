//! Native execution never needs a Grad profile. Pass recipe contents via stdin.
use crate::commands::Ctx;
use crate::output::{CliError, CliResult};
use grad_runtime::Runtime;
use serde_json::{json, Value};
use std::path::Path;
use std::process::Stdio;
use tokio::io::AsyncWriteExt;

pub(crate) mod tracking;
mod training;
#[cfg(unix)]
pub use training::calibrate;

pub(crate) async fn prepare_training(ctx: &Ctx, engine: &str) -> CliResult {
    let mode = if engine == "mlx" {
        Runtime::Mlx
    } else {
        Runtime::Training
    };
    ctx.out.note(format!("Preparing {engine} training · first use may download Python and packages. No model weights required."));
    let request = json!({"action":"prepare_training","engine":engine});
    let data = invoke(ctx, &request, mode)
        .await?
        .ok_or_else(|| CliError::usage("No training device returned"))?;
    ctx.out.line(format!(
        "✓ {engine} ready on {} · {}",
        data["id"].as_str().unwrap_or_default(),
        data["name"].as_str().unwrap_or_default()
    ));
    ctx.out.done(&data)
}

async fn invoke(ctx: &Ctx, request: &Value, mode: Runtime) -> CliResult<Option<Value>> {
    invoke_runtime(ctx, request, mode, None).await
}

pub(crate) async fn export_for_inference(
    ctx: &Ctx,
    mut request: Value,
    quantizer: &Path,
) -> CliResult {
    request["quantizer_dir"] = json!(quantizer.parent());
    invoke(ctx, &request, Runtime::Standard).await?;
    Ok(())
}

#[cfg(unix)]
pub(crate) async fn next_signal(
    shutdown: &mut tokio::sync::broadcast::Receiver<rustix::process::Signal>,
) -> Option<rustix::process::Signal> {
    use tokio::sync::broadcast::error::RecvError;
    loop {
        match shutdown.recv().await {
            Ok(signal) => return Some(signal),
            // Lagged advances the receiver to the oldest retained signal.
            Err(RecvError::Lagged(_)) => continue,
            Err(RecvError::Closed) => return None,
        }
    }
}

#[cfg(unix)]
fn signal_error(signal: rustix::process::Signal, silent: bool) -> CliError {
    use rustix::process::Signal;
    let exit = 128 + signal.as_raw();
    if silent {
        CliError::silent_exit(exit)
    } else if signal == Signal::INT {
        CliError::interrupted("interrupted")
    } else {
        CliError::new(exit, "terminated", "terminated")
    }
}

// Runtime installation and GPU interpreter discovery can block on disk or a subprocess.
pub(crate) async fn trainer_command(
    ctx: &Ctx,
    device: Option<&str>,
    mode: Runtime,
    offline: bool,
    foreground: bool,
) -> CliResult<std::process::Command> {
    let cache = crate::local::data_dir()?.join("runtime");
    let device = device.map(str::to_owned);
    let setup = std::sync::Arc::new(grad_runtime::Setup::default());
    let task = setup.clone();
    #[cfg(unix)]
    let mut shutdown = ctx.shutdown.subscribe();
    let prepare =
        tokio::task::spawn_blocking(move || task.command(&cache, device.as_deref(), mode, offline));
    #[cfg(unix)]
    let result = {
        tokio::pin!(prepare);
        tokio::select! {
            biased;
            Some(signal) = next_signal(&mut shutdown) => {
                setup.cancel();
                let _ = prepare.await;
                return Err(signal_error(signal, foreground && !ctx.out.json));
            }
            result = &mut prepare => result,
        }
    };
    #[cfg(not(unix))]
    let result = prepare.await;
    result
        .map_err(std::io::Error::other)?
        .map_err(|error| match error.kind() {
            std::io::ErrorKind::InvalidInput | std::io::ErrorKind::Unsupported => {
                CliError::usage(error.to_string())
            }
            _ => error.into(),
        })
}

pub(crate) async fn invoke_runtime(
    ctx: &Ctx,
    request: &Value,
    mode: Runtime,
    progress: Option<crate::download::Mode>,
) -> CliResult<Option<Value>> {
    let mode = if request["qlora"] == true {
        Runtime::Nf4
    } else {
        mode
    };
    let foreground = request["action"] == "serve";
    let mut cmd = trainer_command(
        ctx,
        request["device"].as_str(),
        mode,
        request["offline"] == true,
        foreground,
    )
    .await?;
    cmd.env_remove("GRAD_API_KEY")
        .env_remove("GRADIATED_API_KEY");
    cmd.env(
        "GRAD_DEV_MODELS",
        std::env::var("GRAD_DEV_MODELS").unwrap_or_else(|_| "1".into()),
    );
    if request["offline"] == true {
        cmd.env("GRAD_MIRROR_CACHE_ONLY", "1");
    }
    // uv prepends its own interpreter to PATH. External conversion tools need
    // the caller's Python environment, including any installed dependencies.
    if let Some(path) = std::env::var_os("PATH") {
        let mut tools = std::env::split_paths(&path).collect::<Vec<_>>();
        if let Some(dir) = request["quantizer_dir"].as_str() {
            tools.push(dir.into());
        }
        cmd.env(
            "GRAD_TOOL_PATH",
            std::env::join_paths(tools).map_err(|_| CliError::usage("Invalid tool path"))?,
        );
    }
    if progress.is_some() {
        cmd.stderr(Stdio::piped())
            .env("HF_HUB_DISABLE_TELEMETRY", "1");
    }
    if !foreground {
        cmd.stdout(Stdio::piped());
    }
    let mut cmd = tokio::process::Command::from(cmd);
    #[cfg(unix)]
    cmd.process_group(0);
    #[cfg(unix)]
    let mut shutdown = ctx.shutdown.subscribe();
    let mut child = cmd
        .stdin(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| {
            CliError::usage(format!(
                "Cannot start native training. Install uv or check GRAD_TRAINER_PYTHON ({e})"
            ))
        })?;
    let events = progress
        .map(|mode| tokio::spawn(crate::download::listen(child.stderr.take().unwrap(), mode)));
    #[cfg(unix)]
    let pid = rustix::process::Pid::from_raw(child.id().unwrap() as i32).unwrap();
    let runtime = async {
        let sent = child
            .stdin
            .take()
            .unwrap()
            .write_all(request.to_string().as_bytes())
            .await;
        let result = child.wait_with_output().await?;
        Ok::<_, std::io::Error>((sent, result))
    };
    #[cfg(not(unix))]
    let (sent, result) = runtime.await?;
    #[cfg(unix)]
    let (sent, result) = {
        use rustix::process::{kill_process, kill_process_group};
        tokio::pin!(runtime);
        let mut interrupted = None;
        let result = loop {
            tokio::select! {
                result = &mut runtime => break result?,
                Some(signal) = next_signal(&mut shutdown) => {
                    // uv forwards signals itself. Signalling its entire group sends
                    // two interrupts, which the worker treats as a forced exit.
                    if std::env::var_os("GRAD_TRAINER_PYTHON").is_none() {
                        let _ = kill_process(pid, signal);
                    } else {
                        let _ = kill_process_group(pid, signal);
                    }
                    interrupted = Some(signal);
                }
            }
        };
        if let Some(signal) = interrupted {
            if let Some(task) = events {
                let _ = task.await;
            }
            return Err(signal_error(signal, foreground && !ctx.out.json));
        }
        result
    };
    if let Some(task) = events {
        let diagnostic = task.await.unwrap_or_default();
        if !result.status.success() {
            let reason = if result.status.code().is_none() {
                let mut message = "Check system logs for the termination cause.".to_owned();
                if let Some(hint) = diagnostic {
                    message.push_str(&format!(
                        " Earlier runtime diagnostic (possibly unrelated): {hint}"
                    ));
                }
                message
            } else {
                diagnostic
                    .unwrap_or(if request["offline"] == true {
                        "Check installed dependencies or retry without --offline."
                    } else {
                        "Check Python dependencies with grad doctor."
                    })
                    .to_owned()
            };
            return Err(CliError::general(
                "runtime_failed",
                format!("Local runtime failed ({}). {reason}", result.status),
            ));
        }
    }
    if !result.status.success() {
        return Err(if ctx.out.json {
            CliError::general(
                "runtime_failed",
                "Native runtime failed. See stderr for details.",
            )
        } else {
            CliError::silent_exit(result.status.code().unwrap_or(1))
        });
    }
    sent?;
    if foreground {
        return Ok(None);
    }
    let data: serde_json::Value = serde_json::from_slice(&result.stdout).map_err(|e| {
        CliError::general(
            "runtime_output",
            format!("Invalid native runtime response ({e})"),
        )
    })?;
    Ok(Some(data))
}

pub async fn register(ctx: &Ctx, raw: &str, bundle: &Path) -> CliResult {
    let name = crate::native::library::name(raw)?;
    if !bundle.is_file() {
        return Err(CliError::usage(format!(
            "Bundle file not found: {}",
            bundle.display()
        )));
    }
    let data = invoke(
        ctx,
        &json!({"action":"inspect_bundle","bundle":bundle}),
        Runtime::Standard,
    )
    .await?
    .ok_or_else(|| CliError::usage("No bundle metadata"))?;
    let id = crate::native::library::register(
        &name,
        data["base_model"].as_str().unwrap_or_default(),
        &data,
    )?;
    ctx.out.line(format!("Registered {id}"));
    ctx.out.done(&json!({"model":name,"version":id}))
}

pub async fn run(ctx: &Ctx, request: Value) -> CliResult {
    if request["action"] == "train" {
        return training::run(ctx, request).await;
    }
    if request["action"] == "serve" {
        let path = Path::new(
            request["bundle"]
                .as_str()
                .ok_or_else(|| CliError::usage("A local bundle is required"))?,
        );
        let metadata = path.metadata().map_err(|err| {
            CliError::usage(format!(
                "Cannot open local bundle '{}' ({err})",
                path.display()
            ))
        })?;
        if !metadata.is_file() {
            return Err(CliError::usage(format!(
                "Expected a local bundle file at '{}'",
                path.display()
            )));
        }
    }
    if let Some(data) = invoke(ctx, &request, Runtime::Standard).await? {
        print_result(ctx, &data)?;
    }
    Ok(())
}

fn print_result(ctx: &Ctx, data: &Value) -> CliResult {
    let out = &ctx.out;
    for key in ["artifact", "format", "sha256", "export", "repo"] {
        if let Some(value) = data[key].as_str() {
            out.line(format!("{key}  {value}"));
        }
    }
    out.done(data)
}

#[cfg(unix)]
#[tokio::test]
async fn setup_receives_shutdown_after_a_signal_burst() {
    use rustix::process::Signal;
    let (tx, mut rx) = tokio::sync::broadcast::channel(1);
    tx.send(Signal::INT).unwrap();
    tx.send(Signal::TERM).unwrap();
    assert_eq!(next_signal(&mut rx).await, Some(Signal::TERM));
    drop(tx);
    assert_eq!(next_signal(&mut rx).await, None);
}
