//! Control requests use the account. Only the machine credential reaches the trainer.
use super::Ctx;
use crate::{
    cli::WorkerCmd,
    output::{CliError, CliResult},
};
use grad_sdk::{Client, RegisteredWorker, WorkerRegistration};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, io::Write, process::Stdio, time::Duration};
use tokio::io::AsyncWriteExt;

pub(super) fn validate_name(name: &str) -> CliResult {
    let valid = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    if name.len() > 64
        || !name.bytes().next().is_some_and(valid)
        || !name
            .bytes()
            .all(|b| valid(b) || matches!(b, b'.' | b'-' | b'_'))
        || matches!(name, "local" | "cloud" | "auto")
    {
        return Err(CliError::usage(
            "Use a private worker name such as lab-gpu (lowercase, up to 64 characters).",
        ));
    }
    Ok(())
}

pub(super) async fn lookup(c: &Client, name: &str) -> CliResult<RegisteredWorker> {
    c.workers().await?.data.into_iter().find(|w|w.name==name)
        .ok_or_else(||CliError::usage("Unknown training machine. Check grad worker list or run grad worker start --name NAME on that machine."))
}

fn activity(worker: &RegisteredWorker) -> String {
    if let Some(run) = &worker.active_run_id {
        return format!("training · grad runs watch {run}");
    }
    match &worker.last_seen_at {
        Some(time) => format!("last poll {time}"),
        None => "waiting for first poll".into(),
    }
}

pub async fn compute(ctx: &Ctx) -> CliResult {
    let mut resources = vec![json!({"name":"local","kind":"local"})];
    ctx.out.line("local   this machine");
    let c = ctx.client().await?;
    if c.current_token().is_some() {
        if super::cloud_endpoint(c.base_url()) {
            resources.push(json!({"name":"cloud","kind":"managed"}));
            ctx.out.line("cloud   managed training");
        }
        for w in c.workers().await?.data {
            ctx.out
                .line(format!("{}   private · {}", w.name, activity(&w)));
            resources.push(json!({
                "name":w.name, "kind":"registered", "id":w.id,
                "last_seen_at":w.last_seen_at, "active_run_id":w.active_run_id
            }));
        }
    }
    ctx.out.done(&resources)
}

pub async fn run(ctx: &Ctx, action: WorkerCmd) -> CliResult {
    if let WorkerCmd::Start { name, .. } = &action {
        validate_name(name)?;
        endpoint(ctx.client_sync()?.base_url())?;
    }
    if ctx.client_sync()?.current_token().is_none() {
        if !matches!(action, WorkerCmd::Start { .. })
            || ctx.global.is_non_interactive()
            || ctx.out.json
        {
            return Err(CliError::usage(
                "Run grad login --device to manage private training machines.",
            ));
        }
        super::auth::login(
            ctx,
            crate::cli::LoginArgs {
                device: true,
                oauth: true,
                api_key_stdin: false,
                no_verify: false,
                no_browser: true,
                scope: None,
                client_id: std::env::var("GRAD_OAUTH_CLIENT_ID").ok(),
            },
        )
        .await?;
    }
    let c = ctx.client().await?;
    match action {
        WorkerCmd::Drain { name } => {
            validate_name(&name)?;
            let (_, dir) = worker_location(&c, &name).await?;
            if !dir.join("credential").is_file() {
                return Err(CliError::usage(
                    "Run drain on the machine that started this worker.",
                ));
            }
            fs::write(dir.join("drain"), b"")?;
            ctx.out.line(format!("{name} will stop after its current job. Run grad worker start --name {name} to resume."));
            ctx.out.done(&json!({"draining":name}))
        }
        WorkerCmd::List => {
            let list = c.workers().await?;
            for w in &list.data {
                ctx.out.line(format!("{}   {}", w.name, activity(w)));
            }
            if list.data.is_empty() {
                ctx.out.line(
                    "No machines yet. Run grad worker start --name NAME on your training machine.",
                );
            }
            ctx.out.done(&list)
        }
        WorkerCmd::Revoke { name } => {
            validate_name(&name)?;
            let w = lookup(&c, &name).await?;
            c.revoke_worker(&w.id).await?;
            ctx.out
                .line(format!("Revoked {name} and cancelled any unfinished runs."));
            ctx.out.done(&json!({"revoked":w.id}))
        }
        WorkerCmd::Start {
            name,
            device,
            detach,
        } => start(ctx, &c, name, device, detach).await,
    }
}

fn workspace_key(base: &str) -> &str {
    base.trim_end_matches('/').trim_end_matches("/v1")
}

fn endpoint(base: &str) -> CliResult<String> {
    let url = url::Url::parse(workspace_key(base))
        .map_err(|_| CliError::usage("Invalid workspace URL."))?;
    if !(url.scheme() == "https"
        || url.scheme() == "http"
            && matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]")))
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(CliError::usage(
            "Private training requires an HTTPS workspace URL or loopback for development.",
        ));
    }
    // Give Python the exact host we validated, including normalized IPv4 literals.
    Ok(url.as_str().trim_end_matches('/').to_owned())
}

async fn worker_location(c: &Client, name: &str) -> CliResult<(String, std::path::PathBuf)> {
    let url = endpoint(c.base_url())?;
    // Keep existing credential directories keyed by the saved workspace spelling.
    let key = workspace_key(c.base_url());
    let owner = c
        .whoami()
        .await?
        .execution_identity
        .ok_or_else(|| CliError::usage("Sign in to a server supporting private training."))?;

    let home = crate::local::data_dir()?;
    let dir = home
        .join("workers")
        .join(hex::encode(Sha256::digest(format!(
            "{key}\n{owner}\n{name}"
        ))));
    Ok((url, dir))
}

async fn start(
    ctx: &Ctx,
    c: &Client,
    name: String,
    device: Option<String>,
    detach: bool,
) -> CliResult {
    validate_name(&name)?;
    let (url, dir) = worker_location(c, &name).await?;
    crate::local::private_dir(&dir)?;
    let setup = fs::File::create(dir.join("register.lock"))?;
    let registration = setup.try_lock();
    // Fail fast before starting another Python runtime. The trainer still
    // takes the exclusive lock itself to arbitrate concurrent starts.
    if let Ok(lock) = fs::File::options()
        .write(true)
        .open(dir.join("jobs/worker.lock"))
    {
        if matches!(lock.try_lock(), Err(fs::TryLockError::WouldBlock)) {
            return Err(CliError::usage(format!(
                "{name} is already running on this machine. Check `grad worker list` or run `grad worker drain {name}` to stop it after the current job."
            )));
        }
    }
    registration.map_err(|_| {
        CliError::usage(format!(
            "{name} is already starting on this machine. Check `grad worker list` for readiness."
        ))
    })?;
    let key = dir.join("credential");
    let existing = if c.workers().await?.data.iter().any(|w| w.name == name) {
        Some(fs::read_to_string(&key).map_err(|_| {
            CliError::usage("This name is registered on another machine. Choose a different name or revoke the old registration.")
        })?)
    } else {
        None
    };
    if std::env::var_os("GRAD_TRAINER_PYTHON").is_none() {
        ctx.out.note(
            "Preparing the training environment. The first run may download Python and PyTorch.",
        );
    }
    let prepare = crate::direct::trainer_command(
        ctx,
        device.as_deref(),
        grad_runtime::Runtime::Worker,
        false,
        !detach,
    );
    tokio::pin!(prepare);
    let mut cmd = loop {
        match tokio::time::timeout(Duration::from_secs(30), &mut prepare).await {
            Ok(result) => break result?,
            Err(_) => ctx
                .out
                .note("Still preparing the training environment. Press Ctrl-C to cancel."),
        }
    };
    let token = if let Some(token) = existing {
        token
    } else {
        let token = format!("gradwr_{}", crate::oauth::random_base64url(32));
        let mut file = tempfile::NamedTempFile::new_in(&dir)?;
        file.write_all(token.as_bytes())?;
        file.persist(&key).map_err(|e| e.error)?;
        token
    };
    let w = c
        .register_worker(&WorkerRegistration {
            name: name.clone(),
            token_sha256: hex::encode(Sha256::digest(token.as_bytes())),
        })
        .await.map_err(|e| if e.status()==409 {
            CliError::usage("Worker name already registered. Choose a different name or revoke the old registration with grad worker revoke NAME.")
        } else {e.into()})?;
    cmd.env("GRAD_COMPUTE_LOCK", crate::native::reservation_path()?)
        .env("GRAD_DRAIN_PATH", dir.join("drain"))
        .env("GRAD_WORKER_ID", &w.id)
        .env("GRAD_WORKER_KINDS", "train")
        .env("GRAD_WORKDIR", dir.join("jobs"))
        .env("GRAD_TRAINER_BACKEND", "torch")
        .env("GRAD_DEV_MODELS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::null());
    let log = dir.join("worker.log");
    let generation = crate::oauth::random_base64url(16);
    if detach {
        cmd.env("GRAD_WORKER_START_ID", &generation);
    }
    // The CLI forwards foreground signals once, including a supervisor's
    // PID-only SIGTERM. Detached workers have an independent lifetime.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    if detach {
        cmd.stderr(
            fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&log)?,
        );
    }
    // Let Python detect an abrupt SSH disconnect or SIGKILL of the CLI.
    let mut input =
        json!({"action":"local_worker","url":url,"key":token,"device":device,"registered":true});
    let _lifetime = if detach {
        None
    } else {
        let lock = tempfile::NamedTempFile::new_in(&dir)?;
        lock.as_file().lock()?;
        input["parent_lock"] = json!(lock.path());
        Some(lock)
    };
    let mut child = tokio::process::Command::from(cmd)
        .kill_on_drop(!detach)
        .spawn()?;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.to_string().as_bytes())
        .await?;
    ctx.out.note(format!(
        "Starting {name} · submit with grad train --compute {name}"
    ));
    if detach {
        for _ in 0..120 {
            if child.try_wait()?.is_some() {
                return Err(CliError::usage(format!(
                    "Worker exited during startup. Check {}",
                    log.display()
                )));
            }
            // A busy GPU prevents claims. Only the child holding this
            // registration's lock can acknowledge this startup generation.
            if fs::read_to_string(dir.join("ready")).as_deref().ok() == Some(generation.as_str()) {
                ctx.out
                    .line(format!("{name} started. Logs in {}", log.display()));
                return ctx
                    .out
                    .done(&json!({"worker":w,"log":log,"pid":child.id()}));
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
        return Err(CliError::usage(format!(
            "Worker is still starting. Check grad worker list and {}",
            log.display()
        )));
    }
    // Keep the registration lock until the worker has acquired its own
    // lock. A foreground start owns the registration until it exits.
    #[cfg(unix)]
    let mut shutdown = ctx.shutdown.subscribe();
    #[cfg(unix)]
    let status = loop {
        tokio::select! {
            result = child.wait() => break result?,
            Some(signal) = crate::direct::next_signal(&mut shutdown) => {
                if let Some(pid) = child.id().and_then(|id| rustix::process::Pid::from_raw(id as i32)) {
                    // Once training, a lost terminal should trigger the same
                    // checkpoint and hand-back as a supervisor shutdown.
                    use rustix::process::Signal;
                    let forwarded = if signal == Signal::HUP { Signal::TERM } else { signal };
                    let _ = rustix::process::kill_process(pid, forwarded);
                }
            }
        }
    };
    #[cfg(not(unix))]
    let status = child.wait().await?;
    if !status.success() {
        return Err(CliError::usage(
            "Training worker stopped. Check the diagnostics above.",
        ));
    }
    ctx.out.done(&w)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn outbound_registration_requires_tls_except_loopback() {
        assert_eq!(
            endpoint("https://lab.example/api/v1/").unwrap(),
            "https://lab.example/api"
        );
        for host in [
            "127.0.0.1",
            "127.1",
            "2130706433",
            "0x7f000001",
            "0177.0.0.1",
        ] {
            assert_eq!(
                endpoint(&format!("http://{host}:8080/v1")).unwrap(),
                "http://127.0.0.1:8080"
            );
        }
        for url in [
            "http://lab.example",
            "http://localhost.example",
            "https://user@lab.example",
            "https://lab.example?t=secret",
        ] {
            assert!(endpoint(url).is_err());
        }
    }
}
