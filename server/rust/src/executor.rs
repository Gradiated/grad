//! Start the same Python worker used by self-hosted and cloud queues on demand.
//! Its short-lived key is scoped to the worker API and travels over stdin.
use crate::{auth::WorkerKey, Config, ServerError};
use grad_store::Store;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{io, net::SocketAddr, path::PathBuf, process::Stdio, time::Duration};
use tokio::{
    io::AsyncWriteExt,
    process::{Child, Command},
    time::{sleep, timeout},
};
use tokio_util::{sync::CancellationToken, task::AbortOnDropHandle};

pub(crate) struct Executor {
    stop: CancellationToken,
    task: AbortOnDropHandle<()>,
}

impl Executor {
    pub(crate) async fn drain(mut self) {
        self.stop.cancel();
        // The worker has 25s for an emergency checkpoint. Leave time to hand
        // the lease back before forcing a stalled process group to exit.
        if timeout(Duration::from_secs(35), &mut self.task)
            .await
            .is_err()
        {
            eprintln!("Local worker did not drain within 35 seconds. Stopping it.");
            self.task.abort();
            let _ = self.task.await;
        }
    }
}

pub(crate) struct Trainer(pub(crate) Child);

#[cfg(unix)]
impl Trainer {
    fn pid(&self) -> Option<rustix::process::Pid> {
        self.0
            .id()
            .and_then(|id| rustix::process::Pid::from_raw(id as i32))
    }
}

impl Drop for Trainer {
    fn drop(&mut self) {
        self.terminate();
    }
}

impl Trainer {
    pub(crate) fn terminate(&mut self) {
        #[cfg(not(unix))]
        let _ = self.0.start_kill();
        #[cfg(unix)]
        if let Some(pid) = self.pid() {
            let _ = rustix::process::kill_process_group(pid, rustix::process::Signal::KILL);
        }
    }
}

pub(crate) fn start(
    store: Store,
    config: &mut Config,
    addr: SocketAddr,
) -> Result<Executor, ServerError> {
    if !addr.ip().is_loopback() {
        return Err(ServerError::Configuration(
            "The embedded worker requires a loopback listener.",
        ));
    }
    let mut random = [0u8; 32];
    getrandom::fill(&mut random)
        .map_err(|_| ServerError::Configuration("Could not initialize a local worker key"))?;
    let key = hex::encode(random);
    config.workers.push(WorkerKey {
        hash: Sha256::digest(key.as_bytes()).into(),
        kinds: ["train", "trainer", "import"]
            .into_iter()
            .map(String::from)
            .collect(),
    });
    let storage = config.storage_dir.clone();
    let device = config.device.clone();
    let input =
        json!({"action":"local_worker","url":format!("http://{addr}"),"key":key}).to_string();
    let stop = CancellationToken::new();
    let shutdown = stop.clone();
    let task = tokio::spawn(async move {
        while let Some(result) = shutdown.run_until_cancelled(store.needs_worker()).await {
            let delay = match result {
                Ok(true) => {
                    if let Err(e) = launch(storage.clone(), device.clone(), &input, &shutdown).await
                    {
                        eprintln!("Local worker stopped ({e}). Retrying in 5 seconds.");
                    }
                    Duration::from_secs(5)
                }
                Ok(false) => Duration::from_millis(500),
                Err(e) => {
                    eprintln!("Cannot read the local queue ({e}).");
                    Duration::from_secs(5)
                }
            };
            if shutdown.run_until_cancelled(sleep(delay)).await.is_none() {
                break;
            }
        }
    });
    Ok(Executor {
        stop,
        task: AbortOnDropHandle::new(task),
    })
}

async fn launch(
    storage: PathBuf,
    device: Option<String>,
    input: &str,
    shutdown: &CancellationToken,
) -> io::Result<()> {
    let workdir = storage.join("worker");
    let runtime = tokio::task::spawn_blocking(move || {
        grad_runtime::command(
            &storage.join("runtime"),
            device.as_deref(),
            grad_runtime::Runtime::Standard,
        )
    })
    .await??;
    if shutdown.is_cancelled() {
        return Ok(());
    }
    let mut cmd = Command::from(runtime);
    #[cfg(unix)]
    cmd.process_group(0);
    let mut child = Trainer(
        cmd.kill_on_drop(true)
            .env("GRAD_WORKDIR", workdir)
            .env("GRAD_TRAINER_BACKEND", "torch")
            .env("GRAD_POLL_INTERVAL_S", "0.5")
            .env("GRAD_RECLAIM_GRACE_SECONDS", "25")
            .stdin(Stdio::piped())
            .spawn()?,
    );
    let mut stdin = child
        .0
        .stdin
        .take()
        .ok_or_else(|| io::Error::other("Missing worker input"))?;
    stdin.write_all(input.as_bytes()).await?;
    drop(stdin);
    let status = tokio::select! {
        status = child.0.wait() => status?,
        _ = shutdown.cancelled() => {
            // uv forwards SIGTERM to Python. Sending it to the whole group
            // would deliver a second signal and force an immediate exit.
            #[cfg(unix)]
            if let Some(pid) = child.pid() {
                let _ = rustix::process::kill_process(pid, rustix::process::Signal::TERM);
            }
            #[cfg(not(unix))]
            child.0.start_kill()?;
            child.0.wait().await?;
            return Ok(());
        }
    };
    if status.success() {
        Ok(())
    } else {
        Err(io::Error::other(status.to_string()))
    }
}
