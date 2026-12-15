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
    task::JoinHandle,
};
pub struct Executor(JoinHandle<()>);
impl Drop for Executor {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Stop uv and all trainer subprocesses as soon as the lease or the server goes away.
struct Trainer(Child);
impl Drop for Trainer {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Some(pid) = self
            .0
            .id()
            .and_then(|id| rustix::process::Pid::from_raw(id as i32))
        {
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
    Ok(Executor(tokio::spawn(async move {
        loop {
            match store.needs_worker().await {
                Ok(true) => {
                    if let Err(e) = launch(storage.clone(), device.clone(), &input).await {
                        eprintln!("Local worker stopped ({e}). Retrying in 5 seconds.");
                    }
                    tokio::time::sleep(Duration::from_secs(5)).await;
                }
                Ok(false) => tokio::time::sleep(Duration::from_millis(500)).await,
                Err(e) => {
                    eprintln!("Cannot read the local queue ({e}).");
                    tokio::time::sleep(Duration::from_secs(5)).await;
                }
            }
        }
    })))
}

async fn launch(storage: PathBuf, device: Option<String>, input: &str) -> io::Result<()> {
    let workdir = storage.join("worker");
    let runtime = tokio::task::spawn_blocking(move || {
        let mode = if device.as_deref().is_some_and(|id| id.starts_with("cuda")) {
            grad_runtime::Runtime::Nf4
        } else {
            grad_runtime::Runtime::Standard
        };
        grad_runtime::command(&storage.join("runtime"), device.as_deref(), mode)
    })
    .await??;
    let mut cmd = Command::from(runtime);
    #[cfg(unix)]
    cmd.process_group(0);
    let mut child = Trainer(
        cmd.kill_on_drop(true)
            .env("GRAD_WORKDIR", workdir)
            .env("GRAD_TRAINER_BACKEND", "torch")
            .env("GRAD_POLL_INTERVAL_S", "0.5")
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
    let status = child.0.wait().await?;
    if status.success() {
        Ok(())
    } else {
        Err(io::Error::other(status.to_string()))
    }
}
