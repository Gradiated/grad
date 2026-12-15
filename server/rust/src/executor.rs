//! One local execution slot. The store fences every update by lease and attempt.
//! Python owns model execution and emits a JSON metric per line on stdout.
use grad_store::{Claim, Store, StoreError};
use serde_json::json;
use std::{
    io,
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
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

pub fn start(store: Store, storage: PathBuf, device: Option<String>) -> Executor {
    let id = format!("local-{}", uuid::Uuid::new_v4());
    Executor(tokio::spawn(async move {
        loop {
            match store.claim_run(&id).await {
                Ok(Some(claim)) => {
                    if let Err(err) = execute(&store, &storage, device.as_deref(), claim).await {
                        eprintln!("Cannot finish Grad job: {err}");
                    }
                }
                Ok(None) => (),
                Err(err) => eprintln!("Cannot claim Grad job: {err}"),
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    }))
}

enum Outcome {
    Completed,
    Budget,
    LostLease,
}

async fn execute(
    store: &Store,
    root: &Path,
    device: Option<&str>,
    mut claim: Claim,
) -> Result<(), StoreError> {
    let records = std::mem::take(&mut claim.records);
    let mut staging = tokio::task::spawn_blocking(move || -> io::Result<_> {
        let work = tempfile::tempdir()?;
        let file = std::fs::File::create_new(work.path().join("records.json"))?;
        let mut writer = std::io::BufWriter::new(file);
        serde_json::to_writer(&mut writer, &records)?;
        std::io::Write::flush(&mut writer)?;
        Ok(work)
    });
    let mut renewal = tokio::time::interval(Duration::from_secs(10));
    let staged = loop {
        tokio::select! {
            result = &mut staging => break result,
            _ = renewal.tick() => {
                if !store.heartbeat(&claim).await? {
                    return Ok(());
                }
            }
        }
    };
    let Ok(Ok(work)) = staged else {
        return store
            .complete(&claim, Err("Unable to stage training records"))
            .await;
    };
    match train(store, root, device, &claim, work.path()).await {
        Ok(Outcome::Completed) => {
            store
                .complete(&claim, Ok(&work.path().join("artifact.grad.tar.gz")))
                .await
        }
        Ok(Outcome::Budget) => store.stop_budget(&claim).await,
        Ok(Outcome::LostLease) => Ok(()),
        Err(message) => store.complete(&claim, Err(message)).await,
    }
}

async fn train(
    store: &Store,
    root: &Path,
    device: Option<&str>,
    claim: &Claim,
    work: &Path,
) -> Result<Outcome, &'static str> {
    let request = json!({
        "action":"execute","run_id":claim.id,"config":claim.config,
        "max_cost_usd":claim.max_cost_usd,"price":claim.price_per_million_tokens,
        "directory":work,"records_path":work.join("records.json")
    });
    let mode = if claim.config["adapter"]["quantization"] == "nf4" {
        grad_runtime::Runtime::Nf4
    } else {
        grad_runtime::Runtime::Standard
    };
    let runtime = grad_runtime::command(&root.join("runtime"), device, mode)
        .map_err(|_| "Cannot prepare Python runtime")?;
    let mut cmd = Command::from(runtime);
    #[cfg(unix)]
    cmd.process_group(0);
    let mut trainer = Trainer(
        cmd.kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|_| "Cannot start trainer. Install uv or set GRAD_TRAINER_PYTHON.")?,
    );
    let mut input = trainer.0.stdin.take().ok_or("Missing trainer input")?;
    let mut output =
        BufReader::new(trainer.0.stdout.take().ok_or("Missing trainer output")?).lines();
    let mut tick = tokio::time::interval(Duration::from_secs(2));
    let run = async {
        input
            .write_all(request.to_string().as_bytes())
            .await
            .map_err(|_| "Cannot start training")?;
        drop(input);
        while let Some(line) = output
            .next_line()
            .await
            .map_err(|_| "Cannot read trainer output")?
        {
            let metric = serde_json::from_str(&line).map_err(|_| "Invalid training metric")?;
            store
                .metric(claim, &metric)
                .await
                .map_err(|_| "Unable to save training metric")?;
        }
        let status = trainer
            .0
            .wait()
            .await
            .map_err(|_| "Cannot wait for trainer")?;
        match status.code() {
            Some(0) => Ok(Outcome::Completed),
            Some(42) => Ok(Outcome::Budget),
            _ => Err("Python trainer failed. Check the local server logs."),
        }
    };
    tokio::pin!(run);
    loop {
        tokio::select! {
            result = &mut run => return result,
            _ = tick.tick() => {
                if !store.heartbeat(claim).await.map_err(|_|"Unable to renew job lease")? {
                    return Ok(Outcome::LostLease);
                }
            }
        }
    }
}
