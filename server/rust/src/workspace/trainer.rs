//! A separate process owns the device lock and trainer process group. Its
//! stdin is a pipe from the API. Cancellation, shutdown and SIGKILL all close
//! the same pipe, including while the trainer isn't emitting any metrics.
use crate::executor::Trainer;
use grad_runtime::Runtime;
use std::{
    fs::File,
    io::{self, Read},
    path::Path,
    process::Stdio,
};
use tokio::{io::AsyncWriteExt, process::Command, sync::oneshot};

pub async fn supervise(root: &Path) -> io::Result<()> {
    let mut request = String::new();
    io::stdin().read_line(&mut request)?;
    if !request.ends_with('\n') {
        return Err(io::Error::other("Incomplete trainer request"));
    }
    let (closed, mut owner) = oneshot::channel();
    std::thread::spawn(move || {
        let _ = io::stdin().read_exact(&mut [0]);
        let _ = closed.send(());
    });

    let device = File::create(root.join("trainer.lock"))?;
    device.lock()?;
    let job: serde_json::Value = serde_json::from_str(&request)?;
    let mode = if job["config"]["adapter"]["quantization"] == "nf4" {
        Runtime::Nf4
    } else {
        Runtime::Standard
    };
    let cache = root
        .parent()
        .ok_or_else(|| io::Error::other("Missing runtime directory"))?
        .join("runtime");
    let mut cmd = Command::from(grad_runtime::command(&cache, None, mode)?);
    if owner.try_recv().is_ok() {
        return Ok(());
    }
    #[cfg(unix)]
    cmd.process_group(0);
    let mut trainer = Trainer(cmd.kill_on_drop(true).stdin(Stdio::piped()).spawn()?);
    let mut input = trainer.0.stdin.take().expect("piped trainer stdin");
    let run = async {
        input.write_all(request.as_bytes()).await?;
        drop(input);
        let status = trainer.0.wait().await?;
        if !status.success() {
            return Err(io::Error::other(format!("Trainer exited with {status}")));
        }
        Ok(())
    };
    tokio::select! {
        result = run => result,
        _ = &mut owner => {
            trainer.terminate();
            trainer.0.wait().await?;
            Ok(())
        }
    }
}
