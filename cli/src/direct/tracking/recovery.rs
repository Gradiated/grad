//! Replay an interrupted delivery only after its trainer has stopped.
use super::*;

pub(super) async fn resume(
    client: &Client,
    account: &Owner,
    dir: &Path,
    transfers: bool,
) -> CliResult<Option<Value>> {
    let path = dir.join("state.json");
    // Older CLIs parked receipts here when the training volume was missing.
    let old = dir.join("unstarted.json");
    let lock = match File::options().write(true).open(dir.join("delivery.lock")) {
        Ok(lock) => lock,
        Err(_) if !path.try_exists()? && !old.try_exists()? => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    if !available(lock.try_lock())? || (!transfers && dir.join("rejected").exists()) {
        return Ok(None);
    }
    let source = if path.try_exists()? { &path } else { &old };
    let bytes = match fs::read(source) {
        Ok(bytes) => bytes,
        // A concurrent sync may have finished before we acquired the lock.
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    let mut job: Delivery = serde_json::from_slice(&bytes).map_err(|_| {
        CliError::general(
            "invalid_delivery",
            format!("Cannot read local run state at {}", source.display()),
        )
        .hint("Restore the state file from backup and retry grad runs sync.")
    })?;
    if !job.owner.matches(account) {
        return Ok(None);
    }
    if source == &old {
        fs::rename(old, path)?;
    }
    if job.report.status == Status::Running && !recover(&mut job, dir)? {
        return Ok(None);
    }
    job.flush(client, dir, transfers).await?;
    Ok(Some(
        json!({"run_id":job.report.run_id,"model_import_id":job.validation}),
    ))
}

fn available(result: Result<(), fs::TryLockError>) -> io::Result<bool> {
    match result {
        Ok(()) => Ok(true),
        Err(fs::TryLockError::WouldBlock) => Ok(false),
        Err(fs::TryLockError::Error(e)) => Err(e),
    }
}

// Absence of a bundle means failure only in a verified, idle run directory.
fn recover(job: &mut Delivery, dir: &Path) -> CliResult<bool> {
    let guard = File::open(job.directory.join(".run.lock")).map_err(|_| job.unavailable())?;
    if !available(guard.try_lock_shared())? {
        return Ok(false);
    }
    let bundle = job.directory.join("artifact.grad.tar.gz");
    let complete = match bundle.symlink_metadata() {
        Ok(meta) if meta.is_file() => true,
        Err(e) if e.kind() == io::ErrorKind::NotFound => false,
        _ => return Err(job.unavailable()),
    };
    job.verify_snapshot()?;
    job.report.status = if complete {
        let receipt = dir.join("bundle.sha256");
        if job.owner.models && receipt.try_exists()? {
            job.bundle_sha = Some(fs::read_to_string(receipt)?);
        }
        Status::Completed
    } else {
        Status::Failed
    };
    job.save(dir)?;
    Ok(true)
}
