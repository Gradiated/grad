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
    if source == &old && job.report.dataset_sha256.is_empty() {
        // A path alone cannot identify a remounted volume. Only explicit
        // sync may read potentially large archives to recover that identity.
        if !transfers || !job.directory.join("records.sha256").try_exists()? {
            return Ok(None);
        }
        let receipt = dir.join("bundle.sha256");
        let bundle = job.directory.join("artifact.grad.tar.gz");
        if receipt.try_exists()? {
            if !bundle.try_exists()? {
                return Ok(None);
            }
            if !bundle.symlink_metadata()?.is_file()
                || grad_sdk::sha256_file(&bundle)? != fs::read_to_string(receipt)?
            {
                return Err(job.unavailable());
            }
        } else {
            if bundle.try_exists()? || job.report.status != Status::Running {
                return Ok(None);
            }
            let Some(digest) = checkpoints::snapshot(dir)? else {
                return Ok(None);
            };
            job.report.dataset_sha256 = digest;
        }
    }
    let interrupted = job.report.status == Status::Running;
    if interrupted && !recover(&mut job, dir)? {
        return Ok(None);
    }
    if interrupted || source == &old {
        job.save(dir)?;
    }
    // A previous sync may have stopped between saving and removing the
    // parked receipt. Never leave it behind when flush removes the lock.
    if old.try_exists()? {
        fs::remove_file(old)?;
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
    if job.unstarted(dir)? {
        // A crash before the trainer created its snapshot. Leave the
        // receipt dormant in case the volume is simply disconnected.
        return Ok(false);
    }
    let guard = match File::open(job.directory.join(".run.lock")) {
        Ok(file) => Some(file),
        // Older runs predate the lock. New trainers create it before the snapshot.
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(_) => return Err(job.unavailable()),
    };
    if let Some(lock) = &guard {
        if !available(lock.try_lock_shared())? {
            return Ok(false);
        }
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
    Ok(true)
}
