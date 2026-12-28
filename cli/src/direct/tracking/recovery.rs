//! Replay an interrupted delivery only after its trainer has stopped.
use super::*;

fn delivery_lock(dir: &Path) -> io::Result<Option<File>> {
    // Restore a missing lock file, but never proceed without the lock.
    let file = File::options()
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join("delivery.lock"))?;
    Ok(available(file.try_lock())?.then_some(file))
}

pub(super) async fn resume(
    ctx: &Ctx,
    client: &Client,
    account: &Owner,
    dir: &Path,
    transfers: bool,
) -> CliResult<Option<Value>> {
    let path = dir.join("state.json");
    // Older CLIs parked receipts here when the training volume was missing.
    let old = dir.join("unstarted.json");
    if (!transfers && dir.join("rejected").exists())
        || (!path.try_exists()? && !old.try_exists()?)
    {
        return Ok(None);
    }
    let _lock = match delivery_lock(dir) {
        Ok(Some(file)) => file,
        Ok(None) => return Ok(None),
        Err(e) if !transfers || e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(CliError::general(
                "delivery_lock",
                format!("Cannot lock pending delivery at {}. {e}", dir.display()),
            )
            .hint("Check write access and filesystem lock support, then retry grad runs sync."))
        }
    };
    let source = if path.try_exists()? { &path } else { &old };
    let bytes = match fs::read(source) {
        Ok(bytes) => bytes,
        // A concurrent flush may have removed the journal just before
        // we created the lock. Clean up while we still hold it.
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if !path.try_exists()? && !old.try_exists()? {
                let _ = fs::remove_file(dir.join("delivery.lock"));
                let _ = fs::remove_dir(dir);
            }
            return Ok(None);
        }
        Err(e) => return Err(e.into()),
    };
    let mut job: Delivery = match serde_json::from_slice(&bytes) {
        Ok(job) => job,
        // A damaged receipt has no verifiable owner. Keep it intact and
        // report it on explicit sync, not during unrelated account activity.
        Err(_) if !transfers => return Ok(None),
        Err(_) => return Err(CliError::general(
            "invalid_delivery",
            format!("Cannot read local run state at {}", source.display()),
        )
        .hint("Restore the state file or move its directory to a private backup outside device-reports, then retry grad runs sync.")),
    };
    if !job.owner.matches(account) {
        return Ok(None);
    }
    let parked = source == &old;
    if job.report.status == Status::Running || parked || job.report.dataset_sha256.is_empty() {
        if !recover(ctx, &mut job, dir, parked, transfers)? {
            return Ok(None);
        }
        job.save(dir)?;
    }
    // A previous sync may have stopped between saving and removing the
    // parked receipt. Never leave it behind when flush removes the lock.
    if old.try_exists()? {
        fs::remove_file(old)?;
    }
    let result = job.flush(client, dir, transfers).await;
    checkpoints::warn_expired(ctx, dir);
    result?;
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

// Keep the trainer idle throughout local validation, but release the
// shared lock before any network transfers.
fn recover(
    ctx: &Ctx,
    job: &mut Delivery,
    dir: &Path,
    parked: bool,
    transfers: bool,
) -> CliResult<bool> {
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
    if job.report.dataset_sha256.is_empty() {
        // Either journal can predate the first metric report. Only explicit
        // sync may read large archives to recover the original fingerprint.
        if !transfers && (parked || checkpoints::remaining(dir) != Some(0)) {
            return Ok(false);
        }
        let records = job.directory.join("records.sha256");
        let receipt = dir.join("bundle.sha256");
        let bundle = job.directory.join("artifact.grad.tar.gz");
        let has_receipt = receipt.try_exists()?;
        if parked && has_receipt {
            if !bundle.try_exists()? {
                return Ok(false);
            }
            if !records.try_exists()? {
                let mut error = job.unavailable();
                error
                    .message
                    .push_str(". The dataset fingerprint (records.sha256) is missing.");
                return Err(error);
            }
            if !bundle.symlink_metadata()?.is_file()
                || grad_sdk::sha256_file(&bundle)? != fs::read_to_string(receipt)?
            {
                return Err(job.unavailable());
            }
        } else if parked && !records.try_exists()? {
            return Ok(false);
        }
        let expects_model =
            job.owner.models && job.report.config.adapter.merge_on_export != Some(true);
        if parked && !has_receipt && expects_model && bundle.try_exists()? {
            ctx.out.warn(format!(
                "Skipped {}. Restore its missing model digest (bundle.sha256) in {} and retry grad runs sync.",
                job.report.run_id, dir.display()
            ));
            return Ok(false);
        }
        if let Some(digest) = checkpoints::snapshot(dir)? {
            job.report.dataset_sha256 = digest;
            job.verify_snapshot()?;
        } else if parked && !has_receipt {
            ctx.out.warn(format!(
                "Skipped {}. No saved model digest or checkpoint can verify this run. Its pending files remain in {}.",
                job.report.run_id, dir.display()
            ));
            return Ok(false);
        }
    }
    if job.report.status != Status::Running {
        return Ok(true);
    }
    // A crash before any snapshot can look like a disconnected volume.
    if job.unstarted(dir)? {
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
    Ok(true)
}
