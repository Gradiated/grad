//! Replay an interrupted delivery only after its trainer has stopped.
use super::*;
use std::io::Read;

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
    replay: Replay<'_>,
) -> CliResult<Option<Value>> {
    let transfers = !matches!(replay, Replay::Automatic);
    let transfer_mode = if transfers {
        Transfers::Recovered
    } else {
        Transfers::Deferred
    };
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
    let missing_snapshot = job.report.dataset_sha256.is_empty();
    // Never touch a disconnected training volume for an unbound receipt.
    if !transfers && missing_snapshot && !dir.join("records.sha256").try_exists()? {
        return Ok(None);
    }
    let parked = source == &old;
    let (expected, discard) = match replay {
        Replay::Run {
            id,
            digest,
            discard,
        } => {
            if job.report.run_id != id.to_ascii_lowercase() {
                return Err(CliError::usage(
                    "The saved delivery belongs to a different run.",
                ));
            }
            (digest, discard)
        }
        _ => (None, false),
    };
    if job.recovery.is_some() {
        if expected.is_some_and(|sha| !sha.eq_ignore_ascii_case(&job.report.dataset_sha256)) {
            return Err(CliError::usage(
                "The supplied dataset SHA-256 does not match the saved run.",
            ));
        }
        if matches!(job.recovery, Some(Recovery::Reconciling(_))) {
            if !transfers {
                ctx.out.warn_once(
                    source,
                    dir.join("recovery-notice"),
                    format!(
                        "Run grad runs sync {} to finish interrupted metric recovery.",
                        job.report.run_id
                    ),
                );
                return Ok(None);
            }
            let closed = workspace_closed(client, &job.report).await?;
            salvage(client, dir, &mut job, None, closed, Recovery::Salvaged).await?;
        }
        remove_parked(&old)?;
        job.finish_transfers(client, dir, transfer_mode).await?;
        checkpoints::warn_expired(ctx, dir);
        return Ok(Some(
            json!({"run_id":job.report.run_id,"discarded_unsynced_metrics":job.recovery == Some(Recovery::Salvaged),"model_import_id":job.validation}),
        ));
    }
    let deleted = discard && !job.directory.try_exists()?;
    if deleted && parked {
        return Err(CliError::usage(
            "Restore this interrupted run before syncing it.",
        ));
    }
    if deleted && expected.is_some() {
        return Err(CliError::usage(
            "--dataset-sha256 cannot be used without the original run directory.",
        ));
    }
    if job.report.status == Status::Running
        && !parked
        && (!missing_snapshot
            || !checkpoints::is_empty(dir)
            || dir.join("bundle.sha256").try_exists()?)
        && !job.directory.try_exists()?
    {
        return Err(job.unavailable().hint(format!(
            "Restore the original run directory to verify how training ended. If permanently deleted, move {} to a private backup outside device-reports to stop retries. This leaves the workspace run open.", dir.display()
        )));
    }
    if !deleted
        && !parked
        && matches!(job.report.status, Status::Failed | Status::Cancelled)
        && !job.directory.try_exists()?
    {
        return Err(job.unavailable().hint(format!(
            "Reconnect the drive and retry grad runs sync {}. Only if the directory was permanently deleted, use grad runs sync {} --discard-unsynced-metrics to finish without the missing metrics.",
            job.report.run_id, job.report.run_id
        )));
    }
    let recovering = job.report.status == Status::Running || parked || missing_snapshot;
    if !deleted && recovering && !recover(ctx, &mut job, dir, parked, replay)? {
        return Ok(None);
    }
    if expected.is_some_and(|sha| !sha.eq_ignore_ascii_case(&job.report.dataset_sha256)) {
        return Err(CliError::usage(
            "The supplied dataset SHA-256 does not match the saved run. Check the original backup and restore the matching run directory.",
        ));
    }
    let interrupted = matches!(job.report.status, Status::Failed | Status::Cancelled);
    let interrupted_without_model =
        interrupted && job.bundle_sha.is_none() && !dir.join("bundle.sha256").try_exists()?;
    if discard && interrupted && !interrupted_without_model {
        return Err(CliError::usage(
            "A trained model receipt conflicts with the failed or cancelled status. Restore the original run and model receipt before discarding metrics.",
        ));
    }
    if discard && !interrupted_without_model && (job.report.status != Status::Completed || deleted)
    {
        return Err(CliError::usage(
            "Restore the original run directory and verify the training outcome before discarding metrics.",
        ));
    }
    let completed = job.report.status == Status::Completed && job.validation.is_none();
    let needs_step = job.needs_final_step();
    // Only explicit recovery may scan an archive. Current trainers save
    // the actual step separately so background replay needs only metrics.
    if needs_step && !transfers {
        // Expired checkpoints can outlive the receipt in this directory.
        ctx.out.warn_once(
            source,
            dir.join("step-notice"),
            format!(
                "Run grad runs sync {} to verify the final step from the local model bundle.",
                job.report.run_id
            ),
        );
        job.flush(client, dir, Transfers::Deferred).await?;
        return Ok(None);
    }
    let bundle = job.directory.join("artifact.grad.tar.gz");
    if completed && transfers {
        if let Some(sha) = &job.bundle_sha {
            if !bundle.symlink_metadata().is_ok_and(|m| m.is_file())
                || ((needs_step || discard)
                    && grad_sdk::sha256_file(&bundle).map_err(|_| job.unavailable())? != *sha)
            {
                return Err(job.unavailable());
            }
        }
    }
    if needs_step {
        job.final_step = Some(bundle_step(&bundle).map_err(|_| job.unavailable())?);
    }
    // A terminal ACK can be lost. In that case the server will verify
    // the original execution on an empty replay. No log is needed.
    let closed = (discard || (transfers && interrupted_without_model))
        && workspace_closed(client, &job.report).await?;
    let verify_log = !discard && !closed;
    // A checkpoint is a lower bound, even if the trainer never exported a
    // model. Do not persist an inferred failure while a restore is incomplete.
    if interrupted && verify_log {
        if let Err(error) = verify_log_end(&job) {
            if !transfers && error.code == "incomplete_metrics" {
                ctx.out.warn_once(source, dir.join("metrics-notice"), format!(
                    "Workspace delivery pending for {}. Restore the full log, or run grad runs sync {} --discard-unsynced-metrics if the final row is permanently lost.",
                    job.report.run_id, job.report.run_id
                ));
                return Ok(None);
            }
            return Err(error);
        }
        if let Some(step) = checkpoints::latest_step(dir)?.max(job.backed_up_step) {
            // A stopped trainer can prove a damaged row is at the true end.
            require_metrics(&job, step as u64, transfers || job.final_bytes.is_some())?;
        }
    }
    if verify_log {
        if recovering || needs_step {
            job.save(dir)?;
        }
        if let Some(step) = job.final_step {
            require_metrics(&job, step, false)?;
        }
    }
    if discard || closed {
        let boundary = salvage_boundary(&mut job, dir, deleted, closed)?;
        let outcome = if discard {
            Recovery::Salvaged
        } else {
            Recovery::Confirmed
        };
        salvage(client, dir, &mut job, boundary, closed, outcome).await?;
    }
    // Never leave an older receipt behind when flush removes the lock.
    remove_parked(&old)?;
    let result = job.flush(client, dir, transfer_mode).await;
    checkpoints::warn_expired(ctx, dir);
    result?;
    let mut result = json!({"run_id":job.report.run_id,"model_import_id":job.validation});
    if job.recovery.is_some() {
        result["discarded_unsynced_metrics"] = json!(job.recovery == Some(Recovery::Salvaged));
    }
    Ok(Some(result))
}

fn verify_log_end(job: &Delivery) -> CliResult {
    let len = job.log_bytes()?;
    if let Some(expected) = job.final_bytes {
        if len != Some(expected) {
            return Err(job.unavailable().hint(format!(
                "Restore the full metrics.jsonl and retry grad runs sync. If the missing rows are permanently lost, use grad runs sync {} --discard-unsynced-metrics.", job.report.run_id
            )));
        }
    } else if len.is_some_and(|n| n > 0) {
        let path = job.directory.join("metrics.jsonl");
        let mut file = File::open(&path).map_err(|_| job.unavailable())?;
        let mut last = [0];
        file.seek(io::SeekFrom::End(-1))
            .and_then(|_| file.read_exact(&mut last))
            .map_err(|_| job.unavailable())?;
        if last[0] != b'\n' {
            return Err(CliError::general("incomplete_metrics",
                format!("The last row of {} is incomplete.", path.display()))
                .hint(format!("Restore the full log and retry grad runs sync. If the last row was permanently lost, use grad runs sync {} --discard-unsynced-metrics to keep only complete rows.", job.report.run_id)));
        }
    }
    Ok(())
}

fn remove_parked(old: &Path) -> io::Result<()> {
    match fs::remove_file(old) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

// A valid receipt takes precedence. Only explicit sync may open an archive
// when the fingerprint was lost or torn during publication.
fn saved_digest(dir: &Path, replay: Replay<'_>) -> CliResult<Option<String>> {
    match fs::read_to_string(dir.join("records.sha256")) {
        Ok(hash) if hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()) => {
            return Ok(Some(hash))
        }
        Err(e)
            if !matches!(
                e.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::InvalidData
            ) =>
        {
            return Err(CliError::general(
                "run_unavailable",
                format!("Cannot read {}. {e}", dir.join("records.sha256").display()),
            )
            .hint("Check access to the saved dataset fingerprint and retry grad runs sync."))
        }
        _ => {}
    }
    if matches!(replay, Replay::Automatic) {
        return Ok(None);
    }
    checkpoints::snapshot(dir, replay.has_trusted_digest())
}

// Only an explicit, single-run request can close the cursor without the log.
// Never infer an outcome or discard a model when the training drive is absent.
fn salvage_boundary(
    job: &mut Delivery,
    dir: &Path,
    deleted: bool,
    closed: bool,
) -> CliResult<Option<u64>> {
    if deleted {
        if job.report.dataset_sha256.is_empty() {
            job.report.dataset_sha256 = saved_digest(dir, Replay::All)?.unwrap_or_default();
        }
        let digest = &job.report.dataset_sha256;
        if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(job.unavailable().hint(format!(
                "Restore the original records.sha256 or a recovery checkpoint in {} and retry.",
                dir.display()
            )));
        }
        Ok(None)
    } else {
        job.verify_snapshot()?;
        if closed {
            return Ok(None);
        }
        let length = job.log_bytes()?;
        if let (Some(actual), Some(limit)) = (length, job.final_bytes) {
            if actual > limit {
                return Err(job.unavailable().hint(format!(
                    "metrics.jsonl exceeds the trainer's recorded length of {limit} bytes. Restore the original log and retry grad runs sync."
                )));
            }
        }
        Ok(length)
    }
}

async fn workspace_closed(client: &Client, report: &DeviceRunReport) -> CliResult<bool> {
    match client.runs().get(&report.run_id).await {
        Ok(run) if run.status == grad_sdk::RunStatus::Running => Ok(false),
        Ok(run) if run.status.as_str() == report.status.as_str() => Ok(true),
        Ok(run) => Err(CliError::usage(format!(
            "Workspace run {} is {}, but the local receipt says {}.",
            report.run_id, run.status.as_str(), report.status.as_str()
        )).hint(format!("Check grad runs get {} and restore the matching local run and receipt before retrying grad runs sync.", report.run_id))),
        Err(e) if e.status() == 404 => Ok(false),
        Err(e) => Err(e.into()),
    }
}

// A restored log can shift or lose any row, even before the saved byte
// position. Only explicit recovery rescans it and compares the complete
// wire payload, including repeated optimizer steps after an OOM retry.
fn recovered_metrics(job: &mut Delivery, boundary: Option<u64>) -> CliResult<Vec<DeviceMetric>> {
    let mut pending = Vec::new();
    if let Some(limit) = boundary {
        job.position = 0;
        loop {
            let (points, end) = job.metric_batch(MetricMode::Salvage(limit))?;
            if let Some(step) = job.final_step {
                if points.iter().any(|point| point.step as u64 > step) {
                    return Err(job.unavailable().hint(format!(
                        "metrics.jsonl contains a step past the trainer's final step {step}. Restore the original log and retry grad runs sync."
                    )));
                }
            }
            job.position = end;
            let at_end = points.len() < METRIC_BATCH_SIZE;
            pending.extend(points);
            if at_end {
                break;
            }
        }
    }
    Ok(pending)
}

async fn salvage(
    client: &Client,
    dir: &Path,
    job: &mut Delivery,
    boundary: Option<u64>,
    closed: bool,
    outcome: Recovery,
) -> CliResult {
    // Only the server knows which rows survived a lost ACK. A running
    // probe verifies the execution identity and cannot close the cursor.
    let mut batch = job.report.clone();
    batch.metrics.clear();
    if !closed {
        let mut pending = recovered_metrics(job, boundary)?;
        batch.status = Status::Running;
        batch.offset = client
            .runs()
            .report_device(&batch)
            .await
            .map_err(|e| job.report_error(e))?
            .offset;
        if batch.offset < job.report.offset {
            return Err(cursor_changed(job));
        }
        if job.recovery.is_none() {
            if batch.offset > 0 && !pending.is_empty() {
                let history = committed_history(client, job, batch.offset).await?;
                reconcile_rows(history, batch.offset, &mut pending)?;
            }
            // Freeze the selection before any append. Re-reading a changed
            // log on retry could silently drop rows or create a false rewind.
            job.report.offset = batch.offset;
            job.recovery = Some(Recovery::Reconciling(pending));
            job.save(dir)?;
        }
    }
    // The server counts rows even after pruning old metric events.
    // A lost ACK can advance the cursor anywhere within our selection.
    let selection: &[DeviceMetric] = match &job.recovery {
        Some(Recovery::Reconciling(rows)) => rows,
        _ => &[],
    };
    if closed {
        // Confirm the execution identity and the final offset with an empty report.
        batch.offset = job
            .report
            .offset
            .checked_add(selection.len() as i64)
            .ok_or_else(|| CliError::usage("Invalid metric recovery offset."))?;
    }
    let accepted =
        usize::try_from(batch.offset - job.report.offset).map_err(|_| recovery_conflict(job))?;
    let Some((sent, remaining)) = selection.split_at_checked(accepted) else {
        return Err(recovery_conflict(job));
    };
    if !sent.is_empty() {
        let history = committed_history(client, job, batch.offset).await?;
        // Never skip unverifiable rows while appending. Closed runs can only
        // confirm the final cursor and retry transfers. Historical imports
        // bind the run ID to the model SHA-256 and never import checkpoints.
        // Direct training allocates a fresh ID for each execution.
        if !closed && history.len() < sent.len() {
            return Err(CliError::usage(format!(
                "Workspace history no longer covers the unconfirmed metrics for {}. Recovery is still pending.",
                job.report.run_id
            )).hint(format!("Keep the recovery receipt at {}. If another machine synced this run, finish there.", dir.display())));
        }
        if !matching_overlap(&history, sent) {
            return Err(recovery_conflict(job));
        }
    }
    let mut rows = remaining.iter().cloned();
    loop {
        batch.metrics = rows.by_ref().take(METRIC_BATCH_SIZE).collect();
        if rows.len() == 0 {
            batch.status = job.report.status.clone();
        }
        let result = client
            .runs()
            .report_device(&batch)
            .await
            .map_err(|error| job.report_error(error))
            .and_then(|ack| {
                if (!closed || job.recovery.is_some())
                    && ack.offset != batch.offset + batch.metrics.len() as i64
                {
                    return Err(recovery_conflict(job));
                }
                Ok(ack.offset)
            });
        match result {
            Ok(offset) => batch.offset = offset,
            Err(error) => {
                // Preserve previous ACKs on either a conflict or a failed POST.
                if !closed && batch.offset > job.report.offset {
                    let confirmed = (batch.offset - job.report.offset) as usize;
                    job.recovery = Some(Recovery::Reconciling(selection[confirmed..].to_vec()));
                    job.report.offset = batch.offset;
                    if let Err(save) = job.save(dir) {
                        return Err(with_save_failure(error, dir, &save));
                    }
                }
                return Err(error);
            }
        }
        if rows.len() == 0 {
            break;
        }
    }
    job.report.offset = batch.offset;
    job.recovery = Some(outcome);
    job.save(dir)
}

// A second failure writing the receipt must not hide an API error from
// scripts or strip the original fix from the terminal output.
fn with_save_failure(mut error: CliError, dir: &Path, save: &CliError) -> CliError {
    let detail = format!(
        "\nCould not save sync progress in {}. {}",
        dir.display(),
        save.message
    );
    error.message.push_str(&detail);
    if let Some((text, _)) = &mut error.human {
        text.push_str(&detail);
    }
    let hint = error.hint.get_or_insert_default();
    if !hint.is_empty() {
        hint.push(' ');
    }
    hint.push_str("Check disk space and write access before retrying grad runs sync.");
    error
}

fn device_metric(p: grad_sdk::MetricPoint) -> DeviceMetric {
    DeviceMetric {
        step: p.step,
        tokens: p.tokens,
        loss: p.loss,
        lr: p.lr,
        eval_loss: p.eval_loss,
        tokens_per_sec: p.tokens_per_sec,
    }
}

fn same_point(a: &DeviceMetric, b: &DeviceMetric) -> bool {
    use grad_core::same_report_float;
    a.step == b.step
        && a.tokens == b.tokens
        && same_report_float(Some(a.loss), Some(b.loss))
        && same_report_float(a.lr, b.lr)
        && same_report_float(a.eval_loss, b.eval_loss)
        && same_report_float(a.tokens_per_sec, b.tokens_per_sec)
}

fn matching_overlap(points: &[DeviceMetric], tail: &[DeviceMetric]) -> bool {
    points
        .iter()
        .rev()
        .zip(tail.iter().rev())
        .all(|(a, b)| same_point(a, b))
}

fn cursor_changed(job: &Delivery) -> CliError {
    CliError::usage(format!(
        "The workspace metric count changed for {}. Local recovery is still pending. Check the workspace and retry grad runs sync {}.",
        job.report.run_id, job.report.run_id
    ))
}

fn recovery_conflict(job: &Delivery) -> CliError {
    CliError::usage(format!(
        "Workspace metrics conflict with the saved recovery for {}. Local recovery is still pending. Check the original log. If another machine started this import, finish syncing there.",
        job.report.run_id
    ))
}

async fn committed_history(
    client: &Client,
    job: &Delivery,
    cursor: i64,
) -> CliResult<Vec<DeviceMetric>> {
    let mut history = Vec::new();
    let mut query = grad_sdk::MetricsQuery {
        limit: Some(5000),
        ..Default::default()
    };
    loop {
        let page = client.runs().metrics(&job.report.run_id, &query).await?;
        history.extend(page.data.into_iter().map(device_metric));
        query.cursor = page.next_cursor;
        if query.cursor.is_none() {
            break;
        }
    }
    if history.len() > cursor as usize {
        return Err(cursor_changed(job));
    }
    if history.len() < cursor as usize {
        // Retention can prune events, but the run keeps its latest point.
        let latest = client
            .runs()
            .get(&job.report.run_id)
            .await?
            .latest_metric
            .map(device_metric)
            .ok_or_else(|| CliError::usage("The workspace has no latest metric to verify against. Keep the local log and retry grad runs sync when workspace history is available."))?;
        if history.is_empty() {
            history.push(latest);
        } else if !history
            .last()
            .is_some_and(|point| same_point(point, &latest))
        {
            return Err(cursor_changed(job));
        }
    }
    Ok(history)
}

fn reconcile_rows(
    history: Vec<DeviceMetric>,
    cursor: i64,
    pending: &mut Vec<DeviceMetric>,
) -> CliResult {
    // A restored log can shift even inside the acknowledged prefix. Neither
    // the old byte position nor the number of ACKs identifies its rows.
    if history.len() < cursor as usize {
        return Err(CliError::usage("Workspace metric history is incomplete. Grad cannot tell which rows in the restored log were already synced.")
            .hint("If you have the complete original metrics.jsonl, restore it and run grad runs sync without --discard-unsynced-metrics. If the log is permanently damaged, move metrics.jsonl to a private backup and repeat the discard command. This skips ALL remaining local metrics, including readable rows."));
    }
    let mut committed = std::collections::HashMap::new();
    for (index, point) in history.into_iter().enumerate() {
        committed
            .entry((point.step, point.tokens))
            .or_insert_with(Vec::new)
            .push((index, point));
    }
    let mut previous = None;
    let mut gap = false;
    let mut ambiguous = false;
    pending.retain(|local| {
        let matched = committed
            .get_mut(&(local.step, local.tokens))
            .and_then(|matches| {
                let i = matches.iter().position(|(_, p)| same_point(p, local))?;
                Some(matches.remove(i).0)
            });
        let Some(index) = matched else {
            gap = true;
            return true;
        };
        // An unmatched observation before a committed one cannot be
        // appended without turning it into an apparent optimizer rewind.
        ambiguous |= gap || previous.is_some_and(|last| last > index);
        previous = Some(index);
        false
    });
    if ambiguous {
        return Err(CliError::usage("Restored metrics conflict with previously synced rows. Restore the original metrics.jsonl before retrying."));
    }
    Ok(())
}

fn bundle_step(path: &Path) -> io::Result<u64> {
    if !path.symlink_metadata()?.is_file() {
        return Err(io::Error::other("Expected a regular model bundle."));
    }
    let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(File::open(path)?));
    for entry in archive.entries()? {
        let entry = entry?;
        if entry.path()? == Path::new("manifest.json")
            && entry.header().entry_type().is_file()
            && entry.size() <= 16 * 1024 * 1024
        {
            let manifest: Value = serde_json::from_reader(entry)?;
            if let Some(step) = manifest["steps_completed"].as_u64() {
                return Ok(step);
            }
            break;
        }
    }
    Err(io::Error::other("Missing final training step."))
}

fn require_metrics(job: &Delivery, step: u64, scan_damaged_tail: bool) -> CliResult {
    let detail = match last_metric_step(&job.directory, scan_damaged_tail) {
        Ok(Some(last))
            if last == step || (job.report.status != Status::Completed && last > step) =>
        {
            return Ok(())
        }
        Ok(Some(last)) => format!("The last complete step is {last}."),
        Ok(None) => "No complete final metric was found.".to_owned(),
        Err(e) => e.to_string(),
    };
    Err(CliError::general(
        "run_unavailable",
        format!(
            "Cannot verify metrics.jsonl through step {step} for {}. {detail}",
            job.report.run_id
        ),
    )
    .hint(format!("Restore the original metrics.jsonl and retry grad runs sync. If the missing metrics are permanently lost, use grad runs sync {} --discard-unsynced-metrics.", job.report.run_id)))
}

// Find a row boundary without decoding earlier rows.
fn previous_newline(file: &mut File, mut end: u64) -> io::Result<Option<u64>> {
    let mut block = [0; 8192];
    while end > 0 {
        let start = end.saturating_sub(block.len() as u64);
        file.seek(io::SeekFrom::Start(start))?;
        let bytes = &mut block[..(end - start) as usize];
        file.read_exact(bytes)?;
        if let Some(i) = bytes.iter().rposition(|b| *b == b'\n') {
            return Ok(Some(start + i as u64));
        }
        end = start;
    }
    Ok(None)
}

fn last_metric_step(directory: &Path, scan_damaged_tail: bool) -> io::Result<Option<u64>> {
    let path = directory.join("metrics.jsonl");
    if !path.symlink_metadata()?.is_file() {
        return Ok(None);
    }
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    if len != 0 {
        let mut newline = previous_newline(&mut file, len)?;
        while let Some(end) = newline {
            if !scan_damaged_tail && end + 1 != len {
                return Ok(None);
            }
            newline = previous_newline(&mut file, end)?;
            let start = newline.map_or(0, |i| i + 1);
            file.seek(io::SeekFrom::Start(start))?;
            let mut line = Vec::new();
            (&mut file).take(end - start).read_to_end(&mut line)?;
            match metric_step(&line) {
                Ok(Some(step)) => return Ok(Some(step)),
                // Match read_metrics, which skips malformed rows after a crash.
                _ if scan_damaged_tail => continue,
                result => return Ok(result?),
            }
        }
        if !scan_damaged_tail {
            return Ok(None);
        }
    }
    // A resume at the final checkpoint can export without another step.
    let source = match fs::read_to_string(directory.join("resumed_from")) {
        Ok(source) => source,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok((len == 0).then_some(0)),
        Err(e) => return Err(e),
    };
    let resumed = Path::new(&source)
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_prefix("checkpoint-"))
        .and_then(|suffix| suffix.split('-').next()?.parse::<u64>().ok());
    Ok(resumed)
}

pub(super) fn metric_step(line: &[u8]) -> serde_json::Result<Option<u64>> {
    // Python may serialize non-finite floats. Only the step is needed here.
    let row: Value = serde_json::from_slice(line).or_else(|error| {
        let Ok(line) = std::str::from_utf8(line) else {
            return Err(error);
        };
        serde_json::from_str(
            &line
                .replace("-Infinity", "null")
                .replace("Infinity", "null")
                .replace("NaN", "null"),
        )
    })?;
    Ok(row["step"].as_u64())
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
    replay: Replay<'_>,
) -> CliResult<bool> {
    let transfers = !matches!(replay, Replay::Automatic);
    let skip = |message: String| {
        if matches!(replay, Replay::Run { .. }) {
            return Err(CliError::usage(message));
        }
        ctx.out.warn(message);
        Ok(false)
    };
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
    let missing_snapshot = job.report.dataset_sha256.is_empty();
    // Only the outbox or a trusted backup can identify a restored dataset.
    // Read the trainer's receipt under its lock, before consulting archives.
    let fingerprint = dir.join("records.sha256");
    if missing_snapshot && !transfers && !fingerprint.try_exists()? {
        return Ok(false);
    }
    let receipt = dir.join("bundle.sha256");
    let has_receipt = job.bundle_sha.is_some() || receipt.try_exists()?;
    let bundle = job.directory.join("artifact.grad.tar.gz");
    // The trainer writes the digest before the CLI saves completion. A
    // partial restore can bring the dataset back before the adapter.
    if has_receipt && !bundle.try_exists()? {
        if !parked && !job.directory.join("records.sha256").try_exists()? {
            return Err(job.unavailable());
        }
        if transfers {
            return skip(format!(
                "Skipped {}. Restore {} and retry grad runs sync.",
                job.report.run_id,
                bundle.display()
            ));
        }
        return Ok(false);
    }
    if missing_snapshot {
        let records = job.directory.join("records.sha256");
        if has_receipt {
            if !records.try_exists()? {
                let mut error = job.unavailable();
                error
                    .message
                    .push_str(". The dataset fingerprint (records.sha256) is missing.");
                return Err(error);
            }
        } else if !records.try_exists()? && (parked || checkpoints::is_empty(dir)) {
            return skip(format!(
                "Skipped {}. Restore {} and retry grad runs sync. If the run never started, move {} to a private backup outside device-reports to stop retries.",
                job.report.run_id, job.directory.display(), dir.display()
            ));
        }
        let expects_model =
            job.owner.models && job.report.config.adapter.merge_on_export != Some(true);
        if !has_receipt && expects_model && bundle.try_exists()? {
            return skip(format!(
                "Skipped {}. Restore its missing model digest (bundle.sha256) in {} and retry grad runs sync.",
                job.report.run_id, dir.display()
            ));
        }
        if let Some(digest) = saved_digest(dir, replay)? {
            job.report.dataset_sha256 = digest;
        } else if !transfers {
            return Err(job.unavailable());
        } else if !replay.has_trusted_digest() {
            return skip(format!(
                "Skipped {}. Restore its original recovery checkpoint in {}. If no checkpoint exists, use grad runs sync {} --dataset-sha256 <SHA256> with the original records.sha256 from an independent backup.",
                job.report.run_id, dir.display(), job.report.run_id
            ));
        }
    }
    if has_receipt
        && job.owner.models
        && job.bundle_sha.is_none()
        && matches!(job.report.status, Status::Running | Status::Completed)
    {
        job.bundle_sha = Some(fs::read_to_string(&receipt).map_err(|_| job.unavailable())?);
    }
    if job.report.status == Status::Running {
        let outcome =
            interrupted_outcome(&job.directory, has_receipt).map_err(|_| job.unavailable())?;
        job.verify_snapshot()?;
        job.report.status = outcome;
    } else if missing_snapshot {
        job.verify_snapshot()?;
    }
    Ok(true)
}

// Observe the snapshot and bundle in one open directory. A missing path
// alone cannot distinguish an interrupted trainer from a disconnected drive.
fn interrupted_outcome(directory: &Path, has_receipt: bool) -> io::Result<Status> {
    let mut snapshot = false;
    let mut bundle = false;
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        if entry.file_name() == "records.sha256" {
            snapshot = true;
        } else if entry.file_name() == "artifact.grad.tar.gz" {
            if !entry.file_type()?.is_file() {
                return Err(io::Error::other("Expected a regular model bundle."));
            }
            bundle = true;
        }
    }
    if !snapshot || (has_receipt && !bundle) {
        return Err(io::Error::other("Incomplete run directory."));
    }
    Ok(if bundle {
        Status::Completed
    } else {
        Status::Failed
    })
}

#[test]
fn a_failed_receipt_write_preserves_the_sync_error_and_both_remedies() {
    let mut error = CliError::new(crate::output::EXIT_AUTH, "unauthorized", "POST failed")
        .hint("Run grad login.");
    error.status = Some(401);
    error.request_id = Some("req_test".into());
    error.human = Some(("Sign in again.".into(), None));
    let save = CliError::general("io", "Disk full");
    let combined = with_save_failure(error, Path::new("outbox"), &save);
    let json = combined.envelope();
    assert_eq!(json["error"]["exit_code"], 3);
    assert_eq!(json["error"]["status"], 401);
    assert_eq!(json["error"]["request_id"], "req_test");
    assert_eq!(json["error"]["code"], "unauthorized");
    assert!(combined.message.starts_with("POST failed\n"));
    assert!(combined.message.contains("Disk full"));
    assert!(combined.human.unwrap().0.contains("Disk full"));
    assert!(combined
        .hint
        .unwrap()
        .starts_with("Run grad login. Check disk space"));
}

#[test]
fn a_matching_suffix_cannot_identify_a_restored_prefix() {
    let point = |step| DeviceMetric {
        step,
        tokens: step * 32,
        loss: 0.09090909090909091,
        ..Default::default()
    };
    // One machine synced 1..128 and 130..257. This copy lost 128, not 129.
    let mut pending = (1..=258)
        .filter(|&i| i != 128)
        .map(point)
        .collect::<Vec<_>>();
    let retained = (130..=257).map(point).collect::<Vec<_>>();
    assert!(matching_overlap(&retained, &pending[..256]));
    assert!(reconcile_rows(retained, 256, &mut pending).is_err());
    assert_eq!(pending[127], point(129));
    assert_eq!(pending.len(), 257);
    let mut different = point(256);
    different.tokens += 1;
    assert!(!same_point(&different, &point(256)));
    different = point(256);
    different.lr = Some(0.);
    assert!(!same_point(&different, &point(256)));
}

#[test]
fn a_repeated_step_cannot_prove_a_lost_ack_after_retention() {
    let point = |step| DeviceMetric {
        step,
        ..Default::default()
    };
    let shifted = vec![point(2), point(2), point(3)];
    let mut pending = shifted.clone();
    assert!(reconcile_rows(vec![point(2)], 2, &mut pending).is_err());
    assert_eq!(pending, shifted);

    // With full history the first 2 is already committed and the second is new.
    reconcile_rows(vec![point(1), point(2)], 2, &mut pending).unwrap();
    assert_eq!(pending, [point(2), point(3)]);
}

#[test]
fn an_empty_mount_point_is_not_a_failed_run() {
    let run = tempfile::tempdir().unwrap();
    let dir = run.path();
    assert!(interrupted_outcome(dir, false).is_err());
    fs::write(dir.join("records.sha256"), "1".repeat(64)).unwrap();
    assert_eq!(interrupted_outcome(dir, false).unwrap(), Status::Failed);
    assert!(interrupted_outcome(dir, true).is_err());
    fs::write(dir.join("artifact.grad.tar.gz"), b"adapter").unwrap();
    assert_eq!(interrupted_outcome(dir, false).unwrap(), Status::Completed);
}

#[test]
fn restored_log_must_reach_the_actual_final_step() {
    let run = tempfile::tempdir().unwrap();
    let dir = run.path();
    let path = dir.join("metrics.jsonl");
    fs::write(&path, "").unwrap();
    assert_eq!(last_metric_step(dir, false).unwrap(), Some(0));
    fs::write(dir.join("resumed_from"), "/prior/checkpoint-7-2").unwrap();
    assert_eq!(last_metric_step(dir, false).unwrap(), Some(7));
    fs::write(&path, "{\"step\":8}\n{\"step\":9}\n").unwrap();
    assert_eq!(last_metric_step(dir, false).unwrap(), Some(9));
    // The acknowledged prefix must never be decoded again. Exercise a
    // multi-block final row and a truncated row with the right step.
    fs::write(&path, [0xff; 16384]).unwrap();
    let mut file = File::options().append(true).open(&path).unwrap();
    write!(file, "\n{{\"step\":10,\"note\":\"{}\"}}", "x".repeat(9000)).unwrap();
    assert_eq!(last_metric_step(dir, false).unwrap(), None);
    writeln!(file).unwrap();
    assert_eq!(last_metric_step(dir, false).unwrap(), Some(10));
    for value in ["NaN", "Infinity", "-Infinity"] {
        fs::write(&path, format!("{{\"loss\":{value},\"step\":10}}\n")).unwrap();
        assert_eq!(last_metric_step(dir, false).unwrap(), Some(10));
        assert!(
            read_metrics(&path, 0, &Status::Completed, MetricMode::Normal)
                .unwrap()
                .0
                .is_empty()
        );
    }
}

#[test]
fn interrupted_logs_ignore_only_the_unfinished_tail() {
    let run = tempfile::tempdir().unwrap();
    let dir = run.path();
    let path = dir.join("metrics.jsonl");
    let row = b"{\"step\":10,\"loss\":0.2,\"tokens\":90}\n";
    let tail = [b'x'; 9000];
    fs::write(
        &path,
        [row.as_slice(), b"broken\n{}\n", &tail, &[0xe2]].concat(),
    )
    .unwrap();
    for status in [Status::Failed, Status::Cancelled] {
        assert_eq!(last_metric_step(dir, true).unwrap(), Some(10));
        let (batch, cursor) = read_metrics(&path, 0, &status, MetricMode::Normal).unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(cursor, (row.len() + b"broken\n{}\n".len()) as u64);
    }
    assert_eq!(last_metric_step(dir, false).unwrap(), None);
    assert!(read_metrics(&path, 0, &Status::Completed, MetricMode::Normal).is_err());
    fs::write(&path, [row.as_slice(), b"broken\n"].concat()).unwrap();
    assert!(last_metric_step(dir, false).is_err());
    assert_eq!(last_metric_step(dir, true).unwrap(), Some(10));
    fs::write(&path, b"{\"step\":10}").unwrap();
    assert_eq!(last_metric_step(dir, true).unwrap(), None);
    fs::write(dir.join("resumed_from"), "/prior/checkpoint-7-2").unwrap();
    assert_eq!(last_metric_step(dir, true).unwrap(), Some(7));
    assert_eq!(last_metric_step(dir, false).unwrap(), None);
}

#[test]
fn automatic_recovery_skips_a_checkpoint_published_after_the_first_scan() {
    let run = tempfile::tempdir().unwrap();
    let outbox = tempfile::tempdir().unwrap();
    let dir = outbox.path();
    let ctx = Ctx::new(Default::default(), crate::output::Out::new(true));
    let mut job: Delivery = serde_json::from_value(json!({
        "directory": run.path(), "position": 0, "report": {"status":"running"},
        "owner": {"server":"test", "workspace":"test", "identity":"test"}
    }))
    .unwrap();

    let trainer = File::create(run.path().join(".run.lock")).unwrap();
    trainer.lock().unwrap();
    assert!(checkpoints::is_empty(dir));
    // Publish before the reader acquires the trainer lock. A bad digest
    // makes any accidental archive read fail deterministically.
    let archive = dir.join(format!("1-{}.recovery", "0".repeat(64)));
    fs::write(&archive, b"checkpoint").unwrap();
    // A concurrent test can briefly inherit the file descriptor during fork.
    trainer.unlock().unwrap();
    assert!(!recover(&ctx, &mut job, dir, false, Replay::Automatic).unwrap());
    assert!(job.report.dataset_sha256.is_empty());
    assert!(archive.exists());
    let error = recover(&ctx, &mut job, dir, false, Replay::All).unwrap_err();
    assert!(error.message.contains("checkpoint has changed"));
    assert_eq!(checkpoints::snapshot(dir, true).unwrap(), None);
    assert!(archive.exists());
}

#[test]
fn partial_restore_requires_the_saved_adapter_and_an_independent_snapshot() {
    let run = tempfile::tempdir().unwrap();
    let outbox = tempfile::tempdir().unwrap();
    let dir = outbox.path();
    let ctx = Ctx::new(Default::default(), crate::output::Out::new(true));
    let records = "1".repeat(64);
    fs::write(run.path().join("records.sha256"), &records).unwrap();
    let adapter = run.path().join("artifact.grad.tar.gz");
    fs::write(&adapter, b"adapter").unwrap();
    let digest = grad_sdk::sha256_file(&adapter).unwrap();
    fs::write(dir.join("bundle.sha256"), &digest).unwrap();
    fs::remove_file(&adapter).unwrap();

    for snapshot in ["", records.as_str()] {
        let mut job: Delivery = serde_json::from_value(json!({
            "directory": run.path(), "position": 0,
            "report": {"status":"running","dataset_sha256":snapshot},
            "owner": {"server":"test", "workspace":"test", "identity":"test", "models":true}
        }))
        .unwrap();
        for replay in [Replay::Automatic, Replay::All] {
            assert!(!recover(&ctx, &mut job, dir, false, replay).unwrap());
            assert_eq!(job.report.status, Status::Running);
        }
        fs::write(&adapter, b"adapter").unwrap();
        if snapshot.is_empty() {
            // Neither receipt name makes a restored fingerprint trustworthy.
            fs::write(run.path().join("records.sha256"), "2".repeat(64)).unwrap();
            for parked in [false, true] {
                assert!(!recover(&ctx, &mut job, dir, parked, Replay::All).unwrap());
            }
            assert!(job.report.dataset_sha256.is_empty());
            assert_eq!(job.report.status, Status::Running);
            fs::write(run.path().join("records.sha256"), &records).unwrap();
        }
        let replay = if snapshot.is_empty() {
            Replay::Run {
                id: "test",
                digest: Some(&records),
                discard: false,
            }
        } else {
            Replay::All
        };
        assert!(recover(&ctx, &mut job, dir, false, replay).unwrap());
        assert_eq!(job.report.status, Status::Completed);
        assert_eq!(job.bundle_sha.as_ref(), Some(&digest));
        fs::remove_file(&adapter).unwrap();
    }
}
