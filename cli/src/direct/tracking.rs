//! A delivery cursor over the direct trainer's existing append-only journal.
//! The trainer never handles workspace credentials or waits on HTTP.
mod checkpoints;
mod import;
mod recovery;
use super::{invoke, json, CliError, CliResult, Ctx, Runtime, Value};
use grad_sdk::{
    config::{self, ConfigFile, Profile, Source},
    Client, DeviceMetric, DeviceRunReport, DeviceRunReportStatus as Status, WhoamiResponse,
};
pub(crate) use import::historical;
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::{self, BufRead, BufReader, Seek, Write},
    path::{Path, PathBuf},
    time::Duration,
};

const OWNER: &str = "device_reporting";
#[derive(Clone, Serialize, Deserialize, PartialEq)]
struct Owner {
    server: String,
    workspace: String,
    identity: String,
    #[serde(default)]
    models: bool,
    #[serde(default)]
    checkpoints: bool,
}

impl Owner {
    fn matches(&self, current: &Self) -> bool {
        self.server == current.server
            && self.workspace == current.workspace
            && self.identity == current.identity
    }
    fn can_upload(&self, client: &Client) -> bool {
        self.models && owner(client).is_some_and(|o| self.matches(&o) && o.models)
    }
}

pub(crate) fn bind_login(ctx: &Ctx, profile: &mut Profile, who: Option<WhoamiResponse>) {
    // Migration requires a verified, explicit login. A token refresh or a
    // profile copied from an older CLI must never start exporting history.
    profile.extra.remove(OWNER);
    let Some(who) = who else { return };
    let Some(identity) = who.execution_identity.filter(|s| !s.is_empty()) else {
        return;
    };
    if who.workspace_id.is_empty() {
        return;
    }
    let server = config::normalize_base_url(
        profile
            .base_url
            .as_deref()
            .unwrap_or(config::DEFAULT_BASE_URL),
    );
    let owner = Owner {
        server,
        workspace: who.workspace_id,
        identity,
        models: who.device_model_upload == Some(true),
        checkpoints: who.device_checkpoint_upload == Some(true),
    };
    ctx.out.note(format!("New local text SFT runs share settings, input fingerprints and metrics with workspace {}. Training examples stay on this device.",owner.workspace));
    if owner.models {
        ctx.out
            .note("Completed LoRA models are uploaded for workspace members automatically.");
    }
    if owner.checkpoints {
        ctx.out
            .note("Recovery checkpoints are backed up for this account.");
    }
    profile.extra.insert(OWNER.into(), json!(owner));
}

pub(crate) fn workspace(client: &Client) -> Option<String> {
    owner(client).map(|o| o.workspace)
}

fn owner(client: &Client) -> Option<Owner> {
    let r = client.resolved_config();
    if matches!(r.api_key_source, Source::Environment) {
        return None;
    }
    let file = ConfigFile::load(r.config_path.as_deref()?).ok()?;
    let profile = file.profiles.get(&r.profile)?;
    let saved = profile.api_key.as_ref().or(profile.access_token.as_ref())?;
    if client.current_token().as_ref() != Some(saved)
        || (profile.api_key.is_some() && !matches!(r.api_key_source, Source::Profile(_)))
    {
        return None;
    }
    let owner: Owner = serde_json::from_value(profile.extra.get(OWNER)?.clone()).ok()?;
    (owner.server == r.base_url).then_some(owner)
}

// Explicit recovery freezes the numeric rows starting at report.offset.
// Only a terminal ACK permits file-only retries.
#[derive(PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Recovery {
    Reconciling(Vec<DeviceMetric>),
    Salvaged,
    Confirmed,
}

#[derive(Serialize, Deserialize)]
struct Delivery {
    owner: Owner,
    directory: PathBuf,
    report: DeviceRunReport,
    position: u64,
    // Preserve the trainer's actual stopping point across interrupted restores.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    final_step: Option<u64>,
    // Recorded only when the trainer stops, never inferred from a restore.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    final_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    recovery: Option<Recovery>,
    #[serde(default)]
    bundle_sha: Option<String>,
    #[serde(default)]
    validation: Option<String>,
    #[serde(default)]
    backed_up_step: Option<i64>,
}

fn outbox() -> CliResult<PathBuf> {
    Ok(crate::local::data_dir()?.join("device-reports"))
}

const METRIC_BATCH_SIZE: usize = 128;

#[derive(Clone, Copy, PartialEq)]
enum Transfers {
    Deferred,
    Live,
    Recovered,
}

#[derive(Clone, Copy, PartialEq)]
enum MetricMode {
    Normal,
    ProgressOnly,
    Salvage(u64),
}

fn read_metrics(
    path: &Path,
    start: u64,
    status: &Status,
    mode: MetricMode,
) -> io::Result<(Vec<DeviceMetric>, u64)> {
    // The trainer creates the log before publishing the adapter.
    let salvage = matches!(mode, MetricMode::Salvage(_));
    let completed = *status == Status::Completed && !salvage;
    let file = match path.symlink_metadata() {
        Ok(meta) if meta.is_file() => File::open(path)?,
        Ok(_) => return Err(io::Error::other("Expected a regular metrics file.")),
        // A launch can fail before creating its log. An absent run directory
        // is ambiguous even at offset zero, as the volume may be offline.
        Err(e)
            if !completed
                && start == 0
                && e.kind() == io::ErrorKind::NotFound
                && path.parent().is_some_and(Path::is_dir) =>
        {
            return Ok((vec![], 0))
        }
        Err(e) => return Err(e),
    };
    if file.metadata()?.len() < start {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "The log ends before the last synced step.",
        ));
    }
    let mut reader = BufReader::new(file);
    reader.seek(io::SeekFrom::Start(start))?;
    let mut position = start;
    let mut batch = vec![];
    let mut damaged = false;
    while batch.len() < METRIC_BATCH_SIZE {
        let mut bytes = Vec::new();
        let size = reader.read_until(b'\n', &mut bytes)?;
        if !bytes.ends_with(b"\n") {
            if completed && size != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "The last metric is incomplete.",
                ));
            }
            break;
        }
        // Project into the contract. No text, loggers, or arbitrary evaluation
        // fields from a future trainer may enter the outbound request.
        position += size as u64;
        let row = match serde_json::from_slice::<Value>(&bytes) {
            Ok(row) => row,
            // Python emits NaN and Infinity for divergent samples. These are
            // complete but unreportable metrics, not gaps in the log.
            Err(_) if recovery::metric_step(&bytes).is_ok_and(|s| s.is_some()) => continue,
            Err(_) => Value::Null,
        };
        // Missing numeric fields would otherwise default to zero in the SDK.
        let point = serde_json::from_value::<DeviceMetric>(row.clone())
            .ok()
            .filter(|p| {
                row["step"].is_u64() && p.tokens >= 0 && (0..=i64::from(i32::MAX)).contains(&p.step)
            });
        let Some(mut point) = point else {
            damaged = true;
            continue;
        };
        if damaged && !salvage {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "A metric before the last readable row is corrupt.",
            ));
        }
        point.eval_loss = point
            .eval_loss
            .or_else(|| row["eval_metrics"]["eval_loss"].as_f64());
        batch.push(point);
    }
    if damaged && !salvage && !matches!(status, Status::Failed | Status::Cancelled) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "A metric row is corrupt.",
        ));
    }
    Ok((batch, position))
}

impl Delivery {
    fn save(&self, dir: &Path) -> CliResult {
        let mut temp = tempfile::NamedTempFile::new_in(dir)?;
        temp.write_all(&serde_json::to_vec(self).map_err(io::Error::other)?)?;
        temp.as_file().sync_all()?;
        temp.persist(dir.join("state.json")).map_err(|e| e.error)?;
        Ok(())
    }

    // Called with the delivery lock after the trainer has exited. Only
    // remove known files, including a fingerprint left mid-publication.
    fn remove_receipt(dir: &Path) -> io::Result<()> {
        let _ = fs::remove_file(dir.join("records.sha256.tmp"));
        fs::remove_file(dir.join("state.json"))?;
        for marker in [
            "records.sha256",
            "bundle.sha256",
            "rejected",
            "step-notice",
            "metrics-notice",
            "recovery-notice",
            "delivery.lock",
        ] {
            let _ = fs::remove_file(dir.join(marker));
        }
        let _ = fs::remove_dir(dir);
        Ok(())
    }

    fn unstarted(&self, dir: &Path) -> io::Result<bool> {
        Ok(self.report.dataset_sha256.is_empty()
            && !self.directory.join("records.sha256").try_exists()?
            && !dir.join("records.sha256").try_exists()?
            && !dir.join("bundle.sha256").try_exists()?
            && checkpoints::is_empty(dir))
    }

    fn unavailable(&self) -> CliError {
        CliError::general(
            "run_unavailable",
            format!(
                "Cannot verify {} at {}",
                self.report.run_id,
                self.directory.display()
            ),
        )
        .hint("Restore the original run directory and retry grad runs sync.")
    }

    fn log_bytes(&self) -> CliResult<Option<u64>> {
        match self.directory.join("metrics.jsonl").symlink_metadata() {
            Ok(meta) if meta.is_file() => Ok(Some(meta.len())),
            Ok(_) => Err(self
                .unavailable()
                .hint("Restore metrics.jsonl as a regular file, then retry grad runs sync.")),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            _ => Err(self.unavailable()),
        }
    }

    fn verify_snapshot(&mut self) -> CliResult {
        let hash = fs::read_to_string(self.directory.join("records.sha256"))
            .map_err(|_| self.unavailable())?;
        let expected = &self.report.dataset_sha256;
        if hash.len() != 64
            || !hash.bytes().all(|b| b.is_ascii_hexdigit())
            || (!expected.is_empty() && &hash != expected)
        {
            return Err(self.unavailable());
        }
        self.report.dataset_sha256 = hash;
        Ok(())
    }

    fn needs_final_step(&self) -> bool {
        self.report.status == Status::Completed
            && self.validation.is_none()
            && self.final_step.is_none()
    }

    async fn flush(
        &mut self,
        client: &Client,
        dir: &Path,
        transfers: Transfers,
    ) -> CliResult<bool> {
        if !owner(client).is_some_and(|o| self.owner.matches(&o)) {
            return Err(CliError::usage(
                "Sign back into the original workspace to deliver local results.",
            ));
        }
        if let Some(state) = &self.recovery {
            if matches!(state, Recovery::Reconciling(_)) {
                return Err(CliError::usage(format!(
                    "Recovery is in progress. Run grad runs sync {} to finish it.",
                    self.report.run_id
                )));
            }
            self.finish_transfers(client, dir, transfers).await?;
            return Ok(false);
        }
        if self.report.dataset_sha256.is_empty() {
            self.verify_snapshot()?;
            self.save(dir)?;
        } else if self.report.status != Status::Running {
            // Terminal reports close the server cursor permanently. Wait for
            // the training volume even on cancellation or failure.
            self.verify_snapshot()?;
        }
        // An older receipt can advance the workspace cursor, but only
        // explicit sync can verify its final step from the model archive.
        // Keep the terminal status on disk as we save each acknowledged batch.
        let progress_only = transfers == Transfers::Deferred && self.needs_final_step();
        let mode = if progress_only {
            MetricMode::ProgressOnly
        } else {
            MetricMode::Normal
        };
        let cancelled = self.report_metrics(client, dir, mode).await?;
        if progress_only || self.report.status == Status::Running {
            return Ok(cancelled);
        }

        self.finish_transfers(client, dir, transfers).await?;
        Ok(cancelled)
    }

    // Retire the receipt only after every requested transfer has succeeded.
    async fn finish_transfers(
        &mut self,
        client: &Client,
        dir: &Path,
        transfers: Transfers,
    ) -> CliResult {
        if transfers == Transfers::Deferred {
            if (self.bundle_sha.is_none() || self.validation.is_some())
                && checkpoints::is_empty(dir)
            {
                Self::remove_receipt(dir)?;
                return Ok(());
            }
            return Err(CliError::usage(
                "Use grad runs sync to finish pending uploads.",
            ));
        }
        if let (Some(expected), None) = (&self.bundle_sha, &self.validation) {
            let import = upload_model(
                client,
                &self.owner,
                &self.report.run_id,
                &self.directory,
                expected,
            )
            .await?;
            self.validation = Some(import);
            self.save(dir)?;
        }
        checkpoints::upload(
            client,
            dir,
            &self.report.run_id,
            &self.owner,
            (transfers == Transfers::Recovered).then_some(self.report.dataset_sha256.as_str()),
            &mut self.backed_up_step,
        )
        .await?;
        Self::remove_receipt(dir)?;
        Ok(())
    }

    fn metric_batch(&self, mode: MetricMode) -> CliResult<(Vec<DeviceMetric>, u64)> {
        let boundary = match mode {
            MetricMode::Salvage(len) => Some(len),
            _ => self.final_bytes,
        };
        let path = self.directory.join("metrics.jsonl");
        let status = if mode == MetricMode::ProgressOnly {
            if !path.symlink_metadata().is_ok_and(|meta| meta.is_file()) {
                return Err(self.unavailable());
            }
            &Status::Running
        } else {
            &self.report.status
        };
        let interrupted = matches!(status, Status::Failed | Status::Cancelled);
        let (metrics, position) = read_metrics(&path, self.position, status, mode).map_err(|e| {
            let mut hint = "Restore the original metrics.jsonl and retry grad runs sync.".to_owned();
            if mode == MetricMode::Normal && *status != Status::Running
                && (*status != Status::Completed || self.directory.is_dir()) {
                hint.push_str(&format!(
                    " If the metrics are permanently lost, use grad runs sync {} --discard-unsynced-metrics.",
                    self.report.run_id
                ));
            }
            CliError::general(
                "run_unavailable",
                format!("Cannot read {} for {}. {e}", path.display(), self.report.run_id),
            ).hint(hint)
        })?;
        if let MetricMode::Salvage(limit) = mode {
            if position > limit {
                return Err(self.unavailable());
            }
        }
        if (interrupted || matches!(mode, MetricMode::Salvage(_)))
            && metrics.len() < METRIC_BATCH_SIZE
        {
            // Recheck at EOF before permanently closing the workspace cursor.
            let end = self.log_bytes()?;
            match boundary {
                Some(n) if end == Some(n) && position <= n => {}
                None if end.unwrap_or(0) == position => {}
                _ => return Err(self.unavailable()),
            }
        }
        Ok((metrics, position))
    }

    fn report_error(&self, error: grad_sdk::Error) -> CliError {
        if error.status() == 409 {
            return CliError::from(error).hint(format!(
                "Delivery for {} is still pending. Check grad runs get {} in the original workspace. Verify the run settings, dataset and status against the local run.",
                self.report.run_id, self.report.run_id
            ));
        }
        error.into()
    }

    async fn report_metrics(
        &mut self,
        client: &Client,
        dir: &Path,
        mode: MetricMode,
    ) -> CliResult<bool> {
        let progress_only = mode == MetricMode::ProgressOnly;
        loop {
            let (metrics, position) = match self.metric_batch(mode) {
                // A broken log must not prevent live cancellation. Poll with
                // no metrics and keep the last acknowledged byte position.
                Err(_) if self.report.status == Status::Running => {
                    let mut probe = self.report.clone();
                    probe.metrics.clear();
                    return Ok(client
                        .runs()
                        .report_device(&probe)
                        .await
                        .map_err(|e| self.report_error(e))?
                        .cancel_requested);
                }
                result => result?,
            };
            let count = metrics.len();
            let at_end = count < METRIC_BATCH_SIZE;
            if progress_only && count == 0 {
                return Ok(false);
            }
            let mut batch = self.report.clone();
            batch.metrics = metrics;
            if progress_only || !at_end {
                batch.status = Status::Running
            }
            let ack = match client.runs().report_device(&batch).await {
                Err(e) if matches!(e.status(), 400 | 404 | 422) && batch.offset == 0 => {
                    // A stale project or invalid settings should not repeatedly
                    // interrupt unrelated commands. Explicit sync retries it.
                    File::create(dir.join("rejected"))?;
                    return Err(CliError::usage(format!(
                        "Workspace rejected {}. Verify project {} and run grad runs sync. {e}",
                        batch.run_id,
                        batch.project.as_deref().unwrap_or("(default)")
                    )));
                }
                result => result.map_err(|e| self.report_error(e))?,
            };
            let delta = ack.offset - self.report.offset;
            // A fresh historical import can start behind an already
            // committed full batch. Verify the exact cursor at EOF.
            if delta < count as i64 || (at_end && delta != count as i64) {
                return Err(CliError::usage("Unexpected workspace metric cursor."));
            }
            // The first ACK also commits the project of a historical
            // import, even when it has no metrics to advance the cursor.
            if self.position != position || (batch.offset == 0 && batch.status == Status::Completed)
            {
                self.position = position;
                self.report.offset += count as i64;
                self.save(dir)?;
            }
            if at_end {
                return Ok(ack.cancel_requested);
            }
        }
    }
}

fn prepare(args: &Value, owner: Owner, config: Value) -> CliResult<(Delivery, PathBuf, File)> {
    let mut bytes = [0u8; 12];
    getrandom::getrandom(&mut bytes)
        .map_err(|e| CliError::general("execution_id", e.to_string()))?;
    let run_id = format!("run_{}", hex::encode(bytes));
    let root = outbox()?;
    crate::local::private_dir(&root)?;
    let dir = root.join(&run_id);
    crate::local::private_dir(&dir)?;
    let guard = File::create_new(dir.join("delivery.lock"))?;
    guard.try_lock().map_err(io::Error::other)?;
    let report = DeviceRunReport {
        run_id: run_id.clone(),
        execution_identity: owner.identity.clone(),
        project: args["project"].as_str().map(str::to_owned),
        total_steps: args["resolved"]["estimated_steps"]
            .as_i64()
            .unwrap_or_default(),
        config: serde_json::from_value(config).map_err(io::Error::other)?,
        status: Status::Running,
        ..Default::default()
    };
    let job = Delivery {
        owner,
        directory: std::env::current_dir()?.join(".grad/runs").join(&run_id),
        report,
        position: 0,
        final_step: None,
        final_bytes: None,
        recovery: None,
        bundle_sha: None,
        validation: None,
        backed_up_step: None,
    };
    job.save(&dir)?;
    Ok((job, dir, guard))
}

pub(super) async fn execute(
    ctx: &Ctx,
    args: &mut Value,
    mode: Runtime,
) -> CliResult<Option<Value>> {
    let Some((client, owner)) = ctx
        .client_sync()
        .ok()
        .and_then(|c| owner(&c).map(|o| (c, o)))
    else {
        return invoke(ctx, args, mode).await;
    };
    let plan = &args["resolved"];
    let Some(config) = grad_core::device_config(&plan["resolved_config"])
        .filter(|_| plan["local_data"]["has_images"] != true)
    else {
        ctx.out
            .warn("This recipe stays on device. Workspace progress currently supports text SFT.");
        return invoke(ctx, args, mode).await;
    };
    ctx.out.note(format!(
        "Training locally · $0 compute · sharing progress with {} · examples stay here",
        owner.workspace
    ));
    let save_model = owner.models && config["adapter"]["merge_on_export"] != true;
    if save_model {
        ctx.out
            .note("Saving the trained LoRA in this workspace for all members.");
    }
    let sharing = json!({"workspace_id":owner.workspace,"metrics":true,"dataset":false,"model":save_model,"checkpoints":owner.checkpoints,"estimated_model_bytes":null});
    if args["plan"] == true {
        let mut output = invoke(ctx, args, mode).await?;
        if let Some(data) = output.as_mut() {
            data["sharing"] = sharing;
        }
        return Ok(output);
    }
    let (mut job, dir, _guard) = match prepare(args, owner, config) {
        Ok(prepared) => prepared,
        Err(e) => {
            ctx.out.warn(format!(
                "Could not prepare workspace reporting ({}). Continuing locally without uploads.",
                e.message
            ));
            return invoke(ctx, args, mode).await;
        }
    };
    let run_id = job.report.run_id.clone();
    if save_model {
        args["device_receipt"] = json!(dir.join("bundle.sha256"));
    }
    if job.owner.checkpoints {
        args["checkpoint_outbox"] = json!(dir);
    }
    args["snapshot_receipt"] = json!(dir.join("records.sha256"));
    args["run_id"] = json!(run_id);
    ctx.out.note(format!(
        "Follow from another machine with grad runs watch {run_id}"
    ));
    let mut cancelled = false;
    let mut training = Box::pin(invoke(ctx, args, mode));
    let backup_owner = job.owner.clone();
    let mut last_step = None;
    let mut result = {
        // Checkpoint I/O cannot block metric delivery or remote cancellation.
        // On completion the terminal flush prioritizes the adapter and picks
        // up any unacknowledged checkpoints, including an interrupted upload.
        let backups = async {
            let account = &backup_owner;
            loop {
                tokio::time::sleep(Duration::from_secs(5)).await;
                if checkpoints::upload(&client, &dir, &run_id, account, None, &mut last_step)
                    .await
                    .is_err()
                {
                    tokio::time::sleep(Duration::from_secs(15)).await;
                }
            }
        };
        tokio::pin!(backups);
        loop {
            tokio::select! {
                result=&mut training=>break result,
                _=&mut backups=>unreachable!(),
                cancel=async{
                    tokio::time::sleep(Duration::from_secs(2)).await;
                    job.flush(&client,&dir,Transfers::Deferred).await.unwrap_or(false)
                }=>if cancel && !cancelled {
                    cancelled=true;
                    #[cfg(unix)]
                    let _=ctx.shutdown.send(rustix::process::Signal::INT);
                }
            }
        }
    };
    job.backed_up_step = last_step;
    job.report.status = match &result {
        Ok(Some(_)) => Status::Completed,
        Err(e) if cancelled || matches!(e.exit, 130 | 143) => Status::Cancelled,
        _ => Status::Failed,
    };
    job.final_bytes = job.log_bytes().ok().flatten();
    if let Ok(Some(data)) = &result {
        job.final_step = data["steps_completed"].as_u64();
        if save_model && data["format"] == "peft_lora" {
            job.bundle_sha = data["sha256"].as_str().map(str::to_owned);
            ctx.out.note(format!(
                "Saving model · {} bytes",
                job.directory
                    .join("artifact.grad.tar.gz")
                    .metadata()
                    .map(|m| m.len())
                    .unwrap_or_default()
            ));
        }
    }
    // Only discard a launch that never produced a run. A completed run
    // or a known snapshot must survive a temporarily disconnected volume.
    let delivered = if result.is_err() && job.unstarted(&dir).unwrap_or(false) {
        let _ = Delivery::remove_receipt(&dir);
        false
    } else {
        job.save(&dir).is_ok()
            && matches!(
                tokio::time::timeout(
                    Duration::from_secs(if cancelled || result.is_err() { 4 } else { 900 }),
                    job.flush(&client, &dir, Transfers::Live)
                )
                .await,
                Ok(Ok(_))
            )
    };
    checkpoints::warn_expired(ctx, &dir);
    if !delivered && dir.exists() {
        ctx.out.warn(format!(
            "Workspace delivery for {run_id} is pending. Run grad runs sync when connected to retry."
        ));
    }
    if let Ok(Some(data)) = &mut result {
        data["run_id"] = json!(run_id);
        data["sharing"] = sharing;
        data["sharing"]["delivered"] = json!(delivered);
        data["sharing"]["checkpoint_step"] = json!(job.backed_up_step);
        data["sharing"]["checkpoint_pending_bytes"] = json!(checkpoints::remaining(&dir));
        if let Some(id) = &job.validation {
            data["sharing"]["model_import_id"] = json!(id);
            let api = client.artifacts();
            let opts = grad_sdk::WaitOptions::default();
            let validation = api.wait_import(id, &opts);
            match tokio::time::timeout(Duration::from_secs(20), validation).await {
                Ok(Ok(artifact))
                    if artifact.run_id.as_deref() == Some(&run_id)
                        && artifact.workspace_id == job.owner.workspace =>
                {
                    ctx.out.note(format!(
                        "Model saved to workspace · grad chat {}",
                        artifact.id
                    ));
                    data["sharing"]["model_status"] = json!("ready");
                    data["sharing"]["model_version"] = json!(artifact.id);
                    data["sharing"]["model_sha256"] = json!(artifact.sha256);
                }
                Ok(Err(grad_sdk::Error::ArtifactImportFailed(failed))) => {
                    data["sharing"]["model_status"] = json!("failed");
                    ctx.out.warn(format!("Workspace validation failed for {id}. Local model retained. Check grad artifacts get-import {} ({})",id,failed.error_code.as_deref().unwrap_or("validation error")));
                }
                _ => {
                    data["sharing"]["model_status"] = json!("pending");
                    ctx.out.note(format!(
                        "Workspace validation pending · grad artifacts get-import {id}"
                    ));
                }
            }
        }
    }
    result
}

// Take an immutable private copy before requesting any transfer. The
// working directory can be changed or restored between attempts.
async fn model_snapshot(path: PathBuf, digest: String) -> CliResult<tempfile::TempDir> {
    tokio::task::spawn_blocking(move || {
        let dir = tempfile::tempdir()?;
        let copy = dir.path().join("adapter.tar.gz");
        if !path.symlink_metadata()?.is_file() {
            return Err(CliError::usage("Missing trained model."));
        }
        fs::copy(path, &copy)?;
        if grad_sdk::sha256_file(&copy)? != digest {
            return Err(CliError::usage(
                "The run bundle changed. Restore the original to retry backup.",
            ));
        }
        Ok(dir)
    })
    .await
    .map_err(io::Error::other)?
}

pub(crate) async fn retry(ctx: &Ctx, client: &Client) {
    if owner(client).is_some()
        && !matches!(
            tokio::time::timeout(Duration::from_secs(4), sync(ctx, client, Replay::Automatic))
                .await,
            Ok(Ok(_))
        )
    {
        ctx.out
            .warn("Workspace delivery pending. Run grad runs sync to finish.");
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Replay<'a> {
    Automatic,
    All,
    Run {
        id: &'a str,
        digest: Option<&'a str>,
        discard: bool,
    },
}

impl Replay<'_> {
    fn has_trusted_digest(self) -> bool {
        matches!(
            self,
            Self::Run {
                digest: Some(_),
                ..
            }
        )
    }
}

pub(crate) async fn sync(ctx: &Ctx, client: &Client, replay: Replay<'_>) -> CliResult<Vec<Value>> {
    let account = owner(client)
        .ok_or_else(|| CliError::usage("Sign in with grad login to sync local runs."))?;
    let root = outbox()?;
    if let Replay::Run { id, digest, .. } = replay {
        let id = id.to_ascii_lowercase();
        if !id
            .strip_prefix("run_")
            .is_some_and(|s| s.len() == 24 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Err(CliError::usage(
                "Use the full local run ID shown by grad runs sync.",
            ));
        }
        if digest.is_some_and(|sha| sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Err(CliError::usage(
                "Expected a 64-digit hexadecimal dataset SHA-256.",
            ));
        }
        let dir = root.join(&id);
        if dir.try_exists()? && dir.symlink_metadata()?.is_dir() {
            if let Some(run) = recovery::resume(ctx, client, &account, &dir, replay).await? {
                return Ok(vec![run]);
            }
        }
        return Err(CliError::usage(format!(
            "No delivery ready for {id}. Check the original account and run directory, or retry after training or another sync finishes."
        )));
    }
    if !root.try_exists()? {
        return Ok(Vec::new());
    }
    let mut delivered = Vec::new();
    let mut first_error = None;
    for entry in fs::read_dir(root)? {
        let dir = match entry.and_then(|e| Ok((e.path(), e.file_type()?))) {
            Ok((path, kind)) if kind.is_dir() => path,
            Ok(_) => continue,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => {
                first_error.get_or_insert(e.into());
                continue;
            }
        };
        match recovery::resume(ctx, client, &account, &dir, replay).await {
            Ok(Some(run)) => delivered.push(run),
            Ok(None) => {}
            Err(err) => {
                // A broken or unavailable run must not block other deliveries.
                first_error.get_or_insert(err);
            }
        }
    }
    first_error.map_or(Ok(delivered), Err)
}

#[test]
fn reloading_a_receipt_preserves_the_original_report() {
    let dir = tempfile::tempdir().unwrap();
    let mut job: Delivery = serde_json::from_value(json!({
        "owner":{"server":"local","workspace":"test","identity":"owner"},
        "directory":dir.path(),"position":0,"report":{}
    }))
    .unwrap();
    job.report.config.lr = 1.1302960285125326e-7;
    job.report.config.warmup = 1.0 / 11.0;
    job.save(dir.path()).unwrap();
    let saved = fs::read(dir.path().join("state.json")).unwrap();
    let restored: Delivery = serde_json::from_slice(&saved).unwrap();
    assert_eq!(restored.report, job.report);
}

#[test]
fn missing_volume_never_proves_the_end_of_a_metrics_log() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("metrics.jsonl");
    fs::write(&path, "").unwrap();
    for status in [Status::Failed, Status::Cancelled] {
        assert!(read_metrics(&path, 42, &status, MetricMode::Normal).is_err());
    }
    dir.close().unwrap();
    for status in [
        Status::Failed,
        Status::Cancelled,
        Status::Running,
        Status::Completed,
    ] {
        for start in [0, 42] {
            assert!(read_metrics(&path, start, &status, MetricMode::Normal).is_err());
        }
    }
}

#[test]
fn completed_runs_wait_for_the_original_metrics_log() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("metrics.jsonl");
    for status in [Status::Running, Status::Failed, Status::Cancelled] {
        assert_eq!(
            read_metrics(&path, 0, &status, MetricMode::Normal).unwrap(),
            (vec![], 0)
        );
    }
    assert!(read_metrics(&path, 0, &Status::Completed, MetricMode::Normal).is_err());
    // An existing log can legitimately be empty after resuming at the final step.
    fs::write(&path, "").unwrap();
    assert_eq!(
        read_metrics(&path, 0, &Status::Completed, MetricMode::Normal).unwrap(),
        (vec![], 0)
    );
    assert!(read_metrics(&path, 100, &Status::Completed, MetricMode::Normal).is_err());
    fs::write(&path, r#"{"step":1"#).unwrap();
    assert!(read_metrics(&path, 0, &Status::Completed, MetricMode::Normal).is_err());
}

#[test]
fn interior_damage_requires_explicit_recovery_even_across_batch_boundaries() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("metrics.jsonl");
    let row = b"{\"step\":1,\"tokens\":90,\"loss\":0.2}\n";
    let prefix = row.repeat(METRIC_BATCH_SIZE);
    for gap in [b"\xff\n".as_slice(), b"broken\n", b"{}\n"] {
        fs::write(&path, [prefix.as_slice(), gap, row].concat()).unwrap();
        let (_, start) = read_metrics(&path, 0, &Status::Failed, MetricMode::Normal).unwrap();
        assert_eq!(start, prefix.len() as u64);
        for status in [Status::Failed, Status::Cancelled] {
            assert!(read_metrics(&path, start, &status, MetricMode::Normal).is_err());
            let (batch, end) = read_metrics(
                &path,
                start,
                &status,
                MetricMode::Salvage(path.metadata().unwrap().len()),
            )
            .unwrap();
            assert_eq!(batch.len(), 1);
            assert_eq!(end, path.metadata().unwrap().len());
        }
    }
}

#[test]
fn batches_resume_on_complete_lines_and_drop_unrelated_fields() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("metrics.jsonl");
    let mut f = File::create(&path).unwrap();
    writeln!(f, r#"{{"loss":NaN,"step":1,"tokens":90}}"#).unwrap();
    for step in 1..=129 {
        writeln!(f,"{}",json!({"step":step,"loss":0.2,"tokens":90,"eval_metrics":{"eval_loss":0.1,"example":"private"},"prompt":"private"})).unwrap();
    }
    write!(f, "{{\"step\":130").unwrap();
    let (a, next) = read_metrics(&path, 0, &Status::Running, MetricMode::Normal).unwrap();
    assert_eq!(a.len(), 128);
    assert_eq!(a[0].eval_loss, Some(0.1));
    assert!(!json!(a).to_string().contains("private"));
    let (b, end) = read_metrics(&path, next, &Status::Running, MetricMode::Normal).unwrap();
    assert_eq!(b.len(), 1);
    assert_eq!(b[0].step, 129);
    writeln!(f, ",\"tokens\":100,\"loss\":0.1}}").unwrap();
    let (last, _) = read_metrics(&path, end, &Status::Completed, MetricMode::Normal).unwrap();
    assert_eq!(last[0].step, 130);
}

async fn upload_model(
    client: &Client,
    account: &Owner,
    id: &str,
    directory: &Path,
    expected: &str,
) -> CliResult<String> {
    let path = directory.join("artifact.grad.tar.gz");
    let snapshot = model_snapshot(path, expected.to_owned()).await?;
    if !account.can_upload(client) {
        return Err(CliError::usage("Login changed during model backup."));
    }
    Ok(client
        .runs()
        .save_device_model(
            id,
            &account.identity,
            &snapshot.path().join("adapter.tar.gz"),
        )
        .await?
        .id)
}
