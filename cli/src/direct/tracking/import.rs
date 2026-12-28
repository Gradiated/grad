//! An explicit, one-way import of a completed standalone run. Never scan
//! working directories at login or infer consent from an existing profile.
use super::*;
use sha2::{Digest, Sha256};

pub(crate) async fn historical(
    ctx: &Ctx,
    client: &Client,
    path: &Path,
    project: Option<String>,
    yes: bool,
) -> CliResult {
    let account = owner(client).filter(|o| o.models).ok_or_else(|| {
        CliError::usage("Sign in with grad login and artifact upload access to import a local run.")
    })?;
    let directory = path.canonicalize()?;
    let source=directory.file_name().and_then(|s|s.to_str()).and_then(|id|id.strip_prefix("run_"))
        .filter(|s|s.len()==32 && s.bytes().all(|b|b.is_ascii_hexdigit()))
        .ok_or_else(||CliError::usage("Choose a completed standalone .grad/runs/run_… directory. Use grad runs sync for a signed-in run."))?;
    let _guard = match File::open(directory.join(".run.lock")) {
        Ok(f) => {
            f.try_lock_shared()
                .map_err(|_| CliError::usage("Wait for this training run to finish."))?;
            Some(f)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => return Err(e.into()),
    };
    for name in [
        "plan.json",
        "metrics.jsonl",
        "records.sha256",
        "artifact.grad.tar.gz",
    ] {
        if !directory.join(name).symlink_metadata()?.is_file() {
            return Err(CliError::usage(
                "Expected regular files in a completed local run.",
            ));
        }
    }
    let plan: Value = serde_json::from_slice(&fs::read(directory.join("plan.json"))?)
        .map_err(io::Error::other)?;
    let config = grad_core::device_config(&plan["resolved_config"])
        .filter(|v| {
            v["adapter"]["merge_on_export"] == false && plan["local_data"]["has_images"] != true
        })
        .ok_or_else(|| CliError::usage("Only completed text SFT adapter runs can be imported."))?;
    let digest = fs::read_to_string(directory.join("records.sha256"))?;
    if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(CliError::usage("Invalid input fingerprint."));
    }
    let bundle = directory.join("artifact.grad.tar.gz");
    let sha = grad_sdk::sha256_file(&bundle)?;
    let project = crate::commands::projects::selection(project, None)?;
    let hash = hex::encode(Sha256::digest(format!(
        "grad-import-v1\0{}\0{}\0{source}\0{sha}",
        account.workspace, account.identity
    )));
    let run_id = format!("run_{}", &hash[..24]);
    let mut result = json!({"run_id":run_id,"source":format!("run_{source}"),"workspace_id":account.workspace,"project":project,"config":config,
        "metrics":true,"dataset":false,"dataset_sha256":digest,"model_sha256":sha,"model_bytes":bundle.metadata()?.len(),"checkpoints":false,"submitted":false});
    ctx.out.line(format!("{} → workspace {} · settings, numeric metrics, input fingerprint and {} model bytes · no training examples or checkpoints",config["name"],account.workspace,bundle.metadata()?.len()));
    if !yes {
        ctx.out.line("Preview only. Repeat with --yes to import.");
        return ctx.out.done(&result);
    }
    let root = outbox()?;
    crate::local::private_dir(&root)?;
    let dir = root.join(&run_id);
    crate::local::private_dir(&dir)?;
    let lock = File::options()
        .create(true)
        .append(true)
        .open(dir.join("delivery.lock"))?;
    lock.try_lock()
        .map_err(|_| CliError::usage("This run is already syncing."))?;
    let pending = dir.join("state.json").try_exists()?;
    let mut job = if pending {
        let mut saved: Delivery =
            serde_json::from_slice(&fs::read(dir.join("state.json"))?).map_err(io::Error::other)?;
        if !saved.owner.matches(&account)
            || saved.bundle_sha.as_ref() != Some(&sha)
            || ((saved.report.offset != 0 || saved.salvage_acked)
                && saved.report.project != project)
            || saved.report.dataset_sha256 != digest
        {
            return Err(CliError::usage(
                "An import is already pending. Restore the original and use grad runs sync.",
            ));
        }
        if saved.report.project != project {
            // Offset zero can mean either a rejected project or a lost
            // reply. Journal the correction before sending only if the
            // server has no run yet. Otherwise flush must confirm it.
            saved.report.project = project;
            match client.runs().get(&run_id).await {
                Err(e) if e.status() == 404 => saved.save(&dir)?,
                Err(e) => return Err(e.into()),
                Ok(_) => {}
            }
        }
        saved
    } else {
        // Re-import after the first delivery should also work for journals
        // spanning multiple batches. A finished report is never reopened.
        match client.runs().get(&run_id).await {
            Ok(run) => {
                if run.dataset_sha256.as_deref() != Some(&digest)
                    || run.workspace_id != account.workspace
                {
                    return Err(CliError::usage(
                        "This source already belongs to a different run.",
                    ));
                }
                match run.status {
                    grad_sdk::RunStatus::Running => {} // replay the journal from the start
                    grad_sdk::RunStatus::Completed => {
                        if run.artifact_id.is_none() {
                            // A terminal report and acceptance by the importer
                            // are separate commits. Retrying the latter is idempotent.
                            result["model_import_id"] = json!(
                                upload_model(client, &account, &run_id, &directory, &sha).await?
                            );
                        }
                        result["submitted"] = json!(true);
                        result["artifact_id"] = json!(run.artifact_id);
                        ctx.out.line(format!("Submitted · grad runs get {run_id}"));
                        let _ = fs::remove_file(dir.join("delivery.lock"));
                        let _ = fs::remove_dir(&dir);
                        return ctx.out.done(&result);
                    }
                    _ => return Err(CliError::usage("The previous import did not complete.")),
                }
            }
            Err(e) if e.status() == 404 => {}
            Err(e) => return Err(e.into()),
        }
        let report = DeviceRunReport {
            run_id: run_id.clone(),
            execution_identity: account.identity.clone(),
            project,
            dataset_sha256: digest,
            total_steps: plan["estimated_steps"]
                .as_i64()
                .filter(|n| *n > 0)
                .ok_or_else(|| CliError::usage("Missing estimated steps."))?,
            config: serde_json::from_value(config).map_err(io::Error::other)?,
            status: Status::Completed,
            ..Default::default()
        };
        Delivery {
            owner: account,
            directory,
            report,
            position: 0,
            final_step: None,
            final_bytes: None,
            salvage_acked: false,
            bundle_sha: Some(sha),
            validation: None,
            backed_up_step: None,
        }
    };
    if !pending {
        job.save(&dir)?;
    }
    job.flush(client, &dir, Transfers::Recovered).await?;
    result["submitted"] = json!(true);
    result["model_import_id"] = json!(job.validation);
    ctx.out.line(format!("Submitted · grad runs get {run_id}"));
    ctx.out.done(&result)
}
