//! Only the trainer publishes archives. Only the holder of the delivery
//! lock may remove one, after verifying the workspace acknowledgement.
use super::*;

struct Pending {
    step: i64,
    sha: String,
    path: PathBuf,
    bytes: u64,
}

fn pending(dir: &Path) -> CliResult<Vec<Pending>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some((step, sha)) = name
            .to_str()
            .and_then(|n| n.strip_suffix(".recovery"))
            .and_then(|s| s.split_once('-'))
        else {
            continue;
        };
        let Ok(step) = step.parse::<i64>() else {
            continue;
        };
        // The trainer can rotate an older archive while we scan or upload.
        let metadata = match entry.metadata() {
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            result => result?,
        };
        if step > 0
            && metadata.is_file()
            && sha.len() == 64
            && sha.bytes().all(|b| b.is_ascii_hexdigit())
        {
            files.push(Pending {
                step,
                sha: sha.into(),
                path: entry.path(),
                bytes: metadata.len(),
            });
        }
    }
    // A terminal report pins the latest available checkpoint. Send the
    // newest first so replays never pin intermediate steps permanently.
    files.sort_by_key(|file| std::cmp::Reverse(file.step));
    Ok(files)
}

// Even an empty or unreadable archive needs explicit sync to diagnose it.
pub(super) fn is_empty(dir: &Path) -> bool {
    pending(dir).is_ok_and(|files| files.is_empty())
}

// A legacy receipt can predate the first metric report. Its checkpoint
// carries the original dataset digest even if no adapter was produced.
pub(super) fn snapshot(dir: &Path) -> CliResult<Option<String>> {
    let mut failure = None;
    for file in pending(dir)? {
        match archive_snapshot(&file) {
            Ok(digest) => return Ok(Some(digest)),
            Err(err) => failure = Some(err),
        }
    }
    failure.map_or(Ok(None), Err)
}

fn archive_snapshot(file: &Pending) -> CliResult<String> {
    use std::io::Read;
    if grad_sdk::sha256_file(&file.path)? != file.sha {
        return Err(CliError::usage("The pending local checkpoint has changed."));
    }
    let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(File::open(&file.path)?));
    for entry in archive.entries()? {
        let mut entry = entry?;
        if entry.path()? == Path::new("records.sha256")
            && entry.header().entry_type().is_file()
            && entry.size() == 64
        {
            let mut digest = String::new();
            entry.read_to_string(&mut digest)?;
            if digest.bytes().all(|b| b.is_ascii_hexdigit()) && digest.len() == 64 {
                return Ok(digest);
            }
            break;
        }
    }
    Err(CliError::usage(
        "The pending checkpoint has no dataset digest.",
    ))
}

// Retention is final on the server. Keep local recovery bytes outside
// the upload queue without counting this step as a successful backup.
fn retain_expired(file: &Pending) -> CliResult {
    let dir = file.path.with_file_name("expired");
    crate::local::private_dir(&dir)?;
    let target = dir.join(format!("{}-{}.recovery", file.step, file.sha));
    match fs::rename(&file.path, target) {
        Err(e) if e.kind() == io::ErrorKind::NotFound && !file.path.try_exists()? => Ok(()),
        result => Ok(result?),
    }
}

pub(super) fn warn_expired(ctx: &Ctx, dir: &Path) {
    let path = dir.join("expired");
    if path.is_dir() {
        ctx.out.warn(format!(
            "Workspace checkpoints expired. Local recovery files remain in {}",
            path.display()
        ));
    }
}

pub(super) fn remaining(dir: &Path) -> Option<u64> {
    if !dir.exists() {
        return Some(0);
    }
    Some(pending(dir).ok()?.iter().map(|p| p.bytes).sum())
}

pub(super) async fn upload(
    client: &Client,
    dir: &Path,
    id: &str,
    account: &Owner,
    last: &mut Option<i64>,
) -> CliResult {
    let mut failure = None;
    for file in pending(dir)? {
        // Earlier journals used the model grant for both uploads.
        // Only replay existing archives under a verified checkpoint grant.
        if !(account.checkpoints || account.models)
            || !owner(client).is_some_and(|o| account.matches(&o) && o.checkpoints)
        {
            return Err(CliError::usage(
                "Sign back into the original workspace for checkpoint backup.",
            ));
        }
        // Upload order is descending. If a newer step failed, this is a
        // fallback, even when the workspace already saw the terminal report.
        let input = grad_sdk::DeviceCheckpointRequest {
            run_id: id.to_owned(),
            execution_identity: account.identity.clone(),
            step: file.step,
            upload_id: file.sha.clone(),
            newer_pending: failure
                .as_ref()
                .and_then(|(step, _)| (*step > file.step).then_some(true)),
        };
        let result = client
            .runs()
            .upload_device_checkpoint(&input, &file.path)
            .await;
        match result {
            Ok(ck)
                if ck.sha256 == file.sha
                    && ck.step == file.step
                    && ck.run_id.as_deref() == Some(id)
                    && ck.workspace_id == account.workspace
                    && ck.size_bytes == file.bytes as i64 => {}
            Ok(_) => return Err(CliError::usage("Unexpected checkpoint acknowledgement.")),
            // A periodic and final save can represent the same optimizer
            // step with different archive digests. The first commit wins.
            Err(e) if e.status() == 409 && e.code() == "checkpoint_exists" => {}
            Err(e) if e.status() == 410 && e.code() == "checkpoint_expired" => {
                retain_expired(&file)?;
                continue;
            }
            Err(_) if !file.path.try_exists()? => continue,
            // Keep a damaged file pending, but let healthy checkpoints upload.
            Err(e)
                if matches!(e, grad_sdk::Error::InvalidInput(_))
                    || matches!(e.status(), 400 | 404 | 409 | 413 | 422) =>
            {
                failure.get_or_insert((file.step, e));
                continue;
            }
            Err(e) => return Err(e.into()),
        }
        *last = Some(last.unwrap_or_default().max(file.step));
        if let Err(e) = fs::remove_file(file.path) {
            if e.kind() != io::ErrorKind::NotFound {
                return Err(e.into());
            }
        }
    }
    failure.map_or(Ok(()), |(_, e)| Err(e.into()))
}

#[test]
fn zero_byte_checkpoint_still_needs_explicit_sync() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(format!("1-{}.recovery", "a".repeat(64)));
    File::create(path).unwrap();
    assert_eq!(remaining(dir.path()), Some(0));
    assert!(!is_empty(dir.path()));
}

#[test]
fn expired_checkpoint_leaves_the_queue_without_losing_recovery_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let name = format!("1-{}.recovery", "a".repeat(64));
    let bytes = b"optimizer state";
    fs::write(dir.path().join(&name), bytes).unwrap();
    let files = pending(dir.path()).unwrap();
    retain_expired(&files[0]).unwrap();
    assert_eq!(remaining(dir.path()), Some(0));
    assert_eq!(
        fs::read(dir.path().join("expired").join(name)).unwrap(),
        bytes
    );
}
