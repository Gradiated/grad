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
        let result = client
            .runs()
            .save_device_checkpoint(id, &account.identity, file.step, &file.path, &file.sha)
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
            Err(_) if !file.path.try_exists()? => continue,
            Err(e) if matches!(e.status(), 400 | 404 | 409 | 413 | 422) => {
                failure.get_or_insert(e);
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
    failure.map_or(Ok(()), |e| Err(e.into()))
}
