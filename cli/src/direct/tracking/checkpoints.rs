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
        if step > 0
            && entry.file_type()?.is_file()
            && sha.len() == 64
            && sha.bytes().all(|b| b.is_ascii_hexdigit())
        {
            files.push(Pending {
                step,
                sha: sha.into(),
                path: entry.path(),
                bytes: entry.metadata()?.len(),
            });
        }
    }
    files.sort_by_key(|file| file.step);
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
    for file in pending(dir)? {
        if !account.can_upload(client) {
            return Err(CliError::usage(
                "Sign back into the original workspace for checkpoint backup.",
            ));
        }
        let ck = client
            .runs()
            .save_device_checkpoint(id, &account.identity, file.step, &file.path, &file.sha)
            .await?;
        if ck.sha256 != file.sha
            || ck.step != file.step
            || ck.run_id.as_deref() != Some(id)
            || ck.workspace_id != account.workspace
            || ck.size_bytes != file.bytes as i64
        {
            return Err(CliError::usage("Unexpected checkpoint acknowledgement."));
        }
        *last = Some(file.step);
        fs::remove_file(file.path)?;
    }
    Ok(())
}
