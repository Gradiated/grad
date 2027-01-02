//! A pinned MLX snapshot is a set of files. Its directory is the unit of
//! ownership, admission, and removal, including sharded models.
use super::*;

type Files = BTreeMap<String, Asset>;
static MODELS: LazyLock<BTreeMap<String, BTreeMap<String, Files>>> =
    LazyLock::new(|| serde_json::from_str(include_str!("../mlx.json")).expect("MLX model catalog"));

fn files(id: &str, quant: &str) -> CliResult<&'static Files> {
    MODELS
        .get(id)
        .and_then(|m| m.get(quant))
        .ok_or_else(|| err(format!("No MLX {quant} weights for {id}")))
}
fn path(files: &Files) -> CliResult<PathBuf> {
    use sha2::{Digest, Sha256};
    let mut sha = Sha256::new();
    for file in files.values() {
        sha.update(file.sha256.as_bytes());
    }
    Ok(root()?.join("mlx").join(hex::encode(sha.finalize())))
}
fn cached(dir: &Path, files: &Files) -> bool {
    files
        .iter()
        .all(|(name, a)| dir.join(name).metadata().is_ok_and(|m| m.len() == a.bytes))
}
pub(in crate::native) fn variant(id: &str, quant: &str) -> CliResult<(u64, bool)> {
    let files = files(id, quant)?;
    Ok((
        files.values().map(|a| a.bytes).sum(),
        cached(&path(files)?, files),
    ))
}
pub(in crate::native) fn installed(id: &str) -> bool {
    ["q4", "q8"]
        .iter()
        .any(|q| variant(id, q).is_ok_and(|(_, cached)| cached))
}
pub(in crate::native) fn members(
    id: &str,
    quant: &str,
) -> CliResult<impl Iterator<Item = &'static String>> {
    Ok(files(id, quant)?.keys())
}
fn exclusive(dir: &Path) -> CliResult<fs::File> {
    let file = fs::File::open(dir)?;
    file.try_lock().map_err(|_| {
        CliError::general(
            "model_busy",
            "MLX model is in use. Stop it before changing weights.",
        )
    })?;
    Ok(file)
}
pub(in crate::native) async fn materialize(
    id: &str,
    quant: &str,
    mode: Mode,
    opts: &DownloadArgs,
) -> CliResult<PathBuf> {
    let files = files(id, quant)?;
    let dir = path(files)?;
    fs::create_dir_all(dir.parent().unwrap())?;
    let _guard = acquire(&dir, mode, id).await?;
    fs::create_dir_all(&dir)?;
    // Verification can run beside a serving worker. Mutations need sole ownership.
    if cached(&dir, files) {
        let offline = DownloadArgs {
            offline: true,
            ..Default::default()
        };
        let mut valid = true;
        for (name, a) in files {
            if fetch(a, &dir.join(name), mode, id, "weights", &offline)
                .await
                .is_err()
            {
                valid = false;
                break;
            }
        }
        if valid {
            return Ok(dir);
        }
    }
    let _exclusive = exclusive(&dir)?;
    let mut remaining = opts.max_download_gb.map(|gb| (gb * 1e9) as u64);
    let offline = DownloadArgs {
        offline: true,
        ..Default::default()
    };
    let mut pending = Vec::new();
    for (name, a) in files {
        let file = dir.join(name);
        if file.is_file() && fetch(a, &file, mode, id, "weights", &offline).await.is_ok() {
            continue;
        }
        let partial = file
            .with_extension("partial")
            .metadata()
            .map_or(0, |m| m.len());
        let bytes = a.bytes - if partial <= a.bytes { partial } else { 0 };
        if let Some(budget) = remaining.as_mut() {
            *budget = budget.checked_sub(bytes).ok_or_else(|| {
                CliError::general("download_limit", "MLX snapshot exceeds --max-download-gb.")
            })?;
        }
        pending.push((a, file));
    }
    for (a, file) in pending {
        fetch(a, &file, mode, id, "weights", opts).await?;
    }
    Ok(dir)
}
pub(super) fn cleanup(model: Option<&str>, yes: bool) -> CliResult<Vec<PathBuf>> {
    let mut removed = vec![];
    let root = root()?.join("mlx");
    if !root.is_dir() {
        return Ok(removed);
    }
    let mut owners = BTreeMap::new();
    for (id, quants) in MODELS.iter() {
        for files in quants.values() {
            owners.insert(path(files)?, id.as_str());
        }
    }
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let dir = entry.path();
        let name = entry.file_name();
        let hash = name.as_encoded_bytes();
        // A current pin identifies the model even after a weights-only
        // restore. For obsolete revisions require the materializer's lock.
        if hash.len() != 64
            || !hash
                .iter()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b))
            || !entry.file_type()?.is_dir()
            || owners.get(&dir).copied() != model
        {
            continue;
        }
        match dir.with_extension("lock").symlink_metadata() {
            Ok(meta) if !meta.is_file() => continue,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if model.is_none() {
                    continue;
                }
            }
            Err(e) => return Err(e.into()),
            Ok(_) => {}
        }
        if yes {
            let _guard = cache::lock(&dir)?;
            let _exclusive = exclusive(&dir)?;
            fs::remove_dir_all(&dir)?;
        }
        removed.push(dir);
    }
    Ok(removed)
}

#[test]
fn inventories_cover_both_quantizations_and_all_shards() {
    for id in RELEASES.models.keys() {
        for quant in ["q4", "q8"] {
            let files = files(id, quant).unwrap();
            assert!(files.contains_key("tokenizer.json"));
            let count = files.keys().filter(|n| n.ends_with(".safetensors")).count();
            assert_eq!(
                count,
                match (id.as_str(), quant) {
                    ("qwen/qwen3.8-27b", "q4") => 3,
                    ("qwen/qwen3.8-27b", "q8") => 6,
                    ("qwen/qwen3.5-9b", _) => 2,
                    _ => 1,
                }
            );
            assert!(files.values().all(|a| a.sha256.len() == 64 && a.bytes > 0));
        }
    }
}
