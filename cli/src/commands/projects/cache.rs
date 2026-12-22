//! A SHA-256 object has one identity, independent of mirrors and project names.
use super::{label, repository, valid, Ctx};
use crate::output::{CliError, CliResult};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    env, fs, io,
    path::{Path, PathBuf},
};

pub(super) fn root() -> CliResult<PathBuf> {
    env::var_os("GRAD_CACHE_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::home_dir().map(|p| p.join(".grad/cache")))
        .filter(|p| p.is_absolute())
        .map(|p| p.join("sha256"))
        .ok_or_else(|| CliError::usage("Set an absolute GRAD_CACHE_DIR."))
}
fn mirror() -> CliResult<PathBuf> {
    env::var_os("GRAD_ARTIFACT_DIR")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .map(|p| p.join("sha256"))
        .ok_or_else(|| {
            CliError::usage(
                "Set GRAD_ARTIFACT_DIR to a trusted absolute directory or mounted artifact store.",
            )
        })
}
fn verified(path: &Path, sha: &str, size: u64) -> CliResult<bool> {
    if path.is_symlink() || !path.is_file() || path.metadata()?.len() != size {
        return Ok(false);
    }
    let mut hash = Sha256::new();
    io::copy(&mut fs::File::open(path)?, &mut hash)?;
    Ok(hex::encode(hash.finalize()) == sha)
}
fn transfer(from: &Path, to: &Path, sha: &str, size: u64) -> CliResult {
    let source = from.join(sha);
    if !verified(&source, sha, size)? {
        return Err(CliError::usage("Missing or corrupt source object."));
    }
    if to.is_symlink() {
        return Err(CliError::usage("Invalid object directory."));
    }
    fs::create_dir_all(to)?;
    let mut tmp = tempfile::NamedTempFile::new_in(to)?;
    io::copy(&mut fs::File::open(source)?, &mut tmp)?;
    if !verified(tmp.path(), sha, size)? {
        return Err(CliError::usage("Object changed during copy."));
    }
    tmp.persist(to.join(sha)).map_err(|e| e.error)?;
    Ok(())
}
pub(crate) fn status(ctx: &Ctx, selection: Option<String>, op: &str) -> CliResult {
    let project = repository::here()?;
    let rows = repository::records(&project)?;
    let mut states = Vec::<Value>::new();
    let cache = root()?;
    for r in &rows {
        for cp in r["checkpoints"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|cp| cp["capability"] == "trainer_state")
        {
            let name = format!("{}@{}", label(&r["record"]), label(&cp["step"]));
            if selection.as_ref().is_some_and(|s| s != &name) {
                continue;
            }
            let sha = cp["sha256"]
                .as_str()
                .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                .ok_or_else(|| CliError::usage("Expected a SHA-256 digest."))?;
            let size = cp["size_bytes"]
                .as_u64()
                .ok_or_else(|| CliError::usage("Expected a byte count."))?;
            let local = cache.join(sha);
            let mut ok = verified(&local, sha, size)?;
            match op {
                "push" => {
                    let remote = mirror()?;
                    if !verified(&remote.join(sha), sha, size)? {
                        transfer(&cache, &remote, sha, size)?;
                    }
                }
                "pull" if !ok => {
                    transfer(&mirror()?, &cache, sha, size)?;
                    ok = true;
                }
                _ => {}
            }
            states.push(json!({"name":name,"size_bytes":size,"sha256":sha,"cached":ok}));
        }
    }
    if selection.is_some() && states.len() != 1 {
        return Err(CliError::usage(
            "Select one portable checkpoint as RUN@STEP.",
        ));
    }
    ctx.out.line(format!(
        "{} · {} published runs",
        repository::name()?.unwrap_or_else(|| "Local directory".into()),
        rows.len()
    ));
    ctx.out.table(
        &["CHECKPOINT", "BYTES", "CACHE"],
        states
            .iter()
            .map(|s| {
                vec![
                    label(&s["name"]),
                    label(&s["size_bytes"]),
                    if s["cached"] == true {
                        "verified".into()
                    } else {
                        "missing".into()
                    },
                ]
            })
            .collect(),
    );
    if op == "push" {
        ctx.out
            .line("Verified the selected object in the configured store.")
    }
    ctx.out.done(&json!({"runs":rows.len(),"objects":states}))
}

fn git(args: &[&str]) -> CliResult<Vec<u8>> {
    let out = std::process::Command::new("git")
        .current_dir(repository::here()?)
        .args(args)
        .output()?;
    if !out.status.success() {
        return Err(CliError::usage(
            "Git revision or record unavailable. Fetch the branch and check its run directory.",
        ));
    }
    Ok(out.stdout)
}
fn revision(reference: &str) -> CliResult<String> {
    if reference.is_empty() || reference.starts_with('-') || !reference.split('/').all(valid) {
        return Err(CliError::usage("Expected a Git branch or commit."));
    }
    let oid = git(&[
        "rev-parse",
        "--verify",
        "--end-of-options",
        &format!("{reference}^{{commit}}"),
    ])?;
    Ok(String::from_utf8_lossy(&oid).trim().to_owned())
}
pub(crate) fn diff(ctx: &Ctx, reference: &str) -> CliResult {
    let oid = revision(reference)?;
    let files = git(&[
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--relative",
        "--name-status",
        &oid,
        "--",
        ".",
    ])?;
    let text = String::from_utf8_lossy(&files);
    ctx.out.line(&text);
    if text.lines().any(|l| l.contains("datasets/")) {
        ctx.out
            .line("Training data changed. Compare results with care.")
    }
    ctx.out.done(&json!({"revision":oid,"files":text}))
}
pub(super) fn historic(reference: &str, name: &str) -> CliResult<Value> {
    if !valid(name) {
        return Err(CliError::usage("Expected REF:RUN."));
    }
    let oid = revision(reference)?;
    let dir = tempfile::tempdir()?;
    let root = dir.path().join("runs").join(name);
    fs::create_dir_all(&root)?;
    for file in ["run.json", "metrics.jsonl", "evaluations.json"] {
        if file == "evaluations.json"
            && serde_json::from_slice::<Value>(&fs::read(root.join("run.json"))?)
                .ok()
                .is_none_or(|r| r.get("evaluations_sha256").is_none())
        {
            continue;
        }
        let object = format!("{oid}:./runs/{name}/{file}");
        let bytes = git(&["cat-file", "-s", &object])?;
        if String::from_utf8_lossy(&bytes)
            .trim()
            .parse::<usize>()
            .unwrap_or(usize::MAX)
            > 8 * 1024 * 1024
        {
            return Err(CliError::usage("Oversized Git record."));
        }
        fs::write(root.join(file), git(&["cat-file", "blob", &object])?)?;
    }
    repository::records(dir.path())?
        .pop()
        .ok_or_else(|| CliError::usage("Missing run record."))
}
