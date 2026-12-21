//! Project boundaries and portable records. Discovery never runs project code.
use super::{items, label, resolve, selection, valid, Ctx};
use crate::output::{CliError, CliResult};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};

fn manifest(dir: &Path) -> CliResult<Option<String>> {
    let file = dir.join("grad.toml");
    if file.is_symlink() {
        return Err(CliError::usage("grad.toml must be a regular file."));
    }
    if !file.try_exists()? {
        return Ok(None);
    }
    if !file.is_file() || file.metadata()?.len() > 65536 {
        return Err(CliError::usage("Invalid project manifest."));
    }
    let doc = fs::read_to_string(&file)?
        .parse::<toml::Value>()
        .map_err(|_| CliError::usage(format!("Invalid {}.", file.display())))?;
    let name = doc
        .get("project")
        .and_then(|v| v.get("name"))
        .and_then(|v| v.as_str())
        .filter(|s| {
            valid(s)
                && s.len() <= 64
                && s.as_bytes()[0].is_ascii_alphanumeric()
                && !s.starts_with("prj_")
                && s.to_ascii_lowercase() == *s
        })
        .ok_or_else(|| {
            CliError::usage(format!(
                "Expected a lowercase [project] name in {}.",
                file.display()
            ))
        })?;
    Ok(Some(name.into()))
}

pub(in crate::commands) fn root(start: &Path) -> CliResult<Option<PathBuf>> {
    for d in start.ancestors() {
        if manifest(d)?.is_some() || d.join(".grad/project.json").is_file() {
            return Ok(Some(d.into()));
        }
        if d.join(".git").exists() {
            break;
        }
    }
    Ok(None)
}
pub(super) fn here() -> CliResult<PathBuf> {
    let cwd = std::env::current_dir()?;
    Ok(root(&cwd)?.unwrap_or(cwd))
}
pub(super) fn name() -> CliResult<Option<String>> {
    manifest(&here()?)
}

pub(super) fn init(dir: &Path, slug: &str) -> CliResult {
    if manifest(dir)?.is_none() && valid(slug) {
        use std::io::Write;
        fs::File::create_new(dir.join("grad.toml"))?
            .write_all(format!("[project]\nname = \"{slug}\"\n").as_bytes())?;
    }
    Ok(())
}

pub(super) fn discover() -> CliResult<Vec<Value>> {
    let cwd = std::env::current_dir()?;
    let start = here()?;
    let mut projects = Vec::new();
    let mut stack = vec![start.clone()];
    let mut visited = 0;
    while let Some(dir) = stack.pop() {
        visited += 1;
        if visited > 10000 {
            return Err(CliError::usage(
                "Too many directories. Select a smaller project root.",
            ));
        }
        if let Some(name) = manifest(&dir)? {
            let path = dir.strip_prefix(&cwd).unwrap_or(&dir);
            projects.push(json!({"name":name,"directory":if path.as_os_str().is_empty(){Path::new(".")}else{path},
                "run_count":record_dirs(&dir)?.len()}));
        }
        for item in fs::read_dir(&dir)? {
            let item = item?;
            if !item.file_type()?.is_dir() {
                continue;
            }
            let n = item.file_name();
            let n = n.to_string_lossy();
            if n.starts_with('.')
                || matches!(
                    n.as_ref(),
                    "venv" | "target" | "node_modules" | "__pycache__" | "runs" | "dist" | "build"
                )
                || item.path().join(".git").exists()
            {
                continue;
            }
            stack.push(item.path());
        }
    }
    projects.sort_by_key(|p| label(&p["directory"]));
    Ok(projects)
}
fn input(path: &Path) -> CliResult<Vec<u8>> {
    if path.is_symlink() || !path.is_file() || path.metadata()?.len() > 8 * 1024 * 1024 {
        return Err(CliError::usage("Expected a bounded, ordinary run file."));
    }
    Ok(fs::read(path)?)
}
fn digest(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}
fn record_dirs(root: &Path) -> CliResult<Vec<PathBuf>> {
    let dir = root.join("runs");
    let mut rows = Vec::new();
    if dir.is_symlink() {
        return Err(CliError::usage("Expected a local runs directory."));
    }
    if !dir.is_dir() {
        return Ok(rows);
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !entry.file_type()?.is_dir() || !path.join("run.json").is_file() {
            continue;
        }
        if path.join("run.json").is_symlink() {
            return Err(CliError::usage("Expected a regular run record."));
        }
        rows.push(path);
    }
    Ok(rows)
}

pub(super) fn records(root: &Path) -> CliResult<Vec<Value>> {
    let mut rows = Vec::new();
    for path in record_dirs(root)? {
        let err = || {
            CliError::usage(format!(
                "Invalid version or file digest in {}",
                path.display()
            ))
        };
        let mut row: Value =
            serde_json::from_slice(&input(&path.join("run.json"))?).map_err(|_| err())?;
        if row["version"] != 1 || row["id"].as_str().is_none_or(|v| !valid(v)) {
            return Err(err());
        }
        let metrics = input(&path.join("metrics.jsonl"))?;
        if row["metrics_sha256"] != digest(&metrics) {
            return Err(err());
        }
        let points = metrics
            .split(|&v| v == b'\n')
            .filter(|v| !v.is_empty())
            .map(serde_json::from_slice)
            .collect::<Result<Vec<Value>, _>>()
            .map_err(|_| err())?;
        if let Some(hash) = row.get("evaluations_sha256") {
            let evaluations = input(&path.join("evaluations.json"))?;
            if hash != &digest(&evaluations) {
                return Err(err());
            }
            row["evaluations"] = serde_json::from_slice(&evaluations).map_err(|_| err())?;
        }
        row["metrics"] = Value::Array(points);
        row["record"] = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string()
            .into();
        rows.push(row);
    }
    rows.sort_by_key(|v| std::cmp::Reverse(label(&v["created_at"])));
    Ok(rows)
}

/// Read only the files named by the export, never the current working source.
pub(super) fn from_record(name: &str, step: Option<u32>) -> CliResult<Value> {
    let root = here()?;
    let rows = records(&root)?;
    let mut run = resolve(&rows, name)?.clone();
    let folder = run["record"]
        .as_str()
        .filter(|s| valid(s))
        .ok_or_else(|| CliError::usage("Invalid run directory."))?;
    let source = root.join("runs").join(folder).join("source");
    let mut launch = run["launch"].take();
    let hashes = launch["files"]
        .as_object()
        .filter(|files| !files.is_empty() && files.len() <= 256)
        .ok_or_else(|| {
            CliError::usage(
                "No source in this record. Export the original run with --include-source.",
            )
        })?;
    if source.is_symlink() || !source.is_dir() {
        return Err(CliError::usage("Expected a regular source directory."));
    }
    let mut files = json!({});
    let mut remaining = 800_000;
    for (name, hash) in hashes {
        super::check_source_path(name)?;
        let mut path = source.clone();
        for component in name.split('/') {
            path.push(component);
            if path.is_symlink() {
                return Err(CliError::usage(
                    "Linked files are not allowed in exported source.",
                ));
            }
        }
        let bytes = input(&path)?;
        if bytes.len() > remaining || *hash != digest(&bytes) {
            return Err(CliError::usage(
                "Exported source exceeds 800 KB or fails its digest check.",
            ));
        }
        remaining -= bytes.len();
        files[name] = String::from_utf8(bytes)
            .map_err(|_| CliError::usage("Expected UTF-8 source."))?
            .into();
    }
    launch["files"] = files;
    if let Some(step) = step {
        let matches: Vec<_> = run["checkpoints"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|cp| {
                cp["step"] == step
                    && cp["format"] == "trainer_state"
                    && cp["cursor"].is_u64()
                    && cp["driver"].is_string()
                    && cp["id"].as_str().is_some_and(valid)
            })
            .collect();
        let [state] = matches.as_slice() else {
            return Err(CliError::usage("Expected one training checkpoint with a driver and cursor at this step. Omit --step for source only."));
        };
        if !launch["settings"].is_object()
            || !launch["variant"].is_string()
            || !run["model"].is_string()
        {
            return Err(CliError::usage(
                "Missing checkpoint launch settings. Omit --step for source only.",
            ));
        }
        launch["settings"]["model"] = run["model"].clone();
        launch["driver"] = state["driver"].clone();
        launch["cursor"] = state["cursor"].clone();
        run["checkpoint"] = (*state).clone();
    }
    run["source"] = launch;
    Ok(run)
}

pub(in crate::commands) async fn export(
    ctx: &Ctx,
    run: String,
    project: Option<String>,
    state_step: Option<u32>,
    include_source: bool,
) -> CliResult {
    let reference = selection(ctx, project)
        .await?
        .filter(|s| s != ".")
        .unwrap_or_else(|| "default".into());
    let c = ctx.client().await?;
    let id = if run.starts_with("trn_") || run.starts_with("run_") {
        run
    } else {
        label(&resolve(&items(&c.project_runs(&reference, None).await?)?, &run)?["id"])
    };
    let mut r = c.project_runs(&reference, Some(&id)).await?["data"][0].take();
    if r["id"] != id {
        return Err(CliError::usage("Run unavailable in this project."));
    }
    let name = r["name"]
        .as_str()
        .filter(|s| valid(s))
        .unwrap_or(&id)
        .to_owned();
    let root = here()?;
    let folder = root.join("runs");
    if folder.is_symlink() || !valid(&name) {
        return Err(CliError::usage("Unsafe run output directory."));
    }
    fs::create_dir_all(&folder)?;
    let name = if name != id && folder.join(&name).try_exists()? && valid(&id) {
        id
    } else {
        name
    };
    let dest = folder.join(&name);
    if dest.try_exists()? || dest.is_symlink() {
        return Err(CliError::usage(
            "Run record already exists. Move it before exporting again.",
        ));
    }
    let temp = tempfile::tempdir_in(&folder)?;
    let stage = temp.path().join("record");
    fs::create_dir(&stage)?;
    let mut metrics = Vec::new();
    for row in r["metrics"].as_array().into_iter().flatten() {
        let mut values = json!({});
        for key in [
            "reward",
            "loss",
            "mean_reward",
            "correct_tokens",
            "incorrect_tokens",
            "eval_loss",
            "accuracy",
            "eval_accuracy",
        ] {
            if row["metrics"][key].is_number() {
                values[key] = row["metrics"][key].clone();
            }
        }
        if values != json!({}) {
            metrics.extend(
                json!({"step":row["step"],"metrics":values})
                    .to_string()
                    .as_bytes(),
            );
            metrics.push(b'\n');
        }
    }
    fs::write(stage.join("metrics.jsonl"), &metrics)?;
    let mut doc = json!({"version":1,"metrics":"metrics.jsonl","metrics_sha256":digest(&metrics)});
    for k in [
        "id",
        "kind",
        "name",
        "status",
        "model",
        "step",
        "total_steps",
        "created_at",
        "finished_at",
        "parent_id",
        "parent_step",
        "parent_checkpoint",
    ] {
        doc[k] = r[k].take();
    }
    let mut launch = json!({});
    for k in [
        "id", "script", "revision", "variant", "python", "sdk", "dirty",
    ] {
        launch[k] = r["launch"][k].clone();
    }
    for key in ["group_size", "max_tokens", "steps", "seed"] {
        if r["launch"]["settings"][key].is_number() {
            launch["settings"][key] = r["launch"]["settings"][key].clone();
        }
    }
    for key in ["name", "dataset", "environment", "rows_sha256"] {
        if let Some(value) = r["launch"]["settings"][key].as_str().filter(|s| valid(s)) {
            launch["settings"][key] = value.into();
        }
    }
    if include_source {
        let files = r["launch"]["files"].as_object().ok_or_else(|| {
            CliError::usage("No captured source. Export without --include-source.")
        })?;
        super::checkout(&stage.join("source"), &r["launch"]["files"])?;
        for (path, content) in files {
            launch["files"][path] = digest(content.as_str().unwrap().as_bytes()).into();
        }
        ctx.out.note("Review source and datasets for private material and redistribution rights before committing.");
    }
    doc["launch"] = launch;
    let scores = r["evaluations"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|row| {
            json!({"id":row["id"],"tasks":row["tasks"],"version":row["version"],
            "samples":row["samples"],"score":row["score"],"errors":row["errors"]})
        })
        .collect::<Vec<_>>();
    let evaluations = format!("{:#}\n", Value::Array(scores));
    fs::write(stage.join("evaluations.json"), &evaluations)?;
    doc["evaluations_sha256"] = digest(evaluations.as_bytes()).into();
    let mut states = Vec::new();
    let mut archived = false;
    for cp in r["checkpoints"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|cp| cp["can_restore"] == true)
    {
        let mut item = json!({"kind":"training_checkpoint","id":cp["id"],"step":cp["step"],"sha256":cp["sha256"],"size_bytes":cp["size_bytes"],
             "driver":cp["metadata"]["driver"],"cursor":cp["metadata"]["cursor"],"format":"trainer_state","capability":"reference"});
        if !archived
            && state_step.is_some_and(|s| cp["step"] == s)
            && cp["metadata"]["cursor"].is_number()
        {
            use base64::{engine::general_purpose::STANDARD, Engine};
            let mut archive = c.export_state(&label(&cp["id"])).await?;
            let body = archive["data"].take();
            let bytes = STANDARD
                .decode(body.as_str().unwrap_or_default())
                .map_err(|_| CliError::usage("Invalid training archive."))?;
            let sha = digest(&bytes);
            if cp["sha256"] != sha
                || archive["sha256"] != sha
                || archive["step"] != cp["step"]
                || archive["model"] != doc["model"]
            {
                return Err(CliError::usage("Checkpoint integrity check failed."));
            }
            let cache = super::cache::root()?;
            if cache.is_symlink() {
                return Err(CliError::usage(
                    "Refusing to follow a checkpoint cache link.",
                ));
            }
            fs::create_dir_all(&cache)?;
            let mut tmp = tempfile::NamedTempFile::new_in(&cache)?;
            std::io::Write::write_all(&mut tmp, &bytes)?;
            tmp.persist(cache.join(&sha)).map_err(|e| e.error)?;
            item["archive"] = archive;
            item["capability"] = "trainer_state".into();
            ctx.out.line(format!(
                "Cached sha256:{sha}. Transfer separately with permission."
            ));
            archived = true;
        }
        states.push(item);
    }
    if state_step.is_some() && !archived {
        return Err(CliError::usage(
            "No retained checkpoint with a driver cursor at that step.",
        ));
    }
    doc["checkpoints"] = Value::Array(states);
    fs::write(stage.join("run.json"), format!("{doc:#}\n"))?;
    fs::rename(stage, &dest)?;
    ctx.out
        .line(format!("Exported runs/{name}. Review before committing."));
    ctx.out.done(&doc)
}
