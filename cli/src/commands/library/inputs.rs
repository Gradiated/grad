//! Inputs shared by paper training plans and Harbor evaluation fingerprints.
mod compose;

use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use super::{CliError, CliResult};
use crate::commands::envs_verify::{self, ParsedTask};

#[derive(Default)]
pub(super) struct Inputs {
    files: BTreeMap<PathBuf, Kind>,
    compose_variables: BTreeSet<String>,
    compose_imports: bool,
    check_shell_env: bool,
    filtered_compose_env: bool,
    compose_contexts: BTreeMap<PathBuf, Vec<[u8; 32]>>,
}

// Keep byte digests compatible with existing paper forks. Record the mode
// separately so a chmod alone is visible in both grad.lock and a launch plan.
#[derive(Default)]
pub(super) struct Fingerprints {
    pub hashes: BTreeMap<String, String>,
    pub execute_bits: BTreeMap<String, u32>,
    pub links: BTreeSet<String>,
    pub compose_variables: Vec<String>,
    pub compose_imports: bool,
    pub filtered_compose_env: bool,
    pub compose_context_sha256: BTreeMap<String, String>,
}

#[derive(PartialEq)]
enum Tree<'a> {
    Upload,
    ComposeBuild(&'a Path),
}

enum Kind {
    File,
    Link,
}

// A shell does not have the Python SDK to stringify structured task values.
// Reuse the planner's project traversal so imports and .env aliases count too.
pub(crate) fn check_compose_shell(
    manifest: &Path,
    suite: &Path,
    env: &toml::Table,
) -> CliResult<()> {
    Inputs {
        check_shell_env: true,
        ..Inputs::default()
    }
    .compose(manifest, suite, env)
}

impl Inputs {
    fn from_files(paths: impl IntoIterator<Item = PathBuf>) -> Self {
        Self {
            files: paths.into_iter().map(|p| (p, Kind::File)).collect(),
            ..Self::default()
        }
    }

    pub(super) fn file(&mut self, path: PathBuf) {
        self.files.insert(path, Kind::File);
    }

    fn task(&mut self, task: &ParsedTask, suite: &Path) -> CliResult<()> {
        // The Harbor loader reads these directly, including shared metadata links.
        self.file(task.path.join("task.toml"));
        self.file(task.path.join("instruction.md"));
        let environment = task.path.join("environment");
        if let Some(build) = task.dockerfile.as_ref().or(task.compose_file.as_ref()) {
            // resolve_dockerfile_context uses the resolved file's parent for COPY.
            if build.is_symlink()
                && build.canonicalize()?.parent() != Some(environment.canonicalize()?.as_path())
            {
                return Err(CliError::usage(format!(
                    "{} changes the build context. Link the whole environment directory so the plan includes all build inputs.",
                    build.display()
                )));
            }
        }
        if let Some(compose) = &task.compose_file {
            self.filtered_compose_env |= !task.filtered_compose_env.is_empty();
            self.compose(compose, suite, &task.env)?;
        } else {
            self.tree(&environment, Tree::Upload)?;
            // Docker reads the recipe even if COPY cannot see it.
            if let Some(recipe) = &task.dockerfile {
                self.file(recipe.clone());
            }
        }
        self.tree(&task.tests_dir, Tree::Upload)?;
        self.tree(&task.solution_dir, Tree::Upload)
    }

    fn tree(&mut self, root: &Path, mode: Tree<'_>) -> CliResult<()> {
        if !root.try_exists()? && !root.is_symlink() {
            return Ok(());
        }
        if !root.is_dir() {
            return Err(CliError::usage(format!(
                "Expected a directory at {}",
                root.display()
            )));
        }
        let exclusions = match mode {
            Tree::Upload => grad_sdk::ArchiveExclusions::from_root(root),
            Tree::ComposeBuild(ignore) => grad_sdk::ArchiveExclusions::for_compose_build(ignore),
        }
        .map_err(|e| match (&mode, &e) {
            (Tree::ComposeBuild(_), grad_sdk::Error::Io { .. }) => {
                CliError::usage("Cannot read Compose .dockerignore")
            }
            _ => CliError::usage(e.to_string()),
        })?;
        let boundary = root.canonicalize()?;
        let entries = walkdir::WalkDir::new(root)
            .min_depth(1)
            .into_iter()
            .filter_entry(|e| {
                let path = e.path();
                let relative = path.strip_prefix(root).unwrap();
                match mode {
                    Tree::Upload => {
                        e.path_is_symlink()
                            || !exclusions.excludes(relative, e.file_type().is_dir())
                    }
                    Tree::ComposeBuild(_) => {
                        !exclusions.excludes_compose_build(relative, e.file_type().is_dir())
                    }
                }
            });
        for entry in entries {
            let entry = entry.map_err(|e| match mode {
                Tree::ComposeBuild(_) => CliError::usage("Cannot read Compose build context"),
                Tree::Upload => walk_error(e),
            })?;
            if entry.file_type().is_dir() {
                continue;
            }
            if entry.path_is_symlink() {
                if mode == Tree::Upload
                    && !include_upload_link(entry.path(), root, &boundary, &exclusions)?
                {
                    continue;
                }
                // Docker contexts and tar uploads preserve the link itself.
                // Keep a direct read (e.g. task.toml) if one is already recorded.
                self.files.entry(entry.into_path()).or_insert(Kind::Link);
            } else {
                self.file(entry.into_path());
            }
        }
        Ok(())
    }

    pub(super) fn record_fork_contexts(&mut self, env: &Path) {
        // Forking is allowed before local settings or build inputs exist.
        // An unresolved manifest will show as changed on the first valid plan.
        if let Ok((_, inputs)) = environment_inputs(env) {
            self.compose_contexts.extend(inputs.compose_contexts);
        }
    }

    pub(super) fn fingerprints(self, root: &Path) -> CliResult<Fingerprints> {
        let mut result = Fingerprints {
            compose_variables: self.compose_variables.into_iter().collect(),
            compose_imports: self.compose_imports,
            filtered_compose_env: self.filtered_compose_env,
            ..Fingerprints::default()
        };
        for (path, kind) in self.files {
            let name = portable(path.strip_prefix(root).expect("input under root"))?;
            let bits = kind.execute_bits(&path)?;
            if bits != 0 {
                result.execute_bits.insert(name.clone(), bits);
            }
            if matches!(kind, Kind::Link) {
                result.links.insert(name.clone());
            }
            if let Some(contexts) = self.compose_contexts.get(&path) {
                result
                    .compose_context_sha256
                    .insert(name.clone(), hex::encode(context_hash(contexts)));
            }
            result.hashes.insert(name, hex::encode(kind.hash(&path)?));
        }
        Ok(result)
    }
}

fn walk_error(e: walkdir::Error) -> CliError {
    CliError::usage(format!("Cannot read task bundle: {e}"))
}

// The SDK permits links to files created later by the verifier. Resolve
// existing components (including other links) before interpreting ".." in
// a missing suffix. A lexical prefix check alone could miss an escape.
fn resolve_link(path: &Path, remaining: &mut usize) -> std::io::Result<PathBuf> {
    use std::path::Component;
    *remaining = remaining
        .checked_sub(1)
        .ok_or_else(|| std::io::Error::other("too many symbolic links"))?;
    let mut resolved = path.parent().unwrap().canonicalize()?;
    for part in fs::read_link(path)?.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                resolved.pop();
            }
            Component::Normal(name) => {
                resolved.push(name);
                match fs::symlink_metadata(&resolved) {
                    Ok(meta) if meta.is_symlink() => resolved = resolve_link(&resolved, remaining)?,
                    Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
                    _ => {}
                }
            }
            _ => resolved.push(part.as_os_str()),
        }
    }
    Ok(resolved)
}

// Match the Python tar packer. It checks directory links before
// .dockerignore, but applies file exclusions even to dangling links.
fn include_upload_link(
    path: &Path,
    root: &Path,
    boundary: &Path,
    exclusions: &grad_sdk::ArchiveExclusions,
) -> CliResult<bool> {
    let relative = path.strip_prefix(root).unwrap();
    if path.is_dir() {
        if grad_sdk::ArchiveExclusions::skips_directory(relative) {
            return Ok(false);
        }
        checked_target(path, boundary)?;
        if exclusions.excludes(relative, true) {
            return Ok(false);
        }
        return Err(CliError::usage(format!(
            "Directory symlink {} cannot be included in the sandbox upload. Copy the directory into the task or link the whole upload root.",
            path.display()
        )));
    }
    if exclusions.excludes(relative, false) {
        return Ok(false);
    }
    let target = resolve_link(path, &mut 40)
        .map_err(|e| CliError::usage(format!("Cannot resolve {}: {e}", path.display())))?;
    ensure_within(path, &target, boundary)?;
    Ok(true)
}

fn checked_target(path: &Path, boundary: &Path) -> CliResult<()> {
    let target = path
        .canonicalize()
        .map_err(|e| CliError::usage(format!("Cannot resolve {}: {e}", path.display())))?;
    ensure_within(path, &target, boundary)
}

fn ensure_within(path: &Path, target: &Path, boundary: &Path) -> CliResult<()> {
    if !target.starts_with(boundary) {
        return Err(CliError::usage(format!(
            "{} links outside {}. Copy the file into the bundle or link the whole directory.",
            path.display(),
            boundary.display()
        )));
    }
    Ok(())
}

fn portable(path: &Path) -> CliResult<String> {
    Ok(path
        .to_str()
        .ok_or_else(|| CliError::usage("Use UTF-8 task paths"))?
        .replace(std::path::MAIN_SEPARATOR, "/"))
}

impl Kind {
    fn execute_bits(&self, path: &Path) -> CliResult<u32> {
        #[cfg(unix)]
        if matches!(self, Self::File) && path.is_file() {
            use std::os::unix::fs::PermissionsExt;
            return Ok(fs::metadata(path)?.permissions().mode() & 0o111);
        }
        #[cfg(not(unix))]
        let _ = path;
        Ok(0)
    }

    fn hash(self, path: &Path) -> CliResult<[u8; 32]> {
        let mut hash = Sha256::new();
        match self {
            Self::Link => {
                hash.update(b"link\0");
                hash.update(portable(&fs::read_link(path)?)?);
            }
            Self::File => {
                if !path.is_file() {
                    return Err(CliError::usage(format!(
                        "Missing regular file {}. Check paper.toml or fork again.",
                        path.display()
                    )));
                }
                std::io::copy(&mut fs::File::open(path)?, &mut hash)?;
            }
        }
        Ok(hash.finalize().into())
    }
}

// Keep file hashes suitable for the Python launcher's byte-for-byte checks.
fn context_hash(references: &[[u8; 32]]) -> [u8; 32] {
    let mut hash = Sha256::new();
    for reference in references {
        hash.update(reference);
    }
    hash.finalize().into()
}

pub(crate) struct TaskDigest {
    pub sha256: String,
    pub compose_variables: Vec<String>,
    pub compose_imports: bool,
    pub filtered_compose_env: bool,
}

/// Identify task inputs independently of the checkout location.
pub(crate) fn task_digest(root: &Path, tasks: &[ParsedTask]) -> CliResult<TaskDigest> {
    let mut inputs = Inputs::default();
    for task in tasks {
        inputs.task(task, root)?;
    }
    let mut hash = Sha256::new();
    for (path, kind) in inputs.files {
        let relative = path.strip_prefix(root).expect("collected under root");
        hash.update(portable(relative)?);
        hash.update([0]);
        hash.update(kind.execute_bits(&path)?.to_le_bytes());
        hash.update(kind.hash(&path)?);
        if let Some(contexts) = inputs.compose_contexts.get(&path) {
            hash.update(b"\0compose-contexts\0");
            hash.update(context_hash(contexts));
        }
    }
    Ok(TaskDigest {
        sha256: hex::encode(hash.finalize()),
        compose_variables: inputs.compose_variables.into_iter().collect(),
        compose_imports: inputs.compose_imports,
        filtered_compose_env: inputs.filtered_compose_env,
    })
}

// A plain Harbor task runs in a sandbox. OpenFrontier packages may also
// declare a Python adapter for in-process, per-example training.
pub(super) fn environment_inputs(root: &Path) -> CliResult<(&'static str, Inputs)> {
    let adapter = || Inputs::from_files([root.join("environment.py"), root.join("tasks.jsonl")]);
    let manifest = root.join("task.toml");
    if !manifest.exists()
        && !root.join("instruction.md").exists()
        && root.join("environment.py").is_file()
    {
        return Ok(("python", adapter()));
    }

    let (tasks, _) = envs_verify::validate_directory_native(root)?;
    let mut files = Inputs::default();
    let mut runtime = "harbor-sandbox";
    for task in tasks {
        if !task.has_tests || !task.path.join("task.toml").is_file() {
            return Err(CliError::usage(
                "A Harbor paper task needs task.toml, instruction.md and tests/test.sh",
            ));
        }
        let config: toml::Value = toml::from_str(&fs::read_to_string(task.path.join("task.toml"))?)
            .map_err(|e| CliError::usage(format!("task.toml: {e}")))?;
        if task.path == root {
            if let Some(value) = config
                .get("metadata")
                .and_then(|v| v.get("openfrontier"))
                .and_then(|v| v.get("runtime"))
            {
                match value.as_str() {
                    Some("python") => {
                        runtime = "harbor-python";
                        files = adapter();
                    }
                    Some("sandbox") => {}
                    _ => {
                        return Err(CliError::usage(
                            "OpenFrontier runtime must be python or sandbox",
                        ))
                    }
                }
            }
        }
        files.task(&task, root)?;
    }
    Ok((runtime, files))
}
