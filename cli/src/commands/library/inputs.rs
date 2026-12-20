//! Inputs shared by paper training plans and Harbor evaluation fingerprints.
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use super::{CliError, CliResult};
use crate::commands::envs_verify::{self, ParsedTask};

#[derive(Default)]
pub(super) struct Inputs(BTreeMap<PathBuf, Kind>);

#[derive(PartialEq)]
enum Tree {
    Upload,
    ComposeBuild,
}

enum Kind {
    File,
    Link,
}

impl Inputs {
    fn from_files(paths: impl IntoIterator<Item = PathBuf>) -> Self {
        Self(paths.into_iter().map(|p| (p, Kind::File)).collect())
    }

    pub(super) fn file(&mut self, path: PathBuf) {
        self.0.insert(path, Kind::File);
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
            self.compose(compose, suite)?;
        } else {
            self.tree(&environment, Tree::Upload)?;
        }
        self.tree(&task.tests_dir, Tree::Upload)?;
        self.tree(&task.solution_dir, Tree::Upload)
    }

    fn tree(&mut self, root: &Path, mode: Tree) -> CliResult<()> {
        if !root.try_exists()? && !root.is_symlink() {
            return Ok(());
        }
        if !root.is_dir() {
            return Err(CliError::usage(format!(
                "Expected a directory at {}",
                root.display()
            )));
        }
        let exclusions = grad_sdk::ArchiveExclusions::from_root(root);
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
                    Tree::ComposeBuild => {
                        !exclusions.excludes_compose_build(relative, e.file_type().is_dir())
                    }
                }
            });
        for entry in entries {
            let entry = entry.map_err(walk_error)?;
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
                self.0.entry(entry.into_path()).or_insert(Kind::Link);
            } else {
                self.file(entry.into_path());
            }
        }
        Ok(())
    }

    pub(super) fn hashes(self) -> CliResult<BTreeMap<String, String>> {
        self.0
            .into_iter()
            .map(|(path, kind)| {
                let hash = kind.hash(&path)?;
                Ok((portable(&path)?, hex::encode(hash)))
            })
            .collect()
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
            "{} links outside {}.",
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

/// Identify task inputs independently of the checkout location.
pub(crate) fn task_digest(root: &Path, tasks: &[ParsedTask]) -> CliResult<String> {
    let mut inputs = Inputs::default();
    for task in tasks {
        inputs.task(task, root)?;
    }
    let mut hash = Sha256::new();
    for (path, kind) in inputs.0 {
        let relative = path.strip_prefix(root).expect("collected under root");
        hash.update(portable(relative)?);
        hash.update([0]);
        hash.update(kind.hash(&path)?);
    }
    Ok(hex::encode(hash.finalize()))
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

// Compose reads local mounts directly, independently of archive exclusions.
// Select declared paths before walking so an unrelated virtualenv or cache
// cannot invalidate an image-only project.
impl Inputs {
    fn compose(&mut self, manifest: &Path, suite: &Path) -> CliResult<()> {
        use serde_norway::Value;
        let dir = manifest.parent().unwrap();
        let boundary = dir.canonicalize()?;
        let mut doc: Value = serde_norway::from_str(&fs::read_to_string(manifest)?)
            .map_err(|e| CliError::usage(format!("{}: {e}", manifest.display())))?;
        doc.apply_merge()
            .map_err(|e| CliError::usage(format!("{}: {e}", manifest.display())))?;
        self.file(manifest.to_owned());
        if dir.join(".env").is_file() {
            self.compose_file(suite, dir, ".env", true)?;
        }
        let services = doc["services"]
            .as_mapping()
            .ok_or_else(|| CliError::usage("Missing Compose services"))?;
        for service in services.values() {
            for key in ["env_file", "label_file"] {
                if let Some(value) = service.get(key) {
                    let entries = value
                        .as_sequence()
                        .map(Vec::as_slice)
                        .unwrap_or(std::slice::from_ref(value));
                    for entry in entries {
                        if let Some(name) = entry.as_str().or_else(|| entry["path"].as_str()) {
                            self.compose_file(
                                suite,
                                dir,
                                name,
                                entry["required"].as_bool().unwrap_or(true),
                            )?;
                        }
                    }
                }
            }
            if let Some(build) = service.get("build") {
                let context = build
                    .as_str()
                    .or_else(|| build["context"].as_str())
                    .unwrap_or(".");
                let root = compose_input(suite, dir, &dir.join(context))?;
                self.tree(&root, Tree::ComposeBuild)?;
                if let Some(name) = build["dockerfile"].as_str() {
                    self.file(compose_input(suite, dir, &root.join(name))?);
                }
            }
            if let Some(mounts) = service["volumes"].as_sequence() {
                for mount in mounts {
                    let source = if let Some(short) = mount.as_str() {
                        short
                            .split_once(':')
                            .map(|(src, _)| src.trim())
                            .filter(|src| src.starts_with('.') || src.starts_with('/'))
                    } else if mount["type"].as_str() == Some("bind") {
                        mount["source"].as_str()
                    } else {
                        None
                    };
                    if let Some(source) = source {
                        self.compose_bind(dir, source, &boundary)?;
                    }
                }
            }
        }
        for key in ["configs", "secrets"] {
            if let Some(items) = doc[key].as_mapping() {
                for item in items.values() {
                    if let Some(name) = item["file"].as_str() {
                        self.compose_file(suite, dir, name, true)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn compose_file(
        &mut self,
        suite: &Path,
        dir: &Path,
        name: &str,
        required: bool,
    ) -> CliResult<()> {
        let path = dir.join(name);
        if !required && !path.try_exists()? {
            return Ok(());
        }
        self.file(compose_input(suite, dir, &path)?);
        Ok(())
    }

    fn compose_bind(&mut self, project: &Path, source: &str, boundary: &Path) -> CliResult<()> {
        // Keep the logical name used by grad.lock, including aliases, without
        // inserting a spurious "./" for a mount of the entire project.
        let mut root = project.to_owned();
        for part in Path::new(source).components() {
            match part {
                std::path::Component::Normal(name) => root.push(name),
                std::path::Component::CurDir => {}
                _ => {
                    return Err(CliError::usage(format!(
                        "Use a relative Compose mount inside the project: {source}"
                    )));
                }
            }
        }
        checked_target(&root, boundary)?;
        for entry in walkdir::WalkDir::new(&root)
            .follow_links(true)
            .into_iter()
            .filter_entry(|e| {
                e.depth() == 0
                    || !e.file_type().is_dir()
                    || !matches!(
                        e.file_name().to_str(),
                        Some(".git" | ".venv" | "__pycache__")
                    )
            })
        {
            let entry = entry.map_err(walk_error)?;
            if entry.path_is_symlink() && entry.path() != project {
                checked_target(entry.path(), boundary)?;
                if entry.file_type().is_dir() {
                    self.0.insert(entry.path().to_owned(), Kind::Link);
                }
            }
            if !entry.file_type().is_dir() {
                self.file(entry.into_path());
            }
        }
        Ok(())
    }
}

// Build contexts, env files and configs may live above environment/. Use
// checkout-relative names even if the task or project is itself a link.
fn compose_input(suite: &Path, project: &Path, path: &Path) -> CliResult<PathBuf> {
    let target = path
        .canonicalize()
        .map_err(|e| CliError::usage(format!("Cannot resolve {}: {e}", path.display())))?;
    for base in [project, project.parent().unwrap(), suite] {
        if let Ok(rel) = target.strip_prefix(base.canonicalize()?) {
            return Ok(if rel.as_os_str().is_empty() {
                base.to_owned()
            } else {
                base.join(rel)
            });
        }
    }
    Err(CliError::usage(format!(
        "Compose input {} is outside the task suite",
        path.display()
    )))
}
