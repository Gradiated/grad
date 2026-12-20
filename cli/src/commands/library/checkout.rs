//! Read a single Git tree, then publish the complete checkout and its lock together.
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use super::inputs::{Fingerprints, Inputs};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::{validate_slug, CliError, CliResult, Ctx, Paper};
use crate::cli::{LibraryPull, LibrarySource};

#[derive(Deserialize, Serialize)]
pub(super) struct Lock {
    source: String,
    pub revision: String,
    files: BTreeMap<String, String>,
    #[serde(default)]
    execute_bits: Option<BTreeMap<String, u32>>,
    #[serde(default)]
    compose_context_sha256: Option<BTreeMap<String, String>>,
}

impl Lock {
    pub fn read() -> CliResult<Option<Self>> {
        match fs::read("grad.lock") {
            Ok(raw) => serde_json::from_slice(&raw)
                .map(Some)
                .map_err(|e| CliError::usage(format!("grad.lock: {e}"))),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    pub fn changed_files<'a>(&self, inputs: &'a Fingerprints) -> Vec<&'a str> {
        inputs
            .hashes
            .iter()
            .filter(|(path, hash)| {
                self.files.get(*path) != Some(hash)
                    || self
                        .compose_context_sha256
                        .as_ref()
                        .is_some_and(|contexts| {
                            contexts.get(*path) != inputs.compose_context_sha256.get(*path)
                        })
                    || self
                        .execute_bits
                        .as_ref()
                        .is_some_and(|bits| bits.get(*path) != inputs.execute_bits.get(*path))
            })
            .map(|(path, _)| path.as_str())
            .collect()
    }
}

fn git(dir: &Path, args: &[&str]) -> CliResult<Vec<u8>> {
    let res = Command::new("git")
        .current_dir(dir)
        .args(args)
        .env("GIT_TERMINAL_PROMPT", "0")
        .output()
        .map_err(|e| {
            CliError::usage(format!(
                "Cannot run git: {e}. Install Git or check --source."
            ))
        })?;
    if !res.status.success() {
        return Err(CliError::general(
            "library_error",
            format!(
                "git {}: {}",
                args[0],
                String::from_utf8_lossy(&res.stderr).trim()
            ),
        ));
    }
    Ok(res.stdout)
}

enum Entry {
    File { id: String, executable: bool },
    Unsupported(&'static str),
}

impl Entry {
    fn file(&self, path: &str) -> CliResult<(&str, bool)> {
        match self {
            Self::File { id, executable } => Ok((id, *executable)),
            Self::Unsupported(kind) => Err(CliError::usage(format!(
                "Unsupported {kind} at {path}. Commit regular files in the library before pulling."
            ))),
        }
    }
}

struct Library {
    _temp: tempfile::TempDir,
    root: PathBuf,
    revision: String,
    files: BTreeMap<Vec<u8>, Entry>,
}

impl Library {
    fn open(source: LibrarySource) -> CliResult<Self> {
        let temp = tempfile::tempdir()?;
        let root = if let Some(root) = source.source {
            root
        } else {
            git(
                temp.path(),
                &[
                    "clone",
                    "--quiet",
                    "--depth=1",
                    "--no-tags",
                    "--no-checkout",
                    "https://github.com/Gradiated/OpenFrontier.git",
                    ".",
                ],
            )?;
            temp.path().to_owned()
        };
        let revision = String::from_utf8_lossy(&git(&root, &["rev-parse", "HEAD"])?)
            .trim()
            .to_owned();
        let tree = git(
            &root,
            &[
                "ls-tree",
                "-rz",
                &revision,
                "--",
                "papers",
                "benchmarks",
                "environments",
                "datasets",
                "docs/assets",
            ],
        )?;
        let mut files = BTreeMap::new();
        // Git paths are bytes. Decode a path only after selecting its package.
        for row in tree.split(|&byte| byte == 0).filter(|row| !row.is_empty()) {
            let tab = row
                .iter()
                .position(|&b| b == b'\t')
                .ok_or_else(|| CliError::usage("Invalid Git tree entry"))?;
            let meta = std::str::from_utf8(&row[..tab])
                .map_err(|_| CliError::usage("Invalid Git tree metadata"))?;
            let path = &row[tab + 1..];
            // Only reject unsupported entries when their package is selected.
            let entry = if let Some(id) = meta
                .strip_prefix("100644 blob ")
                .or_else(|| meta.strip_prefix("100755 blob "))
            {
                Entry::File {
                    id: id.into(),
                    executable: meta.starts_with("100755 "),
                }
            } else if meta.starts_with("120000 ") {
                Entry::Unsupported("symlink")
            } else if meta.starts_with("160000 ") {
                Entry::Unsupported("submodule")
            } else {
                Entry::Unsupported("Git entry")
            };
            files.insert(path.to_owned(), entry);
        }
        Ok(Self {
            _temp: temp,
            root,
            revision,
            files,
        })
    }

    fn is_file(&self, path: &str) -> bool {
        matches!(self.files.get(path.as_bytes()), Some(Entry::File { .. }))
    }

    fn paths(&self) -> impl Iterator<Item = &str> {
        self.files
            .keys()
            .filter_map(|path| std::str::from_utf8(path).ok())
    }

    fn file(&self, path: &str) -> CliResult<(&str, bool)> {
        self.files
            .get(path.as_bytes())
            .ok_or_else(|| CliError::usage(format!("Missing {path} in OpenFrontier")))?
            .file(path)
    }

    fn read(&self, path: &str) -> CliResult<Vec<u8>> {
        let (id, _) = self.file(path)?;
        git(&self.root, &["cat-file", "blob", id])
    }

    fn check_directory(&self, path: &str) -> CliResult<()> {
        if let Some(entry) = self.files.get(path.as_bytes()) {
            entry.file(path)?;
            return Err(CliError::usage(format!("Expected a directory at {path}")));
        }
        Ok(())
    }

    fn paper(&self, name: &str) -> CliResult<Paper> {
        self.check_directory(&format!("papers/{name}"))?;
        let path = format!("papers/{name}/paper.toml");
        if !self.files.contains_key(path.as_bytes()) {
            return Err(CliError::usage(format!(
                "Unknown paper '{name}'. Run grad papers list."
            )));
        }
        let p = Paper::parse(&String::from_utf8_lossy(&self.read(&path)?))?;
        if p.name != name {
            return Err(CliError::usage(format!(
                "{path}: name must match the directory"
            )));
        }
        Ok(p)
    }

    fn write_file(&self, path: &str, rel: &str, to: &Path) -> CliResult<()> {
        let (id, executable) = self.file(path)?;
        if rel.contains('\\')
            || rel.split('/').any(|p| {
                p.is_empty()
                    || p == ".."
                    || p == "."
                    || p.eq_ignore_ascii_case(".git")
                    || p.contains(':')
            })
        {
            return Err(CliError::usage("Invalid path in library"));
        }
        let dest = to.join(rel);
        fs::create_dir_all(dest.parent().unwrap())?;
        fs::write(&dest, git(&self.root, &["cat-file", "blob", id])?)?;
        // Harbor verifiers and reference solutions can be executable scripts.
        if executable {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mut permissions = fs::metadata(&dest)?.permissions();
                permissions.set_mode(permissions.mode() | 0o100);
                fs::set_permissions(&dest, permissions)?;
            }
        }
        Ok(())
    }

    fn copy(&self, prefix: &str, to: &Path) -> CliResult<()> {
        self.check_directory(prefix.trim_end_matches('/'))?;
        // Validate the selected package before writing its first blob. Git
        // paths are bytes and lossy decoding could alias two distinct files.
        let paths = self
            .files
            .keys()
            .filter(|s| s.starts_with(prefix.as_bytes()))
            .map(|raw| {
                std::str::from_utf8(raw).map_err(|_| {
                    CliError::usage(format!(
                        "Non-UTF-8 path in {prefix}. Rename it before pulling."
                    ))
                })
            })
            .collect::<CliResult<Vec<_>>>()?;
        if paths.is_empty() {
            return Err(CliError::usage(format!("Missing {prefix} in OpenFrontier")));
        }
        for path in paths {
            self.write_file(path, &path[prefix.len()..], to)?;
        }
        Ok(())
    }

    fn checkout(&self, name: &str, root: &Path) -> CliResult<Paper> {
        let paper = self.paper(name)?;
        self.copy("papers/_shared/", root)?;
        self.copy(&format!("papers/{name}/"), root)?;
        let mut paths = std::collections::BTreeSet::new();
        for selected in
            std::iter::once(None).chain(paper.experiments.keys().map(|name| Some(name.as_str())))
        {
            let config = paper.clone().select(selected)?;
            if let Some(env) = config.environment {
                paths.insert(format!("environments/{env}"));
            }
            if let Some(data) = config.dataset {
                paths.insert(format!("datasets/{data}"));
            }
            for benchmark in config.benchmarks {
                paths.insert(format!("benchmarks/{benchmark}"));
            }
        }
        for path in paths {
            self.copy(&format!("{path}/"), &root.join(path))?;
        }
        let readme = root.join("README.md");
        if !readme.try_exists()? {
            return Ok(paper);
        }
        let text = fs::read_to_string(&readme)?;
        for file in self.paths().filter(|s| {
            s.starts_with("docs/assets/")
                && s.ends_with(".svg")
                && self.is_file(s)
                && text.contains(*s)
        }) {
            self.write_file(file, file, root)?;
        }
        fs::write(readme, text.replace("../../", "./"))?;
        Ok(paper)
    }
}

pub(super) fn list(ctx: &Ctx, src: LibrarySource) -> CliResult {
    let lib = Library::open(src)?;
    let mut list = Vec::new();
    for path in lib.paths() {
        if let Some(name) = path
            .strip_prefix("papers/")
            .and_then(|s| s.strip_suffix("/paper.toml"))
        {
            let p = match lib.paper(name) {
                Ok(p) => p,
                Err(err) => {
                    ctx.out.warn(format!("Skipping {name}: {}", err.message));
                    continue;
                }
            };
            ctx.out.line(format!(
                "{name:15} {}   {}",
                p.model,
                p.environment
                    .as_deref()
                    .or(p.dataset.as_deref())
                    .unwrap_or_default()
            ));
            list.push(p);
        }
    }
    ctx.out
        .done(&json!({"revision":lib.revision,"papers":list}))
}

fn checkout_inputs(dir: &Path, inputs: &mut Inputs) -> CliResult {
    for item in fs::read_dir(dir)? {
        let item = item?;
        if item.file_type()?.is_dir() {
            checkout_inputs(&item.path(), inputs)?;
        } else {
            inputs.file(item.path());
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub enum Resource {
    Paper,
    Dataset,
    Environment,
    Benchmark,
}

impl Resource {
    fn directory(self) -> &'static str {
        match self {
            Self::Paper => "papers",
            Self::Dataset => "datasets",
            Self::Environment => "environments",
            Self::Benchmark => "benchmarks",
        }
    }
}

pub fn pull(ctx: &Ctx, kind: Resource, a: LibraryPull) -> CliResult {
    let name = a.name.strip_prefix("grad/").unwrap_or(&a.name);
    validate_slug(name)?;
    let dest = a.out.unwrap_or_else(|| PathBuf::from(name));
    if dest.try_exists()? || dest.is_symlink() {
        return Err(CliError::usage(format!(
            "{} already exists. Use --out with a new directory.",
            dest.display()
        )));
    }
    let lib = Library::open(a.library)?;
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let temp = tempfile::tempdir_in(parent)?;
    // Create the published directory under the private temporary parent
    // so the user's usual directory permissions apply after rename.
    let directory = temp.path().join("checkout");
    fs::create_dir(&directory)?;
    let staging = directory.as_path();
    let source = format!("{}/{name}", kind.directory());
    let (paper, next) = match kind {
        Resource::Paper => (
            Some(lib.checkout(name, staging)?),
            "grad train --plan".to_string(),
        ),
        Resource::Dataset | Resource::Environment | Resource::Benchmark => {
            lib.copy(&format!("{source}/"), staging)?;
            let next = if matches!(kind, Resource::Benchmark) {
                let protocol = super::benchmark(staging)?;
                if protocol.harbor_max_turns.is_none() {
                    format!("grad datasets import benchmark {}", protocol.dataset)
                } else if staging.join("tasks").is_dir() {
                    "grad envs verify tasks".to_string()
                } else {
                    "Review prepare.py, then run uv run prepare.py".to_string()
                }
            } else if staging.join("task.toml").is_file() {
                let packer = "papers/_shared/pack_harbor.py";
                if staging.join("tasks.jsonl").is_file()
                    && lib.is_file(packer)
                    && !staging.join("pack_harbor.py").exists()
                {
                    fs::write(staging.join("pack_harbor.py"), lib.read(packer)?)?;
                }
                "grad envs verify .".to_string()
            } else {
                "See README.md".to_string()
            };
            (None, next)
        }
    };
    let mut inputs = Inputs::default();
    checkout_inputs(staging, &mut inputs)?;
    let environments = staging.join("environments");
    if paper.is_some() && environments.is_dir() {
        for entry in fs::read_dir(environments)? {
            inputs.record_fork_contexts(&entry?.path());
        }
    }
    let files = inputs.fingerprints(staging)?;
    let lock = Lock {
        source,
        revision: lib.revision.clone(),
        files: files.hashes,
        execute_bits: Some(files.execute_bits),
        compose_context_sha256: Some(files.compose_context_sha256),
    };
    fs::write(
        staging.join("grad.lock"),
        serde_json::to_string_pretty(&lock).unwrap() + "\n",
    )?;
    fs::rename(staging, &dest)?;
    ctx.out
        .line(format!("{name} · OpenFrontier@{:.8}", lib.revision));
    let mut result = json!({"path":dest,"name":name,"revision":lib.revision,"next":next});
    if let Some(paper) = paper {
        ctx.out.line(format!(
            "  train.py · {} on {}",
            paper.variants.join(" / "),
            paper.model
        ));
        if let Some(name) = &paper.dataset {
            ctx.out.line(format!("  datasets/{name}/train.jsonl"));
        }
        if let Some(name) = &paper.environment {
            ctx.out.line(format!("  environments/{name}"));
        }
        for benchmark in &paper.benchmarks {
            ctx.out.line(format!("  benchmarks/{benchmark}"));
        }
        ctx.out
            .line("  Edit train.py to change the method. No compute started.\n");
        result["paper"] = json!(paper);
    }
    ctx.out.line(format!(
        "  cd {}\n  {next}",
        crate::commands::deploy::shell_quote(&dest.to_string_lossy())
    ));
    ctx.out.done(&result)
}
