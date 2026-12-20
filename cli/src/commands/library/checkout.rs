//! Read a single Git tree, then publish the complete checkout atomically.
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use serde_json::json;

use super::{validate_slug, CliError, CliResult, Ctx};
use crate::cli::{LibraryPull, LibrarySource};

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
    Link(String),
    Unsupported(&'static str),
}

impl Entry {
    fn file(&self, path: &str) -> CliResult<(&str, bool)> {
        match self {
            Self::File { id, executable } => Ok((id, *executable)),
            Self::Link(_) => Err(CliError::usage(format!("Unsupported symlink at {path}"))),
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
    fn open(source: LibrarySource, names_only: bool) -> CliResult<Self> {
        let temp = tempfile::tempdir()?;
        let root = if let Some(root) = source.source {
            root
        } else {
            let mut args = vec![
                "clone",
                "--quiet",
                "--depth=1",
                "--no-tags",
                "--no-checkout",
            ];
            if names_only {
                args.push("--filter=blob:none");
            }
            args.extend(["https://github.com/Gradiated/OpenFrontier.git", "."]);
            git(temp.path(), &args)?;
            temp.path().to_owned()
        };
        Self::from_tree(
            temp,
            root,
            &[
                "papers",
                "benchmarks",
                "environments",
                "datasets",
                "docs/assets",
            ],
        )
    }

    fn from_tree(temp: tempfile::TempDir, root: PathBuf, paths: &[&str]) -> CliResult<Self> {
        let revision = String::from_utf8_lossy(&git(&root, &["rev-parse", "HEAD"])?)
            .trim()
            .to_owned();
        let mut args = vec!["ls-tree", "-rz", &revision, "--"];
        args.extend_from_slice(paths);
        let tree = git(&root, &args)?;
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
            } else if let Some(id) = meta.strip_prefix("120000 blob ") {
                Entry::Link(id.into())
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

    fn write_file(&self, path: &str, rel: &str, to: &Path) -> CliResult<()> {
        let (id, executable) = self.file(path)?;
        validate_path(rel)?;
        let dest = to.join(rel);
        fs::create_dir_all(dest.parent().unwrap())?;
        use std::io::Write;
        fs::File::create_new(&dest)?.write_all(&git(&self.root, &["cat-file", "blob", id])?)?;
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
        self.copy_tree(prefix, to, 0)
    }

    fn copy_tree(&self, prefix: &str, to: &Path, depth: usize) -> CliResult<()> {
        if depth > 3 {
            return Err(CliError::usage("Too many nested library links"));
        }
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
            return Err(CliError::usage(format!("Missing {prefix} in Git checkout")));
        }
        for path in paths {
            let rel = &path[prefix.len()..];
            if let Some(Entry::Link(id)) = self.files.get(path.as_bytes()) {
                // A link in a project selects another tracked file or package.
                // Only read blobs from this Git tree. Never create links on disk.
                let target = self.link_target(path, id)?;
                if self.is_file(&target) {
                    self.write_file(&target, rel, to)?;
                } else {
                    validate_path(rel)?;
                    self.copy_tree(&format!("{target}/"), &to.join(rel), depth + 1)?;
                }
            } else {
                self.write_file(path, rel, to)?;
            }
        }
        Ok(())
    }

    fn link_target(&self, path: &str, id: &str) -> CliResult<String> {
        let invalid = || {
            CliError::usage(format!("Unsupported symlink at {path}. Link directly to a shared resource inside the repository."))
        };
        let bytes = git(&self.root, &["cat-file", "blob", id])?;
        let link = std::str::from_utf8(&bytes).map_err(|_| invalid())?;
        let mut parts: Vec<_> = path.split('/').collect();
        parts.pop();
        for part in link.split('/') {
            match part {
                ".." => {
                    parts.pop().ok_or_else(invalid)?;
                }
                "" | "." => return Err(invalid()),
                name => parts.push(name),
            }
        }
        let target = parts.join("/");
        validate_path(&target)?;
        if !matches!(
            parts.as_slice(),
            ["papers", "_shared", _, ..] | ["datasets" | "environments" | "benchmarks", _, ..]
        ) || (!self.is_file(&target)
            && !self.paths().any(|p| p.starts_with(&format!("{target}/"))))
        {
            return Err(invalid());
        }
        Ok(target)
    }

    fn legacy_driver(&self, prefix: &str) -> bool {
        let runtime = format!("{prefix}runtime/");
        self.is_file(&format!("{prefix}paper.toml"))
            && !self
                .files
                .contains_key(format!("{prefix}runtime").as_bytes())
            && !self.paths().any(|path| path.starts_with(&runtime))
    }

    fn checkout(&self, name: &str, root: &Path) -> CliResult<()> {
        let prefix = format!("papers/{name}/");
        if !self.is_file(&format!("{prefix}train.py")) {
            return Err(CliError::usage(format!(
                "Unknown project '{name}'. Run grad papers list."
            )));
        }
        if self.legacy_driver(&prefix) {
            return Err(CliError::usage("This checkout uses the old paper driver. Use a current OpenFrontier checkout or the matching preview CLI."));
        }
        self.copy(&prefix, root)?;
        let readme = root.join("README.md");
        if !readme.try_exists()? {
            return Ok(());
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
        Ok(())
    }
}

fn validate_path(rel: &str) -> CliResult<()> {
    if rel.contains('\\')
        || rel.split('/').any(|p| {
            p.is_empty()
                || p == ".."
                || p == "."
                || p.eq_ignore_ascii_case(".git")
                || p.eq_ignore_ascii_case(".grad")
                || p.contains(':')
        })
    {
        return Err(CliError::usage("Invalid path in library"));
    }
    Ok(())
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Index {
    revision: String,
    names: Vec<String>,
}

impl Index {
    fn cached(path: &Path) -> Option<Self> {
        let age = path.metadata().ok()?.modified().ok()?.elapsed().ok()?;
        if age.as_secs() >= 300 {
            return None;
        }
        let index: Self = serde_json::from_slice(&fs::read(path).ok()?).ok()?;
        index
            .names
            .iter()
            .all(|n| validate_slug(n).is_ok())
            .then_some(index)
    }

    fn show(&self, ctx: &Ctx) -> CliResult {
        let papers: Vec<_> = self
            .names
            .iter()
            .map(|name| {
                ctx.out.line(name);
                json!({"name": name})
            })
            .collect();
        ctx.out
            .done(&json!({"revision": self.revision, "papers": papers}))
    }
}

pub(super) fn list(ctx: &Ctx, src: LibrarySource) -> CliResult {
    // Cache only the public list. Forks and local checkouts always read Git HEAD.
    let cache = if src.source.is_none() {
        std::env::var_os("XDG_CACHE_HOME")
            .filter(|p| !p.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|p| PathBuf::from(p).join(".cache")))
            .filter(|p| p.is_absolute())
            .map(|p| p.join("grad/openfrontier-papers.json"))
    } else {
        None
    };
    if let Some(index) = cache.as_deref().and_then(Index::cached) {
        return index.show(ctx);
    }
    let lib = Library::open(src, true)?;
    let names = lib
        .paths()
        .filter_map(|path| {
            let name = path.strip_prefix("papers/")?.strip_suffix("/train.py")?;
            (validate_slug(name).is_ok()
                && lib.is_file(path)
                && !lib.legacy_driver(&format!("papers/{name}/")))
            .then(|| name.to_owned())
        })
        .collect();
    let index = Index {
        revision: lib.revision.clone(),
        names,
    };
    if let Some(path) = cache {
        if let Some(dir) = path.parent() {
            if fs::create_dir_all(dir).is_ok() {
                if let Ok(mut temp) = tempfile::NamedTempFile::new_in(dir) {
                    if serde_json::to_writer(&mut temp, &index).is_ok() {
                        let _ = temp.persist(&path);
                    }
                }
            }
        }
    }
    index.show(ctx)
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

pub fn github(
    ctx: &Ctx,
    a: LibraryPull,
    path: Option<String>,
    git_ref: Option<String>,
) -> CliResult {
    let repo = a.name.strip_prefix("github.com/").unwrap_or_default();
    let valid = |part: &str| {
        !part.is_empty()
            && part.len() <= 100
            && part.as_bytes()[0].is_ascii_alphanumeric()
            && part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    };
    if repo.split('/').count() != 2 || !repo.split('/').all(valid) {
        return Err(CliError::usage("Expected github.com/OWNER/REPO."));
    }
    if path
        .iter()
        .chain(git_ref.iter())
        .any(|s| s.len() > 256 || !s.split('/').all(valid))
    {
        return Err(CliError::usage(
            "Use a relative Git directory and a branch or tag name.",
        ));
    }
    let directory = path.as_deref().unwrap_or("");
    if repo.len() + directory.len() + usize::from(!directory.is_empty()) > 160 {
        return Err(CliError::usage(
            "The project origin exceeds 160 characters.",
        ));
    }
    let name = path.as_deref().unwrap_or(repo).rsplit('/').next().unwrap();
    let dest = a.out.unwrap_or_else(|| PathBuf::from(name));
    if dest.try_exists()? || dest.is_symlink() {
        return Err(CliError::usage(
            "Destination exists. Choose a new --out directory.",
        ));
    }
    let temp = tempfile::tempdir()?;
    let url = format!("https://github.com/{repo}.git");
    let mut args = vec!["clone", "--quiet", "--depth=1", "--no-checkout"];
    if let Some(reference) = git_ref.as_deref() {
        args.extend(["--branch", reference]);
    }
    args.extend(["--", &url, "."]);
    git(temp.path(), &args)
        .map_err(|_| CliError::usage("GitHub checkout failed. Check repository access and ref."))?;
    let root = temp.path().to_owned();
    let tree = Library::from_tree(temp, root, &[])?;
    let prefix = path.as_ref().map(|p| format!("{p}/")).unwrap_or_default();
    if !["grad.toml", "train.py"]
        .iter()
        .any(|f| tree.is_file(&format!("{prefix}{f}")))
    {
        return Err(CliError::usage(
            "No grad.toml or train.py here. Select a project with --path.",
        ));
    }
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let staging = tempfile::tempdir_in(parent)?;
    let target = staging.path().join("checkout");
    tree.copy(&prefix, &target)?;
    let origin = if directory.is_empty() {
        repo.to_owned()
    } else {
        format!("{repo}/{directory}")
    };
    super::super::projects::source(&target, &origin, &tree.revision)?;
    fs::rename(target, &dest)?;
    ctx.out.line(format!(
        "{} · {:.8}\nReview the project before running it.\n  cd {}",
        a.name,
        tree.revision,
        crate::commands::deploy::shell_quote(&dest.to_string_lossy())
    ));
    ctx.out.done(&json!({"path":dest,"name":name,"revision":tree.revision,"repository":repo,"directory":directory}))
}

pub fn pull(ctx: &Ctx, kind: Resource, a: LibraryPull) -> CliResult {
    let name = a
        .name
        .strip_prefix("openfrontier/")
        .or_else(|| a.name.strip_prefix("grad/"))
        .unwrap_or(&a.name);
    validate_slug(name)?;
    let dest = a.out.unwrap_or_else(|| PathBuf::from(name));
    if dest.try_exists()? || dest.is_symlink() {
        return Err(CliError::usage(format!(
            "{} already exists. Use --out with a new directory.",
            dest.display()
        )));
    }
    let lib = Library::open(a.library, false)?;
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
    let next = match kind {
        Resource::Paper => {
            lib.checkout(name, staging)?;
            super::super::projects::source(
                staging,
                &format!("openfrontier/{name}"),
                &lib.revision,
            )?;
            "grad run train.py --check"
        }
        Resource::Dataset | Resource::Environment | Resource::Benchmark => {
            lib.copy(&format!("{source}/"), staging)?;
            if matches!(kind, Resource::Benchmark) && staging.join("benchmark.py").is_file() {
                "grad run benchmark.py --help"
            } else if staging.join("task.toml").is_file() {
                let packer = if lib.is_file("environments/pack_harbor.py") {
                    "environments/pack_harbor.py"
                } else {
                    "papers/_shared/pack_harbor.py"
                };
                if staging.join("tasks.jsonl").is_file()
                    && lib.is_file(packer)
                    && !staging.join("pack_harbor.py").exists()
                {
                    fs::write(staging.join("pack_harbor.py"), lib.read(packer)?)?;
                }
                "grad envs verify ."
            } else {
                "See README.md"
            }
        }
    };
    fs::rename(staging, &dest)?;
    ctx.out
        .line(format!("{name} · OpenFrontier@{:.8}", lib.revision));
    let result = json!({"path":dest,"name":name,"revision":lib.revision,"next":next});
    ctx.out.line(format!(
        "  cd {}\n  {next}",
        crate::commands::deploy::shell_quote(&dest.to_string_lossy())
    ));
    ctx.out.done(&result)
}
