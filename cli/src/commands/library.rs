//! Public, source-only checkouts. Pin one Git tree for the whole operation.
//! Training and checking execute local code. Listing, pulling and planning are data-only.
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

use super::{envs::validate_slug, Ctx};
use crate::{
    cli::{EvalRunArgs, LibraryPull, LibrarySource, PapersCmd, TrainArgs},
    output::{CliError, CliResult},
};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Paper {
    name: String,
    model: String,
    teacher: Option<String>,
    environment: String,
    benchmarks: Vec<String>,
    variants: Vec<String>,
    steps: u32,
    group_size: u32,
    max_tokens: u32,
    seed: u32,
    max_cost_usd: f64,
    #[serde(default)]
    torch: bool,
}

impl Paper {
    fn parse(source: &str) -> CliResult<Self> {
        let p: Self =
            toml::from_str(source).map_err(|e| CliError::usage(format!("paper.toml: {e}")))?;
        for name in [&p.name, &p.environment]
            .into_iter()
            .chain(&p.benchmarks)
            .chain(&p.variants)
        {
            validate_slug(name)?;
        }
        if p.steps == 0
            || p.max_tokens == 0
            || p.group_size == 0
            || p.variants.is_empty()
            || p.variants.iter().collect::<BTreeSet<_>>().len() != p.variants.len()
            || p.teacher.as_ref().is_some_and(|s| s.trim().is_empty())
            || p.model.trim().is_empty()
            || !p.max_cost_usd.is_finite()
            || p.max_cost_usd <= 0.
        {
            return Err(CliError::usage("paper.toml needs non-empty model names, unique variants, positive group_size and positive steps, max_tokens and max_cost_usd"));
        }
        Ok(p)
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Benchmark {
    dataset: String,
    samples: i64,
    temperature: f64,
    max_tokens: i64,
    sampler_max_cost_usd: Option<f64>,
}

fn benchmark(path: &Path) -> CliResult<Benchmark> {
    let path = if path.is_dir() {
        path.join("benchmark.toml")
    } else {
        path.to_owned()
    };
    let raw = fs::read_to_string(&path)
        .map_err(|e| CliError::usage(format!("{}: {e}", path.display())))?;
    let b: Benchmark =
        toml::from_str(&raw).map_err(|e| CliError::usage(format!("{}: {e}", path.display())))?;
    validate_slug(&b.dataset)?;
    if b.sampler_max_cost_usd
        .is_some_and(|x| !x.is_finite() || x <= 0.)
    {
        return Err(CliError::usage(
            "sampler_max_cost_usd must be positive and finite",
        ));
    }
    if b.samples < 1 || b.max_tokens < 1 || !(0.0..=2.0).contains(&b.temperature) {
        return Err(CliError::usage(format!(
            "{}: expected positive samples and max_tokens, temperature in 0..2",
            path.display()
        )));
    }
    Ok(b)
}

pub(super) fn apply_benchmark(path: &Path, a: &mut EvalRunArgs) -> CliResult<Option<f64>> {
    let b = benchmark(path)?;
    a.dataset.get_or_insert(b.dataset);
    a.temperature.get_or_insert(b.temperature);
    a.samples.get_or_insert(b.samples);
    a.max_tokens.get_or_insert(b.max_tokens);
    Ok(b.sampler_max_cost_usd)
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

struct Library {
    _temp: tempfile::TempDir,
    root: PathBuf,
    revision: String,
    files: BTreeMap<String, String>,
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
                    "https://github.com/Gradiated/grad.git",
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
                "docs/assets",
            ],
        )?;
        let mut files = BTreeMap::new();
        for row in String::from_utf8_lossy(&tree).split_terminator('\0') {
            if let Some((meta, path)) = row.split_once('\t') {
                if let Some(id) = meta
                    .strip_prefix("100644 blob ")
                    .or_else(|| meta.strip_prefix("100755 blob "))
                {
                    files.insert(path.to_owned(), id.to_owned());
                }
            }
        }
        Ok(Self {
            _temp: temp,
            root,
            revision,
            files,
        })
    }

    fn read(&self, path: &str) -> CliResult<Vec<u8>> {
        let id = self
            .files
            .get(path)
            .ok_or_else(|| CliError::usage(format!("Missing {path} in Grad library")))?;
        git(&self.root, &["cat-file", "blob", id])
    }

    fn paper(&self, name: &str) -> CliResult<Paper> {
        let path = format!("papers/{name}/paper.toml");
        if !self.files.contains_key(&path) {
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

    fn copy(&self, prefix: &str, to: &Path) -> CliResult<()> {
        let mut found = false;
        for path in self.files.keys().filter(|s| s.starts_with(prefix)) {
            let rel = &path[prefix.len()..];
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
            fs::write(dest, self.read(path)?)?;
            found = true;
        }
        if !found {
            return Err(CliError::usage(format!("Missing {prefix} in Grad library")));
        }
        Ok(())
    }

    fn checkout(&self, name: &str, root: &Path) -> CliResult {
        let paper = self.paper(name)?;
        self.copy("papers/_shared/", root)?;
        self.copy(&format!("papers/{name}/"), root)?;
        for (kind, slug) in std::iter::once(("environments", &paper.environment))
            .chain(paper.benchmarks.iter().map(|b| ("benchmarks", b)))
        {
            let path = format!("{kind}/{slug}");
            self.copy(&format!("{path}/"), &root.join(path))?;
        }
        let readme = root.join("README.md");
        let text = fs::read_to_string(&readme)?;
        for file in self.files.keys().filter(|s| {
            s.starts_with("docs/assets/") && s.ends_with(".svg") && text.contains(s.as_str())
        }) {
            fs::create_dir_all(root.join("docs/assets"))?;
            fs::write(root.join(file), self.read(file)?)?;
        }
        fs::write(readme, text.replace("../../", "./"))?;
        Ok(())
    }
}

pub async fn papers(ctx: &Ctx, cmd: PapersCmd) -> CliResult {
    match cmd {
        PapersCmd::Check => {
            let paper =
                Paper::parse(&fs::read_to_string("paper.toml").map_err(|_| {
                    CliError::usage("Run grad papers check inside a paper checkout.")
                })?)?;
            execute(ctx, "check.py", paper.torch, json!({"paper":paper})).await
        }
        PapersCmd::Fork(a) => pull(ctx, "papers", a),
        PapersCmd::List(src) => {
            let lib = Library::open(src)?;
            let mut list = Vec::new();
            for path in lib.files.keys() {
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
                    ctx.out
                        .line(format!("{name:15} {}   {}", p.model, p.environment));
                    list.push(p);
                }
            }
            ctx.out
                .done(&json!({"revision":lib.revision,"papers":list}))
        }
    }
}

fn hashes(root: &Path, dir: &Path, result: &mut BTreeMap<String, String>) -> CliResult {
    for item in fs::read_dir(dir)? {
        let item = item?;
        let path = item.path();
        if item.file_type()?.is_dir() {
            hashes(root, &path, result)?;
        } else {
            let rel = path
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            result.insert(rel, hex::encode(Sha256::digest(fs::read(path)?)));
        }
    }
    Ok(())
}

pub fn pull(ctx: &Ctx, kind: &str, a: LibraryPull) -> CliResult {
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
    let next = if kind == "papers" {
        lib.checkout(name, temp.path())?;
        "grad train --plan".to_string()
    } else {
        lib.copy(&format!("{kind}/{name}/"), temp.path())?;
        if kind == "benchmarks" {
            format!("grad datasets import benchmark {name}")
        } else {
            "See README.md".to_string()
        }
    };
    let mut files = BTreeMap::new();
    hashes(temp.path(), temp.path(), &mut files)?;
    let lock = json!({"source":format!("{kind}/{name}"),"revision":lib.revision,"files":files});
    fs::write(
        temp.path().join("grad.lock"),
        serde_json::to_string_pretty(&lock).unwrap() + "\n",
    )?;
    fs::rename(temp.path(), &dest)?;
    ctx.out.line(format!(
        "{}  ·  grad@{}\n  cd {}\n  {next}",
        name,
        &lib.revision[..8],
        super::deploy::shell_quote(&dest.to_string_lossy())
    ));
    ctx.out
        .done(&json!({"path":dest,"name":name,"revision":lib.revision,"next":next}))
}

pub(super) async fn train(ctx: &Ctx, a: &TrainArgs) -> CliResult {
    if a.spec != Default::default()
        || a.qlora
        || a.device.is_some()
        || a.export.is_some()
        || a.resume.is_some()
        || a.progress_jsonl
        || a.idempotency_key.is_some()
        || a.timeout != 86400
    {
        return Err(CliError::usage(
            "Edit paper.toml for paper runs. Use --file or --dataset for a regular recipe.",
        ));
    }
    let p = Paper::parse(&fs::read_to_string("paper.toml")?)?;
    let env = Path::new("environments").join(&p.environment);
    let mut inputs = BTreeMap::new();
    let files = [
        PathBuf::from("paper.toml"),
        PathBuf::from("train.py"),
        PathBuf::from("paper_runtime.py"),
        PathBuf::from("requirements.txt"),
        env.join("environment.py"),
        env.join("tasks.jsonl"),
    ];
    for f in files.into_iter().chain(
        p.benchmarks
            .iter()
            .map(|name| Path::new("benchmarks").join(name).join("benchmark.toml")),
    ) {
        if !f.is_file() {
            return Err(CliError::usage(format!(
                "Missing {}. Check paper.toml or fork again.",
                f.display()
            )));
        }
        let mut file = fs::File::open(&f)?;
        let mut hash = Sha256::new();
        std::io::copy(&mut file, &mut hash)?;
        inputs.insert(
            f.to_string_lossy().replace('\\', "/"),
            hex::encode(hash.finalize()),
        );
    }
    let revision = match fs::read("grad.lock") {
        Ok(lock) => Some(
            serde_json::from_slice::<serde_json::Value>(&lock)
                .map_err(|e| CliError::usage(format!("grad.lock: {e}")))?["revision"]
                .clone(),
        ),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e.into()),
    };
    let mut protocols = Vec::new();
    for b in &p.benchmarks {
        protocols.push(benchmark(&Path::new("benchmarks").join(b))?);
    }
    let target = if a.direct { "local" } else { "cloud" };
    let local_teacher = p.teacher.as_ref().filter(|_| a.direct).map(|id| {
        grad_core::models(false)
            .iter()
            .find(|m| m["id"] == *id)
            .and_then(|m| m["hf_repo"].as_str())
            .unwrap_or(id)
            .to_owned()
    });
    let plan = json!({
        "paper": p, "target": target, "protocols": protocols,
        "driver": "train.py", "estimated_cost_usd": null, "local_teacher": local_teacher,
        "revision":revision, "input_sha256":inputs,
    });
    if a.plan {
        let local_flag = if a.direct { " --local" } else { "" };
        ctx.out.line(format!("{} · {} · {target}", p.name, p.model));
        ctx.out.line(format!(
            "{} · up to {} steps per run · {} tokens",
            p.variants.join(" / "),
            p.steps,
            p.max_tokens
        ));
        ctx.out.line(format!("Environment: {}", p.environment));
        ctx.out
            .line(format!("Benchmarks: {}", p.benchmarks.join(", ")));
        ctx.out.line(format!(
            "Total trainer budget: ${:.2} (cap, not an estimate)",
            p.max_cost_usd
        ));
        ctx.out.line(format!(
            "Review train.py before running: grad train{local_flag}"
        ));
        if let Some(path) = local_teacher {
            ctx.out.line(format!(
                "Local CPU teacher: {path} (needs enough RAM for the weights)"
            ))
        } else if let Some(t) = p.teacher {
            ctx.out.line(format!("Teacher: {t} (included in budget)"))
        }
        return ctx.out.done(&plan);
    }
    if ctx.global.base_url.is_some()
        || ctx.global.api_key.is_some()
        || (a.direct && ctx.global.profile.as_deref().is_some_and(|s| s != "local"))
    {
        return Err(CliError::usage("Use a saved API-key profile or GRADIATED_API_KEY for papers. --local requires the local profile."));
    }
    execute(ctx, "train.py", p.torch, plan).await
}

async fn execute(ctx: &Ctx, script: &str, torch: bool, plan: serde_json::Value) -> CliResult {
    let result = run_python(ctx, script, torch, plan).await?;
    if let Some(checked) = result["checked"].as_array() {
        let variants = checked
            .iter()
            .filter_map(|v| v.as_str())
            .collect::<Vec<_>>();
        ctx.out.line(format!(
            "Checked {} with synthetic responses.",
            variants.join(", ")
        ));
    } else if let Some(path) = result["path"].as_str() {
        ctx.out.line(format!("Saved plan and results in {path}"));
        if let Some(import) = result["import_once"].as_str() {
            ctx.out
                .line(format!("\nImport once per workspace\n  {import}"));
        }
        if let Some(preview) = result["eval_plan"].as_str() {
            ctx.out.line(format!(
                "\nPreview an evaluation\n  {preview}\nReplace --plan with --wait to run it."
            ));
        }
    } else {
        ctx.out.line(serde_json::to_string_pretty(&result).unwrap());
    }
    ctx.out.done(&result)
}

pub(super) async fn run_python(
    ctx: &Ctx,
    script: &str,
    torch: bool,
    plan: serde_json::Value,
) -> CliResult<serde_json::Value> {
    let mut cmd = if let Some(py) = std::env::var_os("GRAD_PYTHON") {
        tokio::process::Command::new(py)
    } else {
        let mut c = tokio::process::Command::new("uv");
        c.args(["run", "--no-project", "--python", ">=3.11"]);
        if script == "benchmark.py" {
            // The evaluator ships with the CLI. Development builds may be
            // ahead of the latest published SDK.
            c.args([
                "--with",
                concat!("grad-sdk>=0.7.0,<=", env!("CARGO_PKG_VERSION")),
            ]);
        } else {
            // Paper dependencies travel with the source revision, including
            // when a newer CLI opens an old fork.
            c.args(["--with-requirements", "requirements.txt"]);
        }
        if plan["local_teacher"].is_string() {
            c.args(["--with", "torch>=2.2", "--with", "transformers>=5.23,<6"]);
        }
        if torch {
            c.args(["--with", "numpy", "--with", "torch>=2.2"]);
        }
        c.arg("python");
        c
    };
    if let Some(profile) = &ctx.global.profile {
        cmd.env("GRADIATED_PROFILE", profile);
    }
    if script == "benchmark.py" {
        // Only run the CLI's bundled evaluator. The benchmark file is data.
        cmd.args(["-I", "-c", include_str!("benchmark.py")]);
        if let Some(url) = &ctx.global.base_url {
            cmd.env("GRADIATED_BASE_URL", url);
        }
        if let Some(key) = &ctx.global.api_key {
            cmd.env("GRADIATED_API_KEY", key);
        }
    } else {
        cmd.arg(script);
    }
    #[cfg(unix)]
    cmd.process_group(0);
    #[cfg(unix)]
    let mut shutdown = ctx.shutdown.subscribe();
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| {
            CliError::usage(format!(
                "Cannot start Python driver: {e}. Install uv or set GRAD_PYTHON to a Python with grad-sdk."
            ))
        })?;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(plan.to_string().as_bytes())
        .await?;
    #[cfg(not(unix))]
    let output = child.wait_with_output().await?;
    #[cfg(unix)]
    let output = {
        use rustix::process::{kill_process, kill_process_group, Pid, Signal};
        let pid = Pid::from_raw(child.id().unwrap() as i32).unwrap();
        let wait = child.wait_with_output();
        tokio::pin!(wait);
        tokio::select! {
            result=&mut wait => result?,
            signal=shutdown.recv()=>{
                // Let Python unwind the trainer and sampler context managers.
                // uv forwards SIGINT, so only signal its own process.
                let _=kill_process(pid, Signal::INT);
                tokio::select!{
                    _=&mut wait=>{},
                    _=tokio::time::sleep(std::time::Duration::from_secs(30))=>{
                        let _=kill_process_group(pid,Signal::KILL);
                    }
                }
                return Err(CliError::silent_exit(if signal==Ok(Signal::TERM){143}else{130}));
            }
        }
    };
    if !output.status.success() {
        return Err(CliError::general(
            if script == "benchmark.py" {
                "benchmark_failed"
            } else {
                "paper_failed"
            },
            format!("{script} exited with {}", output.status),
        ));
    }
    let last = output
        .stdout
        .rsplit(|c| *c == b'\n')
        .find(|line| !line.trim_ascii().is_empty())
        .unwrap_or_default();
    let result: serde_json::Value = serde_json::from_slice(last).map_err(|_| {
        CliError::usage("Expected a JSON result from the Python driver. Log progress to stderr.")
    })?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sampler_budget_is_explicit_and_bounded() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("benchmark.toml");
        let base = "dataset='math500'\nsamples=1\ntemperature=0.0\nmax_tokens=1024";
        for value in ["-1", "0", "nan", "inf"] {
            fs::write(&path, format!("{base}\nsampler_max_cost_usd={value}")).unwrap();
            assert!(benchmark(&path).is_err());
        }
        fs::write(&path, format!("{base}\nsampler_max_cost_usd=1.5")).unwrap();
        let mut args = EvalRunArgs {
            dataset: Some("custom".into()),
            ..Default::default()
        };
        assert_eq!(apply_benchmark(&path, &mut args).unwrap(), Some(1.5));
        assert_eq!(args.dataset.as_deref(), Some("custom"));
    }

    #[test]
    fn benchmark_defaults_yield_to_explicit_options() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("benchmark.toml");
        fs::write(
            &path,
            "dataset='math500'\nsamples=1\ntemperature=0.0\nmax_tokens=1024",
        )
        .unwrap();
        let mut args = EvalRunArgs {
            models: vec!["baseline@1".into(), "candidate@2".into()],
            max_tokens: Some(128),
            ..Default::default()
        };
        apply_benchmark(dir.path(), &mut args).unwrap();
        let request = super::super::eval::build_request(&args, None).unwrap();
        assert_eq!(request.dataset, "math500");
        assert_eq!(request.max_tokens, Some(128));
        assert_eq!(args.samples, Some(1));
        assert_eq!(args.temperature, Some(0.));
        fs::write(&path, "samplez=1").unwrap();
        assert!(apply_benchmark(&path, &mut args).is_err());
    }
}
