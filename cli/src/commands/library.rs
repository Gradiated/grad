//! Public, source-only checkouts. Pin one Git tree for the whole operation.
//! Training and checking execute local code. Listing, pulling and planning are data-only.
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

mod checkout;
mod driver;
pub(super) mod latest;
pub use checkout::{pull, Resource};
pub(super) use driver::{run_python, Driver};

use super::{envs::validate_slug, Ctx};
use crate::{
    cli::{EvalRunArgs, PapersCmd, TrainArgs},
    output::{CliError, CliResult},
};

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Experiment {
    variants: Vec<String>,
    model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    environment: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dataset: Option<String>,
    benchmarks: Option<Vec<String>>,
    steps: Option<u32>,
    seed: Option<u32>,
    group_size: Option<u32>,
    max_tokens: Option<u32>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Paper {
    name: String,
    model: String,
    teacher: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    environment: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dataset: Option<String>,
    benchmarks: Vec<String>,
    variants: Vec<String>,
    steps: u32,
    group_size: u32,
    max_tokens: u32,
    seed: u32,
    max_cost_usd: f64,
    #[serde(default)]
    torch: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    experiments: BTreeMap<String, Experiment>,
}

impl Paper {
    fn parse(source: &str) -> CliResult<Self> {
        let p: Self =
            toml::from_str(source).map_err(|e| CliError::usage(format!("paper.toml: {e}")))?;
        p.validate()?;
        for name in p.experiments.keys() {
            validate_slug(name)?;
            if name == "default" {
                return Err(CliError::usage(
                    "default is reserved for the main experiment",
                ));
            }
            p.clone().select(Some(name))?;
        }
        Ok(p)
    }

    fn select(mut self, name: Option<&str>) -> CliResult<Self> {
        let Some(name) = name.filter(|s| *s != "default") else {
            return Ok(self);
        };
        let e = self.experiments.get(name).ok_or_else(|| {
            CliError::usage(format!(
                "Unknown experiment {name}. Run grad train --plan to see the choices."
            ))
        })?;
        self.variants.clone_from(&e.variants);
        if let Some(model) = &e.model {
            self.model.clone_from(model);
        }
        if e.environment.is_some() {
            self.environment.clone_from(&e.environment);
        }
        if e.dataset.is_some() {
            self.dataset.clone_from(&e.dataset);
        }
        if let Some(benchmarks) = &e.benchmarks {
            self.benchmarks.clone_from(benchmarks);
        }
        self.steps = e.steps.unwrap_or(self.steps);
        self.group_size = e.group_size.unwrap_or(self.group_size);
        self.seed = e.seed.unwrap_or(self.seed);
        self.max_tokens = e.max_tokens.unwrap_or(self.max_tokens);
        self.validate()?;
        Ok(self)
    }

    fn validate(&self) -> CliResult<()> {
        let p = self;
        if p.dataset.is_none() && p.environment.is_none() {
            return Err(CliError::usage(
                "paper.toml needs a dataset or environment.",
            ));
        }
        for name in std::iter::once(&p.name)
            .chain(&p.environment)
            .chain(&p.dataset)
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
        Ok(())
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
    #[serde(skip_serializing_if = "Option::is_none")]
    harbor_max_turns: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    harbor_tools: Option<String>,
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
    if b.harbor_tools
        .as_deref()
        .is_some_and(|tools| b.harbor_max_turns.is_none() || !matches!(tools, "coding" | "bash"))
    {
        return Err(CliError::usage(
            "harbor_tools needs a Harbor benchmark and must be bash or coding",
        ));
    }
    if b.harbor_max_turns.is_some()
        && (b.harbor_max_turns == Some(0) || b.sampler_max_cost_usd.is_none())
    {
        return Err(CliError::usage(
            "Harbor benchmarks need positive harbor_max_turns and sampler_max_cost_usd",
        ));
    }
    Ok(b)
}

pub(super) enum BenchmarkRun {
    Imported(Option<f64>),
    Harbor {
        root: PathBuf,
        turns: u32,
        tools: String,
        budget: f64,
    },
}

pub(super) fn apply_benchmark(path: &Path, a: &mut EvalRunArgs) -> CliResult<BenchmarkRun> {
    let nested = Path::new("benchmarks").join(path);
    let path = if path.components().count() == 1 && !path.exists() && nested.is_dir() {
        &nested
    } else {
        path
    };
    let b = benchmark(path)?;
    let run = if let (Some(turns), Some(budget)) = (b.harbor_max_turns, b.sampler_max_cost_usd) {
        if a.dataset.is_some() || a.dataset_version.is_some() || a.env.is_some() {
            return Err(CliError::usage(
                "A Harbor benchmark supplies its own tasks and environment.",
            ));
        }
        let dir = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or(Path::new("."))
        };
        let root = dir.join("tasks");
        if !root.is_dir() && dir.join("prepare.py").is_file() {
            return Err(CliError::usage(format!(
                "Prepare the local tasks first. Review and run uv run {}",
                dir.join("prepare.py").display()
            )));
        }
        BenchmarkRun::Harbor {
            root,
            turns,
            tools: b.harbor_tools.unwrap_or_else(|| "bash".into()),
            budget,
        }
    } else {
        BenchmarkRun::Imported(b.sampler_max_cost_usd)
    };
    a.dataset.get_or_insert(b.dataset);
    a.temperature.get_or_insert(b.temperature);
    a.samples.get_or_insert(b.samples);
    a.max_tokens.get_or_insert(b.max_tokens);
    Ok(run)
}

pub async fn papers(ctx: &Ctx, cmd: PapersCmd) -> CliResult {
    match cmd {
        PapersCmd::Check { experiment } => {
            let paper =
                Paper::parse(&fs::read_to_string("paper.toml").map_err(|_| {
                    CliError::usage("Run grad papers check inside a paper checkout.")
                })?)?;
            let paper = paper.select(experiment.as_deref())?;
            execute(ctx, "check.py", paper.torch, json!({"paper":paper})).await
        }
        PapersCmd::Fork(a) => pull(ctx, Resource::Paper, a),
        PapersCmd::List(src) => checkout::list(ctx, src),
    }
}

// A plain Harbor task runs in a sandbox. OpenFrontier packages may also
// declare a Python adapter for in-process, per-example training.
fn environment_inputs(root: &Path) -> CliResult<(&'static str, Vec<PathBuf>)> {
    let adapter = [root.join("environment.py"), root.join("tasks.jsonl")];
    let manifest = root.join("task.toml");
    if !manifest.exists() && !root.join("instruction.md").exists() && adapter[0].is_file() {
        return Ok(("python", adapter.into()));
    }

    let (tasks, _) = super::envs_verify::validate_directory_native(root)?;
    let mut files = Vec::new();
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
                        files.extend_from_slice(&adapter);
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
        files.push(task.path.join("task.toml"));
        files.push(task.path.join("instruction.md"));
        collect_uploads(&task, &mut files)?;
    }
    Ok((runtime, files))
}

// The SDK resolves each upload root, then packs its contents without following
// directory links. Traverse each upload separately, even in a multi-task suite.
fn collect_uploads(
    task: &super::envs_verify::ParsedTask,
    files: &mut Vec<PathBuf>,
) -> CliResult<BTreeSet<PathBuf>> {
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
    let mut roots = BTreeSet::new();
    for path in [
        environment,
        task.tests_dir.clone(),
        task.solution_dir.clone(),
    ] {
        if path.try_exists()? || path.is_symlink() {
            if !path.is_dir() {
                return Err(CliError::usage(format!(
                    "Expected a directory at {}",
                    path.display()
                )));
            }
            collect_files(&path, files, &BTreeSet::new())?;
            roots.insert(path);
        }
    }
    Ok(roots)
}

fn collect_files(
    path: &Path,
    files: &mut Vec<PathBuf>,
    exclude: &BTreeSet<PathBuf>,
) -> CliResult<()> {
    // Defer link resolution until after filtering. An ignored cache or virtual
    // environment may be a dangling symlink on another developer's machine.
    let entries = walkdir::WalkDir::new(path)
        .min_depth(1)
        .into_iter()
        .filter_entry(|e| {
            !exclude.contains(e.path())
                && !matches!(
                    e.file_name().to_str(),
                    Some(
                        ".git"
                            | "__pycache__"
                            | ".venv"
                            | ".pytest_cache"
                            | ".mypy_cache"
                            | ".aws"
                            | ".ssh"
                            | "node_modules"
                    )
                )
        });
    for entry in entries {
        let entry = entry.map_err(|e| CliError::usage(format!("Cannot read task bundle: {e}")))?;
        if entry.file_type().is_dir() {
            continue;
        }
        let file = entry.path();
        if entry.file_type().is_symlink() {
            let target = file
                .canonicalize()
                .map_err(|e| CliError::usage(format!("Cannot resolve {}: {e}", file.display())))?;
            if target.is_dir() {
                return Err(CliError::usage(format!(
                    "Directory symlink {} cannot be included in the sandbox upload. Copy the directory into the task or link the whole upload root.",
                    file.display()
                )));
            }
            if !target.starts_with(path.canonicalize()?) {
                return Err(CliError::usage(format!(
                    "{} links outside {}. Copy the file into the bundle or link the whole directory.",
                    file.display(), path.display()
                )));
            }
        }
        if !file.is_file() {
            return Err(CliError::usage(format!(
                "Expected a regular file at {}",
                file.display()
            )));
        }
        files.push(entry.into_path());
    }
    Ok(())
}

/// Identify local tasks, including verifier and sandbox edits, independently of checkout location.
pub(super) fn task_digest(
    root: &Path,
    tasks: &[super::envs_verify::ParsedTask],
) -> CliResult<String> {
    let mut files = Vec::new();
    let mut task_roots = BTreeSet::new();
    for task in tasks {
        let uploads = collect_uploads(task, &mut files)?;
        collect_files(&task.path, &mut files, &uploads)?;
        task_roots.insert(task.path.clone());
    }
    if !task_roots.contains(root) {
        collect_files(root, &mut files, &task_roots)?;
    }
    files.sort();
    let mut hash = Sha256::new();
    for path in files {
        let relative = path.strip_prefix(root).expect("collected under root");
        let text = relative
            .to_str()
            .ok_or_else(|| CliError::usage("Use UTF-8 task paths"))?;
        hash.update(text.replace(std::path::MAIN_SEPARATOR, "/").as_bytes());
        hash.update([0]);
        let mut file_hash = Sha256::new();
        std::io::copy(&mut fs::File::open(path)?, &mut file_hash)?;
        hash.update(file_hash.finalize());
    }
    Ok(hex::encode(hash.finalize()))
}

pub(super) async fn train(ctx: &Ctx, a: &TrainArgs) -> CliResult {
    let mut other = a.spec.clone();
    let model = other.model.take();
    let steps = other.max_steps.take();
    let cap = other.max_cost_usd.take();
    if other != Default::default()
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
    let mut p =
        Paper::parse(&fs::read_to_string("paper.toml")?)?.select(a.experiment.as_deref())?;
    let mut flags = String::new();
    if let Some(model) = model {
        flags.push_str(&format!(" --model {}", super::deploy::shell_quote(&model)));
        p.model = model;
    }
    if let Some(steps) = steps {
        flags.push_str(&format!(" --max-steps {steps}"));
        p.steps = steps;
    }
    if let Some(cap) = cap {
        flags.push_str(&format!(" --max-cost-usd {cap}"));
        p.max_cost_usd = cap;
    }
    p.validate()?;
    let experiment = a.experiment.as_deref().unwrap_or("default");
    let (runtime, mut environment_files) = match &p.environment {
        Some(name) => environment_inputs(&Path::new("environments").join(name))?,
        None => ("dataset", Vec::new()),
    };
    if let Some(name) = &p.dataset {
        if runtime == "harbor-sandbox" {
            return Err(CliError::usage(
                "A sandbox package supplies its own tasks. Remove dataset from paper.toml.",
            ));
        }
        environment_files.push(Path::new("datasets").join(name).join("train.jsonl"));
    }
    let mut inputs = BTreeMap::new();
    let files = [
        PathBuf::from("paper.toml"),
        PathBuf::from("train.py"),
        PathBuf::from("paper_runtime.py"),
        PathBuf::from("requirements.txt"),
    ];
    let helpers = ["post_training.py", "training.py", "experiments.py"].map(PathBuf::from);
    for f in files
        .into_iter()
        .chain(environment_files)
        .chain(helpers.into_iter().filter(|p| p.exists()))
        .chain(
            p.benchmarks
                .iter()
                .map(|name| Path::new("benchmarks").join(name).join("benchmark.toml")),
        )
    {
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
    let lock = checkout::Lock::read()?;
    let revision = lock.as_ref().map(|l| l.revision.as_str());
    let changed = lock.as_ref().map(|l| l.changed_files(&inputs));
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
        "paper": p, "experiment":experiment,"target": target, "protocols": protocols,
        "driver": "train.py", "environment_runtime": runtime, "estimated_cost_usd": null, "local_teacher": local_teacher,
        "revision":revision, "input_sha256":inputs, "changed_files":changed,
    });
    let unsupported_target = ctx.global.base_url.is_some()
        || ctx.global.api_key.is_some()
        || (a.direct && ctx.global.profile.as_deref().is_some_and(|s| s != "local"));
    let target_help = "Use a saved API-key profile or GRADIATED_API_KEY for papers. --local requires the local profile.";
    if a.plan {
        let profile = ctx
            .global
            .profile
            .as_deref()
            .map(|name| format!(" --profile {}", super::deploy::shell_quote(name)))
            .unwrap_or_default();
        let target_flag = if a.direct {
            " --local"
        } else if a.cloud {
            " --cloud"
        } else {
            ""
        };
        let experiment_flag = a
            .experiment
            .as_ref()
            .map(|name| format!(" --experiment {name}"))
            .unwrap_or_default();
        if !p.experiments.is_empty() {
            let unit = if p.variants.len() == 1 { "run" } else { "runs" };
            ctx.out.line(format!(
                "Experiment: {experiment} · {} {unit}",
                p.variants.len()
            ));
            for (name, e) in &p.experiments {
                if name != experiment && !unsupported_target {
                    ctx.out.line(format!(
                        "  grad{profile} train{target_flag} --experiment {name} --plan   ({})",
                        e.variants.join(" / ")
                    ));
                }
            }
        }
        ctx.out.line(format!("{} · {} · {target}", p.name, p.model));
        ctx.out.line(format!(
            "{} · up to {} {} per run · {} tokens",
            p.variants.join(" / "),
            p.steps,
            if p.steps == 1 { "step" } else { "steps" },
            p.max_tokens
        ));
        if let (Some(rev), Some(files)) = (revision, changed) {
            let details = if files.is_empty() {
                "original inputs".into()
            } else {
                format!("edited {}", files.join(", "))
            };
            ctx.out.line(format!("Source: {:.8} · {details}", rev));
        }
        if let Some(name) = &p.dataset {
            ctx.out
                .line(format!("Dataset: datasets/{name}/train.jsonl"));
        }
        if let Some(name) = &p.environment {
            ctx.out.line(format!(
                "Environment: {name} · {runtime} · group size {}",
                p.group_size
            ));
        }
        ctx.out.line(format!("Seed: {}", p.seed));
        if !p.benchmarks.is_empty() {
            ctx.out
                .line(format!("Benchmarks: {}", p.benchmarks.join(", ")));
        }
        ctx.out.line(format!(
            "Total trainer budget: ${:.2} (cap, not an estimate)",
            p.max_cost_usd
        ));
        if unsupported_target {
            ctx.out.warn(target_help);
        } else {
            ctx.out.line(format!(
                "Review train.py before running: grad{profile} train{target_flag}{experiment_flag}{flags}"
            ));
        }
        if let Some(path) = local_teacher {
            ctx.out.line(format!(
                "Local CPU teacher: {path} (needs enough RAM for the weights)"
            ))
        } else if let Some(t) = p.teacher {
            ctx.out.line(format!("Teacher: {t} (included in budget)"))
        }
        return ctx.out.done(&plan);
    }
    if unsupported_target {
        return Err(CliError::usage(target_help));
    }
    execute(ctx, "train.py", p.torch, plan).await
}

async fn execute(ctx: &Ctx, script: &str, torch: bool, plan: serde_json::Value) -> CliResult {
    let result = run_python(ctx, Driver::Paper { script, torch }, plan).await?;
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
        assert!(matches!(
            apply_benchmark(&path, &mut args).unwrap(),
            BenchmarkRun::Imported(Some(1.5))
        ));
        assert_eq!(args.dataset.as_deref(), Some("custom"));
    }

    #[test]
    fn harbor_uses_sibling_tasks_and_requires_a_budget() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("benchmark.toml");
        let body =
            "dataset='repairs'\nsamples=1\ntemperature=0.0\nmax_tokens=512\nharbor_max_turns=8";
        fs::write(&path, body).unwrap();
        assert!(benchmark(&path).is_err());
        fs::write(&path, format!("{body}\nsampler_max_cost_usd=1.5")).unwrap();
        let mut args = EvalRunArgs::default();
        assert!(
            matches!(apply_benchmark(&path, &mut args).unwrap(), BenchmarkRun::Harbor {root, turns: 8, budget: 1.5, ..} if root == dir.path().join("tasks"))
        );
        assert!(apply_benchmark(&path, &mut args).is_err());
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
