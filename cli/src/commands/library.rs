//! Public, source-only checkouts. Pin one Git tree for the whole operation.
//! Training executes local code. Listing, pulling and planning are data-only.
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use serde_json::json;

const PAPER_DRIVER: &str = "train.py";

// Only an explicitly self-contained adapter can leave its package data behind.
fn standalone_adapter(task: &toml::Value) -> bool {
    let spec = task.get("metadata").and_then(|v| v.get("openfrontier"));
    let field = |key: &str| spec.and_then(|v| v.get(key)).and_then(|v| v.as_str());
    field("runtime") == Some("python") && field("adapter") == Some("environment.py")
}

mod checkout;
mod driver;
mod inputs;
pub(super) mod latest;
pub use checkout::{pull, Resource};
pub(super) use driver::{run_python, Driver};
pub(super) use inputs::task_digest;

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
        let p: Self = library_toml::from_str(source)
            .map_err(|e| CliError::usage(format!("paper.toml: {e}")))?;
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
struct BenchmarkSource {
    repo: String,
    config: Option<String>,
    revision: String,
    split: String,
    score: String,
    validator: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Benchmark {
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<BenchmarkSource>,
    #[serde(skip_serializing_if = "Option::is_none")]
    interaction: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    aggregation: Option<String>,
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
    let b: Benchmark = library_toml::from_str(&raw)
        .map_err(|e| CliError::usage(format!("{}: {e}", path.display())))?;
    validate_slug(&b.dataset)?;
    let mode = if b.harbor_max_turns.is_some() {
        "harbor"
    } else {
        "direct"
    };
    if b.interaction.as_deref().is_some_and(|s| s != mode)
        || b.aggregation.as_deref().is_some_and(|s| s != "mean")
    {
        return Err(CliError::usage(format!(
            "Expected {mode} interaction and mean aggregation"
        )));
    }
    if let Some(source) = &b.source {
        if mode != "direct"
            || b.sampler_max_cost_usd.is_none()
            || source.revision.len() != 40
            || !source.revision.bytes().all(|c| c.is_ascii_hexdigit())
            || source.config.as_ref().is_some_and(|s| s.trim().is_empty())
            || [&source.repo, &source.split, &source.score]
                .iter()
                .any(|s| s.trim().is_empty())
            || !matches!(
                source.validator.as_str(),
                "math_equivalence" | "final_number" | "choice" | "ifeval"
            )
        {
            return Err(CliError::usage("A pinned direct benchmark needs a sampler budget, repo, split, full revision, score and supported validator. Omit config when the source has none."));
        }
    }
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
    Imported(Option<f64>, serde_json::Value),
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
        if b.source.is_some()
            && (a.env.is_some() || a.dataset.as_ref().is_some_and(|d| d != &b.dataset))
        {
            return Err(CliError::usage("This benchmark pins its own dataset. Use --dataset without --benchmark for custom records."));
        }
        BenchmarkRun::Imported(b.sampler_max_cost_usd, json!(b.source))
    };
    a.dataset.get_or_insert(b.dataset);
    a.temperature.get_or_insert(b.temperature);
    a.samples.get_or_insert(b.samples);
    a.max_tokens.get_or_insert(b.max_tokens);
    Ok(run)
}

pub fn papers(ctx: &Ctx, cmd: PapersCmd) -> CliResult {
    match cmd {
        PapersCmd::Fork(a) => pull(ctx, Resource::Paper, a),
        PapersCmd::List(src) => checkout::list(ctx, src),
    }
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
    let (runtime, mut sources) = match &p.environment {
        Some(name) => {
            inputs::environment_inputs(&Path::new("environments").join(name), p.dataset.is_some())?
        }
        None => ("dataset", inputs::Inputs::default()),
    };
    if let Some(name) = &p.dataset {
        if runtime == "harbor-sandbox" {
            return Err(CliError::usage(
                "A sandbox package supplies its own tasks. Remove dataset from paper.toml.",
            ));
        }
        sources.file(Path::new("datasets").join(name).join("train.jsonl"));
    }
    for name in ["paper.toml", PAPER_DRIVER, "requirements.txt"] {
        sources.file(name.into());
    }
    // A plan never imports user Python. Record sibling scripts and the shared
    // runtime, including comparisons invoked directly as Python entrypoints.
    let runtime_dir = Path::new("runtime");
    if runtime_dir.join("driver.py").is_file() {
        sources.runtime(runtime_dir)?;
    } else {
        sources.file("paper_runtime.py".into());
    }
    for entry in fs::read_dir(".")? {
        let path = PathBuf::from(entry?.file_name());
        if path.extension().is_some_and(|ext| ext == "py") && path.is_file() {
            sources.file(path);
        }
    }
    for name in &p.benchmarks {
        sources.file(Path::new("benchmarks").join(name).join("benchmark.toml"));
    }
    let inputs = sources.fingerprints()?;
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
    let min_policy = if runtime == "harbor-sandbox" {
        inputs.min_compose_policy
    } else {
        0
    };
    let plan = json!({
        "paper": p, "experiment":experiment,"target": target, "protocols": protocols,
        "driver": PAPER_DRIVER, "environment_runtime": runtime, "estimated_cost_usd": null, "local_teacher": local_teacher,
        "input_sha256":inputs.hashes,
        "input_execute_bits":inputs.execute_bits, "input_links":inputs.links,
        "compose_path_variables": inputs.compose_variables,
        "compose_context_sha256": inputs.compose_context_sha256,
        "requires_compose_imports": runtime == "harbor-sandbox" && inputs.compose_imports,
        "requires_compose_env_filter": min_policy > 0,
        "min_compose_env_filter_version": min_policy,
    });
    let unsupported_target = ctx.global.base_url.is_some()
        || ctx.global.api_key.is_some()
        || (a.direct && ctx.global.profile.as_deref().is_some_and(|s| s != "local"));
    let target_help = "Run `grad login`, use a saved API-key profile or set GRADIATED_API_KEY for papers. --local requires the local profile.";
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
        if !inputs.compose_variables.is_empty() {
            ctx.out.line(format!(
                "Compose path variables: {}",
                inputs.compose_variables.join(", ")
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
        ctx.out.line("This plan reads files only. It does not run Python or validate variant names against your code.");
        if unsupported_target {
            ctx.out.warn(target_help);
        } else {
            ctx.out.line(format!(
                "Review {PAPER_DRIVER} before running: grad{profile} train{target_flag}{experiment_flag}{flags}"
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
    let result = run_python(ctx, Driver::Paper { torch: p.torch }, plan).await?;

    if let Some(path) = result["path"].as_str() {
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
    fn paper_experiments_accept_toml_11_inline_tables() {
        let paper = Paper::parse(
            r#"
name = "example"
model = "small"
dataset = "sample"
benchmarks = []
variants = ["baseline"]
steps = 1
group_size = 2
max_tokens = 20
seed = 42
max_cost_usd = 1.0
experiments = { trial = { variants = ["one"], }, }
"#,
        )
        .unwrap();
        assert_eq!(paper.select(Some("trial")).unwrap().variants, ["one"]);
    }

    #[test]
    fn pinned_benchmarks_reject_incomplete_or_conflicting_inputs() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("benchmark.toml");
        let body = r#"
dataset="held-out"
interaction="direct"
aggregation="mean"
samples=1
temperature=0.0
max_tokens=512
sampler_max_cost_usd=1.0
[source]
repo="example/data"
revision="0000000000000000000000000000000000000000"
split="test"
config="default"
validator="choice"
score="correct"
"#;
        fs::write(&path, body).unwrap();
        assert!(benchmark(&path).is_ok());
        let mut args = EvalRunArgs {
            dataset: Some("training".into()),
            ..Default::default()
        };
        assert!(apply_benchmark(&path, &mut args).is_err());
        for (old, new) in [
            ("00000000", "HEAD"),
            ("direct", "harbor"),
            ("mean", "sum"),
            ("choice", "unknown"),
        ] {
            fs::write(&path, body.replace(old, new)).unwrap();
            assert!(benchmark(&path).is_err());
        }
    }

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
            BenchmarkRun::Imported(Some(1.5), _)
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
