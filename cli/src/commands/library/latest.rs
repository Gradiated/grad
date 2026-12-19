//! Selection is local. Never use a checkout to choose the API endpoint or credentials.
use std::{fs, path::Path};

use serde::Deserialize;

use super::{CliError, CliResult, Ctx, EvalRunArgs, Paper};

#[derive(Deserialize)]
struct Latest {
    paper: String,
    base_url: String,
    workspace_id: String,
    models: Vec<String>,
    experiment: Option<String>,
}

pub(crate) async fn select(ctx: &Ctx, a: &mut EvalRunArgs) -> CliResult<grad_sdk::Client> {
    let source = fs::read_to_string("paper.toml")
        .map_err(|_| CliError::usage("Run grad eval --latest inside a paper checkout."))?;
    let paper = Paper::parse(&source)?;
    let file = if let Some(name) = &a.experiment {
        paper.clone().select(Some(name))?;
        let marker = format!(".grad/latest-{name}.json");
        if name == "default" && !Path::new(&marker).try_exists()? {
            // Older forks wrote one marker. The experiment check below still
            // rejects a named run selected through this fallback.
            ".grad/latest.json".to_string()
        } else {
            marker
        }
    } else {
        ".grad/latest.json".to_string()
    };
    let raw = fs::read(&file).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            CliError::usage("No completed comparison here yet. Run grad train or pass --models and --benchmark.")
        } else {
            CliError::usage(format!("{file}: {e}"))
        }
    })?;
    let latest: Latest =
        serde_json::from_slice(&raw).map_err(|e| CliError::usage(format!("{file}: {e}")))?;
    let selected = latest.experiment.as_deref().unwrap_or("default");
    let paper = paper.select(Some(selected))?;
    if a.experiment.as_deref().is_some_and(|s| s != selected)
        || latest.paper != paper.name
        || latest.models.is_empty()
        || latest.models.iter().any(|m| m.trim().is_empty())
    {
        return Err(CliError::usage("No complete exports for this paper. Run grad train or supply --models and --benchmark."));
    }
    if a.benchmark.is_none() && a.dataset.is_none() {
        let first = paper.benchmarks.first().ok_or_else(|| {
            CliError::usage("This paper has no default benchmark. Pass --benchmark or --dataset.")
        })?;
        a.benchmark = Some(Path::new("benchmarks").join(first));
    }
    let client = ctx.client().await?;
    if latest.base_url.trim_end_matches('/') != client.base_url().trim_end_matches('/')
        || latest.workspace_id.is_empty()
        || latest.workspace_id != client.whoami().await?.workspace_id
    {
        return Err(CliError::usage("The latest run belongs to another workspace or endpoint. Select the training profile with --profile (use --profile local for local runs)."));
    }
    a.models = latest.models;
    a.plan |= !a.wait;
    ctx.out
        .line(format!("{} · {}", paper.name, a.models.join(" vs ")));
    Ok(client)
}
