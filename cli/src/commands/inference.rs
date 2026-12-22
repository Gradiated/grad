//! CLI orchestration for the inference catalog and one-shot generation.
mod catalog;
mod cloud;
mod local;
pub(crate) mod target;

use super::{auth, data, Ctx};
use crate::cli::{DownloadArgs, InferArgs, ModelsCmd, TargetArgs};
use crate::output::{CliError, CliResult};
use catalog::canonical;
use serde::{Deserialize, Serialize};
use std::io::{IsTerminal, Read};
use target::Target;

#[derive(Serialize)]
struct Generation {
    model: String,
    prompt: String,
    temperature: f64,
    max_tokens: u32,
}

#[derive(Serialize, Deserialize)]
struct Answer {
    target: Target,
    model: String,
    text: String,
    finish_reason: Option<String>,
    usage: serde_json::Value,
}

pub async fn capabilities(ctx: &Ctx, args: &TargetArgs, model: Option<String>) -> CliResult {
    let target = target::current(ctx, args)?.generation()?;
    catalog::inspect(ctx, target, model, None, None).await
}

pub async fn models(ctx: &Ctx, action: ModelsCmd) -> CliResult {
    let report = match action {
        ModelsCmd::List { target, recipe } => {
            // A recipe query asks for the training catalog unless explicitly scoped.
            if recipe.is_some() && !target.cloud && !target.local {
                return data::list_models(ctx, recipe).await;
            }
            let resolved = target::current(ctx, &target)?;
            if resolved == Target::Server {
                return data::list_models(ctx, recipe).await;
            }
            return catalog::inspect(ctx, resolved, None, None, recipe).await;
        }
        ModelsCmd::Get { target, model } => {
            let resolved = target::current(ctx, &target)?;
            if resolved == Target::Server {
                return data::get_model(ctx, model.to_ascii_lowercase()).await;
            }
            return catalog::inspect(ctx, resolved, Some(model), None, None).await;
        }
        ModelsCmd::Search { query } => {
            let resolved = target::current(ctx, &TargetArgs::default())?.generation()?;
            return catalog::inspect(ctx, resolved, None, Some(query), None).await;
        }
        ModelsCmd::Pull { model, download } => {
            local::pull(ctx, canonical(&model)?, download).await?
        }
        ModelsCmd::Recommend {} => local::recommend(ctx).await?,
        ModelsCmd::Remove { model, yes } => {
            local::cleanup(ctx, Some(canonical(&model)?), yes).await?
        }
        ModelsCmd::Prune { yes } => local::cleanup(ctx, None, yes).await?,
    };
    ctx.out.line(&report.summary);
    ctx.out.done(&report)
}
pub async fn infer(ctx: &Ctx, args: InferArgs) -> CliResult {
    let model = canonical(&args.model)?;
    if !(0.0..=2.0).contains(&args.temperature) {
        return Err(CliError::usage("Temperature must be between 0 and 2"));
    }
    let target = target::current(ctx, &args.target)?;
    if target == Target::Cloud && (args.download.offline || args.download.max_download_gb.is_some())
    {
        return Err(CliError::usage("Local download options require --local"));
    }
    let prompt = match args.prompt {
        Some(p) => p,
        None if std::io::stdin().is_terminal() => {
            return Err(CliError::usage(
                "Provide a prompt argument or pipe UTF-8 text to stdin",
            ))
        }
        None => {
            let mut p = String::new();
            std::io::stdin().take(4_194_305).read_to_string(&mut p)?;
            p
        }
    };
    if prompt.trim().is_empty() || prompt.len() > 4_194_304 {
        return Err(CliError::usage("Provide a non-empty prompt up to 4 MiB"));
    }
    let request = Generation {
        model,
        prompt,
        temperature: args.temperature,
        max_tokens: args.max_tokens,
    };
    let answer = match target {
        Target::Local => local::generate(ctx, request, args.download).await?,
        Target::Cloud => cloud::generate(ctx, &request).await?,
        Target::Server => {
            return Err(CliError::usage(
                "Server profiles require --local or --cloud",
            ))
        }
    };
    ctx.out.line(&answer.text);
    ctx.out.done(&answer)
}
