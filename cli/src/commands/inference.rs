//! CLI orchestration for the inference catalog and one-shot generation.
mod bridge;
pub(super) mod catalog;
mod cloud;
mod connection;
mod local;
mod sessions;
pub(crate) mod target;
mod workspace;

use super::{auth, data, Ctx};
use crate::cli::{ComputeArgs, DownloadArgs, InferArgs, ModelsCmd};
use crate::native::{ModelRef, Usage};
use crate::output::{CliError, CliResult};
use catalog::canonical;
use connection::Route;
use serde::{Deserialize, Serialize};
use serde_json::json;
pub use sessions::{chat, launch, serve};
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

pub async fn capabilities(ctx: &Ctx, args: &ComputeArgs, model: Option<String>) -> CliResult {
    let target = target::current(ctx, args)?.generation()?;
    catalog::inspect(ctx, target, model, None, None).await
}

pub async fn models(ctx: &Ctx, action: ModelsCmd) -> CliResult {
    let report = match action {
        ModelsCmd::Use { model } => return crate::native::library::use_version(ctx, &model),
        ModelsCmd::Add { name, bundle } => {
            return crate::direct::register(ctx, &name, &bundle).await
        }
        ModelsCmd::List { target, recipe } => {
            if target.selected().is_none() {
                return data::list_models(ctx, recipe).await;
            }
            let resolved = target::current(ctx, &target)?;
            return catalog::inspect(ctx, resolved, None, None, recipe).await;
        }
        ModelsCmd::Get { target, model } => {
            if target.selected().is_none() {
                if !model.contains('/') {
                    if crate::local::selected(&ctx.global)?
                        && (model.contains('@') || crate::native::library::resolve(&model).is_ok())
                    {
                        return catalog::inspect(ctx, Target::Local, Some(model), None, None).await;
                    }
                    if model.contains('@')
                        || crate::direct::tracking::workspace(&ctx.client_sync()?).is_some()
                    {
                        return ctx
                            .out
                            .done(&workspace::show(ctx, &ctx.client().await?, &model).await?);
                    }
                }
                return data::get_model(ctx, model.trim().to_owned()).await;
            }
            let resolved = target::current(ctx, &target)?;
            return catalog::inspect(ctx, resolved, Some(model), None, None).await;
        }
        ModelsCmd::Search { target, query } => {
            let resolved = target::current(ctx, &target)?.generation()?;
            return catalog::inspect(ctx, resolved, None, Some(query), None).await;
        }
        ModelsCmd::Pull { model, download } => {
            local::pull(
                ctx,
                workspace::pull(ctx, &model, &download).await?,
                download,
            )
            .await?
        }
        ModelsCmd::Recommend {} => local::recommend(ctx).await?,
        ModelsCmd::Remove { model, yes } if !model.contains('/') => {
            let artifact = crate::native::library::resolve(&model)?;
            return crate::native::bundle::cleanup(ctx, &artifact, yes).await;
        }
        ModelsCmd::Remove { model, yes } => {
            let mut report = local::cleanup(ctx, Some(canonical(&model)?), yes).await?;
            report
                .summary
                .push_str(". Run grad models prune to preview obsolete revisions.");
            report
        }
        ModelsCmd::Prune { yes } => local::cleanup(ctx, None, yes).await?,
    };
    ctx.out.line(&report.summary);
    ctx.out.done(&report)
}
fn model_ref(raw: &str) -> CliResult<ModelRef> {
    match ModelRef::file(raw)? {
        Some(file) => Ok(file),
        None if !raw.contains('/') => {
            let artifact = crate::native::library::resolve(raw)?;
            if artifact.size_bytes == 0 {
                return Err(CliError::general("missing_bundle", format!("The bundle for {} is missing. Restore the original file or select another version with grad models use.", artifact.id)));
            }
            let id = if raw.contains('@') {
                artifact.id.clone()
            } else {
                artifact.name.clone()
            };
            Ok(ModelRef::Trained {
                id,
                artifact: Box::new(artifact),
            })
        }
        None => Ok(ModelRef::Catalog(canonical(raw)?)),
    }
}

#[cfg(unix)]
pub async fn optimize(
    ctx: &Ctx,
    id: &str,
    quant: Option<crate::cli::Quantization>,
    context: Option<u32>,
    training: bool,
) -> CliResult {
    if training {
        return crate::direct::calibrate(ctx, &canonical(id)?).await;
    }
    crate::native::optimize(ctx, model_ref(id)?, quant, context).await
}

pub async fn infer(ctx: &Ctx, args: InferArgs) -> CliResult {
    if !(0.0..=2.0).contains(&args.temperature) {
        return Err(CliError::usage("Temperature must be between 0 and 2"));
    }
    let target = target::current(ctx, &args.target)?.generation()?;
    // Validate the target first. A local workspace lookup may download
    // gigabytes, so it must wait for a valid prompt.
    let mut prompt = args.prompt;
    let input = if target == Target::Local {
        Some(read_prompt(prompt.take()).await?)
    } else {
        None
    };
    let route = Route::resolve(ctx, target, &args.model, &args.download, false).await?;
    let id = route.id().to_owned();
    let prompt = match input {
        Some(s) => s,
        None => read_prompt(prompt).await?,
    };
    let answer = if matches!(&route, Route::Local(ModelRef::Catalog(_), _))
        && local::legacy(&id, &args.download)?
    {
        local::legacy_generate(
            ctx,
            Generation {
                model: id,
                prompt,
                temperature: args.temperature,
                max_tokens: args.max_tokens,
            },
            args.download,
        )
        .await?
    } else {
        let body = json!({
            "messages":[{"role":"user","content":prompt}],
            "temperature":args.temperature,
            "max_tokens":args.max_tokens,
        });
        route
            .run(ctx, Usage::Text, async |connection| {
                connection.complete(&id, body).await
            })
            .await?
    };
    ctx.out.line(&answer.text);
    ctx.out.done(&answer)
}

async fn read_prompt(input: Option<String>) -> CliResult<String> {
    let prompt = match input {
        Some(p) => p,
        None if std::io::stdin().is_terminal() => {
            return Err(CliError::usage(
                "Provide a prompt argument or pipe UTF-8 text to stdin",
            ))
        }
        None => {
            // Tokio waits for blocking tasks on shutdown, even if stdin never closes.
            let (send, receive) = tokio::sync::oneshot::channel();
            std::thread::Builder::new().spawn(move || {
                let mut prompt = Vec::new();
                let result = std::io::stdin().take(4_194_305).read_to_end(&mut prompt);
                let _ = send.send(result.map(|_| prompt));
            })?;
            let bytes = receive.await.map_err(std::io::Error::other)??;
            if bytes.len() > 4_194_304 {
                return Err(CliError::usage("Provide a non-empty prompt up to 4 MiB"));
            }
            String::from_utf8(bytes).map_err(|_| CliError::usage("Provide a UTF-8 prompt"))?
        }
    };
    if prompt.trim().is_empty() || prompt.len() > 4_194_304 {
        return Err(CliError::usage("Provide a non-empty prompt up to 4 MiB"));
    }
    Ok(prompt)
}
