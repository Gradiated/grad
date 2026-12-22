//! The only translation between inference commands and the bundled runtime protocol.
use super::{Answer, CliError, CliResult, Ctx, DownloadArgs, Generation};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Serialize)]
#[serde(tag = "operation", rename_all = "lowercase")]
enum Operation {
    Status,
    Infer(Generation),
    Pull { model: String },
    Recommend,
    Remove { model: String, yes: bool },
    Prune { yes: bool },
}

#[derive(Serialize)]
struct Request {
    action: &'static str,
    #[serde(flatten)]
    operation: Operation,
    cache: std::path::PathBuf,
    offline: bool,
    max_download_gb: Option<f64>,
    device: Option<&'static str>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    estimates: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Response<T> {
    Failure { error: String, message: String },
    Success(T),
}

async fn call<T: DeserializeOwned>(
    ctx: &Ctx,
    operation: Operation,
    options: Option<DownloadArgs>,
) -> CliResult<T> {
    let lightweight = matches!(
        operation,
        Operation::Status | Operation::Remove { .. } | Operation::Prune { .. }
    );
    let max_download_gb = options.as_ref().and_then(|d| d.max_download_gb);
    if max_download_gb.is_some_and(|v| !v.is_finite() || v < 0.) {
        return Err(CliError::usage("--max-download-gb must be nonnegative"));
    }
    let estimates = match &operation {
        Operation::Infer(request) => BTreeMap::from([(
            request.model.clone(),
            super::catalog::size(&request.model)?.parameter_billions,
        )]),
        Operation::Recommend => super::catalog::ids()
            .map(|id| Ok((id.to_owned(), super::catalog::size(id)?.parameter_billions)))
            .collect::<CliResult<_>>()?,
        _ => BTreeMap::new(),
    };
    let request = Request {
        action: "inference",
        offline: matches!(operation, Operation::Status) || options.is_some_and(|o| o.offline),
        operation,
        cache: cache_root()?,
        max_download_gb,
        estimates,
        device: lightweight.then_some("cpu"),
    };
    let mode = if lightweight {
        grad_runtime::Runtime::Preview
    } else {
        grad_runtime::Runtime::Standard
    };
    let json = serde_json::to_value(request).map_err(std::io::Error::other)?;
    let result = crate::direct::invoke_runtime(ctx, &json, mode, Some(crate::download::mode(ctx)))
        .await?
        .ok_or_else(|| CliError::general("runtime_output", "Missing inference result"))?;
    match serde_json::from_value(result)
        .map_err(|_| CliError::general("runtime_output", "Unexpected inference runtime response"))?
    {
        Response::Failure { error, message } => Err(CliError::general(&error, message)),
        Response::Success(result) => Ok(result),
    }
}

fn cache_root() -> CliResult<std::path::PathBuf> {
    Ok(crate::local::data_dir()?.join("inference"))
}
pub(super) async fn installed(ctx: &Ctx) -> CliResult<BTreeSet<String>> {
    if !cache_root()?.is_dir() {
        return Ok(BTreeSet::new());
    }
    call(ctx, Operation::Status, None).await
}
pub(super) async fn generate(
    ctx: &Ctx,
    request: Generation,
    download: DownloadArgs,
) -> CliResult<Answer> {
    call(ctx, Operation::Infer(request), Some(download)).await
}

#[derive(Serialize, Deserialize)]
pub(super) struct Report {
    pub summary: String,
    #[serde(flatten)]
    details: BTreeMap<String, serde_json::Value>,
}
pub(super) async fn pull(ctx: &Ctx, model: String, download: DownloadArgs) -> CliResult<Report> {
    call(ctx, Operation::Pull { model }, Some(download)).await
}
pub(super) async fn recommend(ctx: &Ctx) -> CliResult<Report> {
    call(ctx, Operation::Recommend, None).await
}
pub(super) async fn cleanup(ctx: &Ctx, model: Option<String>, yes: bool) -> CliResult<Report> {
    let op = match model {
        Some(model) => Operation::Remove { model, yes },
        None => Operation::Prune { yes },
    };
    call(ctx, op, None).await
}
