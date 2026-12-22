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
        _ => BTreeMap::new(),
    };
    let request = Request {
        action: "inference",
        offline: matches!(operation, Operation::Status) || options.is_some_and(|o| o.offline),
        operation,
        cache: cache_root()?,
        max_download_gb,
        estimates,
    };
    let mode = if lightweight {
        grad_runtime::Runtime::Cache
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
    if legacy(&request.model, &download)? {
        return call(ctx, Operation::Infer(request), Some(download)).await;
    }
    let spec = crate::native::assets::prepare(
        ctx,
        &request.model,
        &download,
        crate::native::assets::Usage::Text,
    )
    .await?;
    crate::native::load(spec, None, None).await?;
    let payload = serde_json::json!({"model":request.model,"messages":[{"role":"user","content":request.prompt}],"temperature":request.temperature,"max_tokens":request.max_tokens,"stream":false});
    let result =
        super::sessions::complete(crate::native::client()?, crate::native::BASE, None, payload)
            .await?;
    let first = &result["choices"][0];
    Ok(Answer {
        model: request.model,
        target: super::Target::Local,
        text: first["message"]["content"]
            .as_str()
            .ok_or_else(|| CliError::general("generation", "Missing chat response"))?
            .into(),
        usage: result["usage"].clone(),
        finish_reason: first["finish_reason"].as_str().map(str::to_owned),
    })
}

#[derive(Serialize, Deserialize)]
pub(super) struct Report {
    pub summary: String,
    #[serde(flatten)]
    details: BTreeMap<String, serde_json::Value>,
}
pub(super) async fn pull(ctx: &Ctx, model: String, download: DownloadArgs) -> CliResult<Report> {
    if legacy(&model, &download)? {
        return call(ctx, Operation::Pull { model }, Some(download)).await;
    }
    let spec =
        crate::native::assets::prepare(ctx, &model, &download, crate::native::assets::Usage::Text)
            .await?;
    let summary = format!(
        "{} ({}) ready at {}",
        spec.model,
        spec.quant,
        spec.path.display()
    );
    Ok(Report {
        summary,
        details: BTreeMap::from([
            ("model".into(), spec.model.into()),
            ("path".into(), spec.path.display().to_string().into()),
            ("quantization".into(), spec.quant.into()),
        ]),
    })
}
pub(super) async fn recommend(_ctx: &Ctx) -> CliResult<Report> {
    use crate::native::assets;
    let available = assets::memory();
    let mut rows = Vec::new();
    let mut lines = vec!["Estimated memory including an 8192-token context".to_string()];
    for id in super::catalog::ids() {
        let (q, bytes) = assets::recommendation(id, available)?;
        let fits = (available > 0).then_some(bytes <= available.saturating_mul(9) / 10);
        let label = match fits {
            Some(true) => "fits",
            Some(false) => "too large",
            None => "unknown",
        };
        lines.push(format!("{id}  {q}  {:.1} GB  {label}", bytes as f64 / 1e9));
        rows.push(
            serde_json::json!({"model":id,"estimated_bytes":bytes,"fits":fits,"quantization":q}),
        );
    }
    Ok(Report {
        summary: lines.join("\n"),
        details: BTreeMap::from([
            ("memory_bytes".into(), available.into()),
            ("models".into(), rows.into()),
            (
                "device".into(),
                if cfg!(target_os = "macos") {
                    "metal"
                } else {
                    "cpu"
                }
                .into(),
            ),
        ]),
    })
}
pub(super) async fn cleanup(ctx: &Ctx, model: Option<String>, yes: bool) -> CliResult<Report> {
    let root = cache_root()?;
    let legacy = model
        .as_ref()
        .map_or_else(|| root.is_dir(), |id| root.join(id).is_dir());
    let report = if legacy {
        let op = match &model {
            Some(id) => Operation::Remove {
                model: id.clone(),
                yes,
            },
            None => Operation::Prune { yes },
        };
        Some(call::<Report>(ctx, op, None).await?)
    } else {
        None
    };
    let paths = crate::native::assets::cleanup(model.as_deref(), yes)?;
    let Some(mut report) = report else {
        return Ok(Report {
            summary: format!(
                "{} {} local files",
                if yes {
                    "Removed"
                } else {
                    "Preview (repeat with --yes to remove)"
                },
                paths.len()
            ),
            details: BTreeMap::from([
                ("paths".into(), serde_json::json!(paths)),
                ("applied".into(), yes.into()),
            ]),
        });
    };
    if let Some(existing) = report
        .details
        .get_mut("paths")
        .and_then(|v| v.as_array_mut())
    {
        existing.extend(paths.iter().map(|p| serde_json::json!(p)));
    }
    if !paths.is_empty() {
        report
            .summary
            .push_str(&format!(" and {} native files", paths.len()))
    }
    Ok(report)
}

fn legacy(model: &str, opts: &DownloadArgs) -> CliResult<bool> {
    if !super::catalog::ids().any(|id| id == model)
        || opts.context.is_some()
        || matches!(
            opts.quantization,
            Some(crate::cli::Quantization::Q4 | crate::cli::Quantization::Q8)
        )
    {
        return Ok(false);
    }
    Ok(!crate::native::assets::supported()
        || (opts.offline
            && !crate::native::assets::cached(model)
            && cache_root()?.join(model).join("current.json").is_file()))
}
