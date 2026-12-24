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
pub(super) async fn legacy_generate(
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
pub(super) async fn pull(
    ctx: &Ctx,
    source: crate::native::ModelRef,
    download: DownloadArgs,
) -> CliResult<Report> {
    let model = source.id().to_owned();
    if matches!(source, crate::native::ModelRef::Catalog(_)) && legacy(&model, &download)? {
        return call(ctx, Operation::Pull { model }, Some(download)).await;
    }
    let spec = crate::native::prepare(ctx, &source, &download, crate::native::Usage::Pull).await?;
    let summary = if let Some(adapter) = &spec.adapter {
        format!(
            "{} ({}) ready with adapter {} on {}",
            spec.model,
            spec.quant,
            adapter.display(),
            spec.base.as_deref().unwrap_or_default()
        )
    } else {
        format!(
            "{} ({}) ready at {}",
            spec.model,
            spec.quant,
            spec.path.display()
        )
    };
    Ok(Report {
        summary,
        details: BTreeMap::from([
            ("model".into(), spec.model.into()),
            ("version".into(), spec.version.into()),
            ("adapter_path".into(), serde_json::json!(spec.adapter)),
            ("base_model".into(), spec.base.into()),
            ("engine".into(), serde_json::json!(spec.execution.engine())),
            ("path".into(), spec.path.display().to_string().into()),
            ("quantization".into(), spec.quant.into()),
        ]),
    })
}
pub(super) async fn recommend(_ctx: &Ctx) -> CliResult<Report> {
    let state = crate::native::snapshot().await;
    let available = state.available;
    let mut rows = Vec::new();
    let mut lines =
        vec!["Estimated memory including context (8192 tokens unless already loaded)".to_string()];
    for id in super::catalog::ids() {
        let plan = state.recommend(id, crate::native::Usage::Text, &DownloadArgs::default())?;
        let (q, bytes, fits) = (plan.quant, plan.bytes, plan.fits);
        let label = match fits {
            Some(true) => "fits",
            Some(false) => "too large",
            None => "unknown",
        };
        lines.push(format!(
            "{id}  {q}  {:.1} GB  {label}  {} ({})",
            bytes as f64 / 1e9,
            plan.execution.engine(),
            plan.execution.device()
        ));
        rows.push(
            serde_json::json!({"model":id,"engine":plan.execution.engine(),"profile":plan.execution,"device":plan.execution.device(),"estimated_bytes":bytes,"context":plan.context,"fits":fits,"quantization":q}),
        );
    }
    Ok(Report {
        summary: lines.join("\n"),
        details: BTreeMap::from([
            ("memory_bytes".into(), available.into()),
            (
                "hardware".into(),
                serde_json::json!(&*crate::native::HARDWARE),
            ),
            ("models".into(), rows.into()),
            (
                "device".into(),
                if cfg!(target_os = "macos") && !crate::native::HARDWARE.virtual_mac() {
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

pub(super) fn legacy(model: &str, opts: &DownloadArgs) -> CliResult<bool> {
    if !super::catalog::ids().any(|id| id == model)
        || opts.engine.is_some()
        || opts.device.is_some()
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
