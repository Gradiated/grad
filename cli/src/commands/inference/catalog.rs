//! Join runtime releases to the planner's existing model metadata.
use super::{local, CliError, CliResult, Ctx, Target};
use serde::Deserialize;
use std::{collections::BTreeMap, sync::LazyLock};

#[derive(Deserialize)]
struct Release {
    cloud_context: u64,
}
static RELEASES: LazyLock<BTreeMap<String, Release>> = LazyLock::new(|| {
    serde_json::from_str::<BTreeMap<String, Release>>(grad_runtime::INFERENCE_CATALOG)
        .expect("bundled inference catalog")
        .into_iter()
        .map(|(repo, spec)| (repo.to_ascii_lowercase(), spec))
        .collect()
});

pub(super) fn ids() -> impl Iterator<Item = &'static str> {
    RELEASES.keys().map(String::as_str)
}
pub(super) fn size(id: &str) -> CliResult<grad_core::ModelSize> {
    grad_core::model_size(id).ok_or_else(|| CliError::general("catalog", "Missing model size"))
}
pub(super) fn canonical(id: &str) -> CliResult<String> {
    let id = id.trim().to_ascii_lowercase();
    if !RELEASES.contains_key(&id) {
        return Err(CliError::general(
            "unknown_model",
            format!("Unsupported inference model '{id}'"),
        )
        .hint("Run grad models list --local"));
    }
    Ok(id)
}

fn show_library(ctx: &Ctx, artifacts: &[crate::native::library::Artifact]) {
    if ctx.out.json || artifacts.is_empty() {
        return;
    }
    let mut groups = BTreeMap::new();
    for a in artifacts {
        let (chosen, count) = groups.entry(&a.name).or_insert((a, 0));
        *count += 1;
        if a.selected {
            *chosen = a;
        }
    }
    ctx.out.line("\nTrained models");
    for (name, (a, count)) in groups {
        let version = a.id.split_once('@').map(|(_, v)| v).unwrap_or(&a.id);
        let short = if version.len() == 64 && version.bytes().all(|b| b.is_ascii_hexdigit()) {
            &version[..10]
        } else {
            version
        };
        let status = if a.size_bytes == 0 {
            "missing"
        } else if a.selected {
            "selected"
        } else {
            "no selection"
        };
        let label = if count == 1 { "version" } else { "versions" };
        ctx.out.line(format!(
            "{name}  {}  {count} {label}  {short} · {status}",
            a.base_model
        ));
    }
    ctx.out
        .line("Full version IDs: grad models search NAME --local");
}

pub(super) async fn inspect(
    ctx: &Ctx,
    target: Target,
    id: Option<String>,
    query: Option<String>,
    recipe: Option<String>,
) -> CliResult {
    if target == Target::Local {
        if let Some(raw) = id.as_deref().filter(|s| !s.contains('/')) {
            let a = crate::native::library::resolve(raw)?;
            ctx.out.line(format!(
                "{}  {}  {}  {} bytes",
                a.id, a.format, a.base_model, a.size_bytes
            ));
            return ctx.out.done(&a);
        }
    }
    if target == Target::Cloud {
        if let Some(raw) = id.as_deref().filter(|s| !s.contains('/')) {
            let config = grad_sdk::ConfigFile::load(&super::auth::config_path()?)?;
            let (_, client) = super::cloud::access(ctx, &config)?;
            return ctx
                .out
                .done(&super::workspace::show(ctx, &client, raw).await?);
        }
    }
    let id = id.as_deref().map(canonical).transpose()?;
    let recipe = recipe
        .map(|r| {
            grad_sdk::recipes::parse_kind(&r)
                .ok_or_else(|| CliError::usage(format!("Unknown recipe '{r}'")))
        })
        .transpose()?;
    let installed = if target == Target::Local {
        Some(local::installed(ctx).await?)
    } else {
        None
    };
    let mut rows = Vec::new();
    for m in grad_core::models(false) {
        let Some(name) = m["id"].as_str() else {
            continue;
        };
        let Some(release) = RELEASES.get(name) else {
            continue;
        };
        if id.as_ref().is_some_and(|s| s != name)
            || query
                .as_ref()
                .is_some_and(|q| !name.contains(&q.to_ascii_lowercase()))
            || recipe.as_ref().is_some_and(|r| {
                !m["recipes"]
                    .as_array()
                    .is_some_and(|v| v.contains(&serde_json::json!(r)))
            })
        {
            continue;
        }
        let limit = if target == Target::Cloud {
            release.cloud_context
        } else {
            m["max_context_tokens"].as_u64().unwrap_or_default()
        };
        let cached = installed
            .as_ref()
            .map(|ids| ids.contains(name) || crate::native::assets::cached(name));
        let suffix = if cached == Some(true) { "  cached" } else { "" };
        ctx.out.line(format!(
            "{name}  {}  context {limit}{suffix}",
            target.name()
        ));
        rows.push(serde_json::json!({
            "id":name,"target":target,"max_context_tokens":limit,"cached_locally":cached,
            "operations":if target==Target::Local{vec!["infer","chat","serve","launch"]}else{vec!["infer","chat","launch"]},"streaming":true,
            "quantizations":(target==Target::Local).then(||crate::native::assets::variants(name)),"modalities":["text"],
            "estimated_weights_gb":size(name)?.weights_gb
        }));
    }
    if target == Target::Local && id.is_none() && recipe.is_none() {
        let artifacts = crate::native::library::list()?;
        if query.is_none() {
            show_library(ctx, &artifacts);
        }
        for a in artifacts {
            if query
                .as_ref()
                .is_some_and(|q| !a.id.contains(&q.to_ascii_lowercase()))
            {
                continue;
            }
            let status = if a.size_bytes == 0 {
                "missing"
            } else if a.selected {
                "selected"
            } else {
                ""
            };
            if query.is_some() {
                ctx.out.line(format!(
                    "{}  {}  {}  {status}",
                    a.id, a.format, a.base_model
                ));
            }
            let mut item = serde_json::to_value(&a).map_err(crate::native::err)?;
            item["target"] = "local".into();
            item["cached_locally"] = (a.size_bytes > 0).into();
            rows.push(item);
        }
    }
    if id.is_some() {
        ctx.out.done(
            rows.first()
                .ok_or_else(|| CliError::usage("No matching model"))?,
        )
    } else {
        ctx.out.done(&rows)
    }
}

// Keep the training catalog's existing fields and order. The extra rows
// describe validated text artifacts, never deployment aliases or manifests.
pub(in crate::commands) async fn saved(
    ctx: &Ctx,
    c: &grad_sdk::Client,
    rows: &mut Vec<serde_json::Value>,
) -> CliResult {
    let standalone = crate::local::selected(&ctx.global)?;
    let workspace = crate::direct::tracking::workspace(c);
    if !standalone && workspace.is_none() {
        return Ok(());
    }
    let local = match crate::native::library::list() {
        Ok(local) => local,
        Err(e) if standalone => return Err(e),
        Err(_) => {
            ctx.out
                .warn("Could not check which workspace models are cached locally.");
            Vec::new()
        }
    };
    if standalone {
        show_library(ctx, &local);
        for a in local {
            rows.push(serde_json::json!({"id":a.id,"base_model":a.base_model,"format":a.format,"sha256":a.sha256,"cached_locally":a.size_bytes>0,"target":"local"}));
        }
    } else {
        let versions = match c.artifacts().list_all(&Default::default()).await {
            Ok(versions) => versions,
            Err(e) if e.status() == 403 => return Ok(()),
            Err(_) => {
                ctx.out
                    .warn("Could not list saved models. Use grad artifacts list to retry.");
                return Ok(());
            }
        };
        for a in versions {
            if Some(&a.workspace_id) != workspace.as_ref()
                || !matches!(
                    a.format,
                    grad_sdk::ArtifactFormat::PeftLora
                        | grad_sdk::ArtifactFormat::MergedSafetensors
                )
            {
                continue;
            }
            let cached = local
                .iter()
                .any(|b| b.sha256 == a.sha256 && b.size_bytes > 0);
            let suffix = if cached { " · cached" } else { "" };
            ctx.out
                .line(format!("{}  {}  workspace{suffix}", a.id, a.base_model));
            rows.push(serde_json::json!({"id":a.id,"base_model":a.base_model,"format":a.format,"sha256":a.sha256,"cached_locally":cached,"workspace_id":a.workspace_id,"run_id":a.run_id}));
        }
    }
    Ok(())
}

#[test]
fn every_release_has_planner_metadata() {
    let models = grad_core::models(false);
    for id in ids() {
        assert!(size(id).unwrap().parameter_billions > 0.);
        assert!(models.iter().any(|m| m["id"] == id));
    }
}
