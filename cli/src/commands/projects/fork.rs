//! Resolve one source, then write the same editable checkout for every backend.
use super::{checkout, data, label, public, repository, resolve, save_new, source, valid, Ctx};
use crate::{
    cli::LibraryPull,
    commands::{deploy, library},
    output::{CliError, CliResult},
};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
};

enum Origin {
    Record,
    Publication { base: String, id: String },
    Workspace { link: Value },
}

impl Origin {
    fn metadata(&self, run: &Value) -> Value {
        let src = &run["source"];
        let cp = &run["checkpoint"];
        let mut parent = json!({
            "parent_id":run["id"], "checkpoint_id":cp["id"], "step":cp["step"],
            "metrics":run["metrics"], "settings":src["settings"], "variant":src["variant"],
            "cursor":src["cursor"], "driver":src["driver"]
        });
        match self {
            Self::Record => parent["resource"] = cp.clone(),
            Self::Publication { base, id } => {
                parent["base_url"] = json!(base);
                parent["publication_id"] = json!(id);
            }
            Self::Workspace { link } => {
                parent["base_url"] = link["base_url"].clone();
                parent["workspace_id"] = link["workspace_id"].clone();
            }
        }
        parent
    }
}

pub async fn fork(ctx: &Ctx, a: LibraryPull, run: Option<String>, step: Option<u32>) -> CliResult {
    if a.name == "." {
        if a.library.source.is_some() {
            return Err(CliError::usage(
                "Run records use the current project. Omit --source.",
            ));
        }
        let name = run.ok_or_else(|| CliError::usage("Use grad fork . --run NAME [--step N]."))?;
        let r = repository::from_record(&name, step)?;
        let origin = format!("run/{}", label(&r["id"]));
        return materialize(ctx, a.out, &origin, r, Origin::Record, step.is_some());
    }
    let url = url::Url::parse(&a.name).ok();
    let from_link = url.is_some();
    if run.is_some() && step.is_none() {
        return Err(CliError::usage(
            "Choose a checkpoint with --step when using --run.",
        ));
    }
    if url.is_none()
        && run.is_none()
        && step.is_none()
        && (a.name.starts_with("openfrontier/")
            || a.name.starts_with("grad/")
            || !a.name.contains('/'))
    {
        return library::pull(ctx, library::Resource::Paper, a);
    }
    if a.library.source.is_some() {
        return Err(CliError::usage("Use --source for a base checkout only."));
    }

    let (r, origin) = if let Some(url) = url {
        let id = url
            .path_segments()
            .and_then(|mut s| s.next_back())
            .unwrap_or_default();
        if !matches!(url.scheme(), "https" | "http") || run.is_some() {
            return Err(CliError::usage("Expected a Grad publication URL."));
        }
        published(ctx, id).await?
    } else {
        project(ctx, &a.name, run.as_deref(), step).await?
    };
    if step.is_some_and(|s| r["checkpoint"]["step"] != s) {
        return Err(CliError::usage("This link does not authorize that step."));
    }
    let name = if from_link { "publication" } else { &a.name };
    materialize(ctx, a.out, name, r, origin, step.is_some() || from_link)
}

async fn published(ctx: &Ctx, id: &str) -> CliResult<(Value, Origin)> {
    if !id.starts_with("pub_") || !valid(id) {
        return Err(CliError::usage("Expected a Grad publication URL."));
    }
    let base = ctx
        .client_sync()?
        .base_url()
        .trim_end_matches('/')
        .to_owned();
    let run = public(ctx, &format!("publications/{id}?source=true")).await?["runs"][0].take();
    Ok((
        run,
        Origin::Publication {
            base,
            id: id.into(),
        },
    ))
}

fn select<'a>(
    runs: &'a [Value],
    name: Option<&str>,
    step: Option<u32>,
) -> CliResult<(&'a Value, &'a Value)> {
    let candidates = if let Some(name) = name {
        std::slice::from_ref(resolve(runs, name)?)
    } else {
        runs
    };
    let mut available = Vec::new();
    let mut selected: Option<(&Value, &Value)> = None;
    for run in candidates {
        for cp in run["checkpoints"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|c| c["can_restore"] != false)
        {
            // Base checkouts use only the source and need no checkpoint identity.
            let Some(step) = step else {
                return Ok((run, cp));
            };
            available.push(label(&cp["step"]));
            if cp["step"] != step {
                continue;
            }
            if let Some((other, state)) = selected {
                if other["id"] != run["id"] {
                    return Err(CliError::usage(
                        "Multiple runs at that step. Specify --run NAME.",
                    ));
                }
                if state["id"] != cp["id"] {
                    return Err(CliError::usage(
                        "Multiple checkpoints at that step. Choose a publication URL.",
                    ));
                }
            }
            selected = Some((run, cp));
        }
    }
    selected.ok_or_else(|| {
        CliError::usage(format!(
            "Checkpoint unavailable. Retained steps: {}",
            available.join(", ")
        ))
    })
}

async fn project(
    ctx: &Ctx,
    target: &str,
    name: Option<&str>,
    step: Option<u32>,
) -> CliResult<(Value, Origin)> {
    let runs = data(ctx, target).await?;
    let (run, cp) = select(&runs, name, step)?;
    if let Some(id) = cp["publication_id"].as_str() {
        return published(ctx, id).await;
    }
    let client = ctx.client().await?;
    let detail = client.project_runs(target, run["id"].as_str()).await?;
    let mut item = detail["data"][0].clone();
    if item["id"] != run["id"] || !item["launch"].is_object() {
        return Err(CliError::usage("Missing source for the selected run."));
    }
    item["source"] = item["launch"].take();
    for key in ["driver", "cursor"] {
        item["source"][key] = cp["metadata"][key].clone();
    }
    item["checkpoint"] = cp.clone();
    let link = json!({
        "base_url":client.base_url().trim_end_matches('/'),
        "workspace_id":client.whoami().await?.workspace_id,
        "project_id":run["project_id"], "name":target
    });
    Ok((item, Origin::Workspace { link }))
}

fn materialize(
    ctx: &Ctx,
    out: Option<PathBuf>,
    origin: &str,
    mut r: Value,
    access: Origin,
    branch: bool,
) -> CliResult {
    let metadata = branch.then(|| access.metadata(&r));
    let src = r["source"].take();
    let name = src["settings"]["name"]
        .as_str()
        .filter(|s| valid(s))
        .unwrap_or("project");
    let dest = out.unwrap_or_else(|| PathBuf::from(name));
    if dest.try_exists()? || dest.is_symlink() {
        return Err(CliError::usage(
            "Destination exists. Choose a new --out directory.",
        ));
    }
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let temp = tempfile::tempdir_in(parent)?;
    let root = temp.path().join("checkout");
    checkout(&root, &src["files"])?;
    let script = src["script"].as_str().unwrap_or("train.py");
    if !script.ends_with(".py") || script.starts_with('-') || src["files"].get(script).is_none() {
        return Err(CliError::usage("The captured entrypoint is unavailable."));
    }
    source(&root, origin, src["revision"].as_str().unwrap_or_default())?;
    if let Origin::Workspace { link: v } = &access {
        save_new(&root.join(".grad/project.json"), v)?;
    }
    if let Some(metadata) = metadata {
        save_new(&root.join(".grad/fork.json"), &metadata)?;
        ctx.out.line(format!(
            "Checkpoint   {} · step {}",
            label(&r["id"]),
            label(&r["checkpoint"]["step"])
        ));
    }
    fs::rename(root, &dest)?;
    let check = if src["driver"].is_string() {
        " --check"
    } else {
        ""
    };
    ctx.out.line(format!("Source       {}\nDataset      {}\nDestination  {}\nReview the code before running it.\n  cd {}\n  grad run {}{check}",label(&src["revision"]),label(&src["settings"]["dataset"]),dest.display(),deploy::shell_quote(&dest.to_string_lossy()),script));
    ctx.out
        .done(&json!({"path":dest,"parent":r["id"],"step":r["checkpoint"]["step"]}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_selection_requires_one_distinct_parent_and_checkpoint() {
        let mut runs = [
            json!({"id":"a","checkpoints":[{"step":2,"id":"x"},{"step":2,"id":"x"}]}),
            json!({"id":"b","checkpoints":[{"step":2,"id":"y"}]}),
        ];
        assert!(select(&runs, None, Some(2)).is_err());
        assert_eq!(select(&runs, Some("a"), Some(2)).unwrap().1["id"], "x");
        runs[0]["checkpoints"][1]["id"] = json!("z");
        assert!(select(&runs, Some("a"), Some(2)).is_err());
        runs[0]["checkpoints"][1]["can_restore"] = json!(false);
        assert_eq!(select(&runs, Some("a"), Some(2)).unwrap().1["id"], "x");
    }

    #[test]
    fn all_origins_agree_on_lineage_and_keep_access_separate() {
        let run = json!({"id":"a","checkpoint":{"step":2,"id":"x"},
            "source":{"cursor":4,"driver":"example","variant":"a","settings":{"steps":5}}});
        let local = Origin::Record.metadata(&run);
        let public = Origin::Publication {
            base: "server".into(),
            id: "pub_a".into(),
        }
        .metadata(&run);
        let private = Origin::Workspace {
            link: json!({"workspace_id":"ws","base_url":"server"}),
        }
        .metadata(&run);
        for parent in [&local, &public, &private] {
            assert_eq!(parent["parent_id"], "a");
            assert_eq!(parent["checkpoint_id"], "x");
            assert_eq!(parent["step"], 2);
            assert_eq!(parent["cursor"], 4);
        }
        assert_eq!(local["resource"], run["checkpoint"]);
        assert!(local["base_url"].is_null());
        assert_eq!(public["publication_id"], "pub_a");
        assert!(public["workspace_id"].is_null());
        assert_eq!(private["workspace_id"], "ws");
        assert!(private["publication_id"].is_null());
    }
}
