//! `grad artifacts`: list, get, download, upload and import.

use std::time::Duration;

use grad_sdk::{
    Artifact, ArtifactFilter, ArtifactHfOptions, ArtifactImport, ArtifactUploadOptions,
    DownloadOptions, WaitOptions,
};

use super::{deploy::shell_quote, page, Ctx};
use crate::cli::{ArtifactsCmd, ImportWaitArgs};
use crate::output::{bytes, thousands, when, CliError, CliResult, Out};

/// `run run_…`, `upload by key_…` or `import hf://owner/name@<commit>`.
fn provenance(a: &Artifact) -> String {
    let p = &a.provenance;
    let detail = match p.source.as_str() {
        "run" => p.run_id.clone(),
        "upload" => p.uploader.as_ref().map(|u| format!("by {}", u)),
        _ => p.uri.clone(),
    };
    match detail {
        Some(d) => format!("{} {}", p.source, d),
        None => p.source.to_string(),
    }
}

fn print_artifact(out: &Out, a: &Artifact) {
    let mut rows = vec![("artifact", a.reference())];
    if a.id != a.reference() {
        rows.push(("id", a.id.clone()));
    }
    rows.extend([
        ("format", a.format.to_string()),
        ("base model", a.base_model.clone()),
        ("recipe", a.recipe_kind.to_string()),
        ("source", provenance(a)),
        (
            "size",
            format!(
                "{} ({} bytes)",
                bytes(a.size_bytes),
                thousands(a.size_bytes)
            ),
        ),
        ("sha256", a.sha256.clone()),
        ("created", when(&a.created_at)),
    ]);
    out.kv(&rows);
}

pub async fn artifacts(ctx: &Ctx, action: ArtifactsCmd) -> CliResult {
    if let ArtifactsCmd::Export {
        reference,
        format,
        output,
        quant,
        push_to,
    } = action
    {
        let temp;
        let mut bundle = std::path::PathBuf::from(&reference);
        if !bundle.is_file() {
            if reference.ends_with(".grad.tar.gz") || bundle.components().count() > 1 {
                return Err(CliError::usage("Local bundle not found"));
            }
            temp = tempfile::tempdir()?;
            bundle = temp.path().join("artifact.grad.tar.gz");
            let opts = DownloadOptions {
                extract_to: None,
                archive_to: Some(bundle.clone()),
                overwrite: false,
                limits: Default::default(),
            };
            ctx.client()
                .await?
                .artifacts()
                .download(&reference, &opts)
                .await?;
        }
        return crate::direct::run(
            ctx,
            serde_json::json!({"action":"export","bundle":bundle,"format":format,"output":output,"quant":quant,"push_to":push_to}),
        ).await;
    }
    let c = ctx.client().await?;
    let out = &ctx.out;
    match action {
        ArtifactsCmd::Export { .. } => unreachable!(),
        ArtifactsCmd::View { reference, open } => {
            crate::commands::ui::view_artifact(ctx, &c, &reference, &open).await
        }
        ArtifactsCmd::List {
            name,
            search,
            page: p,
        } => {
            let res = c
                .artifacts()
                .list(&ArtifactFilter { name, search }, &page(&p))
                .await?;
            out.table(
                &["artifact", "format", "base model", "size", "created"],
                res.data
                    .iter()
                    .map(|a| {
                        vec![
                            a.reference(),
                            a.format.to_string(),
                            a.base_model.clone(),
                            bytes(a.size_bytes),
                            when(&a.created_at),
                        ]
                    })
                    .collect(),
            );
            out.done(&res)
        }
        ArtifactsCmd::Get { reference } => {
            let a = c.artifacts().get(&reference).await?;
            print_artifact(out, &a);
            out.done(&a)
        }
        ArtifactsCmd::Download {
            reference,
            url: true,
            ..
        } => {
            let link = c.artifacts().download_url(&reference).await?;
            out.line(&link.url);
            out.note(format!(
                "Valid until {}; verify sha256 {}",
                link.expires_at, link.sha256
            ));
            out.done(&link)
        }
        ArtifactsCmd::Download {
            reference,
            output,
            archive,
            force,
            ..
        } => {
            if output.is_none() && archive.is_none() {
                return Err(CliError::usage(
                    "pass --output DIR (extracted PEFT directory) and/or --archive FILE",
                ));
            }
            let opts = DownloadOptions {
                extract_to: output.clone(),
                archive_to: archive.clone(),
                overwrite: force,
                limits: Default::default(),
            };
            out.note(format!("Downloading {}", reference));
            let res = c.artifacts().download(&reference, &opts).await?;
            let local_model = if !out.json
                && ctx.workspace
                && crate::local::selected(&ctx.global).unwrap_or(false)
            {
                crate::native::library::list().ok().and_then(|models| {
                    let reference = reference.trim().to_ascii_lowercase();
                    models
                        .into_iter()
                        .filter(|a| a.sha256 == res.sha256 && a.size_bytes > 0)
                        .max_by_key(|a| (a.id == reference, a.name == reference))
                })
            } else {
                None
            };
            if let Some(dir) = &res.directory {
                out.line(format!(
                    "✓ Verified {} ({} bytes, sha256 {}) and extracted it to {} ({} file{} checked against its manifest)",
                    reference,
                    thousands(res.size_bytes as i64),
                    &res.sha256[..12],
                    dir.display(),
                    res.files.len(),
                    if res.files.len() == 1 { "" } else { "s" }
                ));
                let field = |key: &str| {
                    res.manifest
                        .get(key)
                        .and_then(|v| v.as_str())
                        .filter(|v| !v.is_empty())
                };
                let fmt = field("format").unwrap_or("");
                let peft = fmt == "peft_lora"
                    || (fmt.is_empty() && res.files.contains_key("adapter_config.json"));
                if local_model.is_none() && peft && !out.json {
                    let base = field("base_model_repo")
                        .or_else(|| field("base_model_ref"))
                        .or_else(|| field("base_model"))
                        .map(shell_quote)
                        .unwrap_or_else(|| "<base-model>".into());
                    let name = reference.split('@').next().unwrap_or("adapter");
                    let mut lines = vec![format!("vllm serve {base}")];
                    if let Some(rev) = field("base_model_revision") {
                        lines.push(format!("--revision {}", shell_quote(rev)));
                    }
                    lines.push("--enable-lora".into());
                    lines.push(format!("--max-lora-rank {}", vllm_max_lora_rank(dir)));
                    lines.push(format!(
                        "--lora-modules {}={}",
                        shell_quote(name),
                        shell_quote(&dir.to_string_lossy())
                    ));
                    lines.extend(vllm_chat_defaults(&res.manifest));

                    out.line("\nServe it:");
                    out.line(format!("  {}", lines.join(" \\\n    ")));
                }
            }
            if let Some(a) = &res.archive {
                out.line(format!(
                    "✓ Saved verified bundle to {} ({} bytes)",
                    a.display(),
                    thousands(res.size_bytes as i64)
                ));
            }
            if let Some(model) = local_model {
                for line in super::local_model::next(&model) {
                    out.line(line);
                }
            }
            out.done(&res)
        }
        ArtifactsCmd::Upload { path, import } => {
            out.note(format!("Uploading {}", path.display()));
            let job = c
                .artifacts()
                .upload(
                    &path,
                    &ArtifactUploadOptions {
                        base: import.base.clone(),
                        format: Some(import.format.clone()),
                        name: import.name.clone(),
                        idempotency_key: import.idempotency_key.clone(),
                    },
                )
                .await?;
            finish_import(ctx, &c, job, &import.wait).await
        }
        ArtifactsCmd::Import {
            uri,
            import,
            integration,
        } => {
            let job = c
                .artifacts()
                .from_hf(
                    &uri,
                    &ArtifactHfOptions {
                        base: import.base.clone(),
                        format: Some(import.format.clone()),
                        name: import.name.clone(),
                        revision: None,
                        integration,
                        idempotency_key: import.idempotency_key.clone(),
                    },
                )
                .await?;
            finish_import(ctx, &c, job, &import.wait).await
        }
        ArtifactsCmd::ListImports { status, page: p } => {
            let res = c
                .artifacts()
                .list_imports(status.as_deref(), &page(&p))
                .await?;
            out.table(
                &["id", "name", "status", "base model", "artifact", "created"],
                res.data
                    .iter()
                    .map(|j| {
                        vec![
                            j.id.clone(),
                            j.name.clone(),
                            j.status.to_string(),
                            j.base_model.clone(),
                            j.artifact_id.clone().unwrap_or_else(|| "-".into()),
                            when(&j.created_at),
                        ]
                    })
                    .collect(),
            );
            out.done(&res)
        }
        ArtifactsCmd::GetImport { id } => {
            let j = c.artifacts().get_import(&id).await?;
            out.kv(&[
                ("id", j.id.clone()),
                ("name", j.name.clone()),
                ("status", j.status.to_string()),
                ("base model", j.base_model.clone()),
                ("format", j.format.to_string()),
                (
                    "artifact",
                    j.artifact_id.clone().unwrap_or_else(|| "-".into()),
                ),
                ("error", j.error.clone().unwrap_or_else(|| "-".into())),
            ]);
            out.done(&j)
        }
        ArtifactsCmd::WaitImport { id, timeout } => {
            let opts = WaitOptions::default().timeout(Duration::from_secs(timeout));
            let a = c.artifacts().wait_import(&id, &opts).await?;
            out.line(format!("✓ Registered artifact {}", a.reference()));
            print_artifact(out, &a);
            out.done(&a)
        }
    }
}

async fn finish_import(
    ctx: &Ctx,
    c: &grad_sdk::Client,
    job: ArtifactImport,
    wait: &ImportWaitArgs,
) -> CliResult {
    let out = &ctx.out;
    if wait.no_wait {
        out.line(format!(
            "✓ Queued artifact import {} ({})",
            job.id, job.name
        ));
        out.line(format!(
            "  Check it with: grad artifacts get-import {}",
            job.id
        ));
        return out.done(&job);
    }
    out.note(format!("Validating {} ({})", job.name, job.id));
    let opts = WaitOptions::default().timeout(Duration::from_secs(wait.timeout));
    let a = c.artifacts().wait_import(&job.id, &opts).await?;
    out.line(format!("✓ Registered artifact {}", a.reference()));
    print_artifact(out, &a);
    out.done(&a)
}

fn vllm_chat_defaults(manifest: &serde_json::Map<String, serde_json::Value>) -> Option<String> {
    let mut kwargs = serde_json::json!({});
    if manifest.get("thinking").and_then(|v| v.as_str()) == Some("off") {
        kwargs["enable_thinking"] = false.into();
    }
    if manifest.get("preserve_thinking").and_then(|v| v.as_bool()) == Some(true) {
        kwargs["preserve_thinking"] = true.into();
    }
    if let Some(effort) = manifest
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        kwargs["reasoning_effort"] = effort.into();
    }
    if kwargs == serde_json::json!({}) {
        return None;
    }
    Some(format!(
        "--default-chat-template-kwargs {}",
        shell_quote(&kwargs.to_string())
    ))
}

/// The `--max-lora-rank` vLLM needs for the adapter in `dir`: its largest rank
/// (`r`, or a `rank_pattern` override) rounded up to a value vLLM accepts.
/// vLLM's default (16) refuses grad's default rank-32 adapters.
fn vllm_max_lora_rank(dir: &std::path::Path) -> u32 {
    const VLLM_RANKS: [u64; 9] = [1, 8, 16, 32, 64, 128, 256, 320, 512];
    let config: serde_json::Value = std::fs::read(dir.join("adapter_config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();
    let pattern = config["rank_pattern"].as_object().into_iter().flatten();
    let rank = std::iter::once(&config["r"])
        .chain(pattern.map(|(_, r)| r))
        .filter_map(|r| r.as_u64())
        .max()
        .unwrap_or(32);
    VLLM_RANKS.into_iter().find(|&r| r >= rank).unwrap_or(rank) as u32
}

#[cfg(test)]
mod tests {
    use super::{vllm_chat_defaults, vllm_max_lora_rank};

    #[test]
    fn chat_defaults_only_include_explicit_overrides() {
        for thinking in ["auto", "on"] {
            let manifest = serde_json::json!({
                "thinking": thinking, "preserve_thinking": false, "reasoning_effort": null
            });
            assert_eq!(vllm_chat_defaults(manifest.as_object().unwrap()), None);
        }

        let manifest = serde_json::json!({
            "thinking": "on", "preserve_thinking": true, "reasoning_effort": "low"
        });
        assert_eq!(
            vllm_chat_defaults(manifest.as_object().unwrap()).unwrap(),
            r#"--default-chat-template-kwargs '{"preserve_thinking":true,"reasoning_effort":"low"}'"#
        );
    }

    #[test]
    fn max_lora_rank_is_the_adapters_rank_rounded_up_to_one_vllm_accepts() {
        let dir = std::env::temp_dir().join(format!("grad-rank-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rank = |config: &str| {
            std::fs::write(dir.join("adapter_config.json"), config).unwrap();
            vllm_max_lora_rank(&dir)
        };
        assert_eq!(rank(r#"{"r": 32}"#), 32);
        assert_eq!(rank(r#"{"r": 24}"#), 32);
        assert_eq!(rank(r#"{"r": 4}"#), 8);
        assert_eq!(rank(r#"{"r": 16, "rank_pattern": {"q_proj": 128}}"#), 128);
        assert_eq!(rank("not json"), 32);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(vllm_max_lora_rank(&dir), 32);
    }
}
