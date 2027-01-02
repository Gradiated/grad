//! Prepare an immutable training bundle once. A compatible adapter is independent
//! of the quantization of its base and can share the catalog weight cache.
use super::*;
use crate::{
    cli::{DownloadArgs, Quantization},
    download,
};
use sha2::{Digest, Sha256};

pub(super) struct Prepared {
    pub path: PathBuf,
    pub quant: &'static str,
    pub adapter: Option<PathBuf>,
    pub base: Option<String>,
}

impl Prepared {
    pub(super) fn estimated_bytes(&self, id: &str, context: u32) -> CliResult<u64> {
        let mut bytes = self.path.metadata()?.len();
        if let Some(adapter) = &self.adapter {
            bytes = bytes.saturating_add(adapter.metadata()?.len());
        }
        Ok(memory::estimate(
            self.base.as_deref().unwrap_or(id),
            bytes,
            context,
        ))
    }
}

pub(super) async fn convert(
    ctx: &Ctx,
    model: &ModelRef,
    opts: &DownloadArgs,
    preference: Quantization,
    binary: &Path,
    alternate_gpu: Option<&str>,
) -> CliResult<Prepared> {
    let id = model.id();
    let (path, expected) = match model {
        ModelRef::Trained { artifact, .. } => {
            (artifact.path.as_path(), Some(artifact.sha256.as_str()))
        }
        ModelRef::Bundle(path) => (Path::new(path), None),
        _ => unreachable!(),
    };
    let cache = root()?.join("bundles");
    fs::create_dir_all(&cache)?;
    let digest = identity(path, expected, &cache).await?;
    let quant = if matches!(preference, Quantization::Q8) {
        "q8_0"
    } else {
        "q4_k_m"
    };

    let dest = cache.join(format!("{digest}-{quant}"));
    let shared = cache.join(format!("{digest}-lora-v1"));
    let mode = download::mode(ctx);
    let lock = assets::acquire(&shared, mode, id).await?;
    let gguf = dest.join("model.gguf");
    if !gguf.is_file() && !shared.is_dir() {
        if opts.max_download_gb.is_some() && !opts.offline {
            return Err(CliError::usage("Preparation may download the converter, runtime and full base weights. Run grad models pull without a cap first, or use --offline with cached weights and cached or installed conversion tools."));
        }
        let converter = assets::converter(mode, id, opts).await?;
        let binary = assets::install(binary, mode, id, opts, alternate_gpu).await?;
        if mode == download::Mode::Json {
            eprintln!(
                "{}",
                json!({"event":"model.preparing","model":id,"version":model.pinned()})
            );
        } else {
            ctx.out.line(format!("Preparing {id} for local inference…"));
        }
        let request = json!({"action":"prepare_bundle","bundle":path,"sha256":digest,"converter":converter,
            "adapter_output":shared,"output":dest,"quant":quant,"offline":opts.offline});
        crate::direct::export_for_inference(ctx, request, &binary.with_file_name("llama-quantize"))
            .await?;
    }
    if shared.is_dir() && !shared.join("adapter.gguf").is_file() {
        return Err(err(format!(
            "Incomplete adapter. Move {} out of the cache and retry.",
            shared.display()
        )));
    }
    drop(lock);
    if shared.is_dir() {
        let base = fs::read_to_string(shared.join("base"))?;
        let quant = match preference {
            Quantization::Q8 => "q8",
            Quantization::Auto
                if assets::variant(&base, "q8")?.1 && !assets::variant(&base, "q4")?.1 =>
            {
                "q8"
            }
            _ => "q4",
        };
        let path = assets::materialize(&base, quant, mode, opts).await?;
        Ok(Prepared {
            path,
            quant,
            base: Some(base),
            adapter: Some(shared.join("adapter.gguf")),
        })
    } else if gguf.is_file() {
        Ok(Prepared {
            path: gguf,
            quant,
            adapter: None,
            base: None,
        })
    } else {
        Err(err("No GGUF produced by the Grad exporter"))
    }
}

// Imported bundles can be several GB. Only trust an unchanged, verified inode.
async fn identity(path: &Path, expected: Option<&str>, cache: &Path) -> CliResult<String> {
    let signature = assets::signature(path)?;
    if let Some(digest) = expected {
        if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(err("Invalid training bundle digest"));
        }
        if fs::read_to_string(cache.join(format!("{digest}.verified")))
            .ok()
            .as_ref()
            == Some(&signature)
        {
            return Ok(digest.into());
        }
    }
    let input = path.to_owned();
    let digest = tokio::task::spawn_blocking(move || -> std::io::Result<String> {
        let mut digest = Sha256::new();
        std::io::copy(&mut fs::File::open(input)?, &mut digest)?;
        Ok(hex::encode(digest.finalize()))
    })
    .await
    .map_err(err)??;
    if expected.is_some_and(|s| s != digest) || signature != assets::signature(path)? {
        return Err(err(
            "Training bundle changed. Restore the original bundle or add it as a new version.",
        ));
    }
    let _ = fs::write(cache.join(format!("{digest}.verified")), signature);
    Ok(digest)
}

/// Only delete derived files. Keep the training run, registration, and shared base weights.
pub async fn cleanup(ctx: &Ctx, artifact: &library::Artifact, apply: bool) -> CliResult {
    let digest = &artifact.sha256;
    if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(err("Invalid training bundle digest"));
    }
    let cache = root()?.join("bundles");
    fs::create_dir_all(&cache)?;
    let adapter = cache.join(format!("{digest}-lora-v1"));
    let _guard = assets::acquire(&adapter, download::mode(ctx), &artifact.id).await?;
    let mut files = vec![];
    let mut locks = vec![];
    let mut bytes = 0u64;
    for (suffix, names) in [
        ("lora-v1", &["adapter.gguf", "base"][..]),
        ("q4_k_m", &["model.gguf"]),
        ("q8_0", &["model.gguf"]),
    ] {
        let dir = cache.join(format!("{digest}-{suffix}"));
        if !dir.is_dir() || dir.is_symlink() {
            continue;
        }
        for name in names {
            let path = dir.join(name);
            if !path.is_file() || path.is_symlink() {
                continue;
            }
            let file = fs::File::open(&path)?;
            bytes += file.metadata()?.len();
            if apply {
                file.try_lock().map_err(|_|CliError::general(
                    "model_busy",
                    "A local worker is using these weights. Check grad ps and stop the worker first.",
                ))?;
                locks.push(file);
            }
            files.push(path);
        }
    }
    if apply {
        for path in &files {
            fs::remove_file(path)?;
        }
        for path in &files {
            let _ = fs::remove_dir(path.parent().unwrap());
        }
    }
    ctx.out.line(format!(
        "{} {} bytes of prepared weights for {}. Original bundle and base model retained.",
        if apply {
            "Removed"
        } else {
            "Preview (repeat with --yes to remove)"
        },
        bytes,
        artifact.id
    ));
    ctx.out
        .done(&json!({"model":artifact.id,"paths":files,"bytes":bytes,"applied":apply}))
}

#[tokio::test]
async fn bundle_verification_rejects_replaced_weights() {
    let cache = tempfile::tempdir().unwrap();
    let bundle = cache.path().join("training.grad.tar.gz");
    fs::write(&bundle, b"first").unwrap();
    let id = identity(&bundle, None, cache.path()).await.unwrap();
    assert_eq!(
        identity(&bundle, Some(&id), cache.path()).await.unwrap(),
        id
    );
    let next = cache.path().join("next");
    fs::write(&next, b"other").unwrap();
    fs::rename(next, &bundle).unwrap();
    assert!(identity(&bundle, Some(&id), cache.path()).await.is_err());
}

/// Stage a workspace artifact separately from user-owned training output.
/// Downloads are content addressed. A clock-based workspace version alone is
/// ambiguous across servers, so local sessions pin the verified digest.
pub async fn fetch(
    ctx: &Ctx,
    client: &grad_sdk::Client,
    artifact: &grad_sdk::Artifact,
    capped: bool,
    pull: bool,
) -> CliResult<library::Artifact> {
    let digest = &artifact.sha256;
    if digest.len() != 64
        || !digest.bytes().all(|b| b.is_ascii_hexdigit())
        || artifact.size_bytes <= 0
    {
        return Err(err("Invalid workspace model metadata"));
    }
    let size = artifact.size_bytes as u64;
    let dir = root()?.join("downloads");
    fs::create_dir_all(&dir)?;
    let path = dir.join(format!("{digest}.grad.tar.gz"));
    let mode = download::mode(ctx);
    let _guard = assets::acquire(&path, mode, &artifact.id).await?;
    // Only the digest-indexed library owns reusable copies. Queued
    // workspace files belong to the run and may be removed independently.
    let id = format!("{}@{digest}", artifact.name);
    let cached = library::list()?
        .into_iter()
        .find(|row| row.id == id && row.size_bytes == size);
    let mut verified = None;
    if let Some(row) = cached {
        if identity(&row.path, Some(digest), &dir).await.is_ok() {
            if !pull {
                return Ok(row);
            }
            verified = Some(row.path);
        }
    }
    let need_download = verified.is_none()
        && (!path.is_file() || identity(&path, Some(digest), &dir).await.is_err());
    if need_download {
        if capped {
            return Err(CliError::usage(
                "Pull this workspace bundle without a download cap first.",
            ));
        }
        let pending = tempfile::tempdir_in(&dir)?;
        let tmp = pending.path().join("model.grad.tar.gz");
        assets::event(mode, "started", &artifact.id, "artifact", 0, size);
        let got = client
            .artifacts()
            .download(&artifact.id, &grad_sdk::DownloadOptions::archive(&tmp))
            .await?;
        if got.sha256 != *digest || got.size_bytes != size {
            return Err(err(
                "Downloaded bundle differs from the selected workspace version",
            ));
        }
        fs::rename(tmp, &path)?;
        assets::event(mode, "completed", &artifact.id, "artifact", size, size);
    }
    let path = verified.unwrap_or(path);
    let id = library::cache(
        &artifact.name,
        &artifact.base_model,
        &json!({
            "artifact":path,"format":artifact.format,"run_id":artifact.run_id,"sha256":digest
        }),
    )?;
    library::resolve(&id)
}
