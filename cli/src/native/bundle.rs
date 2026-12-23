//! Grad's existing exporter validates the artifact and merges PEFT adapters against
//! the exact base revision. Only a completed GGUF enters the serving cache.
use super::*;
use crate::{
    cli::{DownloadArgs, Quantization},
    download,
};
use sha2::{Digest, Sha256};

fn supported() -> bool {
    std::env::var_os("PATH").is_some_and(|path| {
        std::env::split_paths(&path).any(|p| p.join("convert_hf_to_gguf.py").is_file())
    })
}

pub(super) async fn convert(
    ctx: &Ctx,
    id: &str,
    opts: &DownloadArgs,
    preference: Quantization,
    binary: &Path,
) -> CliResult<(PathBuf, &'static str)> {
    let quant = match preference {
        Quantization::Q8 => "q8_0",
        _ => "q4_k_m",
    };
    let path = PathBuf::from(id);
    let digest = tokio::task::spawn_blocking(move || -> std::io::Result<String> {
        let mut digest = Sha256::new();
        std::io::copy(&mut fs::File::open(path)?, &mut digest)?;
        Ok(hex::encode(digest.finalize()))
    })
    .await
    .map_err(err)??;
    let cache = root()?.join("bundles");
    fs::create_dir_all(&cache)?;
    let dest = cache.join(format!("{digest}-{quant}"));
    let gguf = dest.join("model.gguf");
    if !gguf.is_file() {
        if !supported() {
            return Err(CliError::usage(
                "Install convert_hf_to_gguf.py on PATH to convert this Grad bundle.",
            ));
        }
        if opts.max_download_gb.is_some() && !opts.offline {
            return Err(CliError::usage("Bundle conversion may load the original base weights. Use --offline with cached training weights to prohibit downloads."));
        }
        let _lock = assets::acquire(&dest, download::mode(ctx), id).await?;
        if !gguf.is_file() {
            assets::install(binary, download::mode(ctx), id, opts).await?;
            let quantizer = binary.with_file_name("llama-quantize");
            let request = json!({"action":"export","bundle":id,"format":"gguf","output":dest,"quant":quant,"offline":opts.offline});
            crate::direct::export_for_inference(ctx, request, &quantizer).await?;
            if !gguf.is_file() {
                return Err(err("No GGUF produced by the Grad exporter"));
            }
        }
    }
    Ok((gguf, quant))
}
