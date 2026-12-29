//! Release-pinned assets. Downloads are resumable, published only after verification.
use super::*;
use crate::{cli::DownloadArgs, download::Mode};
mod cache;
pub(super) mod gpu;
pub(super) mod mlx;
use cache::fetch;
pub(super) use cache::{acquire, event, signature};
use std::{collections::BTreeMap, fs, sync::LazyLock};

#[derive(Deserialize)]
struct Catalog {
    engines: BTreeMap<String, Asset>,
    models: BTreeMap<String, BTreeMap<String, Asset>>,
}
#[derive(Clone, Deserialize)]
struct Asset {
    url: String,
    bytes: u64,
    sha256: String,
}
static RELEASES: LazyLock<Catalog> = LazyLock::new(|| {
    serde_json::from_str(include_str!("releases.json")).expect("native release metadata")
});

fn platform(os: &str, arch: &str) -> Option<&'static str> {
    match (os, arch) {
        ("macos", "aarch64") => Some("macos-arm64"),
        ("linux", "x86_64") => Some("ubuntu-x64"),
        ("linux", "aarch64") => Some("ubuntu-arm64"),
        _ => None,
    }
}
pub fn supported() -> bool {
    cfg!(unix)
        && (std::env::var_os("GRAD_LLAMA_SERVER").is_some()
            || platform(std::env::consts::OS, std::env::consts::ARCH).is_some())
}
#[cfg(unix)]
fn matches_cached_binary(binary: &Path, cached: &Path) -> bool {
    if binary == cached {
        return true;
    }
    // Resolve the executable itself (it can be a symlink). If a live worker
    // outlasted its cache entry, resolve the longest surviving prefix.
    for prefix in cached.ancestors() {
        match prefix.canonicalize() {
            Ok(path) => return path.join(cached.strip_prefix(prefix).unwrap()) == binary,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return false,
        }
    }
    false
}

#[cfg(unix)]
pub(super) fn managed_runtime(spec: &Spec) -> Option<String> {
    // Distinguish a custom server from an older manager that omitted the
    // runtime for every LlamaCpp worker. Never expose a user-supplied path.
    match spec.execution {
        Execution::LlamaCpp => {
            let key = engine_key(&spec.binary).filter(|key| {
                spec.managed
                    || engine_path(&RELEASES.engines[*key])
                        .is_ok_and(|path| matches_cached_binary(&spec.binary, &path))
            });
            Some(key.unwrap_or("custom").to_owned())
        }
        Execution::CompactCpu if spec.managed => engine_key(&spec.binary).map(str::to_owned),
        _ => None,
    }
}

fn select_engine(
    execution: Execution,
    offline: bool,
    active: Option<&str>,
    runtime: Option<&str>,
    supports_sm103: bool,
) -> CliResult<&'static Asset> {
    // Pre-upgrade managers understand portable CUDA but cannot place an
    // SM 10.3 executable, even when it is already in the cache.
    let runtime = match runtime {
        Some("cuda-sm103-x64") if !supports_sm103 => Some("cuda-x64"),
        other => other,
    };
    let active = active.filter(|key| supports_sm103 || *key != "cuda-sm103-x64");
    let platform = platform(std::env::consts::OS, std::env::consts::ARCH).ok_or_else(|| {
        CliError::usage("No native runtime for this platform. Set GRAD_LLAMA_SERVER to an installed llama-server.")
    })?;
    let cpu = &RELEASES.engines[platform];
    let cached = |asset: &Asset| engine_path(asset).map(|p| p.is_file());
    // A warm CPU profile can outlive a change in GPU visibility. Resolve
    // its original build through our own release pins, never a supplied path.
    if execution == Execution::CompactCpu {
        if let Some(active) = active.and_then(|key| RELEASES.engines.get(key)) {
            return Ok(active);
        }
    }
    // Older managers omit the runtime key. A compact profile should
    // never initiate a GPU runtime download just to execute on the CPU.
    let cached_only = offline || execution == Execution::CompactCpu;
    if matches!(execution, Execution::LlamaCpp | Execution::CompactCpu) {
        if let Some(key) = runtime {
            // Reuse a live worker started offline on the portable CUDA build.
            if let Some(active) = active.filter(|build| gpu::compatible(build, runtime)) {
                return Ok(&RELEASES.engines[active]);
            }
            let gpu = &RELEASES.engines[key];
            if !cached_only || cached(gpu)? {
                return Ok(gpu);
            }
            // Offline upgrades keep using the previously installed CUDA runtime.
            if key == "cuda-sm103-x64" && cached(&RELEASES.engines["cuda-x64"])? {
                return Ok(&RELEASES.engines["cuda-x64"]);
            }
        }
    }
    // The planner forces CPU mode for an offline, non-preferred build.
    if let Some(arch) = platform.strip_prefix("ubuntu-") {
        if cached_only && !cached(cpu)? {
            for backend in ["cuda", "vulkan", "cuda-sm103"] {
                if backend == "cuda-sm103" && !supports_sm103 {
                    continue;
                }
                let Some(fallback) = RELEASES.engines.get(&format!("{backend}-{arch}")) else {
                    continue;
                };
                if cached(fallback)? {
                    return Ok(fallback);
                }
            }
        }
    }
    Ok(cpu)
}
#[cfg(unix)]
#[test]
fn linked_cache_matches_a_running_binary_even_after_eviction() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("sha");
    fs::create_dir(&dir).unwrap();
    let alias = temp.path().join("linked-data");
    std::os::unix::fs::symlink(temp.path(), &alias).unwrap();
    let cached = dir.join("llama-server");
    let linked = alias.join("sha/llama-server");
    let versioned = dir.join("llama-server-b123");
    fs::write(&versioned, []).unwrap();
    std::os::unix::fs::symlink("llama-server-b123", &cached).unwrap();
    assert!(matches_cached_binary(
        &versioned.canonicalize().unwrap(),
        &linked
    ));

    fs::remove_file(&cached).unwrap();
    fs::rename(versioned, &cached).unwrap();
    let binary = cached.canonicalize().unwrap();
    assert!(matches_cached_binary(&binary, &linked));
    fs::remove_file(cached).unwrap();
    assert!(matches_cached_binary(&binary, &linked));
    fs::remove_dir(dir).unwrap();
    assert!(matches_cached_binary(&binary, &linked));
    assert!(!matches_cached_binary(
        &binary,
        &alias.join("other/llama-server")
    ));
    assert!(!matches_cached_binary(&binary, &alias.join("sha/other")));
}

#[cfg(unix)]
#[test]
fn warm_compact_profile_keeps_its_managed_runtime() {
    if platform(std::env::consts::OS, std::env::consts::ARCH).is_none() {
        return;
    }
    let b300 = Some("cuda-sm103-x64");
    for offline in [true, false] {
        let asset =
            select_engine(Execution::LlamaCpp, offline, Some("cuda-x64"), b300, true).unwrap();
        assert_eq!(asset.sha256, RELEASES.engines["cuda-x64"].sha256);
    }
    for key in ["cuda-x64", "cuda-sm103-x64", "vulkan-x64"] {
        let asset = select_engine(Execution::LlamaCpp, true, Some(key), Some(key), true).unwrap();
        assert_eq!(asset.sha256, RELEASES.engines[key].sha256);
    }
    for active in [None, Some("custom"), Some("cuda-sm103-x64")] {
        let legacy = select_engine(Execution::LlamaCpp, false, active, b300, false).unwrap();
        assert_eq!(legacy.sha256, RELEASES.engines["cuda-x64"].sha256);
        let fresh = select_engine(Execution::LlamaCpp, false, active, b300, true).unwrap();
        assert_eq!(fresh.sha256, RELEASES.engines["cuda-sm103-x64"].sha256);
    }
    let dir = tempfile::tempdir().unwrap();
    for key in ["ubuntu-x64", "cuda-x64", "cuda-sm103-x64", "vulkan-x64"] {
        let mut spec = gpu::test_spec(dir.path(), key, "");
        assert_eq!(managed_runtime(&spec).as_deref(), Some(key));
        spec.execution = Execution::CompactCpu;
        let active = managed_runtime(&spec);
        for offline in [true, false] {
            let asset = select_engine(
                spec.execution,
                offline,
                active.as_deref(),
                gpu::runtime(),
                true,
            )
            .unwrap();
            assert_eq!(asset.sha256, RELEASES.engines[key].sha256);
        }
        spec.managed = false;
        assert!(managed_runtime(&spec).is_none());
        spec.execution = Execution::LlamaCpp;
        assert_eq!(managed_runtime(&spec).as_deref(), Some("custom"));
        spec.binary = root()
            .unwrap()
            .join(&RELEASES.engines[key].sha256)
            .join("llama-server");
        assert_eq!(managed_runtime(&spec).as_deref(), Some(key));
    }
}

fn weights() -> CliResult<PathBuf> {
    Ok(root()?.join("weights"))
}
fn file(asset: &Asset) -> CliResult<PathBuf> {
    Ok(weights()?.join(format!("{}.gguf", asset.sha256)))
}
impl Asset {
    fn archive(&self) -> CliResult<PathBuf> {
        Ok(root()?.join(format!("{}.tgz", self.sha256)))
    }

    async fn archived(&self) -> bool {
        let Ok(path) = self.archive() else {
            return false;
        };
        cache::cached_verified(self, &path).await.unwrap_or(false)
    }

    fn cached(&self) -> bool {
        file(self).is_ok_and(|p| p.metadata().is_ok_and(|m| m.len() == self.bytes))
    }
}
impl Execution {
    pub(super) fn variant(self, id: &str, quant: &str) -> CliResult<(u64, bool)> {
        match self {
            Self::Mlx => mlx::variant(id, quant),
            _ => variant(id, quant),
        }
    }
}

pub fn cached(id: &str) -> bool {
    gguf_cached(id) || mlx::installed(id)
}
pub(super) fn gguf_cached(id: &str) -> bool {
    RELEASES
        .models
        .get(id)
        .is_some_and(|v| v.values().any(Asset::cached))
}
pub fn variants(id: &str) -> Value {
    let Some(variants) = RELEASES.models.get(id) else {
        return Value::Null;
    };
    let mut result = json!({});
    for (q, a) in variants {
        result[q] = json!({"bytes":a.bytes,"cached":a.cached()});
        if let Ok((bytes, cached)) = mlx::variant(id, q) {
            result[q]["mlx"] = json!({"bytes":bytes,"cached":cached});
        }
    }
    result
}
fn engine_path(asset: &Asset) -> CliResult<PathBuf> {
    Ok(root()?.join(&asset.sha256).join("llama-server"))
}

fn cuda_libraries(key: &str) -> Option<&'static Asset> {
    key.strip_prefix("cuda-")
        .map(|arch| &RELEASES.engines[&format!("cudart-{arch}")])
}

impl plan::Settings {
    pub(super) async fn active_runtime(
        &self,
        offline: bool,
        mode: Mode,
        id: &str,
        cpu_fits: bool,
        visible: Option<&str>,
        supports_sm103: bool,
    ) -> CliResult<Option<&str>> {
        let Some(key) = self.managed_runtime.as_deref() else {
            return Ok(None);
        };
        // Waiting for an installer only helps if this request can use its build.
        if self.execution == Execution::LlamaCpp && !gpu::compatible(key, visible) {
            return Ok(None);
        }
        if self.in_use {
            return Ok(Some(key));
        }
        let Some(active) = RELEASES.engines.get(key) else {
            return Ok(None);
        };
        let installed = |asset: &Asset| engine_path(asset).is_ok_and(|path| path.is_file());
        if installed(active) {
            return Ok(Some(key));
        }
        if !offline {
            return Ok(None);
        }
        // Only switch to CPU when the host can take the full model. Another
        // compatible GPU build can still offload the weights.
        let fallback = select_engine(self.execution, true, None, visible, supports_sm103)?;
        let fallback_path = engine_path(fallback)?;
        if fallback_path.is_file()
            && (cpu_fits
                || engine_key(&fallback_path).is_some_and(|key| gpu::compatible(key, visible)))
        {
            return Ok(None);
        }
        // An installer removes archives as it publishes the executable. Only
        // wait for it when we cannot restore another build independently.
        let archive = active.archive()?;
        let _guard = match cache::lock(&archive) {
            Err(error) if error.code == "model_busy" => {
                if cpu_fits && fallback.sha256 != active.sha256 && fallback.archived().await {
                    return Ok(None);
                }
                acquire(&archive, mode, id).await?
            }
            result => result?,
        };
        if installed(active) {
            return Ok(Some(key));
        }
        if !active.archived().await {
            return Ok(None);
        }
        if let Some(libs) = cuda_libraries(key) {
            if !libs.archived().await {
                return Ok(None);
            }
        }
        Ok(Some(key))
    }
}

pub(super) fn preferred_binary() -> CliResult<PathBuf> {
    Ok(binary(Execution::LlamaCpp, false, None, true)?.0)
}

pub(super) fn binary(
    execution: Execution,
    offline: bool,
    active: Option<&str>,
    supports_sm103: bool,
) -> CliResult<(PathBuf, bool)> {
    if let Some(path) = std::env::var_os("GRAD_LLAMA_SERVER") {
        return Ok((fs::canonicalize(path)?, false));
    }
    let asset = select_engine(execution, offline, active, gpu::runtime(), supports_sm103)?;
    Ok((engine_path(asset)?, true))
}
pub(super) fn engine_key(bin: &Path) -> Option<&'static str> {
    let dir = bin.parent()?;
    RELEASES
        .engines
        .iter()
        .find(|(_, a)| dir.ends_with(&a.sha256))
        .map(|(key, _)| key.as_str())
}
// Match the exporter's check before substituting a cached quantizer.
fn executable(path: &Path) -> bool {
    #[cfg(unix)]
    if rustix::fs::access(path, rustix::fs::Access::EXEC_OK).is_err() {
        return false;
    }
    path.is_file()
}

// Conversion can use a compatible build published while waiting for the
// installer. Serving always requires the exact binary selected by the planner.
pub(super) async fn install(
    bin: &Path,
    mode: Mode,
    id: &str,
    opts: &DownloadArgs,
    alternate_gpu: Option<&str>,
) -> CliResult<PathBuf> {
    let alternate = || {
        let visible = alternate_gpu?;
        let candidate = select_engine(Execution::LlamaCpp, true, None, Some(visible), true).ok()?;
        let path = engine_path(candidate).ok()?;
        (gpu::compatible(engine_key(&path)?, alternate_gpu) && path.is_file()).then_some(path)
    };
    match install_runtime(bin, mode, id, opts, alternate).await {
        // A compatible adapter needs no quantizer. For a merged model the
        // exporter can still find one on PATH if neither build supplies it.
        Err(error)
            if opts.offline
                && matches!(error.code.as_str(), "offline_cache_miss" | "model_busy") =>
        {
            alternate().ok_or(error)
        }
        result => result,
    }
}

async fn install_runtime(
    bin: &Path,
    mode: Mode,
    id: &str,
    opts: &DownloadArgs,
    alternate: impl Fn() -> Option<PathBuf>,
) -> CliResult<PathBuf> {
    if bin.is_file() {
        return Ok(bin.to_owned());
    }
    let dest = bin.parent().ok_or_else(|| err("Invalid runtime path"))?;
    let key = engine_key(bin)
        .ok_or_else(|| err("Missing custom llama-server. Check GRAD_LLAMA_SERVER."))?;
    let a = &RELEASES.engines[key];
    let archive = a.archive()?;
    enum Runtime {
        Ready(PathBuf),
        Install(fs::File),
    }
    let guard = cache::wait_for(mode, id, || {
        if let Some(path) =
            alternate().filter(|path| executable(&path.with_file_name("llama-quantize")))
        {
            return Ok(Runtime::Ready(path));
        }
        cache::lock(&archive).map(Runtime::Install)
    })
    .await?;
    let _guard = match guard {
        Runtime::Install(lock) => lock,
        Runtime::Ready(ready) => return Ok(ready),
    };
    if bin.is_file() {
        return Ok(bin.to_owned());
    }
    fetch(a, &archive, mode, id, "runtime", opts).await?;
    let dir = tempfile::tempdir_in(root()?)?;
    let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(fs::File::open(&archive)?));
    tar.unpack(dir.path())?;
    let vendor = fs::read_dir(dir.path())?
        .filter_map(Result::ok)
        .map(|d| d.path())
        .find(|d| d.join("llama-server").is_file())
        .ok_or_else(|| err("Invalid runtime archive"))?;
    if let Some(libs) = cuda_libraries(key) {
        let path = libs.archive()?;
        fetch(libs, &path, mode, id, "CUDA libraries", opts).await?;
        gpu::unpack_libraries(&path, &vendor)?;
        let _ = fs::remove_file(path);
    }
    fs::rename(vendor, dest)?;
    let _ = fs::remove_file(archive);
    Ok(bin.to_owned())
}

// Capture settings per worker so a long-lived manager never inherits the
// caller's entire environment or freezes device selection at daemon startup.
pub(super) fn worker_env(spec: &Spec) -> CliResult<BTreeMap<String, String>> {
    let mut vars = BTreeMap::new();
    if spec.managed && !gpu::accelerated(spec) {
        return Ok(vars);
    }
    for (name, value) in std::env::vars_os() {
        let Ok(name) = name.into_string() else {
            continue;
        };
        if matches!(
            name.as_str(),
            "CUDA_VISIBLE_DEVICES"
                | "CUDA_DEVICE_ORDER"
                | "CUDA_CACHE_PATH"
                | "CUDA_CACHE_MAXSIZE"
                | "CUDA_CACHE_DISABLE"
                | "LD_LIBRARY_PATH"
                | "GGML_VK_VISIBLE_DEVICES"
                | "VK_DRIVER_FILES"
                | "VK_ICD_FILENAMES"
        ) || (!spec.managed
            && (matches!(
                name.as_str(),
                "HIP_VISIBLE_DEVICES"
                    | "ROCR_VISIBLE_DEVICES"
                    | "DYLD_LIBRARY_PATH"
                    | "HSA_OVERRIDE_GFX_VERSION"
            ) || name.starts_with("GGML_")))
        {
            let Ok(value) = value.into_string() else {
                // Managed builds include their libraries. Never drop a device mask.
                if spec.managed && name == "LD_LIBRARY_PATH" {
                    continue;
                }
                return Err(CliError::usage(format!(
                    "{name} must be UTF-8 for llama-server"
                )));
            };
            vars.insert(name, value);
        }
    }
    if spec.managed
        && spec.execution == Execution::LlamaCpp
        && engine_key(&spec.binary).is_some_and(|key| key.starts_with("cuda-"))
    {
        inference_cache(&mut vars, &root()?);
    }
    Ok(vars)
}

// Training can evict the entire inference JIT cache on the same host.
// Respect an explicit cache policy and tolerate read-only installations.
fn inference_cache(vars: &mut BTreeMap<String, String>, root: &Path) {
    if vars.contains_key("CUDA_CACHE_PATH")
        || vars.get("CUDA_CACHE_DISABLE").is_some_and(|v| v == "1")
    {
        return;
    }
    let dir = root.join("cuda-cache");
    let Some(path) = dir.to_str() else { return };
    if fs::create_dir_all(&dir).is_ok() {
        vars.insert("CUDA_CACHE_PATH".into(), path.into());
    }
}

#[test]
fn inference_cache_is_optional_and_respects_cuda_settings() {
    let dir = tempfile::tempdir().unwrap();
    let mut vars = BTreeMap::new();
    inference_cache(&mut vars, dir.path());
    let path = PathBuf::from(&vars["CUDA_CACHE_PATH"]);
    assert!(path.is_dir());
    inference_cache(&mut vars, &dir.path().join("other"));
    assert_eq!(Path::new(&vars["CUDA_CACHE_PATH"]), path);
    vars.clear();
    vars.insert("CUDA_CACHE_DISABLE".into(), "1".into());
    inference_cache(&mut vars, dir.path());
    assert!(!vars.contains_key("CUDA_CACHE_PATH"));
    vars.clear();
    let file = dir.path().join("file");
    fs::write(&file, "").unwrap();
    inference_cache(&mut vars, &file);
    assert!(vars.is_empty());
}

pub fn cleanup(model: Option<&str>, yes: bool) -> CliResult<Vec<PathBuf>> {
    let mut removed = mlx::cleanup(model, yes)?;
    if !weights()?.is_dir() {
        return Ok(removed);
    }
    for entry in fs::read_dir(weights()?)? {
        let p = entry?.path();
        let Some(hash) = p.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if hash.len() != 64
            || !hash.bytes().all(|b| b.is_ascii_hexdigit())
            || !matches!(
                p.extension().and_then(|x| x.to_str()),
                Some("gguf" | "partial")
            )
        {
            continue;
        }
        let owner = RELEASES
            .models
            .iter()
            .find(|(_, v)| v.values().any(|a| a.sha256 == hash))
            .map(|(k, _)| k.as_str());
        if owner != model {
            continue;
        }
        if yes {
            let _guard = cache::lock(&p)?;
            let weights = fs::File::open(&p)?;
            weights.try_lock().map_err(|_| {
                CliError::general(
                    "model_busy",
                    format!(
                        "Weights are in use. Run grad stop {} before removing them.",
                        owner.unwrap_or("--all")
                    ),
                )
            })?;
            fs::remove_file(&p)?;
            let _ = fs::remove_file(p.with_extension("verified"));
        }
        removed.push(p);
    }
    Ok(removed)
}

pub(super) fn variant(id: &str, q: &str) -> CliResult<(u64, bool)> {
    let a = asset(id, q)?;
    Ok((a.bytes, a.cached()))
}
fn asset(id: &str, q: &str) -> CliResult<&'static Asset> {
    RELEASES
        .models
        .get(id)
        .and_then(|v| v.get(q))
        .ok_or_else(|| err(format!("Missing {q} release for {id}")))
}
pub(super) async fn materialize(
    id: &str,
    quant: &str,
    mode: Mode,
    opts: &DownloadArgs,
) -> CliResult<PathBuf> {
    let a = asset(id, quant)?;
    fs::create_dir_all(weights()?)?;
    let path = file(a)?;
    let _guard = acquire(&path, mode, id).await?;
    fetch(a, &path, mode, id, "weights", opts).await?;
    Ok(path)
}

#[test]
fn managed_platforms() {
    assert_eq!(platform("macos", "aarch64"), Some("macos-arm64"));
    assert_eq!(platform("macos", "x86_64"), None);
}

// Keep the converter matched to the managed llama.cpp release. Use its own
// GGUF writer and the trainer's locked Python environment.
pub(super) async fn converter(
    mode: Mode,
    id: &str,
    opts: &DownloadArgs,
) -> CliResult<Option<PathBuf>> {
    let source = Asset {
        url: "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b13638".into(),
        sha256: "4a79ae503113cef1fd0b8d7f27c42f29b6f5ba11fb67728a36f6cb0b4092da35".into(),
        bytes: 41775987,
    };
    let path = root()?.join(format!("converter-{}", source.sha256));
    let _lock = acquire(&path, mode, id).await?;
    if !path.is_dir() {
        // An offline user may have the original full-merge tools installed.
        // Leave PATH lookup to the exporter in the caller's tool environment.
        if opts.offline
            && std::env::var_os("PATH").is_some_and(|path| {
                std::env::split_paths(&path).any(|p| p.join("convert_hf_to_gguf.py").is_file())
            })
        {
            return Ok(None);
        }
        let archive = path.with_extension("tgz");
        fetch(&source, &archive, mode, id, "converter", opts).await?;
        let dest = path.clone();
        tokio::task::spawn_blocking(move || -> std::io::Result<()> {
            let tmp = tempfile::tempdir_in(dest.parent().unwrap())?;
            let mut tar =
                tar::Archive::new(flate2::read::GzDecoder::new(fs::File::open(&archive)?));
            for entry in tar.entries()? {
                let mut entry = entry?;
                let member = entry.path()?;
                let Some(component) = member.components().nth(1) else {
                    continue;
                };
                if matches!(
                    component.as_os_str().to_str(),
                    Some(
                        "conversion"
                            | "gguf-py"
                            | "convert_hf_to_gguf.py"
                            | "convert_lora_to_gguf.py"
                    )
                ) && entry.header().entry_type().is_file()
                {
                    entry.unpack_in(tmp.path())?;
                }
            }
            fs::rename(tmp.path().join("llama.cpp-b13638"), dest)?;
            let _ = fs::remove_file(archive);
            Ok(())
        })
        .await
        .map_err(err)??;
    }
    Ok(Some(path))
}
