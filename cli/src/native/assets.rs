//! Release-pinned assets. Downloads are resumable, published only after verification.
use super::*;
use crate::{
    cli::{DownloadArgs, Quantization},
    download::{self, Mode},
};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, io::Write, sync::LazyLock, time::Instant};

#[derive(Deserialize)]
struct Catalog {
    engines: BTreeMap<String, Asset>,
    models: BTreeMap<String, BTreeMap<String, Asset>>,
}
#[derive(Deserialize)]
struct Asset {
    url: String,
    bytes: u64,
    sha256: String,
}
static RELEASES: LazyLock<Catalog> = LazyLock::new(|| {
    serde_json::from_str(include_str!("releases.json")).expect("native release metadata")
});

pub fn memory() -> u64 {
    available_memory(0)
}

fn host_budget(host: u64, reserved: u64) -> u64 {
    if host == 0 {
        0
    } else {
        host.saturating_sub(reserved).max(1)
    }
}

pub(super) fn available_memory(reserved: u64) -> u64 {
    #[cfg(target_os = "macos")]
    if let Ok(o) = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "hw.memsize"])
        .output()
    {
        return host_budget(
            String::from_utf8_lossy(&o.stdout)
                .trim()
                .parse()
                .unwrap_or_default(),
            reserved,
        );
    }
    let linux = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let host = linux
        .lines()
        .find(|l| l.starts_with("MemAvailable:"))
        .and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
        .unwrap_or_default()
        * 1024;
    let root = Path::new("/sys/fs/cgroup");
    let group = fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let relative = group
        .lines()
        .find_map(|line| line.strip_prefix("0::/"))
        .unwrap_or("");
    // MemAvailable includes reclaimable mappings. A cgroup's working set
    // already includes active weights, so reserve them only on the host side.
    let mut budget = host_budget(host, reserved);
    // A nested cgroup can share a tighter parent limit with sibling workers.
    for path in Path::new(relative).ancestors() {
        if !path
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
        {
            continue;
        }
        let dir = root.join(path);
        let read = |name: &str| {
            fs::read_to_string(dir.join(name))
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
        };
        if let Some(cap) = read("memory.max") {
            let used = read("memory.current").map(|current| {
                let stats = fs::read_to_string(dir.join("memory.stat")).unwrap_or_default();
                working_set(current, &stats, reserved)
            });
            budget = headroom(budget, Some(cap), used);
        }
    }
    budget
}
// A just-downloaded GGUF is already charged to memory.current. Discount
// clean inactive file pages that the kernel can reclaim under pressure.
fn working_set(current: u64, stats: &str, reserved: u64) -> u64 {
    let count = |key: &str| {
        stats
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(' ')?;
                (name == key)
                    .then(|| value.trim().parse::<u64>().ok())
                    .flatten()
            })
            .unwrap_or_default()
    };
    // Keep mapped weights charged even if their pages have aged off the active list.
    let inactive = count("inactive_file");
    let mapped = count("file_mapped").min(reserved);
    let reclaimable = inactive
        .saturating_sub(mapped.saturating_sub(count("active_file")))
        .saturating_sub(count("file_dirty"))
        .saturating_sub(count("file_writeback"));
    current.saturating_sub(reclaimable)
}
fn headroom(host: u64, limit: Option<u64>, used: Option<u64>) -> u64 {
    // Zero denotes an unknown budget elsewhere. Keep a known exhausted budget finite.
    let remaining = limit.map(|cap| cap.saturating_sub(used.unwrap_or_default()).max(1));
    if host == 0 {
        return remaining.unwrap_or_default();
    }
    host.min(remaining.unwrap_or(u64::MAX))
}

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
fn engine() -> CliResult<&'static Asset> {
    let key=platform(std::env::consts::OS,std::env::consts::ARCH).ok_or_else(||CliError::usage("No native runtime for this platform. Set GRAD_LLAMA_SERVER to an installed llama-server."))?;
    Ok(&RELEASES.engines[key])
}
fn weights() -> CliResult<PathBuf> {
    Ok(root()?.join("weights"))
}
fn file(asset: &Asset) -> CliResult<PathBuf> {
    Ok(weights()?.join(format!("{}.gguf", asset.sha256)))
}
pub fn cached(id: &str) -> bool {
    RELEASES.models.get(id).is_some_and(|variants| {
        variants
            .values()
            .any(|a| file(a).and_then(|p| Ok(p.metadata()?.len())).ok() == Some(a.bytes))
    })
}
fn lock(path: &Path) -> CliResult<fs::File> {
    let f = fs::File::options()
        .create(true)
        .append(true)
        .open(path.with_extension("lock"))?;
    f.try_lock().map_err(|error| match error {
        std::fs::TryLockError::Error(io) => io.into(),
        std::fs::TryLockError::WouldBlock => CliError::general(
            "model_busy",
            "Another operation is preparing these files. Retry shortly.",
        ),
    })?;
    Ok(f)
}
pub(super) async fn acquire(path: &Path, mode: Mode, id: &str) -> CliResult<fs::File> {
    let started = Instant::now();
    let mut waiting = false;
    let timeout = std::env::var("GRAD_MODEL_LOCK_TIMEOUT_SECONDS")
        .ok()
        .map(|s| {
            s.parse::<f64>()
                .ok()
                .and_then(|v| Duration::try_from_secs_f64(v).ok())
                .ok_or_else(|| {
                    CliError::usage(
                        "GRAD_MODEL_LOCK_TIMEOUT_SECONDS must be finite and nonnegative",
                    )
                })
        })
        .transpose()?;
    loop {
        match lock(path) {
            Err(e) if e.code == "model_busy" && timeout.is_none_or(|t| started.elapsed() < t) => {
                if !waiting {
                    event(mode, "waiting", id, "lock", 0, 0);
                    waiting = true;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            result => return result,
        }
    }
}
fn verified(path: &Path, asset: &Asset) -> CliResult<bool> {
    if !path.is_file() || path.metadata()?.len() != asset.bytes {
        return Ok(false);
    }
    let mut digest = Sha256::new();
    std::io::copy(&mut fs::File::open(path)?, &mut digest)?;
    Ok(hex::encode(digest.finalize()) == asset.sha256)
}
fn event(mode: Mode, kind: &str, id: &str, component: &str, done: u64, total: u64) {
    if mode == Mode::Json {
        eprintln!(
            "{}",
            json!({"event":format!("download.{kind}"),"component":component,"model":id,"bytes":done,"total_bytes":total})
        );
        return;
    }
    if mode == Mode::Tty && kind == "progress" {
        let n = (done * 24 / total.max(1)).min(24) as usize;
        eprint!(
            "\r\x1b[2K{}{}  {:.2} / {:.2} GB",
            "█".repeat(n),
            "░".repeat(24 - n),
            done as f64 / 1e9,
            total as f64 / 1e9
        );
    } else if kind != "progress" {
        if mode == Mode::Tty {
            eprint!("\r\x1b[2K")
        }
        eprintln!(
            "{id} · {component} {kind} · {:.2} / {:.2} GB",
            done as f64 / 1e9,
            total as f64 / 1e9
        );
    }
}
#[cfg(unix)]
fn signature(p: &Path) -> CliResult<String> {
    use std::os::unix::fs::MetadataExt;
    let m = p.metadata()?;
    Ok(format!(
        "{}:{}:{}:{}:{}",
        m.dev(),
        m.ino(),
        m.len(),
        m.ctime(),
        m.ctime_nsec()
    ))
}
pub fn estimate(bytes: u64, context: u32) -> u64 {
    bytes.saturating_add(512 * 1024 * 1024 + u64::from(context) * 65536)
}
pub fn variants(id: &str) -> Value {
    let Some(variants) = RELEASES.models.get(id) else {
        return Value::Null;
    };
    let mut result = json!({});
    for (q, a) in variants {
        result[q] = json!({"bytes":a.bytes,"cached":file(a).is_ok_and(|p|p.metadata().is_ok_and(|m|m.len()==a.bytes))});
    }
    result
}
fn select(
    variants: &BTreeMap<String, Asset>,
    preference: Quantization,
    available: u64,
    context: u32,
) -> &'static str {
    let has = |q: &str| {
        file(&variants[q]).is_ok_and(|p| p.metadata().is_ok_and(|m| m.len() == variants[q].bytes))
    };
    match preference {
        Quantization::Q4 => "q4",
        Quantization::Q8 => "q8",
        Quantization::Auto
            if has("q8")
                && !has("q4")
                && (available == 0
                    || estimate(variants["q8"].bytes, context)
                        <= available.saturating_mul(9) / 10) =>
        {
            "q8"
        }
        Quantization::Auto
            if (has("q4") && !has("q8"))
                || estimate(variants["q8"].bytes, context) > available.saturating_mul(8) / 10 =>
        {
            "q4"
        }
        Quantization::Auto => "q8",
    }
}
pub fn recommendation(id: &str, available: u64) -> CliResult<(&'static str, u64)> {
    let variants = RELEASES
        .models
        .get(id)
        .ok_or_else(|| err("Missing release"))?;
    let q = select(variants, Quantization::Auto, available, 8192);
    Ok((q, estimate(variants[q].bytes, 8192)))
}
async fn fetch(
    asset: &Asset,
    path: &Path,
    mode: Mode,
    id: &str,
    component: &str,
    options: &DownloadArgs,
) -> CliResult {
    let part = path.with_extension("partial");
    let total = asset.bytes;
    let mut done = part.metadata().map_or(0, |m| m.len());
    if done > total {
        fs::remove_file(&part)?;
        done = 0
    }
    let report = |k: &str, n| event(mode, k, id, component, n, total);
    if path.metadata().is_ok_and(|m| m.len() == total) {
        let p = path.to_owned();
        let a = asset.sha256.clone();
        let stamp = path.with_extension("verified");
        let sig = signature(path)?;
        let valid = fs::read_to_string(&stamp).ok().as_ref() == Some(&sig)
            || tokio::task::spawn_blocking(move || {
                verified(
                    &p,
                    &Asset {
                        sha256: a,
                        bytes: total,
                        url: String::new(),
                    },
                )
            })
            .await
            .map_err(err)??;
        if valid && signature(path)? == sig {
            let _ = fs::write(stamp, sig);
            report("cached", total);
            return Ok(());
        }
    }
    if options.offline {
        return Err(CliError::general(
            "offline_cache_miss",
            format!("Missing or invalid {component}. Run grad models pull {id} online."),
        ));
    }
    if component == "weights"
        && options
            .max_download_gb
            .is_some_and(|v| (total - done) as f64 > v * 1e9)
    {
        return Err(CliError::general(
            "download_limit",
            format!("Need {} bytes, above --max-download-gb.", total - done),
        ));
    }
    #[cfg(unix)]
    if let Ok(stat) = rustix::fs::statvfs(path.parent().unwrap()) {
        if stat.f_bavail.saturating_mul(stat.f_frsize) < total - done {
            return Err(err("Insufficient disk space for download"));
        }
    }
    report("started", done);
    if done < total {
        let client = reqwest::Client::builder()
            .https_only(true)
            .connect_timeout(Duration::from_secs(30))
            .read_timeout(Duration::from_secs(90))
            .build()
            .map_err(err)?;
        let mut req = client.get(&asset.url);
        if done > 0 {
            req = req.header("range", format!("bytes={done}-"))
        }
        let response = req.send().await.map_err(|e| err(e.without_url()))?;
        if done > 0 && response.status() == 416 {
            fs::remove_file(&part)?;
            return Err(err(
                "Registry rejected the resume offset. Retry to restart the download.",
            ));
        }
        let mut response = response
            .error_for_status()
            .map_err(|e| err(e.without_url()))?;
        if done > 0
            && (response.status() != 206
                || !response
                    .headers()
                    .get("content-range")
                    .and_then(|v| v.to_str().ok())
                    .is_some_and(|s| s.starts_with(&format!("bytes {done}-"))))
        {
            fs::remove_file(&part)?;
            return Err(err(
                "Model registry did not honor the resume offset. Retry to restart the download.",
            ));
        }
        let mut out = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&part)?;
        let mut last = Instant::now();
        while let Some(bytes) = response.chunk().await.map_err(|e| err(e.without_url()))? {
            done += bytes.len() as u64;
            if done > total {
                return Err(err("Unexpected download size"));
            }
            out.write_all(&bytes)?;
            if last.elapsed() >= Duration::from_millis(if mode == Mode::Tty { 150 } else { 1000 }) {
                report("progress", done);
                last = Instant::now()
            }
        }
        out.sync_all()?;
    }
    report("verifying", done);
    if done != total {
        return Err(err("Interrupted download. Repeat to resume."));
    }
    if !verified(&part, asset)? {
        fs::remove_file(part)?;
        return Err(err("SHA-256 mismatch. Download discarded."));
    }
    fs::rename(part, path)?;
    if let Ok(sig) = signature(path) {
        let _ = fs::write(path.with_extension("verified"), sig);
    }
    report("completed", total);
    Ok(())
}

pub fn binary() -> CliResult<PathBuf> {
    if let Some(path) = std::env::var_os("GRAD_LLAMA_SERVER") {
        return Ok(fs::canonicalize(path)?);
    }
    Ok(root()?.join(&engine()?.sha256).join("llama-server"))
}
async fn install(mode: Mode, id: &str, opts: &DownloadArgs) -> CliResult {
    let bin = binary()?;
    if bin.is_file() {
        return Ok(());
    }
    let a = engine()?;
    let archive = root()?.join(format!("{}.tgz", a.sha256));
    let _guard = acquire(&archive, mode, id).await?;
    if bin.is_file() {
        return Ok(());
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
    fs::rename(vendor, bin.parent().unwrap())?;
    let _ = fs::remove_file(archive);
    Ok(())
}

#[cfg(not(unix))]
fn signature(_: &Path) -> CliResult<String> {
    Err(unsupported())
}
fn preference(explicit: Option<Quantization>, active: Option<&str>) -> Quantization {
    match (explicit, active) {
        (None | Some(Quantization::Auto), Some("q4" | "q4_k_m")) => Quantization::Q4,
        (None | Some(Quantization::Auto), Some("q8" | "q8_0")) => Quantization::Q8,
        (q, _) => q.unwrap_or(Quantization::Auto),
    }
}

// Capture settings per worker so a long-lived manager never inherits the
// caller's entire environment or freezes device selection at daemon startup.
pub(super) fn worker_env() -> CliResult<BTreeMap<String, String>> {
    let mut vars = BTreeMap::new();
    if std::env::var_os("GRAD_LLAMA_SERVER").is_none() {
        return Ok(vars);
    }
    for (name, value) in std::env::vars_os() {
        let Ok(name) = name.into_string() else {
            continue;
        };
        if matches!(
            name.as_str(),
            "CUDA_VISIBLE_DEVICES"
                | "HIP_VISIBLE_DEVICES"
                | "ROCR_VISIBLE_DEVICES"
                | "LD_LIBRARY_PATH"
                | "DYLD_LIBRARY_PATH"
                | "HSA_OVERRIDE_GFX_VERSION"
        ) || name.starts_with("GGML_")
        {
            let value = value.into_string().map_err(|_| {
                CliError::usage(format!("{name} must be UTF-8 for a custom llama-server"))
            })?;
            vars.insert(name, value);
        }
    }
    Ok(vars)
}
pub enum Usage {
    Text,
    Agent,
}
#[cfg(not(unix))]
pub async fn prepare(_: &Ctx, _: &str, _: &DownloadArgs, _: Usage) -> CliResult<Spec> {
    Err(unsupported())
}
#[cfg(unix)]
pub async fn prepare(ctx: &Ctx, id: &str, opts: &DownloadArgs, usage: Usage) -> CliResult<Spec> {
    if opts
        .max_download_gb
        .is_some_and(|v| !v.is_finite() || v < 0.)
    {
        return Err(CliError::usage("--max-download-gb must be nonnegative"));
    }
    let mode = download::mode(ctx);
    let plan = load_plan(id).await;
    let context = opts.context.or(plan.context).unwrap_or(match usage {
        Usage::Text => 8192,
        Usage::Agent => 32768,
    });
    let preferred = preference(opts.quantization, plan.quantization.as_deref());
    let result = async {
        let (path, quant) = if id.ends_with(".grad.tar.gz") {
            install(mode, id, opts).await?;
            bundle::convert(ctx, id, opts, preferred).await?
        } else if id.ends_with(".gguf") {
            if matches!(opts.quantization, Some(Quantization::Q4 | Quantization::Q8)) {
                return Err(CliError::usage(
                    "A GGUF file already specifies its quantization",
                ));
            }
            (Path::new(id).canonicalize()?, "file")
        } else {
            let variants = RELEASES
                .models
                .get(id)
                .ok_or_else(|| err("No pinned GGUF release for this model"))?;
            let quant = select(variants, preferred, plan.available, context);
            let asset = &variants[quant];
            fs::create_dir_all(weights()?)?;
            let path = file(asset)?;
            let _guard = acquire(&path, mode, id).await?;
            fetch(asset, &path, mode, id, "weights", opts).await?;
            (path, quant)
        };
        install(mode, id, opts).await?;
        Ok(Spec {
            binary: binary()?,
            model: id.to_owned(),
            path,
            quant: quant.into(),
            context,
        })
    }
    .await;
    if result.is_err() {
        event(mode, "failed", id, "setup", 0, 0)
    }
    result
}
pub fn cleanup(model: Option<&str>, yes: bool) -> CliResult<Vec<PathBuf>> {
    let mut removed = vec![];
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
            let _guard = lock(&p)?;
            fs::remove_file(&p)?;
            let _ = fs::remove_file(p.with_extension("verified"));
        }
        removed.push(p);
    }
    Ok(removed)
}

#[test]
fn memory_budget_accounts_for_existing_cgroup_usage() {
    assert_eq!(headroom(100, Some(75), Some(25)), 50);
    assert_eq!(headroom(20, Some(75), Some(25)), 20);
    assert_eq!(headroom(100, Some(75), Some(80)), 1);
    assert_eq!(headroom(100, None, Some(25)), 100);
}

#[test]
fn loaded_weights_are_reserved_once_on_each_budget() {
    // Eight units of mapped weights in a group with a limit of sixteen.
    let host = host_budget(64, 8);
    assert_eq!(host, 56);
    for active in [0, 3, 8] {
        let stats = format!(
            "file_mapped 8\nactive_file {active}\ninactive_file {}",
            10 - active
        );
        let used = working_set(10, &stats, 8);
        assert_eq!(headroom(host, Some(16), Some(used)), 8);
        assert_eq!(headroom(host_budget(13, 8), Some(16), Some(used)), 5);
    }
    assert_eq!(host_budget(8, 8), 1);
    assert_eq!(host_budget(0, 8), 0);
}

#[test]
fn cached_weights_do_not_consume_the_budget_twice() {
    let stats = "anon 250
file 1600
active_file 200
inactive_file 1400
file_dirty 10
file_writeback 20
";
    assert_eq!(working_set(1850, stats, 0), 480);
    assert_eq!(working_set(1850, "", 0), 1850);
    assert_eq!(
        working_set(120, "inactive_file 100\nfile_dirty 120", 0),
        120
    );
}

#[test]
fn preference_respects_explicit_overrides_and_converted_bundles() {
    use Quantization::*;
    assert!(matches!(preference(None, Some("q8_0")), Q8));
    assert!(matches!(preference(Some(Auto), Some("q4_k_m")), Q4));
    assert!(matches!(preference(Some(Q4), Some("q8_0")), Q4));
    assert!(platform("macos", "x86_64").is_none());
    assert_eq!(platform("macos", "aarch64"), Some("macos-arm64"));
}
