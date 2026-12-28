//! Pick a pinned Linux server without initializing a driver in the CLI.
//! llama.cpp handles fitting layers to available VRAM and falls back to CPU.
use super::*;

fn cuda_hidden() -> bool {
    matches!(
        std::env::var("CUDA_VISIBLE_DEVICES")
            .as_deref()
            .map(str::trim),
        Ok("" | "-1")
    )
}

pub(super) fn masked_cuda() -> Option<&'static str> {
    select(
        std::env::consts::ARCH,
        cfg!(target_os = "linux") && cuda_hidden(),
        false,
    )
}

pub(in crate::native) fn runtime() -> Option<&'static str> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    static GPU: LazyLock<Option<&str>> = LazyLock::new(|| {
        let nvidia = Path::new("/dev/nvidiactl").exists() && !cuda_hidden();
        // Vulkan does not honor ROCm device masks. Never silently use a card
        // the user excluded, or assume HIP indices map to Vulkan indices.
        let amd = !nvidia
            && ["HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"]
                .iter()
                .all(|key| std::env::var_os(key).is_none())
            && fs::read_dir("/dev/dri")
                .into_iter()
                .flatten()
                .flatten()
                .any(|entry| {
                    let name = entry.file_name();
                    name.to_string_lossy().starts_with("renderD")
                        && fs::read_to_string(
                            Path::new("/sys/class/drm").join(name).join("device/vendor"),
                        )
                        .is_ok_and(|vendor| vendor.trim() == "0x1002")
                });
        select(std::env::consts::ARCH, nvidia, amd)
    });
    *GPU
}

fn select(arch: &str, nvidia: bool, amd: bool) -> Option<&'static str> {
    match (arch, nvidia, amd) {
        ("x86_64", true, _) => Some("cuda-x64"),
        ("aarch64", true, _) => Some("cuda-arm64"),
        ("x86_64", false, true) => Some("vulkan-x64"),
        ("aarch64", false, true) => Some("vulkan-arm64"),
        _ => None,
    }
}

// CUDA's redistributable libraries ship in a separate, verified archive.
// Publish them beside the server in the same atomic rename.
pub(super) fn unpack_libraries(path: &Path, vendor: &Path) -> CliResult {
    let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(fs::File::open(path)?));
    for entry in tar.entries()? {
        let mut entry = entry?;
        if entry.header().entry_type().is_file() {
            let name = entry
                .path()?
                .file_name()
                .ok_or_else(|| err("Invalid CUDA library"))?
                .to_owned();
            entry.unpack(vendor.join(name))?;
        }
    }
    Ok(())
}

pub(in crate::native) fn accelerated(spec: &Spec) -> bool {
    spec.managed
        && engine_key(&spec.binary)
            .is_some_and(|key| key.starts_with("cuda-") || key.starts_with("vulkan-"))
}

// Query the exact build and masks used for the load. Runtime ordinals are
// relative to the visible set, which may be reordered or contain MIG slices.
#[cfg(unix)]
pub(in crate::native) async fn place(
    cmd: &mut tokio::process::Command,
    spec: &Spec,
    required: u64,
) -> Option<String> {
    if !accelerated(spec) || spec.execution != Execution::LlamaCpp {
        return None;
    }
    let mut probe = tokio::process::Command::new(&spec.binary);
    probe
        .env_clear()
        .envs(
            cmd.as_std()
                .get_envs()
                .filter_map(|(k, v)| v.map(|v| (k, v))),
        )
        .arg("--list-devices")
        .kill_on_drop(true);
    let output = tokio::time::timeout(Duration::from_secs(10), probe.output())
        .await
        .ok()?
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let devices = placement(&String::from_utf8_lossy(&output.stdout), required)?;
    // Even --device CUDA1 can leave a CUDA context on card zero. Expose
    // just the selected card, translating the caller's mask before launch.
    let mask = probe
        .as_std()
        .get_envs()
        .find(|(k, _)| *k == "CUDA_VISIBLE_DEVICES")
        .and_then(|(_, v)| v?.to_str());
    if let Some(card) = single_cuda(&devices, mask) {
        cmd.env("CUDA_VISIBLE_DEVICES", card);
    } else {
        cmd.args(["--device", &devices]);
    }
    Some(devices)
}

fn single_cuda<'a>(devices: &'a str, mask: Option<&'a str>) -> Option<&'a str> {
    let id = devices.strip_prefix("CUDA")?;
    let index = id.parse::<usize>().ok()?;
    match mask {
        None => Some(id),
        Some(mask) => mask
            .split(',')
            .nth(index)
            .map(str::trim)
            .filter(|v| !v.is_empty()),
    }
}

// Prefer the most free card. Add cards only when needed. Leave partial
// offload and unknown device formats to the runtime's own fitting logic.
fn placement(list: &str, required: u64) -> Option<String> {
    let mut cards: Vec<_> = list
        .lines()
        .filter_map(|line| {
            let (id, detail) = line.trim().split_once(':')?;
            let index = id
                .strip_prefix("CUDA")
                .or_else(|| id.strip_prefix("Vulkan"))?;
            index.parse::<u32>().ok()?;
            let free = detail
                .strip_suffix(" MiB free)")?
                .rsplit_once(' ')?
                .1
                .parse::<u64>()
                .ok()?;
            Some((id, free.saturating_mul(1 << 20)))
        })
        .collect();
    cards.sort_by_key(|(_, free)| std::cmp::Reverse(*free));
    let mut available = 0_u64;
    let mut ids = Vec::new();
    for (id, free) in cards {
        if free == 0 {
            continue;
        }
        ids.push(id);
        available = available.saturating_add(free);
        if memory::fits(required, available) {
            return Some(ids.join(","));
        }
    }
    None
}

#[test]
fn pinned_linux_runtimes() {
    for arch in ["x86_64", "aarch64"] {
        assert_eq!(select(arch, false, false), None);
        for (nv, amd, backend) in [
            (true, true, "cuda"),
            (true, false, "cuda"),
            (false, true, "vulkan"),
        ] {
            let key = select(arch, nv, amd).unwrap();
            assert!(RELEASES.engines[key].url.contains(backend));
            if nv {
                assert!(RELEASES.engines[&key.replace("cuda", "cudart")]
                    .url
                    .contains("cudart-"));
            }
        }
    }
    assert_eq!(select("other", true, true), None);
}

#[test]
fn cuda_placement_respects_the_original_mask() {
    assert_eq!(single_cuda("CUDA1", None), Some("1"));
    assert_eq!(single_cuda("CUDA1", Some("7,3")), Some("3"));
    assert_eq!(single_cuda("CUDA0", Some("MIG-abc")), Some("MIG-abc"));
    assert_eq!(single_cuda("CUDA1", Some("GPU-abc")), None);
    assert_eq!(single_cuda("CUDA1,CUDA0", None), None);
    assert_eq!(single_cuda("Vulkan0", None), None);
}

#[test]
fn selects_a_minimal_visible_set_by_free_memory() {
    let list = "Available devices:
  CUDA0: A (80000 MiB, 1000 MiB free)
  CUDA1: B (80000 MiB, 70000 MiB free)
  CUDA2: C (80000 MiB, 50000 MiB free)";
    assert_eq!(placement(list, 50000 << 20).as_deref(), Some("CUDA1"));
    assert_eq!(placement(list, 85000 << 20).as_deref(), Some("CUDA1,CUDA2"));
    assert_eq!(placement(list, 125000 << 20), None);
    assert_eq!(
        placement("Vulkan0: AMD (9000 MiB, 6000 MiB free)", 3000 << 20).as_deref(),
        Some("Vulkan0")
    );
    assert_eq!(placement("CPU: skipped\nCUDA0: unknown", 42), None);
}

#[test]
fn cuda_libraries_are_installed_next_to_the_binary() {
    use flate2::{write::GzEncoder, Compression};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("libraries.tgz");
    let encoder = GzEncoder::new(fs::File::create(&path).unwrap(), Compression::fast());
    let mut archive = tar::Builder::new(encoder);
    let mut header = tar::Header::new_gnu();
    header.set_size(3);
    header.set_mode(0o644);
    header.set_cksum();
    archive
        .append_data(&mut header, "cuda/libcudart.so.12", &b"lib"[..])
        .unwrap();
    archive.into_inner().unwrap().finish().unwrap();
    unpack_libraries(&path, dir.path()).unwrap();
    assert_eq!(
        fs::read(dir.path().join("libcudart.so.12")).unwrap(),
        b"lib"
    );
}
