//! Pick a pinned Linux server without initializing a driver in the CLI.
//! llama.cpp handles fitting layers to available VRAM and falls back to CPU.
use super::*;

// CUDA stops at the first invalid entry. Schedulers also use sentinel
// strings such as NoDevFiles when a job has no GPU allocation.
fn cuda_visible(mask: &str) -> bool {
    let first = mask.split(',').next().unwrap_or_default().trim();
    first.parse::<u32>().is_ok() || first.starts_with("GPU-") || first.starts_with("MIG-")
}

// Vulkan cannot enforce another backend's visibility mask on a mixed host.
fn vulkan_allowed(masked: impl Fn(&str) -> bool) -> bool {
    ![
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
    ]
    .into_iter()
    .any(masked)
}

pub(in crate::native) fn runtime() -> Option<&'static str> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    static GPU: LazyLock<Option<&str>> = LazyLock::new(|| {
        let nvidia = Path::new("/dev/nvidiactl").exists()
            && std::env::var_os("CUDA_VISIBLE_DEVICES")
                .is_none_or(|mask| mask.to_str().is_some_and(cuda_visible));
        let amd = !nvidia
            && vulkan_allowed(|key| std::env::var_os(key).is_some())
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
    // Extract the release directory intact so soname links survive.
    let staging = tempfile::tempdir_in(vendor)?;
    tar.unpack(staging.path())?;
    for root in fs::read_dir(staging.path())? {
        let root = root?;
        if !root.file_type()?.is_dir() {
            return Err(err("Invalid CUDA library directory"));
        }
        for library in fs::read_dir(root.path())? {
            let library = library?;
            fs::rename(library.path(), vendor.join(library.file_name()))?;
        }
    }
    Ok(())
}

pub(in crate::native) fn accelerated(spec: &Spec) -> bool {
    spec.managed && is_gpu_binary(&spec.binary)
}

pub(in crate::native) fn is_gpu_binary(binary: &Path) -> bool {
    engine_key(binary).is_some_and(|key| key.starts_with("cuda-") || key.starts_with("vulkan-"))
}

pub(in crate::native) fn preferred(binary: &Path) -> bool {
    engine_key(binary) == runtime()
}

// Loader paths matter at launch. Only device selection matters for reuse.
pub(in crate::native) fn same_devices(
    binary: &Path,
    old: &BTreeMap<String, String>,
    new: &BTreeMap<String, String>,
) -> bool {
    let keys: &[&str] = match engine_key(binary) {
        Some(key) if key.starts_with("cuda-") => &["CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"],
        Some(key) if key.starts_with("vulkan-") => &[
            "GGML_VK_VISIBLE_DEVICES",
            "VK_DRIVER_FILES",
            "VK_ICD_FILENAMES",
        ],
        _ => &[],
    };
    keys.iter().all(|&key| old.get(key) == new.get(key))
}

#[cfg(unix)]
pub(in crate::native) struct Placement {
    pub devices: String,
    pub slots: u32,
    pub host: Option<memory::HostProjection>,
    pub retry: Option<(tokio::process::Command, memory::HostProjection)>,
}

// Query the exact build and masks used for the load. Runtime ordinals are
// relative to the visible set, which may be reordered or contain MIG slices.
#[cfg(unix)]
pub(in crate::native) async fn place(
    cmd: &mut tokio::process::Command,
    spec: &Spec,
    required: u64,
    available: u64,
    adapter: u64,
) -> Option<Placement> {
    if !accelerated(spec) || spec.execution != Execution::LlamaCpp {
        return None;
    }
    let id = spec.base.as_ref().unwrap_or(&spec.model);
    if !memory::fits(memory::minimum_host(id), available) {
        return None; // the full host estimate will fail too
    }
    let mut probe = probe_command(cmd, &spec.binary);
    if engine_key(&spec.binary).is_some_and(|key| key.starts_with("vulkan-")) {
        // The pinned runtime reports unified memory per visible ordinal at debug level.
        probe.args(["-lv", "5"]);
    }
    let output = probe_output(probe.arg("--list-devices")).await?;
    let list = String::from_utf8_lossy(&output.stdout);
    let diagnostics = String::from_utf8_lossy(&output.stderr);
    let mut cards = visible_cards(&list);
    if cards.is_empty() {
        return None;
    }
    let mut count = minimum_cards(&cards, required).unwrap_or(cards.len());
    let mask = probe
        .as_std()
        .get_envs()
        .find(|(k, _)| *k == "CUDA_VISIBLE_DEVICES")
        .and_then(|(_, v)| v?.to_str());
    let state = memory::recurrent_state(id).unwrap_or_default();
    let full_offload = ["--fit", "off", "--n-gpu-layers", "all"];
    // The GGUF estimate is a starting point. A large KV cache may require
    // more cards. Keep the caller's full mask until a fit is confirmed.
    let mut slots = if count == 1
        && cards[0].0.starts_with("CUDA")
        && spec.adapter.is_none()
        && spec.context <= 262144
        && available > 0
        && memory::fits(required.saturating_mul(4), available.min(cards[0].1))
    {
        4
    } else {
        1
    };
    let mut rejected: Option<Placement> = None;
    loop {
        let group = &cards[..count];
        let devices = group.iter().map(|c| c.0).collect::<Vec<_>>().join(",");
        // Expose only the selected CUDA card to avoid a context on card zero.
        let remap = single_cuda(&devices, mask);
        let single = [("CUDA0", group[0].1)];
        let (selected, expected) = if remap.is_some() {
            ("CUDA0", single.as_slice())
        } else {
            (devices.as_str(), group)
        };
        // Probe both extremes with the same model, slot count and context.
        // Neither report includes the adapter or host-side snapshots.
        let project = async |device: &str, cards: &[(&str, u64)]| {
            let mut fit = probe_command(cmd, &spec.binary.with_file_name("llama-fit-params"));
            if let Some(card) = remap {
                fit.env("CUDA_VISIBLE_DEVICES", card);
            }
            let cpu_only = ["--fit", "off", "--n-gpu-layers", "0"];
            fit.args(if cards.is_empty() {
                cpu_only
            } else {
                full_offload
            })
            .args(["--device", device, "--fit-print", "on", "-m"])
            .arg(&spec.path)
            .arg("--ctx-size")
            .arg((spec.context * slots).to_string())
            .arg("--parallel")
            .arg(slots.to_string());
            let out = probe_output(&mut fit).await?;
            let mut report = fit_report(
                std::str::from_utf8(&out.stdout).ok()?,
                cards,
                adapter,
                &diagnostics,
            )?;
            report.host.bytes = report
                .host
                .bytes
                .saturating_add(state * memory::CHECKPOINTS * u64::from(slots));
            Some(report)
        };
        let host = match project(selected, expected).await {
            Some(Fit {
                fits_devices: true,
                host,
            }) => Some(host),
            // Only a valid report showing a VRAM shortfall warrants more cards.
            Some(_) if slots == 1 && count < cards.len() => {
                count += 1;
                continue;
            }
            _ => None,
        };
        let fits_host = host.is_some_and(|h| memory::fits(h.bytes, available));
        if slots > 1 && !fits_host {
            slots = 1;
            continue;
        }
        // A failed retry cannot override a measured RAM shortfall with the
        // generic estimate. Return the original projection for admission.
        if let Some(original) = &rejected {
            if !fits_host {
                cmd.args(["--device", &original.devices]).args(full_offload);
                return rejected;
            }
        }
        // A shared heap can look like the largest GPU while drawing from
        // scarce host RAM. Retry once with only dedicated devices.
        if !fits_host && host.is_some_and(|h| h.shared > 0) {
            let dedicated: Vec<_> = cards
                .iter()
                .copied()
                .filter(|(id, _)| !shares_ram(id, &diagnostics))
                .collect();
            if !dedicated.is_empty() {
                rejected = Some(Placement {
                    devices,
                    slots,
                    host,
                    retry: None,
                });
                cards = dedicated;
                count = 1;
                continue;
            }
        }
        // A model-specific KV cache can dwarf the generic GGUF estimate.
        // Only allow the runtime to spill layers if even CPU-only fits.
        let fallback = if rejected.is_none() && available > 0 && (fits_host || host.is_none()) {
            project("none", &[]).await.map(|fit| fit.host)
        } else {
            None
        };
        if let Some(card) = remap {
            cmd.env("CUDA_VISIBLE_DEVICES", card);
        }
        cmd.args(["--device", selected]);
        // A verified GPU reservation is only valid for a pinned launch.
        // If VRAM changes before startup, retry once with runtime fitting
        // and keep the CPU reservation for the lifetime of that worker.
        let retry = match (host, fallback) {
            (Some(gpu), Some(mut cpu)) if memory::fits(cpu.bytes, available) => {
                let mut automatic = probe_command(cmd, &spec.binary);
                automatic.args(cmd.as_std().get_args());
                cpu.bytes = cpu.bytes.max(gpu.bytes);
                cpu.mapped = cpu.mapped.max(gpu.mapped);
                Some((automatic, cpu))
            }
            _ => None,
        };
        if host.is_some() || !fallback.is_some_and(|cpu| memory::fits(cpu.bytes, available)) {
            cmd.args(full_offload);
        }
        return Some(Placement {
            devices,
            slots,
            host: host.or(fallback),
            retry,
        });
    }
}

#[cfg(unix)]
fn probe_command(worker: &tokio::process::Command, binary: &Path) -> tokio::process::Command {
    let mut probe = tokio::process::Command::new(binary);
    probe
        .env_clear()
        .envs(
            worker
                .as_std()
                .get_envs()
                .filter_map(|(k, v)| v.map(|v| (k, v))),
        )
        .kill_on_drop(true);
    probe
}

#[cfg(unix)]
async fn probe_output(cmd: &mut tokio::process::Command) -> Option<std::process::Output> {
    let output = tokio::time::timeout(Duration::from_secs(10), cmd.output())
        .await
        .ok()?
        .ok()?;
    output.status.success().then_some(output)
}

// The pinned backend emits a warning just after a software device, which
// can also report uma: 0. Treat missing diagnostics as shared memory.
fn dedicated_vram(log: &str, index: &str) -> bool {
    let Some((_, device)) = log.split_once(&format!("ggml_vulkan: {index} = ")) else {
        return false;
    };
    let mut lines = device.lines();
    lines
        .next()
        .is_some_and(|line| line.contains(" | uma: 0 |"))
        && !lines
            .next()
            .is_some_and(|line| line.contains("Device type is CPU"))
}

fn shares_ram(device: &str, log: &str) -> bool {
    device
        .strip_prefix("Vulkan")
        .is_some_and(|index| !dedicated_vram(log, index))
}

struct Fit {
    host: memory::HostProjection,
    fits_devices: bool,
}

// --fit-print reports model, context and compute allocations in whole MiB.
fn fit_report(report: &str, cards: &[(&str, u64)], adapter: u64, diagnostics: &str) -> Option<Fit> {
    let mut rows = report.lines().filter(|line| !line.trim().is_empty());
    let mut read = |name: &str| {
        let mut fields = rows.next()?.split_whitespace();
        if fields.next()? != name {
            return None;
        }
        let model = fields.next()?.parse::<u64>().ok()?;
        let context = fields.next()?.parse().ok()?;
        let compute = fields.next()?.parse().ok()?;
        let total = model.checked_add(context)?.checked_add(compute)?;
        fields.next().is_none().then_some((model, total))
    };
    let bytes = |mib: u64| {
        mib.checked_add(3)?
            .checked_mul(1 << 20)?
            .checked_add(adapter)
    };
    let mut shared = 0u64;
    let mut fits_devices = true;
    for &(device, free) in cards {
        let (_, total) = read(device)?;
        let allocation = bytes(total)?;
        if total == 0 {
            return None;
        }
        fits_devices &= memory::fits(allocation, free);
        if shares_ram(device, diagnostics) {
            shared = shared.checked_add(allocation)?;
        }
    }
    let (model, total) = read("Host")?;
    if (cards.is_empty() && model == 0) || rows.next().is_some() {
        return None;
    }
    Some(Fit {
        fits_devices,
        host: memory::HostProjection {
            bytes: bytes(total)?
                .checked_add(shared)?
                .checked_add(memory::HOST_OVERHEAD)?,
            mapped: bytes(model)?,
            shared,
        },
    })
}

#[test]
fn offload_requires_the_selected_devices_and_room_for_host_buffers() {
    let report = "CUDA0 3800 2000 200 \nHost 700 20 80 \n";
    let cards = [("CUDA0", 8 << 30)];
    let host = fit_report(report, &cards, 0, "").unwrap().host.bytes;
    assert!(memory::check(host, 1 << 30).is_err());
    assert!(memory::check(host, 2 << 30).is_ok());
    assert!(fit_report(report, &[("CUDA1", 8 << 30)], 0, "").is_none());
    assert!(
        !fit_report(report, &[("CUDA0", 6 << 30)], 0, "")
            .unwrap()
            .fits_devices
    );
    assert!(
        !fit_report(report, &cards, 2 << 30, "")
            .unwrap()
            .fits_devices
    );
    assert!(fit_report("CUDA0 0 0 0\nHost 1 1 1", &cards, 0, "").is_none());
    assert!(fit_report("CUDA0 1 2 3\nHost 1 2", &cards, 0, "").is_none());
}

#[test]
fn vulkan_charges_only_shared_or_unverified_devices_to_ram() {
    let report = "Vulkan1 3800 2000 200\nVulkan0 2000 100 50\nHost 700 20 80";
    let cards = [("Vulkan1", 8 << 30), ("Vulkan0", 4 << 30)];
    let projected = |log: &str| fit_report(report, &cards, 0, log).unwrap().host.bytes;
    let discrete = "D ggml_vulkan: 1 = GPU | uma: 0 | rebar: 1";
    let mixed = format!("{discrete}\nD ggml_vulkan: 0 = APU | uma: 1 | rebar: 1");
    assert_eq!(projected(&mixed), (803 + 512 + 2153) << 20);
    assert_eq!(projected(discrete), projected(&mixed));
    assert!(memory::check(projected(&mixed), 3 << 30).is_err());
    assert!(memory::check(projected(&mixed), 4 << 30).is_ok());
    assert_eq!(projected(""), projected(&mixed) + (6003 << 20));
    assert_eq!(
        projected(&format!("{discrete}\nWarning: Device type is CPU.")),
        projected("")
    );
    let dedicated = format!("{discrete}\nD ggml_vulkan: 0 = GPU | uma: 0 | rebar: 1");
    assert_eq!(
        projected(&format!("{dedicated}\nWarning: Device type is CPU.")),
        projected(&mixed)
    );
    assert_eq!(
        fit_report(report, &cards, 1 << 28, &dedicated)
            .unwrap()
            .host
            .bytes,
        ((803 + 512) << 20) + (1 << 28)
    );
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

// Prefer the most free card. Add cards only when needed. Leave unknown
// device formats to the runtime's own fitting logic.
fn visible_cards(list: &str) -> Vec<(&str, u64)> {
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
            (free > 0).then_some((id, free.saturating_mul(1 << 20)))
        })
        .collect();
    cards.sort_by_key(|(_, free)| std::cmp::Reverse(*free));
    cards
}

fn minimum_cards(cards: &[(&str, u64)], required: u64) -> Option<usize> {
    let mut available = 0_u64;
    for (i, &(_, free)) in cards.iter().enumerate() {
        available = available.saturating_add(free);
        if memory::fits(required, available) {
            return Some(i + 1);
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

#[cfg(all(unix, test))]
fn script(bin: &Path, name: &str, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = bin.join(name);
    // A concurrent fork can inherit an open writer and make exec fail with
    // ETXTBSY. Open the script only in a dedicated child.
    assert!(std::process::Command::new("/bin/sh")
        .args([
            "-c",
            r#"printf '%s\n' '#!/bin/sh' "$1" > "$2""#,
            "write-probe",
            body
        ])
        .arg(&path)
        .status()
        .unwrap()
        .success());
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    path
}

#[cfg(all(unix, test))]
fn test_spec(dir: &Path, backend: &str, devices: &str) -> Spec {
    let bin = dir.join(&RELEASES.engines[backend].sha256);
    fs::create_dir(&bin).unwrap();
    Spec {
        binary: script(&bin, "llama-server", devices),
        managed: true,
        execution: Execution::LlamaCpp,
        path: "model.gguf".into(),
        model: "qwen/qwen3.8-27b".into(),
        context: 32768,
        quant: "q4".into(),
        base: None,
        version: None,
        adapter: None,
    }
}

#[cfg(unix)]
#[tokio::test]
async fn retry_on_discrete_vulkan_when_the_larger_shared_card_exceeds_ram() {
    let dir = tempfile::tempdir().unwrap();
    let spec = test_spec(
        dir.path(),
        "vulkan-x64",
        r#"
        echo 'D ggml_vulkan: 0 = APU | uma: 1 | rebar: 1
D ggml_vulkan: 1 = GPU | uma: 0 | rebar: 1' >&2
        echo 'Vulkan0: APU (16000 MiB, 14000 MiB free)
Vulkan1: GPU (12000 MiB, 10000 MiB free)' "#,
    );
    script(
        spec.binary.parent().unwrap(),
        "llama-fit-params",
        r#"
        case "$*" in
            *"--n-gpu-layers 0 --device none "*) echo "Host 4200 1000 200"; exit 0 ;;
            *"--device Vulkan0 "*) echo "Vulkan0 4000 1000 200" ;;
            *"--device Vulkan1 "*)
                case "$RETRY" in
                    vram) echo "Vulkan1 4000 6000 200" ;;
                    ram) echo "Vulkan1 4000 1000 200"; echo "Host 8000 0 0"; exit 0 ;;
                    invalid) echo invalid ;;
                    failed) exit 1 ;;
                    *) echo "Vulkan1 4000 1000 200" ;;
                esac ;;
            *) exit 1 ;;
        esac
        echo "Host 200 0 0"
    "#,
    );
    for (available, expected) in [
        (12 << 30, "Vulkan0"),
        (7 << 30, "Vulkan1"),
        (3 << 30, "Vulkan1"),
    ] {
        let mut cmd = tokio::process::Command::new(&spec.binary);
        let plan = place(&mut cmd, &spec, 6 << 30, available, 0).await.unwrap();
        assert_eq!(plan.devices, expected);
        assert!(memory::fits(plan.host.unwrap().bytes, available));
        assert_eq!(cmd.as_std().get_args().nth(1).unwrap(), expected);
        assert!(cmd.as_std().get_args().any(|arg| arg == "--fit"));
        assert_eq!(plan.retry.is_some(), expected == "Vulkan0");
    }
    // The generic estimate fits, but the verified shared allocation does not.
    let available = 7 << 30;
    assert!(memory::fits(6 << 30, available));
    for retry in ["vram", "ram", "invalid", "failed"] {
        let mut cmd = tokio::process::Command::new(&spec.binary);
        cmd.env("RETRY", retry);
        let plan = place(&mut cmd, &spec, 6 << 30, available, 0).await.unwrap();
        let budget = plan.host.map_or(6 << 30, |h| h.bytes);
        assert!(memory::check(budget, available).is_err(), "{retry}");
        assert_eq!(plan.devices, "Vulkan0");
        assert_eq!(
            cmd.as_std().get_args().nth(1).unwrap(),
            plan.devices.as_str()
        );
        assert!(plan.retry.is_none());
    }
}

#[cfg(unix)]
#[tokio::test]
async fn fit_and_launch_share_the_device_and_fall_back_to_one_slot() {
    let dir = tempfile::tempdir().unwrap();
    let spec = test_spec(
        dir.path(),
        "cuda-x64",
        "echo 'CUDA1: GPU (32000 MiB, 30000 MiB free)'",
    );
    let bin = spec.binary.parent().unwrap();
    script(
        bin,
        "llama-fit-params",
        r#"
        case "$*" in
            *"--n-gpu-layers 0 --device none "*"--ctx-size 32768 --parallel 1")
                echo "Host 4200 16000 200"; exit 0 ;;
            *"--device CUDA1 "*"--ctx-size 131072 --parallel 4") echo "CUDA1 4000 64000 200" ;;
            *"--device CUDA1 "*"--ctx-size 32768 --parallel 1") echo "CUDA1 4000 16000 200" ;;
            *) exit 1 ;;
        esac
        echo "Host 200 0 0"
    "#,
    );
    let mut cmd = tokio::process::Command::new(&spec.binary);
    assert!(place(&mut cmd, &spec, 6 << 30, 1 << 30, 0).await.is_none());
    cmd.env("CUDA_VISIBLE_DEVICES", "GPU-abc");
    let plan = place(&mut cmd, &spec, 6 << 30, 30 << 30, 0).await.unwrap();
    assert_eq!(plan.slots, 1);
    assert_eq!(plan.devices, "CUDA1");
    assert_eq!(
        plan.host.map(|h| h.bytes),
        Some((203 + 512 + 8 * 144) << 20)
    );
    // Only the fallback may spill layers. Its reservation covers the CPU KV cache.
    assert!(cmd.as_std().get_args().any(|arg| arg == "--fit"));
    let (retry, cpu) = plan.retry.unwrap();
    assert_eq!(
        retry.as_std().get_args().collect::<Vec<_>>(),
        ["--device", "CUDA1"]
    );
    assert_eq!(cpu.bytes, (20403 + 512 + 8 * 144) << 20);
    assert_eq!(cpu.mapped, 4203 << 20);
    // 8 GiB admits the generic estimate but cannot absorb the real KV cache.
    for available in [3 << 30, 8 << 30] {
        let mut cmd = tokio::process::Command::new(&spec.binary);
        cmd.env("CUDA_VISIBLE_DEVICES", "GPU-abc");
        let plan = place(&mut cmd, &spec, 6 << 30, available, 0).await.unwrap();
        assert!(plan.retry.is_none());
        assert_eq!(
            cmd.as_std().get_args().collect::<Vec<_>>(),
            ["--device", "CUDA1", "--fit", "off", "--n-gpu-layers", "all"]
        );
    }
    // With no room for full offload, admission uses the CPU projection
    // even when the generic estimate already exceeds all available VRAM.
    script(
        bin,
        "llama-server",
        "echo 'CUDA1: GPU (8000 MiB, 5000 MiB free)'",
    );
    for (available, admitted) in [(8 << 30, false), (30 << 30, true)] {
        let mut cmd = tokio::process::Command::new(&spec.binary);
        cmd.env("CUDA_VISIBLE_DEVICES", "GPU-abc");
        let plan = place(&mut cmd, &spec, 6 << 30, available, 0).await.unwrap();
        assert_eq!(memory::fits(plan.host.unwrap().bytes, available), admitted);
        assert_eq!(cmd.as_std().get_args().any(|arg| arg == "--fit"), !admitted);
    }
    // A one-card estimate was too small. The second probe and final launch
    // must use the original mask, even after probing a remapped single card.
    script(
        bin,
        "llama-server",
        "echo 'CUDA1: A (32000 MiB, 30000 MiB free)
CUDA0: B (32000 MiB, 26000 MiB free)'",
    );
    script(
        bin,
        "llama-fit-params",
        r#"
        case "$CUDA_VISIBLE_DEVICES $*" in
            "2 "*"--device CUDA0 "*) echo "CUDA0 4000 32000 200" ;;
            "5,2 "*"--device CUDA1,CUDA0 "*) echo "CUDA1 2000 16000 100
CUDA0 2000 16000 100" ;;
            *) exit 1 ;;
        esac
        echo "Host 200 0 0"
    "#,
    );
    let mut cmd = tokio::process::Command::new(&spec.binary);
    cmd.env("CUDA_VISIBLE_DEVICES", "5,2");
    let plan = place(&mut cmd, &spec, 6 << 30, 2 << 30, 0).await.unwrap();
    assert_eq!(plan.devices, "CUDA1,CUDA0");
    assert!(plan.host.is_some());
    assert_eq!(cmd.as_std().get_envs().next().unwrap().1.unwrap(), "5,2");
    assert_eq!(cmd.as_std().get_args().nth(1).unwrap(), "CUDA1,CUDA0");
}

#[cfg(unix)]
#[tokio::test]
async fn fallback_requires_a_valid_projection_for_the_full_context() {
    let dir = tempfile::tempdir().unwrap();
    let mut spec = test_spec(
        dir.path(),
        "cuda-x64",
        "echo 'CUDA0: GPU (80000 MiB, 70000 MiB free)'",
    );
    spec.model = "custom.gguf".into();
    script(
        spec.binary.parent().unwrap(),
        "llama-fit-params",
        r#"
        case "$*" in
            *"--device CUDA0 "*) echo "CUDA0 4000 32000 200"; echo "Host 200 0 0" ;;
            *"--device none "*"--ctx-size 131072 --parallel 4") echo "$CPU" ;;
            *) exit 1 ;;
        esac
    "#,
    );
    for (cpu, pinned) in [
        ("Host 4200 32000 200", true),
        ("Host 4200 16000 200", false),
        ("Host 0 0 0", true),
        ("unknown", true),
    ] {
        let mut cmd = tokio::process::Command::new(&spec.binary);
        cmd.env("CPU", cpu);
        let plan = place(&mut cmd, &spec, 6 << 30, 30 << 30, 0).await.unwrap();
        assert_eq!(plan.slots, 4);
        assert!(cmd.as_std().get_args().any(|arg| arg == "--fit"));
        assert_eq!(plan.retry.is_none(), pinned, "{cpu}");
    }
}

#[cfg(unix)]
#[tokio::test]
async fn cached_gpu_build_only_takes_budgeted_cpu_checkpoints() {
    let dir = tempfile::tempdir().unwrap();
    let mut spec = test_spec(dir.path(), "vulkan-x64", "");
    spec.execution = Execution::CpuFallback;
    for (model, count) in [("custom.gguf", "0"), ("qwen/qwen3.8-27b", "8")] {
        spec.model = model.into();
        let (cmd, _) = launch::worker(&spec, &dir.path().join("socket"), &BTreeMap::new()).unwrap();
        let args = cmd.as_std().get_args().collect::<Vec<_>>();
        assert!(args.windows(2).any(|pair| pair == ["--device", "none"]));
        assert!(args
            .windows(2)
            .any(|pair| pair == ["--ctx-checkpoints", count]));
    }
}

#[cfg(unix)]
#[tokio::test]
async fn malformed_fit_does_not_claim_more_devices() {
    let dir = tempfile::tempdir().unwrap();
    let spec = test_spec(
        dir.path(),
        "cuda-x64",
        "echo 'CUDA0: A (8000 MiB, 7000 MiB free)
CUDA1: B (8000 MiB, 6000 MiB free)'",
    );
    for report in [
        "unknown",
        "CUDA0 0 0 0\nHost 0 0 0",
        "CUDA0 9000 0 0\nmissing",
    ] {
        script(
            spec.binary.parent().unwrap(),
            "llama-fit-params",
            &format!("echo '{report}'"),
        );
        let mut cmd = tokio::process::Command::new(&spec.binary);
        let plan = place(&mut cmd, &spec, 5 << 30, 8 << 30, 0).await.unwrap();
        assert_eq!(plan.devices, "CUDA0");
        assert!(plan.host.is_none());
    }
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
    let cards = visible_cards(list);
    assert_eq!(cards[0], ("CUDA1", 70000 << 20));
    assert_eq!(minimum_cards(&cards, 50000 << 20), Some(1));
    assert_eq!(minimum_cards(&cards, 85000 << 20), Some(2));
    assert_eq!(minimum_cards(&cards, 125000 << 20), None);
    assert_eq!(
        visible_cards("Vulkan0: AMD (9000 MiB, 6000 MiB free)"),
        [("Vulkan0", 6000 << 20)]
    );
    assert!(visible_cards("CPU: skipped\nCUDA0: unknown").is_empty());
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
    #[cfg(unix)]
    {
        let mut link = tar::Header::new_gnu();
        link.set_entry_type(tar::EntryType::Symlink);
        link.set_size(0);
        link.set_mode(0o777);
        archive
            .append_link(&mut link, "cuda/libcudart.so", "libcudart.so.12")
            .unwrap();
    }
    archive.into_inner().unwrap().finish().unwrap();
    unpack_libraries(&path, dir.path()).unwrap();
    #[cfg(unix)]
    assert_eq!(fs::read(dir.path().join("libcudart.so")).unwrap(), b"lib");
    assert_eq!(
        fs::read(dir.path().join("libcudart.so.12")).unwrap(),
        b"lib"
    );
}

#[test]
fn vulkan_never_bypasses_a_device_mask() {
    assert!(vulkan_allowed(|_| false));
    for mask in [
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
    ] {
        assert!(!vulkan_allowed(|key| key == mask));
    }
}

#[test]
fn reuse_compares_device_selection_for_the_active_backend() {
    let bin = |key: &str| Path::new(&RELEASES.engines[key].sha256).join("llama-server");
    let old = BTreeMap::new();
    let mut new = BTreeMap::from([("LD_LIBRARY_PATH".into(), "/opt/lib".into())]);
    assert!(same_devices(&bin("vulkan-x64"), &old, &new));
    new.insert("VK_DRIVER_FILES".into(), "driver.json".into());
    assert!(same_devices(&bin("cuda-x64"), &old, &new));
    assert!(!same_devices(&bin("vulkan-x64"), &old, &new));
    new.insert("CUDA_VISIBLE_DEVICES".into(), "1".into());
    assert!(!same_devices(&bin("cuda-x64"), &old, &new));
}

#[test]
fn scheduler_masks_skip_the_cuda_download() {
    for mask in ["", "-1", "none", "NoDevFiles", "-1,0"] {
        assert!(!cuda_visible(mask));
    }
    for mask in ["0", "2,1", "GPU-8932", "MIG-GPU-abcd/1/0"] {
        assert!(cuda_visible(mask));
    }
}
