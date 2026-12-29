//! Byte budgets used by both planning and final worker admission.
use super::{CliError, CliResult};
pub(super) const INSUFFICIENT: &str = "insufficient_memory";
#[cfg(unix)]
pub(super) const PROBE_FAILED: &str = "memory_probe_failed";
pub(super) const CHECKPOINTS: u64 = 8;
pub(super) const HOST_OVERHEAD: u64 = 512 << 20;

// Qwen3.5 stores K and V in two-byte elements on full attention layers.
// Budget fp32 recurrent state for the active sequence and eight checkpoints.
// Keep the original generic estimate for user-provided files.
fn layout(id: &str) -> Option<(u64, u64, u64)> {
    // (transformer blocks, KV heads, recurrent value heads)
    match id {
        "qwen/qwen3.5-0.8b" | "qwen/qwen3.5-2b" => Some((24, 2, 16)),
        "qwen/qwen3.5-4b" | "qwen/qwen3.5-9b" => Some((32, 4, 32)),
        "qwen/qwen3.8-27b" => Some((64, 4, 48)),
        _ => None,
    }
}

pub(super) fn recurrent_state(id: &str) -> Option<u64> {
    layout(id).map(|(blocks, _, heads)| (blocks - blocks / 4) * heads * 128 * 128 * 4)
}

// Even a full GPU offload keeps recurrent snapshots on the host.
pub(super) fn minimum_host(id: &str) -> u64 {
    HOST_OVERHEAD + recurrent_state(id).unwrap_or_default() * CHECKPOINTS
}

pub fn estimate(id: &str, bytes: u64, context: u32) -> u64 {
    let per_token = layout(id).map_or(65536, |(blocks, kv, _)| blocks / 4 * kv * 256 * 2 * 2);
    let recurrent = recurrent_state(id).unwrap_or_default() * (1 + CHECKPOINTS);
    bytes.saturating_add(HOST_OVERHEAD + recurrent + u64::from(context) * per_token)
}

// Installed RAM alone misses other applications. Treat only free pages and
// a conservative allowance for reclaimable file cache as usable for promotion.
pub(super) async fn metal_headroom() -> u64 {
    let output = tokio::process::Command::new("/usr/bin/vm_stat")
        .env("LC_ALL", "C")
        .kill_on_drop(true)
        .output()
        .await;
    output
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| vm_headroom(&String::from_utf8_lossy(&o.stdout)))
        .unwrap_or_default()
}

fn vm_headroom(stats: &str) -> Option<u64> {
    let page_size: u64 = stats
        .lines()
        .next()?
        .split_once("page size of ")?
        .1
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let pages = |label: &str| -> Option<u64> {
        stats
            .lines()
            .find_map(|line| line.strip_prefix(label))?
            .trim()
            .trim_end_matches('.')
            .parse()
            .ok()
    };
    let cache = pages("Pages inactive:")?.min(pages("File-backed pages:")?);
    pages("Pages free:")?
        .checked_add(cache)?
        .checked_mul(page_size)
}

#[test]
fn live_headroom_limits_reclaimable_memory() {
    let stats = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 1.\nPages inactive: 10.\nFile-backed pages: 2.";
    assert_eq!(vm_headroom(stats), Some(3 * 16384));
    assert_eq!(vm_headroom("missing"), None);
}

// Keep the full advertised context for every simultaneous Metal sequence.
// Reserve recurrent checkpoints per slot and leave half of free RAM for other loads.
pub(super) fn metal_slots(id: &str, bytes: u64, context: u32, available: u64) -> u32 {
    if available == 0 || layout(id).is_none() {
        return 1;
    }
    [4, 2]
        .into_iter()
        .find(|&n| {
            context.checked_mul(n).is_some()
                && parallel_estimate(id, bytes, context, n) <= available / 2
        })
        .unwrap_or(1)
}

pub(super) fn parallel_estimate(id: &str, bytes: u64, context: u32, slots: u32) -> u64 {
    let extra = estimate(id, 0, context) - HOST_OVERHEAD;
    estimate(id, bytes, context)
        .saturating_add(extra.saturating_mul(u64::from(slots.saturating_sub(1))))
}

#[test]
fn metal_slots_respect_memory_and_context() {
    let id = "qwen/qwen3.5-2b";
    let budget = |n| 2 * parallel_estimate(id, 1 << 30, 8192, n);
    for (available, count) in [(0, 1), (budget(2) - 1, 1), (budget(2), 2), (budget(4), 4)] {
        assert_eq!(metal_slots(id, 1 << 30, 8192, available), count);
    }
    assert_eq!(metal_slots("file", 0, 8192, u64::MAX), 1);
    assert_eq!(metal_slots(id, 0, u32::MAX, u64::MAX), 1);
}

#[test]
fn context_cost_uses_only_attention_layers() {
    for (id, per_token) in [
        ("qwen/qwen3.5-0.8b", 12288),
        ("qwen/qwen3.5-4b", 32768),
        ("file", 65536),
    ] {
        assert_eq!(estimate(id, 0, 8193) - estimate(id, 0, 8192), per_token);
    }
    assert_eq!(minimum_host("file"), HOST_OVERHEAD);
    assert_eq!(minimum_host("qwen/qwen3.8-27b"), (512 + 8 * 144) << 20);
    assert_eq!(estimate("file", u64::MAX, u32::MAX), u64::MAX);
}
pub fn fits(required: u64, available: u64) -> bool {
    available == 0 || required <= available.saturating_mul(9) / 10
}
// A zero reading means unknown. A retry after device allocation failed may
// move weights and cache to the host, so it needs positive evidence of room.
pub(super) fn require_retry_budget(available: u64) -> CliResult {
    if available == 0 {
        return Err(CliError::general(INSUFFICIENT,
            "Cannot verify available host memory after GPU allocation failed. Reduce context or quantization."));
    }
    Ok(())
}

pub fn check(required: u64, available: u64) -> CliResult {
    if fits(required, available) {
        Ok(())
    } else {
        Err(CliError::general(INSUFFICIENT, format!("Insufficient memory. Estimated {required} bytes with {available} available. Stop another model or reduce context or quantization.")))
    }
}

#[derive(Clone, Copy)]
pub(super) struct HostProjection {
    pub bytes: u64,
    pub mapped: u64,
    pub shared: u64,
}

pub(super) fn resident_anon(status: &str) -> Option<u64> {
    status
        .lines()
        .find_map(|line| line.strip_prefix("RssAnon:"))
        .and_then(|value| value.trim().strip_suffix(" kB")?.trim().parse::<u64>().ok())
        .and_then(|kb| kb.checked_mul(1024))
}

impl HostProjection {
    // Pending workers have no PID before spawn or between attempts.
    pub(super) fn reserved_for(self, pid: u32) -> Reservation {
        if pid != 0 && cfg!(target_os = "linux") {
            if let Ok(status) = std::fs::read_to_string(format!("/proc/{pid}/status")) {
                let driver = if self.shared > 0 {
                    resident_gpu_memory(pid)
                } else {
                    0
                };
                return self.reserve(&status, driver);
            }
        }
        self.reserve("", 0)
    }

    // Linux already deducts resident anonymous pages from MemAvailable. Keep
    // file-backed weights reserved even when the kernel could reclaim them.
    pub(super) fn reserve(self, status: &str, driver: u64) -> Reservation {
        let resident = resident_anon(status).unwrap_or_default();
        Reservation {
            mapped: self.mapped,
            outstanding: self
                .bytes
                .saturating_sub(self.mapped)
                .saturating_sub(resident)
                .saturating_sub(driver.min(self.shared)),
        }
    }
}

#[test]
fn resident_buffers_reduce_the_reservation_but_never_release_mapped_weights() {
    let host = HostProjection {
        bytes: 10 << 20,
        mapped: 3 << 20,
        shared: 0,
    };
    assert_eq!(
        host.reserve("RssFile: 4096 kB\nRssAnon:\t2048 kB\n", 0)
            .total(),
        8 << 20
    );
    assert_eq!(host.reserve("RssAnon: 16384 kB", 0).total(), host.mapped);
    assert_eq!(host.reserve("RssAnon: unknown", 0).total(), host.bytes);
    assert_eq!(host.reserve("", 0).total(), host.bytes);
}

// A driver may expose the same buffers through several descriptors. Use
// the largest reported resident system heap, never dedicated VRAM or totals.
pub(super) fn resident_gpu_memory(pid: u32) -> u64 {
    use std::fs;
    let root = std::path::PathBuf::from(format!("/proc/{pid}"));
    fs::read_dir(root.join("fdinfo"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let device = fs::read_link(root.join("fd").join(entry.file_name())).ok()?;
            if !device.starts_with("/dev/dri") {
                return None;
            }
            fs::read_to_string(entry.path())
                .ok()?
                .lines()
                .filter_map(resident_heap)
                .max()
        })
        .max()
        .unwrap_or_default()
}

fn resident_heap(line: &str) -> Option<u64> {
    let (key, value) = line.split_once(':')?;
    if !matches!(
        key,
        "drm-resident-gtt" | "drm-memory-gtt" | "drm-resident-system" | "drm-resident-system0"
    ) {
        return None;
    }
    let mut fields = value.split_whitespace();
    let size = fields.next()?.parse::<u64>().ok()?;
    size.checked_mul(match fields.next() {
        Some("KiB") => 1024,
        Some("MiB") => 1 << 20,
        None => 1,
        _ => return None,
    })
}

#[test]
fn shared_memory_credit_is_bounded_by_the_selected_heap() {
    let host = HostProjection {
        bytes: 10 << 20,
        mapped: 1 << 20,
        shared: 4 << 20,
    };
    let status = "RssAnon: 2048 kB";
    let driver = resident_heap("drm-resident-gtt: 3072 KiB").unwrap();
    assert_eq!(host.reserve(status, driver).total(), 5 << 20);
    assert_eq!(host.reserve(status, 8 << 20).total(), 4 << 20);
    assert_eq!(host.reserve(status, 0).total(), 8 << 20);
    assert_eq!(resident_heap("drm-resident-system0: 3 MiB"), Some(driver));
    assert_eq!(resident_heap("drm-resident-vram: 3 MiB"), None);
    assert_eq!(resident_heap("drm-total-gtt: 3 MiB"), None);
    assert_eq!(resident_heap("drm-resident-gtt: invalid"), None);
}

fn host_budget(host: u64, reserved: u64) -> u64 {
    if host == 0 {
        0
    } else {
        host.saturating_sub(reserved).max(1)
    }
}

// Mapped weights can already appear in the cgroup working set. Future
// buffers (including context snapshots) have not been charged there yet.
#[derive(Default, Clone, Copy)]
pub(super) struct Reservation {
    pub mapped: u64,
    pub outstanding: u64,
}

impl Reservation {
    fn total(self) -> u64 {
        self.mapped.saturating_add(self.outstanding)
    }
}

pub(super) fn available_memory(reserved: Reservation) -> u64 {
    #[cfg(target_os = "macos")]
    {
        static RAM: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| {
            std::process::Command::new("/usr/sbin/sysctl")
                .args(["-n", "hw.memsize"])
                .output()
                .ok()
                .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse().ok())
                .unwrap_or_default()
        });
        host_budget(*RAM, reserved.total())
    }
    #[cfg(not(target_os = "macos"))]
    {
        linux_budget(reserved)
    }
}
#[cfg(not(target_os = "macos"))]
fn linux_budget(reserved: Reservation) -> u64 {
    use std::{fs, path::Path};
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
    let mut budget = host_budget(host, reserved.total());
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
                working_set(current, &stats, reserved.mapped)
            });
            budget = headroom(budget, Some(cap), used, reserved.outstanding);
        }
    }
    budget
}
// A just-downloaded GGUF is already charged to memory.current. Discount
// clean inactive file pages that the kernel can reclaim under pressure.
#[cfg(any(test, not(target_os = "macos")))]
fn working_set(current: u64, stats: &str, mapped_weights: u64) -> u64 {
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
    let mapped = count("file_mapped").min(mapped_weights);
    let reclaimable = inactive
        .saturating_sub(mapped.saturating_sub(count("active_file")))
        .saturating_sub(count("file_dirty"))
        .saturating_sub(count("file_writeback"));
    current.saturating_sub(reclaimable)
}
#[cfg(any(test, not(target_os = "macos")))]
fn headroom(host: u64, limit: Option<u64>, used: Option<u64>, outstanding: u64) -> u64 {
    // Zero denotes an unknown budget elsewhere. Keep a known exhausted budget finite.
    let remaining = limit.map(|cap| {
        cap.saturating_sub(used.unwrap_or_default())
            .saturating_sub(outstanding)
            .max(1)
    });
    if host == 0 {
        return remaining.unwrap_or_default();
    }
    host.min(remaining.unwrap_or(u64::MAX))
}

#[test]
fn memory_budget_accounts_for_existing_cgroup_usage() {
    assert_eq!(headroom(100, Some(75), Some(25), 0), 50);
    assert_eq!(headroom(20, Some(75), Some(25), 0), 20);
    assert_eq!(headroom(100, Some(75), Some(80), 0), 1);
    assert_eq!(headroom(100, None, Some(25), 0), 100);
}

#[test]
fn cgroup_reserves_future_buffers_only_until_they_become_resident() {
    let host = HostProjection {
        bytes: 10 << 20,
        mapped: 3 << 20,
        shared: 0,
    };
    for mib in [0, 2, 7] {
        let reservation = host.reserve(&format!("RssAnon: {} kB", mib * 1024), 0);
        let used = working_set(
            (3 + mib) << 20,
            "file_mapped 3145728\ninactive_file 3145728",
            reservation.mapped,
        );
        assert_eq!(
            headroom(
                64 << 20,
                Some(16 << 20),
                Some(used),
                reservation.outstanding
            ),
            6 << 20
        );
        assert_eq!(
            headroom(64 << 20, Some(9 << 20), Some(used), reservation.outstanding),
            1
        );
    }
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
        assert_eq!(headroom(host, Some(16), Some(used), 0), 8);
        assert_eq!(headroom(host_budget(13, 8), Some(16), Some(used), 0), 5);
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
