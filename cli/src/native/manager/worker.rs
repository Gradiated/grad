//! One inference child and its Unix socket, owners and idle lifetime.
use super::*;
use std::{collections::BTreeSet, io::Write};
use tokio::process::Child;

// The bundled macOS llama-server reports placement at startup. Keep only the
// layer counts, never request text. An unknown log format leaves device=auto.
async fn observe_offload(
    mut pipe: impl tokio::io::AsyncRead + Unpin,
    result: Arc<std::sync::OnceLock<(u32, u32)>>,
) {
    use tokio::io::AsyncReadExt;
    let mut buffer = [0; 4096];
    let mut tail = 0;
    while let Ok(n) = pipe.read(&mut buffer[tail..]).await {
        if n == 0 {
            return;
        }
        let data = &buffer[..tail + n];
        if let Some(counts) = String::from_utf8_lossy(data)
            .lines()
            .find_map(offload_counts)
        {
            let _ = result.set(counts);
            break;
        }
        let end = data.len();
        tail = end.min(96);
        buffer.copy_within(end - tail..end, 0);
    }
    // Drain verbose diagnostics even if the initial read failed.
    let _ = tokio::io::copy(&mut pipe, &mut tokio::io::sink()).await;
}

fn offload_counts(line: &str) -> Option<(u32, u32)> {
    let (_, summary) = line.split_once("load_tensors: offloaded ")?;
    let (counts, _) = summary.split_once(" layers to GPU")?;
    let (used, total) = counts.split_once('/')?;
    let (used, total) = (used.parse().ok()?, total.parse().ok()?);
    (total > 0 && used <= total).then_some((used, total))
}

#[tokio::test]
async fn placement_uses_only_valid_worker_reports() {
    for (counts, expected) in [
        ("25/25", Some((25, 25))),
        ("0/25", Some((0, 25))),
        ("3/2", None),
        ("unknown", None),
    ] {
        let data = format!(
            "{}load_tensors: offloaded {counts} layers to GPU\n",
            " ".repeat(4080)
        );
        let result = Arc::new(std::sync::OnceLock::new());
        observe_offload(data.as_bytes(), result.clone()).await;
        assert_eq!(result.get().copied(), expected);
    }
}

// Drain the managed worker's diagnostics without retaining paths or prompts.
// A bad model or unsupported flag should not trigger another expensive load.
async fn device_allocation_failed(mut stderr: impl tokio::io::AsyncRead + Unpin) -> bool {
    use tokio::io::AsyncReadExt;
    let mut buffer = [0; 8192];
    let mut tail = 0;
    while let Ok(n) = stderr.read(&mut buffer[tail..]).await {
        if n == 0 {
            break;
        }
        let len = n + tail;
        let text = String::from_utf8_lossy(&buffer[..len]).to_ascii_lowercase();
        if text.lines().any(|line| {
            let host_buffer = line.match_indices("_host").any(|(pos, _)| {
                let token = line[..pos]
                    .rsplit(char::is_whitespace)
                    .next()
                    .unwrap_or_default();
                let name = token.trim_end_matches(|c: char| c.is_ascii_digit());
                !name.contains('/')
                    && (name.ends_with("cuda") || name.ends_with("vulkan") || name.ends_with("vk"))
            });
            if host_buffer
                || [
                    "cudamallochost",
                    "cudahostalloc",
                    "pinned memory",
                    "cpu buffer",
                    "outofhostmemory",
                ]
                .iter()
                .any(|host| line.contains(host))
            {
                return false;
            }
            line.contains("outofdevicememory")
                || ((line.contains("cuda") || line.contains("vulkan"))
                    && (line.contains("out of memory")
                        || line.contains("failed to allocate")
                        || line.contains("allocation failed")))
        }) {
            return true;
        }
        tail = len.min(256);
        buffer.copy_within(len - tail..len, 0);
    }
    false
}

#[tokio::test]
async fn retry_only_device_allocation_failures() {
    use tokio::io::AsyncWriteExt;
    let (mut writer, reader) = tokio::io::duplex(128);
    writer
        .write_all(b"cudaMalloc failed: out of memory\n")
        .await
        .unwrap();
    assert!(
        tokio::time::timeout(Duration::from_secs(1), device_allocation_failed(reader))
            .await
            .unwrap()
    );
    for line in [
        "cudaMalloc failed: out of memory",
        "vk::Device::allocateMemory: ErrorOutOfDeviceMemory",
        "failed to allocate CUDA0 buffer",
        "failed to allocate CUDA0 buffer for /models/my_host_model.gguf",
        "failed to allocate Vulkan0 buffer for /models/vk_host.gguf",
    ] {
        assert!(device_allocation_failed(line.as_bytes()).await);
    }
    for line in [
        "CUDA0: GPU\nfailed to allocate CPU buffer",
        "failed to allocate CUDA_Host buffer",
        "alloc_tensor_range: failed to allocate Vulkan_Host buffer of size 42",
        "failed to allocate Vulkan0_Host buffer",
        "failed to allocate Vulkan12_Host buffer",
        "ggml_backend_vk_host_buffer_type_alloc_buffer: vulkan failed to allocate buffer",
        "ggml_vk_host_malloc: Vulkan out of memory",
        "cudaMallocHost failed: out of memory",
        "ggml_backend_cuda_host_buffer_type_alloc_buffer: failed to allocate pinned memory",
        "invalid GGUF",
        "unknown option",
    ] {
        assert!(!device_allocation_failed(line.as_bytes()).await);
    }
}

#[derive(PartialEq, Eq)]
struct FileRevision {
    device: u64,
    inode: u64,
    bytes: u64,
    changed: (i64, i64),
}

// Count the model's remaining mappings, including nonresident pages.
// Some filesystems report different device numbers in stat and procfs.
// Without a positive match there is no evidence that weights left RAM.
#[cfg(target_os = "linux")]
impl FileRevision {
    fn mapped_bytes(&self, maps: &str) -> Option<u64> {
        let device = format!(
            "{:02x}:{:02x}",
            libc::major(self.device),
            libc::minor(self.device)
        );
        let inode = self.inode.to_string();
        let mut total = 0u64;
        for line in maps.lines() {
            let mut fields = line.split_ascii_whitespace();
            let range = fields.next()?;
            let dev = fields.nth(2)?;
            let ino = fields.next()?;
            if dev == device && ino == inode {
                let (start, end) = range.split_once('-')?;
                let start = u64::from_str_radix(start, 16).ok()?;
                let end = u64::from_str_radix(end, 16).ok()?;
                total = total.checked_add(end.checked_sub(start)?)?;
            }
        }
        (total > 0).then_some(total)
    }

    fn refine_spill(
        &self,
        maps: &str,
        status: &str,
        adapter: u64,
        host: &mut memory::HostProjection,
    ) {
        let (Some(mapped), Some(anon)) = (self.mapped_bytes(maps), memory::resident_anon(status))
        else {
            return;
        };
        let base = host.mapped.saturating_sub(adapter).min(self.bytes);
        let unmapped = base.saturating_sub(mapped);
        host.mapped -= unmapped;
        // The runtime can repack weights into anonymous CPU buffers. Count
        // live RAM as a floor, since it also includes projected KV and scratch.
        let live = host.mapped.saturating_add(anon);
        host.bytes = live.clamp(host.bytes - unmapped, host.bytes);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn adaptive_load_needs_matching_mappings_and_counts_repacked_weights() {
    let weights = FileRevision {
        device: libc::makedev(8, 1),
        inode: 42,
        bytes: 16 << 30,
        changed: (0, 0),
    };
    let project = |maps, status| {
        let mut host = memory::HostProjection {
            bytes: 19 << 30,
            mapped: 17 << 30,
            shared: 0,
        };
        weights.refine_spill(maps, status, 1 << 30, &mut host);
        (host.mapped >> 30, host.bytes >> 30)
    };
    let maps = "100000000-140000000 r--p 00000000 08:01 42 /weights file
200000000-240000000 r--p 40000000 08:01 42 /weights file
300000000-340000000 r--p 00000000 08:02 42 /other
400000000-440000000 r--p 00000000 08:01 43 /other";
    let status = "RssAnon: 1048576 kB";
    for bad in [
        "",
        "invalid",
        "0-x r--p 00000000 08:01 42",
        "1000-2000 r--p 00000000 08:02 42 /weights file",
        "1000-2000 r--p 00000000 08:01 43 /other",
    ] {
        assert_eq!(project(bad, status), (17, 19));
    }
    assert_eq!(project(maps, "RssAnon: unknown"), (17, 19));
    assert_eq!(project(maps, status), (3, 5));
    assert_eq!(project(maps, "RssAnon: 8388608 kB"), (3, 11));
    assert_eq!(project(maps, "RssAnon: 20971520 kB"), (3, 19));
}

#[derive(PartialEq, Eq)]
pub(super) struct Revision {
    pub(super) bytes: u64,
    files: Vec<FileRevision>,
}
impl Revision {
    pub(super) fn reservation(&self, spec: &Spec) -> u64 {
        if cfg!(target_os = "macos") {
            spec.estimated_bytes(self.bytes)
        } else {
            self.bytes
        }
    }
    // If device discovery fails, reserve the same host estimate used for
    // admission. Mapped weights and future buffers affect cgroups differently.
    pub(super) fn startup_host(
        &self,
        spec: &Spec,
        placement: Option<&assets::gpu::Placement>,
    ) -> Option<memory::HostProjection> {
        if let Some(host) = placement.and_then(|p| p.host.or(p.spill_ceiling)) {
            return Some(host);
        }
        assets::gpu::can_offload(spec).then(|| memory::HostProjection {
            bytes: spec.estimated_bytes(self.bytes),
            mapped: self.bytes,
            shared: 0,
        })
    }

    pub(super) fn read(spec: &Spec) -> CliResult<Self> {
        use std::os::unix::fs::MetadataExt;
        let mut files = vec![];
        let mut bytes = 0;
        let mut add = |path: &Path| -> CliResult {
            let m = path.metadata()?;
            bytes += m.len();
            files.push(FileRevision {
                device: m.dev(),
                inode: m.ino(),
                bytes: m.len(),
                changed: (m.ctime(), m.ctime_nsec()),
            });
            Ok(())
        };
        if spec.execution == Execution::Mlx {
            for name in assets::mlx::members(&spec.model, &spec.quant)? {
                add(&spec.path.join(name))?;
            }
        } else {
            add(&spec.path)?;
            if let Some(path) = &spec.adapter {
                add(path)?;
            }
        }
        Ok(Self { bytes, files })
    }
}
pub(in crate::native) struct Worker {
    revision: Revision,
    pub(super) managed_runtime: Option<String>,
    projection: Option<memory::HostProjection>,
    pub(super) placement: Option<String>,
    pub(super) offload: Arc<std::sync::OnceLock<(u32, u32)>>,
    pub(super) slots: u32,
    pub(super) worker_env: BTreeMap<String, String>,
    _weights: Vec<fs::File>,
    _reservation: Option<fs::File>,
    child: Child,
    // Loads follow the registration. Generations also pin the worker revision.
    pub(super) registration: tokio::sync::watch::Sender<()>,
    pub(super) generation: tokio::sync::watch::Sender<()>,
    handle: Arc<Handle>,
    pub(super) spec: Spec,
    owners: BTreeSet<u32>,
    sessions: BTreeSet<u32>,
    detached: bool,
    named: bool,
    pub(super) evict_after_loads: bool,
    // Local to this launch. A replacement starts with a clean retry history.
    pub(super) last_restart_failure: Option<Instant>,
    last: Instant,
}
pub(in crate::native) struct Handle {
    pub client: super::super::transport::Client,
    pub slot: Arc<tokio::sync::Semaphore>,
    _directory: tempfile::TempDir,
}
impl Worker {
    pub(super) fn pid(&self) -> Option<u32> {
        self.child.id()
    }

    pub(in crate::native) fn acquire(&mut self) -> Arc<Handle> {
        self.last = Instant::now();
        self.handle.clone()
    }

    // Only the public listener resolves a mutable name. Internal requests
    // and saved chats always address the immutable worker registration.
    pub(super) fn id(&self, public: bool) -> &str {
        if public && self.named && self.public() {
            if let Some(name) = model::version_name(&self.spec.model) {
                return name;
            }
        }
        &self.spec.model
    }

    pub(super) fn attach(&mut self, access: Access) {
        if let Access::Serve { named, .. } = access {
            self.named = named;
        }
        match access {
            Access::Session { owner } => {
                self.sessions.insert(owner);
            }
            Access::Serve {
                owner: Some(pid), ..
            } => {
                self.owners.insert(pid);
            }
            Access::Serve { owner: None, .. } => self.detached = true,
        }
        self.last = Instant::now();
    }

    /// The last foreground server exits immediately unless a client still owns the worker.
    pub(super) fn release(&mut self, owner: u32) -> bool {
        self.sessions.remove(&owner);
        self.owners.remove(&owner) && !self.pinned() && self.pending_loads() == 0
    }

    pub(in crate::native) async fn stop(mut self) -> CliResult {
        self.child.kill().await?;
        Ok(())
    }

    fn host_bytes(&self) -> u64 {
        memory::parallel_estimate(
            self.spec.base.as_ref().unwrap_or(&self.spec.model),
            self.revision.bytes,
            self.spec.context,
            self.slots,
        )
    }
    pub(super) fn settings(&self) -> plan::Settings {
        plan::Settings {
            managed_runtime: self.managed_runtime.clone(),
            execution: self.spec.execution,
            context: self.spec.context,
            quant: self.spec.quant.clone(),
            // The OS already charges live CPU buffers to available RAM. A
            // replacement reclaims those too, but never GPU-resident weights.
            estimated_bytes: if self.pid().is_none() {
                0
            } else if self.placement.is_some() {
                self.projection
                    .map_or_else(|| self.revision.reservation(&self.spec), |host| host.bytes)
            } else {
                self.host_bytes()
            },
            in_use: self.pinned(),
        }
    }

    pub(super) fn public(&self) -> bool {
        self.detached || !self.owners.is_empty()
    }
    fn active(&self) -> bool {
        Arc::strong_count(&self.handle) > 1
    }
    // A queued generation is visible in ps, but owns no handle yet.
    // Replacing the revision cancels it instead of blocking the reload.
    pub(super) fn requests(&self) -> (usize, usize) {
        let active = (self.slots as usize).saturating_sub(self.handle.slot.available_permits());
        // Each live request holds one handle, including while waiting for a slot.
        let requests = Arc::strong_count(&self.handle).saturating_sub(1);
        (
            active,
            requests.saturating_sub(active) + self.generation.receiver_count(),
        )
    }
    pub(super) fn busy(&self) -> bool {
        self.active() || self.generation.receiver_count() > 0
    }
    pub(super) fn pending_loads(&self) -> usize {
        self.registration.receiver_count()
    }
    pub(super) fn reserved(&self) -> memory::Reservation {
        let Some(pid) = self.pid() else {
            return memory::Reservation::default();
        };
        let Some(host) = self.projection else {
            return memory::Reservation {
                mapped: if cfg!(target_os = "macos") {
                    self.host_bytes()
                } else {
                    self.revision.reservation(&self.spec)
                },
                outstanding: 0,
            };
        };
        host.reserved_for(pid)
    }
    pub(super) fn matches(
        &self,
        spec: &Spec,
        revision: &Revision,
        env: &BTreeMap<String, String>,
    ) -> bool {
        // An explicit path to a cached runtime still uses its device mask.
        (spec.execution != Execution::LlamaCpp
            || assets::gpu::same_devices(&spec.binary, &self.worker_env, env))
            && self.spec.execution == spec.execution
            && self.spec.binary == spec.binary
            && self.spec.model == spec.model
            && self.spec.path == spec.path
            && self.spec.adapter == spec.adapter
            && self.spec.version == spec.version
            && self.spec.quant == spec.quant
            && self.spec.context == spec.context
            && &self.revision == revision
    }
    // Only an explicit serve may reconfigure a detached endpoint. A
    // foreground owner or an attached session keeps its original launch.
    pub(super) fn can_replace(&mut self, access: Access) -> bool {
        // Recovery can race the periodic sweep after a foreground process dies.
        self.reap_owners();
        self.owners.is_empty()
            && !self.has_clients()
            && (!self.detached || matches!(access, Access::Serve { .. }))
    }

    fn has_clients(&self) -> bool {
        self.active() || !self.sessions.is_empty()
    }
    // Only owners and acquired clients pin a revision. Queued work
    // keeps the registration alive but can be cancelled by replacement.
    pub(super) fn pinned(&self) -> bool {
        self.public() || self.has_clients()
    }

    pub(super) fn idle(&self) -> bool {
        !self.pinned() && self.pending_loads() == 0 && self.generation.receiver_count() == 0
    }

    // An explicit load can still supply new weights. A successful load
    // replaces this worker, otherwise the sweep finishes eviction even
    // when the final waiter is cancelled or fails validation.
    pub(super) fn defer_eviction(&mut self) -> bool {
        self.evict_after_loads = self.pending_loads() > 0;
        self.evict_after_loads
    }
    pub(super) fn exited(&mut self) -> bool {
        self.child.try_wait().ok().flatten().is_some()
    }

    pub(super) fn inherit_owners(&mut self, old: &mut Self) {
        self.owners = std::mem::take(&mut old.owners);
        self.sessions = std::mem::take(&mut old.sessions);
        self.detached = old.detached;
        self.named = old.named;
        std::mem::swap(&mut self.registration, &mut old.registration);
        // Queued requests follow the same model through launch-only changes.
        // Never forward one to different weights, context or executable.
        if self.matches(&old.spec, &old.revision, &old.worker_env) {
            std::mem::swap(&mut self.generation, &mut old.generation);
        }
    }

    fn reap_owners(&mut self) {
        let alive = |pid: &u32| {
            rustix::process::Pid::from_raw(*pid as i32)
                .is_some_and(|p| rustix::process::test_kill_process(p).is_ok())
        };
        self.owners.retain(alive);
        self.sessions.retain(alive);
    }

    pub(super) fn retain(&mut self) -> bool {
        self.reap_owners();
        if self.evict_after_loads {
            return self.pending_loads() > 0;
        }
        if self.has_clients() {
            self.last = Instant::now()
        }
        let exited = self.exited();
        !self.idle() || (!exited && self.last.elapsed() < Duration::from_secs(300))
    }
    pub(super) async fn spawn(
        spec: Spec,
        revision: Revision,
        worker_env: BTreeMap<String, String>,
        state: Option<(&Shared, &Pending)>,
        reservation: Option<fs::File>,
    ) -> CliResult<Self> {
        let mut weights = Vec::new();
        for path in std::iter::once(&spec.path).chain(spec.adapter.iter()) {
            let file = fs::File::open(path)?;
            file.try_lock_shared()
                .map_err(|_| err("Model weights are being removed. Retry the load."))?;
            weights.push(file);
        }
        let directory = tempfile::Builder::new()
            .prefix("grad-model-")
            .tempdir_in(socket()?.parent().unwrap())?;
        let path = directory.path().join("model.sock");
        let (mut cmd, client) = launch::worker(&spec, &path, &worker_env)?;
        let required = spec.estimated_bytes(revision.bytes);
        // The GGUF revision already captured the adapter after the base file.
        let adapter = revision.files.get(1).map_or(0, |file| file.bytes);
        let headroom = async || match state {
            Some((manager, _)) => manager.lock().await.available(Default::default()),
            None => memory::available_memory(Default::default()),
        };
        let available = headroom().await;
        let gpu = assets::gpu::place(&mut cmd, &spec, required, available, adapter, None).await?;
        let mut slots = gpu.as_ref().map_or(1, |p| p.slots);
        #[cfg(target_os = "linux")]
        let spill_ceiling = gpu.as_ref().and_then(|p| p.spill_ceiling);
        let mut projection = revision.startup_host(&spec, gpu.as_ref());
        memory::check(projection.map_or(required, |host| host.bytes), available)?;
        let (mut placement, retry) = match gpu {
            Some(plan) => (Some(plan.devices), plan.retry),
            None => (None, false),
        };
        let spawn = |mut cmd: tokio::process::Command,
                     slots: u32,
                     host: Option<memory::HostProjection>|
         -> CliResult<Child> {
            if spec.execution != Execution::Mlx {
                cmd.arg("--ctx-size")
                    .arg((spec.context * slots).to_string())
                    .arg("--parallel")
                    .arg(slots.to_string());
            }
            cmd.stdin(Stdio::null())
                .stdout(Stdio::null())
                .kill_on_drop(true);
            // Custom binaries may spawn long-lived helpers. Only Grad's own
            // workers should inherit the shared reservation across exec.
            let shared = reservation
                .as_ref()
                .filter(|_| spec.managed)
                .map(fs::File::try_clone)
                .transpose()?;
            launch::bind_lifetime(&mut cmd, shared);
            let child = cmd.spawn()?;
            if let Some((_, pending)) = state {
                pending.set_child(child.id(), host);
            }
            Ok(child)
        };
        let observe = cfg!(all(target_os = "macos", target_arch = "aarch64"))
            && spec.managed
            && spec.execution == Execution::LlamaCpp
            && !retry;
        if observe && placement.is_none() {
            let id = spec.base.as_ref().unwrap_or(&spec.model);
            let live = memory::metal_headroom().await;
            slots = memory::metal_slots(id, revision.bytes, spec.context, available.min(live));
            if slots > 1 {
                projection = Some(memory::HostProjection {
                    bytes: memory::parallel_estimate(id, revision.bytes, spec.context, slots),
                    mapped: revision.bytes,
                    shared: 0,
                });
            }
        }
        if observe {
            // Level 4 includes the loader's offload summary in our macOS build.
            cmd.args(["--log-verbosity", "4"]);
        }
        cmd.stderr(if retry || observe {
            Stdio::piped()
        } else {
            Stdio::null()
        });
        let mut child = spawn(cmd, slots, projection)?;
        let offload = Arc::new(std::sync::OnceLock::new());
        if observe {
            if let Some(pipe) = child.stderr.take() {
                tokio::spawn(observe_offload(pipe, offload.clone()));
            }
        }
        let mut diagnostics = child.stderr.take().map(|mut pipe| {
            // Signal as soon as the error appears. A helper may inherit stderr
            // and keep it open after the worker exits.
            let (send, receive) = tokio::sync::oneshot::channel();
            tokio::spawn(async move {
                let failed = device_allocation_failed(&mut pipe).await;
                let _ = send.send(failed);
                if failed {
                    let _ = tokio::io::copy(&mut pipe, &mut tokio::io::sink()).await;
                }
            });
            receive
        });
        let startup = Duration::from_secs(180);
        let mut deadline = Instant::now() + startup;
        loop {
            if let Some(exit) = child.try_wait()? {
                use std::os::unix::process::ExitStatusExt;
                if let Some((_, pending)) = state {
                    pending.set_child(None, projection);
                }
                let retry = match diagnostics.take() {
                    Some(reader) if !exit.success() && exit.signal() != Some(libc::SIGBUS) => {
                        matches!(
                            tokio::time::timeout(Duration::from_secs(1), reader).await,
                            Ok(Ok(true))
                        )
                    }
                    _ => false,
                };
                if retry {
                    // VRAM may have changed since the full-offload probe.
                    // Retry once with a fresh, measured split at the same context.
                    let (mut fallback, _) = launch::worker(&spec, &path, &worker_env)?;
                    let plan = assets::gpu::place(
                        &mut fallback,
                        &spec,
                        required,
                        headroom().await,
                        adapter,
                        placement.as_deref().map(|devices| (slots, devices)),
                    )
                    .await?;
                    if let Some(plan) = plan {
                        projection = plan.host;
                        let available = headroom().await;
                        memory::require_retry_budget(available)?;
                        memory::check(projection.map_or(required, |host| host.bytes), available)?;
                        if path.try_exists()? {
                            fs::remove_file(&path)?;
                        }
                        placement = Some(plan.devices);
                        fallback.stderr(Stdio::null());
                        slots = plan.slots;
                        child = spawn(fallback, slots, projection)?;
                        deadline = Instant::now() + startup;
                        continue;
                    }
                }
                let hint = if exit.signal() == Some(libc::SIGBUS) {
                    "A model or runtime file may be incomplete. Verify file sizes and checksums, then re-download any damaged files."
                } else {
                    "Check the weights, available memory and runtime compatibility."
                };
                return Err(err(format!(
                    "Model worker exited during startup ({exit}). {hint}"
                )));
            }
            if client.ready().await {
                break;
            }
            if Instant::now() > deadline {
                return Err(err("Timed out loading the model"));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        if Revision::read(&spec)? != revision {
            return Err(err(
                "Model file changed while loading. Retry with the updated file.",
            ));
        }
        #[cfg(target_os = "linux")]
        if let (Some(mut host), Some(pid)) = (spill_ceiling, child.id()) {
            if let (Ok(maps), Ok(status)) = (
                fs::read_to_string(format!("/proc/{pid}/maps")),
                fs::read_to_string(format!("/proc/{pid}/status")),
            ) {
                revision.files[0].refine_spill(&maps, &status, adapter, &mut host);
                projection = Some(host);
            }
        }
        record(&spec.model, "loaded");
        Ok(Self {
            child,
            evict_after_loads: false,
            last_restart_failure: None,
            registration: Default::default(),
            generation: Default::default(),
            worker_env,
            projection,
            placement,
            offload,
            slots,
            _weights: weights,
            _reservation: reservation,
            revision,
            // A running process can outlive the cache directory and its symlinks.
            // Keep the runtime identified at admission. Trials are never published.
            managed_runtime: state
                .and_then(|(_, pending)| pending.settings.managed_runtime.clone()),
            spec,
            handle: Arc::new(Handle {
                client,
                slot: Arc::new(tokio::sync::Semaphore::new(slots as usize)),
                _directory: directory,
            }),
            owners: Default::default(),
            sessions: Default::default(),
            detached: false,
            named: false,
            last: Instant::now(),
        })
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
        record(&self.spec.model, "stopped")
    }
}
fn record(model: &str, event: &str) {
    let Ok(dir) = root() else { return };
    let path = dir.join("events.jsonl");
    if path.metadata().is_ok_and(|m| m.len() > 1024 * 1024) {
        let _ = fs::rename(&path, dir.join("events.old"));
    }
    if let Ok(mut f) = fs::OpenOptions::new().append(true).create(true).open(path) {
        let _ = writeln!(
            f,
            "{}",
            json!({"model":model,"event":event,"unix_seconds":std::time::UNIX_EPOCH.elapsed().unwrap_or_default().as_secs()})
        );
    }
}
