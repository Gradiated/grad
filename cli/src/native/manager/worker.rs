//! One llama-server child and its Unix socket, owners and idle lifetime.
use super::*;
use std::{collections::BTreeSet, io::Write};
use tokio::process::{Child, Command};

// This profile was measured on 16 AVX-512 CPUs without SMT. Leave other
// topologies (including unknown SMT status) to llama.cpp's own thread sizing.
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
fn tuned_cpu(threads: usize, avx512: bool, smt_active: Option<&str>) -> bool {
    threads == 16 && avx512 && smt_active.map(str::trim) == Some("0")
}

fn tune_worker(cmd: &mut Command, managed: bool, tuned_cpu: bool) {
    if !managed {
        return;
    }
    // Recurrent checkpoints can each cost tens of MiB, even with --cache-ram 0.
    // Keep recent turns fast and recompute older branches from the prompt.
    cmd.args(["--ctx-checkpoints", "8"]);
    if tuned_cpu {
        // Decode saturates bandwidth before prefill. Keep weights file-backed
        // instead of retaining a second packed copy on this CPU build.
        cmd.args(["--threads", "8", "--threads-batch", "12", "--no-repack"]);
    }
}

#[test]
fn managed_workers_bound_checkpoints_independently_of_cpu_tuning() {
    let args = |managed, tuned| {
        let mut cmd = Command::new("llama-server");
        tune_worker(&mut cmd, managed, tuned);
        cmd.as_std()
            .get_args()
            .map(|arg| arg.to_owned())
            .collect::<Vec<_>>()
    };
    assert!(!tuned_cpu(8, true, Some("0")));
    assert!(!tuned_cpu(96, true, Some("0")));
    assert!(!tuned_cpu(16, false, Some("0")));
    assert!(!tuned_cpu(16, true, Some("1")));
    assert!(!tuned_cpu(16, true, None));
    assert!(tuned_cpu(16, true, Some("0\n")));
    assert!(args(false, true).is_empty());
    assert_eq!(args(true, false), ["--ctx-checkpoints", "8"]);
    let wide = args(true, true);
    assert_eq!(&wide[..2], ["--ctx-checkpoints", "8"]);
    assert_eq!(
        &wide[2..],
        ["--threads", "8", "--threads-batch", "12", "--no-repack"]
    );
}

#[derive(PartialEq, Eq)]
pub(super) struct Revision {
    device: u64,
    inode: u64,
    pub(super) bytes: u64,
    // Prefer a conservative reload on chmod over silently reusing stale weights
    // when sync tools restore the original size and modification time.
    changed: (i64, i64),
}
impl Revision {
    pub(super) fn reservation(&self, context: u32) -> u64 {
        if cfg!(target_os = "macos") {
            memory::estimate(self.bytes, context)
        } else {
            self.bytes
        }
    }

    pub(super) fn read(path: &Path) -> CliResult<Self> {
        use std::os::unix::fs::MetadataExt;
        let m = path.metadata()?;
        Ok(Self {
            device: m.dev(),
            inode: m.ino(),
            bytes: m.len(),
            changed: (m.ctime(), m.ctime_nsec()),
        })
    }
}
pub(super) struct Worker {
    revision: Revision,
    pub(super) worker_env: BTreeMap<String, String>,
    _weights: fs::File,
    child: Child,
    // Loads follow the registration. Generations also pin the worker revision.
    pub(super) registration: tokio::sync::watch::Sender<()>,
    pub(super) generation: tokio::sync::watch::Sender<()>,
    handle: Arc<Handle>,
    pub(super) spec: Spec,
    owners: BTreeSet<u32>,
    sessions: BTreeSet<u32>,
    detached: bool,
    evict_after_loads: bool,
    // Snapshot before queuing so fresh requests can retry a failed launch.
    pub(super) restart_failures: u64,
    last: Instant,
}
pub(in crate::native) struct Handle {
    pub client: reqwest::Client,
    pub slot: Arc<tokio::sync::Semaphore>,
    _directory: tempfile::TempDir,
}
impl Worker {
    pub(super) fn pid(&self) -> Option<u32> {
        self.child.id()
    }

    pub(super) fn acquire(&mut self) -> Arc<Handle> {
        self.last = Instant::now();
        self.handle.clone()
    }

    pub(super) fn attach(&mut self, access: Access) {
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

    pub(super) async fn stop(mut self) -> CliResult {
        self.child.kill().await?;
        Ok(())
    }

    pub(super) fn settings(&self) -> plan::Settings {
        plan::Settings {
            context: self.spec.context,
            quant: self.spec.quant.clone(),
            estimated_bytes: self.pid().map_or(0, |_| {
                memory::estimate(self.revision.bytes, self.spec.context)
            }),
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
    pub(super) fn busy(&self) -> bool {
        self.active() || self.generation.receiver_count() > 0
    }
    pub(super) fn pending_loads(&self) -> usize {
        self.registration.receiver_count()
    }
    pub(super) fn reserved(&self) -> u64 {
        if self.pid().is_none() {
            return 0;
        }
        self.revision.reservation(self.spec.context)
    }
    pub(super) fn matches(&self, spec: &Spec, revision: &Revision) -> bool {
        // The same executable can be selected automatically or by explicit path.
        self.spec.binary == spec.binary
            && self.spec.model == spec.model
            && self.spec.path == spec.path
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
        self.restart_failures = old.restart_failures;
        std::mem::swap(&mut self.registration, &mut old.registration);
        // Queued requests follow the same model through launch-only changes.
        // Never forward one to different weights, context or executable.
        if self.matches(&old.spec, &old.revision) {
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
    ) -> CliResult<Self> {
        let weights = fs::File::open(&spec.path)?;
        weights
            .try_lock_shared()
            .map_err(|_| err("Model weights are being removed. Retry the load."))?;
        let directory = tempfile::Builder::new()
            .prefix("grad-model-")
            .tempdir_in(socket()?.parent().unwrap())?;
        let path = directory.path().join("model.sock");
        let binary = &spec.binary;
        let client = client_at(&path)?;
        let mut cmd = Command::new(binary);
        cmd.envs(&worker_env);
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let tuned = tuned_cpu(
            std::thread::available_parallelism().map_or(1, usize::from),
            std::is_x86_feature_detected!("avx512f"),
            fs::read_to_string("/sys/devices/system/cpu/smt/active")
                .ok()
                .as_deref(),
        );
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let tuned = false;
        tune_worker(&mut cmd, spec.managed, tuned);
        let library_var = if cfg!(target_os = "macos") {
            "DYLD_LIBRARY_PATH"
        } else {
            "LD_LIBRARY_PATH"
        };
        let mut dirs = vec![binary
            .parent()
            .ok_or_else(|| err("Invalid runtime path"))?
            .to_owned()];
        if let Some(existing) = worker_env.get(library_var) {
            dirs.extend(std::env::split_paths(existing).filter(|p| !p.as_os_str().is_empty()));
        }
        // A directory containing ':' cannot be represented in a Unix search path.
        // Leave the original search path intact and let the runtime use its rpath.
        if let Ok(paths) = std::env::join_paths(dirs) {
            cmd.env(library_var, paths);
        }
        cmd.arg("-m")
            .arg(&spec.path)
            .arg("--host")
            .arg(&path)
            .args([
                "--alias",
                &spec.model,
                "--ctx-size",
                &spec.context.to_string(),
                "--parallel",
                "1",
                "--no-webui",
                "--no-slots",
                "--no-mmproj",
                "--jinja",
                "--reasoning",
                "off",
                "--cache-ram",
                "0",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        let mut child = cmd.spawn()?;
        let deadline = Instant::now() + Duration::from_secs(180);
        loop {
            if let Some(exit) = child.try_wait()? {
                return Err(err(format!(
                    "llama-server exited during startup ({exit}). Check the GGUF, available memory and runtime compatibility."
                )));
            }
            if client
                .get("http://localhost/health")
                .timeout(Duration::from_secs(1))
                .send()
                .await
                .is_ok_and(|r| r.status().is_success())
            {
                break;
            }
            if Instant::now() > deadline {
                return Err(err("Timed out loading the model"));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        if Revision::read(&spec.path)? != revision {
            return Err(err(
                "Model file changed while loading. Retry with the updated file.",
            ));
        }
        record(&spec.model, "loaded");
        Ok(Self {
            child,
            evict_after_loads: false,
            restart_failures: 0,
            registration: Default::default(),
            generation: Default::default(),
            worker_env,
            _weights: weights,
            revision,
            spec,
            handle: Arc::new(Handle {
                client,
                slot: Arc::new(tokio::sync::Semaphore::new(1)),
                _directory: directory,
            }),
            owners: Default::default(),
            sessions: Default::default(),
            detached: false,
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
