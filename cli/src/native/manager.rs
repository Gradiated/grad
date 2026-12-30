//! Serialise cold starts for admission. Warm requests never wait for another
//! model to start. Worker processes and HTTP routing have separate owners.
mod api;
mod worker;
use self::api::api;
pub(super) use self::worker::Handle;
use self::worker::{Revision, Worker};
use super::*;
use std::{
    collections::BTreeMap,
    sync::{Arc, Weak},
    time::Instant,
};
use tokio::{
    net::{TcpSocket, UnixListener},
    sync::Mutex,
};

type Shared = Arc<Mutex<Manager>>;

fn startup_cancelled() -> CliError {
    err("Model startup cancelled by grad stop --all")
}

// The startup lock admits one pending load. Its settings disappear automatically
// when the load finishes, fails, or the requesting connection goes away.
struct Pending {
    id: String,
    settings: plan::Settings,
    serving: bool,
    // Publish the child and its measured placement together, including on retry.
    gpu: std::sync::Mutex<Option<(u32, memory::HostProjection)>>,
}

impl Pending {
    fn snapshot(&self) -> (plan::Settings, memory::Reservation) {
        let mut settings = self.settings.clone();
        let gpu = *self.gpu.lock().unwrap();
        let reserved = match gpu {
            Some((pid, host)) => {
                settings.estimated_bytes = host.bytes;
                host.reserved_for(pid)
            }
            None => memory::Reservation {
                mapped: settings.estimated_bytes,
                outstanding: 0,
            },
        };
        (settings, reserved)
    }

    fn set_child(&self, pid: Option<u32>, host: Option<memory::HostProjection>) {
        *self.gpu.lock().unwrap() = host.map(|h| (pid.unwrap_or_default(), h));
    }

    fn new(
        spec: &Spec,
        revision: &Revision,
        serving: bool,
        previous: Option<&Worker>,
    ) -> Arc<Self> {
        // A known release survives cache eviction. Retry detection on a
        // custom executable, since its cache link may have been restored.
        let managed_runtime = previous
            .filter(|old| {
                old.spec.binary == spec.binary
                    && old.spec.execution == spec.execution
                    && old.spec.managed == spec.managed
            })
            .and_then(|old| old.managed_runtime.as_deref())
            .filter(|key| *key != "custom")
            .map(str::to_owned)
            .or_else(|| assets::managed_runtime(spec));
        // Reserve the minimum only while the fitter is still choosing a placement.
        let initial = assets::gpu::can_offload(spec).then(|| memory::HostProjection {
            bytes: memory::minimum_host(spec.base.as_ref().unwrap_or(&spec.model)),
            mapped: 0,
            shared: 0,
        });
        Arc::new(Self {
            id: spec.model.clone(),
            serving,
            gpu: std::sync::Mutex::new(initial.map(|host| (0, host))),
            settings: plan::Settings {
                managed_runtime,
                execution: spec.execution,
                context: spec.context,
                quant: spec.quant.clone(),
                estimated_bytes: revision.reservation(spec),
                in_use: true,
            },
        })
    }
}

#[derive(Clone, Copy)]
enum Recovery<'a> {
    Generate {
        public: bool,
    },
    Load {
        spec: &'a Spec,
        env: &'a BTreeMap<String, String>,
        access: Access,
    },
}

#[derive(Default)]
struct Manager {
    startup: Arc<Mutex<()>>,
    pending: Weak<Pending>,
    cancel_loads: tokio::sync::watch::Sender<()>,
    draining: bool,
    workers: BTreeMap<String, Worker>,
    public: Option<(u16, tokio::task::JoinHandle<()>)>,
}
impl Manager {
    fn available(&self, mut reserved: memory::Reservation) -> u64 {
        for worker in self.workers.values() {
            let other = worker.reserved();
            reserved.mapped = reserved.mapped.saturating_add(other.mapped);
            reserved.outstanding = reserved.outstanding.saturating_add(other.outstanding);
        }
        memory::available_memory(reserved)
    }

    fn evict(&mut self, id: &str) {
        if self.workers.get_mut(id).is_some_and(Worker::defer_eviction) {
            return;
        }
        self.workers.remove(id);
        self.close_unused();
    }

    fn close_unused(&mut self) {
        if !self.workers.values().any(Worker::public) {
            if let Some((_, task)) = self.public.take() {
                task.abort()
            }
        }
    }
    fn visible(&self, public_only: bool) -> impl Iterator<Item = &Worker> {
        self.workers
            .values()
            .filter(move |w| !public_only || w.public())
    }

    fn public_key(&self, alias: &str) -> Option<&str> {
        self.visible(true)
            .find(|w| w.id(true) == alias)
            .map(|w| w.id(false))
    }

    fn stop_key(&self, model: &str) -> CliResult<String> {
        if self.workers.contains_key(model) {
            return Ok(model.to_owned());
        }
        if let Some(key) = self.public_key(model) {
            return Ok(key.to_owned());
        }
        let mut versions = self
            .workers
            .values()
            .filter_map(|w| w.spec.version.as_deref())
            .filter(|id| model::version_name(id) == Some(model));
        let key = versions.next().ok_or_else(|| err("Model is not running"))?;
        if versions.next().is_some() {
            return Err(err(
                "Multiple versions are running. Use grad ps and stop a specific version.",
            ));
        }
        Ok(key.to_owned())
    }

    fn list(&self) -> Value {
        let rows: Vec<_> = self
            .visible(false)
            .map(|w| {
                let profile = match w.spec.execution {
                    Execution::CpuFallback => Execution::Cpu,
                    other => other,
                };
                let endpoint = self
                    .public
                    .as_ref()
                    .filter(|_| w.public())
                    .map(|(port, _)| format!("http://127.0.0.1:{port}/v1"));
                let layers = w.offload.get().copied();
                let device = match layers {
                    Some((0,_)) => "cpu",
                    Some((used,total)) if used < total => "metal+cpu",
                    Some(_) => "metal",
                    None => w.placement.as_deref().unwrap_or_else(||w.spec.execution.device()),
                };
                let (active,queued) = w.requests();
                json!({
                    "slots":w.slots,"active_requests":active,"queued_requests":queued,
                    "offloaded_layers":layers.map(|v|v.0),"total_layers":layers.map(|v|v.1),
                    "engine":w.spec.execution.engine(),"device":device,"profile":profile,"model":w.id(true), "quantization":w.spec.quant, "context":w.spec.context,
                    "version":w.spec.version,"base_model":w.spec.base,"pid":w.pid(), "endpoint":endpoint, "busy":w.busy(),
                    "pending_loads":w.pending_loads()
                })
            })
            .collect();
        json!(rows)
    }

    // A worker can exit between sweeps. Restart on demand, retaining the
    // listener and owners. Never replay a generation that already started.
    async fn ready<'a>(
        state: &'a Shared,
        id: &str,
        request: Recovery<'_>,
    ) -> CliResult<tokio::sync::MutexGuard<'a, Manager>> {
        let mut m = state.lock().await;
        let public = matches!(request, Recovery::Generate { public: true });
        let Some(worker) = m.workers.get_mut(id) else {
            return Ok(m);
        };
        if (public && !worker.public()) || !worker.exited() {
            return Ok(m);
        }
        // A waiting load rechecks the port, spec and weights in load().
        // A generation follows the same model revision across launch-only changes.
        let queued_at = Instant::now();
        let mut lifetime = match request {
            Recovery::Load { .. } => worker.registration.subscribe(),
            Recovery::Generate { .. } => worker.generation.subscribe(),
        };
        let startup = m.startup.clone();
        drop(m);
        let stopped = || err("Model stopped or replaced during recovery");
        let _guard = tokio::select! {
            _ = lifetime.changed() => return Err(stopped()),
            guard = startup.lock() => guard,
        };
        let mut m = state.lock().await;
        lifetime.has_changed().map_err(|_| stopped())?;
        // Never replace a served model on a port the caller didn't select.
        if let Recovery::Load { access, .. } = request {
            m.check_alias(id, access)?;
            if m.public.is_some() {
                m.reserve_port(access)?;
            }
        }
        let old = m.workers.get_mut(id).ok_or_else(stopped)?;
        if !old.exited() || (public && !old.public()) {
            return Ok(m);
        }
        // Only a load may repair a registration awaiting eviction. A
        // generation cannot race the sweep by starting another worker.
        if old.evict_after_loads && matches!(request, Recovery::Generate { .. }) {
            return Err(err("Model recovery failed. Serve the model again."));
        }
        // A generation may only revive the exact model. An unowned
        // endpoint can be repaired without rebinding its port.
        let (spec, env, allow_change) = match request {
            Recovery::Generate { .. } => (&old.spec, &old.worker_env, false),
            Recovery::Load { spec, env, access } => (spec, env, old.can_replace(access)),
        };
        let serving = old.public()
            || matches!(
                request,
                Recovery::Load {
                    access: Access::Serve { .. },
                    ..
                }
            );
        let revision = match Revision::read(spec) {
            Ok(revision) => revision,
            Err(error) if matches!(request, Recovery::Load { .. }) => return Err(error),
            Err(_) => {
                m.evict(id);
                return Err(err("Model weights are unavailable. Serve the model again."));
            }
        };
        let model_changed = !old.matches(spec, &revision, env);
        if !allow_change && model_changed {
            if !matches!(request, Recovery::Generate { .. }) {
                return Err(err("Model is in use with different weights or settings. Close attached sessions and foreground servers or stop the model before reloading."));
            }
            m.evict(id);
            return Err(err("Model weights changed. Serve the model again."));
        }
        // Reconnecting to an owned worker keeps its original launch.
        let (spec, env) = if allow_change {
            (spec, env)
        } else {
            (&old.spec, &old.worker_env)
        };
        let replacing = model_changed
            || old.spec.managed != spec.managed
            || (!assets::gpu::accelerated(spec) && &old.worker_env != env);
        // Share a failed startup only with requests already waiting for
        // that launch. A metadata error never counts as a startup attempt.
        if !replacing
            && old
                .last_restart_failure
                .is_some_and(|failed| failed > queued_at)
        {
            return Err(err("A concurrent model restart failed. Retry the request."));
        }
        let reservation = calibration::reserve_worker()?;
        let (spec, env) = (spec.clone(), env.clone());
        let pending = Pending::new(&spec, &revision, serving, Some(old));
        // Memory pressure can clear before the next request. Keep the endpoint
        // and its owners registered while the exited worker reserves no RAM.
        m.pending = Arc::downgrade(&pending);
        drop(m);
        let result = tokio::select! {
            _ = lifetime.changed() => return Err(stopped()),
            result = Worker::spawn(spec, revision, env, Some((state, &pending)), Some(reservation)) => result,
        };
        let mut m = state.lock().await;
        drop(lifetime);
        let old = m.workers.get_mut(id).ok_or_else(stopped)?;
        let mut worker = match result {
            Ok(worker) => worker,
            Err(error) => {
                if !replacing {
                    old.last_restart_failure = Some(Instant::now());
                }
                // Memory pressure and probe timeouts can clear on the next request.
                // Keep the listener for those and failed loads by another client.
                if matches!(
                    error.code.as_str(),
                    memory::INSUFFICIENT | memory::PROBE_FAILED
                ) || matches!(request, Recovery::Load { .. })
                {
                    return Err(error);
                }
                m.evict(id);
                return Err(err("Model restart failed. Serve the model again."));
            }
        };
        worker.inherit_owners(old);
        *old = worker;
        Ok(m)
    }

    async fn apply(state: Shared, mut op: Control) -> CliResult<Value> {
        // Keep the guard through handoff so stop cannot slip between
        // recovery and subscribing to cancellation for an ordinary load.
        let mut m = match &mut op {
            Control::Load {
                spec,
                worker_env,
                access,
            } => {
                // Both current and older clients may send a symlinked cache path.
                spec.binary = spec.binary.canonicalize().map_err(|e| {
                    err(format!(
                        "Cannot resolve model worker at {}: {e}",
                        spec.binary.display()
                    ))
                })?;
                Self::ready(
                    &state,
                    &spec.model,
                    Recovery::Load {
                        spec,
                        env: worker_env,
                        access: *access,
                    },
                )
                .await?
            }
            _ => state.lock().await,
        };
        match op {
            Control::Plan { wait_for } => {
                // Initial plans include pending reservations. An attach decision
                // needs to know whether this particular launch actually succeeded.
                if wait_for.is_some_and(|id| m.pending.upgrade().is_some_and(|p| p.id == id)) {
                    let startup = m.startup.clone();
                    let mut cancellation = m.cancel_loads.subscribe();
                    drop(m);
                    let _guard = tokio::select! {
                        _ = cancellation.changed() => return Err(startup_cancelled()),
                        guard = startup.lock() => guard,
                    };
                    m = state.lock().await;
                    if cancellation.has_changed().unwrap_or(true) {
                        return Err(startup_cancelled());
                    }
                }
                let mut loaded: BTreeMap<_, _> = m
                    .workers
                    .iter()
                    .map(|(id, w)| (id.clone(), w.settings()))
                    .collect();
                let reserved = m
                    .pending
                    .upgrade()
                    .map(|pending| {
                        let (settings, reserved) = pending.snapshot();
                        loaded.insert(pending.id.clone(), settings);
                        reserved
                    })
                    .unwrap_or_default();
                return Ok(json!(Snapshot {
                    supports_sm103: true,
                    available: m.available(reserved),
                    loaded
                }));
            }
            Control::Load {
                spec,
                access,
                worker_env,
            } => {
                return Self::load(&state, m, spec, access, worker_env).await;
            }
            Control::Release { model, owner } => {
                if m.workers.get_mut(&model).is_some_and(|w| w.release(owner)) {
                    m.workers.remove(&model);
                }
            }
            Control::StopAll => {
                m.cancel_loads.send_replace(());
                m.pending = Weak::new();
                m.workers.clear();
            }
            Control::Stop { model } => {
                let key = m.stop_key(&model)?;
                m.workers.remove(&key);
            }
            Control::List => (),
        }
        m.close_unused();
        Ok(m.list())
    }

    async fn load(
        state: &Shared,
        mut m: tokio::sync::MutexGuard<'_, Manager>,
        spec: Spec,
        access: Access,
        worker_env: BTreeMap<String, String>,
    ) -> CliResult<Value> {
        let id = spec.model.clone();
        // Only a competing serve can own the next public listener.
        let waiting_for_port = matches!(access, Access::Serve { .. })
            && m.public.is_none()
            && m.pending.upgrade().is_some_and(|p| p.serving);
        if !waiting_for_port
            && m.workers.contains_key(&id)
            && m.reusable(&spec, &Revision::read(&spec)?, &worker_env)?
        {
            return m.attach(state, &id, access, None);
        }
        let startup = m.startup.clone();
        let mut cancellation = m.cancel_loads.subscribe();
        drop(m);
        let _guard = startup.lock().await;
        let mut m = state.lock().await;
        if cancellation.has_changed().unwrap_or(true) {
            return Err(startup_cancelled());
        }
        if m.draining {
            return Err(CliError::general(
                MANAGER_DRAINING,
                "Local model manager is shutting down. Retry the load.",
            ));
        }
        // Another request may have satisfied this load while we queued.
        m.check_alias(&id, access)?;
        let revision = Revision::read(&spec)?;
        if m.reusable(&spec, &revision, &worker_env)? {
            return m.attach(state, &id, access, None);
        }
        // A file can change at the same path after planning. Check before
        // stopping anything, crediting exactly the workers this load replaces.
        let replaced = m.replacement_ids(&spec);
        if !replaced.is_empty() && !assets::gpu::can_offload(&spec) {
            let available = m.available(Default::default());
            if available != 0 {
                let capacity = replaced.iter().fold(available, |bytes, key| {
                    bytes.saturating_add(m.workers[key].settings().estimated_bytes)
                });
                memory::check(spec.estimated_bytes(revision.bytes), capacity)?;
            }
        }
        // Keep calibration excluded across replacement, including the gap
        // between reaping the previous process and starting its successor.
        let reservation = calibration::reserve_worker()?;
        let socket = m.reserve_port(access)?;
        let pending = Pending::new(
            &spec,
            &revision,
            matches!(access, Access::Serve { .. }),
            m.workers.get(&id),
        );

        m.pending = Arc::downgrade(&pending);
        let previous: Vec<_> = replaced
            .iter()
            .filter_map(|id| m.workers.remove(id))
            .collect();
        drop(m);
        let replacing = !previous.is_empty();
        for mut old in previous {
            // Reap the old processes before measuring available memory.
            if !old.exited() {
                old.stop().await?;
            }
        }
        let reload_error = |mut error: CliError| {
            if replacing {
                error
                    .message
                    .push_str(" The previous idle worker was stopped for this reload.");
            }
            error
        };
        let worker = tokio::select! {
            _ = cancellation.changed() => return Err(startup_cancelled()),
            result = Worker::spawn(spec, revision, worker_env, Some((state, &pending)), Some(reservation)) => result.map_err(reload_error)?,
        };
        let mut m = state.lock().await;
        if cancellation.has_changed().unwrap_or(true) {
            return Err(startup_cancelled());
        }
        drop(pending);
        m.workers.insert(id.clone(), worker);
        let result = m.attach(state, &id, access, socket).map_err(reload_error);
        if result.is_err() {
            m.workers.remove(&id);
        }
        result
    }

    // Keep at most one warm, unused version of a trained name on a cold load.
    // Public endpoints, active sessions and queued recovery keep their own weights.
    fn replacement_ids(&self, spec: &Spec) -> Vec<String> {
        let name = spec.version.as_deref().and_then(model::version_name);
        self.workers
            .iter()
            .filter(|(id, w)| {
                **id == spec.model
                    || (name.is_some()
                        && w.spec.version.as_deref().and_then(model::version_name) == name
                        && w.idle())
            })
            .map(|(id, _)| id.clone())
            .collect()
    }

    fn reusable(
        &mut self,
        spec: &Spec,
        revision: &Revision,
        env: &BTreeMap<String, String>,
    ) -> CliResult<bool> {
        let Some(w) = self.workers.get_mut(&spec.model) else {
            return Ok(false);
        };
        // A worker can exit while this load waits for startup. Only an
        // idle registration can be replaced without losing owners or waiters.
        if w.exited() {
            if w.idle() {
                return Ok(false);
            }
            return Err(err("Model exited during loading. Retry the request."));
        }
        if w.matches(spec, revision, env) {
            // Retuning an idle worker must not cancel queued work.
            return Ok(!w.idle() || w.spec.managed == spec.managed);
        }
        if w.pinned() {
            let id = &spec.model;
            return Err(err(format!(
                "{id} is in use with different weights or settings (current context {}, requested {}). Stop it with grad stop {id} before reloading.",
                w.spec.context, spec.context
            )));
        }
        Ok(false)
    }

    fn check_alias(&self, id: &str, access: Access) -> CliResult {
        let Access::Serve { named, .. } = access else {
            return Ok(());
        };
        let alias = if named {
            model::version_name(id).unwrap_or(id)
        } else {
            id
        };
        if self
            .workers
            .get(id)
            .is_some_and(|w| w.public() && w.id(true) != alias)
            || self.public_key(alias).is_some_and(|key| key != id)
        {
            return Err(err(format!("Another version or alias is already served. Check grad ps and stop it before serving {alias}.")));
        }
        Ok(())
    }

    fn reserve_port(&self, access: Access) -> CliResult<Option<TcpSocket>> {
        let Access::Serve { port, .. } = access else {
            return Ok(None);
        };
        if let Some((current, _)) = &self.public {
            if port != *current {
                return Err(err(format!("Grad is already serving on port {current}")));
            }
            return Ok(None);
        }
        let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
        // A successful TCP connect should mean the model is ready.
        let socket = TcpSocket::new_v4()?;
        socket.set_reuseaddr(true)?;
        socket
            .bind(addr)
            .map_err(|e| err(format!("Cannot serve on {addr}: {e}")))?;
        // Preserve fast restarts after TIME_WAIT but exclude another binder
        // using SO_REUSEADDR throughout the (potentially long) cold start.
        socket.set_reuseaddr(false)?;
        Ok(Some(socket))
    }

    fn attach(
        &mut self,
        state: &Shared,
        id: &str,
        access: Access,
        reserved: Option<TcpSocket>,
    ) -> CliResult<Value> {
        if let Access::Serve { port, .. } = access {
            self.check_alias(id, access)?;
            // A shared listener may have closed while this worker was starting.
            let socket = match reserved {
                Some(socket) => Some(socket),
                None => self.reserve_port(access)?,
            };
            if let Some(socket) = socket {
                socket.set_reuseaddr(true)?;
                let listener = socket.listen(1024)?;

                let app = api(state.clone(), true);
                self.public = Some((
                    port,
                    tokio::spawn(async move {
                        let _ = axum::serve(listener, app).await;
                    }),
                ));
            }
        }
        self.workers
            .get_mut(id)
            .expect("loaded worker")
            .attach(access);
        Ok(self.list())
    }
}
pub(super) async fn run() -> CliResult {
    let path = socket()?;
    let guard = fs::File::options()
        .create(true)
        .append(true)
        .open(path.with_extension("lock"))?;
    if guard.try_lock().is_err() {
        return Ok(());
    }
    let _ = fs::remove_file(&path);
    let listener = UnixListener::bind(&path)?;
    let state = Shared::default();
    let app = api(state.clone(), false);
    let mut interval = tokio::time::interval(Duration::from_secs(3));
    let mut used = Instant::now();
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    let (shutdown, idle) = tokio::sync::oneshot::channel();
    let service = axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = idle.await;
        })
        .into_future();
    tokio::pin!(service);
    loop {
        tokio::select! {
            _ = terminate.recv() => break,
            result = &mut service => { result?; break; }
            _ = interval.tick() => {
                let Ok(mut m) = state.try_lock() else { continue };
                m.workers.retain(|_, w| w.retain());
                m.close_unused();
                if !m.workers.is_empty() || m.startup.try_lock().is_err() {
                    used = Instant::now();
                }
                if used.elapsed() > Duration::from_secs(15) {
                    // Let accepted requests flush their replies, especially a
                    // stop --all cancellation that would otherwise look like EOF.
                    m.draining = true;
                    let _ = fs::remove_file(&path);
                    drop(guard);
                    // A rejected load can now start a replacement immediately.
                    drop(m);
                    let _ = shutdown.send(());
                    // A client that stops reading must not keep the daemon alive.
                    if let Ok(result) = tokio::time::timeout(Duration::from_secs(2), service).await {
                        result?;
                    }
                    return Ok(());
                }
            }
        }
    }
    let _ = fs::remove_file(path);
    let mut m = state.lock().await;
    m.workers.clear();
    m.close_unused();
    Ok(())
}
use std::future::IntoFuture;

#[test]
fn pending_gpu_load_reserves_host_buffers_for_the_base_model() {
    let dir = tempfile::tempdir().unwrap();
    let mut spec = assets::gpu::test_spec(dir.path(), "cuda-x64", "");
    spec.path = dir.path().join("model.gguf");
    fs::write(&spec.path, "weights").unwrap();
    spec.base = Some(spec.model);
    spec.model = "trained".into();
    let pending = Pending::new(&spec, &Revision::read(&spec).unwrap(), false, None);
    let (settings, reserved) = pending.snapshot();
    let initial = memory::minimum_host("qwen/qwen3.8-27b");
    assert_eq!(settings.estimated_bytes, initial);
    assert_eq!(reserved.outstanding, initial);
    let host = memory::HostProjection {
        bytes: initial * 3,
        mapped: initial,
        shared: 0,
    };
    pending.set_child(None, Some(host));
    let (settings, reserved) = pending.snapshot();
    assert_eq!(settings.estimated_bytes, host.bytes);
    assert_eq!(reserved.mapped, initial);
    assert_eq!(reserved.outstanding, initial * 2);
    #[cfg(target_os = "linux")]
    if fs::read_to_string("/proc/self/status").is_ok_and(|s| s.contains("RssAnon:")) {
        pending.set_child(Some(std::process::id()), Some(host));
        let (_, live) = pending.snapshot();
        assert_eq!(live.mapped, initial);
        assert!(live.outstanding < reserved.outstanding);
    }
}

#[tokio::test]
async fn failed_device_discovery_preserves_mapped_weights_and_pending_buffers() {
    let dir = tempfile::tempdir().unwrap();
    let mut spec = assets::gpu::test_spec(dir.path(), "cuda-x64", "exit 1");
    spec.path = dir.path().join("model.gguf");
    fs::write(&spec.path, "weights").unwrap();
    let revision = Revision::read(&spec).unwrap();
    let pending = Pending::new(&spec, &revision, false, None);
    let mut cmd = tokio::process::Command::new(&spec.binary);
    let required = spec.estimated_bytes(revision.bytes);
    let plan = assets::gpu::place(&mut cmd, &spec, required, 16 << 30, 0, None)
        .await
        .unwrap();
    assert!(plan.is_none());
    pending.set_child(None, revision.startup_host(&spec, plan.as_ref()));
    let (settings, reserved) = pending.snapshot();
    assert_eq!(settings.estimated_bytes, required);
    assert_eq!(reserved.mapped, revision.bytes);
    assert_eq!(reserved.outstanding, required - revision.bytes);
    assert!(reserved.outstanding >= memory::minimum_host(&spec.model));
    spec.execution = Execution::CompactCpu;
    assert!(revision.startup_host(&spec, None).is_none());
}

#[tokio::test]
async fn plans_only_inherit_pending_settings_for_the_lifetime_of_a_load() {
    let state = Shared::default();
    let pending = Arc::new(Pending {
        id: "reload".into(),
        settings: plan::Settings {
            managed_runtime: None,
            execution: Execution::default(),
            context: 16384,
            quant: "file".into(),
            estimated_bytes: 4096,
            in_use: true,
        },
        serving: false,
        gpu: Default::default(),
    });
    state.lock().await.pending = Arc::downgrade(&pending);
    let plan = |wait_for: Option<&str>| {
        Manager::apply(
            state.clone(),
            Control::Plan {
                wait_for: wait_for.map(str::to_owned),
            },
        )
    };
    let startup = state.lock().await.startup.clone();
    let guard = startup.lock().await;
    let snapshot = plan(None).await.unwrap();
    assert_eq!(snapshot["supports_sm103"], true);
    assert_eq!(snapshot["loaded"]["reload"]["context"], 16384);
    assert_eq!(snapshot["loaded"]["reload"]["estimated_bytes"], 4096);
    assert_eq!(
        Manager::apply(state.clone(), Control::List).await.unwrap(),
        json!([])
    );
    assert_eq!(
        plan(Some("other")).await.unwrap()["loaded"],
        snapshot["loaded"]
    );
    // stop --all must cancel the attach even before startup releases its lock.
    let queued = plan(Some("reload"));
    tokio::pin!(queued);
    assert!(futures_util::poll!(&mut queued).is_pending());
    Manager::apply(state.clone(), Control::StopAll)
        .await
        .unwrap();
    assert!(matches!(
        futures_util::poll!(&mut queued),
        std::task::Poll::Ready(Err(error)) if error.message.contains("cancelled")
    ));

    state.lock().await.pending = Arc::downgrade(&pending);
    let attach = plan(Some("reload"));
    tokio::pin!(attach);
    assert!(futures_util::poll!(&mut attach).is_pending());
    // A failed launch releases its reservation without publishing a worker.
    drop(pending);
    drop(guard);
    assert_eq!(attach.await.unwrap()["loaded"], json!({}));
    assert_eq!(plan(None).await.unwrap()["loaded"], json!({}));
}

#[tokio::test]
async fn stop_all_invalidates_queued_loads() {
    let state = Shared::default();
    let startup = state.lock().await.startup.clone();
    let guard = startup.lock().await;
    let request = Control::Load {
        spec: Spec {
            adapter: None,
            base: None,
            version: None,
            execution: Execution::default(),
            binary: std::env::current_exe().unwrap(),
            managed: false,
            path: "unused".into(),
            model: "queued".into(),
            quant: "q4".into(),
            context: 8192,
        },
        worker_env: Default::default(),
        access: Access::Serve {
            port: 8000,
            named: false,
            owner: None,
        },
    };
    let pending = Manager::apply(state.clone(), request);
    tokio::pin!(pending);
    // Poll up to the startup lock before processing the stop request.
    assert!(matches!(
        futures_util::poll!(&mut pending),
        std::task::Poll::Pending
    ));
    Manager::apply(state.clone(), Control::StopAll)
        .await
        .unwrap();
    drop(guard);
    assert!(pending.await.unwrap_err().message.contains("cancelled"));
    assert!(state.lock().await.public.is_none());
}

// A short-lived private worker keeps calibration away from the daemon's
// routing table. Dropping the future also tears down its child and socket.
pub(super) async fn trial_worker(spec: Spec) -> CliResult<Worker> {
    let revision = Revision::read(&spec)?;
    let env = assets::worker_env(&spec)?;
    Worker::spawn(spec, revision, env, None, None).await
}
