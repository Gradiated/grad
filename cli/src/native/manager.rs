use super::*;
use axum::{
    extract::State,
    routing::{get, post},
    Json, Router,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::Write,
    sync::Arc,
    time::Instant,
};
use tokio::{
    net::{TcpListener, UnixListener},
    process::{Child, Command},
    sync::Mutex,
};

type Shared = Arc<Mutex<Manager>>;
#[derive(Default)]
struct Manager {
    startup: Arc<Mutex<()>>,
    cancel_loads: tokio::sync::watch::Sender<()>,
    workers: BTreeMap<String, Worker>,
    public: Option<(u16, tokio::task::JoinHandle<()>)>,
}
struct Worker {
    child: Child,
    weight_bytes: u64,
    handle: Arc<Handle>,
    spec: Spec,
    owners: BTreeSet<u32>,
    sessions: BTreeSet<u32>,
    detached: bool,
    last: Instant,
}
pub(super) struct Handle {
    pub client: reqwest::Client,
    pub slot: Arc<tokio::sync::Semaphore>,
    _directory: tempfile::TempDir,
}
impl Worker {
    fn public(&self) -> bool {
        self.detached || !self.owners.is_empty()
    }
    fn active(&self) -> bool {
        Arc::strong_count(&self.handle) > 1
    }
    async fn spawn(
        spec: Spec,
        weight_bytes: u64,
        worker_env: BTreeMap<String, String>,
    ) -> CliResult<Self> {
        let directory = tempfile::Builder::new()
            .prefix("grad-model-")
            .tempdir_in(socket()?.parent().unwrap())?;
        let path = directory.path().join("model.sock");
        let binary = &spec.binary;
        let client = client_at(&path)?;
        let mut cmd = Command::new(binary);
        cmd.envs(&worker_env);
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
                return Err(err(format!("llama-server exited during startup ({exit}). Check the GGUF, available memory and runtime compatibility.")));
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
        record(&spec.model, "loaded");
        Ok(Self {
            child,
            weight_bytes,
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
impl Manager {
    fn available(&self) -> u64 {
        // macOS reports total memory. Linux already charges anonymous KV
        // and runtime allocations against MemAvailable.
        let reserved = self
            .workers
            .values()
            .map(|w| {
                if cfg!(target_os = "macos") {
                    assets::estimate(w.weight_bytes, w.spec.context)
                } else {
                    w.weight_bytes
                }
            })
            .fold(0u64, u64::saturating_add);
        assets::available_memory(reserved)
    }

    fn close_unused(&mut self) {
        if !self.workers.values().any(Worker::public) {
            if let Some((_, task)) = self.public.take() {
                task.abort()
            }
        }
    }
    fn list(&self, public: bool) -> Value {
        let rows:Vec<_>=self.workers.values().filter(|w|!public||w.public()).map(|w|{
            let endpoint=self.public.as_ref().filter(|_|w.public()).map(|(port,_)|format!("http://127.0.0.1:{port}/v1"));
            json!({"model":w.spec.model,"quantization":w.spec.quant,"context":w.spec.context,"pid":w.child.id(),"endpoint":endpoint,"busy":w.active()})
        }).collect();
        json!(rows)
    }
    async fn apply(state: Shared, op: Control) -> CliResult<Value> {
        // Serialize cold starts for the memory check. Existing workers, list and stop stay responsive.
        let (startup, mut cancellation) = {
            let m = state.lock().await;
            (m.startup.clone(), m.cancel_loads.subscribe())
        };
        let _guard = if matches!(op, Control::Load { .. }) {
            Some(startup.lock().await)
        } else {
            None
        };
        let mut manager = state.lock().await;
        let cancelled = || err("Model startup cancelled by grad stop --all");
        match op {
            Control::Plan { model } => {
                let active = manager.workers.get(&model).map(|w| &w.spec);
                return Ok(json!(LoadPlan {
                    available: manager.available(),
                    context: active.map(|s| s.context),
                    quantization: active.map(|s| s.quant.clone()),
                }));
            }
            Control::Load {
                spec,
                port,
                owner,
                worker_env,
            } => {
                if cancellation.has_changed().unwrap_or(true) {
                    return Err(cancelled());
                }
                let mut listener = match (port, &manager.public) {
                    (Some(p), Some((existing, _))) if p != *existing => {
                        return Err(err(format!("Grad is already serving on port {existing}")))
                    }
                    (Some(p), None) => Some(TcpListener::bind(("127.0.0.1", p)).await?),
                    _ => None,
                };
                let id = spec.model.clone();
                if let Some(existing) = manager.workers.get(&id) {
                    if existing.spec != spec {
                        return Err(err(format!("{id} is loaded with different settings. Stop it with grad stop {id} first.")));
                    }
                } else {
                    let bytes = spec.path.metadata()?.len();
                    let available = manager.available();
                    let requirement = assets::estimate(bytes, spec.context);
                    if available > 0 && requirement > available.saturating_mul(9) / 10 {
                        return Err(err("Insufficient memory. Stop another model or reduce context or quantization."));
                    }
                    drop(manager);
                    let worker = tokio::select! {
                        _=cancellation.changed()=>return Err(cancelled()),
                        result=Worker::spawn(spec,bytes,worker_env)=>result?,
                    };
                    manager = state.lock().await;
                    if cancellation.has_changed().unwrap_or(true) {
                        return Err(cancelled());
                    }
                    if let Some(p) = port.filter(|_| listener.is_none() && manager.public.is_none())
                    {
                        listener = Some(TcpListener::bind(("127.0.0.1", p)).await?);
                    }
                    manager.workers.insert(id.clone(), worker);
                }
                let w = manager.workers.get_mut(&id).unwrap();
                w.last = Instant::now();
                if let Some(pid) = owner {
                    if port.is_some() {
                        w.owners.insert(pid);
                    } else {
                        w.sessions.insert(pid);
                    }
                } else if port.is_some() {
                    w.detached = true
                }
                if let Some(listener) = listener {
                    let p = listener.local_addr()?.port();
                    let app = api(state.clone(), true);
                    manager.public = Some((
                        p,
                        tokio::spawn(async move {
                            let _ = axum::serve(listener, app).await;
                        }),
                    ));
                }
            }
            Control::Release { model, owner } => {
                if let Some(w) = manager.workers.get_mut(&model) {
                    w.sessions.remove(&owner);
                    if w.owners.remove(&owner)
                        && !w.public()
                        && w.sessions.is_empty()
                        && !w.active()
                    {
                        manager.workers.remove(&model);
                    }
                }
            }
            Control::StopAll => {
                manager.cancel_loads.send_replace(());
                manager.workers.clear();
            }
            Control::Stop { model } => {
                if manager.workers.remove(&model).is_none() {
                    return Err(err("Model is not running"));
                }
            }
            Control::List => (),
        }
        manager.close_unused();
        Ok(manager.list(false))
    }
}
async fn command(State(state): State<Shared>, Json(op): Json<Control>) -> Json<Value> {
    Json(
        Manager::apply(state, op)
            .await
            .unwrap_or_else(|e| json!({"error":e.message})),
    )
}
fn api(state: Shared, public: bool) -> Router {
    let app = Router::new()
        .route("/health", get(|| async { Json(json!({"status":"ok"})) }))
        .route(
            "/v1/models",
            get(move |State(state): State<Shared>| async move {
                let rows = state.lock().await.list(public);
                let data: Vec<_> = rows
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|m| json!({"id":m["model"],"object":"model","owned_by":"grad"}))
                    .collect();
                Json(json!({"object":"list","data":data}))
            }),
        );
    let mut app = if public {
        app
    } else {
        app.route("/control", post(command))
    };
    for path in ["/v1/chat/completions", "/v1/messages", "/v1/responses"] {
        app = app.route(
            path,
            post(
                move |State(state): State<Shared>, Json(input): Json<Value>| async move {
                    let model = input["model"].as_str().unwrap_or_default();
                    let handle = {
                        let mut m = state.lock().await;
                        let Some(worker) =
                            m.workers.get_mut(model).filter(|w| !public || w.public())
                        else {
                            return protocol::error(path, 404, "Model is not loaded");
                        };
                        worker.last = Instant::now();
                        worker.handle.clone()
                    };
                    protocol::generate(handle, path, input).await
                },
            ),
        );
    }
    let app = if public {
        app.layer(axum::middleware::from_fn(
            |req: axum::extract::Request, next: axum::middleware::Next| async move {
                let headers = req.headers();
                let host = headers
                    .get("host")
                    .and_then(|h| h.to_str().ok())
                    .and_then(|h| h.split(':').next());
                if headers.contains_key("origin")
                    || !matches!(host, Some("localhost" | "127.0.0.1"))
                {
                    return protocol::error(
                        req.uri().path(),
                        403,
                        "Only local clients are allowed",
                    );
                }
                next.run(req).await
            },
        ))
    } else {
        app
    };
    app.layer(axum::extract::DefaultBodyLimit::max(8 * 1024 * 1024))
        .with_state(state)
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
    let service = axum::serve(listener, app).into_future();
    tokio::pin!(service);
    loop {
        tokio::select! {
            _=terminate.recv()=>break,
            result=&mut service=>{result?;break},
            _=interval.tick()=>{
                let Ok(mut m)=state.try_lock() else {continue};
                m.workers.retain(|_,w|{
                    if w.child.try_wait().ok().flatten().is_some(){return false}
                    let alive=|pid:&u32|rustix::process::Pid::from_raw(*pid as i32).is_some_and(|p|rustix::process::test_kill_process(p).is_ok());
                    w.owners.retain(alive); w.sessions.retain(alive);
                    if w.active() || !w.sessions.is_empty(){w.last=Instant::now()}
                    w.public()||w.last.elapsed()<Duration::from_secs(300)
                });
                m.close_unused();
                if !m.workers.is_empty() || m.startup.try_lock().is_err(){used=Instant::now()}
                if used.elapsed()>Duration::from_secs(15){break}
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

#[tokio::test]
async fn stop_all_invalidates_queued_loads() {
    let state = Shared::default();
    let startup = state.lock().await.startup.clone();
    let guard = startup.lock().await;
    let request = Control::Load {
        spec: Spec {
            binary: "unused".into(),
            path: "unused".into(),
            model: "queued".into(),
            quant: "q4".into(),
            context: 8192,
        },
        worker_env: Default::default(),
        port: Some(8000),
        owner: None,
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
