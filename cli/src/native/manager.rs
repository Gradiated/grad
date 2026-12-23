//! Serialise cold starts for admission. Warm requests never wait for another
//! model to start. Worker processes and HTTP routing have separate owners.
mod api;
mod worker;
use self::api::api;
pub(super) use self::worker::Handle;
use self::worker::{Revision, Worker};
use super::*;
use std::{collections::BTreeMap, sync::Arc, time::Instant};
use tokio::{
    net::{TcpListener, UnixListener},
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
impl Manager {
    fn available(&self) -> u64 {
        let reserved = self
            .workers
            .values()
            .map(Worker::reserved)
            .fold(0, u64::saturating_add);
        memory::available_memory(reserved)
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

    fn list(&self) -> Value {
        let rows: Vec<_> = self
            .visible(false)
            .map(|w| {
                let endpoint = self
                    .public
                    .as_ref()
                    .filter(|_| w.public())
                    .map(|(port, _)| format!("http://127.0.0.1:{port}/v1"));
                json!({
                    "model":w.spec.model, "quantization":w.spec.quant, "context":w.spec.context,
                    "pid":w.pid(), "endpoint":endpoint, "busy":w.active()
                })
            })
            .collect();
        json!(rows)
    }

    async fn apply(state: Shared, op: Control) -> CliResult<Value> {
        let mut m = state.lock().await;
        match op {
            Control::Plan => {
                let loaded = m
                    .workers
                    .iter()
                    .map(|(id, w)| (id.clone(), w.settings()))
                    .collect();
                return Ok(json!(Snapshot {
                    available: m.available(),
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
                m.workers.clear();
            }
            Control::Stop { model } => {
                if m.workers.remove(&model).is_none() {
                    return Err(err("Model is not running"));
                }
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
        if m.workers.contains_key(&id) && m.reusable(&spec, &Revision::read(&spec.path)?)? {
            return m.attach(state, &id, access).await;
        }
        let startup = m.startup.clone();
        let mut cancellation = m.cancel_loads.subscribe();
        drop(m);
        let _guard = startup.lock().await;
        let cancelled = || err("Model startup cancelled by grad stop --all");
        if cancellation.has_changed().unwrap_or(true) {
            return Err(cancelled());
        }
        let mut m = state.lock().await;
        // Another request may have satisfied this load while we queued.
        let revision = Revision::read(&spec.path)?;
        if m.reusable(&spec, &revision)? {
            return m.attach(state, &id, access).await;
        }
        m.check_port(access)?;
        let previous = m.workers.remove(&id);
        drop(m);
        if let Some(old) = previous {
            // Wait for the old mappings to be released before charging the replacement.
            old.stop().await?;
        }
        memory::check(
            memory::estimate(revision.bytes, spec.context),
            state.lock().await.available(),
        )?;
        let worker = tokio::select! {
            _=cancellation.changed()=>return Err(cancelled()),
            result=Worker::spawn(spec,revision,worker_env)=>result?,
        };
        let mut m = state.lock().await;
        if cancellation.has_changed().unwrap_or(true) {
            return Err(cancelled());
        }
        m.workers.insert(id.clone(), worker);
        let result = m.attach(state, &id, access).await;
        if result.is_err() {
            m.workers.remove(&id);
        }
        result
    }

    fn reusable(&self, spec: &Spec, revision: &Revision) -> CliResult<bool> {
        let Some(w) = self.workers.get(&spec.model) else {
            return Ok(false);
        };
        if w.matches(spec, revision) {
            return Ok(true);
        }
        if w.in_use() {
            let id = &spec.model;
            return Err(err(format!(
                "{id} is in use with different weights or settings (current context {}, requested {}). Stop it with grad stop {id} before reloading.",
                w.spec.context, spec.context
            )));
        }
        Ok(false)
    }

    fn check_port(&self, access: Access) -> CliResult {
        if let (Access::Serve { port, .. }, Some((current, _))) = (access, &self.public) {
            if port != *current {
                return Err(err(format!("Grad is already serving on port {current}")));
            }
        }
        Ok(())
    }

    async fn attach(&mut self, state: &Shared, id: &str, access: Access) -> CliResult<Value> {
        self.check_port(access)?;
        if let Access::Serve { port, .. } = access {
            if self.public.is_none() {
                let listener = TcpListener::bind(("127.0.0.1", port)).await?;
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
    let service = axum::serve(listener, app).into_future();
    tokio::pin!(service);
    loop {
        tokio::select! {
            _=terminate.recv()=>break,
            result=&mut service=>{result?;break},
            _=interval.tick()=>{
                let Ok(mut m)=state.try_lock() else {continue};
                m.workers.retain(|_,w|w.retain());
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
        access: Access::Serve {
            port: 8000,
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
