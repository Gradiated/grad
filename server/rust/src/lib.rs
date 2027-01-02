//! Native Grad HTTP application. The same router serves an embedded local
//! listener or the standalone process. Storage owns all SQL and migrations.
mod access_audit;
mod artifacts;
mod auth;
mod billing;
mod checkpoints;
pub(crate) mod cloud;
mod common;
mod config;
mod console;
mod continuation;
mod control;
mod cors;
pub mod dataset_transport;
mod datasets;
mod device;
mod environments;
mod error;
pub mod evals;
mod executor;
mod history;
mod internal;
mod listeners;
mod maintenance;
mod media;
mod metrics;
mod projects;
mod queue;
mod registered;
mod runs;
mod sources;
mod tickets;
mod trainers;
mod ui;
mod uploads;
pub mod workspace;

use axum::{
    extract::{DefaultBodyLimit, State},
    middleware,
    routing::{get, post, put},
    Extension, Json, Router,
};
use grad_store::{Store, StoreError};
use serde_json::{json, Value};
use std::sync::Arc;
use thiserror::Error;
use tokio::net::TcpListener;

use auth::Principal;
pub use config::Config;
use error::Problem;

#[derive(Debug, Error)]
pub enum ServerError {
    #[error("{0}")]
    Configuration(&'static str),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error("HTTP listener error: {0}")]
    Listener(#[from] std::io::Error),
    #[error("Incomplete access audit drain")]
    AuditDrain,
}

#[derive(Clone)]
struct AppState {
    audit: access_audit::Writer,
    store: Store,
    local_unauthed: bool,
    draining: Arc<std::sync::atomic::AtomicBool>,
    admin_hash: [u8; 32],
    cloud: Option<Arc<cloud::Cloud>>,
    dataset_canary: Option<Arc<dataset_transport::Canary>>,
    workers: Arc<Vec<auth::WorkerKey>>,
    worker_auth: Arc<internal::WorkerAuth>,
    billing: Arc<billing::Billing>,
    trainer_cache: Arc<trainers::Cache>,
    workspace: Arc<str>,
    models: Arc<Vec<Value>>,
    catalog: Arc<grad_core::Catalog>,
    local_notice: Option<Arc<str>>,
    uploads: uploads::Uploads,
    downloads: tickets::Tickets<artifacts::Download>,
    public_url: Option<Arc<str>>,
    ui: Arc<ui::Ui>,
}

pub async fn migrate(database_url: &str) -> Result<Vec<&'static str>, ServerError> {
    Ok(Store::connect(database_url).await?.migrate().await?)
}

pub async fn serve(
    config: Config,
    shutdown: impl std::future::Future<Output = ()>,
) -> Result<(), ServerError> {
    let listener = TcpListener::bind((config.host.as_str(), config.port)).await?;
    serve_until(listener, config, shutdown).await
}

pub async fn serve_on(listener: TcpListener, config: Config) -> Result<(), ServerError> {
    serve_until(listener, config, std::future::pending()).await
}

// During a rolling update a replacement pod can acquire its network policy
// after it starts. Allow 75s for retries, plus 2s for the final reply.
async fn connect_valkey(store: Store, url: &str, required: bool) -> Result<Store, StoreError> {
    if !required {
        return store.with_redis(url).await;
    }
    use tokio::time::{sleep, timeout, Duration, Instant};
    let retries_until = Instant::now() + Duration::from_secs(75);
    timeout(Duration::from_secs(77), async {
        loop {
            match store.clone().with_redis(url).await {
                Err(StoreError::Valkey) if Instant::now() < retries_until => {
                    sleep(Duration::from_secs(1)).await;
                }
                result => return result,
            }
        }
    })
    .await
    .unwrap_or(Err(StoreError::Valkey))
}

async fn serve_until(
    listener: TcpListener,
    config: Config,
    shutdown: impl std::future::Future<Output = ()>,
) -> Result<(), ServerError> {
    // A caller can enable the embedded worker after reading the environment.
    config.validate_worker()?;
    let worker_auth = internal::WorkerAuth::from_env(&config)?;
    let metrics_settings = metrics::Settings::read(|key| std::env::var(key).ok())?;
    let store = Store::connect_lazy(&config.database_url)?
        .with_job_policy(config.policy)
        .with_queue_limits(config.limits)
        .with_blob_dir(&config.storage_dir)
        .with_object_env()?;
    let store = match config.redis_url.as_deref() {
        Some(url) => connect_valkey(store, url, config.redis_required).await?,
        None => store,
    };
    let store = match std::env::var("GRAD_PORTABLE_SFT_MODELS") {
        Ok(models) => store.with_legacy_models(&models),
        Err(_) => store,
    };
    if config.migrate {
        store.migrate().await?;
    }
    store.ready().await?;
    // Credential reads and writes fail closed independently of the rest of the API.
    let _rotation = match sources::credentials::Keys::read() {
        Ok(keys) => keys.start_rotation(store.clone()),
        Err(error) => {
            eprintln!("Integration credential storage unavailable: {error}");
            None
        }
    };
    let _retention = config
        .cloud
        .clone()
        .map(|cloud| maintenance::retention(store.clone(), cloud));
    let _dataset_recovery = datasets::start_recovery(store.clone());
    let scheduler = sources::scheduler(store.clone());
    let _scheduler = tokio_util::task::AbortOnDropHandle::new(scheduler);
    let health = Arc::new(maintenance::Health::default());
    let _maintenance =
        maintenance::start(store.clone(), config.maintenance_interval, health.clone());
    let evaluator = config.worker.then(|| evals::start(store.clone()));
    // Use the effective address of a pre-bound listener; never trust a request
    // header for links that carry a scoped transfer capability.
    let mut config = config;
    let addr = listener.local_addr()?;
    if config.public_url.is_none() && !addr.ip().is_unspecified() {
        config.public_url = Some(format!("http://{addr}"));
    }
    let executor = config
        .worker
        .then(|| executor::start(store.clone(), &mut config, addr))
        .transpose()?;
    let draining = config.draining.clone();
    let grace = config.drain;
    let origins = std::env::var("GRAD_CORS_ORIGINS").unwrap_or_default();
    let billing = Arc::new(billing::Billing::start(store.clone())?);
    let audit = access_audit::Writer::start()?;
    let (app, internal) = router(
        store.clone(),
        worker_auth,
        config,
        &origins,
        billing.clone(),
        audit.clone(),
    )?;
    let (app, metrics) = metrics::attach(app, store, billing, health, metrics_settings);
    // Keep the worker API online until the embedded trainer has checkpointed
    // and returned its lease. The listener then finishes its normal drain.
    let retiring = draining.clone();
    let shutdown = async move {
        shutdown.await;
        if let (Some(executor), Some(evaluator)) = (executor, evaluator) {
            retiring.store(true, std::sync::atomic::Ordering::Release);
            tokio::join!(executor.drain(), evaluator.drain());
        }
    };
    let result = listeners::serve(
        (listener, app),
        [("internal", internal), ("metrics", metrics)],
        draining,
        grace,
        shutdown,
    )
    .await;
    // Even a concurrent listener failure must not trigger stderr reporting
    // when the audit thread may still hold the lock.
    audit.drain().await?;
    result
}

type Listeners = (Router, Option<(u16, Router)>);

fn router(
    store: Store,
    worker_auth: internal::WorkerAuth,
    config: Config,
    origins: &str,
    billing: Arc<billing::Billing>,
    audit: access_audit::Writer,
) -> Result<Listeners, ServerError> {
    let catalog = grad_core::Catalog::configured(
        config.include_dev,
        std::env::var("GRAD_EXTRA_MODELS_JSON").ok().as_deref(),
    )
    .map_err(|_| ServerError::Configuration("Invalid GRAD_EXTRA_MODELS_JSON"))?;
    let state = AppState {
        audit,
        billing,
        local_notice: config.local_notice().map(Into::into),
        store,
        local_unauthed: config.local_unauthed,
        draining: config.draining,
        admin_hash: config.admin_hash,
        cloud: config.cloud,
        dataset_canary: config.dataset_canary,
        workers: Arc::new(config.workers),
        worker_auth: Arc::new(worker_auth),
        trainer_cache: Default::default(),
        workspace: config.workspace.into(),
        models: Arc::new(catalog.public()),
        catalog: Arc::new(catalog),
        downloads: tickets::Tickets::new(),
        public_url: config.public_url.map(Into::into),
        uploads: uploads::Uploads::new(config.storage_dir),
        ui: Arc::new(ui::Ui::load(config.ui_enabled, config.ui_dir.as_deref())?),
    };
    let api = Router::new()
        .route("/whoami", get(whoami))
        .route("/base-models", get(base_models))
        .merge(datasets::routes())
        .merge(evals::routes())
        .merge(trainers::routes())
        .merge(control::routes())
        .merge(cloud::routes())
        .merge(history::routes())
        .merge(checkpoints::routes())
        .merge(sources::routes())
        .route("/trainers", get(runs::trainers))
        .route(
            "/device-runs",
            post(device::report).layer(DefaultBodyLimit::max(128 * 1024)),
        )
        .route("/workers", get(registered::list).post(registered::register))
        .route("/workers/{id}", axum::routing::delete(registered::revoke))
        .route("/workers/{id}/runs", post(registered::submit))
        .route("/training-inputs", post(datasets::training_input))
        .route("/device-runs/model", post(device::save_model))
        .route("/device-runs/checkpoint", post(device::backup))
        .route("/device-checkpoints/{id}/download", get(device::restore))
        .route("/runs", get(runs::list).post(runs::create))
        .merge(projects::routes(state.store.clone()))
        .route("/runs/counts", get(runs::counts))
        .route("/runs/plan", post(runs::plan))
        .route("/runs/{id}", get(runs::get))
        .route("/runs/{id}/cancel", post(runs::cancel))
        .route("/runs/{id}/events", get(runs::events))
        .route("/runs/{id}/checkpoints", get(runs::checkpoints))
        .route("/runs/{id}/metrics", get(runs::metrics))
        .fallback(|| async {
            Problem::unsupported("This operation is not available in the native server.")
        })
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth::authenticate,
        ))
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024));

    let worker_api = queue::routes()
        .merge(datasets::internal())
        .merge(sources::internal())
        .merge(trainers::internal())
        .merge(evals::internal())
        .layer(middleware::from_fn_with_state(state.clone(), auth::worker))
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024));
    // Only the shared training operations belong on public ingress. Keep
    // managed credentials and the rest of the internal protocol private.
    let registered_api = queue::routes()
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth::registered_worker,
        ))
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024));
    let api = api
        .nest("/workers", registered_api)
        .merge(worker_api)
        .merge(trainers::endpoints());
    let api = Router::new()
        .route("/uploads/{ticket}", put(uploads::receive))
        .nest("/v1", api);
    let api = match cors::layer(origins)? {
        Some(layer) => api.layer(layer),
        None => api,
    };
    let private = internal::listener(&state)?;
    Ok((
        Router::new()
            .route(
                "/health/live",
                get(|| async { Json(json!({"status":"ok"})) }),
            )
            .route("/health/ready", get(ready))
            .route(
                "/openapi.json",
                get(|| async {
                    (
                        [(axum::http::header::CONTENT_TYPE, "application/json")],
                        include_str!(concat!(env!("OUT_DIR"), "/openapi.json")),
                    )
                }),
            )
            .route("/objects/{ticket}", get(uploads::receive_get))
            .route("/downloads/{ticket}", get(artifacts::receive))
            .merge(api)
            .fallback(ui::serve)
            .layer(middleware::from_fn(error::envelope))
            .with_state(state),
        private,
    ))
}

async fn ready(State(state): State<AppState>) -> error::Result<Json<Value>> {
    if state.draining.load(std::sync::atomic::Ordering::Acquire) {
        return Err(Problem::new(
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            "shutting_down",
            "Shutting down",
            "This replica is draining; retry on another one.",
        ));
    }
    state
        .store
        .health()
        .await
        .map_err(|_| Problem::unavailable())?;
    Ok(Json(json!({"status":"ready"})))
}

async fn whoami(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: axum::http::HeaderMap,
) -> Json<Value> {
    let console = console::base().map(|base| format!("{base}/runs"));
    let session = state.cloud.is_some() && cloud::is_session(&headers);
    let uploads = user.require("runs:write").is_ok() && user.require("artifacts:write").is_ok();
    let mut result = json!({
        "device_checkpoint_upload":uploads, "device_model_upload":uploads,"workspace_id":user.workspace, "workspace_name":user.workspace_name, "auth_kind":if state.local_unauthed{"dev"}else if session{"session"}else{"api_key"},
        "deployment_mode":if state.cloud.is_some(){"cloud"}else{"self-hosted"}, "console_url":console});
    if user.require("runs:write").is_ok() {
        result["execution_identity"] = json!(user.execution_identity());
    }
    Json(result)
}

async fn base_models(State(state): State<AppState>) -> error::Result<Json<Value>> {
    let prices = state.billing.prices().await?;
    Ok(Json(json!({"data":prices.listed(&state.models)})))
}

#[cfg(test)]
mod tests;
