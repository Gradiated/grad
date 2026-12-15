//! Native Grad HTTP application. The same router serves an embedded local
//! listener or the standalone process. Storage owns all SQL and migrations.
mod artifacts;
mod auth;
mod common;
mod config;
mod datasets;
mod error;
pub mod executor;
mod runs;
mod tickets;
mod ui;
mod uploads;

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
}

#[derive(Clone)]
struct AppState {
    store: Store,
    admin_hash: [u8; 32],
    workspace: Arc<str>,
    models: Arc<Vec<Value>>,
    local_notice: Option<Arc<str>>,
    uploads: uploads::Uploads,
    downloads: tickets::Tickets<artifacts::Download>,
    public_url: Option<Arc<str>>,
    ui: Arc<ui::Ui>,
}

pub async fn migrate(database_url: &str) -> Result<Vec<&'static str>, ServerError> {
    Ok(Store::connect(database_url).await?.migrate().await?)
}

pub async fn serve(config: Config) -> Result<(), ServerError> {
    let listener = TcpListener::bind((config.host.as_str(), config.port)).await?;
    serve_on(listener, config).await
}

pub async fn serve_on(listener: TcpListener, config: Config) -> Result<(), ServerError> {
    let store = Store::connect_lazy(&config.database_url)?.with_blob_dir(&config.storage_dir);
    if config.migrate {
        store.migrate().await?;
    }
    store.ready().await?;
    let _executor = config.worker.then(|| {
        executor::start(
            store.clone(),
            config.storage_dir.clone(),
            config.device.clone(),
        )
    });
    // Use the effective address of a pre-bound listener; never trust a request
    // header for links that carry a scoped transfer capability.
    let mut config = config;
    let addr = listener.local_addr()?;
    if config.public_url.is_none() && !addr.ip().is_unspecified() {
        config.public_url = Some(format!("http://{addr}"));
    }
    let app = router(store, config)?;
    eprintln!("grad-server listening at {}", listener.local_addr()?);
    axum::serve(listener, app).await?;
    Ok(())
}

fn router(store: Store, config: Config) -> Result<Router, ServerError> {
    let state = AppState {
        local_notice: config.local_notice().map(Into::into),
        store,
        admin_hash: config.admin_hash,
        workspace: config.workspace.into(),
        models: Arc::new(grad_core::models(config.include_dev)),
        downloads: tickets::Tickets::new(),
        public_url: config.public_url.map(Into::into),
        uploads: uploads::Uploads::new(config.storage_dir.join("uploads")),
        ui: Arc::new(ui::Ui::load(config.ui_enabled, config.ui_dir.as_deref())?),
    };
    let api = Router::new()
        .route("/whoami", get(whoami))
        .route("/base-models", get(base_models))
        .route("/uploads", post(uploads::ticket))
        .route("/datasets", get(datasets::list).post(datasets::create))
        .route("/datasets/{name}", get(datasets::get))
        .route(
            "/datasets/{name}/records",
            get(datasets::records).post(datasets::push),
        )
        .route("/datasets/{name}/imports", post(datasets::import))
        .route("/imports", get(datasets::imports))
        .route("/imports/{id}", get(datasets::get_import))
        .route("/evals", get(runs::evals))
        .route("/trainers", get(runs::trainers))
        .route("/runs", get(runs::list).post(runs::create))
        .route("/runs/counts", get(runs::counts))
        .route("/runs/plan", post(runs::plan))
        .route("/runs/{id}", get(runs::get))
        .route("/runs/{id}/cancel", post(runs::cancel))
        .route("/runs/{id}/events", get(runs::events))
        .route("/runs/{id}/checkpoints", get(runs::checkpoints))
        .route("/runs/{id}/metrics", get(runs::metrics))
        .route("/artifacts", get(artifacts::list))
        .route("/artifacts/{reference}", get(artifacts::get))
        .route(
            "/artifacts/{reference}/download-url",
            get(artifacts::download_url),
        )
        .route("/artifacts/{reference}/download", get(artifacts::download))
        .fallback(|| async {
            Problem::unsupported("This operation is not available in the native server.")
        })
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth::authenticate,
        ))
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024));

    Ok(Router::new()
        .route(
            "/health/live",
            get(|| async { Json(json!({"status":"ok"})) }),
        )
        .route("/health/ready", get(ready))
        .route("/downloads/{ticket}", get(artifacts::receive))
        .route("/uploads/{ticket}", put(uploads::receive))
        .nest("/v1", api)
        .fallback(ui::serve)
        .layer(middleware::from_fn(error::envelope))
        .with_state(state))
}

async fn ready(State(state): State<AppState>) -> error::Result<Json<Value>> {
    state
        .store
        .health()
        .await
        .map_err(|_| Problem::unavailable())?;
    Ok(Json(json!({"status":"ready"})))
}

async fn whoami(Extension(user): Extension<Principal>) -> Json<Value> {
    Json(
        json!({"workspace_id":user.workspace, "workspace_name":null, "auth_kind":"api_key",
        "deployment_mode":"self-hosted", "console_url":null}),
    )
}

async fn base_models(State(state): State<AppState>) -> Json<Value> {
    Json(json!({"data":state.models.as_ref()}))
}

#[cfg(test)]
mod tests;
