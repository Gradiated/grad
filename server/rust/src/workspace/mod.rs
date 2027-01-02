//! Single-user loopback API. Choose this composition once, before serving.
//! The client protocol, UI, planner and trainer are shared with hosted Grad.
mod datasets;
mod formats;
mod hf;
mod jobs;
mod runs;
mod store;
mod trainer;
mod views;
pub use trainer::supervise;

/// The control socket is served outside the HTTP API and needs no user profile.
pub fn has_pending_training(root: &std::path::Path) -> rusqlite::Result<bool> {
    let db = rusqlite::Connection::open_with_flags(
        root.join("workspace.sqlite3"),
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
    )?;
    db.busy_timeout(std::time::Duration::from_millis(250))?;
    db.query_row(
        "SELECT EXISTS(SELECT 1 FROM runs WHERE body->>'status' IN ('queued','running'))",
        [],
        |row| row.get(0),
    )
}

use crate::{
    auth,
    error::{self, Problem, Result},
    tickets::Tickets,
    ui::Ui,
    uploads::{Ticket, Uploads},
    ServerError,
};
use axum::{
    extract::{DefaultBodyLimit, Request},
    http::StatusCode,
    middleware::{self, Next},
    routing::{get, put},
    Json, Router,
};

use serde_json::json;
use std::future::{Future, IntoFuture};
use std::{path::PathBuf, sync::Arc};
use store::Store;
use subtle::ConstantTimeEq;
use tokio::{net::TcpListener, sync::Notify};

#[derive(Clone)]
struct Workspace {
    db: Store,
    root: Arc<PathBuf>,
    supervisor: Arc<std::path::Path>,
    wake: Arc<Notify>,
    imports: Arc<Notify>,
    uploads: Uploads,
    staging: Arc<tokio::sync::Mutex<()>>,
    tickets: Tickets<Ticket>,
    downloads: Tickets<crate::artifacts::Download>,
    exports: Tickets<views::ExportFile>,
    export_lock: Arc<tokio::sync::Mutex<()>>,
    origin: Arc<str>,
}

pub async fn serve(
    listener: TcpListener,
    root: PathBuf,
    supervisor: PathBuf,
    key: [u8; 32],
    stop: impl Future<Output = ()>,
) -> std::result::Result<(), ServerError> {
    if !listener.local_addr()?.ip().is_loopback() {
        return Err(ServerError::Configuration(
            "Workspace must bind to loopback",
        ));
    }
    let ui = Arc::new(Ui::load(true, None)?);
    let db = Store::open(&root)
        .map_err(|_| ServerError::Configuration("Cannot open the local SQLite workspace"))?;
    let state = Workspace {
        db,
        uploads: Uploads::new(root.clone()),
        staging: Default::default(),
        root: Arc::new(root),
        supervisor: supervisor.into(),
        wake: Default::default(),
        imports: Default::default(),
        tickets: Tickets::new(),
        downloads: Tickets::new(),
        exports: Tickets::new(),
        export_lock: Default::default(),
        origin: format!("http://{}", listener.local_addr()?).into(),
    };
    let api = Router::new()
        .route("/whoami", get(whoami))
        .route(
            "/base-models",
            get(|| async { Json(json!({"data":grad_core::models(true)})) }),
        )
        .merge(crate::projects::routes(state.db.clone()))
        .merge(datasets::routes())
        .merge(views::routes())
        .merge(runs::routes())
        .fallback(|| async {
            Problem::unsupported("This operation requires a hosted Grad server.")
        })
        .layer(middleware::from_fn_with_state(key, authenticate));
    let app = Router::new()
        .nest("/v1", api)
        .route(
            "/health/ready",
            get(|| async { Json(json!({"status":"ok"})) }),
        )
        .route("/health/live", get(|| async { StatusCode::OK }))
        .route("/uploads/{ticket}", put(datasets::receive))
        .route("/downloads/{ticket}", get(runs::receive))
        .route("/exports/{ticket}", get(views::receive))
        .fallback(move |req: Request| async move { ui.response(req) })
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(middleware::from_fn(error::envelope))
        .with_state(state.clone());
    let (done, shutdown) = tokio::sync::oneshot::channel();
    let server = axum::serve(listener, app).with_graceful_shutdown(async move {
        let _ = shutdown.await;
    });
    tokio::pin!(stop);
    let mut serving = std::pin::pin!(server.into_future());
    tokio::select! {
        result = &mut serving => return Ok(result?),
        _ = &mut stop => {},
        _ = hf::work(&state) => unreachable!(),
        _ = jobs::work(&state) => unreachable!(),
        _ = datasets::cleanup(&state) => unreachable!(),
    }
    let _ = done.send(());
    // A client may still be following a run over an open event stream.
    if let Ok(result) = tokio::time::timeout(std::time::Duration::from_secs(2), serving).await {
        result?;
    }
    Ok(())
}

async fn whoami() -> Json<serde_json::Value> {
    Json(
        json!({"workspace_id":"local","workspace_name":"Local","auth_kind":"api_key",
        "deployment_mode":"self-hosted","console_url":null}),
    )
}

async fn authenticate(
    axum::extract::State(key): axum::extract::State<[u8; 32]>,
    mut req: Request,
    next: Next,
) -> Result<axum::response::Response> {
    if !bool::from(key.ct_eq(&auth::key_hash(req.headers())?)) {
        return Err(auth::unauthorized());
    }
    req.extensions_mut().insert(auth::Principal {
        actor: "local".into(),
        workspace_name: Some("Local".into()),
        workspace: "local".into(),
        scopes: vec!["admin".into()],
    });
    Ok(next.run(req).await)
}
