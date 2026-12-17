//! Evaluation plans and client-driven, queued and dataset-scoring workflows.
mod aggregate;
mod api;
mod labels;
pub(crate) use labels::Labeling;
pub(crate) mod plan;
mod remote;
mod scoring;
pub use remote::remote_worker;
mod worker;

pub(crate) use worker::{claim_worker, complete_worker, heartbeat_worker};

use crate::{
    error::{Problem, Result},
    AppState,
};
use axum::{
    http::StatusCode,
    routing::{get, post},
    Router,
};
use serde_json::Value;

pub(crate) async fn recover_scores(store: &grad_store::Store) {
    match store.due_score_finalizations().await {
        Ok(jobs) => {
            for (ws, id) in jobs {
                let guard = grad_store::evals::Guard::Client {
                    workspace: &ws,
                    status: "awaiting_scores",
                };
                if let Err(e) = aggregate::finish(store, &ws, &id, &guard).await {
                    eprintln!("Score finalization for {id} will retry ({})", e.code());
                }
            }
        }
        Err(e) => eprintln!("Could not check pending score finalizations ({e})"),
    }
}

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/evals", get(crate::runs::evals).post(api::create))
        .route("/evals/plan", post(api::preview))
        .route("/evals/{id}", get(api::get))
        .route("/evals/{id}/cancel", post(api::cancel))
        .route("/evals/{id}/complete", post(api::complete))
        .route("/evals/{id}/scores", post(api::post_scores))
        .route(
            "/evals/{id}/outputs",
            get(api::outputs).post(api::post_outputs),
        )
        .route("/evals/{id}/results", get(api::results))
        .route("/evals/{id}/failures", get(api::failures))
        .route("/datasets/{name}/score", post(api::score))
}

pub(crate) fn internal() -> Router<AppState> {
    Router::new()
        .route("/trainer-jobs/{id}/outputs", post(worker::post))
        .route("/trainer-jobs/{id}/eval-outputs", post(worker::outputs))
        .route("/trainer-jobs/{id}/eval-scores", post(worker::scores))
}

fn array(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or_default()
}
fn text<'a>(v: &'a Value, key: &str) -> &'a str {
    v[key].as_str().unwrap_or_default()
}
fn invalid(code: &'static str, detail: impl Into<String>) -> Problem {
    Problem::new(
        StatusCode::UNPROCESSABLE_ENTITY,
        code,
        "Invalid evaluation",
        detail,
    )
}
fn conflict(code: &'static str, detail: impl Into<String>) -> Problem {
    Problem::new(StatusCode::CONFLICT, code, "Evaluation conflict", detail)
}

pub use worker::{start, Evaluator};
