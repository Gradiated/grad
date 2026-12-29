//! Only explicitly served models are visible on the loopback listener.
use super::*;
use axum::{
    extract::State,
    routing::{get, post},
    Json, Router,
};

async fn command(State(state): State<Shared>, Json(op): Json<Control>) -> Json<Value> {
    Json(
        Manager::apply(state, op)
            .await
            .unwrap_or_else(|e| json!({"error":e.message, "code":e.code})),
    )
}
pub(super) fn api(state: Shared, public: bool) -> Router {
    let app = Router::new()
        .route("/health", get(|| async { Json(json!({"status":"ok"})) }))
        .route(
            "/v1/models",
            get(move |State(state): State<Shared>| async move {
                let data: Vec<_> = state
                    .lock()
                    .await
                    .visible(public)
                    .map(|w| json!({"id":w.id(public),"object":"model","owned_by":"grad"}))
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
                    let key = if public {
                        let manager = state.lock().await;
                        let Some(id) = manager.public_key(model) else {
                            return protocol::error(path, 404, "Model is not loaded");
                        };
                        id.to_owned()
                    } else {
                        model.to_owned()
                    };
                    let handle = {
                        let mut m =
                            match Manager::ready(&state, &key, Recovery::Generate { public }).await
                            {
                                Ok(m) => m,
                                Err(error) => return protocol::error(path, 503, &error.message),
                            };
                        let Some(worker) = m
                            .workers
                            .get_mut(&key)
                            .filter(|w| !public || (w.public() && w.id(true) == model))
                        else {
                            return protocol::error(path, 404, "Model is not loaded");
                        };
                        worker.acquire()
                    };
                    protocol::generate(handle, path, input, key).await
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
