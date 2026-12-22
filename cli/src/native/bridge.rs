//! A temporary, single-model connection for one coding client.
use super::*;
pub enum Token {
    Key(String),
    Login(std::sync::Arc<crate::oauth::InferenceSession>),
}
pub struct Bridge {
    pub url: String,
    pub key: String,
    task: tokio::task::JoinHandle<()>,
}
impl Drop for Bridge {
    fn drop(&mut self) {
        self.task.abort()
    }
}
pub async fn bridge(
    client: reqwest::Client,
    base: &'static str,
    id: &str,
    token: Option<Token>,
) -> CliResult<Bridge> {
    use axum::{
        body::Body,
        http::{HeaderMap, Uri},
        response::Response,
        routing::post,
        Json, Router,
    };
    let mut random = [0u8; 32];
    getrandom::getrandom(&mut random).map_err(err)?;
    let key = hex::encode(random);
    let auth = format!("Bearer {key}");
    let secret = key.clone();
    let model = id.to_owned();
    let token = std::sync::Arc::new(token);
    let handler = move |uri: Uri, headers: HeaderMap, Json(body): Json<Value>| {
        let client = client.clone();
        let token = token.clone();
        let allowed = headers
            .get("authorization")
            .is_some_and(|v| v == auth.as_str())
            || headers
                .get("x-api-key")
                .is_some_and(|v| v == secret.as_str());
        let matches = body["model"] == model;
        async move {
            let path = uri.path();
            if !allowed || !matches {
                return protocol::error(path, 403, "Invalid session or model");
            }
            let mut req = client.post(format!("{base}{path}")).json(&body);
            match token.as_ref() {
                Some(Token::Key(k)) => req = req.bearer_auth(k),
                Some(Token::Login(l)) => match l.clone().token().await {
                    Ok(k) => req = req.bearer_auth(k),
                    Err(_) => return protocol::error(path, 401, "Login required"),
                },
                None => (),
            }
            let Ok(res) = req.send().await else {
                return protocol::error(path, 502, "Inference endpoint unavailable");
            };
            let mut builder = Response::builder().status(res.status());
            if let Some(t) = res.headers().get("content-type") {
                builder = builder.header("content-type", t);
            }
            builder.body(Body::from_stream(res.bytes_stream())).unwrap()
        }
    };
    let app = Router::new()
        .route("/v1/responses", post(handler.clone()))
        .route("/v1/messages", post(handler.clone()))
        .route("/v1/chat/completions", post(handler))
        .layer(axum::extract::DefaultBodyLimit::max(8 * 1024 * 1024));
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await?;
    let url = format!("http://{}", listener.local_addr()?);
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Ok(Bridge { url, key, task })
}
