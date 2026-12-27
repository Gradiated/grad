use super::{CliError, CliResult, Ctx};
use crate::oauth::InferenceAuth;
use grad_sdk::{config::DEFAULT_BASE_URL, ConfigFile};
use serde_json::{json, Value};

fn login_required() -> CliError {
    CliError::general(
        "inference_auth",
        "Cloud inference requires credentials with inference access",
    )
    .hint("Run grad login or set GRADIATED_API_KEY")
}

pub(super) fn credentials(ctx: &Ctx, file: &ConfigFile) -> CliResult<InferenceAuth> {
    Ok(access(ctx, file)?.0)
}

pub(super) fn access(ctx: &Ctx, file: &ConfigFile) -> CliResult<(InferenceAuth, grad_sdk::Client)> {
    let cloud = super::target::cloud_context(ctx, file);
    let (client, login) = cloud.client_with_login()?;
    if client.base_url().trim_end_matches('/') != DEFAULT_BASE_URL {
        return Err(CliError::usage("Refusing to send Cloud inference to a non-Cloud endpoint. Check your profile and GRADIATED_BASE_URL."));
    }
    let auth = match login {
        Some(binding) if binding.request_inference => Ok(InferenceAuth::Login(
            std::sync::Arc::new(crate::oauth::InferenceSession::new(cloud.global, binding)),
        )),
        Some(_) => Err(login_required()),
        None => client
            .resolved_config()
            .api_key
            .clone()
            .map(InferenceAuth::ApiKey)
            .ok_or_else(login_required),
    }?;
    Ok((auth, client))
}

pub(super) fn check_login(ctx: &Ctx, file: &ConfigFile) -> CliResult {
    credentials(ctx, file).map(drop)
}

pub(super) fn client() -> CliResult<reqwest::Client> {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .connect_timeout(std::time::Duration::from_secs(15))
        .read_timeout(std::time::Duration::from_secs(180))
        .build()
        .map_err(|_| CliError::general("cloud_client", "Cannot initialize inference client"))
}

pub(super) async fn chat(
    http: &reqwest::Client,
    endpoint: &str,
    token: &str,
    mut payload: Value,
) -> CliResult<Value> {
    payload["chat_template_kwargs"] = json!({"enable_thinking":false});
    let resp = http
        .post(format!("{endpoint}/v1/chat/completions"))
        .timeout(std::time::Duration::from_secs(180))
        .bearer_auth(token)
        .json(&payload)
        .send()
        .await
        .map_err(|_| {
            CliError::general(
                "inference_transport",
                "Cloud response unavailable. Usage unknown. Request was not retried.",
            )
        })?;
    if matches!(resp.status().as_u16(), 401 | 403) {
        return Err(login_required());
    }
    if !resp.status().is_success() {
        return Err(CliError::general(
            "inference_http",
            format!("Cloud inference returned {}", resp.status()),
        ));
    }
    let invalid = || CliError::general("inference_response", "Invalid Cloud chat response");
    resp.json().await.map_err(|_| invalid())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{http::HeaderMap, routing::post, Json, Router};

    #[tokio::test]
    async fn cloud_request_and_response_use_one_shot_contract() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let router = Router::new().route(
            "/v1/chat/completions",
            post(|headers: HeaderMap, Json(body): Json<Value>| async move {
                assert_eq!(headers["authorization"], "Bearer fixture");
                assert_eq!(body["messages"][0]["content"], "Hello");
                assert_eq!(body["max_tokens"], 32);
                assert_eq!(body["stream"], false);
                assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
                Json(json!({
                    "choices": [{"message": {"content":"hi"}, "finish_reason":"stop"}],
                    "usage": {"total_tokens":12}
                }))
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let payload = json!({
            "model":"qwen/qwen3.5-0.8b",
            "messages":[{"role":"user","content":"Hello"}],
            "max_tokens":32, "stream":false
        });
        let result = chat(&client().unwrap(), &base, "fixture", payload)
            .await
            .unwrap();
        server.abort();
        assert_eq!(result["choices"][0]["message"]["content"], "hi");
        assert_eq!(result["usage"]["total_tokens"], 12);
    }

    #[tokio::test]
    async fn piped_cloud_chat_uses_standard_options_and_auth_errors() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let router = Router::new().route(
            "/v1/chat/completions",
            post(|Json(body): Json<Value>| async move {
                assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
                axum::http::StatusCode::FORBIDDEN
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let err = chat(
            &client().unwrap(),
            &base,
            "fixture",
            json!({"model":"fixture","messages":[]}),
        )
        .await
        .unwrap_err();
        server.abort();
        assert_eq!(err.code, "inference_auth");
    }
}
