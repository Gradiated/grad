use super::{auth, Answer, CliError, CliResult, Ctx, Generation};
use grad_sdk::{config::DEFAULT_BASE_URL, ConfigFile};
use serde_json::{json, Value};

fn login_required() -> CliError {
    CliError::general(
        "inference_auth",
        "Cloud inference requires credentials with inference access",
    )
    .hint("Run grad login or set GRADIATED_API_KEY")
}

pub(super) enum Credentials {
    Login(std::sync::Arc<crate::oauth::InferenceSession>),
    ApiKey(String),
}

pub(super) fn credentials(ctx: &Ctx, file: &ConfigFile) -> CliResult<Credentials> {
    let cloud = super::target::cloud_context(ctx, file);
    let (client, login) = cloud.client_with_login()?;
    if client.base_url().trim_end_matches('/') != DEFAULT_BASE_URL {
        return Err(CliError::usage("Refusing to send Cloud inference to a non-Cloud endpoint. Check your profile and GRADIATED_BASE_URL."));
    }
    match login {
        Some(binding) if binding.request_inference => Ok(Credentials::Login(std::sync::Arc::new(
            crate::oauth::InferenceSession::new(cloud.global, binding),
        ))),
        Some(_) => Err(login_required()),
        None => client
            .resolved_config()
            .api_key
            .clone()
            .map(Credentials::ApiKey)
            .ok_or_else(login_required),
    }
}

pub(super) fn check_login(ctx: &Ctx, file: &ConfigFile) -> CliResult {
    credentials(ctx, file).map(drop)
}

pub(super) async fn generate(ctx: &Ctx, request: &Generation) -> CliResult<Answer> {
    let token = match credentials(ctx, &ConfigFile::load(&auth::config_path()?)?)? {
        Credentials::Login(session) => session.token().await?,
        Credentials::ApiKey(key) => key,
    };
    complete(DEFAULT_BASE_URL, &token, request).await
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

async fn complete(endpoint: &str, token: &str, request: &Generation) -> CliResult<Answer> {
    let Generation {
        model,
        prompt,
        max_tokens: max,
        temperature: temp,
    } = request;
    let payload = json!({
        "model": model,
        "messages": [{"role":"user","content":prompt}],
        "temperature":temp, "max_tokens":max, "stream":false,
    });
    let result = chat(&client()?, endpoint, token, payload).await?;
    let invalid = || CliError::general("inference_response", "Invalid Cloud chat response");
    let first = &result["choices"][0];
    let text = first["message"]["content"].as_str().ok_or_else(invalid)?;
    Ok(Answer {
        model: model.clone(),
        target: super::Target::Cloud,
        text: text.to_owned(),
        usage: result["usage"].clone(),
        finish_reason: first["finish_reason"].as_str().map(str::to_owned),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn cloud_request_and_response_use_one_shot_contract() {
        let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", server.local_addr().unwrap());
        let task = tokio::spawn(async move {
            let (mut stream, _) = server.accept().await.unwrap();
            let mut buf = Vec::new();
            loop {
                assert!(stream.read_buf(&mut buf).await.unwrap() > 0);
                if let Some((headers, body)) = String::from_utf8_lossy(&buf).split_once("\r\n\r\n")
                {
                    if let Ok(v) = serde_json::from_str::<Value>(body) {
                        assert!(headers.starts_with("POST /v1/chat/completions "));
                        assert!(headers
                            .to_ascii_lowercase()
                            .contains("authorization: bearer fixture"));
                        assert_eq!(v["messages"][0]["content"], "Hello");
                        assert_eq!(v["max_tokens"], 32);
                        assert_eq!(v["stream"], false);
                        assert_eq!(v["chat_template_kwargs"]["enable_thinking"], false);
                        break;
                    }
                }
            }
            let body = r#"{"choices":[{"message":{"content":"hi"},"finish_reason":"stop"}],"usage":{"total_tokens":12}}"#;
            stream
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
        });
        let result = complete(
            &endpoint,
            "fixture",
            &Generation {
                model: "qwen/qwen3.5-0.8b".into(),
                prompt: "Hello".into(),
                max_tokens: 32,
                temperature: 0.,
            },
        )
        .await
        .unwrap();
        task.await.unwrap();
        assert_eq!(result.text, "hi");
        assert_eq!(result.usage["total_tokens"], 12);
        assert_eq!(result.target, crate::commands::inference::Target::Cloud);
    }
}
