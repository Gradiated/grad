use super::base;
use crate::error::{Problem, Result};
use reqwest::{Client, Method, StatusCode, Url};
use serde_json::Value;
use std::{env, path::Path, sync::OnceLock, time::Duration};

pub(super) const ACCESS_TYPE: &str = "urn:ietf:params:oauth:token-type:access_token";

fn client() -> Result<&'static Client> {
    static CLIENT: OnceLock<Option<Client>> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(Duration::from_secs(5))
                .timeout(Duration::from_secs(15))
                .build()
                .ok()
        })
        .as_ref()
        .ok_or_else(Problem::internal)
}

pub(super) fn setting(key: &str) -> Result<String> {
    env::var(key)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(Problem::unavailable)
}

pub(super) fn internal(path: &str) -> Result<Url> {
    let origin = base(&setting("CLOUD_INTERNAL_API_URL")?).ok_or_else(Problem::unavailable)?;
    let url = origin
        .join(path)
        .map_err(|_| Problem::invalid("Invalid Cloud path."))?;
    if url.origin() != origin.origin() {
        return Err(Problem::unavailable());
    }
    Ok(url)
}

pub(super) async fn authorize(scope: &str, subject: Option<&str>) -> Result<String> {
    if subject.is_none() {
        if let Some(result) = super::deployment_exchange::authorize_service_from_env(scope).await {
            return result;
        }
    }
    let endpoint = base(&setting("GRAD_CLOUD_TOKEN_URL")?).ok_or_else(Problem::unavailable)?;
    let resource = match setting("GRAD_CLOUD_INTERNAL_AUDIENCE") {
        Ok(resource) => resource,
        Err(_) => format!(
            "{}/internal",
            setting("GRAD_CLOUD_JWT_ISSUER")?.trim_end_matches('/')
        ),
    };
    let assertion = setting("GRAD_CLOUD_CLIENT_ASSERTION_FILE")?;
    let id = env::var("GRAD_CLOUD_CLIENT_ID").unwrap_or_else(|_| "service:grad".to_owned());
    let paired = env::var_os("GRAD_CLOUD_DELEGATION_ASSERTION_FILE").is_some()
        || env::var_os("GRAD_CLOUD_DELEGATION_CA_FILE").is_some();
    let expected = if paired {
        if !super::deployment_exchange::product_endpoint(&endpoint) {
            return Err(Problem::unavailable());
        }
        Some(super::deployment_exchange::PRODUCT_AUDIENCE)
    } else {
        None
    };
    let data = request_token(
        client()?.post(endpoint),
        Assertion::Product(Path::new(&assertion), expected),
        &id,
        &resource,
        scope,
        subject,
    )
    .await?;
    data["access_token"]
        .as_str()
        .filter(|s| s.starts_with("grada_"))
        .map(str::to_owned)
        .ok_or_else(Problem::unavailable)
}

pub(super) enum Assertion<'a> {
    Product(&'a Path, Option<&'a str>),
    Private(&'a Path),
}

pub(super) async fn request_token(
    request: reqwest::RequestBuilder,
    projection: Assertion<'_>,
    id: &str,
    resource: &str,
    scope: &str,
    subject: Option<&str>,
) -> Result<Value> {
    // Reopen the projection on every exchange to pick up kubelet rotation.
    use super::deployment_exchange::{projection_allowed, PRIVATE_AUDIENCE};
    let private = matches!(projection, Assertion::Private(_));
    let (assertion_file, expected) = match projection {
        Assertion::Product(path, audience) => (path, audience),
        Assertion::Private(path) => (path, Some(PRIVATE_AUDIENCE)),
    };
    let assertion = tokio::fs::read_to_string(assertion_file)
        .await
        .map_err(|_| Problem::unavailable())?;
    if !projection_allowed(&assertion, expected) {
        static PRODUCT_WARN: std::sync::Once = std::sync::Once::new();
        static PRIVATE_WARN: std::sync::Once = std::sync::Once::new();
        let (warning, destination) = if private {
            (&PRIVATE_WARN, "private")
        } else {
            (&PRODUCT_WARN, "product")
        };
        warning.call_once(|| {
            eprintln!("Grad refused to send the {destination} assertion. Check the projected token and its single destination audience.");
        });
        return Err(Problem::unavailable());
    }
    let mut form = vec![
        ("client_id", id),
        (
            "client_assertion_type",
            "urn:gradiated:params:oauth:client-assertion-type:kubernetes-service-account",
        ),
        ("client_assertion", assertion.trim()),
        ("resource", resource),
        ("scope", scope),
    ];
    match subject {
        Some(jwt) => form.extend([
            (
                "grant_type",
                "urn:ietf:params:oauth:grant-type:token-exchange",
            ),
            ("subject_token", jwt),
            ("subject_token_type", ACCESS_TYPE),
        ]),
        None => form.push(("grant_type", "client_credentials")),
    }
    let response = request
        .form(&form)
        .send()
        .await
        .map_err(|_| Problem::unavailable())?;
    let status = response.status();
    let data = response
        .json::<Value>()
        .await
        .map_err(|_| Problem::unavailable())?;
    if !status.is_success() {
        return Err(match data["error"].as_str() {
            Some("invalid_grant") if subject.is_some() => super::unauthorized(),
            Some("invalid_scope") if subject.is_some() => Problem::new(
                StatusCode::FORBIDDEN,
                "forbidden",
                "Forbidden",
                if scope == super::deployments::PLAYGROUND_SCOPE {
                    "Cloud declined the playground credential scope. Check the Cloud service configuration."
                } else if private {
                    "Cloud declined the requested deployment scope."
                } else {
                    "The login does not allow this operation."
                },
            ),
            _ => Problem::unavailable(),
        });
    }
    Ok(data)
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum ResponseKind {
    Deployment,
    Keys,
    Usage,
    Service,
}

pub(super) async fn send(
    method: Method,
    url: Url,
    secret: &str,
    body: Option<&Value>,
    timeout: u64,
    kind: ResponseKind,
) -> Result<(StatusCode, Value)> {
    send_with(method, url, secret, body, timeout, kind, &[]).await
}

pub(super) async fn send_with(
    method: Method,
    url: Url,
    secret: &str,
    body: Option<&Value>,
    timeout: u64,
    kind: ResponseKind,
    headers: &[(&str, &str)],
) -> Result<(StatusCode, Value)> {
    let mut req = client()?
        .request(method, url)
        .bearer_auth(secret)
        .timeout(Duration::from_secs(timeout));
    for (name, value) in headers {
        req = req.header(*name, *value);
    }
    if let Some(data) = body {
        req = req.json(data);
    }
    let res = req.send().await.map_err(|_| Problem::unavailable())?;
    let status = res.status();
    if kind == ResponseKind::Usage
        && matches!(
            status,
            StatusCode::CONFLICT | StatusCode::UNPROCESSABLE_ENTITY
        )
    {
        let data = res.json::<Value>().await.unwrap_or_default();
        return Ok((
            status,
            serde_json::json!({"refused":true,"code":data["code"],"event_id":data["event_id"]}),
        ));
    }
    if !status.is_success() {
        if matches!(kind, ResponseKind::Deployment | ResponseKind::Keys) {
            let retry = res
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse().ok());
            let data = res.json().await.unwrap_or_default();
            return Err(super::deployments::product_error(status, data, kind).retry_after(retry));
        }
        return Err(Problem::new(
            if status.is_client_error() {
                status
            } else {
                StatusCode::SERVICE_UNAVAILABLE
            },
            "cloud_request_failed",
            "Cloud request failed",
            "The service declined this operation.",
        ));
    }
    let bytes = res.bytes().await.map_err(|_| Problem::unavailable())?;
    let data = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).map_err(|_| Problem::unavailable())?
    };
    Ok((status, data))
}

pub(crate) async fn channel(
    channel: &str,
    method: Method,
    url: &str,
    body: Option<&Value>,
) -> Result<Value> {
    let url = base(url).ok_or_else(Problem::unavailable)?;
    let timeout = if channel == "eval_versions" { 600 } else { 15 };
    let kind = if channel == "billing_usage" {
        ResponseKind::Usage
    } else {
        ResponseKind::Service
    };
    let scope = match channel {
        "integrations" => "integrations:resolve",
        "prices" => "billing:prices",
        "billing_check" => "billing:check",
        "billing_usage" => "billing:usage",
        "eval_versions" => "evals:versions",
        "traces" => "traces:pull",
        _ => return Err(Problem::unavailable()),
    };
    let credential = authorize(scope, None).await?;
    send(method, url, &credential, body, timeout, kind)
        .await
        .map(|(_, v)| v)
}

pub(crate) async fn request(method: Method, path: &str, body: Option<&Value>) -> Result<Value> {
    channel("integrations", method, internal(path)?.as_str(), body).await
}

pub(crate) async fn traces(body: &Value) -> Result<Value> {
    let url = internal("/api/internal/v1/training/traces:pull")?;
    channel("traces", Method::POST, url.as_str(), Some(body)).await
}
