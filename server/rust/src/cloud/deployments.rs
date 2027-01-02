use super::{token, transport, TokenKind};
use crate::{
    auth::Principal,
    error::{Problem, Result},
    AppState,
};
use axum::{
    extract::{MatchedPath, Path, State},
    http::{HeaderMap, Method, StatusCode},
    routing::{get, post, put},
    Extension, Json, Router,
};
use serde_json::Value;
use std::collections::HashMap;

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/deployments/identity", get(forward))
        .route("/deployments/models/{model}", get(forward))
        .route(
            "/deployments/models/{model}/versions/{version}",
            get(forward),
        )
        .route("/deployments/models/{model}/versions", post(forward))
        .route("/deployments/models/{model}/production", put(forward))
        .route("/deployments/playground-credential", post(forward))
}

pub(super) const PLAYGROUND_SCOPE: &str = "playground:issue";

fn delegated_scope(method: &Method, route: &str) -> &'static str {
    if method == Method::POST && route.ends_with("/deployments/playground-credential") {
        PLAYGROUND_SCOPE
    } else if method == Method::GET {
        "models:read"
    } else {
        "models:deploy"
    }
}

async fn forward(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    method: Method,
    path: MatchedPath,
    Path(params): Path<HashMap<String, String>>,
    input: Option<Json<Value>>,
) -> Result<(StatusCode, Json<Value>)> {
    let Some(cloud) = &state.cloud else {
        return Err(Problem::new(
            StatusCode::NOT_FOUND,
            "deploy_unavailable",
            "Deploy unavailable",
            "This server is self-hosted. Download the artifact to serve it.",
        ));
    };
    let raw = token(&headers)?;
    if raw.kind != TokenKind::Access {
        return Err(Problem::new(
            StatusCode::FORBIDDEN,
            "api_key_deploys_direct",
            "Use the Cloud API",
            "Deploy using a login session or use your API key with the Cloud API.",
        ));
    }
    // A training delegation must never be exchanged for model access.
    if !cloud.is_login(&headers).await? {
        return Err(super::forbidden_scope());
    }
    let mut url = transport::internal("/api/internal/v1/training/workspaces")?;
    let route = path.as_str();
    let scope = delegated_scope(&method, route);
    let playground = scope == PLAYGROUND_SCOPE;
    let write = method != Method::GET && !playground;
    {
        let mut segments = url.path_segments_mut().map_err(|_| Problem::internal())?;
        segments.push(&user.workspace);
        let component = |key: &str| {
            params
                .get(key)
                .map(String::as_str)
                .filter(|s| !s.is_empty() && *s != "." && *s != ".." && s.len() <= 256)
                .ok_or_else(|| Problem::invalid("Invalid model or version name."))
        };
        if playground {
            segments.push("playground-credentials");
        } else if route.ends_with("/identity") {
            segments.push("member");
        } else {
            segments.push("models").push(component("model")?);
            if route.ends_with("/production") {
                segments.push("production");
            } else if route.contains("/versions") {
                segments.push("versions");
                if method == Method::GET {
                    segments.push(component("version")?);
                }
            }
        }
    }
    let body = input.map(|v| v.0);
    if write {
        let field = if method == Method::PUT {
            "version_id"
        } else {
            "artifact"
        };
        let valid = body.as_ref().and_then(Value::as_object).is_some_and(|obj| {
            obj.keys()
                .all(|k| k == field || (method == Method::POST && k == "name"))
                && obj
                    .get(field)
                    .and_then(Value::as_str)
                    .is_some_and(|s| (1..=256).contains(&s.len()))
                && obj.get("name").is_none_or(|v| {
                    v.as_str().is_some_and(|s| {
                        (1..=128).contains(&s.len())
                            && s.as_bytes()[0].is_ascii_alphanumeric()
                            && s.bytes()
                                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
                    })
                })
        });
        if !valid {
            return Err(Problem::invalid("Invalid deployment request."));
        }
    }
    let secret = match &cloud.deployment_exchange {
        Some(exchange) => exchange.authorize(scope, raw.secret).await?,
        None => transport::authorize(scope, Some(raw.secret)).await?,
    };
    let (status, response) = transport::send(
        method,
        url,
        &secret,
        body.as_ref().filter(|_| write),
        300,
        transport::ResponseKind::Deployment,
    )
    .await?;
    Ok((status, Json(response)))
}

pub(super) fn product_error(
    status: StatusCode,
    data: Value,
    kind: transport::ResponseKind,
) -> Problem {
    let (fallback, title, detail) = if kind == transport::ResponseKind::Keys {
        (
            "key_request_failed",
            "Key request failed",
            "Cloud declined this key request.",
        )
    } else {
        (
            "deploy_failed",
            "Deploy failed",
            "Cloud declined this deployment request.",
        )
    };
    if status == StatusCode::UNAUTHORIZED {
        return Problem::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "cloud_auth_unavailable",
            "Cloud unavailable",
            "Cloud refused the delegated token. Retry shortly.",
        );
    }
    let mapped = match status.as_u16() {
        402 => StatusCode::FORBIDDEN,
        400 | 403 | 404 | 409 | 410 | 413 | 422 | 429 | 503 => status,
        _ => StatusCode::BAD_GATEWAY,
    };
    let code = data["code"]
        .as_str()
        .filter(|s| {
            s.len() <= 64
                && s.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
                && s.bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        })
        .unwrap_or(fallback);
    Problem::new(
        mapped,
        code,
        data["title"].as_str().unwrap_or(title),
        data["detail"].as_str().unwrap_or(detail),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_playground_issuance_requests_the_issue_scope() {
        let route = "/v1/deployments/playground-credential";
        assert_eq!(delegated_scope(&Method::POST, route), "playground:issue");
        assert_eq!(delegated_scope(&Method::GET, route), "models:read");
        assert_eq!(
            delegated_scope(&Method::GET, "/v1/deployments/identity"),
            "models:read"
        );
        let versions = "/v1/deployments/models/{model}/versions";
        assert_eq!(delegated_scope(&Method::POST, versions), "models:deploy");
        assert_eq!(
            delegated_scope(&Method::PUT, "/v1/deployments/models/{model}/production"),
            "models:deploy"
        );
    }

    #[test]
    fn delegated_auth_is_distinct_from_user_login_and_billing() {
        for (input, expected) in [(401, 503), (402, 403), (404, 404), (429, 429), (500, 502)] {
            for kind in [
                transport::ResponseKind::Deployment,
                transport::ResponseKind::Keys,
            ] {
                let error = product_error(
                    StatusCode::from_u16(input).unwrap(),
                    json!({"code": "invalid/problem"}),
                    kind,
                );
                assert_eq!(error.status.as_u16(), expected);
            }
        }
        let keys = product_error(
            StatusCode::NOT_FOUND,
            json!({}),
            transport::ResponseKind::Keys,
        );
        assert_eq!(keys.code(), "key_request_failed");
    }
}
