//! Browser access to the bearer-authenticated API is opt-in. The embedded
//! dashboard is same-origin and needs no cross-origin permissions.
use crate::ServerError;
use axum::http::{HeaderName, HeaderValue, Method};
use tower_http::cors::CorsLayer;

pub(crate) fn layer(raw: &str) -> Result<Option<CorsLayer>, ServerError> {
    let invalid = || {
        ServerError::Configuration(
            "GRAD_CORS_ORIGINS requires comma-separated HTTPS origins (HTTP on loopback only)",
        )
    };
    let mut origins = Vec::new();
    for origin in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let url = reqwest::Url::parse(origin).map_err(|_| invalid())?;
        let local = matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"));
        if url.origin().ascii_serialization() != origin
            || !(url.scheme() == "https" || (url.scheme() == "http" && local))
        {
            return Err(invalid());
        }
        origins.push(HeaderValue::from_str(origin).map_err(|_| invalid())?);
    }
    if origins.is_empty() {
        return Ok(None);
    }
    Ok(Some(
        CorsLayer::new()
            .allow_origin(origins)
            .allow_methods([
                Method::GET,
                Method::POST,
                Method::PUT,
                Method::PATCH,
                Method::DELETE,
            ])
            .allow_headers(
                [
                    "authorization",
                    "content-type",
                    "idempotency-key",
                    "last-event-id",
                    "x-request-id",
                    "x-api-key",
                    "anthropic-version",
                    "x-grad-device-checkpoint",
                    "x-grad-session",
                    "x-grad-session-id",
                    "x-session-id",
                ]
                .map(HeaderName::from_static),
            )
            .expose_headers(
                [
                    "x-request-id",
                    "retry-after",
                    "x-artifact-sha256",
                    "content-disposition",
                ]
                .map(HeaderName::from_static),
            )
            .max_age(std::time::Duration::from_secs(600)),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::Body,
        http::{header, Request},
        routing::post,
        Router,
    };
    use tower::ServiceExt;
    #[tokio::test]
    async fn only_configured_origins_receive_preflight_permission() {
        assert!(layer("").unwrap().is_none());
        for origin in [
            "*",
            "https://u@host",
            "https://host/",
            "http://host",
            "http://localhost.example",
        ] {
            assert!(layer(origin).is_err());
        }
        let cors = layer("https://console.example, http://localhost:9000")
            .unwrap()
            .unwrap();
        let app = Router::new()
            .route("/v1/uploads", post(|| async {}))
            .layer(cors);
        for (origin, allowed) in [
            ("https://console.example", true),
            ("http://localhost:9000", true),
            ("https://other.example", false),
        ] {
            let res = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("OPTIONS")
                        .uri("/v1/uploads")
                        .header(header::ORIGIN, origin)
                        .header(header::ACCESS_CONTROL_REQUEST_METHOD, "POST")
                        .header(
                            header::ACCESS_CONTROL_REQUEST_HEADERS,
                            "content-type,x-grad-device-checkpoint",
                        )
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                res.headers()
                    .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                    .is_some(),
                allowed
            );
            if allowed {
                assert!(res.headers()[header::ACCESS_CONTROL_ALLOW_HEADERS]
                    .to_str()
                    .unwrap()
                    .split(',')
                    .any(|h| h.trim().eq_ignore_ascii_case("x-grad-device-checkpoint")));
            }
            assert!(!res
                .headers()
                .contains_key(header::ACCESS_CONTROL_ALLOW_CREDENTIALS));
        }
    }
}
