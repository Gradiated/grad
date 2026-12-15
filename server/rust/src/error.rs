use axum::{
    extract::Request,
    http::{header, HeaderValue, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
    Json,
};
use grad_store::StoreError;
use serde_json::json;
use uuid::Uuid;

pub(crate) type Result<T> = std::result::Result<T, Problem>;

#[derive(Clone, Debug)]
pub(crate) struct Problem {
    pub status: StatusCode,
    code: &'static str,
    title: &'static str,
    detail: String,
}

impl Problem {
    pub fn new(
        status: StatusCode,
        code: &'static str,
        title: &'static str,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            status,
            code,
            title,
            detail: detail.into(),
        }
    }

    pub fn invalid(detail: impl Into<String>) -> Self {
        Self::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "validation_error",
            "Validation failed",
            detail,
        )
    }

    pub fn missing(resource: &'static str, code: &'static str, id: &str) -> Self {
        Self::new(
            StatusCode::NOT_FOUND,
            code,
            "Resource not found",
            format!("{resource} '{id}' was not found."),
        )
    }

    pub fn unsupported(detail: impl Into<String>) -> Self {
        Self::new(
            StatusCode::NOT_IMPLEMENTED,
            "unsupported",
            "Not available on this server",
            detail,
        )
    }

    pub fn unavailable() -> Self {
        Self::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "store_unavailable",
            "Database unavailable",
            "The training store is unavailable.",
        )
    }

    pub fn internal() -> Self {
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            "Internal server error",
            "The request could not be completed.",
        )
    }

    fn render(&self, id: &str) -> Response {
        let body = Json(json!({
            "type":format!("https://gradiated.com/problems/{}",self.code),
            "status":self.status.as_u16(), "code":self.code, "title":self.title,
            "detail":self.detail.chars().take(4000).collect::<String>(), "request_id":id
        }));
        (
            self.status,
            [(header::CONTENT_TYPE, "application/problem+json")],
            body,
        )
            .into_response()
    }
}

impl From<StoreError> for Problem {
    fn from(error: StoreError) -> Self {
        match error {
            StoreError::InvalidCursor => Self::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_cursor",
                "Unprocessable request",
                "The pagination cursor is malformed.",
            ),
            StoreError::InvalidFilter => Self::invalid("Invalid list filter."),
            StoreError::NotFound => Self::new(
                StatusCode::NOT_FOUND,
                "not_found",
                "Not found",
                "The requested resource was not found.",
            ),
            StoreError::Conflict => Self::new(
                StatusCode::CONFLICT,
                "conflict",
                "Conflict",
                "The operation conflicts with existing data.",
            ),
            StoreError::Unsupported => Self::unsupported(
                "This operation requires a storage format unavailable in the native server.",
            ),
            StoreError::Unavailable | StoreError::PendingMigrations => Self::unavailable(),
            _ => Self::internal(),
        }
    }
}

// Defer serialization to the outer middleware so every error gets the request's
// original correlation ID, including middleware and extractor rejections.
impl IntoResponse for Problem {
    fn into_response(self) -> Response {
        let mut response = self.status.into_response();
        response.extensions_mut().insert(self);
        response
    }
}

pub(crate) async fn envelope(req: Request, next: Next) -> Response {
    let id = req
        .headers()
        .get("x-request-id")
        .filter(|id| {
            (1..=128).contains(&id.len())
                && id
                    .as_bytes()
                    .iter()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        })
        .cloned()
        .unwrap_or_else(|| format!("req_{}", Uuid::new_v4()).parse().unwrap());
    let mut res = next.run(req).await;
    if let Some(problem) = res.extensions_mut().remove::<Problem>() {
        res = problem.render(id.to_str().unwrap());
    } else if res.status().is_client_error() {
        let problem = match res.status() {
            StatusCode::PAYLOAD_TOO_LARGE => Problem::new(
                res.status(),
                "payload_too_large",
                "Request payload too large",
                "Use a smaller batch or a staged upload.",
            ),
            StatusCode::METHOD_NOT_ALLOWED => Problem::new(
                res.status(),
                "method_not_allowed",
                "Method not allowed",
                "This resource does not support the requested method.",
            ),
            _ => Problem::invalid("Invalid request body, parameters or query."),
        };
        res = problem.render(id.to_str().unwrap());
    }
    let headers = res.headers_mut();
    headers.insert("x-request-id", id);
    for (name, value) in [
        ("x-content-type-options", "nosniff"),
        ("x-frame-options", "DENY"),
        ("referrer-policy", "no-referrer"),
        ("cache-control", "no-store"),
    ] {
        headers
            .entry(name)
            .or_insert(HeaderValue::from_static(value));
    }
    res
}
