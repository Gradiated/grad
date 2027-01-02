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
    code: String,
    title: String,
    retry_after: Option<u64>,
    used_by: Option<Box<serde_json::Value>>,
    detail: String,
}

impl Problem {
    pub fn new(
        status: StatusCode,
        code: impl Into<String>,
        title: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            status,
            code: code.into(),
            title: title.into(),
            retry_after: None,
            used_by: None,
            detail: detail.into(),
        }
    }

    pub fn code(&self) -> &str {
        &self.code
    }

    pub fn detail(&self) -> &str {
        &self.detail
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

    pub fn retry_after_seconds(&self) -> Option<u64> {
        self.retry_after
    }

    pub fn retry_after(mut self, seconds: Option<u64>) -> Self {
        self.retry_after = seconds.filter(|s| *s > 0);
        self
    }

    pub fn integration_in_use(usage: serde_json::Value) -> Self {
        let mut problem = Self::new(
            StatusCode::CONFLICT,
            "integration_in_use",
            "Conflict",
            "Remove the sources using this integration or wait for its pending jobs to finish before deleting it.",
        );
        problem.used_by = Some(Box::new(usage));
        problem
    }

    fn render(&self, id: &str) -> Response {
        let mut body = json!({
            "type":format!("https://gradiated.com/problems/{}",self.code),
            "status":self.status.as_u16(), "code":self.code, "title":self.title,
            "detail":self.detail.chars().take(4000).collect::<String>(), "request_id":id
        });
        if let Some(usage) = &self.used_by {
            body["used_by"] = usage.as_ref().clone();
        }
        let mut response = (
            self.status,
            [(header::CONTENT_TYPE, "application/problem+json")],
            Json(body),
        )
            .into_response();
        if let Some(seconds) = self.retry_after {
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, seconds.into());
        }
        response
    }
}

impl From<StoreError> for Problem {
    fn from(error: StoreError) -> Self {
        match error {
            StoreError::QueueLimit { limit } => Self::new(
                StatusCode::TOO_MANY_REQUESTS,
                "queue_limit",
                "Too many queued jobs",
                format!("This workspace can queue up to {limit} jobs (runs, imports and evals). Wait for some to start, or cancel queued jobs, then retry."),
            ),
            StoreError::IdempotencyReused => Self::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "idempotency_key_reused",
                "Idempotency key reused",
                "Use a new key for a different request.",
            ),
            StoreError::InvalidCursor => Self::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_cursor",
                "Unprocessable request",
                "The pagination cursor is malformed.",
            ),
            StoreError::ProjectRequired => Self::invalid("This workspace has multiple projects. Set the project field to a project name or pass --project NAME in the CLI."),
            StoreError::InvalidFilter => Self::invalid("Invalid list filter."),
            StoreError::InvalidTokenCount => Self::invalid("Expected a non-negative integer for tokens_processed."),
            StoreError::NotFound => Self::new(
                StatusCode::NOT_FOUND,
                "not_found",
                "Not found",
                "The requested resource was not found.",
            ),
            StoreError::SourceDatasetChanged => Self::new(
                StatusCode::CONFLICT,
                "source_dataset_version_changed",
                "Dataset version changed",
                "Retry against the latest version.",
            ),
            StoreError::SourceRemoved => Self::new(
                StatusCode::CONFLICT,
                "source_removed",
                "Source removed",
                "The source no longer owns this sync.",
            ),
            StoreError::EncryptedDataset => Self::new(
                StatusCode::CONFLICT,
                "encrypted_dataset",
                "Encrypted dataset",
                "This operation does not yet support encrypted dataset parts.",
            ),
            StoreError::InvalidModelUpload => Self::invalid(StoreError::InvalidModelUpload.to_string()),
            StoreError::EncryptedModelTooLarge | StoreError::StagedDownloadTooLarge => Self::new(
                StatusCode::UNPROCESSABLE_ENTITY, "encrypted_model_too_large", "Encrypted model limit exceeded",
                error.to_string(),
            ),
            StoreError::EncryptedHistoryBudget => Self::new(
                StatusCode::UNPROCESSABLE_ENTITY, "encrypted_history_budget_exceeded", "Encrypted history read limit exceeded",
                "The dataset history took too long to read. Check storage latency or reduce the number of active parts. Do not retry automatically.",
            ),
            StoreError::EncryptedAppendTooLarge => Self::new(
                StatusCode::UNPROCESSABLE_ENTITY, "encrypted_dataset_too_large", "Encrypted dataset limit exceeded",
                "This write exceeds the encrypted dataset limit of 100,000 input rows or 32 MiB of stored or decoded data.",
            ),
            StoreError::PreviewTooLarge => Self::new(
                StatusCode::UNPROCESSABLE_ENTITY, "dataset_preview_too_large", "Dataset preview unavailable",
                "This version exceeds the preview limit of 100,000 input rows or 32 MiB of stored parts.",
            ),
            StoreError::DatasetDeleted => Self::new(
                StatusCode::GONE,
                "dataset_deleted",
                "Dataset deleted",
                "The original dataset was deleted. Use a new idempotency key for a new write.",
            ),
            StoreError::DatasetSnapshotMismatch => Self::invalid(
                "The saved dataset snapshot is unavailable in this workspace. Specify --dataset to intentionally select new data.",
            ),
            StoreError::DatasetBusy => Self::new(
                StatusCode::CONFLICT,
                "dataset_busy",
                "Dataset is being published",
                "A dataset version is being published. Retry this write after publication.",
            ).retry_after(Some(5)),
            StoreError::CheckpointExpired => Self::new(
                StatusCode::GONE,
                "checkpoint_expired",
                "Checkpoint expired",
                "The recovery checkpoint for this step expired and cannot be reactivated.",
            ),
            StoreError::CheckpointExists => Self::new(
                StatusCode::CONFLICT,
                "checkpoint_exists",
                "Checkpoint already saved",
                "This optimizer step already has a recovery checkpoint.",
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
            StoreError::Unavailable | StoreError::Valkey | StoreError::PendingMigrations => Self::unavailable(),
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

pub(crate) async fn envelope(mut req: Request, next: Next) -> Response {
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
    if let Ok(value) = id.to_str() {
        if let Ok(uuid) = Uuid::parse_str(value.strip_prefix("req_").unwrap_or(value)) {
            req.extensions_mut()
                .insert(crate::access_audit::RequestId(uuid));
        }
    }
    let mut res = next.run(req).await;
    let audit = res
        .extensions_mut()
        .remove::<crate::access_audit::Pending>();
    let problem = if let Some(problem) = res.extensions_mut().remove::<Problem>() {
        Some(problem)
    } else if res.status().is_client_error()
        && !res
            .headers()
            .get(header::CONTENT_TYPE)
            .is_some_and(|v| v.as_bytes().starts_with(b"application/json"))
    {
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
        Some(problem)
    } else {
        None
    };
    if let Some(problem) = problem {
        crate::metrics::count_error(problem.code());
        let mut rendered = problem.render(id.to_str().unwrap());
        for (name, value) in res.headers() {
            if *name == header::ALLOW
                || *name == header::VARY
                || name.as_str().starts_with("access-control-")
            {
                rendered.headers_mut().append(name, value.clone());
            }
        }
        res = rendered;
    }
    if let Some(audit) = audit {
        audit.finish(&mut res);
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

#[test]
fn invalid_usage_and_unreadable_records_have_distinct_responses() {
    let usage = Problem::from(StoreError::InvalidTokenCount);
    assert_eq!(usage.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(usage.detail().contains("tokens_processed"));

    let record = Problem::from(StoreError::InvalidRecord);
    assert_eq!(record.status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(record.code(), "internal_error");
}

#[test]
fn encrypted_dataset_requires_a_compatible_operation() {
    let problem = Problem::from(StoreError::EncryptedDataset);
    assert_eq!(problem.status, StatusCode::CONFLICT);
    assert_eq!(problem.code(), "encrypted_dataset");
    let invalid = Problem::from(StoreError::InvalidModelUpload);
    assert_eq!(invalid.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(invalid.code(), "validation_error");
    let model = Problem::from(StoreError::EncryptedModelTooLarge);
    assert_eq!(model.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(model.code(), "encrypted_model_too_large");
    let staged = Problem::from(StoreError::StagedDownloadTooLarge);
    assert_eq!(staged.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(staged.code(), "encrypted_model_too_large");
    assert!(!StoreError::EncryptedModelTooLarge
        .to_string()
        .contains("512"));
    assert!(StoreError::StagedDownloadTooLarge
        .to_string()
        .contains("512"));
    let limit = Problem::from(StoreError::EncryptedAppendTooLarge);
    assert_eq!(limit.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(limit.code(), "encrypted_dataset_too_large");
    let history = Problem::from(StoreError::EncryptedHistoryBudget);
    assert_eq!(history.status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(history.code(), "encrypted_history_budget_exceeded");
}
