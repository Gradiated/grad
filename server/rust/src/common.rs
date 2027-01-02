use axum::http::{HeaderMap, StatusCode};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use grad_store::{RunQuery, StoreError};
use serde::Deserialize;

use crate::error::{Problem, Result};

#[derive(Deserialize, Default)]
pub(super) struct List {
    pub limit: Option<u32>,
    pub cursor: Option<String>,
    pub q: Option<String>,
    pub status: Option<String>,
    pub name: Option<String>,
    pub dataset: Option<String>,
    pub project_id: Option<String>,
}

impl List {
    pub fn run_query(mut self) -> Result<RunQuery> {
        let project_id = self.project_id.take();
        if project_id
            .as_ref()
            .is_some_and(|id| id.is_empty() || id.len() > 200 || id.contains('\0'))
        {
            return Err(Problem::invalid("Invalid project ID."));
        }
        Ok(RunQuery {
            project_id,
            ..self.query()?
        })
    }

    pub fn query(self) -> Result<RunQuery> {
        let mut status = Vec::new();
        if let Some(raw) = self.status {
            if raw.len() > 200 {
                return Err(Problem::invalid("Status filter is too long."));
            }
            for item in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                status.push(item.to_owned());
            }
            if status.is_empty() {
                return Err(Problem::invalid("Expected at least one status."));
            }
        }
        Ok(RunQuery {
            limit: self.limit.unwrap_or(50).min(200),
            cursor: self.cursor,
            status,
            q: self.q,
            project_id: None,
        })
    }
}

pub(super) fn check_slug(name: &str) -> Result<()> {
    let valid = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
    if name.len() > 64
        || !name.bytes().next().is_some_and(valid)
        || !name
            .bytes()
            .all(|b| valid(b) || matches!(b, b'.' | b'_' | b'-'))
    {
        return Err(Problem::invalid("Dataset name must start with a lowercase letter or digit and use at most 64 lowercase letters, digits, dots, underscores or hyphens."));
    }
    Ok(())
}

pub(super) fn idempotency(headers: &HeaderMap) -> Result<Option<&str>> {
    let Some(value) = headers.get("idempotency-key") else {
        return Ok(None);
    };
    if (1..=255).contains(&value.len()) && value.as_bytes().iter().all(u8::is_ascii_graphic) {
        Ok(value.to_str().ok())
    } else {
        Err(Problem::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "idempotency_key_invalid",
            "Invalid Idempotency-Key",
            "Idempotency-Key must be 1 to 255 visible ASCII characters.",
        ))
    }
}

pub(super) fn cursor(index: u64) -> String {
    URL_SAFE_NO_PAD.encode(format!("[{index}]"))
}

pub(super) fn position(cursor: Option<&str>) -> Result<usize> {
    let Some(s) = cursor else {
        return Ok(0);
    };
    if s.len() > 512 {
        return Err(StoreError::InvalidCursor.into());
    }
    let raw = URL_SAFE_NO_PAD
        .decode(s)
        .map_err(|_| StoreError::InvalidCursor)?;
    let [index] =
        serde_json::from_slice::<[usize; 1]>(&raw).map_err(|_| StoreError::InvalidCursor)?;
    Ok(index)
}

pub(super) fn replay_headers(replayed: bool) -> HeaderMap {
    let mut headers = HeaderMap::new();
    if replayed {
        headers.insert(
            "idempotent-replayed",
            axum::http::HeaderValue::from_static("true"),
        );
    }
    headers
}
