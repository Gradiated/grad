use crate::{
    common::idempotency,
    error::{Problem, Result},
    AppState, Principal,
};
use axum::{
    body::Bytes,
    extract::{Path, State},
    http::{header, HeaderMap, StatusCode},
    Extension, Json,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Upload {
    kind: String,
    mime: String,
    data: String,
}

pub(crate) fn inspect(kind: &str, mime: &str, data: &[u8]) -> Result<()> {
    let riff = data.starts_with(b"RIFF");
    let valid = match (kind, mime) {
        ("image", "image/png") => data.starts_with(b"\x89PNG\r\n\x1a\n"),
        ("image", "image/jpeg") => data.starts_with(b"\xff\xd8\xff"),
        ("image", "image/webp") => riff && data.get(8..12) == Some(b"WEBP"),
        ("audio", "audio/wav") => riff && data.get(8..12) == Some(b"WAVE"),
        _ => false,
    };
    if !valid {
        return Err(Problem::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_media",
            "Invalid media",
            "Media type and file signature must match.",
        ));
    }
    let max = if kind == "image" { 5 } else { 10 };
    if data.len() > max * 1024 * 1024 {
        return Err(Problem::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "media_too_large",
            "Media too large",
            format!("Maximum size is {max} MiB."),
        ));
    }
    Ok(())
}

pub(crate) async fn upload(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<(StatusCode, Json<Value>)> {
    let ws = user
        .require("runs:write")
        .or_else(|_| user.require("datasets:write"))?;
    idempotency(&headers)?;
    let ct = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_lowercase();
    let (kind, mime, data) = if ct.is_empty() || ct == "application/json" || ct.ends_with("+json") {
        let Upload { kind, mime, data } = serde_json::from_slice(&body)
            .map_err(|_| Problem::invalid("Expected kind, mime and base64 data."))?;
        let data = STANDARD
            .decode(data)
            .map_err(|_| Problem::invalid("Invalid base64 data."))?;
        (kind, mime, data)
    } else {
        (
            if ct == "audio/wav" { "audio" } else { "image" }.to_owned(),
            ct,
            body.to_vec(),
        )
    };
    inspect(&kind, &mime, &data)?;
    Ok((
        StatusCode::CREATED,
        Json(state.store.save_media(ws, &kind, &mime, data).await?),
    ))
}

pub(crate) async fn get(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    let ws = user
        .require("runs:read")
        .or_else(|_| user.require("datasets:read"))?;
    Ok(Json(state.store.media(ws, &id).await?.ok_or_else(
        || Problem::missing("media", "media_not_found", &id),
    )?))
}
