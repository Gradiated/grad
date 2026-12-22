use super::*;
use axum::{
    extract::{Path, State},
    http::header::CACHE_CONTROL,
    response::IntoResponse,
    routing::post,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use futures_util::StreamExt;

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route(
            "/internal/v1/workspaces/{ws}/shared-runs/{id}",
            get(super::shared_run::read),
        )
        .route("/internal/v1/workspaces/{ws}/artifacts/{id}", get(resolve))
        .route(
            "/internal/v1/workspaces/{ws}/integrations/{id}/usage",
            get(usage),
        )
        .route(
            "/internal/v1/workspaces/{ws}/integrations/{id}/rotated",
            post(rotated),
        )
}

fn identifier(id: &str) -> Result<()> {
    if !(1..=64).contains(&id.len())
        || !id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
    {
        return Err(Problem::invalid(
            "Invalid workspace or integration identifier.",
        ));
    }
    Ok(())
}

async fn usage(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path((ws, id)): Path<(String, String)>,
) -> Result<impl IntoResponse> {
    identifier(&ws)?;
    crate::cloud::service(&s, &headers, &ws, &["integrations:usage"]).await?;
    identifier(&id)?;
    let used = s.store.integration_usage(&ws, &id).await?;
    Ok(([(CACHE_CONTROL, "no-store")], Json(json!({"used_by":used}))))
}

async fn rotated(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path((ws, id)): Path<(String, String)>,
) -> Result<Json<Value>> {
    identifier(&ws)?;
    crate::cloud::service(&s, &headers, &ws, &["integrations:rotated"]).await?;
    identifier(&id)?;
    let resumed = s.store.resume_sources(&ws, &id).await?;
    Ok(Json(json!({"resumed":resumed})))
}

async fn resolve(
    State(s): State<AppState>,
    headers: HeaderMap,
    Path((ws, id)): Path<(String, String)>,
) -> Result<impl IntoResponse> {
    identifier(&ws)?;
    let scope =
        crate::cloud::service(&s, &headers, &ws, &["artifacts:pin", "artifacts:read"]).await?;
    let missing = || Problem::missing("Artifact", "artifact_not_found", &id);
    let artifact = s.store.artifact(&ws, &id).await?.ok_or_else(missing)?;
    if artifact["format"] == "reference" {
        return Err(Problem::new(
            StatusCode::CONFLICT,
            "artifact_not_servable",
            "Artifact not servable",
            "Reference bundles cannot serve inference.",
        ));
    }
    // A name can be moved to another release. Resolve the storage object by immutable ID.
    let release_id = artifact["id"].as_str().ok_or_else(Problem::internal)?;
    let key = s
        .store
        .artifact_key(&ws, release_id)
        .await?
        .ok_or_else(missing)?;
    let objects = s.store.objects()?;
    let mismatch = || {
        Problem::new(
            StatusCode::CONFLICT,
            "artifact_checksum_mismatch",
            "Artifact checksum unavailable",
            "The stored bundle does not match the recorded SHA-256.",
        )
    };
    let mut stream = objects.stream(&key).await.map_err(|_| mismatch())?;
    let mut digest = Sha256::new();
    let mut bytes = 0u64;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|_| mismatch())?;
        bytes += chunk.len() as u64;
        digest.update(chunk);
    }
    let sha: [u8; 32] = digest.finalize().into();
    if artifact["sha256"] != hex::encode(sha) {
        return Err(mismatch());
    }
    let key = if scope == "artifacts:pin" {
        s.store
            .pin_serving_release(&ws, release_id, &key, &sha, bytes)
            .await?
    } else {
        key
    };
    let url = match objects.signed_get_for(&key, 900).await? {
        Some(url) => url,
        None => crate::uploads::get_url(&s, &key).await?,
    };
    let expires =
        crate::tickets::timestamp(time::OffsetDateTime::now_utc() + time::Duration::seconds(900))?;
    Ok((
        [(CACHE_CONTROL, "no-store")],
        Json(json!({"artifact":artifact,"object":{
        "key":key,"sha256":artifact["sha256"],"checksum_sha256":STANDARD.encode(sha),"checksum_type":"FULL_OBJECT","size_bytes":bytes
    },"download_url":url,"expires_at":expires})),
    ))
}
