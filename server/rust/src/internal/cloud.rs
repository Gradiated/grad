use super::*;
use crate::cloud::{service, ServiceRoute};
use axum::{
    extract::{Path, State},
    http::header::CACHE_CONTROL,
    response::IntoResponse,
    routing::post,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use grad_store::StoreError;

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
    service(
        s.cloud.as_deref(),
        &headers,
        ServiceRoute::IntegrationUsage {
            workspace: &ws,
            id: &id,
        },
    )
    .await?;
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
    service(
        s.cloud.as_deref(),
        &headers,
        ServiceRoute::IntegrationRotated {
            workspace: &ws,
            id: &id,
        },
    )
    .await?;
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
    let scope = service(
        s.cloud.as_deref(),
        &headers,
        ServiceRoute::Artifact {
            workspace: &ws,
            id: &id,
        },
    )
    .await?;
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
    let mut sha = [0; 32];
    hex::decode_to_slice(
        artifact["sha256"].as_str().ok_or_else(Problem::internal)?,
        &mut sha,
    )
    .map_err(|_| Problem::internal())?;
    let bytes = artifact["size_bytes"]
        .as_u64()
        .ok_or_else(Problem::internal)?;
    let key = s
        .store
        .verified_release_key(&ws, release_id, &sha, bytes, scope == "artifacts:pin")
        .await
        .map_err(|e| match e {
            StoreError::Conflict | StoreError::NotFound => Problem::new(
                StatusCode::CONFLICT,
                "artifact_checksum_mismatch",
                "Artifact checksum unavailable",
                "The stored bundle does not match the recorded SHA-256.",
            ),
            e => e.into(),
        })?;
    let objects = s.store.objects()?;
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
