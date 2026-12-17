use crate::{
    common::{check_slug, List},
    error::{Problem, Result},
    uploads, AppState, Principal,
};
use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    Extension, Json,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde::Deserialize;
use serde_json::{json, Map, Value};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Create {
    name: String,
    version: Option<String>,
    format: Option<String>,
    upload_id: Option<String>,
    bundle_tar_gz_b64: Option<String>,
    #[serde(default)]
    default_spec: Map<String, Value>,
}
#[derive(Deserialize)]
pub(crate) struct Get {
    #[serde(default)]
    include_bundle_url: bool,
}

pub(crate) async fn create(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Json(input): Json<Create>,
) -> Result<(StatusCode, Json<Value>)> {
    let ws = user.require("runs:write")?;
    check_slug(&input.name)?;
    if input.version.as_ref().is_some_and(|v| {
        v.len() > 64
            || !v.as_bytes().first().is_some_and(u8::is_ascii_alphanumeric)
            || !v
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    }) || !matches!(input.format.as_deref(), None | Some("sandbox" | "harbor"))
    {
        return Err(Problem::invalid("Invalid environment version or format."));
    }
    let bytes = match (input.upload_id, input.bundle_tar_gz_b64) {
        (Some(sha), None) => uploads::staged(&s, ws, &sha, 64 * 1024 * 1024).await?,
        (None, Some(text)) => {
            let bytes = STANDARD
                .decode(text)
                .map_err(|_| Problem::invalid("Invalid base64 bundle."))?;
            if bytes.len() > 2 * 1024 * 1024 {
                return Err(Problem::invalid(
                    "Use a staged upload for bundles larger than 2 MiB.",
                ));
            }
            bytes
        }
        _ => {
            return Err(Problem::invalid(
                "Provide exactly one upload_id or bundle_tar_gz_b64.",
            ))
        }
    };
    let env = s
        .store
        .create_environment(
            ws,
            &input.name,
            input.version.as_deref(),
            input.format.as_deref(),
            Value::Object(input.default_spec),
            bytes,
        )
        .await
        .map_err(|e| {
            if matches!(e, grad_store::StoreError::InvalidRecord) {
                Problem::invalid("Invalid environment bundle.")
            } else {
                e.into()
            }
        })?;
    Ok((StatusCode::CREATED, Json(env)))
}

pub(crate) async fn list(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Query(mut q): Query<List>,
) -> Result<Json<Value>> {
    let name = q.name.take();
    Ok(Json(
        s.store
            .environments(user.require("runs:read")?, &q.query()?, name.as_deref())
            .await?,
    ))
}
fn missing(id: &str) -> Problem {
    Problem::missing("environment", "environment_not_found", id)
}
pub(crate) async fn get(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
    Query(q): Query<Get>,
) -> Result<Json<Value>> {
    let (mut env, key) = s
        .store
        .environment(user.require("runs:read")?, &id)
        .await?
        .ok_or_else(|| missing(&id))?;
    if q.include_bundle_url {
        env["bundle_url"] = json!(uploads::public_get_url(&s, &key).await?);
    }
    Ok(Json(env))
}
pub(crate) async fn delete(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    let ws = user.require("runs:write")?;
    let (env, _) = s
        .store
        .environment(ws, &id)
        .await?
        .ok_or_else(|| missing(&id))?;
    let id = env["id"].as_str().ok_or_else(Problem::internal)?;
    if !s.store.delete_environment(ws, id).await? {
        return Err(missing(id));
    }
    Ok(Json(json!({"id":id,"deleted":true})))
}
