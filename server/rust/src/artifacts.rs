use axum::{
    body::Body,
    extract::{Path, Query, State},
    http::header,
    response::{IntoResponse, Response},
    Extension, Json,
};
use serde_json::{json, Value};
use std::path::PathBuf;
use tokio::fs::File;
use tokio_util::io::ReaderStream;

use crate::{
    common::List,
    error::{Problem, Result},
    AppState, Principal,
};

pub(super) async fn list(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Query(mut query): Query<List>,
) -> Result<Json<Value>> {
    let ws = user.require("artifacts:read")?;
    let name = query.name.take();
    Ok(Json(
        state
            .store
            .artifacts_named(ws, &query.query()?, name.as_deref())
            .await?,
    ))
}

fn missing(reference: &str) -> Problem {
    Problem::missing("artifact", "artifact_not_found", reference)
}

pub(super) async fn get(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(reference): Path<String>,
) -> Result<Json<Value>> {
    Ok(Json(
        state
            .store
            .artifact(user.require("artifacts:read")?, &reference)
            .await?
            .ok_or_else(|| missing(&reference))?,
    ))
}

#[derive(Clone)]
pub(super) struct Download {
    path: PathBuf,
    filename: String,
    sha: String,
    size: u64,
}

impl Download {
    async fn lookup(state: &AppState, user: &Principal, reference: &str) -> Result<Self> {
        let ws = user.require("artifacts:read")?;
        let artifact = state
            .store
            .artifact(ws, reference)
            .await?
            .ok_or_else(|| missing(reference))?;
        let text = |field: &str| artifact[field].as_str().ok_or_else(Problem::internal);
        // Bind @latest to this immutable version, including the verified metadata.
        let id = text("id")?;
        let path = state
            .store
            .artifact_path(ws, id)
            .await?
            .ok_or_else(|| missing(id))?;
        let filename = format!("{}-{}.grad.tar.gz", text("name")?, text("version")?);
        if !filename
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_'))
        {
            return Err(Problem::internal());
        }
        Ok(Self {
            path,
            filename,
            sha: text("sha256")?.to_owned(),
            size: artifact["size_bytes"]
                .as_u64()
                .ok_or_else(Problem::internal)?,
        })
    }

    async fn stream(self) -> Result<Response> {
        let file = File::open(self.path)
            .await
            .map_err(|_| Problem::internal())?;
        let len = file
            .metadata()
            .await
            .map_err(|_| Problem::internal())?
            .len();
        if self.size != len {
            return Err(Problem::internal());
        }
        Ok((
            [
                (header::CONTENT_TYPE, "application/octet-stream".to_owned()),
                (header::CONTENT_LENGTH, len.to_string()),
                (
                    header::CONTENT_DISPOSITION,
                    format!("attachment; filename=\"{}\"", self.filename),
                ),
                (
                    header::HeaderName::from_static("x-artifact-sha256"),
                    self.sha,
                ),
            ],
            Body::from_stream(ReaderStream::new(file)),
        )
            .into_response())
    }
}

pub(super) async fn download(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(reference): Path<String>,
) -> Result<Response> {
    Download::lookup(&state, &user, &reference)
        .await?
        .stream()
        .await
}

pub(super) async fn download_url(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(reference): Path<String>,
) -> Result<Json<Value>> {
    let grant = Download::lookup(&state, &user, &reference).await?;
    let origin = state.public_url.as_deref().ok_or_else(|| {
        Problem::unsupported(
            "Set GRAD_PUBLIC_URL to the server's HTTP(S) origin when listening on all addresses.",
        )
    })?;
    let (token, expires_at) = state.downloads.issue(grant.clone())?;
    Ok(Json(json!({
        "url":format!("{origin}/downloads/{token}"),
        "expires_at":expires_at,"sha256":grant.sha,
        "size_bytes":grant.size,"filename":grant.filename,
    })))
}

pub(super) async fn receive(
    State(state): State<AppState>,
    Path(ticket): Path<String>,
) -> Result<Response> {
    state.downloads.resolve(&ticket)?.stream().await
}
