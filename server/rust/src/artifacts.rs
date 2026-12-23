use crate::common::{check_slug, idempotency};
use axum::http::{HeaderMap, StatusCode};
use axum::{
    body::Body,
    extract::{Path, Query, State},
    http::header,
    response::{IntoResponse, Response},
    Extension, Json,
};
use serde_json::{json, Value};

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
    Ok(crate::console::Resource::Artifact.json(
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
    Ok(crate::console::Resource::Artifact.json(
        state
            .store
            .artifact(user.require("artifacts:read")?, &reference)
            .await?
            .ok_or_else(|| missing(&reference))?,
    ))
}

#[derive(Clone)]
pub(super) struct Download {
    key: String,
    objects: grad_store::Objects,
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
            .artifact_key(ws, id)
            .await?
            .ok_or_else(|| missing(id))?;
        Self::new(&artifact, path, state.store.objects()?.clone())
    }

    pub(crate) fn new(
        artifact: &Value,
        path: String,
        objects: grad_store::Objects,
    ) -> Result<Self> {
        let text = |field: &str| artifact[field].as_str().ok_or_else(Problem::internal);
        let filename = format!("{}-{}.grad.tar.gz", text("name")?, text("version")?);
        if !filename
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_'))
        {
            return Err(Problem::internal());
        }
        Ok(Self {
            key: path,
            objects,
            filename,
            sha: text("sha256")?.to_owned(),
            size: artifact["size_bytes"]
                .as_u64()
                .ok_or_else(Problem::internal)?,
        })
    }

    pub(crate) async fn stream(self) -> Result<Response> {
        let len = self.objects.head(&self.key).await?;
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
            Body::from_stream(self.objects.stream(&self.key).await?),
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
    if let Some(url) = grant.objects.public_get(&grant.key, 900).await? {
        let expires_at = crate::tickets::timestamp(
            time::OffsetDateTime::now_utc() + time::Duration::minutes(15),
        )?;
        return Ok(Json(
            json!({"url":url,"expires_at":expires_at,"sha256":grant.sha,
            "size_bytes":grant.size,"filename":grant.filename}),
        ));
    }
    let origin = state.public_url.as_deref().ok_or_else(|| {
        Problem::unsupported(
            "Set GRAD_PUBLIC_URL to the server's HTTP(S) origin when listening on all addresses.",
        )
    })?;
    download_ticket(&state.downloads, origin, grant)
}

pub(crate) fn download_ticket(
    tickets: &crate::tickets::Tickets<Download>,
    origin: &str,
    grant: Download,
) -> Result<Json<Value>> {
    let (token, expires_at) = tickets.issue(grant.clone())?;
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

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Import {
    name: Option<String>,
    base_model: String,
    format: Option<String>,
    source: Value,
}

pub(crate) async fn create_import(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Json(input): Json<Import>,
) -> Result<(StatusCode, Json<Value>)> {
    let ws = user.require("artifacts:write")?;
    let format = input.format.as_deref().unwrap_or("peft_lora");
    if !matches!(
        format,
        "peft_lora"
            | "merged_safetensors"
            | "cartridge"
            | "encoder_safetensors"
            | "router_bundle"
            | "decision_bundle"
            | "reward_bundle"
    ) {
        return Err(Problem::invalid("Unknown artifact format."));
    }
    if !state.models.iter().any(|m| m["id"] == input.base_model) {
        return Err(Problem::invalid("Unknown base model."));
    }
    let mut source = input.source;
    let (key, provenance, name) = match source["kind"].as_str() {
        Some("upload") => {
            let sha = source["upload_id"]
                .as_str()
                .ok_or_else(|| Problem::invalid("Expected upload_id."))?;
            let key = crate::uploads::staging(ws, sha)?;
            source = json!({"kind":"upload","upload_id":sha,"size_bytes":state.store.objects()?.head(&key).await?});
            (
                Some(key),
                "upload",
                input
                    .name
                    .ok_or_else(|| Problem::invalid("An upload requires an artifact name."))?,
            )
        }
        Some("hf") => {
            let repo = crate::datasets::validate_repo(&source)?;
            let fallback = repo
                .rsplit('/')
                .next()
                .unwrap_or_default()
                .to_ascii_lowercase();
            crate::sources::bind_hf(&state.store, ws, &mut source).await?;
            (None, "import", input.name.unwrap_or(fallback))
        }
        _ => return Err(Problem::invalid("Expected upload or hf source.")),
    };
    check_slug(&name)?;
    let payload = json!({"upload_key":key,"artifact":{"name":name,"format":format,"base_model":input.base_model,
        "source":source,"artifact_id":null,"error_code":null,
        "provenance":{"source":provenance,"trainer_id":null,"run_id":null,"uploader":(provenance=="upload").then_some(&user.actor),"uri":null}}});
    Ok((
        StatusCode::ACCEPTED,
        Json(
            state
                .store
                .queue_import(ws, &payload, idempotency(&headers)?)
                .await?,
        ),
    ))
}

pub(crate) async fn imports(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Query(list): Query<List>,
) -> Result<Json<Value>> {
    Ok(Json(
        s.store
            .artifact_imports(user.require("artifacts:read")?, &list.query()?)
            .await?,
    ))
}
pub(crate) async fn get_import(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    Ok(Json(
        s.store
            .import_record(user.require("artifacts:read")?, &id, true)
            .await?
            .ok_or_else(|| Problem::missing("artifact import", "artifact_import_not_found", &id))?,
    ))
}
