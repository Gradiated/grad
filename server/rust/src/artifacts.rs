use crate::common::{check_slug, idempotency};
use axum::http::{HeaderMap, StatusCode};
use axum::{
    body::Body,
    extract::{Path, Query, State},
    http::header,
    response::{IntoResponse, Response},
    Extension, Json,
};
use grad_store::workspace_objects::ModelDownload;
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
    info: Attachment,
}

#[derive(Clone)]
struct Attachment {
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
            .await
            .map_err(|error| match error {
                grad_store::StoreError::Unsupported => Problem::new(
                    StatusCode::CONFLICT,
                    "artifact_download_url_unavailable",
                    "Download URL unavailable",
                    "A download URL is unavailable for this storage format. For encrypted releases, use the authenticated /download endpoint on a server with access to the encrypted store.",
                ),
                other => other.into(),
            })?
            .ok_or_else(|| missing(id))?;
        Self::new(&artifact, path, state.store.objects()?.clone())
    }

    pub(crate) fn new(
        artifact: &Value,
        path: String,
        objects: grad_store::Objects,
    ) -> Result<Self> {
        Ok(Self {
            key: path,
            objects,
            info: Attachment::new(artifact)?,
        })
    }

    pub(crate) async fn stream(self) -> Result<Response> {
        if self.info.size != self.objects.head(&self.key).await? {
            return Err(Problem::internal());
        }
        let body = Body::from_stream(self.objects.stream(&self.key).await?);
        Ok(self.info.response(body))
    }
}

impl Attachment {
    fn new(artifact: &Value) -> Result<Self> {
        let text = |field: &str| artifact[field].as_str().ok_or_else(Problem::internal);
        let filename =
            grad_store::workspace_objects::model_filename(text("name")?, text("version")?)?;
        Ok(Self {
            filename,
            sha: text("sha256")?.to_owned(),
            size: artifact["size_bytes"]
                .as_u64()
                .ok_or_else(Problem::internal)?,
        })
    }

    fn response(self, body: Body) -> Response {
        (
            [
                (header::CONTENT_TYPE, "application/octet-stream".to_owned()),
                (header::CONTENT_LENGTH, self.size.to_string()),
                (
                    header::CONTENT_DISPOSITION,
                    format!("attachment; filename=\"{}\"", self.filename),
                ),
                (
                    header::HeaderName::from_static("x-artifact-sha256"),
                    self.sha,
                ),
            ],
            body,
        )
            .into_response()
    }
}

// A socket under backpressure can stop polling the body altogether. The
// timer must run independently, without keeping a disconnected response alive.
fn staged_body(chunks: Vec<axum::body::Bytes>) -> Body {
    use std::{
        io,
        sync::{Arc, Mutex},
        time::Duration,
    };
    use tokio::time::{sleep_until, Instant};
    use tokio_util::task::AbortOnDropHandle;

    const IDLE: Duration = Duration::from_secs(30);
    const MAX_RESPONSE: Duration = Duration::from_secs(10 * 60);
    let count = chunks.len();
    let start = Instant::now();
    let expires = start + MAX_RESPONSE;
    let mut deadline = start + IDLE;
    let pending = Arc::new(Mutex::new((deadline, chunks.into_iter())));
    let weak = Arc::downgrade(&pending);
    let timer = AbortOnDropHandle::new(tokio::spawn(async move {
        loop {
            sleep_until(deadline).await;
            let Some(pending) = weak.upgrade() else {
                return;
            };
            let mut state = pending.lock().unwrap();
            deadline = state.0;
            if Instant::now() >= deadline {
                let unsent = std::mem::take(&mut state.1);
                drop(state);
                drop(unsent);
                return;
            }
        }
    }));

    Body::from_stream(async_stream::stream! {
        let _timer = timer;
        for _ in 0..count {
            let next = {
                let mut state = pending.lock().unwrap();
                let now = Instant::now();
                if now >= state.0 {
                    None
                } else {
                    state.0 = (now + IDLE).min(expires);
                    state.1.next()
                }
            };
            let Some(chunk) = next else {
                drop(pending);
                yield Err(io::Error::from(io::ErrorKind::TimedOut));
                break;
            };
            yield Ok(chunk);
        }
    })
}

pub(crate) async fn stream_model(
    store: &grad_store::Store,
    meta: &Value,
    source: ModelDownload,
) -> Result<Response> {
    let (size, body) = match source {
        ModelDownload::Legacy(key) => {
            return Download::new(meta, key, store.objects()?.clone())?
                .stream()
                .await;
        }
        ModelDownload::Verified(bytes) => (bytes.len() as u64, Body::from(bytes)),
        ModelDownload::Staged(chunks) => {
            let size = chunks
                .iter()
                .try_fold(0u64, |total, chunk| total.checked_add(chunk.len() as u64))
                .ok_or_else(Problem::internal)?;
            (size, staged_body(chunks))
        }
    };

    let info = Attachment::new(meta)?;
    if info.size != size {
        return Err(Problem::internal());
    }
    Ok((
        [(header::CACHE_CONTROL, "private, no-store")],
        info.response(body),
    )
        .into_response())
}

pub(super) async fn download(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(reference): Path<String>,
) -> Result<Response> {
    let (meta, source) = state
        .store
        .artifact_download(user.require("artifacts:read")?, &reference)
        .await?
        .ok_or_else(|| missing(&reference))?;
    stream_model(&state.store, &meta, source).await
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
            json!({"url":url,"expires_at":expires_at,"sha256":grant.info.sha,
            "size_bytes":grant.info.size,"filename":grant.info.filename}),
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
        "expires_at":expires_at,"sha256":grant.info.sha,
        "size_bytes":grant.info.size,"filename":grant.info.filename,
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

#[tokio::test]
async fn verified_model_bytes_are_sent_directly_without_a_cacheable_url() {
    let store = grad_store::Store::connect_lazy("postgres://127.0.0.1:1/unused").unwrap();
    let meta = json!({"name":"model","version":"1","sha256":"synthetic","size_bytes":3});
    let owner = std::sync::Arc::<[u8]>::from([1, 2, 3]);
    let live = std::sync::Arc::downgrade(&owner);
    let source = ModelDownload::Verified(axum::body::Bytes::from_owner(owner));
    let response = stream_model(&store, &meta, source).await.unwrap();
    assert_eq!(
        response.headers()[header::CACHE_CONTROL],
        "private, no-store"
    );
    assert_eq!(response.headers()[header::CONTENT_LENGTH], "3");
    assert_eq!(response.headers()["x-artifact-sha256"], "synthetic");
    assert!(live.upgrade().is_some());
    let bytes = axum::body::to_bytes(response.into_body(), 3).await.unwrap();
    assert_eq!(bytes.as_ref(), &[1, 2, 3]);
    assert!(live.upgrade().is_some());
    drop(bytes);
    assert!(live.upgrade().is_none());
}

#[tokio::test]
async fn staged_download_releases_sent_chunks_and_drops_the_rest_on_disconnect() {
    use axum::body::Bytes;
    use futures_util::StreamExt;
    use std::sync::Arc;

    let store = grad_store::Store::connect_lazy("postgres://127.0.0.1:1/unused").unwrap();
    let meta = json!({"name":"model","version":"1","sha256":"synthetic","size_bytes":5});
    let first = Arc::<[u8]>::from([1, 2]);
    let last = Arc::<[u8]>::from([3, 4, 5]);
    let sent = Arc::downgrade(&first);
    let pending = Arc::downgrade(&last);
    let source = ModelDownload::Staged(vec![Bytes::from_owner(first), Bytes::from_owner(last)]);
    let response = stream_model(&store, &meta, source).await.unwrap();
    assert_eq!(
        response.headers()[header::CACHE_CONTROL],
        "private, no-store"
    );
    assert_eq!(response.headers()[header::CONTENT_LENGTH], "5");
    assert_eq!(response.headers()["x-artifact-sha256"], "synthetic");
    assert!(!response.headers().contains_key(header::LOCATION));

    let mut stream = response.into_body().into_data_stream();
    let chunk = stream.next().await.unwrap().unwrap();
    assert_eq!(chunk.as_ref(), &[1, 2]);
    assert!(sent.upgrade().is_some());
    drop(chunk);
    assert!(sent.upgrade().is_none());
    assert!(pending.upgrade().is_some());
    drop(stream);
    assert!(pending.upgrade().is_none());
}

#[tokio::test]
async fn staged_download_checks_the_complete_length_before_returning_headers() {
    use axum::body::Bytes;

    let store = grad_store::Store::connect_lazy("postgres://127.0.0.1:1/unused").unwrap();
    for size in [2, 3, 4] {
        let meta = json!({"name":"model","version":"1","sha256":"synthetic","size_bytes":size});
        let source =
            ModelDownload::Staged(vec![Bytes::from_static(b"ab"), Bytes::from_static(b"c")]);
        let result = stream_model(&store, &meta, source).await;
        if size == 3 {
            let bytes = axum::body::to_bytes(result.unwrap().into_body(), 3)
                .await
                .unwrap();
            assert_eq!(bytes.as_ref(), b"abc");
        } else {
            assert!(result.is_err());
        }
    }
}

#[tokio::test(start_paused = true)]
async fn staged_download_expires_without_a_body_poll_and_progress_resets_the_timer() {
    use axum::body::Bytes;
    use futures_util::StreamExt;
    use std::{sync::Arc, time::Duration};

    let store = grad_store::Store::connect_lazy("postgres://127.0.0.1:1/unused").unwrap();
    let meta = json!({"name":"model","version":"1","sha256":"synthetic","size_bytes":3});
    for read_first in [false, true] {
        let last = Arc::<[u8]>::from([3]);
        let pending = Arc::downgrade(&last);
        let source =
            ModelDownload::Staged(vec![Bytes::from_static(b"ab"), Bytes::from_owner(last)]);
        let response = stream_model(&store, &meta, source).await.unwrap();
        let mut stream = response.into_body().into_data_stream();
        tokio::time::sleep(Duration::from_secs(20)).await;
        if read_first {
            assert_eq!(stream.next().await.unwrap().unwrap(), "ab");
            tokio::time::sleep(Duration::from_secs(15)).await;
            assert!(pending.upgrade().is_some());
        }
        tokio::time::sleep(Duration::from_secs(16)).await;
        assert!(pending.upgrade().is_none());
        assert!(stream.next().await.unwrap().is_err());
        assert!(stream.next().await.is_none());
    }
}

#[tokio::test(start_paused = true)]
async fn staged_download_slow_progress_cannot_extend_the_total_deadline() {
    use axum::body::Bytes;
    use futures_util::StreamExt;
    use std::{sync::Arc, time::Duration};

    let last = Arc::<[u8]>::from([3]);
    let pending = Arc::downgrade(&last);
    let mut chunks = vec![Bytes::from_static(b"ab"); 20];
    chunks.push(Bytes::from_owner(last));
    let mut stream = staged_body(chunks).into_data_stream();

    // Each poll beats the idle limit. The last poll is at 580 seconds.
    for _ in 0..20 {
        tokio::time::sleep(Duration::from_secs(29)).await;
        assert_eq!(stream.next().await.unwrap().unwrap(), "ab");
    }
    tokio::time::sleep(Duration::from_secs(19)).await;
    assert!(pending.upgrade().is_some());
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert!(pending.upgrade().is_none());
    assert!(stream.next().await.unwrap().is_err());
    assert!(stream.next().await.is_none());
}
