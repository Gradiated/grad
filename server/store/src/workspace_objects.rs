//! Optional trusted Cloud adapter. Only the service behind this port has keys
//! and bucket access. Workers never receive this capability or an object URL.
use crate::{blobs::hash, Store, StoreError};
use bytes::Bytes;
use futures_util::{future::BoxFuture, TryStreamExt};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tokio::sync::{Semaphore, SemaphorePermit};
use uuid::Uuid;

mod recovery;
pub use recovery::ModelStage;

const INLINE_BYTES: i64 = 64 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ObjectKind {
    Dataset,
    Artifact,
    Checkpoint,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct WorkspaceObject {
    pub workspace_id: Uuid,
    pub kind: ObjectKind,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ObjectVersion {
    pub workspace_key_version: u32,
    pub version_id: String,
}

pub trait WorkspaceObjects: Send + Sync {
    fn put<'a>(
        &'a self,
        object: &'a WorkspaceObject,
        plaintext: Vec<u8>,
    ) -> BoxFuture<'a, Result<ObjectVersion, StoreError>>;

    /// Fetch exactly this immutable version, authenticate it and return plaintext.
    fn get<'a>(
        &'a self,
        object: &'a WorkspaceObject,
        version: &'a ObjectVersion,
    ) -> BoxFuture<'a, Result<Vec<u8>, StoreError>>;

    fn staged_downloads(&self) -> Option<&dyn StagedDownloads> {
        None
    }
}

/// Optional Cloud capability. Check support before parsing a large reference or reserving RAM.
pub trait StagedDownloads: Send + Sync {
    fn stage_download<'a>(
        &'a self,
        object: &'a WorkspaceObject,
        version: &'a ObjectVersion,
        stage: &'a mut ModelStage,
    ) -> BoxFuture<'a, Result<(), StoreError>>;
}

pub fn model_filename(name: &str, version: &str) -> Result<String, StoreError> {
    let filename = format!("{name}-{version}.grad.tar.gz");
    if !filename
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_'))
    {
        return Err(StoreError::Storage);
    }
    Ok(filename)
}

impl Store {
    /// Install trusted object access. Ordinary writes keep their existing format.
    /// Auth-only stores cannot publish objects or borrow transfer capacity.
    pub fn with_workspace_objects(
        mut self,
        objects: Arc<dyn WorkspaceObjects>,
    ) -> Result<Self, StoreError> {
        if self.intent_pool.is_none() {
            return Err(StoreError::Configuration);
        }
        self.workspace_objects = Some(objects);
        Ok(self)
    }
}

// Absolute paths are rejected by Objects::path, including before presigning.
const PREFIX: &str = "/encrypted/v1/";
// These bounded inline transfers can run while a publishing transaction
// holds a row lock. The adapter must also respect earlier grant deadlines.
const INTENT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);
pub(crate) const TRANSFER_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);
const STAGING_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

pub(crate) async fn bounded_model_io<T>(
    limit: std::time::Duration,
    work: impl std::future::Future<Output = Result<T, StoreError>>,
) -> Result<T, StoreError> {
    // If staging times out inside a nested intent INSERT, discard the
    // stalled connection even when its own shorter watchdog has time left.
    crate::db::watchdog(limit, work)
        .await
        .ok_or(StoreError::Unavailable)?
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    object: WorkspaceObject,
    version: ObjectVersion,
}

impl ObjectVersion {
    fn validate(&self) -> Result<(), StoreError> {
        let id = &self.version_id;
        if self.workspace_key_version == 0
            || self.workspace_key_version > i32::MAX as u32
            || id.is_empty()
            || id == "null"
            || id.len() > 1024
            || !id.bytes().all(|c| c.is_ascii_graphic())
        {
            return Err(StoreError::InvalidPart);
        }
        Ok(())
    }
}

fn storage_error(err: StoreError) -> StoreError {
    match err {
        StoreError::Unavailable => StoreError::Unavailable,
        _ => StoreError::Storage,
    }
}

#[must_use]
pub(crate) struct PendingObject {
    pub(crate) bytes: i64,
    key: String,
    intent: String,
}

impl PendingObject {
    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    pub(crate) async fn publish(
        self,
        tx: &crate::db::Transaction<'_>,
    ) -> Result<String, StoreError> {
        claim_intent(tx, &self.intent).await?;
        Ok(self.key)
    }
}

#[must_use]
pub(crate) struct PendingUpload<'a> {
    port: &'a dyn WorkspaceObjects,
    object: WorkspaceObject,
    plaintext: Vec<u8>,
    intent: String,
}

impl PendingUpload<'_> {
    pub(crate) async fn publish(
        self,
        tx: &crate::db::Transaction<'_>,
    ) -> Result<String, StoreError> {
        // A dataset writer already holds the dataset lock. Fail before PUT
        // if another transaction owns the cleanup intent.
        claim_intent(tx, &self.intent).await?;
        Ok(self.upload().await?.key)
    }

    async fn upload(self) -> Result<PendingObject, StoreError> {
        let Self {
            port,
            object,
            plaintext,
            intent,
        } = self;
        let version = tokio::time::timeout(TRANSFER_TIMEOUT, port.put(&object, plaintext))
            .await
            .map_err(|_| StoreError::Unavailable)?
            .map_err(storage_error)?;
        version.validate()?;
        let bytes = object.bytes as i64;
        let reference = serde_json::to_string(&Reference { object, version })
            .map_err(|_| StoreError::Unavailable)?;
        Ok(PendingObject {
            bytes,
            key: format!("{PREFIX}{reference}"),
            intent,
        })
    }
}

// Deletion commits with the reference. On rollback the intent remains
// available for reconciliation, even when the upload already finished.
async fn claim_intent(tx: &crate::db::Transaction<'_>, intent: &str) -> Result<(), StoreError> {
    let deleted = crate::db::watchdog(INTENT_TIMEOUT, async {
        // SKIP LOCKED only covers rows. Acquire the DELETE's table lock
        // without waiting behind DDL while we hold the dataset lock.
        tx.batch_execute("LOCK TABLE grad_content_cleanup IN ROW EXCLUSIVE MODE NOWAIT")
            .await?;
        tx.execute(
            "DELETE FROM grad_content_cleanup WHERE key=(
                    SELECT key FROM grad_content_cleanup
                    WHERE key=$1 AND queued_at='infinity' FOR UPDATE SKIP LOCKED
                )",
            &[&intent],
        )
        .await
    })
    .await
    .ok_or(StoreError::Unavailable)?
    .map_err(|err| match StoreError::from(err) {
        StoreError::Query(code) if matches!(code.as_str(), "55P03" | "57014") => {
            StoreError::Unavailable
        }
        other => other,
    })?;
    if deleted != 1 {
        return Err(StoreError::Unavailable);
    }
    Ok(())
}

impl Store {
    pub(crate) async fn stage_workspace_object(
        &self,
        ws: &str,
        kind: ObjectKind,
        plaintext: Vec<u8>,
    ) -> Result<PendingUpload<'_>, StoreError> {
        let port = self
            .workspace_objects
            .as_deref()
            .ok_or(StoreError::Unavailable)?;
        let workspace_id = Uuid::parse_str(ws).map_err(|_| StoreError::Unavailable)?;
        if workspace_id.to_string() != ws {
            return Err(StoreError::Unavailable);
        }
        let object = WorkspaceObject {
            workspace_id,
            kind,
            sha256: hash(&plaintext),
            bytes: plaintext.len() as u64,
        };
        // One intent per attempt, even for simultaneous writes of the same
        // content. Commit independently before PUT. Publishers can hold every
        // ordinary connection, so never borrow one to record the intent.
        let pool = self.intent_pool.as_ref().ok_or(StoreError::Unavailable)?;
        let intent = format!(
            "/encrypted/pending/{}/{}",
            Uuid::new_v4(),
            serde_json::to_string(&object).map_err(|_| StoreError::Unavailable)?
        );
        {
            // Queueing and cold TLS setup have their own pool timeouts. Only
            // the SQL operation spends the insert budget. Release before PUT.
            let client = crate::db::checkout(pool)
                .await
                .map_err(|_| StoreError::Unavailable)?;
            crate::db::watchdog(
                INTENT_TIMEOUT,
                client.execute(
                    "INSERT INTO grad_content_cleanup(key,queued_at) VALUES ($1,'infinity')",
                    &[&intent],
                ),
            )
            .await
            .ok_or(StoreError::Unavailable)??;
        }
        Ok(PendingUpload {
            port,
            object,
            plaintext,
            intent,
        })
    }
}

pub(crate) async fn get(
    port: &dyn WorkspaceObjects,
    ws: &str,
    kind: ObjectKind,
    key: &str,
    bytes: i64,
) -> Result<Vec<u8>, StoreError> {
    read(port, ws, kind, key, bytes, None).await
}

async fn read(
    port: &dyn WorkspaceObjects,
    ws: &str,
    kind: ObjectKind,
    key: &str,
    bytes: i64,
    expected_sha: Option<&str>,
) -> Result<Vec<u8>, StoreError> {
    let Reference { object, version } = pinned_reference(ws, kind, key, bytes, expected_sha)?;
    let plaintext = tokio::time::timeout(TRANSFER_TIMEOUT, port.get(&object, &version))
        .await
        .map_err(|_| StoreError::Unavailable)?
        .map_err(|err| match err {
            StoreError::NotFound | StoreError::InvalidPart => StoreError::InvalidPart,
            other => storage_error(other),
        })?;
    if plaintext.len() as u64 != object.bytes || hash(&plaintext) != object.sha256 {
        return Err(StoreError::InvalidPart);
    }
    Ok(plaintext)
}

fn pinned_reference(
    ws: &str,
    kind: ObjectKind,
    key: &str,
    bytes: i64,
    expected_sha: Option<&str>,
) -> Result<Reference, StoreError> {
    let raw = key.strip_prefix(PREFIX).ok_or(StoreError::InvalidPart)?;
    let Reference { object, version } =
        serde_json::from_str(raw).map_err(|_| StoreError::InvalidPart)?;
    version.validate()?;
    if object.workspace_id.to_string() != ws
        || object.kind != kind
        || expected_sha.is_some_and(|sha| sha != object.sha256)
        || u64::try_from(bytes).ok() != Some(object.bytes)
        || object.sha256.len() != 64
        || !object
            .sha256
            .bytes()
            .all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(StoreError::InvalidPart);
    }
    Ok(Reference { object, version })
}

// Whole-object operations keep the inline limit, including every write.
pub(crate) fn model_size(bytes: i64) -> Result<usize, StoreError> {
    if bytes > INLINE_BYTES {
        return Err(StoreError::EncryptedModelTooLarge);
    }
    if bytes <= 0 {
        return Err(StoreError::InvalidModelUpload);
    }
    Ok(bytes as usize)
}

/// Only authenticated downloads may consume verified bytes. The legacy key
/// remains streamable through the normal object store.
pub enum ModelDownload {
    Legacy(String),
    Verified(Bytes),
    Staged(Vec<Bytes>),
}

struct DownloadBuffer {
    data: Vec<u8>,
    _permit: SemaphorePermit<'static>,
}

impl AsRef<[u8]> for DownloadBuffer {
    fn as_ref(&self) -> &[u8] {
        &self.data
    }
}

type StagingSlot = Arc<tokio::sync::OwnedSemaphorePermit>;

pub(super) fn staging_slots() -> Arc<Semaphore> {
    // All stores in a process share the cap. Independent test fixtures
    // get their own capacity, still shared by every clone of that store.
    const LIMIT: usize = 4;
    static SLOTS: std::sync::LazyLock<Arc<Semaphore>> =
        std::sync::LazyLock::new(|| Arc::new(Semaphore::new(LIMIT)));
    if cfg!(test) {
        Arc::new(Semaphore::new(LIMIT))
    } else {
        SLOTS.clone()
    }
}

async fn bounded_staging<T, F>(
    slots: Arc<Semaphore>,
    work: impl FnOnce(StagingSlot) -> F,
) -> Result<T, StoreError>
where
    F: std::future::Future<Output = Result<T, StoreError>>,
{
    // Never queue behind a slow uploader while holding a connection or a row lock.
    // Hold through PUT. Blocking reads retain a share if the caller goes away.
    let slot = Arc::new(
        slots
            .try_acquire_owned()
            .map_err(|_| StoreError::Unavailable)?,
    );
    bounded_model_io(STAGING_TIMEOUT, work(slot.clone())).await
}

async fn bounded_download(
    slots: &'static Semaphore,
    read: impl std::future::Future<Output = Result<Vec<u8>, StoreError>>,
) -> Result<ModelDownload, StoreError> {
    let permit = slots.try_acquire().map_err(|_| StoreError::Unavailable)?;
    let data = read.await?;
    // The transport can retain a slice after dropping the HTTP response.
    Ok(ModelDownload::Verified(Bytes::from_owner(DownloadBuffer {
        data,
        _permit: permit,
    })))
}

impl Store {
    // A worker cannot resume from a private object reference yet. Keep the
    // writer available only to store tests until authenticated delivery lands.
    #[cfg(test)]
    pub(crate) fn with_encrypted_model_writes(
        mut self,
        objects: Arc<dyn WorkspaceObjects>,
    ) -> Result<Self, StoreError> {
        self.encrypt_model_writes = true;
        self.with_workspace_objects(objects)
    }

    /// Reject oversized uploads before issuing a staging URL. Completion
    /// independently verifies actual sizes, including pre-upgrade uploads.
    pub fn check_model_upload_size(&self, bytes: u64) -> Result<(), StoreError> {
        if self.model_writer().is_some() {
            model_size(i64::try_from(bytes).map_err(|_| StoreError::EncryptedModelTooLarge)?)?;
        }
        Ok(())
    }

    pub fn writes_encrypted_models(&self) -> bool {
        self.model_writer().is_some()
    }

    pub(crate) fn model_writer(&self) -> Option<&dyn WorkspaceObjects> {
        self.workspace_objects
            .as_deref()
            .filter(|_| self.encrypt_model_writes)
    }

    pub(crate) async fn download_model(
        &self,
        ws: &str,
        kind: ObjectKind,
        key: &str,
        sha: &str,
        bytes: i64,
    ) -> Result<ModelDownload, StoreError> {
        if bytes > INLINE_BYTES {
            let port = self
                .workspace_objects
                .as_deref()
                .and_then(WorkspaceObjects::staged_downloads)
                .ok_or(StoreError::EncryptedModelTooLarge)?;
            let pin = pinned_reference(ws, kind, key, bytes, Some(sha)).map_err(storage_error)?;
            return recovery::download(port, pin).await;
        }

        // Share at most four 64 MiB payloads across downloads and device restores.
        static SLOTS: Semaphore = Semaphore::const_new(4);
        bounded_download(&SLOTS, self.read_model(ws, kind, key, sha, bytes)).await
    }

    pub(crate) async fn read_model(
        &self,
        ws: &str,
        kind: ObjectKind,
        key: &str,
        sha: &str,
        bytes: i64,
    ) -> Result<Vec<u8>, StoreError> {
        model_size(bytes)?;
        let port = self
            .workspace_objects
            .as_deref()
            .ok_or(StoreError::Unsupported)?;
        read(port, ws, kind, key, bytes, Some(sha))
            .await
            .map_err(storage_error)
    }

    /// Share four slots across all encrypted model writes, from the first
    /// read through the upload. The future must not pre-buffer the source.
    pub(crate) async fn stage_model<F>(
        &self,
        ws: &str,
        kind: ObjectKind,
        read: impl FnOnce(StagingSlot) -> F,
    ) -> Result<PendingObject, StoreError>
    where
        F: std::future::Future<Output = Result<Vec<u8>, StoreError>>,
    {
        self.model_writer().ok_or(StoreError::Unsupported)?;
        bounded_staging(self.staging_slots.clone(), |slot| async move {
            self.stage_workspace_object(ws, kind, read(slot).await?)
                .await?
                .upload()
                .await
        })
        .await
    }

    /// The upload is untrusted staging. Verify the same bytes we commit, even
    /// if a previous validation succeeded before the object was replaced.
    pub(crate) async fn stage_model_upload(
        &self,
        ws: &str,
        kind: ObjectKind,
        key: &str,
        sha: &str,
        bytes: impl Into<Option<i64>>,
    ) -> Result<PendingObject, StoreError> {
        let declared = bytes.into();
        self.stage_model(ws, kind, |_| async {
            let bytes = match declared {
                Some(bytes) => bytes,
                None => i64::try_from(self.objects()?.head(key).await?)
                    .map_err(|_| StoreError::EncryptedModelTooLarge)?,
            };
            let size = model_size(bytes)?;
            let mut stream = self.objects()?.stream(key).await?;
            let mut data = Vec::with_capacity(size);
            while let Some(chunk) = stream.try_next().await.map_err(|_| StoreError::Storage)? {
                if chunk.len() > size - data.len() {
                    return Err(StoreError::InvalidModelUpload);
                }
                data.extend_from_slice(&chunk);
            }
            if data.len() != size || hash(&data) != sha {
                return Err(StoreError::InvalidModelUpload);
            }
            Ok(data)
        })
        .await
    }
}

impl PendingObject {
    // ON CONFLICT may retain an earlier checkpoint. The unused upload still
    // needs reconciliation even if the request itself succeeds.
    pub(crate) async fn publish_if_stored(
        self,
        tx: &crate::db::Transaction<'_>,
        stored: &str,
    ) -> Result<(), StoreError> {
        if self.key() == stored {
            self.publish(tx).await?;
        }
        Ok(())
    }
}

#[tokio::test]
async fn download_capacity_follows_the_last_buffer_and_rejects_before_fetch() {
    static SLOTS: Semaphore = Semaphore::const_new(1);
    let ModelDownload::Verified(payload) = bounded_download(&SLOTS, async { Ok(vec![1, 2, 3]) })
        .await
        .unwrap()
    else {
        panic!("expected verified bytes")
    };
    let tail = payload.slice(1..);
    drop(payload);
    assert!(matches!(
        bounded_download(&SLOTS, async { panic!("fetched while at capacity") }).await,
        Err(StoreError::Unavailable)
    ));
    drop(tail);
    assert!(matches!(
        bounded_download(&SLOTS, async { Err(StoreError::Storage) }).await,
        Err(StoreError::Storage)
    ));
    assert_eq!(SLOTS.available_permits(), 1);
}

#[tokio::test]
async fn stalled_model_io_is_retryable_and_validation_errors_survive() {
    let limit = std::time::Duration::from_millis(10);
    assert!(matches!(
        bounded_model_io::<()>(limit, std::future::pending()).await,
        Err(StoreError::Unavailable)
    ));
    assert!(matches!(
        bounded_model_io::<()>(limit, async { Err(StoreError::Conflict) }).await,
        Err(StoreError::Conflict)
    ));
}

#[tokio::test]
async fn staging_capacity_rejects_before_read_and_recovers_on_cancel_or_error() {
    let slots = Arc::new(Semaphore::new(1));
    {
        let active = bounded_staging::<(), _>(slots.clone(), |_| std::future::pending());
        tokio::pin!(active);
        assert!(futures_util::poll!(active).is_pending());
        assert!(matches!(
            bounded_staging::<(), _>(slots.clone(), |_| async {
                panic!("opened a staging stream while full")
            })
            .await,
            Err(StoreError::Unavailable)
        ));
    }
    assert!(matches!(
        bounded_staging::<(), _>(slots.clone(), |_| async { Err(StoreError::Storage) }).await,
        Err(StoreError::Storage)
    ));
    bounded_staging(slots.clone(), |_| async { Ok(()) })
        .await
        .unwrap();
    assert_eq!(slots.available_permits(), 1);
}

#[tokio::test]
async fn cancelled_staging_holds_capacity_until_the_blocking_read_exits() {
    let slots = Arc::new(Semaphore::new(1));
    let (started, ready) = tokio::sync::oneshot::channel();
    let (release, wait) = tokio::sync::oneshot::channel();
    let task = tokio::spawn(bounded_staging(slots.clone(), |slot| async move {
        tokio::task::spawn_blocking(move || {
            let _slot = slot;
            started.send(()).unwrap();
            let _ = wait.blocking_recv();
        })
        .await
        .unwrap();
        Ok(())
    }));
    ready.await.unwrap();
    task.abort();
    assert!(task.await.unwrap_err().is_cancelled());
    assert_eq!(slots.available_permits(), 0);
    release.send(()).unwrap();
    let _slot = tokio::time::timeout(std::time::Duration::from_secs(5), slots.acquire())
        .await
        .unwrap()
        .unwrap();
}
