//! Optional trusted Cloud adapter. Only the service behind this port has keys
//! and bucket access. Workers never receive this capability or an object URL.
use crate::{blobs::hash, Store, StoreError};
use futures_util::future::BoxFuture;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use uuid::Uuid;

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
        // Claim the intent before PUT. Its deletion commits with the part,
        // so a rollback or lost upload response leaves it for reconciliation.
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
                &[&self.intent],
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
        let Self {
            port,
            object,
            plaintext,
            ..
        } = self;
        let version = tokio::time::timeout(TRANSFER_TIMEOUT, port.put(&object, plaintext))
            .await
            .map_err(|_| StoreError::Unavailable)?
            .map_err(storage_error)?;
        version.validate()?;
        let reference = serde_json::to_string(&Reference { object, version })
            .map_err(|_| StoreError::Unavailable)?;
        Ok(format!("{PREFIX}{reference}"))
    }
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
    let raw = key.strip_prefix(PREFIX).ok_or(StoreError::InvalidPart)?;
    let Reference { object, version } =
        serde_json::from_str(raw).map_err(|_| StoreError::InvalidPart)?;
    version.validate()?;
    if object.workspace_id.to_string() != ws
        || object.kind != kind
        || u64::try_from(bytes).ok() != Some(object.bytes)
        || object.sha256.len() != 64
        || !object
            .sha256
            .bytes()
            .all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(StoreError::InvalidPart);
    }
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
