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
    pub fn with_workspace_objects(mut self, objects: Arc<dyn WorkspaceObjects>) -> Self {
        self.workspace_objects = Some(objects);
        self
    }
}

// Absolute paths are rejected by Objects::path, including before presigning.
const PREFIX: &str = "/encrypted/v1/";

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

pub(crate) async fn put(
    port: &dyn WorkspaceObjects,
    ws: &str,
    kind: ObjectKind,
    plaintext: Vec<u8>,
) -> Result<String, StoreError> {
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
    let version = port.put(&object, plaintext).await.map_err(storage_error)?;
    version.validate()?;
    let reference = serde_json::to_string(&Reference { object, version })
        .map_err(|_| StoreError::Unavailable)?;
    Ok(format!("{PREFIX}{reference}"))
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
    let plaintext = port.get(&object, &version).await.map_err(storage_error)?;
    if plaintext.len() as u64 != object.bytes || hash(&plaintext) != object.sha256 {
        return Err(StoreError::InvalidPart);
    }
    Ok(plaintext)
}
