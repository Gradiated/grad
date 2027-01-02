use super::{storage_error, ModelDownload, ObjectKind, Reference, StagedDownloads, StoreError};
use bytes::Bytes;
use sha2::{Digest, Sha256};
use std::time::{Duration, Instant};
use tokio::sync::{Semaphore, SemaphorePermit};
use zeroize::Zeroizing;

const BLOCK: usize = 256 * 1024;
const BLOCKS: usize = 512 * 1024 * 1024 / BLOCK;
// Leave room for authentication, catalog lookup and response headers within
// the default 60-second SDK request budget. Earlier grant expiry still wins.
const TIMEOUT: Duration = Duration::from_secs(45);

struct Block {
    data: Zeroizing<Vec<u8>>,
    _permit: SemaphorePermit<'static>,
}

impl AsRef<[u8]> for Block {
    fn as_ref(&self) -> &[u8] {
        &self.data
    }
}

/// A private, memory-only receiver. Dropping the transfer discards unpublished blocks.
pub struct ModelStage {
    budget: SemaphorePermit<'static>,
    blocks: Vec<Block>,
    remaining: u64,
    hash: Sha256,
    committed: bool,
    failed: bool,
}

impl ModelStage {
    fn reserve(pool: &'static Semaphore, bytes: u64) -> Result<Self, StoreError> {
        let count = bytes.div_ceil(BLOCK as u64);
        if count == 0 || count > BLOCKS as u64 {
            return Err(StoreError::StagedDownloadTooLarge);
        }
        let budget = pool
            .try_acquire_many(count as u32)
            .map_err(|_| StoreError::Unavailable)?;
        Ok(Self {
            budget,
            blocks: Vec::new(),
            remaining: bytes,
            hash: Sha256::new(),
            committed: false,
            failed: false,
        })
    }

    /// Accept one authenticated frame from the bound data service channel.
    pub fn append(&mut self, mut chunk: &[u8]) -> Result<(), StoreError> {
        if self.failed
            || self.committed
            || chunk.is_empty()
            || chunk.len() > BLOCK
            || chunk.len() as u64 > self.remaining
        {
            self.failed = true;
            return Err(StoreError::InvalidPart);
        }

        // Even an adapter that ignores a failed append cannot publish the stage.
        self.failed = true;
        self.hash.update(chunk);
        self.remaining -= chunk.len() as u64;
        while !chunk.is_empty() {
            if self.blocks.last().is_none_or(|b| b.data.len() == BLOCK) {
                let mut data = Vec::new();
                data.try_reserve_exact(BLOCK)
                    .map_err(|_| StoreError::Unavailable)?;
                self.blocks.push(Block {
                    data: Zeroizing::new(data),
                    _permit: self.budget.split(1).ok_or(StoreError::Unavailable)?,
                });
            }
            let block = self.blocks.last_mut().ok_or(StoreError::Storage)?;
            let n = chunk.len().min(BLOCK - block.data.len());
            block.data.extend_from_slice(&chunk[..n]);
            chunk = &chunk[n..];
        }
        self.failed = false;
        Ok(())
    }

    /// Call only on the data service's final authorized publish, never on EOF alone.
    pub fn commit(&mut self) -> Result<(), StoreError> {
        if self.committed || self.failed || self.remaining != 0 {
            self.failed = true;
            return Err(StoreError::InvalidPart);
        }
        self.committed = true;
        Ok(())
    }

    fn finish(self, sha: &str) -> Result<ModelDownload, StoreError> {
        if self.failed || !self.committed || hex::encode(self.hash.finalize()) != sha {
            return Err(StoreError::Storage);
        }
        Ok(ModelDownload::Staged(
            self.blocks.into_iter().map(Bytes::from_owner).collect(),
        ))
    }
}

pub(super) async fn download(
    port: &dyn StagedDownloads,
    pin: Reference,
) -> Result<ModelDownload, StoreError> {
    static POOL: Semaphore = Semaphore::const_new(BLOCKS);
    if pin.object.kind == ObjectKind::Dataset {
        return Err(StoreError::Storage);
    }
    let mut stage = ModelStage::reserve(&POOL, pin.object.bytes)?;
    let start = Instant::now();
    tokio::time::timeout(
        TIMEOUT,
        port.stage_download(&pin.object, &pin.version, &mut stage),
    )
    .await
    .map_err(|_| StoreError::Unavailable)?
    .map_err(|err| match err {
        StoreError::EncryptedModelTooLarge | StoreError::StagedDownloadTooLarge => err,
        other => storage_error(other),
    })?;
    if start.elapsed() >= TIMEOUT {
        return Err(StoreError::Unavailable);
    }
    stage.finish(&pin.object.sha256)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        blobs::hash,
        workspace_objects::{ObjectVersion, WorkspaceObject, WorkspaceObjects, INLINE_BYTES},
        Store,
    };
    use futures_util::future::BoxFuture;
    use std::sync::Arc;

    #[test]
    fn small_appends_share_blocks_and_response_slices_keep_capacity_reserved() {
        static POOL: Semaphore = Semaphore::const_new(2);
        let mut stage = ModelStage::reserve(&POOL, BLOCK as u64 + 1).unwrap();
        assert!(matches!(
            ModelStage::reserve(&POOL, 1),
            Err(StoreError::Unavailable)
        ));
        stage.append(&[3]).unwrap();
        stage.append(&vec![4; BLOCK]).unwrap();
        stage.commit().unwrap();
        let mut expected = vec![4; BLOCK + 1];
        expected[0] = 3;
        let ModelDownload::Staged(chunks) = stage.finish(&hash(&expected)).unwrap() else {
            panic!()
        };
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks.concat(), expected);
        let retained = chunks[0].slice(0..1);
        drop(chunks);
        assert_eq!(POOL.available_permits(), 1);
        drop(retained);
        assert_eq!(POOL.available_permits(), 2);
    }

    #[test]
    fn invalid_or_missing_publish_never_releases_bytes() {
        static POOL: Semaphore = Semaphore::const_new(1);
        let sha = hash(b"x");
        for scenario in [
            "missing",
            "corrupted",
            "duplicate",
            "late",
            "truncated",
            "overflow",
            "empty",
        ] {
            let mut stage = ModelStage::reserve(&POOL, 1).unwrap();
            match scenario {
                "truncated" => assert!(stage.commit().is_err()),
                "overflow" => assert!(stage.append(b"xx").is_err()),
                "empty" => assert!(stage.append(&[]).is_err()),
                _ => {
                    stage
                        .append(if scenario == "corrupted" { b"y" } else { b"x" })
                        .unwrap();
                    if scenario != "missing" {
                        stage.commit().unwrap();
                    }
                    if scenario == "duplicate" {
                        assert!(stage.commit().is_err());
                    }
                    if scenario == "late" {
                        assert!(stage.append(b"x").is_err());
                    }
                }
            }
            assert!(stage.finish(&sha).is_err());
            assert_eq!(POOL.available_permits(), 1);
        }
        assert!(matches!(
            ModelStage::reserve(&POOL, (BLOCKS * BLOCK) as u64 + 1),
            Err(StoreError::StagedDownloadTooLarge)
        ));
    }

    #[tokio::test]
    async fn cancellation_releases_partial_blocks_and_unused_reservation() {
        static POOL: Semaphore = Semaphore::const_new(2);
        let mut transfer = Box::pin(async {
            let mut stage = ModelStage::reserve(&POOL, BLOCK as u64 + 1).unwrap();
            stage.append(b"partial").unwrap();
            std::future::pending::<()>().await;
            stage.commit().unwrap();
        });
        assert!(futures_util::poll!(&mut transfer).is_pending());
        assert_eq!(POOL.available_permits(), 0);
        drop(transfer);
        assert_eq!(POOL.available_permits(), 2);
    }

    struct Stream;
    impl WorkspaceObjects for Stream {
        fn put<'a>(
            &'a self,
            _: &'a WorkspaceObject,
            _: Vec<u8>,
        ) -> BoxFuture<'a, Result<ObjectVersion, StoreError>> {
            panic!("download cannot write")
        }

        fn get<'a>(
            &'a self,
            _: &'a WorkspaceObject,
            _: &'a ObjectVersion,
        ) -> BoxFuture<'a, Result<Vec<u8>, StoreError>> {
            panic!("oversized download cannot use buffered get")
        }

        fn staged_downloads(&self) -> Option<&dyn StagedDownloads> {
            Some(self)
        }
    }

    impl StagedDownloads for Stream {
        fn stage_download<'a>(
            &'a self,
            object: &'a WorkspaceObject,
            version: &'a ObjectVersion,
            stage: &'a mut ModelStage,
        ) -> BoxFuture<'a, Result<(), StoreError>> {
            Box::pin(async move {
                assert_eq!(version.workspace_key_version, 2);
                assert_eq!(version.version_id, "pinned");
                assert_eq!(object.kind, ObjectKind::Checkpoint);
                let block = vec![7; BLOCK];
                for _ in 0..INLINE_BYTES as usize / BLOCK {
                    stage.append(&block)?;
                    tokio::task::yield_now().await;
                }
                stage.append(&[8])?;
                stage.commit()
            })
        }
    }

    #[tokio::test]
    async fn oversized_checkpoint_uses_the_pinned_version_and_requires_a_matching_catalog() {
        let store = Store::connect_lazy("postgres://127.0.0.1:1/unused")
            .unwrap()
            .with_workspace_objects(Arc::new(Stream))
            .unwrap();
        let ws = uuid::Uuid::new_v4().to_string();
        let bytes = INLINE_BYTES + 1;
        let mut digest = Sha256::new();
        let block = vec![7; BLOCK];
        for _ in 0..INLINE_BYTES as usize / BLOCK {
            digest.update(&block);
        }
        digest.update([8]);
        let sha = hex::encode(digest.finalize());
        let key = format!(
            "/encrypted/v1/{}",
            serde_json::json!({
                "object": {"workspaceId":ws,"kind":"checkpoint","sha256":sha,"bytes":bytes},
                "version": {"workspaceKeyVersion":2,"versionId":"pinned"}
            })
        );
        for (workspace, kind, expected, size) in [
            ("other", ObjectKind::Checkpoint, sha.as_str(), bytes),
            (&ws, ObjectKind::Artifact, &sha, bytes),
            (&ws, ObjectKind::Checkpoint, "wrong", bytes),
            (&ws, ObjectKind::Checkpoint, &sha, bytes + 1),
        ] {
            assert!(matches!(
                store
                    .download_model(workspace, kind, &key, expected, size)
                    .await,
                Err(StoreError::Storage)
            ));
        }
        let download = store
            .download_model(&ws, ObjectKind::Checkpoint, &key, &sha, bytes)
            .await
            .unwrap();
        let ModelDownload::Staged(chunks) = download else {
            panic!()
        };
        assert_eq!(chunks.len(), INLINE_BYTES as usize / BLOCK + 1);
        assert_eq!(chunks[0].as_ref(), block);
        assert_eq!(chunks.last().unwrap().as_ref(), &[8]);
    }
}
