use super::Database;
use crate::{blobs::hash, workspace_objects::*, Objects, StoreError};
use futures_util::future::BoxFuture;
use serde_json::json;
use std::sync::{Arc, Mutex};

const WS: &str = "11111111-2222-4333-8444-555555555555";

#[derive(Default)]
struct Memory {
    stored: Mutex<Vec<(WorkspaceObject, ObjectVersion, Vec<u8>)>>,
    fail_write: bool,
}

impl WorkspaceObjects for Memory {
    fn put<'a>(
        &'a self,
        object: &'a WorkspaceObject,
        plaintext: Vec<u8>,
    ) -> BoxFuture<'a, Result<ObjectVersion, StoreError>> {
        Box::pin(async move {
            if self.fail_write {
                return Err(StoreError::Unavailable);
            }
            assert_eq!(object.workspace_id.to_string(), WS);
            assert_eq!(object.sha256, hash(&plaintext));
            assert_eq!(object.bytes, plaintext.len() as u64);
            let mut stored = self.stored.lock().unwrap();
            let version = ObjectVersion {
                workspace_key_version: stored.len() as u32 + 1,
                version_id: format!("immutable/{}+v=", stored.len()),
            };
            stored.push((object.clone(), version.clone(), plaintext));
            Ok(version)
        })
    }

    fn get<'a>(
        &'a self,
        object: &'a WorkspaceObject,
        version: &'a ObjectVersion,
    ) -> BoxFuture<'a, Result<Vec<u8>, StoreError>> {
        Box::pin(async move {
            self.stored
                .lock()
                .unwrap()
                .iter()
                .find(|(o, v, _)| o == object && v == version)
                .map(|(_, _, bytes)| bytes.clone())
                .ok_or(StoreError::NotFound)
        })
    }
}

#[tokio::test]
async fn trusted_reads_require_bound_identity_version_and_plaintext() {
    use ObjectKind::*;
    let port = Memory::default();
    let data = b"synthetic";
    let size = data.len() as i64;
    assert!(put(&port, "local", Dataset, data.to_vec()).await.is_err());
    for kind in [Dataset, Artifact, Checkpoint] {
        let key = put(&port, WS, kind, data.to_vec()).await.unwrap();
        assert!(Objects::path(&key).is_err());
        assert_eq!(get(&port, WS, kind, &key, size).await.unwrap(), data);
    }
    let key = put(&port, WS, Dataset, data.to_vec()).await.unwrap();
    for invalid in [
        key.replace("immutable/3+v=", "null"),
        key.replace("immutable/3+v=", ""),
        key.replace("workspaceKeyVersion\":4", "workspaceKeyVersion\":0"),
        key.replace("v1/", "v2/"),
        key.replace(&hash(data), &hash(data).to_uppercase()),
        key.replace(WS, "11111111-2222-4333-8444-555555555556"),
        key.replace("dataset", "artifact"),
    ] {
        assert!(matches!(
            get(&port, WS, Dataset, &invalid, size).await,
            Err(StoreError::InvalidPart)
        ));
    }
    assert!(get(&port, WS, Dataset, &key, size + 1).await.is_err());
    port.stored.lock().unwrap()[3].2[0] ^= 1;
    assert!(matches!(
        get(&port, WS, Dataset, &key, size).await,
        Err(StoreError::InvalidPart)
    ));
}

#[tokio::test]
async fn inline_parts_round_trip_without_worker_or_plaintext_fallback() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let cloud = db.store.clone().with_workspace_objects(port.clone());
    let rows = [
        json!({"id":"one","prompt":"first"}),
        json!({"id":"two","prompt":"second"}),
    ];
    let failing = db.store.clone().with_workspace_objects(Arc::new(Memory {
        fail_write: true,
        ..Memory::default()
    }));
    assert!(matches!(
        failing
            .push_batch(WS, "mixed", &rows, json!({}), (None, None))
            .await,
        Err(StoreError::Storage)
    ));
    assert!(db.store.dataset(WS, "mixed").await.unwrap().is_none());
    assert!(std::fs::read_dir(db.blobs.path()).unwrap().next().is_none());

    let (dataset, _) = db
        .store
        .push_batch(WS, "mixed", &rows[..1], json!({}), (None, None))
        .await
        .unwrap();
    let id = dataset["id"].as_str().unwrap();
    for _ in 0..2 {
        cloud
            .append_records(WS, id, &rows[1..], Some("retry"))
            .await
            .unwrap();
    }
    assert_eq!(port.stored.lock().unwrap().len(), 1);
    assert_eq!(
        cloud
            .page_records(WS, id, None)
            .await
            .unwrap()
            .unwrap()
            .records,
        rows
    );
    assert_eq!(
        db.store
            .page_records(WS, id, Some(1))
            .await
            .unwrap()
            .unwrap()
            .records,
        rows[..1]
    );
    let client = cloud.client().await.unwrap();
    let key: String = client
        .query_one(
            "SELECT key FROM grad_dataset_parts WHERE dataset_id=$1 AND version=2",
            &[&id],
        )
        .await
        .unwrap()
        .get(0);
    assert!(crate::datasets::check_dataset_key(cloud.objects.as_ref(), WS, &key).is_err());
    assert!(db.store.page_records(WS, id, None).await.is_err());
    assert!(cloud.preview_records(WS, id, None).await.is_err());
    assert!(cloud.dataset_plan(WS, id, 2).await.is_err());
    let next = [json!({"id":"three","prompt":"third"})];
    assert!(db.store.append_records(WS, id, &next, None).await.is_err());
    cloud.append_records(WS, id, &next, None).await.unwrap();
    assert_eq!(
        cloud
            .page_records(WS, id, None)
            .await
            .unwrap()
            .unwrap()
            .records
            .len(),
        3
    );
    port.stored.lock().unwrap().clear();
    assert!(cloud.page_records(WS, id, None).await.is_err());
    // Even when the preview budget stops a replica before it reads the
    // reference, it must not fall through to a plaintext append and fold.
    client
        .execute(
            "UPDATE grad_dataset_parts SET rows=100001 WHERE key=$1",
            &[&key],
        )
        .await
        .unwrap();
    let extra = [json!({"id":"four","prompt":"fourth"})];
    assert!(matches!(
        db.store.append_records(WS, id, &extra, None).await,
        Err(StoreError::Unsupported)
    ));
    assert!(cloud.delete_dataset(WS, "mixed").await.unwrap());
    assert!(client
        .query_opt("SELECT FROM grad_content_cleanup WHERE key=$1", &[&key])
        .await
        .unwrap()
        .is_none());
    db.cleanup().await;
}
