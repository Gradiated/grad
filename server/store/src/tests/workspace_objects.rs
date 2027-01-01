use super::Database;
use crate::{blobs::hash, workspace_objects::*, Objects, StoreError};
use futures_util::future::BoxFuture;
use serde_json::json;
use std::sync::{Arc, Mutex};

const WS: &str = "11111111-2222-4333-8444-555555555555";

#[derive(Default)]
pub(super) struct Memory {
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
            .push_encrypted_batch(WS, "mixed", &rows, json!({}), (None, None))
            .await,
        Err(StoreError::Unavailable)
    ));
    assert!(db.store.dataset(WS, "mixed").await.unwrap().is_none());
    assert!(std::fs::read_dir(db.blobs.path()).unwrap().next().is_none());

    let (dataset, _) = db
        .store
        .push_batch(WS, "mixed", &rows[..1], json!({}), (None, None))
        .await
        .unwrap();
    let id = dataset["id"].as_str().unwrap();
    // Replaying an old plaintext write cannot report encrypted publication.
    assert!(matches!(
        cloud
            .push_encrypted_batch(WS, "mixed", &rows[..1], json!({}), (None, None))
            .await,
        Err(StoreError::Conflict)
    ));
    for _ in 0..2 {
        cloud
            .push_encrypted_batch(WS, "mixed", &rows[1..], json!({}), (Some("retry"), None))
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
    assert!(matches!(
        db.store.page_records(WS, id, None).await,
        Err(StoreError::Unavailable)
    ));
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
    // Replace a row. The catalog count tracks visible IDs, not physical rows.
    let replacement = [json!({"id":"three","prompt":"updated"})];
    cloud
        .append_records(WS, id, &replacement, None)
        .await
        .unwrap();
    port.stored.lock().unwrap().clear();
    let catalog = db.store.dataset(WS, id).await.unwrap().unwrap();
    assert_eq!(catalog["record_count"], 3);
    assert_eq!(catalog["ready_version"], 4);
    assert!(db.store.dataset("other", id).await.unwrap().is_none());
    let counts: Vec<i64> = client
        .query(
            "SELECT record_count FROM grad_dataset_versions WHERE dataset_id=$1 ORDER BY version",
            &[&id],
        )
        .await
        .unwrap()
        .iter()
        .map(|row| row.get(0))
        .collect();
    assert_eq!(counts, [1, 2, 3, 3]);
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
        Err(StoreError::EncryptedAppendTooLarge)
    ));
    assert!(cloud.delete_dataset(WS, "mixed").await.unwrap());
    assert!(client
        .query_opt(
            "SELECT FROM grad_content_cleanup WHERE key=$1 AND queued_at='infinity'",
            &[&key]
        )
        .await
        .unwrap()
        .is_some());
    db.cleanup().await;
}

#[tokio::test]
async fn installing_an_adapter_keeps_training_snapshots_and_plaintext_imports_usable() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let cloud = db.store.clone().with_workspace_objects(port.clone());
    let records = [json!({"id":"one","prompt":"first"})];
    let input = cloud
        .training_input(WS, &"a".repeat(64), Some(&records))
        .await
        .unwrap()
        .unwrap();
    let id = input["id"].as_str().unwrap();
    assert_eq!(
        cloud
            .dataset_records(WS, id, Some(1))
            .await
            .unwrap()
            .unwrap()
            .records,
        records
    );
    let ordinary = cloud
        .push_records(WS, "ordinary", &records, json!({}), None)
        .await
        .unwrap();
    let req = json!({"dataset":"ordinary","dataset_id":ordinary["id"],"connector":"auto","source":{"kind":"hf","repo":"example/data"}});
    let next = [json!({"id":"two","prompt":"next"})];
    let client = cloud.client().await.unwrap();
    let id = ordinary["id"].as_str().unwrap();
    client
        .execute(
            "UPDATE grad_dataset_parts SET bytes=33554432 WHERE dataset_id=$1",
            &[&id],
        )
        .await
        .unwrap();
    assert!(matches!(
        cloud
            .push_encrypted_batch(WS, "ordinary", &next, json!({}), (None, None))
            .await,
        Err(StoreError::EncryptedAppendTooLarge)
    ));
    client
        .execute(
            "UPDATE grad_dataset_parts SET bytes=1024 WHERE dataset_id=$1",
            &[&id],
        )
        .await
        .unwrap();
    drop(client);
    cloud.queue_import(WS, &req, None).await.unwrap();
    assert!(matches!(
        cloud
            .push_encrypted_batch(WS, "ordinary", &next, json!({}), (None, None))
            .await,
        Err(StoreError::DatasetBusy)
    ));
    let client = cloud.client().await.unwrap();
    client
        .execute(
            "UPDATE grad_dataset_parts SET rows=100001 WHERE dataset_id=$1",
            &[&ordinary["id"].as_str().unwrap()],
        )
        .await
        .unwrap();
    let pushed = cloud
        .push_records(WS, "ordinary", &next, json!({}), None)
        .await
        .unwrap();
    assert_eq!(pushed["version"], 2);
    assert_eq!(pushed["ready_version"], 1);
    let third = [json!({"id":"three","prompt":"third"})];
    let pushed = cloud
        .push_records(WS, "ordinary", &third, json!({}), None)
        .await
        .unwrap();
    assert_eq!(pushed["version"], 3);
    assert!(port.stored.lock().unwrap().is_empty());
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn encrypted_parts_reject_worker_imports_before_queueing_and_allow_inline_imports() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let cloud = db.store.clone().with_workspace_objects(port.clone());
    let rows = [json!({"id":"one","prompt":"first"})];
    let (dataset, _) = cloud
        .push_encrypted_batch(WS, "sealed", &rows, json!({}), (None, None))
        .await
        .unwrap();
    let req = json!({"dataset":"sealed","dataset_id":dataset["id"],"connector":"auto","source":{"kind":"hf","repo":"example/data"}});
    assert!(matches!(
        cloud.queue_import(WS, &req, None).await,
        Err(StoreError::EncryptedDataset)
    ));
    assert!(matches!(
        cloud.import_dataset(WS, req.clone(), None, None).await,
        Err(StoreError::EncryptedDataset)
    ));
    let client = cloud.client().await.unwrap();
    assert!(client
        .query_opt("SELECT FROM grad_jobs WHERE kind='import'", &[])
        .await
        .unwrap()
        .is_none());
    let extra = [json!({"id":"two","prompt":"next"})];
    cloud
        .import_dataset(WS, req, None, Some(&extra))
        .await
        .unwrap();
    assert_eq!(port.stored.lock().unwrap().len(), 2);
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn over_budget_appends_never_upload_or_advance_the_ready_version() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let cloud = db.store.clone().with_workspace_objects(port.clone());
    // Each batch compresses well, but together they exceed the reader's decoded budget.
    let rows = |start: usize| {
        (start..start + 18)
            .map(|id| json!({"id":id.to_string(),"prompt":"x".repeat(1024*1024)}))
            .collect::<Vec<_>>()
    };
    let (dataset, _) = cloud
        .push_encrypted_batch(WS, "sealed", &rows(0), json!({}), (None, None))
        .await
        .unwrap();
    let id = dataset["id"].as_str().unwrap();
    assert!(matches!(
        cloud.append_records(WS, id, &rows(18), None).await,
        Err(StoreError::EncryptedAppendTooLarge)
    ));
    assert_eq!(
        cloud
            .page_records(WS, id, None)
            .await
            .unwrap()
            .unwrap()
            .records
            .len(),
        18
    );
    let client = cloud.client().await.unwrap();
    client
        .execute(
            "UPDATE grad_dataset_parts SET rows=100000 WHERE dataset_id=$1",
            &[&id],
        )
        .await
        .unwrap();
    let extra = [json!({"id":"extra","prompt":"next"})];
    assert!(matches!(
        cloud.append_records(WS, id, &extra, None).await,
        Err(StoreError::EncryptedAppendTooLarge)
    ));
    assert_eq!(port.stored.lock().unwrap().len(), 1);
    assert_eq!(cloud.dataset(WS, id).await.unwrap().unwrap()["version"], 1);
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn source_sync_and_encryption_are_mutually_exclusive_without_stalling_other_sources() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let cloud = db
        .store
        .clone()
        .with_workspace_objects(Arc::new(Memory::default()));
    let spec = json!({"provider":{"kind":"gradiated","filters":{}},"schedule":"*/5 * * * *"});
    let (sealed, _) = cloud.add_source(WS, "sealed", &spec, None).await.unwrap();
    let (plain, _) = cloud.add_source(WS, "plain", &spec, None).await.unwrap();
    let sealed_id = sealed["id"].as_str().unwrap();
    let rows = [json!({"id":"one","prompt":"first"})];
    cloud
        .push_encrypted_batch(WS, "sealed", &rows, json!({}), (None, None))
        .await
        .unwrap();
    assert!(matches!(
        db.store.sync_source(WS, sealed_id, json!({})).await,
        Err(StoreError::EncryptedDataset)
    ));
    let client = cloud.client().await.unwrap();
    client
        .execute("UPDATE grad_sources SET next_sync_at=now()", &[])
        .await
        .unwrap();
    db.store.schedule_sources().await.unwrap();
    let paused = db.store.source(WS, sealed_id).await.unwrap();
    assert_eq!(paused["status"], "paused");
    let jobs = client
        .query(
            "SELECT payload->'source'->>'source_id' FROM grad_jobs WHERE kind='import'",
            &[],
        )
        .await
        .unwrap();
    assert_eq!(jobs.len(), 1);
    assert_eq!(jobs[0].get::<_, &str>(0), plain["id"]);
    assert!(matches!(
        cloud
            .push_encrypted_batch(WS, "plain", &rows, json!({}), (None, None))
            .await,
        Err(StoreError::DatasetBusy)
    ));
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn encryption_waits_for_eval_writeback_and_rejects_late_evals() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let cloud = db.store.clone().with_workspace_objects(port.clone());
    let rows = [json!({"id":"one","prompt":"first"})];
    let dataset = cloud
        .push_records(WS, "train", &rows, json!({}), None)
        .await
        .unwrap();
    let config = json!({"name":"scoring","models":["record"],"model_targets":{},"dataset_id":dataset["id"],
        "dataset_name":"train","dataset_version":1,"rubric":[],"mode":"score","samples":1,
        "temperature":0,"max_tokens":10,"pass_threshold":0.5,"judge_models":[],"judge_targets":{},
        "local_scorers":[],"total_outputs":1});
    let (id, _) = db
        .store
        .create_eval(WS, &config, None, "test")
        .await
        .unwrap();
    let next = [json!({"id":"two","prompt":"second"})];
    assert!(matches!(
        cloud
            .push_encrypted_batch(WS, "train", &next, json!({}), (None, None))
            .await,
        Err(StoreError::DatasetBusy)
    ));
    assert!(port.stored.lock().unwrap().is_empty());
    let guard = crate::evals::Guard::Client {
        workspace: WS,
        status: "queued",
    };
    let report = json!({"patches":[{"id":"one","metadata":{"score_update":true},"scores":{"s":0.75}}],"scores":[],"summary":{}});
    db.store
        .transition_eval(&id, &guard, "completed", None, Some(&report))
        .await
        .unwrap();
    let (saved, _) = cloud
        .push_encrypted_batch(WS, "train", &next, json!({}), (None, None))
        .await
        .unwrap();
    assert_eq!(saved["ready_version"], 3);
    assert_eq!(
        cloud
            .page_records(WS, "train", None)
            .await
            .unwrap()
            .unwrap()
            .records[0]["scores"]["s"],
        0.75
    );
    assert!(matches!(
        db.store.create_eval(WS, &config, None, "late").await,
        Err(StoreError::EncryptedDataset)
    ));
    db.cleanup().await;
}

#[tokio::test]
async fn a_racing_source_and_encrypted_push_cannot_both_commit() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let cloud = db.store.clone().with_workspace_objects(port.clone());
    let spec = json!({"provider":{"kind":"gradiated","filters":{}}});
    let (source, _) = db.store.add_source(WS, "sync", &spec, None).await.unwrap();
    let rows = [json!({"id":"one","prompt":"first"})];
    let (sync, push) = tokio::join!(
        db.store
            .sync_source(WS, source["id"].as_str().unwrap(), json!({})),
        cloud.push_encrypted_batch(WS, "sync", &rows, json!({}), (None, None))
    );
    assert!(
        matches!(
            (&sync, &push),
            (Ok(_), Err(StoreError::DatasetBusy)) | (Err(StoreError::EncryptedDataset), Ok(_))
        ),
        "sync={sync:?} push={push:?}"
    );
    assert_eq!(port.stored.lock().unwrap().len(), usize::from(push.is_ok()));
    db.cleanup().await;
}
