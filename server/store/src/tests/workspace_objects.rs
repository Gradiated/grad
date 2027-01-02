use super::Database;
use crate::{blobs::hash, workspace_objects::*, Objects, StoreError};
use futures_util::future::BoxFuture;
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const WS: &str = "11111111-2222-4333-8444-555555555555";

#[derive(Default)]
pub(super) struct Memory {
    stored: Mutex<Vec<(WorkspaceObject, ObjectVersion, Vec<u8>)>>,
    reads: AtomicUsize,
    fail_write: bool,
    stall_write: bool,
}

impl WorkspaceObjects for Memory {
    fn put<'a>(
        &'a self,
        object: &'a WorkspaceObject,
        plaintext: Vec<u8>,
    ) -> BoxFuture<'a, Result<ObjectVersion, StoreError>> {
        Box::pin(async move {
            if self.stall_write {
                return std::future::pending().await;
            }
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
            self.reads.fetch_add(1, Ordering::Relaxed);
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
async fn auth_only_store_rejects_encrypted_storage_at_setup() {
    let store = crate::Store::connect_auth_lazy("postgres://localhost/unused", 1).unwrap();
    assert!(matches!(
        store.with_workspace_objects(Arc::new(Memory::default())),
        Err(StoreError::Configuration)
    ));
}

#[tokio::test]
async fn published_references_round_trip_and_clear_their_intents() {
    use ObjectKind::*;
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let cloud = db
        .store
        .clone()
        .with_workspace_objects(port.clone())
        .unwrap();
    let mut client = cloud.db().await.unwrap();
    let tx = client.transaction().await.unwrap();
    let data = b"synthetic";
    let size = data.len() as i64;
    assert!(cloud
        .stage_workspace_object("local", Dataset, data.to_vec())
        .await
        .is_err());
    for kind in [Dataset, Artifact, Checkpoint] {
        let key = cloud
            .stage_workspace_object(WS, kind, data.to_vec())
            .await
            .unwrap()
            .publish(&tx)
            .await
            .unwrap();
        assert!(Objects::path(&key).is_err());
        assert_eq!(get(&*port, WS, kind, &key, size).await.unwrap(), data);
    }
    tx.commit().await.unwrap();
    assert!(client
        .query("SELECT FROM grad_content_cleanup", &[])
        .await
        .unwrap()
        .is_empty());
    db.cleanup().await;
}

#[tokio::test]
async fn trusted_reads_require_bound_identity_version_and_plaintext() {
    use ObjectKind::Dataset;
    let port = Memory::default();
    let data = b"synthetic";
    let size = data.len() as i64;
    let object = WorkspaceObject {
        workspace_id: WS.parse().unwrap(),
        kind: Dataset,
        sha256: hash(data),
        bytes: data.len() as u64,
    };
    let version = port.put(&object, data.to_vec()).await.unwrap();
    let key = format!(
        "/encrypted/v1/{}",
        json!({"object": object, "version": version})
    );
    assert_eq!(get(&port, WS, Dataset, &key, size).await.unwrap(), data);
    for invalid in [
        key.replace("immutable/0+v=", "null"),
        key.replace("immutable/0+v=", ""),
        key.replace("workspaceKeyVersion\":1", "workspaceKeyVersion\":0"),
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
    assert_eq!(port.reads.load(Ordering::Relaxed), 1);
    port.stored.lock().unwrap()[0].2[0] ^= 1;
    assert!(matches!(
        get(&port, WS, Dataset, &key, size).await,
        Err(StoreError::InvalidPart)
    ));
}

#[tokio::test]
async fn encrypted_delta_accepts_long_legacy_histories_without_reencoding_them() {
    use flate2::{write::GzEncoder, Compression};
    use std::io::Write;
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let store = db
        .store
        .clone()
        .with_workspace_objects(port.clone())
        .unwrap();
    store
        .create_dataset(WS, "legacy", &json!({}))
        .await
        .unwrap();
    let raw = b"{\"id\":5,\"prompt\":\"old\"}\n{\"prompt\":\"missing\"}\n";
    let sha = hash(raw);
    let key = format!("{sha}.jsonl.gz");
    let path = store.object_path(WS, &sha, &key, "jsonl.gz").unwrap();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
    gz.write_all(raw).unwrap();
    std::fs::write(path, gz.finish().unwrap()).unwrap();
    let client = store.client().await.unwrap();
    client
        .batch_execute(
            "UPDATE grad_datasets SET version=200,ready_version=200,record_count=400;
         INSERT INTO grad_dataset_versions(dataset_id,version,state,created_at,ready_at)
         SELECT id,n,'ready',now(),now() FROM grad_datasets CROSS JOIN generate_series(1,200) n",
        )
        .await
        .unwrap();
    client
        .execute(
            "INSERT INTO grad_dataset_parts(dataset_id,version,key,sha256,count,created_at,format)
         SELECT id,n,$1,$2,2,now(),'jsonl' FROM grad_datasets CROSS JOIN generate_series(1,200) n",
            &[&key, &sha],
        )
        .await
        .unwrap();
    drop(client);
    let next = [json!({"id":"next","prompt":"new"})];
    let (dataset, _) = store
        .push_encrypted_batch(WS, "legacy", &next, json!({}), (None, None))
        .await
        .unwrap();
    assert_eq!(dataset["record_count"], 401);
    assert_eq!(port.stored.lock().unwrap().len(), 1);
    let delta = port.stored.lock().unwrap()[0].2.clone();
    assert_eq!(crate::segments::parquet_rows(delta).unwrap(), next);
    db.cleanup().await;
}

#[tokio::test]
async fn encrypted_appends_write_only_the_delta_and_preserve_pending_feedback() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let store = db
        .store
        .clone()
        .with_workspace_objects(port.clone())
        .unwrap();
    let score = json!({"id":"late","scores":{"quality":1.0},"metadata":{"score_update":true}});
    let (dataset, _) = store
        .push_encrypted_batch(WS, "compact", &[score], json!({}), (None, None))
        .await
        .unwrap();
    let id = dataset["id"].as_str().unwrap();
    for n in 2..=32 {
        store
            .append_records(
                WS,
                id,
                &[json!({"id":format!("row-{n}"),"prompt":"hello"})],
                None,
            )
            .await
            .unwrap();
    }
    let old = store
        .page_records(WS, id, Some(32))
        .await
        .unwrap()
        .unwrap()
        .records;
    assert_eq!(old.len(), 31);
    let next = [json!({"id":"last","prompt":"before feedback"})];
    for _ in 0..2 {
        store
            .append_records(WS, id, &next, Some("retry"))
            .await
            .unwrap();
    }
    assert_eq!(port.stored.lock().unwrap().len(), 33);
    assert_eq!(
        store
            .page_records(WS, id, Some(32))
            .await
            .unwrap()
            .unwrap()
            .records,
        old
    );
    let versions = store
        .versions(WS, "compact", &crate::RunQuery::default())
        .await
        .unwrap();
    let version = &versions["data"][0];
    assert_eq!(version["version"], 33);
    assert_eq!(version["kind"], "push");
    assert_eq!(version["counts"]["written_rows"], 1);
    let delta = port.stored.lock().unwrap()[32].2.clone();
    assert_eq!(crate::segments::parquet_rows(delta).unwrap(), next);
    let latest = store
        .append_records(
            WS,
            id,
            &[json!({"id":"late","prompt":"after feedback"})],
            None,
        )
        .await
        .unwrap();
    assert_eq!(latest["record_count"], 33);
    let result = store
        .page_records(WS, id, None)
        .await
        .unwrap()
        .unwrap()
        .records;
    assert_eq!(result[..31], old);
    assert_eq!(result[31], next[0]);
    assert_eq!(result[32]["scores"]["quality"], 1.0);
    db.cleanup().await;
}

#[tokio::test]
async fn stalled_upload_releases_the_dataset_and_preserves_its_cleanup_intent() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let cloud = db
        .store
        .clone()
        .with_workspace_objects(Arc::new(Memory {
            stall_write: true,
            ..Memory::default()
        }))
        .unwrap();
    let rows = [json!({"id":"first","prompt":"synthetic"})];
    let write = cloud.push_encrypted_batch(WS, "stalled", &rows, json!({}), (None, None));
    assert!(matches!(
        tokio::time::timeout(std::time::Duration::from_secs(20), write).await,
        Ok(Err(StoreError::Unavailable))
    ));
    let client = db.store.db().await.unwrap();
    assert!(db.store.dataset(WS, "stalled").await.unwrap().is_none());
    client
        .query_one(
            "SELECT FROM grad_content_cleanup WHERE starts_with(key, '/encrypted/pending/')",
            &[],
        )
        .await
        .unwrap();
    db.store
        .clone()
        .with_workspace_objects(Arc::new(Memory::default()))
        .unwrap()
        .push_encrypted_batch(WS, "stalled", &rows, json!({}), (None, None))
        .await
        .unwrap();
    db.cleanup().await;
}

#[tokio::test]
async fn encrypted_writes_can_record_intents_with_every_publisher_connection_in_use() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let cloud = db
        .store
        .clone()
        .with_workspace_objects(Arc::new(Memory::default()))
        .unwrap();
    let intents = cloud.intent_pool.as_ref().unwrap();
    assert_eq!(intents.status().size, 0);
    let mut clients = Vec::new();
    for _ in 0..cloud.pool.status().max_size {
        clients.push(cloud.db().await.unwrap());
    }
    let writes = clients.iter_mut().enumerate().map(|(i, client)| {
        let cloud = &cloud;
        async move {
            let tx = client.transaction().await.unwrap();
            cloud
                .stage_workspace_object(WS, ObjectKind::Dataset, vec![i as u8])
                .await
                .unwrap()
                .publish(&tx)
                .await
                .unwrap();
            tx.commit().await.unwrap();
        }
    });
    // A cold or busy pool can take longer than the INSERT budget. Make
    // all publishers wait, then leave one slot occupied during the burst.
    let held = intents.get().await.unwrap();
    let busy = intents.get().await.unwrap();
    let release = async move {
        tokio::time::sleep(std::time::Duration::from_millis(2200)).await;
        drop(busy);
    };
    tokio::join!(futures_util::future::join_all(writes), release);
    assert_eq!(intents.status().size, 2);
    assert_eq!(intents.status().available, 1);
    drop(held);
    assert!(clients[0]
        .query("SELECT FROM grad_content_cleanup", &[])
        .await
        .unwrap()
        .is_empty());
    drop(clients);
    db.cleanup().await;
}

#[tokio::test]
async fn encrypted_history_deadline_ends_before_publication() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let store = db
        .store
        .clone()
        .with_workspace_objects(port.clone())
        .unwrap();
    let client = store.client().await.unwrap();
    // Give each push a transaction-local limit distinct from both the
    // history deadline and the session default.
    client
        .batch_execute(
            "
        CREATE FUNCTION push_limit() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            PERFORM set_config('statement_timeout','7s',true);
            RETURN NEW;
        END $$;
        CREATE TRIGGER set_limit BEFORE INSERT ON grad_datasets
            FOR EACH ROW EXECUTE FUNCTION push_limit();
        CREATE FUNCTION check_limit() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            IF current_setting('statement_timeout') <> '7s' THEN
                RAISE EXCEPTION 'history deadline still active on %', TG_TABLE_NAME;
            END IF;
            RETURN NEW;
        END $$;
        CREATE TRIGGER part_limit BEFORE INSERT ON grad_dataset_parts
            FOR EACH ROW EXECUTE FUNCTION check_limit();
        CREATE TRIGGER metadata_limit BEFORE UPDATE OF metadata ON grad_datasets
            FOR EACH ROW EXECUTE FUNCTION check_limit();",
        )
        .await
        .unwrap();
    let first = [json!({"id":"first","prompt":"synthetic"})];
    store
        .push_encrypted_batch(WS, "deadline", &first, json!({}), (None, None))
        .await
        .unwrap();
    let next = [json!({"id":"next","prompt":"synthetic"})];
    let metadata = json!({"source":"synthetic"});
    let (result, replayed) = store
        .push_batch(WS, "deadline", &next, metadata.clone(), (None, None))
        .await
        .unwrap();
    assert!(!replayed);
    assert_eq!(result["version"], 2);
    assert_eq!(result["metadata"], metadata);
    assert_eq!(port.stored.lock().unwrap().len(), 2);
    assert!(client
        .query("SELECT FROM grad_content_cleanup", &[])
        .await
        .unwrap()
        .is_empty());
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn busy_intent_prevents_upload_and_releases_the_dataset() {
    check_intent_contention(false).await;
}

#[tokio::test]
async fn busy_cleanup_table_prevents_upload_and_releases_the_dataset() {
    check_intent_contention(true).await;
}

async fn check_intent_contention(table_lock: bool) {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let store = db
        .store
        .clone()
        .with_workspace_objects(port.clone())
        .unwrap();
    store
        .create_dataset(WS, "publication", &json!({}))
        .await
        .unwrap();
    let pending = store
        .stage_workspace_object(WS, ObjectKind::Dataset, b"synthetic".to_vec())
        .await
        .unwrap();
    let mut blocker = store.db().await.unwrap();
    let lock = blocker.transaction().await.unwrap();
    if table_lock {
        lock.batch_execute("LOCK TABLE grad_content_cleanup IN ACCESS EXCLUSIVE MODE")
            .await
            .unwrap();
    }
    let intent = "SELECT key FROM grad_content_cleanup WHERE queued_at='infinity'";
    let key: String = lock
        .query_one(&format!("{intent} FOR UPDATE"), &[])
        .await
        .unwrap()
        .get(0);
    {
        let mut client = store.db().await.unwrap();
        let tx = client.transaction().await.unwrap();
        tx.query_one("SELECT id FROM grad_datasets FOR UPDATE", &[])
            .await
            .unwrap();
        assert!(matches!(
            tokio::time::timeout(std::time::Duration::from_secs(6), pending.publish(&tx)).await,
            Ok(Err(StoreError::Unavailable))
        ));
        tokio::time::timeout(std::time::Duration::from_secs(3), tx.rollback())
            .await
            .unwrap()
            .unwrap();
    }
    // A client-side deadline alone can leave a DELETE waiting on the server
    // and holding the dataset row until the intent blocker releases it.
    lock.query_one("SELECT id FROM grad_datasets FOR UPDATE NOWAIT", &[])
        .await
        .unwrap();
    assert!(port.stored.lock().unwrap().is_empty());
    lock.rollback().await.unwrap();
    assert_eq!(
        blocker
            .query_one(intent, &[])
            .await
            .unwrap()
            .get::<_, String>(0),
        key
    );
    drop(blocker);
    db.cleanup().await;
}

#[tokio::test]
async fn failed_publication_retains_content_identity_for_reconciliation() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let cloud = db
        .store
        .clone()
        .with_workspace_objects(port.clone())
        .unwrap();
    let mut client = cloud.db().await.unwrap();
    let tx = client.transaction().await.unwrap();
    let data = b"synthetic";
    let pending = cloud
        .stage_workspace_object(WS, ObjectKind::Dataset, data.to_vec())
        .await
        .unwrap();
    pending.publish(&tx).await.unwrap();
    // Simulate failure after receipt validation but before SQL commit.
    tx.rollback().await.unwrap();
    // A concurrent successful publication must only clear its own intent.
    let tx = client.transaction().await.unwrap();
    cloud
        .stage_workspace_object(WS, ObjectKind::Dataset, data.to_vec())
        .await
        .unwrap()
        .publish(&tx)
        .await
        .unwrap();
    tx.commit().await.unwrap();
    let intent: String = client
        .query_one(
            "SELECT key FROM grad_content_cleanup WHERE queued_at='infinity'",
            &[],
        )
        .await
        .unwrap()
        .get(0);
    let identity: WorkspaceObject = serde_json::from_str(
        intent
            .strip_prefix("/encrypted/pending/")
            .unwrap()
            .split_once('/')
            .unwrap()
            .1,
    )
    .unwrap();
    assert_eq!(identity, port.stored.lock().unwrap()[0].0);
    db.cleanup().await;
}

#[tokio::test]
async fn inline_parts_round_trip_without_worker_or_plaintext_fallback() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let cloud = db
        .store
        .clone()
        .with_workspace_objects(port.clone())
        .unwrap();
    let rows = [
        json!({"id":"one","prompt":"first"}),
        json!({"id":"two","prompt":"second"}),
    ];
    let failing = db
        .store
        .clone()
        .with_workspace_objects(Arc::new(Memory {
            fail_write: true,
            ..Memory::default()
        }))
        .unwrap();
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
    assert!(matches!(
        cloud.page_records(WS, id, None).await,
        Err(StoreError::InvalidPart)
    ));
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
        Err(StoreError::Unavailable)
    ));
    assert!(matches!(
        cloud.append_records(WS, id, &extra, None).await,
        Err(StoreError::EncryptedAppendTooLarge)
    ));
    assert!(port.stored.lock().unwrap().is_empty());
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
    let cloud = db
        .store
        .clone()
        .with_workspace_objects(port.clone())
        .unwrap();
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
    let cloud = db
        .store
        .clone()
        .with_workspace_objects(port.clone())
        .unwrap();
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
    let cloud = db
        .store
        .clone()
        .with_workspace_objects(port.clone())
        .unwrap();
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
        .with_workspace_objects(Arc::new(Memory::default()))
        .unwrap();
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
    let cloud = db
        .store
        .clone()
        .with_workspace_objects(port.clone())
        .unwrap();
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
    let cloud = db
        .store
        .clone()
        .with_workspace_objects(port.clone())
        .unwrap();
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

#[tokio::test]
async fn busy_dataset_does_not_block_scheduling_or_lose_the_source_lock_to_a_waiting_sync() {
    use tokio::time::{sleep, timeout, Duration};
    let Some(db) = Database::new().await else {
        return;
    };
    let store = &db.store;
    store.migrate().await.unwrap();
    let spec = json!({"provider":{"kind":"gradiated","filters":{}},"schedule":"*/5 * * * *"});
    let (busy, _) = store.add_source(WS, "busy", &spec, None).await.unwrap();
    let (free, _) = store.add_source(WS, "free", &spec, None).await.unwrap();
    let id = busy["id"].as_str().unwrap();
    let mut client = store.client().await.unwrap();
    client
        .execute("UPDATE grad_sources SET next_sync_at=now()", &[])
        .await
        .unwrap();
    let lock = client.transaction().await.unwrap();
    lock.query_one(
        "SELECT id FROM grad_datasets WHERE name='busy' FOR UPDATE",
        &[],
    )
    .await
    .unwrap();
    timeout(Duration::from_secs(5), store.schedule_sources())
        .await
        .unwrap()
        .unwrap();
    let queued = lock
        .query_one(
            "SELECT payload->'source'->>'source_id' FROM grad_jobs WHERE kind='import'",
            &[],
        )
        .await
        .unwrap();
    assert_eq!(queued.get::<_, &str>(0), free["id"]);

    // Simulate the dataset -> source locking sequence used by deletion.
    let release = async {
        const WAITING: &str =
            "SELECT EXISTS(SELECT FROM pg_locks WHERE relation='grad_datasets'::regclass
            AND pg_backend_pid()=ANY(pg_blocking_pids(pid)))";
        timeout(Duration::from_secs(10), async {
            while !lock
                .query_one(WAITING, &[])
                .await
                .unwrap()
                .get::<_, bool>(0)
            {
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        lock.query_one(
            "SELECT id FROM grad_sources WHERE id=$1 FOR UPDATE NOWAIT",
            &[&id],
        )
        .await
        .unwrap();
        lock.commit().await.unwrap();
    };
    let (result, ()) = tokio::join!(store.sync_source(WS, id, json!({})), release);
    assert_eq!(result.unwrap()["sync_request"]["disposition"], "queued");
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn encrypted_followups_pause_without_rolling_back_provider_results() {
    let Some(db) = Database::new().await else {
        return;
    };
    let store = &db.store;
    store.migrate().await.unwrap();
    let spec = json!({"provider":{"kind":"gradiated","filters":{}}});
    for status in ["completed", "failed"] {
        let (source, _) = store.add_source(WS, status, &spec, None).await.unwrap();
        let id = source["id"].as_str().unwrap();
        let dataset = store
            .push_records(
                WS,
                status,
                &[json!({"id":"first","prompt":"synthetic"})],
                json!({}),
                None,
            )
            .await
            .unwrap();
        let job = store.sync_source(WS, id, json!({})).await.unwrap();
        let job_id = job["id"].as_str().unwrap();
        let mut req = json!({"worker_id":"test","worker_key":"test","attempt":1});
        assert_eq!(
            store.claim_import(&req).await.unwrap().unwrap()["id"],
            job_id
        );
        if status == "failed" {
            store
                .sync_source(WS, id, json!({"full":true}))
                .await
                .unwrap();
            req["error_code"] = json!("dataset_input");
            req["error"] = json!("This dataset only supports inline writes.");
        } else {
            req["import_summary"] = json!({"sync":{"has_more":true,"capped_rows":0}});
        }
        // Model a legacy replica bypassing the first-encrypted-part guard.
        let client = store.client().await.unwrap();
        assert_eq!(
            client
                .execute(
                    "UPDATE grad_dataset_parts SET key='/encrypted/legacy' WHERE dataset_id=$1",
                    &[&dataset["id"].as_str().unwrap()]
                )
                .await
                .unwrap(),
            1
        );
        req["status"] = json!(status);
        assert_eq!(
            store.import_complete(job_id, &req).await.unwrap()["status"],
            status
        );
        let after = store.source(WS, id).await.unwrap();
        assert_eq!(after["status"], "paused");
        assert!(after["next_sync_at"].is_null());
        assert_eq!(after["last_sync"]["import_id"], job_id);
        assert_eq!(after["last_sync"]["status"], status);
    }
    db.cleanup().await;
}

#[tokio::test]
async fn manual_sync_hides_a_destination_in_another_workspace() {
    let Some(db) = Database::new().await else {
        return;
    };
    let store = &db.store;
    store.migrate().await.unwrap();
    let spec = json!({"provider":{"kind":"gradiated","filters":{}}});
    let (source, _) = store.add_source(WS, "private", &spec, None).await.unwrap();
    let id = source["id"].as_str().unwrap();
    let client = store.db().await.unwrap();
    client
        .execute(
            "UPDATE grad_sources SET workspace_id='other' WHERE id=$1",
            &[&id],
        )
        .await
        .unwrap();
    assert!(matches!(
        store.sync_source("other", id, json!({})).await,
        Err(StoreError::NotFound)
    ));
    assert!(client
        .query("SELECT FROM grad_jobs WHERE kind='import'", &[])
        .await
        .unwrap()
        .is_empty());
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn manual_sync_follows_a_source_rebound_by_retention_while_waiting() {
    use tokio::time::{sleep, timeout, Duration};
    let Some(db) = Database::new().await else {
        return;
    };
    let store = &db.store;
    store.migrate().await.unwrap();
    let spec = json!({"provider":{"kind":"gradiated","filters":{}},"schedule":"*/5 * * * *"});
    let (source, _) = store.add_source(WS, "retained", &spec, None).await.unwrap();
    let id = source["id"].as_str().unwrap();
    let mut client = store.db().await.unwrap();
    store
        .push_batch(
            WS,
            "retained",
            &[json!({"id":"x","prompt":"one"})],
            json!({}),
            (None, None),
        )
        .await
        .unwrap();
    client
        .execute(
            "UPDATE grad_datasets SET updated_at=now()-interval '10 days' WHERE name='retained'",
            &[],
        )
        .await
        .unwrap();
    let lock = client.transaction().await.unwrap();
    // Acquire the same candidate lock as expire_content, before touching the source.
    let original: String = lock
        .query_one(include_str!("../expired_datasets.sql"), &[&WS, &7_i32])
        .await
        .unwrap()
        .get(0);
    let rebind = async {
        const WAITING: &str =
            "SELECT EXISTS(SELECT FROM pg_locks WHERE relation='grad_datasets'::regclass
            AND pg_backend_pid()=ANY(pg_blocking_pids(pid)))";
        timeout(Duration::from_secs(10), async {
            while !lock
                .query_one(WAITING, &[])
                .await
                .unwrap()
                .get::<_, bool>(0)
            {
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        assert!(store
            .remove_dataset(&lock, WS, &original, Some(7))
            .await
            .unwrap());
        lock.commit().await.unwrap();
    };
    let (result, ()) = tokio::join!(store.sync_source(WS, id, json!({})), rebind);
    assert_eq!(result.unwrap()["sync_request"]["disposition"], "queued");
    let row = client
        .query_one(
            "SELECT s.dataset_id, j.payload->>'dataset_id' FROM grad_sources s
         JOIN grad_jobs j ON j.id=s.sync_job_id WHERE s.id=$1",
            &[&id],
        )
        .await
        .unwrap();
    let replacement: &str = row.get(0);
    assert_ne!(replacement, original);
    assert_eq!(row.get::<_, &str>(1), replacement);
    store.delete_source(WS, id).await.unwrap();
    assert!(matches!(
        store.sync_source(WS, id, json!({})).await,
        Err(StoreError::NotFound)
    ));
    drop(client);
    db.cleanup().await;
}
