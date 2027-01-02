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
    idle_pool_on_read: Option<deadpool_postgres::Pool>,
    stall_read: Option<tokio::sync::Notify>,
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
            if let Some(pool) = &self.idle_pool_on_read {
                let status = pool.status();
                assert_eq!(status.available, status.size);
            }
            if let Some(started) = &self.stall_read {
                started.notify_one();
                return std::future::pending().await;
            }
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
async fn inline_only_adapter_rejects_oversize_before_parsing_the_pin() {
    let port = Arc::new(Memory::default());
    let store = crate::Store::connect_lazy("postgres://127.0.0.1:1/unused")
        .unwrap()
        .with_workspace_objects(port.clone())
        .unwrap();
    assert!(matches!(
        store
            .download_model(
                WS,
                ObjectKind::Artifact,
                "/invalid",
                "invalid",
                64 * 1024 * 1024 + 1
            )
            .await,
        Err(StoreError::EncryptedModelTooLarge)
    ));
    assert_eq!(port.reads.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn auth_only_store_rejects_encrypted_storage_at_setup() {
    let store = crate::Store::connect_auth_lazy("postgres://localhost/unused", 1).unwrap();
    assert!(matches!(
        store
            .clone()
            .with_encrypted_model_writes(Arc::new(Memory::default())),
        Err(StoreError::Configuration)
    ));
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
async fn record_pages_bind_by_resolved_name_and_release_the_pool_before_fetch() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory {
        idle_pool_on_read: Some(db.store.pool.clone()),
        ..Memory::default()
    });
    let store = db
        .store
        .clone()
        .with_workspace_objects(port.clone())
        .unwrap();
    let rows = [json!({"id":"one","prompt":"synthetic"})];
    let (dataset, _) = store
        .push_encrypted_batch(WS, "canary", &rows, json!({}), (None, None))
        .await
        .unwrap();
    let id = dataset["id"].as_str().unwrap();
    for reference in [id, "canary"] {
        let page = db
            .store
            .page_records_with(WS, reference, None, |name| {
                assert_eq!(name, "canary");
                Ok(std::borrow::Cow::Borrowed(&store))
            })
            .await
            .unwrap()
            .unwrap();
        assert_eq!(page.id, id);
        assert_eq!(page.records, rows);
    }
    assert_eq!(port.reads.load(Ordering::Relaxed), 2);
    db.cleanup().await;
}

#[tokio::test]
async fn stalled_page_shares_the_snapshot_limit_with_legacy_reads_until_cancelled() {
    use tokio::time::{timeout, Duration};
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory {
        stall_read: Some(tokio::sync::Notify::new()),
        ..Memory::default()
    });
    let store = db
        .store
        .clone()
        .with_workspace_objects(port.clone())
        .unwrap();
    let rows = [json!({"id":"one","prompt":"synthetic"})];
    store
        .push_encrypted_batch(WS, "canary", &rows, json!({}), (None, None))
        .await
        .unwrap();
    db.store
        .push_batch(WS, "ordinary", &rows, json!({}), (None, None))
        .await
        .unwrap();

    let slots = &db.store.dataset_read_slots;
    let limit = db.store.pool.status().max_size;
    assert_eq!(slots.available_permits(), limit);
    let reserved = slots.try_acquire_many((limit - 1) as u32).unwrap();
    let legacy = db.store.clone();
    let ordinary = legacy.dataset_records(WS, "ordinary", None);
    tokio::pin!(ordinary);
    {
        let stalled = store.page_records(WS, "canary", None);
        tokio::pin!(stalled);
        tokio::select! {
            _ = &mut stalled => panic!("read did not stall"),
            _ = port.stall_read.as_ref().unwrap().notified() => {}
        }
        assert_eq!(slots.available_permits(), 0);
        let pool = store.pool.status();
        assert_eq!(pool.available, pool.size);
        assert!(timeout(Duration::from_millis(100), &mut ordinary)
            .await
            .is_err());
    }
    let page = timeout(Duration::from_secs(3), ordinary)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(page.records, rows);
    drop(reserved);
    assert_eq!(slots.available_permits(), limit);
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
async fn outer_staging_timeout_discards_the_blocked_intent_connection() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let store = db
        .store
        .clone()
        .with_encrypted_model_writes(Arc::new(Memory::default()))
        .unwrap();
    let pool = store.intent_pool.as_ref().unwrap();
    // Warm the connection so the outer deadline expires inside the INSERT.
    drop(pool.get().await.unwrap());
    assert_eq!(pool.status().size, 1);
    let mut client = store.db().await.unwrap();
    let tx = client.transaction().await.unwrap();
    tx.batch_execute("LOCK TABLE grad_content_cleanup IN ACCESS EXCLUSIVE MODE")
        .await
        .unwrap();
    let result = bounded_model_io(
        std::time::Duration::from_millis(200),
        store.stage_workspace_object(WS, ObjectKind::Checkpoint, vec![1]),
    )
    .await;
    assert!(matches!(result, Err(StoreError::Unavailable)));
    assert_eq!(pool.status().size, 0);
    tx.rollback().await.unwrap();
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn busy_model_intent_keeps_the_staged_version_for_reconciliation() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let store = db
        .store
        .clone()
        .with_encrypted_model_writes(port.clone())
        .unwrap();
    let model = store
        .stage_model(WS, ObjectKind::Checkpoint, |_| async {
            Ok(b"synthetic".to_vec())
        })
        .await
        .unwrap();
    assert_eq!(port.stored.lock().unwrap().len(), 1);
    let mut blocker = store.db().await.unwrap();
    let lock = blocker.transaction().await.unwrap();
    let intent = "SELECT key FROM grad_content_cleanup WHERE queued_at='infinity'";
    let key: String = lock
        .query_one(&format!("{intent} FOR UPDATE"), &[])
        .await
        .unwrap()
        .get(0);
    let mut client = store.db().await.unwrap();
    let tx = client.transaction().await.unwrap();
    assert!(matches!(
        model.publish(&tx).await,
        Err(StoreError::Unavailable)
    ));
    tx.rollback().await.unwrap();
    lock.rollback().await.unwrap();
    assert_eq!(
        client
            .query_one(intent, &[])
            .await
            .unwrap()
            .get::<_, String>(0),
        key
    );
    drop(client);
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

#[tokio::test]
async fn encrypted_base_cannot_enter_or_block_the_training_queue() {
    let Some(db) = Database::new().await else {
        return;
    };
    let store = &db.store;
    store.migrate().await.unwrap();
    store
        .push_batch(
            WS,
            "train",
            &[json!({"prompt":"one"})],
            json!({}),
            (None, None),
        )
        .await
        .unwrap();
    let ds = store
        .dataset_records(WS, "train", None)
        .await
        .unwrap()
        .unwrap();
    let client = store.client().await.unwrap();
    let sha = hash(b"synthetic release");
    let key = crate::queue::job_blob(WS, "original", 1, &sha);
    client.execute("INSERT INTO grad_artifacts(id,workspace_id,kind,base_model,recipe_kind,storage_key,sha256,size_bytes,name,version,format,created_at)
        VALUES ('base@1',$1,'release','tiny','sft',$2,$3,17,'base','1','peft_lora',now())",
        &[&WS, &key, &sha]).await.unwrap();
    let mut plan = super::plan("continued");
    plan["resolved_config"]["base_artifact"] = json!({"id":"base@1","sha256":sha});
    assert!(store
        .training_artifact(WS, "base@latest")
        .await
        .unwrap()
        .is_some());
    client
        .batch_execute("UPDATE grad_artifacts SET expired_at=now() WHERE id='base@1'")
        .await
        .unwrap();
    assert!(matches!(
        store.create_run(WS, &ds, &plan, None, None).await,
        Err(StoreError::NotFound)
    ));
    client
        .batch_execute("UPDATE grad_artifacts SET expired_at=NULL WHERE id='base@1'")
        .await
        .unwrap();
    let queued = store.create_run(WS, &ds, &plan, None, None).await.unwrap();
    let id = queued["id"].as_str().unwrap();
    client.execute("UPDATE grad_artifacts SET storage_key='/encrypted/v1/synthetic' WHERE workspace_id=$1 AND id='base@1'", &[&WS]).await.unwrap();
    assert!(matches!(
        store.create_run(WS, &ds, &plan, None, None).await,
        Err(StoreError::Unsupported)
    ));
    assert!(store.artifact(WS, "base@latest").await.unwrap().is_some());
    assert!(matches!(
        store.training_artifact(WS, "base@latest").await,
        Err(StoreError::Unsupported)
    ));
    let req = json!({"worker_id":"w","worker_key":"k","lease_seconds":120});
    let claim = store.worker_claim(&req).unwrap();
    assert!(store.claim_training(&claim).await.unwrap().is_none());
    assert_eq!(
        store.run(WS, id).await.unwrap().unwrap()["status"],
        "failed"
    );
    // A legacy local base may become undeliverable after a storage switch.
    client
        .execute(
            "UPDATE grad_artifacts SET storage_key=$1 WHERE id='base@1'",
            &[&format!("{sha}.grad.tar.gz")],
        )
        .await
        .unwrap();
    let mut object_only = store.clone();
    object_only.blob_dir = None;
    plan["resolved_config"]["name"] = json!("legacy");
    let legacy = store.create_run(WS, &ds, &plan, None, None).await.unwrap();
    assert!(object_only.claim_training(&claim).await.unwrap().is_none());
    assert_eq!(
        store
            .run(WS, legacy["id"].as_str().unwrap())
            .await
            .unwrap()
            .unwrap()["status"],
        "failed"
    );
    let next = store
        .create_run(WS, &ds, &super::plan("fresh"), None, None)
        .await
        .unwrap();
    assert_eq!(
        store.claim_training(&claim).await.unwrap().unwrap()["id"],
        next["id"]
    );
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn model_uploads_and_promotion_bind_each_kind_to_the_catalog() {
    use crate::queue::job_blob;
    use std::io::Write;

    let Some(db) = Database::new().await else {
        return;
    };
    let legacy = &db.store;
    legacy.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let cloud = legacy
        .clone()
        .with_encrypted_model_writes(port.clone())
        .unwrap();
    legacy
        .push_batch(
            WS,
            "train",
            &[json!({"prompt":"one"})],
            json!({}),
            (None, None),
        )
        .await
        .unwrap();
    let ds = legacy
        .dataset_records(WS, "train", None)
        .await
        .unwrap()
        .unwrap();
    let run = cloud
        .create_run(WS, &ds, &super::plan("trained"), None, None)
        .await
        .unwrap();
    let run = run["id"].as_str().unwrap();
    let data = super::bundle(run);
    let sha = hash(&data);
    let size = data.len() as i64;
    let req = json!({"worker_id":"w","worker_key":"key","lease_seconds":120,
        "attempt":1,"step":1,"upload_id":sha,"format":"peft_lora"});
    cloud
        .claim_training(&cloud.worker_claim(&req).unwrap())
        .await
        .unwrap()
        .unwrap();
    let lease = cloud.training_lease(run, &req).await.unwrap();
    let stage = job_blob(WS, run, 1, &sha);
    let objects = cloud.objects().unwrap();
    assert!(matches!(
        cloud
            .record_checkpoint(&lease, &req, &stage, 64 * 1024 * 1024 + 1)
            .await,
        Err(StoreError::EncryptedModelTooLarge)
    ));
    objects.put(&stage, vec![0; data.len()]).await.unwrap();
    assert!(matches!(
        cloud.record_checkpoint(&lease, &req, &stage, size).await,
        Err(StoreError::InvalidModelUpload)
    ));
    objects.put(&stage, data.clone()).await.unwrap();
    for declared in [size - 1, size + 1] {
        assert!(matches!(
            cloud
                .record_checkpoint(&lease, &req, &stage, declared)
                .await,
            Err(StoreError::InvalidModelUpload)
        ));
    }
    let failing = legacy
        .clone()
        .with_encrypted_model_writes(Arc::new(Memory {
            fail_write: true,
            ..Memory::default()
        }))
        .unwrap();
    assert!(failing
        .record_checkpoint(&lease, &req, &stage, size)
        .await
        .is_err());
    assert!(port.stored.lock().unwrap().is_empty());
    let checkpoint = cloud
        .record_checkpoint(&lease, &req, &stage, None)
        .await
        .unwrap();
    assert_eq!(checkpoint["size_bytes"], size);
    objects.delete(&stage).await.unwrap();
    assert_eq!(
        checkpoint,
        cloud
            .record_checkpoint(&lease, &req, &stage, None)
            .await
            .unwrap()
    );
    let mut changed = req.clone();
    let other = hash(b"different checkpoint");
    changed["upload_id"] = json!(other);
    assert!(matches!(
        cloud
            .record_checkpoint(&lease, &changed, &job_blob(WS, run, 1, &other), None)
            .await,
        Err(StoreError::Conflict)
    ));
    assert_eq!(port.stored.lock().unwrap().len(), 1);
    objects.put(&stage, data.clone()).await.unwrap();
    let id = checkpoint["id"].as_str().unwrap();
    assert!(!checkpoint.to_string().contains("/encrypted/"));
    let client = cloud.client().await.unwrap();
    // A replay cannot deliver this checkpoint. Recover a different expired
    // run without extending or terminating the active attempt.
    let expired = cloud
        .create_run(WS, &ds, &super::plan("lost"), None, None)
        .await
        .unwrap();
    let lost = expired["id"].as_str().unwrap();
    client
        .execute(
            "UPDATE grad_jobs SET status='running',attempt=1,worker_id='other',worker_key='other',
        lease_expires_at=now()-interval '1 second' WHERE id=$1",
            &[&lost],
        )
        .await
        .unwrap();
    let mut retry = req.clone();
    retry["lease_seconds"] = json!(3600);
    assert!(cloud
        .claim_training(&cloud.worker_claim(&retry).unwrap())
        .await
        .unwrap()
        .is_none());
    client
        .query_one(
            "SELECT FROM grad_jobs WHERE id=$1 AND status='running' AND lease_seconds=120",
            &[&run],
        )
        .await
        .unwrap();
    client.query_one("SELECT FROM grad_jobs WHERE id=$1 AND status IN ('queued','failed') AND worker_id IS NULL", &[&lost]).await.unwrap();
    let key: String = client
        .query_one(
            "SELECT storage_key FROM grad_artifacts WHERE workspace_id=$1 AND id=$2",
            &[&WS, &id],
        )
        .await
        .unwrap()
        .get(0);
    assert!(objects.signed_get(&key).await.is_err());
    assert!(objects.public_get(&key, 900).await.is_err());
    assert!(legacy.promote_checkpoint(WS, id, None).await.is_err());
    // Staging is still readable. A bad pinned object must never fall back to it.
    port.stored.lock().unwrap()[0].2[0] ^= 1;
    assert!(cloud.promote_checkpoint(WS, id, None).await.is_err());
    assert!(cloud.artifact(WS, "trained").await.unwrap().is_none());
    port.stored.lock().unwrap()[0].2[0] ^= 1;
    let release = cloud
        .promote_checkpoint(WS, id, Some("promoted"))
        .await
        .unwrap();
    assert_eq!(
        release,
        cloud
            .promote_checkpoint(WS, id, Some("promoted"))
            .await
            .unwrap()
    );
    let release_id = release["id"].as_str().unwrap();
    assert_eq!(release["checkpoint_id"], id);
    assert_eq!(release["sha256"], sha);
    assert!(cloud.artifact_key(WS, release_id).await.is_err());
    assert!(cloud
        .verified_release_key(
            WS,
            release_id,
            &hex::decode(&sha).unwrap().try_into().unwrap(),
            size as u64,
            true
        )
        .await
        .is_err());
    assert!(objects
        .head(&format!("artifacts/{WS}/{sha}"))
        .await
        .is_err());
    assert!(legacy.artifact_download(WS, release_id).await.is_err());
    assert!(cloud
        .artifact_download("other", release_id)
        .await
        .unwrap()
        .is_none());
    let mut old = req.clone();
    old["step"] = json!(2);
    let reader = legacy.clone().with_workspace_objects(port.clone()).unwrap();
    assert!(matches!(
        reader.artifact_download(WS, release_id).await.unwrap(),
        Some((_, ModelDownload::Verified(_)))
    ));
    let old = reader
        .record_checkpoint(&lease, &old, &stage, size)
        .await
        .unwrap();
    let old = old["id"].as_str().unwrap();
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(&data).unwrap();
    cloud.complete(&lease, Ok(file.path())).await.unwrap();
    assert!(!db
        .blobs
        .path()
        .join(hash(WS))
        .join(format!("{sha}.grad.tar.gz"))
        .exists());
    {
        let mut stored = port.stored.lock().unwrap();
        assert_eq!(stored.len(), 3);
        assert_eq!(stored[0].0.kind, ObjectKind::Checkpoint);
        assert_eq!(stored[1].0.kind, ObjectKind::Artifact);
        assert_eq!(stored[2].0.kind, ObjectKind::Artifact);
        stored.remove(0);
    }
    cloud
        .promote_checkpoint(WS, old, Some("from-legacy"))
        .await
        .unwrap();
    legacy
        .promote_checkpoint(WS, old, Some("unchanged"))
        .await
        .unwrap();
    let (_, source) = cloud
        .artifact_download(WS, "unchanged")
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(source, ModelDownload::Legacy(_)));
    for name in ["promoted@latest", "trained", "from-legacy"] {
        let (_, source) = cloud.artifact_download(WS, name).await.unwrap().unwrap();
        assert!(matches!(source, ModelDownload::Verified(bytes) if bytes == data));
    }
    let reads = port.reads.load(Ordering::Relaxed);
    client
        .execute(
            "UPDATE grad_artifacts SET name='invalid/name' WHERE id=$1",
            &[&release_id],
        )
        .await
        .unwrap();
    assert!(matches!(
        cloud.artifact_download(WS, release_id).await,
        Err(StoreError::Storage)
    ));
    assert_eq!(port.reads.load(Ordering::Relaxed), reads);
    client
        .execute(
            "UPDATE grad_artifacts SET name='promoted' WHERE id=$1",
            &[&release_id],
        )
        .await
        .unwrap();
    client
        .execute(
            "UPDATE grad_artifacts SET storage_key=$1 WHERE id=$2",
            &[&key, &release_id],
        )
        .await
        .unwrap();
    assert!(cloud.artifact_download(WS, release_id).await.is_err());
    client
        .execute(
            "UPDATE grad_artifacts SET sha256=repeat('0',64) WHERE name='trained'",
            &[],
        )
        .await
        .unwrap();
    assert!(cloud.artifact_download(WS, "trained").await.is_err());
    db.cleanup().await;
}

#[tokio::test]
async fn device_and_registered_imports_check_the_repacked_model_size() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let cloud = db
        .store
        .clone()
        .with_encrypted_model_writes(Arc::new(Memory::default()))
        .unwrap();
    // Model an oversized archive with a small or oversized importer output.
    let input = "a".repeat(64);
    let stage = format!("uploads/{}/{input}", crate::workspace_key(WS));
    let large = 64 * 1024 * 1024 + 1;
    for (name, oversized) in [
        ("device", false),
        ("oversized", true),
        ("registered", false),
        ("registered-large", true),
        ("registered-rejected", false),
        ("device-rejected", false),
        ("device-expired", false),
    ] {
        let run_id;
        if name.starts_with("registered") {
            let worker = cloud
                .register_worker(WS, "owner", "lab", "synthetic")
                .await
                .unwrap();
            let id = worker["id"].as_str().unwrap();
            cloud
                .push_records(WS, "train", &[json!({"prompt":"one"})], json!({}), None)
                .await
                .unwrap();
            let ds = cloud
                .dataset_records(WS, "train", None)
                .await
                .unwrap()
                .unwrap();
            let mut cfg = super::plan(name);
            cfg["assignment"] = json!(id);
            cfg["owner"] = json!("owner");
            cfg["price_per_million_tokens"] = json!(0.0);
            let run = cloud.create_run(WS, &ds, &cfg, None, None).await.unwrap();
            run_id = run["id"].as_str().unwrap().to_owned();
            let request = json!({"worker_id":id, "worker_key":format!("registered:{id}"),"attempt":1,"lease_seconds":120});
            cloud
                .claim_training(&cloud.worker_claim(&request).unwrap())
                .await
                .unwrap()
                .unwrap();
            let lease = cloud
                .training_lease(run["id"].as_str().unwrap(), &request)
                .await
                .unwrap();
            cloud
                .complete_private(&lease, &input, &stage, large)
                .await
                .unwrap();
        } else {
            let run = if name == "device-expired" {
                "run_312345678901234567890123"
            } else if name == "device-rejected" {
                "run_212345678901234567890123"
            } else if oversized {
                "run_112345678901234567890123"
            } else {
                "run_012345678901234567890123"
            };
            run_id = run.to_owned();
            let config = json!({
                "name": name, "recipe_kind": "sft", "model": "tiny", "adapter": {"kind":"lora"}
            });
            cloud
                .report_device(
                    WS,
                    crate::device::DeviceReport {
                        id: run,
                        identity: "owner",
                        project: None,
                        digest: "abc",
                        steps: 4,
                        offset: 0,
                        metrics: &[],
                        status: "completed",
                        config: &config,
                    },
                )
                .await
                .unwrap();
            cloud
                .save_device_model(WS, "owner", run, &input, &stage, large)
                .await
                .unwrap();
        }
        let data = b"synthetic repacked model";
        let sha = hash(data);
        let req = json!({"worker_id":"w","worker_key":"key","attempt":1,"status":"completed",
        "upload_id":sha,"manifest":{"format":"peft_lora","base_model":"tiny"}});
        let job = cloud.claim_import(&req).await.unwrap().unwrap();
        let job = job["id"].as_str().unwrap();
        if name == "device-expired" {
            db.store
                .client()
                .await
                .unwrap()
                .execute(
                    "UPDATE grad_jobs SET max_attempts=attempt, lease_expires_at=now() WHERE id=$1",
                    &[&job],
                )
                .await
                .unwrap();
            assert!(db.store.claim_import(&req).await.unwrap().is_none());
            let parent = db.store.run(WS, &run_id).await.unwrap().unwrap();
            assert_eq!(parent["status"], "completed");
            assert!(parent["artifact_id"].is_null());
            let message = parent["error"].as_str().unwrap();
            assert!(message.contains(job) && message.contains("lease expired"));
            continue;
        }
        if name.ends_with("-rejected") {
            // The default store also reports a failed repack to the completed run.
            let mut failed = req.clone();
            failed["status"] = json!("failed");
            failed["error_code"] = json!("invalid_artifact");
            failed["error"] = json!("synthetic worker detail");
            db.store.import_complete(job, &failed).await.unwrap();
            let parent = db.store.run(WS, &run_id).await.unwrap().unwrap();
            assert_eq!(parent["status"], "completed");
            assert!(parent["artifact_id"].is_null());
            let message = parent["error"].as_str().unwrap();
            assert!(message.contains(job) && !message.contains("synthetic worker detail"));
            continue;
        }
        let key = crate::queue::job_blob(WS, job, 1, &sha);
        cloud
            .objects()
            .unwrap()
            .put(&key, data.to_vec())
            .await
            .unwrap();
        if oversized {
            std::fs::OpenOptions::new()
                .write(true)
                .open(db.blobs.path().join(&key))
                .unwrap()
                .set_len(64 * 1024 * 1024 + 1)
                .unwrap();
            let result = cloud.import_complete(job, &req).await.unwrap();
            assert_eq!(result["status"], "failed");
            assert_eq!(result["artifact_import"]["error_code"], "invalid_artifact");
            assert!(result["artifact"].is_null());
            let parent = cloud.run(WS, &run_id).await.unwrap().unwrap();
            assert_eq!(parent["status"], "completed");
            assert!(parent["artifact_id"].is_null());
            let message = parent["error"].as_str().unwrap();
            assert!(message.contains(job) && message.contains("64 MiB"));
            continue;
        }
        cloud.import_complete(job, &req).await.unwrap();
        let parent = cloud.run(WS, &run_id).await.unwrap().unwrap();
        assert!(parent["artifact_id"].is_string());
        assert!(parent["error"].is_null());
        let (_, source) = cloud.artifact_download(WS, name).await.unwrap().unwrap();
        assert!(matches!(source, ModelDownload::Verified(bytes) if bytes.as_ref() == data));
    }
    db.cleanup().await;
}

#[tokio::test]
async fn device_recovery_checks_ownership_and_imports_publish_separate_objects() {
    use crate::device::{DeviceCheckpoint, DeviceReport};
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let cloud = db
        .store
        .clone()
        .with_encrypted_model_writes(port.clone())
        .unwrap();
    let data = b"synthetic bundle";
    let sha = hash(data);
    let stage = format!("uploads/{WS}/{sha}");
    let objects = cloud.objects().unwrap();
    objects.put(&stage, data.to_vec()).await.unwrap();
    let id = "run_012345678901234567890123";
    cloud
        .report_device(
            WS,
            DeviceReport {
                id,
                identity: "owner",
                project: None,
                digest: "abc",
                steps: 4,
                offset: 0,
                metrics: &[],
                status: "running",
                config: &json!({"name":"flowers","recipe_kind":"sft","model":"tiny"}),
            },
        )
        .await
        .unwrap();
    let backup = || DeviceCheckpoint {
        execution_identity: "owner".into(),
        run_id: id.into(),
        step: 1,
        upload_id: sha.clone(),
    };
    // A missing file would fail HEAD. Saturation must reject a cloned
    // store before any lookup, without using another fixture's capacity.
    let full = cloud.staging_slots.try_acquire_many(4).unwrap();
    let missing = hash(b"not staged");
    let mut absent = backup();
    absent.upload_id = missing.clone();
    assert!(matches!(
        cloud
            .clone()
            .save_device_checkpoint(WS, absent, &format!("uploads/{WS}/{missing}"))
            .await,
        Err(StoreError::Unavailable)
    ));
    assert_eq!(staging_slots().available_permits(), 4);
    drop(full);
    // The shared staging endpoint accepts archives larger than a checkpoint.
    std::fs::OpenOptions::new()
        .write(true)
        .open(db.blobs.path().join(&stage))
        .unwrap()
        .set_len(64 * 1024 * 1024 + 1)
        .unwrap();
    assert!(matches!(
        cloud.save_device_checkpoint(WS, backup(), &stage).await,
        Err(StoreError::EncryptedModelTooLarge)
    ));
    objects.put(&stage, b"wrong bytes".to_vec()).await.unwrap();
    assert!(matches!(
        cloud.save_device_checkpoint(WS, backup(), &stage).await,
        Err(StoreError::InvalidModelUpload)
    ));
    objects.put(&stage, data.to_vec()).await.unwrap();
    let checkpoint = cloud
        .save_device_checkpoint(WS, backup(), &stage)
        .await
        .unwrap();
    assert_eq!(checkpoint["size_bytes"], data.len());
    let ckpt = checkpoint["id"].as_str().unwrap();
    // Completion pins the recovery point independently of a later retry.
    cloud
        .report_device(
            WS,
            DeviceReport {
                id,
                identity: "owner",
                project: None,
                digest: "abc",
                steps: 4,
                offset: 0,
                metrics: &[],
                status: "completed",
                config: &json!({"name":"flowers","recipe_kind":"sft","model":"tiny"}),
            },
        )
        .await
        .unwrap();
    cloud.db().await.unwrap().query_one(
        "SELECT FROM grad_artifacts WHERE id=$1 AND final AND expires_at IS NULL AND device_pin_expires_at IS NOT NULL",
        &[&ckpt],
    ).await.unwrap();
    objects.delete(&stage).await.unwrap();
    let mut held = Vec::new();
    for _ in 1..cloud.pool.status().max_size {
        held.push(cloud.db().await.unwrap());
    }
    let retry = cloud
        .save_device_checkpoint(WS, backup(), &stage)
        .await
        .unwrap();
    drop(held);
    assert_eq!(retry["id"], ckpt);
    assert!(cloud.device_checkpoint(WS, "other", ckpt).await.is_err());
    assert!(db.store.device_checkpoint(WS, "owner", ckpt).await.is_err());
    assert!(cloud.promote_checkpoint(WS, ckpt, None).await.is_err());
    let (_, source) = cloud.device_checkpoint(WS, "owner", ckpt).await.unwrap();
    assert!(matches!(source, ModelDownload::Verified(bytes) if bytes.as_ref() == data));
    assert!(objects
        .head(&crate::queue::job_blob(WS, id, 1, &sha))
        .await
        .is_err());

    let payload = json!({"artifact":{"name":"imported","base_model":"tiny","format":"peft_lora",
        "source":{"kind":"upload","upload_id":sha}}});
    cloud.queue_import(WS, &payload, None).await.unwrap();
    let req = json!({"worker_id":"w","worker_key":"key","attempt":1,"status":"completed",
        "upload_id":sha,"manifest":{"format":"peft_lora","base_model":"tiny"}});
    let job = cloud.claim_import(&req).await.unwrap().unwrap();
    let job = job["id"].as_str().unwrap();
    let upload = crate::queue::job_blob(WS, job, 1, &sha);
    objects.put(&upload, data.to_vec()).await.unwrap();
    cloud.import_complete(job, &req).await.unwrap();
    let (_, source) = cloud
        .artifact_download(WS, "imported")
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(source, ModelDownload::Verified(bytes) if bytes.as_ref() == data));
    assert!(objects
        .head(&format!("artifacts/{WS}/{sha}"))
        .await
        .is_err());
    assert_eq!(port.stored.lock().unwrap().len(), 2);
    db.cleanup().await;
}

#[tokio::test]
async fn trainer_state_and_exports_use_different_objects_for_the_same_upload() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let cloud = db
        .store
        .clone()
        .with_encrypted_model_writes(port.clone())
        .unwrap();
    let client = cloud.client().await.unwrap();
    client.execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,created_at,updated_at,attempt,worker_id,worker_key,lease_expires_at)
        VALUES ('trainer',$1,'trainer','running',3,now(),now(),1,'w','key',now()+interval '60 seconds')", &[&WS]).await.unwrap();
    client.batch_execute("INSERT INTO grad_trainers(id,name,model,adapter,max_cost_usd,idle_timeout_s,max_seq_len,price_per_million_tokens,next_seq)
        VALUES ('trainer','exported','tiny','{}',1,60,128,0,1);
        INSERT INTO grad_trainer_ops(trainer_id,seq,id,type,status,attempt,request_hash,created_at)
        VALUES ('trainer',1,'op','export','running',1,'abc',now())").await.unwrap();
    let data = b"synthetic";
    let sha = hash(data);
    let req = json!({"worker_id":"w","worker_key":"key","attempt":1,"step":1,
        "seq":0,"reason":"autosave","upload_id":sha,"status":"done"});
    let stage = crate::queue::job_blob(WS, "trainer", 1, &sha);
    cloud
        .objects()
        .unwrap()
        .put(&stage, data.to_vec())
        .await
        .unwrap();
    cloud
        .objects()
        .unwrap()
        .put(&stage, b"wrong".to_vec())
        .await
        .unwrap();
    assert!(matches!(
        cloud.save_trainer_state("trainer", &req).await,
        Err(StoreError::InvalidModelUpload)
    ));
    cloud
        .objects()
        .unwrap()
        .put(&stage, data.to_vec())
        .await
        .unwrap();
    let first = cloud.save_trainer_state("trainer", &req).await.unwrap();
    {
        let mut connection = cloud.db().await.unwrap();
        let tx = connection.transaction().await.unwrap();
        assert!(crate::purge::eligible(&tx, &stage).await.unwrap());
        assert!(tx
            .query_one(include_str!("../referenced.sql"), &[&stage])
            .await
            .unwrap()
            .get::<_, bool>(0));
    }
    client.execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,created_at,updated_at,attempt,worker_id,worker_key,lease_expires_at)
        VALUES ('expired',$1,'trainer','running',3,now(),now(),1,'other','other',now()-interval '1 second')", &[&WS]).await.unwrap();
    client.batch_execute("INSERT INTO grad_trainers(id,name,model,adapter,max_cost_usd,idle_timeout_s,max_seq_len,price_per_million_tokens,next_seq)
        VALUES ('expired','lost','tiny','{}',1,60,128,0,1)").await.unwrap();
    assert!(cloud
        .claim_trainer(&cloud.worker_claim(&req).unwrap())
        .await
        .unwrap()
        .is_none());
    client
        .query_one(
            "SELECT FROM grad_jobs WHERE id='expired' AND status='failed'",
            &[],
        )
        .await
        .unwrap();
    client
        .query_one(
            "SELECT FROM grad_jobs WHERE id='trainer' AND status='running'
        AND lease_expires_at<now()+interval '90 seconds'",
            &[],
        )
        .await
        .unwrap();
    let replay = cloud.save_trainer_state("trainer", &req).await.unwrap();
    assert_eq!(first["checkpoint_id"], replay["checkpoint_id"]);
    // Repacking the same state can produce a different archive at the same sequence.
    let mut repacked = req.clone();
    repacked["upload_id"] = json!(hash(b"rebundled state"));
    repacked["reason"] = json!("park");
    assert_eq!(
        cloud
            .save_trainer_state("trainer", &repacked)
            .await
            .unwrap(),
        first
    );
    repacked["reason"] = json!("close");
    assert!(matches!(
        cloud.save_trainer_state("trainer", &repacked).await,
        Err(StoreError::Conflict)
    ));
    assert_eq!(port.stored.lock().unwrap().len(), 1);
    client
        .query_one(
            "SELECT FROM grad_artifacts WHERE id=$1 AND sha256=$2",
            &[&first["checkpoint_id"].as_str().unwrap(), &sha],
        )
        .await
        .unwrap();
    cloud
        .trainer_result("trainer", Some(1), None, &req)
        .await
        .unwrap();
    {
        let mut connection = cloud.db().await.unwrap();
        let tx = connection.transaction().await.unwrap();
        // An expired export alone is not evidence for purging a staged upload.
        tx.execute(
            "UPDATE grad_artifacts SET expired_at=now() WHERE kind='release'",
            &[],
        )
        .await
        .unwrap();
        // Isolate the export from the save of the same bytes.
        tx.execute(
            "UPDATE grad_artifacts SET trainer_id=NULL WHERE kind='checkpoint'",
            &[],
        )
        .await
        .unwrap();
        assert!(!crate::purge::eligible(&tx, &stage).await.unwrap());
        tx.execute(
            "UPDATE grad_artifacts SET expired_at=NULL WHERE kind='release'",
            &[],
        )
        .await
        .unwrap();
        assert!(crate::purge::eligible(&tx, &stage).await.unwrap());
        for other in [
            stage.replace(WS, "11111111-2222-4333-8444-555555555556"),
            stage.replace("/trainer/", "/expired/"),
            stage.replace("/1/", "/2/"),
            stage.replace(&sha, &hash(b"unpublished")),
        ] {
            assert!(!crate::purge::eligible(&tx, &other).await.unwrap());
        }
        tx.execute(
            "UPDATE grad_artifacts SET storage_key=$1 WHERE kind='checkpoint'",
            &[&stage],
        )
        .await
        .unwrap();
        assert!(!crate::purge::eligible(&tx, &stage).await.unwrap());
        tx.rollback().await.unwrap();
    }
    let (_, source) = cloud
        .artifact_download(WS, "exported")
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(source, ModelDownload::Verified(bytes) if bytes.as_ref() == data));
    assert_eq!(
        port.stored.lock().unwrap()[0].0.kind,
        ObjectKind::Checkpoint
    );
    assert_eq!(
        cloud
            .trainer_result("trainer", Some(1), None, &req)
            .await
            .unwrap()["accepted"],
        false
    );
    client
        .batch_execute(
            "UPDATE grad_trainers SET next_seq=2 WHERE id='trainer';
        INSERT INTO grad_trainer_ops(trainer_id,seq,id,type,status,attempt,request_hash,created_at)
        VALUES ('trainer',2,'big','export','running',1,'abc',now())",
        )
        .await
        .unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(db.blobs.path().join(&stage))
        .unwrap()
        .set_len(64 * 1024 * 1024 + 1)
        .unwrap();
    cloud
        .trainer_result("trainer", Some(2), None, &req)
        .await
        .unwrap();
    client.query_one("SELECT FROM grad_trainer_ops WHERE id='big' AND status='failed' AND error->>'code'='encrypted_model_too_large'",&[]).await.unwrap();
    client.execute("UPDATE grad_artifacts SET expires_at=now() WHERE trainer_id='trainer' AND kind='checkpoint'", &[]).await.unwrap();
    assert!(matches!(
        cloud.save_trainer_state("trainer", &req).await,
        Err(StoreError::CheckpointExpired)
    ));
    assert_eq!(port.stored.lock().unwrap()[1].0.kind, ObjectKind::Artifact);
    assert_eq!(port.stored.lock().unwrap().len(), 2);
    assert!(client
        .query(
            "SELECT FROM grad_content_cleanup WHERE starts_with(key, '/encrypted/pending/')",
            &[]
        )
        .await
        .unwrap()
        .is_empty());
    db.cleanup().await;
}

#[tokio::test]
async fn trainer_close_replaces_an_expired_save_without_reviving_it() {
    check_trainer_close(true).await;
}

#[tokio::test]
async fn trainer_close_keeps_a_repacked_live_save_permanent() {
    check_trainer_close(false).await;
}

async fn check_trainer_close(expired: bool) {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let cloud = db
        .store
        .clone()
        .with_encrypted_model_writes(port.clone())
        .unwrap();
    let client = cloud.client().await.unwrap();
    client.execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,created_at,updated_at,attempt,worker_id,worker_key,lease_expires_at)
        VALUES ('trainer',$1,'trainer','running',3,now(),now(),1,'w','key',now()+interval '60 seconds')", &[&WS]).await.unwrap();
    client.batch_execute("INSERT INTO grad_trainers(id,name,model,adapter,max_cost_usd,idle_timeout_s,max_seq_len,price_per_million_tokens,next_seq,applied_seq)
        VALUES ('trainer','close','tiny','{}',1,600,128,0,1,1)").await.unwrap();
    let data = b"synthetic state";
    let sha = hash(data);
    let req = json!({"worker_id":"w","worker_key":"key","attempt":1,"step":1,
        "seq":1,"reason":"save_state","ttl_s":300,"upload_id":sha,
        "name":"named save","metadata":{"epoch":1}});
    let stage = crate::queue::job_blob(WS, "trainer", 1, &sha);
    cloud
        .objects()
        .unwrap()
        .put(&stage, data.to_vec())
        .await
        .unwrap();
    let first = cloud.save_trainer_state("trainer", &req).await.unwrap();
    let old = first["checkpoint_id"].as_str().unwrap();
    assert!(!first["expires_at"].is_null());
    let original_key: String = client
        .query_one(
            "SELECT storage_key FROM grad_artifacts WHERE id=$1",
            &[&old],
        )
        .await
        .unwrap()
        .get(0);
    if expired {
        client
            .execute(
                "UPDATE grad_artifacts SET expires_at=now() WHERE id=$1",
                &[&old],
            )
            .await
            .unwrap();
        assert!(matches!(
            cloud.save_trainer_state("trainer", &req).await,
            Err(StoreError::CheckpointExpired)
        ));
    }
    client
        .execute(
            "UPDATE grad_trainers SET close_seq=next_seq WHERE id='trainer'",
            &[],
        )
        .await
        .unwrap();
    let mut close = req.clone();
    close["reason"] = json!("close");
    let final_data = b"synthetic close state";
    let final_sha = hash(final_data);
    let final_stage = crate::queue::job_blob(WS, "trainer", 1, &final_sha);
    cloud
        .objects()
        .unwrap()
        .put(&final_stage, final_data.to_vec())
        .await
        .unwrap();
    close["upload_id"] = json!(final_sha);
    close.as_object_mut().unwrap().remove("metadata");
    close.as_object_mut().unwrap().remove("name");
    let last = cloud.save_trainer_state("trainer", &close).await.unwrap();
    assert!(last["expires_at"].is_null());
    assert_eq!(
        cloud.save_trainer_state("trainer", &close).await.unwrap(),
        last
    );
    let retry = cloud.save_trainer_state("trainer", &req).await;
    if expired {
        assert!(matches!(retry, Err(StoreError::CheckpointExpired)));
        assert_ne!(first["checkpoint_id"], last["checkpoint_id"]);
        assert_eq!(port.stored.lock().unwrap().len(), 2);
        client.query_one("SELECT FROM grad_trainers t JOIN grad_artifacts a ON a.id=t.state_checkpoint_id
         JOIN grad_artifacts old ON old.id=$1 WHERE t.id='trainer' AND old.expires_at<=now()
         AND a.id=$2 AND a.trainer_seq=1 AND a.expires_at IS NULL AND a.storage_key<>old.storage_key",
         &[&old,&last["checkpoint_id"].as_str().unwrap()]).await.unwrap();
    } else {
        assert_eq!(retry.unwrap(), last);
        assert_eq!(last["checkpoint_id"], first["checkpoint_id"]);
        assert_eq!(last["name"], "named save");
        assert_eq!(last["metadata"], json!({"epoch":1}));
        assert_eq!(port.stored.lock().unwrap().len(), 1);
        client
            .query_one(
                "SELECT FROM grad_artifacts WHERE id=$1 AND sha256=$2
            AND storage_key=$3 AND expires_at IS NULL AND expired_at IS NULL",
                &[&old, &sha, &original_key],
            )
            .await
            .unwrap();
    }
    close["status"] = json!("completed");
    cloud.trainer_complete("trainer", &close).await.unwrap();
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn checkpoint_staging_releases_the_job_lock_and_rechecks_the_lease() {
    use tokio::{
        sync::Notify,
        time::{timeout, Duration},
    };

    #[derive(Default)]
    struct PausedUpload {
        started: Notify,
        resume: Notify,
    }
    impl WorkspaceObjects for PausedUpload {
        fn put<'a>(
            &'a self,
            _: &'a WorkspaceObject,
            _: Vec<u8>,
        ) -> BoxFuture<'a, Result<ObjectVersion, StoreError>> {
            Box::pin(async move {
                self.started.notify_one();
                self.resume.notified().await;
                Ok(ObjectVersion {
                    workspace_key_version: 1,
                    version_id: "staged".into(),
                })
            })
        }
        fn get<'a>(
            &'a self,
            _: &'a WorkspaceObject,
            _: &'a ObjectVersion,
        ) -> BoxFuture<'a, Result<Vec<u8>, StoreError>> {
            panic!("checkpoint registration must not read the encrypted object")
        }
    }

    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(PausedUpload::default());
    let store = db
        .store
        .clone()
        .with_encrypted_model_writes(port.clone())
        .unwrap();
    store
        .push_batch(
            WS,
            "train",
            &[json!({"prompt":"one"})],
            json!({}),
            (None, None),
        )
        .await
        .unwrap();
    let dataset = store
        .dataset_records(WS, "train", None)
        .await
        .unwrap()
        .unwrap();
    let run = store
        .create_run(WS, &dataset, &super::plan("training"), None, None)
        .await
        .unwrap();
    let id = run["id"].as_str().unwrap();
    let data = b"synthetic checkpoint";
    let size = data.len() as i64;
    let sha = hash(data);
    let req = json!({"worker_id":"w","worker_key":"key","lease_seconds":120,
        "attempt":1,"step":1,"upload_id":sha,"format":"peft_lora"});
    store
        .claim_training(&store.worker_claim(&req).unwrap())
        .await
        .unwrap()
        .unwrap();
    let lease = store.training_lease(id, &req).await.unwrap();
    let key = crate::queue::job_blob(WS, id, 1, &sha);
    let mut stale = req.clone();
    stale["worker_key"] = json!("stale");
    assert!(matches!(
        store.record_checkpoint(&lease, &stale, &key, size).await,
        Err(StoreError::Conflict)
    ));
    store
        .objects()
        .unwrap()
        .put(&key, data.to_vec())
        .await
        .unwrap();
    let client = store.client().await.unwrap();
    let revoke = async {
        port.started.notified().await;
        client
            .execute(
                "UPDATE grad_jobs SET lease_expires_at=now()-interval '1 second' WHERE id=$1",
                &[&id],
            )
            .await
            .unwrap();
        port.resume.notify_one();
    };
    let (result, ()) = timeout(Duration::from_secs(5), async {
        tokio::join!(store.record_checkpoint(&lease, &req, &key, size), revoke)
    })
    .await
    .expect("lease changes must not wait for storage");
    assert!(matches!(result, Err(StoreError::Conflict)));
    assert!(client
        .query("SELECT FROM grad_artifacts WHERE run_id=$1", &[&id])
        .await
        .unwrap()
        .is_empty());
    client
        .query_one(
            "SELECT FROM grad_content_cleanup WHERE starts_with(key, '/encrypted/pending/')",
            &[],
        )
        .await
        .unwrap();
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn oversized_training_and_import_results_are_terminal_without_publication() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let store = db
        .store
        .clone()
        .with_encrypted_model_writes(port.clone())
        .unwrap();
    let large = 64 * 1024 * 1024 + 1;
    db.store.check_model_upload_size(large).unwrap();
    assert!(matches!(
        store.check_model_upload_size(0),
        Err(StoreError::InvalidModelUpload)
    ));
    store.check_model_upload_size(large - 1).unwrap();
    assert!(matches!(
        store.check_model_upload_size(large),
        Err(StoreError::EncryptedModelTooLarge)
    ));
    store
        .push_batch(
            WS,
            "train",
            &[json!({"prompt":"one"})],
            json!({}),
            (None, None),
        )
        .await
        .unwrap();
    let ds = store
        .dataset_records(WS, "train", None)
        .await
        .unwrap()
        .unwrap();
    let run = store
        .create_run(WS, &ds, &super::plan("large"), None, None)
        .await
        .unwrap();
    let id = run["id"].as_str().unwrap();
    let sha = hash(b"synthetic");
    let req =
        json!({"worker_id":"w","worker_key":"k","attempt":1,"status":"completed","upload_id":sha});
    store
        .claim_training(&store.worker_claim(&req).unwrap())
        .await
        .unwrap()
        .unwrap();
    let lease = store.training_lease(id, &req).await.unwrap();
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(large).unwrap();
    store.complete(&lease, Ok(file.path())).await.unwrap();
    let result = store.run(WS, id).await.unwrap().unwrap();
    assert_eq!(result["status"], "failed");
    assert!(result["artifact_id"].is_null());
    for (balance, status, reason) in [
        (false, "stopped_budget", "Stopped at the training budget"),
        (true, "stopped_balance", "Insufficient workspace balance"),
    ] {
        let run = store
            .create_run(WS, &ds, &super::plan(status), None, None)
            .await
            .unwrap();
        let id = run["id"].as_str().unwrap();
        store
            .claim_training(&store.worker_claim(&req).unwrap())
            .await
            .unwrap()
            .unwrap();
        let lease = store.training_lease(id, &req).await.unwrap();
        store
            .stop_training(&lease, balance, Some(file.path()))
            .await
            .unwrap();
        let result = store.run(WS, id).await.unwrap().unwrap();
        assert_eq!(result["status"], status);
        assert!(result["error"].as_str().unwrap().starts_with(reason));
        assert!(result["artifact_id"].is_null());
    }
    let payload = json!({"artifact":{"name":"large","base_model":"tiny","format":"peft_lora",
        "source":{"kind":"upload","upload_id":sha}}});
    store.queue_import(WS, &payload, None).await.unwrap();
    let job = store.claim_import(&req).await.unwrap().unwrap();
    let job = job["id"].as_str().unwrap();
    let key = crate::queue::job_blob(WS, job, 1, &sha);
    store.objects().unwrap().put(&key, vec![1]).await.unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(db.blobs.path().join(&key))
        .unwrap()
        .set_len(large)
        .unwrap();
    let result = store.import_complete(job, &req).await.unwrap();
    assert_eq!(result["status"], "failed");
    assert!(result["artifact"].is_null());
    assert_eq!(result["artifact_import"]["error_code"], "invalid_artifact");
    let mut invalid = payload;
    invalid["artifact"]["name"] = json!("mismatch");
    store.queue_import(WS, &invalid, None).await.unwrap();
    let job = store.claim_import(&req).await.unwrap().unwrap();
    let job = job["id"].as_str().unwrap();
    let key = crate::queue::job_blob(WS, job, 1, &sha);
    store
        .objects()
        .unwrap()
        .put(&key, b"wrong bytes".to_vec())
        .await
        .unwrap();
    let result = store.import_complete(job, &req).await.unwrap();
    assert_eq!(result["status"], "failed");
    assert_eq!(result["artifact_import"]["error_code"], "invalid_artifact");
    assert!(result["artifact"].is_null());
    assert!(store.claim_import(&req).await.unwrap().is_none());
    assert!(port.stored.lock().unwrap().is_empty());
    db.cleanup().await;
}
