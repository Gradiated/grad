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
    let cloud = legacy.clone().with_workspace_objects(port.clone());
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
        Err(StoreError::Unsupported)
    ));
    objects.put(&stage, vec![0; data.len()]).await.unwrap();
    assert!(cloud
        .record_checkpoint(&lease, &req, &stage, size)
        .await
        .is_err());
    objects.put(&stage, data.clone()).await.unwrap();
    let failing = legacy.clone().with_workspace_objects(Arc::new(Memory {
        fail_write: true,
        ..Memory::default()
    }));
    assert!(failing
        .record_checkpoint(&lease, &req, &stage, size)
        .await
        .is_err());
    assert!(port.stored.lock().unwrap().is_empty());
    let checkpoint = cloud
        .record_checkpoint(&lease, &req, &stage, size)
        .await
        .unwrap();
    assert_eq!(
        checkpoint,
        cloud
            .record_checkpoint(&lease, &req, &stage, size)
            .await
            .unwrap()
    );
    let id = checkpoint["id"].as_str().unwrap();
    assert!(!checkpoint.to_string().contains("/encrypted/"));
    let client = cloud.client().await.unwrap();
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
    let old = legacy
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
async fn device_recovery_checks_ownership_and_imports_publish_separate_objects() {
    use crate::device::{DeviceCheckpoint, DeviceReport};
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let port = Arc::new(Memory::default());
    let cloud = db.store.clone().with_workspace_objects(port.clone());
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
    let checkpoint = cloud
        .save_device_checkpoint(
            WS,
            DeviceCheckpoint {
                execution_identity: "owner".into(),
                run_id: id.into(),
                step: 1,
                upload_id: sha.clone(),
            },
            &stage,
        )
        .await
        .unwrap();
    let ckpt = checkpoint["id"].as_str().unwrap();
    assert!(cloud.device_checkpoint(WS, "other", ckpt).await.is_err());
    assert!(db.store.device_checkpoint(WS, "owner", ckpt).await.is_err());
    assert!(cloud.promote_checkpoint(WS, ckpt, None).await.is_err());
    let (_, source) = cloud.device_checkpoint(WS, "owner", ckpt).await.unwrap();
    assert!(matches!(source, ModelDownload::Verified(bytes) if bytes == data));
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
    assert!(matches!(source, ModelDownload::Verified(bytes) if bytes == data));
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
    let cloud = db.store.clone().with_workspace_objects(port.clone());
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
    cloud.save_trainer_state("trainer", &req).await.unwrap();
    cloud
        .trainer_result("trainer", Some(1), None, &req)
        .await
        .unwrap();
    let (_, source) = cloud
        .artifact_download(WS, "exported")
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(source, ModelDownload::Verified(bytes) if bytes == data));
    assert_eq!(
        port.stored.lock().unwrap()[0].0.kind,
        ObjectKind::Checkpoint
    );
    assert_eq!(port.stored.lock().unwrap()[1].0.kind, ObjectKind::Artifact);
    db.cleanup().await;
}
