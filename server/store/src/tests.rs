//! Exercise the real SQL migrations and store against a disposable schema in
//! GRAD_TEST_DATABASE_URL. Keep ordinary builds independent of a running DB.
use flate2::{write::GzEncoder, Compression};
use serde_json::{json, Value};
use std::io::Write;
use tempfile::tempdir;
use url::Url;

use super::*;
mod resume;
mod workspace_objects;

struct Database {
    store: Store,
    admin: Store,
    schema: String,
    blobs: tempfile::TempDir,
}

impl Database {
    async fn new() -> Option<Self> {
        let url = std::env::var("GRAD_TEST_DATABASE_URL").ok()?;
        let admin = Store::connect(&url).await.unwrap();
        let schema = new_id("test");
        let mut url = Url::parse(&url).unwrap();
        url.query_pairs_mut()
            .append_pair("options", &format!("-csearch_path={schema}"));
        let blobs = tempdir().unwrap();
        let store = Store::connect(url.as_str())
            .await
            .unwrap()
            .with_job_policy(JobPolicy {
                max_attempts: 3,
                ..JobPolicy::default()
            })
            .with_blob_dir(blobs.path());
        admin
            .client()
            .await
            .unwrap()
            .batch_execute(&format!("CREATE SCHEMA {schema}"))
            .await
            .unwrap();
        // Never allow this test to migrate the default schema.
        let current: String = store
            .client()
            .await
            .unwrap()
            .query_one("SELECT current_schema()", &[])
            .await
            .unwrap()
            .get(0);
        assert_eq!(current, schema);
        Some(Self {
            store,
            admin,
            schema,
            blobs,
        })
    }

    async fn cleanup(self) {
        self.admin
            .client()
            .await
            .unwrap()
            .batch_execute(&format!("DROP SCHEMA {} CASCADE", self.schema))
            .await
            .unwrap();
    }
}

fn plan(name: &str) -> Value {
    json!({
        "estimated_steps": 1, "price_per_million_tokens": 2.0, "min_gpu_memory_gb": null,
        "resolved_config": {"name": name, "recipe_kind":"sft","model":"tiny",
            "max_seq_len": 300, "loggers":[{"integration_id":"hidden","name":"user-facing"}]},
        "warnings":["example warning"]
    })
}

#[tokio::test]
async fn stalled_transfer_burst_leaves_two_pool_slots_for_other_requests() {
    use tokio::time::{timeout, Duration};
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let capacity = s.pool.status().max_size;
    let mut warm = Vec::new();
    for _ in 0..capacity {
        warm.push(s.client().await.unwrap());
    }
    drop(warm);
    let mut admin = db.admin.client().await.unwrap();
    let lock = admin.transaction().await.unwrap();
    lock.batch_execute(&format!(
        "LOCK TABLE {}.grad_local_transfer_signers IN ACCESS EXCLUSIVE MODE",
        db.schema
    ))
    .await
    .unwrap();
    let other = s.clone();
    let key = [1; 32];
    let burst =
        futures_util::future::join_all((0..capacity * 2).map(|_| other.transfer_signer(&key)));
    let probe = async {
        let first = s.client().await.unwrap();
        let second = s.client().await.unwrap();
        first.simple_query("SELECT 1").await.unwrap();
        second.simple_query("SELECT 1").await.unwrap();
        (
            s.signer_slots.available_permits(),
            s.pool.status().available,
        )
    };
    // Poll all transfer callers first, then probe through the same pool.
    let outcome = tokio::select! {
        biased;
        _=burst=>None,
        result=timeout(Duration::from_millis(800),probe)=>result.ok(),
    };
    lock.rollback().await.unwrap();
    // Dropping the burst cancels its waiters. Let already started queries
    // finish before removing their schema.
    let drained = timeout(
        Duration::from_secs(5),
        s.signer_slots
            .clone()
            .acquire_many_owned((capacity - 2) as u32),
    )
    .await;
    db.cleanup().await;
    assert!(matches!(drained, Ok(Ok(_))));
    assert_eq!(outcome, Some((0, 0)));
}

#[tokio::test]
async fn cancelled_signer_lookup_releases_pool_capacity_while_locked() {
    use tokio::time::{timeout, Duration};
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    // Keep all but one permit checked out. Resizing a partially populated
    // deadpool does not remove permits for connections it has yet to open.
    let capacity = s.pool.status().max_size;
    let mut reserved = Vec::new();
    for _ in 1..capacity {
        reserved.push(s.client().await.unwrap());
    }
    let pid = || async {
        s.client()
            .await
            .unwrap()
            .query_one("SELECT pg_backend_pid()", &[])
            .await
            .unwrap()
            .get::<_, i32>(0)
    };
    let before = pid().await;
    let mut admin = db.admin.client().await.unwrap();
    let lock = admin.transaction().await.unwrap();
    lock.batch_execute(&format!(
        "LOCK TABLE {}.grad_local_transfer_signers IN ACCESS EXCLUSIVE MODE",
        db.schema
    ))
    .await
    .unwrap();
    let mut cancelled = 0;
    for _ in 0..10 {
        if timeout(Duration::from_millis(40), s.transfer_signer(&[1; 32]))
            .await
            .is_err()
        {
            cancelled += 1;
        }
    }
    let size = s.pool.status().size;
    let healthy = timeout(Duration::from_secs(2), s.health()).await;
    lock.rollback().await.unwrap();
    let after = pid().await;
    let error = s
        .register_transfer_signer(&[1; 31], 2000000000, &[2; 32])
        .await;
    let after_error = pid().await;
    db.cleanup().await;
    assert_eq!(cancelled, 10);
    assert_eq!(size, capacity);
    healthy
        .expect("unrelated query queued behind cancelled lookup")
        .unwrap();
    assert_eq!(before, after);
    assert!(error.is_err());
    assert_eq!(before, after_error);
}

#[tokio::test]
async fn signer_migration_upgrades_all_preview_schemas() {
    for (name, previous) in [
        (
            "0038_local_transfer_key.sql",
            "CREATE TABLE grad_local_transfer_key (
            singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
            material bytea NOT NULL CHECK (octet_length(material) = 32))",
        ),
        (
            "0038_local_transfers.sql",
            "CREATE TABLE grad_local_transfers (
            digest text PRIMARY KEY, grant_data jsonb NOT NULL, expires_at timestamptz NOT NULL);
            CREATE INDEX grad_local_transfers_expiry ON grad_local_transfers (expires_at)",
        ),
        ("0038_local_transfer_signers.sql", ""),
    ] {
        let Some(db) = Database::new().await else {
            return;
        };
        let s = &db.store;
        s.migrate().await.unwrap();
        let client = s.client().await.unwrap();
        client.batch_execute("DELETE FROM grad_schema_migrations WHERE version='0040'; ALTER TABLE grad_local_transfer_signers DROP COLUMN payload_key").await.unwrap();
        client
            .execute(
                "UPDATE grad_schema_migrations SET version='0038', name=$1 WHERE version='0039'",
                &[&name],
            )
            .await
            .unwrap();
        let until = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64
            + 900;
        if previous.is_empty() {
            client
                .execute(
                    "INSERT INTO grad_local_transfer_signers VALUES ($1,to_timestamp($2::bigint))",
                    &[&&[1u8; 32][..], &until],
                )
                .await
                .unwrap();
        } else {
            client
                .batch_execute("DROP TABLE grad_local_transfer_signers")
                .await
                .unwrap();
            client.batch_execute(previous).await.unwrap();
        }
        assert!(matches!(
            s.ready().await,
            Err(StoreError::PendingMigrations)
        ));
        assert_eq!(s.migrate().await.unwrap(), ["0039", "0040"]);
        s.ready().await.unwrap();
        assert_eq!(
            s.transfer_signer(&[1; 32])
                .await
                .unwrap()
                .is_some_and(|r| r.payload_key.is_none()),
            previous.is_empty()
        );
        assert!(client.query_one("SELECT to_regclass('grad_local_transfers') IS NULL AND to_regclass('grad_local_transfer_key') IS NULL",&[]).await.unwrap().get::<_,bool>(0));
        s.register_transfer_signer(&[2; 32], until, &[3; 32])
            .await
            .unwrap();
        assert!(s.transfer_signer(&[2; 32]).await.unwrap().is_some());
        assert!(s.migrate().await.unwrap().is_empty());
        drop(client);
        db.cleanup().await;
    }
}

#[tokio::test]
async fn migrations_are_serialized_and_repeatable() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    let pending = s.pending_migrations().await.unwrap();
    assert!(pending.len() >= 30);
    assert!(matches!(
        s.ready().await,
        Err(StoreError::PendingMigrations)
    ));
    let (a, b) = tokio::join!(s.migrate(), s.migrate());
    let mut ran = a.unwrap();
    ran.extend(b.unwrap());
    assert_eq!(ran, pending);
    assert!(s.migrate().await.unwrap().is_empty());
    s.ready().await.unwrap();
    s.client().await.unwrap().batch_execute(
        "INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,payload,created_at,updated_at)
            VALUES ('t','a','trainer','completed',1,'{}',now(),now());
        INSERT INTO grad_trainers(id,name,model,adapter,max_cost_usd,idle_timeout_s,max_seq_len,price_per_million_tokens)
            VALUES ('t','trainer','test','{}',1,60,512,1);"
    ).await.unwrap();
    let trainers = s.trainers("a", &RunQuery::default()).await.unwrap();
    assert_eq!(trainers["data"][0]["status"], "closed");
    assert_eq!(trainers["data"][0]["pending_ops"], 0);
    assert_eq!(
        s.trainers("b", &RunQuery::default()).await.unwrap()["data"],
        json!([])
    );
    db.cleanup().await;
}

#[tokio::test]
async fn online_index_name_collision_does_not_mark_migration_applied() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let client = s.client().await.unwrap();
    client
        .batch_execute(
            "DROP INDEX grad_jobs_dataset_fold_history_idx;
         DELETE FROM grad_schema_migrations WHERE version='0035';
         CREATE INDEX grad_jobs_dataset_fold_history_idx ON grad_datasets(id);",
        )
        .await
        .unwrap();
    assert!(
        matches!(s.migrate().await, Err(StoreError::Migration {code, ..}) if code == "index_name_conflict")
    );
    assert_eq!(s.pending_migrations().await.unwrap(), ["0035"]);
    client
        .batch_execute("DROP INDEX grad_jobs_dataset_fold_history_idx")
        .await
        .unwrap();
    assert_eq!(s.migrate().await.unwrap(), ["0035"]);
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn dataset_pinning_and_worker_fencing() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let ds = s.create_dataset("a", "test", &json!({})).await.unwrap();
    assert_eq!(ds["version"], 0);
    assert!(s.dataset("b", "test").await.unwrap().is_none());
    assert!(matches!(
        s.create_dataset("a", "test", &json!({})).await,
        Err(StoreError::Conflict)
    ));
    let rows = [json!({"id":"one","prompt":"abc"})];
    for _ in 0..2 {
        let updated = s
            .append_records("a", "test", &rows, Some("k1"))
            .await
            .unwrap();
        assert_eq!(updated["record_count"], 1);
    }
    let more = [json!({"id":"two","prompt":"xyz"})];
    assert!(matches!(
        s.append_records("a", "test", &more, Some("k1")).await,
        Err(StoreError::Conflict)
    ));
    s.append_records("a", "test", &more, None).await.unwrap();
    let pinned = s
        .dataset_records("a", "test", Some(1))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(pinned.records, rows);
    assert_eq!(
        s.dataset_records("a", "test", None)
            .await
            .unwrap()
            .unwrap()
            .records
            .len(),
        2
    );
    assert!(s
        .dataset_records("a", "test", Some(3))
        .await
        .unwrap()
        .is_none());
    let query = RunQuery::default();
    assert_eq!(
        s.datasets("a", &query).await.unwrap()["data"][0]["version"],
        2
    );

    let run = s
        .create_run("a", &pinned, &plan("one"), None, Some("create"))
        .await
        .unwrap();
    let id = run["id"].as_str().unwrap();
    let again = s
        .create_run("a", &pinned, &plan("one"), None, Some("create"))
        .await
        .unwrap();
    assert_eq!(again["id"], id);
    assert!(matches!(
        s.create_run("a", &pinned, &plan("two"), None, Some("create"))
            .await,
        Err(StoreError::Conflict)
    ));
    assert_eq!(run["phase"], "queued");
    assert_eq!(
        run["resolved_config"]["loggers"][0],
        json!({"name":"user-facing"})
    );
    assert!(run["resolved_config"].get("max_seq_len").is_none());
    assert!(s.run("b", id).await.unwrap().is_none());
    assert!(s.cancel_run("b", id).await.unwrap().is_none());
    assert_eq!(
        s.run_counts("a", Some("ONE")).await.unwrap()["by_status"]["queued"],
        1
    );
    assert_eq!(s.run_counts("b", None).await.unwrap()["total"], 0);

    let claim = s.claim_run("worker").await.unwrap().unwrap();
    assert_eq!(claim.records, rows);
    assert!(s.claim_run("other").await.unwrap().is_none());
    assert!(s.heartbeat(&claim).await.unwrap());
    let metric = json!({"step":1,"tokens":1000,"timestamp":"2026-01-02T03:04:05.001Z","loss":2});
    for _ in 0..2 {
        s.metric(&claim, &metric).await.unwrap();
    }
    let metrics = s
        .run_metrics("a", id, None, 10, None)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(metrics["data"].as_array().unwrap().len(), 1);
    s.metric(&claim, &json!({"step":2,"eval_loss":0.5}))
        .await
        .unwrap();
    s.metric(&claim, &json!({"step":3,"loss":1.0}))
        .await
        .unwrap();
    let curve = s
        .metric_curve("a", id, None, 1, None)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(curve["data"].as_array().unwrap().len(), 2);
    assert_eq!(curve["data"][0]["step"], 2);
    assert_eq!(curve["data"][1]["step"], 3);
    assert!(curve["next_cursor"].is_null());
    let status = s.run("a", id).await.unwrap().unwrap();
    assert_eq!(status["cost_usd"], 0.002);
    assert_eq!(status["phase"], "training");
    let cancelled = s.cancel_run("a", id).await.unwrap().unwrap();
    assert_eq!(cancelled["status"], "cancelled");
    assert!(!s.heartbeat(&claim).await.unwrap());
    assert!(matches!(
        s.metric(&claim, &metric).await,
        Err(StoreError::Conflict)
    ));
    assert!(matches!(
        s.complete(&claim, Err("bad")).await,
        Err(StoreError::Conflict)
    ));
    let first = s.run_events("a", id, None, 1).await.unwrap().unwrap();
    let rest = s
        .run_events("a", id, first["next_cursor"].as_str(), 100)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        rest["data"].as_array().unwrap().last().unwrap()["type"],
        "completed"
    );
    assert!(s.run_events("b", id, None, 1).await.unwrap().is_none());
    db.cleanup().await;
}

fn bundle(id: &str) -> Vec<u8> {
    let encoder = GzEncoder::new(Vec::new(), Compression::fast());
    let mut tar = tar::Builder::new(encoder);
    for (name, value) in [
        (
            "manifest.json",
            json!({"provenance":{"source":"run","run_id":id},"format":"peft_lora"}),
        ),
        ("eval_report.json", json!({"score":0.95})),
    ] {
        let bytes = value.to_string();
        let mut header = tar::Header::new_gnu();
        header.set_size(bytes.len() as u64);
        header.set_cksum();
        tar.append_data(&mut header, name, bytes.as_bytes())
            .unwrap();
    }
    tar.into_inner().unwrap().finish().unwrap()
}

#[tokio::test]
async fn import_retry_keys_are_shared_with_artifacts_even_after_deduplication() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let upload = json!({"dataset":"tiny","source":{"kind":"upload","sha256":"a".repeat(64)}});
    let artifact =
        json!({"artifact":{"name":"model","source":{"kind":"hf","repo":"example/model"}}});
    let (job, _) = s
        .import_dataset("a", upload.clone(), Some("original"), None)
        .await
        .unwrap();
    let (alias, replayed) = s
        .import_dataset("a", upload.clone(), Some("alias"), None)
        .await
        .unwrap();
    assert!(!replayed);
    assert_eq!(job["id"], alias["id"]);
    let mut changed = upload.clone();
    changed["dataset_metadata"] = json!({"origin":"other"});
    assert!(matches!(
        s.import_dataset("a", changed, Some("new"), None).await,
        Err(StoreError::DatasetBusy)
    ));
    let (_, replayed) = s
        .import_dataset("a", upload.clone(), Some("new"), None)
        .await
        .unwrap();
    assert!(!replayed);
    for key in ["original", "alias"] {
        assert!(matches!(
            s.queue_import("a", &artifact, Some(key)).await,
            Err(StoreError::IdempotencyReused)
        ));
    }
    let other = s.queue_import("b", &artifact, Some("alias")).await.unwrap();
    assert_eq!(
        s.queue_import("b", &artifact, Some("alias")).await.unwrap()["id"],
        other["id"]
    );
    assert!(matches!(
        s.import_dataset("b", upload, Some("alias"), None).await,
        Err(StoreError::IdempotencyReused)
    ));
    db.cleanup().await;
}

#[tokio::test]
async fn duplicate_inline_rows_wait_only_for_the_matching_version() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let rows = [
        json!({"id":"one","prompt":"existing"}),
        json!({"id":"two","prompt":"pending"}),
    ];
    for row in &rows {
        s.push_records("a", "tiny", std::slice::from_ref(row), json!({}), None)
            .await
            .unwrap();
    }
    // Version 1 is readable, version 2 is awaiting publication, and a
    // different import takes the head while the inline import is in flight.
    s.client().await.unwrap().batch_execute(
        "UPDATE grad_dataset_versions SET state='pending',ready_at=NULL,record_count=NULL WHERE version=2;
         UPDATE grad_datasets SET ready_version=1,record_count=1 WHERE name='tiny';"
    ).await.unwrap();
    let later = json!({"id":"three","prompt":"later"});
    let head = json!({"dataset":"tiny","source":{"kind":"upload","sha256":"c".repeat(64)},
        "dataset_metadata":{"pending_only":false,"third_only":true}});
    s.import_dataset("a", head, None, Some(std::slice::from_ref(&later)))
        .await
        .unwrap();
    let mut payload = json!({"dataset":"tiny","source":{"kind":"upload","sha256":"a".repeat(64)},"dataset_metadata":{"origin":"local"}});
    let (job, _) = s
        .import_dataset("a", payload.clone(), Some("retry"), Some(&rows[..1]))
        .await
        .unwrap();
    assert_eq!(job["status"], "completed");
    assert!(job["dataset_version"].is_null());
    let pending = json!({"dataset":"tiny","source":{"kind":"upload","sha256":"b".repeat(64)},"dataset_metadata":{"origin":"second","pending_only":true,"tag":"pending"}});
    let (job, _) = s
        .import_dataset("a", pending.clone(), Some("second"), Some(&rows[1..]))
        .await
        .unwrap();
    assert_eq!(job["status"], "running");
    assert_eq!(
        s.dataset("a", "tiny").await.unwrap().unwrap()["metadata"]["origin"],
        "local"
    );
    // A newer edit to the published upload wins over the staged fields.
    payload["dataset_metadata"]["origin"] = json!("latest");
    s.import_dataset("a", payload, Some("edit"), Some(&rows[..1]))
        .await
        .unwrap();
    let pushed = s
        .push_records("a", "tiny", &rows[..1], json!({"tag":"push"}), None)
        .await
        .unwrap();
    assert_eq!(pushed["metadata"], json!({"origin":"latest","tag":"push"}));
    assert_eq!(fold_as_worker(s, &rows, 2).await["status"], "completed");
    let (done, replayed) = s
        .import_dataset("a", pending, Some("second"), Some(&rows[1..]))
        .await
        .unwrap();
    assert!(replayed);
    assert_eq!(done["id"], job["id"]);
    assert_eq!(done["status"], "completed");
    assert_eq!(done["dataset_version"], 2);
    assert_eq!(
        s.dataset("a", "tiny").await.unwrap().unwrap()["metadata"],
        json!({"origin":"latest","tag":"push","pending_only":true})
    );
    // The edit to version 2 arrived after version 3 was staged. Only the
    // unrelated fields from version 3 should be added when it publishes.
    let all = [rows[0].clone(), rows[1].clone(), later];
    assert_eq!(fold_as_worker(s, &all, 3).await["status"], "completed");
    assert_eq!(
        s.dataset("a", "tiny").await.unwrap().unwrap()["metadata"],
        json!({"origin":"latest","tag":"push","pending_only":true,"third_only":true})
    );
    db.cleanup().await;
}

#[tokio::test]
async fn successful_publication_and_workspace_scoping() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let dataset = s.create_dataset("a", "test", &json!({})).await.unwrap();
    let payload = json!({"dataset":"test","dataset_id":dataset["id"],"source":{"kind":"upload","sha256":"a"}});
    let (import, replayed) = s
        .import_dataset("a", payload, None, Some(&[json!({"prompt":"abc"})]))
        .await
        .unwrap();
    assert!(!replayed);
    let id = import["id"].as_str().unwrap();
    assert_eq!(
        s.import_record("a", id, false).await.unwrap(),
        Some(import.clone())
    );
    assert!(s.import_record("b", id, false).await.unwrap().is_none());
    let ds = s.dataset_records("a", "test", None).await.unwrap().unwrap();
    let mut run_ids = Vec::new();
    for _ in 0..3 {
        let run = s
            .create_run("a", &ds, &plan("alpha"), None, None)
            .await
            .unwrap();
        run_ids.push(run["id"].as_str().unwrap().to_string());
    }
    let mut page = RunQuery {
        limit: 1,
        q: Some("alp".into()),
        status: vec!["queued".into()],
        ..RunQuery::default()
    };
    for id in run_ids.iter().rev() {
        let response = s.runs("a", &page).await.unwrap();
        assert_eq!(&response["data"][0]["id"], id);
        page.cursor = response["next_cursor"].as_str().map(String::from);
    }
    assert!(page.cursor.is_none());
    let claim = s.claim_run("w").await.unwrap().unwrap();
    let mut path = tempfile::NamedTempFile::new_in(db.blobs.path()).unwrap();
    let content = bundle(&claim.id);
    path.write_all(&content).unwrap();
    s.complete(&claim, Ok(path.path())).await.unwrap();
    let artifact = s.artifact("a", "alpha@latest").await.unwrap().unwrap();
    let id = artifact["id"].as_str().unwrap();
    assert_eq!(artifact["eval_report"]["score"], 0.95);
    let status = s.run("a", &claim.id).await.unwrap().unwrap();
    assert_eq!(status["status"], "completed");
    assert_eq!(status["artifact_id"], id);
    assert_eq!(
        s.artifacts("a", &RunQuery::default()).await.unwrap()["data"][0],
        artifact
    );
    assert_eq!(
        s.artifacts_named("a", &RunQuery::default(), Some("alp"))
            .await
            .unwrap()["data"],
        json!([])
    );
    assert_eq!(
        s.artifacts_named("a", &RunQuery::default(), Some("alpha"))
            .await
            .unwrap()["data"][0],
        artifact
    );
    let saved = s.artifact_path("a", id).await.unwrap().unwrap();
    assert_eq!(std::fs::read(saved).unwrap(), content);
    assert!(s.artifact_path("b", id).await.unwrap().is_none());
    assert!(matches!(
        s.cancel_run("a", &claim.id).await,
        Err(StoreError::Conflict)
    ));

    let claim = s.claim_run("w").await.unwrap().unwrap();
    s.stop_budget(&claim).await.unwrap();
    assert_eq!(
        s.run("a", &claim.id).await.unwrap().unwrap()["status"],
        "stopped_budget"
    );
    let last = s.claim_run("w").await.unwrap().unwrap();
    s.client()
        .await
        .unwrap()
        .execute(
            "UPDATE grad_jobs SET lease_expires_at=now() WHERE id=$1",
            &[&last.id],
        )
        .await
        .unwrap();
    let next = s.claim_run("w2").await.unwrap().unwrap();
    assert_eq!(next.attempt, 2);
    assert!(!s.heartbeat(&last).await.unwrap());
    s.complete(&next, Err("training failed")).await.unwrap();
    assert_eq!(
        s.run("a", &next.id).await.unwrap().unwrap()["error"],
        "training failed"
    );
    db.cleanup().await;
}

#[tokio::test]
async fn keys_respect_revocation() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let client = s.client().await.unwrap();
    client.execute("INSERT INTO grad_api_keys(id, workspace_id, name, prefix, key_hash, scopes, created_at)
        VALUES ('key','a','display','grad','digest','[\"runs:read\"]',now())", &[]).await.unwrap();
    let key = s.key_by_hash("digest").await.unwrap().unwrap();
    client.execute("INSERT INTO grad_api_keys(id,workspace_id,name,prefix,key_hash,scopes,created_at)
        SELECT 'other',workspace_id,name,prefix,'other-digest',scopes,now() FROM grad_api_keys WHERE id='key'", &[]).await.unwrap();
    let other = s.key_by_hash("other-digest").await.unwrap().unwrap();
    assert_eq!(key.name, other.name);
    assert_ne!(key.id, other.id);
    assert_eq!(key.workspace_id, "a");
    assert_eq!(key.scopes, vec!["runs:read"]);
    client
        .execute("UPDATE grad_api_keys SET revoked_at=now()", &[])
        .await
        .unwrap();
    assert!(s.key_by_hash("digest").await.unwrap().is_none());
    db.cleanup().await;
}

#[tokio::test]
async fn retries_respect_budget_and_only_committed_blobs_are_published() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    s.create_dataset("a", "data", &json!({})).await.unwrap();
    s.append_records("a", "data", &[json!({"prompt":"one"})], Some("k"))
        .await
        .unwrap();
    assert!(matches!(
        s.append_records("a", "data", &[json!({"prompt":"two"})], Some("k"))
            .await,
        Err(StoreError::Conflict)
    ));
    let ds = s.dataset_records("a", "data", None).await.unwrap().unwrap();
    let client = s.client().await.unwrap();
    let expire = async |id: &str| {
        client
            .execute(
                "UPDATE grad_jobs SET lease_expires_at = now() WHERE id=$1",
                &[&id],
            )
            .await
            .unwrap();
    };
    s.create_run("a", &ds, &plan("limited"), Some(0.004), None)
        .await
        .unwrap();
    let claim = s.claim_run("first").await.unwrap().unwrap();
    let metric = json!({"step":1,"tokens":1000});
    s.metric(&claim, &metric).await.unwrap();
    expire(&claim.id).await;
    assert!(!s.heartbeat(&claim).await.unwrap());
    let retry = s.claim_run("second").await.unwrap().unwrap();
    assert_eq!(retry.max_cost_usd, Some(0.002));
    assert_eq!(
        s.run("a", &claim.id).await.unwrap().unwrap()["last_interruption"]["step"],
        1
    );
    let mut stale = tempfile::NamedTempFile::new().unwrap();
    stale.write_all(&bundle(&claim.id)).unwrap();
    assert!(matches!(
        s.complete(&claim, Ok(stale.path())).await,
        Err(StoreError::Conflict)
    ));
    s.metric(&retry, &metric).await.unwrap();
    expire(&claim.id).await;
    assert!(s.claim_run("third").await.unwrap().is_none());
    let run = s.run("a", &claim.id).await.unwrap().unwrap();
    assert_eq!(run["status"], "stopped_budget");
    assert_eq!(run["cost_usd"], 0.004);

    s.create_run("a", &ds, &plan("invalid"), None, None)
        .await
        .unwrap();
    let claim = s.claim_run("fourth").await.unwrap().unwrap();
    // A readable bundle from a different run still has invalid provenance.
    assert!(matches!(
        s.complete(&claim, Ok(stale.path())).await,
        Err(StoreError::InvalidRecord)
    ));
    assert_eq!(
        s.run("a", &claim.id).await.unwrap().unwrap()["status"],
        "failed"
    );
    let dir = db.blobs.path().join(blobs::hash("a"));
    assert_eq!(std::fs::read_dir(dir).unwrap().count(), 1);
    db.cleanup().await;
}

#[tokio::test]
async fn dashboard_pages_filter_status_and_redact_internal_fields() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let client = s.client().await.unwrap();
    client.batch_execute(
        r#"INSERT INTO grad_datasets(id,workspace_id,name,metadata,created_at,updated_at)
                VALUES ('ds','a','demo','{}',now(),now());
            INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,payload,created_at,updated_at) VALUES
                ('eval','a','eval','awaiting_scores',1,'{}',now(),now()),
                ('run','a','train','completed',1,'{}',now(),now()),
                ('imp','a','import','queued',1,'{"dataset":"demo","source":{"kind":"upload","integration_id":"hidden","manifest":{"verified":"hidden"}},"sync":{"checkpoint":"hidden"}}',now(),now());
            INSERT INTO grad_runs(id,name,dataset_id,dataset_name,dataset_version,recipe_kind,resolved_config,price_per_million_tokens,total_steps)
                VALUES ('run','test','ds','demo',1,'sft','{}',1,1);
            INSERT INTO grad_evals(id,name,models,model_targets,dataset_id,dataset_name,dataset_version,rubric,samples,temperature,max_tokens,pass_threshold)
                VALUES ('eval','demo','[]','{}','ds','demo',1,'[]',1,0,100,0.5);
            INSERT INTO grad_artifacts(id,workspace_id,kind,run_id,attempt,step,base_model,recipe_kind,storage_key,sha256,size_bytes,created_at,expires_at)
                SELECT 'ck_'||n,'a','checkpoint','run',1,n,'base','sft','hidden','digest',1,now(),
                    CASE WHEN n=1 THEN now()-interval '1 day' END
                FROM generate_series(1,3) AS n;"#
    ).await.unwrap();
    let mut query = RunQuery {
        limit: 1,
        status: vec!["queued".into()],
        q: Some("demo".into()),
        ..Default::default()
    };
    let imports = s.imports("a", &query).await.unwrap();
    assert_eq!(imports["data"][0]["id"], "imp");
    assert!(!imports.to_string().contains("hidden"));
    let partial = RunQuery {
        q: Some("dem".into()),
        ..query.clone()
    };
    assert_eq!(s.imports("a", &partial).await.unwrap()["data"], json!([]));
    assert_eq!(s.evals("a", &query).await.unwrap()["data"], json!([]));
    query.status.push("awaiting_scores".into());
    let evals = s.evals("a", &query).await.unwrap();
    assert_eq!(evals["data"][0]["progress"]["pending_local_scores"], 0);
    assert_eq!(s.evals("b", &query).await.unwrap()["data"], json!([]));
    assert!(s
        .run_checkpoints("b", "run", &query)
        .await
        .unwrap()
        .is_none());
    query.q = None;
    query.status.clear();
    for step in [2, 3] {
        let checkpoints = s
            .run_checkpoints("a", "run", &query)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(checkpoints["data"][0]["step"], step);
        assert!(!checkpoints.to_string().contains("hidden"));
        query.cursor = checkpoints["next_cursor"].as_str().map(String::from);
    }
    assert!(query.cursor.is_none());
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn snapshots_merge_score_patches_and_export_the_pinned_version() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let data = vec![json!({"id":"r","prompt":"one","scores":{"a":1.0},"raw":{"source":"test"}})];
    s.push_records("a", "train", &data, json!({"k":1}), Some("first"))
        .await
        .unwrap();
    let update = json!({"id":"r","scores":{"b":2.0},"metadata":{"score_update":true}});
    let merged = s
        .push_records(
            "a",
            "train",
            &[update],
            json!({"other":true}),
            Some("second"),
        )
        .await
        .unwrap();
    assert_eq!(merged["metadata"], json!({"k":1,"other":true}));
    assert_eq!(merged["record_count"], 1);
    let version = s
        .versions("a", "train", &RunQuery::default())
        .await
        .unwrap();
    assert_eq!(version["data"][0]["kind"], "score");
    assert_eq!(version["data"][1]["kind"], "push");
    assert_eq!(version["data"][2]["kind"], "created");
    let snapshot = s
        .dataset_records("a", "train", Some(1))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(snapshot.records, data);
    let plan = s.dataset_plan("a", &snapshot.id, 2).await.unwrap();
    let key = plan["base"][0]["key"].as_str().unwrap();
    let rows = decode_segment(s.objects().unwrap().get(key).await.unwrap())
        .await
        .unwrap();
    assert_eq!(rows[0]["scores"], json!({"a":1.0,"b":2.0}));
    let export = s
        .create_export("a", snapshot, "parquet", false)
        .await
        .unwrap();
    let id = export["id"].as_str().unwrap();
    assert!(s.export("b", "train", id).await.unwrap().is_none());
    let key = export["files"][0]["key"].as_str().unwrap();
    let rows = decode_segment(s.objects().unwrap().get(key).await.unwrap())
        .await
        .unwrap();
    assert!(rows[0].get("raw").is_none());
    assert_eq!(rows[0]["scores"], json!({"a":1.0}));
    let view = json!({"source":"train","version":2,"filter":{"ids":[]}});
    let (fresh, empty) = s.save_view("a", "empty", &view, &[]).await.unwrap();
    assert!(fresh);
    assert_eq!(empty["record_count"], 0);
    assert!(!s.save_view("a", "empty", &view, &[]).await.unwrap().0);
    assert!(!s.delete_dataset("b", "empty").await.unwrap());
    assert!(s.delete_dataset("a", "empty").await.unwrap());

    // A row owned by a must not grant access to b's objects.
    let foreign = crate::queue::job_blob("b", id, 1, &blobs::hash("other"));
    let client = s.client().await.unwrap();
    client.execute(
        "UPDATE grad_jobs SET payload=jsonb_set(payload,'{result,files,0,key}',to_jsonb($2::text)) WHERE id=$1",
        &[&id, &foreign],
    ).await.unwrap();
    assert!(matches!(
        s.export("a", "train", id).await,
        Err(StoreError::InvalidRecord)
    ));
    client
        .execute(
            "UPDATE grad_dataset_parts SET key=$1 WHERE version=1",
            &[&foreign],
        )
        .await
        .unwrap();
    assert!(matches!(
        s.preview_records("a", "train", Some(1)).await,
        Err(StoreError::InvalidPart)
    ));
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn deleted_snapshot_cannot_publish_an_export_after_name_reuse() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let rows = [json!({"id":"r","prompt":"one"})];
    s.push_records("a", "train", &rows, json!({}), None)
        .await
        .unwrap();
    let snapshot = s
        .dataset_records("a", "train", None)
        .await
        .unwrap()
        .unwrap();
    assert!(s.delete_dataset("a", "train").await.unwrap());
    s.create_dataset("a", "train", &json!({})).await.unwrap();
    assert!(matches!(
        s.create_export("a", snapshot, "parquet", false).await,
        Err(StoreError::NotFound)
    ));
    assert!(!db.blobs.path().join("ws/a/jobs").exists());
    let exports = "SELECT id FROM grad_jobs WHERE payload->>'op'='export'";
    let jobs = s.db().await.unwrap().query(exports, &[]).await.unwrap();
    assert!(jobs.is_empty());
    db.cleanup().await;
}

/// Runs the queued fold as a worker would, reporting `records` visible records.
async fn fold_as_worker(s: &Store, rows: &[Value], records: usize) -> Value {
    let claim = json!({"worker_id":"folder","worker_key":"key","lease_seconds":60});
    let job = s.claim_fold(&claim).await.unwrap().expect("a queued fold");
    let id = job["id"].as_str().unwrap();
    let attempt = job["attempt"].as_i64().unwrap();
    let ws = job["dataset_job"]["workspace_id"].as_str().unwrap();
    let bytes = segments::encode(rows, false).unwrap();
    let sha = blobs::hash(&bytes);
    let key = crate::queue::job_blob(ws, id, attempt as i32, &sha);
    s.objects().unwrap().put(&key, bytes).await.unwrap();
    let file = json!({"upload_id":sha,"bucket":0,"ordinal":0,"rows":rows.len(),"records":records,
        "min_ts":null,"max_ts":null});
    let done = json!({"worker_id":"folder","worker_key":"key","attempt":attempt,"status":"completed",
        "fold":{"kind":"delta","bucket_bits":0,"rewritten":[],"rows":rows.len(),"records":records,"files":[file]}});
    s.fold_complete(id, &done).await.unwrap()
}

#[tokio::test]
async fn reclaimed_imports_keep_their_failure_budget_and_fence_old_claims() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let payload =
        device::result_payload("run_test", "flowers", "tiny", &"f".repeat(64), "staged", 10);
    for (reason, unstarted) in [
        ("worker_error", false),
        ("compute_reclaimed", false),
        ("compute_reclaimed", true),
    ] {
        let s = s.clone().with_job_policy(JobPolicy {
            max_attempts: 1,
            max_preemptions: if unstarted { 1 } else { 2 },
            ..JobPolicy::default()
        });
        let import = s.queue_import("a", &payload, None).await.unwrap();
        let id = import["id"].as_str().unwrap();
        let mut req = json!({"worker_key":"key","worker_id":"importer","lease_seconds":120});
        assert_eq!(s.claim_import(&req).await.unwrap().unwrap()["attempt"], 1);
        req["attempt"] = json!(1);
        req["status"] = json!("abandoned");
        req["reason"] = json!("compute_reclaimed");
        req["unstarted"] = json!(unstarted);
        assert_eq!(
            s.import_complete(id, &req).await.unwrap()["status"],
            "queued"
        );
        let replacement = s.claim_import(&req).await.unwrap().unwrap();
        assert_eq!(replacement["id"], id);
        assert_eq!(replacement["attempt"], 2);
        assert!(matches!(
            s.import_complete(id, &req).await,
            Err(StoreError::Conflict)
        ));
        req["attempt"] = json!(2);
        req["unstarted"] = json!(false);
        req["reason"] = json!(reason);
        assert_eq!(
            s.import_complete(id, &req).await.unwrap()["status"],
            "failed"
        );
    }
    db.cleanup().await;
}

#[tokio::test]
async fn import_completion_leaves_a_pending_version_for_a_worker_fold() {
    benchmark_publication(false).await;
}

#[tokio::test]
async fn a_later_rubric_edit_wins_over_pending_benchmark_defaults() {
    benchmark_publication(true).await;
}

async fn benchmark_publication(edit: bool) {
    let Some(db) = Database::new().await else {
        return;
    };
    // Exercise worker import completion with and without the Cloud reader.
    let cloud = db
        .store
        .clone()
        .with_workspace_objects(std::sync::Arc::new(workspace_objects::Memory::default()))
        .unwrap();
    let s = if edit { &cloud } else { &db.store };
    s.migrate().await.unwrap();
    let ds = s.create_dataset("a", "big", &json!({})).await.unwrap();
    let existing = [
        json!({"id":"one","prompt":"a"}),
        json!({"id":"two","prompt":"b"}),
    ];
    s.append_records("a", "big", &existing, None).await.unwrap();
    let rubric = json!([{"name":"custom","kind":"validator","weight":1,"validator":"non_empty"}]);
    let payload = json!({"dataset":"big","dataset_id":ds["id"],"connector":"auto","source":{"kind":"hf","benchmark":"gsm8k","repo":"example/data"},"dataset_metadata":{"rubric":rubric}});
    let job = s.queue_import("a", &payload, None).await.unwrap();
    let id = job["id"].as_str().unwrap();
    let mut request = json!({"worker_key":"key","worker_id":"importer","lease_seconds":120});
    s.claim_import(&request).await.unwrap().unwrap();
    request["attempt"] = json!(1);
    let rows = vec![
        json!({"id":"two","prompt":"c"}),
        json!({"id":"three","prompt":"d"}),
    ];
    let bytes = segments::encode(&rows, false).unwrap();
    let sha = blobs::hash(&bytes);
    let key = crate::queue::job_blob("a", id, 1, &sha);
    s.objects().unwrap().put(&key, bytes).await.unwrap();
    let mut part = request.clone();
    for (k, v) in [
        ("seq", json!(0)),
        ("sha256", json!(sha)),
        ("upload_id", json!(sha)),
        ("count", json!(2)),
        ("records", json!(2)),
    ] {
        part[k] = v;
    }
    s.import_part(id, &part).await.unwrap();
    // Completing reads no object: neither the existing parts nor the new one.
    for entry in std::fs::read_dir(db.blobs.path()).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            std::fs::remove_dir_all(path).unwrap();
        } else {
            std::fs::remove_file(path).unwrap();
        }
    }
    request["status"] = json!("completed");
    let result = s.import_complete(id, &request).await.unwrap();
    assert_eq!(result["import"]["status"], "running");
    assert!(result["import"]["dataset_version"].is_null());
    let dataset = s.dataset("a", "big").await.unwrap().unwrap();
    assert_eq!(
        (
            dataset["version"].as_i64(),
            dataset["ready_version"].as_i64()
        ),
        (Some(2), Some(1))
    );
    assert_eq!(dataset["record_count"], 2);
    assert!(dataset["metadata"]["benchmark"].is_null());
    let versions = s.versions("a", "big", &RunQuery::default()).await.unwrap();
    assert_eq!(versions["data"][0]["state"], "pending");
    let client = s.client().await.unwrap();
    let queued = "SELECT count(*) FROM grad_jobs WHERE kind='dataset' AND status='queued' AND payload->>'op'='fold'";
    assert_eq!(
        client
            .query_one(queued, &[])
            .await
            .unwrap()
            .get::<_, i64>(0),
        1
    );
    client
        .execute(
            "UPDATE grad_jobs SET finished_at=now()-interval '2 hours' WHERE id=$1",
            &[&id],
        )
        .await
        .unwrap();
    let timeout = s.import_record("a", id, false).await.unwrap().unwrap();
    assert_eq!(timeout["status"], "running");
    assert!(timeout["error"].as_str().unwrap().contains("still pending"));
    assert!(timeout["dataset_version"].is_null());
    // Shutdown wins the last available claim. A repeated hand-back refunds
    // it once, and a replacement worker can still publish the import.
    client
        .execute(
            "UPDATE grad_jobs SET max_attempts=1 WHERE kind='dataset'",
            &[],
        )
        .await
        .unwrap();
    let worker = json!({"worker_id":"departing","worker_key":"old","lease_seconds":60});
    let claim = s.claim_fold(&worker).await.unwrap().unwrap();
    let fold = claim["id"].as_str().unwrap();
    let returned = json!({"worker_id":"departing","worker_key":"old","attempt":1,
        "status":"abandoned","reason":"compute_reclaimed","unstarted":true});
    for _ in 0..2 {
        assert_eq!(
            s.fold_complete(fold, &returned).await.unwrap()["status"],
            "queued"
        );
    }
    let row = client
        .query_one(
            "SELECT attempt,max_attempts FROM grad_jobs WHERE id=$1",
            &[&fold],
        )
        .await
        .unwrap();
    assert_eq!((row.get::<_, i32>(0), row.get::<_, i32>(1)), (1, 2));
    let rubric = if edit {
        let custom =
            json!([{"name":"newer","kind":"validator","weight":1,"validator":"non_empty"}]);
        s.push_records("a", "big", &existing, json!({"rubric":custom}), None)
            .await
            .unwrap();
        custom
    } else {
        rubric
    };
    let merged = [existing[0].clone(), rows[0].clone(), rows[1].clone()];
    assert_eq!(fold_as_worker(s, &merged, 3).await["status"], "completed");
    let dataset = s.dataset("a", "big").await.unwrap().unwrap();
    assert_eq!(
        (
            dataset["ready_version"].as_i64(),
            dataset["record_count"].as_i64()
        ),
        (Some(2), Some(3))
    );
    assert_eq!(dataset["metadata"]["benchmark"]["name"], "gsm8k");
    assert_eq!(dataset["metadata"]["rubric"], rubric);
    let plan = s
        .folded_plan("a", ds["id"].as_str().unwrap(), 2)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(plan["record_count"], 3);
    let mut empty = payload.clone();
    empty["source"]["benchmark"] = json!("mmlu");
    let empty_job = s.queue_import("a", &empty, None).await.unwrap();
    s.claim_import(&request).await.unwrap().unwrap();
    let result = s
        .import_complete(empty_job["id"].as_str().unwrap(), &request)
        .await
        .unwrap();
    assert_eq!(result["import"]["status"], "completed");
    assert_eq!(
        s.dataset("a", "big").await.unwrap().unwrap()["metadata"]["benchmark"]["name"],
        "mmlu"
    );
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn overlapping_imports_each_publish_a_readable_version() {
    overlapping_imports(false).await;
}

#[tokio::test]
async fn superseded_upload_can_be_retried_after_a_reset() {
    overlapping_imports(true).await;
}

async fn overlapping_imports(reset: bool) {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let ds = s.create_dataset("a", "overlap", &json!({})).await.unwrap();
    let mut ids = Vec::new();
    let mut rows = Vec::new();
    let file_rubric =
        json!([{"name":"file","kind":"validator","validator":"non_empty","weight":1}]);
    let first = json!({"dataset":"overlap","dataset_id":ds["id"],
        "dataset_metadata":{"first":true,"rubric":file_rubric},
        "connector":"auto","source":{"kind":"upload","sha256":"a".repeat(64)}});
    let legacy_rows = [json!({"prompt":"old inline import"})];
    let legacy_upload =
        json!({"dataset":"overlap","source":{"kind":"upload","sha256":"c".repeat(64)}});
    let keyed_rows = [json!({"prompt":"old keyed push"})];
    let pushed = [json!({"prompt":"pending"})];
    let upload = json!({"dataset":"overlap","source":{"kind":"upload","sha256":"b".repeat(64)}});
    for n in 1..=2 {
        let payload = json!({"dataset":"overlap","dataset_id":ds["id"],"connector":"auto",
            "source":{"kind":"hf","repo":"example/data","benchmark":"gsm8k"},
            "dataset_metadata":{"rubric":[{"name":"old"}],"second":true}});
        let job = s
            .queue_import("a", if n == 1 { &first } else { &payload }, None)
            .await
            .unwrap();
        let id = job["id"].as_str().unwrap();
        ids.push(id.to_owned());
        let mut req = json!({"worker_key":"key","worker_id":"importer","attempt":1});
        s.claim_import(&req).await.unwrap().unwrap();
        rows.push(json!({"id":n.to_string(),"prompt":"test"}));
        let bytes = segments::encode(&rows[n - 1..], false).unwrap();
        let sha = blobs::hash(&bytes);
        s.objects()
            .unwrap()
            .put(&crate::queue::job_blob("a", id, 1, &sha), bytes)
            .await
            .unwrap();
        let part = json!({"worker_key":"key","worker_id":"importer","attempt":1,"seq":0,"resets":reset && n==2,"sha256":sha,"upload_id":sha,"count":1,"records":1});
        s.import_part(id, &part).await.unwrap();
        req["status"] = json!("completed");
        s.import_complete(id, &req).await.unwrap();
        if reset && n == 1 {
            // An inline import can be waiting on a push that has no job_id.
            s.push_batch(
                "a",
                "overlap",
                &pushed,
                json!({}),
                (Some("push"), Some("digest")),
            )
            .await
            .unwrap();
            let (waiting, _) = s
                .import_dataset("a", upload.clone(), None, Some(&pushed))
                .await
                .unwrap();
            assert_eq!(waiting["status"], "running");
            ids.push(waiting["id"].as_str().unwrap().to_owned());

            // Older inline imports used the job ID as a synthetic append key.
            // A real push key can have the same prefix and no request hash.
            s.append_records("a", "overlap", &keyed_rows, Some("imp_user"))
                .await
                .unwrap();
            let part = s
                .append_records("a", "overlap", &legacy_rows, Some("imp_old"))
                .await
                .unwrap();
            let mut legacy = legacy_upload.clone();
            legacy["id"] = json!("imp_old");
            legacy["workspace_id"] = json!("a");
            legacy["dataset_id"] = ds["id"].clone();
            legacy["dataset_version"] = part["version"].clone();
            s.client().await.unwrap().execute(
                "INSERT INTO grad_jobs(id,workspace_id,kind,status,attempt,max_attempts,payload,created_at,updated_at,finished_at)
                 VALUES ('imp_old','a','import','completed',1,1,$1,now(),now(),now())", &[&legacy]
            ).await.unwrap();
            ids.push("imp_old".into());
        }
    }
    if reset {
        // A fresh upload matching the old push cannot edit its replacement.
        let stale = json!({"dataset":"overlap","source":{"kind":"upload","sha256":"d".repeat(64)},
            "dataset_metadata":{"second":false}});
        assert!(matches!(
            s.import_dataset("a", stale, None, Some(&pushed)).await,
            Err(StoreError::DatasetBusy)
        ));
        assert_eq!(
            fold_as_worker(s, &rows[1..], 1).await["status"],
            "completed"
        );
        for id in &ids[..ids.len() - 1] {
            let failed = s.import_record("a", id, false).await.unwrap().unwrap();
            assert_eq!(failed["status"], "failed");
            assert!(failed["dataset_version"].is_null());
        }
        let metadata = &s.dataset("a", "overlap").await.unwrap().unwrap()["metadata"];
        assert!(metadata.get("first").is_none());
        assert_eq!(metadata["second"], true);
        assert_ne!(
            s.queue_import("a", &first, None).await.unwrap()["id"],
            ids[0]
        );
        let (retry, _) = s
            .import_dataset("a", upload, None, Some(&pushed))
            .await
            .unwrap();
        assert_ne!(retry["id"], ids[1]);
        assert_eq!(retry["dataset_version"], 6);
        let (restored, _) = s
            .import_dataset("a", legacy_upload, Some("fresh"), Some(&legacy_rows))
            .await
            .unwrap();
        assert_eq!(restored["dataset_version"], 7);
        let snapshot = s
            .dataset_records("a", "overlap", None)
            .await
            .unwrap()
            .unwrap();
        assert!(snapshot
            .records
            .iter()
            .any(|r| r["prompt"] == "old inline import"));
        let replay = s
            .append_records("a", "overlap", &keyed_rows, Some("imp_user"))
            .await
            .unwrap();
        assert_eq!(replay["version"], 7);
        assert!(matches!(
            s.append_records("a", "overlap", &legacy_rows, Some("imp_user"))
                .await,
            Err(StoreError::Conflict)
        ));
        assert!(s
            .replay_push("a", "overlap", "push", "digest")
            .await
            .unwrap()
            .is_some());
        db.cleanup().await;
        return;
    }
    // A newer benchmark without rows takes effect before either fold.
    let empty = json!({"dataset":"overlap","dataset_id":ds["id"],"connector":"auto",
        "source":{"kind":"hf","repo":"example/data","benchmark":"mmlu"}});
    let job = s.queue_import("a", &empty, None).await.unwrap();
    let req = json!({"worker_key":"key","worker_id":"importer","attempt":1,"status":"completed"});
    s.claim_import(&req).await.unwrap().unwrap();
    s.import_complete(job["id"].as_str().unwrap(), &req)
        .await
        .unwrap();
    let mut expected = s.dataset("a", "overlap").await.unwrap().unwrap()["metadata"].clone();
    assert_eq!(expected["benchmark"]["name"], "mmlu");
    // Only the older benchmark's rubric is superseded. The file import
    // publishes its own rubric, which the older benchmark must not replace.
    assert_ne!(expected["rubric"], file_rubric);
    expected["rubric"] = file_rubric;
    expected["first"] = json!(true);
    expected["second"] = json!(true);
    for n in 1..=2 {
        assert_eq!(
            fold_as_worker(s, &rows[..n], n).await["status"],
            "completed"
        );
        let job = s
            .import_record("a", &ids[n - 1], false)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(job["status"], "completed");
        assert_eq!(job["dataset_version"], n);
        assert!(s
            .folded_plan("a", ds["id"].as_str().unwrap(), n as _)
            .await
            .unwrap()
            .is_some());
    }
    assert_eq!(
        s.dataset("a", "overlap").await.unwrap().unwrap()["metadata"],
        expected
    );
    db.cleanup().await;
}

#[tokio::test]
async fn local_legacy_jsonl_reads_stay_rooted_in_the_workspace() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    s.create_dataset("a", "legacy", &json!({})).await.unwrap();
    let row = json!({"id":"one","prompt":"before"});
    let raw = format!("{row}\n");
    let sha = blobs::hash(&raw);
    let name = format!("{sha}.jsonl.gz");
    let client = s.client().await.unwrap();
    client
        .batch_execute(
            "UPDATE grad_datasets SET version=1,ready_version=1,record_count=1;
        INSERT INTO grad_dataset_versions(dataset_id,version,state,created_at,ready_at)
        SELECT id,1,'ready',now(),now() FROM grad_datasets",
        )
        .await
        .unwrap();
    client
        .execute(
            "INSERT INTO grad_dataset_parts(dataset_id,version,key,sha256,count,created_at,format)
        SELECT id,1,$1,$2,1,now(),'jsonl' FROM grad_datasets",
            &[&name, &sha],
        )
        .await
        .unwrap();
    let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
    gz.write_all(raw.as_bytes()).unwrap();
    let bytes = gz.finish().unwrap();
    for ws in ["b", "a"] {
        let path = s.object_path(ws, &sha, &name, "jsonl.gz").unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, &bytes).unwrap();
        let preview = s.preview_records("a", "legacy", None).await;
        let full = s.dataset_records("a", "legacy", None).await;
        if ws == "b" {
            assert!(preview.is_err() && full.is_err());
        } else {
            assert_eq!(preview.unwrap().unwrap().records, vec![row.clone()]);
            assert_eq!(full.unwrap().unwrap().records, vec![row.clone()]);
        }
    }
    // Older catalogs also stored paths relative to the local object root.
    for ws in ["b", "a"] {
        let path = format!("{}/{name}", blobs::hash(ws));
        s.objects()
            .unwrap()
            .put(&path, bytes.clone())
            .await
            .unwrap();
        client
            .execute("UPDATE grad_dataset_parts SET key=$1", &[&path])
            .await
            .unwrap();
        let preview = s.preview_records("a", "legacy", None).await;
        let full = s.dataset_records("a", "legacy", None).await;
        if ws == "b" {
            assert!(matches!(preview, Err(StoreError::InvalidPart)));
            assert!(matches!(full, Err(StoreError::InvalidPart)));
        } else {
            assert_eq!(preview.unwrap().unwrap().records, vec![row.clone()]);
            assert_eq!(full.unwrap().unwrap().records, vec![row.clone()]);
        }
    }
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn a_legacy_append_converts_the_existing_part_before_claim() {
    use std::io::Write;
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let ds = s.create_dataset("a", "old", &json!({})).await.unwrap();
    let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    writeln!(gz, "{}", json!({"id":"one","prompt":"before"})).unwrap();
    s.objects()
        .unwrap()
        .put("ws/a/old.jsonl.gz", gz.finish().unwrap())
        .await
        .unwrap();
    let client = s.client().await.unwrap();
    client.batch_execute("UPDATE grad_datasets SET version=1,ready_version=1,record_count=1 WHERE name='old';
        INSERT INTO grad_dataset_versions(dataset_id,version,state,created_at,ready_at) SELECT id,1,'ready',now(),now() FROM grad_datasets;
        INSERT INTO grad_dataset_parts(dataset_id,version,key,count,created_at,format)
        SELECT id,1,'ws/a/old.jsonl.gz',1,now(),'jsonl' FROM grad_datasets;").await.unwrap();
    s.queue_import("a",&json!({"dataset":"old","dataset_id":ds["id"],"connector":"auto","source":{"kind":"hf","repo":"example/data"}}),None).await.unwrap();
    let req = json!({"worker_key":"k","worker_id":"w"});
    assert!(s.claim_import(&req).await.unwrap().is_none());
    assert!(s.claim_import(&req).await.unwrap().is_some());
    assert_eq!(
        s.preview_records("a", "old", None)
            .await
            .unwrap()
            .unwrap()
            .records[0]["prompt"],
        "before"
    );
    client
        .batch_execute("UPDATE grad_dataset_parts SET rows=100001,key='must-not-read'")
        .await
        .unwrap();
    assert!(matches!(
        s.preview_records("a", "old", None).await,
        Err(StoreError::PreviewTooLarge)
    ));
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn an_import_never_sends_legacy_parts_to_api_recovery() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let ds = s.create_dataset("a", "legacy", &json!({})).await.unwrap();
    let client = s.client().await.unwrap();
    client.batch_execute("UPDATE grad_datasets SET version=1,ready_version=1,record_count=1 WHERE name='legacy';
        INSERT INTO grad_dataset_versions(dataset_id,version,state,created_at,ready_at) SELECT id,1,'ready',now(),now() FROM grad_datasets;
        INSERT INTO grad_dataset_parts(dataset_id,version,key,count,created_at,format)
        SELECT id,1,'legacy.jsonl.gz',1,now(),'jsonl' FROM grad_datasets;").await.unwrap();
    for reset in [false, true] {
        let payload = json!({"dataset":"legacy","dataset_id":ds["id"],"connector":"auto","source":{"kind":"hf","repo":"example/data"}});
        let job = s.queue_import("a", &payload, None).await.unwrap();
        let id = job["id"].as_str().unwrap();
        let mut req = json!({"worker_key":"key","worker_id":"importer","attempt":1});
        if !reset {
            // Simulate an older server losing its lease before conversion.
            client
                .execute(
                    "UPDATE grad_jobs SET status='running',attempt=1,worker_id='gone',
                worker_key='expired',lease_expires_at=now()-interval '1 minute' WHERE id=$1",
                    &[&id],
                )
                .await
                .unwrap();
            assert!(s.claim_import(&req).await.unwrap().is_none());
            let failed = s.import_record("a", id, false).await.unwrap().unwrap();
            assert_eq!(failed["status"], "failed");
            assert!(failed["error"].as_str().unwrap().contains("JSONL"));
            continue;
        }
        // A legacy part can become visible after the claim. A reset still works.
        client
            .execute(
                "UPDATE grad_dataset_parts SET format='parquet' WHERE version=1",
                &[],
            )
            .await
            .unwrap();
        s.claim_import(&req).await.unwrap().unwrap();
        client
            .execute(
                "UPDATE grad_dataset_parts SET format='jsonl' WHERE version=1",
                &[],
            )
            .await
            .unwrap();
        let bytes = segments::encode(&[json!({"id":"a","prompt":"x"})], false).unwrap();
        let sha = blobs::hash(&bytes);
        s.objects()
            .unwrap()
            .put(&crate::queue::job_blob("a", id, 1, &sha), bytes)
            .await
            .unwrap();
        let part = json!({"worker_key":"key","worker_id":"importer","attempt":1,"seq":0,"sha256":sha,"upload_id":sha,"count":1,"records":1,"resets":reset});
        s.import_part(id, &part).await.unwrap();
        req["status"] = json!("completed");
        let done = s.import_complete(id, &req).await.unwrap();
        assert_eq!(done["import"]["status"], "running");
        assert!(s.fold_first().await.unwrap());
    }
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn large_ready_history_is_not_loaded_for_a_push() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    s.create_dataset("a", "wide", &json!({})).await.unwrap();
    s.append_records("a", "wide", &[json!({"id":"first","prompt":"one"})], None)
        .await
        .unwrap();
    s.client()
        .await
        .unwrap()
        .batch_execute("UPDATE grad_dataset_parts SET key='never-read',rows=100001")
        .await
        .unwrap();
    let result = s
        .append_records("a", "wide", &[json!({"id":"second","prompt":"two"})], None)
        .await
        .unwrap();
    assert_eq!(result["version"], 2);
    assert_eq!(result["ready_version"], 1);
    db.cleanup().await;
}

#[tokio::test]
async fn a_push_cannot_merge_a_pending_import_in_the_api() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    s.create_dataset("a", "mixed", &json!({})).await.unwrap();
    for prompt in ["imported", "pushed"] {
        s.append_records("a", "mixed", &[json!({"id":prompt,"prompt":prompt})], None)
            .await
            .unwrap();
    }
    // Both parts become version 1: an import still waiting for its fold.
    let client = s.client().await.unwrap();
    client.batch_execute(
        "DELETE FROM grad_dataset_versions WHERE version=2;
         UPDATE grad_dataset_parts SET version=1 WHERE version=2;
         UPDATE grad_dataset_versions SET state='pending',ready_at=NULL,record_count=NULL WHERE version=1;
         UPDATE grad_datasets SET version=1,ready_version=0,record_count=2 WHERE name='mixed';"
    ).await.unwrap();
    let push = s
        .append_records("a", "mixed", &[json!({"id":"third","prompt":"x"})], None)
        .await
        .unwrap();
    assert_eq!(push["version"], 2);
    assert_eq!(push["ready_version"], 0);
    assert!(s.fold_first().await.unwrap());
    let versions = s
        .versions("a", "mixed", &RunQuery::default())
        .await
        .unwrap();
    assert_eq!(versions["data"][0]["state"], "pending");
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn import_worker_can_only_publish_parts_from_its_own_lease() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let ds = s
        .create_dataset("a", "remote", &json!({"keep":true}))
        .await
        .unwrap();
    let payload = json!({"dataset":"remote","dataset_id":ds["id"],"connector":"auto","source":{"kind":"hf","repo":"example/data"},"dataset_metadata":{"origin":"example"}});
    let job = s
        .queue_import("a", &payload, Some("push_remote"))
        .await
        .unwrap();
    let id = job["id"].as_str().unwrap();
    assert_eq!(
        s.queue_import("a", &payload, Some("push_remote"))
            .await
            .unwrap()["id"],
        id
    );
    let mut request =
        json!({"worker_key":"test-key","worker_id":"test-worker","lease_seconds":120});
    let claim = s.claim_import(&request).await.unwrap().unwrap();
    assert_eq!(claim["import"]["id"], id);
    request["attempt"] = json!(1);
    assert_eq!(
        s.import_heartbeat(id, &request).await.unwrap()["status"],
        "running"
    );
    let rows = vec![json!({"id":"one","prompt":"train","completion":"yes"})];
    let bytes = segments::encode(&rows, false).unwrap();
    let sha = blobs::hash(&bytes);
    let key = crate::queue::job_blob("a", id, 1, &sha);
    s.objects().unwrap().put(&key, bytes).await.unwrap();
    let mut part = json!({"worker_key":"wrong","worker_id":"test-worker","attempt":1,"seq":0,"sha256":sha,"upload_id":sha,"count":1,"records":1});
    assert!(matches!(
        s.import_part(id, &part).await,
        Err(StoreError::Conflict)
    ));
    part["worker_key"] = request["worker_key"].clone();
    let mut invalid = part.clone();
    let truncated = b"PAR1invalid footer".to_vec();
    let bad_sha = blobs::hash(&truncated);
    let bad_key = crate::queue::job_blob("a", id, 1, &bad_sha);
    s.objects().unwrap().put(&bad_key, truncated).await.unwrap();
    invalid["upload_id"] = json!(bad_sha);
    invalid["sha256"] = json!(bad_sha);
    assert!(matches!(
        s.import_part(id, &invalid).await,
        Err(StoreError::InvalidRecord)
    ));
    // A readable export lacks the internal columns needed by the fold.
    let export = segments::encode(&rows, true).unwrap();
    let digest = blobs::hash(&export);
    s.objects()
        .unwrap()
        .put(&crate::queue::job_blob("a", id, 1, &digest), export)
        .await
        .unwrap();
    invalid["upload_id"] = json!(digest);
    invalid["validated_upload_sha256"] = json!(digest);
    assert!(matches!(
        s.import_part(id, &invalid).await,
        Err(StoreError::InvalidRecord)
    ));
    // A valid footer alone must not let a damaged data page through.
    let mut broken = s.objects().unwrap().get(&key).await.unwrap();
    broken[4..12].fill(0);
    let digest = blobs::hash(&broken);
    s.objects()
        .unwrap()
        .put(&crate::queue::job_blob("a", id, 1, &digest), broken)
        .await
        .unwrap();
    invalid["upload_id"] = json!(digest);
    assert!(matches!(
        s.import_part(id, &invalid).await,
        Err(StoreError::InvalidRecord)
    ));
    invalid = part.clone();
    invalid["records"] = json!(2);
    assert!(matches!(
        s.import_part(id, &invalid).await,
        Err(StoreError::InvalidRecord)
    ));
    assert_eq!(s.import_part(id, &part).await.unwrap()["staged"], true);
    s.client()
        .await
        .unwrap()
        .execute(
            "UPDATE grad_dataset_parts SET import_validated=false WHERE job_id=$1",
            &[&id],
        )
        .await
        .unwrap();
    // An acknowledgement from an older server must be revalidated once.
    assert_eq!(s.import_part(id, &part).await.unwrap()["staged"], true);
    assert_eq!(s.import_part(id, &part).await.unwrap()["staged"], false);
    assert_eq!(
        s.dataset("a", "remote").await.unwrap().unwrap()["record_count"],
        0
    );
    request["status"] = json!("completed");
    let result = s.import_complete(id, &request).await.unwrap();
    assert_eq!(result["import"]["status"], "running");
    assert!(result["import"]["dataset_version"].is_null());
    assert!(
        s.dataset_records("a", "remote", Some(1))
            .await
            .unwrap()
            .is_none(),
        "pending"
    );
    assert_eq!(
        s.dataset("a", "remote").await.unwrap().unwrap()["metadata"],
        json!({"keep":true})
    );
    assert_eq!(fold_as_worker(s, &rows, 1).await["status"], "completed");
    assert_eq!(
        s.dataset("a", "remote").await.unwrap().unwrap()["metadata"],
        json!({"keep":true,"origin":"example"})
    );
    let published = s.import_record("a", id, false).await.unwrap().unwrap();
    assert_eq!(published["status"], "completed");
    assert_eq!(published["dataset_version"], 1);
    assert_eq!(
        s.dataset_records("a", "remote", Some(1))
            .await
            .unwrap()
            .unwrap()
            .records,
        rows
    );
    assert!(matches!(
        s.import_heartbeat(id, &request).await,
        Err(StoreError::Conflict)
    ));
    db.cleanup().await;
}

#[tokio::test]
async fn media_and_environments_use_scoped_immutable_objects() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let value = b"\x89PNG\r\n\x1a\n".to_vec();
    let item = s
        .save_media("a", "image", "image/png", value.clone())
        .await
        .unwrap();
    assert!(item.get("storage_key").is_none());
    let id = item["id"].as_str().unwrap();
    assert_eq!(
        s.save_media("a", "image", "image/png", value)
            .await
            .unwrap()["id"],
        id
    );
    assert!(s.media("b", id).await.unwrap().is_none());
    let mut tar = tar::Builder::new(GzEncoder::new(Vec::new(), Compression::fast()));
    for (name, data) in [
        ("task.toml", "[agent]\ntimeout_sec=15"),
        ("instruction.md", "Example task"),
        ("tests/test.txt", "Private verifier"),
        ("environment/compose.yml", "services: {}"),
    ] {
        let mut header = tar::Header::new_gnu();
        header.set_size(data.len() as u64);
        header.set_cksum();
        tar.append_data(&mut header, name, data.as_bytes()).unwrap();
    }
    let bytes = tar.into_inner().unwrap().finish().unwrap();
    for version in ["v1", "v2"] {
        let env = s
            .create_environment("a", "sample", None, None, json!({}), bytes.clone())
            .await
            .unwrap();
        assert_eq!(env["format"], "harbor");
        assert_eq!(env["version"], version);
        assert!(env["requires_compose"].as_bool().unwrap());
        assert_eq!(env["tasks_meta"][0]["timeout_s"].as_f64(), Some(15.0));
        assert!(!env.to_string().contains("Private verifier"));
    }
    let (env, key) = s.environment("a", "sample@latest").await.unwrap().unwrap();
    assert_eq!(env["version"], "v2");
    assert_eq!(s.objects().unwrap().get(&key).await.unwrap(), bytes);
    assert!(s.environment("b", "sample").await.unwrap().is_none());
    assert!(s
        .delete_environment("a", env["id"].as_str().unwrap())
        .await
        .unwrap());
    assert_eq!(
        s.environments("a", &RunQuery::default(), Some("sample"))
            .await
            .unwrap()["data"][0]["version"],
        "v1"
    );
    db.cleanup().await;
}

#[tokio::test]
async fn stale_source_attempt_cannot_publish_staged_rows_or_advance_checkpoint() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let input = json!({"provider":{"kind":"gradiated","filters":{}}});
    let (source, _) = s.add_source("a", "traces", &input, None).await.unwrap();
    let source_id = source["id"].as_str().unwrap();
    let job = s.sync_source("a", source_id, json!({})).await.unwrap();
    let id = job["id"].as_str().unwrap();
    let mut req = json!({"worker_id":"test","worker_key":"test","attempt":1});
    s.claim_import(&req).await.unwrap().unwrap();
    let bytes = segments::encode(&[json!({"id":"x","prompt":"stale"})], false).unwrap();
    let sha = blobs::hash(&bytes);
    let key = crate::queue::job_blob("a", id, 1, &sha);
    s.objects().unwrap().put(&key, bytes).await.unwrap();
    let part = json!({"worker_id":"test","worker_key":"test","attempt":1,"seq":0,"sha256":sha,"upload_id":sha,"count":1,"records":1});
    s.import_part(id, &part).await.unwrap();
    let current = vec![json!({"id":"x","prompt":"current"})];
    s.push_records("a", "traces", &current, json!({}), None)
        .await
        .unwrap();
    req["status"] = json!("completed");
    // A worker cannot override its pin with a newer version.
    req["import_summary"] = json!({"dataset_version":1,"watermark":{"next":"bad"}});
    assert!(matches!(
        s.import_complete(id, &req).await,
        Err(StoreError::SourceDatasetChanged)
    ));
    let spec = s.source_worker_spec("a", id).await.unwrap();
    assert_eq!(spec["dataset_version"], 0);
    assert!(spec["watermark"].is_null());
    assert_eq!(
        s.dataset_records("a", "traces", None)
            .await
            .unwrap()
            .unwrap()
            .records,
        current
    );
    s.delete_source("a", source_id).await.unwrap();
    assert!(matches!(
        s.import_complete(id, &req).await,
        Err(StoreError::SourceRemoved)
    ));
    db.cleanup().await;
}

#[tokio::test]
async fn expanded_delta_compacts_before_leasing_the_next_version() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let mut client = s.db().await.unwrap();
    client.batch_execute("INSERT INTO grad_datasets(id,workspace_id,name,version,ready_version,record_count,created_at,updated_at)
        VALUES('ds_a','a','wide',2,1,1,now(),now());
        INSERT INTO grad_dataset_folds(id,dataset_id,kind,version,bucket_bits,rows,records,bytes,created_at)
        VALUES('delta','ds_a','delta',1,0,1,1,57600000001,now());
        INSERT INTO grad_dataset_fold_files(fold_id,bucket,ordinal,key,rows,records,bytes)
        VALUES('delta',0,0,'ws/a/delta.parquet',1,1,57600000001);
        INSERT INTO grad_dataset_versions(dataset_id,version,state,record_count,created_at,ready_at,delta_fold)
        VALUES('ds_a',1,'ready',1,now(),now(),'delta');
        INSERT INTO grad_dataset_versions(dataset_id,version,created_at) VALUES('ds_a',2,now());
        INSERT INTO grad_dataset_parts(dataset_id,version,key,count,rows,bytes,format,created_at)
        VALUES('ds_a',2,'ws/a/later.parquet',1,1,100,'parquet',now())").await.unwrap();
    assert!(request_fold(s, &mut client, "ds_a").await);
    let req = json!({"worker_id":"folder","worker_key":"k","lease_seconds":60});
    let claim = s.claim_fold(&req).await.unwrap().unwrap();
    let spec = &claim["dataset_job"];
    assert_eq!(spec["version"], 1);
    assert_eq!(spec["mode"], "major");
    assert_eq!(spec["parts"], json!([]));
    let id = claim["id"].as_str().unwrap();
    let bytes = segments::encode(&[json!({"id":"one","prompt":"before"})], false).unwrap();
    let sha = blobs::hash(&bytes);
    s.objects()
        .unwrap()
        .put(&crate::queue::job_blob("a", id, 1, &sha), bytes)
        .await
        .unwrap();
    let done = json!({"worker_id":"folder","worker_key":"k","attempt":1,"status":"completed",
        "fold":{"kind":"base","bucket_bits":0,"rewritten":[0],"rows":1,"records":1,
        "files":[{"upload_id":sha,"bucket":0,"ordinal":0,"rows":1,"records":1}]}});
    assert_eq!(
        s.fold_complete(id, &done).await.unwrap()["status"],
        "completed"
    );
    let next = s.claim_fold(&req).await.unwrap().unwrap();
    assert_eq!(next["dataset_job"]["version"], 2);
    assert_eq!(next["dataset_job"]["delta"], json!([]));
    assert_eq!(
        s.folded_plan("a", "ds_a", 1).await.unwrap().unwrap()["deltas"][0]["key"],
        "ws/a/delta.parquet"
    );
    // A worker holding a valid lease cannot publish a plan whose owner changed.
    let next_id = next["id"].as_str().unwrap();
    client.execute(
        "UPDATE grad_jobs SET payload=jsonb_set(payload,'{fold,workspace_id}',to_jsonb('b'::text)) WHERE id=$1",
        &[&next_id],
    ).await.unwrap();
    let kind = if next["dataset_job"]["mode"] == "major" {
        "base"
    } else {
        "delta"
    };
    let done = json!({"worker_id":"folder","worker_key":"k","attempt":1,"status":"completed",
        "fold":{"kind":kind,"bucket_bits":0,"rows":0,"records":0,"files":[]}});
    assert_eq!(
        s.fold_complete(next_id, &done).await.unwrap()["status"],
        "failed"
    );
    assert_eq!(
        s.dataset("a", "wide").await.unwrap().unwrap()["ready_version"],
        1
    );
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn provider_queries_only_retain_requested_records() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let (source, _) = s
        .add_source(
            "a",
            "traces",
            &json!({"provider":{"kind":"gradiated","filters":{}}}),
            None,
        )
        .await
        .unwrap();
    let rows = vec![
        json!({"id":"first","prompt":"one"}),
        json!({"id":"second","prompt":"two"}),
    ];
    s.push_records("a", "traces", &rows, json!({}), None)
        .await
        .unwrap();
    let client = s.client().await.unwrap();
    client
        .batch_execute("UPDATE grad_dataset_parts SET bytes=40000000")
        .await
        .unwrap();
    s.sync_source("a", source["id"].as_str().unwrap(), json!({}))
        .await
        .unwrap();
    let claim = s
        .claim_import(&json!({"worker_key":"k","worker_id":"w"}))
        .await
        .unwrap()
        .unwrap();
    let id = claim["id"].as_str().unwrap();
    assert!(s
        .source_records("a", id, 1, Some(&Default::default()))
        .await
        .unwrap()
        .is_empty());
    let keys = ["second"].into_iter().collect();
    assert_eq!(
        s.source_records("a", id, 1, Some(&keys)).await.unwrap(),
        vec![rows[1].clone()]
    );
    // Without a fold, filtered reads must still check the part before opening it.
    let original: String = client
        .query_one("SELECT key FROM grad_dataset_parts", &[])
        .await
        .unwrap()
        .get(0);
    let bytes = segments::encode(&rows, false).unwrap();
    let foreign = format!("{}/{}.parquet", blobs::hash("b"), blobs::hash(&bytes));
    s.objects().unwrap().put(&foreign, bytes).await.unwrap();
    client
        .execute("UPDATE grad_dataset_parts SET key=$1", &[&foreign])
        .await
        .unwrap();
    assert!(matches!(
        s.source_records("a", id, 1, Some(&keys)).await,
        Err(StoreError::InvalidPart)
    ));
    client
        .execute("UPDATE grad_dataset_parts SET key=$1", &[&original])
        .await
        .unwrap();
    // Same pin after compaction. Now the raw inputs must not be read.
    client.batch_execute("UPDATE grad_datasets SET ready_version=0; UPDATE grad_dataset_versions SET state='pending',ready_at=NULL").await.unwrap();
    s.recover_pending_datasets().await.unwrap();
    fold_as_worker(s, &rows, 2).await;
    client
        .batch_execute("UPDATE grad_dataset_parts SET key='never-read'")
        .await
        .unwrap();
    assert_eq!(
        s.source_records("a", id, 1, Some(&keys)).await.unwrap(),
        vec![rows[1].clone()]
    );
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn preview_charges_repeated_payloads_across_parts() {
    let rows = vec![json!({"id":"one","prompt":"x".repeat(8192)}); 8];
    let bytes = segments::encode(&rows, false).unwrap();
    let (_, left) = segments::preview_rows(bytes.clone(), 100_000)
        .await
        .unwrap();
    assert!(matches!(
        segments::preview_rows(bytes, left).await,
        Err(StoreError::PreviewTooLarge)
    ));
}

#[test]
fn single_import_has_hard_fold_limits() {
    use crate::datasets::import_fits;
    assert!(import_fits(1, 1, 1));
    assert!(!import_fits(10001, 1, 1));
    assert!(!import_fits(1, 128_000_001, 1));
    assert!(!import_fits(1, 1, i64::MAX));
}

#[tokio::test]
async fn rejected_incremental_sync_preserves_pending_full_sync() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let input = json!({"provider":{"kind":"gradiated","filters":{}}});
    let (source, _) = s.add_source("a", "traces", &input, None).await.unwrap();
    let id = source["id"].as_str().unwrap();
    let client = s.client().await.unwrap();
    client.batch_execute("UPDATE grad_datasets SET version=1,ready_version=1,record_count=1 WHERE name='traces';
        INSERT INTO grad_dataset_versions(dataset_id,version,state,created_at,ready_at) SELECT id,1,'ready',now(),now() FROM grad_datasets;
        INSERT INTO grad_dataset_parts(dataset_id,version,key,count,created_at,format)
        SELECT id,1,'legacy.jsonl.gz',1,now(),'jsonl' FROM grad_datasets;").await.unwrap();
    s.sync_source("a", id, json!({})).await.unwrap();
    client
        .batch_execute("UPDATE grad_sources SET pending_full=true")
        .await
        .unwrap();
    let req = json!({"worker_id":"test","worker_key":"test"});
    assert!(s.claim_import(&req).await.unwrap().is_none());
    let next = client.query_one("SELECT id FROM grad_jobs WHERE kind='import' AND status='queued' AND payload#>>'{source,full}'='true'", &[]).await.unwrap();
    // A provider rescan is still a merge. It must not bypass the same bad
    // JSONL input that failed the previous incremental attempt.
    assert!(s.claim_import(&req).await.unwrap().is_none());
    assert_eq!(
        client
            .query_one(
                "SELECT status FROM grad_jobs WHERE id=$1",
                &[&next.get::<_, String>(0)]
            )
            .await
            .unwrap()
            .get::<_, String>(0),
        "failed"
    );
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn a_source_sync_waits_for_its_dataset_to_fold() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let input = json!({"provider":{"kind":"gradiated","filters":{}}});
    let (source, _) = s.add_source("a", "traces", &input, None).await.unwrap();
    let source_id = source["id"].as_str().unwrap();
    s.push_records(
        "a",
        "traces",
        &[json!({"id":"x","prompt":"one"})],
        json!({}),
        None,
    )
    .await
    .unwrap();
    // An import's version 2 waits for its fold.
    let client = s.client().await.unwrap();
    client.batch_execute(
        "UPDATE grad_datasets SET version=2 WHERE name='traces';
         INSERT INTO grad_dataset_versions(dataset_id,version,created_at) SELECT id,2,now() FROM grad_datasets WHERE name='traces';"
    ).await.unwrap();
    s.sync_source("a", source_id, json!({})).await.unwrap();
    let req = json!({"worker_id":"test","worker_key":"test"});
    assert!(
        s.claim_import(&req).await.unwrap().is_none(),
        "it would pin a version behind the head"
    );
    client
        .execute(
            "UPDATE grad_jobs SET created_at=now()-interval '16 minutes' WHERE kind='import'",
            &[],
        )
        .await
        .unwrap();
    assert!(s.claim_import(&req).await.unwrap().is_none());
    assert_eq!(
        client
            .query_one("SELECT status FROM grad_jobs WHERE kind='import'", &[])
            .await
            .unwrap()
            .get::<_, String>(0),
        "queued"
    );
    client.execute("UPDATE grad_dataset_versions SET created_at=now()-interval '16 minutes' WHERE state='pending'", &[]).await.unwrap();
    client.batch_execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,payload,created_at,updated_at,lease_expires_at)
        SELECT 'slow-fold',workspace_id,'dataset','running',3,jsonb_build_object('dataset_id',id,'op','fold'),now(),now(),now()+interval '1 minute' FROM grad_datasets WHERE name='traces'").await.unwrap();
    assert!(s.claim_import(&req).await.unwrap().is_none());
    assert_eq!(
        client
            .query_one("SELECT status FROM grad_jobs WHERE kind='import'", &[])
            .await
            .unwrap()
            .get::<_, String>(0),
        "queued"
    );
    client
        .batch_execute("DELETE FROM grad_jobs WHERE id='slow-fold'")
        .await
        .unwrap();
    client.batch_execute("UPDATE grad_jobs SET payload=payload||'{\"continuation\":true}'::jsonb WHERE kind='import'").await.unwrap();
    assert!(s.claim_import(&req).await.unwrap().is_none());
    assert_eq!(
        client
            .query_one("SELECT status FROM grad_jobs WHERE kind='import'", &[])
            .await
            .unwrap()
            .get::<_, String>(0),
        "queued"
    );
    client.batch_execute("UPDATE grad_jobs SET created_at=now()-interval '25 hours' WHERE kind='import';
        UPDATE grad_dataset_versions SET created_at=now()-interval '25 hours' WHERE state='pending'").await.unwrap();
    assert!(s.claim_import(&req).await.unwrap().is_none());
    assert_eq!(
        client
            .query_one("SELECT consecutive_failures FROM grad_sources", &[])
            .await
            .unwrap()
            .get::<_, i32>(0),
        0
    );
    let failed = client
        .query_one(
            "SELECT status,last_error FROM grad_jobs WHERE kind='import'",
            &[],
        )
        .await
        .unwrap();
    assert_eq!(failed.get::<_, String>(0), "failed");
    assert!(failed.get::<_, String>(1).contains("pending"));
    s.sync_source("a", source_id, json!({})).await.unwrap();
    client
        .execute(
            "UPDATE grad_datasets SET ready_version=2 WHERE name='traces'",
            &[],
        )
        .await
        .unwrap();
    // A long push holds the row lock until it commits. Claims use the last
    // committed pin, and completion fences a concurrent version change.
    client
        .batch_execute("BEGIN; SELECT id FROM grad_datasets FOR UPDATE")
        .await
        .unwrap();
    let job = tokio::time::timeout(std::time::Duration::from_secs(2), s.claim_import(&req))
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    client.batch_execute("ROLLBACK").await.unwrap();
    let id = job["id"].as_str().unwrap();
    assert_eq!(
        s.source_worker_spec("a", id).await.unwrap()["dataset_version"],
        2
    );
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn busy_dataset_retries_do_not_count_as_source_failures() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let input = json!({"provider":{"kind":"gradiated","filters":{}}});
    let (source, _) = s.add_source("a", "traces", &input, None).await.unwrap();
    let id = source["id"].as_str().unwrap();
    let job = s.sync_source("a", id, json!({"full":true})).await.unwrap();
    for attempt in 1..=3 {
        let req = json!({"worker_id":"test","worker_key":"test","attempt":attempt,"status":"abandoned","error_code":"source_dataset_busy"});
        s.claim_import(&req).await.unwrap().unwrap();
        let result = s
            .import_complete(job["id"].as_str().unwrap(), &req)
            .await
            .unwrap();
        assert_eq!(
            result["status"],
            if attempt < 3 { "queued" } else { "failed" }
        );
    }
    assert_eq!(s.source("a", id).await.unwrap()["consecutive_failures"], 0);
    db.cleanup().await;
}

#[tokio::test]
async fn credential_rotation_preserves_concurrent_updates_and_wrapped_keys() {
    let Some(db) = Database::new().await else {
        return;
    };
    let store = &db.store;
    store.migrate().await.unwrap();
    let sealed = |n: u8| sources::Sealed {
        key_id: "kms:old".into(),
        nonce: vec![n; 12],
        ciphertext: vec![n; 32],
        wrapped_key: Some(vec![n; 48]),
    };
    store
        .insert_integration(
            "team",
            "int_test",
            None,
            "langsmith",
            "https://example.test",
            Some(&sealed(1)),
        )
        .await
        .unwrap();
    let binding = store.binding("team", "int_test").await.unwrap();
    assert_eq!(
        binding.encrypted.as_ref().unwrap().wrapped_key,
        sealed(1).wrapped_key
    );
    let stale = store
        .secrets_for_rotation("kms:new", "", 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    store
        .rotate_integration("team", &binding, &binding.host, Some(&sealed(2)))
        .await
        .unwrap();
    let next = sources::Sealed {
        key_id: "kms:new".into(),
        wrapped_key: Some(vec![3; 48]),
        ..sealed(2)
    };
    assert!(!store.replace_sealed(&stale, &next).await.unwrap());
    let latest = store
        .secrets_for_rotation("kms:new", "", 1)
        .await
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(latest.sealed.wrapped_key, sealed(2).wrapped_key);
    assert!(store.replace_sealed(&latest, &next).await.unwrap());
    assert!(store
        .secrets_for_rotation("kms:new", "", 1)
        .await
        .unwrap()
        .is_empty());
    let binding = store.binding("team", "int_test").await.unwrap();
    assert_eq!(binding.encrypted.unwrap().wrapped_key, next.wrapped_key);
    db.cleanup().await;
}

#[tokio::test]
async fn source_sync_queue_is_serialized_and_checkpoints_stay_private() {
    let Some(db) = Database::new().await else {
        return;
    };
    let store = &db.store;
    store.migrate().await.unwrap();
    let ws = "workspace";
    let sealed = sources::Sealed {
        wrapped_key: None,
        key_id: "key".into(),
        nonce: vec![0; 12],
        ciphertext: vec![1; 32],
    };
    let integration = store
        .insert_integration(
            ws,
            "int_fixture",
            None,
            "langsmith",
            "https://example.test",
            Some(&sealed),
        )
        .await
        .unwrap();
    assert_eq!(integration["status"], "pending");
    assert!(integration.get("secret_name").is_none());
    assert_eq!(
        store
            .integrations(ws, Some("langsmith"), &RunQuery::default())
            .await
            .unwrap()["data"][0],
        integration
    );
    assert!(store
        .integration("other", "langsmith")
        .await
        .unwrap()
        .is_none());
    let binding = store.binding(ws, "int_fixture").await.unwrap();
    store.check_integration(ws, &binding, None).await.unwrap();
    assert!(matches!(
        store
            .rotate_integration(ws, &binding, "https://changed.example", None)
            .await,
        Err(StoreError::Conflict)
    ));
    let input = json!({"provider":{"kind":"langsmith","integration":"langsmith","integration_id":"int_fixture","filters":{}},"schedule":"*/5 * * * *"});
    let (source, replayed) = store
        .add_source(ws, "traces", &input, Some("replay"))
        .await
        .unwrap();
    assert!(!replayed);
    assert!(
        store
            .add_source(ws, "traces", &input, Some("replay"))
            .await
            .unwrap()
            .1
    );
    let id = source["id"].as_str().unwrap();
    assert_eq!(
        store
            .sources(ws, Some("traces"), &RunQuery::default())
            .await
            .unwrap()["data"][0],
        source
    );
    assert_eq!(
        store.integration_usage(ws, "int_fixture").await.unwrap()["count"],
        1
    );
    assert!(matches!(
        store.remove_integration(ws, "langsmith").await,
        Err(StoreError::Conflict)
    ));
    let patch =
        json!({"filters":{"tags":["prod"]},"max_records_per_sync":8,"max_records_per_day":4});
    assert_eq!(
        store.patch_source(ws, id, &patch).await.unwrap()["provider"]["filters"],
        patch["filters"]
    );
    // Make both requests wait for the same row before either can enqueue.
    // A cold connection pool otherwise tends to serialize them by accident.
    let mut blocker = store.client().await.unwrap();
    let lock = blocker.transaction().await.unwrap();
    lock.query_one("SELECT id FROM grad_sources WHERE id=$1 FOR UPDATE", &[&id])
        .await
        .unwrap();
    let release = async {
        const WAITERS: &str = "SELECT count(DISTINCT pid) FROM pg_locks
            WHERE relation='grad_sources'::regclass AND cardinality(pg_blocking_pids(pid))>0";
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            while lock.query_one(WAITERS, &[]).await.unwrap().get::<_, i64>(0) < 2 {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("both sync requests must contend for the source");
        lock.commit().await.unwrap();
    };
    let (a, b, ()) = tokio::join!(
        store.sync_source(ws, id, json!({})),
        store.sync_source(ws, id, json!({})),
        release
    );
    let first = a.unwrap();
    let second = b.unwrap();
    assert_eq!(first["id"], second["id"]);
    let mut dispositions =
        [&first, &second].map(|r| r["sync_request"]["disposition"].as_str().unwrap());
    dispositions.sort();
    assert_eq!(dispositions, ["active", "queued"]);
    let job = first["id"].as_str().unwrap();
    // A scheduled tick must also respect the active manual sync.
    blocker
        .execute(
            "UPDATE grad_sources SET next_sync_at=now() WHERE id=$1",
            &[&id],
        )
        .await
        .unwrap();
    store.schedule_sources().await.unwrap();
    let jobs: i64 = blocker
        .query_one(
            "SELECT count(*) FROM grad_jobs WHERE payload->'source'->>'source_id'=$1",
            &[&id],
        )
        .await
        .unwrap()
        .get(0);
    assert_eq!(jobs, 1);
    drop(blocker);
    store
        .sync_source(ws, id, json!({"full":true}))
        .await
        .unwrap();
    let mut request = json!({"worker_key":"test","worker_id":"unit","attempt":1});
    let claim = store.claim_import(&request).await.unwrap().unwrap();
    assert_eq!(claim["id"], job);
    let spec = store.source_worker_spec(ws, job).await.unwrap();
    assert_eq!(spec["max_records"], 4);
    assert_eq!(spec["dataset_version"], 0);
    request["status"] = json!("completed");
    request["import_summary"] = json!({"traces":1,"watermark":{"next":"private"},"sync":{"has_more":false,"checkpoint":{"next":"private"}}});
    let completed = store.import_complete(job, &request).await.unwrap();
    assert!(!completed.to_string().contains("private"));
    let next = store.claim_import(&request).await.unwrap().unwrap();
    let next_id = next["id"].as_str().unwrap();
    assert_ne!(job, next_id);
    let spec = store.source_worker_spec(ws, next_id).await.unwrap();
    assert_eq!(spec["max_records"], 3);
    assert_eq!(spec["full"], true);
    assert_eq!(spec["merge_watermark"]["next"], "private");
    assert!(spec["watermark"].is_null());
    request["status"] = json!("failed");
    store.import_complete(next_id, &request).await.unwrap();
    let detail = store.source(ws, id).await.unwrap();
    assert_eq!(detail["consecutive_failures"], 1);
    assert!(!detail.to_string().contains("private"));
    let retry = store.sync_source(ws, id, json!({})).await.unwrap();
    assert_eq!(retry["sync_request"]["disposition"], "reused");
    store.delete_source(ws, id).await.unwrap();
    store.remove_integration(ws, "langsmith").await.unwrap();
    db.cleanup().await;
}

#[tokio::test]
async fn queue_admission_and_fair_claims_across_replicas() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let limits = QueueLimits {
        queued: 3,
        train: 1,
        import: 2,
        ..Default::default()
    };
    let s = db.store.clone().with_queue_limits(limits);
    let mut url = Url::parse(&std::env::var("GRAD_TEST_DATABASE_URL").unwrap()).unwrap();
    url.query_pairs_mut()
        .append_pair("options", &format!("-csearch_path={}", db.schema));
    let replica = Store::connect_lazy(url.as_str())
        .unwrap()
        .with_queue_limits(limits);

    s.create_dataset("a", "examples", &json!({})).await.unwrap();
    s.append_records("a", "examples", &[json!({"prompt":"one"})], None)
        .await
        .unwrap();
    let ds = s
        .dataset_records("a", "examples", None)
        .await
        .unwrap()
        .unwrap();
    let mut config = plan("first");
    config["min_gpu_memory_gb"] = json!(120);
    let run = s
        .create_run("a", &ds, &config, None, Some("stable"))
        .await
        .unwrap();
    let mut second = config.clone();
    second["min_gpu_memory_gb"] = json!(140);
    s.create_run("a", &ds, &second, None, None).await.unwrap();
    // Only the first run fits the workspace cap, even before a claim.
    assert_eq!(
        s.metrics_snapshot(false).await.unwrap().kinds["train"].queued_gpu_gb,
        120.
    );
    let payload = json!({"dataset":"examples","source":{"kind":"hf","repo":"example/data"}});
    let creates = tokio::join!(
        s.queue_import("a", &payload, Some("one")),
        replica.queue_import("a", &payload, Some("two"))
    );
    let (ok, refused) = if creates.0.is_ok() {
        creates
    } else {
        (creates.1, creates.0)
    };
    assert!(matches!(refused, Err(StoreError::QueueLimit { limit: 3 })));
    let first = ok.unwrap();
    // Idempotent retries must still resolve even at the limit.
    assert_eq!(
        replica
            .create_run("a", &ds, &config, None, Some("stable"))
            .await
            .unwrap()["id"],
        run["id"]
    );
    let req = json!({"worker_id":"w","worker_key":"key","lease_seconds":120});
    let mut portable = req.clone();
    portable["worker_id"] = json!("portable-worker");
    portable["capabilities"] = json!(["portable_sft_v1", "dataset_provider_snapshots"]);
    for models in ["", "other"] {
        let restricted = s.clone().with_legacy_models(models);
        assert!(restricted
            .claim_training(&restricted.worker_claim(&portable).unwrap())
            .await
            .unwrap()
            .is_none());
    }
    let approved = s.clone().with_legacy_models("other, tiny");
    let restricted_claim = approved.worker_claim(&portable).unwrap();
    let claim = replica.worker_claim(&req).unwrap();
    let (a, b) = tokio::join!(
        approved.claim_training(&restricted_claim),
        replica.claim_training(&claim)
    );
    let claimed: Vec<_> = [a.unwrap(), b.unwrap()].into_iter().flatten().collect();
    assert_eq!(claimed.len(), 1);
    assert_eq!(claimed[0]["id"], run["id"]);
    assert_eq!(
        s.metrics_snapshot(false).await.unwrap().kinds["train"].queued_gpu_gb,
        0.
    );
    let mut holder = replica.client().await.unwrap();
    let tx = holder.transaction().await.unwrap();
    tx.query_one(
        "SELECT pg_advisory_xact_lock(72419032, hashtext('train'))",
        &[],
    )
    .await
    .unwrap();
    let poll = tokio::time::timeout(std::time::Duration::from_secs(2), s.claim_run("local")).await;
    tx.commit().await.unwrap();
    assert!(poll.unwrap().unwrap().is_none());

    s.client()
        .await
        .unwrap()
        .execute(
            "UPDATE grad_jobs SET lease_expires_at=now()-interval '1 second' WHERE id=$1",
            &[&run["id"].as_str().unwrap()],
        )
        .await
        .unwrap();
    // Lease loss exhausts the last attempt. Skip this row before ranking.
    let client = s.client().await.unwrap();
    client
        .execute(
            "UPDATE grad_jobs SET failed_attempts=max_attempts-1 WHERE id=$1",
            &[&run["id"].as_str().unwrap()],
        )
        .await
        .unwrap();
    let snapshot = s.metrics_snapshot(false).await.unwrap();
    let eligible = &snapshot.kinds["train"];
    assert_eq!(eligible.queued_gpu_gb, 140.);
    assert_eq!(eligible.jobs["queued"], 1);
    assert_eq!(eligible.open, 1);
    assert_eq!(eligible.over_limit, 0);
    client
        .execute(
            "UPDATE grad_jobs SET failed_attempts=0 WHERE id=$1",
            &[&run["id"].as_str().unwrap()],
        )
        .await
        .unwrap();
    drop(client);
    let snapshot = s.metrics_snapshot(false).await.unwrap();
    assert_eq!(snapshot.kinds["train"].queued_gpu_gb, 120.);
    assert_eq!(snapshot.kinds["train"].open, 1);
    assert_eq!(snapshot.kinds["train"].over_limit, 1);
    let retry = replica.claim_training(&claim).await.unwrap().unwrap();
    assert_eq!(retry["id"], run["id"]);
    assert_eq!(retry["attempt"], 2);
    let replay = s.claim_training(&claim).await.unwrap().unwrap();
    assert_eq!(replay["id"], retry["id"]);
    assert_eq!(replay["attempt"], retry["attempt"]);
    assert_eq!(
        s.run("a", run["id"].as_str().unwrap())
            .await
            .unwrap()
            .unwrap()["last_interruption"]["reason"],
        "lease_lost"
    );
    assert_eq!(
        s.claim_import(&req).await.unwrap().unwrap()["id"],
        first["id"]
    );
    let replay = replica.claim_import(&req).await.unwrap().unwrap();
    assert_eq!(replay["id"], first["id"]);
    assert_eq!(replay["attempt"], 1);
    let mut req = req;
    req["worker_id"] = json!("next-worker");
    // The older queued import in a waits for b's first turn even though a
    // remains under its running cap. Jobs from other pools do not count.
    let second = s.queue_import("a", &payload, None).await.unwrap();
    s.queue_import("a", &payload, None).await.unwrap();
    let later = s.queue_import("b", &payload, None).await.unwrap();
    assert_eq!(
        replica.claim_import(&req).await.unwrap().unwrap()["id"],
        later["id"]
    );
    req["worker_id"] = json!("third-worker");
    assert_eq!(
        s.claim_import(&req).await.unwrap().unwrap()["id"],
        second["id"]
    );
    req["worker_id"] = json!("fourth-worker");
    assert!(replica.claim_import(&req).await.unwrap().is_none());
    let snap = s.metrics_snapshot(false).await.unwrap();
    assert_eq!(snap.kinds["train"].over_limit, 1);
    assert_eq!(snap.kinds["import"].over_limit, 1);
    assert_eq!(snap.kinds["import"].open, 3);
    let id = run["id"].as_str().unwrap();
    s.cancel_run("a", id).await.unwrap();
    s.queue_import("a", &payload, None).await.unwrap();
    assert!(matches!(
        s.resume_training("a", id, None).await,
        Err(StoreError::QueueLimit { limit: 3 })
    ));
    assert_eq!(
        s.run("a", id).await.unwrap().unwrap()["status"],
        "cancelled"
    );
    // An expired interactive trainer is terminal even with attempts remaining.
    s.client().await.unwrap().batch_execute(
        "INSERT INTO grad_jobs (id,workspace_id,kind,status,attempt,max_attempts,payload,min_gpu_memory_gb,lease_expires_at,created_at,updated_at)
         VALUES ('expired','a','trainer','running',1,3,'{}',120,now()-interval '1 second',now(),now()),
                ('ready','a','trainer','queued',0,3,'{}',16,NULL,now(),now())"
    ).await.unwrap();
    let snapshot = s.metrics_snapshot(false).await.unwrap();
    let eligible = &snapshot.kinds["trainer"];
    assert_eq!(eligible.queued_gpu_gb, 16.);
    assert_eq!(eligible.jobs["queued"], 1);
    assert_eq!(eligible.open, 1);
    assert_eq!(eligible.over_limit, 0);
    db.cleanup().await;
}

#[tokio::test]
async fn folded_dataset_plan_uses_pinned_files_without_reading_ingest_parts() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let client = s.client().await.unwrap();
    // There are deliberately no local blobs. A pinned plan needs only the
    // fold metadata, even when a newer head and many millions of rows exist.
    client.batch_execute(
        "INSERT INTO grad_datasets(id,workspace_id,name,version,ready_version,record_count,created_at,updated_at)
         VALUES('ds_a','a','folded',3,3,94000000,now(),now());
         INSERT INTO grad_dataset_folds(id,dataset_id,kind,version,bucket_bits,rows,records,bytes,created_at)
         VALUES('base','ds_a','base',1,6,94000000,94000000,123,now()),
               ('delta','ds_a','delta',2,6,1,1,20,now());
         INSERT INTO grad_dataset_fold_files(fold_id,bucket,ordinal,key,rows,records,bytes)
         VALUES('base',2,0,'ws/a/third',8,8,88),('base',0,1,'ws/a/second',2,2,11),('base',0,0,'ws/a/first',1,1,10),
               ('delta',2,0,'ws/a/update',1,1,20);
         INSERT INTO grad_dataset_versions(dataset_id,version,state,record_count,base_fold,delta_fold,created_at)
         VALUES('ds_a',1,'ready',94000000,'base',NULL,now()),('ds_a',2,'ready',94000001,'base','delta',now()),
               ('ds_a',3,'ready',94000000,NULL,NULL,now());
         INSERT INTO grad_dataset_parts(dataset_id,version,key,count,created_at,format)
         VALUES('ds_a',1,'unavailable-ingest-file',94000000,now(),'parquet');"
    ).await.unwrap();
    let plan = s.dataset_plan("a", "ds_a", 2).await.unwrap();
    assert_eq!(plan["record_count"], 94000001);
    assert_eq!(plan["bucket_bits"], 6);
    assert_eq!(plan["version"], 2);
    assert_eq!(
        plan["base"][0],
        json!({"key":"ws/a/first","bucket":0,"rows":1,"bytes":10})
    );
    assert_eq!(plan["base"][1]["key"], "ws/a/second");
    assert_eq!(plan["base"][2]["key"], "ws/a/third");
    assert_eq!(
        plan["deltas"],
        json!([{"key":"ws/a/update","bucket":2,"rows":1,"bytes":20}])
    );
    assert_eq!(
        s.dataset_plan("a", "ds_a", 1).await.unwrap()["deltas"],
        json!([])
    );
    assert!(matches!(
        s.dataset_plan("b", "ds_a", 2).await,
        Err(StoreError::NotFound)
    ));
    client
        .batch_execute("UPDATE grad_dataset_fold_files SET key='ws/b/update' WHERE fold_id='delta'")
        .await
        .unwrap();
    assert!(matches!(
        s.dataset_plan("a", "ds_a", 2).await,
        Err(StoreError::InvalidPart)
    ));
    db.cleanup().await;
}

#[tokio::test]
async fn legacy_dataset_scans_retire_without_stealing_live_leases_or_dropping_data() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let client = s.client().await.unwrap();
    client.batch_execute(
        "INSERT INTO grad_datasets(id,workspace_id,name,version,ready_version,record_count,metadata,created_at,updated_at)
         SELECT name,'a',name,1,0,0,jsonb_build_object('view',jsonb_build_object('source','src')),now(),now()
         FROM unnest(ARRAY['queued','active','expired','existing']) name;
         INSERT INTO grad_dataset_versions(dataset_id,version,created_at) SELECT id,1,now() FROM grad_datasets;
         INSERT INTO grad_dataset_parts(dataset_id,version,key,count,created_at,format)
         VALUES('existing',1,'preserve',1,now(),'parquet');
         INSERT INTO grad_jobs (id,workspace_id,kind,status,max_attempts,payload,worker_id,lease_expires_at,created_at,updated_at)
           SELECT name,'a','dataset',CASE WHEN name='queued' THEN 'queued' ELSE 'running' END,3,
             jsonb_build_object('dataset_id',id,'op','filter'),'worker',
             CASE WHEN name='active' THEN now()+interval '1 hour' ELSE now()-interval '1 hour' END,now(),now()
           FROM grad_datasets;
         INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,payload,created_at,updated_at)
         VALUES ('export','a','dataset','queued',3,jsonb_build_object('dataset_id','existing','op','export'),now(),now());"
    ).await.unwrap();
    let (a, b) = tokio::join!(s.recover_pending_datasets(), s.recover_pending_datasets());
    a.unwrap();
    b.unwrap();
    for name in ["queued", "expired"] {
        assert!(s.dataset("a", name).await.unwrap().is_none());
        s.create_dataset("a", name, &json!({})).await.unwrap();
    }
    for name in ["existing", "active"] {
        assert!(s.dataset("a", name).await.unwrap().is_some());
    }
    let export = s.export("a", "existing", "export").await.unwrap().unwrap();
    assert_eq!(export["status"], "failed");
    assert!(export["error"].as_str().unwrap().contains("Retry"));
    assert_eq!(client.query_one("SELECT count(*) FROM grad_jobs WHERE status='failed' AND worker_id IS NULL AND lease_expires_at IS NULL",&[]).await.unwrap().get::<_,i64>(0),4);
    client
        .execute(
            "UPDATE grad_jobs SET lease_expires_at=now() WHERE id='active' AND status='running'",
            &[],
        )
        .await
        .unwrap();
    s.recover_pending_datasets().await.unwrap();
    assert!(s.dataset("a", "active").await.unwrap().is_none());
    db.cleanup().await;
}

#[tokio::test]
async fn recovery_queues_folds_for_pending_versions_without_reading_parts() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let client = s.client().await.unwrap();
    for name in ["queued", "running", "unscheduled", "unfinished-view"] {
        s.create_dataset("a", name, &json!({})).await.unwrap();
        for prompt in ["old", "new"] {
            s.append_records("a", name, &[json!({"id":"one","prompt":prompt})], None)
                .await
                .unwrap();
        }
    }
    client.batch_execute(
        "UPDATE grad_dataset_versions SET state='pending',ready_at=NULL,record_count=NULL;
         UPDATE grad_datasets SET ready_version=0,record_count=2;
         UPDATE grad_datasets SET metadata='{\"view\":{}}' WHERE name='unfinished-view';
         INSERT INTO grad_jobs (id,workspace_id,kind,status,max_attempts,payload,created_at,updated_at,lease_expires_at)
           SELECT name, workspace_id,'dataset',CASE WHEN name='running' THEN 'running' ELSE 'queued' END,3,
             jsonb_build_object('dataset_id',id,'op',CASE WHEN name='unfinished-view' THEN 'filter' ELSE 'fold' END),
             now(),now(),CASE WHEN name='running' THEN now()+interval '1 hour' END
           FROM grad_datasets WHERE name<>'unscheduled';"
    ).await.unwrap();
    // No part can be read: a pass that queues folds never needs one.
    for entry in std::fs::read_dir(db.blobs.path()).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            std::fs::remove_dir_all(path).unwrap();
        } else {
            std::fs::remove_file(path).unwrap();
        }
    }
    // A version written before Parquet datasets has a part no fold reads.
    s.create_dataset("a", "legacy", &json!({})).await.unwrap();
    let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
    gz.write_all(b"{\"id\":\"one\",\"prompt\":\"jsonl\"}\n")
        .unwrap();
    s.objects()
        .unwrap()
        .put("ws/a/legacy.jsonl.gz", gz.finish().unwrap())
        .await
        .unwrap();
    s.create_dataset("a", "spent", &json!({})).await.unwrap();
    s.create_dataset("a", "obsolete", &json!({})).await.unwrap();
    // An older writer queued its fold an hour ago, and no worker claimed it.
    client.batch_execute(
        "UPDATE grad_datasets SET version=1 WHERE name='legacy';
         INSERT INTO grad_dataset_versions(dataset_id,version,created_at) SELECT id,1,now() FROM grad_datasets WHERE name='legacy';
         INSERT INTO grad_dataset_parts(dataset_id,version,key,count,created_at,format)
           SELECT id,1,'ws/a/legacy.jsonl.gz',1,now(),'jsonl' FROM grad_datasets WHERE name='legacy';
         INSERT INTO grad_jobs (id,workspace_id,kind,status,max_attempts,payload,created_at,updated_at)
           SELECT 'legacy-fold',workspace_id,'dataset','queued',3,jsonb_build_object('dataset_id',id,'op','fold'),
             now()-interval '1 hour',now()-interval '1 hour' FROM grad_datasets WHERE name='legacy';
         INSERT INTO grad_jobs (id,workspace_id,kind,status,attempt,max_attempts,payload,worker_id,worker_key,lease_expires_at,created_at,updated_at)
           SELECT 'spent',workspace_id,'dataset','running',3,3,jsonb_build_object('dataset_id',id,'op','fold'),'w','k',
             now()-interval '1 second',now(),now() FROM grad_datasets WHERE name='spent';
         INSERT INTO grad_jobs (id,workspace_id,kind,status,max_attempts,payload,created_at,updated_at)
           SELECT 'obsolete-fold',workspace_id,'dataset','queued',3,jsonb_build_object('dataset_id',id,'op','fold'),
             now()-interval '1 hour',now()-interval '1 hour' FROM grad_datasets WHERE name='obsolete';"
    ).await.unwrap();
    let (a, b) = tokio::join!(s.recover_pending_datasets(), s.recover_pending_datasets());
    a.unwrap();
    b.unwrap();
    let folds = |name: &'static str| {
        let client = &client;
        async move {
            client
                .query(
                    "SELECT j.status FROM grad_jobs j JOIN grad_datasets d ON d.id=j.payload->>'dataset_id'
                     WHERE d.name=$1 AND j.kind='dataset' AND j.payload->>'op'='fold' ORDER BY j.status",
                    &[&name],
                )
                .await
                .unwrap()
                .iter()
                .map(|r| r.get::<_, String>(0))
                .collect::<Vec<_>>()
        }
    };
    assert_eq!(folds("unscheduled").await, ["queued"]);
    assert_eq!(folds("queued").await, ["queued"]);
    assert_eq!(folds("running").await, ["running"]);
    assert!(
        folds("unfinished-view").await.is_empty(),
        "a view folds after its filter"
    );
    for name in ["queued", "running", "unscheduled", "unfinished-view"] {
        let dataset = s.dataset("a", name).await.unwrap().unwrap();
        assert_eq!(
            (
                dataset["version"].as_i64(),
                dataset["ready_version"].as_i64()
            ),
            (Some(2), Some(0))
        );
    }
    let legacy = s
        .dataset_records("a", "legacy", None)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        (legacy.version, legacy.records),
        (1, vec![json!({"id":"one","prompt":"jsonl"})])
    );
    assert_eq!(folds("legacy").await, ["completed"]);
    let spent = client
        .query_one("SELECT status FROM grad_jobs WHERE id='spent'", &[])
        .await
        .unwrap();
    assert_eq!(
        spent.get::<_, String>(0),
        "failed",
        "its last lease expired"
    );
    assert_eq!(
        folds("obsolete").await,
        ["completed"],
        "nothing was left to fold"
    );
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn local_cpu_defers_only_to_compatible_accelerators() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let s = db.store.clone().with_legacy_models("tiny");
    check_worker_presence(&s, &s).await;
    db.cleanup().await;
}

#[tokio::test]
async fn untouched_claims_preserve_idle_sessions_and_training_budgets() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = db.store.clone().with_job_policy(JobPolicy {
        max_preemptions: 2,
        ..JobPolicy::default()
    });
    s.migrate().await.unwrap();
    let pg = s.client().await.unwrap();
    // A parked session woke up, but its last pending request expired.
    pg.batch_execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,payload,created_at,updated_at)
        VALUES ('trainer','a','trainer','queued',3,'{}',now(),now());
        INSERT INTO grad_trainers(id,name,model,adapter,max_cost_usd,idle_timeout_s,max_seq_len,price_per_million_tokens,parked_at)
        VALUES ('trainer','trainer','test/tiny-qwen3','{}',1,60,128,0,now());").await.unwrap();
    let mut req = json!({"worker_id":"w","worker_key":"key","status":"abandoned","reason":"compute_reclaimed"});
    let claim = s
        .claim_trainer(&s.worker_claim(&req).unwrap())
        .await
        .unwrap()
        .unwrap();
    req["attempt"] = claim["attempt"].clone();
    let returned = s.trainer_complete("trainer", &req).await.unwrap();
    assert_eq!(returned["trainer"]["status"], "parked");
    assert!(s
        .claim_trainer(&s.worker_claim(&req).unwrap())
        .await
        .unwrap()
        .is_none());

    s.create_dataset("a", "train", &json!({})).await.unwrap();
    s.append_records("a", "train", &[json!({"prompt":"one"})], None)
        .await
        .unwrap();
    let ds = s
        .dataset_records("a", "train", None)
        .await
        .unwrap()
        .unwrap();
    let run = s
        .create_run("a", &ds, &plan("drain"), None, None)
        .await
        .unwrap();
    let id = run["id"].as_str().unwrap();
    // Untouched returns neither use nor reset the rolling preemption budget.
    for (unstarted, tokens, expected) in [(false, 0, 1), (true, 0, 1), (true, 0, 1), (true, 12, 2)]
    {
        let job = s
            .claim_training(&s.worker_claim(&req).unwrap())
            .await
            .unwrap()
            .unwrap();
        req["attempt"] = job["attempt"].clone();
        req["unstarted"] = json!(unstarted);
        if tokens > 0 {
            // Actual usage overrides a stale or incorrect worker flag.
            let lease = s.training_lease(id, &req).await.unwrap();
            s.flush_training_usage(&lease, tokens).await.unwrap();
        }
        s.interrupt_training(id, &req).await.unwrap();
        let row = pg
            .query_one(
                "SELECT status,preemptions,failed_attempts FROM grad_jobs WHERE id=$1",
                &[&id],
            )
            .await
            .unwrap();
        assert_eq!(row.get::<_, i32>(1), expected);
        assert_eq!(row.get::<_, i32>(2), 0);
        assert_eq!(
            row.get::<_, &str>(0),
            if expected == 2 { "failed" } else { "queued" }
        );
    }
    drop(pg);
    drop(s);
    db.cleanup().await;
}

#[tokio::test]
async fn maintenance_recovers_a_crashed_trainer_without_a_peer_claim() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    s.create_dataset("a", "train", &json!({})).await.unwrap();
    s.append_records("a", "train", &[json!({"prompt":"one"})], None)
        .await
        .unwrap();
    let ds = s
        .dataset_records("a", "train", None)
        .await
        .unwrap()
        .unwrap();
    let run = s
        .create_run("a", &ds, &plan("crash"), None, None)
        .await
        .unwrap();
    let id = run["id"].as_str().unwrap();
    let client = s.client().await.unwrap();
    client.batch_execute("INSERT INTO grad_worker_tokens(token_sha256,created_by,host_id,lease_id,kinds,expires_at,created_at)
        VALUES(repeat('c',64),'orchestrator:pool','host','lease',ARRAY['train','trainer'],now()+interval '1 hour',now())").await.unwrap();
    let key = internal::worker_key("orchestrator:pool", "host", "lease");
    let req = json!({"worker_id":"host-abc","worker_key":key,"lease_seconds":120});
    let claim = s.worker_claim(&req).unwrap();
    assert_eq!(s.claim_training(&claim).await.unwrap().unwrap()["id"], id);
    // The worker can die after saving a checkpoint with progress still in flight.
    let mut checkpoint = req.clone();
    checkpoint["attempt"] = json!(1);
    checkpoint["step"] = json!(2);
    checkpoint["upload_id"] = json!("d".repeat(64));
    checkpoint["tokens_processed"] = json!(20);
    let lease = s.training_lease(id, &checkpoint).await.unwrap();
    for _ in 0..2 {
        s.record_checkpoint(&lease, &checkpoint, "blob", 10)
            .await
            .unwrap();
    }

    // A conflicting save must roll back its usage along with the checkpoint.
    checkpoint["upload_id"] = json!("e".repeat(64));
    checkpoint["tokens_processed"] = json!(30);
    assert!(matches!(
        s.record_checkpoint(&lease, &checkpoint, "blob", 10).await,
        Err(StoreError::Conflict)
    ));

    s.metric(&lease, &json!({"step":1,"tokens":10}))
        .await
        .unwrap();
    assert_eq!(
        s.run("a", id).await.unwrap().unwrap()["tokens_processed"],
        20
    );
    let retire = || s.retire_idle_trainer("orchestrator:pool", "host", "lease");
    client
        .execute(
            "UPDATE grad_jobs SET lease_expires_at=now()-interval '1 second' WHERE id=$1",
            &[&id],
        )
        .await
        .unwrap();
    assert!(!retire().await.unwrap());
    s.maintain_jobs().await.unwrap();
    assert!(retire().await.unwrap());
    let row = client
        .query_one(
            "SELECT status,failed_attempts,worker_id IS NULL AND worker_key IS NULL
         FROM grad_jobs WHERE id=$1",
            &[&id],
        )
        .await
        .unwrap();
    assert_eq!(row.get::<_, &str>(0), "queued");
    assert_eq!(row.get::<_, i32>(1), 1);
    assert!(row.get::<_, bool>(2));
    assert_eq!(
        s.run("a", id).await.unwrap().unwrap()["last_interruption"]["reason"],
        "lease_lost"
    );
    let billed: i64 = client
        .query_one(
            "SELECT sum(tokens)::bigint FROM grad_usage WHERE ref_id=$1",
            &[&id],
        )
        .await
        .unwrap()
        .get(0);
    assert_eq!(billed, 20);
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn retirement_waits_for_inflight_claims_and_blocks_stale_requests() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let mut client = s.db().await.unwrap();
    client.batch_execute("INSERT INTO grad_worker_tokens(token_sha256,created_by,host_id,lease_id,kinds,expires_at,created_at)
        VALUES(repeat('a',64),'orchestrator:pool','host','lease',ARRAY['train','trainer'],now()+interval '1 hour',now())").await.unwrap();
    // DELETE must see a grant that was being issued when it arrived.
    let issuing = client.transaction().await.unwrap();
    issuing
        .query_one(
            "SELECT pg_advisory_xact_lock(72419034,hashtext('orchestrator:pool/rotate'))",
            &[],
        )
        .await
        .unwrap();
    issuing.execute("INSERT INTO grad_worker_tokens(token_sha256,created_by,host_id,lease_id,kinds,expires_at,created_at)
        VALUES(repeat('b',64),'orchestrator:pool','host','rotate',ARRAY['train'],now()+interval '1 hour',now())",&[]).await.unwrap();
    let mut revoking = Box::pin(s.revoke_worker_tokens("orchestrator:pool", "rotate"));
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(100), &mut revoking)
            .await
            .is_err()
    );
    issuing.commit().await.unwrap();
    assert_eq!(revoking.await.unwrap(), 1);
    let key = internal::worker_key("orchestrator:pool", "host", "lease");
    let retire = || s.retire_idle_trainer("orchestrator:pool", "host", "lease");
    let tx = client.transaction().await.unwrap();
    assert!(internal::lock_claim(&tx, &key).await.unwrap());
    let mut waiting = Box::pin(retire());
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(100), &mut waiting)
            .await
            .is_err()
    );
    tx.execute("INSERT INTO grad_jobs (id,workspace_id,kind,status,worker_key,worker_id,max_attempts,created_at,updated_at,lease_expires_at)
        VALUES ('job','example','train','running',$1,'host-abc',3,now(),now(),now()+interval '1 minute')",&[&key]).await.unwrap();
    tx.commit().await.unwrap();
    assert!(!waiting.await.unwrap());
    client
        .batch_execute(
            "UPDATE grad_jobs SET lease_expires_at=now()-interval '1 second' WHERE id='job'",
        )
        .await
        .unwrap();
    let renewal = client.transaction().await.unwrap();
    renewal
        .execute(
            "UPDATE grad_jobs SET lease_expires_at=now()+interval '60 seconds' WHERE id='job'",
            &[],
        )
        .await
        .unwrap();
    assert!(!retire().await.unwrap());
    renewal.commit().await.unwrap();
    assert!(!retire().await.unwrap());
    client
        .batch_execute("DELETE FROM grad_jobs WHERE id='job'")
        .await
        .unwrap();
    assert!(retire().await.unwrap());
    let tx = client.transaction().await.unwrap();
    assert!(!internal::lock_claim(&tx, &key).await.unwrap());
    tx.rollback().await.unwrap();
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn valkey_shares_worker_presence_across_replicas() {
    let Ok(url) = std::env::var("GRAD_TEST_REDIS_URL") else {
        return;
    };
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let replica = || db.store.clone().with_legacy_models("tiny").with_redis(&url);
    let primary = replica().await.unwrap();
    let mut other = replica().await.unwrap();
    // Two connections and independent in-process caches, like separate APIs.
    other.presence = Default::default();
    check_worker_presence(&primary, &other).await;
    db.cleanup().await;
}

async fn check_worker_presence(s: &Store, other_api: &Store) {
    s.create_dataset("a", "examples", &json!({})).await.unwrap();
    s.append_records("a", "examples", &[json!({"prompt":"one"})], None)
        .await
        .unwrap();
    let ds = s
        .dataset_records("a", "examples", None)
        .await
        .unwrap()
        .unwrap();
    let cpu = json!({"worker_id":"cpu","worker_key":"key","lease_seconds":120,
        "device":"cpu","capabilities":["local_cpu_fallback"]});
    let worker_id = new_id("gpu");
    let gpu = json!({"worker_id":worker_id,"worker_key":"key","lease_seconds":120,
        "gpu":{"memory_gb":16},"capabilities":["portable_sft_v1"]});
    let claim_cpu = s.worker_claim(&cpu).unwrap();
    let claim_gpu = s.worker_claim(&gpu).unwrap();
    other_api
        .observe_worker(&claim_gpu, &["train".into()])
        .await;

    let mut small = plan("eligible");
    small["min_gpu_memory_gb"] = json!(4);
    let first = s.create_run("a", &ds, &small, None, None).await.unwrap();
    assert!(s.claim_training(&claim_cpu).await.unwrap().is_none());
    let mut withdrawal = json!({"worker_id":worker_id,"worker_key":"other-key","kinds":[]});
    other_api
        .observe_worker(&s.worker_claim(&withdrawal).unwrap(), &[])
        .await;
    assert_eq!(
        s.compatible_gpus("train")
            .await
            .as_array()
            .unwrap()
            .iter()
            .filter(|w| w["worker"] == worker_id)
            .count(),
        1
    );
    withdrawal["worker_key"] = json!("key");
    other_api
        .observe_worker(&s.worker_claim(&withdrawal).unwrap(), &[])
        .await;
    s.record_heartbeat("run_example", &gpu).await;
    assert!(!other_api
        .compatible_gpus("train")
        .await
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w["worker"] == worker_id));
    other_api
        .observe_worker(&claim_gpu, &["train".into()])
        .await;
    let mut restricted = small.clone();
    restricted["resolved_config"]["model"] = json!("unsupported");
    let other = s
        .create_run("a", &ds, &restricted, None, None)
        .await
        .unwrap();
    assert_eq!(
        s.claim_training(&claim_cpu).await.unwrap().unwrap()["id"],
        other["id"]
    );
    assert_eq!(
        s.claim_training(&claim_gpu).await.unwrap().unwrap()["id"],
        first["id"]
    );
    let mut another = cpu.clone();
    another["worker_id"] = json!("cpu-2");
    let mut large = plan("large");
    large["min_gpu_memory_gb"] = json!(12);
    s.create_run("a", &ds, &large, None, None).await.unwrap();
    assert!(s
        .claim_training(&s.worker_claim(&another).unwrap())
        .await
        .unwrap()
        .is_none());
    let last = s.create_run("a", &ds, &small, None, None).await.unwrap();
    assert_eq!(
        s.claim_training(&s.worker_claim(&another).unwrap())
            .await
            .unwrap()
            .unwrap()["id"],
        last["id"]
    );
    let mut heartbeat = gpu;
    heartbeat["attempt"] = json!(1);
    heartbeat["stats"] = json!({"tokens_per_second":18.0, "gpu_utilization":0.4,
        "gpu_memory_used_bytes":12345, "phase":"training"});
    let job = first["id"].as_str().unwrap();
    other_api.record_heartbeat(job, &heartbeat).await;
    // A different attempt must not replace the leased attempt's stats.
    heartbeat["attempt"] = json!(2);
    heartbeat["stats"] = json!({"phase":"other", "tokens_per_second":200.0});
    other_api.record_heartbeat(job, &heartbeat).await;
    let snapshot = s.metrics_snapshot(false).await.unwrap();
    let train = &snapshot.kinds["train"];
    assert_eq!(train.tokens_per_second, 18.);
    assert_eq!(train.gpu_utilization, 0.4);
    assert_eq!(train.gpu_memory_used_bytes, 12345.);
    assert_eq!(train.worker_phases["training"], 1);
    s.observe_worker(&s.worker_claim(&withdrawal).unwrap(), &[])
        .await;
}

#[tokio::test]
async fn managed_embedding_claims_require_an_upgraded_worker() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    s.create_dataset("a", "pairs", &json!({})).await.unwrap();
    s.append_records(
        "a",
        "pairs",
        &[json!({"query":"one","positive":"two"})],
        None,
    )
    .await
    .unwrap();
    let ds = s
        .dataset_records("a", "pairs", None)
        .await
        .unwrap()
        .unwrap();
    let mut config = plan("embedding");
    config["resolved_config"]["recipe_kind"] = json!("embedding");
    config["resolved_config"]["model"] = json!("baai/bge-base-en-v1.5");
    config["min_gpu_memory_gb"] = json!(6);
    let run = s.create_run("a", &ds, &config, None, None).await.unwrap();
    let old =
        json!({"worker_id":"gpu","worker_key":"key","gpu":{"memory_gb":6},"recipes":["embedding"]});
    let mut new = old.clone();
    new["capabilities"] = json!(["encoder_trainer_v1"]);
    let old = s.worker_claim(&old).unwrap();
    let new = s.worker_claim(&new).unwrap();
    assert!(s.claim_training(&old).await.unwrap().is_none());
    assert_eq!(
        s.claim_training(&new).await.unwrap().unwrap()["id"],
        run["id"]
    );
    assert!(s.claim_training(&old).await.unwrap().is_none());
    assert_eq!(s.claim_training(&new).await.unwrap().unwrap()["attempt"], 1);
    s.cancel_run("a", run["id"].as_str().unwrap())
        .await
        .unwrap();

    // An idle old GPU must not suppress CPU fallback for a small encoder.
    config["resolved_config"]["model"] = json!("baai/bge-small-en-v1.5");
    config["min_gpu_memory_gb"] = json!(4);
    let small = s.create_run("a", &ds, &config, None, None).await.unwrap();
    let cpu = json!({"worker_id":"cpu","worker_key":"cpu","device":"cpu",
        "capabilities":["local_cpu_fallback","encoder_trainer_v1"]});
    let cpu = s.worker_claim(&cpu).unwrap();
    s.observe_worker(&new, &["train".into()]).await;
    assert!(s.claim_training(&cpu).await.unwrap().is_none());
    s.observe_worker(&old, &["train".into()]).await;
    assert_eq!(
        s.claim_training(&cpu).await.unwrap().unwrap()["id"],
        small["id"]
    );
    db.cleanup().await;
}

#[tokio::test]
async fn accelerator_claims_follow_memory_and_recipe_filters_independent_of_backend() {
    let Some(db) = Database::new().await else {
        return;
    };
    db.store.migrate().await.unwrap();
    let s = &db.store;
    s.create_dataset("a", "examples", &json!({})).await.unwrap();
    s.append_records("a", "examples", &[json!({"prompt":"one"})], None)
        .await
        .unwrap();
    let ds = s
        .dataset_records("a", "examples", None)
        .await
        .unwrap()
        .unwrap();
    // Exercise the real SQL picker with synthetic hardware and plans. All models
    // here deliberately fall outside the old portable worker allowlist.
    for backend in ["mps", "rocm", "xpu", "cuda"] {
        let request = json!({"worker_id":backend, "worker_key":"test-key","device":"gpu",
            "capabilities":[format!("backend_{backend}"),"dataset_provider_snapshots","encoder_trainer_v1"],
            "gpu":{"memory_gb":16}});
        let worker = s.worker_claim(&request).unwrap();
        assert!(worker.capabilities.interactive);
        for recipe in [
            "sft",
            "router",
            "dpo",
            "decision",
            "cartridge",
            "embedding",
            "distill",
            "reward",
            "grpo",
        ] {
            let mut config = plan("eligible");
            config["resolved_config"]["recipe_kind"] = json!(recipe);
            config["min_gpu_memory_gb"] = json!(8);
            let run = s.create_run("a", &ds, &config, None, None).await.unwrap();
            let id = run["id"].as_str().unwrap();
            let mut limited = request.clone();
            limited["recipes"] = json!(["other"]);
            assert!(s
                .claim_training(&s.worker_claim(&limited).unwrap())
                .await
                .unwrap()
                .is_none());
            limited["recipes"] = json!([recipe]);
            limited["gpu"]["memory_gb"] = json!(4);
            assert!(s
                .claim_training(&s.worker_claim(&limited).unwrap())
                .await
                .unwrap()
                .is_none());
            let job = s.claim_training(&worker).await.unwrap().unwrap();
            assert_eq!(job["id"], id);
            assert_eq!(job["run"]["recipe_kind"], recipe);
            s.cancel_run("a", id).await.unwrap();
        }
    }
    db.cleanup().await;
}

async fn queued_eval(s: &Store) {
    s.migrate().await.unwrap();
    s.push_records(
        "a",
        "demo",
        &[json!({"id":"x","prompt":"one"})],
        json!({}),
        None,
    )
    .await
    .unwrap();
    s.client().await.unwrap().batch_execute(
        "INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,created_at,updated_at)
            VALUES ('eval','a','eval','queued',2,now(),now());
         INSERT INTO grad_evals(id,name,models,model_targets,dataset_id,dataset_name,dataset_version,rubric,samples,temperature,max_tokens,pass_threshold)
            SELECT 'eval','demo','[\"m\"]','{}',id,name,version,'[]',1,0,100,0.5 FROM grad_datasets;
         INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,created_at,updated_at,waiting_on)
            VALUES ('dependent','a','train','queued',2,now(),now(),'eval');"
    ).await.unwrap();
}

#[tokio::test]
async fn final_scores_survive_a_crash_before_aggregation() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    queued_eval(s).await;
    let client = s.client().await.unwrap();
    client
        .batch_execute("UPDATE grad_jobs SET status='awaiting_scores' WHERE id='eval'")
        .await
        .unwrap();
    assert_eq!(
        s.set_eval_scores("a", "eval", &json!([])).await.unwrap(),
        (0, 0)
    );
    assert!(s.due_score_finalizations().await.unwrap().is_empty());
    client
        .batch_execute(
            "UPDATE grad_jobs SET updated_at=now()-interval '31 seconds' WHERE id='eval'",
        )
        .await
        .unwrap();
    assert_eq!(
        s.due_score_finalizations().await.unwrap(),
        vec![("a".to_owned(), "eval".to_owned())]
    );
    assert!(
        client
            .query_one(
                "SELECT updated_at<now()-interval '30 seconds' FROM grad_jobs WHERE id='eval'",
                &[]
            )
            .await
            .unwrap()
            .get::<_, bool>(0),
        "retries must not extend the expiry clock"
    );
    assert!(s.due_score_finalizations().await.unwrap().is_empty());
    drop(client);
    db.cleanup().await;
}

async fn claim_eval_attempt(s: &Store, attempt: i32) -> evals::Lease {
    let claim = s.claim_eval("worker", "key", 60).await.unwrap().unwrap();
    assert_eq!(claim["attempt"], attempt);
    evals::Lease {
        worker: "worker".into(),
        key: "key".into(),
        attempt,
    }
}

#[tokio::test]
async fn eval_handoffs_preserve_progress_and_fence_superseded_leases() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    queued_eval(s).await;
    let client = s.client().await.unwrap();
    let first = claim_eval_attempt(s, 1).await;
    s.abandon_eval("eval", &first, true, None).await.unwrap();
    assert_eq!(s.eval_closed_by("eval", &first).await.unwrap(), "a");
    let other = evals::Lease {
        worker: "other".into(),
        ..first.clone()
    };
    assert!(matches!(
        s.eval_closed_by("eval", &other).await,
        Err(StoreError::Conflict)
    ));
    let second = claim_eval_attempt(s, 2).await;
    assert!(matches!(
        s.eval_closed_by("eval", &first).await,
        Err(StoreError::Conflict)
    ));
    assert!(matches!(
        s.abandon_eval("eval", &first, false, None).await,
        Err(StoreError::Conflict)
    ));
    let row = json!({"task_index":0,"task_id":"x","model":"m","sample_index":0,"record":{},"input":[],"output":"yes","prompt_tokens":4});
    s.insert_eval_outputs("a", "eval", &evals::Guard::Worker(&second), vec![row])
        .await
        .unwrap();
    s.abandon_eval("eval", &second, true, None).await.unwrap();
    let third = claim_eval_attempt(s, 3).await;
    assert_eq!(s.eval_done("eval", &third).await.unwrap(), json!({"m":[0]}));
    let state: Value = client
        .query_one(
            "SELECT jsonb_build_array(preemptions,failed_attempts) FROM grad_jobs WHERE id='eval'",
            &[],
        )
        .await
        .unwrap()
        .get(0);
    assert_eq!(state, json!([0, 0]));
    let expire = "UPDATE grad_jobs SET lease_expires_at=now()-interval '1 second' WHERE id='eval'";
    client.execute(expire, &[]).await.unwrap();
    assert!(matches!(
        s.abandon_eval("eval", &third, true, None).await,
        Err(StoreError::Conflict)
    ));
    let fourth = claim_eval_attempt(s, 4).await;
    assert_eq!(
        s.eval_done("eval", &fourth).await.unwrap(),
        json!({"m":[0]})
    );
    client.execute(expire, &[]).await.unwrap();
    assert!(s.claim_eval("worker", "key", 60).await.unwrap().is_none());
    assert!(matches!(
        s.eval_closed_by("eval", &fourth).await,
        Err(StoreError::Conflict)
    ));
    let state: Value = client.query_one("SELECT jsonb_build_array(status,attempt,failed_attempts,(SELECT status FROM grad_jobs WHERE id='dependent')) FROM grad_jobs WHERE id='eval'",&[]).await.unwrap().get(0);
    assert_eq!(state, json!(["failed", 4, 2, "cancelled"]));
    db.cleanup().await;
}

#[tokio::test]
async fn eval_abandonment_spends_one_failure_per_attempt_and_settles_dependents() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    queued_eval(s).await;
    let first = claim_eval_attempt(s, 1).await;
    let (a, b) = tokio::join!(
        s.abandon_eval("eval", &first, false, Some("disconnected")),
        s.abandon_eval("eval", &first, false, Some("disconnected"))
    );
    assert!(matches!(
        (a, b),
        (Ok(()), Err(StoreError::Conflict)) | (Err(StoreError::Conflict), Ok(()))
    ));
    let second = claim_eval_attempt(s, 2).await;
    s.abandon_eval("eval", &second, false, Some("disconnected"))
        .await
        .unwrap();
    assert_eq!(s.eval_closed_by("eval", &second).await.unwrap(), "a");
    assert!(s.claim_eval("worker", "key", 60).await.unwrap().is_none());
    let state: Value = s.client().await.unwrap().query_one("SELECT jsonb_build_array(status,failed_attempts,preemptions,last_error LIKE '%disconnected%',(SELECT status FROM grad_jobs WHERE id='dependent')) FROM grad_jobs WHERE id='eval'",&[]).await.unwrap().get(0);
    assert_eq!(state, json!(["failed", 2, 0, true, "cancelled"]));
    db.cleanup().await;
}

#[tokio::test]
async fn eval_preemption_limit_is_independent_of_failure_budget() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    queued_eval(s).await;
    let client = s.client().await.unwrap();
    let limit = std::env::var("MAX_PREEMPTIONS")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .filter(|n| (1..=1000).contains(n))
        .unwrap_or(20);
    client
        .execute(
            "UPDATE grad_jobs SET attempt=$1,preemptions=$1 WHERE id='eval'",
            &[&(limit - 1)],
        )
        .await
        .unwrap();
    let lease = claim_eval_attempt(s, limit).await;
    s.abandon_eval("eval", &lease, true, None).await.unwrap();
    let state: Value = client.query_one(
        "SELECT jsonb_build_array(status,failed_attempts,preemptions) FROM grad_jobs WHERE id='eval'",
        &[]).await.unwrap().get(0);
    assert_eq!(state, json!(["failed", 0, limit]));
    db.cleanup().await;
}

#[tokio::test]
async fn busy_score_writeback_stages_patches_and_releases_the_lease() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    queued_eval(s).await;
    let lease = claim_eval_attempt(s, 1).await;
    let guard = evals::Guard::Worker(&lease);
    let report = json!({"summary":{},"scores":[],"gate":null,"patches":[{"id":"x","metadata":{"score_update":true},"scores":{"q":1.0}}]});
    let client = s.client().await.unwrap();
    client
        .batch_execute("UPDATE grad_evals SET mode='score'; UPDATE grad_datasets SET version=2")
        .await
        .unwrap();
    s.transition_eval("eval", &guard, "completed", None, Some(&report))
        .await
        .unwrap();
    assert_eq!(
        client
            .query_one(
                "SELECT scored_dataset_version FROM grad_evals WHERE id='eval'",
                &[]
            )
            .await
            .unwrap()
            .get::<_, i32>(0),
        3
    );
    assert_eq!(s.eval_closed_by("eval", &lease).await.unwrap(), "a");
    assert_eq!(
        s.dataset("a", "demo").await.unwrap().unwrap()["ready_version"],
        1
    );
    let pending = s.eval_by_id("a", "eval", None).await.unwrap();
    assert_eq!(pending["status"], "running");
    assert!(pending["scored_dataset_version"].is_null());
    assert!(pending["completed_at"].is_null());
    client
        .batch_execute("UPDATE grad_dataset_versions SET state='superseded' WHERE version=3")
        .await
        .unwrap();
    let superseded = s.eval_by_id("a", "eval", None).await.unwrap();
    assert_eq!(superseded["status"], "failed");
    assert!(superseded["scored_dataset_version"].is_null());
    client
        .batch_execute("UPDATE grad_dataset_versions SET state='pending' WHERE version=3")
        .await
        .unwrap();
    assert!(s.fold_first().await.unwrap());
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn eval_success_replays_after_releasing_worker_id() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    queued_eval(s).await;
    let lease = claim_eval_attempt(s, 1).await;
    s.transition_eval(
        "eval",
        &evals::Guard::Worker(&lease),
        "completed",
        None,
        None,
    )
    .await
    .unwrap();
    // The completed label eval releases the run waiting on it, claimable now.
    let released: bool = s
        .client()
        .await
        .unwrap()
        .query_one(
            "SELECT waiting_on IS NULL AND payload ? 'claimable_at' FROM grad_jobs WHERE id='dependent'",
            &[],
        )
        .await
        .unwrap()
        .get(0);
    assert!(released);
    assert_eq!(s.eval_closed_by("eval", &lease).await.unwrap(), "a");
    let other = evals::Lease {
        key: "other".into(),
        ..lease
    };
    assert!(matches!(
        s.eval_closed_by("eval", &other).await,
        Err(StoreError::Conflict)
    ));
    db.cleanup().await;
}

#[tokio::test]
async fn closing_a_run_selects_best_and_final_checkpoints() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    s.create_dataset("a", "train", &json!({})).await.unwrap();
    s.append_records("a", "train", &[json!({"prompt":"one"})], None)
        .await
        .unwrap();
    let ds = s
        .dataset_records("a", "train", None)
        .await
        .unwrap()
        .unwrap();
    for (name, metadata, best) in [
        ("loss", json!({"metric_name":"eval_loss"}), Some(3)),
        ("acc", json!({"metric_mode":"max"}), Some(1)),
        ("unscored", json!({}), None),
    ] {
        let run = s
            .create_run("a", &ds, &plan(name), None, None)
            .await
            .unwrap();
        let id = run["id"].as_str().unwrap();
        let mut req = json!({"worker_id":"w","worker_key":"key","lease_seconds":120});
        let job = s
            .claim_training(&s.worker_claim(&req).unwrap())
            .await
            .unwrap()
            .unwrap();
        req["attempt"] = job["attempt"].clone();
        let lease = s.training_lease(id, &req).await.unwrap();
        let mut saved = Vec::new();
        for (step, score) in [(1, 0.8), (2, 0.2), (3, 0.2), (4, 0.6)] {
            req["step"] = json!(step);
            req["upload_id"] = json!("c".repeat(64));
            req["metadata"] = metadata.clone();
            if best.is_some() {
                req["eval_score"] = json!(score);
            }
            let ckpt = s.record_checkpoint(&lease, &req, "blob", 10).await.unwrap();
            saved.push((step, ckpt["id"].as_str().unwrap().to_owned()));
        }
        if name == "acc" {
            s.cancel_run("a", id).await.unwrap();
        } else {
            s.stop_budget(&lease).await.unwrap();
        }
        for (step, ckpt) in saved {
            let data = s.checkpoint("a", &ckpt, None).await;
            if step == 1 && best != Some(step) {
                assert!(matches!(data, Err(StoreError::Conflict)));
                continue;
            }
            let data = data.unwrap();
            assert_eq!(
                data["expires_at"].is_null(),
                best == Some(step) || step == 4
            );
            assert_eq!(data["best"], best == Some(step), "{name} {step}");
            assert_eq!(data["final"], step == 4);
        }
    }
    db.cleanup().await;
}

#[tokio::test]
async fn cancelled_training_can_report_usage_once_without_extending_its_lease() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = db.store.clone().with_job_policy(JobPolicy {
        max_attempts: 7,
        event_days: 2,
        ..JobPolicy::default()
    });
    s.migrate().await.unwrap();
    s.create_dataset("a", "train", &json!({})).await.unwrap();
    s.append_records("a", "train", &[json!({"prompt":"one"})], None)
        .await
        .unwrap();
    let ds = s
        .dataset_records("a", "train", None)
        .await
        .unwrap()
        .unwrap();
    let run = s
        .create_run("a", &ds, &plan("cancel"), None, None)
        .await
        .unwrap();
    assert_eq!(run["max_attempts"], 7);
    let id = run["id"].as_str().unwrap();
    let mut req = json!({"worker_id":"w","worker_key":"key","lease_seconds":120});
    let job = s
        .claim_training(&s.worker_claim(&req).unwrap())
        .await
        .unwrap()
        .unwrap();
    req["attempt"] = job["attempt"].clone();
    let lease = s.training_lease(id, &req).await.unwrap();
    s.flush_training_usage(&lease, 12).await.unwrap();
    s.cancel_run("a", id).await.unwrap();
    let stop = s.training_heartbeat(id, &req).await.unwrap();
    assert_eq!(stop["should_stop"], true);
    assert_eq!(stop["stop_reason"], "cancelled");
    assert_eq!(
        s.training_heartbeat(id, &req).await.unwrap()["lease_expires_at"],
        stop["lease_expires_at"]
    );
    assert!(s.training_lease(id, &req).await.is_err());
    req["tokens_processed"] = json!(-1);
    assert!(matches!(
        s.acknowledge_cancel(id, &req).await,
        Err(StoreError::InvalidTokenCount)
    ));

    req["tokens_processed"] = json!(30);
    let mut wrong = req.clone();
    wrong["attempt"] = json!(2);
    assert!(s.acknowledge_cancel(id, &wrong).await.is_err());
    let saved = s.acknowledge_cancel(id, &req).await.unwrap();
    assert_eq!(saved["status"], "cancelled");
    assert_eq!(saved["tokens_processed"], 30);
    assert!(s.acknowledge_cancel(id, &req).await.is_err());
    let client = s.client().await.unwrap();
    let billed: i64 = client
        .query_one(
            "SELECT sum(tokens)::bigint FROM grad_usage WHERE ref_id=$1",
            &[&id],
        )
        .await
        .unwrap()
        .get(0);
    assert_eq!(billed, 30);
    let counters = "SELECT billed_tokens, attempt_tokens FROM grad_runs WHERE id=$1";
    let row = client.query_one(counters, &[&id]).await.unwrap();
    assert_eq!((row.get::<_, i64>(0), row.get::<_, i64>(1)), (30, 0));

    // If the worker disappears after cancellation, settle its last reported
    // usage when the lease expires, without charging the previous attempt again.
    s.resume_training("a", id, None).await.unwrap();
    let job = s
        .claim_training(&s.worker_claim(&req).unwrap())
        .await
        .unwrap()
        .unwrap();
    req["attempt"] = job["attempt"].clone();
    let lease = s.training_lease(id, &req).await.unwrap();
    s.flush_training_usage(&lease, 7).await.unwrap();
    s.cancel_run("a", id).await.unwrap();
    client
        .execute(
            "UPDATE grad_jobs SET lease_expires_at=now() WHERE id=$1",
            &[&id],
        )
        .await
        .unwrap();
    s.maintain_jobs().await.unwrap();
    let row = client.query_one(counters, &[&id]).await.unwrap();
    assert_eq!((row.get::<_, i64>(0), row.get::<_, i64>(1)), (37, 0));
    client
        .execute(
            "UPDATE grad_job_events SET created_at=now()-interval '3 days' WHERE job_id=$1",
            &[&id],
        )
        .await
        .unwrap();
    s.maintain_jobs().await.unwrap();
    assert!(client
        .query_opt("SELECT 1 FROM grad_job_events WHERE job_id=$1", &[&id])
        .await
        .unwrap()
        .is_none());
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn serving_pins_only_released_trainer_uploads_and_reuses_the_copy() {
    use sha2::{Digest, Sha256};

    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let objects = s.objects().unwrap();
    let bytes = b"exported encoder";
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    let sha = hex::encode(digest);
    let source = queue::job_blob("w", "trainer", 1, &sha);
    let dest = format!("artifacts/w/{sha}");
    let client = s.client().await.unwrap();
    client.execute("INSERT INTO grad_artifacts(id,workspace_id,kind,base_model,recipe_kind,storage_key,sha256,size_bytes,name,version,format,created_at)
        VALUES ('export','w','release','model','embedding',$1,$2,$3,'search','1','encoder_safetensors',now())",
        &[&source, &sha, &(bytes.len() as i64)]).await.unwrap();
    drop(client);

    let size = bytes.len() as u64;
    let limit = 4 * 1024 * 1024 * 1024u64;
    let target = |key: &str, len| artifacts::serving_copy_key("w", key, &sha, len);
    assert_eq!(target(&source, limit), Some(dest.clone()));
    assert_eq!(target(&source, limit + 1), None);
    assert_eq!(target(&format!("legacy/{sha}.grad.tar.gz"), size), None);
    assert_eq!(target(&dest, size), None);

    let pin = || s.verified_release_key("w", "export", &digest, size, true);
    assert!(pin().await.is_err());
    objects.put(&source, bytes.to_vec()).await.unwrap();
    assert_eq!(
        s.verified_release_key("w", "export", &digest, size, false)
            .await
            .unwrap(),
        source
    );
    assert!(s
        .verified_release_key("other", "export", &digest, size, true)
        .await
        .is_err());
    assert!(s
        .verified_release_key("w", "export", &[0; 32], size, true)
        .await
        .is_err());
    assert!(s
        .verified_release_key("w", "other", &digest, size, true)
        .await
        .is_err());
    assert!(objects.head(&dest).await.is_err());

    let (a, b) = tokio::join!(pin(), pin());
    assert_eq!(a.unwrap(), dest);
    assert_eq!(b.unwrap(), dest);
    assert_eq!(
        s.artifact_key("w", "export").await.unwrap().unwrap(),
        source
    );
    assert_eq!(pin().await.unwrap(), dest);
    // A same-size corrupt object must never be signed. Repair only from
    // a verified release and check the new copy.
    objects.put(&dest, vec![0; bytes.len()]).await.unwrap();
    objects.put(&source, vec![1; bytes.len()]).await.unwrap();
    assert!(matches!(pin().await, Err(StoreError::Conflict)));
    objects.put(&source, bytes.to_vec()).await.unwrap();
    assert_eq!(pin().await.unwrap(), dest);
    assert_eq!(objects.get(&dest).await.unwrap(), bytes);

    // Simulate a sweep long after the worker lease and orphan grace period.
    let foreign = format!("artifacts/other/{sha}");
    objects.put(&foreign, bytes.to_vec()).await.unwrap();
    for key in [&source, &dest, &foreign] {
        std::fs::File::open(db.blobs.path().join(key))
            .unwrap()
            .set_modified(std::time::SystemTime::UNIX_EPOCH)
            .unwrap();
    }
    s.sweep_objects(&mut Sweep::default()).await.unwrap();
    assert_eq!(objects.get(&source).await.unwrap(), bytes);
    assert_eq!(objects.get(&dest).await.unwrap(), bytes);
    assert!(matches!(
        objects.head(&foreign).await,
        Err(StoreError::NotFound)
    ));
    s.client()
        .await
        .unwrap()
        .execute(
            "UPDATE grad_artifacts SET expired_at=now() WHERE id='export'",
            &[],
        )
        .await
        .unwrap();
    assert!(matches!(pin().await, Err(StoreError::NotFound)));
    db.cleanup().await;
}

#[tokio::test]
async fn collection_reclaims_expired_and_orphaned_objects_but_preserves_shared_bytes() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let client = s.client().await.unwrap();
    let objects = s.objects().unwrap();
    let expired = queue::job_blob("w", "retired", 1, &"1".repeat(64));
    let shared = queue::job_blob("w", "retired", 1, &"2".repeat(64));
    let staged = format!("uploads/w/{}", "3".repeat(64));
    let current = format!("uploads/w/{}", "4".repeat(64));
    let orphan = format!("artifacts/w/{}", "5".repeat(64));
    let foreign = "ws/w/datasets/parts/data.parquet".to_owned();
    let exported = queue::job_blob("w", "export", 2, &"6".repeat(64));
    let unlisted = queue::job_blob("w", "export", 2, &"7".repeat(64));
    let nested = queue::job_blob("w", "nested", 2, &"8".repeat(64));
    let wrong_workspace = queue::job_blob("w", "cross", 2, &"9".repeat(64));
    for key in [
        &expired,
        &shared,
        &current,
        &staged,
        &orphan,
        &foreign,
        &exported,
        &unlisted,
        &nested,
        &wrong_workspace,
    ] {
        objects.put(key, vec![1]).await.unwrap();
        if key != &current {
            std::fs::File::open(db.blobs.path().join(key))
                .unwrap()
                .set_modified(
                    std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(86400),
                )
                .unwrap();
        }
    }
    client.execute("INSERT INTO grad_artifacts(id,workspace_id,kind,base_model,recipe_kind,storage_key,sha256,size_bytes,expires_at,created_at)
        VALUES ('expired','w','checkpoint','model','sft',$1,repeat('1',64),1,now()-interval '1 second',now()),
               ('shared','w','checkpoint','model','sft',$2,repeat('2',64),1,now()-interval '1 second',now())",
        &[&expired,&shared]).await.unwrap();
    client.execute("INSERT INTO grad_artifacts(id,workspace_id,kind,base_model,recipe_kind,storage_key,sha256,size_bytes,name,version,format,created_at)
        VALUES ('pinned','w','release','model','sft',$1,repeat('2',64),1,'release','1','peft_lora',now())",
        &[&shared]).await.unwrap();
    // Listed export files are reachable only through their original dataset.
    let ds = s.create_dataset("w", "train", &json!({})).await.unwrap();
    let other = s
        .create_dataset("other", "train", &json!({}))
        .await
        .unwrap();
    for (id, key, mut payload) in [
        ("export", &exported, json!({"dataset_id":ds["id"]})),
        (
            "nested",
            &nested,
            json!({"params":{"source_dataset_id":ds["id"]}}),
        ),
        ("cross", &wrong_workspace, json!({"dataset_id":other["id"]})),
    ] {
        payload["op"] = json!("export");
        payload["result"] = json!({"files":[{"key":key,"rows":1,"bytes":1}]});
        client.execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,attempt,max_attempts,payload,created_at,updated_at,finished_at)
            VALUES ($1,'w','dataset','completed',2,3,$2,now(),now(),now())",
            &[&id,&payload]).await.unwrap();
    }
    // A full backlog must not consume this tick's checkpoint deletion budget.
    client
        .execute(
            "INSERT INTO grad_content_cleanup(key,queued_at)
             SELECT 'unknown-' || n, now()-interval '1 hour' FROM generate_series(1,64) n",
            &[],
        )
        .await
        .unwrap();
    let offline = db.blobs.path().join("offline");
    s.clone()
        .with_blob_dir(&offline)
        .sweep_objects(&mut Sweep::default())
        .await
        .unwrap();
    assert!(!offline.exists());
    let queued = client
        .query_one("SELECT key FROM grad_content_cleanup", &[])
        .await
        .unwrap();
    assert_eq!(queued.get::<_, String>(0), expired);
    client
        .execute("UPDATE grad_content_cleanup SET queued_at=now()", &[])
        .await
        .unwrap();

    // A writer can recreate the mount point before storage comes back.
    // Even after a restart the original queue entry must survive.
    let restarted = s.clone().with_blob_dir(&offline);
    restarted
        .objects()
        .unwrap()
        .put(&current, vec![1])
        .await
        .unwrap();
    client
        .execute(
            "INSERT INTO grad_content_cleanup(key) VALUES ($1)",
            &[&current],
        )
        .await
        .unwrap();
    restarted
        .sweep_objects(&mut Sweep::default())
        .await
        .unwrap();
    assert!(matches!(
        restarted.objects().unwrap().head(&current).await,
        Err(StoreError::NotFound)
    ));

    // Cleaning a different object on the replacement disk proves nothing
    // about the expired file on the original volume.
    client
        .execute("UPDATE grad_content_cleanup SET queued_at=now()", &[])
        .await
        .unwrap();
    restarted
        .sweep_objects(&mut Sweep::default())
        .await
        .unwrap();
    let pending = client
        .query_one("SELECT key,queued_at>now() FROM grad_content_cleanup", &[])
        .await
        .unwrap();
    assert_eq!(pending.get::<_, String>(0), expired);
    assert!(pending.get::<_, bool>(1));

    // The orphan scan can reclaim the returned file even during retry backoff.
    s.sweep_objects(&mut Sweep::default()).await.unwrap();
    assert!(client
        .query("SELECT FROM grad_content_cleanup", &[])
        .await
        .unwrap()
        .is_empty());
    for key in [&expired, &staged, &orphan, &unlisted, &wrong_workspace] {
        assert!(
            matches!(objects.head(key).await, Err(StoreError::NotFound)),
            "{key}"
        );
    }
    for key in [&shared, &current, &foreign, &exported, &nested] {
        assert_eq!(objects.get(key).await.unwrap(), vec![1]);
    }
    assert!(s.delete_dataset("w", "train").await.unwrap());
    let replacement = s.create_dataset("w", "train", &json!({})).await.unwrap();
    assert_ne!(replacement["id"], ds["id"]);
    s.sweep_objects(&mut Sweep::default()).await.unwrap();
    for key in [&exported, &nested] {
        assert!(
            matches!(objects.head(key).await, Err(StoreError::NotFound)),
            "{key}"
        );
    }
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn bounded_auth_query_releases_only_slot() {
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
    let store = Store::connect_auth_lazy(&url, 1).unwrap();
    let probe = || store.auth_query_opt::<i32, 0>("SELECT pg_backend_pid()".into(), []);
    let pid: i32 = probe().await.unwrap().unwrap().get(0);
    let setting = store
        .auth_query_opt::<i32, 0>("SHOW statement_timeout".into(), [])
        .await
        .unwrap()
        .unwrap();
    assert_eq!(setting.get::<_, &str>(0), "2500ms");
    let idle = store
        .auth_query_opt::<i32, 0>("SHOW idle_in_transaction_session_timeout".into(), [])
        .await
        .unwrap()
        .unwrap();
    assert_eq!(idle.get::<_, &str>(0), "3s");
    let stalled = store.auth_query_opt::<i32, 0>("SELECT pg_sleep(4)".into(), []);
    assert!(matches!(stalled.await, Err(StoreError::Unavailable)));
    assert_eq!(probe().await.unwrap().unwrap().get::<_, i32>(0), pid);

    // Block a lookup on a transaction lock until the caller has disconnected.
    let mut observer = Store::connect_lazy(&url).unwrap().client().await.unwrap();
    let tx = observer.transaction().await.unwrap();
    tx.query_one("SELECT pg_advisory_xact_lock($1, 0)", &[&pid])
        .await
        .unwrap();
    let db = store.clone();
    let caller = tokio::spawn(async move {
        db.auth_query_opt("SELECT pg_advisory_xact_lock($1, 0)".into(), [pid])
            .await
    });
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while !tx
            .query_one(
                "SELECT pg_backend_pid() = ANY(pg_blocking_pids($1))",
                &[&pid],
            )
            .await
            .unwrap()
            .get::<_, bool>(0)
        {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    caller.abort();
    assert!(caller.await.unwrap_err().is_cancelled());
    assert_eq!(store.pool.status().size, 1);
    assert_eq!(store.pool.status().available, 0);
    tx.rollback().await.unwrap();
    let row = tokio::time::timeout(std::time::Duration::from_secs(2), probe())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(row.get::<_, i32>(0), pid);

    // Force the transport deadline before the database statement deadline.
    let expired = store
        .auth_query_with_deadline::<i32, 0>(
            "SELECT pg_sleep(0.5)".into(),
            [],
            std::time::Duration::from_millis(100),
        )
        .await;
    assert!(matches!(expired, Err(StoreError::Unavailable)));
    assert_eq!(store.pool.status().size, 0);
    assert_ne!(probe().await.unwrap().unwrap().get::<_, i32>(0), pid);
}

#[test]
fn bounded_pool_size() {
    let url = "postgres://localhost/unused";
    assert_eq!(
        crate::Store::connect_lazy(url)
            .unwrap()
            .pool
            .status()
            .max_size,
        10
    );
    assert_eq!(
        crate::Store::connect_auth_lazy(url, 1)
            .unwrap()
            .pool
            .status()
            .max_size,
        1
    );
    for size in [0, 11] {
        assert!(crate::Store::connect_auth_lazy(url, size).is_err());
    }
}

async fn request_fold(s: &Store, client: &mut crate::db::Client, id: &str) -> bool {
    let tx = client.transaction().await.unwrap();
    let queued = s.request_fold(&tx, id, false).await.unwrap();
    tx.commit().await.unwrap();
    queued
}

#[tokio::test]
async fn fold_jobs_lease_to_dataset_workers_and_commit_their_files() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let ds = s.create_dataset("a", "folded", &json!({})).await.unwrap();
    let id = ds["id"].as_str().unwrap().to_owned();
    for prompt in ["old", "new"] {
        s.append_records("a", "folded", &[json!({"id":"one","prompt":prompt})], None)
            .await
            .unwrap();
    }
    let mut client = s.db().await.unwrap();
    // Version 1 was merged inside the server (no fold); version 2 waits for one.
    client
        .batch_execute(&format!(
            "UPDATE grad_dataset_versions SET state='pending',ready_at=NULL,record_count=NULL WHERE version=2;
             UPDATE grad_datasets SET ready_version=1 WHERE id='{id}'"
        ))
        .await
        .unwrap();
    let folds = "SELECT count(*) FROM grad_jobs WHERE kind='dataset' AND payload->>'op'='fold'";
    assert!(request_fold(s, &mut client, &id).await);
    assert!(
        request_fold(s, &mut client, &id).await,
        "a fold is already queued"
    );
    assert_eq!(
        client.query_one(folds, &[]).await.unwrap().get::<_, i64>(0),
        1
    );

    let worker = |name: &str| json!({"worker_id":name,"worker_key":"key","lease_seconds":60});
    let first = s.claim_fold(&worker("first")).await.unwrap().unwrap();
    let job = first["id"].as_str().unwrap().to_owned();
    let spec = &first["dataset_job"];
    assert_eq!(
        (spec["mode"].as_str(), spec["version"].as_i64()),
        (Some("minor"), Some(2))
    );
    assert_eq!(
        spec["parts"].as_array().unwrap().len(),
        2,
        "every part since the start"
    );
    assert_eq!(
        (spec["base"].clone(), spec["delta"].clone()),
        (json!([]), json!([]))
    );
    // The lease expires and another worker takes attempt 2: attempt 1 is stale.
    client
        .execute(
            "UPDATE grad_jobs SET lease_expires_at=now()-interval '1 second' WHERE id=$1",
            &[&job],
        )
        .await
        .unwrap();
    let second = s.claim_fold(&worker("second")).await.unwrap().unwrap();
    assert_eq!(
        (second["id"].as_str(), second["attempt"].as_i64()),
        (Some(job.as_str()), Some(2))
    );
    let lease =
        |name: &str, attempt: i64| json!({"worker_id":name,"worker_key":"key","attempt":attempt});
    assert_eq!(s.fold_lease(&job, &lease("second", 2)).await.unwrap(), "a");
    assert!(matches!(
        s.fold_lease(&job, &lease("first", 1)).await,
        Err(StoreError::Conflict)
    ));
    let mut renew = lease("second", 2);
    renew["lease_seconds"] = json!(300);
    let beat = s.fold_heartbeat(&job, &renew).await.unwrap();
    assert_eq!(beat["status"], "running");
    let leased: i32 = client
        .query_one("SELECT lease_seconds FROM grad_jobs WHERE id=$1", &[&job])
        .await
        .unwrap()
        .get(0);
    assert_eq!(leased, 300, "a heartbeat may ask for a longer lease");
    assert!(s
        .metrics_snapshot(false)
        .await
        .unwrap()
        .unfolded_age
        .is_some_and(|age| age > 0.));
    assert!(matches!(
        s.fold_heartbeat(&job, &lease("first", 1)).await,
        Err(StoreError::Conflict)
    ));
    let inputs = s.fold_inputs(&job, 2, "key").await.unwrap();
    assert_eq!(
        (inputs["version"].as_i64(), inputs["base"].clone()),
        (Some(2), json!([]))
    );

    let bytes = b"fold output".to_vec();
    let sha = crate::blobs::hash(&bytes);
    let key = crate::queue::job_blob("a", &job, 2, &sha);
    s.objects().unwrap().put(&key, bytes).await.unwrap();
    let done = |name: &str, attempt: i64| {
        let mut req = lease(name, attempt);
        req["status"] = json!("completed");
        req["fold"] = json!({"kind":"delta","bucket_bits":0,"rewritten":[],"rows":2,"records":1,
            "files":[{"upload_id":sha,"bucket":0,"ordinal":0,"rows":2,"records":1,
                "min_ts":null,"max_ts":null}]});
        req
    };
    assert!(matches!(
        s.fold_complete(&job, &done("first", 1)).await,
        Err(StoreError::Conflict)
    ));
    for _ in 0..2 {
        // A retried completion answers as the first one did.
        let result = s.fold_complete(&job, &done("second", 2)).await.unwrap();
        assert_eq!(
            (result["kind"].as_str(), result["status"].as_str()),
            (Some("dataset"), Some("completed"))
        );
    }
    let mut stranger = done("second", 2);
    stranger["worker_key"] = json!("other");
    assert!(
        matches!(
            s.fold_complete(&job, &stranger).await,
            Err(StoreError::Conflict)
        ),
        "only the worker that closed it gets its result again"
    );
    let plan = s.folded_plan("a", &id, 2).await.unwrap().unwrap();
    assert_eq!(plan["record_count"], 1);
    assert_eq!(
        plan["deltas"],
        json!([{"bucket":0,"key":key,"rows":2,"bytes":11}])
    );
    let dataset = s.dataset("a", "folded").await.unwrap().unwrap();
    assert_eq!(
        (
            dataset["ready_version"].as_i64(),
            dataset["record_count"].as_i64()
        ),
        (Some(2), Some(1))
    );
    let count = "SELECT count(*) FROM grad_dataset_folds";
    assert_eq!(
        client.query_one(count, &[]).await.unwrap().get::<_, i64>(0),
        1
    );
    assert!(
        !request_fold(s, &mut client, &id).await,
        "nothing left to fold"
    );

    // A fold of a version another fold wrote meanwhile changes nothing.
    s.append_records("a", "folded", &[json!({"id":"two","prompt":"x"})], None)
        .await
        .unwrap();
    client
        .batch_execute(&format!(
            "UPDATE grad_dataset_versions SET state='pending',ready_at=NULL,record_count=NULL WHERE version=3;
             UPDATE grad_datasets SET ready_version=2 WHERE id='{id}'"
        ))
        .await
        .unwrap();
    assert!(request_fold(s, &mut client, &id).await);
    let third = s.claim_fold(&worker("third")).await.unwrap().unwrap();
    let job = third["id"].as_str().unwrap().to_owned();
    assert_eq!(
        third["dataset_job"]["delta"][0]["key"], key,
        "it folds onto the delta"
    );
    assert_eq!(third["dataset_job"]["parts"].as_array().unwrap().len(), 1);
    // Another fold writes version 3, and version 4 is committed while it runs.
    client
        .batch_execute(&format!(
            "INSERT INTO grad_dataset_folds(id,dataset_id,kind,version,bucket_bits,rows,records,bytes,created_at)
               VALUES('other','{id}','delta',3,0,0,2,0,now());
             UPDATE grad_dataset_versions SET state='ready',record_count=2,ready_at=now(),delta_fold='other' WHERE version=3;
             UPDATE grad_datasets SET version=4 WHERE id='{id}';
             INSERT INTO grad_dataset_versions(dataset_id,version,created_at) VALUES('{id}',4,now());
             INSERT INTO grad_dataset_parts(dataset_id,version,key,count,rows,bytes,format,created_at)
               SELECT dataset_id,4,key,count,rows,bytes,format,now() FROM grad_dataset_parts
               WHERE dataset_id='{id}' AND version=3"
        ))
        .await
        .unwrap();
    let mut req = lease("third", 1);
    req["status"] = json!("completed");
    req["fold"] =
        json!({"kind":"delta","bucket_bits":0,"rewritten":[],"rows":0,"records":0,"files":[]});
    let result = s.fold_complete(&job, &req).await.unwrap();
    assert_eq!(result["status"], "completed");
    let mine = "SELECT count(*) FROM grad_dataset_folds WHERE job_id=$1";
    assert_eq!(
        client
            .query_one(mine, &[&job])
            .await
            .unwrap()
            .get::<_, i64>(0),
        0
    );
    let queued = "SELECT count(*) FROM grad_jobs WHERE kind='dataset' AND status='queued'";
    assert_eq!(
        client
            .query_one(queued, &[])
            .await
            .unwrap()
            .get::<_, i64>(0),
        1,
        "version 4 folds next, though this fold changed nothing"
    );
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn folds_catch_up_inline_versions_in_bounded_chunks() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let ds = s.create_dataset("a", "inline", &json!({})).await.unwrap();
    let id = ds["id"].as_str().unwrap().to_owned();
    for n in 0..4 {
        s.append_records(
            "a",
            "inline",
            &[json!({"id":format!("r{n}"),"prompt":"a"})],
            None,
        )
        .await
        .unwrap();
    }
    // Versions 1-3 were merged inline (no fold files), and each part stands
    // for 10M rows; version 4 waits for a fold.
    let mut client = s.db().await.unwrap();
    client
        .batch_execute(&format!(
            "UPDATE grad_dataset_parts SET rows=10000000 WHERE dataset_id='{id}';
             UPDATE grad_dataset_versions SET state='pending',ready_at=NULL,record_count=NULL WHERE version=4;
             UPDATE grad_datasets SET ready_version=3 WHERE id='{id}'"
        ))
        .await
        .unwrap();
    assert!(request_fold(s, &mut client, &id).await);
    let worker = json!({"worker_id":"w","worker_key":"key","lease_seconds":60});
    let first = s.claim_fold(&worker).await.unwrap().unwrap();
    let spec = &first["dataset_job"];
    assert_eq!(
        (
            spec["version"].as_i64(),
            spec["mode"].as_str(),
            spec["parts"].as_array().unwrap().len()
        ),
        (Some(1), Some("major"), 1),
        "a chunk within the row limit, not every inline version at once"
    );
    let done = json!({"worker_id":"w","worker_key":"key","attempt":1,"status":"completed",
        "fold":{"kind":"base","bucket_bits":spec["bucket_bits"],"rewritten":[],"rows":0,"records":1,"files":[]}});
    let job = first["id"].as_str().unwrap();
    assert_eq!(
        s.fold_complete(job, &done).await.unwrap()["status"],
        "completed"
    );
    // Version 1 keeps its state, count and read plan; its job records the files.
    let v1 = client
        .query_one(&format!("SELECT state,record_count,base_fold IS NULL FROM grad_dataset_versions WHERE dataset_id='{id}' AND version=1"), &[])
        .await
        .unwrap();
    assert_eq!(
        (
            v1.get::<_, String>(0),
            v1.get::<_, Option<i64>>(1),
            v1.get::<_, bool>(2)
        ),
        ("ready".into(), Some(1), true)
    );
    assert!(s.folded_plan("a", &id, 1).await.unwrap().is_none());
    let next = s.claim_fold(&worker).await.unwrap().unwrap();
    assert_eq!(
        next["dataset_job"]["version"], 2,
        "the next chunk builds on version 1"
    );
    assert_eq!(
        next["dataset_job"]["input_bucket_bits"],
        spec["bucket_bits"]
    );
    let mut second = done.clone();
    second["fold"]["bucket_bits"] = next["dataset_job"]["bucket_bits"].clone();
    assert_eq!(
        s.fold_complete(next["id"].as_str().unwrap(), &second)
            .await
            .unwrap()["status"],
        "completed"
    );
    let remaining = client
        .query(
            "SELECT version FROM grad_dataset_folds WHERE dataset_id=$1",
            &[&id],
        )
        .await
        .unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].get::<_, i32>(0), 2);
    let retired: Value = client
        .query_one("SELECT payload FROM grad_jobs WHERE id=$1", &[&job])
        .await
        .unwrap()
        .get(0);
    assert!(retired.get("result").is_none());
    assert_eq!(
        retired["fold_stats"],
        json!({"kind":"base","version":1,"bucket_bits":spec["bucket_bits"],
        "rows":0,"records":1,"bytes":0,"files":0})
    );
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn a_fold_result_that_isnt_its_plan_fails_the_attempt() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let ds = s.create_dataset("a", "planned", &json!({})).await.unwrap();
    let id = ds["id"].as_str().unwrap().to_owned();
    for prompt in ["old", "new"] {
        s.append_records(
            "a",
            "planned",
            &[json!({"id":prompt,"prompt":prompt})],
            None,
        )
        .await
        .unwrap();
    }
    // Version 3 resyncs with a reset part that has no file, and waits for a
    // fold; versions 1 and 2 stay ready inline. A pending row below a ready
    // version (from a backfill) is covered by it.
    let mut client = s.db().await.unwrap();
    client
        .batch_execute(&format!(
            "UPDATE grad_datasets SET version=3 WHERE id='{id}';
             INSERT INTO grad_dataset_versions(dataset_id,version,created_at) VALUES('{id}',3,now());
             UPDATE grad_dataset_versions SET state='pending',ready_at=NULL WHERE dataset_id='{id}' AND version=1;
             INSERT INTO grad_dataset_parts(dataset_id,version,key,count,resets,created_at,format)
               VALUES('{id}',3,NULL,0,true,now(),'parquet');"
        ))
        .await
        .unwrap();
    assert!(request_fold(s, &mut client, &id).await);
    let v1 =
        format!("SELECT state FROM grad_dataset_versions WHERE dataset_id='{id}' AND version=1");
    assert_eq!(
        client
            .query_one(&v1, &[])
            .await
            .unwrap()
            .get::<_, String>(0),
        "superseded"
    );
    let worker = json!({"worker_id":"w","worker_key":"key","lease_seconds":60});
    let claim = s.claim_fold(&worker).await.unwrap().unwrap();
    let spec = &claim["dataset_job"];
    assert_eq!(
        (
            spec["version"].as_i64(),
            spec["parts"].clone(),
            spec["delta"].clone()
        ),
        (Some(3), json!([]), json!([])),
        "the reset drops every part before it, as load_parts does"
    );
    // A file outside the fold's buckets fails the attempt instead of leaving
    // it to rerun the whole fold.
    let job = claim["id"].as_str().unwrap();
    let bytes = b"out of range".to_vec();
    let sha = crate::blobs::hash(&bytes);
    s.objects()
        .unwrap()
        .put(&crate::queue::job_blob("a", job, 1, &sha), bytes)
        .await
        .unwrap();
    let done = json!({"worker_id":"w","worker_key":"key","attempt":1,"status":"completed",
        "fold":{"kind":"delta","bucket_bits":0,"rewritten":[],"rows":1,"records":1,
            "files":[{"upload_id":sha,"bucket":1,"ordinal":0,"rows":1,"records":1,"min_ts":null,"max_ts":null}]}});
    assert_eq!(
        s.fold_complete(job, &done).await.unwrap()["status"],
        "failed"
    );
    let row = client
        .query_one(
            "SELECT status,last_error FROM grad_jobs WHERE id=$1",
            &[&job],
        )
        .await
        .unwrap();
    assert_eq!(row.get::<_, String>(0), "failed");
    assert!(row.get::<_, String>(1).contains("plan"));
    assert_eq!(
        s.dataset("a", "planned").await.unwrap().unwrap()["ready_version"],
        2
    );
    assert!(!request_fold(s, &mut client, &id).await, "it backs off");
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn a_fold_overtaken_by_an_inline_publish_keeps_its_read_plan() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let ds = s
        .create_dataset("a", "overtaken", &json!({}))
        .await
        .unwrap();
    let id = ds["id"].as_str().unwrap().to_owned();
    for prompt in ["one", "two"] {
        s.append_records(
            "a",
            "overtaken",
            &[json!({"id":prompt,"prompt":prompt})],
            None,
        )
        .await
        .unwrap();
    }
    let mut client = s.db().await.unwrap();
    client
        .batch_execute(&format!(
            "UPDATE grad_dataset_versions SET state='pending',ready_at=NULL,record_count=NULL WHERE version=2;
             UPDATE grad_datasets SET ready_version=1 WHERE id='{id}'"
        ))
        .await
        .unwrap();
    assert!(request_fold(s, &mut client, &id).await);
    let worker = json!({"worker_id":"w","worker_key":"key","lease_seconds":60});
    let claim = s.claim_fold(&worker).await.unwrap().unwrap();
    assert_eq!(claim["dataset_job"]["version"], 2);
    // While it runs, an inline writer publishes version 3, so version 2 is
    // readable (and pinnable) in its inline order.
    client
        .batch_execute(&format!(
            "UPDATE grad_datasets SET version=3,ready_version=3 WHERE id='{id}';
             INSERT INTO grad_dataset_versions(dataset_id,version,state,record_count,created_at,ready_at)
               VALUES('{id}',3,'ready',2,now(),now());"
        ))
        .await
        .unwrap();
    let done = json!({"worker_id":"w","worker_key":"key","attempt":1,"status":"completed",
        "fold":{"kind":"delta","bucket_bits":0,"rewritten":[],"rows":2,"records":2,"files":[]}});
    let job = claim["id"].as_str().unwrap();
    assert_eq!(
        s.fold_complete(job, &done).await.unwrap()["status"],
        "completed"
    );
    assert!(
        s.folded_plan("a", &id, 2).await.unwrap().is_none(),
        "its read plan stays"
    );
    let v2 =
        format!("SELECT state FROM grad_dataset_versions WHERE dataset_id='{id}' AND version=2");
    assert_eq!(
        client
            .query_one(&v2, &[])
            .await
            .unwrap()
            .get::<_, String>(0),
        "superseded"
    );
    let checkpoint = client
        .query_one(
            "SELECT payload#>>'{result,version}' FROM grad_jobs WHERE id=$1",
            &[&job],
        )
        .await
        .unwrap();
    assert_eq!(checkpoint.get::<_, Option<String>>(0).as_deref(), Some("2"));
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn local_folds_accept_more_than_256_inputs_and_need_their_uploads() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let ds = s.create_dataset("a", "many", &json!({})).await.unwrap();
    let id = ds["id"].as_str().unwrap().to_owned();
    // 600 pending versions of one part each, on local storage.
    let mut client = s.db().await.unwrap();
    client
        .batch_execute(&format!(
            "UPDATE grad_datasets SET version=600 WHERE id='{id}';
             INSERT INTO grad_dataset_parts(dataset_id,version,key,count,rows,bytes,created_at,format)
               SELECT '{id}',v,'ws/a/part-'||v,1,1,1,now(),'parquet' FROM generate_series(1,600) v;"
        ))
        .await
        .unwrap();
    assert!(request_fold(s, &mut client, &id).await);
    let worker = json!({"worker_id":"w","worker_key":"key","lease_seconds":60});
    let claim = s.claim_fold(&worker).await.unwrap().unwrap();
    assert_eq!(
        (
            claim["dataset_job"]["version"].as_i64(),
            claim["dataset_job"]["parts"].as_array().unwrap().len()
        ),
        (Some(600), 600)
    );
    // A completion naming a file the worker never uploaded fails the attempt.
    let missing = "0".repeat(64);
    let done = json!({"worker_id":"w","worker_key":"key","attempt":1,"status":"completed",
        "fold":{"kind":"delta","bucket_bits":0,"rewritten":[],"rows":1,"records":1,
            "files":[{"upload_id":missing,"bucket":0,"ordinal":0,"rows":1,"records":1,"min_ts":null,"max_ts":null}]}});
    let job = claim["id"].as_str().unwrap();
    assert_eq!(
        s.fold_complete(job, &done).await.unwrap()["status"],
        "failed"
    );
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn folds_take_turns_with_imports_and_survive_a_deleted_dataset() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let ds = s.create_dataset("a", "gone", &json!({})).await.unwrap();
    let id = ds["id"].as_str().unwrap().to_owned();
    s.append_records("a", "gone", &[json!({"id":"one","prompt":"a"})], None)
        .await
        .unwrap();
    let mut client = s.db().await.unwrap();
    client
        .batch_execute(&format!(
            "UPDATE grad_dataset_versions SET state='pending',ready_at=NULL,record_count=NULL WHERE version=1;
             UPDATE grad_datasets SET ready_version=0 WHERE id='{id}'"
        ))
        .await
        .unwrap();
    assert!(!s.fold_first().await.unwrap(), "nothing queued");
    assert!(request_fold(s, &mut client, &id).await);
    assert!(s.fold_first().await.unwrap(), "no import is queued");
    let payload = json!({"dataset":"gone","dataset_id":id,"connector":"auto","source":{"kind":"hf","repo":"example/data"}});
    s.queue_import("a", &payload, None).await.unwrap();
    assert!(s.fold_first().await.unwrap(), "the fold is older");
    client
        .execute(
            "UPDATE grad_jobs SET created_at=now()-interval '1 hour' WHERE kind='import'",
            &[],
        )
        .await
        .unwrap();
    assert!(!s.fold_first().await.unwrap(), "the import is older");
    client.execute("UPDATE grad_jobs SET created_at=now()-interval '1 minute',payload=jsonb_set(payload,'{source,kind}',to_jsonb('provider'::text)) WHERE kind='import'", &[]).await.unwrap();
    assert!(
        s.fold_first().await.unwrap(),
        "the older sync waits for this fold"
    );
    // A dataset deleted while its fold runs: the completion closes as a no-op.
    let worker = json!({"worker_id":"w","worker_key":"key","lease_seconds":60});
    let claim = s.claim_fold(&worker).await.unwrap().unwrap();
    client
        .execute("DELETE FROM grad_datasets WHERE id=$1", &[&id])
        .await
        .unwrap();
    let done = json!({"worker_id":"w","worker_key":"key","attempt":1,"status":"completed",
        "fold":{"kind":"delta","bucket_bits":0,"rewritten":[],"rows":1,"records":1,"files":[]}});
    let job = claim["id"].as_str().unwrap();
    assert_eq!(
        s.fold_complete(job, &done).await.unwrap()["status"],
        "completed"
    );
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn a_fold_chunk_takes_whole_versions_within_the_row_limit() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let mut client = s.db().await.unwrap();
    // Rows per part, by version; the limit is 16M rows a chunk.
    for (name, versions, expected) in [
        ("fits", vec![vec![1], vec![1, 1], vec![1]], 3),
        (
            "first",
            vec![vec![10_000_000], vec![5_000_000, 5_000_000], vec![1]],
            1,
        ),
        (
            "two",
            vec![vec![5_000_000], vec![5_000_000, 5_000_000], vec![5_000_000]],
            2,
        ),
        ("alone", vec![vec![20_000_000], vec![1]], 1),
    ] {
        let ds = s.create_dataset("a", name, &json!({})).await.unwrap();
        let id = ds["id"].as_str().unwrap().to_owned();
        client
            .execute(
                "UPDATE grad_datasets SET version=$2 WHERE id=$1",
                &[&id, &(versions.len() as i32)],
            )
            .await
            .unwrap();
        for (v, parts) in versions.iter().enumerate() {
            for (b, rows) in parts.iter().enumerate() {
                client
                    .execute(
                        "INSERT INTO grad_dataset_parts(dataset_id,version,batch,key,count,rows,bytes,created_at,format)
                         VALUES($1,$2,$3,$4,1,$5,1,now(),'parquet')",
                        &[&id, &(v as i32 + 1), &(b as i32), &format!("{name}-{v}-{b}"), &(*rows as i64)],
                    )
                    .await
                    .unwrap();
            }
        }
        if name == "alone" {
            client.execute("UPDATE grad_dataset_parts SET bytes=60000000000 WHERE dataset_id=$1 AND version=1",&[&id]).await.unwrap();
        }
        let tx = client.transaction().await.unwrap();
        let input = s.fold_input(&tx, &id).await.unwrap().unwrap();
        assert_eq!(input.version, expected, "{name}");
        let parts: usize = versions.iter().take(expected as usize).map(Vec::len).sum();
        assert_eq!(input.parts.len(), parts, "{name}: the chunk's parts only");
        tx.rollback().await.unwrap();
    }
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn fold_claim_skips_a_busy_dataset_without_using_an_attempt() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let mut client = s.db().await.unwrap();
    for ws in ["busy", "available"] {
        let ds = s.create_dataset(ws, "traces", &json!({})).await.unwrap();
        let id = ds["id"].as_str().unwrap();
        s.append_records(ws, "traces", &[json!({"id":"one","prompt":"a"})], None)
            .await
            .unwrap();
        client.execute("UPDATE grad_dataset_versions SET state='pending',ready_at=NULL,record_count=NULL WHERE dataset_id=$1", &[&id]).await.unwrap();
        client
            .execute(
                "UPDATE grad_datasets SET ready_version=0 WHERE id=$1",
                &[&id],
            )
            .await
            .unwrap();
        assert!(request_fold(s, &mut client, id).await);
    }
    let lock = client.transaction().await.unwrap();
    lock.query_one(
        "SELECT FROM grad_datasets WHERE workspace_id='busy' FOR UPDATE",
        &[],
    )
    .await
    .unwrap();
    let first = json!({"worker_id":"w1","worker_key":"key"});
    let second = json!({"worker_id":"w2","worker_key":"key"});
    let claim = tokio::time::timeout(std::time::Duration::from_secs(2), s.claim_fold(&first))
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(claim["dataset_job"]["workspace_id"], "available");
    assert!(
        tokio::time::timeout(std::time::Duration::from_secs(2), s.claim_fold(&second))
            .await
            .unwrap()
            .unwrap()
            .is_none()
    );
    lock.rollback().await.unwrap();

    // Replaying the final attempt while its dataset is busy must renew
    // the same lease without handing out a plan or taking another job.
    let id = claim["id"].as_str().unwrap();
    client
        .execute(
            "UPDATE grad_jobs SET max_attempts=attempt,lease_expires_at=now()+interval '10 seconds' WHERE id=$1",
            &[&id],
        )
        .await
        .unwrap();
    let lock = client.transaction().await.unwrap();
    lock.query_one(
        "SELECT FROM grad_datasets WHERE workspace_id='available' FOR UPDATE",
        &[],
    )
    .await
    .unwrap();
    assert!(
        tokio::time::timeout(std::time::Duration::from_secs(2), s.claim_fold(&first))
            .await
            .unwrap()
            .unwrap()
            .is_none()
    );
    let renewed: bool = lock
        .query_one(
            "SELECT status='running' AND attempt=1 AND worker_id='w1' AND worker_key='key'
                 AND lease_expires_at>now()+interval '60 seconds' FROM grad_jobs WHERE id=$1",
            &[&id],
        )
        .await
        .unwrap()
        .get(0);
    assert!(renewed);
    lock.rollback().await.unwrap();

    // A reader pin protects against deletion but allows claims and replays.
    let pins = client.transaction().await.unwrap();
    pins.query("SELECT FROM grad_datasets FOR KEY SHARE", &[])
        .await
        .unwrap();
    let replay = tokio::time::timeout(std::time::Duration::from_secs(2), s.claim_fold(&first))
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(replay["id"], claim["id"]);
    assert_eq!(replay["attempt"], 1);
    let claim = tokio::time::timeout(std::time::Duration::from_secs(2), s.claim_fold(&second))
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(claim["dataset_job"]["workspace_id"], "busy");
    assert_eq!(claim["attempt"], 1);
    pins.rollback().await.unwrap();
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn fold_completion_ignores_foreign_checkpoints() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let ds = s.create_dataset("a", "traces", &json!({})).await.unwrap();
    let id = ds["id"].as_str().unwrap();
    for prompt in ["one", "two"] {
        s.append_records("a", "traces", &[json!({"id":"one","prompt":prompt})], None)
            .await
            .unwrap();
    }
    let mut client = s.db().await.unwrap();
    client.batch_execute(
        "UPDATE grad_dataset_versions SET state='pending',ready_at=NULL,record_count=NULL WHERE version=2;
         UPDATE grad_datasets SET ready_version=1;
         INSERT INTO grad_dataset_folds(id,dataset_id,kind,version,bucket_bits,rows,records,bytes,created_at)
           SELECT 'obsolete',id,'base',1,0,0,0,0,now() FROM grad_datasets;
         INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,payload,created_at,updated_at)
           SELECT 'other_'||v,'b','dataset','completed',1,jsonb_build_object(
               'op','fold','dataset_id',id,'result',jsonb_build_object('version',v,'base_fold','obsolete')),now(),now()
           FROM grad_datasets CROSS JOIN generate_series(1,2) v"
    ).await.unwrap();
    assert!(request_fold(s, &mut client, id).await);
    let worker = json!({"worker_id":"w","worker_key":"key"});
    let claim = s.claim_fold(&worker).await.unwrap().unwrap();
    assert_eq!(claim["dataset_job"]["version"], 2);
    let done = json!({"worker_id":"w","worker_key":"key","attempt":1,"status":"completed",
        "fold":{"kind":"delta","bucket_bits":0,"records":1,"files":[]}});
    let result = s
        .fold_complete(claim["id"].as_str().unwrap(), &done)
        .await
        .unwrap();
    assert_eq!(result["status"], "completed");
    let row = client
        .query_one(
            "SELECT ready_version,
           (SELECT count(*) FROM grad_jobs WHERE workspace_id='b' AND payload ? 'result'),
           (SELECT count(*) FROM grad_dataset_folds WHERE id='obsolete')
         FROM grad_datasets WHERE id=$1",
            &[&id],
        )
        .await
        .unwrap();
    assert_eq!(
        row.get::<_, i32>(0),
        2,
        "foreign checkpoints cannot stall a publish"
    );
    assert_eq!(row.get::<_, i64>(1), 2, "foreign results remain untouched");
    assert_eq!(
        row.get::<_, i64>(2),
        0,
        "foreign references cannot pin files"
    );
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn a_foreign_fold_failure_does_not_delay_the_dataset_owner() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let ds = s.create_dataset("a", "traces", &json!({})).await.unwrap();
    let id = ds["id"].as_str().unwrap();
    s.append_records("a", "traces", &[json!({"id":"one","prompt":"a"})], None)
        .await
        .unwrap();
    let mut client = s.db().await.unwrap();
    client
        .batch_execute(
            "UPDATE grad_dataset_versions SET state='pending',ready_at=NULL,record_count=NULL;
             UPDATE grad_datasets SET ready_version=0",
        )
        .await
        .unwrap();
    assert!(request_fold(s, &mut client, id).await);
    client
        .execute(
            "UPDATE grad_jobs SET workspace_id='b' WHERE kind='dataset'",
            &[],
        )
        .await
        .unwrap();
    // Planning would backfill this missing version before checking its keys.
    client
        .execute(
            "DELETE FROM grad_dataset_versions WHERE dataset_id=$1",
            &[&id],
        )
        .await
        .unwrap();
    let worker = json!({"worker_id":"w","worker_key":"key"});
    assert!(s.claim_fold(&worker).await.unwrap().is_none());
    let rejected = client
        .query_one(
            "SELECT status,payload->'fold' FROM grad_jobs WHERE workspace_id='b'",
            &[],
        )
        .await
        .unwrap();
    assert_eq!(rejected.get::<_, &str>(0), "failed");
    assert_eq!(rejected.get::<_, Value>(1), Value::Null);
    assert!(client
        .query(
            "SELECT FROM grad_dataset_versions WHERE dataset_id=$1",
            &[&id]
        )
        .await
        .unwrap()
        .is_empty());
    // An expired or never-claimed job must also fail before recovery plans it.
    client.execute("UPDATE grad_jobs SET status='queued',updated_at=now()-interval '11 minutes' WHERE workspace_id='b'", &[]).await.unwrap();
    s.recover_pending_datasets().await.unwrap();
    assert!(client
        .query(
            "SELECT FROM grad_dataset_versions WHERE dataset_id=$1",
            &[&id]
        )
        .await
        .unwrap()
        .is_empty());
    assert_eq!(
        client
            .query_one("SELECT status FROM grad_jobs WHERE workspace_id='b'", &[])
            .await
            .unwrap()
            .get::<_, &str>(0),
        "failed"
    );
    client
        .execute(
            "INSERT INTO grad_dataset_versions(dataset_id,version,created_at) VALUES($1,1,now())",
            &[&id],
        )
        .await
        .unwrap();
    // Both recovery selection and request_fold must ignore the foreign failure.
    s.recover_pending_datasets().await.unwrap();
    let claim = s.claim_fold(&worker).await.unwrap().unwrap();
    assert_eq!(claim["dataset_job"]["workspace_id"], "a");
    assert_eq!(claim["dataset_job"]["dataset_id"], id);
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn fold_preparation_failures_are_bounded_and_recover_after_backoff() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let ds = s.create_dataset("a", "deltas", &json!({})).await.unwrap();
    let id = ds["id"].as_str().unwrap().to_owned();
    s.append_records("a", "deltas", &[json!({"id":"one","prompt":"a"})], None)
        .await
        .unwrap();
    let mut client = s.db().await.unwrap();
    client
        .batch_execute(&format!(
            "UPDATE grad_dataset_versions SET state='pending',ready_at=NULL,record_count=NULL WHERE version=1;
             UPDATE grad_datasets SET ready_version=0 WHERE id='{id}'"
        ))
        .await
        .unwrap();
    assert!(request_fold(s, &mut client, &id).await);
    let worker = json!({"worker_id":"w","worker_key":"key","lease_seconds":60});
    let mut job = String::new();
    for attempt in 1..=3 {
        let claim = s.claim_fold(&worker).await.unwrap().unwrap();
        assert_eq!(claim["attempt"], attempt);
        job = claim["id"].as_str().unwrap().to_owned();
        let req = json!({"worker_id":"w","worker_key":"key","attempt":attempt});
        s.fold_unclaim(&job, &req).await.unwrap();
        s.fold_unclaim(&job, &req).await.unwrap();
        let row = client
            .query_one(
                "SELECT status,failed_attempts,last_error,finished_at IS NOT NULL,max_attempts
             FROM grad_jobs WHERE id=$1",
                &[&job],
            )
            .await
            .unwrap();
        assert_eq!(
            row.get::<_, String>(0),
            if attempt == 3 { "failed" } else { "queued" }
        );
        assert_eq!(row.get::<_, i32>(1), attempt);
        assert!(row.get::<_, String>(2).contains("fold input links"));
        assert_eq!(row.get::<_, bool>(3), attempt == 3);
        assert_eq!(row.get::<_, i32>(4), 3 + attempt.min(2));
        assert!(!s.needs_worker().await.unwrap());
        assert!(s.claim_fold(&worker).await.unwrap().is_none());
        client
            .execute(
                "UPDATE grad_jobs SET payload=payload-'retry_at' WHERE id=$1",
                &[&job],
            )
            .await
            .unwrap();
    }
    s.recover_pending_datasets().await.unwrap();
    assert!(s.claim_fold(&worker).await.unwrap().is_none());
    client
        .execute(
            "UPDATE grad_jobs SET finished_at=now()-interval '2 minutes' WHERE id=$1",
            &[&job],
        )
        .await
        .unwrap();
    s.recover_pending_datasets().await.unwrap();
    assert!(s.needs_worker().await.unwrap());
    let next = s.claim_fold(&worker).await.unwrap().unwrap();
    assert_ne!(next["id"], job);
    assert_eq!(next["attempt"], 1);
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn unreadable_plans_release_and_deltas_keep_one_file_a_bucket() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let ds = s.create_dataset("a", "deltas", &json!({})).await.unwrap();
    let id = ds["id"].as_str().unwrap().to_owned();
    s.append_records("a", "deltas", &[json!({"id":"one","prompt":"a"})], None)
        .await
        .unwrap();
    let mut client = s.db().await.unwrap();
    client
        .batch_execute(&format!(
            "UPDATE grad_dataset_versions SET state='pending',ready_at=NULL,record_count=NULL WHERE version=1;
             UPDATE grad_datasets SET ready_version=0 WHERE id='{id}'"
        ))
        .await
        .unwrap();
    assert!(request_fold(s, &mut client, &id).await);
    let worker = json!({"worker_id":"w","worker_key":"key","lease_seconds":60});
    let first = s.claim_fold(&worker).await.unwrap().unwrap();
    // A claim the server couldn't prepare goes back without spending a try:
    // its attempt number stays (the next claim raises it), and it waits a minute.
    let unclaim = json!({"worker_id":"w","worker_key":"key","attempt":1});
    s.fold_unclaim(first["id"].as_str().unwrap(), &unclaim)
        .await
        .unwrap();
    let row = client
        .query_one(
            "SELECT status,attempt,max_attempts FROM grad_jobs WHERE id=$1",
            &[&first["id"].as_str().unwrap()],
        )
        .await
        .unwrap();
    assert_eq!(
        (
            row.get::<_, String>(0),
            row.get::<_, i32>(1),
            row.get::<_, i32>(2)
        ),
        ("queued".into(), 1, 4)
    );
    assert!(s.claim_fold(&worker).await.unwrap().is_none(), "it waits");
    assert!(!s.fold_first().await.unwrap(), "and doesn't jump the queue");
    client
        .execute(
            "UPDATE grad_jobs SET payload=payload-'retry_at' WHERE id=$1",
            &[&first["id"].as_str().unwrap()],
        )
        .await
        .unwrap();
    let claim = s.claim_fold(&worker).await.unwrap().unwrap();
    assert_eq!(claim["attempt"], 2, "attempt numbers only rise");
    let job = claim["id"].as_str().unwrap().to_owned();
    // A plan in a shape this server can't read still lets the worker hand it back.
    client
        .execute(
            "UPDATE grad_jobs SET payload=payload||'{\"fold\":{\"created_at\":\"2026-01-01T00:00:00Z\"}}' WHERE id=$1",
            &[&job],
        )
        .await
        .unwrap();
    let abandon = json!({"worker_id":"w","worker_key":"key","attempt":2,"status":"abandoned"});
    assert_eq!(
        s.fold_complete(&job, &abandon).await.unwrap()["status"],
        "queued"
    );
    assert_eq!(
        s.fold_complete(&job, &abandon).await.unwrap()["status"],
        "queued"
    );
    let again = s.claim_fold(&worker).await.unwrap().unwrap();
    assert_eq!(
        (again["id"].as_str(), again["attempt"].as_i64()),
        (Some(job.as_str()), Some(3))
    );
    // Two delta files for one bucket: the read plan allows one.
    let mut files = Vec::new();
    for (ordinal, text) in ["first", "second"].into_iter().enumerate() {
        let bytes = text.as_bytes().to_vec();
        let sha = crate::blobs::hash(&bytes);
        s.objects()
            .unwrap()
            .put(&crate::queue::job_blob("a", &job, 3, &sha), bytes)
            .await
            .unwrap();
        files.push(json!({"upload_id":sha,"bucket":0,"ordinal":ordinal,"rows":1,"records":1,"min_ts":null,"max_ts":null}));
    }
    let done = json!({"worker_id":"w","worker_key":"key","attempt":3,"status":"completed",
        "fold":{"kind":"delta","bucket_bits":0,"records":2,"files":files}});
    assert_eq!(
        s.fold_complete(&job, &done).await.unwrap()["status"],
        "failed"
    );
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn a_published_version_is_never_folded_again() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let ds = s
        .create_dataset("a", "published", &json!({}))
        .await
        .unwrap();
    let id = ds["id"].as_str().unwrap().to_owned();
    s.append_records("a", "published", &[json!({"id":"one","prompt":"a"})], None)
        .await
        .unwrap();
    // The dataset publishes version 1, but its row says pending.
    let mut client = s.db().await.unwrap();
    client
        .execute(
            "UPDATE grad_dataset_versions SET state='pending',ready_at=NULL WHERE dataset_id=$1",
            &[&id],
        )
        .await
        .unwrap();
    assert!(!request_fold(s, &mut client, &id).await, "nothing to fold");
    let state = client
        .query_one(
            "SELECT state FROM grad_dataset_versions WHERE dataset_id=$1",
            &[&id],
        )
        .await
        .unwrap();
    assert_eq!(
        state.get::<_, String>(0),
        "ready",
        "the published version's row is reconciled"
    );
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn a_replayed_fold_claim_keeps_the_version_it_planned() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let ds = s.create_dataset("a", "replay", &json!({})).await.unwrap();
    let id = ds["id"].as_str().unwrap().to_owned();
    s.append_records("a", "replay", &[json!({"id":"one","prompt":"a"})], None)
        .await
        .unwrap();
    let mut client = s.db().await.unwrap();
    client
        .batch_execute(&format!(
            "UPDATE grad_dataset_versions SET state='pending',ready_at=NULL,record_count=NULL WHERE version=1;
             UPDATE grad_datasets SET ready_version=0 WHERE id='{id}'"
        ))
        .await
        .unwrap();
    assert!(request_fold(s, &mut client, &id).await);
    let worker = json!({"worker_id":"w","worker_key":"key","lease_seconds":60});
    let held = s.claim_fold(&worker).await.unwrap().unwrap();
    assert_eq!(held["dataset_job"]["version"], 1);
    // Version 2 is committed before the worker's claim response arrives.
    client
        .batch_execute(&format!(
            "UPDATE grad_datasets SET version=2 WHERE id='{id}';
             INSERT INTO grad_dataset_versions(dataset_id,version,created_at) VALUES('{id}',2,now());
             INSERT INTO grad_dataset_parts(dataset_id,version,key,count,rows,bytes,format,created_at)
               SELECT dataset_id,2,key,count,rows,bytes,format,now() FROM grad_dataset_parts
               WHERE dataset_id='{id}' AND version=1"
        ))
        .await
        .unwrap();
    let again = s.claim_fold(&worker).await.unwrap().unwrap();
    assert_eq!(
        (
            again["id"].clone(),
            again["attempt"].as_i64(),
            again["dataset_job"]["version"].as_i64()
        ),
        (held["id"].clone(), Some(1), Some(1))
    );
    let job = held["id"].as_str().unwrap();
    let done = json!({"worker_id":"w","worker_key":"key","attempt":1,"status":"completed",
        "fold":{"kind":"delta","bucket_bits":0,"records":1,"files":[]}});
    // `rows` and `rewritten` are optional in the wire schema.
    assert_eq!(
        s.fold_complete(job, &done).await.unwrap()["status"],
        "completed"
    );
    let dataset = s.dataset("a", "replay").await.unwrap().unwrap();
    assert_eq!(dataset["ready_version"], 1);
    let queued = "SELECT count(*) FROM grad_jobs WHERE kind='dataset' AND status='queued'";
    assert_eq!(
        client
            .query_one(queued, &[])
            .await
            .unwrap()
            .get::<_, i64>(0),
        1,
        "version 2 folds next"
    );
    // Changing a stored input after the lease must not grant fresh URLs.
    let next = s.claim_fold(&worker).await.unwrap().unwrap();
    let next_id = next["id"].as_str().unwrap();
    client.execute(
        "UPDATE grad_jobs SET payload=jsonb_set(payload,'{fold,parts,0,key}',to_jsonb('ws/b/part'::text)) WHERE id=$1",
        &[&next_id],
    ).await.unwrap();
    assert!(matches!(
        s.fold_inputs(next_id, 1, "key").await,
        Err(StoreError::InvalidPart)
    ));
    assert!(s.claim_fold(&worker).await.unwrap().is_none());
    let failed = client
        .query_one("SELECT status FROM grad_jobs WHERE id=$1", &[&next_id])
        .await
        .unwrap();
    assert_eq!(failed.get::<_, &str>(0), "failed");
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn projects_backfill_both_run_kinds_and_preserve_model_origins() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    let c = s.client().await.unwrap();
    c.batch_execute("
      CREATE TABLE grad_jobs(id text PRIMARY KEY, workspace_id text, kind text);
      INSERT INTO grad_jobs VALUES ('r','a','train'),('t','a','trainer'),('x','b','train'),('e','a','eval');
      CREATE TABLE grad_artifacts(id text, workspace_id text, run_id text, trainer_id text, source_id text, manifest jsonb);
      INSERT INTO grad_artifacts VALUES ('ck','a','r',null,null,null),('export','a',null,null,null,
          '{\"provenance\":{\"source\":\"trainer\",\"trainer_id\":\"t\"}}'),('upload','a',null,null,null,null);
    ").await.unwrap();
    c.batch_execute(include_str!(
        "../../api/migrations/0043_project_membership.sql"
    ))
    .await
    .unwrap();
    c.batch_execute("INSERT INTO grad_projects(id,workspace_id,name) VALUES
        ('canonical','legacy','test-1'),('old','legacy','Test 1'),('other','elsewhere','Test 1'),
        ('empty-name','legacy','!!!'),('long','legacy',repeat('a',198)||' A'),('lower','legacy',repeat('a',198)||'-a')")
        .await.unwrap();
    c.batch_execute(include_str!("../../api/migrations/0046_project_slugs.sql"))
        .await
        .unwrap();
    for (ws, slug, id) in [
        ("legacy", "test-1", "canonical"),
        ("legacy", "test-1-2", "old"),
        ("elsewhere", "test-1", "other"),
        ("legacy", "project", "empty-name"),
    ] {
        assert_eq!(
            s.resolve_project(ws, Some(slug)).await.unwrap().as_deref(),
            Some(id)
        );
    }
    assert_eq!(
        s.resolve_project("legacy", Some(&format!("{}-2", "a".repeat(198))))
            .await
            .unwrap()
            .as_deref(),
        Some("long")
    );
    assert!(s.create_project("a", "Invalid").await.is_err());
    let original = s.resolve_project("a", None).await.unwrap().unwrap();
    let other = s.resolve_project("b", None).await.unwrap().unwrap();
    assert_ne!(original, other);
    assert!(s.move_run("a", "r", &other).await.is_err());
    assert!(!s.move_run("b", "r", &other).await.unwrap());
    assert_eq!(
        s.resolve_project("a", Some("default-project"))
            .await
            .unwrap(),
        Some(original.clone())
    );
    let p = s.create_project("a", "two").await.unwrap().unwrap();
    assert!(s.create_project("a", "two").await.unwrap().is_none());
    let other_two = s.create_project("b", "two").await.unwrap().unwrap();
    assert_ne!(other_two["id"], p["id"]);
    assert!(matches!(
        s.resolve_project("a", None).await,
        Err(StoreError::ProjectRequired)
    ));
    assert!(s
        .move_run("a", "r", p["id"].as_str().unwrap())
        .await
        .unwrap());
    c.batch_execute(
        "INSERT INTO grad_artifacts(id,workspace_id,run_id,source_id) VALUES
         ('promoted','a','r','ck'),('fresh','a','r',null)",
    )
    .await
    .unwrap();
    let origins: Value = c
        .query_one(
            "SELECT jsonb_object_agg(id,project_id) FROM grad_artifacts",
            &[],
        )
        .await
        .unwrap()
        .get(0);
    assert_eq!(
        origins,
        json!({"ck":original,"export":original,"upload":null,"promoted":original,"fresh":p["id"]})
    );
    assert!(c
        .execute("UPDATE grad_jobs SET project_id=NULL WHERE id='t'", &[])
        .await
        .is_err());
    let ambiguous = c
        .execute(
            "INSERT INTO grad_jobs VALUES ('ambiguous','a','train')",
            &[],
        )
        .await
        .unwrap_err();
    assert_eq!(ambiguous.code().unwrap().code(), "GR001");
    assert!(s.projects("new", None).await.unwrap().is_empty());
    assert_eq!(
        s.resolve_project("new", Some("research")).await.unwrap(),
        None
    );
    let research = s.create_project("new", "research").await.unwrap().unwrap();
    assert_eq!(
        s.projects("new", None).await.unwrap(),
        vec![research.clone()]
    );
    assert_eq!(
        s.resolve_project("new", None).await.unwrap().as_deref(),
        research["id"].as_str()
    );
    assert!(s.resolve_project("empty", None).await.unwrap().is_none());
    assert!(s.projects("empty", None).await.unwrap().is_empty());
    c.batch_execute("BEGIN; INSERT INTO grad_jobs VALUES ('rollback','empty','train'); ROLLBACK;")
        .await
        .unwrap();
    assert!(s.projects("empty", None).await.unwrap().is_empty());
    let insert = |id: &'static str| async move {
        let db = s.client().await.unwrap();
        db.query_one(
            "INSERT INTO grad_jobs VALUES ($1,'empty','train') RETURNING project_id",
            &[&id],
        )
        .await
        .unwrap()
        .get::<_, String>(0)
    };
    let (a, b) = tokio::join!(insert("first"), insert("second"));
    assert_eq!(a, b);
    drop(c);
    db.cleanup().await;
}

#[tokio::test]
async fn device_retention_follows_the_latest_verified_step_and_preserves_user_pins() {
    use crate::device::{DeviceCheckpoint, DeviceReport};
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let id = "run_012345678901234567890123";
    let config =
        json!({"name":"flowers","recipe_kind":"sft","model":"tiny","checkpoint_ttl_days":7});
    let report = |status| DeviceReport {
        id,
        identity: "owner",
        config: &config,
        digest: "abc",
        project: None,
        steps: 4,
        offset: 0,
        metrics: &[],
        status,
    };
    let key = "staging/recovery";
    let bytes = b"checkpoint".to_vec();
    let sha = blobs::hash(&bytes);
    s.objects().unwrap().put(key, bytes).await.unwrap();
    let upload = |step| {
        s.save_device_checkpoint(
            "a",
            DeviceCheckpoint {
                execution_identity: "owner".into(),
                run_id: id.into(),
                step,
                upload_id: sha.clone(),
            },
            key,
        )
    };
    s.report_device("a", report("running")).await.unwrap();
    let first = upload(1).await.unwrap();
    let first_id = first["id"].as_str().unwrap();
    assert!(first["expires_at"].is_string());
    s.report_device("a", report("completed")).await.unwrap();
    let kept = s.checkpoint("a", first_id, None).await.unwrap();
    assert_eq!(kept["final"], true);
    assert!(kept["expires_at"].is_null());
    let second = upload(2).await.unwrap();
    assert_eq!(second["final"], true);
    let restored = upload(1).await.unwrap();
    assert_eq!(restored["final"], false);
    assert_eq!(restored["expires_at"], first["expires_at"]);
    let second_id = second["id"].as_str().unwrap();
    s.checkpoint("a", second_id, Some(&json!({"ttl_s":null})))
        .await
        .unwrap();
    let third = upload(3).await.unwrap();
    let manual = s.checkpoint("a", second_id, None).await.unwrap();
    assert_eq!(manual["final"], false);
    assert!(manual["expires_at"].is_null());
    let third_id = third["id"].as_str().unwrap();
    let custom = s
        .checkpoint("a", third_id, Some(&json!({"ttl_s":3600})))
        .await
        .unwrap();
    assert_eq!(upload(4).await.unwrap()["final"], true);
    assert_eq!(
        s.checkpoint("a", third_id, None).await.unwrap()["expires_at"],
        custom["expires_at"]
    );
    db.cleanup().await;
}

#[tokio::test]
async fn device_retry_accepts_a_pre_upgrade_observation() {
    use crate::device::DeviceReport;
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let config: Value = serde_json::from_str(
        r#"{"name":"flowers","recipe_kind":"sft","model":"tiny","warmup":0.09090909090909091,"split":{"seed":9007199254740992}}"#,
    )
    .unwrap();
    let id = "run_012345678901234567890123";
    let metrics = [json!({"step":1,"loss":0.09090909090909091,"tokens":100})];
    let report = || DeviceReport {
        id,
        identity: "owner",
        config: &config,
        digest: "abc",
        project: None,
        steps: 2,
        offset: 0,
        metrics: &metrics,
        status: "running",
    };
    s.report_device("a", report()).await.unwrap();
    // Values persisted by 0.12.0 after parsing the original JSON.
    s.client().await.unwrap().execute(
        "UPDATE grad_runs SET resolved_config=jsonb_set(resolved_config,'{warmup}','0.09090909090909093') WHERE id=$1",
        &[&id],
    ).await.unwrap();
    s.client().await.unwrap().execute(
        "UPDATE grad_job_events SET payload=jsonb_set(payload,'{loss}','0.09090909090909093') WHERE job_id=$1 AND type='metric'",
        &[&id],
    ).await.unwrap();
    let mut restarted = config.clone();
    restarted["warmup"] = json!(0.09090909090909088);
    for (path, value) in [
        ("/warmup", json!(0.09)),
        ("/split/seed", json!(9007199254740993_i64)),
    ] {
        let mut changed = restarted.clone();
        *changed.pointer_mut(path).unwrap() = value;
        assert!(matches!(
            s.report_device(
                "a",
                DeviceReport {
                    config: &changed,
                    ..report()
                }
            )
            .await,
            Err(StoreError::Conflict)
        ));
    }
    let retry = [
        metrics[0].clone(),
        json!({"step":2,"loss":0.05,"tokens":200}),
    ];
    let ack = s
        .report_device(
            "a",
            DeviceReport {
                config: &restarted,
                metrics: &retry,
                status: "completed",
                ..report()
            },
        )
        .await
        .unwrap();
    assert_eq!(ack["offset"], 2);
    let original: String = s
        .client()
        .await
        .unwrap()
        .query_one(
            "SELECT resolved_config->>'warmup' FROM grad_runs WHERE id=$1",
            &[&id],
        )
        .await
        .unwrap()
        .get(0);
    assert_eq!(original, "0.09090909090909093");
    db.cleanup().await;
}

#[tokio::test]
async fn device_reports_are_isolated_monotone_and_never_runnable() {
    use crate::device::DeviceReport;
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let id = "run_012345678901234567890123";
    let config = json!({"name":"flowers","recipe_kind":"sft","model":"tiny"});
    let metrics = [json!({"step":1,"loss":1.1,"tokens":100})];
    let report = || DeviceReport {
        id,
        identity: "owner",
        config: &config,
        digest: "abc",
        project: None,
        steps: 2,
        offset: 0,
        metrics: &metrics,
        status: "running",
    };
    let first = s.report_device("a", report()).await.unwrap();
    assert_eq!(first["offset"], 1);
    assert_eq!(s.report_device("a", report()).await.unwrap(), first);
    // Two imports can report different observations at the same offset.
    // The losing writer must neither append its suffix nor close the run.
    let other = [
        json!({"step":1,"loss":1.2,"tokens":100}),
        json!({"step":2,"loss":0.8,"tokens":200}),
    ];
    assert!(matches!(
        s.report_device(
            "a",
            DeviceReport {
                metrics: &other,
                status: "completed",
                ..report()
            }
        )
        .await,
        Err(StoreError::Conflict)
    ));
    assert_eq!(s.report_device("a", report()).await.unwrap(), first);
    assert!(s.report_device("b", report()).await.is_err());
    assert!(s
        .report_device(
            "a",
            DeviceReport {
                identity: "intruder",
                ..report()
            }
        )
        .await
        .is_err());
    assert!(s
        .report_device(
            "a",
            DeviceReport {
                offset: 2,
                ..report()
            }
        )
        .await
        .is_err());
    let bytes = b"private recovery data".to_vec();
    let sha = blobs::hash(&bytes);
    let key = "staging/recovery";
    s.objects().unwrap().put(key, bytes).await.unwrap();
    let checkpoint = |owner: &str, digest: &str| crate::device::DeviceCheckpoint {
        execution_identity: owner.into(),
        run_id: id.into(),
        step: 1,
        upload_id: digest.into(),
    };
    let backup = |owner| s.save_device_checkpoint("a", checkpoint(owner, &sha), key);
    assert!(backup("intruder").await.is_err());
    let saved = backup("owner").await.unwrap();
    assert_eq!(backup("owner").await.unwrap()["id"], saved["id"]);
    let ckpt = saved["id"].as_str().unwrap();
    assert!(s.device_checkpoint("a", "intruder", ckpt).await.is_err());
    assert!(s.device_checkpoint("b", "owner", ckpt).await.is_err());
    assert_eq!(
        s.device_checkpoint("a", "owner", ckpt).await.unwrap().0["sha256"],
        sha
    );
    assert!(s.promote_checkpoint("a", ckpt, None).await.is_err());
    let other = b"new recovery data".to_vec();
    let digest = blobs::hash(&other);
    s.objects()
        .unwrap()
        .put("staging/other", other)
        .await
        .unwrap();
    let replay = || s.save_device_checkpoint("a", checkpoint("owner", &digest), "staging/other");
    assert!(matches!(replay().await, Err(StoreError::CheckpointExists)));
    s.db()
        .await
        .unwrap()
        .execute(
            "UPDATE grad_artifacts SET expired_at=now() WHERE id=$1",
            &[&ckpt],
        )
        .await
        .unwrap();
    assert!(matches!(replay().await, Err(StoreError::CheckpointExpired)));
    assert!(matches!(
        backup("owner").await,
        Err(StoreError::CheckpointExpired)
    ));
    assert!(!s.request_device_cancel("a", id, "intruder").await.unwrap());
    assert!(s.claim_run("worker").await.unwrap().is_none());
    assert!(s.request_device_cancel("a", id, "owner").await.unwrap());
    assert_eq!(
        s.report_device("a", report()).await.unwrap()["cancel_requested"],
        true
    );
    let finish = || DeviceReport {
        offset: 1,
        status: "cancelled",
        metrics: &[],
        ..report()
    };
    // Lose the first ACK, then deliver cancellation with the original batch.
    s.report_device(
        "a",
        DeviceReport {
            status: "cancelled",
            ..report()
        },
    )
    .await
    .unwrap();
    s.report_device("a", finish()).await.unwrap();
    assert!(s.report_device("a", report()).await.is_err());
    assert!(s.resume_training("a", id, None).await.is_err());
    let run = s.run("a", id).await.unwrap().unwrap();
    assert_eq!(run["compute"], "local");
    assert_eq!(run["status"], "cancelled");
    assert_eq!(run["cost_usd"].as_f64(), Some(0.0));
    assert_eq!(run["current_step"], 1);
    assert_eq!(run["cancel_requested"], false);
    assert!(s.run("b", id).await.unwrap().is_none());
    let curve = s
        .metric_curve("a", id, None, 100, None)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(curve["data"].as_array().unwrap().len(), 1);
    let c = s.client().await.unwrap();
    assert!(c
        .execute("UPDATE grad_jobs SET status='queued' WHERE id=$1", &[&id])
        .await
        .is_err());
    drop(c);
    db.cleanup().await;
}

#[tokio::test]
async fn training_input_is_workspace_scoped_and_never_appends() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let sha = "a".repeat(64);
    let records = [
        json!({"id":"row:0","messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]}),
    ];
    assert!(s.training_input("a", &sha, None).await.unwrap().is_none());
    let insert = || s.training_input("a", &sha, Some(&records));
    let (a, b) = tokio::join!(insert(), insert());
    let a = a.unwrap().unwrap();
    let b = b.unwrap().unwrap();
    assert_eq!(a["version"], 1);
    assert_eq!(a["id"], b["id"]);
    assert_eq!(
        s.training_input("a", &sha, None).await.unwrap().unwrap()["id"],
        a["id"]
    );
    assert!(s.training_input("b", &sha, None).await.unwrap().is_none());
    let other = format!("{}bbbbbbbbbbbbbbbb", &sha[..48]);
    assert!(matches!(
        s.training_input("a", &other, Some(&records)).await,
        Err(StoreError::Conflict)
    ));
    db.cleanup().await;
}

#[tokio::test]
async fn registered_worker_assignments_are_fenced() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let a = s
        .register_worker("a", "owner", "lab", "hash-a")
        .await
        .unwrap();
    let b = s
        .register_worker("b", "owner", "lab", "hash-b")
        .await
        .unwrap();
    assert!(s
        .register_worker("a", "other", "lab", "hash-other")
        .await
        .is_err());
    let id = a["id"].as_str().unwrap();
    s.create_dataset("a", "examples", &json!({})).await.unwrap();
    s.append_records("a", "examples", &[json!({"prompt":"one"})], None)
        .await
        .unwrap();
    let ds = s
        .dataset_records("a", "examples", None)
        .await
        .unwrap()
        .unwrap();
    let mut cfg = plan("flowers");
    cfg["assignment"] = json!(id);
    cfg["price_per_million_tokens"] = json!(0.0);
    cfg["owner"] = json!("other");
    assert!(s.create_run("a", &ds, &cfg, None, None).await.is_err());
    cfg["owner"] = json!("owner");
    let run = s.create_run("a", &ds, &cfg, None, None).await.unwrap();
    assert_eq!(run["compute"], "lab");
    let demand = s.metrics_snapshot(true).await.unwrap();
    assert!(demand
        .kinds
        .get("train")
        .is_none_or(|v| v.open == 0 && v.queued_gpu_gb == 0.));
    assert!(demand.workspaces.is_empty());
    let poll = |who: &str| json!({"worker_id":who,"worker_key":format!("registered:{who}"),"lease_seconds":120});
    let managed = json!({"worker_id":"m","worker_key":"managed","lease_seconds":120});
    assert!(s.claim_run("local").await.unwrap().is_none());
    assert!(s
        .claim_training(&s.worker_claim(&managed).unwrap())
        .await
        .unwrap()
        .is_none());
    assert!(s
        .claim_training(&s.worker_claim(&poll(b["id"].as_str().unwrap())).unwrap())
        .await
        .unwrap()
        .is_none());
    let idle = s.registered_workers("a", "owner").await.unwrap();
    assert_eq!(idle[0]["active_run_id"], Value::Null);
    let request = poll(id);
    let registered = s.worker_claim(&request).unwrap();
    let job = s.claim_training(&registered).await.unwrap().unwrap();
    let run_id = run["id"].as_str().unwrap();
    let active = s.registered_workers("a", "owner").await.unwrap();
    assert_eq!(active[0]["active_run_id"], run_id);
    assert_eq!(job["id"], run_id);
    assert_eq!(
        job["dataset"]["download_url"],
        format!("/v1/workers/trainer-jobs/{run_id}/dataset?attempt=1")
    );
    let mut progress = request.clone();
    progress["attempt"] = json!(1);
    let lease = s.training_lease(run_id, &progress).await.unwrap();
    s.flush_training_usage(&lease, 1024).await.unwrap();
    assert!(s
        .db()
        .await
        .unwrap()
        .query_opt("SELECT FROM grad_usage WHERE ref_id=$1", &[&run_id])
        .await
        .unwrap()
        .is_none());
    s.revoke_worker("a", "other", id).await.unwrap();
    assert!(s.registered_key("hash-a").await.unwrap().is_some());
    s.revoke_worker("a", "owner", id).await.unwrap();
    assert!(s.registered_key("hash-a").await.unwrap().is_none());
    assert_eq!(
        s.run("a", run["id"].as_str().unwrap())
            .await
            .unwrap()
            .unwrap()["status"],
        "cancelled"
    );
    let new = s
        .register_worker("a", "owner", "lab", "hash-new")
        .await
        .unwrap();
    assert_ne!(new["id"], id);
    // A queued successor fills the only submission slot. Validation belongs
    // to the current assignment and cannot wait for the successor to run.
    let limited = s.clone().with_queue_limits(QueueLimits {
        queued: 1,
        ..Default::default()
    });
    cfg["assignment"] = new["id"].clone();
    let first = limited
        .create_run("a", &ds, &cfg, None, None)
        .await
        .unwrap();
    let mut request = poll(new["id"].as_str().unwrap());
    limited
        .claim_training(&limited.worker_claim(&request).unwrap())
        .await
        .unwrap()
        .unwrap();
    request["attempt"] = json!(1);
    let first_id = first["id"].as_str().unwrap();
    let lease = limited.training_lease(first_id, &request).await.unwrap();
    let next = limited
        .create_run("a", &ds, &cfg, None, None)
        .await
        .unwrap();
    assert!(matches!(
        limited.create_run("a", &ds, &cfg, None, None).await,
        Err(StoreError::QueueLimit { .. })
    ));
    // Managed work has its own queue even when this owner's GPU is offline.
    limited
        .create_run("a", &ds, &plan("managed"), None, None)
        .await
        .unwrap();
    assert!(matches!(
        limited
            .create_run("a", &ds, &plan("overflow"), None, None)
            .await,
        Err(StoreError::QueueLimit { .. })
    ));
    let key = "uploads/workspace/pending-adapter";
    limited
        .complete_private(&lease, "pending-adapter", key, 1024)
        .await
        .unwrap();
    assert_eq!(
        s.run("a", first_id).await.unwrap().unwrap()["status"],
        "completed"
    );
    assert!(s
        .db()
        .await
        .unwrap()
        .query_one(include_str!("referenced.sql"), &[&key])
        .await
        .unwrap()
        .get::<_, bool>(0));
    assert_eq!(
        limited
            .claim_training(
                &limited
                    .worker_claim(&poll(new["id"].as_str().unwrap()))
                    .unwrap()
            )
            .await
            .unwrap()
            .unwrap()["id"],
        next["id"]
    );
    // The pending validation still counts against its original owner.
    assert!(matches!(
        limited.create_run("a", &ds, &cfg, None, None).await,
        Err(StoreError::QueueLimit { .. })
    ));
    let two = s.clone().with_queue_limits(QueueLimits {
        queued: 2,
        ..Default::default()
    });
    two.create_run("a", &ds, &plan("managed-second"), None, None)
        .await
        .unwrap();
    s.revoke_worker("a", "owner", new["id"].as_str().unwrap())
        .await
        .unwrap();
    let new = s
        .register_worker("a", "owner", "lab", "hash-next")
        .await
        .unwrap();
    s.create_run("a", &ds, &plan("managed"), None, None)
        .await
        .unwrap();
    assert!(s
        .claim_training(&s.worker_claim(&poll(new["id"].as_str().unwrap())).unwrap())
        .await
        .unwrap()
        .is_none());
    db.cleanup().await;
}

#[tokio::test]
async fn submissions_racing_dataset_expiry_return_not_found() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    s.push_records(
        "a",
        "train",
        &[json!({"id":"one","prompt":"abc"})],
        json!({}),
        None,
    )
    .await
    .unwrap();
    let ds = s
        .dataset_records("a", "train", None)
        .await
        .unwrap()
        .unwrap();
    let config = json!({"name":"eval","models":["m"],"model_targets":{},"dataset_id":ds.id,
        "dataset_name":"train","dataset_version":ds.version,"rubric":[],"mode":"eval","samples":1,
        "temperature":0,"max_tokens":10,"pass_threshold":0.5,"judge_models":[],"judge_targets":{},
        "local_scorers":[],"total_outputs":1});
    let snapshot = s
        .dataset_records("a", "train", None)
        .await
        .unwrap()
        .unwrap();
    let mut c = s.db().await.unwrap();
    let tx = c.transaction().await.unwrap();
    tx.execute("DELETE FROM grad_datasets WHERE id=$1", &[&ds.id])
        .await
        .unwrap();
    let release = async {
        const WAITERS: &str = "SELECT count(DISTINCT pid) FROM pg_locks
            WHERE relation='grad_datasets'::regclass AND cardinality(pg_blocking_pids(pid))>0";
        tokio::time::timeout(std::time::Duration::from_secs(10), async {
            while tx.query_one(WAITERS, &[]).await.unwrap().get::<_, i64>(0) < 3 {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("run, eval and export publication must wait for deletion");
        tx.commit().await.unwrap();
    };
    let run_plan = plan("race");
    let (run, eval, export, ()) = tokio::join!(
        s.create_run("a", &ds, &run_plan, None, None),
        s.create_eval("a", &config, None, "test"),
        s.create_export("a", snapshot, "parquet", false),
        release
    );
    assert!(matches!(run, Err(StoreError::NotFound)), "{run:?}");
    assert!(matches!(eval, Err(StoreError::NotFound)), "{eval:?}");
    assert!(matches!(export, Err(StoreError::NotFound)), "{export:?}");
    let key: String = c
        .query_one("SELECT key FROM grad_content_cleanup", &[])
        .await
        .unwrap()
        .get(0);
    let objects = s.objects().unwrap();
    assert!(objects.head(&key).await.is_ok());
    s.sweep_objects(&mut Sweep::default()).await.unwrap();
    assert!(matches!(
        objects.head(&key).await,
        Err(StoreError::NotFound)
    ));
    assert!(c
        .query_opt("SELECT id FROM grad_jobs LIMIT 1", &[])
        .await
        .unwrap()
        .is_none());
    drop(c);
    db.cleanup().await;
}

#[tokio::test]
async fn workspace_retention_protects_active_runs_and_preserves_history() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    s.create_dataset("a", "train", &json!({})).await.unwrap();
    s.create_dataset("b", "train", &json!({})).await.unwrap();
    s.append_records("a", "train", &[json!({"id":"one","prompt":"abc"})], None)
        .await
        .unwrap();
    let ds = s
        .dataset_records("a", "train", None)
        .await
        .unwrap()
        .unwrap();
    let run = s
        .create_run("a", &ds, &plan("one"), None, None)
        .await
        .unwrap();
    let id = run["id"].as_str().unwrap();
    assert_eq!(
        s.next_retention_workspace("").await.unwrap().as_deref(),
        Some("a")
    );
    let c = s.db().await.unwrap();
    c.execute(
        "UPDATE grad_datasets SET updated_at=now()-interval '10 days'",
        &[],
    )
    .await
    .unwrap();
    let key: String = c
        .query_one(
            "SELECT key FROM grad_dataset_parts WHERE dataset_id=$1",
            &[&ds.id],
        )
        .await
        .unwrap()
        .get(0);
    assert!(s.objects().unwrap().head(&key).await.is_ok());
    assert!(s.expire_content("a", 6).await.is_err());
    s.expire_content("a", 7).await.unwrap();
    assert!(s.dataset("a", "train").await.unwrap().is_some());
    c.execute(
        "UPDATE grad_jobs SET status='stopped_budget',finished_at=now() WHERE id=$1",
        &[&id],
    )
    .await
    .unwrap();
    s.expire_content("a", 7).await.unwrap();
    assert!(s.dataset("a", "train").await.unwrap().is_some());
    c.execute(
        "UPDATE grad_jobs SET finished_at=now()-interval '8 days' WHERE id=$1",
        &[&id],
    )
    .await
    .unwrap();
    s.expire_content("a", 7).await.unwrap();
    assert!(s.dataset("a", "train").await.unwrap().is_none());
    assert!(s.dataset("b", "train").await.unwrap().is_some());
    assert_eq!(s.run("a", id).await.unwrap().unwrap()["dataset_id"], ds.id);
    assert!(matches!(
        s.resume_training("a", id, Some(10.0)).await,
        Err(StoreError::Conflict)
    ));
    s.sweep_objects(&mut Sweep::default()).await.unwrap();
    assert!(matches!(
        s.objects().unwrap().head(&key).await,
        Err(StoreError::NotFound)
    ));
    drop(c);
    db.cleanup().await;
}

#[tokio::test]
async fn retention_preserves_source_configuration_and_allows_explicit_pending_deletion() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    s.push_records(
        "a",
        "logs",
        &[json!({"id":"x","prompt":"one"})],
        json!({}),
        None,
    )
    .await
    .unwrap();
    let mut c = s.db().await.unwrap();
    c.batch_execute("UPDATE grad_datasets SET updated_at=now()-interval '10 days',
        created_at='2025-01-01',metadata='{\"description\":\"logs\"}',idempotency_key='key',request_hash='hash';
        INSERT INTO grad_sources(id,workspace_id,dataset_id,provider,schedule,status,created_at,updated_at)
        SELECT 'src','a',id,'test','daily','paused',now(),now() FROM grad_datasets").await.unwrap();
    let original: String = c
        .query_one("SELECT dataset_id FROM grad_sources", &[])
        .await
        .unwrap()
        .get(0);
    // A sync holds this lock while enqueueing its import, before the job is visible.
    let sync = c.transaction().await.unwrap();
    sync.query_one("SELECT id FROM grad_sources WHERE id='src' FOR UPDATE", &[])
        .await
        .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(3), async {
        s.expire_content("a", 7).await.unwrap();
        assert!(s.dataset("a", "logs").await.unwrap().is_some());
    })
    .await
    .expect("cleanup must skip a source that is enqueueing a sync");
    sync.commit().await.unwrap();
    s.expire_content("a", 7).await.unwrap();
    let replacement:String=c.query_one("SELECT d.id FROM grad_sources s JOIN grad_datasets d ON d.id=s.dataset_id
        WHERE s.id='src' AND s.status='paused' AND s.schedule='daily' AND d.name='logs' AND d.version=0 AND d.record_count=0
        AND d.created_at='2025-01-01' AND d.metadata->>'description'='logs'
        AND d.idempotency_key='key' AND d.request_hash='hash'",&[]).await.unwrap().get(0);
    assert_ne!(original, replacement);
    assert!(c
        .query_opt(
            "SELECT FROM grad_dataset_parts WHERE dataset_id=$1",
            &[&original]
        )
        .await
        .unwrap()
        .is_none());
    c.execute(
        "INSERT INTO grad_dataset_versions(dataset_id,version,created_at) VALUES($1,1,now())",
        &[&replacement],
    )
    .await
    .unwrap();
    let edit = c.transaction().await.unwrap();
    edit.query_one("SELECT id FROM grad_sources WHERE id='src' FOR UPDATE", &[])
        .await
        .unwrap();
    {
        let delete = s.delete_dataset("a", "logs");
        tokio::pin!(delete);
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(100), &mut delete)
                .await
                .is_err()
        );
        edit.commit().await.unwrap();
        assert!(delete.await.unwrap());
    }
    drop(c);
    db.cleanup().await;
}

#[tokio::test]
async fn retention_removes_legacy_parts_from_the_original_blob_directory() {
    let Some(db) = Database::new().await else {
        return;
    };
    let other = tempdir().unwrap();
    let mut s = db.store.clone();
    s.objects = Some(Objects::local(other.path().to_owned()));
    s.migrate().await.unwrap();
    s.create_dataset("a", "legacy", &json!({})).await.unwrap();
    let sha = blobs::hash("legacy");
    let file = format!("{sha}.jsonl.gz");
    let key = format!("{}/{file}", blobs::hash("a"));
    let path = s.object_path("a", &sha, &file, "jsonl.gz").unwrap();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, "legacy").unwrap();
    s.objects()
        .unwrap()
        .put(&key, b"unrelated".to_vec())
        .await
        .unwrap();
    let c = s.client().await.unwrap();
    c.batch_execute(
        "INSERT INTO grad_dataset_versions(dataset_id,version,state,created_at,ready_at)
        SELECT id,1,'ready',now(),now() FROM grad_datasets",
    )
    .await
    .unwrap();
    c.execute(
        "INSERT INTO grad_dataset_parts(dataset_id,version,key,count,created_at,format)
        SELECT id,1,$1,1,now(),'jsonl' FROM grad_datasets",
        &[&file],
    )
    .await
    .unwrap();
    assert!(s.delete_dataset("a", "legacy").await.unwrap());
    s.sweep_objects(&mut Sweep::default()).await.unwrap();
    assert!(!path.exists());
    assert_eq!(s.objects().unwrap().head(&key).await.unwrap(), 9);
    drop(c);
    drop(s);
    db.cleanup().await;
}

#[tokio::test]
async fn local_cleanup_recovers_after_a_delete_loses_its_commit() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let c = s.client().await.unwrap();
    let key = format!("uploads/a/{}", blobs::hash("already deleted"));
    let objects = s.objects().unwrap();
    objects.put(&key, vec![1]).await.unwrap();
    c.execute("INSERT INTO grad_content_cleanup(key) VALUES ($1)", &[&key])
        .await
        .unwrap();

    // Simulate the original queue entry surviving a successful unlink.
    s.sweep_objects(&mut Sweep::default()).await.unwrap();
    assert!(matches!(
        objects.head(&key).await,
        Err(StoreError::NotFound)
    ));
    c.execute("INSERT INTO grad_content_cleanup(key) VALUES ($1)", &[&key])
        .await
        .unwrap();

    let replacement = tempdir().unwrap();
    let restarted = s.clone().with_blob_dir(replacement.path());
    restarted
        .sweep_objects(&mut Sweep::default())
        .await
        .unwrap();
    let pending = c
        .query_one("SELECT key,queued_at>now() FROM grad_content_cleanup", &[])
        .await
        .unwrap();
    assert_eq!(pending.get::<_, String>(0), key);
    assert!(pending.get::<_, bool>(1));
    // A genuinely absent primary file leaves the retry queue only once
    // old enough for the normal orphan scan to take over.
    c.execute("UPDATE grad_content_cleanup SET queued_at=now(),missing_since=missing_since-interval '8 days'", &[])
        .await
        .unwrap();

    // A missing root cannot run the orphan scan. Even an old retry stays queued.
    replacement.close().unwrap();
    restarted
        .sweep_objects(&mut Sweep::default())
        .await
        .unwrap();
    assert_eq!(
        c.execute("UPDATE grad_content_cleanup SET queued_at=now()", &[])
            .await
            .unwrap(),
        1
    );

    s.sweep_objects(&mut Sweep::default()).await.unwrap();
    assert!(c
        .query("SELECT FROM grad_content_cleanup", &[])
        .await
        .unwrap()
        .is_empty());
    drop(c);
    db.cleanup().await;
}

#[tokio::test]
async fn unavailable_legacy_storage_does_not_block_other_cleanup() {
    let Some(db) = Database::new().await else {
        return;
    };
    let mut s = db.store.clone();
    s.migrate().await.unwrap();
    let c = s.client().await.unwrap();
    let legacy = format!("{}/{}.jsonl.gz", blobs::hash("a"), blobs::hash("old"));
    let upload = format!("uploads/a/{}", blobs::hash("new"));
    s.objects().unwrap().put(&upload, vec![1]).await.unwrap();
    c.execute("INSERT INTO grad_content_cleanup(key,queued_at) VALUES ($1,now()-interval '1 minute'),($2,now())", &[&legacy,&upload]).await.unwrap();

    s.blob_dir = None;
    s.sweep_objects(&mut Sweep::default()).await.unwrap();
    assert!(matches!(
        s.objects().unwrap().head(&upload).await,
        Err(StoreError::NotFound)
    ));
    let row = c
        .query_one("SELECT key,queued_at>now() FROM grad_content_cleanup", &[])
        .await
        .unwrap();
    assert_eq!(row.get::<_, String>(0), legacy);
    assert!(row.get::<_, bool>(1));

    let root = db.blobs.path().join("legacy");
    let offline = db.blobs.path().join("offline");
    let file = root.join(&legacy);
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    std::fs::write(&file, b"old").unwrap();
    s.blob_dir = Some(root.clone());
    std::fs::rename(&root, &offline).unwrap();
    c.execute("UPDATE grad_content_cleanup SET queued_at=now()", &[])
        .await
        .unwrap();

    s.sweep_objects(&mut Sweep::default()).await.unwrap();
    assert!(!root.exists());
    let row = c
        .query_one("SELECT key,queued_at>now() FROM grad_content_cleanup", &[])
        .await
        .unwrap();
    assert_eq!(row.get::<_, String>(0), legacy);
    assert!(row.get::<_, bool>(1));

    // A job can recreate even the workspace directory on the bare mount point.
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    c.execute("UPDATE grad_content_cleanup SET queued_at=now()", &[])
        .await
        .unwrap();
    s.sweep_objects(&mut Sweep::default()).await.unwrap();
    let row = c
        .query_one("SELECT key,queued_at>now() FROM grad_content_cleanup", &[])
        .await
        .unwrap();
    assert_eq!(row.get::<_, String>(0), legacy);
    assert!(row.get::<_, bool>(1));

    std::fs::remove_dir_all(&root).unwrap();
    std::fs::rename(&offline, &root).unwrap();
    c.execute("UPDATE grad_content_cleanup SET queued_at=now()", &[])
        .await
        .unwrap();
    s.sweep_objects(&mut Sweep::default()).await.unwrap();
    assert!(!file.exists());
    assert!(c
        .query("SELECT FROM grad_content_cleanup", &[])
        .await
        .unwrap()
        .is_empty());
    drop(c);
    drop(s);
    db.cleanup().await;
}

#[tokio::test]
async fn retention_only_shortens_checkpoint_lifetimes_for_completed_runs() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let c = s.db().await.unwrap();
    c.batch_execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,created_at,updated_at,finished_at)
        SELECT status,'a','train',status,1,now(),now(),now()-interval '8 days' FROM unnest(ARRAY['completed','failed','stopped_budget']) status;
        INSERT INTO grad_runs(id,name,dataset_name,dataset_version,recipe_kind,resolved_config,price_per_million_tokens,total_steps)
        SELECT id,id,'local',0,'sft','{}',0,10 FROM grad_jobs;
        INSERT INTO grad_artifacts(id,workspace_id,kind,run_id,attempt,step,base_model,recipe_kind,storage_key,sha256,size_bytes,created_at,expires_at)
        SELECT 'ck_'||id,'a','checkpoint',id,1,10,'base','sft',id,'digest',1,now(),now()+interval '1 day' FROM grad_jobs").await.unwrap();
    queued_eval(s).await;
    c.execute("UPDATE grad_evals SET run_id='completed',run_step=10,models=jsonb_build_array('ck_completed') WHERE id='eval'", &[]).await.unwrap();
    s.expire_content("a", 7).await.unwrap();
    assert!(s.checkpoint("a", "ck_completed", None).await.is_ok());
    c.execute(
        "UPDATE grad_jobs SET status='completed',finished_at=now() WHERE id='eval'",
        &[],
    )
    .await
    .unwrap();
    s.expire_content("a", 7).await.unwrap();
    let shortened: String = c
        .query_one(
            "SELECT run_id FROM grad_artifacts WHERE expires_at<=now()",
            &[],
        )
        .await
        .unwrap()
        .get(0);
    assert_eq!(shortened, "completed");
    assert!(matches!(
        s.trainer_checkpoint("a", "ck_completed").await,
        Err(StoreError::NotFound)
    ));
    drop(c);
    db.cleanup().await;
}

#[tokio::test]
async fn retention_keeps_in_use_eval_outputs_then_removes_the_trajectory() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    queued_eval(s).await;
    let c = s.db().await.unwrap();
    let lease = claim_eval_attempt(s, 1).await;
    let outputs: Vec<_> = (0..2).map(|i| json!({"task_index":i,"task_id":"task","model":"m","sample_index":0,"record":{},"input":[],"trajectory":{"messages":["x".repeat(17000)]}})).collect();
    assert!(matches!(
        s.insert_eval_outputs("b", "eval", &evals::Guard::Worker(&lease), outputs.clone())
            .await,
        Err(StoreError::Conflict)
    ));
    s.insert_eval_outputs("a", "eval", &evals::Guard::Worker(&lease), outputs)
        .await
        .unwrap();
    let keys = c
        .query(
            "SELECT trajectory_key FROM grad_eval_outputs WHERE eval_id='eval'",
            &[],
        )
        .await
        .unwrap();
    assert_eq!(keys.len(), 2);
    let key: String = keys[0].get(0);
    assert_eq!(keys[1].get::<_, String>(0), key);
    assert!(s.objects().unwrap().head(&key).await.is_ok());
    c.execute("UPDATE grad_jobs SET status='completed',finished_at=now()-interval '10 days' WHERE id='eval'",&[]).await.unwrap();
    s.expire_content("a", 7).await.unwrap();
    assert!(c
        .query_opt(
            "SELECT FROM grad_eval_outputs WHERE eval_id='eval' LIMIT 1",
            &[]
        )
        .await
        .unwrap()
        .is_some());
    c.execute(
        "UPDATE grad_jobs SET status='failed',finished_at=now() WHERE id='dependent'",
        &[],
    )
    .await
    .unwrap();
    s.expire_content("a", 7).await.unwrap();
    assert!(c
        .query_opt(
            "SELECT FROM grad_eval_outputs WHERE eval_id='eval' LIMIT 1",
            &[]
        )
        .await
        .unwrap()
        .is_none());
    assert!(c
        .query_one(
            "SELECT outputs_expired FROM grad_evals WHERE id='eval'",
            &[]
        )
        .await
        .unwrap()
        .get::<_, bool>(0));
    s.sweep_objects(&mut Sweep::default()).await.unwrap();
    assert!(matches!(
        s.objects().unwrap().head(&key).await,
        Err(StoreError::NotFound)
    ));
    drop(c);
    db.cleanup().await;
}

#[tokio::test]
async fn version_purge_requires_the_owners_deletion_and_protects_saved_artifacts() {
    let Some(mut db) = Database::new().await else {
        return;
    };
    db.store.queue_version_purge = true;
    let s = &db.store;
    s.migrate().await.unwrap();
    let ws = uuid::Uuid::new_v4().to_string();
    s.push_records(
        &ws,
        "train",
        &[json!({"id":"one","prompt":"abc"})],
        json!({}),
        None,
    )
    .await
    .unwrap();
    let ds = s
        .dataset_records(&ws, "train", None)
        .await
        .unwrap()
        .unwrap();
    let hash = "a".repeat(64);
    let key = format!("ws/{ws}/datasets/{}/{hash}.parquet", ds.id);
    let mut c = s.db().await.unwrap();
    let tx = c.transaction().await.unwrap();
    assert!(!purge::eligible(&tx, &key).await.unwrap());
    tx.commit().await.unwrap();
    assert!(s.delete_dataset(&ws, "train").await.unwrap());
    let tx = c.transaction().await.unwrap();
    assert!(purge::eligible(&tx, &key).await.unwrap());
    for denied in [
        key.replace(&ws, &uuid::Uuid::new_v4().to_string()),
        format!("artifacts/{ws}/{hash}"),
        format!("ws/{ws}/jobs/run_unknown/1/{hash}"),
        format!("evals/{ws}/eval_unknown/trajectories/{hash}.json"),
        format!("uploads/{ws}/{hash}"),
        format!("ws/{ws}/datasets/{}/../../{hash}.parquet", ds.id),
    ] {
        assert!(!purge::eligible(&tx, &denied).await.unwrap());
    }
    tx.commit().await.unwrap();
    drop(c);
    db.cleanup().await;
}

#[tokio::test]
async fn media_expiry_skips_noncanonical_keys_before_the_batch_limit() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let c = s.db().await.unwrap();
    // The first 64 rows belong to an unsupported storage layout. Only
    // the final row has the canonical key for this encoded workspace.
    c.batch_execute(
        "INSERT INTO grad_media(id,workspace_id,kind,mime,sha256,size_bytes,storage_key,created_at)
         SELECT 'med_'||lpad(n::text,2,'0'), 'a/b', 'audio','audio/wav', lpad(n::text,64,'0'), 1,
                (CASE WHEN n=65 THEN 'media/a%2Fb/' ELSE 'media/other/' END)||lpad(n::text,64,'0'),
                now()-interval '8 days' FROM generate_series(1,65) n",
    )
    .await
    .unwrap();
    s.expire_content("a/b", 7).await.unwrap();
    assert_eq!(
        c.query_one("SELECT count(*) FROM grad_media", &[])
            .await
            .unwrap()
            .get::<_, i64>(0),
        64
    );
    assert_eq!(
        c.query_one("SELECT key FROM grad_content_cleanup", &[])
            .await
            .unwrap()
            .get::<_, String>(0),
        format!("media/a%2Fb/{:064}", 65)
    );
    drop(c);
    db.cleanup().await;
}

#[tokio::test]
async fn workspace_media_expiry_respects_live_ops_reuse_and_other_workspaces() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let save = |ws| s.save_media(ws, "audio", "audio/wav", vec![42]);
    let a = save("a").await.unwrap();
    let b = save("b").await.unwrap();
    let id = a["id"].as_str().unwrap();
    let key = format!("media/a/{}", a["sha256"].as_str().unwrap());
    assert_eq!(
        s.next_retention_workspace("").await.unwrap().as_deref(),
        Some("a")
    );
    let c = s.db().await.unwrap();
    c.batch_execute("UPDATE grad_media SET created_at=now()-interval '10 days';
        INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,created_at,updated_at)
        VALUES ('t','a','trainer','queued',1,now(),now());
        INSERT INTO grad_trainers(id,name,model,adapter,max_cost_usd,idle_timeout_s,max_seq_len,price_per_million_tokens)
        VALUES ('t','trainer','test','{}',1,60,512,1);
        ").await.unwrap();
    let mut op = trainers::Operation {
        kind: "sample".into(),
        seq: Some(1),
        snapshot: None,
        client_key: None,
        deadline_s: 0,
        tokens: 1,
        body: json!({"media_id":id}),
        media_kinds: [(id.to_string(), "image")].into(),
        adapter: None,
    };
    assert!(matches!(
        s.submit_trainer_op("a", "t", &op).await,
        Err(trainers::SubmitError::Refused("invalid_media"))
    ));
    op.media_kinds.insert(id.to_string(), "audio");
    let (submitted, created) = s.submit_trainer_op("a", "t", &op).await.unwrap();
    assert!(created);
    s.expire_content("a", 7).await.unwrap();
    assert!(s.media("a", id).await.unwrap().is_some());
    c.batch_execute("UPDATE grad_trainer_ops SET status='done',finished_at=now()")
        .await
        .unwrap();
    s.expire_content("a", 7).await.unwrap();
    assert!(s.media("a", id).await.unwrap().is_some());
    c.batch_execute("UPDATE grad_trainer_ops SET finished_at=now()-interval '8 days'")
        .await
        .unwrap();
    assert_eq!(save("a").await.unwrap()["id"], id);
    s.expire_content("a", 7).await.unwrap();
    assert!(s.media("a", id).await.unwrap().is_some());
    c.batch_execute("UPDATE grad_media SET last_upload_at=created_at")
        .await
        .unwrap();
    s.expire_content("a", 7).await.unwrap();
    assert!(s.media("a", id).await.unwrap().is_none());
    assert!(s
        .media("b", b["id"].as_str().unwrap())
        .await
        .unwrap()
        .is_some());
    let (replayed, created) = s.submit_trainer_op("a", "t", &op).await.unwrap();
    assert!(!created);
    assert_eq!(replayed["id"], submitted["id"]);
    op.seq = Some(2);
    assert!(matches!(
        s.submit_trainer_op("a", "t", &op).await,
        Err(trainers::SubmitError::Refused("media_not_found"))
    ));
    let replacement = save("a").await.unwrap();
    assert_ne!(replacement["id"], id);
    s.sweep_objects(&mut Sweep::default()).await.unwrap();
    assert!(s.objects().unwrap().head(&key).await.is_ok());
    c.batch_execute("UPDATE grad_media SET created_at=now()-interval '8 days'")
        .await
        .unwrap();
    s.expire_content("a", 7).await.unwrap();
    s.sweep_objects(&mut Sweep::default()).await.unwrap();
    assert!(matches!(
        s.objects().unwrap().head(&key).await,
        Err(StoreError::NotFound)
    ));
    drop(c);
    db.cleanup().await;
}

#[tokio::test]
async fn purge_keeps_shared_staging_age_gate_and_expired_checkpoint_intents() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let mut c = s.db().await.unwrap();
    let ws = uuid::Uuid::new_v4().to_string();
    let hash = "a".repeat(64);
    let key = format!("ws/{ws}/jobs/run_1/1/{hash}");
    c.execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,attempt,max_attempts,created_at,updated_at,payload)
        VALUES ('run_1',$1,'train','queued',2,3,now(),now(),'{}'),('imp_1',$1,'import','completed',1,1,now(),now(),$2)",
        &[&ws,&json!({"dataset_id":"ds_1","source":{"kind":"upload","sha256":hash}})]).await.unwrap();
    c.batch_execute("INSERT INTO grad_runs(id,name,dataset_name,dataset_version,recipe_kind,resolved_config,price_per_million_tokens,total_steps)
        VALUES ('run_1','t','local',0,'sft','{}',0,10)").await.unwrap();
    c.execute("INSERT INTO grad_artifacts(id,workspace_id,kind,run_id,attempt,step,base_model,recipe_kind,storage_key,sha256,size_bytes,created_at,expires_at,expired_at)
        VALUES ('ck',$1,'checkpoint','run_1',1,10,'base','sft',$2,'digest',1,now(),now(),now())",&[&ws,&key]).await.unwrap();
    let tx = c.transaction().await.unwrap();
    purge::record_deletion(&tx, &ws, "ds_1").await.unwrap();
    assert!(!purge::eligible(&tx, &format!("uploads/{ws}/{hash}"))
        .await
        .unwrap());
    assert!(tx
        .query("SELECT FROM grad_content_cleanup", &[])
        .await
        .unwrap()
        .is_empty());
    // Exercise both the queue filter and locked ownership recheck as the
    // old column-scoped role. The synthetic role rolls back with this test.
    if tx
        .query_one(
            "SELECT rolsuper FROM pg_roles WHERE rolname=current_user",
            &[],
        )
        .await
        .unwrap()
        .get::<_, bool>(0)
    {
        let role = new_id("purge");
        tx.batch_execute(&format!(
            "CREATE ROLE {role} NOLOGIN;
            GRANT USAGE ON SCHEMA {} TO {role};
            GRANT SELECT(id, workspace_id, kind, finished_at) ON grad_jobs TO {role};
            GRANT SELECT(workspace_id, run_id, storage_key, kind, expired_at, best, final, sha256)
                ON grad_artifacts TO {role};
            SET LOCAL ROLE {role}",
            db.schema
        ))
        .await
        .unwrap();
        let defer = format!(
            "SELECT {} FROM (SELECT $1::text AS key) p",
            purge::LEGACY_DEFER
        );
        assert!(tx
            .query_one(&defer, &[&key])
            .await
            .unwrap()
            .get::<_, bool>(0));
        assert!(purge::eligible(&tx, &key).await.unwrap());
        tx.batch_execute("RESET ROLE").await.unwrap();
    }
    assert!(purge::eligible(&tx, &key).await.unwrap());
    tx.execute("UPDATE grad_artifacts SET best=true", &[])
        .await
        .unwrap();
    assert!(!purge::eligible(&tx, &key).await.unwrap());
    tx.rollback().await.unwrap();
    drop(c);
    db.cleanup().await;
}

#[tokio::test]
async fn encrypted_checkpoint_expiry_preserves_the_version_and_scopes_staging_cleanup() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let mut c = s.db().await.unwrap();
    let ws = uuid::Uuid::new_v4().to_string();
    let sha = blobs::hash(b"payload");
    let key = queue::job_blob(&ws, "run_1", 1, &sha);
    let reference = format!(
        "/encrypted/v1/{}",
        json!({
            "object":{"workspaceId":ws,"kind":"checkpoint","sha256":sha,"bytes":7},
            "version":{"workspaceKeyVersion":2,"versionId":"immutable/1"}
        })
    );
    c.execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,attempt,max_attempts,created_at,updated_at)
        VALUES ('run_1',$1,'train','running',1,3,now(),now())", &[&ws]).await.unwrap();
    c.batch_execute("INSERT INTO grad_runs(id,name,dataset_name,dataset_version,recipe_kind,resolved_config,price_per_million_tokens,total_steps)
        VALUES ('run_1','t','local',0,'sft','{}',0,10)").await.unwrap();
    c.execute("INSERT INTO grad_artifacts(id,workspace_id,kind,run_id,attempt,step,base_model,recipe_kind,storage_key,sha256,size_bytes,created_at,expires_at)
        VALUES ('ck',$1,'checkpoint','run_1',1,10,'base','sft',$2,$3,7,now(),now())",
        &[&ws,&reference,&sha]).await.unwrap();
    let objects = s.objects().unwrap();
    objects.put(&key, b"payload".to_vec()).await.unwrap();
    s.sweep_objects(&mut Sweep::default()).await.unwrap();
    s.collect_blob(objects, &key, Some(i64::MAX)).await.unwrap();
    assert!(objects.head(&key).await.is_ok());
    let tx = c.transaction().await.unwrap();
    tx.query_one(
        "SELECT FROM grad_content_cleanup WHERE key=$1 AND queued_at='infinity'",
        &[&reference],
    )
    .await
    .unwrap();
    tx.execute(
        "UPDATE grad_jobs SET status='completed',finished_at=now()",
        &[],
    )
    .await
    .unwrap();
    assert!(purge::eligible(&tx, &key).await.unwrap());
    for denied in [
        queue::job_blob(&uuid::Uuid::new_v4().to_string(), "run_1", 1, &sha),
        queue::job_blob(&ws, "run_2", 1, &sha),
        queue::job_blob(&ws, "run_1", 2, &sha),
        queue::job_blob(&ws, "run_1", 1, &"b".repeat(64)),
    ] {
        assert!(!purge::eligible(&tx, &denied).await.unwrap());
    }
    // A legacy checkpoint still referring to the staging key wins.
    tx.execute("INSERT INTO grad_artifacts(id,workspace_id,kind,run_id,attempt,step,base_model,recipe_kind,storage_key,sha256,size_bytes,created_at)
        VALUES ('live',$1,'checkpoint','run_1',1,11,'base','sft',$2,$3,7,now())",
        &[&ws,&key,&sha]).await.unwrap();
    assert!(!purge::eligible(&tx, &key).await.unwrap());
    tx.commit().await.unwrap();
    drop(c);
    db.cleanup().await;
}

#[tokio::test]
async fn orphan_replay_rechecks_age_and_recovers_a_lost_delete_commit() {
    use object_store::aws::AmazonS3Builder;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    let Some(mut db) = Database::new().await else {
        return;
    };
    let s = &mut db.store;
    s.migrate().await.unwrap();
    let ws = uuid::Uuid::new_v4().to_string();
    let digest = "d".repeat(64);
    let upload = format!("uploads/{ws}/{digest}");
    let key = format!("media/{ws}/{digest}");
    let c = s.db().await.unwrap();
    c.execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,created_at,updated_at,finished_at,payload)
        VALUES ('imp_1',$1,'import','completed',1,now(),now(),now(),$2)",
        &[&ws,&json!({"dataset_id":"ds_1","source":{"kind":"upload","sha256":digest}})]).await.unwrap();
    c.execute(
        "INSERT INTO grad_deleted_media(workspace_id,sha256) VALUES ($1,$2)",
        &[&ws, &digest],
    )
    .await
    .unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let builder = AmazonS3Builder::new()
        .with_access_key_id("fixture")
        .with_secret_access_key("fixture")
        .with_bucket_name("grad")
        .with_region("us-east-1")
        .with_request_payer(true)
        .with_allow_http(true)
        .with_endpoint(format!("http://{}", listener.local_addr().unwrap()))
        .with_proxy_url("http://127.0.0.1:9")
        .with_proxy_excludes("127.0.0.1");
    let other_bucket = Objects::s3(builder.clone().with_bucket_name("other"), None).unwrap();
    s.objects = Some(Objects::s3(builder, None).unwrap());
    s.queue_version_purge = true;
    // A legacy or stale queue entry must be discarded without contacting S3,
    // even if a completed import matches the digest and workspace.
    c.execute(
        "INSERT INTO grad_version_purge(key,bucket) VALUES ($1,'grad')",
        &[&upload],
    )
    .await
    .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(5), s.purge_versions())
        .await
        .unwrap()
        .unwrap();
    assert!(c
        .query("SELECT FROM grad_version_purge", &[])
        .await
        .unwrap()
        .is_empty());
    c.execute(
        "INSERT INTO grad_version_purge(key,bucket) VALUES ($1,'previous')",
        &[&key],
    )
    .await
    .unwrap();
    assert!(matches!(s.purge_versions().await, Err(StoreError::Storage)));
    assert!(c
        .query_one(
            "SELECT retry_at>now() FROM grad_version_purge WHERE bucket='previous'",
            &[]
        )
        .await
        .unwrap()
        .get::<_, bool>(0));
    c.execute(
        "DELETE FROM grad_version_purge WHERE bucket='previous'",
        &[],
    )
    .await
    .unwrap();
    let marker = format!("<DeleteMarker><Key>{key}</Key><IsLatest>true</IsLatest></DeleteMarker>");
    let version = format!(
        "<Version><Key>{key}</Key><IsLatest>false</IsLatest><VersionId>old</VersionId></Version>"
    );
    let server = tokio::spawn(async move {
        let mut requests = vec![];
        for n in 0..12 {
            let (socket, _) = listener.accept().await.unwrap();
            let mut socket = BufReader::new(socket);
            let mut line = String::new();
            socket.read_line(&mut line).await.unwrap();
            requests.push(line);
            loop {
                let mut header = String::new();
                if socket.read_line(&mut header).await.unwrap() == 0 || header == "\r\n" {
                    break;
                }
            }
            let mut status = "200 OK";
            let mut date = "Wed, 01 Jan 2020 00:00:00 GMT";
            let mut body = String::new();
            match n {
                1=>date="Wed, 01 Jan 2025 00:00:00 GMT",
                3|4=>status="404 Not Found",
                5|6|8=>body=format!("<ListVersionsResult><IsTruncated>false</IsTruncated>{marker}{}</ListVersionsResult>",if n<=6{&version}else{""}),
                7|11=>status="204 No Content",
                10=>body=format!("<ListVersionsResult><IsTruncated>false</IsTruncated>{marker}{}</ListVersionsResult>",version.replace("old","null")),
                9=>body=format!("<ListVersionsResult><IsTruncated>false</IsTruncated>{}</ListVersionsResult>",version.replace("false","true")) ,
                _=>()
            }
            let reply=format!("HTTP/1.1 {status}\r\nLast-Modified: {date}\r\nETag: \"test\"\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len());
            socket.get_mut().write_all(reply.as_bytes()).await.unwrap();
        }
        requests
    });
    let objects = s.objects().unwrap();
    let cutoff = Some(1_700_000_000);
    // First pass must persist the cutoff without issuing a DELETE.
    s.collect_blob(objects, &key, cutoff).await.unwrap();
    assert_eq!(
        c.query_one("SELECT orphan_before FROM grad_content_cleanup", &[])
            .await
            .unwrap()
            .get::<_, Option<i64>>(0),
        cutoff
    );
    // A replacement appeared after the scan. Drop only the stale intent.
    let hold_media =
        "INSERT INTO grad_media(id,workspace_id,kind,mime,sha256,size_bytes,storage_key,created_at)
        VALUES ('media_1',$1,'audio','audio/wav',$2,1,$3,now())";
    c.execute(hold_media, &[&ws, &digest, &key]).await.unwrap();
    s.collect_blob(objects, &key, None).await.unwrap();
    assert!(c
        .query("SELECT FROM grad_content_cleanup", &[])
        .await
        .unwrap()
        .is_empty());
    assert!(c
        .query("SELECT FROM grad_version_purge", &[])
        .await
        .unwrap()
        .is_empty());
    c.execute("DELETE FROM grad_media WHERE id='media_1'", &[])
        .await
        .unwrap();
    // Simulate a crash after the S3 delete but before its DB commit. The
    // persisted intent is sufficient even though the next HEAD returns 404.
    s.collect_blob(objects, &key, cutoff).await.unwrap();
    // A changed target must not even issue a HEAD, or mistake a 404
    // for a successful deletion in the original bucket.
    let mut paused = s.clone();
    paused.queue_version_purge = false;
    for (store, target, bucket) in [
        (&*s, &other_bucket, Some("grad")),
        (&*s, objects, None),
        (&paused, objects, None),
        (&paused, &other_bucket, Some("grad")),
    ] {
        c.execute(
            "UPDATE grad_content_cleanup SET purge_bucket=$2,queued_at=now() WHERE key=$1",
            &[&key, &bucket],
        )
        .await
        .unwrap();
        store.collect_blob(target, &key, cutoff).await.unwrap();
        let held = c
            .query_one(
                "SELECT purge_bucket,queued_at>now() FROM grad_content_cleanup WHERE key=$1",
                &[&key],
            )
            .await
            .unwrap();
        assert_eq!(held.get::<_, Option<&str>>(0), bucket);
        assert!(held.get::<_, bool>(1));
    }
    c.execute(
        "UPDATE grad_content_cleanup SET queued_at=now() WHERE key=$1",
        &[&key],
    )
    .await
    .unwrap();
    c.execute(hold_media, &[&ws, &digest, &key]).await.unwrap();
    s.collect_blob(objects, &key, None).await.unwrap();
    assert!(c
        .query_one(
            "SELECT queued_at>now() FROM grad_content_cleanup WHERE key=$1",
            &[&key]
        )
        .await
        .unwrap()
        .get::<_, bool>(0));
    c.execute("DELETE FROM grad_media WHERE id='media_1'", &[])
        .await
        .unwrap();
    s.collect_blob(objects, &key, None).await.unwrap();
    assert_eq!(
        c.query_one("SELECT key FROM grad_version_purge", &[])
            .await
            .unwrap()
            .get::<_, String>(0),
        key
    );
    c.execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,created_at,updated_at,payload)
        VALUES ('imp_2',$1,'import','queued',1,now(),now(),$2)",
        &[&ws,&json!({"source":{"kind":"upload","sha256":digest}})]).await.unwrap();
    assert!(c
        .query_one(include_str!("referenced.sql"), &[&upload])
        .await
        .unwrap()
        .get::<_, bool>(0));
    c.execute(
        "UPDATE grad_jobs SET workspace_id='other' WHERE id='imp_2'",
        &[],
    )
    .await
    .unwrap();
    assert!(!c
        .query_one(include_str!("referenced.sql"), &[&upload])
        .await
        .unwrap()
        .get::<_, bool>(0));
    c.execute(hold_media, &[&ws, &digest, &key]).await.unwrap();
    s.purge_versions().await.unwrap();
    assert_eq!(
        c.query_one(
            "SELECT key FROM grad_version_purge WHERE retry_at>now()",
            &[]
        )
        .await
        .unwrap()
        .get::<_, String>(0),
        key
    );
    // Drop the temporary media reference. The hidden versions must still be queued.
    c.execute("DELETE FROM grad_media WHERE id='media_1'", &[])
        .await
        .unwrap();
    c.execute("UPDATE grad_version_purge SET retry_at=now()", &[])
        .await
        .unwrap();
    s.purge_versions().await.unwrap();
    // A replacement is live. Retire only the stale request.
    c.execute(
        "INSERT INTO grad_version_purge(key,bucket) VALUES ($1,'grad')",
        &[&key],
    )
    .await
    .unwrap();
    s.purge_versions().await.unwrap();
    assert!(c
        .query("SELECT FROM grad_version_purge", &[])
        .await
        .unwrap()
        .is_empty());
    c.execute(
        "INSERT INTO grad_version_purge(key,bucket) VALUES ($1,'grad')",
        &[&key],
    )
    .await
    .unwrap();
    assert!(matches!(s.purge_versions().await, Err(StoreError::Storage)));
    assert!(c
        .query_one("SELECT retry_at>now() FROM grad_version_purge", &[])
        .await
        .unwrap()
        .get::<_, bool>(0));
    // Bind another eligible key, then disable purging before its first DELETE.
    // The existing null-version request must remain untouched.
    let other_digest = "a".repeat(64);
    let ordinary_key = format!("media/{ws}/{other_digest}");
    c.execute(
        "INSERT INTO grad_deleted_media(workspace_id,sha256) VALUES ($1,$2)",
        &[&ws, &other_digest],
    )
    .await
    .unwrap();
    c.execute(
        "INSERT INTO grad_content_cleanup(key) VALUES ($1)",
        &[&ordinary_key],
    )
    .await
    .unwrap();
    s.collect_blob(objects, &ordinary_key, None).await.unwrap();
    paused
        .collect_blob(&other_bucket, &ordinary_key, None)
        .await
        .unwrap();
    assert!(c
        .query_one(
            "SELECT queued_at>now() AND purge_bucket='grad' FROM grad_content_cleanup WHERE key=$1",
            &[&ordinary_key]
        )
        .await
        .unwrap()
        .get::<_, bool>(0));
    c.execute(
        "UPDATE grad_content_cleanup SET queued_at=now() WHERE key=$1",
        &[&ordinary_key],
    )
    .await
    .unwrap();
    paused
        .collect_blob(objects, &ordinary_key, None)
        .await
        .unwrap();
    assert!(c
        .query("SELECT FROM grad_content_cleanup", &[])
        .await
        .unwrap()
        .is_empty());
    assert_eq!(
        c.query_one("SELECT key FROM grad_version_purge", &[])
            .await
            .unwrap()
            .get::<_, String>(0),
        key
    );
    let requests = tokio::time::timeout(std::time::Duration::from_secs(5), server)
        .await
        .unwrap()
        .unwrap();
    assert!(requests[..5].iter().all(|r| r.starts_with("HEAD ")));
    assert!(requests[5..11]
        .iter()
        .all(|r| r.contains("x-amz-request-payer=requester")));
    assert!(requests[7].starts_with("DELETE ") && requests[7].contains("versionId=old"));
    assert!(requests[11].starts_with(&format!("DELETE /grad/{ordinary_key} ")));
    // Waiting checkpoints must neither consume a batch nor trip the
    // circuit breaker until the owning run actually finishes.
    c.execute(
        "INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,created_at,updated_at)
        VALUES ('run_wait',$1,'train','queued',1,now(),now()),
               ('trainer_wait',$1,'trainer','queued',1,now(),now())",
        &[&ws],
    )
    .await
    .unwrap();
    c.execute(
        "INSERT INTO grad_version_purge(key,bucket)
        SELECT 'ws/'||$1::text||'/jobs/'||CASE WHEN n%2=0 THEN 'run_wait' ELSE 'trainer_wait' END||'/1/'||n,'grad' FROM generate_series(1,1001) n",
        &[&ws],
    )
    .await
    .unwrap();
    c.execute(
        "INSERT INTO grad_version_purge(key,bucket) VALUES ($1,'grad')",
        &[&upload],
    )
    .await
    .unwrap();
    s.purge_versions().await.unwrap();
    assert!(c
        .query("SELECT FROM grad_version_purge WHERE key=$1", &[&upload])
        .await
        .unwrap()
        .is_empty());
    c.execute(
        "UPDATE grad_jobs SET finished_at=now(),status='completed' WHERE id IN ('run_wait','trainer_wait')",
        &[],
    )
    .await
    .unwrap();
    assert!(matches!(
        s.purge_versions().await,
        Err(StoreError::Configuration)
    ));
    for invalid in [0, -1, 100_001] {
        assert!(matches!(
            s.purge_versions_with_limit(invalid).await,
            Err(StoreError::Configuration)
        ));
    }
    // A reviewed higher ceiling can resume this existing queue. The per-run
    // batch remains 32, including when a deferred row is counted.
    s.purge_versions_with_limit(1500).await.unwrap();
    assert_eq!(
        c.query_one("SELECT count(*) FROM grad_version_purge", &[])
            .await
            .unwrap()
            .get::<_, i64>(0),
        1002 - 32
    );
    drop(c);
    db.cleanup().await;
}

#[tokio::test]
async fn stalled_media_and_signers_share_the_transfer_budget() {
    use tokio::time::{timeout, Duration};
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let capacity = s.pool.status().max_size;
    let mut warm = Vec::new();
    for _ in 0..capacity {
        warm.push(s.client().await.unwrap());
    }
    drop(warm);
    let uploads = s.media_slots.available_permits();
    let transfers = s.signer_slots.available_permits();
    assert!(uploads < transfers);
    assert_eq!(transfers, capacity - 2);
    let mut admin = db.admin.client().await.unwrap();
    let lock = admin.transaction().await.unwrap();
    let ws = uuid::Uuid::new_v4().to_string();
    let key = format!("blob:media/{ws}/{}", crate::blobs::hash([42u8]));
    lock.query_one(
        "SELECT pg_advisory_xact_lock(hashtextextended($1,0))",
        &[&key],
    )
    .await
    .unwrap();
    let burst = futures_util::future::join_all(
        (0..capacity * 2).map(|_| s.save_media(&ws, "audio", "audio/wav", vec![42])),
    );
    let probe = async {
        // Wait until every admitted upload really is blocked in PostgreSQL.
        loop {
            let waiting: i64 = lock
                .query_one(
                    "SELECT count(*) FROM pg_locks held JOIN pg_locks blocked
                 USING (locktype, database, classid, objid, objsubid)
                 WHERE held.pid=pg_backend_pid() AND held.locktype='advisory'
                   AND held.granted AND NOT blocked.granted",
                    &[],
                )
                .await
                .unwrap()
                .get(0);
            if waiting == uploads as i64 {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(s.transfer_signer(&[1; 32]).await.unwrap().is_none());
        let first = s.client().await.unwrap();
        let second = s.client().await.unwrap();
        first.simple_query("SELECT 1").await.unwrap();
        second.simple_query("SELECT 1").await.unwrap();
    };
    tokio::select! {
        biased;
        _=burst=>panic!("uploads completed despite the exclusive lock"),
        result=timeout(Duration::from_millis(1500),probe)=>result.unwrap(),
    }
    // Dropping every caller must leave the blocked transactions in charge
    // of their permits, even while the collector still owns the blob lock.
    assert_eq!(s.media_slots.available_permits(), 0);
    assert_eq!(s.signer_slots.available_permits(), transfers - uploads);
    let drained = timeout(
        Duration::from_secs(5),
        s.media_slots.clone().acquire_many_owned(uploads as u32),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(s.signer_slots.available_permits(), transfers);
    assert!(s.media(&ws, "missing").await.unwrap().is_none());
    lock.rollback().await.unwrap();
    drop(drained);
    assert!(s
        .save_media(&ws, "audio", "audio/wav", vec![42])
        .await
        .is_ok());
    db.cleanup().await;
}

#[tokio::test]
async fn media_refresh_can_wait_for_a_trainer_row_lock() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    let ws = uuid::Uuid::new_v4().to_string();
    let save = || s.save_media(&ws, "audio", "audio/wav", vec![42]);
    let first = save().await.unwrap();
    let mut client = s.db().await.unwrap();
    let tx = client.transaction().await.unwrap();
    tx.query_one(
        "SELECT id FROM grad_media WHERE workspace_id=$1 FOR SHARE",
        &[&ws],
    )
    .await
    .unwrap();
    let mut refresh = Box::pin(save());
    tokio::select! {
        result = &mut refresh => panic!("refresh returned while the trainer held the row: {result:?}"),
        _ = tokio::time::sleep(std::time::Duration::from_millis(2300)) => {}
    }
    tx.commit().await.unwrap();
    assert_eq!(refresh.await.unwrap()["id"], first["id"]);
    drop(client);
    db.cleanup().await;
}

#[tokio::test]
async fn version_purge_drains_large_histories_in_bounded_batches() {
    exercise_large_history(false, false).await;
}

#[tokio::test]
async fn version_purge_preserves_replacement_during_partial_batch() {
    exercise_large_history(true, false).await;
}

#[tokio::test]
async fn version_purge_only_releases_exact_staging_for_held_runs() {
    exercise_large_history(false, true).await;
}

async fn exercise_large_history(replace: bool, held: bool) {
    use object_store::aws::AmazonS3Builder;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    let Some(mut db) = Database::new().await else {
        return;
    };
    let s = &mut db.store;
    s.migrate().await.unwrap();
    let ws = uuid::Uuid::new_v4().to_string();
    let digest = "d".repeat(64);
    let c = s.db().await.unwrap();
    let key = if held {
        queue::job_blob(&ws, "run_held", 1, &digest)
    } else {
        c.execute(
            "INSERT INTO grad_deleted_media(workspace_id,sha256) VALUES ($1,$2)",
            &[&ws, &digest],
        )
        .await
        .unwrap();
        format!("media/{ws}/{digest}")
    };
    c.execute(
        "INSERT INTO grad_version_purge(key,bucket) VALUES ($1,'grad')",
        &[&key],
    )
    .await
    .unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let builder = AmazonS3Builder::new()
        .with_access_key_id("fixture")
        .with_secret_access_key("fixture")
        .with_bucket_name("grad")
        .with_region("us-east-1")
        .with_allow_http(true)
        .with_endpoint(format!("http://{}", listener.local_addr().unwrap()))
        .with_proxy_url("http://127.0.0.1:9")
        .with_proxy_excludes("127.0.0.1");
    s.objects = Some(Objects::s3(builder, None).unwrap());
    if held {
        c.execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,attempt,max_attempts,created_at,updated_at)
            VALUES ('run_held',$1,'train','queued',1,3,now(),now())", &[&ws]).await.unwrap();
        c.batch_execute("INSERT INTO grad_runs(id,name,dataset_name,dataset_version,recipe_kind,resolved_config,price_per_million_tokens,total_steps)
            VALUES ('run_held','t','local',0,'sft','{}',0,10)").await.unwrap();
        c.execute("INSERT INTO grad_artifacts(id,workspace_id,kind,run_id,attempt,step,base_model,recipe_kind,storage_key,sha256,size_bytes,created_at,final)
            VALUES ('ck',$1,'checkpoint','run_held',1,10,'base','sft','/encrypted/v1/synthetic',$2,7,now(),true)", &[&ws,&digest]).await.unwrap();
        // Keep the intent untouched through every guard. No S3 call is allowed.
        for change in [
            "UPDATE grad_jobs SET status='queued'",
            "UPDATE grad_jobs SET payload=jsonb_build_object('encrypted_resume',true),status='running'",
            "UPDATE grad_jobs SET status='queued'; UPDATE grad_artifacts SET attempt=2",
            "UPDATE grad_artifacts SET attempt=1,sha256=repeat('a',64)",
            "UPDATE grad_artifacts SET sha256=repeat('d',64),storage_key='legacy'",
            "UPDATE grad_artifacts SET storage_key='/encrypted/v1/synthetic';
             INSERT INTO grad_artifacts(id,workspace_id,kind,run_id,attempt,step,base_model,recipe_kind,storage_key,sha256,size_bytes,created_at)
             SELECT 'live',workspace_id,'checkpoint',run_id,attempt,11,base_model,recipe_kind,
             'ws/'||workspace_id||'/jobs/'||run_id||'/1/'||sha256,sha256,size_bytes,now() FROM grad_artifacts WHERE id='ck'",
        ] {
            c.batch_execute(change).await.unwrap();
            tokio::time::timeout(std::time::Duration::from_secs(3), s.purge_versions()).await.unwrap().unwrap();
            c.query_one("SELECT FROM grad_version_purge WHERE key=$1 AND retry_at<=now()", &[&key]).await.unwrap();
        }
        c.batch_execute("DELETE FROM grad_artifacts WHERE id='live'")
            .await
            .unwrap();
    }
    let server = tokio::spawn(async move {
        let mut deleted = 0;
        let mut lists = vec![];
        loop {
            let (socket, _) = listener.accept().await.unwrap();
            let mut socket = BufReader::new(socket);
            let mut line = String::new();
            socket.read_line(&mut line).await.unwrap();
            loop {
                let mut header = String::new();
                if socket.read_line(&mut header).await.unwrap() == 0 || header == "\r\n" {
                    break;
                }
            }
            let listing = line.starts_with("GET ");
            let continuation = listing && line.contains("version-id-marker=");
            if continuation {
                let url = url::Url::parse(&format!(
                    "http://fixture{}",
                    line.split_whitespace().nth(1).unwrap()
                ))
                .unwrap();
                assert!(url
                    .query_pairs()
                    .any(|(k, v)| k == "key-marker" && v == key));
                assert!(url
                    .query_pairs()
                    .any(|(k, v)| k == "version-id-marker" && v == "m99"));
            }
            let replaced = replace && listing && deleted == 32;
            let body = if replaced {
                lists.push(deleted);
                format!("<ListVersionsResult><IsTruncated>false</IsTruncated><Version><Key>{key}</Key><IsLatest>true</IsLatest><VersionId>new</VersionId></Version></ListVersionsResult>")
            } else if listing && !continuation {
                let mut body = format!("<ListVersionsResult><IsTruncated>true</IsTruncated><NextKeyMarker>{key}</NextKeyMarker><NextVersionIdMarker>m99</NextVersionIdMarker>");
                for n in 0..100 {
                    body.push_str(&format!("<DeleteMarker><Key>{key}</Key><IsLatest>{}</IsLatest><VersionId>m{n}</VersionId></DeleteMarker>", n == 0));
                }
                body.push_str("</ListVersionsResult>");
                body
            } else if listing {
                // The first batch gets 200s but the server retains every version.
                if lists.len() == 1 {
                    assert_eq!(deleted, 32);
                    deleted = 0;
                }
                lists.push(deleted);
                let end = (deleted + 99).min(105);
                let mut body=format!("<ListVersionsResult><IsTruncated>{}</IsTruncated><DeleteMarker><Key>{key}</Key><IsLatest>false</IsLatest></DeleteMarker>",end<105);
                if end < 105 {
                    body.push_str(&format!("<NextKeyMarker>{key}</NextKeyMarker><NextVersionIdMarker>v98</NextVersionIdMarker>"));
                }
                for n in deleted..end {
                    body.push_str(&format!("<Version><Key>{key}</Key><IsLatest>false</IsLatest><VersionId>v{n}</VersionId></Version>"));
                }
                body.push_str("</ListVersionsResult>");
                body
            } else {
                assert!(line.starts_with(&format!("DELETE /grad/{key}?")));
                let url = url::Url::parse(&format!(
                    "http://fixture{}",
                    line.split_whitespace().nth(1).unwrap()
                ))
                .unwrap();
                assert!(url
                    .query_pairs()
                    .any(|(k, v)| k == "versionId" && v == format!("v{deleted}")));
                deleted += 1;
                String::new()
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket
                .get_mut()
                .write_all(response.as_bytes())
                .await
                .unwrap();
            if replaced || (continuation && deleted == 105) {
                return lists;
            }
        }
    });
    if replace {
        s.purge_versions().await.unwrap();
        assert_eq!(server.await.unwrap(), [0, 32]);
        assert!(c
            .query_opt("SELECT FROM grad_version_purge", &[])
            .await
            .unwrap()
            .is_none());
        drop(c);
        db.cleanup().await;
        return;
    }
    assert!(matches!(s.purge_versions().await, Err(StoreError::Storage)));
    assert!(c
        .query_one("SELECT retry_at > now() FROM grad_version_purge", &[])
        .await
        .unwrap()
        .get::<_, bool>(0));
    c.execute("UPDATE grad_version_purge SET retry_at=now()", &[])
        .await
        .unwrap();
    for pending in [true, true, true, false] {
        s.purge_versions().await.unwrap();
        assert_eq!(
            c.query_opt("SELECT FROM grad_version_purge", &[])
                .await
                .unwrap()
                .is_some(),
            pending
        );
    }
    assert_eq!(
        server.await.unwrap(),
        [0, 0, 0, 32, 32, 64, 64, 96, 96, 105]
    );
    drop(c);
    db.cleanup().await;
}
