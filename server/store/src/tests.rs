//! Exercise the real SQL migrations and store against a disposable schema in
//! GRAD_TEST_DATABASE_URL. Keep ordinary builds independent of a running DB.
use flate2::{write::GzEncoder, Compression};
use serde_json::{json, Value};
use std::io::Write;
use tempfile::tempdir;
use url::Url;

use super::*;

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
async fn successful_publication_and_workspace_scoping() {
    let Some(db) = Database::new().await else {
        return;
    };
    let s = &db.store;
    s.migrate().await.unwrap();
    s.create_dataset("a", "test", &json!({})).await.unwrap();
    s.append_records("a", "test", &[json!({"prompt":"abc"})], None)
        .await
        .unwrap();
    let ds = s.dataset_records("a", "test", None).await.unwrap().unwrap();
    let import = json!({"id":"imp_test","workspace_id":"a","dataset":"test","source":{"kind":"upload","sha256":"a"},"status":"completed"});
    s.save_import("a", &import).await.unwrap();
    assert_eq!(s.import("a", "imp_test").await.unwrap(), Some(import));
    assert!(s.import("b", "imp_test").await.unwrap().is_none());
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
