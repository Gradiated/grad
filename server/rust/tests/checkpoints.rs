//! Registered checkpoints reach /metrics. One test per binary: checkpoints
//! are counted per process, so the counts below are exact.
use grad_server::{migrate, serve_on, Config};
use grad_store::Store;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::time::Duration;
use tokio::net::TcpListener;
use uuid::Uuid;

#[tokio::test]
async fn new_checkpoints_count_by_reason() {
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
    grad_test_stack::enable_test_metrics();
    let (db, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    let schema = format!("grad_checkpoints_{}", Uuid::new_v4().simple());
    db.batch_execute(&format!("CREATE SCHEMA {schema}"))
        .await
        .unwrap();
    let sep = if url.contains('?') { '&' } else { '?' };
    let result = tokio::spawn(exercise(format!(
        "{url}{sep}options=-csearch_path%3D{schema}"
    )))
    .await;
    db.batch_execute(&format!("DROP SCHEMA {schema} CASCADE"))
        .await
        .unwrap();
    result.unwrap();
}

async fn exercise(url: String) {
    migrate(&url).await.unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::connect(&url)
        .await
        .unwrap()
        .with_blob_dir(tmp.path());
    store
        .create_dataset("local", "train", &json!({}))
        .await
        .unwrap();
    store
        .append_records("local", "train", &[json!({"prompt":"one"})], None)
        .await
        .unwrap();
    let dataset = store
        .dataset_records("local", "train", None)
        .await
        .unwrap()
        .unwrap();
    let plan = json!({"estimated_steps":2,"price_per_million_tokens":0.0,"min_gpu_memory_gb":null,
        "resolved_config":{"name":"ckpt","recipe_kind":"sft","model":"tiny","max_seq_len":128},"warnings":[]});
    let run = store
        .create_run("local", &dataset, &plan, None, None)
        .await
        .unwrap();
    let mut req = json!({"worker_id":"w","worker_key":"key","lease_seconds":120});
    let job = store
        .claim_training(&store.worker_claim(&req).unwrap())
        .await
        .unwrap()
        .unwrap();
    req["attempt"] = job["attempt"].clone();
    let lease = store
        .training_lease(run["id"].as_str().unwrap(), &req)
        .await
        .unwrap();
    let mut ids = Vec::new();
    // A worker that retries a registration it already made counts once.
    for (step, sha, metadata) in [
        (1, "a", json!({"reason":"periodic","upload_seconds":0.5})),
        (1, "a", json!({"reason":"periodic","upload_seconds":0.5})),
        (2, "b", json!({"reason":"emergency","upload_seconds":0.5})),
    ] {
        req["step"] = step.into();
        req["upload_id"] = sha.repeat(64).into();
        req["metadata"] = metadata;
        let checkpoint = store
            .record_checkpoint(&lease, &req, "blob", 10)
            .await
            .unwrap();
        ids.push(checkpoint["id"].clone());
    }
    assert_eq!(ids[0], ids[1]);
    assert_ne!(ids[1], ids[2]);
    // Retention can expire a new checkpoint at once, below a run's three newest, as a
    // resumed run may register. Its registration is refused, so it isn't counted.
    let mut dpo = plan.clone();
    dpo["resolved_config"]["recipe_kind"] = "dpo".into();
    let run = store
        .create_run("local", &dataset, &dpo, None, None)
        .await
        .unwrap();
    let mut req = json!({"worker_id":"w2","worker_key":"key2","lease_seconds":120});
    let job = store
        .claim_training(&store.worker_claim(&req).unwrap())
        .await
        .unwrap()
        .unwrap();
    req["attempt"] = job["attempt"].clone();
    let lease = store
        .training_lease(run["id"].as_str().unwrap(), &req)
        .await
        .unwrap();
    for (step, sha) in [(3, "c"), (4, "d"), (5, "e"), (1, "f")] {
        req["step"] = step.into();
        req["upload_id"] = sha.repeat(64).into();
        req["metadata"] = json!({"reason":"periodic"});
        let result = store.record_checkpoint(&lease, &req, "blob", 10).await;
        assert_eq!(result.is_ok(), step != 1, "step {step}: {result:?}");
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let key = Uuid::new_v4().to_string();
    let config = Config::new(url, &hex::encode(Sha256::digest(&key)))
        .unwrap()
        .with_storage_dir(tmp.path().to_owned());
    let server = tokio::spawn(serve_on(listener, config));
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(8))
        .build()
        .unwrap();
    let text = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Ok(res) = http
                .get(format!("http://{addr}/metrics"))
                .bearer_auth(grad_test_stack::METRICS_TOKEN)
                .send()
                .await
            {
                break res.text().await.unwrap();
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap();
    for line in [
        r#"grad_checkpoints_total{recipe_kind="sft",reason="periodic"} 1"#,
        r#"grad_checkpoints_total{recipe_kind="sft",reason="emergency"} 1"#,
        r#"grad_checkpoints_total{recipe_kind="dpo",reason="periodic"} 3"#,
        r#"grad_checkpoints_total{recipe_kind="dpo",reason="emergency"} 0"#,
    ] {
        assert!(
            text.lines().any(|l| l == line),
            "{line} missing from {text}"
        );
    }
    server.abort();
}
