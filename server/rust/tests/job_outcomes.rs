//! Each job kind's terminal transition reaches /metrics. One test per binary:
//! job outcomes are counted per process, so the counts below are exact.
use grad_server::{migrate, serve_on, Config};
use grad_store::Store;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::time::Duration;
use tokio::net::TcpListener;
use uuid::Uuid;

#[tokio::test]
async fn every_job_kind_counts_when_it_finishes() {
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
    grad_test_stack::enable_test_metrics();
    let (db, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    let schema = format!("grad_outcomes_{}", Uuid::new_v4().simple());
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
    let (db, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    // One job of each kind whose last attempt's lease ran out.
    db.batch_execute(
        "INSERT INTO grad_jobs(id,workspace_id,kind,status,attempt,max_attempts,failed_attempts,payload,
             worker_id,worker_key,lease_expires_at,created_at,updated_at)
         SELECT id,'local',kind,'running',1,1,0,payload::jsonb,'worker','key',now()-interval '1 minute',
             now()-interval '1 hour',now()-interval '1 hour' FROM (VALUES
           ('train','train','{\"executor\":\"local\"}'),
           ('import','import','{}'),
           ('sync','import','{\"source\":{\"source_id\":\"src\"}}'),
           ('eval','eval','{}'),
           ('trainer','trainer','{}'),
           ('dataset','dataset','{\"op\":\"fold\"}')
         ) AS j(id,kind,payload);
         INSERT INTO grad_trainers(id,name,model,adapter,max_cost_usd,idle_timeout_s,max_seq_len,price_per_million_tokens)
         VALUES ('trainer','trainer','test/tiny-qwen3','{}',1,60,128,0);",
    )
    .await
    .unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::connect(&url)
        .await
        .unwrap()
        .with_blob_dir(tmp.path());
    assert!(store.claim_run("worker").await.unwrap().is_none());
    let worker = json!({"worker_id":"other","worker_key":"other"});
    assert!(store.claim_import(&worker).await.unwrap().is_none());
    assert!(store
        .claim_eval("other", "other", 60)
        .await
        .unwrap()
        .is_none());
    store.maintain_trainers().await.unwrap();
    store.recover_pending_datasets().await.unwrap();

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
    for (kind, code) in [
        ("train", "attempts_exhausted"),
        ("import", "attempts_exhausted"),
        ("sync", "attempts_exhausted"),
        ("eval", "attempts_exhausted"),
        ("trainer", "job_error"),
        ("dataset", "attempts_exhausted"),
    ] {
        let tags = format!(r#"kind="{kind}",recipe_kind="none""#);
        for line in [
            format!(r#"grad_job_duration_seconds_count{{{tags},status="failed"}} 1"#),
            format!(r#"grad_job_duration_seconds_bucket{{{tags},status="failed",le="3600"}} 0"#),
            format!(r#"grad_job_duration_seconds_bucket{{{tags},status="failed",le="7200"}} 1"#),
            format!(r#"grad_job_failures_total{{{tags},error_code="{code}"}} 1"#),
        ] {
            assert!(
                text.lines().any(|l| l == line),
                "{line} missing from {text}"
            );
        }
    }
    server.abort();
}
