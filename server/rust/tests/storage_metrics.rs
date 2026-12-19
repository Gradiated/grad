//! Object storage calls against a real bucket reach /metrics. One test per
//! binary: storage calls are counted per process, so the counts are exact.
use grad_server::{migrate, serve_on, Config};
use grad_store::{Objects, StoreError};
use object_store::aws::AmazonS3Builder;
use sha2::{Digest, Sha256};
use std::time::Duration;
use tokio::net::TcpListener;
use uuid::Uuid;

#[tokio::test]
async fn storage_calls_count_by_op() {
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
    if std::env::var("GRAD_SKIP_LIVE").as_deref() == Ok("1") {
        eprintln!("skipping the test bucket: GRAD_SKIP_LIVE=1");
        return;
    }
    // The test server reads S3_BUCKET like any other, and its maintenance
    // sweep would delete that bucket's objects the test schema doesn't know.
    assert!(
        std::env::var("S3_BUCKET").map_or(true, |b| b.trim().is_empty()),
        "unset S3_BUCKET: the test server would sweep that bucket"
    );
    let bucket = grad_test_stack::bucket()
        .await
        .expect("start the test bucket (needs Docker)");
    let (db, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    let schema = format!("grad_storage_{}", Uuid::new_v4().simple());
    db.batch_execute(&format!("CREATE SCHEMA {schema}"))
        .await
        .unwrap();
    let sep = if url.contains('?') { '&' } else { '?' };
    let url = format!("{url}{sep}options=-csearch_path%3D{schema}");
    // Every step that can fail runs in a task, so the schema is always dropped.
    let result = match tokio::spawn(start(url)).await {
        Ok((addr, server, _storage)) => {
            let result = tokio::spawn(exercise(addr, bucket.s3.clone())).await;
            // Stop the server before its schema goes, whether or not the test passed.
            server.abort();
            let _ = server.await;
            result
        }
        Err(e) => Err(e),
    };
    db.batch_execute(&format!("DROP SCHEMA {schema} CASCADE"))
        .await
        .unwrap();
    result.unwrap();
}

/// Without S3_BUCKET the server stores objects in a directory. Its scrape
/// shows this process's calls, and starts the ops a directory has at 0.
async fn start(
    url: String,
) -> (
    std::net::SocketAddr,
    tokio::task::JoinHandle<()>,
    tempfile::TempDir,
) {
    migrate(&url).await.unwrap();
    let storage = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let key = Uuid::new_v4().to_string();
    let config = Config::new(url, &hex::encode(Sha256::digest(&key)))
        .unwrap()
        .with_storage_dir(storage.path().to_owned());
    let server = tokio::spawn(async move {
        let _ = serve_on(listener, config).await;
    });
    (addr, server, storage)
}

async fn exercise(addr: std::net::SocketAddr, s3: grad_test_stack::Bucket) {
    let bucket = |secret: &str| {
        let builder = AmazonS3Builder::new()
            .with_bucket_name(s3.bucket)
            .with_region(s3.region)
            .with_endpoint(&s3.endpoint)
            .with_allow_http(true)
            .with_access_key_id(&s3.access_key_id)
            .with_secret_access_key(secret);
        Objects::s3(builder, None).unwrap()
    };

    let objects = bucket(&s3.secret_access_key);
    objects
        .put("ws/metrics/a", b"hello".to_vec())
        .await
        .unwrap();
    assert_eq!(objects.get("ws/metrics/a").await.unwrap(), b"hello");
    assert!(objects.signed_get("ws/metrics/a").await.unwrap().is_some());
    let digest = "00".repeat(32);
    let key = format!("uploads/metrics/{digest}");
    assert!(objects
        .signed_put(&key, &digest, 5, true)
        .await
        .unwrap()
        .is_some());
    assert!(matches!(
        objects.head("ws/metrics/missing").await,
        Err(StoreError::NotFound)
    ));

    let scrape = || async {
        let http = reqwest::Client::new();
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                if let Ok(res) = http.get(format!("http://{addr}/metrics")).send().await {
                    if res.status().is_success() {
                        break res.text().await.unwrap();
                    }
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        })
        .await
        .unwrap()
    };
    let text = scrape().await;
    let name = "grad_storage_operation_duration_seconds";
    for op in ["put", "get", "presignDownload", "presignUpload", "head"] {
        // The TypeScript server's bounds.
        for le in [
            "0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10", "30",
        ] {
            let line = format!(r#"{name}_bucket{{op="{op}",le="{le}"}} "#);
            assert!(text.contains(&line), "{line} missing from {text}");
        }
        for line in [
            format!(r#"{name}_bucket{{op="{op}",le="+Inf"}} 1"#),
            format!(r#"{name}_count{{op="{op}"}} 1"#),
        ] {
            assert!(
                text.lines().any(|l| l == line),
                "{line} missing from {text}"
            );
        }
    }
    // A missing key is an answer.
    for op in ["head", "get", "copy"] {
        let line = format!(r#"grad_storage_operation_errors_total{{op="{op}"}} 0"#);
        assert!(
            text.lines().any(|l| l == line),
            "{line} missing from {text}"
        );
    }

    let wrong = bucket("not-the-secret");
    assert!(matches!(
        wrong.get("ws/metrics/a").await,
        Err(StoreError::Storage)
    ));
    let text = scrape().await;
    for line in [
        format!(r#"{name}_count{{op="get"}} 2"#),
        r#"grad_storage_operation_errors_total{op="get"} 1"#.into(),
        r#"grad_storage_operation_errors_total{op="head"} 0"#.into(),
    ] {
        assert!(
            text.lines().any(|l| l == line),
            "{line} missing from {text}"
        );
    }
}
