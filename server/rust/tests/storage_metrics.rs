//! Object storage calls against a real bucket reach /metrics. One test per
//! binary: storage calls are counted per process, and the server reads its
//! bucket from the process environment.
use grad_server::{migrate, serve_on, Config};
use grad_store::{Store, StoreError};
use sha2::{Digest, Sha256};
use std::time::Duration;
use tokio::net::TcpListener;
use uuid::Uuid;

#[tokio::test]
async fn storage_calls_count_by_op() {
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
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
    let result = tokio::spawn(exercise(
        format!("{url}{sep}options=-csearch_path%3D{schema}"),
        bucket.s3.clone(),
    ))
    .await;
    db.batch_execute(&format!("DROP SCHEMA {schema} CASCADE"))
        .await
        .unwrap();
    result.unwrap();
}

async fn exercise(url: String, s3: grad_test_stack::Bucket) {
    migrate(&url).await.unwrap();
    for (name, value) in [
        ("S3_BUCKET", s3.bucket),
        ("S3_ENDPOINT", &s3.endpoint),
        ("S3_REGION", s3.region),
        ("AWS_ACCESS_KEY_ID", &s3.access_key_id),
        ("AWS_SECRET_ACCESS_KEY", &s3.secret_access_key),
    ] {
        std::env::set_var(name, value);
    }
    std::env::remove_var("S3_PUBLIC_ENDPOINT");
    std::env::remove_var("AWS_SESSION_TOKEN");
    let bucket = |url: &str| Store::connect_lazy(url).unwrap().with_object_env().unwrap();

    let store = bucket(&url);
    let objects = store.objects().unwrap();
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

    // The server reads the bucket from the environment before it answers.
    let tmp = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let key = Uuid::new_v4().to_string();
    let config = Config::new(url.clone(), &hex::encode(Sha256::digest(&key)))
        .unwrap()
        .with_storage_dir(tmp.path().to_owned());
    let server = tokio::spawn(serve_on(listener, config));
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
    // A missing key is an answer, and every op the bucket has starts at 0.
    for op in ["head", "get", "copy", "presignUpload"] {
        let line = format!(r#"grad_storage_operation_errors_total{{op="{op}"}} 0"#);
        assert!(
            text.lines().any(|l| l == line),
            "{line} missing from {text}"
        );
    }

    std::env::set_var("AWS_SECRET_ACCESS_KEY", "not-the-secret");
    let wrong = bucket(&url);
    assert!(matches!(
        wrong.objects().unwrap().get("ws/metrics/a").await,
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
    server.abort();
}
