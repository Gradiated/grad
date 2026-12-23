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
    // The test scrapes its server's own /metrics on the API port, without a token.
    let enabled = std::env::var("METRICS_ENABLED");
    assert!(
        enabled
            .as_deref()
            .map_or(true, |v| matches!(v, "true" | "1")),
        "unset METRICS_ENABLED: the test reads the server's /metrics"
    );
    // The server rejects even an empty port, but ignores an empty token.
    let port = std::env::var_os("METRICS_PORT");
    assert!(
        port.is_none(),
        "unset METRICS_PORT: the test scrapes /metrics on the API port"
    );
    let token = std::env::var("METRICS_TOKEN").unwrap_or_default();
    assert!(
        token.is_empty(),
        "unset METRICS_TOKEN: the test scrapes /metrics without one"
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
        // A server that fails to start shows why, not just a scrape timeout.
        if let Err(error) = serve_on(listener, config).await {
            eprintln!("test server stopped: {error}");
        }
    });
    (addr, server, storage)
}

/// A series' value in a scrape, if it has the series: the line that names
/// exactly that series and label set, then its value.
#[track_caller]
fn value(text: &str, series: &str) -> Option<u64> {
    let raw = text
        .lines()
        .find_map(|l| l.strip_prefix(series)?.strip_prefix(' '))?;
    match raw.trim().parse() {
        Ok(count) => Some(count),
        Err(_) => panic!("{series} has value {raw:?}, not a count"),
    }
}

/// How much a series rose from one scrape to a later one. It must be in the
/// later scrape. One first exported in between rose from 0.
#[track_caller]
fn rise(later: &str, earlier: &str, series: &str) -> u64 {
    let Some(now) = value(later, series) else {
        panic!("{series} is missing from the later scrape:\n{later}");
    };
    let then = value(earlier, series).unwrap_or(0);
    match now.checked_sub(then) {
        Some(rose) => rose,
        None => panic!("{series} fell from {then} to {now}"),
    }
}

async fn exercise(addr: std::net::SocketAddr, s3: grad_test_stack::Bucket) {
    let scrape = || async {
        // Straight to the local server, whatever HTTP_PROXY says.
        let http = reqwest::Client::builder().no_proxy().build().unwrap();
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
    let named = |name: &str, secret: &str| {
        let builder = AmazonS3Builder::new()
            .with_bucket_name(name)
            .with_region(s3.region)
            .with_endpoint(&s3.endpoint)
            .with_allow_http(true)
            .with_access_key_id(&s3.access_key_id)
            .with_secret_access_key(secret)
            // A configured proxy stops reqwest from reading HTTP_PROXY, and
            // this one is bypassed for the local bucket: straight there.
            .with_proxy_url("http://127.0.0.1:9")
            .with_proxy_excludes("127.0.0.1,localhost,::1");
        Objects::s3(builder, None).unwrap()
    };
    let bucket = |secret: &str| named(s3.bucket, secret);
    let name = "grad_storage_operation_duration_seconds";
    let count = |op: &str| format!(r#"{name}_count{{op="{op}"}}"#);
    let errors = |op: &str| format!(r#"grad_storage_operation_errors_total{{op="{op}"}}"#);
    // The server shares this process's counters, so compare against a baseline.
    let before = scrape().await;
    // Every op a directory can call starts at 0, before any failure.
    for op in ["head", "get", "copy"] {
        let cancelled = format!(r#"grad_storage_operations_cancelled_total{{op="{op}"}}"#);
        for series in [errors(op), cancelled] {
            let line = format!("{series} ");
            assert!(
                before.lines().any(|l| l.starts_with(&line)),
                "{line} missing from {before}"
            );
        }
    }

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
    assert!(matches!(
        objects.copy("ws/metrics/missing", "ws/metrics/b").await,
        Err(StoreError::NotFound)
    ));

    let after = scrape().await;
    for op in ["put", "get", "presignDownload", "presignUpload", "head"] {
        // The TypeScript server's bounds.
        for le in [
            "0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10", "30",
        ] {
            let line = format!(r#"{name}_bucket{{op="{op}",le="{le}"}} "#);
            assert!(after.contains(&line), "{line} missing from {after}");
        }
        assert_eq!(
            rise(
                &after,
                &before,
                &format!(r#"{name}_bucket{{op="{op}",le="+Inf"}}"#)
            ),
            1,
            "{op}"
        );
        assert_eq!(rise(&after, &before, &count(op)), 1, "{op}");
    }
    // A missing key is an answer.
    assert_eq!(rise(&after, &before, &count("copy")), 1);
    for op in ["head", "get", "copy"] {
        assert_eq!(rise(&after, &before, &errors(op)), 0, "{op}");
    }

    let wrong = bucket("not-the-secret");
    assert!(matches!(
        wrong.get("ws/metrics/a").await,
        Err(StoreError::Storage)
    ));
    let failed = scrape().await;
    assert_eq!(rise(&failed, &after, &count("get")), 1);
    assert_eq!(rise(&failed, &after, &errors("get")), 1);
    assert_eq!(rise(&failed, &after, &errors("head")), 0);

    // A missing bucket counts, and callers see nothing about it: NotFound on
    // a read, Storage on a write. SeaweedFS creates a bucket on its first
    // put, so a put can't show it here.
    let absent = named("grad-absent", &s3.secret_access_key);
    let read = absent.get("ws/metrics/a").await.map(drop);
    assert!(matches!(read, Err(StoreError::NotFound)), "{read:?}");
    let write = absent.delete("ws/metrics/a").await;
    assert!(matches!(write, Err(StoreError::Storage)), "{write:?}");
    let gone = scrape().await;
    for op in ["get", "delete"] {
        assert_eq!(rise(&gone, &failed, &errors(op)), 1, "{op}");
    }
}
