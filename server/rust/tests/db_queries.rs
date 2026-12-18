//! PostgreSQL queries and their failures reach /metrics, also while the
//! database is down. One test per binary: queries are counted per process, so
//! the error counts below are exact until the outage.
use grad_server::{serve_on, Config};
use grad_store::Store;
use sha2::{Digest, Sha256};
use std::time::Duration;
use tokio::net::{TcpListener, TcpStream};
use uuid::Uuid;

#[tokio::test]
async fn queries_and_failed_queries_reach_metrics() {
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
    let (db, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    let schema = format!("grad_queries_{}", Uuid::new_v4().simple());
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

fn value(text: &str, series: &str) -> f64 {
    text.lines()
        .find_map(|l| l.strip_prefix(series)?.strip_prefix(' ')?.parse().ok())
        .unwrap_or_else(|| panic!("{series} missing from {text}"))
}

/// Forwards connections to PostgreSQL until aborted, which closes them all.
async fn proxy(url: &str) -> (String, tokio::task::JoinHandle<()>) {
    let mut url = reqwest::Url::parse(url).unwrap();
    let upstream = (
        url.host_str().unwrap().to_owned(),
        url.port().unwrap_or(5432),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    url.set_host(Some("127.0.0.1")).unwrap();
    url.set_port(Some(listener.local_addr().unwrap().port()))
        .unwrap();
    let task = tokio::spawn(async move {
        let mut links = tokio::task::JoinSet::new();
        loop {
            let (mut client, _) = listener.accept().await.unwrap();
            let upstream = upstream.clone();
            links.spawn(async move {
                let mut server = TcpStream::connect(upstream).await.unwrap();
                let _ = tokio::io::copy_bidirectional(&mut client, &mut server).await;
            });
        }
    });
    (url.into(), task)
}

async fn exercise(url: String) {
    let tmp = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let key = Uuid::new_v4().to_string();
    let (proxied, link) = proxy(&url).await;
    let config = Config::new(proxied, &hex::encode(Sha256::digest(&key)))
        .unwrap()
        .with_storage_dir(tmp.path().to_owned());
    let server = tokio::spawn(serve_on(listener, config));
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(8))
        .build()
        .unwrap();
    let metrics = format!("http://{addr}/metrics");
    let fresh = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Ok(res) = http.get(&metrics).send().await {
                break res.text().await.unwrap();
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap();
    assert!(
        fresh.lines().any(|l| l == "grad_db_query_errors_total 0"),
        "{fresh}"
    );
    // The TypeScript server's bounds.
    for bound in [
        "0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10", "30", "+Inf",
    ] {
        let bucket = format!(r#"grad_db_query_duration_seconds_bucket{{le="{bound}"}} "#);
        assert!(
            fresh.lines().any(|l| l.starts_with(&bucket)),
            "{bucket} missing from {fresh}"
        );
    }
    let scrape = || async {
        http.get(&metrics)
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap()
    };
    let before = value(&fresh, "grad_db_query_duration_seconds_count");
    let runs = http
        .get(format!("http://{addr}/v1/runs"))
        .bearer_auth(&key)
        .send()
        .await
        .unwrap();
    assert_eq!(runs.status(), 200);
    assert!(value(&scrape().await, "grad_db_query_duration_seconds_count") > before);

    let store = Store::connect_lazy(&url).unwrap();
    let errors = || async { value(&scrape().await, "grad_db_query_errors_total") };
    let mut client = store.db().await.unwrap();
    assert!(client.query("SELECT 1/0", &[]).await.is_err());
    assert_eq!(errors().await, 1.);
    let tx = client.transaction().await.unwrap();
    assert!(tx.execute("SELECT 1/0", &[]).await.is_err());
    tx.rollback().await.unwrap();
    assert_eq!(errors().await, 2.);
    // In an outage no statement reaches PostgreSQL: the checkout fails instead.
    let down = Store::connect_lazy("postgres://grad@127.0.0.1:1/grad").unwrap();
    assert!(down.db().await.is_err());
    assert_eq!(errors().await, 3.);

    // Cut the server's own connections. Once its cached queue snapshot
    // expires, /metrics still answers, with the failures it counted.
    link.abort();
    let _ = link.await;
    let outage = tokio::time::timeout(Duration::from_secs(15), async {
        loop {
            let res = http.get(&metrics).send().await.unwrap();
            assert_eq!(res.status(), 200);
            let text = res.text().await.unwrap();
            if !text.contains("grad_jobs_open") {
                break text;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    })
    .await
    .unwrap();
    assert!(value(&outage, "grad_db_query_errors_total") > 3.);
    server.abort();
}
