//! PostgreSQL queries and their failures reach /metrics, also while the
//! database is down. One test per binary: queries are counted per process, so
//! the error counts below are exact until the outage.
use grad_server::{serve_on, Config};
use grad_store::Store;
use sha2::{Digest, Sha256};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::{
    io::{AsyncRead, AsyncWrite},
    net::{TcpListener, TcpStream, UnixStream},
};
use tokio_util::task::AbortOnDropHandle;
use uuid::Uuid;

#[tokio::test]
async fn queries_and_failed_queries_reach_metrics() {
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
    grad_test_stack::enable_test_metrics();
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

/// Scrapes until `done` holds and returns that body. Every scrape answers 200.
async fn scrape_until(http: &reqwest::Client, url: &str, done: impl Fn(&str) -> bool) -> String {
    tokio::time::timeout(Duration::from_secs(60), async {
        loop {
            let res = http
                .get(url)
                .bearer_auth(grad_test_stack::METRICS_TOKEN)
                .send()
                .await
                .unwrap();
            assert_eq!(res.status(), 200);
            let text = res.text().await.unwrap();
            if done(&text) {
                break text;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    })
    .await
    .unwrap()
}

trait Link: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> Link for T {}

/// Forwards connections to the URL's PostgreSQL, over TCP or a Unix socket,
/// and returns the URL that reaches it through 127.0.0.1. Setting the flag
/// stalls them: every socket stays open and nothing is answered. Dropping the
/// handle closes them, also when the test fails, so its schema can be dropped.
async fn proxy(url: &str) -> (String, Arc<AtomicBool>, AbortOnDropHandle<()>) {
    let config: tokio_postgres::Config = url.parse().unwrap();
    let port = config.get_ports().first().copied().unwrap_or(5432);
    let host = config
        .get_hosts()
        .first()
        .cloned()
        .unwrap_or_else(|| tokio_postgres::config::Host::Tcp("localhost".into()));
    let upstream = Arc::new(move || {
        let host = host.clone();
        async move {
            match host {
                tokio_postgres::config::Host::Tcp(name) => {
                    Box::new(TcpStream::connect((name, port)).await.unwrap()) as Box<dyn Link>
                }
                tokio_postgres::config::Host::Unix(dir) => Box::new(
                    UnixStream::connect(dir.join(format!(".s.PGSQL.{port}")))
                        .await
                        .unwrap(),
                ),
            }
        }
    });
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut proxied = reqwest::Url::parse(url).unwrap();
    let query: Vec<(String, String)> = proxied
        .query_pairs()
        .filter(|(name, _)| !matches!(name.as_ref(), "host" | "hostaddr" | "port"))
        .map(|(name, value)| (name.into_owned(), value.into_owned()))
        .collect();
    proxied.set_query(None);
    if !query.is_empty() {
        proxied.query_pairs_mut().extend_pairs(query);
    }
    proxied.set_host(Some("127.0.0.1")).unwrap();
    proxied
        .set_port(Some(listener.local_addr().unwrap().port()))
        .unwrap();
    let stall = Arc::new(AtomicBool::new(false));
    let stalled = stall.clone();
    let task = tokio::spawn(async move {
        let mut links = tokio::task::JoinSet::new();
        loop {
            let (mut client, _) = listener.accept().await.unwrap();
            let (upstream, stalled) = (upstream.clone(), stalled.clone());
            links.spawn(async move {
                let stall = async {
                    while !stalled.load(Ordering::Relaxed) {
                        tokio::time::sleep(Duration::from_millis(20)).await;
                    }
                };
                let mut server = upstream().await;
                tokio::select! {
                    _ = tokio::io::copy_bidirectional(&mut client, &mut server) => return,
                    () = stall => (),
                }
                std::future::pending::<()>().await;
            });
        }
    });
    (proxied.into(), stall, AbortOnDropHandle::new(task))
}

async fn exercise(url: String) {
    let tmp = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let key = Uuid::new_v4().to_string();
    let (proxied, stall, link) = proxy(&url).await;
    let config = Config::new(proxied, &hex::encode(Sha256::digest(&key)))
        .unwrap()
        .with_storage_dir(tmp.path().to_owned());
    let server = AbortOnDropHandle::new(tokio::spawn(serve_on(listener, config)));
    // Longer than a scrape's snapshot budget.
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .unwrap();
    let metrics = format!("http://{addr}/metrics");
    let fresh = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Ok(res) = http
                .get(&metrics)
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
    assert!(
        fresh.lines().any(|l| l == "grad_db_query_errors_total 0"),
        "{fresh}"
    );
    value(&fresh, "grad_db_queries_cancelled_total");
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
            .bearer_auth(grad_test_stack::METRICS_TOKEN)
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

    // A slow snapshot isn't a failure, and a scrape that stops waiting for it
    // serves the last one. Hold a lock the snapshot needs, with a queued job
    // it counts once it gets through.
    let jobs = |text: &str| value(text, r#"grad_jobs_open{kind="train"}"#);
    let mut locker = store.db().await.unwrap();
    let lock = locker.transaction().await.unwrap();
    lock.batch_execute(
        "LOCK TABLE grad_jobs IN ACCESS EXCLUSIVE MODE;
         INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,created_at,updated_at)
         VALUES ('slow','local','train','queued',3,now(),now())",
    )
    .await
    .unwrap();
    // Let the cached snapshot expire. A scraper with a 2 s timeout gets the
    // last one within it.
    tokio::time::sleep(Duration::from_secs(5)).await;
    let start = std::time::Instant::now();
    let stale = http
        .get(&metrics)
        .bearer_auth(grad_test_stack::METRICS_TOKEN)
        .header("X-Prometheus-Scrape-Timeout-Seconds", "2")
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "{:?}",
        start.elapsed()
    );
    assert_eq!(jobs(&stale), 0.);
    // So does KEDA, which gives up at 3 s.
    let start = std::time::Instant::now();
    let depth: serde_json::Value = http
        .get(format!("http://{addr}/metrics/queue?kinds=train"))
        .bearer_auth(grad_test_stack::METRICS_TOKEN)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        start.elapsed() < Duration::from_secs(3),
        "{:?}",
        start.elapsed()
    );
    assert_eq!(depth["open"], 0);
    lock.commit().await.unwrap();
    let done = scrape_until(&http, &metrics, |text| jobs(text) == 1.).await;
    assert_eq!(value(&done, "grad_db_query_errors_total"), 3.);
    // Scrapes further apart than the cache lasts still get it.
    let lock = locker.transaction().await.unwrap();
    lock.batch_execute("LOCK TABLE grad_jobs IN ACCESS EXCLUSIVE MODE")
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_secs(6)).await;
    assert_eq!(jobs(&scrape().await), 1.);
    lock.commit().await.unwrap();

    // Stall the server's own connections: open, but never answered. Scrapes
    // keep answering within their budget while failed queries rise. Which
    // statement fails isn't checked here: background work fails too. The
    // watchdog's count is checked in db.rs.
    stall.store(true, Ordering::Relaxed);
    let stalled = scrape_until(&http, &metrics, |text| {
        value(text, "grad_db_query_errors_total") > 3.
    })
    .await;
    let stalled = value(&stalled, "grad_db_query_errors_total");
    // Close them: the stalled queries fail, and so do new connections.
    drop(link);
    scrape_until(&http, &metrics, |text| {
        value(text, "grad_db_query_errors_total") > stalled
    })
    .await;
    drop(server);
}
