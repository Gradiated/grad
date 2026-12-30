//! A call past its deadline must not cost the next call a new connection. Prod 2026-12-04: from
//! ~93 ms away, one router select past the 300 ms deadline made every later one time out, since
//! the timeout closed the connection and a new TLS handshake doesn't fit in 300 ms.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use grad::deployed::{DRAIN_GRACE, MAX_DRAINING};
use grad::*;
use serde_json::{json, Value};

const WS: &str = "0193a1b2-0000-7000-8000-000000000001";
const VERSION: &str = "0193a1b2-0000-7000-8000-0000000000aa";
const SELECT: &str = "/v1/systemone";

/// One request the server read.
struct Hit {
    /// The connection (in the order they were opened) and the request on it, from 0.
    conn: usize,
    request: usize,
    /// Selects or decisions this connection answered before this request.
    posts_before: usize,
    path: String,
    body: Value,
}

impl Hit {
    fn is_post(&self) -> bool {
        self.path == SELECT
    }
}

/// How long the server waits before answering a request.
type Delay = dyn Fn(&Hit) -> Duration + Send + Sync;

/// A delay that closes the connection after reading the request, without answering.
const HANG_UP: Duration = Duration::MAX;

/// A local HTTP/1.1 keep-alive server answering the router and decision routes.
struct Server {
    url: String,
    opened: Arc<AtomicUsize>,
    open: Arc<AtomicUsize>,
    /// The connection of every select or decision read, in order.
    posts: Arc<Mutex<Vec<usize>>>,
}

impl Server {
    fn start(delay: impl Fn(&Hit) -> Duration + Send + Sync + 'static) -> Server {
        Server::with(false, delay)
    }

    /// `metadata_closes`: connections that answered anything but a select or decision close, so
    /// only those can warm the pool.
    fn with(
        metadata_closes: bool,
        delay: impl Fn(&Hit) -> Duration + Send + Sync + 'static,
    ) -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let opened = Arc::new(AtomicUsize::new(0));
        let open = Arc::new(AtomicUsize::new(0));
        let posts = Arc::new(Mutex::new(Vec::new()));
        let delay: Arc<Delay> = Arc::new(delay);
        let (count, now, log) = (opened.clone(), open.clone(), posts.clone());
        thread::spawn(move || {
            for conn in listener.incoming() {
                let Ok(conn) = conn else { return };
                let index = count.fetch_add(1, Ordering::SeqCst);
                let (delay, now, log) = (delay.clone(), now.clone(), log.clone());
                now.fetch_add(1, Ordering::SeqCst);
                thread::spawn(move || {
                    let _ = serve(conn, index, metadata_closes, &*delay, &log);
                    now.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        Server {
            url,
            opened,
            open,
            posts,
        }
    }

    /// Connections opened so far.
    fn opened(&self) -> usize {
        self.opened.load(Ordering::SeqCst)
    }

    /// Connections the client hasn't closed.
    fn open(&self) -> usize {
        self.open.load(Ordering::SeqCst)
    }

    /// The connection of every select or decision read, in order.
    fn posts(&self) -> Vec<usize> {
        self.posts.lock().unwrap().clone()
    }
}

fn serve(
    mut conn: TcpStream,
    index: usize,
    metadata_closes: bool,
    delay: &Delay,
    posts: &Mutex<Vec<usize>>,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(conn.try_clone()?);
    let mut posts_before = 0;
    for request in 0.. {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            return Ok(());
        }
        let path = line.split(' ').nth(1).unwrap_or("").to_string();
        let mut length = 0;
        loop {
            let mut header = String::new();
            reader.read_line(&mut header)?;
            let header = header.trim_end();
            if header.is_empty() {
                break;
            }
            if let Some((k, v)) = header.split_once(':') {
                if k.eq_ignore_ascii_case("content-length") {
                    length = v.trim().parse().unwrap_or(0);
                }
            }
        }
        let mut body = vec![0u8; length];
        reader.read_exact(&mut body)?;
        let hit = Hit {
            conn: index,
            request,
            posts_before,
            path,
            body: serde_json::from_slice(&body).unwrap_or_default(),
        };
        if hit.is_post() {
            posts.lock().unwrap().push(index);
            posts_before += 1;
        }
        let delay = delay(&hit);
        if delay == HANG_UP {
            return Ok(());
        }
        wait(&conn, delay)?;
        let answer = serde_json::to_vec(&route(&hit.path, &hit.body)).unwrap();
        let close = metadata_closes && !hit.is_post();
        conn.write_all(
            format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n{}\r\n",
                answer.len(),
                if close { "connection: close\r\n" } else { "" }
            )
            .as_bytes(),
        )?;
        conn.write_all(&answer)?;
        if close {
            return Ok(());
        }
    }
    Ok(())
}

/// Sleep for `delay`, returning early with an error when the client closes the connection.
fn wait(conn: &TcpStream, delay: Duration) -> std::io::Result<()> {
    let until = std::time::Instant::now() + delay;
    conn.set_nonblocking(true)?;
    while std::time::Instant::now() < until {
        match conn.peek(&mut [0u8; 1]) {
            Ok(0) => return Err(std::io::ErrorKind::ConnectionAborted.into()),
            Err(e) if e.kind() != std::io::ErrorKind::WouldBlock => return Err(e),
            _ => thread::sleep(Duration::from_millis(10)),
        }
    }
    conn.set_nonblocking(false)
}

fn route(path: &str, asked: &Value) -> Value {
    let router = format!("/api/v1/workspaces/{WS}/models/support-router");
    let triage = format!("/api/v1/workspaces/{WS}/models/support-triage");
    match path {
        "/v1/whoami" => {
            json!({"workspace_id": WS, "auth_kind": "api_key", "deployment_mode": "cloud", "capabilities": {}})
        }
        "/api/v1/credentials/current" => json!({"workspace_id": WS, "organization_slug": "acme"}),
        p if p == router || p == triage => json!({"id": "t", "production_version_id": VERSION}),
        p if p == format!("{router}/versions/{VERSION}") => {
            json!({"id": VERSION, "name": "2026-12-03-1", "adapter": {
            "format": "router_bundle", "candidates": ["openai/gpt-5-mini", "openai/gpt-5.5"], "fallback_model": "openai/gpt-5.5"}})
        }
        p if p == format!("{triage}/versions/{VERSION}") => {
            json!({"id": VERSION, "name": "2026-12-03-1", "adapter": {
            "format": "decision_bundle", "questions": {"escalate": {"type": "noul", "options": ["true", "false"], "instructions": "Escalate?", "criteria": null}}}})
        }
        SELECT => {
            if asked["questions"].get("model").is_some() {
                json!({"model": "acme/support-router/2026-12-03-1", "answers": {"model": {"type": "choice", "choice": "openai/gpt-5-mini",
                    "confidence": 0.9, "probabilities": {"openai/gpt-5-mini": 0.9, "openai/gpt-5.5": 0.1}}}})
            } else {
                json!({"model": "acme/support-triage/2026-12-03-1", "answers": {"escalate": {"type": "noul", "noul": 0.9}}})
            }
        }
        _ => json!({}),
    }
}

fn client(server: &Server) -> Client {
    Client::builder()
        .ignore_env(true)
        .ignore_config_file(true)
        .base_url(&server.url)
        .api_key("grad_test_key")
        .build()
        .unwrap()
}

fn messages() -> Vec<Value> {
    vec![json!({"role": "user", "content": "I was charged twice."})]
}

/// Messages the test server answers after `ms` milliseconds.
fn messages_taking(ms: u64) -> Vec<Value> {
    vec![json!({"role": "user", "content": format!("take {ms}")})]
}

/// The delay `messages_taking` asked for.
fn asked_delay(hit: &Hit) -> Duration {
    let content = hit.body["state"][0]["content"].as_str().unwrap_or_default();
    Duration::from_millis(
        content
            .strip_prefix("take ")
            .and_then(|ms| ms.parse().ok())
            .unwrap_or(0),
    )
}

/// Lets hyper put a connection whose answer was just read back in the pool (it does so on its
/// own task). A checkout that finds no idle connection also starts a spare connect, which joins
/// the pool if the checkout wins, so tests assert "one connection, none new" rather than which.
async fn settle() {
    tokio::time::sleep(Duration::from_millis(50)).await;
}

/// The outcome of five strict selects (300 ms deadline), 400 ms apart.
async fn selects(router: &Router) -> Vec<String> {
    let mut out = Vec::new();
    for _ in 0..5 {
        let options = SelectOptions {
            strict: true,
            timeout: Some(Duration::from_millis(300)),
            ..Default::default()
        };
        out.push(match router.select(&messages(), options).await {
            Ok(pick) => pick.model,
            Err(_) => "timeout".into(),
        });
        // Long enough for a slow (400 ms) call to finish in the background and be pooled.
        tokio::time::sleep(Duration::from_millis(400)).await;
    }
    out
}

const PICK: &str = "openai/gpt-5-mini";

fn router_with_candidates(server: &Server) -> Router {
    client(server)
        .router::<String>(
            "acme/support-router",
            RouterOptions {
                fallback: Some("openai/gpt-5.5".into()),
                candidates: Some(vec!["openai/gpt-5-mini".into(), "openai/gpt-5.5".into()]),
                ..Default::default()
            },
        )
        .unwrap()
}

/// Distinct connections in `conns`.
fn distinct(conns: &[usize]) -> usize {
    let mut conns = conns.to_vec();
    conns.sort_unstable();
    conns.dedup();
    conns.len()
}

#[tokio::test(flavor = "multi_thread")]
async fn one_slow_select_does_not_make_the_next_ones_time_out() {
    // A connection opened after the warm-up costs 400 ms on its first answer (a far-away
    // handshake); so does the second select on the connection that served the first.
    let warm = Arc::new(AtomicUsize::new(usize::MAX));
    let opened_before = warm.clone();
    let server = Server::start(move |hit| {
        let new = hit.conn >= opened_before.load(Ordering::SeqCst);
        if (hit.request == 0 && new) || (hit.is_post() && hit.posts_before == 1) {
            Duration::from_millis(400)
        } else {
            Duration::ZERO
        }
    });
    let router = client(&server)
        .router::<String>("acme/support-router", RouterOptions::default())
        .unwrap();
    router.info(false).await.unwrap(); // Opens the pool and caches the candidates.
    settle().await;
    warm.store(server.opened(), Ordering::SeqCst);
    assert_eq!(
        selects(&router).await,
        [PICK, "timeout", PICK, PICK, PICK].map(String::from)
    );
    assert_eq!(
        distinct(&server.posts()),
        1,
        "every select on one connection"
    );
    assert_eq!(
        server.opened(),
        warm.load(Ordering::SeqCst),
        "no new connection"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cold_select_past_the_deadline_warms_the_pool() {
    // A new connection's first select takes 400 ms, longer than the 300 ms deadline (and the
    // background metadata load can't warm the pool for it).
    let server = Server::with(true, |hit| {
        if hit.is_post() && hit.request == 0 {
            Duration::from_millis(400)
        } else {
            Duration::ZERO
        }
    });
    let router = router_with_candidates(&server);
    let got = selects(&router).await;
    assert_eq!(got[0], "timeout");
    assert_eq!(got[1..], [PICK, PICK, PICK, PICK].map(String::from));
    assert_eq!(
        distinct(&server.posts()),
        1,
        "every select on one connection"
    );
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
struct Escalate {
    /// Escalate?
    escalate: bool,
}

#[tokio::test(flavor = "multi_thread")]
async fn a_slow_decision_keeps_its_connection_for_the_next() {
    let server = Server::start(|hit| {
        if hit.is_post() && hit.posts_before == 1 {
            Duration::from_millis(400)
        } else {
            Duration::ZERO
        }
    });
    let triage = client(&server)
        .decision::<Escalate>("acme/support-triage")
        .unwrap();
    triage.check().await.unwrap(); // Loads the contract (opens the pool).
    settle().await;
    let warm = server.opened();
    let mut out = Vec::new();
    for _ in 0..4 {
        let options = DecideOptions {
            timeout: Some(Duration::from_millis(300)),
            ..Default::default()
        };
        out.push(triage.decide(&json!("hi"), options).await.is_ok());
        // Long enough for the slow (400 ms) decision to finish in the background and be pooled.
        tokio::time::sleep(Duration::from_millis(400)).await;
    }
    assert_eq!(out, [true, false, true, true]);
    assert_eq!(
        distinct(&server.posts()),
        1,
        "every decision on one connection"
    );
    assert_eq!(server.opened(), warm, "no new connection");
}

#[tokio::test(flavor = "multi_thread")]
async fn only_a_few_selects_run_past_the_deadline_and_not_for_long() {
    let server = Server::with(true, |hit| {
        if hit.is_post() {
            Duration::from_secs(30)
        } else {
            Duration::ZERO
        }
    });
    let router = router_with_candidates(&server);
    let calls = (0..MAX_DRAINING + 4).map(|_| {
        let router = router.clone();
        tokio::spawn(async move {
            let options = SelectOptions {
                timeout: Some(Duration::from_millis(200)),
                ..Default::default()
            };
            router.select(&messages(), options).await.unwrap().fallback
        })
    });
    for call in calls.collect::<Vec<_>>() {
        assert!(call.await.unwrap());
    }
    // The four without a place stopped at the deadline; the rest stop after DRAIN_GRACE.
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(server.open(), MAX_DRAINING);
    tokio::time::sleep(DRAIN_GRACE).await;
    assert_eq!(server.open(), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn calls_that_finished_in_time_dont_keep_a_slow_one_from_draining() {
    // A place to run past the deadline is taken when the caller gives up, not when the call
    // starts: twelve calls in flight (that will finish in time) when four slow ones start must
    // not leave the slow ones without a place, which would close their connections.
    let server = Server::with(true, asked_delay);
    let router = router_with_candidates(&server);
    let select = |ms: u64| {
        let router = router.clone();
        tokio::spawn(async move {
            let options = SelectOptions {
                strict: true,
                timeout: Some(Duration::from_millis(300)),
                ..Default::default()
            };
            router.select(&messages_taking(ms), options).await.is_ok()
        })
    };
    let fast: Vec<_> = (0..12).map(|_| select(150)).collect();
    tokio::time::sleep(Duration::from_millis(30)).await;
    let slow: Vec<_> = (0..4).map(|_| select(500)).collect();
    for call in fast {
        assert!(call.await.unwrap());
    }
    for call in slow {
        assert!(!call.await.unwrap());
    }
    // The slow calls finish (500 ms) in the background and their connections are pooled.
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(distinct(&server.posts()), 16);
    let opened = server.opened();
    let burst: Vec<_> = (0..16).map(|_| select(100)).collect();
    for call in burst {
        assert!(call.await.unwrap());
    }
    assert_eq!(
        server.opened(),
        opened,
        "the burst reused the 16 pooled connections"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_request_the_server_read_and_dropped_is_not_resent() {
    // The server answers the first select, then reads the second one on the same connection and
    // closes it without answering. It may have acted on it, so the SDK must not resend it.
    let server = Server::start(|hit| {
        if hit.is_post() && hit.posts_before == 1 {
            HANG_UP
        } else {
            Duration::ZERO
        }
    });
    let router = client(&server)
        .router::<String>("acme/support-router", RouterOptions::default())
        .unwrap();
    router.info(false).await.unwrap();
    settle().await;
    let mut got = Vec::new();
    for _ in 0..3 {
        let options = SelectOptions {
            strict: true,
            ..Default::default()
        };
        got.push(router.select(&messages(), options).await.is_ok());
        settle().await;
    }
    assert_eq!(got, [true, false, true]);
    // One request each (the dropped one wasn't resent); the third on another connection.
    let posts = server.posts();
    assert_eq!(posts.len(), 3, "{posts:?}");
    assert_eq!(posts[0], posts[1]);
    assert_ne!(posts[2], posts[1]);
}
