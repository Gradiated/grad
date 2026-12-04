//! A call past its deadline must not cost the next call a new connection. Prod 2026-12-04: from
//! ~93 ms away, one router select past the 300 ms deadline made every later one time out, since
//! the timeout closed the connection and a new TLS handshake doesn't fit in 300 ms.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use grad::deployed::{DRAIN_GRACE, MAX_DRAINING};
use grad::*;
use serde_json::{json, Value};

const WS: &str = "0193a1b2-0000-7000-8000-000000000001";
const VERSION: &str = "0193a1b2-0000-7000-8000-0000000000aa";

/// `delay(connection, request on it, path)` before each answer; connections opened so far.
type Delay = dyn Fn(usize, usize, &str) -> Duration + Send + Sync;

/// A delay that closes the connection after reading the request, without answering.
const HANG_UP: Duration = Duration::MAX;

/// A local HTTP/1.1 keep-alive server answering the router and decision routes.
struct Server {
    url: String,
    opened: Arc<AtomicUsize>,
    open: Arc<AtomicUsize>,
}

impl Server {
    fn start(delay: impl Fn(usize, usize, &str) -> Duration + Send + Sync + 'static) -> Server {
        Server::with(false, delay)
    }

    /// `metadata_closes`: connections that answered anything but a select or decision close, so
    /// only those can warm the pool.
    fn with(
        metadata_closes: bool,
        delay: impl Fn(usize, usize, &str) -> Duration + Send + Sync + 'static,
    ) -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let opened = Arc::new(AtomicUsize::new(0));
        let open = Arc::new(AtomicUsize::new(0));
        let delay: Arc<Delay> = Arc::new(delay);
        let count = opened.clone();
        let now = open.clone();
        thread::spawn(move || {
            for conn in listener.incoming() {
                let Ok(conn) = conn else { return };
                let index = count.fetch_add(1, Ordering::SeqCst);
                let delay = delay.clone();
                let now = now.clone();
                now.fetch_add(1, Ordering::SeqCst);
                thread::spawn(move || {
                    let _ = serve(conn, index, metadata_closes, &*delay);
                    now.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        Server { url, opened, open }
    }

    fn opened(&self) -> usize {
        self.opened.load(Ordering::SeqCst)
    }

    /// Connections the client hasn't closed.
    fn open(&self) -> usize {
        self.open.load(Ordering::SeqCst)
    }
}

fn serve(
    mut conn: TcpStream,
    index: usize,
    metadata_closes: bool,
    delay: &Delay,
) -> std::io::Result<()> {
    let mut reader = BufReader::new(conn.try_clone()?);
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
        let delay = delay(index, request, &path);
        if delay == HANG_UP {
            return Ok(());
        }
        wait(&conn, delay)?;
        let answer = serde_json::to_vec(&route(&path, &body)).unwrap();
        let close = metadata_closes && path != "/v1/systemone";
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

fn route(path: &str, body: &[u8]) -> Value {
    let router = format!("/api/v1/workspaces/{WS}/tasks/support-router");
    let triage = format!("/api/v1/workspaces/{WS}/tasks/support-triage");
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
        "/v1/systemone" => {
            let asked: Value = serde_json::from_slice(body).unwrap_or_default();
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

/// The outcome of five strict selects (300 ms deadline), 200 ms apart.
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
        // Long enough for a slow call to finish in the background.
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    out
}

const PICK: &str = "openai/gpt-5-mini";

#[tokio::test(flavor = "multi_thread")]
async fn one_slow_select_does_not_make_the_next_ones_time_out() {
    // A new connection's first answer costs 400 ms (a far-away handshake); the second select is slow.
    let selects_seen = Arc::new(AtomicUsize::new(0));
    let seen = selects_seen.clone();
    let server = Server::start(move |_, request, path| {
        let slow_select = path == "/v1/systemone" && seen.fetch_add(1, Ordering::SeqCst) == 1;
        if request == 0 || slow_select {
            Duration::from_millis(400)
        } else {
            Duration::ZERO
        }
    });
    let router = client(&server)
        .router::<String>("acme/support-router", RouterOptions::default())
        .unwrap();
    router.info(false).await.unwrap(); // Opens the connection and caches the candidates.
    assert_eq!(
        selects(&router).await,
        [PICK, "timeout", PICK, PICK, PICK].map(String::from)
    );
    assert_eq!(server.opened(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_cold_select_past_the_deadline_warms_the_pool() {
    // A new connection's first select takes 400 ms, longer than the 300 ms deadline (and the
    // background metadata load can't warm the pool for it).
    let server = Server::with(true, |_, request, path| {
        if request == 0 && path == "/v1/systemone" {
            Duration::from_millis(400)
        } else {
            Duration::ZERO
        }
    });
    let router = client(&server)
        .router::<String>(
            "acme/support-router",
            RouterOptions {
                fallback: Some("openai/gpt-5.5".into()),
                candidates: Some(vec!["openai/gpt-5-mini".into(), "openai/gpt-5.5".into()]),
                ..Default::default()
            },
        )
        .unwrap();
    let got = selects(&router).await;
    assert_eq!(got[0], "timeout");
    assert_eq!(got[1..], [PICK, PICK, PICK, PICK].map(String::from));
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
struct Escalate {
    /// Escalate?
    escalate: bool,
}

#[tokio::test(flavor = "multi_thread")]
async fn a_slow_decision_keeps_its_connection_for_the_next() {
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = calls.clone();
    let server = Server::start(move |_, _, path| {
        if path == "/v1/systemone" && seen.fetch_add(1, Ordering::SeqCst) == 1 {
            Duration::from_millis(400)
        } else {
            Duration::ZERO
        }
    });
    let triage = client(&server)
        .decision::<Escalate>("acme/support-triage")
        .unwrap();
    let mut out = Vec::new();
    for _ in 0..4 {
        let options = DecideOptions {
            timeout: Some(Duration::from_millis(300)),
            ..Default::default()
        };
        out.push(triage.decide(&json!("hi"), options).await.is_ok());
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    // The first call loads the contract (fast) and decides; the second is slow.
    assert_eq!(out, [true, false, true, true]);
    assert_eq!(server.opened(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn only_a_few_selects_run_past_the_deadline_and_not_for_long() {
    let server = Server::with(true, |_, _, path| {
        if path == "/v1/systemone" {
            Duration::from_secs(30)
        } else {
            Duration::ZERO
        }
    });
    let router = client(&server)
        .router::<String>(
            "acme/support-router",
            RouterOptions {
                fallback: Some("openai/gpt-5.5".into()),
                candidates: Some(vec!["openai/gpt-5-mini".into(), "openai/gpt-5.5".into()]),
                ..Default::default()
            },
        )
        .unwrap();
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
async fn a_connection_closed_without_an_answer_is_retried_once() {
    // The server answers the first select, then closes the same (idle keep-alive) connection when
    // the second one arrives, as a server or proxy timing out an idle connection does.
    let selects = Arc::new(AtomicUsize::new(0));
    let seen = selects.clone();
    let server = Server::start(move |_, _, path| {
        if path == "/v1/systemone" && seen.fetch_add(1, Ordering::SeqCst) == 1 {
            HANG_UP
        } else {
            Duration::ZERO
        }
    });
    let router = client(&server)
        .router::<String>("acme/support-router", RouterOptions::default())
        .unwrap();
    router.info(false).await.unwrap();
    let mut picks = Vec::new();
    for _ in 0..3 {
        let options = SelectOptions {
            strict: true,
            ..Default::default()
        };
        picks.push(router.select(&messages(), options).await.unwrap().model);
    }
    assert_eq!(picks, [PICK, PICK, PICK]);
    assert_eq!(
        selects.load(Ordering::SeqCst),
        4,
        "the lost select was sent again"
    );
    assert_eq!(server.opened(), 2, "on a new connection");
}
