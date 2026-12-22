//! Run lifecycle events (GET /v1/runs/{id}/events) against the recorded fixtures.

mod support;

use grad::*;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use support::mock::{MockServer, Reply};

const SSE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/wire/run-events.sse"
));
const PAGE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/wire/run-events-page.json"
));

fn page() -> Value {
    serde_json::from_str(PAGE).unwrap()
}

fn blocks() -> Vec<String> {
    SSE.trim()
        .split("\n\n")
        .map(|b| format!("{}\n\n", b))
        .collect()
}

fn client(url: &str) -> Client {
    Client::builder()
        .ignore_env(true)
        .ignore_config_file(true)
        .base_url(url)
        .api_key("grad_test_key")
        .retry_base_delay(Duration::from_millis(5))
        .build()
        .unwrap()
}

fn stream(body: String) -> Reply {
    Reply::Stream {
        status: 200,
        headers: vec![("content-type".into(), "text/event-stream".into())],
        chunks: vec![(Duration::ZERO, body.into_bytes())],
    }
}

#[tokio::test]
async fn follows_typed_events_and_reconnects_without_repeats() {
    let p = page();
    let id = p["run_id"].as_str().unwrap().to_string();
    let all = blocks();
    let conns = Arc::new(AtomicUsize::new(0));
    let last_ids = Arc::new(Mutex::new(vec![]));
    let (c2, l2, b2) = (conns.clone(), last_ids.clone(), all.clone());
    let srv = MockServer::start(move |r| {
        assert_eq!(r.header("accept"), Some("text/event-stream"));
        l2.lock()
            .unwrap()
            .push(r.header("last-event-id").unwrap_or("").to_string());
        match c2.fetch_add(1, Ordering::SeqCst) {
            0 => stream(b2[..8].concat()),
            1 => Reply::problem(503, "unavailable", "restarting"),
            // A proxy re-sends event 8 and a future event type before the rest.
            _ => stream(format!(
                "event: future\ndata: {{\"type\":\"future\"}}\n\n{}",
                b2[7..].concat()
            )),
        }
    });
    let c = client(&srv.url);
    let mut events = c
        .runs()
        .events(&id, true)
        .reconnect_base(Duration::from_millis(5));
    let mut got = vec![];
    while let Some(ev) = events.next().await {
        got.push(ev.unwrap());
    }
    let types: Vec<&str> = got.iter().map(|e| e.type_name()).collect();
    let want: Vec<&str> = p["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["type"].as_str().unwrap())
        .collect();
    assert_eq!(types, want);
    let seq8 = got[7].seq().to_string();
    assert_eq!(
        *last_ids.lock().unwrap(),
        vec!["".to_string(), seq8.clone(), seq8.clone()]
    );
    assert_eq!(
        events.last_event_id(),
        Some(got[got.len() - 2].seq().to_string().as_str())
    );

    let RunEvent::Phase(waiting) = &got[2] else {
        panic!("phase")
    };
    assert_eq!(waiting.phase, RunPhase::WaitingForCompute);
    assert_eq!(waiting.workers_online, Some(0));
    assert_eq!(waiting.meta.run_id, id);
    let RunEvent::Phase(starting) = &got[4] else {
        panic!("phase")
    };
    assert_eq!(starting.gpu.as_ref().unwrap().memory_gb, 79.6);
    let RunEvent::Attempt(interrupted) = &got[12] else {
        panic!("attempt")
    };
    assert_eq!(interrupted.event, AttemptKind::Interrupted);
    assert_eq!(
        interrupted.reason,
        Some(InterruptionReason::ComputeReclaimed)
    );
    assert_eq!(interrupted.resume_step, Some(2));
    let RunEvent::Completed(done) = got.last().unwrap() else {
        panic!("completed")
    };
    assert_eq!(done.run.status, RunStatus::Completed);

    // Applying the events to a snapshot tracks phase, status and interruptions.
    let mut run = Run::default();
    for ev in &got[..13] {
        ev.apply(&mut run);
    }
    assert_eq!(run.status, RunStatus::Running);
    assert_eq!(run.last_interruption.as_ref().unwrap().step, 2);
    got[13].apply(&mut run);
    assert_eq!(run.status, RunStatus::Queued);
    assert_eq!(run.phase, Some(RunPhase::Queued));
}

#[test]
fn stopping_does_not_lock_a_resumed_snapshot_in_a_terminal_state() {
    let mut run = Run {
        status: RunStatus::Running,
        ..Run::default()
    };
    for (phase, expected) in [
        (RunPhase::Stopping, RunStatus::Cancelled),
        (RunPhase::Queued, RunStatus::Queued),
        (RunPhase::Starting, RunStatus::Running),
    ] {
        RunEvent::Phase(PhaseEvent {
            phase: phase.clone(),
            ..PhaseEvent::default()
        })
        .apply(&mut run);
        assert_eq!(run.phase, Some(phase));
        assert_eq!(run.status, expected);
    }
}

#[test]
fn draining_worker_cannot_reopen_a_cancelled_run() {
    let mut run = Run::default();
    let phase = |attempt, phase| {
        RunEvent::Phase(PhaseEvent {
            meta: EventMeta {
                attempt,
                ..EventMeta::default()
            },
            phase,
            ..PhaseEvent::default()
        })
    };
    phase(2, RunPhase::Stopping).apply(&mut run);
    for attempt in [1, 2] {
        phase(attempt, RunPhase::Checkpointing).apply(&mut run);
        assert_eq!(run.status, RunStatus::Cancelled);
        assert_eq!(run.phase, Some(RunPhase::Stopping));
        assert_eq!(run.attempt, 2);
    }
    phase(2, RunPhase::WaitingForCompute).apply(&mut run);
    assert_eq!(run.status, RunStatus::Queued);
    assert_eq!(run.phase, Some(RunPhase::WaitingForCompute));
    phase(3, RunPhase::Starting).apply(&mut run);
    assert_eq!(run.status, RunStatus::Running);
}

#[test]
fn stopping_from_a_cursor_reports_cancellation_and_final_snapshots_stay_final() {
    let mut run = Run::default();
    let stopping = RunEvent::Phase(PhaseEvent {
        phase: RunPhase::Stopping,
        ..PhaseEvent::default()
    });
    stopping.apply(&mut run);
    assert_eq!(run.status, RunStatus::Cancelled);

    let cancelled = Run {
        status: RunStatus::Cancelled,
        finished_at: Some("2026-01-01T00:00:00Z".into()),
        ..Run::default()
    };
    RunEvent::Completed(Box::new(CompletedEvent {
        status: RunStatus::Cancelled,
        run: cancelled.clone(),
        ..CompletedEvent::default()
    }))
    .apply(&mut run);
    stopping.apply(&mut run);
    RunEvent::Phase(PhaseEvent {
        phase: RunPhase::Queued,
        ..PhaseEvent::default()
    })
    .apply(&mut run);
    assert_eq!(run, cancelled);
}

#[test]
fn only_a_new_worker_attempt_reopens_a_finished_snapshot() {
    let phase = |attempt, phase| {
        RunEvent::Phase(PhaseEvent {
            meta: EventMeta {
                attempt,
                timestamp: "2026-01-02T00:00:00Z".into(),
                ..EventMeta::default()
            },
            phase,
            ..PhaseEvent::default()
        })
    };
    for status in [
        RunStatus::Failed,
        RunStatus::Cancelled,
        RunStatus::StoppedBudget,
        RunStatus::StoppedBalance,
        RunStatus::Completed,
    ] {
        let original = Run {
            status,
            attempt: 1,
            finished_at: Some("2026-01-01T00:00:00Z".into()),
            error: Some("previous attempt".into()),
            ..Run::default()
        };
        let mut run = original.clone();
        phase(1, RunPhase::Starting).apply(&mut run);
        assert_eq!(run, original);
        phase(2, RunPhase::Starting).apply(&mut run);
        if original.status == RunStatus::Completed {
            assert_eq!(run, original);
            continue;
        }
        assert_eq!(run.status, RunStatus::Running);
        assert_eq!(run.attempt, 2);
        assert_eq!(run.phase, Some(RunPhase::Starting));
        assert_eq!(run.phase_since.as_deref(), Some("2026-01-02T00:00:00Z"));
        assert!(run.finished_at.is_none() && run.error.is_none());
        phase(2, RunPhase::Training).apply(&mut run);
        phase(1, RunPhase::Stopping).apply(&mut run);
        assert_eq!(run.phase, Some(RunPhase::Training));
    }
}

#[tokio::test]
async fn stale_completion_snapshot_falls_back_to_polling() {
    let mut done = page()["data"].as_array().unwrap().last().unwrap().clone();
    let run = done["run"].clone();
    done["run"]["status"] = json!("running");
    let srv = MockServer::start(move |req| {
        if req.path().ends_with("/events") {
            stream(format!("event: completed\ndata: {done}\n\n"))
        } else {
            Reply::json(200, run.clone())
        }
    });
    let mut received = false;
    let run = client(&srv.url)
        .runs()
        .wait_with_events(
            "run_1",
            &WaitOptions::default().timeout(Duration::from_secs(3)),
            |ev| {
                received = matches!(ev, RunEvent::Completed(_));
            },
        )
        .await
        .unwrap();
    assert!(received);
    assert_eq!(run.status, RunStatus::Completed);
    assert_eq!(srv.count("GET", "/v1/runs/run_1"), 1);
}

#[tokio::test]
async fn event_timeout_keeps_the_last_phase_without_an_extra_request() {
    for (phase, expected) in [("queued", "queued"), ("stopping", "cancelled")] {
        let srv = MockServer::start(move |_| {
            stream(
                blocks()[..2]
                    .concat()
                    .replace(r#""queued""#, &format!(r#""{phase}""#)),
            )
        });
        let err = client(&srv.url)
            .runs()
            .wait_with_events(
                "run_1",
                &WaitOptions::default().timeout(Duration::from_millis(500)),
                |_| {},
            )
            .await
            .unwrap_err();
        assert!(matches!(err, Error::WaitTimeout { status, .. } if status == expected));
        assert_eq!(srv.count("GET", "/v1/runs/run_1"), 0);
    }
}

#[tokio::test]
async fn gives_up_after_its_reconnect_budget_in_a_row() {
    let (all, conns) = (blocks(), Arc::new(AtomicUsize::new(0)));
    let c2 = conns.clone();
    let srv = MockServer::start(move |_| match c2.fetch_add(1, Ordering::SeqCst) {
        0 => stream(all[..2].concat()),
        _ => Reply::problem(503, "unavailable", "restarting"),
    });
    let c = Client::builder()
        .ignore_env(true)
        .ignore_config_file(true)
        .base_url(&srv.url)
        .api_key("grad_test_key")
        .max_retries(0)
        .build()
        .unwrap();
    let mut events = c
        .runs()
        .events("run_1", true)
        .max_reconnects(3)
        .reconnect_base(Duration::from_millis(1));
    let mut got = vec![];
    while let Some(ev) = events.next().await {
        got.push(ev);
    }
    assert_eq!(got.len(), 3);
    assert!(got[..2].iter().all(|ev| ev.is_ok()));
    assert!(got[2].is_err());
    assert_eq!(srv.count("GET", "/v1/runs/run_1/events"), 4);
    // The default budget is the one all four SDKs share.
    assert_eq!(MAX_EVENT_RECONNECTS, 20);
}

#[tokio::test]
async fn a_server_that_was_never_up_fails_after_the_request_retries() {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let c = Client::builder()
        .ignore_env(true)
        .ignore_config_file(true)
        .base_url(format!("http://127.0.0.1:{port}"))
        .api_key("grad_test_key")
        .build()
        .unwrap();
    let start = std::time::Instant::now();
    let mut events = c.runs().events("run_1", true);
    let first = events.next().await;
    assert!(
        matches!(first, Some(Err(Error::Connection { .. }))),
        "{first:?}"
    );
    assert!(events.next().await.is_none());
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "{:?}",
        start.elapsed()
    );
}

#[tokio::test]
async fn pages_past_a_page_of_only_future_event_types() {
    let p = page();
    let id = p["run_id"].as_str().unwrap().to_string();
    let data = p["data"].as_array().unwrap().clone();
    let (d2, id2) = (data.clone(), id.clone());
    let srv = MockServer::start(move |r| {
        let future = json!({"type": "future", "run_id": id2, "seq": 1, "attempt": 1, "timestamp": "2026-11-27T13:00:00Z"});
        if r.query().contains("cursor=c2") {
            Reply::json(
                200,
                json!({"run_id": id2, "status": "completed", "data": d2, "next_cursor": null, "tail_cursor": "c3"}),
            )
        } else {
            Reply::json(
                200,
                json!({"run_id": id2, "status": "completed", "data": [future], "next_cursor": "c2", "tail_cursor": "c2"}),
            )
        }
    });
    let c = client(&srv.url);
    let mut paged = c.runs().events(&id, false);
    let mut n = 0;
    while let Some(ev) = paged.next().await {
        ev.unwrap();
        n += 1;
    }
    assert_eq!(n, data.len());
}

#[tokio::test]
async fn pages_events_without_follow_and_waits_with_events() {
    let p = page();
    let id = p["run_id"].as_str().unwrap().to_string();
    let data = p["data"].as_array().unwrap().clone();
    let half = data.len() / 2;
    let (d2, id2, all) = (data.clone(), id.clone(), blocks().concat());
    let srv = MockServer::start(move |r| {
        let events = format!("/v1/runs/{}/events", id2);
        match r.path() {
            path if path == events && r.header("accept") == Some("text/event-stream") => {
                stream(all.clone())
            }
            path if path == events && r.query().contains("cursor=c2") => Reply::json(
                200,
                json!({"run_id": id2, "status": "completed", "data": d2[half..], "next_cursor": null, "tail_cursor": "c3"}),
            ),
            path if path == events => Reply::json(
                200,
                json!({"run_id": id2, "status": "completed", "data": d2[..half], "next_cursor": "c2", "tail_cursor": "c2"}),
            ),
            "/v1/runs/run_loop/events" => Reply::json(
                200,
                json!({"run_id": "run_loop", "status": "running", "data": d2[..1], "next_cursor": "same", "tail_cursor": "same"}),
            ),
            _ => Reply::problem(404, "run_not_found", "no such run"),
        }
    });
    let c = client(&srv.url);
    let mut paged = c.runs().events(&id, false).limit(7);
    let mut n = 0;
    let mut last = None;
    while let Some(ev) = paged.next().await {
        n += 1;
        last = Some(ev.unwrap());
    }
    assert_eq!(n, data.len());
    assert!(matches!(last, Some(RunEvent::Completed(_))));
    assert!(srv.requests()[0].query().contains("limit=7"));

    // The same events as a futures Stream.
    let mut s = std::pin::pin!(c.runs().events(&id, false).limit(7).into_stream());
    let mut streamed = vec![];
    while let Some(ev) =
        std::future::poll_fn(|cx| futures_core::Stream::poll_next(s.as_mut(), cx)).await
    {
        streamed.push(ev.unwrap());
    }
    assert_eq!(streamed.len(), data.len());
    assert!(matches!(streamed.last(), Some(RunEvent::Completed(_))));
    assert!(
        std::future::poll_fn(|cx| futures_core::Stream::poll_next(s.as_mut(), cx))
            .await
            .is_none()
    );

    let mut looping = c.runs().events("run_loop", false);
    let mut err = None;
    while let Some(ev) = looping.next().await {
        if let Err(e) = ev {
            err = Some(e);
        }
    }
    assert!(
        matches!(err, Some(Error::PaginationLoop { .. })),
        "{:?}",
        err
    );

    let mut missing = c.runs().events("run_nope", true);
    assert!(matches!(
        missing.next().await,
        Some(Err(Error::NotFound(_)))
    ));
    assert!(missing.next().await.is_none());

    let seen = Mutex::new(vec![]);
    let run = c
        .runs()
        .wait_with_events(&id, &WaitOptions::default(), |ev| {
            seen.lock().unwrap().push(ev.type_name())
        })
        .await
        .unwrap();
    assert_eq!(run.status, RunStatus::Completed);
    assert_eq!(seen.lock().unwrap().len(), data.len());
    let page = c.runs().events_page(&id, None, Some(5)).await.unwrap();
    assert_eq!(page.data.len(), half);
    assert_eq!(page.next_cursor.as_deref(), Some("c2"));
}

#[test]
fn unknown_event_types_decode_as_unknown() {
    let ev: RunEvent = serde_json::from_value(json!({"type": "future", "x": 1})).unwrap();
    assert_eq!(ev, RunEvent::Unknown);
    assert_eq!(ev.seq(), 0);
    assert!(ev.meta().is_none());
    let log: RunEvent = serde_json::from_value(
        json!({"type": "log", "run_id": "r", "seq": 3, "attempt": 1, "timestamp": "t", "step": null, "message": "hi"}),
    )
    .unwrap();
    assert_eq!(log.type_name(), "log");
    assert_eq!(serde_json::to_value(&log).unwrap()["type"], "log");
}
