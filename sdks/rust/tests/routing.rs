//! `client.router::<String>(...).unwrap().select()`: SystemOne request shape, fail-open fallback, strict mode and info().

mod support;

use std::collections::BTreeMap;
use std::time::Duration;

use grad::*;
use serde_json::{json, Value};
use support::mock::{MockServer, Recorded, Reply};

const WS: &str = "0193a1b2-0000-7000-8000-000000000001";
const VERSION: &str = "0193a1b2-0000-7000-8000-0000000000aa";
const GENERATION: &str = "0193a1b2-0000-7000-8000-0000000000ff";
const CANDIDATES: [&str; 2] = ["openai/gpt-5-mini", "openai/gpt-5.5"];

fn messages() -> Vec<Value> {
    vec![
        json!({"role": "system", "content": "Be brief."}),
        json!({"role": "user", "content": "I was charged twice."}),
    ]
}

fn answer(choice: &str, probs: Value) -> Reply {
    Reply::json(
        200,
        json!({
            "model": "acme/support-router/2026-12-03-1",
            "answers": {"model": {"type": "choice", "choice": choice, "confidence": probs[choice], "probabilities": probs}},
            "usage": {"input_tokens": 31, "cached_input_tokens": 0, "output_tokens": 0},
        }),
    )
    .with_header("x-gradiated-generation-id", GENERATION)
    .with_header("x-typesafe-request-id", "router-request")
    .with_header("server-timing", "systemone;dur=12.5")
}

fn cloud(r: &Recorded) -> Reply {
    let task = format!("/api/v1/workspaces/{WS}/models/support-router");
    match (r.method.as_str(), r.path()) {
        ("GET", "/v1/whoami") => Reply::json(
            200,
            json!({"workspace_id": WS, "auth_kind": "api_key", "deployment_mode": "cloud", "capabilities": {}}),
        ),
        ("GET", "/api/v1/credentials/current") => Reply::json(
            200,
            json!({"workspace_id": WS, "organization_slug": "acme"}),
        ),
        ("GET", p) if p == task => Reply::json(
            200,
            json!({"id": "t", "name": "support-router", "production_version_id": VERSION}),
        ),
        ("GET", p) if p == format!("{task}/versions/{VERSION}") => Reply::json(
            200,
            json!({"id": VERSION, "name": "2026-12-03-1", "adapter": {"format": "router_bundle", "candidates": CANDIDATES, "fallback_model": "openai/gpt-5.5"}}),
        ),
        ("POST", "/v1/systemone") => answer(
            "openai/gpt-5-mini",
            json!({"openai/gpt-5-mini": 0.91, "openai/gpt-5.5": 0.97}),
        ),
        _ => Reply::problem(404, "route_not_found", "no mock route"),
    }
}

fn client(srv: &MockServer) -> Client {
    Client::builder()
        .ignore_env(true)
        .ignore_config_file(true)
        .base_url(&srv.url)
        .api_key("grad_test_key")
        .retry_base_delay(Duration::from_millis(5))
        .build()
        .unwrap()
}

#[tokio::test]
async fn select_normalizes_equivalent_provider_requests() {
    let fixture: Value =
        serde_json::from_str(include_str!("../../../spec/fixtures/router_inputs.json")).unwrap();
    let srv = MockServer::start(cloud);
    let router = client(&srv)
        .router::<String>(
            "acme/support-router",
            RouterOptions::new("openai/gpt-5.5").candidates(CANDIDATES),
        )
        .unwrap();
    for (name, format) in [
        ("openai_chat", RouterFormat::OpenAiChat),
        ("openai_responses", RouterFormat::OpenAiResponses),
        ("anthropic", RouterFormat::Anthropic),
        ("gemini", RouterFormat::Gemini),
    ] {
        let pick = router
            .select_request(
                &fixture[name],
                format,
                SelectOptions {
                    strict: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert!(!pick.fallback);
        assert_eq!(
            srv.last("POST", "/v1/systemone").unwrap().json()["state"],
            fixture["state"],
            "{name}"
        );
    }
}

#[tokio::test]
async fn invalid_provider_history_never_falls_back() {
    let srv = MockServer::start(cloud);
    let router = client(&srv)
        .router::<String>(
            "acme/support-router",
            RouterOptions::new("openai/gpt-5.5").candidates(CANDIDATES),
        )
        .unwrap();
    let malformed =
        json!({"input":[{"type":"function_call_output","call_id":"missing","output":"rows"}]});
    assert!(
        matches!(router.select_request(&malformed, RouterFormat::OpenAiResponses, SelectOptions::default()).await, Err(Error::InvalidInput(message)) if message.contains("unresolved tool call"))
    );
    assert_eq!(srv.count("POST", "/v1/systemone"), 0);
}

#[tokio::test]
async fn select_sends_a_choice_question_and_returns_the_decision() {
    let srv = MockServer::start(cloud);
    let router = client(&srv)
        .router::<String>(
            "acme/support-router",
            RouterOptions::new("openai/gpt-5.5").candidates(CANDIDATES),
        )
        .unwrap();
    let pick = router
        .select(&messages(), SelectOptions::default())
        .await
        .unwrap();
    assert_eq!(
        pick,
        RouterSelection {
            model: "openai/gpt-5-mini".into(),
            confidence: Some(0.91),
            probabilities: BTreeMap::from([
                ("openai/gpt-5-mini".into(), 0.91),
                ("openai/gpt-5.5".into(), 0.97)
            ]),
            id: Some(GENERATION.into()),
            version: Some("2026-12-03-1".into()),
            decision_id: Some(GENERATION.into()),
            router_version: Some("acme/support-router/2026-12-03-1".into()),
            fallback: false,
            fallback_reason: None,
            request_id: Some("router-request".into()),
            usage: Some(ModelUsage {
                input_tokens: 31,
                cached_input_tokens: 0,
                output_tokens: 0
            }),
            server_latency_ms: Some(12.5),
        }
    );
    assert_eq!(srv.count("POST", "/v1/systemone"), 1);
    let req = srv.last("POST", "/v1/systemone").unwrap();
    assert_eq!(req.header("authorization"), Some("Bearer grad_test_key"));
    assert_eq!(
        req.json(),
        json!({
            "model": "acme/support-router",
            "state": messages(),
            "questions": {"model": {"type": "choice", "criteria": CANDIDATES}},
        })
    );
}

#[tokio::test]
async fn default_candidates_are_read_once_and_per_call_candidates_restrict() {
    let srv = MockServer::start(cloud);
    let router = client(&srv)
        .router::<String>("acme/support-router", RouterOptions::new("openai/gpt-5.5"))
        .unwrap();
    for _ in 0..2 {
        router
            .select(
                &messages(),
                SelectOptions {
                    strict: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
    }
    assert_eq!(srv.count("GET", "/v1/whoami"), 1);
    assert_eq!(srv.count("POST", "/v1/systemone"), 2);
    assert_eq!(
        srv.last("POST", "/v1/systemone").unwrap().json()["questions"]["model"]["criteria"],
        json!(CANDIDATES)
    );
    let info = router.info(false).await.unwrap();
    assert_eq!(
        info,
        RouterInfo {
            name: "acme/support-router".into(),
            version_id: VERSION.into(),
            version_name: "2026-12-03-1".into(),
            candidates: CANDIDATES.iter().map(|s| s.to_string()).collect(),
            fallback_model: "openai/gpt-5.5".into(),
            fingerprint: info.fingerprint.clone(),
            contract: info.contract.clone(),
        }
    );
    assert_eq!(info.fingerprint.len(), 64);
    assert_eq!(info.contract.served_as, "acme/support-router/2026-12-03-1");

    let options = SelectOptions {
        candidates: Some(vec!["openai/gpt-5-mini".into()]),
        strict: true,
        ..Default::default()
    };
    router.select(&messages(), options).await.unwrap();
    assert_eq!(
        srv.last("POST", "/v1/systemone").unwrap().json()["questions"]["model"]["criteria"],
        json!(["openai/gpt-5-mini"])
    );
}

async fn check_falls_back(
    handler: impl Fn(&Recorded) -> Reply + Send + Sync + 'static,
    candidates: bool,
    why: &str,
) -> MockServer {
    let srv = MockServer::start(handler);
    let mut options = RouterOptions::new("openai/gpt-5.5").timeout(Duration::from_millis(100));
    if candidates {
        options = options.candidates(CANDIDATES);
    }
    let router = client(&srv)
        .router::<String>("acme/support-router", options)
        .unwrap();
    let pick = router
        .select(&messages(), SelectOptions::default())
        .await
        .unwrap();
    assert!(pick.fallback, "{why}: {pick:?}");
    assert_eq!(pick.model, "openai/gpt-5.5");
    assert!(
        pick.fallback_reason
            .as_deref()
            .is_some_and(|reason| reason.contains(why)),
        "{pick:?}"
    );
    let err = router
        .select(
            &messages(),
            SelectOptions {
                strict: true,
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert!(matches!(err, Error::Router(_)), "{err:?}");
    assert!(err.to_string().contains(why), "{err} lacks {why}");
    srv
}

#[tokio::test]
async fn router_failures_fall_back() {
    let busy = check_falls_back(
        |_| Reply::json(429, json!({"error": {"message": "busy"}})),
        true,
        "HTTP 429: busy",
    )
    .await;
    assert_eq!(
        busy.count("POST", "/v1/systemone"),
        2,
        "select must not retry"
    );
    check_falls_back(
        |_| Reply::json(503, json!({"error": {"message": "no capacity"}})),
        true,
        "HTTP 503: no capacity",
    )
    .await;
    check_falls_back(
        |_| Reply::json(400, json!({"error": {"message": "unknown candidate x"}})),
        true,
        "unknown candidate x",
    )
    .await;
    check_falls_back(
        |_| Reply::Stream {
            status: 200,
            headers: vec![],
            chunks: vec![(Duration::from_secs(2), b"{}".to_vec())],
        },
        true,
        "timed out",
    )
    .await;
    check_falls_back(
        |_| answer("openai/gpt-9", json!({"openai/gpt-9": 0.5})),
        true,
        "not offered",
    )
    .await;
    check_falls_back(
        |_| Reply::json(200, json!({"answers": {}})),
        true,
        "missing",
    )
    .await;
    check_falls_back(
        |_| Reply::problem(404, "route_not_found", "no"),
        true,
        "Gradiated Cloud only",
    )
    .await;
    check_falls_back(
        |_| {
            Reply::json(
                200,
                json!({"workspace_id": WS, "deployment_mode": "self-hosted"}),
            )
        },
        false,
        "Gradiated Cloud only",
    )
    .await;
    check_falls_back(
        |_| Reply::json(500, json!({"error": {"message": "boom"}})),
        false,
        "HTTP 500",
    )
    .await;
}

#[tokio::test]
async fn invalid_arguments_are_errors() {
    let srv = MockServer::start(cloud);
    let c = client(&srv);
    let err = c
        .router::<String>("acme//support-router", RouterOptions::new("m"))
        .unwrap_err();
    assert!(matches!(err, Error::InvalidInput(_)));
    let router = c
        .router::<String>("acme/support-router", RouterOptions::new("m"))
        .unwrap();
    assert!(matches!(
        router.select(&[], SelectOptions::default()).await,
        Err(Error::InvalidInput(_))
    ));
    let repeated = SelectOptions {
        candidates: Some(vec!["a".into(), "a".into()]),
        ..Default::default()
    };
    assert!(matches!(
        router.select(&messages(), repeated).await,
        Err(Error::InvalidInput(_))
    ));
}

#[tokio::test]
async fn a_rejected_request_drops_the_cached_candidates() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    let reads = Arc::new(AtomicUsize::new(0));
    let promoted = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (r2, p2) = (reads.clone(), promoted.clone());
    let srv = MockServer::start(move |r: &Recorded| {
        let versions = format!("/api/v1/workspaces/{WS}/models/support-router/versions/{VERSION}");
        let new = vec!["openai/gpt-5.5", "anthropic/claude-sonnet-5-5"];
        if r.path() == versions {
            let n = r2.fetch_add(1, Ordering::SeqCst);
            let candidates = if n == 0 {
                CANDIDATES.to_vec()
            } else {
                new.clone()
            };
            return Reply::json(
                200,
                json!({"id": VERSION, "name": "v", "adapter": {"format": "router_bundle", "candidates": candidates, "fallback_model": "openai/gpt-5.5"}}),
            );
        }
        if r.path() == "/v1/systemone" {
            let current = if p2.load(Ordering::SeqCst) {
                new
            } else {
                CANDIDATES.to_vec()
            };
            if r.json()["questions"]["model"]["criteria"] != json!(current) {
                return Reply::json(400, json!({"error": {"message": "unknown candidate"}}));
            }
            return answer(
                "openai/gpt-5.5",
                json!({"openai/gpt-5.5": 0.9, current[0]: 0.9}),
            );
        }
        cloud(r)
    });
    let router = client(&srv)
        .router::<String>("acme/support-router", RouterOptions::new("openai/gpt-5.5"))
        .unwrap();
    assert!(
        !router
            .select(&messages(), SelectOptions::default())
            .await
            .unwrap()
            .fallback
    );
    promoted.store(true, Ordering::SeqCst);
    assert!(
        router
            .select(&messages(), SelectOptions::default())
            .await
            .unwrap()
            .fallback
    );
    assert!(
        !router
            .select(&messages(), SelectOptions::default())
            .await
            .unwrap()
            .fallback
    );
    assert_eq!(reads.load(Ordering::SeqCst), 2);
}

fn slow_cloud(delay: Duration) -> impl Fn(&Recorded) -> Reply + Send + Sync + 'static {
    move |r: &Recorded| {
        if r.method == "GET" {
            std::thread::sleep(delay);
        }
        cloud(r)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn metadata_loads_under_its_own_budget() {
    let srv = MockServer::start(slow_cloud(Duration::from_millis(110)));
    let router = client(&srv)
        .router::<String>(
            "acme/support-router",
            RouterOptions::new("openai/gpt-5.5").timeout(Duration::from_millis(300)),
        )
        .unwrap();
    let mut fallbacks = vec![];
    for _ in 0..4 {
        fallbacks.push(
            router
                .select(&messages(), SelectOptions::default())
                .await
                .unwrap()
                .fallback,
        );
    }
    assert!(fallbacks[0] && !fallbacks[3], "{fallbacks:?}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_callers_share_one_load_and_keep_their_deadlines() {
    let srv = MockServer::start(slow_cloud(Duration::from_secs(2)));
    let router = client(&srv)
        .router::<String>(
            "acme/support-router",
            RouterOptions::new("openai/gpt-5.5").timeout(Duration::from_millis(300)),
        )
        .unwrap();
    let started = std::time::Instant::now();
    let msgs = messages();
    let picks = futures_join(&router, &msgs).await;
    assert!(
        started.elapsed() < Duration::from_millis(450),
        "{:?}",
        started.elapsed()
    );
    assert!(picks.iter().all(|fallback| *fallback));
    assert_eq!(srv.count("GET", "/v1/whoami"), 1);
}

async fn futures_join(router: &Router, msgs: &[Value]) -> Vec<bool> {
    let calls = (0..4).map(|_| {
        let router = router.clone();
        let msgs = msgs.to_vec();
        tokio::spawn(async move {
            router
                .select(&msgs, SelectOptions::default())
                .await
                .unwrap()
                .fallback
        })
    });
    let mut out = vec![];
    for call in calls.collect::<Vec<_>>() {
        out.push(call.await.unwrap());
    }
    out
}

#[tokio::test]
async fn pins_the_version_and_skips_metadata_with_candidates() {
    let srv = MockServer::start(cloud);
    let router = client(&srv)
        .router::<String>("acme/support-router", RouterOptions::new("openai/gpt-5.5"))
        .unwrap();
    let pick = router
        .select(
            &messages(),
            SelectOptions {
                strict: true,
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        srv.last("POST", "/v1/systemone").unwrap().json()["model"],
        json!("acme/support-router/2026-12-03-1")
    );
    assert_eq!(
        pick.router_version.as_deref(),
        Some("acme/support-router/2026-12-03-1")
    );

    let direct = MockServer::start(cloud);
    client(&direct)
        .router::<String>(
            "acme/support-router",
            RouterOptions::new("openai/gpt-5.5").candidates(CANDIDATES),
        )
        .unwrap()
        .select(&messages(), SelectOptions::default())
        .await
        .unwrap();
    let paths: Vec<String> = direct
        .requests()
        .iter()
        .map(|r| r.path().to_string())
        .collect();
    assert_eq!(direct.count("POST", "/v1/systemone"), 1);
    assert!(paths.contains(&"/v1/systemone".to_string()));
    assert_eq!(
        direct.last("POST", "/v1/systemone").unwrap().json()["model"],
        json!("acme/support-router")
    );
}

#[tokio::test]
async fn a_failure_falls_back_to_a_model_the_call_allows() {
    let srv = MockServer::start(|_| Reply::json(503, json!({"error": {"message": "down"}})));
    let router = client(&srv)
        .router::<String>(
            "acme/support-router",
            RouterOptions::new("openai/gpt-5.5").candidates([
                "openai/gpt-5-mini",
                "openai/gpt-5.5",
                "anthropic/claude",
            ]),
        )
        .unwrap();
    let call = |candidates: Option<Vec<&str>>, fallback: Option<&str>| SelectOptions {
        candidates: candidates.map(|c| c.into_iter().map(String::from).collect()),
        fallback: fallback.map(String::from),
        ..Default::default()
    };
    let pick = |o| async { router.select(&messages(), o).await.map(|p| p.model) };
    assert_eq!(
        pick(call(Some(vec!["anthropic/claude"]), None))
            .await
            .unwrap(),
        "anthropic/claude"
    );
    assert_eq!(
        pick(call(Some(vec!["openai/gpt-5.5", "anthropic/claude"]), None))
            .await
            .unwrap(),
        "openai/gpt-5.5"
    );
    assert_eq!(
        pick(call(None, Some("anthropic/claude"))).await.unwrap(),
        "anthropic/claude"
    );
    assert!(matches!(
        pick(call(Some(vec!["anthropic/claude"]), Some("openai/gpt-5.5"))).await,
        Err(Error::InvalidInput(_))
    ));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_failed_metadata_load_falls_back_at_once_until_the_backoff_passes() {
    let task = format!("/api/v1/workspaces/{WS}/models/support-router");
    let down = task.clone();
    let srv = MockServer::start(move |r: &Recorded| {
        if r.method == "GET" && r.path() == down {
            return Reply::problem(503, "unavailable", "down");
        }
        cloud(r)
    });
    let c = client(&srv);
    let router = c
        .router::<String>(
            "support-router",
            RouterOptions::new("openai/gpt-5.5").timeout(Duration::from_secs(1)),
        )
        .unwrap();
    assert!(
        router
            .select(&messages(), SelectOptions::default())
            .await
            .unwrap()
            .fallback
    );
    let loads = srv.count("GET", &task);
    let started = std::time::Instant::now();
    for _ in 0..5 {
        assert!(
            router
                .select(&messages(), SelectOptions::default())
                .await
                .unwrap()
                .fallback
        );
    }
    assert!(
        started.elapsed() < Duration::from_millis(100),
        "{:?}",
        started.elapsed()
    );
    assert_eq!(srv.count("GET", &task), loads);
    // A cold handle with no fallback doesn't wait for a load per call either.
    let cold = c
        .router::<String>("support-router", RouterOptions::default())
        .unwrap();
    assert!(cold
        .select(&messages(), SelectOptions::default())
        .await
        .is_err());
    let started = std::time::Instant::now();
    assert!(cold
        .select(&messages(), SelectOptions::default())
        .await
        .is_err());
    assert!(started.elapsed() < Duration::from_millis(100));
}
