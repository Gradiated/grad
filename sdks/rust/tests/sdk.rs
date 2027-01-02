//! SDK façade tests against an in-process mock HTTP server.

mod support;

use grad::*;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use support::mock::{self, MockServer, Reply};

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

fn fast_wait() -> WaitOptions {
    WaitOptions {
        timeout: Some(Duration::from_secs(10)),
        interval: Duration::from_millis(5),
        max_interval: Duration::from_millis(20),
        max_transient_errors: 5,
    }
}

fn run_json(id: &str, status: &str) -> Value {
    json!({
        "id": id, "name": "support-sft", "status": status, "recipe_kind": "sft",
        "dataset_name": "ds", "dataset_version": 1, "current_step": 3, "total_steps": 10,
        "artifact_id": if status == "completed" { json!("art_1") } else { Value::Null },
        "error": if status == "failed" { json!("CUDA out of memory") } else { Value::Null },
        "resolved_config": {"model": "qwen/qwen3-8b", "split": {"train_records": 9, "eval_records": 1}},
        "brand_new_field": {"kept": true}
    })
}

#[tokio::test]
async fn typed_errors_carry_status_code_request_id_and_url() {
    let srv = MockServer::start(|r| match r.path() {
        "/v1/runs/missing" => Reply::problem(404, "run_not_found", "Run 'missing' not found."),
        "/v1/evals" => Reply::problem(501, "inference_unavailable", "Set INFERENCE_BASE_URL."),
        "/v1/keys" => Reply::problem(403, "insufficient_scope", "Needs admin."),
        "/v1/runs/plan" => Reply::json(
            422,
            json!({"status": 422, "code": "validation_error", "title": "Validation failed",
                   "detail": "recipe.lr: Expected number", "request_id": "req_1",
                   "errors": [{"path": ["recipe", "lr"], "message": "Expected number"}]}),
        ),
        "/v1/runs/conflict/resume" => {
            Reply::problem(409, "run_not_resumable", "Raise max_cost_usd.")
        }
        "/v1/base-models" => Reply::bytes(
            500,
            vec![("x-request-id", "req_hdr".into())],
            b"upstream exploded".to_vec(),
        ),
        _ => Reply::problem(400, "bad", "bad"),
    });
    let c = client(&srv.url).with_max_retries(0);

    let e = c.runs().get("missing").await.unwrap_err();
    assert!(matches!(e, Error::NotFound(_)), "{:?}", e);
    assert_eq!(e.status(), 404);
    assert_eq!(e.code(), "run_not_found");
    assert_eq!(e.request_id(), Some("req_mock"));
    let msg = e.to_string();
    assert!(
        msg.contains(&format!("GET {}/v1/runs/missing", srv.url)),
        "{}",
        msg
    );
    assert!(msg.contains("Run 'missing' not found."), "{}", msg);

    let e = c
        .evals()
        .create(&PlanEvalRequest::default(), &CreateOptions::default())
        .await
        .unwrap_err();
    assert!(matches!(e, Error::InferenceUnavailable(_)));

    let e = c.keys().create("k", &["admin".into()]).await.unwrap_err();
    assert!(matches!(e, Error::PermissionDenied(_)));

    let e = c
        .runs()
        .plan(&PlanRunRequest::new(
            "ds",
            "n",
            RecipeSpec::new(RecipeKind::Sft),
        ))
        .await
        .unwrap_err();
    assert!(matches!(e, Error::Validation(_)));
    assert!(e.api().unwrap().errors.is_some());
    assert!(e.to_string().contains("recipe.lr: Expected number"));

    let e = c.runs().resume("conflict", None).await.unwrap_err();
    assert!(matches!(e, Error::Conflict(_)));

    let e = c.models().list().await.unwrap_err();
    assert!(matches!(e, Error::Server(_)));
    assert_eq!(e.code(), "http_500");
    assert_eq!(e.request_id(), Some("req_hdr"));
    assert!(e.to_string().contains("upstream exploded"));
    assert!(e.is_transient());
}

#[tokio::test]
async fn unauthorized_without_a_key_explains_how_to_authenticate() {
    let srv =
        MockServer::start(|_| Reply::problem(401, "unauthorized", "Authentication required."));
    let c = Client::builder()
        .ignore_env(true)
        .ignore_config_file(true)
        .base_url(&srv.url)
        .build()
        .unwrap();
    assert!(!c.has_api_key());
    let e = c.models().list().await.unwrap_err();
    assert!(matches!(e, Error::Authentication(_)));
    let msg = e.to_string();
    assert!(
        msg.contains("GRADIATED_API_KEY") && msg.contains("grad login"),
        "{}",
        msg
    );
    assert!(srv.requests()[0].header("authorization").is_none());
}

#[tokio::test]
async fn no_key_for_a_remote_server_fails_before_sending() {
    let c = Client::builder()
        .ignore_env(true)
        .ignore_config_file(true)
        .base_url("https://grad.example.invalid/v1/")
        .build()
        .unwrap();
    assert_eq!(c.base_url(), "https://grad.example.invalid");
    let e = c.models().list().await.unwrap_err();
    assert!(matches!(e, Error::Config(_)), "{:?}", e);
    assert_eq!(
        e.to_string().trim_start_matches("configuration error: "),
        grad::config::missing_key_message("https://grad.example.invalid")
    );
    // An explicitly empty key talks to a server without authentication.
    let open = Client::builder()
        .ignore_env(true)
        .ignore_config_file(true)
        .base_url("https://grad.example.invalid")
        .api_key("")
        .max_retries(0)
        .build()
        .unwrap();
    assert!(!open.has_api_key());
    let e = open.models().list().await.unwrap_err();
    assert!(!matches!(e, Error::Config(_)), "{:?}", e);
}

#[tokio::test]
async fn connection_errors_name_the_url_and_the_cause() {
    // Reserve the port without listening. Another test could otherwise
    // bind its HTTP mock between dropping the listener and this request.
    let socket = tokio::net::TcpSocket::new_v4().unwrap();
    socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
    let port = socket.local_addr().unwrap().port();
    let c = client(&format!("http://127.0.0.1:{}", port)).with_max_retries(0);
    let e = c.models().list().await.unwrap_err();
    assert!(matches!(e, Error::Connection { .. }), "{:?}", e);
    let msg = e.to_string();
    assert!(
        msg.contains(&format!("http://127.0.0.1:{}", port)),
        "{}",
        msg
    );
    assert!(msg.contains("/v1/base-models"), "{}", msg);
    assert!(msg.to_lowercase().contains("refused"), "{}", msg);
    assert!(msg.contains("grad --profile local ui --no-open"), "{}", msg);
    assert!(!msg.contains("network_error"));
    assert_eq!(e.status(), 0);
    assert_eq!(e.code(), "connection_error");
}

#[tokio::test]
async fn invalid_base_url_is_a_config_error() {
    let err = Client::builder()
        .ignore_env(true)
        .ignore_config_file(true)
        .base_url("localhost:18787")
        .build()
        .unwrap_err();
    assert!(matches!(err, Error::Config(_)));
    let c = Client::new().with_base_url("::nope");
    let e = c.models().list().await.unwrap_err();
    assert!(matches!(e, Error::Config(_)), "{:?}", e);
}

#[tokio::test]
async fn idempotent_and_keyed_requests_retry_with_backoff() {
    let hits = Arc::new(AtomicUsize::new(0));
    let h = hits.clone();
    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/base-models") => {
            if h.fetch_add(1, Ordering::SeqCst) < 2 {
                Reply::problem(503, "store_unavailable", "try again")
            } else {
                Reply::json(
                    200,
                    json!({"data": [{"id": "qwen/qwen3-8b", "family": "llm"}]}),
                )
            }
        }
        ("POST", "/v1/runs") => Reply::problem(503, "store_unavailable", "busy"),
        ("POST", "/v1/runs/plan") => Reply::problem(502, "bad_gateway", "nope"),
        ("GET", "/v1/datasets") => Reply::Drop,
        _ => Reply::problem(404, "nf", "nf"),
    });
    let c = client(&srv.url);
    let models = c.models().list().await.unwrap();
    assert_eq!(models[0].id, "qwen/qwen3-8b");
    assert_eq!(srv.count("GET", "/v1/base-models"), 3);

    let e = c
        .runs()
        .create(
            &PlanRunRequest::new("d", "n", RecipeSpec::new(RecipeKind::Sft)),
            &CreateOptions::default(),
        )
        .await
        .unwrap_err();
    assert!(matches!(e, Error::Server(_)));
    assert_eq!(
        srv.count("POST", "/v1/runs"),
        3,
        "a keyed POST is retried on 503"
    );
    let keys: std::collections::HashSet<_> = srv
        .requests()
        .iter()
        .filter(|r| r.method == "POST" && r.path() == "/v1/runs")
        .map(|r| r.header("idempotency-key").unwrap_or("").to_string())
        .collect();
    assert_eq!(keys.len(), 1, "every retry reuses one Idempotency-Key");
    assert_eq!(keys.iter().next().unwrap().len(), 36);

    let e = c
        .datasets()
        .list(None, &ListParams::default())
        .await
        .unwrap_err();
    assert!(
        matches!(e, Error::Connection { .. } | Error::Decode { .. }),
        "{:?}",
        e
    );
    assert_eq!(
        srv.count("GET", "/v1/datasets"),
        3,
        "dropped GETs are retried twice"
    );
}

#[tokio::test]
async fn posts_retry_on_429_and_honour_retry_after() {
    let hits = Arc::new(AtomicUsize::new(0));
    let h = hits.clone();
    let srv = MockServer::start(move |_| {
        if h.fetch_add(1, Ordering::SeqCst) == 0 {
            Reply::problem(429, "rate_limited", "slow down").with_header("retry-after", "0")
        } else {
            Reply::json(
                202,
                json!({"id": "imp_1", "name": "lora", "status": "queued"}),
            )
        }
    });
    let c = client(&srv.url);
    let job = c
        .artifacts()
        .from_hf(
            "hf://acme/lora",
            &ArtifactHfOptions {
                base: "test/tiny-qwen3".into(),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(job.id, "imp_1");
    let sent: Vec<_> = srv
        .requests()
        .into_iter()
        .filter(|r| r.method == "POST" && r.path() == "/v1/artifact-imports")
        .collect();
    assert_eq!(sent.len(), 2);
    let key = sent[0]
        .header("idempotency-key")
        .expect("POST sends an Idempotency-Key");
    assert_eq!(
        sent[1].header("idempotency-key"),
        Some(key),
        "retries reuse the key"
    );
    let body = sent[1].json();
    assert_eq!(body["source"], json!({"kind": "hf", "repo": "acme/lora"}));
    assert!(body.get("name").is_none(), "unset fields are not sent");
}

#[tokio::test]
async fn queue_limit_is_never_retried() {
    // The workspace's queued-jobs cap, not rate limiting: retrying can't succeed.
    let srv = MockServer::start(|_| {
        Reply::problem(
            429,
            "queue_limit",
            "This workspace already has 500 queued jobs.",
        )
    });
    let c = client(&srv.url);
    let e = c
        .artifacts()
        .from_hf(
            "hf://acme/lora",
            &ArtifactHfOptions {
                base: "test/tiny-qwen3".into(),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert!(matches!(e, Error::QueueLimit(_)), "{:?}", e);
    assert_eq!((e.status(), e.code().as_str()), (429, "queue_limit"));
    assert!(!e.is_transient());
    assert_eq!(srv.count("POST", "/v1/artifact-imports"), 1);
    let e = c.runs().get("r1").await.unwrap_err();
    assert!(matches!(e, Error::QueueLimit(_)), "{:?}", e);
    assert_eq!(srv.count("GET", "/v1/runs/r1"), 1);
}

#[tokio::test]
async fn retries_stop_after_max_retries() {
    let srv = MockServer::start(|_| Reply::problem(503, "down", "down"));
    let c = client(&srv.url).with_max_retries(1);
    let e = c.runs().get("r1").await.unwrap_err();
    assert!(matches!(e, Error::Server(_)));
    assert_eq!(srv.count("GET", "/v1/runs/r1"), 2);
}

#[tokio::test]
async fn request_timeout_is_typed() {
    let srv = MockServer::start(|_| Reply::Stream {
        status: 200,
        headers: vec![("content-type".into(), "application/json".into())],
        chunks: vec![(Duration::from_millis(1500), b"{}".to_vec())],
    });
    let c = client(&srv.url)
        .with_timeout(Duration::from_millis(200))
        .with_max_retries(0);
    let e = c.runs().get("slow").await.unwrap_err();
    assert!(matches!(e, Error::Timeout { .. }), "{:?}", e);
    assert!(e.to_string().contains("timed out"));
    assert!(e.is_transient());
}

#[tokio::test]
async fn redirects_same_origin_get_only() {
    let other = MockServer::start(|_| Reply::json(200, json!({"data": []})));
    let other_url = other.url.clone();
    let srv = MockServer::start(move |r| match r.path() {
        "/v1/base-models" => {
            Reply::bytes(302, vec![("location", "/v1/base-models2".into())], vec![])
        }
        "/v1/base-models2" => Reply::json(200, json!({"data": [{"id": "m"}]})),
        "/v1/datasets" => Reply::bytes(
            302,
            vec![("location", format!("{}/steal", other_url))],
            vec![],
        ),
        "/v1/runs" => Reply::bytes(307, vec![("location", "/v1/runs2".into())], vec![]),
        "/v1/loop" => Reply::bytes(302, vec![("location", "/v1/loop".into())], vec![]),
        _ => Reply::problem(404, "nf", "nf"),
    });
    let c = client(&srv.url);
    let models = c.models().list().await.unwrap();
    assert_eq!(models[0].id, "m");
    assert_eq!(
        srv.last("GET", "/v1/base-models2")
            .unwrap()
            .header("authorization"),
        Some("Bearer grad_test_key")
    );

    let e = c
        .datasets()
        .list(None, &ListParams::default())
        .await
        .unwrap_err();
    assert!(matches!(e, Error::Redirect { .. }), "{:?}", e);
    assert!(e.to_string().contains("cross-origin"));
    assert!(
        other.requests().is_empty(),
        "the other origin never sees the request"
    );

    let e = c
        .runs()
        .create(
            &PlanRunRequest::new("d", "n", RecipeSpec::new(RecipeKind::Sft)),
            &CreateOptions::default(),
        )
        .await
        .unwrap_err();
    assert!(matches!(e, Error::Redirect { .. }));
    assert_eq!(srv.count("POST", "/v1/runs2"), 0);
    assert_eq!(
        srv.count("GET", "/v1/runs2"),
        0,
        "POST is never turned into GET"
    );
}

#[tokio::test]
async fn expired_wait_does_not_start_a_status_request() {
    let srv = MockServer::start(|_| Reply::json(200, run_json("r", "completed")));
    let c = client(&srv.url);
    let opts = fast_wait().timeout(Duration::ZERO);
    assert!(matches!(
        c.runs().wait("r", &opts).await,
        Err(Error::WaitTimeout { .. })
    ));
    assert!(srv.requests().is_empty());
}

#[tokio::test]
async fn deadline_sleep_allows_one_final_status_check() {
    let opts = WaitOptions {
        max_transient_errors: 0,
        ..WaitOptions::default().timeout(Duration::from_millis(100))
    };
    for last in ["completed", "running", "unavailable", "timeout", "corrupt"] {
        let calls = AtomicUsize::new(0);
        let srv = MockServer::start(move |_| {
            if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                Reply::json(200, run_json("r", "queued"))
            } else if last == "unavailable" {
                Reply::problem(503, "busy", "try again")
            } else if last == "timeout" {
                Reply::problem(408, "timeout", "try again")
            } else if last == "corrupt" {
                Reply::bytes(200, vec![], b"{".to_vec())
            } else {
                Reply::json(200, run_json("r", last))
            }
        });
        let result = client(&srv.url).runs().wait("r", &opts).await;
        match last {
            "completed" => assert_eq!(result.unwrap().status, RunStatus::Completed),
            "running" => assert!(
                matches!(result, Err(Error::WaitTimeout { status, .. }) if status == "running")
            ),
            _ => assert!(
                matches!(result, Err(Error::WaitTimeout { status, .. }) if status == "queued")
            ),
        }
        assert_eq!(srv.count("GET", "/v1/runs/r"), 2);
    }
}

#[tokio::test]
async fn deadline_sleep_observes_dataset_readiness_after_import() {
    let reads = AtomicUsize::new(0);
    let srv = MockServer::start(move |r| match r.path() {
        "/v1/imports/i" => Reply::json(
            200,
            json!({"status":"completed","dataset":"ds","dataset_version":1}),
        ),
        "/v1/datasets/ds" => Reply::json(
            200,
            json!({"ready_version": reads.fetch_add(1, Ordering::SeqCst)}),
        ),
        _ => Reply::problem(404, "unexpected", r.path()),
    });
    let opts = WaitOptions::default().timeout(Duration::from_millis(100));
    client(&srv.url).imports().wait("i", &opts).await.unwrap();
    assert_eq!(srv.count("GET", "/v1/imports/i"), 1);
    assert_eq!(srv.count("GET", "/v1/datasets/ds"), 2);
}

#[tokio::test]
async fn final_status_check_does_not_replay_a_rejected_login() {
    let rejection_server = || {
        let calls = AtomicUsize::new(0);
        MockServer::start(move |_| {
            if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                Reply::json(200, run_json("r", "queued"))
            } else {
                Reply::problem(401, "unauthorized", "login expired")
            }
        })
    };
    let srv = rejection_server();
    let c = Client::builder()
        .ignore_env(true)
        .ignore_config_file(true)
        .base_url(&srv.url)
        .cli_login_token("grada_old")
        .cli_login_token_refresher(|force, _| async move {
            Ok(Some(if force { "grada_fresh" } else { "grada_old" }.into()))
        })
        .build()
        .unwrap();
    let opts = WaitOptions {
        max_transient_errors: 0,
        ..WaitOptions::default().timeout(Duration::from_millis(100))
    };
    assert!(matches!(
        c.runs().wait("r", &opts).await,
        Err(Error::WaitTimeout { status, .. }) if status == "queued"
    ));
    assert_eq!(srv.count("GET", "/v1/runs/r"), 2);

    // An ordinary API key cannot be renewed, so its rejection is definitive.
    let keyed = rejection_server();
    assert!(matches!(
        client(&keyed.url).runs().wait("r", &opts).await,
        Err(Error::Authentication(_))
    ));

    // A configured refresher can decline to replace the API key.
    for (override_login, fresh) in [(false, None), (true, None), (false, Some("grada_fresh"))] {
        let srv = rejection_server();
        let mut builder = Client::builder()
            .ignore_env(true)
            .ignore_config_file(true)
            .base_url(&srv.url);
        if override_login {
            builder = builder.cli_login_token("grada_old");
        }
        let fallback = builder
            .api_key("grad_test_key")
            .cli_login_token_refresher(move |force, _| async move {
                assert!(!force, "the final poll must not replay");
                Ok(fresh.map(str::to_owned))
            })
            .build()
            .unwrap();
        let result = fallback.runs().wait("r", &opts).await;
        if fresh.is_some() {
            assert!(matches!(result, Err(Error::WaitTimeout { .. })));
        } else {
            assert!(matches!(result, Err(Error::Authentication(_))));
        }
        assert_eq!(srv.count("GET", "/v1/runs/r"), 2);
    }
}

#[tokio::test]
async fn wait_scored_fetches_the_dataset_after_a_final_poll_completion() {
    let calls = AtomicUsize::new(0);
    let srv = MockServer::start(move |r| match r.path() {
        "/v1/evals/e" => {
            let done = calls.fetch_add(1, Ordering::SeqCst) > 0;
            Reply::json(
                200,
                json!({
                    "id": "e", "mode": "score",
                    "status": if done { "completed" } else { "running" },
                    "task_source": {"kind":"dataset", "dataset":"logs", "version":3},
                    "scored_dataset_version": if done { Some(4) } else { None },
                }),
            )
        }
        // An append advanced the head after the scores were published.
        "/v1/datasets/logs" => {
            Reply::json(200, json!({"name":"logs", "version":5, "ready_version":4}))
        }
        _ => Reply::problem(404, "unexpected", r.path()),
    });
    let opts = WaitOptions::default().timeout(Duration::from_millis(100));
    let (ev, dataset) = client(&srv.url)
        .datasets()
        .wait_scored("e", &opts, |_| {})
        .await
        .unwrap();
    assert_eq!(ev.scored_dataset_version, Some(4));
    assert_eq!((dataset.version, dataset.ready_version), (5, 4));
    assert_eq!(srv.count("GET", "/v1/evals/e"), 2);
    assert_eq!(srv.count("GET", "/v1/datasets/logs"), 1);
}

#[tokio::test]
async fn deadline_sleep_bounds_login_on_the_final_read() {
    let calls = AtomicUsize::new(0);
    let srv = MockServer::start(|_| Reply::json(200, json!({"status":"running"})));
    let c = Client::builder()
        .ignore_env(true)
        .ignore_config_file(true)
        .base_url(&srv.url)
        .cli_login_token("grada_old")
        .cli_login_token_refresher(move |_, _| {
            let first = calls.fetch_add(1, Ordering::SeqCst) == 0;
            async move {
                if first {
                    Ok(Some("grada_old".into()))
                } else {
                    std::future::pending().await
                }
            }
        })
        .build()
        .unwrap();
    let opts = WaitOptions::default().timeout(Duration::from_millis(100));
    let evals = c.evals();
    let result = tokio::time::timeout(Duration::from_secs(2), evals.wait("e", &opts, |_| {}))
        .await
        .expect("final login exceeded its budget");
    assert!(
        matches!(result, Err(Error::WaitTimeout { status, after, .. }) if status == "running" && after >= Duration::from_secs(1))
    );
    assert_eq!(srv.count("GET", "/v1/evals/e"), 1);
}

#[tokio::test]
async fn deadline_sleep_does_not_extend_followup_fetches() {
    let calls = AtomicUsize::new(0);
    let srv = MockServer::start(move |_| {
        let job = if calls.fetch_add(1, Ordering::SeqCst) == 0 {
            artifact_import("running", json!({}))
        } else {
            artifact_import("completed", json!({"artifact_id": "art_1"}))
        };
        Reply::json(200, job)
    });
    let opts = WaitOptions::default().timeout(Duration::from_millis(100));
    let result = client(&srv.url)
        .artifacts()
        .wait_import("imp_1", &opts)
        .await;
    assert!(matches!(result, Err(Error::WaitTimeout { status, .. }) if status == "completed"));
    assert_eq!(srv.count("GET", "/v1/artifact-imports/imp_1"), 2);
    assert_eq!(srv.count("GET", "/v1/artifacts/art_1"), 0);
}

#[tokio::test]
async fn poll_timeouts_include_pending_login() {
    let c = Client::builder()
        .ignore_env(true)
        .ignore_config_file(true)
        .base_url("https://training.example")
        .cli_login_token("grada_old")
        .cli_login_token_refresher(|_, _| std::future::pending())
        .build()
        .unwrap();
    let opts = fast_wait().timeout(Duration::from_millis(20));
    tokio::time::timeout(Duration::from_secs(2), async {
        assert!(matches!(
            c.runs().wait("r", &opts).await,
            Err(Error::WaitTimeout { .. })
        ));
        assert!(matches!(
            c.imports().wait("i", &opts).await,
            Err(Error::WaitTimeout { .. })
        ));
        assert!(matches!(
            c.evals().wait("e", &opts, |_| {}).await,
            Err(Error::WaitTimeout { .. })
        ));
    })
    .await
    .expect("polling must stop waiting for credentials");
}

#[tokio::test]
async fn wait_backs_off_tolerates_transient_errors_and_types_failures() {
    let n = Arc::new(AtomicUsize::new(0));
    let n2 = n.clone();
    let srv = MockServer::start(move |r| match r.path() {
        "/v1/runs/r_ok" => match n2.fetch_add(1, Ordering::SeqCst) {
            0 => Reply::json(200, run_json("r_ok", "queued")),
            1 => Reply::problem(503, "store_unavailable", "blip"),
            2 => Reply::Drop,
            3 => Reply::json(200, run_json("r_ok", "running")),
            _ => Reply::json(200, run_json("r_ok", "completed")),
        },
        "/v1/runs/r_fail" => Reply::json(200, run_json("r_fail", "failed")),
        "/v1/runs/r_budget" => Reply::json(200, run_json("r_budget", "stopped_budget")),
        "/v1/runs/r_slow" => Reply::json(200, run_json("r_slow", "running")),
        _ => Reply::problem(404, "run_not_found", "nope"),
    });
    let c = client(&srv.url).with_max_retries(0);
    let run = c.runs().wait("r_ok", &fast_wait()).await.unwrap();
    assert_eq!(run.status, RunStatus::Completed);
    assert_eq!(run.artifact_id.as_deref(), Some("art_1"));
    // `run_json` carries a field this SDK does not know: decoding still succeeds.

    let e = c.runs().wait("r_fail", &fast_wait()).await.unwrap_err();
    match &e {
        Error::RunFailed(r) => {
            assert_eq!(r.status, RunStatus::Failed);
            assert_eq!(r.error.as_deref(), Some("CUDA out of memory"));
        }
        other => panic!("{:?}", other),
    }
    assert!(e.to_string().contains("CUDA out of memory"));
    assert_eq!(e.code(), "run_failed");

    let e = c.runs().wait("r_budget", &fast_wait()).await.unwrap_err();
    assert_eq!(e.code(), "run_stopped_budget");

    let e = c
        .runs()
        .wait("r_slow", &fast_wait().timeout(Duration::from_millis(60)))
        .await
        .unwrap_err();
    assert!(matches!(e, Error::WaitTimeout { .. }), "{:?}", e);
    assert!(e.to_string().contains("running"));

    let e = c.runs().wait("r_missing", &fast_wait()).await.unwrap_err();
    assert!(
        matches!(e, Error::NotFound(_)),
        "non-transient errors are not retried"
    );
}

#[test]
fn sse_parser_follows_the_spec() {
    let mut p = SseParser::new();
    let evs =
        p.feed(b"data: a\ndata: b\nid: 7\nretry: 100\n\n: comment\nevent: x\ndata\n\nfoo: bar\n\n");
    assert_eq!(evs.len(), 2);
    assert_eq!(evs[0].event, "message");
    assert_eq!(evs[0].data, "a\nb");
    assert_eq!(evs[0].id.as_deref(), Some("7"));
    assert_eq!(evs[0].retry, Some(100));
    assert_eq!(evs[1].event, "x");
    assert_eq!(evs[1].data, "");
    assert_eq!(evs[1].id.as_deref(), Some("7"), "id persists");
    // A trailing CR waits for the next chunk.
    assert!(p.feed(b"data: z\r").is_empty());
    let evs = p.feed(b"\n\r\n");
    assert_eq!(evs[0].data, "z");
}

fn artifact_server(bundle: Vec<u8>, sha: Option<String>, declared: Option<usize>) -> MockServer {
    MockServer::start(move |r| {
        if r.path().ends_with("/download") {
            let mut headers = vec![(
                "content-type".to_string(),
                "application/octet-stream".to_string(),
            )];
            if let Some(s) = &sha {
                headers.push(("x-artifact-sha256".into(), s.clone()));
            }
            match declared {
                Some(n) => Reply::Truncated {
                    status: 200,
                    headers,
                    body: bundle.clone(),
                    declared: n,
                },
                None => Reply::Full {
                    status: 200,
                    headers,
                    body: bundle.clone(),
                },
            }
        } else {
            Reply::problem(404, "nf", "nf")
        }
    })
}

fn tmpdir(tag: &str) -> std::path::PathBuf {
    let base = std::env::var_os("TMPDIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let d = base.join(format!(
        "grad-sdk-test-{}-{}",
        tag,
        &grad::sha256_hex(format!("{:?}", std::time::Instant::now()).as_bytes())[..10]
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[tokio::test]
async fn download_streams_verifies_and_extracts_a_peft_directory() {
    let report = br#"{"eval_loss": 0.5}"#;
    let b = mock::bundle_with(
        &[
            ("adapter_config.json", br#"{"peft_type":"LORA"}"#),
            ("adapter_model.safetensors", &[7u8; 70_000]),
            ("sub/dir/extra.txt", b"x"),
        ],
        Some(report),
        |_| {},
    );
    // Uppercase digests are accepted.
    let srv = artifact_server(b.clone(), Some(mock::sha256_hex(&b).to_uppercase()), None);
    let c = client(&srv.url);
    let dir = tmpdir("dl");
    let out = dir.join("adapter");
    let res = c
        .artifacts()
        .download("support-sft@latest", &DownloadOptions::extract(&out))
        .await
        .unwrap();
    assert_eq!(res.sha256, mock::sha256_hex(&b));
    assert_eq!(res.size_bytes, b.len() as u64);
    assert!(out.join("adapter_config.json").is_file());
    assert_eq!(
        std::fs::read(out.join("adapter_model.safetensors"))
            .unwrap()
            .len(),
        70_000
    );
    assert!(out.join("manifest.json").is_file());
    assert!(out.join("sub/dir/extra.txt").is_file());
    assert_eq!(res.files.len(), 3);
    assert_eq!(res.manifest["schema"], "grad.artifact/1");
    assert_eq!(
        srv.requests()[0].path(),
        "/v1/artifacts/support-sft%40latest/download"
    );
    // No temp files are left behind.
    let leftovers: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".part"))
        .collect();
    assert!(leftovers.is_empty());

    // A non-empty output directory is refused before downloading...
    let before = srv.requests().len();
    let e = c
        .artifacts()
        .download("support-sft@latest", &DownloadOptions::extract(&out))
        .await
        .unwrap_err();
    assert!(e.to_string().contains("--force"), "{}", e);
    assert_eq!(srv.requests().len(), before);
    // ...unless overwrite is set.
    let mut opts = DownloadOptions::extract(&out);
    opts.overwrite = true;
    c.artifacts()
        .download("support-sft@latest", &opts)
        .await
        .unwrap();

    // ...but never onto the working directory or a parent of it (that deleted the caller's tree).
    // Refused before any request; the client points at a closed port, so a regression fails to
    // connect instead of deleting this crate.
    let dead = client("http://127.0.0.1:9");
    for held in [".", ".."] {
        let mut opts = DownloadOptions::extract(held);
        opts.overwrite = true;
        let e = dead
            .artifacts()
            .download("support-sft@latest", &opts)
            .await
            .unwrap_err();
        assert!(
            e.to_string().contains("holds the current directory"),
            "{}",
            e
        );
    }

    // Archive mode keeps the verified tarball.
    let archive = dir.join("bundle.grad.tar.gz");
    let res = c
        .artifacts()
        .download("support-sft@latest", &DownloadOptions::archive(&archive))
        .await
        .unwrap();
    assert_eq!(std::fs::read(&archive).unwrap(), b);
    assert!(res.directory.is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn download_fails_closed() {
    let good = mock::bundle(&[("adapter_config.json", b"{}")]);
    let dir = tmpdir("dlfail");

    // Wrong digest.
    let srv = artifact_server(good.clone(), Some("0".repeat(64)), None);
    let e = client(&srv.url)
        .artifacts()
        .download("a", &DownloadOptions::extract(dir.join("o1")))
        .await
        .unwrap_err();
    assert!(matches!(e, Error::Checksum { .. }), "{:?}", e);
    assert!(!dir.join("o1").exists());

    // Missing digest header.
    let srv = artifact_server(good.clone(), None, None);
    let e = client(&srv.url)
        .artifacts()
        .download("a", &DownloadOptions::extract(dir.join("o2")))
        .await
        .unwrap_err();
    assert!(e.to_string().contains("X-Artifact-Sha256"), "{}", e);

    // Truncated body (connection closes early).
    let srv = artifact_server(
        good[..good.len() / 2].to_vec(),
        Some(mock::sha256_hex(&good)),
        Some(good.len()),
    );
    let e = client(&srv.url)
        .with_max_retries(0)
        .artifacts()
        .download("a", &DownloadOptions::extract(dir.join("o3")))
        .await
        .unwrap_err();
    assert!(
        matches!(
            e,
            Error::Connection { .. } | Error::Checksum { .. } | Error::Decode { .. }
        ),
        "{:?}",
        e
    );
    assert!(!dir.join("o3").exists());

    // Symlinked archive target.
    #[cfg(unix)]
    {
        let srv = artifact_server(good.clone(), Some(mock::sha256_hex(&good)), None);
        let link = dir.join("link.tgz");
        std::os::unix::fs::symlink(dir.join("elsewhere"), &link).unwrap();
        let mut opts = DownloadOptions::archive(&link);
        opts.overwrite = true;
        let e = client(&srv.url)
            .artifacts()
            .download("a", &opts)
            .await
            .unwrap_err();
        assert!(e.to_string().contains("symbolic link"), "{}", e);
        assert!(!dir.join("elsewhere").exists());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn extraction_rejects_unsafe_bundles() {
    let dir = tmpdir("unsafe");
    let cases: Vec<(&str, Vec<u8>)> = vec![
        (
            "parent traversal",
            mock::raw_tar_gz(&[("../evil".into(), b"x".to_vec())]),
        ),
        (
            "absolute path",
            mock::raw_tar_gz(&[("/etc/evil".into(), b"x".to_vec())]),
        ),
        (
            "dot segment",
            mock::raw_tar_gz(&[("a/./b".into(), b"x".to_vec())]),
        ),
        (
            "backslash",
            mock::raw_tar_gz(&[("a\\b".into(), b"x".to_vec())]),
        ),
        (
            "duplicate",
            mock::raw_tar_gz(&[("a".into(), b"x".to_vec()), ("a".into(), b"y".to_vec())]),
        ),
        (
            "symlink",
            mock::symlink_tar_gz("adapter_model.safetensors", "/etc/passwd"),
        ),
        (
            "no manifest",
            mock::raw_tar_gz(&[("adapter_config.json".into(), b"{}".to_vec())]),
        ),
        (
            "undeclared file",
            mock::bundle_with(&[("a.json", b"{}")], None, |m| {
                m.insert("files".into(), json!({}));
            }),
        ),
        (
            "missing declared file",
            mock::bundle_with(&[("a.json", b"{}")], None, |m| {
                m["files"]["b.json"] = json!("0".repeat(64));
            }),
        ),
        (
            "tampered file",
            mock::bundle_with(&[("a.json", b"{}")], None, |m| {
                m["files"]["a.json"] = json!("1".repeat(64));
            }),
        ),
        (
            "wrong schema",
            mock::bundle_with(&[("a.json", b"{}")], None, |m| {
                m.insert("schema".into(), json!("other/9"));
            }),
        ),
        (
            "tampered eval report",
            mock::bundle_with(&[("a.json", b"{}")], Some(b"{}"), |m| {
                m.insert("eval_report_sha256".into(), json!("2".repeat(64)));
            }),
        ),
        ("not gzip", b"definitely not a tarball".to_vec()),
    ];
    for (what, bundle) in cases {
        let srv = artifact_server(bundle.clone(), Some(mock::sha256_hex(&bundle)), None);
        let out = dir.join(what.replace(' ', "_"));
        let e = client(&srv.url)
            .artifacts()
            .download("a", &DownloadOptions::extract(&out))
            .await
            .unwrap_err();
        assert!(
            matches!(e, Error::UnsafeArchive(_) | Error::Checksum { .. }),
            "{}: {:?}",
            what,
            e
        );
        assert!(!out.exists(), "{}: nothing is installed", what);
    }
    assert!(!dir.parent().unwrap().join("evil").exists());
    // Entry-count limit.
    let many: Vec<(&str, &[u8])> = vec![("a", b"1"), ("b", b"2"), ("c", b"3")];
    let b = mock::bundle(&many);
    let srv = artifact_server(b.clone(), Some(mock::sha256_hex(&b)), None);
    let mut opts = DownloadOptions::extract(dir.join("limited"));
    opts.limits = ExtractLimits {
        max_entries: 2,
        max_total_bytes: 1 << 20,
    };
    let e = client(&srv.url)
        .artifacts()
        .download("a", &opts)
        .await
        .unwrap_err();
    assert!(e.to_string().contains("entries"), "{}", e);
    opts.limits = ExtractLimits {
        max_entries: 100,
        max_total_bytes: 4,
    };
    let e = client(&srv.url)
        .artifacts()
        .download("a", &opts)
        .await
        .unwrap_err();
    assert!(e.to_string().contains("limit"), "{}", e);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn import_file_uploads_without_the_bearer_token() {
    let srv = MockServer::start(|r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/uploads") => Reply::json(
            201,
            json!({"upload_id": "up_1", "method": "PUT", "url": "/blobs/uploads/up_1?exp=9&sig=abc",
                   "headers": {"Content-Type": "application/octet-stream"}, "expires_at": "x"}),
        ),
        ("PUT", "/blobs/uploads/up_1") => Reply::json(200, json!({"upload_id": "up_1"})),
        ("POST", "/v1/datasets/support-prod/imports") => Reply::json(
            202,
            json!({"id": "imp_1", "dataset": "support-prod", "status": "queued", "connector": "auto"}),
        ),
        ("GET", "/v1/imports/imp_1") => Reply::json(
            200,
            json!({"id": "imp_1", "dataset": "support-prod", "status": "completed",
                   "imported_count": 3, "dropped_count": 1, "drop_reasons": ["line 2: invalid JSON"]}),
        ),
        _ => Reply::problem(404, "nf", "nf"),
    });
    let dir = tmpdir("upload");
    let file = dir.join("traces.jsonl");
    let content = b"{\"messages\": []}\n{bad\n{\"messages\": []}\n".repeat(10);
    std::fs::write(&file, &content).unwrap();
    let c = client(&srv.url);
    let job = c
        .datasets()
        .import_file(
            "support-prod",
            &file,
            &ImportFileOptions {
                metadata: Some([("source_name".into(), json!("demo"))].into()),
                idempotency_key: Some("retry-42".into()),
                format: Some("jsonl".into()),
                connector: Some("openai_chat".into()),
            },
        )
        .await
        .unwrap();
    assert_eq!(job.id, "imp_1");
    let ticket_req = srv.last("POST", "/v1/uploads").unwrap().json();
    assert_eq!(ticket_req["size_bytes"], content.len());
    assert_eq!(ticket_req["sha256"], mock::sha256_hex(&content));
    assert_eq!(ticket_req["filename"], "traces.jsonl");
    let put = srv.last("PUT", "/blobs/uploads/up_1").unwrap();
    assert!(
        put.header("authorization").is_none(),
        "presigned URLs never get the key"
    );
    assert_eq!(put.body, content);
    assert!(put.query().contains("sig=abc"));
    let commit = srv
        .last("POST", "/v1/datasets/support-prod/imports")
        .unwrap();
    assert_eq!(commit.header("idempotency-key"), Some("retry-42"));
    assert_ne!(
        srv.last("POST", "/v1/uploads")
            .unwrap()
            .header("idempotency-key"),
        Some("retry-42")
    );
    let imp = commit.json();
    assert_eq!(
        imp,
        json!({"source": {"kind": "upload", "upload_id": "up_1", "format": "jsonl"}, "connector": "openai_chat", "metadata":{"source_name":"demo"}})
    );
    let done = c.imports().wait("imp_1", &fast_wait()).await.unwrap();
    assert_eq!(done.imported_count, 3);

    let e = c
        .datasets()
        .import_file(
            "x",
            &dir.join("missing.jsonl"),
            &ImportFileOptions::default(),
        )
        .await
        .unwrap_err();
    assert!(matches!(e, Error::Io { .. }));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn push_file_validates_then_commits_atomically_and_whoami_works() {
    let srv = MockServer::start(|r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/uploads") => {
            let sha = r.json()["sha256"].as_str().unwrap_or("").to_string();
            Reply::json(
                201,
                json!({
                    "upload_id": sha,
                    "method": "PUT",
                    "url": "/uploads/staged",
                    "headers": {},
                    "expires_at": "2030-01-01T00:00:00Z",
                }),
            )
        }
        ("PUT", "/uploads/staged") => Reply::bytes(200, vec![], vec![]),
        ("POST", "/v1/datasets/ds/records") => {
            let body = r.json();
            let count = body["records"].as_array().map(|a| a.len()).unwrap_or(2500);
            Reply::json(
                200,
                json!({"name": "ds", "version": 1, "record_count": count}),
            )
        }
        ("GET", "/v1/whoami") => Reply::json(
            200,
            json!({
                "workspace_id": "ws_rs",
                "workspace_name": "Rust Org",
                "auth_kind": "api_key",
                "deployment_mode": "cloud",
            }),
        ),
        _ => Reply::problem(404, "not_found", "nope"),
    });
    let dir = tmpdir("push");
    let file = dir.join("train.jsonl");
    let mut s = String::new();
    for i in 0..2500 {
        s.push_str(&format!(
            "{{\"messages\": [{{\"role\": \"user\", \"content\": \"{}\"}}]}}\n",
            i
        ));
        if i == 10 {
            s.push('\n');
        }
    }
    std::fs::write(&file, &s).unwrap();
    let c = client(&srv.url);
    let me = c.whoami().await.unwrap();
    assert_eq!(me.workspace_id, "ws_rs");
    assert_eq!(me.workspace_name.as_deref(), Some("Rust Org"));
    assert_eq!(me.deployment_mode, DeploymentMode::Cloud);

    let mut progress = vec![];
    let ds = c
        .datasets()
        .push_file("ds", &file, &PushOptions::default(), |p| {
            progress.push(p.records_sent)
        })
        .await
        .unwrap();
    assert_eq!(ds.version, 1);
    assert_eq!(progress, vec![2500]);
    assert_eq!(srv.count("POST", "/v1/uploads"), 1);
    assert_eq!(srv.count("PUT", "/uploads/staged"), 1);
    assert_eq!(srv.count("POST", "/v1/datasets/ds/records"), 1);

    // Small file fitting in 1 inline batch skips /v1/uploads.
    let small = dir.join("small.jsonl");
    std::fs::write(
        &small,
        "{\"messages\": [{\"role\": \"user\", \"content\": \"hi\"}]}\n",
    )
    .unwrap();
    let small_ds = c
        .datasets()
        .push_file("ds", &small, &PushOptions::default(), |_| {})
        .await
        .unwrap();
    assert_eq!(small_ds.record_count, 1);
    assert_eq!(srv.count("POST", "/v1/uploads"), 1);
    assert_eq!(srv.count("POST", "/v1/datasets/ds/records"), 2);

    let bad = dir.join("bad.jsonl");
    std::fs::write(&bad, "{\"a\": 1}\n[1, 2]\n").unwrap();
    let before = srv.requests().len();
    let e = c
        .datasets()
        .push_file("ds", &bad, &PushOptions::default(), |_| {})
        .await
        .unwrap_err();
    assert!(e.to_string().contains("line 2"), "{}", e);
    assert_eq!(
        srv.requests().len(),
        before,
        "nothing is sent when a line is invalid"
    );

    let broken = dir.join("broken.jsonl");
    std::fs::write(&broken, "{\"a\": 1}\n{oops\n").unwrap();
    let e = c
        .datasets()
        .push_file("ds", &broken, &PushOptions::default(), |_| {})
        .await
        .unwrap_err();
    assert!(e.to_string().contains("line 2: invalid JSON"), "{}", e);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn list_all_follows_cursors_and_path_params_are_checked() {
    let srv = MockServer::start(|r| {
        if r.query().contains("cursor=p2") {
            Reply::json(
                200,
                json!({"data": [{"id": "r3", "name": "c"}], "next_cursor": null}),
            )
        } else {
            Reply::json(
                200,
                json!({"data": [{"id": "r1", "name": "a"}, {"id": "r2", "name": "b"}], "next_cursor": "p2"}),
            )
        }
    });
    let c = client(&srv.url);
    let all = c.runs().list_all(&RunFilter::default()).await.unwrap();
    assert_eq!(
        all.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
        vec!["r1", "r2", "r3"]
    );
    let found = c.runs().find_by_name("c").await.unwrap().unwrap();
    assert_eq!(found.id, "r3");
    assert!(c.runs().find_by_name("zzz").await.unwrap().is_none());
    let before = srv.requests().len();
    assert!(matches!(
        c.runs().get("..").await,
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        c.artifacts().get("").await,
        Err(Error::InvalidInput(_))
    ));
    assert_eq!(srv.requests().len(), before);
}

#[tokio::test]
async fn resources_send_documented_wire_shapes() {
    let srv = MockServer::start(|r| match (r.method.as_str(), r.path()) {
        ("DELETE", "/v1/artifacts/support-router%402026-11-27-1") => {
            Reply::bytes(204, vec![], vec![])
        }
        ("POST", "/v1/checkpoints/ck_1/promote") => Reply::json(
            201,
            json!({"id": "art_9", "name": "n", "version": "2026-11-27-1"}),
        ),
        ("POST", "/v1/runs/r1/resume") => Reply::json(200, run_json("r1", "queued")),
        ("POST", "/v1/runs/r1/cancel") => Reply::json(200, run_json("r1", "cancelled")),
        ("GET", "/v1/runs/r1/checkpoints") => Reply::json(
            200,
            json!({"data": [{"id": "ck_1", "final": true, "best": true}]}),
        ),
        ("POST", "/v1/keys") => Reply::json(
            201,
            json!({"key": {"id": "key_1", "scopes": ["runs:read"]}, "secret": "grad_live_secret"}),
        ),
        ("DELETE", "/v1/keys/key_1") => {
            Reply::json(200, json!({"id": "key_1", "revoked_at": "now"}))
        }
        ("POST", "/v1/evals/e1/scores") => Reply::json(
            200,
            json!({"accepted": 1, "status": "completed", "pending_local_scores": 0}),
        ),
        ("GET", "/v1/evals/e1/failures") => Reply::json(
            200,
            json!({"data": [{"task_id": "t1", "model": "m", "score": 0.1}]}),
        ),
        ("GET", "/v1/evals/e1/results") => Reply::json(200, json!({"data": []})),
        ("GET", "/v1/evals/e1/outputs") => {
            Reply::json(200, json!({"data": [{"id": "o1", "output": "hi"}]}))
        }
        ("POST", "/v1/evals/e1/cancel") => {
            Reply::json(200, json!({"id": "e1", "status": "cancelled"}))
        }
        ("GET", "/v1/evals/e1") => Reply::json(
            200,
            json!({"id": "e1", "status": "completed", "summary": [{"model": "m", "overall": 0.9}]}),
        ),
        ("GET", "/v1/evals/e2") => Reply::json(
            200,
            json!({"id": "e2", "status": "failed", "error": "judge down"}),
        ),
        ("POST", "/v1/datasets/ds/render") => Reply::json(
            200,
            json!({"examples": [{"record_id": "r", "spans": [{"text": "hi", "trained": true}]}]}),
        ),
        ("GET", "/v1/datasets/ds/records") => {
            Reply::json(200, json!({"total": 1, "data": [{"id": "x"}]}))
        }
        ("GET", "/health/ready") => Reply::json(200, json!({"status": "ready"})),
        _ => Reply::problem(404, "nf", &format!("{} {}", r.method, r.path())),
    });
    let c = client(&srv.url);
    assert_eq!(
        c.checkpoints()
            .promote("ck_1", Some("n"))
            .await
            .unwrap()
            .reference(),
        "n@2026-11-27-1"
    );
    c.runs().resume("r1", Some(5.0)).await.unwrap();
    assert_eq!(
        srv.last("POST", "/v1/runs/r1/resume").unwrap().json(),
        json!({"max_cost_usd": 5.0})
    );
    assert_eq!(
        c.runs().cancel("r1").await.unwrap().status,
        RunStatus::Cancelled
    );
    assert!(
        c.runs()
            .checkpoints("r1", &ListParams::default())
            .await
            .unwrap()
            .data[0]
            .r#final
    );
    let k = c.keys().create("ci", &["runs:read".into()]).await.unwrap();
    assert!(!format!("{:?}", k).contains("grad_live_secret"));
    assert_eq!(k.secret, "grad_live_secret");
    c.keys().revoke("key_1").await.unwrap();
    c.evals()
        .post_scores(
            "e1",
            &[LocalScore {
                output_id: "o1".into(),
                scorer: "s".into(),
                score: 1.0,
            }],
        )
        .await
        .unwrap();
    let f = c
        .evals()
        .failures("e1", Some("m"), Some(0.5), &ListParams::default())
        .await
        .unwrap();
    assert_eq!(f.data[0].task_id, "t1");
    assert!(srv
        .last("GET", "/v1/evals/e1/failures")
        .unwrap()
        .query()
        .contains("threshold=0.5"));
    c.evals()
        .results("e1", None, &ListParams::default())
        .await
        .unwrap();
    c.evals()
        .outputs("e1", None, Some("s"), &ListParams::default())
        .await
        .unwrap();
    c.evals().cancel("e1").await.unwrap();
    let mut polls = 0;
    let ev = c
        .evals()
        .wait("e1", &fast_wait(), |_| polls += 1)
        .await
        .unwrap();
    assert_eq!(ev.summary[0].overall, 0.9);
    assert_eq!(polls, 1);
    let e = c
        .evals()
        .wait("e2", &fast_wait(), |_| {})
        .await
        .unwrap_err();
    assert!(matches!(e, Error::EvalFailed(_)));
    assert!(e.to_string().contains("judge down"));
    let r = c
        .datasets()
        .render(
            "ds",
            &RenderDatasetRequest {
                limit: Some(2),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert!(r.examples[0].spans[0].trained);
    assert_eq!(
        c.datasets()
            .records("ds", Some(1), &ListParams::default())
            .await
            .unwrap()
            .total,
        1
    );
    assert_eq!(c.health().await.unwrap()["status"], "ready");
    assert!(srv
        .last("GET", "/health/ready")
        .unwrap()
        .header("authorization")
        .is_none());
}

fn is_loop(e: &Error, cursor: &str) -> bool {
    matches!(e, Error::PaginationLoop { cursor: c, .. } if c == cursor)
}

/// Regression for the OOM incident: a fake that always returns the same
/// `next_cursor` must end every pager with a typed error after two pages.
#[tokio::test]
async fn pagers_stop_on_a_repeated_cursor() {
    let srv = MockServer::start(|r| match r.path() {
        "/v1/runs" | "/v1/datasets" | "/v1/keys" => Reply::json(
            200,
            json!({"data": [{"id": "r1", "name": "a", "version": 1, "record_count": 1,
                             "prefix": "grad_x", "scopes": []}], "next_cursor": "same"}),
        ),
        _ => Reply::problem(404, "nf", "nf"),
    });
    let c = client(&srv.url);

    let e = c.runs().list_all(&RunFilter::default()).await.unwrap_err();
    assert!(is_loop(&e, "same"), "{:?}", e);
    assert_eq!(e.code(), "pagination_loop");
    assert!(
        e.to_string().contains("/v1/runs") && e.to_string().contains("same"),
        "{}",
        e
    );
    assert_eq!(srv.requests().len(), 2, "stops after the cursor repeats");

    let e = c.runs().find_by_name("zzz").await.unwrap_err();
    assert!(is_loop(&e, "same"), "{:?}", e);
    let e = c.datasets().list_all(None).await.unwrap_err();
    assert!(is_loop(&e, "same"), "{:?}", e);
    let e = c.keys().list_all().await.unwrap_err();
    assert!(is_loop(&e, "same"), "{:?}", e);
}

#[tokio::test]
async fn pagers_stop_on_an_empty_page() {
    let n = Arc::new(AtomicUsize::new(0));
    let n2 = n.clone();
    let srv = MockServer::start(move |r| match r.path() {
        // Always hands out a fresh cursor, but with no rows.
        "/v1/runs" => {
            let i = n2.fetch_add(1, Ordering::SeqCst);
            Reply::json(200, json!({"data": [], "next_cursor": format!("c{}", i)}))
        }
        "/v1/runs/r1" => Reply::json(200, run_json("r1", "completed")),
        _ => Reply::problem(404, "nf", "nf"),
    });
    let c = client(&srv.url);
    assert!(c
        .runs()
        .list_all(&RunFilter::default())
        .await
        .unwrap()
        .is_empty());
    assert_eq!(srv.requests().len(), 1);
    assert!(c.runs().find_by_name("x").await.unwrap().is_none());
    assert_eq!(srv.requests().len(), 2);
}

#[tokio::test]
async fn collect_all_is_bounded_by_a_page_budget() {
    let n = Arc::new(AtomicUsize::new(0));
    let n2 = n.clone();
    // Finite: the client is asserted to stop at its page budget.
    let srv = MockServer::start(move |_| {
        let i = n2.fetch_add(1, Ordering::SeqCst);
        Reply::json(
            200,
            json!({"data": [{"id": format!("r{}", i), "name": "a"}], "next_cursor": format!("c{}", i)}),
        )
    });
    let c = client(&srv.url);
    let e = c.runs().list_all(&RunFilter::default()).await.unwrap_err();
    match &e {
        Error::PaginationLimit { path, pages } => {
            assert_eq!(path, "/v1/runs");
            assert_eq!(*pages, 500);
        }
        other => panic!("{:?}", other),
    }
    assert_eq!(e.code(), "pagination_limit");
    assert!(e.to_string().contains("500 pages"), "{}", e);
    assert_eq!(n.load(Ordering::SeqCst), 500);
}

#[tokio::test]
async fn run_examples_walk_every_page_with_their_filters() {
    let srv = MockServer::start(|r| {
        assert_eq!(r.path(), "/v1/runs/r1/examples");
        assert!(r.query().contains("filter=disagree"), "{}", r.query());
        assert!(r.query().contains("question=category"), "{}", r.query());
        assert!(r.query().contains("pick=a"), "{}", r.query());
        assert!(r.query().contains("limit=500"), "{}", r.query());
        let (id, next) = if r.query().contains("cursor=c2") {
            ("e1", Value::Null)
        } else {
            ("e0", json!("c2"))
        };
        Reply::json(
            200,
            json!({"run_id": "r1", "available": true, "total": 2, "next_cursor": next, "data": [
                {"id": id, "record_id": "rec", "session_id": null, "fold": "report", "messages": [{"role": "user", "content": "hi"}], "truncated": false,
                 "router": {"scores": {"a": 1.0}, "probabilities": {"a": 0.9}, "pick": "a", "oracle": "a", "quality_kept": true, "cheaper": null}, "decision": null}
            ]}),
        )
    });
    let c = client(&srv.url);
    let examples = c
        .runs()
        .examples(
            "r1",
            &ExamplesFilter {
                filter: Some("disagree".into()),
                question: Some("category".into()),
                pick: Some("a".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        examples.iter().map(|e| e.id.as_str()).collect::<Vec<_>>(),
        ["e0", "e1"]
    );
    assert_eq!(examples[0].router.as_ref().unwrap().pick, "a");
}

#[tokio::test]
async fn collect_all_helpers_walk_every_page_with_their_filters() {
    let srv = MockServer::start(|r| {
        let item = match r.path() {
            "/v1/imports" => json!({"id": "imp_1", "dataset": "d", "status": "completed"}),
            "/v1/artifacts" => json!({"id": "art_1", "name": "a", "version": "v"}),
            "/v1/runs/r1/checkpoints" => json!({"id": "ckpt_1", "step": 1}),
            "/v1/evals/e1/outputs" => json!({"task_id": "t", "model": "m"}),
            _ => json!({"task_id": "t", "model": "m", "scores": {}}),
        };
        let next = if r.query().contains("cursor=c2") {
            Value::Null
        } else {
            json!("c2")
        };
        Reply::json(200, json!({"data": [item], "next_cursor": next}))
    });
    let c = client(&srv.url);
    assert_eq!(
        c.imports()
            .list_all(&ImportFilter::default())
            .await
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        c.artifacts()
            .list_all(&ArtifactFilter {
                name: Some("a".into()),
                ..Default::default()
            })
            .await
            .unwrap()
            .len(),
        2
    );
    assert_eq!(c.runs().checkpoints_all("r1").await.unwrap().len(), 2);
    assert_eq!(
        c.evals().results_all("e1", Some("m")).await.unwrap().len(),
        2
    );
    assert_eq!(
        c.evals()
            .failures_all("e1", None, Some(0.5))
            .await
            .unwrap()
            .len(),
        2
    );
    assert_eq!(c.evals().outputs_all("e1", None).await.unwrap().len(), 2);
    let reqs = srv.requests();
    assert_eq!(reqs.len(), 12, "two pages each");
    assert!(reqs.iter().any(|r| r.path() == "/v1/artifacts"
        && r.query().contains("name=a")
        && r.query().contains("cursor=c2")));
    assert!(reqs.iter().any(|r| r.path() == "/v1/evals/e1/failures"
        && r.query().contains("threshold=0.5")
        && r.query().contains("cursor=c2")));
    assert!(reqs
        .iter()
        .any(|r| r.path() == "/v1/evals/e1/results" && r.query().contains("model=m")));
}

#[test]
fn cursor_trail_rules() {
    let mut t = CursorTrail::new("/v1/x");
    assert_eq!(t.advance(None, 3, Some("a")).unwrap().as_deref(), Some("a"));
    assert_eq!(
        t.advance(Some("a"), 3, Some("b")).unwrap().as_deref(),
        Some("b")
    );
    assert!(t.advance(Some("b"), 3, Some("a")).is_err(), "older cursor");
    let mut t = CursorTrail::new("/v1/x");
    assert!(t.advance(Some("a"), 1, Some("a")).is_err(), "echoed cursor");
    assert_eq!(t.advance(None, 0, Some("z")).unwrap(), None, "empty page");
    assert_eq!(t.advance(None, 5, Some("")).unwrap(), None);
    assert_eq!(t.advance(None, 5, None).unwrap(), None);
    assert_eq!(t.pages(), 4);
}

#[test]
fn eval_reports_and_metric_points_are_typed() {
    let mut run = run_json("r1", "completed");
    run["eval_report"] = json!({
        "metric_name": "eval_loss", "selected_step": 3, "best_step": null, "final_step": 4,
        "train_records": 90, "eval_records": 10, "warnings": ["w"], "eval_loss": 0.4,
        "fallback_model": "b",
        "pareto_summary": {"target_max_drop": 0.02, "quality_drop": 0.008, "quality_drop_ci95": [-0.004, 0.019], "temperature": 1.3},
        "future": 1
    });
    run["latest_metric"] = json!({"seq": 1, "attempt": 1, "step": 4, "loss": 0.5, "tokens": 1,
        "cost_usd": 0.0, "timestamp": "t", "eval_metrics": {"eval_loss": 0.4, "eval_token_accuracy": null}});
    let run: Run = serde_json::from_value(run).unwrap();
    let report = run.eval_report.unwrap();
    assert_eq!(
        (report.selected_step, report.best_step, report.metric()),
        (3, None, Some(0.4))
    );
    let pareto = report.pareto_summary.unwrap();
    assert_eq!(pareto.quality_drop_ci95, Some(vec![-0.004, 0.019]));
    assert_eq!(pareto.offload_rate, None);
    let other = EvalReport {
        metric_name: "custom".into(),
        ..Default::default()
    };
    assert_eq!(other.metric(), None);
    for (name, field) in [
        ("preference_accuracy", 1),
        ("eval_kl", 2),
        ("recall_at_10", 3),
    ] {
        let r = EvalReport {
            metric_name: name.into(),
            preference_accuracy: Some(1.0),
            eval_kl: Some(2.0),
            recall_at_10: Some(3.0),
            ..Default::default()
        };
        assert_eq!(r.metric(), Some(field as f64));
    }
    let metrics = run.latest_metric.unwrap().eval_metrics.unwrap();
    assert_eq!(metrics["eval_loss"], Some(0.4));
    assert_eq!(metrics["eval_token_accuracy"], None);
}

#[tokio::test]
async fn dataset_scoring_waits_and_filters_stream_ids() {
    let polls = Arc::new(AtomicUsize::new(0));
    let p = polls.clone();
    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/datasets/logs/score") => Reply::json(
            202,
            json!({"id": "eval_s", "name": "logs-score", "status": "queued", "mode": "score",
                   "models": ["record"], "task_source": {"kind": "dataset", "dataset": "logs", "version": 3}}),
        ),
        ("GET", "/v1/evals/eval_s") => {
            let done = p.fetch_add(1, Ordering::SeqCst) > 0;
            Reply::json(
                200,
                json!({"id": "eval_s", "name": "logs-score", "status": if done { "completed" } else { "running" },
                       "mode": "score", "scored_dataset_version": if done { json!(4) } else { Value::Null },
                       "task_source": {"kind": "dataset", "dataset": "logs", "version": 3}}),
            )
        }
        ("GET", "/v1/datasets/logs") => Reply::json(
            200,
            json!({"id": "ds_1", "name": "logs", "version": 4, "ready_version": 4}),
        ),
        ("GET", "/v1/datasets/logs/records") => {
            if r.query().contains("cursor=c1") {
                Reply::json(
                    200,
                    json!({"dataset": "logs", "version": 4, "total": 3, "next_cursor": null,
                           "data": [{"id": "c", "prompt": "long one"}]}),
                )
            } else {
                Reply::json(
                    200,
                    json!({"dataset": "logs", "version": 4, "total": 3, "next_cursor": "c1",
                           "data": [{"id": "a", "prompt": "hi"}, {"prompt": "no id"}]}),
                )
            }
        }
        ("POST", "/v1/datasets/logs/filter") => Reply::json(
            201,
            json!({"id": "ds_2", "name": "logs-f-0123456789", "version": 1, "ready_version": 1}),
        ),
        _ => Reply::problem(404, "route_not_found", "no route"),
    });
    let c = client(&srv.url);
    let item = EvalRubricItem {
        name: "ok".into(),
        kind: EvalRubricItemKind::Validator,
        validator: Some(EvalRubricItemValidator::NonEmpty),
        ..Default::default()
    };
    let job = c
        .datasets()
        .score(
            "logs",
            &ScoreDatasetRequest {
                rubric: vec![item],
                ..Default::default()
            },
            &CreateOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(job.mode.as_str(), "score");
    let (ev, ds) = c
        .datasets()
        .wait_scored(&job.id, &fast_wait(), |_| {})
        .await
        .unwrap();
    assert_eq!(
        (ev.scored_dataset_version, ds.name.as_str()),
        (Some(4), "logs")
    );

    let view = c
        .datasets()
        .filter_with("logs", None, Some("short"), |r| {
            r.prompt.as_ref().and_then(Value::as_str).map(str::len) < Some(5)
        })
        .await
        .unwrap();
    assert_eq!(view.name, "logs-f-0123456789");
    let sent = srv.requests().pop().unwrap();
    assert_eq!(
        sent.json(),
        json!({"ids": ["a"], "version": 4, "name": "short"})
    );
}

#[tokio::test]
async fn plan_with_raw_fields_distinguishes_zero_from_missing_values() {
    let srv = MockServer::start(|r| {
        let mut plan = json!({
            "estimated_tokens":1_000_000, "price_per_million_tokens":1.0,
            "cost_breakdown":{"train_usd":0.5,"teacher_usd":2.0,"eval_usd":0.25}
        });
        match r.json()["name"].as_str() {
            Some("free") => {
                plan["estimated_cost_usd"] = json!(0);
                plan["resolved_config"] = json!({"split":{"seed":0}});
            }
            Some("paid") => {
                plan["estimated_cost_usd"] = json!(2.75);
                plan["resolved_config"] = json!({"split":{"seed":7}});
            }
            _ => {}
        }
        Reply::json(200, plan)
    });
    let c = client(&srv.url);
    for (name, cost, seed) in [
        ("free", Some(0.0), Some(0)),
        ("paid", Some(2.75), Some(7)),
        ("legacy", None, None),
    ] {
        let req = PlanRunRequest::new("d", name, RecipeSpec::new(RecipeKind::Sft));
        let response = c
            .runs()
            .plan_with_raw_fields(&req, &CreateOptions::default())
            .await
            .unwrap();
        assert_eq!(response.estimated_cost_usd, cost);
        assert_eq!(response.split_seed, seed);
        assert_eq!(response.plan, c.runs().plan(&req).await.unwrap());
    }
}

#[tokio::test]
async fn create_with_raw_config_preserves_field_presence_in_one_request() {
    let srv = MockServer::start(|r| {
        assert_eq!(r.header("idempotency-key"), Some("sweep-1"));
        Reply::json(
            202,
            json!({
                "id": "run_1", "status": "queued",
                "resolved_config": {"seed": 0, "warmup": 0, "future_field": true}
            }),
        )
    });
    let response = client(&srv.url)
        .runs()
        .create_with_raw_config(
            &PlanRunRequest::new("d", "sft", RecipeSpec::new(RecipeKind::Sft)),
            &CreateOptions {
                idempotency_key: Some("sweep-1".into()),
            },
        )
        .await
        .unwrap();
    assert_eq!(srv.count("POST", "/v1/runs"), 1);
    assert!(!response.replayed);
    assert_eq!(response.run.id, "run_1");
    assert_eq!(response.run.resolved_config.seed, Some(0));
    assert_eq!(
        response.raw_config,
        json!({"seed":0, "warmup":0, "future_field":true})
    );
    assert_eq!(response.reported_cost_usd, None);
}

#[tokio::test]
async fn raw_config_uses_the_replay_header_from_the_create_response() {
    let srv = MockServer::start(|_| {
        Reply::json(202, json!({"id":"run_1","status":"running"}))
            .with_header("Idempotent-Replayed", "true")
    });
    let response = client(&srv.url)
        .runs()
        .create_with_raw_config(
            &PlanRunRequest::new("d", "sft", RecipeSpec::new(RecipeKind::Sft)),
            &CreateOptions {
                idempotency_key: Some("retry".into()),
            },
        )
        .await
        .unwrap();
    assert!(response.replayed);
    assert_eq!(srv.count("POST", "/v1/runs"), 1);
}

#[tokio::test]
async fn get_with_raw_config_preserves_omissions_and_validates_the_run_id() {
    let srv = MockServer::start(|_| {
        Reply::json(
            200,
            json!({
                "id":"run_1","status":"completed","cost_usd":0.0,"resolved_config":{"warmup":0.0}
            }),
        )
    });
    let c = client(&srv.url);
    let response = c.runs().get_with_raw_config("run_1").await.unwrap();
    assert_eq!(response.run.status, RunStatus::Completed);
    assert_eq!(response.raw_config, json!({"warmup":0.0}));
    assert_eq!(response.reported_cost_usd, Some(0.0));
    assert_eq!(srv.count("GET", "/v1/runs/run_1"), 1);
    assert!(c.runs().get_with_raw_config("..").await.is_err());
    assert_eq!(srv.requests().len(), 1);
}

#[tokio::test]
async fn raw_config_keeps_null_placeholders_without_masking_invalid_fields() {
    let srv = MockServer::start(|r| {
        let mut config =
            json!({"split":{"seed":null,"train_records":12},"optimizer":{"grad_clip":null}});
        if r.path().ends_with("bad") {
            config["lr"] = json!("invalid");
        }
        Reply::json(
            200,
            json!({"id":"run_1","status":"queued","resolved_config":config}),
        )
    });
    let c = client(&srv.url);
    let response = c.runs().get_with_raw_config("run_1").await.unwrap();
    assert_eq!(response.run.resolved_config.split.train_records, 12);
    let raw = response.raw_config;
    assert_eq!(raw["split"].get("seed"), Some(&Value::Null));
    assert_eq!(raw["optimizer"].get("grad_clip"), Some(&Value::Null));
    assert!(matches!(
        c.runs().get_with_raw_config("bad").await,
        Err(Error::Decode { .. })
    ));
    assert_eq!(srv.requests().len(), 2);
}

#[tokio::test]
async fn raw_config_tolerates_partial_progress_and_nested_array_placeholders() {
    let srv = MockServer::start(|r| {
        let mut run = json!({"id":"run_1","status":"queued","cost_usd":null,"current_step":null});
        if r.path().ends_with("config") {
            run["resolved_config"] = json!({
                "checkpoint_evals":[{"name":null,"dataset":"d"},null],
                "recipe_params":{"opaque":[{"custom":null}]}
            });
        } else if r.path().ends_with("invalid") {
            run["status"] = Value::Null;
        }
        Reply::json(200, run)
    });
    let c = client(&srv.url);
    let RunWithRawConfig {
        run,
        raw_config: raw,
        reported_cost_usd,
        ..
    } = c.runs().get_with_raw_config("config").await.unwrap();
    assert_eq!(reported_cost_usd, None);
    assert_eq!(raw["checkpoint_evals"][0].get("name"), Some(&Value::Null));
    assert_eq!(raw["checkpoint_evals"].get(1), Some(&Value::Null));
    assert_eq!(
        run.resolved_config.checkpoint_evals.unwrap()[0].dataset,
        "d"
    );
    assert_eq!(
        run.resolved_config.recipe_params["opaque"],
        json!([{"custom":null}])
    );
    let response = c.runs().get_with_raw_config("partial").await.unwrap();
    assert_eq!(response.run.status, RunStatus::Queued);
    assert!(response.raw_config.is_null());
    assert!(matches!(
        c.runs().get_with_raw_config("invalid").await,
        Err(Error::Decode { .. })
    ));
}

#[tokio::test]
async fn raw_config_requires_a_usable_id_and_status_even_with_partial_progress() {
    for mut body in [
        json!({"status":"queued"}),
        json!({"id":"run_1"}),
        json!({"id":" ", "status":"queued"}),
        json!({"id":"..", "status":"queued"}),
        json!({"id":"run_1", "status":""}),
        json!({"id":null, "status":"queued"}),
        json!({"id":"run_1", "status":null}),
    ] {
        for partial in [false, true] {
            if partial {
                body["cost_usd"] = Value::Null;
            }
            let response = body.clone();
            let srv = MockServer::start(move |_| Reply::json(200, response.clone()));
            let result = client(&srv.url).runs().get_with_raw_config("run_1").await;
            assert!(matches!(result, Err(Error::Decode { .. })), "{body}");
        }
    }
}

#[tokio::test]
async fn raw_config_poll_carries_forward_only_missing_status_on_the_same_run() {
    let srv = MockServer::start(|r| {
        let id = r.path().rsplit('/').next().unwrap();
        let mut run = json!({"id":id,"cost_usd":0.04});
        match id {
            "null" => {
                run["status"] = Value::Null;
                run["artifact_id"] = Value::Null;
                run["error"] = Value::Null;
                run["current_step"] = Value::Null;
            }
            "blank" => run["status"] = json!(" "),
            "wrong_type" => run["status"] = json!(false),
            "mismatch" => run["id"] = json!("other"),
            "completed_mismatch" => run = json!({"id":"other","status":"completed"}),
            "complete" => run["status"] = json!("completed"),
            _ => {}
        }
        Reply::json(200, run)
    });
    let c = client(&srv.url);
    for id in ["missing", "null", "blank", "complete"] {
        let response = c
            .runs()
            .poll_with_raw_config(id, &RunStatus::Running)
            .await
            .unwrap();
        assert_eq!(response.status_reported, id == "complete");
        assert_eq!(response.artifact_id_reported, id == "null");
        assert_eq!(response.error_reported, id == "null");
        assert_eq!(
            response.run.status,
            if id == "complete" {
                RunStatus::Completed
            } else {
                RunStatus::Running
            }
        );
        assert_eq!(response.reported_cost_usd, Some(0.04));
    }
    assert!(matches!(
        c.runs()
            .poll_with_raw_config("wrong_type", &RunStatus::Running)
            .await,
        Err(Error::Decode { .. })
    ));
    for id in ["mismatch", "completed_mismatch"] {
        let error = c
            .runs()
            .poll_with_raw_config(id, &RunStatus::Running)
            .await
            .unwrap_err();
        assert_eq!(error.code(), "run_mismatch");
        assert!(error.to_string().contains(id));
        assert!(error.to_string().contains("other"));
    }
}

#[tokio::test]
async fn raw_config_decode_errors_include_transport_context() {
    let srv = MockServer::start(|_| {
        Reply::json(
            202,
            json!({
                "id":"run_1", "status":"queued", "resolved_config":{"split":{"seed":"oops"}}
            }),
        )
    });
    let err = client(&srv.url)
        .runs()
        .create_with_raw_config(
            &PlanRunRequest::new("d", "sft", RecipeSpec::new(RecipeKind::Sft)),
            &CreateOptions::default(),
        )
        .await
        .unwrap_err();
    let Error::Decode {
        method,
        url,
        message,
    } = err
    else {
        panic!("{err}")
    };
    assert_eq!(method, "POST");
    assert_eq!(url, format!("{}/v1/runs", srv.url));
    assert!(
        message.contains("body starts with") && message.contains("run_1"),
        "{message}"
    );
}

#[tokio::test]
async fn create_returns_the_plan_warnings() {
    let dup = "run support-sft is already running (run_abc); this starts a second one.";
    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/runs") => {
            let mut run = run_json("run_2", "queued");
            run["warnings"] = json!([dup]);
            Reply::json(202, run)
        }
        _ => Reply::json(404, json!({})),
    });
    let run = client(&srv.url)
        .runs()
        .create(
            &PlanRunRequest::new("d", "support-sft", RecipeSpec::new(RecipeKind::Sft)),
            &CreateOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(run.warnings, Some(vec![dup.to_string()]));
}

fn artifact_import(status: &str, extra: Value) -> Value {
    let mut job = json!({
        "id": "imp_1", "workspace_id": "ws_a", "status": status, "name": "my-lora",
        "base_model": "test/tiny-qwen3", "format": "peft_lora",
        "source": {"kind": "upload", "upload_id": "a", "repo": null, "revision": null},
        "artifact_id": null, "error": null, "error_code": null, "attempt": 0,
        "created_at": "t", "updated_at": "t"
    });
    for (k, v) in extra.as_object().unwrap() {
        job[k] = v.clone();
    }
    job
}

#[tokio::test]
async fn device_checkpoint_preflight_does_not_upload_rejected_bytes_or_limit_model_archives() {
    let srv = MockServer::start(|r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/uploads") if r.header("x-grad-device-checkpoint") == Some("1") => {
            Reply::problem(422, "encrypted_model_too_large", "too large")
        }
        ("POST", "/v1/uploads") => Reply::json(
            201,
            json!({
                "upload_id":r.json()["sha256"], "method":"PUT", "url":"/staging",
                "headers":{}, "expires_at":"t"
            }),
        ),
        ("PUT", "/staging") => Reply::json(200, json!({})),
        ("POST", "/v1/device-runs/model") => Reply::json(202, artifact_import("queued", json!({}))),
        _ => Reply::problem(404, "unexpected", r.path()),
    });
    let c = client(&srv.url);
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let sha = sha256_file(&path).unwrap();
    let err = c
        .runs()
        .save_device_checkpoint("run", "owner", 1, &path, &sha)
        .await
        .unwrap_err();
    assert_eq!(err.code(), "encrypted_model_too_large");
    assert_eq!(srv.requests().len(), 1);
    c.runs()
        .save_device_model("run", "owner", &path)
        .await
        .unwrap();
    let requests = srv.requests();
    assert_eq!(requests.len(), 4);
    for req in &requests[..2] {
        assert_eq!(req.json()["purpose"], "artifact_import");
        assert_eq!(req.json()["execution_identity"], "owner");
    }
    assert_eq!(requests[0].header("x-grad-device-checkpoint"), Some("1"));
    assert_eq!(requests[1].header("x-grad-device-checkpoint"), None);
    assert_eq!(srv.count("PUT", "/staging"), 1);
}

#[tokio::test]
async fn artifact_upload_tars_a_directory_and_waits_for_the_artifact() {
    let polls = Arc::new(AtomicUsize::new(0));
    let p = polls.clone();
    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/uploads") => Reply::json(
            201,
            json!({"upload_id": "upl_1", "method": "PUT", "url": "/blobs/uploads/upl_1?sig=x",
                   "headers": {"Content-Type": "application/octet-stream"}, "expires_at": "t"}),
        ),
        ("PUT", "/blobs/uploads/upl_1") => Reply::json(200, json!({})),
        ("POST", "/v1/artifact-imports") => Reply::json(202, artifact_import("queued", json!({}))),
        ("GET", "/v1/artifact-imports/imp_1") => {
            if p.fetch_add(1, Ordering::SeqCst) == 0 {
                Reply::json(200, artifact_import("running", json!({})))
            } else {
                Reply::json(
                    200,
                    artifact_import("completed", json!({"artifact_id": "my-lora@2026-11-27-1"})),
                )
            }
        }
        ("GET", "/v1/artifacts/my-lora%402026-11-27-1") => Reply::json(
            200,
            json!({"id": "my-lora@2026-11-27-1", "name": "my-lora", "version": "2026-11-27-1",
                   "provenance": {"source": "upload", "uploader": "key_1"}}),
        ),
        _ => Reply::problem(404, "nf", &format!("{} {}", r.method, r.path())),
    });
    let c = client(&srv.url);
    let dir = std::env::temp_dir().join(format!("grad-rs-upload-{}", std::process::id()));
    let lora = dir.join("My LoRA");
    std::fs::create_dir_all(lora.join("sub")).unwrap();
    std::fs::write(lora.join("adapter_config.json"), "{}").unwrap();
    std::fs::write(lora.join("sub").join("x.bin"), "xyz").unwrap();
    let job = c
        .artifacts()
        .upload(
            &lora,
            &ArtifactUploadOptions {
                base: "test/tiny-qwen3".into(),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let art = c
        .artifacts()
        .wait_import(&job.id, &fast_wait())
        .await
        .unwrap();
    assert_eq!(art.provenance.source.as_str(), "upload");
    let up = srv.last("POST", "/v1/uploads").unwrap().json();
    assert_eq!(
        (up["purpose"].as_str(), up["filename"].as_str()),
        (Some("artifact_import"), Some("upload.tar.gz"))
    );
    assert_eq!(
        srv.last("POST", "/v1/artifact-imports").unwrap().json(),
        json!({"source": {"kind": "upload", "upload_id": "upl_1"}, "base_model": "test/tiny-qwen3",
               "format": "peft_lora", "name": "my-lora"})
    );
    let put = srv.last("PUT", "/blobs/uploads/upl_1").unwrap();
    let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(&put.body[..]));
    let names: Vec<String> = archive
        .entries()
        .unwrap()
        .map(|e| e.unwrap().path().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(names, vec!["adapter_config.json", "sub/x.bin"]);
    let missing = c
        .artifacts()
        .upload(
            &dir.join("missing"),
            &ArtifactUploadOptions {
                base: "b".into(),
                ..Default::default()
            },
        )
        .await;
    assert!(missing.is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[tokio::test]
async fn artifact_import_resets_errors_after_successful_status() {
    let calls = AtomicUsize::new(0);
    let srv = MockServer::start(
        move |r| match (r.path(), calls.fetch_add(1, Ordering::SeqCst)) {
            ("/v1/artifact-imports/imp_1", 0) | ("/v1/artifacts/art_1", 2) => {
                Reply::problem(503, "busy", "try again")
            }
            ("/v1/artifact-imports/imp_1", 1) => Reply::json(
                200,
                artifact_import("completed", json!({"artifact_id":"art_1"})),
            ),
            ("/v1/artifacts/art_1", 3) => {
                Reply::json(200, json!({"id":"art_1","name":"model","version":"1"}))
            }
            _ => Reply::problem(404, "unexpected", r.path()),
        },
    );
    let c = client(&srv.url).with_max_retries(0);
    let opts = WaitOptions {
        max_transient_errors: 1,
        ..fast_wait()
    };
    let art = c.artifacts().wait_import("imp_1", &opts).await.unwrap();
    assert_eq!(art.id, "art_1");
    assert_eq!(srv.count("GET", "/v1/artifacts/art_1"), 2);
}

#[tokio::test]
async fn artifact_import_respects_retry_after_within_wait_deadline() {
    let srv = MockServer::start(|r| match r.path() {
        "/v1/artifact-imports/imp_1" => Reply::json(
            200,
            artifact_import("completed", json!({"artifact_id":"art_1"})),
        ),
        _ => Reply::problem(503, "busy", "try again").with_header("Retry-After", "30"),
    });
    let c = client(&srv.url).with_max_retries(0);
    let opts = fast_wait().timeout(Duration::from_millis(300));
    let err = c.artifacts().wait_import("imp_1", &opts).await.unwrap_err();
    assert!(matches!(err, Error::WaitTimeout { .. }), "{err:?}");
    assert_eq!(srv.count("GET", "/v1/artifacts/art_1"), 1);
}

#[tokio::test]
async fn artifact_import_failure_is_a_422_naming_the_file() {
    let srv = MockServer::start(|_| {
        Reply::json(
            200,
            artifact_import(
                "failed",
                json!({"error": "adapter_model.safetensors: tensor shape mismatch", "error_code": "invalid_artifact"}),
            ),
        )
    });
    let c = client(&srv.url);
    let e = c
        .artifacts()
        .wait_import("imp_1", &fast_wait())
        .await
        .unwrap_err();
    assert!(matches!(e, Error::ArtifactImportFailed(_)), "{:?}", e);
    assert_eq!((e.status(), e.code().as_str()), (422, "invalid_artifact"));
    assert!(e.to_string().contains("adapter_model.safetensors"), "{}", e);
    assert!(parse_hf_uri("hf://acme/lora@a", Some("b")).is_err());
    assert!(parse_hf_uri("hf://../x", None).is_err());
    assert_eq!(
        parse_hf_uri("acme/lora", Some("v1")).unwrap(),
        ("acme/lora".to_string(), Some("v1".to_string()))
    );
    assert_eq!(
        artifact_name(std::path::Path::new("/x/My LoRA.tar.gz")),
        "my-lora"
    );
}

#[tokio::test]
async fn post_scores_chunks_and_sums_accepted() {
    let srv = MockServer::start(|r| {
        let n = r.json()["scores"].as_array().map_or(0, Vec::len);
        Reply::json(
            200,
            json!({"accepted": n, "status": "awaiting_scores", "pending_local_scores": 0}),
        )
    });
    let c = client(&srv.url);
    let scores: Vec<LocalScore> = (0..2500)
        .map(|i| LocalScore {
            output_id: format!("out_{}", i),
            scorer: "short".into(),
            score: 1.0,
        })
        .collect();
    let res = c.evals().post_scores("e1", &scores).await.unwrap();
    assert_eq!(res.accepted, 2500);
    let sizes: Vec<usize> = srv
        .requests()
        .iter()
        .map(|r| r.json()["scores"].as_array().unwrap().len())
        .collect();
    assert_eq!(sizes, vec![1000, 1000, 500]);
    assert!(matches!(
        c.evals().post_scores("e1", &[]).await,
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn plan_readout_matches_the_other_sdks() {
    let raw = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/wire/plan-run.json"
    ));
    let plan: PlanRunResponse = serde_json::from_str(raw).unwrap();
    let text = plan.to_string();
    for want in [
        "Dataset     support-prod v2",
        "Recipe      sft · model test/tiny-qwen3 · LoRA(rank=",
        "Estimate    ~",
        "Breakdown   train ~$0.0002 · teacher ~$0.00 · evals ~$0.00 (held-out evals during training aren't billed)",
        "Duration    ~",
        "Warnings    2",
        "  ! 6 steps are below",
    ] {
        assert!(text.contains(want), "readout lacks {:?}:\n{}", want, text);
    }
    let local = PlanRunResponse::default();
    assert!(!local.to_string().contains("Duration"));
    // The CPU test model needs no GPU.
    assert!(!text.contains("on one GPU"), "{}", text);
    let mut labeled = PlanRunResponse::default();
    labeled.resolved_config.recipe_params = serde_json::from_value(
        json!({"context_text": "abcd", "max_quality_drop": 0.02, "models": ["a", "b"]}),
    )
    .unwrap();
    labeled.labeling = Some(PlanRunResponseLabeling {
        estimated_model_calls: 1200,
        estimated_judge_calls: 3,
        estimated_cost_usd: 0.004,
    });
    labeled.teacher = Some(PlanRunResponseTeacher {
        model: "big".into(),
        estimated_tokens: 25_000_000,
        estimated_cost_usd: 1234.5,
        ..Default::default()
    });
    labeled.estimated_duration_s = 843;
    labeled.min_gpu_memory_gb = Some(36.0);
    let text = labeled.to_string();
    assert!(!text.contains("Device      "), "{text}");
    for want in [
        "Params      context_text=<4 chars>, max_quality_drop=0.02, models=[\"a\",\"b\"]",
        "Labeling    1,200 model · 3 judge calls, ~$0.0040",
        "Teacher     big: ~25.0M tokens, ~$1,234.50",
        "Duration    ~14 min",
    ] {
        assert!(text.contains(want), "readout lacks {:?}:\n{}", want, text);
    }
}

#[tokio::test]
async fn trainers_list_get_ops_and_close() {
    let trainer = json!({
        "id": "trn_1", "name": "rl-math", "model": "test/tiny-qwen3",
        "adapter": {"kind": "lora", "rank": 32, "alpha": 32}, "status": "ready", "step": 12,
        "next_seq": 6, "pending_ops": 1, "usage": {"tokens": 4096, "cost_usd": 0.43},
        "max_cost_usd": 20, "reserved_cost_usd": 0, "last_checkpoint": "ckpt_1",
        "created_at": "2026-11-29T10:00:00Z", "closed_at": null
    });
    let t2 = trainer.clone();
    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/trainers") => {
            Reply::json(200, json!({"data": [t2.clone()], "next_cursor": null}))
        }
        ("GET", "/v1/trainers/trn_1") => Reply::json(200, t2.clone()),
        ("GET", "/v1/trainers/trn_1/ops") => Reply::json(
            200,
            json!({"data": [
                {"id": "op_2", "trainer_id": "trn_1", "seq": 2, "type": "optim_step", "status": "done",
                 "result": {"type": "optim_step", "step": 12, "grad_norm": 0.81, "skipped": false},
                 "usage": {"tokens": 0, "cost_usd": 0}},
                {"id": "op_1", "trainer_id": "trn_1", "seq": 1, "type": "forward_backward", "status": "failed",
                 "error": {"code": "trainer_lost", "message": "worker lost", "checkpoint_id": "ckpt_1"},
                 "usage": {"tokens": 4096, "cost_usd": 0.43}}
            ], "next_cursor": "c2"}),
        ),
        ("POST", "/v1/trainers/trn_1/close") => {
            let mut closed = t2.clone();
            closed["status"] = json!("closed");
            Reply::json(200, closed)
        }
        _ => Reply::problem(404, "nf", "nf"),
    });
    let c = client(&srv.url);
    let page = c
        .trainers()
        .list(
            Some("rl"),
            &ListParams {
                limit: Some(5),
                cursor: None,
            },
        )
        .await
        .unwrap();
    assert_eq!(page.data[0].adapter.rank, Some(32));
    assert_eq!(page.data[0].usage.cost_usd, 0.43);
    assert_eq!(
        srv.last("GET", "/v1/trainers").unwrap().query(),
        "q=rl&limit=5"
    );
    assert_eq!(c.trainers().list_all(None).await.unwrap().len(), 1);
    assert_eq!(
        c.trainers().get("trn_1").await.unwrap().status,
        TrainerStatus::Ready
    );

    let ops = c
        .trainers()
        .ops("trn_1", &ListParams::default())
        .await
        .unwrap();
    assert_eq!(ops.next_cursor.as_deref(), Some("c2"));
    assert_eq!(ops.data[0].result.as_ref().unwrap().grad_norm, Some(0.81));
    let err = ops.data[1].error.as_ref().unwrap();
    assert_eq!(
        (
            err.code.as_str(),
            &err.additional_properties["checkpoint_id"]
        ),
        ("trainer_lost", &json!("ckpt_1"))
    );

    assert_eq!(
        c.trainers().close("trn_1", true).await.unwrap().status,
        TrainerStatus::Closed
    );
    assert_eq!(
        srv.last("POST", "/v1/trainers/trn_1/close").unwrap().json(),
        json!({"abort": true})
    );
    c.trainers().close("trn_1", false).await.unwrap();
    assert_eq!(
        srv.last("POST", "/v1/trainers/trn_1/close").unwrap().json(),
        json!({"abort": false})
    );
    assert!(matches!(
        c.trainers().get("").await,
        Err(Error::InvalidInput(_))
    ));
}

#[tokio::test]
async fn env_eval_wire_outputs_keys_complete_and_gate() {
    let srv = MockServer::start(|r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/evals") => Reply::json(
            202,
            json!({
                "id": "ev_env1",
                "name": "calc-agent",
                "mode": "env",
                "status": "awaiting_outputs",
                "models": ["cand@1"],
                "samples": 1,
                "pass_threshold": 0.5,
                "total_cost_usd": 0.0,
                "summary": [],
                "progress": {"generated": 0, "total_outputs": 300, "pending_local_scores": 0},
                "env": {"name": "calc_env:env", "max_turns": 4, "reasoning_effort": "low", "fingerprint": "sha256:abc"},
                "baseline_eval": {"id": "ev_base", "model": "base@0"},
                "created_at": "2026-11-29T00:00:00Z"
            }),
        ),
        ("GET", "/v1/evals/ev_env1/outputs") => Reply::json(
            200,
            json!({
                "data": [{"id": "out_0", "eval_id": "ev_env1", "task_index": 0, "task_id": "t0", "model": "cand@1", "sample_index": 0}],
                "next_cursor": null
            }),
        ),
        ("POST", "/v1/evals/ev_env1/outputs") => {
            let n = r.json()["outputs"].as_array().unwrap().len();
            Reply::json(200, json!({"accepted": n, "generated": n}))
        }
        ("POST", "/v1/evals/ev_env1/complete") => Reply::json(
            200,
            json!({
                "id": "ev_env1",
                "name": "calc-agent",
                "mode": "env",
                "status": "completed",
                "models": ["cand@1"],
                "samples": 1,
                "pass_threshold": 0.5,
                "total_cost_usd": 0.0,
                "summary": [],
                "progress": {"generated": 300, "total_outputs": 300, "pending_local_scores": 0},
                "gate": {"max_drop": 0.02, "rule": "significant", "passed": true, "regressed": [], "paired_tasks": 40, "min_detectable_drop": 0.015},
                "created_at": "2026-11-29T00:00:00Z"
            }),
        ),
        _ => Reply::problem(404, "nf", &format!("{} {}", r.method, r.path())),
    });
    let c = client(&srv.url);
    let req = PlanEvalRequest {
        models: vec!["cand@1".into()],
        dataset: "calc-holdout".into(),
        env: Some(EvalEnvConfig {
            name: "calc_env:env".into(),
            max_turns: 4,
            thinking: Some(EvalEnvConfigThinking::Off),
            preserve_thinking: Some(false),
            reasoning_effort: Some(ReasoningEffort::Low),
            fingerprint: Some("sha256:abc".into()),
        }),
        baseline_eval: Some(EvalBaselineRef {
            id: "ev_base".into(),
            model: "base@0".into(),
        }),
        gate: Some(EvalGateInput {
            max_drop: Some(0.02),
            rule: Some(EvalGateRule::Significant),
        }),
        ..Default::default()
    };
    let ev = c
        .evals()
        .create(&req, &CreateOptions::default())
        .await
        .unwrap();
    assert_eq!(ev.status, EvalStatus::AwaitingOutputs);
    assert_eq!(ev.mode, EvalMode::Env);
    assert_eq!(
        srv.last("POST", "/v1/evals").unwrap().json()["env"]["reasoning_effort"],
        "low"
    );

    let env = &srv.last("POST", "/v1/evals").unwrap().json()["env"];
    assert_eq!(env["thinking"], "off");
    assert_eq!(env["preserve_thinking"], false);

    let keys = c
        .evals()
        .output_keys("ev_env1", None, &ListParams::default())
        .await
        .unwrap();
    assert_eq!(keys.data.len(), 1);
    assert_eq!(keys.data[0].task_index, 0);
    assert_eq!(
        srv.last("GET", "/v1/evals/ev_env1/outputs")
            .unwrap()
            .query(),
        "fields=key"
    );

    let batch: Vec<ClientEvalOutputInput> = (0..300)
        .map(|i| ClientEvalOutputInput {
            thinking: Some(EvalEnvConfigThinking::Off),
            preserve_thinking: Some(false),
            model: "cand@1".into(),
            task_index: i,
            task_id: format!("t_{i}"),
            sample_index: 0,
            output: Some("42".into()),
            ..Default::default()
        })
        .collect();
    let res = c.evals().post_outputs("ev_env1", &batch).await.unwrap();
    assert_eq!(res.accepted, 300);
    let sizes: Vec<usize> = srv
        .requests()
        .into_iter()
        .filter(|r| r.method == "POST" && r.path() == "/v1/evals/ev_env1/outputs")
        .map(|r| {
            let body = r.json();
            let rows = body["outputs"].as_array().unwrap();
            assert!(rows
                .iter()
                .all(|row| row["thinking"] == "off" && row["preserve_thinking"] == false));
            rows.len()
        })
        .collect();
    assert_eq!(sizes, vec![256, 44]);
    assert!(matches!(
        c.evals().post_outputs("ev_env1", &[]).await,
        Err(Error::InvalidInput(_))
    ));

    let finished = c.evals().complete("ev_env1").await.unwrap();
    assert_eq!(finished.status, EvalStatus::Completed);
    let gate = finished.gate.unwrap();
    assert_eq!(gate.passed, Some(true));
    assert_eq!(gate.paired_tasks, Some(40));
}

#[tokio::test]
async fn models_get_and_datasets_count_and_from_benchmark() {
    let srv = MockServer::start(|r| match (r.method.as_str(), r.path()) {
        ("GET", "/v1/base-models") => Reply::json(
            200,
            json!({
                "data": [{
                    "id": "qwen/qwen3-8b",
                    "family": "qwen3",
                    "modalities": ["text"],
                    "adapters": ["lora"],
                    "recipes": ["sft", "dpo"],
                    "max_context_tokens": 32768,
                    "price_per_million_tokens_usd": 1.2
                }]
            }),
        ),
        ("GET", "/v1/datasets/support-prod") => Reply::json(
            200,
            json!({
                "id": "ds_1",
                "workspace_id": "ws",
                "name": "support-prod",
                "version": 2,
                "record_count": 3,
                "created_at": "2026-11-27T04:35:21Z",
                "updated_at": "2026-11-27T04:35:21Z"
            }),
        ),
        ("POST", "/v1/datasets/gsm8k-50/imports") => Reply::json(
            202,
            json!({
                "id": "imp_bench_1",
                "workspace_id": "ws",
                "dataset": "gsm8k-50",
                "status": "queued",
                "connector": "auto",
                "imported_count": 0,
                "dropped_count": 0,
                "created_at": "2026-11-27T04:35:21Z",
                "updated_at": "2026-11-27T04:35:21Z"
            }),
        ),
        ("GET", "/v1/checkpoints/ckpt_1") => Reply::json(
            200,
            json!({
                "id": "ckpt_1",
                "step": 10,
                "size_bytes": 1024,
                "created_at": "2026-11-27T04:35:21Z"
            }),
        ),
        ("GET", "/v1/keys/key_1") => Reply::json(
            200,
            json!({
                "id": "key_1",
                "name": "ci",
                "prefix": "grad_1234",
                "scopes": ["runs:read"],
                "created_at": "2026-11-27T04:35:21Z"
            }),
        ),
        ("GET", "/v1/artifact-imports") => Reply::json(
            200,
            json!({
                "data": [{
                    "id": "aimp_1",
                    "name": "my-lora",
                    "status": "completed",
                    "base_model": "qwen/qwen3-8b",
                    "format": "peft_lora",
                    "created_at": "2026-11-27T04:35:21Z",
                    "updated_at": "2026-11-27T04:35:22Z"
                }],
                "next_cursor": null
            }),
        ),
        _ => Reply::problem(404, "not_found", r.path()),
    });
    let c = client(&srv.url);

    let list = c.models().list().await.unwrap();
    let got = c.models().get(&list[0].id).await.unwrap();
    assert_eq!(got.id, "qwen/qwen3-8b");

    let err = c.models().get("no/such-model").await.unwrap_err();
    assert!(matches!(err, Error::NotFound(_)));
    assert_eq!(err.code(), "model_not_found");

    assert_eq!(c.datasets().count("support-prod").await.unwrap(), 3);

    let job = c
        .datasets()
        .from_benchmark("gsm8k-50", "gsm8k", Some(50))
        .await
        .unwrap();
    assert_eq!(job.id, "imp_bench_1");
    let body = srv
        .last("POST", "/v1/datasets/gsm8k-50/imports")
        .unwrap()
        .json();
    assert_eq!(body["source"]["kind"], "benchmark");
    assert_eq!(body["source"]["benchmark"], "gsm8k");
    assert_eq!(body["source"]["limit"], 50);

    assert_eq!(c.checkpoints().get("ckpt_1").await.unwrap().id, "ckpt_1");
    assert_eq!(c.keys().get("key_1").await.unwrap().id, "key_1");
    let imps = c
        .artifacts()
        .list_imports(Some("completed"), &ListParams::default())
        .await
        .unwrap();
    assert_eq!(imps.data.len(), 1);
    assert_eq!(imps.data[0].id, "aimp_1");
    assert_eq!(
        srv.last("GET", "/v1/artifact-imports").unwrap().query(),
        "status=completed"
    );
}

#[tokio::test]
async fn environments_crud_and_pack_dir() {
    let env_json = json!({
        "id": "env_0123456789abcdef01234567",
        "workspace_id": "ws_test",
        "name": "coding-bench",
        "version": "v1",
        "format": "harbor",
        "bundle_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "bundle_bytes": 512,
        "task_count": 1,
        "tasks_meta": [
            {
                "name": "task-1",
                "instruction_summary": "Fix the bug",
                "timeout_s": 600,
                "cpus": 2,
                "memory_mb": 2048,
                "requires_compose": false
            }
        ],
        "default_spec": {"network": "none"},
        "requires_compose": false,
        "created_at": "2026-11-30T00:00:00Z"
    });
    let env_with_url = {
        let mut v = env_json.clone();
        v["bundle_url"] = json!("https://s3.example/bundle.tar.gz");
        v
    };
    let srv = MockServer::start(move |r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/environments") => Reply::json(201, env_json.clone()),
        ("GET", "/v1/environments") => Reply::json(
            200,
            json!({"data": [env_json.clone()], "next_cursor": null}),
        ),
        ("GET", "/v1/environments/coding-bench%40v1") => {
            if r.query().contains("include_bundle_url=true") {
                Reply::json(200, env_with_url.clone())
            } else {
                Reply::json(200, env_json.clone())
            }
        }
        ("DELETE", "/v1/environments/env_0123456789abcdef01234567") => Reply::json(
            200,
            json!({"id": "env_0123456789abcdef01234567", "deleted": true}),
        ),
        _ => Reply::problem(404, "not_found", "nope"),
    });

    // Pack a temporary directory and verify ignored dirs + sensitive file exclusions
    let tmp = std::env::temp_dir().join(format!("grad-sdk-env-pack-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let env_dir = tmp.join("env");
    std::fs::create_dir_all(env_dir.join("environment")).unwrap();
    std::fs::create_dir_all(env_dir.join(".git")).unwrap();
    std::fs::create_dir_all(env_dir.join(".aws")).unwrap();
    std::fs::create_dir_all(env_dir.join(".ssh")).unwrap();
    std::fs::create_dir_all(env_dir.join("node_modules")).unwrap();
    std::fs::write(env_dir.join("task.toml"), "[environment]\ncpus = 2\n").unwrap();
    std::fs::write(env_dir.join("environment/Dockerfile"), "FROM python:3.12\n").unwrap();
    std::fs::write(env_dir.join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();
    std::fs::write(env_dir.join(".env"), "API_KEY=secret\n").unwrap();
    std::fs::write(env_dir.join(".env.production"), "API_KEY=prod\n").unwrap();
    std::fs::write(env_dir.join(".env.example"), "API_KEY=\n").unwrap();
    std::fs::write(env_dir.join("tls.key"), "PRIVATE KEY\n").unwrap();
    std::fs::write(env_dir.join("cert.pem"), "CERT\n").unwrap();
    std::fs::write(env_dir.join("id_rsa"), "SSH RSA\n").unwrap();
    std::fs::write(env_dir.join("id_ed25519.pub"), "SSH ED25519\n").unwrap();
    std::fs::write(env_dir.join(".aws/credentials"), "[default]\n").unwrap();
    std::fs::write(env_dir.join(".ssh/config"), "Host *\n").unwrap();
    std::fs::write(env_dir.join("node_modules/pkg.js"), "module.exports={}\n").unwrap();

    let packed = pack_environment_dir(&env_dir).unwrap();
    assert!(!packed.is_empty());

    let gz = flate2::read::GzDecoder::new(&packed[..]);
    let mut archive = tar::Archive::new(gz);
    let names: Vec<String> = archive
        .entries()
        .unwrap()
        .map(|e| e.unwrap().path().unwrap().to_string_lossy().into_owned())
        .collect();
    assert!(names.contains(&"task.toml".to_string()));
    assert!(names.contains(&"environment/Dockerfile".to_string()));
    assert!(names.contains(&".env.example".to_string()));
    for forbidden in [
        ".env",
        ".env.production",
        "tls.key",
        "cert.pem",
        "id_rsa",
        "id_ed25519.pub",
        ".git/HEAD",
        ".aws/credentials",
        ".ssh/config",
        "node_modules/pkg.js",
    ] {
        assert!(
            !names.contains(&forbidden.to_string()),
            "expected {} to be excluded, got {:?}",
            forbidden,
            names
        );
    }

    let c = client(&srv.url);
    let created = c
        .environments()
        .create(&CreateEnvironmentRequest {
            name: "coding-bench".into(),
            version: Some("v1".into()),
            format: Some(EnvironmentFormat::Harbor),
            upload_id: None,
            bundle_tar_gz_b64: Some("H4sIAAAAAAAA/w==".into()),
            default_spec: Some(std::collections::BTreeMap::from([(
                "network".into(),
                json!("none"),
            )])),
        })
        .await
        .unwrap();
    assert_eq!(created.id, "env_0123456789abcdef01234567");
    assert_eq!(created.task_count, 1);

    let page = c
        .environments()
        .list(
            &EnvironmentFilter {
                name: Some("coding-bench".into()),
                q: Some("coding".into()),
            },
            &ListParams {
                limit: Some(10),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(page.data.len(), 1);
    assert_eq!(
        srv.last("GET", "/v1/environments").unwrap().query(),
        "name=coding-bench&q=coding&limit=10"
    );

    let got = c.environments().get("coding-bench@v1", true).await.unwrap();
    assert_eq!(
        got.bundle_url.as_deref(),
        Some("https://s3.example/bundle.tar.gz")
    );

    let del = c
        .environments()
        .delete("env_0123456789abcdef01234567")
        .await
        .unwrap();
    assert!(del.deleted);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn presigned_upload_omits_unsigned_content_type_and_classifies_s3_403() {
    // 1. When ticket.headers omits content-type, no content-type header is injected on PUT.
    let srv = MockServer::start(|r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/uploads") => Reply::json(
            201,
            json!({
                "upload_id": "up_no_ct",
                "method": "PUT",
                "url": "/blobs/uploads/up_no_ct?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Signature=deadbeef",
                "headers": {"x-amz-meta-test": "1"},
                "expires_at": "2030-01-01T00:00:00Z"
            }),
        ),
        ("PUT", "/blobs/uploads/up_no_ct") => Reply::bytes(200, vec![], vec![]),
        _ => Reply::problem(404, "not_found", "not found"),
    });
    let dir = tmpdir("upload-no-ct");
    let file = dir.join("sample.jsonl");
    std::fs::write(&file, b"{\"messages\":[]}\n").unwrap();
    let c = client(&srv.url);
    let ticket = c.upload_file(&file).await.unwrap();
    assert_eq!(ticket.upload_id, "up_no_ct");
    let put = srv.last("PUT", "/blobs/uploads/up_no_ct").unwrap();
    assert!(
        put.header("content-type").is_none(),
        "must not inject unsigned content-type header, got: {:?}",
        put.header("content-type")
    );
    assert_eq!(put.header("x-amz-meta-test"), Some("1"));
    let no_cl_lengths: Vec<&str> = put
        .headers
        .iter()
        .filter(|(k, _)| k == "content-length")
        .map(|(_, v)| v.as_str())
        .collect();
    assert_eq!(no_cl_lengths, vec!["16"]);

    // 1b. When ticket.headers includes content-length (as grad-server S3 presignUpload always does),
    // the PUT must send exactly one content-length header (a duplicate breaks S3 SigV4).
    let cl_srv = MockServer::start(|r| match (r.method.as_str(), r.path()) {
        ("POST", "/v1/uploads") => Reply::json(
            201,
            json!({
                "upload_id": "up_with_cl",
                "method": "PUT",
                "url": "/blobs/uploads/up_with_cl?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-SignedHeaders=content-length%3Bhost%3Bx-amz-checksum-sha256&X-Amz-Signature=deadbeef",
                "headers": {
                    "content-length": "16",
                    "x-amz-checksum-sha256": "abc123=="
                },
                "expires_at": "2030-01-01T00:00:00Z"
            }),
        ),
        ("PUT", "/blobs/uploads/up_with_cl") => Reply::bytes(200, vec![], vec![]),
        _ => Reply::problem(404, "not_found", "not found"),
    });
    let cl_ticket = client(&cl_srv.url).upload_file(&file).await.unwrap();
    assert_eq!(cl_ticket.upload_id, "up_with_cl");
    let cl_put = cl_srv.last("PUT", "/blobs/uploads/up_with_cl").unwrap();
    let content_lengths: Vec<&str> = cl_put
        .headers
        .iter()
        .filter(|(k, _)| k == "content-length")
        .map(|(_, v)| v.as_str())
        .collect();
    assert_eq!(
        content_lengths,
        vec!["16"],
        "PUT must send exactly one content-length header, got: {:?}",
        cl_put.headers
    );
    assert_eq!(cl_put.header("x-amz-checksum-sha256"), Some("abc123=="));

    // 2. S3 XML 403 on presigned PUT maps to Error::Api(storage_upload_failed), not PermissionDenied.
    let s3_err_srv = MockServer::start(|r| {
        match (r.method.as_str(), r.path()) {
        ("POST", "/v1/uploads") => Reply::json(
            201,
            json!({
                "upload_id": "up_s3_403",
                "method": "PUT",
                "url": "/blobs/uploads/up_s3_403?X-Amz-Signature=bad",
                "headers": {},
                "expires_at": "2030-01-01T00:00:00Z"
            }),
        ),
        ("PUT", "/blobs/uploads/up_s3_403") => Reply::bytes(
            403,
            vec![("content-type", "application/xml".into())],
            b"<?xml version=\"1.0\" encoding=\"UTF-8\"?><Error><Code>SignatureDoesNotMatch</Code><Message>The request signature we calculated does not match the signature you provided.</Message></Error>".to_vec(),
        ),
        _ => Reply::problem(404, "not_found", "not found"),
    }
    });
    let err = client(&s3_err_srv.url)
        .upload_file(&file)
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::Api(_)),
        "S3 403 XML must not map to PermissionDenied: {:?}",
        err
    );
    assert_eq!(err.code(), "storage_upload_failed");
    assert_eq!(err.status(), 403);
    assert!(err.to_string().contains("SignatureDoesNotMatch"), "{}", err);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn datasets_delete_calls_delete_endpoint() {
    let srv = MockServer::start(|r| match (r.method.as_str(), r.path()) {
        ("DELETE", "/v1/datasets/my-ds") => Reply::bytes(204, vec![], vec![]),
        ("DELETE", "/v1/datasets/in-use") => {
            Reply::problem(409, "dataset_in_use", "Dataset is referenced by run_1.")
        }
        _ => Reply::problem(404, "dataset_not_found", "Dataset not found."),
    });
    let c = client(&srv.url);
    c.datasets().delete("my-ds").await.unwrap();
    assert_eq!(srv.count("DELETE", "/v1/datasets/my-ds"), 1);

    let err = c.datasets().delete("in-use").await.unwrap_err();
    assert!(matches!(err, Error::Conflict(_)));
    assert_eq!(err.code(), "dataset_in_use");

    let missing = c.datasets().delete("nope").await.unwrap_err();
    assert!(matches!(missing, Error::NotFound(_)));
}
