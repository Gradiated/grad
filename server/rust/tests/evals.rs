//! End-to-end evaluation state transitions in an isolated PostgreSQL schema.
//! The HTTP inference fixture and records are synthetic and local to this process.
use axum::{routing::post, Json, Router};
use grad_server::{migrate, serve_on, Config};
use grad_store::Store;
use reqwest::{Client, RequestBuilder};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::net::TcpListener;
use uuid::Uuid;

struct Api {
    base: String,
    token: String,
    http: Client,
}
impl Api {
    async fn get(&self, path: &str) -> Value {
        check(
            self.http
                .get(format!("{}{path}", self.base))
                .bearer_auth(&self.token),
            200,
        )
        .await
    }
    fn post(&self, path: &str, body: &Value) -> RequestBuilder {
        self.http
            .post(format!("{}{path}", self.base))
            .bearer_auth(&self.token)
            .json(body)
    }
    async fn wait(&self, id: &str, status: &str) -> Value {
        for _ in 0..100 {
            let row = self.get(&format!("/evals/{id}")).await;
            if row["status"] == status {
                return row;
            }
            assert_ne!(row["status"], "failed", "{row}");
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        panic!("evaluation {id} did not reach {status}");
    }
}

async fn check(req: RequestBuilder, expected: u16) -> Value {
    let response = req.send().await.unwrap();
    let status = response.status();
    let text = response.text().await.unwrap();
    assert_eq!(status.as_u16(), expected, "{text}");
    serde_json::from_str(&text).unwrap()
}

#[tokio::test]
async fn evaluation_api_and_worker() {
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
    let (client, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    let schema = format!("grad_eval_test_{}", Uuid::new_v4().simple());
    client
        .batch_execute(&format!("CREATE SCHEMA {schema}"))
        .await
        .unwrap();
    let delim = if url.contains('?') { '&' } else { '?' };
    let isolated = format!("{url}{delim}options=-csearch_path%3D{schema}");
    let result = tokio::spawn(exercise(isolated)).await;
    client
        .batch_execute(&format!("DROP SCHEMA {schema} CASCADE"))
        .await
        .unwrap();
    result.unwrap();
}

#[derive(Default)]
struct Calls {
    current: AtomicUsize,
    max: AtomicUsize,
    generation: AtomicUsize,
    judge: AtomicUsize,
    stable: AtomicUsize,
    capacity: AtomicUsize,
    rate_limited: AtomicUsize,
    cooldown: AtomicUsize,
    cold_probe: AtomicUsize,
    transient_probe: AtomicUsize,
    retry_at: std::sync::OnceLock<tokio::time::Instant>,
    warm_probe: AtomicUsize,
    slow_body: AtomicUsize,
    cooldown_judge: AtomicUsize,
}

async fn completion(
    axum::extract::State(calls): axum::extract::State<Arc<Calls>>,
    Json(body): Json<Value>,
) -> axum::response::Response {
    use axum::{http::StatusCode, response::IntoResponse};
    let n = calls.current.fetch_add(1, Ordering::SeqCst) + 1;
    calls.max.fetch_max(n, Ordering::SeqCst);
    tokio::time::sleep(Duration::from_millis(50)).await;
    calls.current.fetch_sub(1, Ordering::SeqCst);
    let judge = body["max_tokens"] == 256;
    let prompt = body["messages"].to_string();
    if prompt.contains("cold-pool") {
        match calls.capacity.fetch_add(1, Ordering::SeqCst) {
            0 => {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({"error":{"code":"capacity_unavailable"}})),
                )
                    .into_response()
            }
            1..=4 => {
                return (StatusCode::TOO_MANY_REQUESTS, [("retry-after", "1")]).into_response()
            }
            _ => {}
        }
    } else if prompt.contains("slow-body") {
        if calls.slow_body.fetch_add(1, Ordering::SeqCst) == 0 {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                [("retry-after", "1")],
                Json(json!({"code":"capacity_unavailable"})),
            )
                .into_response();
        }
        let chunks = futures_util::stream::once(async {
            tokio::time::sleep(Duration::from_millis(1500)).await;
            Ok::<_, std::io::Error>(r#"{"choices":[{"message":{"content":"42"}}]}"#)
        });
        return axum::body::Body::from_stream(chunks).into_response();
    } else if prompt.contains("warm-probe") {
        if calls.warm_probe.fetch_add(1, Ordering::SeqCst) == 0 {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({"code":"capacity_unavailable"})),
            )
                .into_response();
        }
        // A non-streaming endpoint sends its headers only after generation.
        tokio::time::sleep(Duration::from_secs(6)).await;
    } else if prompt.contains("cold-probe") {
        calls.cold_probe.fetch_add(1, Ordering::SeqCst);
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            [("retry-after", "900")],
            Json(json!({"code":"capacity_unavailable"})),
        )
            .into_response();
    } else if prompt.contains("transient-probe") {
        match calls.transient_probe.fetch_add(1, Ordering::SeqCst) {
            0 => {
                return (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({"code":"capacity_unavailable"})),
                )
                    .into_response()
            }
            1 => {
                calls
                    .retry_at
                    .set(tokio::time::Instant::now() + Duration::from_secs(2))
                    .unwrap();
                return (StatusCode::BAD_GATEWAY, [("retry-after", "2")]).into_response();
            }
            _ => assert!(
                tokio::time::Instant::now() >= *calls.retry_at.get().unwrap(),
                "the next lease ignored Retry-After"
            ),
        }
    } else if judge && prompt.contains("cooldown") {
        if calls.cooldown_judge.fetch_add(1, Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_secs(8)).await;
        }
    } else if prompt.contains("cooldown") {
        // A request already in flight can finish. A sleeping retry cannot start.
        match calls.cooldown.fetch_add(1, Ordering::SeqCst) {
            0 if prompt.contains("backoff") => {
                return (StatusCode::INTERNAL_SERVER_ERROR, [("retry-after", "1")]).into_response()
            }
            0 => tokio::time::sleep(Duration::from_millis(250)).await,
            1 => return (StatusCode::TOO_MANY_REQUESTS, [("retry-after", "180")]).into_response(),
            _ => {}
        }
    } else if prompt.contains("transient-rate-limit") {
        match calls.rate_limited.fetch_add(1, Ordering::SeqCst) {
            0 => return StatusCode::TOO_MANY_REQUESTS.into_response(),
            1 => return (StatusCode::TOO_MANY_REQUESTS, [("retry-after", "1")]).into_response(),
            _ => {}
        }
    } else if prompt.contains("blocked-pool") {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"code":"capacity_unavailable"})),
        )
            .into_response();
    } else if prompt.contains("retry-cell") {
        // Exhaust the three HTTP retries once, then recover on the next lease.
        let requests = if judge {
            &calls.judge
        } else {
            &calls.generation
        };
        if requests.fetch_add(1, Ordering::SeqCst) < 3 {
            return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({}))).into_response();
        }
    } else if prompt.contains("stable-cell") {
        calls.stable.fetch_add(1, Ordering::SeqCst);
    }
    let answer = if judge { r#"{"score":0.8}"# } else { "42" };
    (
        StatusCode::OK,
        Json(json!({
            "choices": [{"message": {"content": answer}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 2},
        })),
    )
        .into_response()
}

async fn exercise(url: String) {
    let directory = tempfile::tempdir().unwrap();
    migrate(&url).await.unwrap();
    let key = Uuid::new_v4().to_string();
    let worker_key = Uuid::new_v4().to_string();
    let endpoint = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let root = format!("http://{}", listener.local_addr().unwrap());
    let inference = format!("http://{}/v1", endpoint.local_addr().unwrap());
    let calls = Arc::new(Calls::default());
    let fixture = Router::new()
        .route("/v1/chat/completions", post(completion))
        .route("/judge/chat/completions", post(completion))
        .with_state(Arc::clone(&calls));
    let mock = tokio::spawn(async move {
        axum::serve(endpoint, fixture).await.unwrap();
    });
    // This integration test owns its process. Never send real keys to a fixture.
    for key in [
        "TRAINER_API_KEY_HASH",
        "TRAINER_KEYS_JSON",
        "GRAD_CLOUD_GATEWAY_URL",
        "GRAD_CLOUD_GATEWAY_TOKEN",
        "INTERNAL_PORT",
        "GRAD_ORCHESTRATOR_KEYS_JSON",
        "GRAD_INFERENCE_API_KEY",
        "GRAD_JUDGE_API_KEY",
        "GRAD_WORKER_TOKEN",
        "GRAD_WORKER_TOKEN_FILE",
    ] {
        std::env::remove_var(key);
    }
    std::env::set_var("GRAD_EVAL_CAPACITY_WAIT_SECONDS", "30");
    std::env::set_var("GRAD_LEASE_SECONDS", "45");
    std::env::set_var("GRAD_POLL_INTERVAL_S", "0.1");
    std::env::set_var("EVAL_CONCURRENCY", "2");
    std::env::set_var("AUTH_MODE", "api_key");
    std::env::set_var("BILLING_MODE", "noop");
    std::env::set_var("GRAD_WORKER_AUTH", "static");
    std::env::set_var("GRAD_INFERENCE_BASE_URL", &inference);
    std::env::set_var("GRAD_JUDGE_BASE_URL", &inference);
    std::env::set_var("GRAD_SERVER_URL", &root);
    std::env::set_var("TRAINER_API_KEY", &worker_key);
    std::env::set_var("ADMIN_API_KEY_HASH", hex::encode(Sha256::digest(&key)));
    let config = Config::local_from_env(url.clone())
        .unwrap()
        .with_dev_models(true)
        .with_worker(false)
        .with_storage_dir(directory.path().to_owned());
    let server = tokio::spawn(serve_on(listener, config));
    let api = Api {
        base: format!("{root}/v1"),
        token: key,
        http: Client::new(),
    };
    check(api.post("/datasets", &json!({"name":"quiz"})), 201).await;
    check(api.post("/datasets/quiz/records",&json!({"records":[
        {"id":"q1","prompt":"What is two?","completion":"2","expected_output":"2"},
        {"id":"q2","prompt":"What is six times seven?","completion":"42","expected_output":"42"}
    ]})),200).await;
    env_eval(&api, &url).await;
    let store = Store::connect(&url)
        .await
        .unwrap()
        .with_blob_dir(directory.path().to_owned());
    let worker = Api {
        base: api.base.clone(),
        token: worker_key,
        http: api.http.clone(),
    };
    cancelled_labels(&api, &store, &worker).await;
    // A worker can lose its claim acknowledgement while two jobs are queued.
    // Both concurrent retries must recover the first lease and leave the other
    // evaluation available for the next worker.
    let mut ids = Vec::new();
    for name in ["claim-one", "claim-two"] {
        let job = check(
            api.post(
                "/evals",
                &json!({"name":name,"models":["test/tiny-qwen3"],"dataset":"quiz"}),
            ),
            202,
        )
        .await;
        ids.push(job["id"].as_str().unwrap().to_owned());
    }
    let claim = || store.claim_eval("worker-a", "grant", 60);
    let (a, b) = tokio::join!(claim(), claim());
    let a = a.unwrap().unwrap();
    let b = b.unwrap().unwrap();
    assert_eq!(a["id"], b["id"]);
    assert_eq!(a["attempt"], 1);
    assert_eq!(b["attempt"], 1);
    let other = store
        .claim_eval("worker-b", "grant", 60)
        .await
        .unwrap()
        .unwrap();
    assert_ne!(other["id"], a["id"]);
    for id in ids {
        check(api.post(&format!("/evals/{id}/cancel"), &json!({})), 200).await;
    }
    #[cfg(unix)]
    shutdown_handoff(&api, &store).await;
    let partial = legacy_worker(&api, &worker, &store, &url).await;
    let evaluator = grad_server::evals::start(store.clone());
    api.wait(&partial, "completed").await;
    let page = api.get(&format!("/evals/{partial}/outputs")).await;
    assert_eq!(page["data"][0]["output"], "stored");
    assert_eq!(page["data"][1]["task_id"], "q2");
    assert_eq!(page["data"][1]["output"], "42");
    retry_generation(&api, &calls).await;
    capacity_wait(&api, &url, "cold-pool", "completed").await;
    assert_eq!(calls.capacity.load(Ordering::SeqCst), 6);
    rate_limit_handoff(&api, &url, &store, &calls, "embedded-cooldown").await;
    score_dataset(&api).await;
    inference_eval(&api).await;
    assert_eq!(calls.max.swap(0, Ordering::SeqCst), 2);
    evaluator.drain().await;

    // A final probe can succeed, confirm the pool is still cold, or hit an
    // unrelated gateway outage. Only the outage should cost another lease.
    std::env::set_var("GRAD_EVAL_CAPACITY_WAIT_SECONDS", "2");
    let evaluator = grad_server::evals::start(store.clone());
    capacity_wait(&api, &url, "warm-probe", "completed").await;
    assert_eq!(calls.warm_probe.load(Ordering::SeqCst), 2);
    capacity_wait(&api, &url, "cold-probe", "failed").await;
    assert_eq!(calls.cold_probe.load(Ordering::SeqCst), 2);
    capacity_wait(&api, &url, "transient-probe", "completed").await;
    assert_eq!(calls.transient_probe.load(Ordering::SeqCst), 3);
    capacity_wait(&api, &url, "slow-body", "completed").await;
    assert_eq!(calls.slow_body.load(Ordering::SeqCst), 2);
    rate_limit_handoff(&api, &url, &store, &calls, "backoff-cooldown").await;
    std::env::set_var("GRAD_JUDGE_BASE_URL", inference.replace("/v1", "/judge"));
    rate_limit_handoff(&api, &url, &store, &calls, "judged-cooldown").await;
    assert_eq!(calls.cooldown_judge.load(Ordering::SeqCst), 2);
    std::env::set_var("GRAD_JUDGE_BASE_URL", &inference);
    evaluator.drain().await;

    std::env::set_var("GRAD_EVAL_CAPACITY_WAIT_SECONDS", "0");
    let remote = tokio::spawn(async {
        grad_server::evals::remote_worker(std::future::pending())
            .await
            .unwrap();
    });
    inference_eval(&api).await;
    assert_eq!(calls.max.load(Ordering::SeqCst), 2);
    capacity_wait(&api, &url, "transient-rate-limit", "completed").await;
    assert_eq!(calls.rate_limited.load(Ordering::SeqCst), 3);
    rate_limit_handoff(&api, &url, &store, &calls, "remote-cooldown").await;
    capacity_wait(&api, &url, "blocked-pool", "failed").await;
    retry_judge_and_bill(&api, &calls).await;
    judge_environment(&api).await;
    label_training(&api, &store, &worker).await;
    remote.abort();
    server.abort();
    mock.abort();
}

// Stop the actual worker while its first model request is in flight. Its
// replacement must skip that output and resume without waiting for lease expiry.
#[cfg(unix)]
async fn shutdown_handoff(api: &Api, store: &Store) {
    use rustix::process::{kill_process, Pid, Signal};
    use tokio::{process::Command, sync::Notify, time::timeout};

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let started = Arc::new(Notify::new());
    let signal = started.clone();
    let judgments = Arc::new(AtomicUsize::new(0));
    let judged = judgments.clone();
    let app = Router::new().route(
        "/v1/chat/completions",
        post(move |Json(body): Json<Value>| async move {
            let answer = if body["max_tokens"] == 256 {
                judged.fetch_add(1, Ordering::SeqCst);
                r#"{"score":0.8}"#
            } else {
                signal.notify_one();
                tokio::time::sleep(Duration::from_millis(250)).await;
                "42"
            };
            Json(json!({"choices":[{"message":{"content":answer}}],
            "usage":{"prompt_tokens":12,"completion_tokens":2}}))
        }),
    );
    let mock = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let job = check(
        api.post(
            "/evals",
            &json!({
                "name":"handoff","dataset":"quiz","models":["test/tiny-qwen3"],"samples":3,
                "rubric":[{"kind":"judge","name":"quality","model":"test/tiny-qwen3"}]
            }),
        ),
        202,
    )
    .await;
    let id = job["id"].as_str().unwrap();
    // Go beyond the normal attempt limit. Planned restarts must not exhaust it.
    for expected in 1..=4 {
        let mut process = Command::new(env!("CARGO_BIN_EXE_grad-server"))
            .args(["worker", "--kinds", "eval"])
            .env("GRAD_INFERENCE_BASE_URL", &url)
            .env("GRAD_JUDGE_BASE_URL", &url)
            .env("EVAL_CONCURRENCY", "1")
            .env("GRAD_LEASE_SECONDS", "180")
            .kill_on_drop(true)
            .spawn()
            .unwrap();
        timeout(Duration::from_secs(10), started.notified())
            .await
            .unwrap();
        kill_process(
            Pid::from_raw(process.id().unwrap() as i32).unwrap(),
            Signal::TERM,
        )
        .unwrap();
        let status = timeout(Duration::from_secs(10), process.wait())
            .await
            .unwrap()
            .unwrap();
        assert!(status.success(), "{status}");
        let handed_back = api.get(&format!("/evals/{id}")).await;
        assert_eq!(handed_back["status"], "queued", "{handed_back}");
        assert_eq!(handed_back["progress"]["generated"], expected);
        assert_eq!(judgments.load(Ordering::SeqCst), expected);
    }
    mock.abort();
    let replacement = grad_server::evals::start(store.clone());
    let result = api.wait(id, "completed").await;
    assert_eq!(result["progress"]["generated"], 6);
    assert_eq!(result["summary"][0]["overall"], 0.8);
    replacement.drain().await;
}

async fn env_eval(api: &Api, url: &str) {
    let body = json!({"name":"agent-test","dataset":"quiz","models":["base","candidate"],
        "env":{"name":"arithmetic","max_turns":2,"thinking":"off","preserve_thinking":false},"baseline":"base","gate":{"max_drop":0.1,"rule":"delta"},
        "rubric":[{"kind":"code","name":"correct"}]});
    let plan = check(api.post("/evals/plan", &body), 200).await;
    assert_eq!(plan["estimated_tasks"], 2);
    assert_eq!(plan["estimated_model_calls"], 0);
    let created = check(
        api.post("/evals", &body)
            .header("Idempotency-Key", "example"),
        202,
    )
    .await;
    let again = check(
        api.post("/evals", &body)
            .header("Idempotency-Key", "example"),
        202,
    )
    .await;
    assert_eq!(created["id"], again["id"]);
    assert_eq!(created["env"]["thinking"], "off");
    assert_eq!(created["env"]["preserve_thinking"], false);
    for (field, bad) in [
        ("thinking", json!("high")),
        ("preserve_thinking", json!("false")),
    ] {
        let mut invalid = body.clone();
        invalid["env"][field] = bad;
        check(api.post("/evals/plan", &invalid), 422).await;
    }
    let id = created["id"].as_str().unwrap();
    assert_eq!(created["status"], "awaiting_outputs");
    let complete = format!("/evals/{id}/complete");
    check(api.post(&complete, &json!({})), 409).await;
    let mut rows = Vec::new();
    for model in ["base", "candidate"] {
        for index in 0..2 {
            rows.push(json!({"model":model,"task_index":index,"task_id":format!("q{}",index+1),"sample_index":0,
                "record":{"prompt":"Question"},"input":[],"output":"Answer","scores":{"correct":if model=="base"{1}else{0}},
                "trajectory":{"messages":[],"turns":2,"finish_reason":"stop"}}));
        }
    }
    let path = format!("/evals/{id}/outputs");
    // Older clients cannot silently mix unconfirmed outputs into a pinned eval.
    check(api.post(&path, &json!({"outputs":rows})), 422).await;
    for row in &mut rows {
        row["thinking"] = json!("off");
        row["preserve_thinking"] = json!(false);
    }
    rows[3]["thinking"] = json!("on");
    check(api.post(&path, &json!({"outputs":rows})), 422).await;
    rows[3]["thinking"] = json!("off");
    for expected in [4, 0] {
        let posted = check(api.post(&path, &json!({"outputs":rows})), 200).await;
        assert_eq!(posted["accepted"], expected);
        assert_eq!(posted["generated"], 4);
    }
    let page = api.get(&format!("{path}?limit=2&fields=key")).await;
    assert_eq!(page["data"].as_array().unwrap().len(), 2);
    assert!(page["data"][0].get("record").is_none());
    let next = api
        .get(&format!(
            "{path}?cursor={}",
            page["next_cursor"].as_str().unwrap()
        ))
        .await;
    assert_eq!(next["data"][0]["score"], 1.0);
    let final_row = check(api.post(&complete, &json!({})), 200).await;
    assert_eq!(final_row["status"], "completed");
    assert_eq!(final_row["gate"]["regressed"], json!(["candidate"]));
    assert_eq!(final_row["summary"][0]["mean_turns"], 2.0);
    let results = api.get(&format!("/evals/{id}/results?model=base")).await;
    assert_eq!(results["data"][0]["passed"], true);
    let failures = api.get(&format!("/evals/{id}/failures")).await;
    assert_eq!(failures["data"].as_array().unwrap().len(), 2);
    let mut defaults = body.clone();
    defaults["env"] = json!({"name":"arithmetic","max_turns":2});
    let mut unconfirmed = rows.clone();
    for row in &mut unconfirmed {
        row.as_object_mut().unwrap().remove("thinking");
        row.as_object_mut().unwrap().remove("preserve_thinking");
    }
    let old = check(api.post("/evals", &defaults), 202).await;
    let legacy = old["id"].as_str().unwrap();
    let path = format!("/evals/{legacy}/outputs");
    check(api.post(&path, &json!({"outputs":&unconfirmed[..1]})), 200).await;
    // A newer client finishing the remaining outputs cannot verify the first.
    check(api.post(&path, &json!({"outputs":&rows[1..]})), 200).await;
    let completed = check(
        api.post(&format!("/evals/{legacy}/complete"), &json!({})),
        200,
    )
    .await;
    assert!(completed["env"].get("thinking").is_none());
    assert!(completed["env"].get("preserve_thinking").is_none());

    // Simulate a pre-validation raw client. Let it finish, but never
    // compare a new run against a protocol we cannot interpret.
    let malformed = check(api.post("/evals", &defaults), 202).await;
    let old_id = malformed["id"].as_str().unwrap();
    let (db, conn) = tokio_postgres::connect(url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    db.execute(
        "UPDATE grad_evals SET env = env || $2::jsonb WHERE id = $1",
        &[
            &old_id,
            &json!({"thinking":"high","preserve_thinking":true}),
        ],
    )
    .await
    .unwrap();
    check(
        api.post(
            &format!("/evals/{old_id}/outputs"),
            &json!({"outputs":unconfirmed}),
        ),
        200,
    )
    .await;
    check(
        api.post(&format!("/evals/{old_id}/complete"), &json!({})),
        200,
    )
    .await;
    let mut compare = defaults.clone();
    compare.as_object_mut().unwrap().remove("baseline");
    compare["baseline_eval"] = json!({"id":legacy,"model":"base"});
    check(api.post("/evals/plan", &compare), 200).await;
    compare["baseline_eval"]["id"] = json!(old_id);
    for pinned in [false, true] {
        if pinned {
            compare["env"]["thinking"] = json!("auto");
        }
        let error = check(api.post("/evals/plan", &compare), 422).await;
        assert_eq!(error["code"], "baseline_mismatch");
    }

    defaults["env"]["thinking"] = json!("auto");
    let fresh = check(api.post("/evals", &defaults), 202).await;
    assert_eq!(fresh["env"]["thinking"], "auto");
    assert_eq!(fresh["env"]["preserve_thinking"], false);
    let path = format!("/evals/{}/outputs", fresh["id"].as_str().unwrap());
    check(api.post(&path, &json!({"outputs":unconfirmed})), 422).await;
    unconfirmed[0]["thinking"] = json!("auto");
    check(api.post(&path, &json!({"outputs":&unconfirmed[..1]})), 422).await;
    unconfirmed[0]["preserve_thinking"] = json!(false);
    check(api.post(&path, &json!({"outputs":&unconfirmed[..1]})), 200).await;

    defaults.as_object_mut().unwrap().remove("baseline");
    defaults["baseline_eval"] = json!({"id":legacy,"model":"base"});
    check(api.post("/evals/plan", &defaults), 422).await;
    defaults["env"]["thinking"] = json!("off");
    check(api.post("/evals/plan", &defaults), 422).await;
    defaults["baseline_eval"]["id"] = json!(id);
    check(api.post("/evals/plan", &defaults), 200).await;
    // Expiry detaches the old input. A replacement can reuse its name and version.
    db.execute("UPDATE grad_evals SET dataset_id=NULL WHERE id=$1", &[&id])
        .await
        .unwrap();
    let error = check(api.post("/evals/plan", &defaults), 422).await;
    assert_eq!(error["code"], "baseline_mismatch");
    assert_eq!(
        api.get(&format!("/evals/{id}")).await["status"],
        "completed"
    );
    let second = check(api.post("/evals", &body), 202).await;
    let cancel = format!("/evals/{}/cancel", second["id"].as_str().unwrap());
    for _ in 0..2 {
        assert_eq!(
            check(api.post(&cancel, &json!({})), 200).await["status"],
            "cancelled"
        );
    }
}

// A pre-upgrade worker reads model_targets[model].inference_model. Its
// validator-only output is durable progress even without any usage tokens.
async fn legacy_worker(api: &Api, worker: &Api, store: &Store, url: &str) -> String {
    // The fold records q1 then q2, while ingestion saw q2 then q1. A worker
    // rebuilding from ingest parts would skip q2 and generate q1 twice.
    check(api.post("/datasets/legacy/records", &json!({"records":[
        {"id":"q2","prompt":"What is six times seven?","completion":"42","expected_output":"42"},
        {"id":"q1","prompt":"What is two?","completion":"2","expected_output":"2"}
    ]})), 200).await;
    let model = "test/tiny-qwen3";
    let created = check(
        api.post(
            "/evals",
            &json!({
                "name":"legacy", "dataset":"legacy", "models":[model],
                "rubric":[{"kind":"validator","validator":"exact_match","name":"correct"}]
            }),
        ),
        202,
    )
    .await;
    let id = created["id"].as_str().unwrap();
    let (db, conn) = tokio_postgres::connect(url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    let ws = created["workspace_id"].as_str().unwrap();
    let snapshot = store.dataset_plan(ws, "quiz", 1).await.unwrap();
    let file = &snapshot["base"][0];
    db.execute(
        "WITH fold AS (
            INSERT INTO grad_dataset_folds(id,dataset_id,kind,version,bucket_bits,rows,records,bytes,created_at)
            SELECT 'quiz-base',id,'base',1,0,2,2,$1,now() FROM grad_datasets WHERE name='legacy' RETURNING id
        ) INSERT INTO grad_dataset_fold_files(fold_id,bucket,ordinal,key,rows,records,bytes)
          SELECT id,0,0,$2,2,2,$1 FROM fold",
        &[&file["bytes"].as_i64().unwrap(), &file["key"].as_str().unwrap()],
    ).await.unwrap();
    db.batch_execute(
        "UPDATE grad_dataset_versions SET base_fold='quiz-base'
         WHERE dataset_id=(SELECT id FROM grad_datasets WHERE name='legacy') AND version=1",
    )
    .await
    .unwrap();
    let claim = check(worker.post("/trainer-jobs/claim", &json!({
        "worker_id":"legacy", "kinds":["eval"], "capabilities":["dataset_provider_snapshots"]
    })), 200).await;
    let job = &claim["job"];
    assert_eq!(job["id"], id);
    assert_eq!(
        job["eval"]["model_targets"][model],
        json!({"inference_model":model})
    );
    let outputs = json!({
        "worker_id":"legacy", "attempt":job["attempt"], "outputs":[{
            "model":model, "task_index":0, "task_id":"q1", "sample_index":0,
            "record":{"id":"q1"}, "input":[], "output":"stored", "scores":{"correct":0}
        }]
    });
    let accepted = check(
        worker.post(&format!("/trainer-jobs/{id}/outputs"), &outputs),
        200,
    )
    .await;
    assert_eq!(accepted["accepted"], 1);
    let stopped = check(worker.post(&format!("/trainer-jobs/{id}/complete"), &json!({
        "worker_id":"legacy", "attempt":job["attempt"], "status":"abandoned", "reason":"compute_reclaimed",
        "retry_after_seconds":180
    })), 200).await;
    assert_eq!(stopped["status"], "queued");
    let row = db
        .query_one(
            "SELECT preemptions,failed_attempts,(payload->>'eval_retry_at')::timestamptz>now()
            FROM grad_jobs WHERE id=$1",
            &[&id],
        )
        .await
        .unwrap();
    assert_eq!(row.get::<_, i32>(0), 0);
    assert_eq!(row.get::<_, i32>(1), 0);
    assert!(row.get::<_, bool>(2));
    assert!(store.claim_eval("peer", "key", 60).await.unwrap().is_none());
    db.execute(
        "UPDATE grad_jobs SET payload=payload-'eval_retry_at' WHERE id=$1",
        &[&id],
    )
    .await
    .unwrap();
    id.into()
}

async fn capacity_job(api: &Api, name: &str, samples: usize) -> String {
    check(
        api.post(
            &format!("/datasets/{name}/records"),
            &json!({"records":[
                {"id":"task","prompt":name,"completion":"42"}
            ]}),
        ),
        200,
    )
    .await;
    let rubric = if name == "judged-cooldown" {
        json!([{"kind":"judge","name":"quality","model":"test/tiny-qwen3"}])
    } else {
        json!([{"kind":"validator","validator":"exact_match","name":"correct"}])
    };
    let job = check(
        api.post(
            "/evals",
            &json!({
                "name":name,"dataset":name,"models":["test/tiny-qwen3"],"samples":samples,
                "rubric":rubric
            }),
        ),
        202,
    )
    .await;
    job["id"].as_str().unwrap().to_owned()
}

async fn rate_limit_handoff(api: &Api, url: &str, store: &Store, calls: &Calls, name: &str) {
    calls.cooldown.store(0, Ordering::SeqCst);
    let id = capacity_job(api, name, 2).await;
    let (db, conn) = tokio_postgres::connect(url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    tokio::time::timeout(Duration::from_secs(15), async {
        loop {
            let deferred: bool = db.query_one(
                "SELECT status='queued' AND failed_attempts=1 AND last_error LIKE '%rate limited%'
                 AND coalesce((payload->>'eval_retry_at')::timestamptz > now()+interval '165s', false)
                 FROM grad_jobs WHERE id=$1", &[&id],
            ).await.unwrap().get(0);
            if deferred {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }).await.expect("worker did not defer the rate-limited evaluation");
    let waiting = api.get(&format!("/evals/{id}")).await;
    assert_eq!(waiting["waiting_reason"], "rate_limited");
    let saved = usize::from(name != "backoff-cooldown");
    assert_eq!(calls.cooldown.load(Ordering::SeqCst), 2);
    assert_eq!(waiting["progress"]["generated"], saved);
    let snapshot = store.metrics_snapshot(false).await.unwrap();
    let evals = &snapshot.kinds["eval"];
    assert_eq!(evals.jobs["rate_limited"], 1);
    // Cancelled leases from the claim test can still occupy their workers.
    // The deferred job adds no demand beyond those active leases.
    assert_eq!(evals.open, evals.workers);
    assert!(!evals.jobs.contains_key("queued"));
    assert_eq!(evals.oldest_seconds, None);
    assert!(store.claim_eval("peer", "key", 60).await.unwrap().is_none());
    // Simulate expiry without waiting three minutes for the endpoint.
    db.execute(
        "UPDATE grad_jobs SET payload=jsonb_set(payload,'{eval_retry_at}',to_jsonb(now()-interval '1s')) WHERE id=$1",
        &[&id],
    ).await.unwrap();
    let done = api.wait(&id, "completed").await;
    assert!(done["waiting_reason"].is_null());
    assert_eq!(done["progress"]["generated"], 2);
    assert_eq!(calls.cooldown.load(Ordering::SeqCst), 4 - saved);
    let cleared: bool = db
        .query_one(
            "SELECT attempt=2 AND NOT (payload ? 'eval_retry_at') FROM grad_jobs WHERE id=$1",
            &[&id],
        )
        .await
        .unwrap()
        .get(0);
    assert!(cleared);
}

async fn capacity_wait(api: &Api, url: &str, name: &str, status: &str) {
    let id = capacity_job(api, name, 1).await;
    let result = api.wait(&id, status).await;
    let (db, conn) = tokio_postgres::connect(url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    let row = db
        .query_one(
            "SELECT attempt,failed_attempts FROM grad_jobs WHERE id=$1",
            &[&id],
        )
        .await
        .unwrap();
    let failures = i32::from(name == "transient-probe");
    assert_eq!(row.get::<_, i32>(0), 1 + failures);
    assert_eq!(row.get::<_, i32>(1), failures);
    if status == "failed" {
        assert!(
            result["error"].as_str().unwrap().starts_with(&format!(
                "capacity_unavailable for {} s",
                if name == "cold-probe" { 2 } else { 0 }
            )),
            "{result}"
        );
        assert_eq!(result["progress"]["generated"], 0);
    } else {
        assert_eq!(result["progress"]["generated"], 1);
        assert!(result["error"].is_null());
    }
}

async fn retry_generation(api: &Api, calls: &Calls) {
    check(
        api.post(
            "/datasets/resilience/records",
            &json!({"records":[
                {"id":"r1","prompt":"stable-cell","completion":"42"},
                {"id":"r2","prompt":"retry-cell","completion":"wrong"}
            ]}),
        ),
        200,
    )
    .await;
    let job = check(
        api.post(
            "/evals",
            &json!({
                "name":"generation-retry","dataset":"resilience","models":["test/tiny-qwen3"],
                "rubric":[{"kind":"validator","validator":"exact_match","name":"correct"}]
            }),
        ),
        202,
    )
    .await;
    let id = job["id"].as_str().unwrap();
    let result = api.wait(id, "completed").await;
    assert_eq!(result["summary"][0]["overall"], 0.5);
    assert_eq!(calls.generation.load(Ordering::SeqCst), 4);
    assert_eq!(calls.stable.load(Ordering::SeqCst), 1);
    let page = api.get(&format!("/evals/{id}/outputs")).await;
    for output in page["data"].as_array().unwrap() {
        assert!(output["error"].is_null());
        assert_eq!(output["output"], "42");
    }
}

async fn retry_judge_and_bill(api: &Api, calls: &Calls) {
    let job = check(
        api.post(
            "/datasets/resilience/score",
            &json!({"rubric":[
                {"kind":"validator","validator":"exact_match","name":"correct"},
                {"kind":"judge","name":"quality","model":"test/tiny-qwen3"}
            ]}),
        ),
        202,
    )
    .await;
    let id = job["id"].as_str().unwrap();
    let result = api.wait(id, "completed").await;
    assert_eq!(calls.judge.load(Ordering::SeqCst), 4);
    assert_eq!(calls.stable.load(Ordering::SeqCst), 2);
    let page = api.get(&format!("/evals/{id}/outputs")).await;
    for output in page["data"].as_array().unwrap() {
        assert_eq!(output["usage"]["prompt_tokens"], 14);
        assert_eq!(output["usage"]["completion_tokens"], 0);
        // No explicit expected_output, so the completion is never its own reference.
        assert_eq!(output["scores"]["correct"].as_f64(), Some(0.));
        assert_eq!(output["scores"]["quality"], 0.8);
        assert!(output["error"].is_null());
    }
    let usage = api.get(&format!("/usage?eval_id={id}")).await;
    let entries = usage["data"].as_array().unwrap();
    assert_eq!(
        entries
            .iter()
            .map(|r| r["tokens"].as_u64().unwrap())
            .sum::<u64>(),
        28
    );
    let paid = entries
        .iter()
        .map(|r| r["cost_usd"].as_f64().unwrap())
        .sum::<f64>();
    assert!(paid > 0.);
    assert_eq!(
        (paid * 1e6).round() / 1e6,
        result["total_cost_usd"].as_f64().unwrap()
    );
}

async fn score_dataset(api: &Api) {
    let request = json!({"rubric":[
        {"kind":"validator","validator":"math_equivalence","name":"math"},
        {"kind":"regex","pattern":"^[0-9]+$","name":"numeric"},
        {"kind":"code","name":"checked"}
    ]});
    let job = check(api.post("/datasets/quiz/score", &request), 202).await;
    let id = job["id"].as_str().unwrap();
    api.wait(id, "awaiting_scores").await;
    let page = api
        .get(&format!("/evals/{id}/outputs?missing_scorer=checked"))
        .await;
    let outputs = page["data"].as_array().unwrap();
    assert_eq!(outputs.len(), 2);
    for row in outputs {
        assert_eq!(row["scores"]["math"].as_f64(), Some(1.));
        assert_eq!(row["scores"]["numeric"].as_f64(), Some(1.));
    }
    for (index, row) in outputs.iter().enumerate() {
        let score = json!({"scores":[{"output_id":row["id"],"scorer":"checked","score":0.5}]});
        let response = check(api.post(&format!("/evals/{id}/scores"), &score), 200).await;
        assert_eq!(response["pending_local_scores"], 1 - index);
    }
    let final_row = api.wait(id, "completed").await;
    assert_eq!(final_row["scored_dataset_version"], 2);
    let rows = api.get("/datasets/quiz/records").await;
    assert_eq!(rows["data"][0]["scores"]["checked"], 0.5);
    assert_eq!(rows["data"].as_array().unwrap().len(), 2);
}

async fn inference_eval(api: &Api) {
    let body = json!({"name":"compare","dataset":"quiz","models":["test/tiny-qwen3"],"samples":2,
        "rubric":[{"kind":"validator","validator":"exact_match","name":"correct"},
        {"kind":"judge","name":"quality","model":"test/tiny-qwen3"}]});
    let plan = check(api.post("/evals/plan", &body), 200).await;
    assert_eq!(plan["estimated_judge_calls"], 4);
    let job = check(api.post("/evals", &body), 202).await;
    let id = job["id"].as_str().unwrap();
    let row = api.wait(id, "completed").await;
    assert_eq!(row["progress"]["generated"], 4);
    let summary = &row["summary"][0];
    assert_eq!(summary["overall"], 0.65);
    assert_eq!(summary["pass_at_k"]["pass@2"], 0.5);
    assert!(row["total_cost_usd"].as_f64().unwrap() > 0.);
}

async fn judge_environment(api: &Api) {
    let body = json!({"name":"trajectory","dataset":"quiz","limit":1,"models":["policy"],
        "env":{"name":"arithmetic","max_turns":3},"rubric":[{"kind":"judge","name":"quality","model":"test/tiny-qwen3"}]});
    let created = check(api.post("/evals", &body), 202).await;
    let id = created["id"].as_str().unwrap();
    let path = format!("/evals/{id}/outputs");
    check(api.post(&path, &Value::Null), 422).await;
    let trajectory = json!({"turns":2,"finish_reason":"stop","messages":[{"role":"user","content":"x".repeat(20000)}]});
    let batch = json!({"outputs":[{"task_id":"q1","task_index":0,"model":"policy","sample_index":0,
        "record":{"id":"q1"},"input":[],"output":"Answer","trajectory":trajectory}]});
    check(api.post(&path, &batch), 200).await;
    let page = api.get(&path).await;
    let url = page["data"][0]["trajectory_url"].as_str().unwrap();
    let fetched = check(api.http.get(url), 200).await;
    assert_eq!(fetched, trajectory);
    check(api.post(&format!("/evals/{id}/complete"), &json!({})), 200).await;
    let row = api.wait(id, "completed").await;
    assert_eq!(row["summary"][0]["overall"], 0.8);
    assert!(row["total_cost_usd"].as_f64().unwrap() > 0.);
}

fn distill() -> Value {
    json!({"name":"distill","dataset":"quiz","split":{"eval_fraction":0},
        "recipe":{"kind":"distill","model":"test/tiny-qwen3","teacher":"test/tiny-qwen3-teacher",
        "rollout":{"kind":"off_policy","max_new_tokens":16}}})
}

async fn train_claim(worker: &Api) -> Value {
    check(
        worker.post(
            "/trainer-jobs/claim",
            &json!({"worker_id":"train","kinds":["train"]}),
        ),
        200,
    )
    .await["job"]
        .clone()
}

async fn cancelled_labels(api: &Api, store: &Store, worker: &Api) {
    let run = check(api.post("/runs", &distill()), 202).await;
    let id = run["id"].as_str().unwrap();
    let label = run["resolved_config"]["label_eval_id"].as_str().unwrap();
    assert!(train_claim(worker).await.is_null());
    assert!(store.claim_run("embedded").await.unwrap().is_none());
    check(api.post(&format!("/evals/{label}/cancel"), &json!({})), 200).await;
    assert_eq!(api.get(&format!("/runs/{id}")).await["status"], "cancelled");
    let run = check(api.post("/runs", &distill()), 202).await;
    let id = run["id"].as_str().unwrap();
    let label = run["resolved_config"]["label_eval_id"].as_str().unwrap();
    check(api.post(&format!("/runs/{id}/cancel"), &json!({})), 200).await;
    assert_eq!(
        api.get(&format!("/evals/{label}")).await["status"],
        "cancelled"
    );
}

async fn label_training(api: &Api, store: &Store, worker: &Api) {
    let plan = check(api.post("/runs/plan", &distill()), 200).await;
    assert_eq!(plan["labeling"]["estimated_model_calls"], 2);
    assert_eq!(
        plan["labeling"]["estimated_cost_usd"],
        plan["cost_breakdown"]["eval_usd"]
    );
    assert!(plan["resolved_config"]["label_eval_id"].is_null());
    let create = || {
        api.post("/runs", &distill())
            .header("Idempotency-Key", "distill")
    };
    let run = check(create(), 202).await;
    let label = run["resolved_config"]["label_eval_id"].as_str().unwrap();
    assert_eq!(
        check(create(), 202).await["resolved_config"]["label_eval_id"],
        label
    );
    api.wait(label, "completed").await;
    let claim = store.claim_run("embedded").await.unwrap().unwrap();
    assert_eq!(claim.id, run["id"]);
    assert_eq!(claim.records.len(), 2);
    assert_eq!(claim.records[0]["messages"][1]["content"], "42");
    assert_eq!(
        claim.records[0]["metadata"]["model"],
        "test/tiny-qwen3-teacher"
    );
    let body = json!({"name":"router","dataset":"quiz","split":{"eval_fraction":0},
        "recipe":{"kind":"router","model":"test/tiny-qwen3",
         "models":["test/tiny-qwen3","test/tiny-qwen3-teacher"],
         "rubric":[{"kind":"validator","name":"correct","validator":"exact_match"}]}});
    let plan = check(api.post("/runs/plan", &body), 200).await;
    assert_eq!(plan["labeling"]["estimated_model_calls"], 4);
    assert_eq!(plan["router_summary"]["complete_groups"], 2);
    assert_eq!(plan["resolved_config"]["recipe_params"]["rubric"], "rubric");
    let run = check(api.post("/runs", &body), 202).await;
    let label = run["resolved_config"]["label_eval_id"].as_str().unwrap();
    api.wait(label, "completed").await;
    let claim = train_claim(worker).await;
    assert_eq!(claim["id"], run["id"]);
    assert_eq!(claim["dataset"]["record_count"], 4);
    let path = claim["dataset"]["download_url"]
        .as_str()
        .unwrap()
        .strip_prefix("/v1")
        .unwrap();
    let plan = worker.get(path).await;
    assert_eq!(plan["record_count"], 4);
    let bytes = api
        .http
        .get(plan["base"][0]["url"].as_str().unwrap())
        .send()
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let labels = grad_store::decode_segment(bytes.to_vec()).await.unwrap();
    assert_eq!(labels.len(), 4);
    assert_eq!(labels[0]["group_id"], labels[1]["group_id"]);
    assert_ne!(labels[0]["group_id"], labels[2]["group_id"]);
    assert_eq!(labels[0]["scores"]["rubric"].as_f64(), Some(0.));
    assert_eq!(labels[2]["scores"]["rubric"].as_f64(), Some(1.));
    assert!(labels[0]["metrics"]["cost_usd"].as_f64().unwrap() > 0.);
}
