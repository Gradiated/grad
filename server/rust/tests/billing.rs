//! Exercise Cloud billing against a local service fixture and a disposable
//! PostgreSQL schema. No external credentials or network calls are used.
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use grad_server::{migrate, serve_on, Config};
use reqwest::{Client, RequestBuilder};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use tokio::net::TcpListener;
use uuid::Uuid;

#[derive(Default)]
struct Fixture {
    allowed: AtomicBool,
    checks: Mutex<Vec<Value>>,
    events: Mutex<Vec<Value>>,
}

// The private token endpoint: one token per channel scope, named after it.
async fn token(form: String) -> Json<Value> {
    let scope = form
        .split('&')
        .find_map(|pair| pair.strip_prefix("scope="))
        .unwrap();
    Json(json!({"access_token":format!("grada_{scope}"),"token_type":"Bearer"}))
}

async fn check(
    State(fixture): State<Arc<Fixture>>,
    headers: HeaderMap,
    Json(input): Json<Value>,
) -> Json<Value> {
    assert_eq!(headers["authorization"], "Bearer grada_billing%3Acheck");
    fixture.checks.lock().unwrap().push(input);
    Json(json!({"allowed":fixture.allowed.load(Ordering::SeqCst)}))
}

async fn ingest(
    State(fixture): State<Arc<Fixture>>,
    Json(input): Json<Value>,
) -> (StatusCode, Json<Value>) {
    let events = input["events"].as_array().unwrap();
    if let Some(bad) = events.iter().find(|r| r["subject_id"] == "bad") {
        return (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({"event_id":bad["event_id"],"code":"invalid_price"})),
        );
    }
    fixture
        .events
        .lock()
        .unwrap()
        .extend(events.iter().cloned());
    (StatusCode::OK, Json(json!({})))
}

async fn response(request: RequestBuilder, expected: u16) -> Value {
    let response = request.send().await.unwrap();
    let code = response.status().as_u16();
    let data: Value = response.json().await.unwrap();
    assert_eq!(code, expected, "{data}");
    data
}
fn synthetic() -> String {
    Uuid::new_v4().simple().to_string()
}

#[tokio::test]
async fn price_check_usage_and_heartbeat() {
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
    grad_test_stack::enable_test_metrics();
    let (db, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    let schema = format!("grad_billing_test_{}", synthetic());
    db.batch_execute(&format!("CREATE SCHEMA {schema}"))
        .await
        .unwrap();
    let delim = if url.contains('?') { '&' } else { '?' };
    let isolated = format!("{url}{delim}options=-csearch_path%3D{schema}");
    let result = tokio::spawn(exercise(isolated)).await;
    db.batch_execute(&format!("DROP SCHEMA {schema} CASCADE"))
        .await
        .unwrap();
    result.unwrap();
}

async fn exercise(url: String) {
    migrate(&url).await.unwrap();
    let (db, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    db.batch_execute("INSERT INTO grad_usage (workspace_id,kind,idempotency_key,ref_id,attempt,tokens,tokens_from,tokens_through,cost_usd,
          price_version,created_at,amount_nano_usd,billed_by)
          SELECT 'local','run',id,id,1,1,0,1,0.000001,'fixture-0',now(),1000,CASE WHEN id='third' THEN 'gateway' ELSE 'grad' END
          FROM unnest(ARRAY['ok','bad','third']) id").await.unwrap();
    // A requeued event can have a newer transaction ID and an older creation time.
    db.batch_execute(
        "UPDATE grad_usage SET created_at=now()-interval '2 hours',
        txid=pg_current_xact_id() WHERE ref_id='bad'",
    )
    .await
    .unwrap();
    let store = grad_store::Store::connect_lazy(&url).unwrap();
    let backlog = store.usage_backlog().await.unwrap();
    assert!(backlog.complete());
    assert_eq!(backlog.pending, 2);
    assert!(backlog.oldest_seconds >= 7200.);
    let temp = tempfile::tempdir().unwrap();
    let fixture = Arc::new(Fixture::default());
    let endpoint = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let billing_url = format!("http://{}", endpoint.local_addr().unwrap());
    let routes=Router::new().route("/token",post(token)).route("/check",post(check)).route("/usage-events",post(ingest)).route("/prices",get(||async{
        Json(json!({"price_version":"fixture-1","skus":[{"sku":"train:test/tiny-qwen3","price_nano_usd_per_mtok":1250000000}]}))
    })).with_state(Arc::clone(&fixture));
    let mock = tokio::spawn(async move { axum::serve(endpoint, routes).await.unwrap() });
    let key = synthetic();
    let worker = synthetic();
    for var in [
        "GRAD_INFERENCE_BASE_URL",
        "GRAD_JUDGE_BASE_URL",
        "GRAD_CLOUD_GATEWAY_URL",
        "GRAD_CLOUD_INTERNAL_AUDIENCE",
        "GRAD_CLOUD_CLIENT_ID",
        "TRAINER_API_KEY",
        "TRAINER_KEYS_JSON",
        "INTERNAL_PORT",
        "GRAD_ORCHESTRATOR_KEYS_JSON",
    ] {
        std::env::remove_var(var);
    }
    std::env::set_var("AUTH_MODE", "api_key");
    std::env::set_var("GRAD_WORKER_AUTH", "static");
    std::env::set_var("BILLING_MODE", "cloud");
    std::env::set_var("GRAD_CLOUD_PRICES_URL", format!("{billing_url}/prices"));
    std::env::set_var("GRAD_CLOUD_BILLING_URL", &billing_url);
    let assertion = temp.path().join("assertion");
    std::fs::write(&assertion, synthetic()).unwrap();
    std::env::set_var("GRAD_CLOUD_TOKEN_URL", format!("{billing_url}/token"));
    std::env::set_var("GRAD_CLOUD_JWT_ISSUER", "https://issuer.test");
    std::env::set_var("GRAD_CLOUD_CLIENT_ASSERTION_FILE", &assertion);
    std::env::set_var("ADMIN_API_KEY_HASH", hex::encode(Sha256::digest(&key)));
    std::env::set_var("TRAINER_API_KEY_HASH", hex::encode(Sha256::digest(&worker)));
    let config = Config::local_from_env(url)
        .unwrap()
        .with_worker(false)
        .with_dev_models(true)
        .with_storage_dir(temp.path().to_owned());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let root = format!("http://{}/v1", listener.local_addr().unwrap());
    let server = tokio::spawn(serve_on(listener, config));
    let client = Client::new();
    let send = |path: &str, body: &Value| {
        client
            .post(format!("{root}/{path}"))
            .bearer_auth(&key)
            .json(body)
    };
    let list = response(
        client.get(format!("{root}/base-models")).bearer_auth(&key),
        200,
    )
    .await;
    assert_eq!(list["data"].as_array().unwrap().len(), 1);
    assert_eq!(list["data"][0]["price_per_million_tokens_usd"], 1.25);
    response(send("datasets", &json!({"name":"train"})), 201).await;
    response(
        send(
            "datasets/train/records",
            &json!({"records":[{"prompt":"q","completion":"a"},{"prompt":"two","completion":"2"}]}),
        ),
        200,
    )
    .await;
    let input =
        json!({"name":"train","dataset":"train","recipe":{"kind":"sft","model":"test/tiny-qwen3"}});
    let plan = response(send("runs/plan", &input), 200).await;
    assert_eq!(plan["price_per_million_tokens"], 1.25);
    assert!(plan.get("price_version").is_none());
    assert_eq!(
        response(send("runs", &input), 403).await["code"],
        "billing_denied"
    );
    // Wait for the seed batch, then hold the cursor so the exporter skips
    // this fixture's new events throughout the cache recovery assertion.
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        while db
            .query_opt(
                "SELECT 1 FROM grad_usage WHERE ref_id='bad' AND parked_at IS NOT NULL",
                &[],
            )
            .await
            .unwrap()
            .is_none()
        {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap();
    db.batch_execute("BEGIN; SELECT 1 FROM grad_usage_export WHERE name='cloud' FOR UPDATE")
        .await
        .unwrap();
    fixture.allowed.store(true, Ordering::SeqCst);
    let run = response(send("runs", &input), 202).await;
    let id = run["id"].as_str().unwrap();
    let action = |path: &str, body: &Value| {
        client
            .post(format!("{root}/trainer-jobs/{path}"))
            .bearer_auth(&worker)
            .json(body)
    };
    let claim = response(
        action("claim", &json!({"worker_id":"test","kinds":["train"]})),
        200,
    )
    .await;
    assert_eq!(claim["job"]["id"], id);
    let mut lease = json!({"worker_id":"test","attempt":claim["job"]["attempt"]});
    fixture.allowed.store(false, Ordering::SeqCst);
    let stop = response(action(&format!("{id}/heartbeat"), &lease), 200).await;
    assert_eq!(stop["stop_reason"], "insufficient_balance");
    // After an outage the first replay can be an already committed step.
    // Charge current usage immediately without rewriting the historical point.
    lease["metric"] = json!({"step":1,"tokens":3});
    response(action(&format!("{id}/progress"), &lease), 200).await;
    lease["tokens_processed"] = json!(7);
    for _ in 0..2 {
        let progress = response(action(&format!("{id}/progress"), &lease), 200).await;
        assert_eq!(progress["stop_reason"], "insufficient_balance");
    }
    let saved = response(
        client.get(format!("{root}/runs/{id}")).bearer_auth(&key),
        200,
    )
    .await;
    assert_eq!(saved["tokens_processed"], 7);
    assert_eq!(saved["latest_metric"]["tokens"], 3);
    let usage = db
        .query(
            "SELECT sum(amount_nano_usd)::int8,price_version,sku FROM grad_usage WHERE ref_id=$1 GROUP BY price_version,sku",
            &[&id],
        )
        .await
        .unwrap();
    assert_eq!(usage.len(), 1);
    assert_eq!(usage[0].get::<_, i64>(0), 8750);
    assert_eq!(usage[0].get::<_, &str>(1), "fixture-1");
    assert_eq!(usage[0].get::<_, &str>(2), "train:test/tiny-qwen3");
    let done = json!({"worker_id":"test","attempt":claim["job"]["attempt"],"status":"stopped_budget",
        "stop_reason":"insufficient_balance","tokens_processed":10});
    let closed = response(action(&format!("{id}/complete"), &done), 200).await;
    assert_eq!(closed["status"], "stopped_balance");
    let totals=db.query_one("SELECT sum(tokens)::int8,sum(amount_nano_usd)::int8,count(*) FROM grad_usage WHERE ref_id=$1",&[&id]).await.unwrap();
    assert_eq!(totals.get::<_, i64>(0), 10);
    assert_eq!(totals.get::<_, i64>(1), 12500);
    assert_eq!(totals.get::<_, i64>(2), 3);
    let parked = db
        .query_one("SELECT parked_code FROM grad_usage WHERE ref_id='bad'", &[])
        .await
        .unwrap();
    assert_eq!(parked.get::<_, Option<&str>>(0), Some("invalid_price"));
    let metrics_url = format!("{}/metrics", root.trim_end_matches("/v1"));
    db.batch_execute("SAVEPOINT sampling; LOCK grad_usage_export IN ACCESS EXCLUSIVE MODE")
        .await
        .unwrap();
    let degraded = client
        .get(&metrics_url)
        .bearer_auth(grad_test_stack::METRICS_TOKEN)
        .timeout(std::time::Duration::from_secs(3))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(degraded.contains("grad_jobs_open{"));
    assert!(degraded.contains("grad_price_list_confirmed 1"));
    // A failed sample keeps the backlog gauges' families, without samples.
    for gauge in [
        "grad_usage_export_lag_seconds",
        "grad_usage_export_pending_rows",
        "grad_usage_parked_rows",
    ] {
        assert!(degraded.contains(&format!("# TYPE {gauge} gauge\n")));
        assert!(!degraded
            .lines()
            .any(|l| l.starts_with(&format!("{gauge} "))));
    }
    assert!(degraded.contains("grad_usage_backlog_sample_complete 0"));
    db.batch_execute("ROLLBACK TO SAVEPOINT sampling")
        .await
        .unwrap();
    // The failed sample must expire, even when the queue sample succeeded.
    tokio::time::sleep(std::time::Duration::from_secs(5)).await;
    let metrics = client
        .get(&metrics_url)
        .bearer_auth(grad_test_stack::METRICS_TOKEN)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let metric = |prefix| {
        metrics
            .lines()
            .find_map(|line| line.strip_prefix(prefix))
            .unwrap()
            .parse::<f64>()
            .unwrap()
    };
    assert_eq!(metric("grad_usage_backlog_sample_complete "), 1.);
    assert_eq!(metric("grad_price_list_confirmed "), 1.);
    assert!(metric("grad_price_list_age_seconds ").is_finite());
    assert!(metric("grad_price_list_age_seconds ") > 0.);
    assert_eq!(metric("grad_usage_export_failures_total "), 0.);
    assert_eq!(metric("grad_usage_export_pending_rows "), 3.);
    assert_eq!(metric("grad_usage_parked_rows "), 1.);
    assert!(metric("grad_usage_export_lag_seconds ") >= 0.);
    // Bound a large backlog without dropping its lag signal. The row with
    // the oldest timestamp is in the first export batch.
    store.client().await.unwrap().batch_execute("INSERT INTO grad_usage (workspace_id,kind,idempotency_key,ref_id,attempt,tokens,tokens_from,tokens_through,cost_usd,
        price_version,created_at,amount_nano_usd,billed_by)
        SELECT 'local','run','bulk-'||n,'bulk',1,1,0,1,0.000001,'fixture-0',
        CASE WHEN n=1 THEN now()-interval '3 hours' ELSE now() END,1000,'grad'
        FROM generate_series(1,10002) n").await.unwrap();
    let large = store.usage_backlog().await.unwrap();
    assert_eq!(large.pending, 10001);
    assert!(!large.complete());
    assert!(large.oldest_seconds >= 10800.);
    db.batch_execute("ROLLBACK").await.unwrap();
    let events = fixture.events.lock().unwrap();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0]["event_id"], "training:ok");
    let checks = fixture.checks.lock().unwrap();
    assert_eq!(checks.len(), 3);
    assert_eq!(checks[2]["estimated_amount_nano_usd"], 0);
    assert_eq!(
        checks[0]["estimated_amount_nano_usd"],
        (plan["estimated_cost_usd"].as_f64().unwrap() * 1e9).round() as u64
    );
    server.abort();
    mock.abort();
}
