//! Verify isolation between public, worker and private listener permissions on
//! disposable infrastructure with synthetic credentials and no external calls.
use grad_server::{migrate, serve_on, Config};
use reqwest::{Client, RequestBuilder};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use time::{format_description::well_known::Rfc3339, Duration, OffsetDateTime};
use tokio::net::TcpListener;
use uuid::Uuid;

async fn request(req: RequestBuilder, expected: u16) -> Value {
    let response = req.send().await.unwrap();
    assert_eq!(response.status().as_u16(), expected);
    assert_eq!(response.headers().get("cache-control").unwrap(), "no-store");
    response.json().await.unwrap()
}
fn digest(value: &str) -> String {
    hex::encode(Sha256::digest(value))
}
fn fixture() -> String {
    Uuid::new_v4().simple().to_string()
}

#[tokio::test]
async fn lease_lifecycle() {
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
    let (db, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    let schema = format!("grad_internal_test_{}", fixture());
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
    let temp = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let private = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let private_addr = private.local_addr().unwrap();
    let public = format!("http://{}", listener.local_addr().unwrap());
    let internal = format!("http://{private_addr}/internal/v1");
    let admin = fixture();
    let orchestrator = fixture();
    let other = fixture();
    let worker = fixture();
    let keys = json!([
        {"sha256":digest(&orchestrator),"label":"fleet","kinds":["eval"]},
        {"sha256":digest(&other),"label":"other","kinds":["train","trainer"]}
    ]);
    for key in [
        "TRAINER_API_KEY",
        "TRAINER_KEYS_JSON",
        "GRAD_WORKER_K8S_SERVICE_ACCOUNTS",
    ] {
        std::env::remove_var(key);
    }
    std::env::set_var("AUTH_MODE", "api_key");
    std::env::set_var("ADMIN_API_KEY_HASH", digest(&admin));
    std::env::set_var("TRAINER_API_KEY_HASH", digest(&worker));
    std::env::set_var("GRAD_WORKER_AUTH", "lease");
    std::env::set_var("INTERNAL_PORT", private_addr.port().to_string());
    std::env::set_var("GRAD_ORCHESTRATOR_KEYS_JSON", keys.to_string());
    let config = Config::local_from_env(url.clone())
        .unwrap()
        .with_worker(false)
        .with_storage_dir(temp.path().to_owned());
    drop(private);
    let serve = tokio::spawn(serve_on(listener, config));
    let client = Client::new();
    let worker_tokens = format!("{internal}/worker-tokens");
    let active = format!("{internal}/workers/active");
    let revoke = format!("{worker_tokens}/batch:1");
    let claim = format!("{public}/v1/trainer-jobs/claim");
    let expires = (OffsetDateTime::now_utc() + Duration::minutes(5))
        .format(&Rfc3339)
        .unwrap();
    let issue = json!({"host_id":"eval-node","lease_id":"batch:1","kinds":["eval"],"gpu_memory_gb":24,"expires_at":expires});
    let body = json!({"worker_id":"eval-node-a4","kinds":["eval"]});
    request(client.get(format!("{public}/health/live")), 200).await;
    let public_issue = client
        .post(format!("{public}/internal/v1/worker-tokens"))
        .bearer_auth(&orchestrator)
        .json(&issue)
        .send()
        .await
        .unwrap();
    assert_eq!(public_issue.status().as_u16(), 404);
    request(client.get(&active).bearer_auth(&admin), 401).await;
    request(
        client.post(&worker_tokens).bearer_auth(&other).json(&issue),
        403,
    )
    .await;
    request(client.post(&claim).bearer_auth(&worker).json(&body), 401).await;
    let mint = || {
        client
            .post(&worker_tokens)
            .bearer_auth(&orchestrator)
            .json(&issue)
    };
    let grant = request(mint(), 201).await;
    let rotated = request(mint(), 201).await;
    let key = grant["token"].as_str().unwrap();
    assert!(key.starts_with("gradwt_") && key != rotated["token"]);
    let send = || client.post(&claim).bearer_auth(key);
    request(
        send().json(&json!({"worker_id":"not-bound","kinds":["eval"]})),
        403,
    )
    .await;
    request(
        send().json(&json!({"worker_id":"eval-node","kinds":["eval"],"gpu":{"memory_gb":48}})),
        403,
    )
    .await;
    request(
        send().json(&json!({"worker_id":"eval-node","kinds":["train"]})),
        403,
    )
    .await;
    assert_eq!(request(send().json(&body), 200).await["job"], Value::Null);
    assert_eq!(
        request(client.get(&active).bearer_auth(&orchestrator), 200).await["worker_ids"],
        json!([])
    );
    assert_eq!(
        request(client.delete(&revoke).bearer_auth(&other), 200).await["revoked"],
        0
    );
    assert_eq!(
        request(client.delete(&revoke).bearer_auth(&orchestrator), 200).await["revoked"],
        2
    );
    request(send().json(&body), 401).await;
    // A revoked grant can still have an authenticated claim in flight.
    // The training-only retirement endpoint must never release this host.
    assert_eq!(
        request(
            client
                .post(format!("{revoke}/retire"))
                .bearer_auth(&orchestrator)
                .json(&json!({"host_id":"eval-node"})),
            200
        )
        .await["retired"],
        false
    );
    let gpu = json!({"host_id":"gpu-a","lease_id":"gpu:1","kinds":["train","trainer"],"gpu_memory_gb":80,"expires_at":expires});
    let issue_gpu = || client.post(&worker_tokens).bearer_auth(&other).json(&gpu);
    let gpu_key = request(issue_gpu(), 201).await;
    let gpu_claim = || {
        client.post(&claim).bearer_auth(gpu_key["token"].as_str().unwrap())
        .json(&json!({"worker_id":"gpu-a-123","kinds":["train","trainer"],"device":"gpu","gpu":{"memory_gb":79}}))
    };
    let fleet = || client.get(&active).bearer_auth(&other);
    request(
        client
            .post(&claim)
            .bearer_auth(gpu_key["token"].as_str().unwrap())
            .json(&json!({"worker_id":"gpu-a-123","kinds":["train","trainer"]})),
        200,
    )
    .await;
    assert_eq!(request(fleet(), 200).await["ready_lease_ids"], json!([]));
    request(gpu_claim(), 200).await;
    assert_eq!(
        request(fleet(), 200).await["ready_lease_ids"],
        json!(["gpu:1"])
    );
    assert_eq!(
        request(client.get(&active).bearer_auth(&orchestrator), 200).await["ready_lease_ids"],
        json!([])
    );
    let retire = |who: &str, host: &str| {
        client
            .post(format!("{worker_tokens}/gpu:1/retire"))
            .bearer_auth(who)
            .json(&json!({"host_id":host}))
    };
    assert_eq!(
        request(retire(&orchestrator, "gpu-a"), 200).await["retired"],
        false
    );
    assert_eq!(
        request(retire(&other, "gpu-b"), 200).await["retired"],
        false
    );
    let (db, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    db.batch_execute("INSERT INTO grad_jobs (id,workspace_id,kind,status,worker_key,worker_id,max_attempts,created_at,updated_at,lease_expires_at)
    VALUES ('active','example','trainer','running','lease:other/gpu-a/gpu:1','gpu-a-123',3,now(),now(),now()+interval '60 seconds')").await.unwrap();
    assert_eq!(
        request(retire(&other, "gpu-a"), 200).await["retired"],
        false
    );
    assert_eq!(
        request(fleet(), 200).await["ready_lease_ids"],
        json!(["gpu:1"])
    );
    db.batch_execute(
        "UPDATE grad_jobs SET lease_expires_at=now()-interval '1 second' WHERE id='active'",
    )
    .await
    .unwrap();
    assert_eq!(
        request(retire(&other, "gpu-a"), 200).await["retired"],
        false
    );
    let mut limited = gpu.clone();
    limited["kinds"] = json!(["train"]);
    request(
        client
            .post(&worker_tokens)
            .bearer_auth(&other)
            .json(&limited),
        201,
    )
    .await;
    db.batch_execute("UPDATE grad_worker_tokens SET expires_at=now()-interval '1 second' WHERE lease_id='gpu:1' AND 'trainer'=ANY(kinds)").await.unwrap();
    assert_eq!(request(fleet(), 200).await["ready_lease_ids"], json!([]));
    let renewed = request(issue_gpu(), 201).await;
    assert_eq!(request(fleet(), 200).await["ready_lease_ids"], json!([]));
    request(client.post(&claim).bearer_auth(renewed["token"].as_str().unwrap())
        .json(&json!({"worker_id":"gpu-a-123","kinds":["train","trainer"],"device":"gpu","gpu":{"memory_gb":79}})),200).await;
    assert_eq!(
        request(fleet(), 200).await["ready_lease_ids"],
        json!(["gpu:1"])
    );
    let mut moved = gpu.clone();
    moved["host_id"] = json!("gpu-b");
    let issue_moved = || client.post(&worker_tokens).bearer_auth(&other).json(&moved);
    request(issue_moved(), 201).await;
    assert_eq!(request(fleet(), 200).await["ready_lease_ids"], json!([]));
    db.batch_execute("DELETE FROM grad_jobs WHERE id='active'")
        .await
        .unwrap();
    for _ in 0..2 {
        assert_eq!(request(retire(&other, "gpu-a"), 200).await["retired"], true);
    }
    assert_eq!(request(fleet(), 200).await["ready_lease_ids"], json!([]));
    request(gpu_claim(), 401).await;
    request(issue_gpu(), 409).await;
    assert_eq!(
        request(
            client
                .delete(format!("{worker_tokens}/gpu:1"))
                .bearer_auth(&other),
            200
        )
        .await["revoked"],
        1
    );
    request(issue_moved(), 201).await;
    request(issue_gpu(), 409).await;
    serve.abort();
}
