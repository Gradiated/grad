//! Exercise interactive trainers through the real binary and a private database schema.
use reqwest::{Client, Method};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::time::Duration;
use tokio::{
    net::TcpListener,
    process::Command,
    time::{sleep, timeout},
};
use uuid::Uuid;

#[tokio::test]
async fn interactive_training() {
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
    let (client, connection) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(connection);
    let schema = format!("interactive_{}", Uuid::new_v4().simple());
    client
        .batch_execute(&format!("CREATE SCHEMA {schema}"))
        .await
        .unwrap();
    let sep = if url.contains('?') { '&' } else { '?' };
    let task = tokio::spawn(exercise(format!(
        "{url}{sep}options=-csearch_path%3D{schema}"
    )))
    .await;
    client
        .batch_execute(&format!("DROP SCHEMA {schema} CASCADE"))
        .await
        .unwrap();
    task.unwrap();
}

struct Api {
    url: String,
    client: Client,
    user: String,
    worker: String,
}

impl Api {
    async fn request(
        &self,
        method: Method,
        path: &str,
        token: &str,
        body: Value,
        code: u16,
    ) -> Value {
        let mut req = self
            .client
            .request(method, format!("{}{}", self.url, path))
            .bearer_auth(token);
        if !body.is_null() {
            req = req.json(&body)
        }
        let response = req.send().await.unwrap();
        let status = response.status();
        let bytes = response.bytes().await.unwrap();
        let result = if bytes.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&bytes).unwrap()
        };
        assert_eq!(status.as_u16(), code, "{path} {result}");
        result
    }
    async fn get(&self, path: &str) -> Value {
        self.request(Method::GET, path, &self.user, Value::Null, 200)
            .await
    }
    async fn user(&self, path: &str, body: Value, code: u16) -> Value {
        self.request(Method::POST, path, &self.user, body, code)
            .await
    }
    async fn worker(&self, path: &str, mut body: Value, code: u16) -> Value {
        body["worker_id"] = "cpu-test".into();
        if body.get("attempt").is_none() {
            body["attempt"] = 1.into();
        }
        self.request(Method::POST, path, &self.worker, body, code)
            .await
    }
}

async fn exercise(url: String) {
    let tmp = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let api = Api {
        url: format!("http://{addr}/v1"),
        client: Client::builder()
            .timeout(Duration::from_secs(8))
            .build()
            .unwrap(),
        user: Uuid::new_v4().to_string(),
        worker: Uuid::new_v4().to_string(),
    };
    drop(listener);
    let mut server = start_server(addr, &api, &url, tmp.path()).await;
    let replica = TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap()
        .local_addr()
        .unwrap();
    let mut second = start_server(replica, &api, &url, tmp.path()).await;
    let peer = format!("http://{replica}/v1");
    let sdk = grad::Client::builder()
        .base_url(format!("http://{addr}"))
        .api_key(&api.user)
        .build()
        .unwrap();
    let options = grad::TrainerOptions {
        name: Some("interactive".into()),
        max_snapshots: Some(1),
        idempotency_key: Some("session".into()),
        ..grad::TrainerOptions::new(1.)
    };
    let session = sdk
        .trainers()
        .create("test/tiny-qwen3", &options)
        .await
        .unwrap();
    let id = session.trainer().id.as_str();
    assert_eq!(
        sdk.trainers()
            .create("test/tiny-qwen3", &options)
            .await
            .unwrap()
            .trainer()
            .id,
        id
    );
    api.request(Method::GET, "/trainers", &api.worker, Value::Null, 401)
        .await;
    let t = format!("/trainers/{id}");
    let w = format!("/trainer-jobs/{id}");
    api.user(
        &format!("{t}/metrics"),
        json!({"step":0,"metrics":{"score":0.5}}),
        201,
    )
    .await;
    assert_eq!(
        api.get(&t).await["logged_metrics"][0]["metrics"]["score"],
        0.5
    );
    let invalid = api
        .user(
            &format!("{t}/forward"),
            json!({"seq":1,"data":[],"loss":"ce"}),
            422,
        )
        .await;
    assert!(
        invalid["detail"].as_str().unwrap().contains("loss"),
        "{invalid}"
    );
    let sample = json!({"seq":1,"prompts":[{"messages":[{"role":"user","content":"Hello"}]}],"max_tokens":5,"stream":true});
    let first = api.user(&format!("{t}/sample"), sample.clone(), 202).await;
    let op = first["id"].as_str().unwrap();
    assert_eq!(
        api.user(&format!("{t}/sample"), sample, 200).await["id"],
        op
    );
    api.user(&format!("{t}/snapshot"), json!({"seq":1}), 409)
        .await;
    api.user(&format!("{t}/snapshot"), json!({"seq":3}), 409)
        .await;
    // Current accelerator workers must be able to open the very same session
    // as CPU workers. A legacy worker should leave it queued.
    let goodbye = api
        .worker("/trainer-jobs/claim", json!({"kinds":[]}), 200)
        .await;
    assert!(goodbye["job"].is_null());
    let restricted = api
        .worker(
            "/trainer-jobs/claim",
            json!({"kinds":["trainer"], "capabilities":["portable_sft_v1"]}),
            200,
        )
        .await;
    assert!(restricted["job"].is_null());
    let job = api
        .worker(
            "/trainer-jobs/claim",
            json!({"kinds":["trainer"],"device":"gpu","gpu":{"name":"Fixture Metal","memory_gb":16},"capabilities":["backend_mps"]}),
            200,
        )
        .await;
    assert_eq!(job["job"]["trainer"]["id"], id);
    // A lost claim response can send the retry to another replica.
    let replay: Value = api
        .client
        .post(format!("{peer}/trainer-jobs/claim"))
        .bearer_auth(&api.worker)
        .json(&json!({"worker_id":"cpu-test","kinds":["train","trainer"],"device":"cpu"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(replay["job"]["id"], id);
    assert_eq!(replay["job"]["attempt"], job["job"]["attempt"]);
    assert_eq!(
        api.worker(&format!("{w}/heartbeat"), json!({}), 200).await["should_stop"],
        false
    );
    api.user(&format!("{w}/ready"), json!({}), 401).await;
    api.worker(
        &format!("{w}/ready"),
        json!({"template_revision":"v1","stop_token_ids":[0]}),
        204,
    )
    .await;
    assert_eq!(api.get(&t).await["status"], "ready");
    api.worker(
        &format!("{w}/ops/next"),
        json!({"after_seq":0,"attempt":2,"wait_s":0}),
        409,
    )
    .await;
    let next = api
        .worker(
            &format!("{w}/ops/next"),
            json!({"after_seq":0,"wait_s":0}),
            200,
        )
        .await;
    assert_eq!(next["op"]["id"], op);
    let path = format!("{w}/ops/{op}/chunks");
    let hi = json!({"index":0,"delta_text":"Hi","delta_tokens":[2]});
    let end = json!({"index":0,"delta_text":"!","delta_tokens":[3]});
    let chunk = json!({"start_seq":1,"chunks":[hi]});
    api.worker(&path, json!({"start_seq":2, "chunks":[hi]}), 409)
        .await;
    api.worker(&path, json!({"attempt":2, "chunks":[hi]}), 409)
        .await;
    let replica = Api {
        url: peer.clone(),
        client: api.client.clone(),
        user: api.user.clone(),
        worker: api.worker.clone(),
    };
    // Two API processes share Valkey. Without it, transient deltas are local
    // and only the durable terminal result is available from the other API.
    let shared = std::env::var_os("GRAD_TEST_REDIS_URL").is_some();
    let reader = if shared { &replica } else { &api };
    let (a, b) = tokio::join!(
        api.worker(&path, chunk.clone(), 200),
        reader.worker(&path, chunk.clone(), 200)
    );
    assert_eq!(
        a["accepted"].as_u64().unwrap() + b["accepted"].as_u64().unwrap(),
        1
    );
    let overlap = json!({"start_seq":1,"chunks":[hi, end]});
    assert_eq!(api.worker(&path, overlap, 200).await["accepted"], 1);
    let body = json!({"status":"done","step":0,"tokens":4,"prompt_tokens":3,"sampled_tokens":1,"result":{"results":[]}});
    for accepted in [true, false] {
        assert_eq!(
            api.worker(&format!("{w}/ops/1/result"), body.clone(), 200)
                .await["accepted"],
            accepted
        );
    }
    api.worker(&path, chunk, 409).await;
    for (server, cursor, count) in [
        (&api, "0-0", 2),
        (reader, "1-0", 1),
        (reader, "2-0", 0),
        (&replica, "0-0", if shared { 2 } else { 0 }),
    ] {
        let stream = api
            .client
            .get(format!("{}{t}/ops/{op}/stream", server.url))
            .bearer_auth(&api.user)
            .header("last-event-id", cursor)
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .text()
            .await
            .unwrap();
        assert_eq!(stream.matches("event: delta").count(), count);
        assert_eq!(stream.matches("event: done").count(), 1);
        assert_eq!(stream.contains("id: 1-0"), count == 2);
        assert_eq!(stream.contains("id: 2-0"), count >= 1);
    }
    assert_eq!(api.get(&t).await["usage"]["tokens"], 4);
    assert_eq!(
        api.get(&format!("{t}/ops?after_seq=0")).await["data"][0]["id"],
        op
    );
    assert_eq!(
        api.user(
            &format!("{t}/ops/wait"),
            json!({"ids":[op],"wait_s":0}),
            200
        )
        .await["data"][0]["status"],
        "done"
    );
    api.user(&format!("{t}/snapshot"), json!({"seq":2}), 202)
        .await;
    api.user(&format!("{t}/snapshot"), json!({"seq":3}), 409)
        .await;
    api.worker(
        &format!("{w}/ops/next"),
        json!({"after_seq":1,"wait_s":0}),
        200,
    )
    .await;
    api.worker(
        &format!("{w}/ops/2/result"),
        json!({"status":"done","step":0,"result":{"seq":2,"step":0}}),
        200,
    )
    .await;
    assert_eq!(
        api.get(&format!("{t}/snapshots")).await["data"][0]["status"],
        "live"
    );
    let snap_req = json!({"request_key":"once","prompts":[{"messages":[{"role":"user","content":"Hi\0!"}]}],"max_tokens":4});
    let snap = api
        .user(&format!("{t}/snapshots/2/sample"), snap_req, 202)
        .await;
    let batch = api
        .worker(
            &format!("{w}/samples/claim"),
            json!({"max_tokens":4096,"gather_ms":0}),
            200,
        )
        .await;
    assert_eq!(batch["ops"][0]["id"], snap["id"]);
    assert_eq!(
        batch["ops"][0]["request"]["prompts"][0]["messages"][0]["content"],
        "Hi\0!"
    );
    let results = json!([{"samples":[{"text":"a\0b"}]}]);
    api.worker(
        &format!("{w}/samples/{}/result", snap["id"].as_str().unwrap()),
        json!({"status":"done","tokens":3,"result":{"results":results}}),
        200,
    )
    .await;
    let waited = api
        .user(
            &format!("{t}/ops/wait"),
            json!({"ids":[snap["id"]],"wait_s":0}),
            200,
        )
        .await;
    assert_eq!(waited["data"][0]["result"]["results"], results);
    let fetched = api
        .get(&format!("{t}/ops/{}", snap["id"].as_str().unwrap()))
        .await;
    assert_eq!(fetched["result"]["results"], results);
    api.request(
        Method::DELETE,
        &format!("{t}/snapshots/2"),
        &api.user,
        Value::Null,
        200,
    )
    .await;
    endpoint(&api, &session, &w, &format!("{peer}{t}")).await;
    session_fencing(&url, id).await;
    second.kill().await.unwrap();
    api.user(&format!("{t}/close"), json!({}), 200).await;
    assert_eq!(
        api.worker(
            &format!("{w}/ops/next"),
            json!({"after_seq":6,"wait_s":0}),
            200
        )
        .await["close"],
        true
    );
    assert_eq!(
        api.worker(&format!("{w}/complete"), json!({"status":"completed"}), 200)
            .await["trainer"]["status"],
        "closed"
    );
    assert_eq!(api.get(&t).await["status"], "closed");
    lost_before_first_save(&api, &url).await;
    checkpoint_lifecycle(&api, &sdk).await;
    multimodal_sampling(&api, &url, tmp.path()).await;
    promote_run_checkpoint(&api, &url).await;
    encoder_placement(&api).await;
    #[cfg(unix)]
    {
        let pid = rustix::process::Pid::from_raw(server.id().unwrap() as i32).unwrap();
        rustix::process::kill_process(pid, rustix::process::Signal::TERM).unwrap();
        timeout(Duration::from_secs(5), server.wait())
            .await
            .unwrap()
            .unwrap();
    }
    #[cfg(not(unix))]
    server.kill().await.unwrap();
}

async fn encoder_placement(api: &Api) {
    let encoder = api
        .user(
            "/trainers",
            json!({"model":"test/tiny-bert","adapter":{"kind":"encoder_full"},"max_cost_usd":1.}),
            202,
        )
        .await;
    let lora = api
        .user(
            "/trainers",
            json!({"model":"test/tiny-qwen3","max_cost_usd":1.}),
            202,
        )
        .await;
    assert_eq!(encoder["task"], "embedding");
    assert_eq!(lora["task"], "language");
    let path = "/trainer-jobs/claim";
    let old = json!({"worker_id":"old","kinds":["trainer"],"device":"gpu","gpu":{"name":"Fixture","memory_gb":16}});
    // An earlier encoder must neither fail on the old worker nor block a LoRA claim.
    let claim = api
        .request(Method::POST, path, &api.worker, old.clone(), 200)
        .await;
    assert_eq!(claim["job"]["id"], lora["id"]);
    // An idle GPU without encoder support must not suppress CPU fallback.
    let mut idle = old;
    idle["worker_id"] = json!("idle");
    assert!(api
        .request(Method::POST, path, &api.worker, idle, 200)
        .await["job"]
        .is_null());
    let mut new = json!({"kinds":["trainer"],"device":"cpu","capabilities":["local_cpu_fallback","encoder_trainer_v1"]});
    let claim = api.worker(path, new.clone(), 200).await;
    assert_eq!(claim["job"]["id"], encoder["id"]);
    assert_eq!(claim["job"]["trainer"]["task"], "embedding");
    new["capabilities"] = json!([]);
    assert!(api.worker(path, new, 200).await["job"].is_null());
}

async fn start_server(
    addr: std::net::SocketAddr,
    api: &Api,
    url: &str,
    dir: &std::path::Path,
) -> tokio::process::Child {
    let worker_key = hex::encode(Sha256::digest(&api.worker));
    let mut command = Command::new(env!("CARGO_BIN_EXE_grad-server"));
    command
        .env_clear()
        .envs(std::env::vars_os().filter(|(k, _)| k == "LLVM_PROFILE_FILE"));
    if let Some(redis_url) = std::env::var_os("GRAD_TEST_REDIS_URL") {
        command.env("REDIS_URL", redis_url);
    }
    let mut server = command
        .env("DATABASE_URL", url)
        .env(
            "GRAD_INFERENCE_BASE_URL",
            format!("http://{addr}/inference"),
        )
        .env("PORT", addr.port().to_string())
        .env("GRAD_STORAGE_DIR", dir)
        .env("GRAD_DEV_MODELS", "1")
        .env("ADMIN_API_KEY_HASH", hex::encode(Sha256::digest(&api.user)))
        .env("TRAINER_API_KEY_HASH", &worker_key)
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    timeout(Duration::from_secs(20), async {
        while api
            .client
            .get(format!("http://{addr}/health/ready"))
            .send()
            .await
            .is_err()
        {
            assert!(
                server.try_wait().unwrap().is_none(),
                "server exited during startup"
            );
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .unwrap();
    server
}

async fn session_fencing(url: &str, id: &str) {
    let store = grad_store::Store::connect(url).await.unwrap();
    let (db, conn) = tokio_postgres::connect(url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    let get = || store.conversation("local", id, "fencing");
    let (mut original, _) = get().await.unwrap().unwrap();
    original.renew().await.unwrap();
    assert!(get().await.unwrap().is_none());
    db.execute("UPDATE grad_endpoint_sessions SET lease_expires_at=now()-interval '1 second' WHERE trainer_id=$1",&[&id]).await.unwrap();
    let (mut newer, _) = get().await.unwrap().unwrap();
    newer.save(vec![json!({"turns":2})]).await.unwrap();
    assert!(original.save(vec![json!({"turns":1})]).await.is_err());
    assert_eq!(
        store.trajectories("local", id, None).await.unwrap(),
        vec![json!({"turns":2})]
    );
    assert!(store
        .trajectories("other", id, None)
        .await
        .unwrap()
        .is_empty());
    db.execute("UPDATE grad_endpoint_sessions SET expires_at=now()-interval '1 second' WHERE trainer_id=$1",&[&id]).await.unwrap();
    db.execute(
        "UPDATE grad_endpoint_grants SET expires_at=now()-interval '1 second' WHERE trainer_id=$1",
        &[&id],
    )
    .await
    .unwrap();
    store.maintain_trainers().await.unwrap();
    assert!(store
        .trajectories("local", id, None)
        .await
        .unwrap()
        .is_empty());
    let count: i64 = db
        .query_one(
            "SELECT count(*) FROM grad_endpoint_grants WHERE trainer_id=$1",
            &[&id],
        )
        .await
        .unwrap()
        .get(0);
    assert_eq!(count, 0);
}

async fn endpoint(api: &Api, session: &grad::TrainerSession<'_>, worker: &str, peer: &str) {
    let link = session
        .endpoint(&grad::EndpointOptions {
            reasoning_effort: Some("low".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    let model_list: Value = api
        .client
        .get(format!("{peer}/openai/v1/models"))
        .bearer_auth(&link.api_key)
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(model_list["data"][0]["id"], "test/tiny-qwen3");
    api.request(Method::GET, "/trainers", &link.api_key, Value::Null, 401)
        .await;
    api.request(
        Method::GET,
        "/trainers/another/openai/v1/models",
        &link.api_key,
        Value::Null,
        403,
    )
    .await;
    let request = |base: &str| {
        api.client
            .post(format!("{base}/openai/v1/chat/completions"))
            .bearer_auth(&link.api_key)
            .json(&json!({"messages":[{"role":"user","content":"Hello"}],"max_tokens":12}))
    };
    let complete = |seq: i32| async move {
        let next = api
            .worker(
                &format!("{worker}/ops/next"),
                json!({"after_seq":seq-1,"wait_s":4}),
                200,
            )
            .await;
        assert_eq!(next["op"]["type"], "sample");
        assert_eq!(
            next["op"]["request"]["prompts"][0]["reasoning_effort"],
            if seq == 4 { "medium" } else { "low" }
        );
        if seq == 3 {
            // A concurrent turn on the same explicit conversation on a
            // different replica must not queue behind this sample.
            let busy = request(peer).header("x-grad-session", "sdk-test").send();
            let response = timeout(Duration::from_secs(2), busy)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(response.status(), 429);
        }
        let result = json!({"results":[{
            "prompt_tokens":{"dtype":"int32","b64":"AQAAAA=="},"reset":false,
            "samples":[{"message":{"role":"assistant","content":"Hi"},"finish_reason":"stop",
                "tokens":{"dtype":"int32","b64":"AgAAAA=="},"logprobs":{"dtype":"float32","b64":"AAAAAA=="}}]
        }]});
        api.worker(
            &format!("{worker}/ops/{seq}/result"),
            json!({"status":"done","step":0,"tokens":2,"result":result}),
            200,
        )
        .await;
    };
    for (seq, stream) in [(3, false), (4, true)] {
        let prompt = json!({"role":"user","content":"Hello"});
        let chat = if stream {
            api.client
                .post(format!("{peer}/anthropic/v1/messages"))
                .header("x-api-key", &link.api_key)
        } else {
            api.client
                .post(format!("{}/chat/completions", link.openai_base_url))
                .bearer_auth(&link.api_key)
        };
        let mut body = json!({"messages":[prompt],"stream":stream,"max_tokens":12});
        if stream {
            body["reasoning_effort"] = json!("medium");
        }
        let request = chat.header("x-grad-session", "sdk-test").json(&body);
        let client = async {
            let response = request.send().await.unwrap();
            assert_eq!(response.status(), 200);
            if stream {
                let body = response.text().await.unwrap();
                assert!(body.contains("event: message_stop") && body.contains("Hi"));
            } else {
                let reply: Value = response.json().await.unwrap();
                assert_eq!(reply["choices"][0]["message"]["content"], "Hi");
            }
        };
        let task = complete(seq);
        tokio::join!(client, task);
    }
    let history = session.trajectories(Some("sdk-test")).await.unwrap();
    assert_eq!(history.len(), 1);
    assert_eq!(history[0].turns, 2);
    assert_eq!(history[0].segments[0].tokens, [1, 2]);
    assert_eq!(history[0].segments[0].weights, [0., 1.]);
    assert_eq!(history[0].segments[0].turn_ids, [-1, 0]);
    assert_eq!(session.clear_sessions(Some("sdk-test")).await.unwrap(), 1);
    // Identical requests without a session header must both be admitted
    // before either receives an answer. Neither is an idempotent retry.
    let route = format!("/trainers/{}", session.trainer().id);
    let primary = format!("{}{route}", api.url);
    let worker_task = async {
        timeout(Duration::from_secs(4), async {
            while api.get(&route).await["next_seq"] != 7 {
                sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .expect("both endpoint samples should have distinct sequences");
        complete(5).await;
        complete(6).await;
    };
    let (a, b, ()) = tokio::join!(request(&primary).send(), request(peer).send(), worker_task);
    assert_eq!(a.unwrap().status(), 200);
    assert_eq!(b.unwrap().status(), 200);
    let trajectories = session.trajectories(None).await.unwrap();
    assert_eq!(trajectories.len(), 2);
    assert_ne!(trajectories[0].session_id, trajectories[1].session_id);
    assert!(trajectories.iter().all(|t| t.turns == 1));
    assert_eq!(session.clear_sessions(None).await.unwrap(), 2);
    assert!(session.trajectories(None).await.unwrap().is_empty());
}

async fn upload(api: &Api, worker: &str, attempt: i32, kind: &str, bytes: &'static str) -> String {
    let digest = hex::encode(Sha256::digest(bytes));
    let ticket = api
        .worker(
            &format!("{worker}/uploads"),
            json!({"attempt":attempt,"kind":kind,"sha256":digest,"size_bytes":bytes.len()}),
            200,
        )
        .await;
    assert_eq!(ticket["upload_id"], digest);
    let response = api
        .client
        .put(ticket["url"].as_str().unwrap())
        .body(bytes)
        .send()
        .await
        .unwrap();
    assert!(response.status().is_success());
    digest
}

async fn lost_before_first_save(api: &Api, url: &str) {
    let trainer = api
        .user(
            "/trainers",
            json!({"model":"test/tiny-qwen3","max_cost_usd":1.}),
            202,
        )
        .await;
    let id = trainer["id"].as_str().unwrap();
    let op = api
        .user(
            &format!("/trainers/{id}/optim_step"),
            json!({"seq":1,"lr":"auto"}),
            202,
        )
        .await;
    let job = api
        .worker("/trainer-jobs/claim", json!({"kinds":["trainer"]}), 200)
        .await;
    assert_eq!(job["job"]["id"], id);
    let (db, conn) = tokio_postgres::connect(url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    db.execute(
        "UPDATE grad_jobs SET lease_expires_at=now()-interval '1 second' WHERE id=$1",
        &[&id],
    )
    .await
    .unwrap();
    let store = grad_store::Store::connect(url).await.unwrap();
    store.maintain_trainers().await.unwrap();
    assert_eq!(
        api.get(&format!("/trainers/{id}")).await["status"],
        "failed"
    );
    let op_id = op["id"].as_str().unwrap();
    let failed = api.get(&format!("/trainers/{id}/ops/{op_id}")).await;
    assert_eq!(failed["status"], "failed");
    let error = &failed["error"];
    assert_eq!(error["code"], "trainer_lost");
    assert_eq!(error.get("checkpoint_id"), Some(&Value::Null));
    assert_eq!(error["step"], 0);
    assert_eq!(error["last_applied_seq"], 0);
    api.worker(&format!("/trainer-jobs/{id}/heartbeat"), json!({}), 409)
        .await;
}

async fn checkpoint_lifecycle(api: &Api, sdk: &grad::Client) {
    let session = sdk
        .trainers()
        .create("test/tiny-qwen3", &grad::TrainerOptions::new(1.))
        .await
        .unwrap();
    let id = session.trainer().id.as_str();
    let t = format!("/trainers/{id}");
    let w = format!("/trainer-jobs/{id}");
    api.worker("/trainer-jobs/claim", json!({"kinds":["trainer"]}), 200)
        .await;
    api.user(
        &format!("{t}/optim_step"),
        json!({"seq":1,"lr":"auto"}),
        202,
    )
    .await;
    let next = api
        .worker(
            &format!("{w}/ops/next"),
            json!({"after_seq":0,"wait_s":0}),
            200,
        )
        .await;
    assert_eq!(next["op"]["request"]["lr"], 0.001);
    api.worker(
        &format!("{w}/ops/1/result"),
        json!({"status":"requeue","step":0}),
        200,
    )
    .await;
    api.worker(
        &format!("{w}/ops/next"),
        json!({"after_seq":0,"wait_s":0}),
        200,
    )
    .await;
    api.worker(
        &format!("{w}/ops/1/result"),
        json!({"status":"done","step":1,"result":{"step":1}}),
        200,
    )
    .await;
    api.user(
        &format!("{t}/save_state"),
        json!({"seq":2,"name":"saved","metadata":{"note":"test"}}),
        202,
    )
    .await;
    let pending = api.worker(&format!("{w}/park"), json!({}), 200).await;
    assert_eq!(pending["parked"], false);
    api.worker(
        &format!("{w}/ops/next"),
        json!({"after_seq":1,"wait_s":0}),
        200,
    )
    .await;
    let digest = upload(api, &w, 1, "checkpoint", "sample state").await;
    let body = json!({"seq":2,"step":1,"reason":"save_state","upload_id":digest});
    let save = api.worker(&format!("{w}/states"), body.clone(), 200).await;
    assert_eq!(api.worker(&format!("{w}/states"), body, 200).await, save);
    assert_eq!(save["name"], "saved");
    assert_eq!(save["metadata"]["note"], "test");
    let checkpoint = &save["checkpoint_id"];
    let path = format!("/checkpoints/{}", checkpoint.as_str().unwrap());
    let saved = api.get(&path).await;
    assert_eq!(saved["format"], "trainer_state");
    assert_eq!(saved["metadata"], json!({"note":"test"}));
    assert!(saved.get("storage_key").is_none());
    for patch in [
        json!({}),
        json!({"ttl_s":299}),
        json!({"ttl_s":7776001}),
        json!({"metadata":[]}),
        json!({"metadata":{"note":"x".repeat(16384)}}),
        json!({"step":1}),
    ] {
        api.request(Method::PATCH, &path, &api.user, patch, 422)
            .await;
    }
    let edited = api
        .request(
            Method::PATCH,
            &path,
            &api.user,
            json!({"ttl_s":300,"metadata":{"note":"edited"}}),
            200,
        )
        .await;
    assert_eq!(edited["metadata"], json!({"note":"edited"}));
    assert!(edited["expires_at"].is_string());
    let permanent = api
        .request(Method::PATCH, &path, &api.user, json!({"ttl_s":null}), 200)
        .await;
    assert!(permanent["expires_at"].is_null());
    assert_eq!(api.get(&path).await, permanent);
    assert_eq!(
        api.user(&format!("{path}/promote"), Value::Null, 409).await["code"],
        "checkpoint_not_exportable"
    );
    api.worker(
        &format!("{w}/ops/2/result"),
        json!({"step":1,"status":"done","checkpoint_id":checkpoint}),
        200,
    )
    .await;
    api.worker(
        &format!("{w}/park"),
        json!({"checkpoint_id":checkpoint}),
        200,
    )
    .await;
    assert_eq!(api.get(&t).await["status"], "parked");
    let submitted = api
        .user(
            &format!("{t}/export"),
            json!({"seq":3,"name":"released"}),
            202,
        )
        .await;
    assert_eq!(api.get(&t).await["status"], "queued");
    let claim = api
        .worker("/trainer-jobs/claim", json!({"kinds":["trainer"]}), 200)
        .await;
    assert_eq!(claim["job"]["attempt"], 2);
    assert_eq!(claim["job"]["trainer"]["applied_seq"], 2);
    let resume = &claim["job"]["resume"];
    assert_eq!(&resume["checkpoint_id"], checkpoint);
    assert!(resume.get("storage_key").is_none());
    let saved = api
        .client
        .get(resume["download_url"].as_str().unwrap())
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert_eq!(saved, "sample state");
    api.worker(
        &format!("{w}/ops/next"),
        json!({"after_seq":2,"wait_s":0}),
        409,
    )
    .await;
    api.worker(
        &format!("{w}/ops/next"),
        json!({"attempt":2,"after_seq":2,"wait_s":0}),
        200,
    )
    .await;
    let bundle = upload(api, &w, 2, "artifact", "sample bundle").await;
    let result = json!({"attempt":2,"step":1,"status":"done","upload_id":bundle,"manifest":{"base_model":"test/tiny-qwen3"}});
    api.worker(&format!("{w}/ops/3/result"), result, 200).await;
    let op = api
        .get(&format!("{t}/ops/{}", submitted["id"].as_str().unwrap()))
        .await;
    assert_eq!(op["result"]["artifact"]["name"], "released");
    api.user(&format!("{t}/close"), json!({}), 200).await;
    api.worker(
        &format!("{w}/complete"),
        json!({"attempt":2,"status":"completed"}),
        200,
    )
    .await;
    for source in [
        json!({"from_artifact":"released@latest","max_cost_usd":1.}),
        json!({"from_checkpoint":checkpoint,"max_cost_usd":1.}),
    ] {
        let resumed = api.user("/trainers", source, 202).await;
        assert_eq!(resumed["model"], "test/tiny-qwen3");
        let path = format!("/trainers/{}/close", resumed["id"].as_str().unwrap());
        assert_eq!(
            api.user(&path, json!({"abort":true}), 200).await["status"],
            "closed"
        );
    }
}

async fn promote_run_checkpoint(api: &Api, url: &str) {
    api.user("/datasets", json!({"name":"train"}), 201).await;
    api.user(
        "/datasets/train/records",
        json!({"records":[{"prompt":"q","completion":"a"}]}),
        200,
    )
    .await;
    let run=api.user("/runs",json!({"dataset":"train","name":"smoke","recipe":{"kind":"sft","model":"test/tiny-qwen3",
        "evals":[{"dataset":"train","name":"held-out"}]}}),202).await;
    let id = run["id"].as_str().unwrap();
    let w = format!("/trainer-jobs/{id}");
    let claim = api
        .worker("/trainer-jobs/claim", json!({"kinds":["train"]}), 200)
        .await;
    assert_eq!(claim["job"]["run"]["id"], id);
    let digest = upload(api, &w, 1, "checkpoint", "sample weights").await;
    for invalid in [Value::Null, json!(-1), json!(1.5)] {
        api.worker(
            &format!("{w}/checkpoints"),
            json!({"step":1,"upload_id":digest,"tokens_processed":invalid}),
            422,
        )
        .await;
    }

    let saved = api
        .worker(
            &format!("{w}/checkpoints"),
            json!({"step":1,"upload_id":digest,"format":"peft_lora",
        "metadata":{"metric_mode":"min","metric_name":"eval_loss","other":"hidden"}}),
            200,
        )
        .await;
    let checkpoint = saved["id"].as_str().unwrap();
    eval_checkpoint(api, id, checkpoint, &digest).await;
    let path = format!("/checkpoints/{checkpoint}");
    let edited = api
        .request(
            Method::PATCH,
            &path,
            &api.user,
            json!({"metadata":{"note":"test","metric_mode":"max",
                "adapter":{"kind":"lora","rank":8,"alpha":16}}}),
            200,
        )
        .await;
    assert_eq!(
        edited["metadata"],
        json!({"note":"test","metric_mode":"min","metric_name":"eval_loss",
            "adapter":{"kind":"lora","rank":8,"alpha":16}})
    );
    let promote = format!("{path}/promote");
    api.user(&promote, json!({"name":"bad slug"}), 422).await;
    let (a, b) = tokio::join!(
        api.user(&promote, Value::Null, 201),
        api.user(&promote, json!({"name":"smoke"}), 201)
    );
    assert_eq!(a, b);
    assert_eq!(a["manifest"]["promoted_from_checkpoint"], checkpoint);
    assert_eq!(a["run_id"], id);
    assert_eq!(a["sha256"], digest);
    let (db, conn) = tokio_postgres::connect(url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    // Checkpoint evaluations are internal job events and are projected on the run.
    let events:i64=db.query_one("SELECT count(*) FROM grad_job_events WHERE job_id=$1 AND type='checkpoint_eval:held-out'",&[&id]).await.unwrap().get(0);
    assert_eq!(events, 2);
    db.execute(
        "UPDATE grad_artifacts SET expires_at=now()-interval '1 second' WHERE id=$1",
        &[&checkpoint],
    )
    .await
    .unwrap();
    api.request(Method::GET, &path, &api.user, Value::Null, 410)
        .await;
    api.request(Method::PATCH, &path, &api.user, json!({"ttl_s":null}), 410)
        .await;
    api.user(&promote, Value::Null, 404).await;
    assert_eq!(
        api.get(&format!("/artifacts/{}", a["id"].as_str().unwrap()))
            .await,
        a
    );
    api.worker(&format!("{w}/complete"), json!({"status":"cancelled"}), 200)
        .await;
    training_claim_recovery(api, &db, &a).await;
}

async fn training_claim_recovery(api: &Api, db: &tokio_postgres::Client, artifact: &Value) {
    let claim = "/trainer-jobs/claim";
    let request = json!({"kinds":["train","import"]});
    let continued = api
        .user(
            "/runs",
            json!({"dataset":"train","name":"continued",
        "recipe":{"kind":"sft","model":"smoke@latest"}}),
            202,
        )
        .await;
    let id = continued["id"].as_str().unwrap();
    let job = &api.worker(claim, request.clone(), 200).await["job"];
    assert_eq!(job["id"], id);
    assert_eq!(job["base"]["sha256"], artifact["sha256"]);
    assert!(job["base"]["download_url"].is_string());
    assert!(job["base"].get("storage_key").is_none());

    // A lost response followed by deletion must not pin this worker to a bad job.
    db.execute(
        "DELETE FROM grad_artifacts WHERE id=$1",
        &[&artifact["id"].as_str().unwrap()],
    )
    .await
    .unwrap();
    assert!(api.worker(claim, request.clone(), 200).await["job"].is_null());
    let failed = api.get(&format!("/runs/{id}")).await;
    assert_eq!(failed["status"], "failed");
    assert_eq!(
        failed["error"],
        "The starting artifact is missing or changed."
    );
    api.worker(&format!("/trainer-jobs/{id}/heartbeat"), json!({}), 409)
        .await;

    // A logger failure happens after the lease commits. Releasing it must
    // preserve a new attempt once the integration is healthy again.
    api.user(
        "/integrations",
        json!({"provider":"mlflow","host":"https://metrics.example.com","credentials":{}}),
        201,
    )
    .await;
    let next = api
        .user(
            "/runs",
            json!({"dataset":"train","name":"next",
        "recipe":{"kind":"sft","model":"test/tiny-qwen3","loggers":[{"kind":"mlflow"}]}}),
            202,
        )
        .await;
    let next_id = next["id"].as_str().unwrap();
    db.execute(
        "UPDATE grad_integrations SET secret_name='missing' WHERE name='mlflow'",
        &[],
    )
    .await
    .unwrap();
    api.worker(claim, request.clone(), 500).await;
    let waiting = api.get(&format!("/runs/{next_id}")).await;
    assert_eq!(waiting["status"], "queued");
    assert!(waiting["error"]
        .as_str()
        .unwrap()
        .contains("Unable to prepare"));
    db.execute(
        "UPDATE grad_integrations SET secret_name=NULL WHERE name='mlflow'",
        &[],
    )
    .await
    .unwrap();
    let job = &api.worker(claim, request, 200).await["job"];
    assert_eq!(job["id"], next_id);
    assert_eq!(job["attempt"], 2);
    assert_eq!(job["loggers"][0]["kind"], "mlflow");
    api.worker(
        &format!("/trainer-jobs/{next_id}/heartbeat"),
        json!({"attempt":1}),
        409,
    )
    .await;

    // A stale worker needs the lease conflict even when its count is invalid.
    for action in ["checkpoints", "complete"] {
        api.worker(
            &format!("/trainer-jobs/{next_id}/{action}"),
            json!({"attempt":1,"tokens_processed":-1}),
            409,
        )
        .await;
    }

    // The cancelled lease stays open for a corrected final usage report.
    api.user(&format!("/runs/{next_id}/cancel"), Value::Null, 200)
        .await;
    let complete = format!("/trainer-jobs/{next_id}/complete");
    for (tokens, code) in [(-1, 422), (1, 200)] {
        api.worker(
            &complete,
            json!({"attempt":2,"status":"cancelled","tokens_processed":tokens}),
            code,
        )
        .await;
    }
}

async fn eval_checkpoint(api: &Api, run: &str, checkpoint: &str, digest: &str) {
    let route = format!("/trainer-jobs/{run}/checkpoints");
    // A worker retry must reuse both the checkpoint and its evaluation.
    api.worker(
        &route,
        json!({"step":1,"upload_id":digest,"format":"peft_lora"}),
        200,
    )
    .await;
    let evals = api.get("/evals").await;
    assert_eq!(evals["data"].as_array().unwrap().len(), 1);
    let eval = api
        .worker("/trainer-jobs/claim", json!({"kinds":["eval"]}), 200)
        .await;
    let job = &eval["job"];
    assert_eq!(job["eval"]["models"], json!([checkpoint]));
    assert_eq!(
        job["eval"]["model_targets"][checkpoint],
        json!({"inference_model": checkpoint})
    );
    let id = job["id"].as_str().unwrap();
    let output = json!({"model":checkpoint,"task_index":0,"task_id":"task_1","sample_index":0,
        "record":{"prompt":"q"},"input":[{"role":"user","content":"q"}],"output":"a",
        "prompt_tokens":1,"completion_tokens":1,"scores":{"non_empty":1.0}});
    api.worker(
        &format!("/trainer-jobs/{id}/outputs"),
        json!({"outputs":[output]}),
        200,
    )
    .await;
    api.worker(
        &format!("/trainer-jobs/{id}/complete"),
        json!({"status":"completed"}),
        200,
    )
    .await;
    let path = format!("/runs/{run}");
    let result = api.get(&path).await;
    assert_eq!(result["checkpoint_evals"][0]["score"], 1.0);
    assert_eq!(result["checkpoint_evals"][0]["name"], "held-out");
    assert_eq!(result["checkpoint_evals"][0]["eval_id"], id);
    assert_eq!(result["checkpoint_evals"][0]["checkpoint_id"], checkpoint);
    for _ in 0..2 {
        api.worker(&route, json!({"step":2,"upload_id":digest}), 200)
            .await;
    }
    let result = api.get(&path).await;
    assert_eq!(result["checkpoint_evals"].as_array().unwrap().len(), 2);
    assert_eq!(result["checkpoint_evals"][1]["status"], "failed");
    assert!(result["checkpoint_evals"][1]["error"]
        .as_str()
        .unwrap()
        .contains("can't serve"));
    assert!(result["checkpoint_evals"][1]["eval_id"].is_null());
    assert_eq!(result["status"], "running");
}

async fn multimodal_sampling(api: &Api, url: &str, dir: &std::path::Path) {
    let trainer = api
        .user(
            "/trainers",
            json!({"model":"qwen/qwen3.5-0.8b","mode":"sample","max_cost_usd":1.}),
            202,
        )
        .await;
    let id = trainer["id"].as_str().unwrap();
    let t = format!("/trainers/{id}");
    let w = format!("/trainer-jobs/{id}");
    let media = api
        .user(
            "/media",
            json!({"kind":"image","mime":"image/png","data":"iVBORw0KGgo="}),
            201,
        )
        .await;
    let mid = media["id"].as_str().unwrap();
    let request = |seq: u32, url: &str| {
        json!({"seq":seq,"prompts":[{"messages":[{"role":"user","content":[
        {"type":"image_url","image_url":{"url":url}},{"type":"text","text":"Describe."}]}]}],"max_tokens":5})
    };
    let sample = format!("{t}/sample");
    api.user(
        &sample,
        request(1, "https://invalid.example/image.png"),
        422,
    )
    .await;
    api.user(&sample, request(1, "data:image/png;base64,ZW1wdHk="), 422)
        .await;
    api.user(
        &sample,
        request(1, "grad://media/med_123456789012345678901234"),
        404,
    )
    .await;
    api.user(&sample, request(1, &format!("grad://media/{mid}")), 202)
        .await;
    api.user(
        &sample,
        request(2, "data:image/png;base64,iVBORw0KGgo="),
        202,
    )
    .await;
    api.worker("/trainer-jobs/claim", json!({"kinds":["trainer"]}), 200)
        .await;
    let batch = api
        .worker(
            &format!("{w}/samples/claim"),
            json!({"max_tokens":16384,"gather_ms":0}),
            200,
        )
        .await;
    let ops = batch["ops"].as_array().unwrap();
    assert_eq!(ops.len(), 2);
    assert!(ops[0]["media_urls"][mid].is_string());
    let bytes = api
        .client
        .get(ops[0]["media_urls"][mid].as_str().unwrap())
        .send()
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(bytes.as_ref(), b"\x89PNG\r\n\x1a\n");
    let (db, conn) = tokio_postgres::connect(url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(conn);
    for (index, op) in ops.iter().enumerate().rev() {
        let result = if index == 0 {
            json!({"results":[]})
        } else {
            json!({"results":["a".repeat(262145)]})
        };
        api.worker(
            &format!("{w}/samples/{}/result", op["id"].as_str().unwrap()),
            json!({"status":"done","result":result}),
            200,
        )
        .await;
        let seq: i32 = db
            .query_one("SELECT applied_seq FROM grad_trainers WHERE id=$1", &[&id])
            .await
            .unwrap()
            .get(0);
        assert_eq!(seq, if index == 0 { 2 } else { 0 });
    }
    let store = grad_store::Store::connect(url)
        .await
        .unwrap()
        .with_blob_dir(dir);
    let op_id = ops[1]["id"].as_str().unwrap();
    let path = format!("{t}/ops/{op_id}");
    assert!(api.get(&path).await["result_url"].is_string());
    let key: String = db
        .query_one(
            "SELECT result_key FROM grad_trainer_ops WHERE id=$1",
            &[&op_id],
        )
        .await
        .unwrap()
        .get(0);
    assert!(store.objects().unwrap().head(&key).await.unwrap() > 262144);
    api.worker(&format!("{w}/park"), json!({}), 200).await;
    assert_eq!(api.get(&t).await["status"], "parked");
    db.execute(
        "UPDATE grad_trainers SET last_op_at=now()-interval '8 days' WHERE id=$1",
        &[&id],
    )
    .await
    .unwrap();
    db.execute(
        "UPDATE grad_trainer_ops SET finished_at=now()-interval '2 days' WHERE trainer_id=$1",
        &[&id],
    )
    .await
    .unwrap();
    store.maintain_trainers().await.unwrap();
    assert_eq!(api.get(&path).await["error"]["code"], "result_expired");
    assert_eq!(api.get(&t).await["status"], "closed");
    assert!(store.objects().unwrap().head(&key).await.is_err());
    store.maintain_trainers().await.unwrap();
}
