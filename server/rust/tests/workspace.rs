//! Run the local API against a fresh data directory, with no external services.
use reqwest::{Client, Method, RequestBuilder, StatusCode};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::Path;
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle};

struct Api {
    url: String,
    client: Client,
    stop: oneshot::Sender<()>,
    task: JoinHandle<()>,
}

const KEY: &str = "grad_local_workspace_test";

impl Api {
    async fn start(root: &Path) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let (stop, shutdown) = oneshot::channel();
        let root = root.to_path_buf();
        let task = tokio::spawn(async move {
            grad_server::workspace::serve(
                listener,
                root,
                env!("CARGO_BIN_EXE_grad-server").into(),
                Sha256::digest(KEY).into(),
                async {
                    let _ = shutdown.await;
                },
            )
            .await
            .unwrap()
        });
        Self {
            url,
            client: Client::builder().no_proxy().build().unwrap(),
            stop,
            task,
        }
    }

    fn request(&self, method: Method, path: &str) -> RequestBuilder {
        self.client
            .request(method, format!("{}/{path}", self.url))
            .bearer_auth(KEY)
    }

    async fn get(&self, path: &str) -> Value {
        json_response(self.request(Method::GET, path)).await
    }

    async fn stop(self) {
        self.stop.send(()).unwrap();
        self.task.await.unwrap();
    }
}

async fn json_response(request: RequestBuilder) -> Value {
    request
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap()
}

#[tokio::test]
async fn versions_and_idempotency_survive_restart() {
    let dir = tempfile::tempdir().unwrap();
    let api = Api::start(dir.path()).await;
    let push = |api: &Api, text: &str| {
        api.request(Method::POST, "datasets/tiny/records")
            .json(&json!({"records":[{"prompt":text,"completion":"Hi!"}]}))
    };
    let invalid = api
        .request(Method::POST, "datasets/tiny/records")
        .header("idempotency-key", "one")
        .json(&json!({"records":[{"prompt":"one"}],"metadata":{"rubric":[]}}))
        .send()
        .await
        .unwrap();
    assert_eq!(invalid.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let first = json_response(push(&api, "one").header("idempotency-key", "one")).await;
    assert_eq!(first["version"], 1);
    let next = json_response(push(&api, "two")).await;
    assert_eq!(next["record_count"], 2);
    api.stop().await;

    let api = Api::start(dir.path()).await;
    let replay = push(&api, "one")
        .header("idempotency-key", "one")
        .send()
        .await
        .unwrap();
    assert_eq!(replay.headers()["idempotent-replayed"], "true");
    assert_eq!(replay.json::<Value>().await.unwrap(), first);
    let conflict = push(&api, "two")
        .header("idempotency-key", "one")
        .send()
        .await
        .unwrap();
    assert_eq!(conflict.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(api.get("datasets/tiny/records?version=1").await["total"], 1);
    let page = api.get("datasets/tiny/versions?limit=1").await;
    assert_eq!(page["data"][0]["version"], 2);
    let cursor = page["next_cursor"].as_str().unwrap();
    assert_eq!(
        api.get(&format!("datasets/tiny/versions?cursor={cursor}"))
            .await["data"][0]["version"],
        1
    );
    assert_eq!(api.get("datasets?name=other").await["data"], json!([]));
    assert_eq!(api.get("datasets?name=tiny").await["data"][0]["version"], 2);
    let deleted = api
        .request(Method::DELETE, "datasets/tiny")
        .send()
        .await
        .unwrap();
    assert_eq!(deleted.status(), StatusCode::NO_CONTENT);
    assert_eq!(api.get("datasets").await["data"], json!([]));
    api.stop().await;
}

#[tokio::test]
async fn interrupted_training_stays_failed_and_can_move_projects() {
    let dir = tempfile::tempdir().unwrap();
    let api = Api::start(dir.path()).await;
    let project = json_response(
        api.request(Method::POST, "projects")
            .json(&json!({"name":"experiment"})),
    )
    .await;
    api.stop().await;
    // Simulate process death after claiming work and before publishing a result.
    let db = rusqlite::Connection::open(dir.path().join("workspace.sqlite3")).unwrap();
    db.execute(
        "INSERT INTO runs VALUES('run_test',?)",
        [json!({"id":"run_test","name":"tiny","status":"running"})],
    )
    .unwrap();
    drop(db);
    let api = Api::start(dir.path()).await;
    let moved = json_response(
        api.request(Method::PUT, "run-projects/run_test")
            .json(&json!({"project":"experiment"})),
    )
    .await;
    assert_eq!(moved["project"], "experiment");
    // The import and training workers start concurrently with the HTTP server.
    let run = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            let run = api.get("runs/run_test").await;
            if run["status"] != "running" {
                break run;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("training recovery did not finish");
    assert_eq!(run["status"], "failed");
    assert_eq!(run["project_id"], project["id"]);
    assert_eq!(api.get("runs/counts?project_id=missing").await["total"], 0);
    assert_eq!(api.get("runs/counts").await["by_status"]["failed"], 1);
    assert_eq!(
        api.get("runs?status=failed&q=tiny").await["data"],
        json!([run])
    );
    assert_eq!(
        api.get("runs/run_test/events").await["data"][0]["status"],
        "failed"
    );
    api.stop().await;
}

#[tokio::test]
async fn pushing_earlier_content_restores_records_and_merges_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let api = Api::start(dir.path()).await;
    let push = |text: &str, metadata: Value| {
        api.request(Method::POST, "datasets/tiny/records")
            .json(&json!({"records":[{"id":"fixed","prompt":"Same","completion":text}],"metadata":metadata}))
    };
    json_response(push("A", json!({"stable":1,"label":"A"}))).await;
    let updated = json_response(push("B", json!({"label":"B"}))).await;
    assert_eq!(updated["metadata"], json!({"stable":1,"label":"B"}));
    let restored = json_response(push("A", json!({}))).await;
    assert_eq!(restored["version"], 3);
    let same = json_response(push("A", json!({"label":"restored"}))).await;
    assert_eq!(same["version"], 3);
    assert_eq!(
        api.get("datasets/tiny").await["metadata"],
        json!({"stable":1,"label":"restored"})
    );
    let records = api.get("datasets/tiny/records").await;
    assert_eq!(records["total"], 1);
    assert_eq!(records["data"][0]["completion"], "A");
    api.stop().await;
}

#[tokio::test]
async fn metric_curve_samples_training_and_eval_in_one_page() {
    let dir = tempfile::tempdir().unwrap();
    Api::start(dir.path()).await.stop().await;
    let db = rusqlite::Connection::open(dir.path().join("workspace.sqlite3")).unwrap();
    db.execute(
        "INSERT INTO runs VALUES('run_curve',?)",
        [json!({"id":"run_curve","status":"completed"})],
    )
    .unwrap();
    for step in 1..=8 {
        let mut metric = json!({"step":step});
        if step == 3 {
            metric["eval_loss"] = json!(0.1);
        }
        db.execute(
            "INSERT INTO events(run,body) VALUES('run_curve',?)",
            [json!({"type":"metric","step":step,"metric":metric})],
        )
        .unwrap();
    }
    drop(db);
    let api = Api::start(dir.path()).await;
    let page = api.get("runs/run_curve/metrics?max_points=2&limit=1").await;
    let steps: Vec<_> = page["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["step"].as_i64().unwrap())
        .collect();
    assert_eq!(steps, [3, 4, 8]);
    assert!(page["next_cursor"].is_null());
    let tail = api.get("runs/run_curve/metrics?after_step=7").await;
    assert_eq!(tail["data"][0]["step"], 8);
    assert!(api
        .request(Method::GET, "runs/run_curve/metrics?max_points=1")
        .send()
        .await
        .unwrap()
        .status()
        .is_client_error());
    api.stop().await;
}

#[tokio::test]
async fn workspace_expires_only_old_published_uploads() {
    let dir = tempfile::tempdir().unwrap();
    let uploads = dir.path().join("uploads/local");
    std::fs::create_dir_all(&uploads).unwrap();
    let old = uploads.join("a".repeat(64));
    let fresh = uploads.join("b".repeat(64));
    let unrelated = uploads.join("note");
    let partial = tempfile::NamedTempFile::new_in(dir.path().join("uploads"))
        .unwrap()
        .into_temp_path()
        .keep()
        .unwrap();
    for path in [&old, &unrelated, &partial] {
        std::fs::File::create(path)
            .unwrap()
            .set_modified(std::time::UNIX_EPOCH)
            .unwrap();
    }
    std::fs::File::create(&fresh).unwrap();
    let api = Api::start(dir.path()).await;
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while old.exists() || partial.exists() {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert!(fresh.exists() && unrelated.exists());
    api.stop().await;
}

#[tokio::test]
async fn queue_write_failure_does_not_take_down_reader_api() {
    let dir = tempfile::tempdir().unwrap();
    Api::start(dir.path()).await.stop().await;
    let db = rusqlite::Connection::open(dir.path().join("workspace.sqlite3")).unwrap();
    db.execute(
        "INSERT INTO runs VALUES('run_test',?)",
        [json!({"id":"run_test","status":"queued"})],
    )
    .unwrap();
    db.execute_batch("CREATE TRIGGER reject_claim BEFORE UPDATE ON runs BEGIN SELECT RAISE(ABORT,'write failure'); END;").unwrap();
    drop(db);
    let api = Api::start(dir.path()).await;
    for _ in 0..3 {
        assert_eq!(api.get("runs/run_test").await["status"], "queued");
    }
    api.stop().await;
}

#[tokio::test]
async fn v1_upgrade_preserves_versions_and_allows_reusing_an_old_digest() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("workspace.sqlite3");
    let db = rusqlite::Connection::open(&path).unwrap();
    db.execute_batch(include_str!("../src/workspace/schema.sql"))
        .unwrap();
    db.execute(
        "INSERT INTO datasets VALUES('tiny',?)",
        [json!({"name":"tiny","version":2})],
    )
    .unwrap();
    db.execute_batch(
        r#"
        INSERT INTO versions VALUES('tiny',1,'a','{"version":1}');
        INSERT INTO versions VALUES('tiny',2,'b','{"version":2}');
    "#,
    )
    .unwrap();
    drop(db);
    let api = Api::start(dir.path()).await;
    assert_eq!(
        api.get("datasets/tiny/versions").await["data"],
        json!([{"version":2},{"version":1}])
    );
    api.stop().await;
    let db = rusqlite::Connection::open(path).unwrap();
    assert_eq!(
        db.query_row("PRAGMA user_version", [], |row| row.get::<_, u32>(0))
            .unwrap(),
        2
    );
    db.execute(
        "INSERT INTO versions VALUES('tiny',3,'a',?)",
        [json!({"version":3})],
    )
    .unwrap();
}

#[tokio::test]
async fn committed_uploads_replay_after_expiry_without_reparsing_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let uploads = dir.path().join("uploads/local");
    std::fs::create_dir_all(&uploads).unwrap();
    let row = json!({"messages":[
        {"role":"user","content":"Hi","value":"label"},
        {"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"lookup","arguments":"{}"}}],"value":"label"},
        {"role":"assistant","content":null,"function_call":{"name":"lookup"},"value":"label"},
        {"role":"assistant","content":"","refusal":"no","value":"label"}
    ]});
    let raw = format!("{row}\n");
    let digest = hex::encode(Sha256::digest(&raw));
    let path = uploads.join(&digest);
    std::fs::write(&path, &raw).unwrap();
    let requests = [
        (
            "datasets/pushed/records",
            json!({"upload_id":digest,"format":"jsonl"}),
        ),
        (
            "datasets/imported/imports",
            json!({"source":{"kind":"upload","upload_id":digest,"format":"jsonl"},"metadata":{"origin":"example","nested":{"a":1,"b":2}}}),
        ),
    ];
    let api = Api::start(dir.path()).await;
    let mut replies = Vec::new();
    for (route, body) in &requests {
        let request = api
            .request(Method::POST, route)
            .header("idempotency-key", *route)
            .json(body);
        replies.push(json_response(request).await);
    }
    assert_eq!(
        api.get("datasets/imported").await["metadata"]["origin"],
        "example"
    );
    let (route, original) = &requests[1];
    let mut changed = original.clone();
    changed["metadata"]["view"] = json!({});
    assert_eq!(
        api.request(Method::POST, route)
            .json(&changed)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    changed["metadata"] = json!({"origin":"updated"});
    for (key, body) in [("fresh", &changed), (*route, original)] {
        let response = json_response(
            api.request(Method::POST, route)
                .header("idempotency-key", key)
                .json(body),
        )
        .await;
        assert_eq!(response["id"], replies[1]["id"]);
    }
    let updated = api.get("datasets/imported").await;
    assert_eq!(updated["metadata"]["origin"], "updated");
    assert_eq!(updated["metadata"]["nested"]["a"], 1);
    assert_eq!(updated["version"], 1);
    let records = api.get("datasets/imported/records").await;
    let messages = &records["data"][0]["messages"];
    assert_eq!(messages[0]["content"], "Hi");
    assert_eq!(messages[1]["tool_calls"], row["messages"][1]["tool_calls"]);
    assert!(messages[1]["content"].is_null() && messages[2]["content"].is_null());
    assert_eq!(messages[3]["content"], "");
    api.stop().await;
    // Older workspaces stored the digest in the caller's original key order.
    let legacy = &requests[1].1;
    let legacy_hash = Sha256::new()
        .chain_update(b"import:imported\0")
        .chain_update(legacy.to_string())
        .finalize();
    rusqlite::Connection::open(dir.path().join("workspace.sqlite3"))
        .unwrap()
        .execute(
            "INSERT INTO requests SELECT 'legacy',?1,response FROM requests WHERE key=?2",
            [hex::encode(legacy_hash), requests[1].0.to_owned()],
        )
        .unwrap();
    std::fs::remove_file(&path).unwrap();
    let api = Api::start(dir.path()).await;
    let retry = api
        .request(Method::POST, requests[1].0)
        .header("idempotency-key", "legacy")
        .json(legacy)
        .send()
        .await
        .unwrap();
    assert_eq!(retry.status(), StatusCode::ACCEPTED);
    assert_eq!(retry.json::<Value>().await.unwrap(), replies[1]);
    for ((route, body), original) in requests.iter().zip(replies) {
        let post = |body: &Value| {
            api.request(Method::POST, route)
                .header("idempotency-key", *route)
                .json(body)
        };
        let mut reordered = body.clone();
        if body.get("source").is_some() {
            reordered["metadata"] = json!({"nested":{"b":2,"a":1},"origin":"example"});
        }
        let replay = post(&reordered).send().await.unwrap();
        assert_eq!(replay.headers()["idempotent-replayed"], "true");
        assert_eq!(replay.json::<Value>().await.unwrap(), original);
        let mut changed = body.clone();
        if changed.get("source").is_some() {
            changed["source"]["format"] = "auto".into();
        } else {
            changed["format"] = "auto".into();
        }
        assert_eq!(
            post(&changed).send().await.unwrap().status(),
            StatusCode::UNPROCESSABLE_ENTITY
        );
    }
    std::fs::write(&path, raw).unwrap();
    for (name, (route, body)) in ["pushed", "imported"].into_iter().zip(requests) {
        api.request(Method::DELETE, &format!("datasets/{name}"))
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        let replacement = json_response(
            api.request(Method::POST, &format!("datasets/{name}/records"))
                .json(&json!({"records":[{"prompt":"replacement","completion":"new"}]})),
        )
        .await;
        let retry = api
            .request(Method::POST, route)
            .header("idempotency-key", route)
            .json(&body)
            .send()
            .await
            .unwrap();
        assert_eq!(retry.status(), StatusCode::GONE);
        let current = api.get(&format!("datasets/{name}")).await;
        assert_eq!(current["id"], replacement["id"]);
        assert_eq!(current["version"], 1);
        assert_eq!(current["record_count"], 1);
        let retry = api
            .request(Method::POST, route)
            .header("idempotency-key", format!("fresh-{name}"))
            .json(&body)
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        assert_ne!(
            retry
                .headers()
                .get("idempotent-replayed")
                .and_then(|v| v.to_str().ok()),
            Some("true")
        );
        let resource = retry.json::<Value>().await.unwrap();
        let current = api.get(&format!("datasets/{name}")).await;
        if name == "imported" {
            let job = api
                .get(&format!("imports/{}", resource["id"].as_str().unwrap()))
                .await;
            assert_eq!(job["dataset_id"], current["id"]);
        } else {
            assert_eq!(resource["id"], current["id"]);
        }
    }
    api.stop().await;
}

#[tokio::test]
async fn keyed_plan_reads_the_saved_run_without_reserving_a_slot() {
    let dir = tempfile::tempdir().unwrap();
    let api = Api::start(dir.path()).await;
    json_response(
        api.request(Method::POST, "datasets/tiny/records")
            .json(&json!({"records":[{"prompt":"Hello","completion":"Hi!"}]})),
    )
    .await;
    let req =
        json!({"dataset":"tiny","name":"study","recipe":{"kind":"sft","model":"test/tiny-qwen3"}});
    let keyed = |api: &Api, route: &str| {
        api.request(Method::POST, route)
            .header("idempotency-key", "trial")
    };
    let plan = json_response(keyed(&api, "runs/plan").json(&req)).await;
    assert!(plan.get("existing_run_config").is_none());
    assert_eq!(api.get("runs/counts").await["total"], 0);
    let run = json_response(keyed(&api, "runs").json(&req)).await;
    api.stop().await;

    // Simulate an earlier calibration without changing the original request.
    let db = rusqlite::Connection::open(dir.path().join("workspace.sqlite3")).unwrap();
    db.execute(
        "UPDATE runs SET body=json_set(body,'$.status','completed','$.resolved_config.lr',0.000123)",
        [],
    ).unwrap();
    drop(db);
    let api = Api::start(dir.path()).await;
    let mut retry = json_response(keyed(&api, "runs/plan").json(&req)).await;
    let saved = retry
        .as_object_mut()
        .unwrap()
        .remove("existing_run_config")
        .unwrap();
    assert_eq!(saved["lr"], 0.000123);
    assert_ne!(saved["lr"], retry["resolved_config"]["lr"]);
    assert_eq!(
        saved,
        api.get(&format!("runs/{}", run["id"].as_str().unwrap()))
            .await["resolved_config"]
    );
    assert_eq!(retry, plan);
    let mut changed = req;
    changed["name"] = json!("changed");
    let conflict = keyed(&api, "runs/plan")
        .json(&changed)
        .send()
        .await
        .unwrap();
    assert_eq!(conflict.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        conflict.json::<Value>().await.unwrap()["code"],
        "idempotency_key_reused"
    );
    assert_eq!(api.get("runs/counts").await["total"], 1);
    api.stop().await;
}

#[tokio::test]
async fn cursors_and_replays_keep_the_original_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let api = Api::start(dir.path()).await;
    let push = |rows: Value| {
        api.request(Method::POST, "datasets/tiny/records")
            .json(&json!({"records":rows}))
    };
    let row = |id: &str, answer: &str| json!({"id":id,"prompt":"Hello","completion":answer});
    let tiny = json_response(push(json!([row("a", "first"), row("b", "old")]))).await;
    let page = api.get("datasets/tiny/records?limit=1").await;
    let cursor = page["next_cursor"].as_str().unwrap();
    json_response(push(json!([row("b", "new"), row("c", "last")]))).await;
    let next = api
        .get(&format!("datasets/tiny/records?cursor={cursor}"))
        .await;
    assert_eq!(next["version"], 1);
    assert_eq!(next["total"], 2);
    assert_eq!(next["data"][0]["completion"], "old");
    let latest = api.get("datasets/tiny/records").await;
    assert_eq!(latest["total"], 3);
    assert_eq!(latest["data"][1]["completion"], "new");
    let rejected = |request: RequestBuilder| async move {
        assert_eq!(
            request.send().await.unwrap().status(),
            StatusCode::UNPROCESSABLE_ENTITY
        );
    };
    rejected(api.request(
        Method::GET,
        &format!("datasets/tiny/records?cursor={cursor}&version=2"),
    ))
    .await;
    let mut run = json!({"dataset":"tiny","name":"pinned","recipe":{"kind":"sft","model":"test/tiny-qwen3"},
        "dataset_snapshot":{"id":tiny["id"],"version":1}});
    let plan = || api.request(Method::POST, "runs/plan");
    let planned = json_response(plan().json(&run)).await;
    assert_eq!(planned["dataset_version"], 1);
    assert_eq!(planned["estimated_duration_s"], 0);
    run["dataset_snapshot"]["id"] = json!("another-dataset");
    rejected(plan().json(&run)).await;
    run["dataset_snapshot"]["id"] = tiny["id"].clone();
    let submit = |api: &Api| {
        api.request(Method::POST, "runs")
            .header("idempotency-key", "pinned-run")
            .json(&run)
    };
    let created = json_response(submit(&api)).await;
    assert_eq!(created["dataset_version"], 1);
    assert_eq!(created["status"], "queued");
    assert_eq!(created["local_workspace"], true);
    json_response(
        api.request(Method::POST, "projects")
            .json(&json!({"name":"second"})),
    )
    .await;
    rejected(plan().json(&run)).await;
    api.stop().await;
    let db = rusqlite::Connection::open(dir.path().join("workspace.sqlite3")).unwrap();
    db.execute(
        "UPDATE runs SET body=json_set(body,'$.status','completed','$.artifact_id','art_done')",
        [],
    )
    .unwrap();
    drop(db);
    let api = Api::start(dir.path()).await;
    let replay = submit(&api).send().await.unwrap();
    assert_eq!(replay.status(), StatusCode::ACCEPTED);
    assert_eq!(replay.headers()["idempotent-replayed"], "true");
    let replay = replay.json::<Value>().await.unwrap();
    assert_eq!(replay["id"], created["id"]);
    assert_eq!(replay["local_workspace"], true);
    assert_eq!(replay["status"], "completed");
    assert_eq!(replay["artifact_id"], "art_done");
    assert_eq!(api.get("runs/counts").await["total"], 1);
    assert_eq!(
        api.request(Method::DELETE, "datasets/tiny")
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::CONFLICT
    );
    api.stop().await;
}

#[tokio::test]
async fn workspace_exports_and_views_use_the_requested_version() {
    let dir = tempfile::tempdir().unwrap();
    let api = Api::start(dir.path()).await;
    for text in ["first", "second"] {
        json_response(
            api.request(Method::POST, "datasets/tiny/records")
                .json(&json!({"records":[{"prompt":text,"completion":"Hi!"}]})),
        )
        .await;
    }
    let filter = || {
        api.request(Method::POST, "datasets/tiny/filter")
            .json(&json!({"version":1,"sample":{"size":1},"name":"subset"}))
    };
    let subset = json_response(filter()).await;
    assert_eq!(subset["record_count"], 1);
    assert_eq!(json_response(filter()).await["id"], subset["id"]);
    let render = json_response(
        api.request(Method::POST, "datasets/tiny/render")
            .json(&json!({})),
    )
    .await;
    assert_eq!(render["examples"].as_array().unwrap().len(), 2);
    for format in ["jsonl", "parquet"] {
        let job = json_response(
            api.request(Method::POST, "datasets/tiny/exports")
                .json(&json!({"format":format,"version":1})),
        )
        .await;
        let id = job["id"].as_str().unwrap();
        let manifest = api.get(&format!("datasets/tiny/exports/{id}")).await;
        let file = &manifest["files"][0];
        assert_eq!(file["rows"], 1);
        let bytes = api
            .client
            .get(file["url"].as_str().unwrap())
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .bytes()
            .await
            .unwrap();
        assert_eq!(file["bytes"], bytes.len());
        assert!(if format == "jsonl" {
            bytes.starts_with(&[0x1f, 0x8b])
        } else {
            bytes.starts_with(b"PAR1")
        });
        assert_eq!(
            api.request(Method::GET, &format!("datasets/subset/exports/{id}"))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
    }
    api.stop().await;
}

#[tokio::test]
async fn export_retry_keeps_snapshot_and_refreshes_download_after_restart() {
    let dir = tempfile::tempdir().unwrap();
    let api = Api::start(dir.path()).await;
    let push = |api: &Api, prompt: &str| {
        api.request(Method::POST, "datasets/tiny/records")
            .json(&json!({"records":[{"prompt":prompt,"completion":"Hi!"}]}))
    };
    json_response(push(&api, "first")).await;
    let export = |api: &Api, format: &str| {
        api.request(Method::POST, "datasets/tiny/exports")
            .header("idempotency-key", "retry")
            .json(&json!({"format":format,"include_raw":false}))
    };
    let (a, b) = tokio::join!(
        json_response(export(&api, "jsonl")),
        json_response(export(&api, "jsonl"))
    );
    assert_eq!(a["id"], b["id"]);
    json_response(push(&api, "second")).await;
    api.stop().await;
    let api = Api::start(dir.path()).await;
    let response = api
        .request(Method::POST, "datasets/tiny/exports")
        .header("idempotency-key", "retry")
        .json(&json!({"include_raw":false,"format":"jsonl"}))
        .send()
        .await
        .unwrap();
    assert_eq!(response.headers()["idempotent-replayed"], "true");
    let retry = response.json::<Value>().await.unwrap();
    assert_eq!(retry["id"], a["id"]);
    assert_eq!(retry["version"], 1);
    let url = &retry["files"][0]["url"];
    assert_ne!(url, &a["files"][0]["url"]);
    api.client
        .get(url.as_str().unwrap())
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    assert_eq!(
        export(&api, "parquet").send().await.unwrap().status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    assert!(retry.get("dataset_id").is_none());
    let path = format!("datasets/tiny/exports/{}", retry["id"].as_str().unwrap());
    let outstanding = api.get(&path).await;
    api.request(Method::DELETE, "datasets/tiny")
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    assert_eq!(
        api.request(Method::GET, &path)
            .send()
            .await
            .unwrap()
            .status(),
        StatusCode::GONE
    );
    json_response(push(&api, "replacement")).await;
    for request in [
        export(&api, "jsonl"),
        api.request(Method::GET, &path),
        api.client
            .get(outstanding["files"][0]["url"].as_str().unwrap()),
    ] {
        assert_eq!(request.send().await.unwrap().status(), StatusCode::GONE);
    }
    let fresh = json_response(
        api.request(Method::POST, "datasets/tiny/exports")
            .header("idempotency-key", "new-export")
            .json(&json!({})),
    )
    .await;
    assert_ne!(fresh["id"], retry["id"]);
    // A manifest without a source ID cannot be safely issued a new grant.
    let key = fresh["id"].as_str().unwrap();
    let mut legacy = fresh.clone();
    legacy["files"][0].as_object_mut().unwrap().remove("url");
    std::fs::write(
        dir.path().join("exports").join(format!("{key}.json")),
        legacy.to_string(),
    )
    .unwrap();
    let response = api
        .request(Method::GET, &format!("datasets/tiny/exports/{key}"))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::GONE);
    assert_eq!(
        response.json::<Value>().await.unwrap()["code"],
        "export_expired"
    );
    api.stop().await;
}

#[tokio::test]
async fn filter_identity_tracks_recreated_source() {
    let dir = tempfile::tempdir().unwrap();
    let api = Api::start(dir.path()).await;
    let filtered = || {
        api.request(Method::POST, "datasets/tiny/filter")
            .json(&json!({"sample":{"size":1}}))
    };
    let mut names = Vec::new();
    for prompt in ["first", "replacement"] {
        let source = json_response(
            api.request(Method::POST, "datasets/tiny/records")
                .json(&json!({"records":[{"prompt":prompt,"completion":"Hi!"}]})),
        )
        .await;
        let view = json_response(filtered()).await;
        assert_eq!(source["id"], view["metadata"]["view"]["source_id"]);
        let name = view["name"].as_str().unwrap();
        assert_eq!(
            api.get(&format!("datasets/{name}/records")).await["data"][0]["prompt"],
            prompt
        );
        names.push(name.to_owned());
        api.request(Method::DELETE, "datasets/tiny")
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
    }
    assert_ne!(names[0], names[1]);
    api.stop().await;
}

#[tokio::test]
async fn local_hub_imports_reject_invalid_or_authenticated_sources_before_queueing() {
    let dir = tempfile::tempdir().unwrap();
    let api = Api::start(dir.path()).await;
    for (source, status) in [
        (
            json!({"kind":"hf","repo":"../local"}),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            json!({"kind":"hf","repo":"org/data","columns":{"prompt":"q","completions":"a"}}),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            json!({"kind":"hf","repo":"org/data","limit":0}),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            json!({"kind":"hf","repo":"org/data","token":"unexpected"}),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            json!({"kind":"hf","repo":"org/data","integration":"private"}),
            StatusCode::NOT_IMPLEMENTED,
        ),
    ] {
        let result = api
            .request(Method::POST, "datasets/demo/imports")
            .json(&json!({"source":source}))
            .send()
            .await
            .unwrap();
        assert_eq!(result.status(), status);
    }
    assert_eq!(api.get("imports").await["data"], json!([]));
    api.stop().await;
}

#[tokio::test]
async fn deleting_an_import_before_publication_invalidates_its_retry() {
    let dir = tempfile::tempdir().unwrap();
    let api = Api::start(dir.path()).await;
    api.get("imports").await;
    let db = rusqlite::Connection::open(dir.path().join("workspace.sqlite3")).unwrap();
    let job = json!({"id":"imp_test","dataset":"demo","status":"running","source":{"kind":"hf"}});
    db.execute("INSERT INTO imports VALUES('imp_test',?)", [&job])
        .unwrap();
    db.execute("INSERT INTO requests VALUES('retry','digest',?)", [&job])
        .unwrap();

    let result = api
        .request(Method::DELETE, "datasets/demo")
        .send()
        .await
        .unwrap();
    assert_eq!(result.status(), StatusCode::NO_CONTENT);
    assert_eq!(api.get("imports").await["data"], json!([]));
    let response: Value = db
        .query_row("SELECT response FROM requests WHERE key='retry'", [], |r| {
            r.get(0)
        })
        .unwrap();
    assert_eq!(response, Value::Null);
    api.stop().await;
}
