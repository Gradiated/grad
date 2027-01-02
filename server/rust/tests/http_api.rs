//! Exercise the real HTTP listener against a private, disposable PostgreSQL schema.
//! GRAD_TEST_DATABASE_URL must point to a local test cluster permitting CREATE SCHEMA.
use std::time::Duration;

use flate2::{write::GzEncoder, Compression};
use grad_server::{migrate, serve_on, Config};
use grad_store::Store;
use reqwest::{Client, Method, RequestBuilder};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::net::TcpListener;
use uuid::Uuid;

struct Api {
    url: String,
    key: String,
    client: Client,
}

impl Api {
    fn request(&self, method: Method, path: &str) -> RequestBuilder {
        self.client
            .request(method, format!("{}{path}", self.url))
            .bearer_auth(&self.key)
    }

    async fn get(&self, path: &str) -> Value {
        data(self.request(Method::GET, path), 200).await
    }

    async fn post(&self, path: &str, body: &Value, code: u16) -> Value {
        data(self.request(Method::POST, path).json(body), code).await
    }
}

async fn data(req: RequestBuilder, code: u16) -> Value {
    let response = req.send().await.unwrap();
    let status = response.status();
    let body: Value = response.json().await.unwrap();
    assert_eq!(status.as_u16(), code, "{body}");
    body
}

#[tokio::test]
async fn api_exercises_workspace_scoped_data_and_lifecycle() {
    with_database(exercise).await;
}

async fn with_database<F: std::future::Future<Output = ()> + Send + 'static>(
    test: impl FnOnce(String) -> F,
) {
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
    let (client, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(async move {
        conn.await.unwrap();
    });
    let schema = format!("grad_http_{}", Uuid::new_v4().simple());
    client
        .batch_execute(&format!("CREATE SCHEMA {schema}"))
        .await
        .unwrap();
    let delimiter = if url.contains('?') { '&' } else { '?' };
    let isolated = format!("{url}{delimiter}options=-csearch_path%3D{schema}");
    let outcome = tokio::spawn(test(isolated)).await;
    client
        .batch_execute(&format!("DROP SCHEMA {schema} CASCADE"))
        .await
        .unwrap();
    outcome.unwrap();
}

async fn exercise(url: String) {
    let tmp = tempfile::tempdir().unwrap();
    assert!(!migrate(&url).await.unwrap().is_empty());
    assert!(migrate(&url).await.unwrap().is_empty());
    let key = Uuid::new_v4().to_string();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let config = Config::new(url.clone(), &hex::encode(Sha256::digest(&key)))
        .unwrap()
        .with_dev_models(true)
        .with_storage_dir(tmp.path().to_owned());
    let server = tokio::spawn(serve_on(listener, config));
    let api = Api {
        url: base,
        key,
        client: Client::builder()
            .timeout(Duration::from_secs(8))
            .build()
            .unwrap(),
    };
    dashboard(&api).await;
    control(&api).await;
    api.post("/v1/datasets", &json!({"name":"train"}), 201)
        .await;
    let example = json!({"messages":[{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi"}],"raw":{"private":true}});
    let records = json!({"records":[example,{"prompt":"q","completion":"a"}]});
    let pushed = api.post("/v1/datasets/train/records", &records, 200).await;
    assert_eq!(pushed["record_count"], 2);
    assert_eq!(api.get("/v1/datasets/train").await["version"], 1);
    let first = api.get("/v1/datasets/train/records?limit=1").await;
    assert!(first["data"][0].get("raw").is_none());
    let second = api
        .get(&format!(
            "/v1/datasets/train/records?cursor={}",
            first["next_cursor"].as_str().unwrap()
        ))
        .await;
    assert_eq!(second["data"].as_array().unwrap().len(), 1);
    let content = example.to_string();
    let sha = hex::encode(Sha256::digest(&content));
    let ticket = api
        .post(
            "/v1/uploads",
            &json!({
                "purpose":"dataset_import",
                "filename":"x.jsonl",
                "size_bytes":content.len(),
                "sha256":sha
            }),
            201,
        )
        .await;
    let upload_url = format!("{}{}", api.url, ticket["url"].as_str().unwrap());
    for invalid in ["x".repeat(content.len()), content[1..].to_owned()] {
        let response = api
            .client
            .put(&upload_url)
            .body(invalid)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 422);
    }
    for _ in 0..2 {
        let response = api
            .client
            .put(&upload_url)
            .body(content.clone())
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
    }
    let source = json!({"source":{"kind":"upload","upload_id":sha},
        "metadata":{"origin":"example","nested":{"a":1,"b":2}}});
    let submit = |name: &str, key: &str, body: &Value| {
        api.request(Method::POST, &format!("/v1/datasets/{name}/imports"))
            .header("Idempotency-Key", key)
            .json(body)
    };
    for field in ["view", "benchmark", "rubric"] {
        let mut invalid = source.clone();
        invalid["metadata"][field] = json!({});
        data(submit("demo", "retry-42", &invalid), 422).await;
    }
    let import = data(submit("demo", "retry-42", &source), 202).await;
    let mut reordered = source.clone();
    reordered["metadata"] = json!({"nested":{"b":2,"a":1},"origin":"example"});
    let replay = submit("demo", "retry-42", &reordered).send().await.unwrap();
    assert_eq!(replay.headers()["idempotent-replayed"], "true");
    assert_eq!(replay.json::<Value>().await.unwrap()["id"], import["id"]);
    let alias = submit("demo", "alias", &source).send().await.unwrap();
    assert!(!alias.headers().contains_key("idempotent-replayed"));
    assert_eq!(alias.json::<Value>().await.unwrap()["id"], import["id"]);
    let mut invalid = source.clone();
    invalid["metadata"]["rubric"] = Value::Null;
    assert_eq!(
        data(submit("demo", "retry-42", &invalid), 422).await["code"],
        "idempotency_key_reused"
    );
    assert_eq!(
        data(submit("demo", "new-key", &invalid), 422).await["code"],
        "validation_error"
    );
    let mut changed = source.clone();
    changed["metadata"]["origin"] = json!("changed");
    for key in ["retry-42", "alias"] {
        assert_eq!(
            data(submit("demo", key, &changed), 422).await["code"],
            "idempotency_key_reused"
        );
    }
    assert_eq!(
        data(submit("unused", "alias", &source), 422).await["code"],
        "idempotency_key_reused"
    );
    data(api.request(Method::GET, "/v1/datasets/unused"), 404).await;
    assert_eq!(
        api.get("/v1/datasets/demo").await["metadata"]["origin"],
        "example"
    );
    assert_eq!(import["imported_count"], 1);
    assert_eq!(
        api.post("/v1/datasets/demo/imports", &source, 202).await["id"],
        import["id"]
    );
    assert_eq!(
        api.get(&format!("/v1/imports/{}", import["id"].as_str().unwrap()))
            .await["status"],
        "completed"
    );
    assert_eq!(
        api.get("/v1/datasets").await["data"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        api.get("/v1/imports?dataset=demo").await["data"][0]["id"],
        import["id"]
    );
    assert_eq!(api.get("/v1/imports?dataset=dem").await["data"], json!([]));
    assert_eq!(
        data(submit("demo", "update", &changed), 202).await["id"],
        import["id"]
    );
    data(submit("demo", "retry-42", &source), 202).await;
    let updated = api.get("/v1/datasets/demo").await;
    assert_eq!(updated["metadata"]["origin"], "changed");
    assert_eq!(updated["version"], 1);
    assert_eq!(updated["record_count"], 1);
    let request =
        json!({"dataset":"demo","name":"smoke","recipe":{"kind":"sft","model":"test/tiny-qwen3"}});
    let mut quantized = request.clone();
    quantized["recipe"]["adapter"] = json!({"kind":"lora","quantization":"nf4"});
    reject_managed_nf4(&api, &quantized).await;
    let before = api.get("/v1/projects").await;
    assert_eq!(before["projects"], json!([]));
    let mut scoped = request.clone();
    scoped["project"] = json!("missing");
    api.post("/v1/runs/plan", &scoped, 422).await;
    let plan = api.post("/v1/runs/plan", &request, 200).await;
    assert_eq!(api.get("/v1/projects").await, before);
    let run = api.post("/v1/runs", &request, 202).await;
    assert_eq!(run["resolved_config"], plan["resolved_config"]);
    let path = format!("/v1/runs/{}", run["id"].as_str().unwrap());
    assert_eq!(api.get(&path).await["status"], "queued");
    assert_eq!(
        api.get(&format!("{path}/checkpoints?limit=50")).await["data"],
        json!([])
    );
    assert_eq!(
        api.get("/v1/imports?status=completed").await["data"][0]["id"],
        import["id"]
    );
    assert_eq!(
        api.get("/v1/runs/counts?q=smoke").await["by_status"]["queued"],
        1
    );
    assert_eq!(
        api.get("/v1/runs?status=queued,running").await["data"][0]["id"],
        run["id"]
    );
    assert_eq!(api.get("/v1/runs/counts").await["total"], 1);
    assert_eq!(api.get(&format!("{path}/metrics")).await["data"], json!([]));
    let cancelled = data(api.request(Method::POST, &format!("{path}/cancel")), 200).await;
    assert_eq!(cancelled["status"], "cancelled");
    let events = api.get(&format!("{path}/events")).await;
    assert_eq!(
        events["data"].as_array().unwrap().last().unwrap()["type"],
        "completed"
    );
    let stream = api
        .request(Method::GET, &format!("{path}/events"))
        .header("accept", "text/event-stream")
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert_eq!(stream.matches("event: completed").count(), 1);
    assert_eq!(api.get("/v1/artifacts").await["data"], json!([]));
    assert_eq!(api.get("/v1/trainers").await["data"], json!([]));
    let store = Store::connect(&url)
        .await
        .unwrap()
        .with_blob_dir(tmp.path());
    publish_and_download(&api, &store, tmp.path(), &request).await;

    let (client, conn) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(async move {
        conn.await.unwrap();
    });
    legacy_filter_retries(&api, &store, &client).await;
    run_retries(&api, &client).await;
    replay_after_dataset_deletion(&api, &client).await;
    data(submit("temporary", "deleted", &source), 202).await;
    assert_eq!(
        api.request(Method::DELETE, "/v1/datasets/temporary")
            .send()
            .await
            .unwrap()
            .status(),
        204
    );
    let gone = data(submit("temporary", "deleted", &source), 410).await;
    assert_eq!(gone["code"], "dataset_deleted");
    assert!(gone["detail"]
        .as_str()
        .unwrap()
        .contains("new idempotency key"));
    for (name, source) in [
        ("hf-retry", json!({"kind":"hf","repo":"example/data"})),
        (
            "benchmark-retry",
            json!({"kind":"benchmark","benchmark":"gsm8k"}),
        ),
    ] {
        let body = json!({"source":source, "metadata":{"origin":"example"}});
        let job = data(submit(name, name, &body), 202).await;
        let replay = submit(name, name, &body).send().await.unwrap();
        assert_eq!(replay.headers()["idempotent-replayed"], "true");
        assert_eq!(replay.json::<Value>().await.unwrap()["id"], job["id"]);
        let mut changed = body.clone();
        changed["metadata"]["rubric"] = Value::Null;
        assert_eq!(
            data(submit(name, name, &changed), 422).await["code"],
            "idempotency_key_reused"
        );
        client
            .execute(
                "UPDATE grad_jobs SET status='failed',finished_at=now() WHERE id=$1",
                &[&job["id"].as_str().unwrap()],
            )
            .await
            .unwrap();
        assert_eq!(
            api.request(Method::DELETE, &format!("/v1/datasets/{name}"))
                .send()
                .await
                .unwrap()
                .status(),
            204
        );
        assert_eq!(
            data(submit(name, name, &body), 410).await["code"],
            "dataset_deleted"
        );
        data(
            api.request(Method::GET, &format!("/v1/datasets/{name}")),
            404,
        )
        .await;
    }
    dataset_push_retries(&api, tmp.path(), &sha).await;
    // The push test removed the shared staged upload. Both the original
    // import and a later key bound by content deduplication still replay.
    for key in ["retry-42", "alias"] {
        let replay = submit("demo", key, &reordered).send().await.unwrap();
        assert_eq!(replay.status(), 202);
        assert_eq!(replay.headers()["idempotent-replayed"], "true");
        assert_eq!(replay.json::<Value>().await.unwrap()["id"], import["id"]);
        assert_eq!(
            data(submit("demo", key, &changed), 422).await["code"],
            "idempotency_key_reused"
        );
    }
    // Before the key table, only the job carried the original key.
    client.execute(
        "DELETE FROM grad_import_keys WHERE workspace_id='local' AND idempotency_key='retry-42'",
        &[],
    ).await.unwrap();
    assert_eq!(
        data(submit("demo", "retry-42", &reordered), 202).await["id"],
        import["id"]
    );
    assert_eq!(
        data(submit("demo", "retry-42", &changed), 422).await["code"],
        "idempotency_key_reused"
    );
    let reader = Uuid::new_v4().to_string();
    client
        .execute(
            "INSERT INTO grad_api_keys(id,workspace_id,name,prefix,key_hash,scopes,created_at)
        VALUES ('k','other','reader','test',$1,'[\"runs:read\"]',now())",
            &[&hex::encode(Sha256::digest(&reader))],
        )
        .await
        .unwrap();
    let interactive = json!({"model":"test/tiny-qwen3","max_cost_usd":1.0,"project":null});
    let submit_trainer = || {
        api.request(Method::POST, "/v1/trainers")
            .header("Idempotency-Key", "interactive-project")
            .json(&interactive)
    };
    let trainer = data(submit_trainer(), 202).await;
    assert_eq!(trainer["project_id"], run["project_id"]);
    let seed = api.get("/v1/projects").await["projects"][0].clone();
    assert_eq!(seed["name"], "default-project");
    assert_eq!(run["project_id"], seed["id"]);
    let mut invalid = request.clone();
    invalid["project"] = json!(17);
    api.post("/v1/runs", &invalid, 422).await;
    for name in [
        "",
        "Ablation",
        "two words",
        "a_b",
        "foo-",
        "-foo",
        "a--b",
        "á",
        " x ",
        &"a".repeat(201),
    ] {
        api.post("/v1/projects", &json!({"name":name}), 422).await;
    }
    let second = api
        .post("/v1/projects", &json!({"name":"ablation-1"}), 201)
        .await;
    assert_eq!(
        api.get("/v1/projects?name=ablation-1").await["projects"],
        json!([second])
    );
    assert_eq!(
        api.get("/v1/projects?name=unknown").await["projects"],
        json!([])
    );
    assert_eq!(
        api.get("/v1/projects?name=Default%20project").await,
        json!({"projects":[]})
    );
    api.post("/v1/projects", &json!({"name":"line\u{2028}break"}), 422)
        .await;
    assert_eq!(
        api.get("/v1/projects?name=ablation-1").await["matched_name"],
        "ablation-1"
    );
    api.post("/v1/projects", &json!({"name":"ablation-1"}), 409)
        .await;
    let missing = api.post("/v1/runs/plan", &request, 422).await;
    assert!(missing["detail"]
        .as_str()
        .unwrap()
        .contains("project field"));
    scoped["project"] = Value::Null;
    api.post("/v1/runs/plan", &scoped, 422).await;
    scoped["project"] = json!("ablation-1");
    api.post("/v1/runs/plan", &scoped, 200).await;
    api.post("/v1/runs", &request, 422).await;
    api.post("/v1/trainers", &interactive, 422).await;
    for (id, code) in [
        ("trn_missing", "trainer_not_found"),
        ("run_missing", "run_not_found"),
    ] {
        let error = data(
            api.request(Method::PUT, &format!("/v1/run-projects/{id}"))
                .json(&json!({"project":"ablation-1"})),
            404,
        )
        .await;
        assert_eq!(error["code"], code);
    }
    let issued = api
        .post(
            "/v1/keys",
            &json!({"name":"writer","scopes":["runs:write"]}),
            201,
        )
        .await;
    let writer = Api {
        url: api.url.clone(),
        key: issued["secret"].as_str().unwrap().to_owned(),
        client: api.client.clone(),
    };
    assert_eq!(
        writer.get("/v1/projects").await["projects"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let move_trainer = format!("/v1/run-projects/{}", trainer["id"].as_str().unwrap());
    let moved = data(
        writer
            .request(Method::PUT, &move_trainer)
            .json(&json!({"project":"ablation-1"})),
        200,
    )
    .await;
    assert_eq!(moved["project"], "ablation-1");
    let first_id = seed["id"].as_str().unwrap();
    let second_id = second["id"].as_str().unwrap();
    assert_eq!(
        api.get(&format!("/v1/trainers?project_id={first_id}"))
            .await["data"],
        json!([])
    );
    assert_eq!(
        api.get(&format!("/v1/trainers?project_id={second_id}"))
            .await["data"][0]["id"],
        trainer["id"]
    );
    let replayed = data(submit_trainer(), 202).await;
    assert_eq!(replayed["id"], trainer["id"]);
    assert_eq!(replayed["project_id"], second["id"]);
    let mut named = request.clone();
    named["project"] = "ablation-1".into();
    let named_run = api.post("/v1/runs", &named, 202).await;
    assert_eq!(named_run["project_id"], second["id"]);
    let filtered = api
        .get(&format!("/v1/runs?project_id={first_id}&limit=1"))
        .await;
    assert_eq!(filtered["data"][0]["project_id"], seed["id"]);
    let filtered = api
        .get(&format!(
            "/v1/runs?project_id={second_id}&limit=1&status=queued"
        ))
        .await;
    assert_eq!(filtered["data"][0]["id"], named_run["id"]);
    assert_eq!(filtered["next_cursor"], Value::Null);
    let target = format!("/v1/run-projects/{}", run["id"].as_str().unwrap());
    data(
        api.request(Method::PUT, &target)
            .json(&json!({"project":"ablation-1"})),
        200,
    )
    .await;
    assert_eq!(api.get(&path).await["project_id"], second["id"]);
    let other = Api {
        url: api.url,
        key: reader,
        client: api.client,
    };
    assert_eq!(other.get("/v1/runs").await["data"], json!([]));
    assert_eq!(other.get("/v1/projects").await["projects"], json!([]));
    other.post("/v1/projects", &json!({"name":"no"}), 403).await;
    data(other.request(Method::GET, &path), 404).await;
    data(other.request(Method::POST, &format!("{path}/cancel")), 403).await;
    client
        .execute(
            "UPDATE grad_api_keys SET revoked_at=now() WHERE id='k'",
            &[],
        )
        .await
        .unwrap();
    data(other.request(Method::GET, "/v1/runs"), 401).await;
    server.abort();
    let _ = server.await;
}

async fn legacy_filter_retries(api: &Api, store: &Store, db: &tokio_postgres::Client) {
    let records = json!({"records":[{"prompt":"q","completion":"a"}]});
    let source = api.post("/v1/datasets/source/records", &records, 200).await;
    let ws = source["workspace_id"].as_str().unwrap();
    // Seed both kinds of view with the exact identity used before source IDs.
    let filter = json!({"ids":[]});
    let legacy = json!({"source":"source","version":1,"filter":filter});
    let digest = hex::encode(Sha256::digest(legacy.to_string()));
    let generated = format!("source-f-{}", &digest[..12]);
    let named = json!({"name":"named","ids":[]});
    let path = "/v1/datasets/source/filter";
    for (name, body) in [("named", &named), (generated.as_str(), &filter)] {
        let (_, saved) = store.save_view(ws, name, &legacy, &[]).await.unwrap();
        let id = saved["id"].as_str().unwrap();
        // Older filter jobs could start with an empty version or publish
        // several batches without checksums. Neither changes the filter.
        db.execute("DELETE FROM grad_dataset_parts WHERE dataset_id=$1", &[&id])
            .await
            .unwrap();
        assert_eq!(api.post(path, body, 200).await["id"], id);
        for batch in 1..=2 {
            db.execute(
                "INSERT INTO grad_dataset_parts(dataset_id,version,batch,count,created_at)
                 VALUES($1,1,$2,0,now())",
                &[&id, &batch],
            )
            .await
            .unwrap();
            assert_eq!(api.post(path, body, 200).await["id"], id);
        }
    }
    // The earliest synchronous writer did not append an empty first version.
    db.execute(
        "INSERT INTO grad_datasets(id,workspace_id,name,metadata,created_at,updated_at)
                VALUES('ds_empty',$1,'empty-view',$2,now(),now())",
        &[&ws, &json!({"view":legacy})],
    )
    .await
    .unwrap();
    let empty = json!({"name":"empty-view","ids":[]});
    assert_eq!(api.post(path, &empty, 200).await["id"], "ds_empty");

    let view = json!({"source":"source","version":1,"filter":{}});
    // A user-supplied metadata copy is not evidence that the rows match.
    let copied = json!({"records":[{"prompt":"unrelated","completion":"row"}],
                        "metadata":{"view":view}});
    api.post("/v1/datasets/copied/records", &copied, 200).await;
    api.post(path, &json!({"name":"copied"}), 409).await;

    // A legacy job could fail after reserving the name, or finish before
    // its output became readable. Only replay the published result.
    let (_, pending) = store.save_view(ws, "async-view", &view, &[]).await.unwrap();
    let id = pending["id"].as_str().unwrap();
    let request = json!({"name":"async-view"});
    let job = json!({"op":"filter","dataset_id":id,
        "params":{"source_dataset_id":source["id"],"version":1},"result":{"version":2}});
    db.execute("INSERT INTO grad_jobs(id,workspace_id,kind,status,max_attempts,payload,created_at,updated_at)
                VALUES('legacy-filter',$1,'dataset','failed',3,$2,now(),now())", &[&ws,&job]).await.unwrap();
    api.post(path, &request, 409).await;
    db.execute(
        "UPDATE grad_jobs SET status='completed' WHERE id='legacy-filter'",
        &[],
    )
    .await
    .unwrap();
    api.post(path, &request, 409).await;
    db.execute(
        "UPDATE grad_jobs SET payload=payload-'result' WHERE id='legacy-filter'",
        &[],
    )
    .await
    .unwrap();
    api.post(path, &request, 409).await;
    api.post("/v1/datasets/async-view/records", &records, 200)
        .await;
    assert_eq!(api.post(path, &request, 200).await["id"], id);
    db.execute(
        "UPDATE grad_jobs SET payload=$1 WHERE id='legacy-filter'",
        &[&job],
    )
    .await
    .unwrap();
    assert_eq!(api.post(path, &request, 200).await["id"], id);
    db.execute(
        "UPDATE grad_jobs SET status='failed' WHERE id='legacy-filter'",
        &[],
    )
    .await
    .unwrap();
    api.post(path, &request, 409).await;

    // Once the ID disappears the same URL can resolve to a different dataset by name.
    let alias = source["id"].as_str().unwrap();
    let other = json!({"records":[{"prompt":"other","completion":"different"}]});
    api.post(&format!("/v1/datasets/{alias}/records"), &other, 200)
        .await;
    let legacy = json!({"source":alias,"version":1,"filter":{}});
    let original = store
        .preview_records(ws, alias, Some(1))
        .await
        .unwrap()
        .unwrap();
    // A JSONL view can have a different field order from its Parquet source.
    let mut reordered = original.records.clone();
    let row = reordered[0].as_object_mut().unwrap();
    let first = row.keys().next().unwrap().clone();
    let value = row.shift_remove(&first).unwrap();
    row.insert(first, value);
    assert_ne!(reordered[0].to_string(), original.records[0].to_string());
    let (_, saved) = store
        .save_view(ws, "collision", &legacy, &reordered)
        .await
        .unwrap();
    let route = format!("/v1/datasets/{alias}/filter");
    let body = json!({"name":"collision"});
    assert_eq!(api.post(&route, &body, 200).await["id"], saved["id"]);
    api.post("/v1/datasets/collision/records", &other, 200)
        .await;
    assert_eq!(api.post(&route, &body, 200).await["id"], saved["id"]);
    let (_, damaged) = store
        .save_view(ws, "damaged", &legacy, &reordered)
        .await
        .unwrap();
    let id = damaged["id"].as_str().unwrap();
    // A missing original part cannot establish identity. The normal name
    // conflict applies instead of returning an internal storage error.
    db.execute(
        "UPDATE grad_dataset_parts SET key=repeat('0',64)||'.jsonl.gz',sha256=repeat('0',64) WHERE dataset_id=$1 AND version=1",
        &[&id],
    )
    .await
    .unwrap();
    api.post(&route, &json!({"name":"damaged"}), 409).await;
    assert!(store.delete_dataset(ws, "source").await.unwrap());
    api.post(&route, &body, 409).await;
    api.post("/v1/datasets/source/records", &records, 200).await;
    api.post(path, &named, 409).await;
    assert_ne!(api.post(path, &filter, 201).await["name"], generated);
}

async fn dataset_push_retries(api: &Api, storage: &std::path::Path, sha: &str) {
    let path = "/v1/datasets/retries/records";
    let push = |key: &str, body: &Value| {
        api.request(Method::POST, path)
            .header("idempotency-key", key)
            .json(body)
    };
    let initial =
        json!({"records":[{"prompt":"test","completion":"one"}],"metadata":{"stage":"first"}});
    let mut invalid = initial.clone();
    invalid["metadata"]["rubric"] = Value::Null;
    assert_eq!(
        data(push("first", &invalid), 422).await["code"],
        "validation_error"
    );
    let (a, b) = tokio::join!(
        push("first", &initial).send(),
        push("first", &initial).send()
    );
    let (a, b) = (a.unwrap(), b.unwrap());
    assert_eq!(a.status(), 200);
    assert_eq!(b.status(), 200);
    assert_ne!(
        a.headers().contains_key("idempotent-replayed"),
        b.headers().contains_key("idempotent-replayed")
    );
    let first = a.json::<Value>().await.unwrap();
    assert_eq!(first["version"], 1);
    assert_eq!(b.json::<Value>().await.unwrap()["id"], first["id"]);
    let second =
        json!({"records":[{"prompt":"another","completion":"two"}],"metadata":{"stage":"second"}});
    let changed = data(push("first", &second), 422).await;
    assert_eq!(changed["code"], "idempotency_key_reused");
    let latest = data(push("second", &second), 200).await;
    assert_eq!(latest["version"], 2);

    // Replaying a push returns the current resource, without reapplying old metadata.
    let replay = push("first", &initial).send().await.unwrap();
    assert_eq!(replay.headers()["idempotent-replayed"], "true");
    let replay = replay.json::<Value>().await.unwrap();
    assert_eq!(replay["record_count"], 2);
    assert_eq!(replay["version"], 2);
    assert_eq!(replay["metadata"]["stage"], "second");

    let staged = json!({"upload_id":sha});
    let accepted = data(push("staged", &staged), 200).await;
    std::fs::remove_file(
        storage
            .join("uploads")
            .join(grad_store::workspace_key("local"))
            .join(sha),
    )
    .unwrap();
    let replay = push("staged", &staged).send().await.unwrap();
    assert_eq!(replay.status(), 200);
    assert_eq!(replay.headers()["idempotent-replayed"], "true");
    assert_eq!(
        replay.json::<Value>().await.unwrap()["version"],
        accepted["version"]
    );
}

async fn replay_after_dataset_deletion(api: &Api, db: &tokio_postgres::Client) {
    let path = "/v1/datasets/expired";
    let records = json!({"records":[{"prompt":"q","completion":"a"}]});
    api.post(&format!("{path}/records"), &records, 200).await;
    let dataset = api.get(path).await;
    let body = json!({
        "dataset":"expired", "name":"pinned", "recipe":{"kind":"sft","model":"Test/Tiny-Qwen3"},
        "project":"default-project",
        "dataset_snapshot":{"id":dataset["id"], "version":dataset["version"]}
    });
    let request = |path: &str, key: &str| {
        api.request(Method::POST, path)
            .header("idempotency-key", key)
            .json(&body)
    };
    let key = "pinned-expiry";
    let plan = "/v1/runs/plan";
    let run = data(request("/v1/runs", key), 202).await;
    let id = run["id"].as_str().unwrap();
    // A create by name alone pins the same immutable dataset on the server.
    let mut by_name = body.clone();
    by_name.as_object_mut().unwrap().remove("dataset_snapshot");
    by_name["name"] = json!("implicit");
    let implicit = |path: &str| {
        api.request(Method::POST, path)
            .header("idempotency-key", "implicit-expiry")
            .json(&by_name)
    };
    let mut accepted = data(implicit("/v1/runs"), 202).await;
    let implicit_id = accepted["id"].as_str().unwrap().to_owned();
    // Both live quotes and replay-only plans must use the public run projection.
    let loggers = json!([{"kind":"wandb","integration":"team","integration_id":"hidden"}]);
    db.execute(
        "UPDATE grad_runs SET resolved_config=jsonb_set(resolved_config,'{loggers}',$2) WHERE id=$1",
        &[&implicit_id, &loggers],
    )
    .await
    .unwrap();
    accepted["resolved_config"]["loggers"] = json!([{"kind":"wandb","integration":"team"}]);
    let requote = data(implicit(plan), 200).await;
    assert_ne!(requote["replay_only"], true);
    assert_eq!(requote["existing_run_config"], accepted["resolved_config"]);
    for run_id in [id, &implicit_id] {
        data(
            api.request(Method::POST, &format!("/v1/runs/{run_id}/cancel")),
            200,
        )
        .await;
    }
    assert_eq!(
        api.request(Method::DELETE, path)
            .send()
            .await
            .unwrap()
            .status(),
        204
    );
    for (status, code) in [(404, "dataset_not_found"), (422, "validation_error")] {
        if status == 422 {
            // Reusing the name and version cannot make the original snapshot available.
            api.post(&format!("{path}/records"), &records, 200).await;
            assert_ne!(api.get(path).await["id"], dataset["id"]);
        }
        assert_eq!(data(request(plan, "fresh"), status).await["code"], code);
        let retry = data(request(plan, key), 200).await;
        assert_eq!(retry["replay_only"], true);
        assert_eq!(retry["existing_run_config"], run["resolved_config"]);
        assert_eq!(retry["resolved_config"], run["resolved_config"]);
        assert_eq!(retry["dataset_version"], dataset["version"]);
        assert_eq!(retry["estimated_cost_usd"].as_f64(), Some(0.0));
        let expected_warnings = json!([
            "The pinned dataset is gone. This key can only replay the accepted run. No new training cost is estimated."
        ]);
        assert_eq!(retry["warnings"], expected_warnings);
        assert_eq!(data(request("/v1/runs", key), 202).await["id"], id);
        let retry = data(implicit(plan), 200).await;
        assert_eq!(retry["replay_only"], true);
        // This self-hosted run has loggers and should never get a Cloud export warning.
        assert_eq!(retry["warnings"], expected_warnings);
        assert_eq!(retry["existing_run_config"], accepted["resolved_config"]);
        assert_eq!(retry["resolved_config"], accepted["resolved_config"]);
        assert_eq!(data(implicit("/v1/runs"), 202).await["id"], implicit_id);
    }

    // Break only the replacement's storage. A matching replay must not read it.
    let replacement = api.get(path).await;
    let replacement_id = replacement["id"].as_str().unwrap();
    let part = "UPDATE grad_dataset_parts SET format=$2 WHERE dataset_id=$1 AND version=1";
    assert_eq!(
        db.execute(part, &[&replacement_id, &"jsonl"])
            .await
            .unwrap(),
        1
    );
    let mut fresh = body.clone();
    fresh["dataset_snapshot"]["id"] = replacement["id"].clone();
    assert_eq!(api.post(plan, &fresh, 500).await["code"], "internal_error");
    assert_eq!(data(implicit(plan), 200).await["replay_only"], true);
    assert_eq!(
        data(request(plan, "fresh"), 422).await["code"],
        "validation_error"
    );
    let recovered = data(request(plan, key), 200).await;
    assert_eq!(recovered["replay_only"], true);
    assert_eq!(recovered["existing_run_config"], run["resolved_config"]);
    db.execute(part, &[&replacement_id, &"parquet"])
        .await
        .unwrap();

    // A project lookup may fail before the planner can check the dataset.
    let project = run["project_id"].as_str().unwrap();
    let rename = "UPDATE grad_projects SET name=$2 WHERE id=$1";
    assert_eq!(
        db.execute(rename, &[&project, &"renamed"]).await.unwrap(),
        1
    );
    let invalid = data(request(plan, "fresh"), 422).await;
    assert!(invalid["detail"]
        .as_str()
        .unwrap()
        .contains("Unknown project"));
    assert_eq!(data(request(plan, key), 200).await["replay_only"], true);
    assert_eq!(data(request("/v1/runs", key), 202).await["id"], id);
    db.execute(rename, &[&project, &"default-project"])
        .await
        .unwrap();
}

// A retry must identify its original job, even if a newer dataset version
// has since become available or a different replica accepts the retry.
async fn run_retries(api: &Api, db: &tokio_postgres::Client) {
    let path = "/v1/runs?request=one";
    let preview = "/v1/runs/plan?request=one";
    let key = "run-retry";
    let body = r#"{ "dataset": "train", "name": "retry", "recipe": { "kind":"sft", "model":"  Test/Tiny-Qwen3  " } }"#;
    let request = |path: &str, body: &str| {
        api.request(Method::POST, path)
            .header("idempotency-key", key)
            .header("content-type", "application/json")
            .body(body.to_owned())
    };
    let before = api.get("/v1/runs/counts").await["total"].as_u64().unwrap();
    let initial = data(request(preview, body), 200).await;
    assert!(initial.get("existing_run_config").is_none());
    assert_eq!(api.get("/v1/runs/counts").await["total"], before);
    for invalid in [
        api.request(Method::POST, preview).body(body),
        request(preview, "{"),
    ] {
        assert_eq!(data(invalid, 422).await["code"], "validation_error");
    }
    let (a, b) = tokio::join!(request(path, body).send(), request(path, body).send());
    let (a, b) = (a.unwrap(), b.unwrap());
    assert_eq!(a.status(), 202);
    assert_eq!(b.status(), 202);
    assert_ne!(
        a.headers().contains_key("idempotent-replayed"),
        b.headers().contains_key("idempotent-replayed")
    );
    let first = a.json::<Value>().await.unwrap();
    let id = first["id"].as_str().unwrap();
    assert_eq!(b.json::<Value>().await.unwrap()["id"], id);
    let version = first["dataset_version"].as_i64().unwrap();
    // Capture the original native server's resolved identity before advancing
    // the dataset. Its hash included the pinned dataset ID and version.
    let plan = api
        .post("/v1/runs/plan", &serde_json::from_str(body).unwrap(), 200)
        .await;
    assert_eq!(plan, initial);
    // Whitespace and query strings are part of the create fingerprint.
    for mismatch in [
        request(preview, &format!("{body} ")),
        request("/v1/runs/plan?request=two", body),
    ] {
        assert_eq!(data(mismatch, 422).await["code"], "idempotency_key_reused");
    }
    let dataset = api.get("/v1/datasets/train").await;
    let native_hash = hex::encode(Sha256::digest(
        json!([dataset["id"], version, plan["resolved_config"], null]).to_string(),
    ));
    let next = api
        .post(
            "/v1/datasets/train/records",
            &json!({"records":[{"prompt":"New row","completion":"ok"}]}),
            200,
        )
        .await;
    assert_eq!(next["version"], version + 1);
    let retry = request(path, body).send().await.unwrap();
    assert_eq!(retry.status(), 202);
    assert_eq!(retry.headers()["idempotent-replayed"], "true");
    let replayed = retry.json::<Value>().await.unwrap();
    assert_eq!(replayed["id"], id);
    assert_eq!(replayed["dataset_version"], version);
    for changed in [
        request("/v1/runs?request=two", body),
        request(path, &body.replace("retry", "other")),
    ] {
        assert_eq!(data(changed, 422).await["code"], "idempotency_key_reused");
    }

    // Before the format marker, both HTTP and resolved hashes used the
    // same local payload. Changed immutable fields must not read the parts.
    db.execute(
        "UPDATE grad_jobs SET payload=payload-'request_hash_format' WHERE id=$1",
        &[&id],
    )
    .await
    .unwrap();
    db.batch_execute("BEGIN; LOCK TABLE grad_dataset_parts IN ACCESS EXCLUSIVE MODE")
        .await
        .unwrap();
    for altered in [
        body.replace("retry", "different"),
        body.replace("Test/Tiny-Qwen3", "Other/Model"),
        body.replace(r#""name":"#, r#""max_cost_usd":2, "name":"#),
        body.replace(r#""kind":"#, r#""epochs":2, "kind":"#),
    ] {
        let changed = request(path, &altered)
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .expect("mismatch tried to read the locked dataset");
        assert_eq!(changed.status(), 422);
        assert_eq!(
            changed.json::<Value>().await.unwrap()["code"],
            "idempotency_key_reused"
        );
    }
    db.batch_execute("ROLLBACK").await.unwrap();

    // A resumed job's current cap need not equal its original request budget.
    db.execute("UPDATE grad_runs SET max_cost_usd=2 WHERE id=$1", &[&id])
        .await
        .unwrap();
    let digest = hex::encode(Sha256::digest(format!("POST {path}\n{body}")));
    assert_eq!(
        db.execute(
            "UPDATE grad_jobs SET request_hash=$3 WHERE id=$1 AND request_hash=$2",
            &[&id, &digest, &native_hash]
        )
        .await
        .unwrap(),
        1
    );
    let changed = body.replacen('{', r#"{"project":"unknown","#, 1);
    let conflict = data(request(path, &changed), 422).await;
    assert_eq!(conflict["code"], "idempotency_key_reused");
    // A matching legacy request needs the original dataset to verify its hash.
    // An unavailable part is retryable. A known mismatch is still a conflict.
    let dataset_id = dataset["id"].as_str().unwrap();
    let part = "UPDATE grad_dataset_parts SET format=$2 WHERE dataset_id=$1 AND version=1";
    assert_eq!(db.execute(part, &[&dataset_id, &"jsonl"]).await.unwrap(), 1);
    assert_eq!(
        data(request(path, body), 500).await["code"],
        "internal_error"
    );
    let altered = body.replace("retry", "different");
    assert_eq!(
        data(request(path, &altered), 422).await["code"],
        "idempotency_key_reused"
    );
    db.execute(part, &[&dataset_id, &"parquet"]).await.unwrap();

    let native = request(path, body).send().await.unwrap();
    assert_eq!(native.status(), 202);
    assert_eq!(native.headers()["idempotent-replayed"], "true");
    let native = native.json::<Value>().await.unwrap();
    assert_eq!(native["id"], id);
    assert_eq!(native["dataset_version"], version);
    for changed in [
        body.replace("retry", "different"),
        body.replace(r#""name":"#, r#""max_cost_usd":2, "name":"#),
        body.replace("train", "missing"),
    ] {
        assert_eq!(
            data(request(path, &changed), 422).await["code"],
            "idempotency_key_reused"
        );
    }

    // This two-row fixture also used batch 8 under auto@2. The version and
    // calibrated LR source alone change the original native server's hash.
    let mut old = plan["resolved_config"].clone();
    assert_eq!(old["rule_version"], "auto@3");
    old["rule_version"] = json!("auto@2");
    old["lr_source"] = json!(old["lr_source"]
        .as_str()
        .unwrap()
        .replace("auto@3", "auto@2"));
    let old_hash = hex::encode(Sha256::digest(
        json!([dataset["id"], version, old, null]).to_string(),
    ));
    db.execute(
        "UPDATE grad_runs SET resolved_config=$2 WHERE id=$1",
        &[&id, &old],
    )
    .await
    .unwrap();
    db.execute(
        "UPDATE grad_jobs SET request_hash=$2 WHERE id=$1",
        &[&id, &old_hash],
    )
    .await
    .unwrap();
    let retry = request(path, body).send().await.unwrap();
    assert_eq!(retry.status(), 202);
    assert_eq!(retry.headers()["idempotent-replayed"], "true");
    assert_eq!(retry.json::<Value>().await.unwrap()["id"], id);
    let changed = body.replace(r#""kind":"#, r#""batch_size":16, "kind":"#);
    assert_eq!(
        data(request(path, &changed), 422).await["code"],
        "idempotency_key_reused"
    );

    // The previous HTTP server used the original request digest and no executor.
    db.execute(
        "UPDATE grad_jobs SET payload='{}',request_hash=$2 WHERE id=$1",
        &[&id, &digest],
    )
    .await
    .unwrap();
    let existing = data(request(path, body), 202).await;
    assert_eq!(existing["id"], id);
    // Replanning a retry must keep today's quote and surface the original
    // public settings separately, even after the calibration rule changed.
    let mut recovery = data(request(preview, body), 200).await;
    let saved = recovery
        .as_object_mut()
        .unwrap()
        .remove("existing_run_config")
        .unwrap();
    assert_eq!(saved, existing["resolved_config"]);
    assert_eq!(saved["rule_version"], "auto@2");
    assert_eq!(recovery["resolved_config"]["rule_version"], "auto@3");
    let fresh = api
        .post("/v1/runs/plan", &serde_json::from_str(body).unwrap(), 200)
        .await;
    assert_eq!(recovery, fresh);
    assert_eq!(api.get("/v1/runs/counts").await["total"], before + 1);
    assert_eq!(
        data(request("/v1/runs?request=two", body), 422).await["code"],
        "idempotency_key_reused"
    );
    let cancelled = data(
        api.request(Method::POST, &format!("/v1/runs/{id}/cancel")),
        200,
    )
    .await;
    assert_eq!(cancelled["status"], "cancelled");
    assert_eq!(data(request(path, body), 202).await["status"], "cancelled");
}

// The CLI resolves whoami before navigating. The dashboard authenticates with
// listRuns(limit=1), then loads these pages and filters on the same origin.
async fn dashboard(api: &Api) {
    let identity = api.get("/v1/whoami").await;
    assert_eq!(identity["workspace_id"], "local");
    assert_eq!(identity["deployment_mode"], "self-hosted");
    assert!(identity["console_url"].is_null());
    assert_eq!(api.get("/health/ready").await["status"], "ready");
    for path in [
        "/v1/runs?limit=1",
        "/v1/runs?limit=50",
        "/v1/trainers?limit=50",
        "/v1/runs?limit=50&status=cancelled,stopped_budget,stopped_balance",
        "/v1/imports?limit=100&status=queued,running",
        "/v1/evals?limit=100&status=queued,running,awaiting_scores",
    ] {
        let page = api.get(path).await;
        assert_eq!(page["data"], json!([]), "{path}");
        assert_eq!(page.get("next_cursor"), Some(&Value::Null), "{path}");
    }
    let totals = api.get("/v1/runs/counts").await;
    assert_eq!(totals["by_status"]["queued"], 0);
    assert_eq!(totals["by_status"]["running"], 0);
}

async fn reject_managed_nf4(api: &Api, request: &Value) {
    let count = api.get("/v1/runs/counts").await["total"].clone();
    for path in ["/v1/runs/plan", "/v1/runs"] {
        let error = api.post(path, request, 422).await;
        assert_eq!(error["code"], "validation_error");
        assert!(error["detail"]
            .as_str()
            .unwrap()
            .contains("grad train --qlora"));
    }
    assert_eq!(api.get("/v1/runs/counts").await["total"], count);
}

// Simulate the worker side of the HTTP contract in the isolated schema.
async fn publish_and_download(api: &Api, store: &Store, dir: &std::path::Path, request: &Value) {
    let run = api.post("/v1/runs", request, 202).await;
    let claim = store.claim_run("http-test").await.unwrap().unwrap();
    assert_eq!(run["id"], claim.id);
    let path = format!("/v1/runs/{}", claim.id);
    for step in 1..=5 {
        store
            .metric(&claim, &json!({"step":step,"loss":1.0 / f64::from(step)}))
            .await
            .unwrap();
    }
    let curve = api.get(&format!("{path}/metrics?max_points=2")).await;
    assert_eq!(curve["data"].as_array().unwrap().len(), 2);
    assert_eq!(curve["data"][1]["step"], 5);
    assert!(curve["next_cursor"].is_null());
    data(
        api.request(Method::GET, &format!("{path}/metrics?max_points=1")),
        422,
    )
    .await;
    let manifest = json!({
        "provenance":{"source":"run","run_id":claim.id},
        "format":"peft_lora",
        "adapter":{"kind":"lora","rank":4,"alpha":8,"quantization":"nf4"}
    })
    .to_string();
    let mut tar = tar::Builder::new(GzEncoder::new(Vec::new(), Compression::fast()));
    let mut header = tar::Header::new_gnu();
    header.set_size(manifest.len() as u64);
    header.set_cksum();
    tar.append_data(&mut header, "manifest.json", manifest.as_bytes())
        .unwrap();
    let bundle = tar.into_inner().unwrap().finish().unwrap();
    let file = dir.join("bundle.tar.gz");
    std::fs::write(&file, &bundle).unwrap();
    store.complete(&claim, Ok(&file)).await.unwrap();
    assert_eq!(api.get(&path).await["status"], "completed");
    let artifact = api.get("/v1/artifacts/smoke@latest").await;
    assert!(run["project_id"].is_string());
    assert_eq!(artifact["provenance"]["project_id"], run["project_id"]);
    let mut continuation = request.clone();
    continuation["recipe"]["model"] = "smoke@latest".into();
    reject_managed_nf4(api, &continuation).await;
    assert_eq!(
        api.get("/v1/artifacts?name=smoke").await["data"][0],
        artifact
    );
    assert_eq!(api.get("/v1/artifacts?name=other").await["data"], json!([]));
    let downloaded = api
        .request(Method::GET, "/v1/artifacts/smoke@latest/download")
        .send()
        .await
        .unwrap();
    assert_eq!(downloaded.status(), 200);
    assert_eq!(
        downloaded.headers()["x-artifact-sha256"],
        hex::encode(Sha256::digest(&bundle))
    );
    assert_eq!(downloaded.bytes().await.unwrap(), bundle);
    let link = api
        .request(Method::GET, "/v1/artifacts/smoke@latest/download-url")
        .header("host", "unused.invalid")
        .send()
        .await
        .unwrap()
        .json::<Value>()
        .await
        .unwrap();
    let url = link["url"].as_str().unwrap();
    assert!(url.starts_with(&format!("{}/downloads/", api.url)));
    assert_eq!(link["sha256"], artifact["sha256"]);
    let file = api.client.get(url).send().await.unwrap();
    assert_eq!(file.status(), 200);
    assert_eq!(
        file.headers()["content-disposition"],
        format!(
            "attachment; filename=\"{}\"",
            link["filename"].as_str().unwrap()
        )
    );
    assert_eq!(file.bytes().await.unwrap(), bundle);

    // A private reference must never be signed or turned into a local ticket.
    store.db().await.unwrap().execute(
        "UPDATE grad_artifacts SET storage_key='/encrypted/v1/synthetic' WHERE id=$1 AND kind='release'",
        &[&artifact["id"].as_str().unwrap()],
    ).await.unwrap();
    let problem = data(
        api.request(Method::GET, "/v1/artifacts/smoke@latest/download-url"),
        409,
    )
    .await;
    assert_eq!(problem["code"], "artifact_download_url_unavailable");
    assert!(problem["detail"].as_str().unwrap().contains("/download"));
    assert!(problem.get("url").is_none());
}

#[cfg(unix)]
#[tokio::test]
async fn self_hosted_worker_processes_and_fences_jobs() {
    with_database(worker).await;
}

// Run the real server binary so that interpreter overrides stay in the child
// environment. The fixture executable uses only the Python standard library.
#[cfg(unix)]
async fn worker(url: String) {
    use std::{fs, os::unix::fs::PermissionsExt};
    use tokio::{
        process::Command,
        time::{sleep, timeout},
    };

    let tmp = tempfile::tempdir().unwrap();
    let trainer = tmp.path().join("trainer");
    fs::write(&trainer, include_bytes!("fixtures/trainer.py")).unwrap();
    fs::set_permissions(&trainer, fs::Permissions::from_mode(0o700)).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let api = Api {
        url: format!("http://{addr}"),
        key: Uuid::new_v4().to_string(),
        client: Client::builder()
            .timeout(Duration::from_secs(8))
            .build()
            .unwrap(),
    };
    drop(listener);
    let mut server = Command::new(env!("CARGO_BIN_EXE_grad-server"))
        .kill_on_drop(true)
        .env_clear()
        .envs(std::env::vars_os().filter(|(k, _)| k == "LLVM_PROFILE_FILE"))
        .envs(std::env::var_os("GRAD_TEST_REDIS_URL").map(|url| ("REDIS_URL", url)))
        .env("PATH", std::env::var_os("PATH").unwrap())
        .env("PORT", addr.port().to_string())
        .env("DATABASE_URL", &url)
        .env("ADMIN_API_KEY_HASH", hex::encode(Sha256::digest(&api.key)))
        .env("GRAD_STORAGE_DIR", tmp.path())
        .env("METRICS_TOKEN", grad_test_stack::METRICS_TOKEN)
        .env("GRAD_LOCAL_WORKER", "1")
        .env("GRAD_DEV_MODELS", "1")
        .env("GRAD_TRAINER_PYTHON", &trainer)
        .env("GRAD_TRAINER_DEVICE", "cpu")
        .env(
            "GRAD_LOCAL_DEVICE_INFO",
            r#"{"id":"cpu","name":"Fixture CPU"}"#,
        )
        .spawn()
        .unwrap();
    timeout(Duration::from_secs(15), async {
        loop {
            assert!(
                server.try_wait().unwrap().is_none(),
                "server exited during startup"
            );
            if api
                .client
                .get(format!("{}/health/ready", api.url))
                .send()
                .await
                .is_ok_and(|r| r.status().is_success())
            {
                break;
            }
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("server startup timed out");

    api.post(
        "/v1/datasets/demo/records",
        &json!({"records":[{"prompt":"hello","completion":"world"}]}),
        200,
    )
    .await;
    let request = |name: &str| json!({"dataset":"demo","name":name,"recipe":{"kind":"sft","model":"test/tiny-qwen3"}});
    let plan = api.post("/v1/runs/plan", &request("success"), 200).await;
    assert!(plan["warnings"][0]
        .as_str()
        .unwrap()
        .contains("Fixture CPU (cpu)"));

    // The same worker must be able to claim another job once the server
    // accepts the cancelled attempt’s final usage and closes its lease.
    for (name, expected) in [
        ("cancel", "cancelled"),
        ("success", "completed"),
        ("budget", "stopped_budget"),
        ("malformed", "failed"),
    ] {
        let run = api.post("/v1/runs", &request(name), 202).await;
        let path = format!("/v1/runs/{}", run["id"].as_str().unwrap());
        let final_run = timeout(Duration::from_secs(12), async {
            loop {
                let current = api.get(&path).await;
                if !matches!(current["status"].as_str(), Some("running" | "queued")) {
                    break current;
                }
                if name == "cancel" && current["current_step"] == 1 {
                    break data(api.request(Method::POST, &format!("{path}/cancel")), 200).await;
                }
                sleep(Duration::from_millis(80)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("worker timed out processing {name}"));
        assert_eq!(final_run["status"], expected, "{name}");
        let points = api.get(&format!("{path}/metrics")).await;
        if name == "malformed" {
            assert_eq!(points["data"], json!([]));
        } else {
            assert_eq!(points["data"][0]["loss"], 0.125);
        }
        if name == "success" {
            let artifact = api.get("/v1/artifacts/success@latest").await;
            assert_eq!(artifact["run_id"], run["id"]);
            assert_eq!(artifact["id"], final_run["artifact_id"]);
        } else {
            assert!(final_run["artifact_id"].is_null());
        }
    }
    // Each run's outcome, with the TypeScript server's names, labels and buckets.
    let metrics = api
        .client
        .get(format!("{}/metrics", api.url))
        .bearer_auth(grad_test_stack::METRICS_TOKEN)
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let bounds = [
        "10", "30", "60", "300", "600", "1800", "3600", "7200", "14400", "28800", "86400",
        "172800", "+Inf",
    ];
    for status in ["cancelled", "completed", "stopped_budget", "failed"] {
        let tags = format!(r#"kind="train",recipe_kind="sft",status="{status}""#);
        let buckets: Vec<_> = metrics
            .lines()
            .filter_map(|l| {
                l.strip_prefix(&format!("grad_job_duration_seconds_bucket{{{tags},le=\""))
            })
            .map(|l| l.split('"').next().unwrap())
            .collect();
        assert_eq!(buckets, bounds, "{status} buckets in {metrics}");
        let count = format!("grad_job_duration_seconds_count{{{tags}}} 1");
        assert!(
            metrics.lines().any(|l| l == count),
            "{count} missing from {metrics}"
        );
    }
    let failures = metrics
        .lines()
        .filter(|l| l.starts_with("grad_job_failures_total{") && !l.ends_with(" 0"))
        .collect::<Vec<_>>();
    assert_eq!(
        failures,
        [r#"grad_job_failures_total{kind="train",recipe_kind="sft",error_code="job_error"} 1"#]
    );
    // Stop the server while a job is still leased. The worker must be able to
    // give it back immediately instead of waiting for lease expiry on restart.
    let run = api.post("/v1/runs", &request("drain"), 202).await;
    let id = run["id"].as_str().unwrap();
    let path = format!("/v1/runs/{id}");
    timeout(Duration::from_secs(12), async {
        while api.get(&path).await["current_step"] != 1 {
            sleep(Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("drain job was never claimed");
    assert!(!tmp.path().join("database").exists());
    let pid = rustix::process::Pid::from_raw(server.id().unwrap() as i32).unwrap();
    rustix::process::kill_process(pid, rustix::process::Signal::TERM).unwrap();
    let status = timeout(Duration::from_secs(5), server.wait())
        .await
        .unwrap()
        .unwrap();
    assert!(status.success());
    let store = Store::connect(&url).await.unwrap();
    let job = store.run("local", id).await.unwrap().unwrap();
    assert_eq!(job["status"], "queued", "{job}");
}

async fn control(api: &Api) {
    let body = json!({"name":"reader","scopes":["runs:read","runs:read"]});
    let create = || {
        api.request(Method::POST, "/v1/keys")
            .header("idempotency-key", "one-key")
            .json(&body)
    };
    let issued = data(create(), 201).await;
    let key = issued["secret"].as_str().unwrap();
    let id = issued["key"]["id"].as_str().unwrap();
    assert_eq!(issued["key"]["scopes"], json!(["runs:read"]));
    data(create(), 409).await;
    let listed = api.get("/v1/keys").await;
    assert!(!listed.to_string().contains(key));
    assert_eq!(listed["data"][0], issued["key"]);
    let path = format!("/v1/keys/{id}");
    assert_eq!(api.get(&path).await, issued["key"]);
    let limited = |route: &str| {
        api.client
            .get(format!("{}{route}", api.url))
            .bearer_auth(key)
    };
    data(limited("/v1/keys"), 403).await;
    data(limited("/v1/runs"), 200).await;
    let usage = data(
        limited("/v1/usage/summary?group_by=month&from=2026-01-01&to=2026-01-31"),
        200,
    )
    .await;
    assert_eq!(usage["tokens"], 0);
    assert_eq!(usage["groups"], json!([]));
    assert_eq!(usage["group_by"], "month");
    assert_eq!(api.get("/v1/usage").await["data"], json!([]));
    data(api.request(Method::DELETE, &path), 200).await;
    data(limited("/v1/runs"), 401).await;

    // No scopes (today's `grad keys create`) is an admin key; expiry is Cloud-only.
    let admin = data(
        api.request(Method::POST, "/v1/keys")
            .json(&json!({"name":"full"})),
        201,
    )
    .await;
    assert_eq!(admin["key"]["scopes"], json!(["admin"]));
    let full = admin["secret"].as_str().unwrap();
    data(
        api.client
            .get(format!("{}/v1/keys", api.url))
            .bearer_auth(full),
        200,
    )
    .await;
    for body in [
        json!({"name":"empty","scopes":[]}),
        json!({"name":"null","scopes":null}),
        json!({"name":"expiring","expires_at":"2099-01-01T00:00:00Z"}),
    ] {
        data(api.request(Method::POST, "/v1/keys").json(&body), 422).await;
    }
}
