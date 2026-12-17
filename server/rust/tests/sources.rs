//! Exercise local integration encryption and the authenticated provider worker
//! flow using a separate server process with an ephemeral, synthetic key.
use base64::{engine::general_purpose::STANDARD, Engine};
use reqwest::{Client, RequestBuilder};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::time::Duration;
use tokio::{net::TcpListener, process::Command};
use uuid::Uuid;

async fn response(request: RequestBuilder, code: u16) -> Value {
    let res = request.send().await.unwrap();
    let status = res.status();
    let path = res.url().path().to_owned();
    let data: Value = res.json().await.unwrap();
    assert_eq!(status.as_u16(), code, "{path} {}", data["code"]);
    data
}

#[tokio::test]
async fn source_credentials_are_bound_only_to_eligible_workers() {
    with_key(
        STANDARD.encode(Sha256::digest(Uuid::new_v4().as_bytes())),
        true,
    )
    .await;
}

#[tokio::test]
async fn invalid_encryption_key_disables_credentials_but_keeps_api_available() {
    with_key("invalid-placeholder".into(), false).await;
}

async fn with_key(key: String, valid: bool) {
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
    let (client, connection) = tokio_postgres::connect(&url, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(connection);
    let schema = format!("grad_sources_{}", Uuid::new_v4().simple());
    client
        .batch_execute(&format!("CREATE SCHEMA {schema}"))
        .await
        .unwrap();
    let sep = if url.contains('?') { '&' } else { '?' };
    let outcome = tokio::spawn(exercise(
        format!("{url}{sep}options=-csearch_path%3D{schema}"),
        key,
        valid,
    ))
    .await;
    client
        .batch_execute(&format!("DROP SCHEMA {schema} CASCADE"))
        .await
        .unwrap();
    outcome.unwrap();
}

async fn exercise(url: String, key: String, valid: bool) {
    let directory = tempfile::tempdir().unwrap();
    let worker = Uuid::new_v4().to_string();
    let admin = Uuid::new_v4().to_string();
    let port = TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut child = Command::new(env!("CARGO_BIN_EXE_grad-server"))
        .kill_on_drop(true)
        .env_clear()
        .envs(std::env::vars_os().filter(|(k, _)| k == "LLVM_PROFILE_FILE"))
        .env("DATABASE_URL", url)
        .env("PORT", port.to_string())
        .env("HOST", "127.0.0.1")
        .env("GRAD_STORAGE_DIR", directory.path())
        .env("GRAD_SECRETS_KEY", key)
        .env("TRAINER_API_KEY", &worker)
        .env("ADMIN_API_KEY_HASH", hex::encode(Sha256::digest(&admin)))
        .spawn()
        .unwrap();
    let base = format!("http://127.0.0.1:{port}");
    let client = Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(8))
        .build()
        .unwrap();
    tokio::time::timeout(Duration::from_secs(15), async {
        loop {
            if client
                .get(format!("{base}/health/ready"))
                .send()
                .await
                .is_ok_and(|r| r.status().is_success())
            {
                break;
            }
            assert!(
                child.try_wait().unwrap().is_none(),
                "server exited during startup"
            );
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .unwrap();
    let post = |path: &str| client.post(format!("{base}/v1/{path}")).bearer_auth(&admin);
    let get = |path: &str| client.get(format!("{base}/v1/{path}")).bearer_auth(&admin);
    let patch = |path: &str| {
        client
            .patch(format!("{base}/v1/{path}"))
            .bearer_auth(&admin)
    };
    let internal = |path: &str| {
        client
            .post(format!("{base}/v1/trainer-jobs/{path}"))
            .bearer_auth(&worker)
    };
    let spec = json!({"provider":"langfuse","credentials":{"public_key":"example","secret_key":"original-test-value"}});
    if !valid {
        let error = response(post("integrations").json(&spec), 503).await;
        assert_eq!(error["code"], "secrets_unavailable");
        response(get("datasets"), 200).await;
        let content = b"{}";
        let ticket = response(
            post("uploads").json(&json!({
                "purpose":"dataset_import","filename":"local.jsonl",
                "sha256":hex::encode(Sha256::digest(content)),"size_bytes":content.len()
            })),
            201,
        )
        .await;
        client
            .put(format!("{base}{}", ticket["url"].as_str().unwrap()))
            .body(content.to_vec())
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap();
        child.kill().await.unwrap();
        return;
    }
    let created = response(post("integrations").json(&spec), 201).await;
    assert!(!created.to_string().contains("original-test-value"));
    assert_eq!(created["name"], "langfuse");
    response(
        patch("integrations/langfuse").json(
            &json!({"host":"https://example.test","credentials":{"secret_key":"new-test-value"}}),
        ),
        422,
    )
    .await;
    response(
        patch("integrations/langfuse")
            .json(&json!({"credentials":{"secret_key":"new-test-value"}})),
        200,
    )
    .await;
    let page = response(get("integrations?provider=langfuse&limit=1"), 200).await;
    assert_eq!(page["data"][0]["id"], created["id"]);
    let src = json!({"provider":{"integration":"langfuse","filters":{"tags":"test"}}});
    let created = response(post("datasets/trace-set/sources").json(&src), 201).await;
    assert_eq!(created["provider"]["filters"]["tags"], json!(["test"]));
    let path = format!("sources/{}", created["id"].as_str().unwrap());
    assert_eq!(
        response(get("sources?dataset=trace-set"), 200).await["data"][0]["id"],
        created["id"]
    );
    let limits = json!({"sample_rate":0.5,"max_records_per_sync":8,"max_records_per_day":10,"version_interval":30,"schedule":"0 0 * * 1",
        "filters":{"has_feedback":true,"min_score":{"quality":1.0},"metadata":{"cluster":1},"from":"2026-01-01T00:00:00Z"}});
    let changed = response(patch(&path).json(&limits), 200).await;
    assert_eq!(changed["sample_rate"], 0.5);
    assert!(changed["next_sync_at"].is_string());
    for (body, code) in [
        (
            json!({"filters":{"unsupported":true}}),
            "source_filter_unsupported",
        ),
        (
            json!({"filters":{"min_score":"good"}}),
            "source_filter_invalid",
        ),
        (json!({"schedule":"0 1 32 * 0"}), "invalid_schedule"),
    ] {
        assert_eq!(response(patch(&path).json(&body), 422).await["code"], code);
    }
    for (provider, status, code) in [
        (
            json!({"kind":"unknown"}),
            422,
            "source_provider_unsupported",
        ),
        (json!({"kind":"gradiated"}), 501, "source_unavailable"),
        (json!({"kind":"braintrust"}), 422, "source_project_required"),
        (
            json!({"integration":"absent"}),
            422,
            "integration_not_found",
        ),
        (
            json!({"integration":"langfuse","kind":"langsmith"}),
            422,
            "integration_provider_mismatch",
        ),
    ] {
        let refusal = response(
            post("datasets/trace-set/sources").json(&json!({"provider":provider})),
            status,
        )
        .await;
        assert_eq!(refusal["code"], code);
    }
    response(
        post(&format!("{path}/sync")).json(&json!({"full":true,"replay":true})),
        422,
    )
    .await;
    response(
        post(&format!("{path}/sync")).json(&json!({"from":"2026-02-01T00:00:00Z"})),
        422,
    )
    .await;
    let job = response(post(&format!("{path}/sync")).json(&json!({})), 202).await;
    let id = job["id"].as_str().unwrap();
    let claim = json!({"worker_id":"test","kinds":["import"],"lease_seconds":60});
    let leased = response(internal("claim").json(&claim), 200).await;
    assert_eq!(leased["job"]["id"], id);
    assert!(leased["job"]["import"]["source"]["secret"] == "example:new-test-value");
    let records = json!({"worker_id":"test","attempt":1,"version":0,"ids":["x"]});
    let empty = response(
        internal(&format!("{id}/source-records")).json(&records),
        200,
    )
    .await;
    assert_eq!(empty["records"], json!([]));
    // A concurrent push invalidates even a no-op sync's checkpoint.
    response(
        post("datasets/trace-set/records").json(&json!({"records":[
            {"id":"x","prompt":"A concurrent push","completion":"new"}
        ]})),
        200,
    )
    .await;
    let mut done = json!({"worker_id":"test","attempt":1,"status":"completed","import_summary":{"dataset_version":0,"watermark":{"test":"private-checkpoint"},"traces":1}});
    let stale = response(internal(&format!("{id}/complete")).json(&done), 409).await;
    assert_eq!(stale["code"], "source_dataset_version_changed");
    let retry = json!({"worker_id":"test","attempt":1,"status":"abandoned","error_code":"source_dataset_busy","reason":"worker_error"});
    response(internal(&format!("{id}/complete")).json(&retry), 200).await;
    let claimed = response(internal("claim").json(&claim), 200).await;
    let source = &claimed["job"]["import"]["source"];
    assert_eq!(source["dataset_version"], 1);
    assert!(source["watermark"].is_null());
    done["attempt"] = json!(2);
    done["import_summary"]["dataset_version"] = json!(1);
    let completed = response(internal(&format!("{id}/complete")).json(&done), 200).await;
    assert_eq!(completed["import"]["dataset_version"], Value::Null);
    for url in [&path, "integrations/langfuse", &format!("imports/{id}")] {
        let public = response(get(url), 200).await.to_string();
        assert!(!public.contains("new-test-value") && !public.contains("private-checkpoint"));
    }
    let delete = |path: &str| {
        client
            .delete(format!("{base}/v1/{path}"))
            .bearer_auth(&admin)
    };
    let blocked = response(delete("integrations/langfuse"), 409).await;
    assert_eq!(blocked["code"], "integration_in_use");
    assert_eq!(blocked["used_by"]["sources"][0]["id"], created["id"]);
    assert_eq!(delete(&path).send().await.unwrap().status(), 204);
    assert_eq!(
        delete("integrations/langfuse")
            .send()
            .await
            .unwrap()
            .status(),
        204
    );
    response(get("integrations/langfuse"), 404).await;
    // The test provider receives only a probe with its own configured binding.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let host = format!("http://{}", listener.local_addr().unwrap());
    let router = axum::Router::new().route(
        "/api/v1/sessions",
        axum::routing::get(|headers: axum::http::HeaderMap| async move {
            if headers
                .get("x-api-key")
                .is_some_and(|k| k == "probe-fixture")
            {
                axum::http::StatusCode::OK
            } else {
                axum::http::StatusCode::UNAUTHORIZED
            }
        }),
    );
    let mock = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    response(
        post("integrations").json(
            &json!({"provider":"langsmith","host":host,"credentials":{"api_key":"probe-fixture"}}),
        ),
        201,
    )
    .await;
    let probe = response(post("integrations/langsmith/test"), 200).await;
    assert_eq!(probe["status"], "active");
    mock.abort();
    // A provider-style file requires the worker's auto-detect parser. A strict
    // synchronous push of the same input would reject the question/answer keys.
    let content = br#"{"question":"2+2?","answer":"4"}"#;
    let sha = hex::encode(Sha256::digest(content));
    let ticket = response(
        post("uploads").json(&json!({
            "purpose":"dataset_import","filename":"questions.jsonl",
            "sha256":sha,"size_bytes":content.len()
        })),
        201,
    )
    .await;
    client
        .put(format!("{base}{}", ticket["url"].as_str().unwrap()))
        .body(content.to_vec())
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    let source = json!({"source":{"kind":"upload","upload_id":sha,"format":"jsonl"}});
    let queued = response(post("datasets/questions/imports").json(&source), 202).await;
    assert_eq!(queued["status"], "queued");
    let retry = response(post("datasets/questions/imports").json(&source), 202).await;
    assert_eq!(retry["id"], queued["id"]);
    let claimed = response(internal("claim").json(&claim), 200).await;
    assert_eq!(claimed["job"]["id"], queued["id"]);
    let spec = &claimed["job"]["import"];
    assert_eq!(spec["connector"], "auto");
    assert_eq!(spec["source"]["format"], "jsonl");
    let bytes = client
        .get(spec["source"]["download_url"].as_str().unwrap())
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .bytes()
        .await
        .unwrap();
    assert_eq!(&bytes[..], content);
    dataset_views(&client, &base, &admin).await;
    bundles(&client, &base, &admin).await;
    #[cfg(unix)]
    {
        let pid = rustix::process::Pid::from_raw(child.id().unwrap() as i32).unwrap();
        rustix::process::kill_process(pid, rustix::process::Signal::TERM).unwrap();
        assert!(tokio::time::timeout(Duration::from_secs(8), child.wait())
            .await
            .unwrap()
            .unwrap()
            .success());
    }
    #[cfg(not(unix))]
    child.kill().await.unwrap();
}

async fn dataset_views(client: &Client, base: &str, admin: &str) {
    let post = |path: &str| {
        client
            .post(format!("{base}/v1/datasets/{path}"))
            .bearer_auth(admin)
    };
    let get = |path: &str| {
        client
            .get(format!("{base}/v1/datasets/{path}"))
            .bearer_auth(admin)
    };
    let create = |name: &str| {
        client
            .post(format!("{base}/v1/datasets"))
            .bearer_auth(admin)
            .header("idempotency-key", "retry")
            .json(&json!({"name":name}))
    };
    let created = response(create("train"), 201).await;
    let replay = create("train").send().await.unwrap();
    assert_eq!(replay.status(), 201);
    assert_eq!(replay.headers()["idempotent-replayed"], "true");
    assert_eq!(replay.json::<Value>().await.unwrap()["id"], created["id"]);
    response(create("second"), 422).await;
    let records = json!({"records":[
        {"id":"left","prompt":"How many?","completion":"One","metadata":{"topic":"math"},"scores":{"good":true},"raw":{"source":"fixture"}},
        {"id":"right","prompt":"How far?","completion":"Here","scores":{"good":0}}
    ]});
    let pushed = response(post("train/records").json(&records), 200).await;
    assert_eq!(pushed["record_count"], 2);
    let versions = response(get("train/versions"), 200).await;
    assert_eq!(versions["data"][0]["version"], 1);
    let preview = response(post("train/render").json(&json!({"limit":1})), 200).await;
    assert_eq!(preview["examples"].as_array().unwrap().len(), 1);
    assert_eq!(preview["token_counts"], "estimated");
    response(post("train/render").json(&json!({"limit":0})), 422).await;
    let filter = json!({"name":"small","version":1,"scores":{"good":">=1"},"metadata":{"topic":"math"},"sample":{"seed":81,"size":1}});
    let small = response(post("train/filter").json(&filter), 201).await;
    assert_eq!(small["record_count"], 1);
    assert_eq!(
        response(post("train/filter").json(&filter), 200).await["id"],
        small["id"]
    );
    response(
        post("train/filter").json(&json!({"scores":{"good":"invalid"}})),
        422,
    )
    .await;
    for format in ["jsonl", "parquet"] {
        let export = response(
            post("small/exports").json(&json!({"version":1,"format":format})),
            202,
        )
        .await;
        assert_eq!(export["status"], "completed");
        let page = response(
            get(&format!("small/exports/{}", export["id"].as_str().unwrap())),
            200,
        )
        .await;
        let file = &page["files"][0];
        assert!(file.get("key").is_none());
        let url = reqwest::Url::parse(base)
            .unwrap()
            .join(file["url"].as_str().unwrap())
            .unwrap();
        let data = client
            .get(url)
            .send()
            .await
            .unwrap()
            .error_for_status()
            .unwrap()
            .bytes()
            .await
            .unwrap();
        let records = if format == "jsonl" {
            let gzip = flate2::read::GzDecoder::new(data.as_ref());
            vec![serde_json::from_reader::<_, Value>(gzip).unwrap()]
        } else {
            grad_store::decode_segment(data.to_vec()).await.unwrap()
        };
        assert_eq!(records.len(), 1);
        assert!(records[0].get("raw").is_none());
    }
    assert_eq!(
        client
            .delete(format!("{base}/v1/datasets/small"))
            .bearer_auth(admin)
            .send()
            .await
            .unwrap()
            .status(),
        204
    );
    response(get("small"), 404).await;
    let hf = json!({"source":{"kind":"hf","repo":"example/sample"}});
    let job = response(post("train/imports").json(&hf), 202).await;
    assert_eq!(job["source"]["split"], "train");
    response(
        post("train/imports").json(&json!({"source":{"kind":"hf","repo":"bad/path/parts"}})),
        422,
    )
    .await;
    let benchmark = response(
        post("tests/imports")
            .json(&json!({"source":{"kind":"benchmark","benchmark":"gsm8k","limit":10}})),
        202,
    )
    .await;
    assert_eq!(benchmark["source"]["limit"], 10);
}

async fn bundles(client: &Client, base: &str, admin: &str) {
    let post = |path: &str| client.post(format!("{base}/v1/{path}")).bearer_auth(admin);
    let get = |path: &str| client.get(format!("{base}/v1/{path}")).bearer_auth(admin);
    let mut tar = tar::Builder::new(flate2::write::GzEncoder::new(
        vec![],
        flate2::Compression::fast(),
    ));
    for (name, data) in [
        (
            "task.toml",
            "[metadata]\nname = 'task'\n[agent]\ntimeout_sec = 33\n",
        ),
        ("instruction.md", "Complete a task."),
        ("solution/solve.sh", "hidden-test-marker"),
        ("environment/compose.yml", "services: {}"),
    ] {
        let mut h = tar::Header::new_gnu();
        h.set_mode(0o644);
        h.set_size(data.len() as u64);
        h.set_cksum();
        tar.append_data(&mut h, name, data.as_bytes()).unwrap();
    }
    let bytes = tar.into_inner().unwrap().finish().unwrap();
    let bundle = json!({"name":"test-env","bundle_tar_gz_b64":STANDARD.encode(&bytes)});
    let env = response(post("environments").json(&bundle), 201).await;
    assert_eq!(env["format"], "harbor");
    assert_eq!(env["tasks_meta"][0]["name"], "task");
    assert!(!env.to_string().contains("hidden-test-marker"));
    let page = response(get("environments?name=test-env"), 200).await;
    assert_eq!(page["data"][0]["id"], env["id"]);
    let info = response(get("environments/test-env@v1?include_bundle_url=true"), 200).await;
    assert!(info.get("bundle_key").is_none());
    let url = reqwest::Url::parse(base)
        .unwrap()
        .join(info["bundle_url"].as_str().unwrap())
        .unwrap();
    assert_eq!(
        client.get(url).send().await.unwrap().bytes().await.unwrap(),
        bytes
    );
    let deleted = response(
        client
            .delete(format!("{base}/v1/environments/test-env"))
            .bearer_auth(admin),
        200,
    )
    .await;
    assert_eq!(deleted["deleted"], true);
    response(get("environments/test-env"), 404).await;
    response(
        post("environments").json(&json!({"name":"invalid","bundle_tar_gz_b64":"invalid"})),
        422,
    )
    .await;
    let png = b"\x89PNG\r\n\x1a\n".to_vec();
    let image = response(
        post("media")
            .header("content-type", "image/png")
            .body(png.clone()),
        201,
    )
    .await;
    assert_eq!(
        response(
            get(&format!("media/{}", image["id"].as_str().unwrap())),
            200
        )
        .await,
        image
    );
    let inline = json!({"kind":"image","mime":"image/png","data":STANDARD.encode(png)});
    assert_eq!(response(post("media").json(&inline), 201).await, image);
    response(
        post("media")
            .header("content-type", "image/png")
            .body("bad"),
        422,
    )
    .await;
}
