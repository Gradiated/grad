mod encrypted_dataset;

use std::fs;

use axum::{
    body::{to_bytes, Body},
    http::{header, Method, Request, StatusCode},
    response::Response,
    Router,
};
use flate2::{write::GzEncoder, Compression};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tower::ServiceExt;

use super::*;

struct Fixture {
    app: Router,
    draining: std::sync::Arc<std::sync::atomic::AtomicBool>,
    tmp: tempfile::TempDir,
}

impl Fixture {
    fn new() -> Self {
        Self::with_origins("", "postgres://127.0.0.1:1/grad?sslmode=disable")
    }

    fn with_origins(origins: &str, url: &str) -> Self {
        Self::configured(origins, url, |_| {})
    }

    fn configured(origins: &str, url: &str, configure: impl FnOnce(&mut Config)) -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let ui = tmp.path().join("ui");
        fs::create_dir_all(ui.join("assets")).unwrap();
        fs::write(ui.join("index.html"), "<main>Grad</main>").unwrap();
        fs::write(ui.join("assets/entry.js"), "// demo").unwrap();
        fs::write(ui.join("private"), "never served").unwrap();
        let mut config = Config::new(url.into(), &hex::encode(Sha256::digest("fixture-key")))
            .unwrap()
            .with_storage_dir(tmp.path().to_owned());
        let store = Store::connect_lazy(&config.database_url)
            .unwrap()
            .with_blob_dir(tmp.path());
        config.workers =
            auth::worker_keys(&|k| (k == "TRAINER_API_KEY").then(|| "managed-fixture".into()))
                .unwrap();
        config.ui_dir = Some(ui);
        configure(&mut config);
        let draining = config.draining.clone();
        let (app, _) = router(
            store,
            internal::WorkerAuth::from_env(&config).unwrap(),
            config,
            origins,
            Default::default(),
            access_audit::Writer::start().unwrap(),
        )
        .unwrap();
        Self { app, draining, tmp }
    }

    async fn send(&self, req: Request<Body>) -> Response {
        self.app.clone().oneshot(req).await.unwrap()
    }

    async fn api(&self, path: &str, body: Value) -> Response {
        let mut req = Request::builder()
            .uri(path)
            .header(header::AUTHORIZATION, "Bearer fixture-key");
        if !body.is_null() {
            req = req
                .method(Method::POST)
                .header(header::CONTENT_TYPE, "application/json");
        }
        self.send(
            req.body(if body.is_null() {
                Body::empty()
            } else {
                Body::from(body.to_string())
            })
            .unwrap(),
        )
        .await
    }
}

async fn data(response: Response) -> Value {
    serde_json::from_slice(&to_bytes(response.into_body(), 1024 * 1024).await.unwrap()).unwrap()
}

#[tokio::test]
async fn authenticated_reads_reach_the_outer_audit_writer_with_final_status() {
    let fixture = Fixture::new();
    for (path, operation) in [
        (
            "/v1/datasets/private/records?limit=invalid",
            "dataset.records",
        ),
        ("/v1/trainers/private/sessions", "trainer.sessions"),
        (
            "/v1/trainers/private/sessions/private/trajectories",
            "trainer.trajectories",
        ),
    ] {
        let response = fixture.api(path, Value::Null).await;
        let event = response
            .extensions()
            .get::<Value>()
            .expect("missing audit event");
        assert_eq!(event["operation"], operation);
        assert_eq!(event["status"], response.status().as_u16());
        if operation == "dataset.records" {
            assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        }
        assert!(event["returned_workspace_id"].is_null());
        assert!(!event.to_string().contains("private"));
    }
}

#[tokio::test]
async fn api_requires_an_unambiguous_bearer_and_propagates_request_ids() {
    let fixture = Fixture::new();
    for keys in [
        vec![],
        vec!["Basic no"],
        vec!["Bearer first", "Bearer second"],
    ] {
        let mut req = Request::builder()
            .uri("/v1/base-models")
            .header("x-request-id", "test.req-1");
        for key in keys {
            req = req.header(header::AUTHORIZATION, key);
        }
        let response = fixture.send(req.body(Body::empty()).unwrap()).await;
        assert_eq!(response.status(), 401);
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "application/problem+json"
        );
        assert_eq!(response.headers()["x-request-id"], "test.req-1");
        let body = data(response).await;
        assert_eq!(body["request_id"], "test.req-1");
        assert_eq!(body["code"], "unauthorized");
    }
    let models = data(fixture.api("/v1/base-models", Value::Null).await).await;
    assert!(!models["data"].as_array().unwrap().is_empty());
    assert!(!models["data"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["id"] == "test/tiny-qwen3"));
    let malformed = fixture.api("/v1/runs?limit=no", Value::Null).await;
    assert_eq!(malformed.status(), 422);
    assert_eq!(data(malformed).await["code"], "validation_error");
    assert_eq!(
        fixture
            .api("/v1/runs?status=unknown", Value::Null)
            .await
            .status(),
        422
    );
    assert_eq!(
        fixture
            .api("/v1/runs/missing/metrics?after_step=-2", Value::Null)
            .await
            .status(),
        422
    );
    assert_eq!(fixture.api("/v1/unknown", Value::Null).await.status(), 501);
    assert_eq!(
        fixture
            .api(
                "/v1/datasets/abc/records",
                json!({"records":[{"bad":"field"}]})
            )
            .await
            .status(),
        422
    );
    assert_eq!(
        fixture
            .api("/v1/datasets/abc/records", json!({"records":[]}))
            .await
            .status(),
        422
    );
    assert_eq!(
        fixture
            .api("/v1/runs/plan", json!({"dataset":"../unsafe"}))
            .await
            .status(),
        422
    );
    assert_eq!(fixture.api("/health/live", Value::Null).await.status(), 200);
    let ready = fixture.api("/health/ready", Value::Null).await;
    assert_eq!(ready.status(), 503);
    assert_eq!(data(ready).await["code"], "store_unavailable");
    // A draining replica says so, apart from a store outage.
    fixture
        .draining
        .store(true, std::sync::atomic::Ordering::Release);
    let ready = fixture.api("/health/ready", Value::Null).await;
    assert_eq!(ready.status(), 503);
    assert_eq!(data(ready).await["code"], "shutting_down");
}

#[tokio::test]
async fn browser_fallback_preserves_asset_headers_and_never_masks_api_errors() {
    let fixture = Fixture::new();
    let nav = |url: &str| {
        Request::builder()
            .uri(url)
            .header(header::ACCEPT, "text/html")
            .body(Body::empty())
            .unwrap()
    };
    for path in [
        "/",
        "/runs",
        "/runs?status=active",
        "/settings",
        "/datasets",
        "/artifacts",
    ] {
        let response = fixture.send(nav(path)).await;
        assert_eq!(response.status(), 200);
        let body = to_bytes(response.into_body(), 1024).await.unwrap();
        assert_eq!(body, "<main>Grad</main>");
    }
    for (url, accept, expected) in [
        ("/", "*/*", 200),
        ("/", "application/json", 404),
        ("/runs", "*/*", 404),
    ] {
        let req = Request::builder()
            .uri(url)
            .header(header::ACCEPT, accept)
            .body(Body::empty())
            .unwrap();
        assert_eq!(fixture.send(req).await.status(), expected);
    }
    let res = fixture.send(nav("/runs/test")).await;
    assert_eq!(res.status(), 200);
    assert_eq!(res.headers()[header::CACHE_CONTROL], "no-cache");
    assert!(res.headers().contains_key(header::CONTENT_SECURITY_POLICY));
    let entry = fixture.send(nav("/assets/entry.js")).await;
    assert_eq!(
        entry.headers()[header::CONTENT_TYPE],
        "text/javascript; charset=utf-8"
    );
    assert!(entry.headers()[header::CACHE_CONTROL]
        .to_str()
        .unwrap()
        .contains("immutable"));
    let cached = Request::builder()
        .uri("/assets/entry.js")
        .header(header::IF_NONE_MATCH, entry.headers()[header::ETAG].clone())
        .body(Body::empty())
        .unwrap();
    assert_eq!(fixture.send(cached).await.status(), 304);
    for path in [
        "/health/missing",
        "/assets/missing.js",
        "/internal/admin",
        "/metrics",
    ] {
        assert_eq!(fixture.send(nav(path)).await.status(), 404);
    }
    assert_eq!(fixture.send(nav("/v1/no")).await.status(), 401);
    assert_eq!(fixture.send(nav("/downloads/missing")).await.status(), 403);
    assert_eq!(fixture.api("/private", Value::Null).await.status(), 404);
}

#[tokio::test]
async fn upload_ticket_is_bound_to_the_authenticated_workspace_size_and_digest() {
    isolated_database(exercise_upload).await;
}

pub(crate) async fn isolated_database<F: std::future::Future<Output = ()> + Send + 'static>(
    exercise: fn(String, String) -> F,
) {
    let Ok(url) = std::env::var("GRAD_TEST_DATABASE_URL") else {
        return;
    };
    let admin = Store::connect(&url).await.unwrap();
    let schema = format!("grad_uploads_{}", uuid::Uuid::new_v4().simple());
    let client = admin.client().await.unwrap();
    client
        .batch_execute(&format!("CREATE SCHEMA {schema}"))
        .await
        .unwrap();
    let sep = if url.contains('?') { '&' } else { '?' };
    let url = format!("{url}{sep}options=-csearch_path%3D{schema}");
    let outcome = tokio::spawn(exercise(url, schema.clone())).await;
    client
        .batch_execute(&format!("DROP SCHEMA {schema} CASCADE"))
        .await
        .unwrap();
    outcome.unwrap();
}

#[tokio::test]
async fn local_uploads_queue_only_for_eligible_import_workers() {
    isolated_database(exercise_local_import).await;
}

async fn exercise_local_import(url: String, schema: String) {
    let store = Store::connect(&url).await.unwrap();
    store.migrate().await.unwrap();
    store.client().await.unwrap().batch_execute(
        "CREATE FUNCTION grad_lookup_key_v1(bytea)
         RETURNS TABLE(workspace_id text,role text,status text,scopes text[],actor text,expires_at timestamptz)
         LANGUAGE sql AS $$ SELECT 'local'::text,'admin'::text,'active'::text,NULL::text[],
         'fixture'::text,NULL::timestamptz WHERE $1=sha256('fixture-key'::bytea) $$"
    ).await.unwrap();
    for (name, cloud_mode, cpu_worker, expected) in [
        ("legacy-cloud", true, false, "completed"),
        ("cpu-cloud", true, true, "queued"),
        ("legacy-local", false, false, "queued"),
    ] {
        let fixture = Fixture::configured("", &url, |config| {
            if cloud_mode {
                config.cloud = Some(Arc::new(
                    cloud::Cloud::read(&|key| match key {
                        "GRAD_CLOUD_JWT_ISSUER" => Some("https://issuer.test".into()),
                        "GRAD_CLOUD_JWKS_URL" => Some("https://issuer.test/keys".into()),
                        "GRAD_CLOUD_AUTH_DATABASE_URL" => Some(url.clone()),
                        "GRAD_CLOUD_AUTH_SCHEMA" => Some(schema.clone()),
                        _ => None,
                    })
                    .unwrap(),
                ));
            }
            if cpu_worker {
                config.workers.push(auth::WorkerKey {
                    hash: Sha256::digest("import-fixture").into(),
                    kinds: vec!["import".into()],
                });
            }
        });
        let content = format!("{}\n", json!({"prompt":name,"completion":"answer"}));
        let sha = hex::encode(Sha256::digest(&content));
        let ticket = data(fixture.api("/v1/uploads", json!({
            "purpose":"dataset_import","filename":"input.jsonl","size_bytes":content.len(),"sha256":sha
        })).await).await;
        let put = Request::put(ticket["url"].as_str().unwrap())
            .body(Body::from(content))
            .unwrap();
        assert_eq!(fixture.send(put).await.status(), StatusCode::OK);
        let source = json!({"source":{"kind":"upload","upload_id":sha}});
        let reply = fixture
            .api(&format!("/v1/datasets/{name}/imports"), source)
            .await;
        assert_eq!(reply.status(), StatusCode::ACCEPTED);
        assert_eq!(data(reply).await["status"], expected, "{name}");

        if cloud_mode {
            // A sparse file stands in for a large staged upload. Only the
            // inline path should apply the local decoding limit.
            let large_sha = "b".repeat(64);
            let path = fixture
                .tmp
                .path()
                .join(uploads::staging("local", &large_sha).unwrap());
            fs::File::create(path)
                .unwrap()
                .set_len(uploads::MAX_BYTES + 1)
                .unwrap();
            let source = json!({"source":{"kind":"upload","upload_id":large_sha}});
            let reply = fixture
                .api("/v1/datasets/large-upload/imports", source)
                .await;
            if cpu_worker {
                assert_eq!(reply.status(), StatusCode::ACCEPTED);
                assert_eq!(data(reply).await["status"], "queued");
            } else {
                assert_eq!(reply.status(), StatusCode::UNPROCESSABLE_ENTITY);
                assert!(data(reply).await["detail"]
                    .as_str()
                    .unwrap()
                    .contains("128 MiB"));
            }
        }
    }
}

async fn exercise_upload(url: String, schema: String) {
    let store = Store::connect(&url).await.unwrap();
    let current: String = store
        .client()
        .await
        .unwrap()
        .query_one("SELECT current_schema()", &[])
        .await
        .unwrap()
        .get(0);
    assert_eq!(current, schema);
    store.migrate().await.unwrap();
    let fixture = Fixture::with_origins("https://console.example", &url);
    // Issue a read grant with a separate pool, then redeem through the router.
    let store = store.with_blob_dir(fixture.tmp.path());
    store
        .objects()
        .unwrap()
        .put("parts/test", b"data".to_vec())
        .await
        .unwrap();
    let client = store.client().await.unwrap();
    client
        .execute(
            "INSERT INTO grad_local_transfer_signers VALUES ($1,now()-interval '1 day')",
            &[&&[0u8; 32][..]],
        )
        .await
        .unwrap();
    let token = uploads::test_read_link(&store, "parts/test").await;
    let response = fixture
        .send(
            Request::get(format!("/objects/{token}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        to_bytes(response.into_body(), 32).await.unwrap().as_ref(),
        b"data"
    );
    client
        .execute("DELETE FROM grad_local_transfer_signers", &[])
        .await
        .unwrap();
    let revoked = fixture
        .send(
            Request::get(format!("/objects/{token}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
    assert_eq!(revoked.status(), StatusCode::FORBIDDEN);
    let contents = "{}\n";
    let sha = hex::encode(Sha256::digest(contents));
    let req = json!({"filename":"demo.jsonl","purpose":"dataset_import","size_bytes":contents.len(),"sha256":sha});
    let ticket = data(fixture.api("/v1/uploads", req).await).await;
    let url = ticket["url"].as_str().unwrap();
    for (origin, permitted) in [
        ("https://console.example", true),
        ("https://other.example", false),
    ] {
        let preflight = Request::builder()
            .method(Method::OPTIONS)
            .uri(url)
            .header(header::ORIGIN, origin)
            .header(header::ACCESS_CONTROL_REQUEST_METHOD, "PUT")
            .header(header::ACCESS_CONTROL_REQUEST_HEADERS, "content-type")
            .body(Body::empty())
            .unwrap();
        let response = fixture.send(preflight).await;
        assert_eq!(
            response
                .headers()
                .contains_key(header::ACCESS_CONTROL_ALLOW_ORIGIN),
            permitted
        );
    }
    let put = |url: &str, body: &'static str| Request::put(url).body(Body::from(body)).unwrap();
    assert_eq!(
        fixture
            .send(put("/uploads/missing", contents))
            .await
            .status(),
        403
    );
    for data in ["", "abc", "longer"] {
        assert_eq!(fixture.send(put(url, data)).await.status(), 422);
    }
    assert_eq!(
        fixture.send(put(url, contents)).await.status(),
        StatusCode::OK
    );
    let uploads = uploads::Uploads::new(fixture.tmp.path().to_owned());
    assert_eq!(
        uploads.read("local", &sha, None).await.unwrap(),
        vec![json!({})]
    );
    assert!(uploads.read("other", &sha, None).await.is_err());
    assert!(uploads.read("local", "../foo", None).await.is_err());

    use std::io::Write;
    let mut gzip = GzEncoder::new(Vec::new(), Compression::fast());
    gzip.write_all(contents.as_bytes()).unwrap();
    let bytes = gzip.finish().unwrap();
    let compressed = hex::encode(Sha256::digest(&bytes));
    let req = json!({"filename":"demo.jsonl.gz","purpose":"dataset_import","size_bytes":bytes.len(),"sha256":compressed});
    let ticket = data(fixture.api("/v1/uploads", req).await).await;
    let req = Request::put(ticket["url"].as_str().unwrap())
        .body(Body::from(bytes))
        .unwrap();
    assert_eq!(fixture.send(req).await.status(), 200);
    assert_eq!(
        uploads.read("local", &compressed, None).await.unwrap(),
        vec![json!({})]
    );
}

#[tokio::test]
async fn release_assets_are_served_without_a_ui_directory() {
    // Standalone Rust development builds may omit the UI. Release builds and
    // CI require the exact contents of the Vite output used at compile time.
    let Some(dist) = option_env!("GRAD_UI_ASSETS") else {
        return;
    };
    let config = Config::new(
        "postgres://127.0.0.1:1/grad?sslmode=disable".into(),
        &hex::encode(Sha256::digest("fixture-key")),
    )
    .unwrap();
    let (app, _) = router(
        Store::connect_lazy(&config.database_url).unwrap(),
        internal::WorkerAuth::from_env(&config).unwrap(),
        config,
        "",
        Default::default(),
        access_audit::Writer::start().unwrap(),
    )
    .unwrap();
    let dist = std::path::Path::new(dist);
    let html = fs::read_to_string(dist.join("index.html")).unwrap();
    let script = html
        .split("src=\"/assets/")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap();
    let asset = format!("/assets/{script}");
    for uri in ["/", "/runs", asset.as_str()] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(uri)
                    .header(header::ACCEPT, "text/html")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let expected = if uri == asset {
            fs::read(dist.join("assets").join(script)).unwrap()
        } else {
            html.as_bytes().to_vec()
        };
        assert_eq!(
            Sha256::digest(to_bytes(response.into_body(), usize::MAX).await.unwrap()),
            Sha256::digest(expected)
        );
    }
}

#[tokio::test]
async fn published_contract_matches_the_native_routes() {
    let fixture = Fixture::new();
    let spec = data(fixture.api("/openapi.json", Value::Null).await).await;
    assert_eq!(spec["info"]["version"], env!("CARGO_PKG_VERSION"));
    let params = regex::Regex::new(r"\{[^}]+\}").unwrap();
    let paths = spec["paths"].as_object().unwrap();
    assert!(paths.len() >= 108);
    for (path, item) in paths {
        let uri = params.replace_all(path, "example");
        let req = Request::builder()
            .method(Method::OPTIONS)
            .uri(uri.as_ref())
            .header(header::AUTHORIZATION, "Bearer fixture-key")
            .body(Body::empty())
            .unwrap();
        let res = fixture.send(req).await;
        let allowed = res
            .headers()
            .get(header::ALLOW)
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default();
        for method in item
            .as_object()
            .unwrap()
            .keys()
            .filter(|s| matches!(s.as_str(), "get" | "post" | "put" | "delete" | "patch"))
        {
            // The CLI's inference listener owns these operations. The
            // authenticated training server must never serve them.
            let operation = &item[method];
            if operation["servers"][0]["url"] == "http://127.0.0.1:{port}" {
                assert!(matches!(
                    (method.as_str(), path.as_str()),
                    ("get", "/health" | "/v1/models")
                        | (
                            "post",
                            "/v1/chat/completions" | "/v1/messages" | "/v1/responses"
                        )
                ));
                assert_eq!(operation["security"], serde_json::json!([]));
                assert!(!allowed
                    .split(',')
                    .any(|m| m.trim().eq_ignore_ascii_case(method)));
                continue;
            }
            assert!(
                allowed
                    .split(',')
                    .any(|m| m.trim().eq_ignore_ascii_case(method)),
                "{method} {path}, got {} with Allow={allowed}",
                res.status()
            );
        }
    }
}

#[tokio::test]
async fn cloud_logger_warning_reaches_plans_runs_and_events() {
    isolated_database(exercise_cloud_logger_warning).await;
}

async fn exercise_cloud_logger_warning(url: String, schema: String) {
    let store = Store::connect(&url).await.unwrap();
    store.migrate().await.unwrap();
    // Exercise Cloud authentication in the router. Use local integration
    // metadata so this test never contacts an issuer or a tracker.
    store.client().await.unwrap().batch_execute(
        "CREATE FUNCTION grad_lookup_key_v1(bytea)
         RETURNS TABLE(workspace_id text,role text,status text,scopes text[],actor text,expires_at timestamptz)
         LANGUAGE sql AS $$ SELECT 'local'::text,'admin'::text,'active'::text,NULL::text[],
         'fixture'::text,NULL::timestamptz WHERE $1=sha256('fixture-key'::bytea) $$"
    ).await.unwrap();
    store
        .insert_integration(
            "local",
            "int_fixture",
            Some("metrics"),
            "mlflow",
            "https://metrics.example.com",
            None,
        )
        .await
        .unwrap();
    let fixture = Fixture::configured("", &url, |config| {
        config.include_dev = true;
        config.cloud = Some(Arc::new(
            cloud::Cloud::read(&|key| match key {
                "GRAD_CLOUD_JWT_ISSUER" => Some("https://issuer.test".into()),
                "GRAD_CLOUD_JWKS_URL" => Some("https://issuer.test/keys".into()),
                "GRAD_CLOUD_AUTH_DATABASE_URL" => Some(url.clone()),
                "GRAD_CLOUD_AUTH_SCHEMA" => Some(schema.clone()),
                _ => None,
            })
            .unwrap(),
        ));
    });
    let records = json!({"records":[{"prompt":"q","completion":"a"}]});
    assert_eq!(
        fixture
            .api("/v1/datasets/train/records", records)
            .await
            .status(),
        200
    );
    let request = json!({"dataset":"train","name":"tracked","recipe":{
        "kind":"sft","model":"test/tiny-qwen3","loggers":[{"kind":"mlflow","integration":"metrics"}]
    }});
    let warning = "Cloud training reports metrics to Grad only. W&B and MLflow export is paused to keep integration credentials off GPU workers.";
    let plan = data(fixture.api("/v1/runs/plan", request.clone()).await).await;
    assert!(plan["warnings"]
        .as_array()
        .unwrap()
        .contains(&json!(warning)));
    // Exercise both return paths in complete(): an active lease and the
    // acknowledgement of a cancellation initiated by the workspace.
    let worker = |path: &str, mut body: Value| {
        body["worker_id"] = json!("platform");
        fixture.send(
            Request::post(path)
                .header(header::AUTHORIZATION, "Bearer managed-fixture")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
    };
    for (name, status) in [("tracked", "failed"), ("tracked-cancel", "cancelled")] {
        let mut body = request.clone();
        body["name"] = json!(name);
        let run = data(fixture.api("/v1/runs", body).await).await;
        assert_eq!(run["warnings"], plan["warnings"]);
        let path = format!("/v1/runs/{}/events", run["id"].as_str().unwrap());
        let events = data(fixture.api(&path, Value::Null).await).await;
        assert!(events["data"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["type"] == "warning" && e["message"] == warning));

        let id = run["id"].as_str().unwrap();
        let loggers = &run["resolved_config"]["loggers"];
        assert_eq!(loggers[0]["kind"], "mlflow");
        let claim = worker("/v1/trainer-jobs/claim", json!({"kinds":["train"]})).await;
        assert_eq!(claim.status(), StatusCode::OK);
        let job = &data(claim).await["job"];
        assert_eq!(job["id"], id);
        if status == "cancelled" {
            let cancel = fixture
                .api(&format!("/v1/runs/{id}/cancel"), json!({}))
                .await;
            assert_eq!(cancel.status(), StatusCode::OK);
        }
        let complete = worker(
            &format!("/v1/trainer-jobs/{id}/complete"),
            json!({"attempt":job["attempt"],"status":status,"tokens_processed":1}),
        )
        .await;
        assert_eq!(complete.status(), StatusCode::OK);
        let result = data(complete).await;
        assert_eq!(result["status"], status);
        for response in [job, &result] {
            assert_eq!(response["run"]["id"], id);
            assert!(response.get("loggers").is_none());
            let config = response["run"]["resolved_config"].as_object().unwrap();
            assert!(!config.contains_key("loggers"));
        }
        let owner = data(fixture.api(&format!("/v1/runs/{id}"), Value::Null).await).await;
        assert_eq!(owner["resolved_config"]["loggers"], *loggers);
    }
}

#[tokio::test]
async fn device_reports_use_the_normal_run_api_without_a_dataset_upload() {
    isolated_database(exercise_device_run).await;
}

async fn exercise_device_run(url: String, _schema: String) {
    Store::connect(&url).await.unwrap().migrate().await.unwrap();
    let fixture = Fixture::with_origins("", &url);
    let account = data(fixture.api("/v1/whoami", Value::Null).await).await;
    // The default store must still issue device tickets above the opt-in limit.
    let mut upload = json!({"execution_identity":account["execution_identity"],"purpose":"artifact_import",
        "filename":"checkpoint.tar","size_bytes":64 * 1024 * 1024 + 1,"sha256":"a".repeat(64)});
    assert_eq!(
        fixture.api("/v1/uploads", upload.clone()).await.status(),
        StatusCode::CREATED
    );
    let checkpoint = |body: &Value| {
        fixture.send(
            Request::post("/v1/uploads")
                .header(header::AUTHORIZATION, "Bearer fixture-key")
                .header(header::CONTENT_TYPE, "application/json")
                .header("x-grad-device-checkpoint", "1")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
    };
    assert_eq!(checkpoint(&upload).await.status(), StatusCode::CREATED);
    let mut unbound = upload.clone();
    unbound
        .as_object_mut()
        .unwrap()
        .remove("execution_identity");
    assert_eq!(
        checkpoint(&unbound).await.status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    upload["execution_identity"] = json!("different");
    assert_eq!(
        fixture.api("/v1/uploads", upload).await.status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    let records:Vec<_>=(0..12).map(|i|json!({"id":i.to_string(),"messages":[{"role":"user","content":"private example"},{"role":"assistant","content":"ok"}]})).collect();
    let plan=grad_core::plan(&json!({"name":"flowers","dataset":"local","recipe":{"kind":"sft","model":"qwen/qwen3.5-0.8b"}}),&records,1).unwrap();
    let id = "run_012345678901234567890123";
    let mut body = json!({"execution_identity":account["execution_identity"],"run_id":id,"dataset_sha256":"a".repeat(64),"config":plan["resolved_config"],"offset":0,"total_steps":3,"metrics":[{"step":1,"loss":0.4,"tokens":24}],"status":"running"});
    let report = "/v1/device-runs";
    // The local catalog includes tiny models omitted from hosted training.
    let mut local = body.clone();
    local["run_id"] = json!("run_111111111111111111111111");
    local["config"]["model"] = json!("test/unknown-model");
    assert_eq!(fixture.api(report, local.clone()).await.status(), 422);
    local["config"]["model"] = json!("test/tiny-qwen3");
    assert!(fixture.api(report, local).await.status().is_success());
    for key in ["execution_identity", "total_steps", "metrics"] {
        let mut bad = body.clone();
        bad[key] = match key {
            "total_steps" => json!(0),
            "metrics" => json!([{"step":1,"tokens":0,"loss":0.3,"prompt":"private example"}]),
            _ => json!("different"),
        };
        assert!(fixture.api(report, bad).await.status().is_client_error());
    }
    let mut bad = body.clone();
    bad["config"]["lr"] = json!("invalid");
    assert!(fixture.api(report, bad).await.status().is_client_error());
    for (field, invalid) in [("batch_size", json!(0)), ("schedule", json!("other"))] {
        let mut bad = body.clone();
        bad["config"][field] = invalid;
        assert!(fixture.api(report, bad).await.status().is_client_error());
    }
    body["config"]["untrusted"] = json!("private example");
    for _ in 0..2 {
        let reply = data(fixture.api(report, body.clone()).await).await;
        assert_eq!(reply["offset"], 1, "{reply}");
    }
    let path = format!("/v1/runs/{id}");
    let run = data(fixture.api(&path, Value::Null).await).await;
    assert!(!run.to_string().contains("private example"));
    let run: grad::Run = serde_json::from_value(run).unwrap();
    assert_eq!(run.compute.as_deref(), Some("local"));
    assert_eq!(run.current_step, 1);
    let cancel = data(fixture.api(&format!("{path}/cancel"), json!({})).await).await;
    assert_eq!(cancel["cancel_requested"], true, "{cancel}");
    body["offset"] = json!(1);
    body["metrics"] = json!([{"step":4,"loss":0.2,"tokens":80}]);
    body["status"] = json!("cancelled");
    assert!(fixture.api(report, body).await.status().is_success());
    let summary = data(fixture.api(&path, Value::Null).await).await;
    assert_eq!(summary["status"], "cancelled");
    assert_eq!(summary["cost_usd"], 0.0);
    assert_eq!(summary["total_steps"], 4);
}

#[tokio::test]
async fn training_input_resolves_only_after_verified_upload() {
    isolated_database(exercise_training_input).await;
}

async fn exercise_training_input(url: String, _schema: String) {
    Store::connect(&url).await.unwrap().migrate().await.unwrap();
    let fixture = Fixture::with_origins("", &url);
    let path = "/v1/training-inputs";
    let row =
        json!({"messages":[{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi"}]});
    let contents = format!("{row}\n").repeat(12);
    let sha = hex::encode(Sha256::digest(&contents));
    let input = |commit: bool| json!({"sha256":sha,"commit":commit});
    assert_eq!(
        data(fixture.api(path, input(false)).await).await,
        json!({"upload_required":true})
    );
    let ticket=data(fixture.api("/v1/uploads",json!({"purpose":"dataset_import","filename":"input.jsonl","size_bytes":contents.len(),"sha256":sha})).await).await;
    assert!(fixture
        .send(
            Request::put(ticket["url"].as_str().unwrap())
                .body(Body::from(contents))
                .unwrap()
        )
        .await
        .status()
        .is_success());
    let saved = data(fixture.api(path, input(true)).await).await;
    assert_eq!(saved["dataset"]["version"], 1, "{saved}");
    for commit in [false, true] {
        let replay = data(fixture.api(path, input(commit)).await).await;
        assert_eq!(replay["upload_required"], false);
        assert_eq!(replay["dataset"]["id"], saved["dataset"]["id"]);
        assert_eq!(replay["dataset"]["version"], 1);
    }
}

#[tokio::test]
async fn registered_worker_token_cannot_access_user_or_managed_routes() {
    isolated_database(exercise_registration).await;
}

async fn exercise_registration(url: String, _schema: String) {
    Store::connect(&url).await.unwrap().migrate().await.unwrap();
    let fixture = Fixture::with_origins("", &url);
    let credential = "gradwr_fixture";
    let token_sha256 = hex::encode(Sha256::digest(credential));
    let registration = json!({"name":"lab","token_sha256":token_sha256});
    let worker = data(fixture.api("/v1/workers", registration.clone()).await).await;
    assert_eq!(worker["name"], "lab");
    assert_eq!(
        data(fixture.api("/v1/workers", registration).await).await["id"],
        worker["id"]
    );
    assert!(!worker.to_string().contains(&token_sha256));
    let id = worker["id"].as_str().unwrap();
    let claim = |path: &str, token: &str, host: &str, kind: &str| {
        Request::post(path)
            .header(header::AUTHORIZATION, format!("Bearer {token}"))
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({"worker_id":host,"kinds":[kind]}).to_string(),
            ))
            .unwrap()
    };
    let public = "/v1/workers/trainer-jobs/claim";
    assert_eq!(
        fixture
            .send(claim(public, credential, id, "train"))
            .await
            .status(),
        StatusCode::OK
    );
    for (host, kind) in [(id, "import"), (id, "trainer"), ("other", "train")] {
        assert_eq!(
            fixture
                .send(claim(public, credential, host, kind))
                .await
                .status(),
            StatusCode::FORBIDDEN
        );
    }
    assert_eq!(
        fixture
            .send(claim("/v1/trainer-jobs/claim", credential, id, "train"))
            .await
            .status(),
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        fixture
            .send(claim(
                "/v1/trainer-jobs/claim",
                "managed-fixture",
                "platform",
                "train"
            ))
            .await
            .status(),
        StatusCode::OK
    );
    for token in ["fixture-key", "managed-fixture", "unknown"] {
        assert_eq!(
            fixture
                .send(claim(public, token, id, "train"))
                .await
                .status(),
            StatusCode::UNAUTHORIZED
        );
    }
    // Managed-only RPCs have no registered-worker counterpart.
    for suffix in ["trn_1/ready", "imp_1/parts", "dsj_1/source-page"] {
        let path = format!("/v1/workers/trainer-jobs/{suffix}");
        // A missing /v1 route uses the authenticated workspace fallback.
        assert_eq!(
            fixture.api(&path, json!({})).await.status(),
            StatusCode::NOT_IMPLEMENTED
        );
        assert_eq!(
            fixture
                .send(claim(&path, credential, id, "train"))
                .await
                .status(),
            StatusCode::UNAUTHORIZED
        );
    }
    for path in ["/v1/workers", "/v1/runs", "/v1/datasets"] {
        let req = Request::get(path)
            .header(header::AUTHORIZATION, format!("Bearer {credential}"))
            .body(Body::empty())
            .unwrap();
        assert_eq!(fixture.send(req).await.status(), StatusCode::UNAUTHORIZED);
    }
    let req = Request::delete(format!("/v1/workers/{id}"))
        .header(header::AUTHORIZATION, "Bearer fixture-key")
        .body(Body::empty())
        .unwrap();
    assert_eq!(fixture.send(req).await.status(), StatusCode::NO_CONTENT);
    assert_eq!(
        fixture
            .send(claim(public, credential, id, "train"))
            .await
            .status(),
        StatusCode::UNAUTHORIZED
    );
}
