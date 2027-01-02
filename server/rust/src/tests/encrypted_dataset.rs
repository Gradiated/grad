use super::*;
use futures_util::future::BoxFuture;
use grad_store::workspace_objects::{ObjectKind, ObjectVersion, WorkspaceObject, WorkspaceObjects};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Mutex,
};

const WS: &str = "11111111-2222-4333-8444-555555555555";
const PATH: &str = "/v1/datasets/canary/records";

// In-memory stand-in for the private service. No network or key material.
#[derive(Default)]
struct Objects {
    saved: Mutex<Vec<(WorkspaceObject, ObjectVersion, Vec<u8>)>>,
    unavailable: AtomicBool,
    stall_reads: AtomicBool,
    read_started: tokio::sync::Notify,
}

impl WorkspaceObjects for Objects {
    fn put<'a>(
        &'a self,
        object: &'a WorkspaceObject,
        data: Vec<u8>,
    ) -> BoxFuture<'a, Result<ObjectVersion, StoreError>> {
        Box::pin(async move {
            assert_eq!(object.workspace_id.to_string(), WS);
            assert_eq!(object.kind, ObjectKind::Dataset);
            if self.unavailable.load(Ordering::Relaxed) {
                return Err(StoreError::Unavailable);
            }
            let mut saved = self.saved.lock().unwrap();
            let version = ObjectVersion {
                workspace_key_version: 1,
                version_id: format!("pin-{}", saved.len()),
            };
            saved.push((object.clone(), version.clone(), data));
            Ok(version)
        })
    }

    fn get<'a>(
        &'a self,
        object: &'a WorkspaceObject,
        version: &'a ObjectVersion,
    ) -> BoxFuture<'a, Result<Vec<u8>, StoreError>> {
        Box::pin(async move {
            if self.stall_reads.load(Ordering::Relaxed) {
                self.read_started.notify_one();
                return std::future::pending().await;
            }
            self.saved
                .lock()
                .unwrap()
                .iter()
                .find(|(o, v, _)| o == object && v == version)
                .map(|(_, _, bytes)| bytes.clone())
                .ok_or(StoreError::NotFound)
        })
    }
}

#[test]
fn encrypted_dataset_canary_requires_cloud() {
    let mut config = Config::new(String::from("postgres://unused"), &"0".repeat(64)).unwrap();
    assert!(config
        .set_dataset_canary(WS, "canary", true, |_| unreachable!())
        .is_err());
}

#[tokio::test]
async fn encrypted_dataset_canary_http_round_trip() {
    isolated_database(exercise).await;
}

async fn exercise(url: String, schema: String) {
    let store = Store::connect(&url).await.unwrap();
    store.migrate().await.unwrap();
    store.client().await.unwrap().batch_execute(&format!(
        "CREATE FUNCTION grad_lookup_key_v1(bytea)
         RETURNS TABLE(workspace_id text,role text,status text,scopes text[],actor text,expires_at timestamptz)
         LANGUAGE sql AS $$ SELECT
         CASE WHEN $1=sha256('fixture-key'::bytea) THEN '{WS}' ELSE 'eeeeeeee-2222-4333-8444-555555555555' END,
         'admin'::text,'active'::text,NULL::text[],'fixture'::text,NULL::timestamptz
         WHERE $1 IN (sha256('fixture-key'::bytea),sha256('other-key'::bytea)) $$"
    )).await.unwrap();
    let port = Arc::new(Objects::default());
    let fixture = |name: Option<&str>| {
        Fixture::configured("", &url, |config| {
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
            for (ws, dataset) in [
                ("local", "canary"),
                ("AAAAAAAA-2222-4333-8444-555555555555", "canary"),
                (WS, "*"),
                (WS, "input-000000000000000000000000000000000000000000000000"),
                (WS, ""),
            ] {
                assert!(config
                    .set_dataset_canary(ws, dataset, true, |_| unreachable!())
                    .is_err());
            }
            let port = port.clone();
            config
                .set_dataset_canary(WS, name.unwrap_or("canary"), name.is_some(), move |actor| {
                    assert_eq!(actor, "fixture");
                    port.clone()
                })
                .unwrap();
        })
    };
    let active = fixture(Some("canary"));
    let paused = fixture(None);
    let records = |prompt: &str| json!({"records":[{"prompt":prompt,"completion":"a"}]});
    let push = |path: &str| {
        Request::post(path)
            .header(header::AUTHORIZATION, "Bearer fixture-key")
            .header(header::CONTENT_TYPE, "application/json")
            .header("idempotency-key", "same")
            .body(Body::from(records("private").to_string()))
            .unwrap()
    };

    let content = format!("{}\n", json!({"prompt":"import","completion":"private"}));
    let sha = hex::encode(Sha256::digest(&content));
    let ticket = data(active.api("/v1/uploads", json!({
        "purpose":"dataset_import","filename":"input.jsonl","size_bytes":content.len(),"sha256":sha
    })).await).await;
    let upload = Request::put(ticket["url"].as_str().unwrap())
        .body(Body::from(content))
        .unwrap();
    assert_eq!(active.send(upload).await.status(), 200);
    let source = json!({"source":{"kind":"upload","upload_id":sha}});
    for app in [&active, &paused] {
        let response = app.api("/v1/datasets/canary/imports", source.clone()).await;
        assert_eq!(response.status(), 422);
        assert_eq!(
            app.api("/v1/datasets/canary", Value::Null).await.status(),
            404
        );
    }
    assert_eq!(
        active
            .api("/v1/datasets/normal-import/imports", source.clone())
            .await
            .status(),
        202
    );
    assert_eq!(
        active
            .api("/v1/datasets", json!({"name":"canary"}))
            .await
            .status(),
        422
    );

    let response = active
        .api(
            "/v1/datasets/canary/sources",
            json!({"provider":{"kind":"langfuse"}}),
        )
        .await;
    assert_eq!(response.status(), 422);
    assert_eq!(
        data(response).await["detail"],
        "This dataset requires inline records."
    );

    // A name collision cannot convert existing history, even on an exact replay.
    assert_eq!(paused.send(push(PATH)).await.status(), 409);
    let ordinary = "/v1/datasets/ordinary/records";
    assert_eq!(active.send(push(ordinary)).await.status(), 200);
    assert_eq!(
        active
            .api("/v1/datasets/ordinary/filter", json!({"name":"canary"}))
            .await
            .status(),
        422
    );
    let collision = fixture(Some("ordinary"));
    assert_eq!(collision.send(push(ordinary)).await.status(), 409);
    assert_eq!(collision.api(ordinary, records("more")).await.status(), 409);
    assert_eq!(
        active
            .api(PATH, json!({"upload_id":"unknown"}))
            .await
            .status(),
        422
    );
    port.unavailable.store(true, Ordering::Relaxed);
    assert_eq!(active.send(push(PATH)).await.status(), 503);
    assert_eq!(active.api(PATH, Value::Null).await.status(), 404);
    assert!(port.saved.lock().unwrap().is_empty());

    port.unavailable.store(false, Ordering::Relaxed);
    let created = active.send(push(PATH)).await;
    assert_eq!(created.status(), 200);
    let dataset = data(created).await;
    let id = dataset["id"].as_str().unwrap();
    let by_id = format!("/v1/datasets/{id}/records");
    for app in [&active, &paused] {
        // A push takes a name. Never create an unencrypted namesake of
        // the reserved dataset when a client reuses its read URL.
        for body in [records("private"), json!({"upload_id":sha})] {
            let response = app.api(&by_id, body).await;
            assert_eq!(response.status(), 422);
            assert_eq!(
                data(response).await["detail"],
                "Push records using the dataset name."
            );
        }
        for (path, body) in [
            ("/v1/datasets".to_owned(), json!({"name":id})),
            (format!("/v1/datasets/{id}/imports"), source.clone()),
            (
                format!("/v1/datasets/{id}/sources"),
                json!({"provider":{"kind":"langfuse"}}),
            ),
            (
                "/v1/datasets/ordinary/filter".to_owned(),
                json!({"name":id}),
            ),
        ] {
            let response = app.api(&path, body).await;
            assert_eq!(response.status(), 422, "{path}");
            assert_eq!(
                data(response).await["detail"],
                "This dataset requires inline records.",
                "{path}"
            );
        }
    }
    // Lookup by reference prefers the real ID and would hide a second dataset.
    assert!(store
        .client()
        .await
        .unwrap()
        .query_opt(
            "SELECT FROM grad_datasets WHERE workspace_id=$1 AND name=$2",
            &[&WS, &id]
        )
        .await
        .unwrap()
        .is_none());
    let replay = active.send(push(PATH)).await;
    assert_eq!(replay.status(), 200);
    assert_eq!(replay.headers()["idempotent-replayed"], "true");
    assert_eq!(port.saved.lock().unwrap().len(), 1);
    let page = data(active.api(PATH, Value::Null).await).await;
    assert_eq!(page["data"][0]["prompt"], "private");

    // Only the records route may read encrypted parts. The preview store
    // must reject them before rendering or publishing a plaintext copy.
    for reference in ["canary", id] {
        for operation in ["filter", "render", "exports"] {
            let path = format!("/v1/datasets/{reference}/{operation}");
            let response = active.api(&path, json!({})).await;
            assert_eq!(response.status(), 409, "{path}");
            assert_eq!(data(response).await["code"], "encrypted_dataset", "{path}");
        }
    }

    let response = active
        .api(
            "/v1/datasets/ordinary/filter",
            json!({"name":"ds_bad\0name"}),
        )
        .await;
    assert_eq!(response.status(), 422);

    // A reserved explicit target must fail before previewing the encrypted source.
    let response = active
        .api("/v1/datasets/canary/filter", json!({"name":"canary"}))
        .await;
    assert_eq!(response.status(), 422);
    assert_eq!(
        data(response).await["detail"],
        "This dataset requires inline records."
    );

    let response = active.api(&by_id, Value::Null).await;
    assert_eq!(response.status(), 200);
    assert_eq!(data(response).await, page);

    // Name and ID share the same limit across requests. Stalled canary
    // fetches leave capacity for ordinary reads, and cancellation frees it.
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        use futures_util::{stream::FuturesUnordered, StreamExt};
        port.stall_reads.store(true, Ordering::Relaxed);
        let mut stalled = FuturesUnordered::new();
        for path in [PATH, by_id.as_str(), PATH, by_id.as_str()] {
            stalled.push(active.api(path, Value::Null));
            tokio::select! {
                _ = stalled.next() => panic!("expected a stalled canary read"),
                _ = port.read_started.notified() => {}
            }
        }
        port.stall_reads.store(false, Ordering::Relaxed);
        assert_eq!(active.api(PATH, Value::Null).await.status(), 503);
        assert_eq!(active.api(ordinary, Value::Null).await.status(), 200);
        drop(stalled);
        assert_eq!(active.api(&by_id, Value::Null).await.status(), 200);
    })
    .await
    .expect("canary read saturation or cancellation failed to make progress within 5 seconds");

    for path in [PATH, by_id.as_str()] {
        let other = Request::get(path)
            .header(header::AUTHORIZATION, "Bearer other-key")
            .body(Body::empty())
            .unwrap();
        assert_eq!(active.send(other).await.status(), 404);
    }
    let other = Request::post(PATH)
        .header(header::AUTHORIZATION, "Bearer other-key")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(records("other").to_string()))
        .unwrap();
    assert_eq!(active.send(other).await.status(), 200);
    assert_eq!(port.saved.lock().unwrap().len(), 1);

    // Stopping enrollment never downgrades an admitted dataset.
    let reader = fixture(None);
    assert_eq!(reader.api(PATH, records("next")).await.status(), 200);
    assert_eq!(port.saved.lock().unwrap().len(), 2);
    let page = data(reader.api(PATH, Value::Null).await).await;
    assert_eq!(page["total"], 2);
    assert_eq!(page["data"][1]["prompt"], "next");
}
