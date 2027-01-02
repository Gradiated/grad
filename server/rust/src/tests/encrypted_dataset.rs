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

    // A name collision cannot convert existing history, even on an exact replay.
    assert_eq!(paused.send(push(PATH)).await.status(), 409);
    let ordinary = "/v1/datasets/ordinary/records";
    assert_eq!(active.send(push(ordinary)).await.status(), 200);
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
    assert_eq!(active.send(push(PATH)).await.status(), 200);
    let replay = active.send(push(PATH)).await;
    assert_eq!(replay.status(), 200);
    assert_eq!(replay.headers()["idempotent-replayed"], "true");
    assert_eq!(port.saved.lock().unwrap().len(), 1);
    let page = data(active.api(PATH, Value::Null).await).await;
    assert_eq!(page["data"][0]["prompt"], "private");

    let other = Request::get(PATH)
        .header(header::AUTHORIZATION, "Bearer other-key")
        .body(Body::empty())
        .unwrap();
    assert_eq!(active.send(other).await.status(), 404);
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
