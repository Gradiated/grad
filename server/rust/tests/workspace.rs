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
            grad_server::workspace::serve(listener, root, Sha256::digest(KEY).into(), async {
                let _ = shutdown.await;
            })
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
    let run = api.get("runs/run_test").await;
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
