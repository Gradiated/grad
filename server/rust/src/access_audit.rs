//! Access evidence for workspace-scoped records and download grants.
use crate::Principal;
use axum::{
    extract::{MatchedPath, Request},
    response::Response,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    io::Write,
    sync::atomic::{AtomicU64, Ordering},
};
use time::{format_description::well_known::Rfc3339, OffsetDateTime};
use tokio::sync::{Semaphore, SemaphorePermit};
use uuid::Uuid;

#[derive(Clone, Copy)]
pub(crate) struct RequestId(pub Uuid);

#[derive(Clone, Copy)]
pub(crate) struct Rows(pub usize);

pub(crate) type Page = (axum::Extension<Rows>, axum::Json<Value>);

pub(crate) fn page(body: axum::Json<Value>, field: &str) -> Page {
    let count = body.0[field].as_array().map_or(0, Vec::len);
    (axum::Extension(Rows(count)), body)
}

// Bound requests before they can allocate large serialized pages. Keep
// admission through the final write, including error response replacement.
static READS: Semaphore = Semaphore::const_new(32);

#[derive(Clone)]
pub(crate) struct Pending {
    access: Access,
    slot: std::sync::Arc<SemaphorePermit<'static>>,
}

impl Pending {
    pub async fn finish(self, response: &mut Response) {
        self.access.finish(response).await;
        drop(self.slot);
    }
}

static LOST: AtomicU64 = AtomicU64::new(0);
// Allow only one blocking stderr job at once. Other requests wait asynchronously.
static WRITER: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

// A cancelled lock wait, failed write or unwinding task counts one gap.
// Only the serialized writer can subtract previously reported gaps.
struct Attempt<'a>(&'a AtomicU64);

impl Drop for Attempt<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

impl Attempt<'_> {
    fn write(self, mut output: impl Write, mut event: Value) {
        let count = self.0.load(Ordering::Relaxed);
        event["suppressed_events"] = json!(count);
        let Ok(mut line) = serde_json::to_vec(&event) else {
            return;
        };
        line.push(b'\n');
        if output.write_all(&line).is_ok() {
            self.0.fetch_sub(count, Ordering::Relaxed);
            // The guard owns only a reference. Disarm it on successful delivery.
            std::mem::forget(self);
        }
    }
}

// Input is an authenticated storage identifier, never the bearer credential.
fn identifier(kind: &str, id: &str) -> Uuid {
    Uuid::parse_str(id).unwrap_or_else(|_| {
        let hash = Sha256::digest(format!("grad-audit:{kind}:{id}"));
        let mut bytes = [0; 16];
        bytes.copy_from_slice(&hash[..16]);
        uuid::Builder::from_custom_bytes(bytes).into_uuid()
    })
}

#[derive(Clone)]
pub(crate) struct Access {
    operation: &'static str,
    request_id: Option<Uuid>,
    workspace: Option<Uuid>,
    user: Option<Uuid>,
    key: Option<Uuid>,
    head: bool,
}

impl Access {
    pub fn start(req: &Request, principal: &Principal) -> Option<Self> {
        if principal.actor == "local-dev" {
            return None;
        }
        let path = req.extensions().get::<MatchedPath>()?.as_str();
        let method = req.method().as_str();
        let operation = match (method, path) {
            ("GET" | "HEAD", "/v1/datasets/{name}/records") => "dataset.records",
            ("POST", "/v1/datasets/{name}/render") => "dataset.render",
            ("POST", "/v1/datasets/{name}/exports") => "dataset.export",
            ("GET" | "HEAD", "/v1/datasets/{name}/exports/{id}") => "dataset.export_status",
            ("GET" | "HEAD", "/v1/artifacts/{reference}/download-url") => "artifact.grant",
            ("GET" | "HEAD", "/v1/artifacts/{reference}/download") => "artifact.stream",
            ("GET" | "HEAD", "/v1/media/{id}") => "media.read",
            ("GET" | "HEAD", "/v1/runs/{id}/examples") => "run.examples",
            ("GET" | "HEAD", "/v1/evals/{id}/outputs") => "eval.outputs",
            ("GET" | "HEAD", "/v1/evals/{id}/results") => "eval.results",
            ("GET" | "HEAD", "/v1/evals/{id}/failures") => "eval.failures",
            ("GET" | "HEAD", "/v1/device-checkpoints/{id}/download") => "checkpoint.download",
            ("GET" | "HEAD", "/v1/trainers/{id}/sessions") => "trainer.sessions",
            ("GET" | "HEAD", "/v1/trainers/{id}/sessions/{session}/trajectories") => {
                "trainer.trajectories"
            }
            _ => return None,
        };
        Some(Self {
            operation,
            request_id: req.extensions().get::<RequestId>().map(|id| id.0),
            workspace: Some(identifier("workspace", &principal.workspace)),
            user: principal
                .actor
                .strip_prefix("user:")
                .and_then(|id| id.parse().ok()),
            key: principal
                .actor
                .strip_prefix("key:")
                .map(|id| identifier("key", id)),
            head: method == "HEAD",
        })
    }

    pub async fn admit(self) -> crate::error::Result<Pending> {
        let permit = tokio::time::timeout(std::time::Duration::from_secs(2), READS.acquire()).await;
        let Ok(Ok(slot)) = permit else {
            LOST.fetch_add(1, Ordering::Relaxed);
            return Err(crate::error::Problem::new(
                axum::http::StatusCode::TOO_MANY_REQUESTS,
                "busy",
                "Read capacity busy",
                "Retry this read later.",
            ));
        };
        Ok(Pending {
            access: self,
            slot: std::sync::Arc::new(slot),
        })
    }

    fn record(self, response: &Response) -> Value {
        let rows = response
            .extensions()
            .get::<Rows>()
            .map(|r| r.0)
            .filter(|_| response.status().is_success() && !self.head);
        json!({
            "timestamp": OffsetDateTime::now_utc().format(&Rfc3339).ok(), "service": "grad-server",
            "audit": true, "event": "training_access", "operation": self.operation,
            "request_id": self.request_id.map(|id| id.to_string()),
            "actor_user_id": self.user.map(|id| id.to_string()),
            "api_key_id": self.key.map(|id| id.to_string()),
            "scoped_workspace_id": self.workspace.map(|id| id.to_string()),
            "status": response.status().as_u16(), "head": self.head,
            "returned_rows": rows,
            "returned_workspace_id": self.workspace.filter(|_| rows.is_some_and(|n| n > 0)).map(|id| id.to_string()),
        })
    }

    pub async fn finish(self, response: &mut Response) {
        let event = self.record(response);
        #[cfg(test)]
        response.extensions_mut().insert(event.clone());
        let attempt = Attempt(&LOST);
        let write = async move {
            let guard = WRITER.lock().await;
            let _ = tokio::task::spawn_blocking(move || {
                let _guard = guard;
                attempt.write(std::io::stderr().lock(), event);
            })
            .await;
        };
        // At most one write can outlive its request. It keeps both the
        // mutex and the gap guard until the OS write finishes.
        let _ = tokio::time::timeout(std::time::Duration::from_secs(1), write).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::Body,
        http::StatusCode,
        middleware::{self, Next},
        response::IntoResponse,
        routing::{get, post},
        Extension, Router,
    };
    use tower::ServiceExt;

    const WORKSPACE: &str = "77b27b6a-33cd-46fd-a951-7ae27dd74bad";
    const KEY: &str = "2080d278-a2ae-4a05-a3e9-942443fc2caa";

    #[test]
    fn aliases_are_stable_and_write_failures_leave_evidence() {
        let local = "key_123456789012345678901234";
        assert_eq!(identifier("workspace", WORKSPACE).to_string(), WORKSPACE);
        assert_eq!(identifier("key", local), identifier("key", local));
        assert_ne!(identifier("key", local), identifier("workspace", local));
        let lost = AtomicU64::new(2);
        drop(Attempt(&lost));
        Attempt(&lost).write(&mut [0u8; 0][..], json!({}));
        let mut out = vec![];
        Attempt(&lost).write(&mut out, json!({}));
        assert_eq!(
            serde_json::from_slice::<Value>(&out).unwrap()["suppressed_events"],
            4
        );
        assert_eq!(lost.load(Ordering::Relaxed), 0);
    }

    async fn observe(req: Request, next: Next) -> Response {
        let user = Principal {
            actor: format!("key:{KEY}"),
            workspace: WORKSPACE.into(),
            workspace_name: Some("private".into()),
            scopes: vec![],
        };
        assert!(Access::start(
            &req,
            &Principal {
                actor: "local-dev".into(),
                workspace: "local".into(),
                workspace_name: None,
                scopes: vec![]
            }
        )
        .is_none());
        let access = Access::start(&req, &user);
        let mut res = next.run(req).await;
        if let Some(access) = access {
            let evidence = access.record(&res);
            res.extensions_mut().insert(evidence);
        }
        res
    }

    async fn request(method: &str, path: &str, status: StatusCode, rows: usize) -> Response {
        let handler = move || async move { (status, Extension(Rows(rows)), axum::Json("private")) };
        Router::new()
            .nest(
                "/v1",
                Router::new()
                    .route("/datasets/{name}/records", get(handler).post(handler))
                    .route(
                        "/datasets/{name}/exports",
                        post(|| async { StatusCode::ACCEPTED.into_response() }),
                    )
                    .layer(middleware::from_fn(observe)),
            )
            .layer(middleware::from_fn(crate::error::envelope))
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .header("x-request-id", "private")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn distinguishes_scoped_requests_from_returned_records() {
        let path = "/v1/datasets/private/records?cursor=private";
        for (method, status, rows, returned) in [
            ("GET", StatusCode::OK, 5, true),
            ("GET", StatusCode::OK, 0, false),
            ("GET", StatusCode::FORBIDDEN, 5, false),
            ("HEAD", StatusCode::OK, 5, false),
        ] {
            let res = request(method, path, status, rows).await;
            let evidence = res.extensions().get::<Value>().unwrap();
            assert_eq!(evidence["scoped_workspace_id"], WORKSPACE);
            assert_eq!(evidence["api_key_id"], KEY);
            assert_eq!(
                evidence["returned_workspace_id"].as_str(),
                returned.then_some(WORKSPACE)
            );
            assert_eq!(evidence["status"], status.as_u16());
            assert!(evidence["request_id"].is_null());
            assert!(!evidence.to_string().contains("private"));
        }
        let write = request("POST", path, StatusCode::OK, 1).await;
        assert!(write.extensions().get::<Value>().is_none());
        let res = request(
            "POST",
            "/v1/datasets/private/exports",
            StatusCode::ACCEPTED,
            1,
        )
        .await;
        let evidence = res.extensions().get::<Value>().unwrap();
        assert_eq!(evidence["operation"], "dataset.export");
        assert!(evidence["returned_workspace_id"].is_null());
    }
}
