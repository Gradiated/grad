//! Access evidence for workspace-scoped records and download grants.
use crate::Principal;
use axum::{
    extract::{MatchedPath, Request},
    response::Response,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use std::{
    io::Write,
    sync::atomic::{AtomicU64, Ordering},
};
use time::{format_description::well_known::Rfc3339, OffsetDateTime};
use tokio::sync::{mpsc, oneshot};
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

// The queue holds only allowlisted metadata. Requests never wait for stderr,
// take admission slots or retain response buffers on behalf of the writer.
pub(crate) static LOST_TOTAL: AtomicU64 = AtomicU64::new(0);

#[derive(Clone)]
pub(crate) struct Writer {
    tx: mpsc::Sender<Message>,
    lost: Arc<AtomicU64>,
}

enum Message {
    Event(Value),
    Drain(oneshot::Sender<()>),
}

fn count_loss(lost: &AtomicU64) {
    lost.fetch_add(1, Ordering::Relaxed);
    LOST_TOTAL.fetch_add(1, Ordering::Relaxed);
}

impl Writer {
    pub fn start() -> std::io::Result<Self> {
        Self::with_sink(std::io::stderr(), 4096)
    }

    fn with_sink(mut sink: impl Write + Send + 'static, capacity: usize) -> std::io::Result<Self> {
        let (tx, mut rx) = mpsc::channel(capacity);
        let writer = Self {
            tx,
            lost: Arc::new(AtomicU64::new(0)),
        };
        let lost = writer.lost.clone();
        std::thread::Builder::new()
            .name("access-audit".into())
            .spawn(move || {
                while let Some(message) = rx.blocking_recv() {
                    match message {
                        Message::Event(event) => write_event(&mut sink, event, &lost),
                        Message::Drain(done) => {
                            if report_final_gap(&mut sink, &lost) {
                                let _ = done.send(());
                            }
                        }
                    }
                }
            })?;
        Ok(writer)
    }

    fn submit(&self, event: Value) {
        if self.tx.try_send(Message::Event(event)).is_err() {
            count_loss(&self.lost);
        }
    }

    pub async fn drain(&self) -> Result<(), crate::ServerError> {
        self.drain_with_timeout(std::time::Duration::from_secs(5))
            .await
    }

    async fn drain_with_timeout(
        &self,
        timeout: std::time::Duration,
    ) -> Result<(), crate::ServerError> {
        // Wait only on shutdown. If stderr has stopped draining, report the
        // incomplete flush without blocking the runtime's worker pool.
        let flush = async {
            let (done, ack) = oneshot::channel();
            self.tx.send(Message::Drain(done)).await.is_ok() && ack.await.is_ok()
        };
        match tokio::time::timeout(timeout, flush).await {
            Ok(true) => Ok(()),
            _ => Err(crate::ServerError::AuditDrain),
        }
    }
}

fn report_final_gap(output: &mut impl Write, lost: &AtomicU64) -> bool {
    if lost.load(Ordering::Relaxed) == 0 {
        return true;
    }
    // This marker is not a request. Never assign lost events to the last workspace.
    let gap = json!({
        "timestamp": OffsetDateTime::now_utc().format(&Rfc3339).ok(), "service": "grad-server",
        "audit": true, "event": "training_access", "operation": "audit.gap", "level": "warn",
    });
    write_line(output, gap, lost)
}

fn write_event(output: &mut impl Write, event: Value, lost: &AtomicU64) {
    if !write_line(output, event, lost) {
        count_loss(lost);
    }
}

fn write_line(output: &mut impl Write, mut event: Value, lost: &AtomicU64) -> bool {
    let count = lost.load(Ordering::Relaxed);
    event["suppressed_events"] = json!(count);
    let Ok(mut line) = serde_json::to_vec(&event) else {
        return false;
    };
    line.push(b'\n');
    if output.write_all(&line).is_ok() {
        // A single consumer subtracts only gaps included in this line.
        lost.fetch_sub(count, Ordering::Relaxed);
        true
    } else {
        // Best effort to delimit a partial write before the next record.
        let _ = output.write_all(b"\n");
        false
    }
}

#[derive(Clone)]
pub(crate) struct Pending(pub Access, pub Writer);

impl Pending {
    pub fn finish(self, response: &mut Response) {
        let event = self.0.record(response);
        #[cfg(test)]
        response.extensions_mut().insert(event.clone());
        self.1.submit(event);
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

    fn record(self, response: &Response) -> Value {
        let level = match response.status().as_u16() {
            500..=599 => "error",
            400..=499 => "warn",
            _ => "info",
        };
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
            "status": response.status().as_u16(), "level": level, "head": self.head,
            "returned_rows": rows,
            "returned_workspace_id": self.workspace.filter(|_| rows.is_some_and(|n| n > 0)).map(|id| id.to_string()),
        })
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
        write_event(&mut &mut [0u8; 0][..], json!({}), &lost);
        let mut out = vec![];
        write_event(&mut out, json!({}), &lost);
        assert_eq!(
            serde_json::from_slice::<Value>(&out).unwrap()["suppressed_events"],
            3
        );
        assert_eq!(lost.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn shutdown_reports_pending_loss_once_without_attributing_a_read() {
        let (tx, rx) = std::sync::mpsc::channel();
        struct Sink(std::sync::mpsc::Sender<Vec<u8>>);
        impl Write for Sink {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                self.0.send(data.to_vec()).unwrap();
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let writer = Writer::with_sink(Sink(tx), 1).unwrap();
        writer.lost.store(3, Ordering::Relaxed);
        writer.drain().await.unwrap();
        writer.drain().await.unwrap();
        let gap: Value = serde_json::from_slice(&rx.try_recv().unwrap()).unwrap();
        assert_eq!(gap["suppressed_events"], 3);
        assert_eq!(gap["operation"], "audit.gap");
        assert!(gap.get("returned_workspace_id").is_none());
        assert!(rx.try_recv().is_err());
        let broken = Writer::with_sink(&mut [0u8; 0][..], 1).unwrap();
        broken.lost.store(3, Ordering::Relaxed);
        assert!(matches!(
            broken.drain().await,
            Err(crate::ServerError::AuditDrain)
        ));
        assert_eq!(broken.lost.load(Ordering::Relaxed), 3);
    }

    #[tokio::test]
    async fn stalled_sink_does_not_block_requests_and_shutdown_drains_the_queue() {
        use std::sync::{mpsc as sync, Mutex};
        struct Sink {
            resume: Option<sync::Receiver<()>>,
            started: Option<oneshot::Sender<()>>,
            output: Arc<Mutex<Vec<u8>>>,
        }
        impl Write for Sink {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                if let Some(started) = self.started.take() {
                    started.send(()).unwrap();
                    self.resume.take().unwrap().recv().unwrap();
                }
                self.output.lock().unwrap().extend_from_slice(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let (resume, wait) = sync::channel();
        let (started, ready) = oneshot::channel();
        let output = Arc::new(Mutex::new(Vec::new()));
        let writer = Writer::with_sink(
            Sink {
                resume: Some(wait),
                started: Some(started),
                output: output.clone(),
            },
            64,
        )
        .unwrap();
        writer.submit(json!({"index":0}));
        ready.await.unwrap();
        for index in 1..=65 {
            writer.submit(json!({"index":index}));
        }
        assert_eq!(writer.lost.load(Ordering::Relaxed), 1);
        assert!(matches!(
            writer
                .drain_with_timeout(std::time::Duration::from_millis(10))
                .await,
            Err(crate::ServerError::AuditDrain)
        ));
        resume.send(()).unwrap();
        writer.drain().await.unwrap();
        let lines = String::from_utf8(output.lock().unwrap().clone()).unwrap();
        let events: Vec<Value> = lines
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(events.len(), 65);
        assert_eq!(events[1]["suppressed_events"], 1);
        assert_eq!(events[64]["index"], 64);
        assert_eq!(writer.lost.load(Ordering::Relaxed), 0);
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
        for (method, status, rows, returned, level) in [
            ("GET", StatusCode::OK, 5, true, "info"),
            ("GET", StatusCode::OK, 0, false, "info"),
            ("GET", StatusCode::FORBIDDEN, 5, false, "warn"),
            ("GET", StatusCode::INTERNAL_SERVER_ERROR, 0, false, "error"),
            ("HEAD", StatusCode::OK, 5, false, "info"),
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
            assert_eq!(evidence["level"], level);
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
