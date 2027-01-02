use super::{reply, Reply, ORG_ID, ORG_SLUG};
use axum::http::Method;
use percent_encoding::percent_decode_str;
use serde_json::{json, Value};
use std::collections::HashMap;
use time::{format_description::well_known::Rfc3339, Duration, OffsetDateTime};
use uuid::Uuid;

#[derive(Default)]
pub(super) struct Deployments {
    models: HashMap<(String, String), Task>,
}

struct Task {
    info: Value,
    versions: Vec<Value>,
}

impl Task {
    fn version(&self, reference: &str) -> Option<&Value> {
        self.versions
            .iter()
            .find(|v| v["id"] == reference || v["name"] == reference)
    }
}

fn problem(status: u16, code: &str) -> Reply {
    reply(
        status,
        json!({"type":format!("https://gradiated.com/problems/{code}"),"title":code,
        "detail":format!("fake: {code}"), "status":status, "code":code}),
    )
}

impl Deployments {
    pub fn handle(
        &mut self,
        method: &Method,
        route: &str,
        claims: Option<Value>,
        body: &Value,
    ) -> Reply {
        let Some(claims) = claims else {
            return problem(401, "unauthenticated");
        };
        if claims["act"]["sub"] != "service:grad" || claims["act"].get("act").is_some() {
            return problem(403, "forbidden");
        }
        let parts: Vec<_> = route
            .split('/')
            .map(|s| percent_decode_str(s).decode_utf8_lossy().into_owned())
            .collect();
        let Some((workspace, path)) = parts.split_first() else {
            return problem(404, "not_found");
        };
        if claims["ws"] != *workspace {
            return problem(404, "not_found");
        }
        let playground = method == Method::POST && path == ["playground-credentials"];
        let scope = if playground {
            "playground:issue"
        } else if method == Method::GET {
            "models:read"
        } else {
            "models:deploy"
        };
        if !claims["scope"]
            .as_str()
            .unwrap_or_default()
            .split_whitespace()
            .any(|s| s == scope)
        {
            return problem(403, "insufficient_scope");
        }
        if path == ["member"] {
            return reply(
                200,
                json!({"user_id":claims["sub"],"role":"admin","workspace_id":workspace,
                "workspace_name":"Fake workspace","organization_id":ORG_ID,
                "organization_name":"Acme","organization_slug":ORG_SLUG}),
            );
        }
        if playground {
            let expires = OffsetDateTime::now_utc() + Duration::hours(1);
            return reply(
                201,
                json!({"secret":format!("grad_playground_{}",Uuid::new_v4()),
                "expires_at":expires.format(&Rfc3339).expect("valid date")}),
            );
        }
        let [kind, name, tail @ ..] = path else {
            return problem(404, "not_found");
        };
        if kind != "models" {
            return problem(404, "not_found");
        }
        let key = (workspace.clone(), name.clone());
        if method == Method::POST && tail == ["versions"] {
            let artifact = body["artifact"].as_str().unwrap_or_default();
            let Some((_, version)) = artifact
                .split_once('@')
                .filter(|(a, v)| !a.is_empty() && !v.is_empty() && !v.contains('@'))
            else {
                return problem(422, "validation_error");
            };
            let task = self.models.entry(key).or_insert_with(|| Task {
                info: json!({"id":Uuid::new_v4().to_string(), "name":name, "production_version_id":null}),
                versions: vec![],
            });
            if let Some(existing) = task.versions.iter().find(|v| v["artifact"] == artifact) {
                return reply(200, existing.clone());
            }
            let entry = json!({"id":Uuid::new_v4().to_string(), "name":body["name"].as_str().unwrap_or(version),
                "task":name, "artifact":artifact, "status":"available", "is_production":false,
                "adapter":{"format":"lora","source":{"artifact_id":artifact,"sha256":"f".repeat(64)}}, "qualification":{"outcome":"passed"}});
            task.versions.push(entry.clone());
            return reply(201, entry);
        }
        let Some(task) = self.models.get_mut(&key) else {
            return problem(404, "not_found");
        };
        match (method, tail) {
            (&Method::GET, []) => reply(200, task.info.clone()),
            (&Method::GET, [versions, reference]) if versions == "versions" => task
                .version(reference)
                .map_or_else(|| problem(404, "not_found"), |v| reply(200, v.clone())),
            (&Method::PUT, [production]) if production == "production" => {
                let Some(version) = task.version(body["version_id"].as_str().unwrap_or_default())
                else {
                    return problem(404, "not_found");
                };
                task.info["production_version_id"] = version["id"].clone();
                reply(200, task.info.clone())
            }
            _ => problem(405, "method_not_allowed"),
        }
    }
}
