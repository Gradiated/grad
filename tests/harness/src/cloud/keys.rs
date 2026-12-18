//! The product's delegated key routes (`keys:manage`): a member's own console
//! keys, which then authenticate through `grad_lookup_key_v1`.
use super::{auth::Directory, reply, Reply, ORG_ID};
use crate::Result;
use axum::http::Method;
use base64::{engine::general_purpose::URL_SAFE_NO_PAD as B64, Engine};
use serde_json::{json, Value};
use std::sync::Mutex;
use time::{format_description::well_known::Rfc3339, OffsetDateTime};
use uuid::Uuid;

#[derive(Default)]
pub(super) struct Keys {
    /// Each key's record and secret, oldest first.
    rows: Vec<(Value, String)>,
    /// Answer 503, as a product API outage would.
    pub down: bool,
}

fn problem(status: u16, code: &str, detail: &str) -> Reply {
    reply(
        status,
        json!({"type":format!("https://gradiated.com/problems/{code}"),"title":code,
        "detail":detail, "status":status, "code":code}),
    )
}

pub(super) async fn handle(
    keys: &Mutex<Keys>,
    directory: &Directory,
    method: &Method,
    path: &[&str],
    claims: Option<Value>,
    body: &Value,
) -> Result<Reply> {
    let Some(claims) = claims else {
        return Ok(problem(401, "unauthenticated", "fake: no delegated token"));
    };
    let [workspace, _, tail @ ..] = path else {
        return Ok(problem(404, "not_found", "fake: no route"));
    };
    let user = claims["sub"].as_str().unwrap_or_default();
    if claims["act"]["sub"] != "service:grad" || claims["ws"] != *workspace {
        return Ok(problem(
            403,
            "forbidden",
            "The token is for another workspace.",
        ));
    }
    if !claims["scope"]
        .as_str()
        .unwrap_or_default()
        .split_whitespace()
        .any(|s| s == "keys:manage")
    {
        return Ok(problem(
            403,
            "forbidden",
            "The token lacks the keys:manage scope.",
        ));
    }
    if keys.lock().unwrap().down {
        return Ok(problem(503, "unavailable", "fake: down"));
    }
    let Some(role) = directory.role(user, workspace).await? else {
        return Ok(problem(
            404,
            "not_found",
            "The workspace does not exist or is not accessible.",
        ));
    };
    let now = OffsetDateTime::now_utc().format(&Rfc3339)?;
    match (method, tail) {
        (&Method::GET, []) => {
            let rows = keys.lock().unwrap();
            let data: Vec<_> = rows
                .rows
                .iter()
                .filter(|(k, _)| k["workspace_id"] == *workspace)
                .map(|(k, _)| k.clone())
                .collect();
            Ok(reply(200, json!({"data":data,"next_cursor":null})))
        }
        (&Method::POST, []) => {
            let extra = body
                .as_object()
                .is_none_or(|o| o.keys().any(|k| k != "name" && k != "expires_at"));
            if extra || !body["name"].as_str().is_some_and(|s| !s.is_empty()) {
                return Ok(problem(422, "validation_error", "fake: invalid body"));
            }
            let mut random = [0u8; 32];
            getrandom::fill(&mut random).map_err(|_| "fixture randomness failed")?;
            let secret = format!("grad_{}", B64.encode(random));
            directory
                .key(&json!({"token":secret,"workspace_id":workspace,"role":role,
                    "expires_at":body["expires_at"]}))
                .await?;
            let record = json!({"id":Uuid::new_v4().to_string(),"organization_id":ORG_ID,
                "workspace_id":workspace,"name":body["name"],"expires_at":body["expires_at"],
                "revoked_at":null,"created_by":user,"created_at":now,"updated_at":now});
            keys.lock()
                .unwrap()
                .rows
                .push((record.clone(), secret.clone()));
            Ok(reply(201, json!({"api_key":record,"secret":secret})))
        }
        (&Method::DELETE, [id]) => {
            let found = keys
                .lock()
                .unwrap()
                .rows
                .iter()
                .find(|(k, _)| k["id"] == *id && k["workspace_id"] == *workspace)
                .cloned();
            let Some((record, secret)) = found else {
                return Ok(problem(404, "not_found", "The API key was not found."));
            };
            if role != "admin" && record["created_by"] != user {
                return Ok(problem(
                    403,
                    "forbidden",
                    "Only admins can revoke API keys created by someone else.",
                ));
            }
            if !record["revoked_at"].is_null() {
                return Ok(reply(200, record));
            }
            directory
                .key(&json!({"token":secret,"remove":true}))
                .await?;
            let mut rows = keys.lock().unwrap();
            let row = rows
                .rows
                .iter_mut()
                .find(|(k, _)| k["id"] == *id)
                .ok_or("fixture key vanished")?;
            row.0["revoked_at"] = json!(now);
            row.0["updated_at"] = json!(now);
            Ok(reply(200, row.0.clone()))
        }
        _ => Ok(problem(405, "method_not_allowed", "fake: method")),
    }
}
