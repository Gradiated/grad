//! Loopback product API for the live suites. Each stack owns an isolated
//! directory, signing key, ledger and deployment history.
mod auth;
mod billing;
mod deploy;
mod keys;

use crate::{Result, API_KEY, CLOUD_WORKSPACE_ID};
use auth::{Directory, Issuer};
use axum::{
    body::Bytes,
    extract::State,
    http::{header, HeaderMap, Method, StatusCode, Uri},
    response::{IntoResponse, Response},
    Json, Router,
};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, HashMap},
    fs::OpenOptions,
    io::Write,
    path::Path,
    sync::{Arc, Mutex},
};
use tokio::{net::TcpListener, task::JoinHandle};
use uuid::Uuid;

const ORG_ID: &str = "00000000-0000-4000-8000-00000000000a";
const ORG_SLUG: &str = "acme";

pub struct Cloud {
    pub url: String,
    pub env: BTreeMap<String, String>,
    pub gateway_token: String,
    server: JoinHandle<()>,
    directory: Arc<Directory>,
}

impl Cloud {
    pub async fn close(&self) {
        self.server.abort();
        self.directory.close().await;
    }
}

struct App {
    directory: Arc<Directory>,
    issuer: Issuer,
    ledger: Mutex<billing::Ledger>,
    deployments: Mutex<deploy::Deployments>,
    keys: Mutex<keys::Keys>,
    traces: Mutex<HashMap<String, Vec<Value>>>,
    gateway_token: String,
    gateway_url: String,
    client: reqwest::Client,
}

pub async fn start(database_url: &str, inference_url: &str, scratch: &Path) -> Result<Cloud> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let url = format!("http://{}", listener.local_addr()?);
    let issuer = Issuer::new(&url)?;
    let assertion = scratch.join("fixture-assertion");
    let mut options = OpenOptions::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options
        .create_new(true)
        .write(true)
        .open(&assertion)?
        .write_all(issuer.assertion.as_bytes())?;
    let directory = Arc::new(Directory::new(database_url).await?);
    if let Err(error) = directory
        .key(&json!({"token":API_KEY,"workspace_id":CLOUD_WORKSPACE_ID}))
        .await
    {
        directory.close().await;
        return Err(error);
    }
    let gateway_token = Uuid::new_v4().to_string();
    let env = [
        ("AUTH_MODE", "cloud".into()),
        ("BILLING_MODE", "cloud".into()),
        ("GRAD_CLOUD_AUTH_DATABASE_URL", database_url.to_owned()),
        ("GRAD_CLOUD_AUTH_SCHEMA", directory.schema.clone()),
        ("GRAD_CLOUD_JWKS_URL", format!("{url}/api/auth/jwks")),
        ("GRAD_CLOUD_JWT_ISSUER", url.clone()),
        (
            "GRAD_CLOUD_TOKEN_URL",
            format!("{url}/api/auth/oauth2/token"),
        ),
        (
            "GRAD_CLOUD_CLIENT_ASSERTION_FILE",
            assertion.display().to_string(),
        ),
        (
            "GRAD_CLOUD_BILLING_URL",
            format!("{url}/api/internal/v1/billing"),
        ),
        (
            "GRAD_CLOUD_PRICES_URL",
            format!("{url}/api/internal/v1/billing/prices?product=training"),
        ),
        ("GRAD_CLOUD_GATEWAY_URL", format!("{url}/gateway/v1")),
        ("GRAD_CLOUD_GATEWAY_TOKEN", gateway_token.clone()),
        ("CLOUD_INTERNAL_API_URL", url.clone()),
        ("GRAD_CLOUD_TRACES_ENABLED", "true".into()),
        ("GRAD_WORKSPACE_PURGE_DELAY_SECONDS", "0".into()),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_owned(), value))
    .collect();
    let app = App {
        directory: directory.clone(),
        issuer,
        ledger: Mutex::default(),
        traces: Mutex::default(),
        deployments: Mutex::default(),
        keys: Mutex::default(),
        gateway_token: gateway_token.clone(),
        gateway_url: format!("{}/chat/completions", inference_url.trim_end_matches('/')),
        client: reqwest::Client::new(),
    };
    let router = Router::new().fallback(handle).with_state(Arc::new(app));
    let server = tokio::spawn(async move {
        if let Err(error) = axum::serve(listener, router).await {
            eprintln!("Cloud fixture listener failed: {error}");
        }
    });
    Ok(Cloud {
        url,
        env,
        gateway_token,
        directory,
        server,
    })
}

type Reply = (StatusCode, Json<Value>);
fn reply(code: u16, body: Value) -> Reply {
    (
        StatusCode::from_u16(code).expect("fixture HTTP status"),
        Json(body),
    )
}

async fn handle(
    State(app): State<Arc<App>>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    raw: Bytes,
) -> Response {
    let path = uri.path();
    let bearer = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "))
        .unwrap_or_default();
    let body: Value = serde_json::from_slice(&raw).unwrap_or_default();
    let workspace = body["workspace_id"].as_str().unwrap_or_default();
    let result = match path {
        "/api/auth/jwks" => Ok(reply(200, app.issuer.jwks())),
        "/api/auth/oauth2/token" if method == Method::POST => app.issuer.exchange(&raw),
        "/gateway/v1/chat/completions" => app.gateway(bearer, &headers, &body).await,
        _ if path.starts_with("/_control/") => app.control(path, workspace, &body).await,
        _ => {
            let claims = app.issuer.internal_claims(bearer);
            let route = path
                .strip_prefix("/api/internal/v1/training/workspaces/")
                .map(|r| r.split('/').collect::<Vec<_>>());
            if let Some(parts) = route.filter(|p| p.get(1) == Some(&"api-keys")) {
                let request = keys::Request {
                    method: &method,
                    path: &parts,
                    query: uri.query(),
                    idempotency: headers.get("idempotency-key").and_then(|v| v.to_str().ok()),
                    body: &body,
                };
                keys::handle(&app.keys, &app.directory, request, claims).await
            } else if let Some(route) = path
                .strip_prefix("/api/internal/v1/training/workspaces/")
                .filter(|r| !r.contains("/integrations/"))
            {
                Ok(app
                    .deployments
                    .lock()
                    .unwrap()
                    .handle(&method, route, claims, &body))
            } else if !authorized(path, claims.as_ref()) {
                Ok(reply(401, json!({"detail":"invalid service token"})))
            } else if path == "/api/internal/v1/billing/prices" && method == Method::GET {
                return billing::catalog(&headers);
            } else if method != Method::POST {
                Ok(reply(405, json!({"detail":"POST only"})))
            } else {
                Ok(app.internal(path, workspace, &body))
            }
        }
    };
    result
        .unwrap_or_else(|error| {
            eprintln!("Cloud fixture request failed on {path}: {error}");
            reply(500, json!({"detail":"Cloud fixture request failed"}))
        })
        .into_response()
}

fn authorized(path: &str, claims: Option<&Value>) -> bool {
    let Some(claims) = claims else {
        return false;
    };
    let needed = match path {
        "/api/internal/v1/billing/prices" => "billing:prices",
        "/api/internal/v1/billing/check" => "billing:check",
        "/api/internal/v1/billing/usage-events" => "billing:usage",
        "/api/internal/v1/training/eval-versions" => "evals:versions",
        "/api/internal/v1/training/traces:pull" => "traces:pull",
        _ if path.contains("/integrations/") => "integrations:resolve",
        _ => return false,
    };
    claims["sub"] == "service:grad"
        && claims.get("act").is_none()
        && claims["scope"]
            .as_str()
            .unwrap_or_default()
            .split_whitespace()
            .any(|s| s == needed)
}

impl App {
    async fn gateway(&self, bearer: &str, headers: &HeaderMap, body: &Value) -> Result<Reply> {
        if bearer != self.gateway_token {
            return Ok(reply(
                401,
                json!({"error":{"message":"invalid gateway credential"}}),
            ));
        }
        let Some(workspace) = headers
            .get("x-gradiated-workspace")
            .filter(|v| !v.is_empty())
        else {
            return Ok(reply(
                400,
                json!({"error":{"message":"X-Gradiated-Workspace is required"}}),
            ));
        };
        let response = self
            .client
            .post(&self.gateway_url)
            .header("X-Grad-Workspace", workspace)
            .json(body)
            .send()
            .await?;
        Ok((response.status(), Json(response.json().await?)))
    }

    async fn control(&self, path: &str, workspace: &str, body: &Value) -> Result<Reply> {
        let scopes = body["scopes"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>();
        let payload = match path {
            "/_control/keys" => {
                self.directory.key(body).await?;
                json!({})
            }
            "/_control/keys-down" => {
                self.keys.lock().unwrap().down = body["down"] == true;
                json!({})
            }
            "/_control/console-token" => {
                let role = if body["role"] == "member" {
                    "member"
                } else {
                    "admin"
                };
                let user = self.directory.member(workspace, role).await?;
                let claims = json!({"sub":user,"ws":workspace,"org":ORG_ID});
                // An MCP agent's token for the same member (`"mcp": true`).
                let token = if body["mcp"] == true {
                    let mut claims = claims;
                    claims["act"] = json!({"sub":"service:mcp"});
                    self.issuer.access("service:mcp", "training:mcp", claims)?
                } else {
                    self.issuer
                        .access("gradiated-console", "training", claims)?
                };
                json!({"token":token})
            }
            "/_control/service-access-token" => {
                let service = body["service"].as_str().unwrap_or("service:inference");
                let mut claims = json!({"sub":service});
                if let Some(details) = body.get("authorization_details") {
                    claims["authorization_details"] = details.clone();
                }
                let token = self.issuer.access(service, &scopes.join(" "), claims)?;
                json!({"token":token})
            }
            "/_control/service-token" => json!({"token":self.issuer.legacy(workspace,&scopes)?}),
            "/_control/balance" => {
                let mut ledger = self.ledger.lock().unwrap();
                if let Some(amount) = body["nano_usd"].as_i64() {
                    ledger.balances.insert(workspace.to_owned(), amount);
                } else {
                    ledger.balances.remove(workspace);
                }
                json!({})
            }
            "/_control/usage-events" => json!({"events":self.ledger.lock().unwrap().events}),
            "/_control/gateway-records" => {
                let mut traces = self.traces.lock().unwrap();
                let rows = traces.entry(workspace.to_owned()).or_default();
                if let Some(records) = body["records"].as_array() {
                    rows.extend_from_slice(records);
                }
                json!({"records":rows.len()})
            }
            _ => return Ok(reply(404, json!({"detail":"unknown control route"}))),
        };
        Ok(reply(200, payload))
    }

    fn internal(&self, path: &str, workspace: &str, body: &Value) -> Reply {
        match path {
            "/api/internal/v1/billing/check" => self.ledger.lock().unwrap().check(workspace, body),
            "/api/internal/v1/billing/usage-events" => self.ledger.lock().unwrap().ingest(body),
            "/api/internal/v1/training/eval-versions" => {
                let Some((name, version)) = body["artifact_id"]
                    .as_str()
                    .and_then(|a| a.split_once('@'))
                    .filter(|(name, v)| !name.is_empty() && !v.is_empty())
                else {
                    return reply(422, json!({"detail":"not name@version"}));
                };
                reply(
                    200,
                    json!({"model":format!("{ORG_SLUG}/{name}/{version}"),"eval_only":true}),
                )
            }
            "/api/internal/v1/training/traces:pull" => {
                let traces = self.traces.lock().unwrap();
                let rows = traces.get(workspace).map(Vec::as_slice).unwrap_or_default();
                let offset = body["cursor"]
                    .as_str()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or_default()
                    .min(rows.len());
                let limit = body["limit"].as_u64().unwrap_or(500).clamp(1, 500) as usize;
                // The opaque cursor advances over ingested records, including filtered traces.
                let next = (offset + limit).min(rows.len());
                let models = body["filter"]["models"].as_array();
                let page: Vec<_> = rows[offset..next]
                    .iter()
                    .filter(|row| {
                        row["type"] != "trace"
                            || models.is_none_or(|m| m.contains(&row["metadata"]["model"]))
                    })
                    .collect();
                reply(
                    200,
                    json!({"records":page,"cursor":next.to_string(),"has_more":next<rows.len()}),
                )
            }
            _ => reply(404, json!({"detail":"unknown internal route"})),
        }
    }
}
