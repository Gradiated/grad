use super::credentials;
use crate::{
    common::{check_slug, List},
    error::{Problem, Result},
    AppState, Principal,
};
use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    routing::{get, post},
    Extension, Json, Router,
};
use grad_store::{sources::Binding, RunQuery, Store};
use reqwest::{Method, Url};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::net::IpAddr;

pub(super) fn routes() -> Router<AppState> {
    Router::new()
        .route("/integrations", get(list).post(create))
        .route(
            "/integrations/{name}",
            get(one).patch(update).delete(remove),
        )
        .route("/integrations/{name}/test", post(test))
}
fn cloud() -> bool {
    std::env::var("AUTH_MODE").as_deref() == Ok("cloud")
}
fn invalid() -> Problem {
    Problem::invalid("Invalid integration provider or credentials.")
}
fn fields(provider: &str) -> Result<(&'static str, &'static str)> {
    Ok(match provider {
        "langfuse" => ("https://cloud.langfuse.com", "public_key"),
        "langsmith" => ("https://api.smith.langchain.com", "api_key"),
        "braintrust" => ("https://api.braintrust.dev", "api_key"),
        "posthog" => ("https://us.posthog.com", "personal_api_key"),
        "huggingface" => ("https://huggingface.co", "token"),
        "wandb" => ("https://api.wandb.ai", "api_key"),
        "mlflow" => ("", "token"),
        _ => return Err(invalid()),
    })
}

fn blocked(ip: IpAddr, private: bool) -> bool {
    match ip {
        IpAddr::V4(v) => {
            v.is_link_local()
                || v.is_unspecified()
                || v.is_multicast()
                || v.is_broadcast()
                || v.octets()[0] == 0
                || v.octets() == [100, 100, 100, 200]
                || private
                    && (v.is_loopback()
                        || v.is_private()
                        || v.octets()[0] == 100 && v.octets()[1] & 0xc0 == 0x40)
        }
        IpAddr::V6(v) => {
            v.is_multicast()
                || v.is_unspecified()
                || v.is_unicast_link_local()
                || v.segments() == [0xfd00, 0xec2, 0, 0, 0, 0, 0, 0x254]
                || v.to_ipv4_mapped()
                    .is_some_and(|v| blocked(IpAddr::V4(v), private))
                || private && (v.is_loopback() || v.is_unique_local())
        }
    }
}

fn host(provider: &str, raw: Option<&str>) -> Result<String> {
    let (default, _) = fields(provider)?;
    let value = raw
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default)
        .trim_end_matches('/');
    let error = || Problem::invalid("Invalid integration host.");
    let url = Url::parse(value).map_err(|_| error())?;
    let domain = url
        .host_str()
        .ok_or_else(error)?
        .trim_matches(['[', ']'])
        .trim_end_matches('.');
    let private = cloud();
    if value.len() > 2048
        || value.contains(['\\', '@'])
        || value.chars().any(|c| c.is_control() || c.is_whitespace())
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || !(url.scheme() == "https" || url.scheme() == "http" && !private)
        || matches!(
            domain,
            "metadata.google.internal"
                | "metadata.goog"
                | "instance-data"
                | "instance-data.ec2.internal"
        )
        || private
            && (domain == "localhost"
                || domain.ends_with(".localhost")
                || domain.ends_with(".internal")
                || domain.ends_with(".local"))
        || domain.parse().is_ok_and(|ip| blocked(ip, private))
        || (provider == "huggingface" && value != default)
    {
        return Err(error());
    }
    Ok(url.as_str().trim_end_matches('/').to_owned())
}
type Credentials = Map<String, Value>;
fn wire(provider: &str, fields_in: &Credentials) -> Result<Option<String>> {
    let (_, field) = fields(provider)?;
    for (k, v) in fields_in {
        if !(k == field || provider == "langfuse" && k == "secret_key")
            || !v
                .as_str()
                .is_some_and(|s| (1..=8192).contains(&s.len()) && !s.chars().any(char::is_control))
        {
            return Err(invalid());
        }
    }
    if provider == "mlflow" && fields_in.is_empty() {
        return Ok(None);
    }
    let value = fields_in
        .get(field)
        .and_then(Value::as_str)
        .ok_or_else(invalid)?;
    if provider == "langfuse" {
        if value.contains(':') {
            return Err(invalid());
        }
        let secret = fields_in
            .get("secret_key")
            .and_then(Value::as_str)
            .ok_or_else(invalid)?;
        return Ok(Some(format!("{value}:{secret}")));
    }
    Ok(Some(value.into()))
}
fn unpack(provider: &str, value: Option<&str>) -> Result<Credentials> {
    let mut result = Map::new();
    if let Some(v) = value {
        if provider == "langfuse" {
            let (pk, sk) = v.split_once(':').ok_or_else(invalid)?;
            result.insert("public_key".into(), json!(pk));
            result.insert("secret_key".into(), json!(sk));
        } else {
            result.insert(fields(provider)?.1.into(), json!(v));
        }
    }
    Ok(result)
}
fn param(s: &str) -> String {
    let mut url = Url::parse("https://grad.invalid/").unwrap();
    url.path_segments_mut().unwrap().push(s);
    url.path().trim_start_matches('/').to_owned()
}
async fn remote(ws: &str, method: Method, suffix: &str, body: Option<&Value>) -> Result<Value> {
    let path = format!(
        "/api/internal/v1/training/workspaces/{}/integrations{suffix}",
        param(ws)
    );
    crate::cloud::request(method, &path, body).await
}
async fn public(store: &Store, ws: &str, record: &Value) -> Result<Value> {
    let id = record["id"].as_str().ok_or_else(Problem::unavailable)?;
    let mut result =
        json!({"workspace_id":ws,"id":id,"used_by":store.integration_usage(ws,id).await?});
    for field in [
        "name",
        "provider",
        "host",
        "status",
        "last_error",
        "last_checked_at",
        "created_at",
        "updated_at",
    ] {
        result[field] = record[field].clone();
    }
    Ok(result)
}
async fn page(
    store: &Store,
    ws: &str,
    q: &RunQuery,
    provider: Option<&str>,
    name: Option<&str>,
) -> Result<Value> {
    if !cloud() {
        if let Some(n) = name {
            return Ok(
                json!({"data":store.integration(ws,n).await?.into_iter().collect::<Vec<_>>(),"next_cursor":null}),
            );
        }
        return Ok(store.integrations(ws, provider, q).await?);
    }
    let mut query = Url::parse("https://grad.invalid/").unwrap();
    query
        .query_pairs_mut()
        .append_pair("limit", &q.limit.to_string());
    for (k, opt) in [
        ("provider", provider),
        ("cursor", q.cursor.as_deref()),
        ("name", name),
    ] {
        if let Some(v) = opt {
            query.query_pairs_mut().append_pair(k, v);
        }
    }
    let raw = remote(
        ws,
        Method::GET,
        &format!("?{}", query.query().unwrap()),
        None,
    )
    .await?;
    let mut data = vec![];
    for v in raw["data"].as_array().ok_or_else(Problem::unavailable)? {
        if name.is_none_or(|n| v["name"] == n) {
            data.push(public(store, ws, v).await?);
        }
    }
    Ok(json!({"data":data,"next_cursor":raw["next_cursor"]}))
}
pub(super) async fn pick(
    store: &Store,
    ws: &str,
    provider: Option<&str>,
    name: &Value,
    required: bool,
) -> Result<Value> {
    let name = if name.is_null() {
        None
    } else {
        Some(name.as_str().ok_or_else(invalid)?)
    };
    if let Some(n) = name {
        check_slug(n)?;
    }
    if provider.is_none() && name.is_none() {
        return Err(invalid());
    }
    let page = page(
        store,
        ws,
        &RunQuery {
            limit: 2,
            ..Default::default()
        },
        provider,
        name,
    )
    .await?;
    let items = page["data"].as_array().ok_or_else(Problem::unavailable)?;
    match items.as_slice() {
        [v] if provider.is_none_or(|p| v["provider"] == p) => Ok(v.clone()),
        [] if name.is_none() && !required => Ok(Value::Null),
        [] if name.is_some() => Err(Problem::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "integration_not_found",
            "Validation failed",
            "No integration with this name exists in the workspace.",
        )),
        [] => Err(Problem::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "integration_required",
            "Validation failed",
            "Connect an integration for this provider first.",
        )),
        [_] => Err(Problem::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "integration_provider_mismatch",
            "Validation failed",
            "This integration belongs to a different provider.",
        )),
        _ => Err(Problem::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "integration_ambiguous",
            "Ambiguous integration",
            "Select an integration by name.",
        )),
    }
}
async fn named(store: &Store, ws: &str, name: &str) -> Result<Value> {
    check_slug(name)?;
    let result = page(store, ws, &RunQuery::default(), None, Some(name)).await?;
    result["data"]
        .get(0)
        .cloned()
        .ok_or_else(|| Problem::missing("integration", "integration_not_found", name))
}

pub(super) struct Resolved {
    pub host: String,
    pub value: Option<String>,
    local: Option<Binding>,
    version: Value,
}
pub(super) async fn resolve(
    store: &Store,
    ws: &str,
    id: &str,
    provider: &str,
    purpose: &str,
) -> Result<Resolved> {
    if cloud() {
        let v = remote(
            ws,
            Method::POST,
            &format!("/{}/resolve", param(id)),
            Some(&json!({"use":purpose})),
        )
        .await?;
        if v["id"] != id || v["provider"] != provider {
            return Err(invalid());
        }
        let host = host(provider, Some(v["host"].as_str().ok_or_else(invalid)?))?;
        let value = wire(provider, v["credentials"].as_object().ok_or_else(invalid)?)?;
        Ok(Resolved {
            host,
            value,
            local: None,
            version: v["version"].clone(),
        })
    } else {
        let b = store.binding(ws, id).await?;
        if b.provider != provider {
            return Err(invalid());
        }
        let host = host(provider, Some(&b.host))?;
        let value = credentials::open(ws, &b).await?;
        Ok(Resolved {
            host,
            value,
            local: Some(b),
            version: Value::Null,
        })
    }
}

#[derive(Deserialize)]
struct Filter {
    provider: Option<String>,
    limit: Option<u32>,
    cursor: Option<String>,
}
async fn list(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Query(q): Query<Filter>,
) -> Result<Json<Value>> {
    let ws = user.require("integrations:read")?;
    if let Some(p) = &q.provider {
        fields(p)?;
    }
    Ok(Json(
        page(
            &s.store,
            ws,
            &List {
                limit: q.limit,
                cursor: q.cursor,
                ..Default::default()
            }
            .query()?,
            q.provider.as_deref(),
            None,
        )
        .await?,
    ))
}
async fn one(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(name): Path<String>,
) -> Result<Json<Value>> {
    Ok(Json(
        named(&s.store, user.require("integrations:read")?, &name).await?,
    ))
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct New {
    provider: String,
    name: Option<String>,
    host: Option<String>,
    #[serde(default)]
    credentials: Credentials,
}
async fn create(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Json(input): Json<New>,
) -> Result<(StatusCode, Json<Value>)> {
    let ws = user.require("integrations:write")?;
    if let Some(n) = &input.name {
        check_slug(n)?;
    }
    let host = host(&input.provider, input.host.as_deref())?;
    let value = wire(&input.provider, &input.credentials)?;
    if cloud() {
        for n in 1..=100 {
            let name = input.name.clone().unwrap_or_else(|| {
                if n == 1 {
                    input.provider.clone()
                } else {
                    format!("{}-{n}", input.provider)
                }
            });
            let body = json!({"name":name,"provider":input.provider,"host":host,"credentials":input.credentials});
            match remote(ws, Method::POST, "", Some(&body)).await {
                Ok(v) => return Ok((StatusCode::CREATED, Json(public(&s.store, ws, &v).await?))),
                Err(e) if input.name.is_none() && e.status == StatusCode::CONFLICT => continue,
                Err(e) => return Err(e),
            }
        }
        return Err(grad_store::StoreError::Conflict.into());
    }
    let id = format!("int_{:.24}", uuid::Uuid::new_v4().simple().to_string());
    let sealed = credentials::seal(ws, &id, value.as_deref()).await?;
    let saved = s
        .store
        .insert_integration(
            ws,
            &id,
            input.name.as_deref(),
            &input.provider,
            &host,
            sealed.as_ref(),
        )
        .await?;
    Ok((StatusCode::CREATED, Json(saved)))
}
async fn update(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(name): Path<String>,
    Json(body): Json<Credentials>,
) -> Result<Json<Value>> {
    let ws = user.require("integrations:write")?;
    let target = named(&s.store, ws, &name).await?;
    if body
        .keys()
        .any(|k| !matches!(k.as_str(), "host" | "credentials"))
    {
        return Err(invalid());
    }
    if body.is_empty() {
        return Ok(Json(target));
    }
    let provider = target["provider"].as_str().ok_or_else(invalid)?;
    let id = target["id"].as_str().ok_or_else(invalid)?;
    let old = resolve(&s.store, ws, id, provider, "integration update").await?;
    let url = match body.get("host") {
        None => old.host.clone(),
        Some(Value::Null) => host(provider, None)?,
        Some(v) => host(provider, Some(v.as_str().ok_or_else(invalid)?))?,
    };
    let mut params = if url == old.host {
        unpack(provider, old.value.as_deref())?
    } else {
        Map::new()
    };
    if let Some(v) = body.get("credentials") {
        params.extend(v.as_object().ok_or_else(invalid)?.clone());
    }
    let value = wire(provider, &params)?;
    if old.value.is_some() && value.is_none() {
        return Err(invalid());
    }
    if let Some(binding) = old.local {
        let sealed = credentials::seal(ws, id, value.as_deref()).await?;
        return Ok(Json(
            s.store
                .rotate_integration(ws, &binding, &url, sealed.as_ref())
                .await?,
        ));
    }
    let patch = json!({"host":url,"credentials":params,"version":old.version});
    let res = remote(ws, Method::PATCH, &format!("/{}", param(id)), Some(&patch)).await?;
    s.store.resume_sources(ws, id).await?;
    Ok(Json(public(&s.store, ws, &res).await?))
}
async fn remove(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(name): Path<String>,
) -> Result<StatusCode> {
    let ws = user.require("integrations:write")?;
    let target = named(&s.store, ws, &name).await?;
    if target["used_by"]["count"] != 0 {
        return Err(Problem::integration_in_use(target["used_by"].clone()));
    }
    if cloud() {
        let id = target["id"].as_str().ok_or_else(invalid)?;
        remote(ws, Method::DELETE, &format!("/{}", param(id)), None).await?;
    } else {
        s.store.remove_integration(ws, &name).await?;
    }
    Ok(StatusCode::NO_CONTENT)
}

async fn probe(provider: &str, conn: &Resolved) -> Option<()> {
    let url = Url::parse(&conn.host).ok()?;
    let domain = url.host_str()?;
    let port = url.port_or_known_default()?;
    let addrs = tokio::net::lookup_host((domain, port))
        .await
        .ok()?
        .collect::<Vec<_>>();
    if addrs.is_empty() || addrs.iter().any(|ip| blocked(ip.ip(), cloud())) {
        return None;
    }
    let client = reqwest::Client::builder()
        .no_proxy()
        .resolve_to_addrs(domain, &addrs)
        .redirect(reqwest::redirect::Policy::none())
        .timeout(std::time::Duration::from_secs(10))
        .build()
        .ok()?;
    let get = |path: &str| client.get(format!("{}{path}", conn.host));
    let secret = conn.value.as_deref().unwrap_or_default();
    let request = match provider {
        "langfuse" => {
            let (user, pass) = secret.split_once(':')?;
            get("/api/public/projects").basic_auth(user, Some(pass))
        }
        "langsmith" => get("/api/v1/sessions?limit=1").header("x-api-key", secret),
        "braintrust" => get("/v1/project?limit=1").bearer_auth(secret),
        "posthog" => get("/api/users/@me/").bearer_auth(secret),
        "huggingface" => get("/api/whoami-v2").bearer_auth(secret),
        "wandb" => client
            .post(format!("{}/graphql", conn.host))
            .basic_auth("api", Some(secret))
            .json(&json!({"query":"query { viewer { id } }"})),
        "mlflow" => {
            let q = get("/api/2.0/mlflow/experiments/search?max_results=1");
            if secret.is_empty() {
                q
            } else {
                q.bearer_auth(secret)
            }
        }
        _ => return None,
    };
    request
        .send()
        .await
        .ok()?
        .status()
        .is_success()
        .then_some(())
}
async fn test(
    State(s): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(name): Path<String>,
) -> Result<Json<Value>> {
    let ws = user.require("integrations:write")?;
    let target = named(&s.store, ws, &name).await?;
    let id = target["id"].as_str().ok_or_else(invalid)?;
    let provider = target["provider"].as_str().ok_or_else(invalid)?;
    let conn = resolve(&s.store, ws, id, provider, "integration test").await?;
    let error = tokio::time::timeout(std::time::Duration::from_secs(12), probe(provider, &conn))
        .await
        .ok()
        .flatten()
        .is_none()
        .then_some("The provider could not be reached or rejected the credentials.");
    if let Some(b) = conn.local {
        return Ok(Json(s.store.check_integration(ws, &b, error).await?));
    }
    let now = time::OffsetDateTime::now_utc()
        .format(&time::format_description::well_known::Rfc3339)
        .map_err(|_| Problem::internal())?;
    let body = json!({"version":conn.version,"status":if error.is_none(){"active"}else{"failing"},"last_error":error,"last_checked_at":now});
    let record = remote(ws, Method::PATCH, &format!("/{}", param(id)), Some(&body)).await?;
    Ok(Json(public(&s.store, ws, &record).await?))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_binding() {
        assert_eq!(host("huggingface", None).unwrap(), "https://huggingface.co");
        assert!(host("huggingface", Some("https://huggingface.co.example.org")).is_err());
        for url in [
            "https://169.254.169.254",
            "http://[fe80::1]",
            "http://metadata.google.internal.",
            "https://user:pass@example.org",
            "https://example.org?q=1",
        ] {
            assert!(host("mlflow", Some(url)).is_err());
        }
        assert!(wire("langfuse", &unpack("langsmith", Some("sample")).unwrap()).is_err());
        assert_eq!(
            wire(
                "langfuse",
                &unpack("langfuse", Some("public:private")).unwrap()
            )
            .unwrap()
            .as_deref(),
            Some("public:private")
        );
    }
}
