use crate::{
    auth::Principal,
    cloud::keys::{self as cloud_keys, Call},
    common::{check_slug, cursor, idempotency, position},
    error::{Problem, Result},
    AppState,
};
use axum::{
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    routing::get,
    Extension, Json, Router,
};
use grad_store::control::{NewKey, Period};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use time::{format_description::well_known::Rfc3339, OffsetDateTime};

pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/keys", get(keys).post(issue))
        .route("/keys/{id}", get(key).delete(revoke))
        .route("/usage", get(usage))
        .route("/usage/summary", get(summary))
}

#[derive(Deserialize)]
struct Issue {
    name: String,
    /// Self-hosted: omitted grants `admin`. Cloud keys have their creator's role.
    scopes: Option<Vec<String>>,
    /// Cloud only: an RFC 3339 time in the future.
    expires_at: Option<String>,
}
const SCOPES: &[&str] = &[
    "admin",
    "datasets:read",
    "datasets:write",
    "runs:read",
    "runs:write",
    "artifacts:read",
    "artifacts:write",
    "artifacts:pin",
    "integrations:read",
    "integrations:write",
    "sources:read",
    "sources:write",
    "deployments:write",
    "feedback:write",
    "env:serve",
];

async fn issue(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Json(input): Json<Issue>,
) -> Result<(StatusCode, Json<Value>)> {
    if state.cloud.is_some() {
        return cloud_issue(&headers, &user, input).await;
    }
    let ws = user.require("admin")?;
    check_slug(&input.name)?;
    if input.expires_at.is_some() {
        return Err(Problem::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "key_expiry_unsupported",
            "Key expiry unsupported",
            "Keys on a self-hosted server do not expire. Revoke the key when you no longer need it.",
        ));
    }
    let requested = input.scopes.unwrap_or_else(|| vec!["admin".into()]);
    if requested.is_empty() || requested.iter().any(|k| !SCOPES.contains(&k.as_str())) {
        return Err(Problem::invalid("Expected one or more workspace scopes."));
    }
    let mut scopes = Vec::new();
    for scope in requested {
        if !scopes.contains(&scope) {
            scopes.push(scope);
        }
    }
    let mut random = [0u8; 24];
    getrandom::fill(&mut random).map_err(|_| Problem::internal())?;
    let secret = format!("grad_{}", hex::encode(random));
    let sha = |s: &str| hex::encode(Sha256::digest(s.as_bytes()));
    let record = state
        .store
        .issue_key(
            ws,
            NewKey {
                name: &input.name,
                scopes: &json!(scopes),
                prefix: &secret[..12],
                digest: &sha(&secret),
                request_id: idempotency(&headers)?,
                request_hash: &sha(&json!({"name":input.name,"scopes":scopes}).to_string()),
            },
        )
        .await?
        .ok_or_else(|| {
            Problem::new(
                StatusCode::CONFLICT,
                "idempotency_replay_unavailable",
                "Response not replayable",
                "The key already exists and its secret was shown only once.",
            )
        })?;
    Ok((
        StatusCode::CREATED,
        Json(json!({"key":record,"secret":secret})),
    ))
}

async fn cloud_issue(
    headers: &HeaderMap,
    user: &Principal,
    input: Issue,
) -> Result<(StatusCode, Json<Value>)> {
    check_slug(&input.name)?;
    if input.scopes.is_some() {
        return Err(Problem::invalid(
            "Cloud keys have their creator's role: omit scopes.",
        ));
    }
    if let Some(at) = &input.expires_at {
        let at = OffsetDateTime::parse(at, &Rfc3339)
            .map_err(|_| Problem::invalid("Expected expires_at as an RFC 3339 time."))?;
        if at <= OffsetDateTime::now_utc() {
            return Err(Problem::invalid("expires_at must be in the future."));
        }
    }
    let body = json!({"name": input.name, "expires_at": input.expires_at});
    let created = cloud_keys::call(headers, user, Call::Create(&body)).await?;
    Ok((
        StatusCode::CREATED,
        Json(json!({"key": cloud_keys::key(&created["api_key"]), "secret": created["secret"]})),
    ))
}

async fn get_key(
    state: &AppState,
    headers: &HeaderMap,
    user: &Principal,
    id: &str,
    revoke: bool,
) -> Result<Json<Value>> {
    if state.cloud.is_some() {
        let missing = || Problem::missing("key", "key_not_found", id);
        if !cloud_keys::is_id(id) {
            return Err(missing());
        }
        if revoke {
            return match cloud_keys::call(headers, user, Call::Revoke(id)).await {
                Ok(key) => Ok(Json(cloud_keys::key(&key))),
                Err(e) if e.status == StatusCode::NOT_FOUND => Err(missing()),
                Err(e) => Err(e),
            };
        }
        let listed = cloud_keys::call(headers, user, Call::List).await?;
        return listed["data"]
            .as_array()
            .and_then(|keys| keys.iter().find(|k| k["id"] == id))
            .map(|k| Json(cloud_keys::key(k)))
            .ok_or_else(missing);
    }
    state
        .store
        .workspace_key(user.require("admin")?, id, revoke)
        .await?
        .map(Json)
        .ok_or_else(|| Problem::missing("key", "key_not_found", id))
}
async fn key(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    get_key(&state, &headers, &user, &id, false).await
}
async fn revoke(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    get_key(&state, &headers, &user, &id, true).await
}

#[derive(Deserialize, Default)]
struct Filter {
    limit: Option<u32>,
    cursor: Option<String>,
    from: Option<String>,
    to: Option<String>,
    kind: Option<String>,
    run_id: Option<String>,
    eval_id: Option<String>,
    group_by: Option<String>,
}
impl Filter {
    fn page(&self) -> Result<(i64, i64)> {
        let n = self.limit.unwrap_or(50);
        if !(1..=200).contains(&n) {
            return Err(Problem::invalid("Expected a limit between 1 and 200."));
        }
        let offset = i64::try_from(position(self.cursor.as_deref())?)
            .map_err(|_| Problem::invalid("Invalid cursor"))?;
        Ok((n.into(), offset))
    }
    fn period(self) -> Result<Period> {
        let start = bound(self.from.as_deref(), false)?;
        let end = bound(self.to.as_deref(), true)?;
        if start.zip(end).is_some_and(|(lo, hi)| lo >= hi) {
            return Err(Problem::invalid("The period is empty."));
        }
        if self
            .group_by
            .as_deref()
            .is_some_and(|g| !matches!(g, "day" | "week" | "month" | "model" | "recipe" | "kind"))
            || self.kind.as_deref().is_some_and(|k| {
                !matches!(
                    k,
                    "training" | "trainer" | "eval" | "scoring" | "labeling" | "teacher"
                )
            })
        {
            return Err(Problem::invalid("Invalid usage filter."));
        }
        let iso = |d: OffsetDateTime| {
            d.format(&Rfc3339)
                .map_err(|_| Problem::invalid("Invalid date"))
        };
        Ok(Period {
            from: start.map(iso).transpose()?,
            to: end.map(iso).transpose()?,
            kind: self.kind,
            group_by: self.group_by,
            run_id: self.run_id,
            eval_id: self.eval_id,
        })
    }
}
fn bound(raw: Option<&str>, end: bool) -> Result<Option<OffsetDateTime>> {
    let Some(s) = raw else { return Ok(None) };
    let invalid = || Problem::invalid("Expected YYYY-MM-DD or an ISO timestamp");
    let day = s.len() == 10;
    let value = if day {
        format!("{s}T00:00:00Z")
    } else {
        s.to_owned()
    };
    let at = OffsetDateTime::parse(&value, &Rfc3339)
        .or_else(|_| OffsetDateTime::parse(&format!("{value}Z"), &Rfc3339))
        .map_err(|_| invalid())?;
    if day && end {
        return Ok(Some(
            at.checked_add(time::Duration::DAY).ok_or_else(invalid)?,
        ));
    }
    Ok(Some(at))
}
fn page(mut data: Vec<Value>, n: i64, offset: i64) -> Json<Value> {
    let next = (data.len() > n as usize).then(|| cursor(offset as u64 + n as u64));
    data.truncate(n as usize);
    Json(json!({"data":data,"next_cursor":next}))
}
async fn keys(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    headers: HeaderMap,
    Query(filter): Query<Filter>,
) -> Result<Json<Value>> {
    let (n, offset) = filter.page()?;
    if state.cloud.is_some() {
        // The product lists every key, oldest first; grad pages newest first.
        let listed = cloud_keys::call(&headers, &user, Call::List).await?;
        let keys = listed["data"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default();
        return Ok(page(
            keys.iter()
                .rev()
                .skip(offset as usize)
                .take(n as usize + 1)
                .map(cloud_keys::key)
                .collect(),
            n,
            offset,
        ));
    }
    Ok(page(
        state
            .store
            .workspace_keys(user.require("admin")?, n + 1, offset)
            .await?,
        n,
        offset,
    ))
}
async fn usage(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Query(filter): Query<Filter>,
) -> Result<Json<Value>> {
    let (n, offset) = filter.page()?;
    Ok(page(
        state
            .store
            .ledger(user.require("runs:read")?, &filter.period()?, n + 1, offset)
            .await?,
        n,
        offset,
    ))
}
async fn summary(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Query(filter): Query<Filter>,
) -> Result<Json<Value>> {
    Ok(Json(
        state
            .store
            .ledger_summary(user.require("runs:read")?, &filter.period()?)
            .await?,
    ))
}
