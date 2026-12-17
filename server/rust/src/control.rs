use crate::{
    auth::Principal,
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
    scopes: Vec<String>,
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
    let ws = user.require("admin")?;
    check_slug(&input.name)?;
    if input.scopes.is_empty() || input.scopes.iter().any(|k| !SCOPES.contains(&k.as_str())) {
        return Err(Problem::invalid("Expected one or more workspace scopes."));
    }
    let mut scopes = Vec::new();
    for scope in input.scopes {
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

async fn get_key(
    state: &AppState,
    user: &Principal,
    id: &str,
    revoke: bool,
) -> Result<Json<Value>> {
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
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    get_key(&state, &user, &id, false).await
}
async fn revoke(
    State(state): State<AppState>,
    Extension(user): Extension<Principal>,
    Path(id): Path<String>,
) -> Result<Json<Value>> {
    get_key(&state, &user, &id, true).await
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
    Query(filter): Query<Filter>,
) -> Result<Json<Value>> {
    let (n, offset) = filter.page()?;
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
