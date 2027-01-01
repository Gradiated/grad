use super::*;
use axum::{
    extract::{Path, Request, State},
    http::header::CACHE_CONTROL,
    middleware::Next,
    response::Response,
    routing::{delete, post},
    Extension,
};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use time::{format_description::well_known::Rfc3339, Duration, OffsetDateTime};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Issue {
    host_id: String,
    lease_id: String,
    kinds: Vec<String>,
    gpu_memory_gb: Option<f64>,
    expires_at: String,
}

pub(super) fn routes(state: &AppState) -> Router<AppState> {
    Router::new()
        .route("/internal/v1/worker-tokens", post(issue))
        .route("/internal/v1/worker-tokens/{lease}", delete(revoke))
        .route("/internal/v1/worker-tokens/{lease}/retire", post(retire))
        .route("/internal/v1/workers/active", get(active))
        .layer(middleware::from_fn_with_state(state.clone(), authenticate))
}
#[derive(Clone)]
struct Issuer(String);

async fn authenticate(
    State(state): State<AppState>,
    mut req: Request,
    next: Next,
) -> Result<Response> {
    let hash = hex::encode(Sha256::digest(token(req.headers())?.as_bytes()));
    let auth = state
        .worker_auth
        .orchestrators
        .iter()
        .find(|o| bool::from(o.sha256.as_bytes().ct_eq(hash.as_bytes())))
        .ok_or_else(unauthorized)?;
    req.extensions_mut()
        .insert(Issuer(format!("orchestrator:{}", auth.label)));
    req.extensions_mut().insert(auth.kinds.clone());
    Ok(next.run(req).await)
}

fn valid_id(id: &str, lease: bool) -> bool {
    (1..=128).contains(&id.len())
        && id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c) || (lease && c == b':'))
}

async fn issue(
    State(state): State<AppState>,
    Extension(issuer): Extension<Issuer>,
    Extension(kinds): Extension<Vec<String>>,
    Json(body): Json<Value>,
) -> Result<impl axum::response::IntoResponse> {
    let req: Issue = serde_json::from_value(body)
        .map_err(|_| Problem::invalid("Invalid worker token request."))?;
    if !valid_id(&req.host_id, false)
        || !valid_id(&req.lease_id, true)
        || !valid_kinds(&req.kinds)
        || req.kinds.iter().collect::<BTreeSet<_>>().len() != req.kinds.len()
        || req.gpu_memory_gb.is_some_and(|m| m <= 0. || m > 100000.)
    {
        return Err(Problem::invalid(
            "Invalid worker lease, host, memory or job kinds.",
        ));
    }
    if req
        .kinds
        .iter()
        .any(|k| !grants_kind(&kinds, k, state.cloud.is_some()))
    {
        return Err(Problem::new(
            StatusCode::FORBIDDEN,
            "job_kind_forbidden",
            "Forbidden",
            "The orchestrator cannot issue credentials for the requested job kinds.",
        ));
    }
    let expires = OffsetDateTime::parse(&req.expires_at, &Rfc3339)
        .map_err(|_| Problem::invalid("Invalid expires_at timestamp."))?;
    let now = OffsetDateTime::now_utc();
    if expires <= now || expires > now + Duration::days(7) {
        return Err(Problem::invalid(
            "expires_at must be in the future and at most seven days away.",
        ));
    }
    let expires = crate::tickets::timestamp(expires.to_offset(time::UtcOffset::UTC))?;
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).map_err(|_| Problem::internal())?;
    let secret = format!("gradwt_{}", URL_SAFE_NO_PAD.encode(bytes));
    let hash = hex::encode(Sha256::digest(secret.as_bytes()));
    let grant = Grant {
        issuer: issuer.0,
        host: req.host_id,
        lease: req.lease_id,
        kinds: req.kinds,
        gpu_memory_gb: req.gpu_memory_gb,
    };
    state
        .store
        .issue_worker_token(&hash, &grant, &expires)
        .await?;
    Ok((
        StatusCode::CREATED,
        [(CACHE_CONTROL, "no-store")],
        Json(json!({"host_id":grant.host,"lease_id":grant.lease,
        "kinds":grant.kinds,"gpu_memory_gb":grant.gpu_memory_gb,"expires_at":expires,"token":secret})),
    ))
}
async fn revoke(
    State(state): State<AppState>,
    Extension(issuer): Extension<Issuer>,
    Path(lease): Path<String>,
) -> Result<Json<Value>> {
    if !valid_id(&lease, true) {
        return Err(Problem::invalid("Invalid lease id."));
    }
    let revoked = state.store.revoke_worker_tokens(&issuer.0, &lease).await?;
    Ok(Json(json!({"lease_id":lease,"revoked":revoked})))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Retire {
    host_id: String,
}

async fn retire(
    State(state): State<AppState>,
    Extension(issuer): Extension<Issuer>,
    Path(lease): Path<String>,
    Json(req): Json<Retire>,
) -> Result<Json<Value>> {
    if !valid_id(&lease, true) || !valid_id(&req.host_id, false) {
        return Err(Problem::invalid("Invalid worker host or lease."));
    }
    let retired = state
        .store
        .retire_idle_trainer(&issuer.0, &req.host_id, &lease)
        .await?;
    Ok(Json(json!({"retired":retired})))
}

fn active_kinds(grant: &[String], cloud: bool) -> Vec<String> {
    let mut kinds: Vec<_> = grant
        .iter()
        .filter(|k| grants_kind(grant, k, cloud))
        .cloned()
        .collect();
    for (from, to) in [("train", "trainer"), ("import", "dataset")] {
        if kinds.iter().any(|k| k == from) && !kinds.iter().any(|k| k == to) {
            kinds.push(to.to_owned());
        }
    }
    kinds
}

async fn active(
    State(state): State<AppState>,
    Extension(issuer): Extension<Issuer>,
    Extension(grant): Extension<Vec<String>>,
) -> Result<impl axum::response::IntoResponse> {
    let kinds = active_kinds(&grant, state.cloud.is_some());
    let ids = state.store.active_worker_ids(&kinds).await?;
    // Keep active job ownership available when the optional readiness
    // lookup fails. An empty set pauses replacement and retirement.
    let ready = tokio::time::timeout(
        std::time::Duration::from_secs(1),
        state.store.ready_trainer_leases(&issuer.0),
    )
    .await
    .ok()
    .and_then(|r| r.ok())
    .unwrap_or_default();
    Ok((
        [(CACHE_CONTROL, "no-store")],
        Json(json!({"worker_ids":ids,"ready_lease_ids":ready})),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_workers_follow_the_issuers_effective_grant() {
        for pair in [["train", "trainer"], ["import", "dataset"]] {
            assert_eq!(active_kinds(&pair.map(String::from), true), pair);
        }
        let mixed = ["train".into(), "import".into()];
        assert_eq!(active_kinds(&mixed, true), ["train", "trainer"]);
        assert_eq!(
            active_kinds(&mixed, false),
            ["train", "import", "trainer", "dataset"]
        );
        assert_eq!(
            active_kinds(&["import".into()], true),
            ["import", "dataset"]
        );
        assert_eq!(
            active_kinds(&["trainer".into(), "dataset".into()], true),
            ["trainer"]
        );
    }
}
