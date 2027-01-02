//! `/v1/keys` on Cloud: the logged-in member's product API keys, through a
//! delegated `keys:manage` token, as deploys use `models:*`.
use super::{token, transport, Cloud};
use crate::{
    auth::Principal,
    error::{Problem, Result},
};
use axum::http::HeaderMap;
use axum::http::{Method, StatusCode};
use reqwest::Url;
use serde_json::{json, Value};

/// More pages than any workspace has keys for: a cursor that never ends is a
/// product bug, not a list to keep reading.
const MAX_PAGES: usize = 100;

fn need_login() -> Problem {
    Problem::new(
        StatusCode::FORBIDDEN,
        "keys_need_login",
        "Log in to manage keys",
        "On Gradiated Cloud, API keys are created, listed and revoked with a login (`grad login`) or in the console, not with an API key or an agent's (MCP) token.",
    )
}

/// The member's own login, exchanged for `keys:manage`. A key, an MCP token
/// or any other delegated token cannot mint keys with the member's full role.
struct Session {
    secret: String,
    keys: Url,
}

impl Session {
    async fn open(cloud: &Cloud, headers: &HeaderMap, user: &Principal) -> Result<Self> {
        if !cloud.is_login(headers).await? {
            return Err(need_login());
        }
        let mut keys = transport::internal("/api/internal/v1/training/workspaces")?;
        keys.path_segments_mut()
            .map_err(|_| Problem::internal())?
            .push(&user.workspace)
            .push("api-keys");
        let secret = match &cloud.deployment_exchange {
            Some(exchange) => {
                exchange
                    .authorize("keys:manage", token(headers)?.secret)
                    .await?
            }
            None => transport::authorize("keys:manage", Some(token(headers)?.secret)).await?,
        };
        Ok(Self { secret, keys })
    }

    fn key(&self, id: &str) -> Result<Url> {
        let mut url = self.keys.clone();
        url.path_segments_mut()
            .map_err(|_| Problem::internal())?
            .push(id);
        Ok(url)
    }

    async fn send(
        &self,
        method: Method,
        url: Url,
        body: Option<&Value>,
        headers: &[(&str, &str)],
    ) -> Result<Value> {
        let (_, data) = transport::send_with(
            method,
            url,
            &self.secret,
            body,
            15,
            transport::ResponseKind::Keys,
            headers,
        )
        .await?;
        Ok(data)
    }
}

/// Every key the member's list shows, oldest first, across the product's pages.
pub(crate) async fn list(
    cloud: &Cloud,
    headers: &HeaderMap,
    user: &Principal,
) -> Result<Vec<Value>> {
    let session = Session::open(cloud, headers, user).await?;
    let mut keys = Vec::new();
    let mut cursor: Option<String> = None;
    for _ in 0..MAX_PAGES {
        let mut url = session.keys.clone();
        if let Some(cursor) = &cursor {
            url.query_pairs_mut().append_pair("cursor", cursor);
        }
        let page = session.send(Method::GET, url, None, &[]).await?;
        keys.extend(page["data"].as_array().cloned().unwrap_or_default());
        match page["next_cursor"].as_str() {
            Some(next) if !next.is_empty() => cursor = Some(next.to_owned()),
            _ => return Ok(keys),
        }
    }
    Err(Problem::new(
        StatusCode::BAD_GATEWAY,
        "key_request_failed",
        "Key request failed",
        "Cloud returned more pages of keys than expected.",
    ))
}

pub(crate) async fn get(
    cloud: &Cloud,
    headers: &HeaderMap,
    user: &Principal,
    id: &str,
) -> Result<Value> {
    let session = Session::open(cloud, headers, user).await?;
    session.send(Method::GET, session.key(id)?, None, &[]).await
}

pub(crate) async fn revoke(
    cloud: &Cloud,
    headers: &HeaderMap,
    user: &Principal,
    id: &str,
) -> Result<Value> {
    let session = Session::open(cloud, headers, user).await?;
    session
        .send(Method::DELETE, session.key(id)?, None, &[])
        .await
}

/// The product stores the Idempotency-Key on the key: a retry of a create
/// whose response was lost is a 409, never a second key.
pub(crate) async fn create(
    cloud: &Cloud,
    headers: &HeaderMap,
    user: &Principal,
    body: &Value,
    idempotency: Option<&str>,
) -> Result<Value> {
    let session = Session::open(cloud, headers, user).await?;
    let forwarded: Vec<_> = idempotency
        .map(|key| ("idempotency-key", key))
        .into_iter()
        .collect();
    match session
        .send(Method::POST, session.keys.clone(), Some(body), &forwarded)
        .await
    {
        // Only the product's replay conflict, whose detail names the first
        // key so it can be revoked; any other 409 passes through.
        Err(e)
            if e.status == StatusCode::CONFLICT
                && idempotency.is_some()
                && e.code() == "conflict"
                && e.detail().contains("Idempotency-Key") =>
        {
            Err(Problem::new(
                StatusCode::CONFLICT,
                "idempotency_replay_unavailable",
                "Response not replayable",
                format!(
                    "{} Revoke it with `grad keys revoke ID` if you do not have its secret.",
                    e.detail()
                ),
            ))
        }
        result => result,
    }
}

/// A product API key in grad's `ApiKey` shape. Cloud keys carry their
/// creator's role (no scopes) and the product keeps no prefix.
pub(crate) fn key(product: &Value) -> Value {
    json!({
        "id": product["id"],
        "workspace_id": product["workspace_id"],
        "name": product["name"],
        "prefix": "grad_",
        "scopes": [],
        "created_at": product["created_at"],
        "revoked_at": product["revoked_at"],
        "expires_at": product["expires_at"],
    })
}

/// Product key ids are UUIDs; anything else cannot name one.
pub(crate) fn is_id(id: &str) -> bool {
    uuid::Uuid::try_parse(id).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product_keys_map_to_grads_shape() {
        let product = json!({"id":"0195f000-0000-7000-8000-0000000000a1","organization_id":"o",
            "workspace_id":"w","name":"Console key","expires_at":null,"revoked_at":null,
            "created_by":"u","created_at":"2026-12-18T10:00:00.000Z","updated_at":"x"});
        assert_eq!(
            key(&product),
            json!({"id":"0195f000-0000-7000-8000-0000000000a1","workspace_id":"w",
                "name":"Console key","prefix":"grad_","scopes":[],
                "created_at":"2026-12-18T10:00:00.000Z","revoked_at":null,"expires_at":null})
        );
        assert!(is_id("0195f000-0000-7000-8000-0000000000a1"));
        assert!(!is_id("key_0123456789abcdef01234567"));
        assert!(!is_id("../member"));
    }
}
