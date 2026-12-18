//! `/v1/keys` on Cloud: the logged-in member's product API keys, through a
//! delegated `keys:manage` token, as deploys use `models:*`.
use super::{token, transport, TokenKind};
use crate::{
    auth::Principal,
    error::{Problem, Result},
};
use axum::http::{HeaderMap, Method, StatusCode};
use serde_json::{json, Value};

pub(crate) enum Call<'a> {
    List,
    Create(&'a Value),
    Revoke(&'a str),
}

pub(crate) async fn call(headers: &HeaderMap, user: &Principal, call: Call<'_>) -> Result<Value> {
    let raw = token(headers)?;
    if raw.kind != TokenKind::Access {
        return Err(Problem::new(
            StatusCode::FORBIDDEN,
            "keys_need_login",
            "Log in to manage keys",
            "On Gradiated Cloud, API keys are created, listed and revoked with a login (`grad login`) or in the console, not with an API key.",
        ));
    }
    let mut url = transport::internal("/api/internal/v1/training/workspaces")?;
    url.path_segments_mut()
        .map_err(|_| Problem::internal())?
        .push(&user.workspace)
        .push("api-keys")
        .extend(match call {
            Call::Revoke(id) => Some(id),
            _ => None,
        });
    let (method, body) = match call {
        Call::List => (Method::GET, None),
        Call::Create(body) => (Method::POST, Some(body)),
        Call::Revoke(_) => (Method::DELETE, None),
    };
    let secret = transport::authorize("keys:manage", Some(raw.secret)).await?;
    let (_, data) = transport::send(
        method,
        url,
        &secret,
        body,
        15,
        transport::ResponseKind::Keys,
    )
    .await?;
    Ok(data)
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
