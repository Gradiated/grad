use axum::{
    extract::{Request, State},
    http::{header::AUTHORIZATION, HeaderMap, StatusCode},
    middleware::Next,
    response::Response,
};
use gradiated_auth::{parse_bearer, Bearer, TokenKind};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use crate::{
    error::{Problem, Result},
    AppState,
};

#[derive(Clone)]
pub(crate) struct Principal {
    pub workspace: String,
    scopes: Vec<String>,
}

impl Principal {
    pub fn require(&self, scope: &'static str) -> Result<&str> {
        let resource = scope.strip_suffix(":read");
        if self.scopes.iter().any(|grant| {
            grant == "admin"
                || grant == scope
                || resource.is_some_and(|r| grant.strip_suffix(":write") == Some(r))
        }) {
            Ok(&self.workspace)
        } else {
            Err(Problem::new(
                StatusCode::FORBIDDEN,
                "forbidden",
                "Insufficient scope",
                format!("This endpoint requires the '{scope}' scope."),
            ))
        }
    }
}

fn unauthorized() -> Problem {
    Problem::new(
        StatusCode::UNAUTHORIZED,
        "unauthorized",
        "Authentication required",
        "Provide a valid API key as 'Authorization: Bearer <key>' (SDKs read GRADIATED_API_KEY).",
    )
}

fn key_hash(headers: &HeaderMap) -> Result<[u8; 32]> {
    let mut keys = headers.get_all(AUTHORIZATION).iter();
    let value = keys.next().ok_or_else(unauthorized)?;
    if keys.next().is_some() {
        return Err(unauthorized());
    }
    let Bearer::Token(token) = parse_bearer(&[value.as_bytes()], &[], &[]) else {
        return Err(unauthorized());
    };
    if matches!(token.kind, TokenKind::Access | TokenKind::Refresh) {
        return Err(unauthorized());
    }
    Ok(Sha256::digest(token.secret.as_bytes()).into())
}

pub(crate) async fn authenticate(
    State(state): State<AppState>,
    mut request: Request,
    next: Next,
) -> Result<Response> {
    let hash = key_hash(request.headers())?;
    let principal = if bool::from(state.admin_hash.ct_eq(&hash)) {
        Principal {
            workspace: state.workspace.to_string(),
            scopes: vec!["admin".into()],
        }
    } else {
        let key = state
            .store
            .key_by_hash(&hex::encode(hash))
            .await?
            .ok_or_else(unauthorized)?;
        Principal {
            workspace: key.workspace_id,
            scopes: key.scopes,
        }
    };
    request.extensions_mut().insert(principal);
    Ok(next.run(request).await)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn run_grants_apply_within_their_resource_only() {
        let user = Principal {
            workspace: "example".into(),
            scopes: vec!["runs:write".into(), "datasets:read".into()],
        };
        assert_eq!(user.require("runs:read").unwrap(), "example");
        assert_eq!(user.require("runs:write").unwrap(), "example");
        assert_eq!(
            user.require("datasets:write").unwrap_err().status,
            StatusCode::FORBIDDEN
        );
        assert!(user.require("artifacts:read").is_err());
    }
}
