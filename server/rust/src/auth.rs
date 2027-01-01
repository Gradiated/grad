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
    pub actor: String,
    pub workspace_name: Option<String>,
    pub workspace: String,
    pub(crate) scopes: Vec<String>,
}

impl Principal {
    pub fn execution_identity(&self) -> String {
        hex::encode(Sha256::digest(
            format!("grad-device-v1\0{}\0{}", self.workspace, self.actor).as_bytes(),
        ))
    }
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

pub(crate) fn unauthorized() -> Problem {
    Problem::new(
        StatusCode::UNAUTHORIZED,
        "unauthorized",
        "Authentication required",
        "Provide a valid API key as 'Authorization: Bearer <key>' (SDKs read GRADIATED_API_KEY).",
    )
}

pub(crate) fn key_hash(headers: &HeaderMap) -> Result<[u8; 32]> {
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
    let principal = principal(&state, request.headers()).await?;
    let audit = crate::access_audit::Access::start(&request, &principal);
    request.extensions_mut().insert(principal);
    let mut response = next.run(request).await;
    if let Some(audit) = audit {
        response
            .extensions_mut()
            .insert(crate::access_audit::Pending(audit, state.audit));
    }
    Ok(response)
}

pub(crate) async fn principal(state: &AppState, headers: &HeaderMap) -> Result<Principal> {
    if let Some(cloud) = &state.cloud {
        return cloud.authenticate(headers).await;
    }
    if state.local_unauthed {
        return Ok(Principal {
            actor: "local-dev".into(),
            workspace_name: None,
            workspace: state.workspace.to_string(),
            scopes: vec!["admin".into()],
        });
    }
    let hash = key_hash(headers)?;
    let principal = if bool::from(state.admin_hash.ct_eq(&hash)) {
        Principal {
            actor: "bootstrap-admin".into(),
            workspace_name: None,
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
            actor: format!("key:{}", key.id),
            workspace_name: None,
            workspace: key.workspace_id,
            scopes: key.scopes,
        }
    };
    Ok(principal)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn worker(kinds: &[&str]) -> Worker {
        Worker {
            grant_fingerprint: None,
            host: None,
            gpu_memory_gb: None,
            key: "key".into(),
            kinds: kinds.iter().map(|k| k.to_string()).collect(),
        }
    }

    #[test]
    fn cloud_training_identities_cannot_receive_import_or_fold_jobs() {
        for kind in ["train", "trainer"] {
            for source in ["import", "dataset"] {
                let mixed = worker(&[kind, source]);
                assert!(mixed.clone().for_deployment(false).allows(source));
                let scoped = mixed.for_deployment(true);
                assert!(scoped.allows(kind));
                for denied in ["import", "dataset"] {
                    assert_eq!(
                        scoped.require(denied).unwrap_err().status,
                        StatusCode::FORBIDDEN
                    );
                }
            }
        }
        let legacy =
            worker(&["train", "trainer", "eval", "import", "dataset"]).for_deployment(true);
        assert_eq!(legacy.kinds, ["train", "trainer", "eval"]);
        let cpu = worker(&["import"]).for_deployment(true);
        assert!(cpu.allows("import") && cpu.allows("dataset"));
        assert!(!cpu.allows("train") && !cpu.allows("trainer"));
        assert!(worker(&["dataset"]).for_deployment(true).allows("dataset"));
    }

    #[test]
    fn import_workers_also_run_dataset_jobs() {
        assert!(worker(&["import", "eval"]).require("dataset").is_ok());
        assert!(worker(&["dataset"]).require("dataset").is_ok());
        assert!(worker(&["dataset"]).require("import").is_err());
        assert!(!worker(&["train", "eval"]).allows("dataset"));
    }
    #[test]
    fn run_grants_apply_within_their_resource_only() {
        let user = Principal {
            actor: "example".into(),
            workspace_name: None,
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

pub(crate) struct WorkerKey {
    pub(crate) hash: [u8; 32],
    pub(crate) kinds: Vec<String>,
}

#[derive(Clone)]
pub(crate) struct Worker {
    pub grant_fingerprint: Option<String>,
    pub host: Option<String>,
    pub gpu_memory_gb: Option<f64>,
    pub key: String,
    pub kinds: Vec<String>,
}

pub(crate) fn training_capable(kinds: &[String]) -> bool {
    kinds
        .iter()
        .any(|k| matches!(k.as_str(), "train" | "trainer"))
}

pub(crate) fn source_kind(kind: &str) -> bool {
    matches!(kind, "import" | "dataset")
}

impl Worker {
    // Use the entire authenticated grant before considering any request fields.
    // An import also implies dataset access, so remove both permissions together.
    pub(crate) fn for_deployment(mut self, cloud: bool) -> Self {
        if cloud && training_capable(&self.kinds) {
            self.kinds.retain(|kind| !source_kind(kind));
        }
        self
    }

    pub fn registered(&self) -> bool {
        self.key.starts_with("registered:")
    }

    /// Dataset jobs (folds) read and write datasets only: the workers that run
    /// imports run them, as in v0.4.2.
    pub fn allows(&self, kind: &str) -> bool {
        self.kinds
            .iter()
            .any(|k| k == kind || (kind == "dataset" && k == "import"))
    }

    pub fn require(&self, kind: &str) -> Result<()> {
        if self.allows(kind) {
            Ok(())
        } else {
            Err(Problem::new(
                StatusCode::FORBIDDEN,
                "job_kind_forbidden",
                "Forbidden",
                "Worker is not authorized for this job kind.",
            ))
        }
    }
}

pub(crate) fn worker_keys(
    value: &impl Fn(&str) -> Option<String>,
) -> std::result::Result<Vec<WorkerKey>, crate::ServerError> {
    use crate::ServerError::Configuration;
    const KINDS: [&str; 5] = ["train", "trainer", "eval", "import", "dataset"];
    #[derive(serde::Deserialize)]
    struct Grant {
        sha256: String,
        kinds: Vec<String>,
    }
    let invalid = || Configuration("Invalid trainer key configuration");
    let mut keys = Vec::new();
    let hash = match (value("TRAINER_API_KEY_HASH"), value("TRAINER_API_KEY")) {
        (Some(_), Some(_)) => return Err(invalid()),
        (Some(raw), None) => Some(decode_hash(&raw).ok_or_else(invalid)?),
        (None, Some(secret)) if !secret.trim().is_empty() => {
            Some(Sha256::digest(secret.as_bytes()).into())
        }
        _ => None,
    };
    if let Some(hash) = hash {
        keys.push(WorkerKey {
            hash,
            kinds: KINDS.into_iter().map(String::from).collect(),
        });
    }
    if let Some(raw) = value("TRAINER_KEYS_JSON") {
        for grant in serde_json::from_str::<Vec<Grant>>(&raw).map_err(|_| invalid())? {
            let hash = decode_hash(&grant.sha256).ok_or_else(invalid)?;
            if grant.kinds.is_empty()
                || grant.kinds.iter().any(|k| !KINDS.contains(&k.as_str()))
                || keys.iter().any(|k| k.hash == hash)
            {
                return Err(invalid());
            }
            keys.push(WorkerKey {
                hash,
                kinds: grant.kinds,
            });
        }
    }
    Ok(keys)
}

fn decode_hash(value: &str) -> Option<[u8; 32]> {
    let mut hash = [0; 32];
    hex::decode_to_slice(value, &mut hash).ok()?;
    Some(hash)
}

pub(crate) async fn registered_worker(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Result<Response> {
    let token = crate::internal::token(req.headers())?;
    if !token.starts_with("gradwr_") {
        return Err(unauthorized());
    }
    let worker = crate::registered::authenticate(&state, token).await?;
    dispatch_worker(req, next, worker).await
}

pub(crate) async fn worker(
    State(state): State<AppState>,
    req: Request,
    next: Next,
) -> Result<Response> {
    let worker = state
        .worker_auth
        .authenticate(&state, req.headers())
        .await?;
    dispatch_worker(req, next, worker).await
}

async fn dispatch_worker(mut req: Request, next: Next, worker: Worker) -> Result<Response> {
    if let Some(id) = req
        .uri()
        .path()
        .split("/trainer-jobs/")
        .nth(1)
        .and_then(|v| v.split('/').next())
    {
        let kind = match id.split_once('_').map(|p| p.0) {
            Some("run") => "train",
            Some("trn") => "trainer",
            Some("imp") => "import",
            Some("dsj") => "dataset",
            Some("eval") => "eval",
            _ if id == "claim" => "",
            _ => return Err(Problem::missing("job", "job_not_found", id)),
        };
        if !kind.is_empty() {
            worker.require(kind)?;
        }
    }
    req.extensions_mut().insert(worker);
    Ok(next.run(req).await)
}
