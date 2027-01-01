//! Private listener for orchestrators and Cloud services. These routes must not
//! share the public listener, even in a local server with user auth disabled.
mod cloud;
mod kubernetes;
mod leases;
mod shared_run;

pub(crate) use kubernetes::{token_reviews, TokenReviews};

use crate::{
    auth::{source_kind, training_capable, Worker, WorkerKey},
    error::{Problem, Result},
    AppState, ServerError,
};
use axum::{
    extract::DefaultBodyLimit,
    http::{header::AUTHORIZATION, HeaderMap, StatusCode},
    middleware,
    routing::get,
    Json, Router,
};
use grad_store::internal::Grant;
use gradiated_auth::{parse_bearer, Bearer, TokenKind};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, sync::Arc};
use subtle::ConstantTimeEq;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Orchestrator {
    label: String,
    sha256: String,
    kinds: Vec<String>,
}

fn invalid_config() -> ServerError {
    ServerError::Configuration("Invalid worker authentication settings. Check GRAD_WORKER_AUTH, GRAD_WORKER_K8S_SERVICE_ACCOUNTS and GRAD_ORCHESTRATOR_KEYS_JSON.")
}

fn valid_kinds(kinds: &[String]) -> bool {
    !kinds.is_empty()
        && kinds.iter().all(|k| {
            matches!(
                k.as_str(),
                "train" | "trainer" | "dataset" | "eval" | "import"
            )
        })
}

// Check the full configured grant before selecting a subset for a lease or job.
fn grants_kind(kinds: &[String], requested: &str, cloud: bool) -> bool {
    kinds.iter().any(|k| k == requested)
        && !(cloud && source_kind(requested) && training_capable(kinds))
}

pub(crate) struct WorkerAuth {
    modes: Vec<Mode>,
    orchestrators: Vec<Orchestrator>,
}

enum Mode {
    Static,
    Lease,
    Kubernetes(Arc<kubernetes::Reviewer>),
}

pub(super) fn token(headers: &HeaderMap) -> Result<&str> {
    let values: Vec<_> = headers
        .get_all(AUTHORIZATION)
        .iter()
        .map(|h| h.as_bytes())
        .collect();
    if let Bearer::Token(t) = parse_bearer(&values, &[], &[]) {
        if matches!(t.kind, TokenKind::Unknown | TokenKind::ApiKey) {
            return Ok(t.secret);
        }
    }
    Err(unauthorized())
}

fn unauthorized() -> Problem {
    Problem::new(
        StatusCode::UNAUTHORIZED,
        "unauthorized",
        "Authentication required",
        "Provide an authorized bearer credential for this endpoint.",
    )
}

impl WorkerAuth {
    pub(crate) fn from_env(config: &crate::Config) -> std::result::Result<Self, ServerError> {
        let raw = std::env::var("GRAD_WORKER_AUTH").unwrap_or_else(|_| "static".into());
        let mut unique = BTreeSet::new();
        let mut modes = Vec::new();
        for mode in raw.split(',').map(str::trim).filter(|m| !m.is_empty()) {
            if !unique.insert(mode) {
                return Err(invalid_config());
            }
            modes.push(match mode {
                "static" => Mode::Static,
                "lease" => Mode::Lease,
                "kubernetes" => Mode::Kubernetes(Arc::new(kubernetes::Reviewer::new(
                    &std::env::var("GRAD_WORKER_K8S_SERVICE_ACCOUNTS")
                        .map_err(|_| invalid_config())?,
                )?)),
                _ => return Err(invalid_config()),
            });
        }
        if modes.is_empty() {
            return Err(invalid_config());
        }
        let mut orchestrators: Vec<Orchestrator> = serde_json::from_str(
            &std::env::var("GRAD_ORCHESTRATOR_KEYS_JSON").unwrap_or_else(|_| "[]".into()),
        )
        .map_err(|_| invalid_config())?;
        let label = regex::Regex::new(r"^[a-z0-9][a-z0-9._-]{0,63}$").unwrap();
        let mut labels = BTreeSet::new();
        let mut digests = BTreeSet::new();
        for o in &orchestrators {
            if !label.is_match(&o.label)
                || !valid_kinds(&o.kinds)
                || o.sha256.len() != 64
                || !o
                    .sha256
                    .bytes()
                    .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
                || !labels.insert(&o.label)
                || !digests.insert(&o.sha256)
            {
                return Err(invalid_config());
            }
        }
        if !unique.contains("lease") {
            orchestrators.clear();
        }
        let auth = Self {
            modes,
            orchestrators,
        };
        if config.cloud.is_some() {
            auth.validate_cloud(&config.workers)?;
        }
        Ok(auth)
    }

    fn validate_cloud(&self, keys: &[WorkerKey]) -> std::result::Result<(), ServerError> {
        if self.orchestrators.is_empty()
            && self.modes.iter().any(|mode| matches!(mode, Mode::Lease))
        {
            return Err(ServerError::Configuration(
                "Cloud lease authentication requires GRAD_ORCHESTRATOR_KEYS_JSON with at least one issuer on every API replica, including replicas without INTERNAL_PORT.",
            ));
        }
        if !self.has_importer(keys, true) {
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr().lock(),
                "WARNING: No dedicated Cloud import worker is configured. \
                 Queued imports and source syncs will stall. Configure a trusted CPU pool \
                 with import permission and no train or trainer permission."
            );
        }
        Ok(())
    }

    // Queued demand starts a scaled-down pool before its first lease exists.
    // Routing uses configuration only. Claims still require a current grant.
    pub(crate) fn has_importer(&self, keys: &[WorkerKey], cloud: bool) -> bool {
        let static_importer = || {
            keys.iter()
                .any(|key| grants_kind(&key.kinds, "import", cloud))
        };
        // Preserve the self-hosted local store's original inline fallback.
        if !cloud {
            return static_importer();
        }
        self.modes.iter().any(|mode| match mode {
            Mode::Static => static_importer(),
            Mode::Lease => self
                .orchestrators
                .iter()
                .any(|o| grants_kind(&o.kinds, "import", cloud)),
            Mode::Kubernetes(reviewer) => reviewer.has_importer(),
        })
    }

    // Intersect existing Cloud leases with the issuer's current authority.
    // Narrowing a mixed issuer to imports must never turn a GPU lease into an importer.
    fn scope_lease(&self, mut grant: Grant, cloud: bool) -> Option<Grant> {
        if cloud {
            let training = training_capable(&grant.kinds);
            let issuer = grant
                .issuer
                .strip_prefix("orchestrator:")
                .and_then(|label| self.orchestrators.iter().find(|o| o.label == label));
            grant.kinds.retain(|k| {
                !(training && source_kind(k))
                    && issuer.is_some_and(|o| grants_kind(&o.kinds, k, cloud))
            });
        }
        (!grant.kinds.is_empty()).then_some(grant)
    }

    pub(crate) async fn authenticate(
        &self,
        state: &AppState,
        headers: &HeaderMap,
    ) -> Result<Worker> {
        let token = token(headers)?;
        let digest: [u8; 32] = Sha256::digest(token.as_bytes()).into();
        let cloud = state.cloud.is_some();
        let mut failure = None;
        for mode in &self.modes {
            let result = match mode {
                Mode::Static => Ok(state
                    .workers
                    .iter()
                    .find(|k| bool::from(k.hash.ct_eq(&digest)))
                    .map(|k| Worker {
                        grant_fingerprint: None,
                        key: hex::encode(digest),
                        kinds: k.kinds.clone(),
                        host: None,
                        gpu_memory_gb: None,
                    })),
                Mode::Lease if token.starts_with("gradwt_") => state
                    .store
                    .worker_grant(&hex::encode(digest))
                    .await
                    .map(|g| {
                        g.and_then(|grant| self.scope_lease(grant, cloud))
                            .map(|grant| Worker::leased(grant, digest))
                    })
                    .map_err(|_| Problem::unavailable()),
                Mode::Lease => continue,
                Mode::Kubernetes(reviewer) => reviewer.authenticate(token, digest).await,
            };
            match result {
                Ok(Some(worker)) => return Ok(worker.for_deployment(cloud)),
                Ok(None) => {}
                Err(e) => failure = Some(e),
            }
        }
        Err(failure.unwrap_or_else(unauthorized))
    }
}

impl Worker {
    fn leased(g: Grant, digest: [u8; 32]) -> Self {
        Self {
            grant_fingerprint: Some(hex::encode(Sha256::digest(hex::encode(digest)))),
            key: grad_store::internal::worker_key(&g.issuer, &g.host, &g.lease),
            kinds: g.kinds,
            host: Some(g.host),
            gpu_memory_gb: g.gpu_memory_gb,
        }
    }

    pub(crate) fn check_claim(&self, claim: &mut Value) -> Result<()> {
        if let Some(host) = &self.host {
            let id = claim["worker_id"].as_str().unwrap_or_default();
            if id != host
                && !id
                    .strip_prefix(host)
                    .and_then(|s| s.strip_prefix('-'))
                    .is_some_and(|s| {
                        (1..=32).contains(&s.len()) && s.bytes().all(|c| c.is_ascii_alphanumeric())
                    })
            {
                return Err(Problem::new(
                    StatusCode::FORBIDDEN,
                    "worker_host_mismatch",
                    "Forbidden",
                    "The worker id does not match the host bound to this token.",
                ));
            }
        }
        if let Some(bound) = self.gpu_memory_gb {
            if !claim["gpu"].is_null() && !claim["gpu"].is_object() {
                return Err(Problem::invalid("Expected a GPU report."));
            }
            let reported = &claim["gpu"]["memory_gb"];
            if reported.is_null() {
                claim["gpu"]["memory_gb"] = json!(bound);
            } else if reported.as_f64().is_none_or(|v| v <= 0. || v > bound) {
                return Err(Problem::new(
                    StatusCode::FORBIDDEN,
                    "gpu_memory_exceeds_token",
                    "Forbidden",
                    "Reported GPU memory is outside this token's allowance.",
                ));
            }
        }
        Ok(())
    }
}

pub(crate) fn listener(
    state: &AppState,
) -> std::result::Result<Option<(u16, Router)>, ServerError> {
    let Some(port) = std::env::var_os("INTERNAL_PORT") else {
        return Ok(None);
    };
    let port = port
        .to_str()
        .and_then(|p| p.parse::<u16>().ok())
        .filter(|n| *n > 0)
        .ok_or(ServerError::Configuration(
            "INTERNAL_PORT must be between 1 and 65535",
        ))?;
    let lease = !state.worker_auth.orchestrators.is_empty();
    if !lease && state.cloud.is_none() {
        return Err(ServerError::Configuration(
            "INTERNAL_PORT requires lease issuance or Cloud service authentication.",
        ));
    }
    let mut router = Router::new().route(
        "/health/live",
        get(|| async { Json(json!({"status":"ok"})) }),
    );
    if lease {
        router = router.merge(leases::routes(state));
    }
    if state.cloud.is_some() {
        router = router.merge(cloud::routes());
    }
    Ok(Some((
        port,
        router
            .layer(DefaultBodyLimit::max(16 * 1024))
            .layer(middleware::from_fn(crate::error::envelope))
            .with_state(state.clone()),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloud_lease_mode_requires_issuer_configuration_on_all_replicas() {
        let mut auth = WorkerAuth {
            modes: vec![Mode::Static],
            orchestrators: vec![],
        };
        assert!(auth.validate_cloud(&[]).is_ok());
        auth.modes.push(Mode::Lease);
        assert!(matches!(
            auth.validate_cloud(&[]),
            Err(ServerError::Configuration(_))
        ));
        auth.orchestrators.push(Orchestrator {
            label: "gpu".into(),
            sha256: String::new(),
            kinds: vec!["train".into()],
        });
        assert!(auth.validate_cloud(&[]).is_ok());
    }

    #[test]
    fn cloud_uploads_recognize_dedicated_importers_across_enabled_modes() {
        let legacy = [WorkerKey {
            hash: [0; 32],
            kinds: vec!["train".into(), "import".into()],
        }];
        for (kinds, expected) in [
            (vec!["import"], true),
            (vec!["trainer", "import"], false),
            (vec!["dataset"], false),
        ] {
            let accounts = serde_json::json!({"cpu/importer": kinds});
            let reviewer = kubernetes::Reviewer::new(&accounts.to_string()).unwrap();
            let mut auth = WorkerAuth {
                modes: vec![Mode::Static, Mode::Kubernetes(Arc::new(reviewer))],
                orchestrators: vec![],
            };
            assert_eq!(
                auth.has_importer(&legacy, true),
                expected,
                "Kubernetes {kinds:?}"
            );
            assert!(!auth.has_importer(&[], false));
            auth.modes = vec![Mode::Lease];
            auth.orchestrators.push(Orchestrator {
                label: "cpu".into(),
                sha256: String::new(),
                kinds: kinds.iter().map(|k| k.to_string()).collect(),
            });
            assert_eq!(
                auth.has_importer(&[], true),
                expected,
                "scale from zero with lease issuer {kinds:?}"
            );
            assert!(!auth.has_importer(&[], false));
            auth.modes = vec![Mode::Static];
            assert!(!auth.has_importer(&legacy, true));
            assert!(auth.has_importer(&legacy, false));
        }
    }

    #[test]
    fn cloud_source_leases_require_a_current_non_training_issuer() {
        let auth = WorkerAuth {
            modes: vec![Mode::Lease],
            orchestrators: ["train", "trainer", "import", "dataset"]
                .into_iter()
                .map(|kind| Orchestrator {
                    label: kind.into(),
                    sha256: String::new(),
                    kinds: if matches!(kind, "train" | "trainer") {
                        vec![kind.into(), "import".into(), "dataset".into()]
                    } else {
                        vec![kind.into()]
                    },
                })
                .collect(),
        };
        let scope = |issuer: &str, cloud, kinds: &[&str]| {
            auth.scope_lease(
                Grant {
                    issuer: format!("orchestrator:{issuer}"),
                    host: "fixture".into(),
                    lease: "prior".into(),
                    kinds: kinds.iter().map(|k| k.to_string()).collect(),
                    gpu_memory_gb: None,
                },
                cloud,
            )
            .map(|grant| grant.kinds)
        };
        let source = &["import", "dataset"];
        for issuer in ["train", "trainer", "removed"] {
            assert!(scope(issuer, true, source).is_none());
            assert_eq!(scope(issuer, false, source).unwrap(), *source);
        }
        assert_eq!(scope("import", true, source).unwrap(), ["import"]);
        assert_eq!(scope("dataset", true, source).unwrap(), ["dataset"]);
        let previous = &["train", "trainer", "eval", "import"];
        assert!(scope("removed", true, previous).is_none());
        assert!(scope("import", true, previous).is_none());
        assert_eq!(scope("train", true, previous).unwrap(), ["train"]);
        assert_eq!(scope("removed", false, previous).unwrap(), *previous);
    }
}
