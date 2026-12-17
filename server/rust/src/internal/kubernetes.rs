//! Kubernetes verifies each projected token. Unverified JWT claims are used only
//! to discard irrelevant tokens before contacting the cluster.
use super::{invalid_config, valid_kinds, Problem, Result, Worker};
use axum::http::StatusCode;
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use serde_json::{json, Value};
use std::{collections::HashMap, time::Duration};
use time::OffsetDateTime;
use tokio::sync::{Mutex, OnceCell, Semaphore};

const SERVICE_ACCOUNT: &str = "/var/run/secrets/kubernetes.io/serviceaccount";
type Accounts = HashMap<String, Vec<String>>;

pub(super) struct Reviewer {
    accounts: Accounts,
    client: OnceCell<reqwest::Client>,
    cache: Mutex<HashMap<[u8; 32], (i64, Worker)>>,
    capacity: Semaphore,
}
fn unavailable() -> Problem {
    Problem::new(
        StatusCode::SERVICE_UNAVAILABLE,
        "worker_auth_unavailable",
        "Worker authentication unavailable",
        "Could not verify the projected token with Kubernetes. Retry shortly.",
    )
}
fn account(sub: &str) -> Option<String> {
    let (ns, name) = sub
        .strip_prefix("system:serviceaccount:")?
        .split_once(':')?;
    Some(format!("{ns}/{name}"))
}

impl Reviewer {
    pub(super) fn new(raw: &str) -> std::result::Result<Self, crate::ServerError> {
        let accounts: Accounts = serde_json::from_str(raw).map_err(|_| invalid_config())?;
        let valid =
            regex::Regex::new(r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?/[a-z0-9]([-.a-z0-9]*[a-z0-9])?$")
                .unwrap();
        if accounts.is_empty()
            || accounts
                .iter()
                .any(|(name, kinds)| !valid.is_match(name) || !valid_kinds(kinds))
        {
            return Err(invalid_config());
        }
        Ok(Self {
            accounts,
            client: OnceCell::new(),
            cache: Mutex::default(),
            capacity: Semaphore::new(8),
        })
    }

    fn expiry(&self, token: &str, now: i64) -> Option<i64> {
        if token.len() > 16384 {
            return None;
        }
        let mut parts = token.split('.');
        let (_header, payload, _signature) = (parts.next()?, parts.next()?, parts.next()?);
        if parts.next().is_some()
            || token.split('.').any(|p| {
                p.is_empty()
                    || !p
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
            })
        {
            return None;
        }
        let body: Value = serde_json::from_slice(&URL_SAFE_NO_PAD.decode(payload).ok()?).ok()?;
        let exp = body["exp"].as_i64()?;
        let audience = &body["aud"];
        let mapped = self.accounts.contains_key(&account(body["sub"].as_str()?)?);
        (exp > now
            && mapped
            && (audience == "grad"
                || audience
                    .as_array()
                    .is_some_and(|a| a.iter().any(|v| v == "grad"))))
        .then_some(exp)
    }

    fn principal(&self, status: &Value) -> Option<Worker> {
        if status["authenticated"] != true
            || !status["audiences"].as_array()?.iter().any(|a| a == "grad")
        {
            return None;
        }
        let user = &status["user"];
        let name = account(user["username"].as_str()?)?;
        let kinds = self.accounts.get(&name)?.clone();
        let mut key = format!("k8s:{name}");
        if let Some(pod) = user["extra"]["authentication.kubernetes.io/pod-name"][0]
            .as_str()
            .filter(|s| !s.is_empty())
        {
            key.push('/');
            key.push_str(pod);
        }
        Some(Worker {
            grant_fingerprint: None,
            key,
            kinds,
            host: None,
            gpu_memory_gb: None,
        })
    }

    async fn review(&self, token: &str) -> Result<Option<Worker>> {
        let host = std::env::var("KUBERNETES_SERVICE_HOST").map_err(|_| unavailable())?;
        let host = if host.contains(':') {
            format!("[{host}]")
        } else {
            host
        };
        let port = std::env::var("KUBERNETES_SERVICE_PORT")
            .unwrap_or_else(|_| "443".into())
            .parse::<u16>()
            .map_err(|_| unavailable())?;
        let url = format!("https://{host}:{port}/apis/authentication.k8s.io/v1/tokenreviews");
        let client = self
            .client
            .get_or_try_init(|| async {
                let pem = tokio::fs::read(format!("{SERVICE_ACCOUNT}/ca.crt"))
                    .await
                    .map_err(|_| unavailable())?;
                let ca = reqwest::Certificate::from_pem(&pem).map_err(|_| unavailable())?;
                reqwest::Client::builder()
                    .no_proxy()
                    .tls_built_in_root_certs(false)
                    .add_root_certificate(ca)
                    .redirect(reqwest::redirect::Policy::none())
                    .timeout(Duration::from_secs(5))
                    .build()
                    .map_err(|_| unavailable())
            })
            .await?;
        let own = tokio::fs::read_to_string(format!("{SERVICE_ACCOUNT}/token"))
            .await
            .map_err(|_| unavailable())?;
        let mut response=client.post(url).bearer_auth(own.trim()).json(&json!({
            "apiVersion":"authentication.k8s.io/v1","kind":"TokenReview","spec":{"token":token,"audiences":["grad"]}
        })).send().await.map_err(|_|unavailable())?;
        if !matches!(response.status().as_u16(), 200 | 201) {
            return Err(unavailable());
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(|_| unavailable())? {
            if bytes.len() + chunk.len() > 1024 * 1024 {
                return Err(unavailable());
            }
            bytes.extend_from_slice(&chunk);
        }
        let reply: Value = serde_json::from_slice(&bytes).map_err(|_| unavailable())?;
        Ok(self.principal(&reply["status"]))
    }

    pub(super) async fn authenticate(
        &self,
        token: &str,
        digest: [u8; 32],
    ) -> Result<Option<Worker>> {
        let now = OffsetDateTime::now_utc().unix_timestamp();
        let Some(expiry) = self.expiry(token, now) else {
            return Ok(None);
        };
        if let Some((_, worker)) = self
            .cache
            .lock()
            .await
            .get(&digest)
            .filter(|(valid_until, _)| *valid_until > now)
        {
            return Ok(Some(worker.clone()));
        }
        let _permit = self.capacity.try_acquire().map_err(|_| unavailable())?;
        let result = self.review(token).await?;
        if let Some(worker) = &result {
            if expiry <= OffsetDateTime::now_utc().unix_timestamp() {
                return Ok(None);
            }
            let mut cache = self.cache.lock().await;
            if cache.len() >= 4096 {
                cache.retain(|_, (end, _)| *end > now);
            }
            if cache.len() < 4096 {
                cache.insert(digest, (expiry.min(now + 60), worker.clone()));
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reviews_only_mapped_audiences_and_uses_verified_identity() {
        let reviewer = Reviewer::new(r#"{"default/grad-worker":["eval"]}"#).unwrap();
        let sub = "system:serviceaccount:default:grad-worker";
        let token = |aud: &str| {
            format!(
                "header.{}.signature",
                URL_SAFE_NO_PAD.encode(json!({"aud":aud,"exp":200,"sub":sub}).to_string())
            )
        };
        assert_eq!(reviewer.expiry(&token("grad"), 100), Some(200));
        assert_eq!(reviewer.expiry(&token("grad"), 200), None);
        assert_eq!(reviewer.expiry(&token("other"), 100), None);
        let mut status = json!({"authenticated":true,"audiences":["grad"],"user":{"username":sub,"extra":{"authentication.kubernetes.io/pod-name":["worker-42"]}}});
        assert_eq!(
            reviewer.principal(&status).unwrap().key,
            "k8s:default/grad-worker/worker-42"
        );
        status["user"]["username"] = json!("system:serviceaccount:default:other");
        assert!(reviewer.principal(&status).is_none());
    }
}
