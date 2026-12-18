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
/// A passed review is reused this long (seconds), so a deleted pod's token stops
/// working within a minute while Kubernetes answers.
const FRESH: i64 = 60;
/// While reviews fail, a token that passed one this recently (seconds) keeps
/// working, so a control-plane outage doesn't expire every running job's lease.
const STALE: i64 = 15 * 60;
/// After a failed review falls back to a recent pass, the pass is served without
/// another review attempt for this long (seconds), so an outage doesn't cost
/// every request a full review timeout.
const RETRY: i64 = 10;
/// At most this many passes are cached; when full, the oldest pass makes room.
const CAPACITY: usize = 4096;
type Accounts = HashMap<String, Vec<String>>;
/// A passed review: reuse it until `fresh`; while reviews fail, until `stale`.
#[derive(Clone)]
struct Passed {
    fresh: i64,
    stale: i64,
    worker: Worker,
}

pub(super) struct Reviewer {
    accounts: Accounts,
    client: OnceCell<reqwest::Client>,
    cache: Mutex<HashMap<[u8; 32], Passed>>,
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
        if let Some(hit) = self.cache.lock().await.get(&digest) {
            if hit.fresh > now {
                return Ok(Some(hit.worker.clone()));
            }
        }
        let result = match self.capacity.try_acquire() {
            Ok(_permit) => self.review(token).await,
            Err(_) => Err(unavailable()),
        };
        let now = OffsetDateTime::now_utc().unix_timestamp();
        self.settle(digest, expiry, now, result).await
    }

    /// Records a review's outcome. A failed review falls back to a recent pass
    /// that is still cached now (never past the token's `exp`), so a rejection
    /// recorded by a concurrent request wins; a rejection is never cached.
    async fn settle(
        &self,
        digest: [u8; 32],
        expiry: i64,
        now: i64,
        result: Result<Option<Worker>>,
    ) -> Result<Option<Worker>> {
        let worker = match result {
            Err(error) => {
                let mut cache = self.cache.lock().await;
                return match cache.get_mut(&digest).filter(|hit| hit.stale > now) {
                    Some(hit) => {
                        hit.fresh = hit.fresh.max((now + RETRY).min(hit.stale));
                        Ok(Some(hit.worker.clone()))
                    }
                    None => Err(error),
                };
            }
            Ok(None) => {
                self.cache.lock().await.remove(&digest);
                return Ok(None);
            }
            Ok(Some(worker)) => worker,
        };
        if expiry <= now {
            return Ok(None);
        }
        let mut cache = self.cache.lock().await;
        if cache.len() >= CAPACITY && !cache.contains_key(&digest) {
            cache.retain(|_, hit| hit.stale > now);
            if cache.len() >= CAPACITY {
                let oldest = cache
                    .iter()
                    .min_by_key(|(_, hit)| hit.stale)
                    .map(|(k, _)| *k);
                if let Some(oldest) = oldest {
                    cache.remove(&oldest);
                }
            }
        }
        cache.insert(
            digest,
            Passed {
                fresh: expiry.min(now + FRESH),
                stale: expiry.min(now + STALE),
                worker: worker.clone(),
            },
        );
        Ok(Some(worker))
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

    fn worker() -> Worker {
        Worker {
            grant_fingerprint: None,
            key: "k8s:default/grad-worker/worker-42".into(),
            kinds: vec!["eval".into()],
            host: None,
            gpu_memory_gb: None,
        }
    }
    fn reviewer() -> Reviewer {
        Reviewer::new(r#"{"default/grad-worker":["eval"]}"#).unwrap()
    }
    fn key(r: Result<Option<Worker>>) -> Option<String> {
        r.ok().flatten().map(|w| w.key)
    }

    #[tokio::test]
    async fn a_recent_pass_outlasts_a_review_outage() {
        let reviewer = reviewer();
        let (digest, exp, t) = ([7; 32], 10_000, 1_000);
        let hit = || async { reviewer.cache.lock().await.get(&digest).cloned() };
        // Never reviewed: an outage is a 503.
        assert!(reviewer
            .settle(digest, exp, t, Err(unavailable()))
            .await
            .is_err());
        // A pass is reused for 60 s, and kept for 15 min as an outage fallback.
        assert!(key(reviewer.settle(digest, exp, t, Ok(Some(worker()))).await).is_some());
        let passed = hit().await.unwrap();
        assert_eq!((passed.fresh, passed.stale), (t + 60, t + 900));
        // Past the 60 s reuse, the review fails: the recent pass still holds, and
        // is served without another review attempt for 10 s.
        let outage = reviewer
            .settle(digest, exp, t + 600, Err(unavailable()))
            .await;
        assert_eq!(
            key(outage).as_deref(),
            Some("k8s:default/grad-worker/worker-42")
        );
        assert_eq!(hit().await.unwrap().fresh, t + 610);
        // The retry pause never runs past the fallback window.
        reviewer
            .settle(digest, exp, t + 895, Err(unavailable()))
            .await
            .unwrap();
        assert_eq!(hit().await.unwrap().fresh, t + 900);
        // Not past 15 minutes, and never past the token's exp.
        assert!(reviewer
            .settle(digest, exp, t + 900, Err(unavailable()))
            .await
            .is_err());
        assert!(key(reviewer
            .settle(digest, t + 100, t, Ok(Some(worker())))
            .await)
        .is_some());
        assert_eq!(hit().await.unwrap().stale, t + 100);
        assert!(reviewer
            .settle(digest, exp, t + 100, Err(unavailable()))
            .await
            .is_err());
        // An expired token is never cached.
        reviewer.cache.lock().await.clear();
        assert!(key(reviewer.settle(digest, t, t, Ok(Some(worker()))).await).is_none());
        assert!(hit().await.is_none());
    }

    #[tokio::test]
    async fn a_failed_review_never_outlives_a_concurrent_rejection() {
        let reviewer = reviewer();
        let (digest, exp, t) = ([7; 32], 10_000, 1_000);
        reviewer
            .settle(digest, exp, t, Ok(Some(worker())))
            .await
            .unwrap();
        // Request A finds the pass past its 60 s reuse and starts a review.
        // Request B's review rejects the token (the pod was deleted).
        assert!(key(reviewer.settle(digest, exp, t + 120, Ok(None)).await).is_none());
        assert!(reviewer.cache.lock().await.get(&digest).is_none());
        // A's review then fails: the rejection wins over the pass A saw earlier.
        assert!(reviewer
            .settle(digest, exp, t + 121, Err(unavailable()))
            .await
            .is_err());
    }

    #[tokio::test]
    async fn a_full_cache_makes_room_by_dropping_the_oldest_pass() {
        let reviewer = reviewer();
        let (exp, t) = (100_000, 1_000);
        let digest = |n: usize| {
            let mut d = [0; 32];
            d[..8].copy_from_slice(&(n as u64).to_le_bytes());
            d
        };
        // Fill the cache with passes still inside their fallback window, the
        // first one oldest.
        for n in 0..CAPACITY {
            reviewer
                .settle(digest(n), exp, t + n.min(1) as i64, Ok(Some(worker())))
                .await
                .unwrap();
        }
        let now = t + 2;
        // Refreshing a cached pass evicts nothing.
        reviewer
            .settle(digest(1), exp, now, Ok(Some(worker())))
            .await
            .unwrap();
        assert_eq!(reviewer.cache.lock().await.len(), CAPACITY);
        assert!(reviewer.cache.lock().await.contains_key(&digest(0)));
        // A new pass is still cached, in place of the oldest.
        reviewer
            .settle(digest(CAPACITY), exp, now, Ok(Some(worker())))
            .await
            .unwrap();
        let cache = reviewer.cache.lock().await;
        assert_eq!(cache.len(), CAPACITY);
        assert!(cache.contains_key(&digest(CAPACITY)));
        assert!(!cache.contains_key(&digest(0)));
        assert!(cache.contains_key(&digest(1)));
    }
}
