//! Kubernetes verifies each projected token. Unverified JWT claims are used only
//! to discard irrelevant tokens before contacting the cluster.
use super::{invalid_config, valid_kinds, Problem, Result, Worker};
use axum::http::StatusCode;
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use grad_store::metrics::Histogram;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    future::Future,
    sync::{Arc, LazyLock, PoisonError},
    time::{Duration, Instant},
};
use time::OffsetDateTime;
use tokio::sync::{Mutex, OnceCell, OwnedSemaphorePermit, Semaphore};

const SERVICE_ACCOUNT: &str = "/var/run/secrets/kubernetes.io/serviceaccount";
/// A passed review is reused this long (seconds), so a deleted pod's token stops
/// working within a minute while Kubernetes answers.
const FRESH: i64 = 60;
/// While reviews fail, a token that passed one this recently (seconds) keeps
/// working, so a control-plane outage doesn't expire every running job's lease.
const STALE: i64 = 15 * 60;
/// At most this many passes are cached. A pass lives up to STALE, so this holds
/// about as many tokens per minute as 4096 did with a 60 s cache. When it is full
/// of live passes, a new pass is not cached (a live pass is never evicted).
const CAPACITY: usize = 16 * 4096;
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
    capacity: Arc<Semaphore>,
    reviews: &'static Reviews,
}

/// Every grad_token_reviews_total `result`, in `Outcome` order.
const RESULTS: [&str; 4] = ["authenticated", "rejected", "error", "saturated"];
#[derive(Clone, Copy)]
enum Outcome {
    Authenticated,
    Rejected,
    Error,
    Saturated,
}
/// grad_token_review_duration_seconds buckets, the TypeScript server's.
const DURATION_BUCKETS: &[f64] = &[
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1., 2.5, 5., 10., 30.,
];

/// The TokenReviews this process has made. Every result starts at 0.
#[derive(Clone)]
pub(crate) struct TokenReviews {
    results: [u64; 4],
    pub(crate) in_flight: u64,
    pub(crate) duration: Histogram,
}

impl Default for TokenReviews {
    fn default() -> Self {
        Self {
            results: [0; 4],
            in_flight: 0,
            duration: Histogram::new(DURATION_BUCKETS),
        }
    }
}

impl TokenReviews {
    pub(crate) fn results(&self) -> impl Iterator<Item = (&'static str, u64)> {
        RESULTS.into_iter().zip(self.results)
    }
}

type Reviews = std::sync::Mutex<TokenReviews>;
static REVIEWS: LazyLock<Reviews> = LazyLock::new(Reviews::default);

pub(crate) fn token_reviews() -> TokenReviews {
    lock(&REVIEWS).clone()
}

fn lock(reviews: &Reviews) -> std::sync::MutexGuard<'_, TokenReviews> {
    reviews.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A review in flight, holding one of the 8 permits. When it ends, its result
/// and the in-flight gauge change together, and only then is the permit freed,
/// so the gauge never reads above 8. A review that ends without an answer (a
/// panic) counts as `error`.
struct InFlight {
    reviews: &'static Reviews,
    outcome: Outcome,
    _permit: OwnedSemaphorePermit,
}

impl InFlight {
    fn enter(reviews: &'static Reviews, permit: OwnedSemaphorePermit) -> Self {
        lock(reviews).in_flight += 1;
        Self {
            reviews,
            outcome: Outcome::Error,
            _permit: permit,
        }
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        let mut reviews = lock(self.reviews);
        reviews.in_flight -= 1;
        reviews.results[self.outcome as usize] += 1;
    }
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
            capacity: Arc::new(Semaphore::new(8)),
            reviews: &REVIEWS,
        })
    }

    pub(super) fn has_importer(&self) -> bool {
        self.accounts
            .values()
            .any(|kinds| super::grants_kind(kinds, "import", true))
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
        self.ask(client, &url, own.trim(), token).await
    }

    /// Sends one TokenReview to `url`, as grad-server's own service account
    /// `own`. Only this call to Kubernetes is timed.
    async fn ask(
        &self,
        client: &reqwest::Client,
        url: &str,
        own: &str,
        token: &str,
    ) -> Result<Option<Worker>> {
        let start = Instant::now();
        let reply = Self::call(client, url, own, token).await;
        // Stop the clock first, so waiting for the lock isn't billed to Kubernetes.
        let seconds = start.elapsed().as_secs_f64();
        lock(self.reviews).duration.observe(seconds);
        Ok(self.principal(&reply?["status"]))
    }

    async fn call(client: &reqwest::Client, url: &str, own: &str, token: &str) -> Result<Value> {
        let mut response=client.post(url).bearer_auth(own).json(&json!({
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
        serde_json::from_slice(&bytes).map_err(|_| unavailable())
    }

    pub(super) async fn authenticate(
        self: &Arc<Self>,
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
        let (reviewer, token) = (self.clone(), token.to_owned());
        self.verify(digest, expiry, async move { reviewer.review(&token).await })
            .await
    }

    /// Runs `review` on its own task, counts it, then records its outcome in
    /// the cache. The task finishes even if the request is dropped first, so
    /// every review is counted and cached. With 8 already in flight, it
    /// refuses (`saturated`) without calling Kubernetes; like any failed
    /// review, that falls back to a recent pass.
    async fn verify(
        self: &Arc<Self>,
        digest: [u8; 32],
        expiry: i64,
        review: impl Future<Output = Result<Option<Worker>>> + Send + 'static,
    ) -> Result<Option<Worker>> {
        let Ok(permit) = self.capacity.clone().try_acquire_owned() else {
            lock(self.reviews).results[Outcome::Saturated as usize] += 1;
            let now = OffsetDateTime::now_utc().unix_timestamp();
            return self.settle(digest, expiry, now, Err(unavailable())).await;
        };
        let (reviewer, in_flight) = (self.clone(), InFlight::enter(self.reviews, permit));
        let task = tokio::spawn(async move {
            let mut in_flight = in_flight;
            let result = review.await;
            in_flight.outcome = match &result {
                Ok(Some(_)) => Outcome::Authenticated,
                Ok(None) => Outcome::Rejected,
                Err(_) => Outcome::Error,
            };
            drop(in_flight);
            let now = OffsetDateTime::now_utc().unix_timestamp();
            reviewer.settle(digest, expiry, now, result).await
        });
        match task.await {
            Ok(result) => result,
            // A panic still fails the request; it never takes the outage fallback.
            Err(error) if error.is_panic() => std::panic::resume_unwind(error.into_panic()),
            Err(_) => {
                let now = OffsetDateTime::now_utc().unix_timestamp();
                self.settle(digest, expiry, now, Err(unavailable())).await
            }
        }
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
                let cache = self.cache.lock().await;
                return match cache.get(&digest).filter(|hit| hit.stale > now) {
                    Some(hit) => Ok(Some(hit.worker.clone())),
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
                return Ok(Some(worker));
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
    /// Counts its reviews apart from the process's and other tests'.
    fn reviewer() -> Reviewer {
        Reviewer {
            reviews: Box::leak(Box::default()),
            ..Reviewer::new(r#"{"default/grad-worker":["eval"]}"#).unwrap()
        }
    }
    fn counts(reviewer: &Reviewer) -> TokenReviews {
        lock(reviewer.reviews).clone()
    }
    fn results(reviews: &TokenReviews) -> Vec<(&'static str, u64)> {
        reviews.results().collect()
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
        // Past the 60 s reuse, the review fails: the recent pass still holds.
        let outage = reviewer
            .settle(digest, exp, t + 600, Err(unavailable()))
            .await;
        assert_eq!(
            key(outage).as_deref(),
            Some("k8s:default/grad-worker/worker-42")
        );
        // The fallback doesn't extend the 60 s reuse: the next request reviews again.
        assert_eq!(hit().await.unwrap().fresh, t + 60);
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
    async fn a_full_cache_keeps_its_live_passes_and_drops_expired_ones() {
        let reviewer = reviewer();
        let (exp, t) = (100_000, 1_000);
        let digest = |n: usize| {
            let mut d = [0; 32];
            d[..8].copy_from_slice(&(n as u64).to_le_bytes());
            d
        };
        // Fill the cache: the first pass is old, the rest are recent.
        for n in 0..CAPACITY {
            let at = if n == 0 { t } else { t + 600 };
            reviewer
                .settle(digest(n), exp, at, Ok(Some(worker())))
                .await
                .unwrap();
        }
        // Full of live passes: a new pass still authenticates but isn't cached,
        // and no live pass is evicted.
        let now = t + 601;
        assert!(key(reviewer
            .settle(digest(CAPACITY), exp, now, Ok(Some(worker())))
            .await)
        .is_some());
        assert_eq!(reviewer.cache.lock().await.len(), CAPACITY);
        assert!(!reviewer.cache.lock().await.contains_key(&digest(CAPACITY)));
        // Refreshing a cached pass still works when full.
        reviewer
            .settle(digest(1), exp, now, Ok(Some(worker())))
            .await
            .unwrap();
        assert_eq!(
            reviewer.cache.lock().await.get(&digest(1)).unwrap().fresh,
            now + 60
        );
        // Once the oldest pass is past its 15 minutes, it makes room.
        let later = t + 900;
        reviewer
            .settle(digest(CAPACITY), exp, later, Ok(Some(worker())))
            .await
            .unwrap();
        let cache = reviewer.cache.lock().await;
        assert!(cache.contains_key(&digest(CAPACITY)));
        assert!(!cache.contains_key(&digest(0)));
        assert_eq!(cache.len(), CAPACITY);
    }

    /// A Kubernetes API server that authenticates only the token "valid".
    async fn api_server() -> String {
        let path = "/apis/authentication.k8s.io/v1/tokenreviews";
        let app = axum::Router::new().route(
            path,
            axum::routing::post(|axum::Json(review): axum::Json<Value>| async move {
                axum::Json(json!({"status": {
                    "authenticated": review["spec"]["token"] == "valid",
                    "audiences": ["grad"],
                    "user": {"username": "system:serviceaccount:default:grad-worker"},
                }}))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}{path}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        url
    }

    fn digest(n: u8) -> [u8; 32] {
        [n; 32]
    }
    fn in_an_hour() -> i64 {
        OffsetDateTime::now_utc().unix_timestamp() + 3600
    }

    #[tokio::test]
    async fn each_review_counts_its_result_and_duration() {
        let reviewer = Arc::new(reviewer());
        let client = |timeout| {
            reqwest::Client::builder()
                .no_proxy()
                .timeout(timeout)
                .build()
                .unwrap()
        };
        let api = (api_server().await, client(Duration::from_secs(10)));
        // An API server that accepts connections but never answers, as when it
        // is unreachable. Its port stays bound, so no other test is given it.
        let silent = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let unreachable = (
            format!("http://{}/", silent.local_addr().unwrap()),
            client(Duration::from_millis(200)),
        );
        let silent = tokio::spawn(async move {
            let mut open = Vec::new();
            while let Ok((connection, _)) = silent.accept().await {
                open.push(connection);
            }
        });
        let ask = |(url, client): &(String, reqwest::Client), token: &'static str| {
            let (reviewer, url, client) = (reviewer.clone(), url.clone(), client.clone());
            async move { reviewer.ask(&client, &url, "own", token).await }
        };
        let exp = in_an_hour();
        let passed = reviewer.verify(digest(1), exp, ask(&api, "valid")).await;
        assert_eq!(key(passed).as_deref(), Some("k8s:default/grad-worker"));
        let forged = reviewer.verify(digest(2), exp, ask(&api, "forged")).await;
        assert!(key(forged).is_none());
        let failed = reviewer.verify(digest(3), exp, ask(&unreachable, "valid"));
        assert!(failed.await.is_err());
        silent.abort();
        // A review that panics is an error, and the panic still fails its request.
        let panicked = tokio::spawn({
            let reviewer = reviewer.clone();
            async move {
                reviewer
                    .verify(digest(4), exp, async { panic!("a review that panics") })
                    .await
            }
        });
        assert!(panicked.await.err().unwrap().is_panic());
        let reviews = counts(&reviewer);
        assert_eq!(
            results(&reviews),
            [
                ("authenticated", 1),
                ("rejected", 1),
                ("error", 2),
                ("saturated", 0)
            ]
        );
        // Only the three calls to Kubernetes are timed.
        assert_eq!((reviews.duration.count, reviews.in_flight), (3, 0));
    }

    #[tokio::test]
    async fn a_ninth_review_while_8_are_in_flight_is_saturated() {
        let reviewer = Arc::new(reviewer());
        let gate = Arc::new(Semaphore::new(0));
        let exp = in_an_hour();
        let mut held: Vec<_> = (0..8)
            .map(|n| {
                let (reviewer, gate) = (reviewer.clone(), gate.clone());
                tokio::spawn(async move {
                    reviewer
                        .verify(digest(n), exp, async move {
                            gate.acquire().await.unwrap().forget();
                            Ok(Some(worker()))
                        })
                        .await
                })
            })
            .collect();
        let until = |done: fn(&TokenReviews) -> bool| {
            let reviewer = reviewer.clone();
            tokio::time::timeout(Duration::from_secs(5), async move {
                while !done(&counts(&reviewer)) {
                    tokio::task::yield_now().await;
                }
            })
        };
        until(|r| r.in_flight == 8).await.unwrap();
        let ninth = |n| {
            reviewer.verify(digest(n), exp, async {
                unreachable!("a saturated review must not call Kubernetes")
            })
        };
        assert_eq!(
            ninth(8).await.err().unwrap().code(),
            "worker_auth_unavailable"
        );
        // A token that passed 2 minutes ago still works while reviews are refused.
        let now = OffsetDateTime::now_utc().unix_timestamp();
        reviewer
            .settle(digest(9), exp, now - 120, Ok(Some(worker())))
            .await
            .unwrap();
        assert!(key(ninth(9).await).is_some());
        let reviews = counts(&reviewer);
        assert_eq!(results(&reviews)[3], ("saturated", 2));
        assert_eq!(reviews.in_flight, 8);
        // Drop one request mid-review: its review still runs to its answer,
        // is counted and caches its pass.
        let dropped = held.remove(0);
        dropped.abort();
        assert!(dropped.await.err().unwrap().is_cancelled());
        gate.add_permits(8);
        for review in held {
            assert!(key(review.await.unwrap()).is_some());
        }
        until(|r| r.in_flight == 0).await.unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while !reviewer.cache.lock().await.contains_key(&digest(0)) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let reviews = counts(&reviewer);
        assert_eq!(
            results(&reviews),
            [
                ("authenticated", 8),
                ("rejected", 0),
                ("error", 0),
                ("saturated", 2)
            ]
        );
        // These reviews made no call to Kubernetes, so none is timed.
        assert_eq!(reviews.duration.count, 0);
    }

    #[tokio::test]
    async fn a_fresh_cache_hit_is_not_a_review() {
        let reviewer = Arc::new(reviewer());
        let now = OffsetDateTime::now_utc().unix_timestamp();
        let claims = json!({"aud":"grad","exp":now + 3600,"sub":"system:serviceaccount:default:grad-worker"});
        let token = format!(
            "header.{}.signature",
            URL_SAFE_NO_PAD.encode(claims.to_string())
        );
        let digest = [9; 32];
        reviewer
            .settle(digest, now + 3600, now, Ok(Some(worker())))
            .await
            .unwrap();
        assert!(key(reviewer.authenticate(&token, digest).await).is_some());
        // Nor is a token that isn't a JWT for a mapped account.
        assert!(key(reviewer.authenticate("static-key", [1; 32]).await).is_none());
        let reviews = counts(&reviewer);
        assert!(results(&reviews).iter().all(|(_, n)| *n == 0));
        assert_eq!(reviews.duration.count, 0);
    }
}
