//! The product API's signing keys, from its JWKS (`/api/auth/jwks`).
//!
//! One [`Jwks`] per process, behind an `Arc`, shared by every verifier:
//!
//! - [`Jwks::run`] is the background refresh for the caller to spawn: it
//!   fetches now, then every 10 minutes, or every 30 s while fetches fail;
//! - an unknown `kid` refetches at most every 30 s, one fetch shared by
//!   concurrent requests ([`Jwks::keys_for`]);
//! - the last good set is kept through any failure;
//! - until a set was ever fetched, lookups are unavailable (fail closed).
//!
//! The crate never spawns a task itself; time is `tokio::time`, so tests run
//! on paused time.

use std::{
    collections::{HashMap, HashSet},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, RwLock,
    },
    time::Duration,
};

use aws_lc_rs::signature::{ParsedPublicKey, ECDSA_P256_SHA256_FIXED};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use serde::Deserialize;
use tokio::{
    sync::{watch, Notify},
    time::Instant,
};

pub const REFRESH_INTERVAL: Duration = Duration::from_secs(600);
pub const RETRY_INTERVAL: Duration = Duration::from_secs(30);
/// An unknown `kid` refetches at most this often, so made-up `kid`s cannot drive load.
pub const UNKNOWN_KID_REFETCH_INTERVAL: Duration = Duration::from_secs(30);
/// The largest JWKS document accepted.
pub const MAX_DOCUMENT_BYTES: usize = 256 * 1024;
const MAX_KEYS: usize = 32;

/// The key a token's `kid` names.
pub enum KeyLookup<'a> {
    Found(&'a ParsedPublicKey),
    /// A set is known and does not hold it.
    Unknown,
    /// No set was ever fetched, or the refetch this `kid` asked for failed.
    Unavailable,
}

/// Why a JWKS could not be used.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JwksError {
    Unreachable,
    Status,
    TooLarge,
    Malformed,
    DuplicateKid,
    NoSigningKey,
}

impl JwksError {
    pub fn diagnostic_code(self) -> &'static str {
        match self {
            Self::Unreachable => "jwks_unreachable",
            Self::Status => "jwks_status",
            Self::TooLarge => "jwks_too_large",
            Self::Malformed => "jwks_malformed",
            Self::DuplicateKid => "jwks_duplicate_kid",
            Self::NoSigningKey => "jwks_no_signing_key",
        }
    }
}

impl std::fmt::Display for JwksError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.diagnostic_code())
    }
}

impl std::error::Error for JwksError {}

#[derive(Deserialize)]
struct Document {
    keys: Vec<serde_json::Map<String, serde_json::Value>>,
}

/// The ES256 (P-256) signing keys of one JWKS document, by `kid`.
pub struct KeySet {
    keys: HashMap<String, ParsedPublicKey>,
}

impl std::fmt::Debug for KeySet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeySet")
            .field("kids", &self.keys.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl KeySet {
    /// Keeps only EC P-256 keys usable for ES256 signatures (other keys are
    /// skipped). A document whose keys collide on `kid`, or that holds no
    /// usable key, is refused whole.
    pub fn parse(document: &[u8]) -> Result<Self, JwksError> {
        if document.len() > MAX_DOCUMENT_BYTES {
            return Err(JwksError::TooLarge);
        }
        let document: Document =
            serde_json::from_slice(document).map_err(|_| JwksError::Malformed)?;
        if document.keys.len() > MAX_KEYS {
            return Err(JwksError::TooLarge);
        }

        let mut keys = HashMap::new();
        let mut kids = HashSet::new();
        for key in &document.keys {
            let text = |name: &str| key.get(name).and_then(serde_json::Value::as_str);
            let Some(kid) = text("kid").filter(|kid| !kid.is_empty()) else {
                continue;
            };
            // Two keys with one kid make the document ambiguous, whatever their type.
            if !kids.insert(kid.to_owned()) {
                return Err(JwksError::DuplicateKid);
            }
            // A field present with any other value (another type too) makes the key unusable.
            let absent_or =
                |name: &str, want: &str| key.get(name).is_none_or(|v| v.as_str() == Some(want));
            let usable = text("kty") == Some("EC")
                && text("crv") == Some("P-256")
                && !key.contains_key("d")
                && absent_or("alg", "ES256")
                && absent_or("use", "sig");
            if !usable {
                continue;
            }
            let coordinate = |name: &str| {
                text(name)
                    .and_then(|value| URL_SAFE_NO_PAD.decode(value).ok())
                    .filter(|bytes| bytes.len() == 32)
            };
            let (Some(x), Some(y)) = (coordinate("x"), coordinate("y")) else {
                continue;
            };
            let mut point = Vec::with_capacity(65);
            point.push(0x04);
            point.extend_from_slice(&x);
            point.extend_from_slice(&y);
            // Rejects points that are not on the curve.
            let Ok(parsed) = ParsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, point) else {
                continue;
            };
            keys.insert(kid.to_owned(), parsed);
        }

        if keys.is_empty() {
            return Err(JwksError::NoSigningKey);
        }

        Ok(Self { keys })
    }

    pub fn get(&self, kid: &str) -> Option<&ParsedPublicKey> {
        self.keys.get(kid)
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

pub use crate::BoxFuture;

/// Where JWKS documents come from: the product's URL ([`HttpJwksSource`],
/// feature `http`), or anything in tests.
pub trait JwksSource: Send + Sync {
    fn fetch(&self) -> BoxFuture<'_, Result<Vec<u8>, JwksError>>;
}

/// The keys a request verifies against: a snapshot, plus whether the refetch
/// its `kid` asked for failed.
pub struct Keys {
    set: Option<Arc<KeySet>>,
    refetch_failed: bool,
}

impl Keys {
    pub fn lookup(&self, kid: &str) -> KeyLookup<'_> {
        match &self.set {
            None => KeyLookup::Unavailable,
            Some(set) => match set.get(kid) {
                Some(key) => KeyLookup::Found(key),
                None if self.refetch_failed => KeyLookup::Unavailable,
                None => KeyLookup::Unknown,
            },
        }
    }
}

/// The outcome of the latest fetch, for requests waiting on a refetch.
#[derive(Clone, Copy, Debug, Default)]
struct Fetched {
    /// Fetches started so far: each fetch's id is the count when it began.
    started: u64,
    /// The id of the newest fetch that completed (a cancelled fetch never
    /// does, and a later one still counts: waiters ask for "an id at least").
    completed: u64,
    /// The outcome of fetch `completed`.
    ok: bool,
    /// `run()` ended: waiters stop waiting for it.
    stopped: bool,
}

/// The longest a request waits for `run()`'s refetch.
pub const REFETCH_WAIT: Duration = Duration::from_secs(30);

/// While `run()` lives, refetches are its work; when it ends (aborted,
/// panicked, dropped), this publishes that so no request waits for it.
struct Driving(Arc<Jwks>);

impl Drop for Driving {
    fn drop(&mut self) {
        self.0.driven.store(false, Ordering::SeqCst);
        self.0.fetched.send_modify(|f| {
            f.stopped = true;
            f.ok = false;
        });
    }
}

/// The unknown-`kid` refetch throttle.
#[derive(Default)]
struct Refetch {
    /// When the last refetch was asked for.
    last: Option<Instant>,
    /// The fetch id it waits for (done once a fetch with this id or later completes).
    target: u64,
}

/// The shared key cache. `Send + Sync`; hold it in an `Arc`.
pub struct Jwks {
    source: Option<Arc<dyn JwksSource>>,
    current: RwLock<Option<Arc<KeySet>>>,
    refetch: tokio::sync::Mutex<Refetch>,
    /// Set while [`Jwks::run`] drives the fetches: refetches are then its
    /// work, so a request that gives up cannot cancel one.
    driven: AtomicBool,
    wake: Notify,
    fetched: watch::Sender<Fetched>,
}

impl std::fmt::Debug for Jwks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Jwks")
            .field("loaded", &self.is_loaded())
            .finish()
    }
}

impl Jwks {
    /// A cache over `source`, empty until [`Jwks::refresh`] or [`Jwks::run`] fetches.
    pub fn new(source: Arc<dyn JwksSource>) -> Arc<Self> {
        Arc::new(Self::with_source(Some(source), None))
    }

    /// A cache holding `set` and never fetching (tests, or keys configured out of band).
    pub fn with_key_set(set: KeySet) -> Arc<Self> {
        Arc::new(Self::with_source(None, Some(Arc::new(set))))
    }

    fn with_source(source: Option<Arc<dyn JwksSource>>, set: Option<Arc<KeySet>>) -> Self {
        Self {
            source,
            current: RwLock::new(set),
            refetch: tokio::sync::Mutex::new(Refetch::default()),
            driven: AtomicBool::new(false),
            wake: Notify::new(),
            fetched: watch::Sender::new(Fetched::default()),
        }
    }

    fn snapshot(&self) -> Option<Arc<KeySet>> {
        self.current
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Whether a key set was ever fetched or installed.
    pub fn is_loaded(&self) -> bool {
        self.snapshot().is_some()
    }

    /// Installs `set`, replacing the current one.
    pub fn install(&self, set: KeySet) {
        *self
            .current
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::new(set));
    }

    /// Fetches and installs a new set; on failure, or a refused document, the
    /// last good set stays.
    pub async fn refresh(&self) -> Result<(), JwksError> {
        let Some(source) = &self.source else {
            return Ok(());
        };
        let mut id = 0;
        self.fetched.send_modify(|f| {
            f.started += 1;
            id = f.started;
        });
        // Dropped here (a cancelled warm-up, an aborted run()), this fetch
        // never completes; the next one, with a larger id, satisfies its waiters.
        let result = match source.fetch().await {
            Ok(document) => KeySet::parse(&document).map(|set| self.install(set)),
            Err(error) => Err(error),
        };
        self.fetched.send_modify(|f| {
            if id >= f.completed {
                f.completed = id;
                f.ok = result.is_ok();
            }
        });

        result
    }

    /// The background refresh, for the caller to spawn: fetch now, then every
    /// 10 minutes, or every 30 s while fetches fail, and whenever a request
    /// with an unknown `kid` asks (throttled to every 30 s). `on_result` sees
    /// each outcome (to log it); a panic in it is caught. Never returns; if
    /// the task ends (aborted, say), requests stop waiting for it and fetch
    /// themselves again.
    pub async fn run(self: Arc<Self>, on_result: impl Fn(Result<(), JwksError>) + Send) {
        self.fetched.send_modify(|f| f.stopped = false);
        self.driven.store(true, Ordering::SeqCst);
        let _driving = Driving(self.clone());
        loop {
            let result = self.refresh().await;
            let wait = if result.is_ok() {
                REFRESH_INTERVAL
            } else {
                RETRY_INTERVAL
            };
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| on_result(result)));
            let _ = tokio::time::timeout(wait, self.wake.notified()).await;
        }
    }

    /// The keys to verify a token signed with `kid`. An unknown `kid` refetches
    /// the set first, at most once per [`UNKNOWN_KID_REFETCH_INTERVAL`];
    /// concurrent requests wait for that one fetch. With [`Jwks::run`]
    /// spawned the fetch is its work, so a request that is dropped meanwhile
    /// cancels nothing; without it the request fetches, and the throttle
    /// counts only a completed fetch.
    pub async fn keys_for(&self, kid: &str) -> Keys {
        let known =
            |set: &Option<Arc<KeySet>>| set.as_ref().is_some_and(|set| set.get(kid).is_some());
        let set = self.snapshot();
        if known(&set) || self.source.is_none() {
            return Keys {
                set,
                refetch_failed: false,
            };
        }

        if self.driven.load(Ordering::SeqCst) {
            let mut receiver = self.fetched.subscribe();
            let target = {
                let mut refetch = self.refetch.lock().await;
                let (done, started) = {
                    let f = receiver.borrow();
                    (f.completed, f.started)
                };
                let set = self.snapshot();
                if known(&set) {
                    return Keys {
                        set,
                        refetch_failed: false,
                    };
                }
                if refetch
                    .last
                    .is_some_and(|last| last.elapsed() < UNKNOWN_KID_REFETCH_INTERVAL)
                {
                    if done >= refetch.target {
                        return Keys {
                            set,
                            refetch_failed: false,
                        };
                    }
                    // One is under way: wait for it below.
                } else {
                    refetch.last = Some(Instant::now());
                    // A fetch already under way may predate the new key: wait for one that
                    // starts after now (any later id), whether or not an earlier one was cancelled.
                    refetch.target = started + 1;
                    self.wake.notify_one();
                }
                refetch.target
            };
            let waited = tokio::time::timeout(
                REFETCH_WAIT,
                receiver.wait_for(|f| f.completed >= target || f.stopped),
            )
            .await;
            let ok = match waited {
                Ok(Ok(fetched)) => fetched.completed >= target && fetched.ok,
                _ => false,
            };
            return Keys {
                set: self.snapshot(),
                refetch_failed: !ok,
            };
        }

        let mut refetch = self.refetch.lock().await;
        // Another request may have fetched this key while this one waited.
        let set = self.snapshot();
        if known(&set)
            || refetch
                .last
                .is_some_and(|last| last.elapsed() < UNKNOWN_KID_REFETCH_INTERVAL)
        {
            return Keys {
                set,
                refetch_failed: false,
            };
        }
        let refetch_failed = self.refresh().await.is_err();
        // Only a completed fetch counts: a request dropped mid-fetch leaves the throttle open.
        refetch.last = Some(Instant::now());

        Keys {
            set: self.snapshot(),
            refetch_failed,
        }
    }
}

/// The product API's JWKS over HTTP (feature `http`): 5 s timeout, no
/// redirects, at most [`MAX_DOCUMENT_BYTES`]. TLS comes from the caller's
/// reqwest features; in-cluster URLs are plain http.
#[cfg(feature = "http")]
pub struct HttpJwksSource {
    client: reqwest::Client,
    url: String,
}

#[cfg(feature = "http")]
impl HttpJwksSource {
    pub fn new(url: impl Into<String>) -> Result<Self, reqwest::Error> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .redirect(reqwest::redirect::Policy::none())
            .build()?;

        Ok(Self {
            client,
            url: url.into(),
        })
    }
}

#[cfg(feature = "http")]
impl JwksSource for HttpJwksSource {
    fn fetch(&self) -> BoxFuture<'_, Result<Vec<u8>, JwksError>> {
        Box::pin(async move {
            let mut response = self
                .client
                .get(&self.url)
                .header("accept", "application/json")
                .send()
                .await
                .map_err(|_| JwksError::Unreachable)?;
            if !response.status().is_success() {
                return Err(JwksError::Status);
            }
            let mut body = Vec::new();
            while let Some(chunk) = response.chunk().await.map_err(|_| JwksError::Unreachable)? {
                if body.len() + chunk.len() > MAX_DOCUMENT_BYTES {
                    return Err(JwksError::TooLarge);
                }
                body.extend_from_slice(&chunk);
            }

            Ok(body)
        })
    }
}
