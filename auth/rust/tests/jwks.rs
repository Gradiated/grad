#![cfg(feature = "verify")]
//! The shared JWKS cache: rotation, throttling and outages, on paused time
//! (lifted from the gateway's jwks tests, Gradiated/gradiated).

use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::time::Duration;

use aws_lc_rs::{
    rand::SystemRandom,
    signature::{EcdsaKeyPair, KeyPair, ECDSA_P256_SHA256_FIXED_SIGNING},
};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use gradiated_auth::{
    jwks::{REFRESH_INTERVAL, RETRY_INTERVAL, UNKNOWN_KID_REFETCH_INTERVAL},
    BoxFuture, Expected, Jwks, JwksError, JwksSource, KeySet, Reason, Verifier, VerifyError,
};
use serde_json::{json, Value};

const ISSUER: &str = "https://api.gradiated.com";
const AUD: &str = "https://api.gradiated.com/inference";

struct SigningKey {
    kid: String,
    pair: EcdsaKeyPair,
}

impl SigningKey {
    fn new(kid: &str) -> Self {
        let rng = SystemRandom::new();
        let pkcs8 = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, &rng).unwrap();
        let pair =
            EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, pkcs8.as_ref()).unwrap();
        Self {
            kid: kid.into(),
            pair,
        }
    }

    fn jwk(&self) -> Value {
        let point = self.pair.public_key().as_ref();
        json!({
            "kty": "EC", "crv": "P-256", "alg": "ES256", "use": "sig", "kid": self.kid,
            "x": URL_SAFE_NO_PAD.encode(&point[1..33]),
            "y": URL_SAFE_NO_PAD.encode(&point[33..65]),
        })
    }

    fn token(&self, now: i64) -> String {
        let head = URL_SAFE_NO_PAD
            .encode(json!({ "alg": "ES256", "typ": "at+jwt", "kid": self.kid }).to_string());
        let body = URL_SAFE_NO_PAD.encode(
            json!({
                "iss": ISSUER, "aud": AUD, "sub": "service:grad", "client_id": "service:grad",
                "scope": "inference:eval", "iat": now, "exp": now + 600,
            })
            .to_string(),
        );
        let input = format!("{head}.{body}");
        let sig = self
            .pair
            .sign(&SystemRandom::new(), input.as_bytes())
            .unwrap();
        format!("grada_{input}.{}", URL_SAFE_NO_PAD.encode(sig.as_ref()))
    }
}

fn document(keys: &[&SigningKey]) -> Vec<u8> {
    serde_json::to_vec(&json!({ "keys": keys.iter().map(|k| k.jwk()).collect::<Vec<_>>() }))
        .unwrap()
}

/// A JWKS source the test scripts: the document, failures, a count of fetches.
#[derive(Default)]
struct Scripted {
    document: Mutex<Vec<u8>>,
    failing: AtomicBool,
    fetches: AtomicUsize,
}

impl JwksSource for Scripted {
    fn fetch(&self) -> BoxFuture<'_, Result<Vec<u8>, JwksError>> {
        Box::pin(async move {
            self.fetches.fetch_add(1, Ordering::SeqCst);
            tokio::task::yield_now().await;
            if self.failing.load(Ordering::SeqCst) {
                return Err(JwksError::Unreachable);
            }
            Ok(self.document.lock().unwrap().clone())
        })
    }
}

const NOW: i64 = 1_764_849_060;

fn verifier(jwks: Arc<Jwks>) -> Verifier {
    Verifier::new(jwks, Expected::new(ISSUER, AUD))
}

#[test]
fn only_es256_signing_keys_are_kept_and_ambiguous_or_empty_documents_are_refused() {
    let good = SigningKey::new("good");
    let mut wrong_curve = SigningKey::new("p384").jwk();
    wrong_curve["crv"] = json!("P-384");
    let mut encryption = SigningKey::new("enc").jwk();
    encryption["use"] = json!("enc");
    let mut off_curve = SigningKey::new("off").jwk();
    off_curve["y"] = off_curve["x"].clone();
    let mut private = SigningKey::new("private").jwk();
    private["d"] = json!("AAAA");
    let set = KeySet::parse(
        &serde_json::to_vec(&json!({ "keys": [
            good.jwk(),
            { "kty": "RSA", "kid": "rsa", "n": "AQAB", "e": "AQAB" },
            { "kty": "OKP", "crv": "Ed25519", "kid": "ed", "x": "AAAA" },
            wrong_curve, encryption, off_curve, private,
        ]}))
        .unwrap(),
    )
    .unwrap();
    assert_eq!(set.len(), 1);
    assert!(set.get("good").is_some());

    let twin = SigningKey::new("good");
    assert_eq!(
        KeySet::parse(&document(&[&good, &twin])).unwrap_err(),
        JwksError::DuplicateKid
    );
    assert_eq!(
        KeySet::parse(br#"{"keys":[]}"#).unwrap_err(),
        JwksError::NoSigningKey
    );
    assert_eq!(KeySet::parse(b"[]").unwrap_err(), JwksError::Malformed);
    assert_eq!(
        KeySet::parse(&vec![b' '; 300 * 1024]).unwrap_err(),
        JwksError::TooLarge
    );
}

#[tokio::test(start_paused = true)]
async fn unavailable_until_a_set_was_ever_fetched_then_the_last_good_set_survives_outages() {
    let key = SigningKey::new("a");
    let source = Arc::new(Scripted::default());
    source.failing.store(true, Ordering::SeqCst);
    let jwks = Jwks::new(source.clone());
    let v = verifier(jwks.clone());

    assert_eq!(
        v.verify(&key.token(NOW), NOW).await.unwrap_err(),
        VerifyError::KeysUnavailable
    );
    assert!(v
        .verify(&key.token(NOW), NOW)
        .await
        .unwrap_err()
        .is_unavailable());

    source.failing.store(false, Ordering::SeqCst);
    *source.document.lock().unwrap() = document(&[&key]);
    tokio::time::advance(UNKNOWN_KID_REFETCH_INTERVAL).await;
    assert!(v.verify(&key.token(NOW), NOW).await.is_ok());

    // An outage keeps the set: known keys still verify.
    source.failing.store(true, Ordering::SeqCst);
    assert_eq!(jwks.refresh().await.unwrap_err(), JwksError::Unreachable);
    assert!(v.verify(&key.token(NOW), NOW).await.is_ok());
}

#[tokio::test(start_paused = true)]
async fn an_unknown_kid_refetches_at_most_every_30_s_once_for_concurrent_requests() {
    let a = SigningKey::new("a");
    let b = SigningKey::new("b");
    let source = Arc::new(Scripted::default());
    *source.document.lock().unwrap() = document(&[&a]);
    let jwks = Jwks::new(source.clone());
    jwks.refresh().await.unwrap();
    let v = verifier(jwks.clone());
    assert_eq!(source.fetches.load(Ordering::SeqCst), 1);

    // Rotated in: the first request refetches; the others wait for it.
    *source.document.lock().unwrap() = document(&[&a, &b]);
    let token = b.token(NOW);
    let results = futures_join(vec![
        v.verify(&token, NOW),
        v.verify(&token, NOW),
        v.verify(&token, NOW),
    ])
    .await;
    assert!(results.iter().all(Result::is_ok));
    assert_eq!(source.fetches.load(Ordering::SeqCst), 2);

    // Made-up kids cannot drive load.
    let nope = SigningKey::new("nope").token(NOW);
    for _ in 0..5 {
        assert_eq!(
            v.verify(&nope, NOW).await.unwrap_err(),
            VerifyError::Invalid(Reason::UnknownKey)
        );
    }
    assert_eq!(source.fetches.load(Ordering::SeqCst), 2);
    tokio::time::advance(UNKNOWN_KID_REFETCH_INTERVAL).await;
    assert!(v.verify(&nope, NOW).await.is_err());
    assert_eq!(source.fetches.load(Ordering::SeqCst), 3);

    // A failed refetch for an unknown kid is unavailable (503), not invalid.
    tokio::time::advance(UNKNOWN_KID_REFETCH_INTERVAL).await;
    source.failing.store(true, Ordering::SeqCst);
    assert_eq!(
        v.verify(&nope, NOW).await.unwrap_err(),
        VerifyError::KeysUnavailable
    );
    // Known keys keep verifying meanwhile.
    assert!(v.verify(&a.token(NOW), NOW).await.is_ok());
}

#[tokio::test(start_paused = true)]
async fn run_refreshes_every_10_minutes_and_every_30_s_after_a_failure() {
    let a = SigningKey::new("a");
    let source = Arc::new(Scripted::default());
    *source.document.lock().unwrap() = document(&[&a]);
    let jwks = Jwks::new(source.clone());
    let outcomes = Arc::new(Mutex::new(Vec::new()));
    let seen = outcomes.clone();
    let task = tokio::spawn(
        jwks.clone()
            .run(move |r| seen.lock().unwrap().push(r.is_ok())),
    );

    tokio::time::sleep(Duration::from_millis(1)).await;
    assert_eq!(source.fetches.load(Ordering::SeqCst), 1);
    assert!(jwks.is_loaded());

    tokio::time::sleep(REFRESH_INTERVAL - Duration::from_secs(1)).await;
    assert_eq!(source.fetches.load(Ordering::SeqCst), 1);
    source.failing.store(true, Ordering::SeqCst);
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert_eq!(source.fetches.load(Ordering::SeqCst), 2);
    tokio::time::sleep(RETRY_INTERVAL).await;
    assert_eq!(source.fetches.load(Ordering::SeqCst), 3);
    source.failing.store(false, Ordering::SeqCst);
    tokio::time::sleep(RETRY_INTERVAL).await;
    assert_eq!(source.fetches.load(Ordering::SeqCst), 4);
    tokio::time::sleep(RETRY_INTERVAL).await;
    assert_eq!(source.fetches.load(Ordering::SeqCst), 4);
    assert_eq!(*outcomes.lock().unwrap(), vec![true, false, false, true]);
    task.abort();
}

#[test]
fn a_verifier_and_its_errors_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Jwks>();
    assert_send_sync::<Verifier>();
    assert_send_sync::<VerifyError>();
}

async fn futures_join<F: std::future::Future>(futures: Vec<F>) -> Vec<F::Output> {
    let mut out = Vec::new();
    let handles: Vec<_> = futures.into_iter().map(Box::pin).collect();
    // Poll them together: a tiny join_all without a futures dependency.
    let mut pending: Vec<_> = handles.into_iter().map(Some).collect();
    let mut results: Vec<Option<F::Output>> = (0..pending.len()).map(|_| None).collect();
    std::future::poll_fn(|cx| {
        let mut done = true;
        for (i, slot) in pending.iter_mut().enumerate() {
            if let Some(fut) = slot {
                match fut.as_mut().poll(cx) {
                    std::task::Poll::Ready(v) => {
                        results[i] = Some(v);
                        *slot = None;
                    }
                    std::task::Poll::Pending => done = false,
                }
            }
        }
        if done {
            std::task::Poll::Ready(())
        } else {
            std::task::Poll::Pending
        }
    })
    .await;
    out.extend(results.into_iter().map(Option::unwrap));
    out
}

/// A source whose fetches take `delay` (paused time).
struct Slow {
    inner: Scripted,
    delay: Duration,
}

impl JwksSource for Slow {
    fn fetch(&self) -> BoxFuture<'_, Result<Vec<u8>, JwksError>> {
        Box::pin(async move {
            tokio::time::sleep(self.delay).await;
            self.inner.fetch().await
        })
    }
}

#[tokio::test(start_paused = true)]
async fn with_run_spawned_a_request_that_gives_up_cannot_cancel_the_refetch_for_a_rotated_key() {
    let a = SigningKey::new("a");
    let b = SigningKey::new("b");
    let source = Arc::new(Slow {
        inner: Scripted::default(),
        delay: Duration::from_secs(2),
    });
    *source.inner.document.lock().unwrap() = document(&[&a]);
    let jwks = Jwks::new(source.clone());
    let task = tokio::spawn(jwks.clone().run(|_| ()));
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert!(jwks.is_loaded());
    let v = verifier(jwks.clone());

    // Rotated in; the first request for it gives up after 100 ms.
    *source.inner.document.lock().unwrap() = document(&[&a, &b]);
    let token = b.token(NOW);
    assert!(
        tokio::time::timeout(Duration::from_millis(100), v.verify(&token, NOW))
            .await
            .is_err()
    );
    // The refetch went on in run(): a second later the key verifies.
    tokio::time::sleep(Duration::from_secs(3)).await;
    assert!(v.verify(&token, NOW).await.is_ok());
    assert_eq!(source.inner.fetches.load(Ordering::SeqCst), 2);
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn without_run_a_refetch_cancelled_midway_leaves_the_throttle_open() {
    let a = SigningKey::new("a");
    let b = SigningKey::new("b");
    let source = Arc::new(Slow {
        inner: Scripted::default(),
        delay: Duration::from_secs(2),
    });
    *source.inner.document.lock().unwrap() = document(&[&a]);
    let jwks = Jwks::new(source.clone());
    jwks.refresh().await.unwrap();
    let v = verifier(jwks.clone());
    *source.inner.document.lock().unwrap() = document(&[&a, &b]);
    let token = b.token(NOW);
    assert!(
        tokio::time::timeout(Duration::from_millis(100), v.verify(&token, NOW))
            .await
            .is_err()
    );
    // The cancelled fetch did not count: the next request refetches at once.
    assert!(v.verify(&token, NOW).await.is_ok());
}

#[tokio::test(start_paused = true)]
async fn when_run_ends_requests_stop_waiting_for_it() {
    let a = SigningKey::new("a");
    let b = SigningKey::new("b");
    let source = Arc::new(Slow {
        inner: Scripted::default(),
        delay: Duration::from_secs(1),
    });
    *source.inner.document.lock().unwrap() = document(&[&a]);
    let jwks = Jwks::new(source.clone());
    let task = tokio::spawn(jwks.clone().run(|_| ()));
    tokio::time::sleep(Duration::from_secs(2)).await;
    let v = verifier(jwks.clone());
    *source.inner.document.lock().unwrap() = document(&[&a, &b]);

    // A request waits for run()'s refetch; run() is aborted meanwhile.
    let token = b.token(NOW);
    let pending = tokio::spawn({
        let v = v.clone();
        let token = token.clone();
        async move { v.verify(&token, NOW).await }
    });
    tokio::time::sleep(Duration::from_millis(10)).await;
    task.abort();
    let outcome = tokio::time::timeout(Duration::from_secs(5), pending)
        .await
        .expect("the waiter returned once run() ended")
        .unwrap();
    assert_eq!(outcome.unwrap_err(), VerifyError::KeysUnavailable);

    // Without run(), requests fetch for themselves again.
    tokio::time::advance(UNKNOWN_KID_REFETCH_INTERVAL).await;
    assert!(v.verify(&token, NOW).await.is_ok());
}

#[tokio::test(start_paused = true)]
async fn a_panicking_on_result_does_not_end_run() {
    let a = SigningKey::new("a");
    let source = Arc::new(Scripted::default());
    *source.document.lock().unwrap() = document(&[&a]);
    let jwks = Jwks::new(source.clone());
    let task = tokio::spawn(jwks.clone().run(|_| panic!("a logger that panics")));
    tokio::time::sleep(REFRESH_INTERVAL * 2 + Duration::from_secs(1)).await;
    assert_eq!(source.fetches.load(Ordering::SeqCst), 3);
    assert!(!task.is_finished());
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_request_never_waits_longer_than_refetch_wait() {
    let a = SigningKey::new("a");
    let source = Arc::new(Slow {
        inner: Scripted::default(),
        delay: Duration::from_secs(3600),
    });
    *source.inner.document.lock().unwrap() = document(&[&a]);
    let jwks = Jwks::new(source.clone());
    jwks.install(KeySet::parse(&document(&[&a])).unwrap());
    let task = tokio::spawn(jwks.clone().run(|_| ()));
    tokio::time::sleep(Duration::from_millis(10)).await;
    let v = verifier(jwks.clone());
    let started = tokio::time::Instant::now();
    let outcome = v.verify(&SigningKey::new("b").token(NOW), NOW).await;
    assert_eq!(outcome.unwrap_err(), VerifyError::KeysUnavailable);
    assert!(started.elapsed() <= gradiated_auth::jwks::REFETCH_WAIT + Duration::from_secs(1));
    task.abort();
}

/// P2-1: a fetch cancelled midway (here a warm-up under a timeout) never
/// leaves later unknown-`kid` requests waiting for a fetch that won't come.
#[tokio::test(start_paused = true)]
async fn a_cancelled_warm_up_never_stalls_later_refetches() {
    let a = SigningKey::new("a");
    let b = SigningKey::new("b");
    let source = Arc::new(Slow {
        inner: Scripted::default(),
        delay: Duration::from_secs(1),
    });
    *source.inner.document.lock().unwrap() = document(&[&a]);
    let jwks = Jwks::new(source.clone());
    // The warm-up gives up at 500 ms, mid-fetch.
    assert!(
        tokio::time::timeout(Duration::from_millis(500), jwks.refresh())
            .await
            .is_err()
    );
    let task = tokio::spawn(jwks.clone().run(|_| ()));
    tokio::time::sleep(Duration::from_secs(2)).await;
    assert!(jwks.is_loaded());
    let v = verifier(jwks.clone());

    // A rotated key verifies after one fetch (about 1 s), not after REFETCH_WAIT.
    *source.inner.document.lock().unwrap() = document(&[&a, &b]);
    let started = tokio::time::Instant::now();
    assert!(v.verify(&b.token(NOW), NOW).await.is_ok());
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );

    // A made-up kid: a fast 401 (Invalid) after the throttled refetch, never a 503 after 30 s.
    tokio::time::advance(UNKNOWN_KID_REFETCH_INTERVAL).await;
    let started = tokio::time::Instant::now();
    let outcome = v.verify(&SigningKey::new("made-up").token(NOW), NOW).await;
    assert!(
        matches!(outcome, Err(VerifyError::Invalid(_))),
        "{outcome:?}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );
    // Within the throttle: answered at once, without a fetch.
    let fetches = source.inner.fetches.load(Ordering::SeqCst);
    let started = tokio::time::Instant::now();
    assert!(matches!(
        v.verify(&SigningKey::new("other").token(NOW), NOW).await,
        Err(VerifyError::Invalid(_))
    ));
    assert_eq!(started.elapsed(), Duration::ZERO);
    assert_eq!(source.inner.fetches.load(Ordering::SeqCst), fetches);
    task.abort();
}

/// P2-1: run() aborted mid-fetch and spawned again serves refetches as before.
#[tokio::test(start_paused = true)]
async fn run_aborted_mid_fetch_and_restarted_serves_refetches_promptly() {
    let a = SigningKey::new("a");
    let b = SigningKey::new("b");
    let source = Arc::new(Slow {
        inner: Scripted::default(),
        delay: Duration::from_secs(1),
    });
    *source.inner.document.lock().unwrap() = document(&[&a]);
    let jwks = Jwks::new(source.clone());
    let first = tokio::spawn(jwks.clone().run(|_| ()));
    tokio::time::sleep(Duration::from_secs(2)).await;
    // The next fetch starts on an unknown kid; run() is aborted mid-fetch.
    let v = verifier(jwks.clone());
    let pending = tokio::spawn({
        let v = v.clone();
        let token = SigningKey::new("x").token(NOW);
        async move { v.verify(&token, NOW).await }
    });
    tokio::time::sleep(Duration::from_millis(500)).await;
    first.abort();
    let _ = pending.await;

    let second = tokio::spawn(jwks.clone().run(|_| ()));
    tokio::time::sleep(Duration::from_secs(2)).await;
    *source.inner.document.lock().unwrap() = document(&[&a, &b]);
    tokio::time::advance(UNKNOWN_KID_REFETCH_INTERVAL).await;
    let started = tokio::time::Instant::now();
    assert!(v.verify(&b.token(NOW), NOW).await.is_ok());
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );
    tokio::time::advance(UNKNOWN_KID_REFETCH_INTERVAL).await;
    let started = tokio::time::Instant::now();
    assert!(matches!(
        v.verify(&SigningKey::new("made-up").token(NOW), NOW).await,
        Err(VerifyError::Invalid(_))
    ));
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );
    second.abort();
}
