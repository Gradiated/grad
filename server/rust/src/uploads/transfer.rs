//! Only the process holds its Ed25519 signing key. The database supplies a
//! separate encryption key so replicas can read opaque grants but a backup
//! cannot be used to issue them.
use super::{invalid, Problem, Result};
use aes_gcm::{aead::Aead, Aes256Gcm, KeyInit, Nonce};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use grad_store::Store;
use ring::{
    rand::SystemRandom,
    signature::{self, Ed25519KeyPair, KeyPair},
};
use serde::{de::DeserializeOwned, Serialize};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use time::OffsetDateTime;
use tokio::sync::Mutex;
use zeroize::Zeroizing;

const DAY: i64 = 86400;
const MAX_TTL: u64 = crate::datasets::FOLD_INPUT_SECONDS;
const MAX_TOKEN: usize = 8192;
const RETRY: Duration = Duration::from_secs(2);
const RECHECK: Duration = Duration::from_secs(30);

struct Signer {
    key: Ed25519KeyPair,
    payload_key: Zeroizing<[u8; 32]>,
    rotate_at: i64,
}

struct CachedSigner {
    signer: Arc<Signer>,
    grace_end: Instant,
    failure: Option<LookupFailure>,
}

struct LookupFailure {
    at: Instant,
    ordinary_deadline: bool,
}

impl CachedSigner {
    fn remaining(&self) -> Duration {
        self.grace_end.saturating_duration_since(Instant::now())
    }
}

pub(super) struct FoldSigner {
    signer: Arc<Signer>,
    issued_at: i64,
}

impl FoldSigner {
    pub(super) fn token(&self, key: &str, seconds: u64) -> Result<String> {
        Signers::issue(&self.signer, self.issued_at, "GET", &key, seconds).map(|(token, _)| token)
    }
}

#[derive(Default, Clone)]
pub(super) struct Signers {
    cache: Arc<Mutex<Option<CachedSigner>>>,
    refresh_gate: Arc<Mutex<()>>,
}

impl Signers {
    #[cfg(test)]
    pub(super) async fn wait_for_revocation(&self) {
        tokio::time::timeout(Duration::from_secs(2), async {
            while self.cache.lock().await.is_some() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the fold lookup must clear the revoked signer before registration");
    }

    #[cfg(test)]
    pub(super) async fn check_short_registration(&self, store: &Store) {
        let deadline = tokio::time::Instant::now() + Duration::from_millis(500);
        let now = OffsetDateTime::now_utc().unix_timestamp();
        assert!(self.refresh(store, now, false, deadline).await.is_err());
        assert!(self.cache.lock().await.is_none());
    }

    #[cfg(test)]
    pub(super) async fn simulate_idle(&self) {
        let mut current = self.cache.lock().await;
        let cache = current.as_mut().expect("test signer must be initialized");
        cache.grace_end = Instant::now();
        cache.failure = None;
    }

    #[cfg(test)]
    pub(super) async fn check_grace_deadline(&self, store: &Store) {
        let gate = self.refresh_gate.lock().await;
        let deadline = tokio::time::Instant::now() + Duration::from_millis(50);
        let now = OffsetDateTime::now_utc().unix_timestamp();
        assert!(self.refresh(store, now, true, deadline).await.is_err());
        for age in [35, 56, 59] {
            let before = Instant::now() + Duration::from_secs(60 - age);
            self.cache.lock().await.as_mut().unwrap().grace_end = before;
            let upload = self.sign(store, "PUT", &"warm", 900);
            tokio::time::timeout(Duration::from_secs(3), upload)
                .await
                .expect("ordinary signing must leave room for grace")
                .unwrap();
            assert_eq!(self.cache.lock().await.as_ref().unwrap().grace_end, before);
        }
        drop(gate);

        // A slow query must still renew the cache after its caller used grace.
        let mut client = store.client().await.unwrap();
        let lock = client.transaction().await.unwrap();
        lock.batch_execute("LOCK TABLE grad_local_transfer_signers IN ACCESS EXCLUSIVE MODE")
            .await
            .unwrap();
        self.cache.lock().await.as_mut().unwrap().grace_end =
            Instant::now() + Duration::from_secs(1);
        self.sign(store, "PUT", &"warm", 900).await.unwrap();
        assert!(self.refresh_gate.try_lock().is_err());
        lock.rollback().await.unwrap();
        let _finished = self.refresh_gate.lock().await;
        assert!(self.cache.lock().await.as_ref().unwrap().remaining() > RECHECK);
    }

    #[cfg(test)]
    pub(super) async fn check_ordinary_timeout(&self, store: &Store) {
        self.simulate_idle().await;
        let deadline = tokio::time::Instant::now() + Duration::from_millis(3100);
        let ordinary = self.refresh(
            store,
            OffsetDateTime::now_utc().unix_timestamp(),
            false,
            deadline,
        );
        let (expired, fold) = tokio::join!(biased; ordinary, self.prepare_fold(store));
        assert!(expired.is_err());
        fold.expect("a queued fold must retain its own verification budget");
    }

    #[cfg(test)]
    pub(super) async fn check_queued_deadline(&self, store: &Store) {
        let before = self.cache.lock().await.as_ref().unwrap().grace_end;
        let deadline = tokio::time::Instant::now() + Duration::from_millis(100);
        let now = OffsetDateTime::now_utc().unix_timestamp();
        let first = self.refresh(store, now, true, deadline);
        let folds = futures_util::future::join_all((0..8).map(|_| self.prepare_fold(store)));
        let upload = self.current(store, now, false);
        let burst = async { tokio::join!(biased; first, folds, upload) };
        let (result, queued, issued) = tokio::time::timeout(Duration::from_secs(1), burst)
            .await
            .expect("queued callers must share the first deadline");
        assert!(result.is_err() && issued.is_ok());
        assert!(queued.iter().all(Result::is_err));
        let current = self.cache.lock().await;
        let cache = current.as_ref().unwrap();
        assert_eq!(cache.grace_end, before);
        assert!(cache.failure.is_some());
    }

    pub(super) async fn prepare_fold(&self, store: &Store) -> Result<FoldSigner> {
        let issued_at = OffsetDateTime::now_utc().unix_timestamp();
        let signer = self.current(store, issued_at, true).await?;
        Ok(FoldSigner { signer, issued_at })
    }

    async fn ordinary_fallback(&self, now: i64) -> Result<Arc<Signer>> {
        self.cache
            .lock()
            .await
            .as_ref()
            .filter(|c| now < c.signer.rotate_at && !c.remaining().is_zero())
            .map(|c| c.signer.clone())
            .ok_or_else(Problem::unavailable)
    }

    async fn current(&self, store: &Store, now: i64, force: bool) -> Result<Arc<Signer>> {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        self.refresh(store, now, force, deadline).await
    }

    async fn refresh(
        &self,
        store: &Store,
        now: i64,
        force: bool,
        deadline: tokio::time::Instant,
    ) -> Result<Arc<Signer>> {
        let requested = Instant::now();
        let mut wait_until = deadline;
        if !force {
            let current = self.cache.lock().await;
            if let Some(cache) = current.as_ref().filter(|c| now < c.signer.rotate_at) {
                let left = cache.remaining();
                if !left.is_zero() {
                    // Briefly join a rotation for a fresh key. For older keys
                    // reserve enough grace to sign if verification stalls.
                    let limit = if left > RECHECK {
                        Duration::from_millis(100)
                    } else {
                        RETRY
                    };
                    wait_until = deadline.min(tokio::time::Instant::now() + limit.min(left / 2));
                }
            }
        }
        let gate = self.refresh_gate.clone().lock_owned();
        tokio::pin!(gate);
        let guard = match tokio::time::timeout_at(wait_until, &mut gate).await {
            Ok(guard) => guard,
            Err(_) if wait_until < deadline => {
                if let Ok(signer) = self.ordinary_fallback(now).await {
                    return Ok(signer);
                }
                // A rotation cleared the old key. Keep our queue position
                // until the replacement arrives or the request expires.
                wait_until = deadline;
                tokio::time::timeout_at(deadline, gate)
                    .await
                    .map_err(|_| Problem::unavailable())?
            }
            Err(_) => return Err(Problem::unavailable()),
        };
        {
            let current = self.cache.lock().await;
            if let Some(cache) = current.as_ref().filter(|c| now < c.signer.rotate_at) {
                // An ordinary caller can enter verification with only a fraction
                // of its deadline left. A queued fold still has its own budget.
                if cache
                    .failure
                    .as_ref()
                    .is_some_and(|f| f.at >= requested && !(force && f.ordinary_deadline))
                {
                    if force || cache.remaining().is_zero() {
                        return Err(Problem::unavailable());
                    }
                    return Ok(cache.signer.clone());
                }
                let verified_while_waiting = cache.grace_end >= requested + RECHECK * 2;
                let remaining = cache.remaining();
                let backing_off = !remaining.is_zero()
                    && cache
                        .failure
                        .as_ref()
                        .is_some_and(|f| f.at.elapsed() < RETRY);
                if verified_while_waiting || (!force && (remaining > RECHECK || backing_off)) {
                    return Ok(cache.signer.clone());
                }
            }
        }
        // Only the gate owner can start a refresh. Its bounded lookup can
        // finish and renew the cache after an ordinary caller takes grace.
        if wait_until < deadline {
            let signers = self.clone();
            let store = store.clone();
            let mut task = tokio::spawn(async move {
                let _guard = guard;
                signers.verify(&store, now, deadline, false).await
            });
            let result = match tokio::time::timeout_at(wait_until, &mut task).await {
                Ok(result) => result,
                Err(_) => {
                    if let Ok(signer) = self.ordinary_fallback(now).await {
                        return Ok(signer);
                    }
                    tokio::time::timeout_at(deadline, task)
                        .await
                        .map_err(|_| Problem::unavailable())?
                }
            };
            return match result.map_err(|_| Problem::internal())? {
                Ok(signer) => Ok(signer),
                Err(_) => self.ordinary_fallback(now).await,
            };
        }
        self.verify(store, now, deadline, force).await
    }

    // Called with the refresh gate held. A fold never receives an unchecked key.
    async fn verify(
        &self,
        store: &Store,
        now: i64,
        deadline: tokio::time::Instant,
        force: bool,
    ) -> Result<Arc<Signer>> {
        let mut current = self.cache.lock().await;
        if let Some(cache) = current.as_ref().filter(|c| now < c.signer.rotate_at) {
            let signer = cache.signer.clone();
            drop(current);
            // The store watchdog starts only after admission. Its expiry
            // returns Ok(Err(_)) below. The outer Err(_) only tells us that
            // this request ran out of time, possibly still in the queue.
            if tokio::time::Instant::now() >= deadline {
                return Err(Problem::unavailable());
            }
            let lookup = store.transfer_signer(signer.key.public_key().as_ref());
            let result = tokio::time::timeout_at(deadline, lookup).await;
            current = self.cache.lock().await;
            // Redemption can clear a revoked signer while the lookup runs.
            // Only the refresh gate holder can install a new one.
            if let Some(cache) = current.as_mut() {
                match result {
                    Ok(Ok(registration)) => {
                        // A missing or changed row must not survive a failed rotation.
                        if registration.is_some_and(|row| {
                            let key = row.payload_key.map(Zeroizing::new);
                            row.expires_at >= signer.rotate_at + MAX_TTL as i64
                                && key.as_ref().map(|k| k.as_slice())
                                    == Some(signer.payload_key.as_slice())
                        }) {
                            cache.grace_end = Instant::now() + RECHECK * 2;
                            cache.failure = None;
                            return Ok(signer.clone());
                        }
                    }
                    Err(_) | Ok(Err(_)) => {
                        cache.failure = Some(LookupFailure {
                            at: Instant::now(),
                            ordinary_deadline: !force && result.is_err(),
                        });
                        return Err(Problem::unavailable());
                    }
                }
            }
        }
        *current = None;
        drop(current);
        // Never start a new registration at the tail of a queued request.
        // Leave at least one full PostgreSQL statement timeout for its insert.
        if deadline.saturating_duration_since(tokio::time::Instant::now())
            < Duration::from_millis(1200)
        {
            return Err(Problem::unavailable());
        }
        let bytes = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new())
            .map_err(|_| Problem::internal())?;
        let key = Ed25519KeyPair::from_pkcs8(bytes.as_ref()).map_err(|_| Problem::internal())?;
        let mut payload_key = Zeroizing::new([0u8; 32]);
        getrandom::fill(&mut *payload_key).map_err(|_| Problem::internal())?;
        let rotate_at = now + DAY;
        let registration = store.register_transfer_signer(
            key.public_key().as_ref(),
            rotate_at + MAX_TTL as i64,
            payload_key.as_slice(),
        );
        tokio::time::timeout_at(deadline, registration)
            .await
            .map_err(|_| Problem::unavailable())??;
        let signer = Arc::new(Signer {
            key,
            payload_key,
            rotate_at,
        });
        *self.cache.lock().await = Some(CachedSigner {
            signer: signer.clone(),
            grace_end: Instant::now() + RECHECK * 2,
            failure: None,
        });
        Ok(signer)
    }

    pub(super) async fn sign(
        &self,
        store: &Store,
        method: &str,
        grant: &impl Serialize,
        seconds: u64,
    ) -> Result<(String, OffsetDateTime)> {
        if !(1..=MAX_TTL).contains(&seconds) {
            return Err(Problem::internal());
        }
        let now = OffsetDateTime::now_utc().unix_timestamp();
        let signer = self.current(store, now, false).await?;
        Self::issue(&signer, now, method, grant, seconds)
    }

    fn issue(
        signer: &Signer,
        now: i64,
        method: &str,
        grant: &impl Serialize,
        seconds: u64,
    ) -> Result<(String, OffsetDateTime)> {
        if !(1..=MAX_TTL).contains(&seconds) {
            return Err(Problem::internal());
        }
        if now >= signer.rotate_at {
            return Err(Problem::unavailable());
        }
        // Lifetime starts at signer selection so every URL in the response
        // expires inside its registration, even across a rotation boundary.
        let until = now + seconds as i64;
        let plain = serde_json::to_vec(&(method, until, grant)).map_err(|_| Problem::internal())?;
        let mut nonce = [0u8; 12];
        getrandom::fill(&mut nonce).map_err(|_| Problem::internal())?;
        let cipher = Aes256Gcm::new((&*signer.payload_key).into());
        let encrypted = cipher
            .encrypt(Nonce::from_slice(&nonce), plain.as_slice())
            .map_err(|_| Problem::internal())?;
        let payload = [nonce.as_slice(), &encrypted].concat();
        let signature = signer.key.sign(&payload);
        let token = URL_SAFE_NO_PAD.encode(
            [
                signer.key.public_key().as_ref(),
                signature.as_ref(),
                &payload,
            ]
            .concat(),
        );
        if token.len() > MAX_TOKEN {
            return Err(Problem::new(
                axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                "transfer_link_too_long",
                "Transfer link too long",
                "The stored object key exceeds the local transfer link limit.",
            ));
        }
        Ok((
            token,
            OffsetDateTime::from_unix_timestamp(until).map_err(|_| Problem::internal())?,
        ))
    }

    pub(super) async fn open<T: DeserializeOwned>(
        &self,
        store: &Store,
        method: &str,
        token: &str,
    ) -> Result<T> {
        if token.len() > MAX_TOKEN {
            return Err(invalid());
        }
        let bytes = URL_SAFE_NO_PAD.decode(token).map_err(|_| invalid())?;
        let (public, rest) = bytes.split_at_checked(32).ok_or_else(invalid)?;
        let (sig, payload) = rest.split_at_checked(64).ok_or_else(invalid)?;
        signature::UnparsedPublicKey::new(&signature::ED25519, public)
            .verify(payload, sig)
            .map_err(|_| invalid())?;
        let Some(signer) =
            tokio::time::timeout(Duration::from_secs(5), store.transfer_signer(public))
                .await
                .map_err(|_| Problem::unavailable())??
        else {
            let mut cache = self.cache.lock().await;
            if cache
                .as_ref()
                .is_some_and(|c| c.signer.key.public_key().as_ref() == public)
            {
                *cache = None;
            }
            return Err(invalid());
        };
        // The registration, never the caller, selects the legacy payload format.
        let decrypted;
        let plain = if let Some(key) = signer.payload_key.map(Zeroizing::new) {
            let (nonce, ciphertext) = payload.split_at_checked(12).ok_or_else(invalid)?;
            let cipher = Aes256Gcm::new_from_slice(&key).map_err(|_| invalid())?;
            decrypted = cipher
                .decrypt(Nonce::from_slice(nonce), ciphertext)
                .map_err(|_| invalid())?;
            decrypted.as_slice()
        } else {
            payload
        };
        let (action, until, grant): (&str, i64, T) =
            serde_json::from_slice(plain).map_err(|_| invalid())?;
        if action != method
            || until <= OffsetDateTime::now_utc().unix_timestamp()
            || until > signer.expires_at
        {
            return Err(invalid());
        }
        Ok(grant)
    }
}
