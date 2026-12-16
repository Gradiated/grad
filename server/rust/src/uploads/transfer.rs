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
    verified: Option<Instant>,
    fallback_at: Option<Instant>,
    retry_after: Option<Instant>,
}

impl CachedSigner {
    fn during_outage(&self) -> Result<Arc<Signer>> {
        if self.verified.is_none_or(|t| t.elapsed() >= RECHECK * 2) {
            return Err(Problem::unavailable());
        }
        Ok(self.signer.clone())
    }
}

#[derive(Default, Clone)]
pub(super) struct Signers {
    cache: Arc<Mutex<Option<CachedSigner>>>,
    refresh_gate: Arc<Mutex<()>>,
}

impl Signers {
    #[cfg(test)]
    pub(super) async fn simulate_idle(&self) {
        let mut current = self.cache.lock().await;
        let cache = current.as_mut().expect("test signer must be initialized");
        cache.verified = Instant::now().checked_sub(RECHECK * 3);
        cache.fallback_at = None;
        cache.retry_after = None;
    }

    #[cfg(test)]
    pub(super) async fn check_queued_deadline(&self, store: &Store) {
        let before = self.cache.lock().await.as_ref().unwrap().verified;
        let deadline = tokio::time::Instant::now() + Duration::from_millis(100);
        let now = OffsetDateTime::now_utc().unix_timestamp();
        let first = self.refresh(store, now, true, deadline);
        let folds = futures_util::future::join_all((0..8).map(|_| self.prepare_fold(store)));
        let upload =
            tokio::time::timeout(Duration::from_millis(50), self.current(store, now, false));
        let burst = async { tokio::join!(biased; first, folds, upload) };
        let (result, queued, issued) = tokio::time::timeout(Duration::from_secs(1), burst)
            .await
            .expect("queued callers must share the first deadline");
        assert!(result.is_ok() && issued.expect("fresh upload must bypass refresh").is_ok());
        assert!(queued.iter().all(Result::is_ok));
        let current = self.cache.lock().await;
        let cache = current.as_ref().unwrap();
        assert_eq!(cache.verified, before);
        assert!(cache.fallback_at.is_some() && cache.retry_after.is_some());
    }

    pub(super) async fn prepare_fold(&self, store: &Store) -> Result<()> {
        self.current(store, OffsetDateTime::now_utc().unix_timestamp(), true)
            .await?;
        Ok(())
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
        // Concurrent fold preparations share the lookup that completed while
        // they waited. A later fold still checks before issuing long links.
        let requested = Instant::now();
        if !force {
            let current = self.cache.lock().await;
            if let Some(cache) = current.as_ref().filter(|c| now < c.signer.rotate_at) {
                if cache.retry_after.is_some_and(|t| Instant::now() < t) {
                    return cache.during_outage();
                }
                if cache.verified.is_some_and(|t| t.elapsed() < RECHECK) {
                    return Ok(cache.signer.clone());
                }
            }
        }
        let Ok(_gate) = tokio::time::timeout_at(deadline, self.refresh_gate.lock()).await else {
            let current = self.cache.lock().await;
            return current
                .as_ref()
                .filter(|c| now < c.signer.rotate_at)
                .ok_or_else(Problem::unavailable)?
                .during_outage();
        };
        let mut current = self.cache.lock().await;
        if let Some(cache) = current.as_ref().filter(|c| now < c.signer.rotate_at) {
            if cache.verified.is_some_and(|t| t >= requested) {
                return Ok(cache.signer.clone());
            }
            // Only overlapping folds share a fallback. A later fold must
            // independently check for a lost registration after failover.
            if cache.fallback_at.is_some_and(|t| t >= requested) {
                return cache.during_outage();
            }
            let signer = cache.signer.clone();
            drop(current);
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
                            cache.verified = Some(Instant::now());
                            cache.fallback_at = None;
                            cache.retry_after = None;
                            return Ok(signer.clone());
                        }
                    }
                    Err(_) | Ok(Err(_)) => {
                        // A failed lookup is not a revocation. Limit stale use to
                        // one extra check interval, and keep retrying during it.
                        let failed = Instant::now();
                        cache.fallback_at = Some(failed);
                        cache.retry_after = cache
                            .verified
                            .map(|verified| (verified + RECHECK * 2).min(failed + RETRY));
                        return cache.during_outage();
                    }
                }
            }
        }
        *current = None;
        drop(current);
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
        let verified = Instant::now();
        *self.cache.lock().await = Some(CachedSigner {
            signer: signer.clone(),
            verified: Some(verified),
            fallback_at: None,
            retry_after: None,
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
        let until = now + seconds as i64;
        let signer = self.current(store, now, false).await?;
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
