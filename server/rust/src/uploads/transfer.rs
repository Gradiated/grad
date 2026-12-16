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
const RECHECK: Duration = Duration::from_secs(30);

struct Signer {
    key: Ed25519KeyPair,
    payload_key: Zeroizing<[u8; 32]>,
    rotate_at: i64,
}

type CachedSigner = (Arc<Signer>, Instant);

#[derive(Default, Clone)]
pub(super) struct Signers(Arc<Mutex<Option<CachedSigner>>>);

impl Signers {
    async fn current(&self, store: &Store, now: i64) -> Result<Arc<Signer>> {
        let mut current = self.0.lock().await;
        if let Some((signer, checked)) = current.as_mut().filter(|(s, _)| now < s.rotate_at) {
            if checked.elapsed() < RECHECK {
                return Ok(signer.clone());
            }
            let registration = store
                .transfer_signer(signer.key.public_key().as_ref())
                .await?;
            if registration.is_some_and(|r| {
                r.expires_at >= signer.rotate_at + MAX_TTL as i64
                    && r.payload_key.as_deref() == Some(signer.payload_key.as_slice())
            }) {
                *checked = Instant::now();
                return Ok(signer.clone());
            }
        }
        // Never re-enable a revoked signer. Mint a new key after a restore.
        let bytes = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new())
            .map_err(|_| Problem::internal())?;
        let key = Ed25519KeyPair::from_pkcs8(bytes.as_ref()).map_err(|_| Problem::internal())?;
        let mut payload_key = Zeroizing::new([0u8; 32]);
        getrandom::fill(&mut *payload_key).map_err(|_| Problem::internal())?;
        let rotate_at = now + DAY;
        store
            .register_transfer_signer(
                key.public_key().as_ref(),
                rotate_at + MAX_TTL as i64,
                payload_key.as_slice(),
            )
            .await?;
        let signer = Arc::new(Signer {
            key,
            payload_key,
            rotate_at,
        });
        *current = Some((signer.clone(), Instant::now()));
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
        let signer = tokio::time::timeout(Duration::from_secs(5), self.current(store, now))
            .await
            .map_err(|_| Problem::unavailable())??;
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
            return Err(Problem::internal());
        }
        Ok((
            token,
            OffsetDateTime::from_unix_timestamp(until).map_err(|_| Problem::internal())?,
        ))
    }

    #[cfg(test)]
    pub(super) async fn force_recheck(&self) {
        self.0.lock().await.as_mut().unwrap().1 = Instant::now() - RECHECK;
    }
}

pub(super) async fn open<T: DeserializeOwned>(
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
    let signer = store.transfer_signer(public).await?.ok_or_else(invalid)?;
    // The registration, never the caller, selects the legacy payload format.
    let decrypted;
    let plain = if let Some(key) = signer.payload_key {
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
