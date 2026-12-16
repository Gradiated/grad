//! Local links are signed in memory. PostgreSQL holds only the public keys
//! needed by other replicas and by replacement processes after a restart.
use super::{invalid, Problem, Result};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use grad_store::Store;
use ring::{
    rand::SystemRandom,
    signature::{self, Ed25519KeyPair, KeyPair},
};
use serde::{de::DeserializeOwned, Serialize};
use std::sync::Arc;
use time::OffsetDateTime;
use tokio::sync::Mutex;

const DAY: i64 = 86400;
const MAX_TTL: i64 = crate::datasets::FOLD_INPUT_SECONDS as i64;

struct Signer {
    key: Ed25519KeyPair,
    rotate_at: i64,
}

#[derive(Default, Clone)]
pub(super) struct Signers(Arc<Mutex<Option<Arc<Signer>>>>);

impl Signers {
    async fn current(&self, store: &Store, now: i64) -> Result<Arc<Signer>> {
        let mut current = self.0.lock().await;
        if let Some(signer) = current.as_ref().filter(|s| now < s.rotate_at) {
            return Ok(signer.clone());
        }
        let bytes = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new())
            .map_err(|_| Problem::internal())?;
        let key = Ed25519KeyPair::from_pkcs8(bytes.as_ref()).map_err(|_| Problem::internal())?;
        let rotate_at = now + DAY;
        store
            .register_transfer_signer(key.public_key().as_ref(), rotate_at + MAX_TTL)
            .await?;
        let signer = Arc::new(Signer { key, rotate_at });
        *current = Some(signer.clone());
        Ok(signer)
    }

    pub(super) async fn sign(
        &self,
        store: &Store,
        method: &str,
        grant: &impl Serialize,
        until: i64,
    ) -> Result<String> {
        let now = OffsetDateTime::now_utc().unix_timestamp();
        if until <= now || until > now + MAX_TTL {
            return Err(Problem::internal());
        }
        let signer = self.current(store, now).await?;
        let payload =
            serde_json::to_vec(&(method, until, grant)).map_err(|_| Problem::internal())?;
        let signature = signer.key.sign(&payload);
        Ok(URL_SAFE_NO_PAD.encode(
            [
                signer.key.public_key().as_ref(),
                signature.as_ref(),
                &payload,
            ]
            .concat(),
        ))
    }
}

pub(super) async fn open<T: DeserializeOwned>(
    store: &Store,
    method: &str,
    token: &str,
) -> Result<T> {
    if token.len() > 8192 {
        return Err(invalid());
    }
    let bytes = URL_SAFE_NO_PAD.decode(token).map_err(|_| invalid())?;
    let (public, rest) = bytes.split_at_checked(32).ok_or_else(invalid)?;
    let (sig, payload) = rest.split_at_checked(64).ok_or_else(invalid)?;
    signature::UnparsedPublicKey::new(&signature::ED25519, public)
        .verify(payload, sig)
        .map_err(|_| invalid())?;
    let (action, until, grant): (&str, i64, T) =
        serde_json::from_slice(payload).map_err(|_| invalid())?;
    let now = OffsetDateTime::now_utc().unix_timestamp();
    if action != method || until <= now || !store.transfer_signer_valid(public, until).await? {
        return Err(invalid());
    }
    Ok(grant)
}
