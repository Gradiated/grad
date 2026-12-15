//! Compatible with the self-hosted grad_secrets key ring. Bind each ciphertext
//! to its original workspace and secret name, including migrated shared keys.
#[cfg(feature = "kms")]
mod kms;

use crate::error::{Problem, Result};
use crate::ServerError;
use aes_gcm::{
    aead::{Aead, Payload},
    Aes256Gcm, KeyInit, Nonce,
};
use axum::http::StatusCode;
use base64::{engine::general_purpose::STANDARD, Engine};
use grad_store::sources::{Binding, Sealed};
use sha2::{Digest, Sha256};
use tokio_util::task::AbortOnDropHandle;
use zeroize::Zeroizing;

fn unavailable() -> Problem {
    Problem::new(
        StatusCode::SERVICE_UNAVAILABLE,
        "secrets_unavailable",
        "Credential storage unavailable",
        "Check the integration credential encryption settings and access to the configured key.",
    )
}

fn key(raw: &str) -> Result<[u8; 32]> {
    STANDARD
        .decode(raw.trim())
        .ok()
        .and_then(|b| b.try_into().ok())
        .ok_or_else(unavailable)
}
fn key_id(key: &[u8; 32]) -> String {
    let digest = Sha256::new()
        .chain_update(b"grad-secrets-key:")
        .chain_update(key)
        .finalize();
    hex::encode(&digest[..8])
}
fn encrypt(ws: &str, name: &str, value: &str, key: &[u8; 32]) -> Result<Sealed> {
    let mut nonce = [0u8; 12];
    getrandom::fill(&mut nonce).map_err(|_| unavailable())?;
    let aad = format!("{ws}\0{name}");
    let ciphertext = Aes256Gcm::new(key.into())
        .encrypt(
            Nonce::from_slice(&nonce),
            Payload {
                msg: value.as_bytes(),
                aad: aad.as_bytes(),
            },
        )
        .map_err(|_| unavailable())?;
    Ok(Sealed {
        key_id: key_id(key),
        wrapped_key: None,
        ciphertext,
        nonce: nonce.to_vec(),
    })
}
fn decrypt(ws: &str, name: &str, s: &Sealed, key: &[u8; 32]) -> Result<String> {
    if s.nonce.len() != 12 {
        return Err(unavailable());
    }
    let aad = format!("{ws}\0{name}");
    let data = Aes256Gcm::new(key.into())
        .decrypt(
            Nonce::from_slice(&s.nonce),
            Payload {
                msg: &s.ciphertext,
                aad: aad.as_bytes(),
            },
        )
        .map_err(|_| unavailable())?;
    String::from_utf8(data).map_err(|_| unavailable())
}

pub(crate) struct Keys {
    kms: Option<String>,
    local: Vec<Zeroizing<[u8; 32]>>,
}

impl Keys {
    pub(crate) fn read() -> std::result::Result<Self, ServerError> {
        Self::parse(|name| std::env::var(name).ok())
    }

    fn parse(get: impl Fn(&str) -> Option<String>) -> std::result::Result<Self, ServerError> {
        let value = |name| get(name).filter(|v| !v.trim().is_empty());
        let kms = value("GRAD_SECRETS_KMS_KEY_ID").map(|v| v.trim().to_owned());
        if kms.is_some() && !cfg!(feature = "kms") {
            return Err(ServerError::Configuration(
                "GRAD_SECRETS_KMS_KEY_ID requires a server built with the kms feature",
            ));
        }
        let current = value("GRAD_SECRETS_KEY");
        let old = value("GRAD_SECRETS_KEYS_OLD").unwrap_or_default();
        if current.is_none() && kms.is_none() && !old.is_empty() {
            return Err(ServerError::Configuration(
                "GRAD_SECRETS_KEYS_OLD requires a current local or KMS key",
            ));
        }
        let local = current
            .iter()
            .map(String::as_str)
            .chain(old.split(',').filter(|v| !v.trim().is_empty()))
            .map(|raw| {
                key(raw).map(Zeroizing::new).map_err(|_| {
                    ServerError::Configuration(
                        "Local encryption keys must be 32 bytes encoded as base64",
                    )
                })
            })
            .collect::<std::result::Result<_, _>>()?;
        Ok(Self { kms, local })
    }

    fn open_local(&self, ws: &str, name: &str, s: &Sealed) -> Result<String> {
        let key = self
            .local
            .iter()
            .find(|k| key_id(k) == s.key_id)
            .ok_or_else(unavailable)?;
        decrypt(ws, name, s, key)
    }

    pub(crate) fn start_rotation(self, store: grad_store::Store) -> Option<AbortOnDropHandle<()>> {
        #[cfg(feature = "kms")]
        if self.kms.is_some() {
            return Some(AbortOnDropHandle::new(tokio::spawn(kms::rotate(
                store, self,
            ))));
        }
        drop(store);
        None
    }
}

pub(super) async fn seal(ws: &str, id: &str, value: Option<&str>) -> Result<Option<Sealed>> {
    let Some(value) = value else { return Ok(None) };
    let keys = Keys::read().map_err(|_| unavailable())?;
    let name = format!("integration:{id}");
    #[cfg(feature = "kms")]
    if let Some(id) = &keys.kms {
        return kms::seal(kms::client().await?, id, ws, &name, value)
            .await
            .map(Some);
    }
    let key = keys.local.first().ok_or_else(unavailable)?;
    encrypt(ws, &name, value, key).map(Some)
}

pub(super) async fn open(ws: &str, b: &Binding) -> Result<Option<String>> {
    let (Some(s), Some(name)) = (&b.encrypted, &b.secret_name) else {
        return Ok(None);
    };
    let keys = Keys::read().map_err(|_| unavailable())?;
    if s.key_id.starts_with("kms:") {
        if keys.kms.is_none() {
            return Err(unavailable());
        }
        #[cfg(feature = "kms")]
        return kms::open(kms::client().await?, ws, name, s).await.map(Some);
        #[cfg(not(feature = "kms"))]
        return Err(unavailable());
    }
    keys.open_local(ws, name, s).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid_and_unsupported_configuration() {
        let read = |key: &str, val: &str| Keys::parse(|name| (name == key).then(|| val.into()));
        assert!(read("GRAD_SECRETS_KEY", "broken").is_err());
        assert!(read("GRAD_SECRETS_KEYS_OLD", &STANDARD.encode([7; 32])).is_err());
        assert_eq!(
            read("GRAD_SECRETS_KMS_KEY_ID", "alias/demo").is_ok(),
            cfg!(feature = "kms")
        );
        let keys = Keys::parse(|name| match name {
            "GRAD_SECRETS_KEY" => Some(STANDARD.encode([7; 32])),
            "GRAD_SECRETS_KEYS_OLD" => Some(STANDARD.encode([8; 32])),
            _ => None,
        })
        .unwrap();
        let old = encrypt("a", "x", "fixture", &[8; 32]).unwrap();
        assert_eq!(keys.open_local("a", "x", &old).unwrap(), "fixture");
    }

    #[test]
    fn binds_workspace_and_secret_name() {
        let key = [7; 32];
        let first = encrypt("a", "x", "fixture", &key).unwrap();
        let second = encrypt("a", "x", "fixture", &key).unwrap();
        assert_ne!(first.nonce, second.nonce);
        assert!(decrypt("b", "x", &first, &key).is_err());
        assert!(decrypt("a", "y", &first, &key).is_err());
        assert_eq!(decrypt("a", "x", &first, &key).unwrap(), "fixture");
    }
}
