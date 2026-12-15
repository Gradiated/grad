//! Compatible with the self-hosted grad_secrets key ring. Bind each ciphertext
//! to its original workspace and secret name, including migrated shared keys.
use crate::error::{Problem, Result};
use aes_gcm::{
    aead::{Aead, Payload},
    Aes256Gcm, KeyInit, Nonce,
};
use axum::http::StatusCode;
use base64::{engine::general_purpose::STANDARD, Engine};
use grad_store::sources::{Binding, Sealed};
use sha2::{Digest, Sha256};

fn unavailable() -> Problem {
    Problem::new(StatusCode::SERVICE_UNAVAILABLE,"secrets_unavailable","Credential storage unavailable",
        "Configure GRAD_SECRETS_KEY with a base64-encoded 32-byte key and retain previous keys for rotation.")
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

pub(super) fn seal(ws: &str, id: &str, value: Option<&str>) -> Result<Option<Sealed>> {
    value
        .map(|v| {
            let key = key(&std::env::var("GRAD_SECRETS_KEY").map_err(|_| unavailable())?)?;
            encrypt(ws, &format!("integration:{id}"), v, &key)
        })
        .transpose()
}

pub(super) fn open(ws: &str, b: &Binding) -> Result<Option<String>> {
    let (Some(s), Some(name)) = (&b.encrypted, &b.secret_name) else {
        return Ok(None);
    };
    let current = std::env::var("GRAD_SECRETS_KEY").map_err(|_| unavailable())?;
    let old = std::env::var("GRAD_SECRETS_KEYS_OLD").unwrap_or_default();
    for raw in
        std::iter::once(current.as_str()).chain(old.split(',').filter(|s| !s.trim().is_empty()))
    {
        let k = key(raw)?;
        if key_id(&k) == s.key_id {
            return decrypt(ws, name, s, &k).map(Some);
        }
    }
    Err(unavailable())
}

#[cfg(test)]
mod tests {
    use super::*;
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
