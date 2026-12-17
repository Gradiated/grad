//! Compatibility for pre-access-token logins and service callers during rollout.
use super::{unauthorized, Cloud, Problem, Result};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use gradiated_auth::KeyLookup;
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
pub(super) struct Claims {
    pub sub: String,
    pub ws: String,
    pub org: Option<String>,
    pub role: Option<String>,
    pub scopes: Option<Vec<String>>,
    iss: String,
    aud: Value,
    iat: i64,
    exp: i64,
}

impl Cloud {
    pub(super) async fn legacy(&self, token: &str) -> Result<Claims> {
        let (signed, encoded) = token.rsplit_once('.').ok_or_else(unauthorized)?;
        let (header, payload) = signed.split_once('.').ok_or_else(unauthorized)?;
        let decode = |s: &str| URL_SAFE_NO_PAD.decode(s).map_err(|_| unauthorized());
        let meta: Value = serde_json::from_slice(&decode(header)?).map_err(|_| unauthorized())?;
        if meta["alg"] != "ES256" || meta.get("crit").is_some() || meta["typ"] == "at+jwt" {
            return Err(unauthorized());
        }
        let kid = meta["kid"].as_str().ok_or_else(unauthorized)?;
        let keys = self.keys.keys_for(kid).await;
        let key = match keys.lookup(kid) {
            KeyLookup::Found(key) => key,
            KeyLookup::Unknown => return Err(unauthorized()),
            KeyLookup::Unavailable => return Err(Problem::unavailable()),
        };
        let signature = decode(encoded)?;
        if signature.len() != 64 || key.verify_sig(signed.as_bytes(), &signature).is_err() {
            return Err(unauthorized());
        }
        let claims: Claims =
            serde_json::from_slice(&decode(payload)?).map_err(|_| unauthorized())?;
        let now = time::OffsetDateTime::now_utc().unix_timestamp();
        if claims.iss != self.verifier.expected().issuer
            || !(claims.aud == "training" || claims.aud == serde_json::json!(["training"]))
            || claims.exp <= now - 60
            || claims.iat > now + 60
            || claims.exp <= claims.iat
            || claims.exp.saturating_sub(claims.iat) > 600
            || !(1..=64).contains(&claims.ws.len())
            || !claims
                .ws
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            return Err(unauthorized());
        }
        Ok(claims)
    }
}
