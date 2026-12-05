use std::sync::Arc;

use crate::jwks::Jwks;
use crate::token::{parse, Expected, Principal, VerifyError};

/// One issuer and one audience over the process's shared [`Jwks`].
#[derive(Clone, Debug)]
pub struct Verifier {
    jwks: Arc<Jwks>,
    expected: Expected,
}

impl Verifier {
    pub fn new(jwks: Arc<Jwks>, expected: Expected) -> Self {
        Self { jwks, expected }
    }

    pub fn expected(&self) -> &Expected {
        &self.expected
    }

    /// The principal of a bearer token (`grada_` + JWT, as presented) at
    /// `now` (Unix seconds). No blocking I/O: an unknown `kid` may wait for
    /// the shared, throttled refetch.
    pub async fn verify(&self, token: &str, now: i64) -> Result<Principal, VerifyError> {
        let unverified = parse(token)?;
        let keys = self.jwks.keys_for(unverified.kid()).await;
        let key = keys.lookup(unverified.kid());

        unverified.verify(key, &self.expected, now)
    }

    /// [`Verifier::verify`] at the system clock's current second.
    pub async fn verify_now(&self, token: &str) -> Result<Principal, VerifyError> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        self.verify(token, now).await
    }
}
