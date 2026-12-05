//! Gradiated access tokens (docs/AUTH_TOKENS.md in Gradiated/gradiated), the
//! Rust twin of `@gradiated/auth`:
//!
//! - [`classify_token`] / [`parse_bearer`]: a token's kind by prefix, and the
//!   request's credential with the standard's precedence;
//! - [`Verifier`] over a shared [`Jwks`]: a `grada_` token to a [`Principal`],
//!   or a [`VerifyError`] (`Invalid(reason)`: 401 `invalid_token`;
//!   `KeysUnavailable`: 503). Two-phase for callers that hold their own
//!   key lookup: [`parse`] then [`UnverifiedToken::verify`];
//! - [`redact_credentials`] for logs.
//!
//! Membership, route policy and scopes stay with each service. The test
//! vectors every implementation passes are in `vectors/auth/`, checked
//! against `spec/fixtures/auth/`. Internal: never published; services use a
//! git dependency pinned to a grad commit. User logins and refresh tokens
//! are the `grad` CLI's alone.

pub mod bearer;
#[cfg(feature = "verify")]
pub mod jwks;
mod redact;
#[cfg(feature = "verify")]
pub mod token;
#[cfg(feature = "verify")]
mod verifier;

pub use bearer::{
    classify_token, parse_bearer, Bearer, BearerError, Classified, TokenKind, ACCESS_TOKEN_PREFIX,
    API_KEY_PREFIX, REFRESH_TOKEN_PREFIX,
};
#[cfg(feature = "http")]
pub use jwks::HttpJwksSource;
#[cfg(feature = "verify")]
pub use jwks::{Jwks, JwksError, JwksSource, KeyLookup, KeySet};
pub use redact::redact_credentials;
#[cfg(feature = "verify")]
pub use token::{
    parse, Expected, Principal, Reason, Subject, UnverifiedToken, VerifyError, ACCESS_TOKEN_TYP,
};
#[cfg(feature = "verify")]
pub use verifier::Verifier;

/// A boxed future, `Send`.
pub type BoxFuture<'a, T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send + 'a>>;
