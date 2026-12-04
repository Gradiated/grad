# gradiated-auth

Gradiated access tokens for Rust services: classifying bearers, verifying `grada_` access tokens against the product API's JWKS, and redaction. It is the Rust twin of `@gradiated/auth`'s verifying half, with the same rules and the same test vectors. The standard is [`docs/AUTH_TOKENS.md`](https://github.com/Gradiated/gradiated/blob/main/docs/AUTH_TOKENS.md) in Gradiated/gradiated.

## Depending on it: internal, not published

The crate is internal (`publish = false`, version `0.0.0`). It isn't on crates.io. grad is public, so services depend on it with a git dependency pinned to a full grad commit, and no token is needed:

```toml
[dependencies]
gradiated-auth = { git = "https://github.com/Gradiated/grad", rev = "<full commit sha>", features = ["http"] }
```

`Cargo.lock` records the commit, so `cargo build --locked` (CI, Docker) is reproducible, and the git fetch needs no credentials. Move the pin by changing `rev`, then run `cargo update -p gradiated-auth`. Cargo finds the package by name inside the grad repository. Drop `features = ["http"]` to bring your own `JwksSource`.

Crypto (feature `verify`) uses `aws-lc-rs` only (`=1.18.0`, no default features); there is no `ring` or `openssl`. Other dependencies: `base64`, `serde`, `serde_json`, `tokio` (`sync`, `time`), `uuid`, and `reqwest` with the `http` feature. It builds with Rust 1.97+ (`rust-version`, the toolchain CI builds with) and `cargo --locked`.

User logins, refresh tokens and the config lock are the `grad` CLI's alone, and the SDKs take API keys only. This crate has no client side.

## Features

- `verify` (default): `Verifier`, `Jwks` and `parse`, which verify access tokens with `aws-lc-rs`.
- `http`: `HttpJwksSource`.
- Always: `classify_token`, `parse_bearer`, `redact_credentials`.

## Verifying

```rust
use std::sync::Arc;
use gradiated_auth::{Expected, HttpJwksSource, Jwks, Verifier, VerifyError};

// One key cache per process (feature `http` for HttpJwksSource, or your own JwksSource).
let jwks = Jwks::new(Arc::new(HttpJwksSource::new("http://api.gradiated.svc:3001/api/auth/jwks")?));
// The crate spawns nothing. A service must spawn run(): it fetches at start, refreshes every
// 10 min (30 s after a failure), and performs unknown-kid refetches so a cancelled request
// cancels nothing. If it ends, requests stop waiting for it.
tokio::spawn(jwks.clone().run(|result| if let Err(e) = result { warn!(code = e.diagnostic_code()) }));

let verifier = Verifier::new(
    jwks,
    Expected::new("https://api.gradiated.com", "https://api.gradiated.com/inference"),
);

match verifier.verify(bearer_token, now_unix_seconds).await {
    Ok(principal) => { /* subject, client_id, org, ws, scopes, act, jti, iat, exp */ }
    Err(VerifyError::KeysUnavailable) => { /* 503, retryable */ }
    Err(VerifyError::Invalid(reason)) => { /* 401 invalid_token; reason.as_str() */ }
}
```

### Finding the credential

- **`parse_bearer(authorization, x_api_key, x_gradiated_api_key)`** is the standard for new services and clients. It takes every value of each header as bytes:
  - `Authorization` first. When it is present, even empty, repeated or not ASCII, nothing else is read.
  - Otherwise `x-api-key` or `x-gradiated-api-key`, which must agree when both are sent.
  - A repeated header is malformed, and a blank one counts as absent.
- **It is not the gateway's `grad_` extraction.** That extraction:
  - reads all three headers, and refuses any two keys that differ (one in `Authorization` included);
  - accepts a header repeated with the same value;
  - refuses an empty `x-api-key`.

  Serving depends on that behaviour byte for byte. So the gateway keeps its own `extract_api_key` for `grad_` keys, and uses this crate only to pick out a `grada_` access token (or refuse a `gradr_` refresh token) before that path: `classify_token` on the `Authorization` bearer, or `parse_bearer`, and only for the kinds `Access` and `Refresh`. Routing `grad_` keys through `parse_bearer` would change how serving answers duplicated or conflicting headers.
- `classify_token(token)` is the prefix classifier alone (`grad_`, `grada_`, `gradr_`, unknown), with no `grad_` semantics.

### Verifying the token

- `Verifier::verify(token, now)` (Unix seconds; `verify_now(token)` uses the system clock) is async with no blocking I/O. Callers with their own key lookup use the two phases: `parse(token)?` gives an `UnverifiedToken` with a `kid()`, then `.verify(KeyLookup, &expected, now)`.
- `VerifyError::Invalid(Reason)` maps to 401. `Reason::as_str()` is the vectors' reason (`expired`, `aud`, `signature`, …). `KeysUnavailable` maps to 503: no set was ever fetched, the refetch for an unknown `kid` failed, or `run()` didn't answer within 30 s. `diagnostic_code()` is a bounded `&'static str`. `Display` and `Debug` never contain token text.
- `Principal { subject: User(Uuid) | Service(name), client_id, org, ws, scopes, act, jti, iat, exp }`. `client_id` is always present, because a token without one is refused. Membership, the route's policy (users, services, `act`) and its scope (`has_scope`) are the caller's.
- `Jwks::with_key_set(KeySet::parse(json)?)` and `Jwks::install` set keys directly; both are public. Time comes from `tokio::time`, so tests run on paused time.
- A refused document (empty, no usable key, a duplicate `kid`, over 256 KiB or 32 keys) keeps the last good set.
- `redact_credentials(text)` masks every token form for logs, in linear time. A text with no `grad` or `eyJ` is returned unchanged without allocating tables.

## Test vectors

`vectors/auth/*.json` sit beside the crate. Their format is in [`spec/fixtures/auth/README.md`](../../spec/fixtures/auth/README.md). The crate's tests check every vector, and that the copy matches `spec/fixtures/auth`.
