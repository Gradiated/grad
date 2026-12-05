//! `grada_` access tokens (docs/AUTH_TOKENS.md §3-4): parsing and the checks,
//! in the order of spec/fixtures/auth/README.md. The first failure is the reason.

use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use serde_json::{Map, Value};
use uuid::Uuid;

use crate::bearer::{ACCESS_TOKEN_PREFIX, REFRESH_TOKEN_PREFIX};
use crate::jwks::KeyLookup;

/// The required header `typ` of an access token (RFC 9068).
pub const ACCESS_TOKEN_TYP: &str = "at+jwt";
/// The default tolerated clock skew, in seconds.
pub const DEFAULT_SKEW_SECONDS: i64 = 60;
/// The default longest lifetime, `exp - iat`, in seconds.
pub const DEFAULT_MAX_LIFETIME_SECONDS: i64 = 600;

/// The longest bearer accepted, in bytes: longer is refused before decoding.
pub const MAX_TOKEN_BYTES: usize = 8192;
/// The deepest JSON nesting in a header or payload (the object itself is 1).
pub const MAX_JSON_DEPTH: usize = 32;
/// Dates are whole seconds from 0 to 2^53 - 1.
const MAX_DATE: f64 = 9_007_199_254_740_991.0;

const SERVICE_PREFIX: &str = "service:";

/// Why a token was refused (the vectors' `reason`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Reason {
    RefreshToken,
    MissingPrefix,
    Malformed,
    Alg,
    Typ,
    Kid,
    UnknownKey,
    Signature,
    Iss,
    Aud,
    Claims,
    Expired,
    NotYetValid,
    Lifetime,
    Act,
}

impl Reason {
    /// The vectors' name, e.g. `expired`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RefreshToken => "refresh_token",
            Self::MissingPrefix => "missing_prefix",
            Self::Malformed => "malformed",
            Self::Alg => "alg",
            Self::Typ => "typ",
            Self::Kid => "kid",
            Self::UnknownKey => "unknown_key",
            Self::Signature => "signature",
            Self::Iss => "iss",
            Self::Aud => "aud",
            Self::Claims => "claims",
            Self::Expired => "expired",
            Self::NotYetValid => "not_yet_valid",
            Self::Lifetime => "lifetime",
            Self::Act => "act",
        }
    }
}

/// A refused token or unavailable keys. `Display` and `Debug` never contain
/// token text; every variant has a bounded diagnostic code.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VerifyError {
    /// Answer 401 `invalid_token`.
    Invalid(Reason),
    /// No key set was ever fetched, or the refetch for an unknown `kid`
    /// failed: answer 503, retryable.
    KeysUnavailable,
}

impl VerifyError {
    /// A bounded code for logs and metrics, e.g. `token_expired`.
    pub fn diagnostic_code(self) -> &'static str {
        match self {
            Self::KeysUnavailable => "token_keys_unavailable",
            Self::Invalid(reason) => match reason {
                Reason::RefreshToken => "token_refresh_token",
                Reason::MissingPrefix => "token_missing_prefix",
                Reason::Malformed => "token_malformed",
                Reason::Alg => "token_alg",
                Reason::Typ => "token_typ",
                Reason::Kid => "token_kid",
                Reason::UnknownKey => "token_unknown_key",
                Reason::Signature => "token_signature",
                Reason::Iss => "token_iss",
                Reason::Aud => "token_aud",
                Reason::Claims => "token_claims",
                Reason::Expired => "token_expired",
                Reason::NotYetValid => "token_not_yet_valid",
                Reason::Lifetime => "token_lifetime",
                Reason::Act => "token_act",
            },
        }
    }

    pub fn is_unavailable(self) -> bool {
        matches!(self, Self::KeysUnavailable)
    }
}

impl std::fmt::Display for VerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::KeysUnavailable => f.write_str("the signing keys are unavailable"),
            Self::Invalid(reason) => write!(f, "invalid access token: {}", reason.as_str()),
        }
    }
}

impl std::error::Error for VerifyError {}

fn invalid<T>(reason: Reason) -> Result<T, VerifyError> {
    Err(VerifyError::Invalid(reason))
}

/// Who a valid token speaks for.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Subject {
    /// A user, by UUID (`sub` is a bare UUID).
    User(Uuid),
    /// A service client, by name: `service:<name>`.
    Service(String),
}

impl Subject {
    /// The `sub` claim: the hyphenated UUID, or `service:<name>`.
    pub fn sub(&self) -> String {
        match self {
            Self::User(id) => id.hyphenated().to_string(),
            Self::Service(name) => format!("{SERVICE_PREFIX}{name}"),
        }
    }
}

/// A valid access token's principal. A user's names its workspace and
/// organization; a service's names neither. `act` (the acting service's
/// `service:<name>`) marks a delegated token. Route policy, scopes and
/// membership are the caller's.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Principal {
    pub subject: Subject,
    /// The OAuth client that obtained the token (always present).
    pub client_id: String,
    pub org: Option<Uuid>,
    pub ws: Option<Uuid>,
    pub scopes: Vec<String>,
    pub act: Option<String>,
    pub jti: Option<String>,
    /// Unix seconds.
    pub iat: i64,
    pub exp: i64,
}

impl Principal {
    pub fn has_scope(&self, scope: &str) -> bool {
        self.scopes.iter().any(|granted| granted == scope)
    }

    pub fn is_user(&self) -> bool {
        matches!(self.subject, Subject::User(_))
    }
}

/// What a token must match.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Expected {
    /// `iss`, exactly.
    pub issuer: String,
    /// This service's resource URI: `aud` must be exactly it.
    pub audience: String,
    pub skew_seconds: i64,
    pub max_lifetime_seconds: i64,
}

impl Expected {
    pub fn new(issuer: impl Into<String>, audience: impl Into<String>) -> Self {
        Self {
            issuer: issuer.into(),
            audience: audience.into(),
            skew_seconds: DEFAULT_SKEW_SECONDS,
            max_lifetime_seconds: DEFAULT_MAX_LIFETIME_SECONDS,
        }
    }
}

/// A token whose form and header passed (steps 1-6), not yet verified: look
/// its `kid` up, then [`UnverifiedToken::verify`].
pub struct UnverifiedToken<'a> {
    kid: String,
    signed: &'a str,
    claims: Map<String, Value>,
    signature: Vec<u8>,
}

impl std::fmt::Debug for UnverifiedToken<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnverifiedToken")
            .field("kid", &self.kid)
            .finish_non_exhaustive()
    }
}

/// Whether JSON nests (objects and arrays) deeper than `limit`.
fn too_deep(json: &[u8], limit: usize) -> bool {
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for &byte in json {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' | b'[' => {
                depth += 1;
                if depth > limit {
                    return true;
                }
            }
            b'}' | b']' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    false
}

/// A segment's JSON object: canonical base64url, valid UTF-8 without lone
/// surrogates or non-finite numbers (serde_json refuses both), nesting
/// within the limit.
fn object(segment: &str) -> Option<Map<String, Value>> {
    if segment.is_empty() {
        return None;
    }
    let bytes = URL_SAFE_NO_PAD.decode(segment).ok()?;
    if too_deep(&bytes, MAX_JSON_DEPTH) {
        return None;
    }
    match serde_json::from_slice(&bytes).ok()? {
        Value::Object(map) => Some(map),
        _ => None,
    }
}

/// Steps 1-6: the prefix, the form, `alg` exactly ES256, `typ` exactly
/// `at+jwt` and a `kid`. `token` is the bearer as presented (`grada_…`).
pub fn parse(token: &str) -> Result<UnverifiedToken<'_>, VerifyError> {
    if token.starts_with(REFRESH_TOKEN_PREFIX) {
        return invalid(Reason::RefreshToken);
    }
    let Some(jws) = token.strip_prefix(ACCESS_TOKEN_PREFIX) else {
        return invalid(Reason::MissingPrefix);
    };
    if token.len() > MAX_TOKEN_BYTES {
        return invalid(Reason::Malformed);
    }
    let mut parts = jws.split('.');
    let (Some(header), Some(payload), Some(signature), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return invalid(Reason::Malformed);
    };
    let (Some(head), Some(claims), Ok(signature)) = (
        object(header),
        object(payload),
        URL_SAFE_NO_PAD.decode(signature),
    ) else {
        return invalid(Reason::Malformed);
    };
    // No extension is understood, so any critical one is refused (RFC 7515 §4.1.11).
    if head.contains_key("crit") {
        return invalid(Reason::Malformed);
    }
    if head.get("alg").and_then(Value::as_str) != Some("ES256") {
        return invalid(Reason::Alg);
    }
    if head.get("typ").and_then(Value::as_str) != Some(ACCESS_TOKEN_TYP) {
        return invalid(Reason::Typ);
    }
    let Some(kid) = head
        .get("kid")
        .and_then(Value::as_str)
        .filter(|kid| !kid.is_empty())
    else {
        return invalid(Reason::Kid);
    };

    Ok(UnverifiedToken {
        kid: kid.to_owned(),
        signed: &jws[..header.len() + 1 + payload.len()],
        claims,
        signature,
    })
}

impl UnverifiedToken<'_> {
    pub fn kid(&self) -> &str {
        &self.kid
    }

    /// Steps 7-16 with the key the JWKS holds for this token's `kid`, at `now` (Unix seconds).
    pub fn verify(
        self,
        key: KeyLookup<'_>,
        expected: &Expected,
        now: i64,
    ) -> Result<Principal, VerifyError> {
        let key = match key {
            KeyLookup::Found(key) => key,
            KeyLookup::Unknown => return invalid(Reason::UnknownKey),
            KeyLookup::Unavailable => return Err(VerifyError::KeysUnavailable),
        };
        // ES256 signatures are the fixed 64-byte r || s (RFC 7518 §3.4).
        if self.signature.len() != 64
            || key
                .verify_sig(self.signed.as_bytes(), &self.signature)
                .is_err()
        {
            return invalid(Reason::Signature);
        }

        check_claims(&self.claims, expected, now)
    }
}

/// A whole number of seconds from 0 to 2^53 - 1 (`1.0` counts; `1.5` does not).
fn number(value: Option<&Value>) -> Option<f64> {
    value
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite() && n.fract() == 0.0 && (0.0..=MAX_DATE).contains(n))
}

/// A canonical UUID: 36 characters, lower-case, hyphenated.
fn uuid(value: &str) -> Option<Uuid> {
    let canonical = value.len() == 36
        && value.bytes().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => b == b'-',
            _ => b.is_ascii_digit() || (b'a'..=b'f').contains(&b),
        });
    canonical.then(|| Uuid::try_parse(value).ok()).flatten()
}

fn service_name(sub: &str) -> Option<&str> {
    let name = sub.strip_prefix(SERVICE_PREFIX)?;
    let mut bytes = name.bytes();
    let ok = bytes.next().is_some_and(|b| b.is_ascii_lowercase())
        && name.len() <= 63
        && bytes.all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');

    ok.then_some(name)
}

fn optional_string<'a>(
    claims: &'a Map<String, Value>,
    name: &str,
) -> Result<Option<&'a str>, VerifyError> {
    match claims.get(name) {
        None => Ok(None),
        Some(Value::String(value)) => Ok(Some(value)),
        Some(_) => invalid(Reason::Claims),
    }
}

fn check_claims(
    claims: &Map<String, Value>,
    expected: &Expected,
    now: i64,
) -> Result<Principal, VerifyError> {
    if claims.get("iss").and_then(Value::as_str) != Some(expected.issuer.as_str()) {
        return invalid(Reason::Iss);
    }
    let audience = match claims.get("aud") {
        Some(Value::String(aud)) => Some(aud.as_str()),
        Some(Value::Array(auds)) if auds.len() == 1 => auds[0].as_str(),
        _ => None,
    };
    if audience != Some(expected.audience.as_str()) {
        return invalid(Reason::Aud);
    }

    let (Some(exp), Some(iat)) = (number(claims.get("exp")), number(claims.get("iat"))) else {
        return invalid(Reason::Claims);
    };
    let nbf = match claims.get("nbf") {
        None => None,
        Some(value) => match number(Some(value)) {
            Some(nbf) => Some(nbf),
            None => return invalid(Reason::Claims),
        },
    };
    let now = now as f64;
    let skew = expected.skew_seconds as f64;
    if exp + skew <= now {
        return invalid(Reason::Expired);
    }
    if iat - skew > now || nbf.is_some_and(|nbf| nbf - skew > now) {
        return invalid(Reason::NotYetValid);
    }
    if exp <= iat || exp - iat > expected.max_lifetime_seconds as f64 {
        return invalid(Reason::Lifetime);
    }

    let Some(sub) = claims.get("sub").and_then(Value::as_str) else {
        return invalid(Reason::Claims);
    };
    let scope = optional_string(claims, "scope")?;
    // Every token names the client that obtained it (usage events need it).
    let Some(client_id) = claims
        .get("client_id")
        .and_then(Value::as_str)
        .filter(|c| !c.is_empty())
    else {
        return invalid(Reason::Claims);
    };
    let ws = claims.get("ws");
    let org = claims.get("org");
    let (subject, ws, org) = if let Some(user) = uuid(sub) {
        let ws = ws.and_then(Value::as_str).and_then(uuid);
        let org = org.and_then(Value::as_str).and_then(uuid);
        let (Some(ws), Some(org)) = (ws, org) else {
            return invalid(Reason::Claims);
        };
        (Subject::User(user), Some(ws), Some(org))
    } else if let Some(name) = service_name(sub) {
        // A service names the workspace per request.
        if ws.is_some() || org.is_some() {
            return invalid(Reason::Claims);
        }
        (Subject::Service(name.to_owned()), None, None)
    } else {
        return invalid(Reason::Claims);
    };

    let act = match claims.get("act") {
        None => None,
        Some(Value::Object(actor)) if matches!(subject, Subject::User(_)) => {
            match actor.get("sub").and_then(Value::as_str) {
                Some(sub) if service_name(sub).is_some() && !actor.contains_key("act") => {
                    Some(sub.to_owned())
                }
                _ => return invalid(Reason::Act),
            }
        }
        Some(_) => return invalid(Reason::Act),
    };

    Ok(Principal {
        subject,
        client_id: client_id.to_owned(),
        org,
        ws,
        scopes: scope
            .unwrap_or_default()
            .split(' ')
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect(),
        act,
        jti: claims.get("jti").and_then(Value::as_str).map(str::to_owned),
        iat: iat as i64,
        exp: exp as i64,
    })
}
