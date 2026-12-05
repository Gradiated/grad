//! Finding the credential in a request (spec/fixtures/auth/bearer.json).

/// The access-token prefix: `grada_` + a compact JWT.
pub const ACCESS_TOKEN_PREFIX: &str = "grada_";
/// The refresh-token prefix. Refresh tokens go only to the token endpoint, never as a bearer.
pub const REFRESH_TOKEN_PREFIX: &str = "gradr_";
/// The API-key prefix. Keys are opaque and unchanged by the token standard.
pub const API_KEY_PREFIX: &str = "grad_";

/// What a token is, by its prefix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TokenKind {
    /// `grad_…`: an API key.
    ApiKey,
    /// `grada_…`: an access token.
    Access,
    /// `gradr_…`: a refresh token; a service answers 401 `invalid_token` before any lookup.
    Refresh,
    /// Anything else: the standard answers 401; a service may have credentials of its own.
    Unknown,
}

impl TokenKind {
    /// The vectors' name for the kind.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ApiKey => "api_key",
            Self::Access => "access",
            Self::Refresh => "refresh",
            Self::Unknown => "unknown",
        }
    }
}

/// A classified token. `secret` is what the service checks: the JWT without
/// `grada_` for an access token, otherwise the whole token as presented.
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct Classified<'a> {
    pub kind: TokenKind,
    pub secret: &'a str,
}

impl std::fmt::Debug for Classified<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Classified")
            .field("kind", &self.kind)
            .field("secret", &"[REDACTED]")
            .finish()
    }
}

/// Why a request's credential can't be read.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BearerError {
    /// `Authorization` is present but not `Bearer <one token>`.
    MalformedAuthorization,
    /// `grada_` or `gradr_` with nothing after it, or whitespace inside a token.
    MalformedToken,
    /// `x-api-key` and `x-gradiated-api-key` with different values.
    ConflictingCredentials,
}

impl BearerError {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MalformedAuthorization => "malformed_authorization",
            Self::MalformedToken => "malformed_token",
            Self::ConflictingCredentials => "conflicting_credentials",
        }
    }
}

impl std::fmt::Display for BearerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::error::Error for BearerError {}

/// A request's credential.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Bearer<'a> {
    Token(Classified<'a>),
    None,
    Invalid(BearerError),
}

/// Classifies one token by its prefix and imposes nothing else: a `grad_` key
/// keeps whatever shape the caller requires of it. A token with whitespace
/// or a control character in it is malformed.
pub fn classify_token(token: &str) -> Result<Classified<'_>, BearerError> {
    if token.is_empty() || token.bytes().any(|b| b <= b' ' || b == 0x7f || b == b',') {
        return Err(BearerError::MalformedToken);
    }
    if let Some(jwt) = token.strip_prefix(ACCESS_TOKEN_PREFIX) {
        if jwt.is_empty() {
            return Err(BearerError::MalformedToken);
        }
        return Ok(Classified {
            kind: TokenKind::Access,
            secret: jwt,
        });
    }
    if token.starts_with(REFRESH_TOKEN_PREFIX) {
        if token.len() == REFRESH_TOKEN_PREFIX.len() {
            return Err(BearerError::MalformedToken);
        }
        return Ok(Classified {
            kind: TokenKind::Refresh,
            secret: token,
        });
    }
    let kind = if token.starts_with(API_KEY_PREFIX) {
        TokenKind::ApiKey
    } else {
        TokenKind::Unknown
    };

    Ok(Classified {
        kind,
        secret: token,
    })
}

/// Visible ASCII, spaces and tabs only, as text; None otherwise.
fn header_text(value: &[u8]) -> Option<&str> {
    value
        .iter()
        .all(|&b| b == b'\t' || (0x20..=0x7e).contains(&b))
        .then(|| std::str::from_utf8(value).ok())
        .flatten()
}

fn trim_spaces(value: &str) -> &str {
    value.trim_matches([' ', '\t'])
}

/// One header's single value, trimmed: `Ok(None)` when absent or blank,
/// `Err` when sent several times or unreadable.
fn single_value<'a>(values: &[&'a [u8]]) -> Result<Option<&'a str>, BearerError> {
    match values {
        [] => Ok(None),
        [value] => {
            let text = header_text(value).ok_or(BearerError::MalformedAuthorization)?;
            let trimmed = trim_spaces(text);
            Ok((!trimmed.is_empty()).then_some(trimmed))
        }
        _ => Err(BearerError::MalformedAuthorization),
    }
}

/// The request's credential by the standard's precedence (docs/AUTH_TOKENS.md
/// §4 step 1; spec/fixtures/auth/README.md). Pass every value each header
/// arrived with, as bytes (an empty slice when it is absent):
///
/// - `Authorization` first: when present (even empty, unrecognised or not
///   ASCII) nothing else is read; several values are malformed;
/// - otherwise `x-api-key` or the gateway's `x-gradiated-api-key`, which
///   must agree when both are sent.
pub fn parse_bearer<'a>(
    authorization: &[&'a [u8]],
    x_api_key: &[&'a [u8]],
    x_gradiated_api_key: &[&'a [u8]],
) -> Bearer<'a> {
    let result = if !authorization.is_empty() {
        match authorization {
            [value] => match header_text(value).and_then(|text| bearer_token(trim_spaces(text))) {
                Some(token) => classify_token(token),
                None => Err(BearerError::MalformedAuthorization),
            },
            _ => Err(BearerError::MalformedAuthorization),
        }
    } else {
        match (single_value(x_api_key), single_value(x_gradiated_api_key)) {
            (Err(error), _) | (_, Err(error)) => Err(error),
            (Ok(Some(a)), Ok(Some(b))) if a != b => Err(BearerError::ConflictingCredentials),
            (Ok(Some(key)), _) | (Ok(None), Ok(Some(key))) => classify_token(key),
            (Ok(None), Ok(None)) => return Bearer::None,
        }
    };

    match result {
        Ok(classified) => Bearer::Token(classified),
        Err(error) => Bearer::Invalid(error),
    }
}

/// `Bearer <token>`: a case-insensitive scheme, spaces or tabs, one token.
fn bearer_token(value: &str) -> Option<&str> {
    let scheme = value.get(..6)?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let rest = &value[6..];
    if !rest.starts_with([' ', '\t']) {
        return None;
    }
    let token = rest.trim_start_matches([' ', '\t']);
    if token.is_empty() || token.contains([' ', '\t']) {
        return None;
    }

    Some(token)
}
