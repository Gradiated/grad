/** The access-token prefix: `grada_` + a compact JWT. */
export const ACCESS_TOKEN_PREFIX = "grada_";
/** The refresh-token prefix. Refresh tokens go only to the token endpoint, never as a bearer. */
export const REFRESH_TOKEN_PREFIX = "gradr_";
/** The API-key prefix. Keys are opaque and unchanged by the token standard. */
export const API_KEY_PREFIX = "grad_";

/** What a token is, by its prefix. */
export type TokenKind = "api_key" | "access" | "refresh" | "unknown";

/**
 * A classified token. `secret` is what the service checks: the JWT without
 * `grada_` for an access token, otherwise the whole token as presented
 * (an API key is hashed with its prefix).
 */
export type ClassifiedToken =
  | { kind: TokenKind; secret: string }
  | { kind: "invalid"; reason: "malformed_token" };

/** The credential of a request (spec/fixtures/auth/bearer.json). */
export type Bearer =
  | { kind: TokenKind; secret: string }
  | { kind: "none" }
  | {
      kind: "invalid";
      reason: "malformed_authorization" | "malformed_token";
    };

/**
 * A request's headers: a fetch `Headers`, a Node-style record (any name
 * case; arrays take their first value), or a lookup by lower-case name.
 */
export type HeaderSource =
  | Headers
  | Record<string, string | readonly string[] | undefined>
  | ((name: string) => string | null | undefined);

/**
 * Classifies one token by its prefix and imposes nothing else: a `grad_`
 * key keeps whatever shape the caller requires of it.
 */
export const classifyToken = (token: string): ClassifiedToken => {
  if (token.startsWith(ACCESS_TOKEN_PREFIX)) {
    const jwt = token.slice(ACCESS_TOKEN_PREFIX.length);
    return jwt
      ? { kind: "access", secret: jwt }
      : { kind: "invalid", reason: "malformed_token" };
  }
  if (token.startsWith(REFRESH_TOKEN_PREFIX)) {
    return token.length > REFRESH_TOKEN_PREFIX.length
      ? { kind: "refresh", secret: token }
      : { kind: "invalid", reason: "malformed_token" };
  }
  if (token.startsWith(API_KEY_PREFIX))
    return { kind: "api_key", secret: token };

  return { kind: "unknown", secret: token };
};

const headerOf = (headers: HeaderSource, name: string): string | undefined => {
  if (typeof headers === "function") return headers(name) ?? undefined;
  if (typeof (headers as Headers).get === "function") {
    return (headers as Headers).get(name) ?? undefined;
  }
  for (const [key, value] of Object.entries(
    headers as Record<string, string | readonly string[] | undefined>,
  )) {
    if (key.toLowerCase() !== name) continue;
    const first = Array.isArray(value) ? value[0] : value;
    if (typeof first === "string") return first;
  }

  return undefined;
};

const BEARER = /^Bearer[ \t]+(\S+)$/i;

/**
 * The request's credential, by the standard's precedence (docs/AUTH_TOKENS.md
 * §4 step 1): `Authorization` first, and when it is present (even empty or
 * unrecognised) `x-api-key` is ignored; otherwise a non-blank `x-api-key`.
 */
export const parseBearer = (headers: HeaderSource): Bearer => {
  const authorization = headerOf(headers, "authorization");
  if (authorization !== undefined) {
    const token = BEARER.exec(authorization.trim())?.[1];
    if (!token) return { kind: "invalid", reason: "malformed_authorization" };
    return classifyToken(token);
  }
  const apiKey = headerOf(headers, "x-api-key")?.trim();
  if (!apiKey) return { kind: "none" };

  return classifyToken(apiKey);
};
