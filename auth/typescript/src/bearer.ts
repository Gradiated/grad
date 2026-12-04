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
      reason:
        | "malformed_authorization"
        | "malformed_token"
        | "conflicting_credentials";
    };

/**
 * A request's headers: a fetch `Headers`, a Node-style record (any name
 * case; an array is a header sent several times), or a lookup returning
 * every value of a lower-case name.
 */
export type HeaderSource =
  | Headers
  | Record<string, string | readonly string[] | undefined>
  | ((name: string) => string | readonly string[] | null | undefined);

/** Whitespace, a control character or a comma (a joined repeated header) inside a token. */
/** ASCII space and controls, DEL and a comma: never part of a token (only ASCII counts). */
const NOT_TOKEN = /[\u0000-\u0020\u007f,]/;

/**
 * Classifies one token by its prefix and imposes nothing else: a `grad_` key
 * keeps whatever shape the caller requires of it.
 */
export const classifyToken = (token: string): ClassifiedToken => {
  if (token === "" || NOT_TOKEN.test(token)) {
    return { kind: "invalid", reason: "malformed_token" };
  }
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

/** Every value of a header (lower-case `name`), or undefined when absent. */
const valuesOf = (
  headers: HeaderSource,
  name: string,
): readonly string[] | undefined => {
  if (typeof headers === "function") {
    const value = headers(name);
    if (value === null || value === undefined) return undefined;
    return typeof value === "string" ? [value] : value;
  }
  if (typeof (headers as Headers).get === "function") {
    // Headers joins repeated values with ", ": a token never contains a comma
    // and a space, so a joined value is refused as malformed.
    const value = (headers as Headers).get(name);
    return value === null ? undefined : [value];
  }
  const found: string[] = [];
  let present = false;
  for (const [key, value] of Object.entries(
    headers as Record<string, string | readonly string[] | undefined>,
  )) {
    if (key.toLowerCase() !== name || value === undefined) continue;
    present = true;
    found.push(...(typeof value === "string" ? [value] : value));
  }

  return present ? found : undefined;
};

/** Visible ASCII, spaces and tabs only. */
const HEADER_TEXT = /^[\t\x20-\x7e]*$/;
const trimSpaces = (value: string): string =>
  value.replace(/^[ \t]+|[ \t]+$/g, "");
const BEARER = /^Bearer[ \t]+([^ \t]+)$/i;

/** One header's single value, trimmed; undefined when absent or blank; null when unreadable. */
const singleValue = (
  values: readonly string[] | undefined,
): string | undefined | null => {
  if (values === undefined) return undefined;
  if (values.length !== 1) return null;
  const value = values[0] as string;
  if (!HEADER_TEXT.test(value)) return null;
  const trimmed = trimSpaces(value);
  return trimmed === "" ? undefined : trimmed;
};

/**
 * The request's credential by the standard's precedence (docs/AUTH_TOKENS.md
 * §4 step 1; spec/fixtures/auth/README.md): `Authorization` first, and when
 * it is present (even empty, unrecognised or unreadable) nothing else is
 * read; otherwise `x-api-key` or the gateway's `x-gradiated-api-key`, which
 * must agree when both are sent.
 */
export const parseBearer = (headers: HeaderSource): Bearer => {
  const authorization = valuesOf(headers, "authorization");
  if (authorization !== undefined) {
    if (
      authorization.length !== 1 ||
      !HEADER_TEXT.test(authorization[0] as string)
    ) {
      return { kind: "invalid", reason: "malformed_authorization" };
    }
    const token = BEARER.exec(trimSpaces(authorization[0] as string))?.[1];
    if (!token) return { kind: "invalid", reason: "malformed_authorization" };
    return classifyToken(token);
  }
  const apiKey = singleValue(valuesOf(headers, "x-api-key"));
  const gatewayKey = singleValue(valuesOf(headers, "x-gradiated-api-key"));
  if (apiKey === null || gatewayKey === null) {
    return { kind: "invalid", reason: "malformed_authorization" };
  }
  if (
    apiKey !== undefined &&
    gatewayKey !== undefined &&
    apiKey !== gatewayKey
  ) {
    return { kind: "invalid", reason: "conflicting_credentials" };
  }
  const key = apiKey ?? gatewayKey;
  if (key === undefined) return { kind: "none" };

  return classifyToken(key);
};
