/** The access-token prefix: `grada_` + a compact JWT. */
export declare const ACCESS_TOKEN_PREFIX = "grada_";
/** The refresh-token prefix. Refresh tokens go only to the token endpoint, never as a bearer. */
export declare const REFRESH_TOKEN_PREFIX = "gradr_";
/** The API-key prefix. Keys are opaque and unchanged by the token standard. */
export declare const API_KEY_PREFIX = "grad_";
/** What a token is, by its prefix. */
export type TokenKind = "api_key" | "access" | "refresh" | "unknown";
/**
 * A classified token. `secret` is what the service checks: the JWT without
 * `grada_` for an access token, otherwise the whole token as presented
 * (an API key is hashed with its prefix).
 */
export type ClassifiedToken = {
    kind: TokenKind;
    secret: string;
} | {
    kind: "invalid";
    reason: "malformed_token";
};
/** The credential of a request (spec/fixtures/auth/bearer.json). */
export type Bearer = {
    kind: TokenKind;
    secret: string;
} | {
    kind: "none";
} | {
    kind: "invalid";
    reason: "malformed_authorization" | "malformed_token" | "conflicting_credentials";
};
/**
 * A request's headers: a fetch `Headers`, a Node-style record (any name
 * case; an array is a header sent several times), or a lookup returning
 * every value of a lower-case name.
 */
export type HeaderSource = Headers | Record<string, string | readonly string[] | undefined> | ((name: string) => string | readonly string[] | null | undefined);
/**
 * Classifies one token by its prefix and imposes nothing else: a `grad_` key
 * keeps whatever shape the caller requires of it.
 */
export declare const classifyToken: (token: string) => ClassifiedToken;
/**
 * The request's credential by the standard's precedence (docs/AUTH_TOKENS.md
 * §4 step 1; spec/fixtures/auth/README.md): `Authorization` first, and when
 * it is present (even empty, unrecognised or unreadable) nothing else is
 * read; otherwise `x-api-key` or the gateway's `x-gradiated-api-key`, which
 * must agree when both are sent.
 */
export declare const parseBearer: (headers: HeaderSource) => Bearer;
