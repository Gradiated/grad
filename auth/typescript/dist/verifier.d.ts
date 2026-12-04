import { type AuthError } from "./errors.js";
import { type JwksCache } from "./jwks.js";
/** The required header `typ` of an access token (RFC 9068). */
export declare const ACCESS_TOKEN_TYP = "at+jwt";
/** The longest bearer accepted, in bytes: longer is refused before decoding. */
export declare const MAX_TOKEN_BYTES = 8192;
/** The deepest JSON nesting in a header or payload (the object itself is 1). */
export declare const MAX_JSON_DEPTH = 32;
/**
 * Who a valid access token speaks for (docs/AUTH_TOKENS.md §4). A user's
 * token names its workspace and organization; a service's names neither (a
 * service names the workspace per request). `act` marks a delegated token:
 * `sub` is the user, `act.sub` the service acting for them.
 */
export interface Principal {
    kind: "user" | "service";
    /** The user's UUID, or `service:<name>`. */
    sub: string;
    ws: string | null;
    org: string | null;
    scopes: string[];
    clientId: string;
    act: {
        sub: string;
    } | null;
    jti: string | null;
    /** Unix seconds. */
    iat: number;
    exp: number;
}
export interface VerifierOptions {
    /** `iss`, compared exactly (e.g. https://api.gradiated.com). */
    issuer: string;
    /** This service's resource URI: `aud` must be exactly it. */
    audience: string;
    /** The shared key cache, or a JWKS URL (one cache per verifier). */
    jwks: JwksCache | string;
    /** Milliseconds since the epoch (default `Date.now`). */
    now?: () => number;
    /** Tolerated clock skew in seconds (default 60). */
    skewSeconds?: number;
    /** The longest lifetime, `exp - iat`, in seconds (default 600). */
    maxLifetimeSeconds?: number;
}
export interface Verifier {
    /**
     * The principal of a bearer token (`grada_` + JWT, as presented). Throws
     * `AuthError`: `invalid_token` (401) with the reason, or
     * `keys_unavailable` (503).
     */
    verify(token: string): Promise<Principal>;
}
/**
 * One issuer and one audience (docs/AUTH_TOKENS.md §4 steps 2-5, and the
 * claim shapes of §4): ES256 only, `typ: at+jwt`, `iss` and `aud` exact,
 * `exp` and `iat` within the skew, `exp - iat` at most the lifetime. Route
 * policy (users, services, `act`), scopes and membership are the caller's.
 */
export declare const createVerifier: (options: VerifierOptions) => Verifier;
/** Whether the principal's scopes include `scope`. */
export declare const hasScope: (principal: Principal, scope: string) => boolean;
export type { AuthError };
