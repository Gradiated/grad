/**
 * Why a token was refused, in the order the checks run
 * (spec/fixtures/auth/README.md): the first failure is the reason.
 */
export type InvalidReason = "refresh_token" | "missing_prefix" | "malformed" | "alg" | "typ" | "kid" | "unknown_key" | "signature" | "iss" | "aud" | "claims" | "expired" | "not_yet_valid" | "lifetime" | "act";
/**
 * A refused token (`invalid_token`: answer 401) or a key set that could not
 * be fetched (`keys_unavailable`: answer 503, retryable). The message never
 * contains the token.
 */
export declare class AuthError extends Error {
    readonly name = "AuthError";
    readonly code: "invalid_token" | "keys_unavailable";
    readonly reason: InvalidReason | "keys_unavailable";
    constructor(code: "invalid_token" | "keys_unavailable", reason: InvalidReason | "keys_unavailable", message: string);
}
export declare const invalid: (reason: InvalidReason) => AuthError;
export declare const keysUnavailable: () => AuthError;
