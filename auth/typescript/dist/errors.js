/**
 * A refused token (`invalid_token`: answer 401) or a key set that could not
 * be fetched (`keys_unavailable`: answer 503, retryable). The message never
 * contains the token.
 */
export class AuthError extends Error {
    name = "AuthError";
    code;
    reason;
    constructor(code, reason, message) {
        super(message);
        this.code = code;
        this.reason = reason;
    }
}
export const invalid = (reason) => new AuthError("invalid_token", reason, `invalid access token: ${reason}`);
export const keysUnavailable = () => new AuthError("keys_unavailable", "keys_unavailable", "the signing keys could not be fetched; retry shortly");
