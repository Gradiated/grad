import { type TokenEndpoint } from "./client.js";
/** One resource's access token in a stored login. */
export interface StoredAccess {
    token: string;
    /** Unix seconds. */
    expiresAt: number;
}
/** A user's login: the refresh token (rotated on every use) and the access token per resource. */
export interface StoredLogin {
    refreshToken: string;
    access: Readonly<Record<string, StoredAccess>>;
}
/**
 * Where a login lives (the CLI's config file, say). `lock` runs `fn` holding
 * the store's cross-process lock, so processes sharing the login don't spend
 * each other's refresh tokens; `load` inside it re-reads what another
 * process may have written. `save` must replace the login atomically
 * (write a temporary file, then rename it): `load` runs outside the lock too.
 */
export interface LoginStore {
    load(): Promise<StoredLogin | null>;
    save(login: StoredLogin): Promise<void>;
    lock<T>(fn: () => Promise<T>): Promise<T>;
}
/** No usable login: the user runs `grad login` (again). */
export declare class LoginRequired extends Error {
    readonly name = "LoginRequired";
    readonly code = "login_required";
}
export interface LoginSessionOptions {
    store: LoginStore;
    /** The token endpoint, as the login's public client. */
    endpoint: TokenEndpoint;
    now?: () => number;
    /** Seconds before `exp` an access token is refreshed (default 60). */
    leewaySeconds?: number;
}
/** Access tokens for a stored login, one per resource. */
export interface LoginSession {
    /** A valid access token (`grada_…`) for `resource`, refreshed when it is about to expire. */
    accessToken(resource: string): Promise<string>;
    /**
     * Drops the token last handed out for `resource` (after a 401, say): the
     * next call refreshes rather than reuse it, from memory or the store.
     */
    forget(resource: string): void;
}
/**
 * Per-resource access tokens over a stored login:
 *
 * - a cached token is used until `leewaySeconds` before it expires;
 * - otherwise the store is read: another process may have refreshed;
 * - otherwise, holding the store's lock, the store is read again and, if
 *   still needed, the refresh token is spent for this resource and the
 *   rotated one saved with the new access token;
 * - a refused refresh (`invalid_grant`) whose token another process rotated
 *   meanwhile (one that took no lock, within the server's 30 s reuse
 *   window) is retried once with the stored token; otherwise it is
 *   `LoginRequired`.
 */
export declare const createLoginSession: (options: LoginSessionOptions) => LoginSession;
