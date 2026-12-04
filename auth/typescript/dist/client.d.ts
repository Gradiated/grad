/** RFC 8693 token exchange. */
export declare const TOKEN_EXCHANGE_GRANT = "urn:ietf:params:oauth:grant-type:token-exchange";
export declare const ACCESS_TOKEN_TYPE = "urn:ietf:params:oauth:token-type:access_token";
/** RFC 8628 device authorization. */
export declare const DEVICE_CODE_GRANT = "urn:ietf:params:oauth:grant-type:device_code";
/** A service authenticated by its Kubernetes projected service-account token. */
export declare const KUBERNETES_ASSERTION_TYPE = "urn:gradiated:params:oauth:client-assertion-type:kubernetes-service-account";
/** A token endpoint's answer. `accessToken` is `grada_…`; `refreshToken` is `gradr_…` when issued. */
export interface TokenResponse {
    accessToken: string;
    refreshToken: string | null;
    /** Seconds. */
    expiresIn: number | null;
    scope: string | null;
}
/**
 * The token endpoint refused (`error` is the RFC 6749 code: invalid_grant,
 * invalid_client, invalid_scope, invalid_target, …) or failed
 * (`error` server_error or temporarily_unavailable, `status` its HTTP status,
 * 0 when unreachable). The message never contains a token.
 */
export declare class OAuthError extends Error {
    readonly name = "OAuthError";
    readonly error: string;
    readonly status: number;
    constructor(error: string, status: number, description?: string);
    /** Whether trying again later may succeed (the endpoint was down, not refusing). */
    get transient(): boolean;
}
/** Adds the client's identity (and proof) to a token request's form. */
export type ClientAuthentication = (form: URLSearchParams) => Promise<void>;
/** A public client (the CLI, the SDKs): `client_id` only. */
export declare const publicClient: (clientId: string) => ClientAuthentication;
/**
 * A confidential service authenticated by its Kubernetes projected
 * service-account token (audience: the token endpoint), re-read on every
 * request because the kubelet rotates it. No secret is stored.
 */
export declare const kubernetesServiceAccount: (clientId: string, tokenFile: string, read?: (path: string) => Promise<string>) => ClientAuthentication;
export interface TokenEndpointOptions {
    /** The product API's `/api/auth/oauth2/token`. */
    url: string;
    auth: ClientAuthentication;
    fetch?: typeof fetch;
    timeoutMs?: number;
}
/** One token endpoint and client: each call is one request, uncached. */
export interface TokenEndpoint {
    request(params: Record<string, string>): Promise<TokenResponse>;
    /** A service token with no user (client credentials). */
    clientCredentials(resource: string, scope: string): Promise<TokenResponse>;
    /** A delegated token for the user's access token (with or without `grada_`). */
    exchange(subjectToken: string, resource: string, scope: string): Promise<TokenResponse>;
    /** A new access token for `resource`, rotating the refresh token. */
    refresh(refreshToken: string, resource: string, scope?: string): Promise<TokenResponse>;
}
export declare const createTokenEndpoint: (options: TokenEndpointOptions) => TokenEndpoint;
/**
 * `value` with a redacting `util.inspect` (console.log, a debugger): tokens
 * never print. JSON.stringify is untouched, so stores still persist it.
 */
export declare const quiet: <T extends object>(value: T) => T;
/** The Unix second a token stops being reusable: `expires_in`, bounded by the JWT's `exp`. */
export declare const expiresAt: (response: TokenResponse, nowMs: number) => number;
/** An access token's `exp` (unverified: clients read it only to refresh early), or null. */
export declare const tokenExp: (accessToken: string) => number | null;
export interface ServiceTokensOptions {
    endpoint: TokenEndpoint;
    now?: () => number;
    /** Seconds before `exp` a token is replaced (default 60). */
    leewaySeconds?: number;
    /** Delegated tokens kept, least recently used first out (default 1000). */
    maxExchanged?: number;
}
/** A service's tokens, cached until shortly before they expire. */
export interface ServiceTokens {
    /** A client-credentials token (`grada_…`) for `resource` and `scope`. */
    token(resource: string, scope: string): Promise<string>;
    /** A delegated token (`grada_…`) for the user's access token. */
    exchange(subjectToken: string, resource: string, scope: string): Promise<string>;
}
/**
 * Caches a service's tokens per resource and scope (and per subject token
 * for exchanges) until `leewaySeconds` before they expire; concurrent
 * callers share one request. Failures are not cached.
 */
export declare const createServiceTokens: (options: ServiceTokensOptions) => ServiceTokens;
