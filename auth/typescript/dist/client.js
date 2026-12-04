import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { ACCESS_TOKEN_PREFIX } from "./bearer.js";
/** RFC 8693 token exchange. */
export const TOKEN_EXCHANGE_GRANT = "urn:ietf:params:oauth:grant-type:token-exchange";
export const ACCESS_TOKEN_TYPE = "urn:ietf:params:oauth:token-type:access_token";
/** RFC 8628 device authorization. */
export const DEVICE_CODE_GRANT = "urn:ietf:params:oauth:grant-type:device_code";
/** A service authenticated by its Kubernetes projected service-account token. */
export const KUBERNETES_ASSERTION_TYPE = "urn:gradiated:params:oauth:client-assertion-type:kubernetes-service-account";
/**
 * The token endpoint refused (`error` is the RFC 6749 code: invalid_grant,
 * invalid_client, invalid_scope, invalid_target, …) or failed
 * (`error` server_error or temporarily_unavailable, `status` its HTTP status,
 * 0 when unreachable). The message never contains a token.
 */
export class OAuthError extends Error {
    name = "OAuthError";
    error;
    status;
    constructor(error, status, description) {
        super(`token endpoint: ${error}${description ? ` (${description.slice(0, 200)})` : ""}`);
        this.error = error;
        this.status = status;
    }
    /** Whether trying again later may succeed (the endpoint was down, not refusing). */
    get transient() {
        return (this.status === 0 ||
            this.status >= 500 ||
            this.error === "temporarily_unavailable");
    }
}
/** A public client (the CLI, the SDKs): `client_id` only. */
export const publicClient = (clientId) => async (form) => {
    form.set("client_id", clientId);
};
/**
 * A confidential service authenticated by its Kubernetes projected
 * service-account token (audience: the token endpoint), re-read on every
 * request because the kubelet rotates it. No secret is stored.
 */
export const kubernetesServiceAccount = (clientId, tokenFile, read = (path) => readFile(path, "utf8")) => async (form) => {
    const assertion = (await read(tokenFile)).trim();
    if (!assertion) {
        throw new OAuthError("invalid_client", 0, "empty service-account token");
    }
    form.set("client_id", clientId);
    form.set("client_assertion_type", KUBERNETES_ASSERTION_TYPE);
    form.set("client_assertion", assertion);
};
export const createTokenEndpoint = (options) => {
    const fetchFn = options.fetch ?? globalThis.fetch;
    const request = async (params) => {
        const form = new URLSearchParams(params);
        await options.auth(form);
        let res;
        try {
            res = await fetchFn(options.url, {
                method: "POST",
                headers: {
                    Accept: "application/json",
                    "Content-Type": "application/x-www-form-urlencoded",
                },
                body: form.toString(),
                redirect: "error",
                signal: AbortSignal.timeout(options.timeoutMs ?? 30_000),
            });
        }
        catch {
            throw new OAuthError("temporarily_unavailable", 0, "unreachable");
        }
        const body = (await res.json().catch(() => ({})));
        if (!res.ok) {
            throw new OAuthError(typeof body.error === "string"
                ? body.error
                : res.status >= 500
                    ? "server_error"
                    : "invalid_request", res.status, typeof body.error_description === "string"
                ? body.error_description
                : undefined);
        }
        const accessToken = body.access_token;
        if (typeof accessToken !== "string" ||
            !accessToken.startsWith(ACCESS_TOKEN_PREFIX)) {
            throw new OAuthError("server_error", res.status, "no grada_ access token");
        }
        return quiet({
            accessToken,
            refreshToken: typeof body.refresh_token === "string" ? body.refresh_token : null,
            expiresIn: typeof body.expires_in === "number" && body.expires_in > 0
                ? body.expires_in
                : null,
            scope: typeof body.scope === "string" ? body.scope : null,
        });
    };
    return {
        request,
        clientCredentials: (resource, scope) => request({ grant_type: "client_credentials", resource, scope }),
        exchange: (subjectToken, resource, scope) => request({
            grant_type: TOKEN_EXCHANGE_GRANT,
            subject_token: subjectToken.startsWith(ACCESS_TOKEN_PREFIX)
                ? subjectToken.slice(ACCESS_TOKEN_PREFIX.length)
                : subjectToken,
            subject_token_type: ACCESS_TOKEN_TYPE,
            resource,
            scope,
        }),
        refresh: (refreshToken, resource, scope) => request({
            grant_type: "refresh_token",
            refresh_token: refreshToken,
            resource,
            ...(scope ? { scope } : {}),
        }),
    };
};
const INSPECT = Symbol.for("nodejs.util.inspect.custom");
/**
 * `value` with a redacting `util.inspect` (console.log, a debugger): tokens
 * never print. JSON.stringify is untouched, so stores still persist it.
 */
export const quiet = (value) => {
    Object.defineProperty(value, INSPECT, {
        enumerable: false,
        value: () => Object.fromEntries(Object.entries(value).map(([k, v]) => [
            k,
            /token/i.test(k) && typeof v === "string"
                ? "[REDACTED]"
                : k === "access" && v && typeof v === "object"
                    ? Object.keys(v)
                    : v,
        ])),
    });
    return value;
};
/** The Unix second a token stops being reusable: `expires_in`, bounded by the JWT's `exp`. */
export const expiresAt = (response, nowMs) => {
    const fromResponse = response.expiresIn !== null
        ? Math.floor(nowMs / 1000) + response.expiresIn
        : Number.POSITIVE_INFINITY;
    const fromJwt = tokenExp(response.accessToken) ?? Number.POSITIVE_INFINITY;
    const end = Math.min(fromResponse, fromJwt);
    return Number.isFinite(end) ? end : Math.floor(nowMs / 1000);
};
/** An access token's `exp` (unverified: clients read it only to refresh early), or null. */
export const tokenExp = (accessToken) => {
    const payload = accessToken
        .slice(accessToken.startsWith(ACCESS_TOKEN_PREFIX)
        ? ACCESS_TOKEN_PREFIX.length
        : 0)
        .split(".")[1];
    try {
        const exp = JSON.parse(Buffer.from(payload ?? "", "base64url").toString()).exp;
        return typeof exp === "number" ? exp : null;
    }
    catch {
        return null;
    }
};
/**
 * Caches a service's tokens per resource and scope (and per subject token
 * for exchanges) until `leewaySeconds` before they expire; concurrent
 * callers share one request. Failures are not cached.
 */
export const createServiceTokens = (options) => {
    // Late-bound: a clock faked after creation (vi.useFakeTimers) still applies.
    const now = options.now ?? (() => Date.now());
    const leeway = options.leewaySeconds ?? 60;
    const maxExchanged = options.maxExchanged ?? 1_000;
    const cache = new Map();
    const inFlight = new Map();
    const cached = (key, fetchToken) => {
        const hit = cache.get(key);
        if (hit && hit.until > now() / 1000) {
            cache.delete(key);
            cache.set(key, hit);
            return Promise.resolve(hit.token);
        }
        const pending = inFlight.get(key);
        if (pending)
            return pending;
        const next = fetchToken()
            .then((response) => {
            const until = expiresAt(response, now()) - leeway;
            if (until > now() / 1000) {
                cache.delete(key);
                cache.set(key, { token: response.accessToken, until });
                while (cache.size > maxExchanged) {
                    const oldest = cache.keys().next().value;
                    if (oldest === undefined)
                        break;
                    cache.delete(oldest);
                }
            }
            return response.accessToken;
        })
            .finally(() => inFlight.delete(key));
        inFlight.set(key, next);
        return next;
    };
    return {
        token: (resource, scope) => cached(`cc ${resource} ${scope}`, () => options.endpoint.clientCredentials(resource, scope)),
        exchange: (subjectToken, resource, scope) => {
            const subject = subjectToken.startsWith(ACCESS_TOKEN_PREFIX)
                ? subjectToken.slice(ACCESS_TOKEN_PREFIX.length)
                : subjectToken;
            const digest = createHash("sha256").update(subject).digest("hex");
            return cached(`tx ${digest} ${resource} ${scope}`, () => options.endpoint.exchange(subject, resource, scope));
        },
    };
};
