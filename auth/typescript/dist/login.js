import { expiresAt, OAuthError, quiet } from "./client.js";
/** No usable login: the user runs `grad login` (again). */
export class LoginRequired extends Error {
    name = "LoginRequired";
    code = "login_required";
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
export const createLoginSession = (options) => {
    // Late-bound: a clock faked after creation (vi.useFakeTimers) still applies.
    const now = options.now ?? (() => Date.now());
    const leeway = options.leewaySeconds ?? 60;
    const memory = new Map();
    const inFlight = new Map();
    /** Tokens forgotten per resource: refused by a service, never reused. */
    const forgotten = new Map();
    /** A rotated login the store failed to save: used (and saved again) until it is saved. */
    let unsaved = null;
    const load = async () => unsaved ?? (await options.store.load());
    const usableFor = (resource) => (access) => access !== undefined &&
        access.expiresAt - leeway > now() / 1000 &&
        forgotten.get(resource) !== access.token;
    const required = () => new LoginRequired("Not signed in, or the session expired or was revoked: run `grad login`.");
    const refreshed = async (resource) => {
        const usable = usableFor(resource);
        const outside = await load();
        if (!outside)
            throw required();
        const stored = outside.access[resource];
        if (usable(stored)) {
            memory.set(resource, stored);
            return stored.token;
        }
        return options.store.lock(async () => {
            let login = await load();
            if (!login)
                throw required();
            const current = login.access[resource];
            if (usable(current)) {
                memory.set(resource, current);
                return current.token;
            }
            let response;
            try {
                response = await options.endpoint.refresh(login.refreshToken, resource);
            }
            catch (error) {
                if (!(error instanceof OAuthError) || error.error !== "invalid_grant") {
                    throw error;
                }
                const again = await load();
                if (!again || again.refreshToken === login.refreshToken) {
                    throw required();
                }
                login = again;
                const theirs = again.access[resource];
                if (usable(theirs)) {
                    memory.set(resource, theirs);
                    return theirs.token;
                }
                try {
                    response = await options.endpoint.refresh(again.refreshToken, resource);
                }
                catch (retryError) {
                    if (retryError instanceof OAuthError &&
                        retryError.error === "invalid_grant") {
                        throw required();
                    }
                    throw retryError;
                }
            }
            const access = {
                token: response.accessToken,
                expiresAt: expiresAt(response, now()),
            };
            const next = quiet({
                refreshToken: response.refreshToken ?? login.refreshToken,
                access: { ...login.access, [resource]: access },
            });
            try {
                await options.store.save(next);
                unsaved = null;
            }
            catch {
                // The refresh token is spent: keep its rotation in memory and save
                // it again with the next refresh, rather than lose the login.
                unsaved = next;
            }
            memory.set(resource, access);
            return access.token;
        });
    };
    return {
        accessToken: (resource) => {
            const cached = memory.get(resource);
            if (usableFor(resource)(cached))
                return Promise.resolve(cached.token);
            const pending = inFlight.get(resource);
            if (pending)
                return pending;
            const next = refreshed(resource).finally(() => inFlight.delete(resource));
            inFlight.set(resource, next);
            return next;
        },
        forget: (resource) => {
            const handed = memory.get(resource);
            memory.delete(resource);
            if (handed)
                forgotten.set(resource, handed.token);
        },
    };
};
