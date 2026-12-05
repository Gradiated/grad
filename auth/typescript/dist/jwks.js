import { createPublicKey } from "node:crypto";
import { keysUnavailable } from "./errors.js";
/** The largest JWKS document accepted, in bytes. */
export const MAX_JWKS_BYTES = 256 * 1024;
const MAX_KEYS = 32;
/** Why a JWKS document was refused whole (spec/fixtures/auth/jwks.json `documents`). */
export class JwksError extends Error {
    name = "JwksError";
    code;
    constructor(code) {
        super(`JWKS: ${code}`);
        this.code = code;
    }
}
/**
 * The usable P-256 signing keys of a document, by `kid`; throws `JwksError`
 * for a document refused whole. A key is usable when its `kid` is a
 * non-empty string, `kty` EC, `crv` P-256, `alg` absent or exactly ES256,
 * `use` absent or exactly sig, it has no `d`, and its point is on the curve.
 */
export const parseJwks = (jwks) => {
    const list = jwks?.keys;
    if (!jwks || typeof jwks !== "object" || !Array.isArray(list)) {
        throw new JwksError("malformed");
    }
    if (list.length > MAX_KEYS)
        throw new JwksError("too_large");
    const keys = new Map();
    const kids = new Set();
    for (const jwk of list) {
        if (!jwk || typeof jwk !== "object")
            continue;
        const { kid } = jwk;
        if (typeof kid !== "string" || kid === "")
            continue;
        // Two keys with one kid make the document ambiguous, whatever their type.
        if (kids.has(kid))
            throw new JwksError("duplicate_kid");
        kids.add(kid);
        if (jwk.kty !== "EC" || jwk.crv !== "P-256" || "d" in jwk)
            continue;
        if (jwk.alg !== undefined && jwk.alg !== "ES256")
            continue;
        if (jwk.use !== undefined && jwk.use !== "sig")
            continue;
        // 32 bytes in canonical base64url (no set trailing bits), as Rust reads them.
        const coordinate = (value) => typeof value === "string" &&
            /^[A-Za-z0-9_-]{43}$/.test(value) &&
            Buffer.from(value, "base64url").toString("base64url") === value;
        if (!coordinate(jwk.x) || !coordinate(jwk.y))
            continue;
        try {
            keys.set(kid, createPublicKey({
                key: { kty: "EC", crv: "P-256", x: jwk.x, y: jwk.y },
                format: "jwk",
            }));
        }
        catch {
            continue; // Not on the curve.
        }
    }
    if (keys.size === 0)
        throw new JwksError("no_signing_key");
    return keys;
};
/** The JWKS body, read up to the cap. */
const readCapped = async (res) => {
    const declared = Number(res.headers.get("content-length"));
    if (Number.isFinite(declared) && declared > MAX_JWKS_BYTES) {
        throw new JwksError("too_large");
    }
    const reader = res.body?.getReader();
    if (!reader)
        throw new JwksError("malformed");
    const chunks = [];
    let size = 0;
    for (;;) {
        const { done, value } = await reader.read();
        if (done)
            break;
        size += value.byteLength;
        if (size > MAX_JWKS_BYTES) {
            await reader.cancel().catch(() => undefined);
            throw new JwksError("too_large");
        }
        chunks.push(value);
    }
    try {
        return JSON.parse(Buffer.concat(chunks).toString("utf8"));
    }
    catch {
        throw new JwksError("malformed");
    }
};
export const createJwksCache = (options) => {
    // Late-bound: a clock faked after creation (vi.useFakeTimers) still applies.
    const now = options.now ?? (() => Date.now());
    const refreshMs = options.refreshMs ?? 600_000;
    const retryMs = options.retryMs ?? 30_000;
    const fetchFn = options.fetch ?? globalThis.fetch;
    const source = options.source ??
        (async () => {
            if (!options.url)
                throw new JwksError("unreachable");
            const res = await fetchFn(options.url, {
                headers: { Accept: "application/json" },
                redirect: "error",
                signal: AbortSignal.timeout(options.timeoutMs ?? 5_000),
            });
            if (!res.ok)
                throw new JwksError("unreachable");
            return (await readCapped(res));
        });
    let keys = null;
    /** When the next periodic refresh is due. */
    let dueAt = 0;
    /** The last fetch while no set was ever fetched, and the last for an unknown kid. */
    let coldAt = -Infinity;
    let kidAt = -Infinity;
    let inFlight = null;
    /** One fetch at a time; true when it succeeded. Never throws. */
    const refresh = () => {
        inFlight ??= source()
            .then((jwks) => {
            keys = parseJwks(jwks);
            dueAt = now() + refreshMs;
            return true;
        })
            .catch(() => {
            dueAt = now() + retryMs;
            return false;
        })
            .finally(() => {
            inFlight = null;
        });
        return inFlight;
    };
    /** A fetch started at most every `retryMs` (per throttle); otherwise the one running, if any. */
    const throttled = async (last, mark) => {
        if (now() - last < retryMs)
            return inFlight ?? null;
        mark();
        return refresh();
    };
    return {
        prefetch: () => {
            coldAt = now();
            return refresh();
        },
        keyFor: async (kid) => {
            if (!keys) {
                const fetched = await throttled(coldAt, () => (coldAt = now()));
                if (!fetched || !keys)
                    throw keysUnavailable();
            }
            else if (now() >= dueAt) {
                void refresh();
            }
            const known = keys.get(kid);
            if (known)
                return known;
            const refetched = await throttled(kidAt, () => (kidAt = now()));
            if (refetched === false)
                throw keysUnavailable();
            return keys.get(kid) ?? null;
        },
    };
};
/** A cache over a fixed key set (tests, or keys configured out of band). */
export const staticJwks = (jwks) => {
    const keys = parseJwks(jwks);
    return {
        prefetch: async () => true,
        keyFor: async (kid) => keys.get(kid) ?? null,
    };
};
