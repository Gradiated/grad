import { type KeyObject } from "node:crypto";
/** A JSON Web Key Set as the product API publishes it at `/api/auth/jwks`. */
export interface Jwks {
    keys: ReadonlyArray<Record<string, unknown>>;
}
/** Where key sets come from: the JWKS URL by default, anything in tests. */
export type JwksSource = () => Promise<Jwks>;
/** The largest JWKS document accepted, in bytes. */
export declare const MAX_JWKS_BYTES: number;
/** Why a JWKS document was refused whole (spec/fixtures/auth/jwks.json `documents`). */
export declare class JwksError extends Error {
    readonly name = "JwksError";
    readonly code: "malformed" | "too_large" | "duplicate_kid" | "no_signing_key" | "unreachable";
    constructor(code: JwksError["code"]);
}
export interface JwksCacheOptions {
    /** The JWKS URL, fetched with `fetch`; or give `source`. */
    url?: string;
    source?: JwksSource;
    fetch?: typeof fetch;
    /** Milliseconds since the epoch (default `Date.now`). */
    now?: () => number;
    /** How often the set is refreshed (default 10 minutes). */
    refreshMs?: number;
    /** How soon after a failed fetch the next is tried, and the unknown-`kid` throttle (default 30 s). */
    retryMs?: number;
    timeoutMs?: number;
}
/**
 * The product's signing keys, shared by every verifier of the process (the
 * same policy as gradiated-auth's `Jwks`):
 *
 * - fetched on first use (or by `prefetch()` at start);
 * - refreshed every 10 minutes, every 30 s after a failure, in the
 *   background: a request is answered from the cached set while it runs;
 * - an unknown `kid` refetches at most every 30 s, one fetch at a time;
 * - while no set was ever fetched, at most one fetch per 30 s too;
 * - a refused document (empty, no usable key, a duplicate `kid`, over
 *   256 KiB or 32 keys) or a failed fetch keeps the last good set.
 */
export interface JwksCache {
    /**
     * The key `kid` names; null when the set, refetched if allowed, lacks it.
     * Throws `keys_unavailable` when no set was ever fetched, or when the
     * refetch for an unknown `kid` failed.
     */
    keyFor(kid: string): Promise<KeyObject | null>;
    /** Fetches now (call at start); resolves false on failure. */
    prefetch(): Promise<boolean>;
}
/**
 * The usable P-256 signing keys of a document, by `kid`; throws `JwksError`
 * for a document refused whole. A key is usable when its `kid` is a
 * non-empty string, `kty` EC, `crv` P-256, `alg` absent or exactly ES256,
 * `use` absent or exactly sig, it has no `d`, and its point is on the curve.
 */
export declare const parseJwks: (jwks: unknown) => Map<string, KeyObject>;
export declare const createJwksCache: (options: JwksCacheOptions) => JwksCache;
/** A cache over a fixed key set (tests, or keys configured out of band). */
export declare const staticJwks: (jwks: Jwks) => JwksCache;
