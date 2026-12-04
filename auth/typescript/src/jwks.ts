import { createPublicKey, type KeyObject } from "node:crypto";

import { keysUnavailable } from "./errors.js";

/** A JSON Web Key Set as the product API publishes it at `/api/auth/jwks`. */
export interface Jwks {
  keys: ReadonlyArray<Record<string, unknown>>;
}

/** Where key sets come from: the JWKS URL by default, anything in tests. */
export type JwksSource = () => Promise<Jwks>;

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
 * The product's signing keys, shared by every verifier of the process:
 *
 * - fetched on first use (or by `prefetch()` at start);
 * - refreshed every 10 minutes, every 30 s after a failure, in the
 *   background: a request is answered from the cached set while it runs;
 * - an unknown `kid` refetches at most every 30 s, one fetch at a time;
 * - the last good set is kept when a fetch fails.
 *
 * Only P-256 signing keys (`kty` EC, `crv` P-256, `alg` ES256 if set, `use`
 * sig if set) and only public halves are kept; anything else is skipped.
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

/** The P-256 signing keys of a set, by `kid`. */
export const parseJwks = (jwks: Jwks): Map<string, KeyObject> => {
  const keys = new Map<string, KeyObject>();
  for (const jwk of Array.isArray(jwks?.keys) ? jwks.keys : []) {
    if (!jwk || typeof jwk !== "object" || typeof jwk.kid !== "string")
      continue;
    if (jwk.kty !== "EC" || jwk.crv !== "P-256" || "d" in jwk) continue;
    if (jwk.alg !== undefined && jwk.alg !== "ES256") continue;
    if (jwk.use !== undefined && jwk.use !== "sig") continue;
    try {
      keys.set(jwk.kid, createPublicKey({ key: jwk as never, format: "jwk" }));
    } catch {
      continue;
    }
  }

  return keys;
};

export const createJwksCache = (options: JwksCacheOptions): JwksCache => {
  const now = options.now ?? Date.now;
  const refreshMs = options.refreshMs ?? 600_000;
  const retryMs = options.retryMs ?? 30_000;
  const fetchFn = options.fetch ?? globalThis.fetch;
  const source: JwksSource =
    options.source ??
    (async () => {
      if (!options.url) throw new Error("createJwksCache needs url or source");
      const res = await fetchFn(options.url, {
        headers: { Accept: "application/json" },
        redirect: "error",
        signal: AbortSignal.timeout(options.timeoutMs ?? 5_000),
      });
      if (!res.ok) throw new Error(`JWKS HTTP ${res.status}`);
      return (await res.json()) as Jwks;
    });

  let keys: Map<string, KeyObject> | null = null;
  /** When the next periodic refresh is due. */
  let dueAt = 0;
  let kidRefetchedAt = -Infinity;
  let inFlight: Promise<boolean> | null = null;

  /** One fetch at a time; true when it succeeded. Never throws. */
  const refresh = (): Promise<boolean> => {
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

  return {
    prefetch: refresh,
    keyFor: async (kid) => {
      if (!keys) {
        if (!(await refresh()) || !keys) throw keysUnavailable();
      } else if (now() >= dueAt) {
        void refresh();
      }
      const known = (keys as Map<string, KeyObject>).get(kid);
      if (known) return known;
      if (now() - kidRefetchedAt < retryMs) {
        // Throttled: wait for a fetch already running, never start one.
        if (inFlight) await inFlight;
        return (keys as Map<string, KeyObject>).get(kid) ?? null;
      }
      kidRefetchedAt = now();
      if (!(await refresh())) throw keysUnavailable();

      return (keys as Map<string, KeyObject>).get(kid) ?? null;
    },
  };
};

/** A cache over a fixed key set (tests, or keys configured out of band). */
export const staticJwks = (jwks: Jwks): JwksCache => {
  const keys = parseJwks(jwks);

  return {
    prefetch: async () => true,
    keyFor: async (kid) => keys.get(kid) ?? null,
  };
};
