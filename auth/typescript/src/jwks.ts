import { createPublicKey, type KeyObject } from "node:crypto";

import { keysUnavailable } from "./errors.js";

/** A JSON Web Key Set as the product API publishes it at `/api/auth/jwks`. */
export interface Jwks {
  keys: ReadonlyArray<Record<string, unknown>>;
}

/** Where key sets come from: the JWKS URL by default, anything in tests. */
export type JwksSource = () => Promise<Jwks>;

/** The largest JWKS document accepted, in bytes. */
export const MAX_JWKS_BYTES = 256 * 1024;
const MAX_KEYS = 32;

/** Why a JWKS document was refused whole (spec/fixtures/auth/jwks.json `documents`). */
export class JwksError extends Error {
  override readonly name = "JwksError";
  readonly code:
    | "malformed"
    | "too_large"
    | "duplicate_kid"
    | "no_signing_key"
    | "unreachable";

  constructor(code: JwksError["code"]) {
    super(`JWKS: ${code}`);
    this.code = code;
  }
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
export const parseJwks = (jwks: unknown): Map<string, KeyObject> => {
  const list = (jwks as { keys?: unknown } | null)?.keys;
  if (!jwks || typeof jwks !== "object" || !Array.isArray(list)) {
    throw new JwksError("malformed");
  }
  if (list.length > MAX_KEYS) throw new JwksError("too_large");
  const keys = new Map<string, KeyObject>();
  const kids = new Set<string>();
  for (const jwk of list as Array<Record<string, unknown> | null>) {
    if (!jwk || typeof jwk !== "object") continue;
    const { kid } = jwk;
    if (typeof kid !== "string" || kid === "") continue;
    // Two keys with one kid make the document ambiguous, whatever their type.
    if (kids.has(kid)) throw new JwksError("duplicate_kid");
    kids.add(kid);
    if (jwk.kty !== "EC" || jwk.crv !== "P-256" || "d" in jwk) continue;
    if (jwk.alg !== undefined && jwk.alg !== "ES256") continue;
    if (jwk.use !== undefined && jwk.use !== "sig") continue;
    // 32 bytes in canonical base64url (no set trailing bits), as Rust reads them.
    const coordinate = (value: unknown) =>
      typeof value === "string" &&
      /^[A-Za-z0-9_-]{43}$/.test(value) &&
      Buffer.from(value, "base64url").toString("base64url") === value;
    if (!coordinate(jwk.x) || !coordinate(jwk.y)) continue;
    try {
      keys.set(
        kid,
        createPublicKey({
          key: { kty: "EC", crv: "P-256", x: jwk.x, y: jwk.y } as never,
          format: "jwk",
        }),
      );
    } catch {
      continue; // Not on the curve.
    }
  }
  if (keys.size === 0) throw new JwksError("no_signing_key");

  return keys;
};

/** The JWKS body, read up to the cap. */
const readCapped = async (res: Response): Promise<unknown> => {
  const declared = Number(res.headers.get("content-length"));
  if (Number.isFinite(declared) && declared > MAX_JWKS_BYTES) {
    throw new JwksError("too_large");
  }
  const reader = res.body?.getReader();
  if (!reader) throw new JwksError("malformed");
  const chunks: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > MAX_JWKS_BYTES) {
      await reader.cancel().catch(() => undefined);
      throw new JwksError("too_large");
    }
    chunks.push(value);
  }
  try {
    return JSON.parse(Buffer.concat(chunks).toString("utf8")) as unknown;
  } catch {
    throw new JwksError("malformed");
  }
};

export const createJwksCache = (options: JwksCacheOptions): JwksCache => {
  // Late-bound: a clock faked after creation (vi.useFakeTimers) still applies.
  const now = options.now ?? (() => Date.now());
  const refreshMs = options.refreshMs ?? 600_000;
  const retryMs = options.retryMs ?? 30_000;
  const fetchFn = options.fetch ?? globalThis.fetch;
  const source: JwksSource =
    options.source ??
    (async () => {
      if (!options.url) throw new JwksError("unreachable");
      const res = await fetchFn(options.url, {
        headers: { Accept: "application/json" },
        redirect: "error",
        signal: AbortSignal.timeout(options.timeoutMs ?? 5_000),
      });
      if (!res.ok) throw new JwksError("unreachable");
      return (await readCapped(res)) as Jwks;
    });

  let keys: Map<string, KeyObject> | null = null;
  /** When the next periodic refresh is due. */
  let dueAt = 0;
  /** The last fetch while no set was ever fetched, and the last for an unknown kid. */
  let coldAt = -Infinity;
  let kidAt = -Infinity;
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

  /** A fetch started at most every `retryMs` (per throttle); otherwise the one running, if any. */
  const throttled = async (
    last: number,
    mark: () => void,
  ): Promise<boolean | null> => {
    if (now() - last < retryMs) return inFlight ?? null;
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
        if (!fetched || !keys) throw keysUnavailable();
      } else if (now() >= dueAt) {
        void refresh();
      }
      const known = (keys as Map<string, KeyObject>).get(kid);
      if (known) return known;
      const refetched = await throttled(kidAt, () => (kidAt = now()));
      if (refetched === false) throw keysUnavailable();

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
