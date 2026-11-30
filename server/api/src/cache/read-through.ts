import type { Clock } from "../clock.js";
import type { CacheBackend } from "./backend.js";

export interface ReadThroughCacheOptions<V> {
  /** Key namespace (e.g. `"api-key"`, `"worker-token"`, `"cloud-auth"`). */
  namespace: string;
  backend: CacheBackend;
  clock: Pick<Clock, "now">;
  /** Positive entry TTL in ms. */
  ttlMs: number;
  /** Optional per-value TTL override in ms (falls back to `ttlMs`). */
  ttlFor?: ((value: V) => number) | undefined;
  /** Negative (`null`) entry TTL in ms. `0` (default) disables negative caching. */
  negativeTtlMs?: number | undefined;
  /**
   * Optional local stale backup window in ms. When `loader` fails with an error
   * accepted by `serveStaleOnError`, the last successful answer is returned up
   * to `staleTtlMs` (never past `expiresAt`).
   */
  staleTtlMs?: number | undefined;
  serveStaleOnError?: ((error: unknown) => boolean) | undefined;
  /** Optional per-value absolute expiry (epoch ms); never cached or served past it. */
  expiresAt?: ((value: V) => number | null) | undefined;
  /** Max entries kept in the local stale backup map (default 10_000). */
  maxStaleEntries?: number | undefined;
  /** Custom value serializer (defaults to JSON). */
  serialize?: ((value: V) => string) | undefined;
  /** Custom value deserializer (returning `undefined` treats the entry as corrupt/miss). */
  deserialize?: ((raw: string) => V | undefined) | undefined;
  /** Optional runtime validator for default JSON-encoded values (returning `undefined` treats the entry as corrupt/miss). */
  validate?: ((value: unknown) => V | undefined) | undefined;
  onHit?: (() => void) | undefined;
  onMiss?: (() => void) | undefined;
  onStale?: (() => void) | undefined;
}

interface StoredEnvelope {
  /** Present and `true` for a cached negative (`null`) result. */
  m?: true | undefined;
  /** Serialized positive value (string when custom codec, raw value when JSON). */
  v?: unknown;
  /** Optional hard absolute expiry in epoch ms. */
  e?: number | null | undefined;
}

interface StaleRecord<V> {
  value: V | null;
  staleUntil: number;
  hardExpiresAt: number | null;
}

const DEFAULT_MAX_STALE_ENTRIES = 10_000;

/**
 * Reusable read-through cache supporting Redis/Valkey or in-memory backends,
 * single-flight deduplication per key, optional negative caching, per-value
 * hard expiry bounds, optional stale-on-error fallback, and explicit
 * invalidation.
 */
export class ReadThroughCache<V> {
  private readonly namespace: string;
  private readonly backend: CacheBackend;
  private readonly clock: Pick<Clock, "now">;
  private readonly ttlMs: number;
  private readonly ttlFor: ((value: V) => number) | undefined;
  private readonly negativeTtlMs: number;
  private readonly staleTtlMs: number;
  private readonly serveStaleOnError: ((error: unknown) => boolean) | undefined;
  private readonly expiresAt: ((value: V) => number | null) | undefined;
  private readonly maxStaleEntries: number;
  private readonly serialize: ((value: V) => string) | undefined;
  private readonly deserialize: ((raw: string) => V | undefined) | undefined;
  private readonly validate: ((value: unknown) => V | undefined) | undefined;
  private readonly onHit: (() => void) | undefined;
  private readonly onMiss: (() => void) | undefined;
  private readonly onStale: (() => void) | undefined;

  private readonly inFlight = new Map<
    string,
    { promise: Promise<V | null>; invalidated: boolean }
  >();
  private readonly stale = new Map<string, StaleRecord<V>>();
  /** Kept separate from `stale` so negative floods cannot evict positive failover entries. */
  private readonly staleNegative = new Map<string, number>();

  constructor(options: ReadThroughCacheOptions<V>) {
    this.namespace = options.namespace;
    this.backend = options.backend;
    this.clock = options.clock;
    this.ttlMs = options.ttlMs;
    this.ttlFor = options.ttlFor;
    this.negativeTtlMs = options.negativeTtlMs ?? 0;
    this.staleTtlMs = options.staleTtlMs ?? 0;
    this.serveStaleOnError = options.serveStaleOnError;
    this.expiresAt = options.expiresAt;
    this.maxStaleEntries = options.maxStaleEntries ?? DEFAULT_MAX_STALE_ENTRIES;
    this.serialize = options.serialize;
    this.deserialize = options.deserialize;
    this.validate = options.validate;
    this.onHit = options.onHit;
    this.onMiss = options.onMiss;
    this.onStale = options.onStale;
  }

  private fullKey = (key: string): string => `${this.namespace}:${key}`;

  private nowMs = (): number => this.clock.now().getTime();

  private decode = (raw: string, nowMs: number): V | null | undefined => {
    let parsed: StoredEnvelope;
    try {
      const candidate: unknown = JSON.parse(raw);
      if (
        !candidate ||
        typeof candidate !== "object" ||
        Array.isArray(candidate)
      ) {
        return undefined;
      }
      parsed = candidate as StoredEnvelope;
    } catch {
      return undefined;
    }

    if (parsed.m === true) return null;

    if (typeof parsed.e === "number" && parsed.e <= nowMs) {
      return undefined;
    }

    if (this.deserialize) {
      if (typeof parsed.v !== "string") return undefined;
      try {
        return this.deserialize(parsed.v);
      } catch {
        return undefined;
      }
    }

    if (parsed.v === undefined || parsed.v === null) return undefined;

    if (this.validate) {
      try {
        return this.validate(parsed.v);
      } catch {
        return undefined;
      }
    }

    return parsed.v as V;
  };

  private encode = (value: V | null, hardExpiresAt: number | null): string => {
    if (value === null)
      return JSON.stringify({ m: true } satisfies StoredEnvelope);

    const envelope: StoredEnvelope = {
      v: this.serialize ? this.serialize(value) : value,
      ...(hardExpiresAt !== null ? { e: hardExpiresAt } : {}),
    };

    return JSON.stringify(envelope);
  };

  private rememberStale = (
    key: string,
    value: V | null,
    hardExpiresAt: number | null,
    nowMs: number,
  ): void => {
    if (this.staleTtlMs <= 0) return;

    if (value === null) {
      this.stale.delete(key);
      if (this.negativeTtlMs <= 0) {
        this.staleNegative.delete(key);

        return;
      }
      this.staleNegative.delete(key);
      this.staleNegative.set(key, nowMs + this.staleTtlMs);
      while (this.staleNegative.size > this.maxStaleEntries) {
        const oldest = this.staleNegative.keys().next().value;
        if (oldest === undefined) break;
        this.staleNegative.delete(oldest);
      }

      return;
    }

    this.staleNegative.delete(key);
    this.stale.delete(key);
    this.stale.set(key, {
      value,
      staleUntil: nowMs + this.staleTtlMs,
      hardExpiresAt,
    });

    while (this.stale.size > this.maxStaleEntries) {
      const oldest = this.stale.keys().next().value;
      if (oldest === undefined) break;
      this.stale.delete(oldest);
    }
  };

  private readStale = (key: string, nowMs: number): V | null | undefined => {
    const entry = this.stale.get(key);
    if (entry) {
      if (entry.staleUntil <= nowMs) {
        this.stale.delete(key);

        return undefined;
      }
      if (entry.hardExpiresAt !== null && entry.hardExpiresAt <= nowMs) {
        this.stale.delete(key);

        return null;
      }

      return entry.value;
    }

    const negUntil = this.staleNegative.get(key);
    if (negUntil === undefined) return undefined;
    if (negUntil <= nowMs) {
      this.staleNegative.delete(key);

      return undefined;
    }

    return null;
  };

  /** Reads the cache without calling any loader (`undefined` on miss, `null` on negative hit). */
  getOrNull = async (key: string): Promise<V | null | undefined> => {
    const raw = await this.backend.get(this.fullKey(key));
    if (raw === null) return undefined;

    return this.decode(raw, this.nowMs());
  };

  /** Writes an entry directly into the cache (positive or negative). */
  set = async (key: string, value: V | null, ttlMs?: number): Promise<void> => {
    const nowMs = this.nowMs();
    const baseTtl =
      ttlMs ??
      (value !== null
        ? this.ttlFor
          ? this.ttlFor(value)
          : this.ttlMs
        : this.negativeTtlMs);

    if (value === null) {
      this.rememberStale(key, null, null, nowMs);
      if (baseTtl <= 0) return;

      await this.backend.set(
        this.fullKey(key),
        this.encode(null, null),
        baseTtl,
      );

      return;
    }

    const hardExpiresAt = this.expiresAt ? this.expiresAt(value) : null;

    this.rememberStale(key, value, hardExpiresAt, nowMs);

    if (baseTtl <= 0) return;

    const effectiveTtl =
      hardExpiresAt !== null
        ? Math.min(baseTtl, hardExpiresAt - nowMs)
        : baseTtl;
    if (effectiveTtl <= 0) return;

    await this.backend.set(
      this.fullKey(key),
      this.encode(value, hardExpiresAt),
      effectiveTtl,
    );
  };

  /**
   * Returns a cached value or loads it via `loader` (deduplicating concurrent
   * misses for the same key).
   */
  get = async (
    key: string,
    loader: () => Promise<V | null>,
  ): Promise<V | null> => {
    const cached = await this.getOrNull(key);
    if (cached !== undefined) {
      this.onHit?.();
      // Keep local stale copy fresh when reading a shared Redis entry.
      if (this.staleTtlMs > 0) {
        const nowMs = this.nowMs();
        const hardExpiresAt =
          cached !== null && this.expiresAt ? this.expiresAt(cached) : null;
        this.rememberStale(key, cached, hardExpiresAt, nowMs);
      }

      return cached;
    }

    this.onMiss?.();

    let active = this.inFlight.get(key);
    if (!active) {
      const entry: { promise: Promise<V | null>; invalidated: boolean } = {
        promise: Promise.resolve(null),
        invalidated: false,
      };
      entry.promise = (async (): Promise<V | null> => {
        const loaded = await loader();
        // Skip caching if `invalidate(key)` ran while this load was in flight.
        if (!entry.invalidated) {
          await this.set(key, loaded);
        }

        return loaded;
      })().finally(() => {
        if (this.inFlight.get(key) === entry) {
          this.inFlight.delete(key);
        }
      });
      this.inFlight.set(key, entry);
      active = entry;
    }

    try {
      return await active.promise;
    } catch (error) {
      if (this.staleTtlMs > 0 && this.serveStaleOnError?.(error)) {
        const fallback = this.readStale(key, this.nowMs());
        if (fallback !== undefined) {
          this.onStale?.();

          return fallback;
        }
      }
      throw error;
    }
  };

  /** Removes a single key from the backing store and local stale map. */
  invalidate = async (key: string): Promise<void> => {
    const active = this.inFlight.get(key);
    if (active) {
      active.invalidated = true;
      this.inFlight.delete(key);
    }
    this.stale.delete(key);
    this.staleNegative.delete(key);
    await this.backend.del(this.fullKey(key));
  };

  /** Removes multiple keys in a single round-trip. */
  invalidateMany = async (keys: readonly string[]): Promise<void> => {
    if (keys.length === 0) return;
    for (const key of keys) {
      const active = this.inFlight.get(key);
      if (active) {
        active.invalidated = true;
        this.inFlight.delete(key);
      }
      this.stale.delete(key);
      this.staleNegative.delete(key);
    }
    await this.backend.del(...keys.map(this.fullKey));
  };

  /** Clears local stale state (useful in tests). */
  clearLocal = (): void => {
    this.stale.clear();
    this.staleNegative.clear();
  };
}
