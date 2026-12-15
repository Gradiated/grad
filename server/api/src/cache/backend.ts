import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

import { Redis } from "ioredis";

import type { Clock } from "../clock.js";
import { log, redactSecrets } from "../telemetry/log.js";

export const validateRedisUrl = (raw: string): URL => {
  let parsed: URL;
  try {
    parsed = new URL(raw);
  } catch {
    throw new Error("REDIS_URL must be a valid redis:// or rediss:// URL.");
  }
  if (
    (parsed.protocol !== "redis:" && parsed.protocol !== "rediss:") ||
    !parsed.hostname
  ) {
    throw new Error("REDIS_URL must be a valid redis:// or rediss:// URL.");
  }

  return parsed;
};

export const sanitizeRedisError = (error: unknown): Error => {
  if (error instanceof Error) {
    const clean = new Error(redactSecrets(error.message));
    clean.name = error.name;

    return clean;
  }

  return new Error(redactSecrets(String(error)));
};

export interface RedisClientOptions {
  url: string;
  caFile?: string | undefined;
}

/**
 * Shared command client for Redis/Valkey. Credentials in `url` are scrubbed
 * from every error log.
 */
export const createRedisClient = (options: RedisClientOptions): Redis => {
  const parsed = validateRedisUrl(options.url);
  const tls =
    parsed.protocol === "rediss:"
      ? options.caFile
        ? { ca: readFileSync(options.caFile) }
        : {}
      : undefined;

  const client = new Redis(options.url, {
    enableReadyCheck: true,
    connectTimeout: 2_000,
    commandTimeout: 2_000,
    maxRetriesPerRequest: 1,
    retryStrategy: (times: number) => Math.min(times * 200, 5_000),
    ...(tls ? { tls } : {}),
  });

  client.on("error", (error: unknown) => {
    log("warn", "redis client error", { error: sanitizeRedisError(error) });
  });

  return client;
};

export const closeRedisClient = async (client: Redis): Promise<void> => {
  if (client.status === "ready") {
    let timer: NodeJS.Timeout | undefined;
    try {
      await Promise.race([
        client.quit().catch(() => undefined),
        new Promise<void>((resolve) => {
          timer = setTimeout(resolve, 1_000);
          timer.unref();
        }),
      ]);
    } finally {
      clearTimeout(timer);
    }
  }
  client.disconnect(false);
};

export interface CacheChange {
  key: string;
  expected?: string | null;
  value: string | null;
}

/** Low-level string key/value backend with TTL used by `ReadThroughCache`. */
export interface CacheBackend {
  get(key: string): Promise<string | null>;
  set(key: string, value: string, ttlMs: number): Promise<void>;
  del(...keys: string[]): Promise<void>;
  compareAndSet(changes: CacheChange[], ttlMs: number): Promise<boolean>;
}

const DEFAULT_MEMORY_MAX_ENTRIES = 10_000;

interface MemoryEntry {
  value: string;
  expiresAt: number;
}

/**
 * Bounded LRU in-memory `CacheBackend` used when `REDIS_URL` is unset (local
 * single-replica deploys and unit tests). Follows `clock` so manual-clock tests
 * expire deterministically.
 */
export class MemoryCacheBackend implements CacheBackend {
  private readonly entries = new Map<string, MemoryEntry>();
  private readonly maxEntries: number;
  private readonly clock: Pick<Clock, "now">;

  constructor(
    options: {
      clock?: Pick<Clock, "now"> | undefined;
      maxEntries?: number | undefined;
    } = {},
  ) {
    this.clock = options.clock ?? { now: () => new Date() };
    this.maxEntries = options.maxEntries ?? DEFAULT_MEMORY_MAX_ENTRIES;
  }

  get = async (key: string) => this.read(key);

  private read = (key: string): string | null => {
    const entry = this.entries.get(key);
    if (!entry) return null;

    const nowMs = this.clock.now().getTime();
    if (entry.expiresAt <= nowMs) {
      this.entries.delete(key);

      return null;
    }

    // Refresh recency for LRU eviction.
    this.entries.delete(key);
    this.entries.set(key, entry);

    return entry.value;
  };

  set = async (key: string, value: string, ttlMs: number) =>
    this.write(key, value, ttlMs);

  private write = (key: string, value: string, ttlMs: number): void => {
    if (ttlMs <= 0) {
      this.entries.delete(key);

      return;
    }
    const nowMs = this.clock.now().getTime();
    this.entries.delete(key);
    this.entries.set(key, { value, expiresAt: nowMs + ttlMs });

    if (this.entries.size > this.maxEntries) {
      for (const [k, v] of this.entries) {
        if (v.expiresAt <= nowMs) this.entries.delete(k);
      }
      while (this.entries.size > this.maxEntries) {
        const oldest = this.entries.keys().next().value;
        if (oldest === undefined) break;
        this.entries.delete(oldest);
      }
    }
  };

  del = async (...keys: string[]): Promise<void> => {
    for (const key of keys) this.entries.delete(key);
  };

  compareAndSet = async (changes: CacheChange[], ttlMs: number) => {
    for (const { key, expected } of changes) {
      if (expected !== undefined && this.read(key) !== expected) return false;
    }
    for (const { key, value } of changes) {
      if (value === null) this.entries.delete(key);
      else this.write(key, value, ttlMs);
    }

    return true;
  };
}

const COMPARE_AND_SET = `
for i, key in ipairs(KEYS) do
  local expected = ARGV[3*i-1]
  if expected ~= "" then
    local current = redis.call("GET", key)
    if (current and redis.sha1hex(current) or "missing") ~= expected then return 0 end
  end
end
for i, key in ipairs(KEYS) do
  if ARGV[3*i] == "DEL" then
    redis.call("DEL", key)
  else
    redis.call("SET", key, ARGV[3*i+1], "PX", ARGV[1])
  end
end
return 1
`;

/**
 * Fail-open Redis/Valkey `CacheBackend`. Transient Redis errors are logged and
 * treated as misses so callers fall through to their durable source of truth.
 */
export class RedisCacheBackend implements CacheBackend {
  private readonly client: Redis;
  private readonly prefix: string;

  constructor(client: Redis, prefix = "grad:cache:") {
    this.client = client;
    this.prefix = prefix;
  }

  private fullKey = (key: string): string => `${this.prefix}${key}`;

  get = async (key: string): Promise<string | null> => {
    try {
      return await this.client.get(this.fullKey(key));
    } catch (error) {
      log("warn", "redis cache get failed", {
        error: sanitizeRedisError(error),
      });

      return null;
    }
  };

  set = async (key: string, value: string, ttlMs: number): Promise<void> => {
    const px = Math.floor(ttlMs);
    if (px <= 0) return;

    try {
      await this.client.set(this.fullKey(key), value, "PX", px);
    } catch (error) {
      log("warn", "redis cache set failed", {
        error: sanitizeRedisError(error),
      });
    }
  };

  del = async (...keys: string[]): Promise<void> => {
    if (keys.length === 0) return;

    try {
      await this.client.del(...keys.map(this.fullKey));
    } catch (error) {
      log("warn", "redis cache del failed", {
        error: sanitizeRedisError(error),
      });
    }
  };

  compareAndSet = async (changes: CacheChange[], ttlMs: number) => {
    const keys = changes.map(({ key }) => this.fullKey(key));
    const args = changes.flatMap(({ expected, value }) => [
      expected === undefined
        ? ""
        : expected === null
          ? "missing"
          : createHash("sha1").update(expected).digest("hex"),
      value === null ? "DEL" : "SET",
      value ?? "",
    ]);

    try {
      return (
        (await this.client.eval(
          COMPARE_AND_SET,
          keys.length,
          ...keys,
          ttlMs,
          ...args,
        )) === 1
      );
    } catch (error) {
      throw sanitizeRedisError(error);
    }
  };
}
