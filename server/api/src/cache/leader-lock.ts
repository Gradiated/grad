import { randomUUID } from "node:crypto";

import type { Redis } from "ioredis";

import type { Clock } from "../clock.js";
import { log } from "../telemetry/log.js";
import { sanitizeRedisError } from "./backend.js";

export interface LeaderLock {
  /**
   * Attempts to acquire an exclusive lease on `name` for `ttlMs`.
   * Returns a release function when acquired, or `null` if another replica holds it.
   */
  tryAcquire(
    name: string,
    ttlMs: number,
  ): Promise<(() => Promise<void>) | null>;
  /**
   * Runs `fn` if `name` is acquired; returns `null` when another replica holds
   * the lease. When `holdForTtl` is true, the lease stays held for `ttlMs` to
   * prevent sequential duplicate runs within the same tick window.
   */
  tryRun<T>(
    name: string,
    ttlMs: number,
    fn: () => Promise<T>,
    options?: { holdForTtl?: boolean },
  ): Promise<T | null>;
}

const RELEASE_LUA = `
if redis.call("GET", KEYS[1]) == ARGV[1] then
  return redis.call("DEL", KEYS[1])
end
return 0
`;

/** Single-replica in-memory lock matching `RedisLeaderLock` TTL and `holdForTtl` semantics. */
export const createMemoryLeaderLock = (
  clock: Pick<Clock, "now"> = { now: () => new Date() },
): LeaderLock => {
  const held = new Map<string, { token: string; expiresAtMs: number }>();

  const tryAcquire: LeaderLock["tryAcquire"] = async (name, ttlMs) => {
    const nowMs = clock.now().getTime();
    const existing = held.get(name);
    if (existing && existing.expiresAtMs > nowMs) return null;

    const token = randomUUID();
    held.set(name, {
      token,
      expiresAtMs: nowMs + Math.max(1, Math.floor(ttlMs)),
    });

    return async () => {
      if (held.get(name)?.token === token) {
        held.delete(name);
      }
    };
  };

  return {
    tryAcquire,
    tryRun: async (name, ttlMs, fn, options) => {
      const release = await tryAcquire(name, ttlMs);
      if (!release) return null;
      try {
        return await fn();
      } finally {
        if (!options?.holdForTtl) {
          await release();
        }
      }
    },
  };
};

/**
 * Redis/Valkey leader lease (`SET NX PX`) for cluster-wide singleton
 * maintenance tasks. Fail-open on transient Redis errors (returns a no-op
 * release so maintenance keeps running).
 */
export const createRedisLeaderLock = (
  client: Redis,
  keyPrefix = "grad:lock:",
): LeaderLock => {
  const tryAcquire: LeaderLock["tryAcquire"] = async (name, ttlMs) => {
    const key = `${keyPrefix}${name}`;
    const token = randomUUID();
    const px = Math.max(1, Math.floor(ttlMs));

    try {
      const ok = await client.set(key, token, "PX", px, "NX");
      if (ok !== "OK") return null;

      return async () => {
        try {
          await client.eval(RELEASE_LUA, 1, key, token);
        } catch (error) {
          log("warn", "redis leader lock release failed", {
            error: sanitizeRedisError(error),
          });
        }
      };
    } catch (error) {
      log("warn", "redis leader lock acquire failed; running fail-open", {
        error: sanitizeRedisError(error),
      });

      return async () => undefined;
    }
  };

  return {
    tryAcquire,
    tryRun: async (name, ttlMs, fn, options) => {
      const release = await tryAcquire(name, ttlMs);
      if (!release) return null;
      try {
        return await fn();
      } finally {
        if (!options?.holdForTtl) {
          await release();
        }
      }
    },
  };
};
