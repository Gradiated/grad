import type { Clock } from "../clock.js";
import {
  createMemoryOpStreamBus,
  createRedisOpStreamBus,
  type OpStreamBus,
} from "../services/op-stream-bus.js";
import { startRedisProbe } from "../telemetry/redis-probe.js";
import {
  closeRedisClient,
  createRedisClient,
  MemoryCacheBackend,
  RedisCacheBackend,
  type CacheBackend,
} from "./backend.js";
import {
  createMemoryLeaderLock,
  createRedisLeaderLock,
  type LeaderLock,
} from "./leader-lock.js";
import {
  createMemoryNotifyBus,
  createRedisNotifyBus,
  type NotifyBus,
} from "./notify-bus.js";
import {
  createMemoryWorkerPresence,
  createRedisWorkerPresence,
  type WorkerPresence,
} from "./worker-presence.js";

export {
  MemoryCacheBackend,
  RedisCacheBackend,
  closeRedisClient,
  createRedisClient,
  sanitizeRedisError,
  validateRedisUrl,
  type CacheBackend,
} from "./backend.js";
export {
  ReadThroughCache,
  type ReadThroughCacheOptions,
} from "./read-through.js";
export {
  createMemoryLeaderLock,
  createRedisLeaderLock,
  type LeaderLock,
} from "./leader-lock.js";
export {
  createMemoryNotifyBus,
  createRedisNotifyBus,
  type NotifyBus,
  type NotifyChannel,
} from "./notify-bus.js";
export {
  WORKER_ONLINE_SECONDS,
  createMemoryWorkerPresence,
  createRedisWorkerPresence,
  type JobWorkerStats,
  type OnlineWorker,
  type WorkerPresence,
  type WorkerSighting,
} from "./worker-presence.js";

/**
 * Ephemeral, non-durable state & coordination runtime shared by all API
 * subsystems. Backed by one shared Redis/Valkey command client when `REDIS_URL`
 * is configured, or in-process memory for single-replica dev and unit tests.
 */
export interface EphemeralRuntime {
  readonly mode: "redis" | "memory";
  ping(): Promise<boolean>;
  startRedisProbe?(): () => void;
  readonly cache: CacheBackend;
  readonly workers: WorkerPresence;
  readonly notify: NotifyBus;
  readonly leader: LeaderLock;
  readonly opStreamBus: OpStreamBus;
  close(): Promise<void>;
}

export interface EphemeralRuntimeOptions {
  redisUrl?: string | undefined;
  caFile?: string | undefined;
  clock: Pick<Clock, "now">;
  /** Optional override for tests that inject a custom `OpStreamBus`. */
  opStreamBus?: OpStreamBus | undefined;
}

export const createEphemeralRuntime = (
  options: EphemeralRuntimeOptions,
): EphemeralRuntime => {
  if (!options.redisUrl) {
    const cache = new MemoryCacheBackend({ clock: options.clock });
    const workers = createMemoryWorkerPresence(options.clock);
    const notify = createMemoryNotifyBus();
    const leader = createMemoryLeaderLock(options.clock);
    const opStreamBus = options.opStreamBus ?? createMemoryOpStreamBus();

    return {
      mode: "memory",
      ping: async () => true,
      cache,
      workers,
      notify,
      leader,
      opStreamBus,
      close: async () => {
        await notify.close();
        await opStreamBus.close();
      },
    };
  }

  const client = createRedisClient({
    url: options.redisUrl,
    caFile: options.caFile,
  });
  const cache = new RedisCacheBackend(client);
  const workers = createRedisWorkerPresence(client);
  const notify = createRedisNotifyBus(client);
  const leader = createRedisLeaderLock(client);
  const opStreamBus = options.opStreamBus ?? createRedisOpStreamBus({ client });

  return {
    mode: "redis",
    startRedisProbe: () => startRedisProbe(client),
    ping: async () => (await client.ping()) === "PONG",
    cache,
    workers,
    notify,
    leader,
    opStreamBus,
    close: async () => {
      await notify.close();
      await opStreamBus.close();
      await closeRedisClient(client);
    },
  };
};
