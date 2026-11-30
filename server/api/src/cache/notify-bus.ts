import type { Redis } from "ioredis";

import { log } from "../telemetry/log.js";
import { closeRedisClient, sanitizeRedisError } from "./backend.js";

export type NotifyChannel = "job" | "trainer";

/**
 * Cross-replica wake-up bus replacing Postgres `LISTEN`/`NOTIFY` triggers.
 * Postgres stays the durable source of truth; wake-ups simply tell subscribers
 * to re-read their job or trainer immediately instead of waiting for the safety
 * poll.
 */
export interface NotifyBus {
  /** Fire-and-forget post-commit wake-up for `(channel, id)`. */
  publish(channel: NotifyChannel, id: string): void;
  /** Subscribes to wake-ups for `(channel, id)` (ref-counted per topic on Redis). */
  subscribe(
    channel: NotifyChannel,
    id: string,
    onSignal: () => void,
  ): () => void;
  /** True while the underlying pub/sub channel is live (always true in memory mode). */
  isConnected(): boolean;
  /** Registers a listener invoked whenever connection status changes. */
  onConnectionChange(listener: (connected: boolean) => void): () => void;
  close(): Promise<void>;
}

const topicKey = (prefix: string, channel: NotifyChannel, id: string): string =>
  `${prefix}${channel}:${id}`;

/**
 * In-memory `NotifyBus` used when `REDIS_URL` is unset (single-replica local
 * dev and unit tests). Delivers on a microtask so callers subscribing or
 * publishing inside the same turn see async notification semantics.
 */
export const createMemoryNotifyBus = (): NotifyBus => {
  const topics = new Map<string, Set<() => void>>();
  let closed = false;

  return {
    publish: (channel, id) => {
      if (closed) return;
      const key = topicKey("", channel, id);
      const listeners = topics.get(key);
      if (!listeners || listeners.size === 0) return;

      const snapshot = [...listeners];
      queueMicrotask(() => {
        if (closed) return;
        for (const fn of snapshot) fn();
      });
    },

    subscribe: (channel, id, onSignal) => {
      if (closed) return () => undefined;
      const key = topicKey("", channel, id);
      let set = topics.get(key);
      if (!set) {
        set = new Set();
        topics.set(key, set);
      }
      set.add(onSignal);

      return () => {
        const current = topics.get(key);
        if (!current) return;
        current.delete(onSignal);
        if (current.size === 0) topics.delete(key);
      };
    },

    isConnected: () => !closed,

    onConnectionChange: () => () => undefined,

    close: async () => {
      closed = true;
      topics.clear();
    },
  };
};

export interface RedisNotifyBusOptions {
  keyPrefix?: string | undefined;
}

/**
 * Redis/Valkey Pub/Sub `NotifyBus`. Uses the shared command client for
 * `PUBLISH` and one lazily opened duplicate connection for per-topic
 * `SUBSCRIBE`/`UNSUBSCRIBE`, so a replica only receives wake-ups for jobs and
 * trainers it is actively serving.
 */
export const createRedisNotifyBus = (
  commandClient: Redis,
  options: RedisNotifyBusOptions = {},
): NotifyBus => {
  const prefix = options.keyPrefix ?? "grad:notify:";
  const topics = new Map<string, Set<() => void>>();
  const statusListeners = new Set<(connected: boolean) => void>();
  let subscriber: Redis | null = null;
  let connected = false;
  let closed = false;

  const setConnected = (next: boolean) => {
    if (connected === next) return;
    connected = next;
    for (const listener of statusListeners) listener(next);
  };

  const ensureSubscriber = (): Redis | null => {
    if (closed) return null;
    if (subscriber) return subscriber;

    const sub = commandClient.duplicate({
      enableReadyCheck: true,
      commandTimeout: undefined,
      maxRetriesPerRequest: null,
      retryStrategy: (times: number) => Math.min(times * 200, 5_000),
    });

    sub.on("message", (channel: string) => {
      const listeners = topics.get(channel);
      if (!listeners) return;
      for (const fn of [...listeners]) fn();
    });

    sub.on("ready", () => {
      if (closed) return;
      const active = [...topics.keys()];
      if (active.length === 0) {
        setConnected(true);

        return;
      }
      sub
        .subscribe(...active)
        .then(() => {
          if (!closed && sub.status === "ready") {
            setConnected(true);
          }
        })
        .catch((error: unknown) => {
          if (closed) return;
          log("warn", "redis notify resubscribe failed", {
            error: sanitizeRedisError(error),
          });
        });
    });

    sub.on("close", () => {
      setConnected(false);
    });

    sub.on("end", () => {
      setConnected(false);
    });

    sub.on("error", (error: unknown) => {
      if (closed) return;
      setConnected(false);
      log("warn", "redis notify subscriber error", {
        error: sanitizeRedisError(error),
      });
    });

    subscriber = sub;

    return sub;
  };

  return {
    publish: (channel, id) => {
      if (closed || commandClient.status !== "ready") return;
      const key = topicKey(prefix, channel, id);
      commandClient.publish(key, "1").catch((error: unknown) => {
        if (closed) return;
        log("warn", "redis notify publish failed", {
          error: sanitizeRedisError(error),
        });
      });
    },

    subscribe: (channel, id, onSignal) => {
      if (closed) return () => undefined;
      const key = topicKey(prefix, channel, id);
      const sub = ensureSubscriber();
      let set = topics.get(key);
      const isFirst = !set;
      if (!set) {
        set = new Set();
        topics.set(key, set);
      }
      set.add(onSignal);

      if (isFirst && sub && sub.status === "ready") {
        sub.subscribe(key).catch((error: unknown) => {
          if (closed) return;
          log("warn", "redis notify subscribe failed", {
            error: sanitizeRedisError(error),
          });
        });
      }

      return () => {
        const current = topics.get(key);
        if (!current) return;
        current.delete(onSignal);
        if (current.size === 0) {
          topics.delete(key);
          if (subscriber && !closed && subscriber.status === "ready") {
            subscriber.unsubscribe(key).catch(() => undefined);
          }
        }
      };
    },

    isConnected: () => connected,

    onConnectionChange: (listener) => {
      statusListeners.add(listener);

      return () => {
        statusListeners.delete(listener);
      };
    },

    close: async () => {
      if (closed) return;
      closed = true;
      setConnected(false);
      topics.clear();
      statusListeners.clear();
      if (subscriber) {
        const sub = subscriber;
        subscriber = null;
        await closeRedisClient(sub);
      }
    },
  };
};
