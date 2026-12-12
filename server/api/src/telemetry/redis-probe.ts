import type { Redis } from "ioredis";

import { metrics } from "./metrics.js";

const INTERVAL_MS = 30_000;
const DEADLINE_MS = 3_000;

/** Each API replica tests a new connection, independent of scrapes and leadership. */
export const startRedisProbe = (shared: Redis): (() => void) => {
  let cancel: (() => void) | undefined;

  const probe = async () => {
    if (cancel) return;

    let client: Redis | undefined;
    const expiresAt = performance.now() + DEADLINE_MS;
    let finished = false;
    const finish = (result: "pong" | "failure" | "cancelled") => {
      if (finished) return;
      finished = true;
      clearTimeout(deadline);
      cancel = undefined;
      client?.disconnect(false);
      if (result === "cancelled") return;
      if (result === "pong" && performance.now() < expiresAt) {
        metrics.redisProbeLastSuccess.set(Date.now() / 1000);
      } else {
        metrics.redisProbeFailures.inc();
      }
    };

    // Bound the entire handshake and PING together, even if a peer stalls.
    const deadline = setTimeout(() => finish("failure"), DEADLINE_MS).unref();
    cancel = () => finish("cancelled");
    try {
      client = shared.duplicate({
        lazyConnect: true,
        retryStrategy: null,
        enableOfflineQueue: false,
        enableReadyCheck: false,
        disableClientInfo: true,
        maintNotifications: "disabled",
        disconnectTimeout: 0,
      });
      // Never log a server reply, connection details or an error payload.
      client.on("error", () => finish("failure"));
      await client.connect();
      if (!finished)
        finish((await client.ping()) === "PONG" ? "pong" : "failure");
    } catch {
      finish("failure");
    }
  };

  void probe();
  const interval = setInterval(probe, INTERVAL_MS).unref();
  return () => {
    clearInterval(interval);
    cancel?.();
  };
};
