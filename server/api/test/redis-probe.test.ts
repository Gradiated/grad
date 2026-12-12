import { once } from "node:events";
import { createServer, type Socket } from "node:net";

import { Redis } from "ioredis";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { createEphemeralRuntime } from "../src/cache/index.js";
import { metrics, registry } from "../src/telemetry/metrics.js";
import { startRedisProbe } from "../src/telemetry/redis-probe.js";

const lastSuccess = async () =>
  (await metrics.redisProbeLastSuccess.get()).values[0]?.value;
const failures = async () =>
  (await metrics.redisProbeFailures.get()).values[0]?.value;

beforeEach(() => {
  metrics.redisProbeLastSuccess.reset();
  metrics.redisProbeFailures.reset();
});

afterEach(() => {
  vi.useRealTimers();
});

it("does not offer a Redis probe in memory mode", async () => {
  const runtime = createEphemeralRuntime({ clock: { now: () => new Date() } });
  expect(runtime.startRedisProbe).toBeUndefined();
  await runtime.close();
});

it("opens a new socket each time and records only fresh PONGs", async () => {
  const sockets = new Set<Socket>();
  const hello = "*2\r\n$5\r\nhello\r\n$1\r\n3\r\n";
  const ping = "*1\r\n$4\r\nping\r\n";
  const commands = new Map<Socket, string>();
  const replies = ["+PONG", "-ERR synthetic-private-detail", "+OTHER", "+PONG"];
  const server = createServer((socket) => {
    sockets.add(socket);
    socket.on("close", () => sockets.delete(socket));
    socket.on("data", (chunk) => {
      const previous = commands.get(socket) ?? "";
      const received = previous + chunk.toString();
      commands.set(socket, received);
      if (previous.length < hello.length && received.startsWith(hello))
        socket.write("%1\r\n+proto\r\n:3\r\n");
      if (received === hello + ping) socket.write(`${replies.shift()}\r\n`);
    });
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const address = server.address();
  if (!address || typeof address === "string") throw new Error("no port");

  const shared = new Redis({
    host: "127.0.0.1",
    port: address.port,
    lazyConnect: true,
  });
  vi.useFakeTimers({ toFake: ["setInterval", "clearInterval", "Date"] });
  const stop = startRedisProbe(shared);
  try {
    await vi.waitFor(() => expect(commands.size).toBe(1));
    await vi.waitFor(() => expect(sockets.size).toBe(0));
    const first = await lastSuccess();
    expect(first).toBeGreaterThan(0);
    for (const count of [1, 2]) {
      vi.advanceTimersByTime(30_000);
      await vi.waitFor(async () => expect(await failures()).toBe(count));
      expect(await lastSuccess()).toBe(first);
    }
    vi.advanceTimersByTime(30_000);
    await vi.waitFor(async () =>
      expect(await lastSuccess()).toBeGreaterThan(first!),
    );
    expect(await failures()).toBe(2);
    expect(await registry.metrics()).not.toContain("synthetic-private-detail");
    expect([...commands.values()]).toEqual(Array(4).fill(hello + ping));
    expect(shared.status).toBe("wait");
  } finally {
    stop();
    for (const socket of sockets) socket.destroy();
    server.close();
    shared.disconnect();
  }
});

it.each(["connect", "ping"] as const)(
  "bounds a stalled %s and cancels the next attempt on shutdown",
  async (step) => {
    vi.useFakeTimers();
    const shared = new Redis({ lazyConnect: true });
    const duplicate = vi.spyOn(shared, "duplicate");
    const clients = [0, 1].map(() => {
      const client = new Redis({ lazyConnect: true });
      const connect = vi.spyOn(client, "connect").mockResolvedValue(undefined);
      const ping = vi.spyOn(client, "ping");
      const disconnect = vi
        .spyOn(client, "disconnect")
        .mockImplementation(() => {});
      if (step === "connect") connect.mockReturnValue(new Promise(() => {}));
      else ping.mockReturnValue(new Promise(() => {}));
      duplicate.mockReturnValueOnce(client);
      return { ping, disconnect };
    });

    const stop = startRedisProbe(shared);
    await vi.advanceTimersByTimeAsync(3_000);
    expect(await failures()).toBe(1);
    expect(await lastSuccess()).toBe(0);
    expect(duplicate).toHaveBeenCalledWith(
      expect.objectContaining({
        retryStrategy: null,
        enableOfflineQueue: false,
        lazyConnect: true,
      }),
    );
    await vi.advanceTimersByTimeAsync(27_000);
    stop();
    await vi.advanceTimersByTimeAsync(60_000);
    expect(duplicate).toHaveBeenCalledTimes(2);
    for (const { ping, disconnect } of clients) {
      expect(ping).toHaveBeenCalledTimes(step === "connect" ? 0 : 1);
      expect(disconnect).toHaveBeenCalledExactlyOnceWith(false);
    }
    expect(await failures()).toBe(1);
    expect(vi.getTimerCount()).toBe(0);
  },
);
