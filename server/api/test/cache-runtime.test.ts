import { execFile } from "node:child_process";
import { randomBytes } from "node:crypto";
import { promisify } from "node:util";

import { Redis } from "ioredis";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";

import { hashApiKey } from "../src/adapters.js";
import {
  createEphemeralRuntime,
  createMemoryLeaderLock,
  createMemoryNotifyBus,
  createMemoryWorkerPresence,
  createRedisClient,
  createRedisLeaderLock,
  createRedisNotifyBus,
  createRedisWorkerPresence,
  closeRedisClient,
  MemoryCacheBackend,
  ReadThroughCache,
  RedisCacheBackend,
  type CacheBackend,
} from "../src/cache/index.js";
import { createRedisOpStreamBus } from "../src/services/op-stream-bus.js";
import { metrics } from "../src/telemetry/metrics.js";
import { ManualClock } from "./fixtures/clock.js";
import { createTestStore, sql } from "./fixtures/postgres.js";

const exec = promisify(execFile);

const VALKEY_IMAGE =
  "valkey/valkey:8-alpine@sha256:9971099af41c36e887aabdfe22b80c0fe45df949163dfc9cb434febc57cfc3fc";

const startThrowawayValkey = async (): Promise<{
  url: string;
  stop: () => Promise<void>;
}> => {
  const external = process.env.GRAD_TEST_REDIS_URL?.trim();
  if (external) {
    return { url: external, stop: async () => undefined };
  }
  const name = `grad-test-cache-valkey-${process.pid}-${randomBytes(4).toString("hex")}`;
  await exec("docker", [
    "run",
    "-d",
    "--rm",
    "--name",
    name,
    "--memory=128m",
    "-p",
    "127.0.0.1:0:6379",
    VALKEY_IMAGE,
    "valkey-server",
    "--save",
    "",
    "--appendonly",
    "no",
    "--maxmemory",
    "64mb",
    "--maxmemory-policy",
    "allkeys-lru",
  ]);
  const stop = async () => {
    await exec("docker", ["rm", "-f", name]).catch(() => undefined);
  };
  try {
    const { stdout } = await exec("docker", ["port", name, "6379/tcp"]);
    const hostPort = stdout.trim().split("\n")[0]?.trim();
    if (!hostPort) throw new Error(`No port published for ${name}`);
    const url = `redis://${hostPort}`;
    const probe = new Redis(url, { maxRetriesPerRequest: 1 });
    probe.on("error", () => undefined);
    try {
      const deadline = Date.now() + 15_000;
      while (Date.now() < deadline) {
        try {
          if ((await probe.ping()) === "PONG") {
            return { url, stop };
          }
        } catch {
          await new Promise((r) => setTimeout(r, 150));
        }
      }
      throw new Error(`Valkey ${name} at ${url} did not answer PING`);
    } finally {
      probe.disconnect(false);
    }
  } catch (error) {
    await stop();
    throw error;
  }
};

describe("ReadThroughCache (in-memory)", () => {
  it("caches positives and negatives, deduplicates concurrent loads, and honors hard expiresAt", async () => {
    const clock = new ManualClock();
    const backend = new MemoryCacheBackend({ clock });
    let hits = 0;
    let misses = 0;
    const cache = new ReadThroughCache<{ name: string; expMs: number | null }>({
      namespace: "unit",
      backend,
      clock,
      ttlMs: 30_000,
      negativeTtlMs: 5_000,
      expiresAt: (v) => v.expMs,
      onHit: () => {
        hits += 1;
      },
      onMiss: () => {
        misses += 1;
      },
    });

    // Concurrent misses share one loader call.
    let loads = 0;
    const loader = async () => {
      loads += 1;
      await new Promise((r) => setTimeout(r, 20));

      return { name: "alice", expMs: clock.now().getTime() + 10_000 };
    };
    const [a, b, c] = await Promise.all([
      cache.get("k1", loader),
      cache.get("k1", loader),
      cache.get("k1", loader),
    ]);
    expect(loads).toBe(1);
    expect(a?.name).toBe("alice");
    expect(b?.name).toBe("alice");
    expect(c?.name).toBe("alice");

    // Cache hit within expiresAt.
    expect((await cache.get("k1", loader))?.name).toBe("alice");
    expect(loads).toBe(1);
    expect(hits).toBe(1);
    expect(misses).toBe(3);

    // Past the value's own expiresAt (10s < ttlMs 30s) -> must reload.
    clock.advanceSeconds(11);
    expect((await cache.get("k1", loader))?.name).toBe("alice");
    expect(loads).toBe(2);

    // Negative caching for 5s.
    let nullLoads = 0;
    const nullLoader = async () => {
      nullLoads += 1;

      return null;
    };
    expect(await cache.get("missing", nullLoader)).toBeNull();
    expect(await cache.get("missing", nullLoader)).toBeNull();
    expect(nullLoads).toBe(1);

    clock.advanceSeconds(6);
    expect(await cache.get("missing", nullLoader)).toBeNull();
    expect(nullLoads).toBe(2);
  });

  it("serves stale on configured errors up to staleTtlMs and never past hard expiresAt", async () => {
    const clock = new ManualClock();
    const backend = new MemoryCacheBackend({ clock });
    let stales = 0;
    const cache = new ReadThroughCache<{ id: string; expMs: number }>({
      namespace: "stale",
      backend,
      clock,
      ttlMs: 5_000,
      staleTtlMs: 60_000,
      expiresAt: (v) => v.expMs,
      serveStaleOnError: (err) =>
        err instanceof Error && err.message === "db_down",
      onStale: () => {
        stales += 1;
      },
    });

    const expMs = clock.now().getTime() + 30_000;
    await cache.get("u1", async () => ({ id: "u1", expMs }));

    // Fresh TTL expires at 5s; loader fails transiently -> serves stale.
    clock.advanceSeconds(10);
    const served = await cache.get("u1", async () => {
      throw new Error("db_down");
    });
    expect(served?.id).toBe("u1");
    expect(stales).toBe(1);

    // Non-matching error still propagates.
    await expect(
      cache.get("u1", async () => {
        throw new Error("fatal_bug");
      }),
    ).rejects.toThrow("fatal_bug");

    // Past the entry's hard expiresAt (30s), stale returns null instead of expired value.
    clock.advanceSeconds(25);
    const expired = await cache.get("u1", async () => {
      throw new Error("db_down");
    });
    expect(expired).toBeNull();
  });

  it("does not cache an in-flight load if invalidate() runs concurrently", async () => {
    const clock = new ManualClock();
    const backend = new MemoryCacheBackend({ clock });
    const cache = new ReadThroughCache<string>({
      namespace: "race",
      backend,
      clock,
      ttlMs: 30_000,
    });

    let releaseLoad!: () => void;
    const gate = new Promise<void>((r) => {
      releaseLoad = r;
    });
    const loadPromise = cache.get("revoked-key", async () => {
      await gate;

      return "active-before-revoke";
    });
    await new Promise((r) => setTimeout(r, 10));
    await cache.invalidate("revoked-key");

    // A request arriving after invalidate must NOT join the pre-invalidate in-flight promise.
    const postRevoke = await cache.get("revoked-key", async () => null);
    expect(postRevoke).toBeNull();

    releaseLoad();

    expect(await loadPromise).toBe("active-before-revoke");
    // Must NOT be cached after concurrent invalidate.
    expect(await cache.getOrNull("revoked-key")).toBeUndefined();
  });

  it("never lets negative lookups evict positive stale entries and fails open on corrupt payloads", async () => {
    const clock = new ManualClock();
    const backend = new MemoryCacheBackend({ clock });
    const cache = new ReadThroughCache<{ role: string }>({
      namespace: "validated",
      backend,
      clock,
      ttlMs: 5_000,
      negativeTtlMs: 5_000,
      staleTtlMs: 60_000,
      maxStaleEntries: 2,
      serveStaleOnError: () => true,
      validate: (raw) =>
        raw &&
        typeof raw === "object" &&
        typeof (raw as { role?: unknown }).role === "string"
          ? (raw as { role: string })
          : undefined,
    });

    expect(await cache.get("real", async () => ({ role: "admin" }))).toEqual({
      role: "admin",
    });
    // Flood negative keys past maxStaleEntries: real key must remain in stale backup.
    for (let i = 0; i < 5; i += 1) {
      expect(await cache.get(`bad-${i}`, async () => null)).toBeNull();
    }
    clock.advanceSeconds(6);
    expect(
      await cache.get("real", async () => {
        throw new Error("db_down");
      }),
    ).toEqual({ role: "admin" });

    // Corrupt entry in backend fails validation and triggers a live reload.
    await backend.set(
      "validated:corrupt",
      JSON.stringify({ v: { bad: 1 } }),
      60_000,
    );
    expect(await cache.get("corrupt", async () => ({ role: "fresh" }))).toEqual(
      { role: "fresh" },
    );
  });

  it("fails open when the cache backend rejects", async () => {
    const clock = new ManualClock();
    const brokenBackend: CacheBackend = {
      get: async () => null,
      set: async () => undefined,
      del: async () => undefined,
    };
    const cache = new ReadThroughCache<string>({
      namespace: "failopen",
      backend: brokenBackend,
      clock,
      ttlMs: 10_000,
    });
    expect(await cache.get("k", async () => "live-value")).toBe("live-value");
  });
});

describe("Memory WorkerPresence, NotifyBus & LeaderLock", () => {
  it("tracks online workers, heartbeat stats, notify pub/sub, and leader lock", async () => {
    const clock = new ManualClock();
    const workers = createMemoryWorkerPresence(clock);
    await workers.seeWorker({
      id: "w-24",
      kinds: ["train"],
      device: "gpu",
      gpuMemoryGb: 24,
      now: clock.now(),
    });
    await workers.seeWorker({
      id: "w-80",
      kinds: ["train"],
      device: "gpu",
      gpuMemoryGb: 80,
      now: clock.now(),
    });
    expect(await workers.smallestTrainGpuGb(clock.now())).toBe(24);

    await workers.recordJobStats(
      "run_1",
      1,
      "train",
      { phase: "training", tokens_per_second: 1200 },
      120,
      clock.now(),
    );
    expect((await workers.getJobStats("run_1", 1))?.phase).toBe("training");
    expect(await workers.getJobStats("run_1", 2)).toBeNull();
    clock.advanceSeconds(121);
    expect(await workers.getJobStats("run_1", 1)).toBeNull();
    await workers.recordJobStats(
      "run_1",
      1,
      "train",
      { phase: "training" },
      120,
      clock.now(),
    );
    await workers.clearJobStats("run_1");
    expect(await workers.getJobStats("run_1", 1)).toBeNull();

    const notify = createMemoryNotifyBus();
    let woke = 0;
    const unsub = notify.subscribe("job", "run_1", () => {
      woke += 1;
    });
    notify.publish("job", "run_1");
    notify.publish("job", "run_2");
    await new Promise((r) => setTimeout(r, 10));
    expect(woke).toBe(1);
    unsub();
    await notify.close();

    const lock = createMemoryLeaderLock(clock);
    const res = await lock.tryRun("step", 1_000, async () => 42, {
      holdForTtl: true,
    });
    expect(res).toBe(42);
    expect(await lock.tryRun("step", 1_000, async () => 99)).toBeNull();
    clock.advanceSeconds(2);
    expect(await lock.tryRun("step", 1_000, async () => 99)).toBe(99);
  });
});

describe("Redis/Valkey EphemeralRuntime (live Valkey 8 + Postgres)", () => {
  let valkeyUrl = "";
  let stopValkey: (() => Promise<void>) | null = null;
  let adminRedis: Redis;

  beforeAll(async () => {
    const started = await startThrowawayValkey();
    valkeyUrl = started.url;
    stopValkey = started.stop;
    adminRedis = new Redis(valkeyUrl, { maxRetriesPerRequest: 3 });
    adminRedis.on("error", () => undefined);
  });

  afterAll(async () => {
    if (adminRedis) adminRedis.disconnect(false);
    if (stopValkey) await stopValkey();
  });

  it("probes a fresh Valkey connection without closing the shared client", async () => {
    const runtime = createEphemeralRuntime({
      redisUrl: valkeyUrl,
      clock: new ManualClock(),
    });
    metrics.redisProbeLastSuccess.reset();
    metrics.redisProbeFailures.reset();
    const stop = runtime.startRedisProbe?.();
    try {
      expect(stop).toBeDefined();
      await expect
        .poll(
          async () =>
            (await metrics.redisProbeLastSuccess.get()).values[0]?.value,
          { timeout: 4000 },
        )
        .toBeGreaterThan(0);
      expect((await metrics.redisProbeFailures.get()).values[0]?.value).toBe(0);
      stop?.();
      expect(await runtime.ping()).toBe(true);
    } finally {
      stop?.();
      await runtime.close();
    }
  });

  it("shares ReadThroughCache across two replicas and invalidates immediately", async () => {
    const clock = new ManualClock();
    const clientA = createRedisClient({ url: valkeyUrl });
    const clientB = createRedisClient({ url: valkeyUrl });
    try {
      const prefix = `test-rtc-${randomBytes(4).toString("hex")}:`;
      const cacheA = new ReadThroughCache<{ role: string }>({
        namespace: "auth",
        backend: new RedisCacheBackend(clientA, prefix),
        clock,
        ttlMs: 30_000,
      });
      const cacheB = new ReadThroughCache<{ role: string }>({
        namespace: "auth",
        backend: new RedisCacheBackend(clientB, prefix),
        clock,
        ttlMs: 30_000,
      });

      let dbReads = 0;
      const v1 = await cacheA.get("tok1", async () => {
        dbReads += 1;

        return { role: "admin" };
      });
      expect(v1).toEqual({ role: "admin" });
      expect(dbReads).toBe(1);

      // Replica B reads from shared Valkey without calling loader.
      const v2 = await cacheB.get("tok1", async () => {
        dbReads += 1;

        return { role: "other" };
      });
      expect(v2).toEqual({ role: "admin" });
      expect(dbReads).toBe(1);

      // Revocation on Replica A invalidates Replica B immediately.
      await cacheA.invalidate("tok1");
      const v3 = await cacheB.get("tok1", async () => {
        dbReads += 1;

        return null;
      });
      expect(v3).toBeNull();
      expect(dbReads).toBe(2);
    } finally {
      await closeRedisClient(clientA);
      await closeRedisClient(clientB);
    }
  });

  it("shares WorkerPresence and LeaderLock across replicas in Valkey", async () => {
    const clock = new ManualClock();
    const clientA = createRedisClient({ url: valkeyUrl });
    const clientB = createRedisClient({ url: valkeyUrl });
    try {
      const prefix = `test-pres-${randomBytes(4).toString("hex")}:`;
      const presA = createRedisWorkerPresence(clientA, { keyPrefix: prefix });
      const presB = createRedisWorkerPresence(clientB, { keyPrefix: prefix });

      await presA.seeWorker({
        id: "gpu-a",
        kinds: ["train"],
        device: "gpu",
        gpuMemoryGb: 24,
        now: clock.now(),
      });
      await presB.seeWorker({
        id: "gpu-b",
        kinds: ["train"],
        device: "gpu",
        gpuMemoryGb: 80,
        now: clock.now(),
      });
      expect(await presA.smallestTrainGpuGb(clock.now())).toBe(24);
      expect(
        (await presB.listOnline("train", clock.now())).map((w) => w.id).sort(),
      ).toEqual(["gpu-a", "gpu-b"]);

      clock.advanceSeconds(1);
      await presA.touchWorker("gpu-a", clock.now());
      expect(
        (await presB.listOnline("train", clock.now())).find(
          (w) => w.id === "gpu-a",
        )?.lastSeenAtMs,
      ).toBe(clock.now().getTime());

      // Simulate a heartbeat whose read finished before another replica withdrew.
      const stale = await clientA.hget(prefix + "workers:info", "gpu-b");
      expect(stale).toBeTruthy();
      await presB.seeWorker({
        id: "gpu-b",
        kinds: [],
        device: null,
        gpuMemoryGb: null,
        now: clock.now(),
      });
      vi.spyOn(clientA, "hget").mockResolvedValueOnce(stale);
      await presA.touchWorker("gpu-b", clock.now());
      expect(
        (await presB.listOnline("train", clock.now())).map((w) => w.id),
      ).toEqual(["gpu-a"]);

      // A worker reconnecting after >24h idle must NOT be pruned by its own seeWorker call.
      clock.advanceSeconds(90_000);
      await presA.seeWorker({
        id: "gpu-a",
        kinds: ["train"],
        device: "gpu",
        gpuMemoryGb: 24,
        now: clock.now(),
      });
      expect(
        (await presB.listOnline("train", clock.now())).map((w) => w.id),
      ).toEqual(["gpu-a"]);

      await presA.recordJobStats(
        "run_live",
        1,
        "train",
        {
          phase: "training",
          tokens_per_second: 900,
          gpu_memory_used_bytes: 4e9,
          gpu_utilization: 0.75,
        },
        120,
        clock.now(),
      );
      const batch = await presB.getManyJobStats([
        { id: "run_live", attempt: 1 },
      ]);
      expect(batch.get("run_live")?.tokens_per_second).toBe(900);
      expect(batch.get("run_live")?.phase).toBe("training");

      // LeaderLock prevents two replicas from both acquiring the same step.
      const lockPrefix = `test-lock-${randomBytes(4).toString("hex")}:`;
      const lockA = createRedisLeaderLock(clientA, lockPrefix);
      const lockB = createRedisLeaderLock(clientB, lockPrefix);
      let runs = 0;
      const r1 = await lockA.tryRun(
        "gc_events",
        5_000,
        async () => {
          runs += 1;

          return "a";
        },
        { holdForTtl: true },
      );
      const r2 = await lockB.tryRun(
        "gc_events",
        5_000,
        async () => {
          runs += 1;

          return "b";
        },
        { holdForTtl: true },
      );
      expect(r1).toBe("a");
      expect(r2).toBeNull();
      expect(runs).toBe(1);
    } finally {
      await closeRedisClient(clientA);
      await closeRedisClient(clientB);
    }
  });

  it("delivers per-topic NotifyBus wake-ups across replicas without cross-talk", async () => {
    const clientA = createRedisClient({ url: valkeyUrl });
    const clientB = createRedisClient({ url: valkeyUrl });
    const prefix = `test-pub-${randomBytes(4).toString("hex")}:`;
    const busA = createRedisNotifyBus(clientA, { keyPrefix: prefix });
    const busB = createRedisNotifyBus(clientB, { keyPrefix: prefix });
    try {
      const wokeA: string[] = [];
      const wokeB: string[] = [];
      const unsubA = busA.subscribe("job", "job_1", () => wokeA.push("job_1"));
      const unsubB = busB.subscribe("trainer", "tr_1", () =>
        wokeB.push("tr_1"),
      );

      // Wait for subscriber connections to become ready.
      const deadline = Date.now() + 5_000;
      while (
        (!busA.isConnected() || !busB.isConnected()) &&
        Date.now() < deadline
      ) {
        await new Promise((r) => setTimeout(r, 20));
      }
      expect(busA.isConnected()).toBe(true);
      expect(busB.isConnected()).toBe(true);
      // Allow SUBSCRIBE commands to register on Valkey.
      await new Promise((r) => setTimeout(r, 50));

      busB.publish("job", "job_1");
      busB.publish("job", "job_other");
      busA.publish("trainer", "tr_1");

      const waitDeadline = Date.now() + 3_000;
      while (
        (wokeA.length < 1 || wokeB.length < 1) &&
        Date.now() < waitDeadline
      ) {
        await new Promise((r) => setTimeout(r, 20));
      }
      expect(wokeA).toEqual(["job_1"]);
      expect(wokeB).toEqual(["tr_1"]);

      unsubA();
      unsubB();
    } finally {
      await busA.close();
      await busB.close();
      await closeRedisClient(clientA);
      await closeRedisClient(clientB);
    }
  });

  it("deduplicates chunk start_seq and enforces maxChunks atomically across two replicas in Valkey", async () => {
    const clientA = createRedisClient({ url: valkeyUrl });
    const clientB = createRedisClient({ url: valkeyUrl });
    const busA = createRedisOpStreamBus({ client: clientA });
    const busB = createRedisOpStreamBus({ client: clientB });
    try {
      const opId = `op_xrep_${randomBytes(4).toString("hex")}`;
      const ids1 = await busA.append(
        opId,
        [
          { index: 0, delta_tokens: [1], delta_text: "A" },
          { index: 0, delta_tokens: [2], delta_text: "B" },
        ],
        { startSeq: 1, maxChunks: 3 },
      );
      expect(ids1).toHaveLength(2);

      // Retry hitting Replica B with overlapping start_seq: seq 1 & 2 are skipped, seq 3 is accepted, seq 4 exceeds maxChunks (3).
      const ids2 = await busB.append(
        opId,
        [
          { index: 0, delta_tokens: [1], delta_text: "A-dup" },
          { index: 0, delta_tokens: [2], delta_text: "B-dup" },
          { index: 0, delta_tokens: [3], delta_text: "C" },
          { index: 0, delta_tokens: [4], delta_text: "D-overcap" },
        ],
        { startSeq: 1, maxChunks: 3 },
      );
      expect(ids2).toHaveLength(1);

      const entries = await busA.read(opId, "0-0", 0);
      expect(entries.map((e) => e.chunk.delta_text)).toEqual(["A", "B", "C"]);
    } finally {
      await busA.close();
      await busB.close();
      await closeRedisClient(clientA);
      await closeRedisClient(clientB);
    }
  });

  it("caches apiKeys and workerTokens via Valkey, invalidates on revoke, and dropped grad_workers + notify triggers in PG", async () => {
    const clock = new ManualClock();
    const epA = createEphemeralRuntime({ redisUrl: valkeyUrl, clock });
    const epB = createEphemeralRuntime({ redisUrl: valkeyUrl, clock });
    const { store: storeA, dispose: disposeA } = await createTestStore(
      clock,
      epA,
    );
    const { store: storeB, dispose: disposeB } = await createTestStore(
      clock,
      epB,
    );
    try {
      // Confirm migration 0023 dropped grad_workers and the 4 notify triggers.
      const tableCheck = await sql("SELECT to_regclass('grad_workers') AS reg");
      expect(tableCheck[0]?.reg).toBeNull();
      const triggerCheck = await sql(
        `SELECT t.tgname FROM pg_trigger t
          JOIN pg_class c ON c.oid = t.tgrelid
          JOIN pg_namespace n ON n.oid = c.relnamespace
         WHERE n.nspname = current_schema()
           AND t.tgname IN ('grad_job_events_notify', 'grad_jobs_notify', 'grad_trainer_ops_notify', 'grad_trainers_notify')`,
      );
      expect(triggerCheck).toEqual([]);

      // API key cached across replicas and revoked immediately.
      const created = await storeA.apiKeys.create({
        workspaceId: "ws_cache",
        name: "cached-key",
        scopes: ["runs:read"],
      });
      const digest = hashApiKey(created.secret);
      expect((await storeA.apiKeys.findActiveByHash(digest))?.id).toBe(
        created.key.id,
      );
      expect((await storeB.apiKeys.findActiveByHash(digest))?.id).toBe(
        created.key.id,
      );
      await storeA.apiKeys.revoke("ws_cache", created.key.id);
      expect(await storeB.apiKeys.findActiveByHash(digest)).toBeNull();

      // Worker lease token cached across replicas and revoked immediately.
      const tokHash = hashApiKey("gradwt_test_lease_token_1234567890");
      await storeA.workerTokens.create({
        tokenSha256: tokHash,
        hostId: "host-1",
        leaseId: "lease-1",
        kinds: ["train"],
        gpuMemoryGb: 80,
        expiresAt: new Date(clock.now().getTime() + 3_600_000),
        createdBy: "orchestrator:fleet",
        now: clock.now(),
      });
      expect((await storeB.workerTokens.findByHash(tokHash))?.leaseId).toBe(
        "lease-1",
      );
      expect(
        await storeA.workerTokens.revokeLease(
          "lease-1",
          "orchestrator:fleet",
          clock.now(),
        ),
      ).toBe(1);
      expect(
        (await storeB.workerTokens.findByHash(tokHash))?.revokedAt,
      ).not.toBeNull();
    } finally {
      await disposeA();
      await disposeB();
      await epA.close();
      await epB.close();
    }
  });
});
