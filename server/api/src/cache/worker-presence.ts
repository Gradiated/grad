import type { Redis } from "ioredis";
import { z } from "zod";

import type { Clock } from "../clock.js";
import type { JobKind } from "../store/types.js";
import { log } from "../telemetry/log.js";
import { sanitizeRedisError } from "./backend.js";

/** A worker counts as online this long after its last claim poll or heartbeat (or while holding a lease). */
export const WORKER_ONLINE_SECONDS = 60;
const WORKER_STALE_PRUNE_SECONDS = 86_400;
const DEFAULT_JOB_STATS_TTL_SECONDS = 300;

export interface WorkerSighting {
  id: string;
  kinds: readonly JobKind[];
  device: "cpu" | "gpu" | null;
  gpuMemoryGb: number | null;
  capabilities?: readonly string[] | undefined;
  recipes?: readonly string[] | undefined;
  now: Date;
}

export interface OnlineWorker {
  id: string;
  kinds: readonly JobKind[];
  device: "cpu" | "gpu" | null;
  gpuMemoryGb: number | null;
  capabilities?: readonly string[] | undefined;
  recipes?: readonly string[] | undefined;
  lastSeenAtMs: number;
}

export interface JobWorkerStats {
  attempt: number;
  kind: JobKind;
  phase?: string | undefined;
  tokens_per_second?: number | undefined;
  gpu_memory_used_bytes?: number | undefined;
  gpu_utilization?: number | undefined;
  updatedAtMs: number;
}

export interface WorkerPresence {
  /** Records a worker sighting on claim poll (replaces `grad_workers` table). */
  seeWorker(worker: WorkerSighting): Promise<void>;
  /** Refreshes a worker's `lastSeenAt` timestamp on heartbeat (if already seen). */
  touchWorker(id: string, now: Date): Promise<void>;
  /** Online workers capable of `kind` (seen within 60s or holding an active lease). */
  listOnline(
    kind: JobKind,
    now: Date,
    leasedWorkerIds?: ReadonlySet<string>,
  ): Promise<OnlineWorker[]>;
  /** Smallest non-null GPU memory (GB) among online `train` workers, or `null` if none. */
  smallestTrainGpuGb(
    now: Date,
    leasedWorkerIds?: ReadonlySet<string>,
  ): Promise<number | null>;
  /** Stores ephemeral heartbeat stats for a running job attempt (replaces `grad_jobs.payload->'worker_stats'`). */
  recordJobStats(
    jobId: string,
    attempt: number,
    kind: JobKind,
    stats: {
      phase?: string | undefined;
      tokens_per_second?: number | undefined;
      gpu_memory_used_bytes?: number | undefined;
      gpu_utilization?: number | undefined;
    },
    ttlSeconds: number,
    now: Date,
  ): Promise<void>;
  /** Deletes cached stats when a job is claimed, completed, or released. */
  clearJobStats(jobId: string): Promise<void>;
  /** Reads live heartbeat stats for a job (filtered by `attempt` when supplied). */
  getJobStats(jobId: string, attempt?: number): Promise<JobWorkerStats | null>;
  /** Batch reads live heartbeat stats for active leased jobs. */
  getManyJobStats(
    jobs: readonly { id: string; attempt: number }[],
  ): Promise<Map<string, JobWorkerStats>>;
}

const JOB_KIND_SCHEMA = z.enum([
  "train",
  "import",
  "eval",
  "trainer",
  "dataset",
]);

const OnlineWorkerSchema = z.object({
  id: z.string(),
  kinds: z.array(JOB_KIND_SCHEMA),
  device: z.enum(["cpu", "gpu"]).nullable(),
  gpuMemoryGb: z.number().nullable(),
  capabilities: z.array(z.string()).optional(),
  recipes: z.array(z.string()).optional(),
  lastSeenAtMs: z.number(),
});

const JobWorkerStatsSchema = z.object({
  attempt: z.number().int(),
  kind: JOB_KIND_SCHEMA,
  phase: z.string().optional(),
  tokens_per_second: z.number().optional(),
  gpu_memory_used_bytes: z.number().optional(),
  gpu_utilization: z.number().optional(),
  updatedAtMs: z.number(),
});

const smallestGpu = (workers: readonly OnlineWorker[]): number | null => {
  let min: number | null = null;
  for (const w of workers) {
    if (w.gpuMemoryGb === null || w.capabilities?.includes("portable_sft_v1"))
      continue;
    if (min === null || w.gpuMemoryGb < min) min = w.gpuMemoryGb;
  }

  return min;
};

/**
 * In-memory `WorkerPresence` used when `REDIS_URL` is unset (single-replica
 * local dev and unit tests).
 */
export const createMemoryWorkerPresence = (
  clock: Pick<Clock, "now"> = { now: () => new Date() },
): WorkerPresence => {
  const workers = new Map<string, OnlineWorker>();
  const jobStats = new Map<
    string,
    { stats: JobWorkerStats; expiresAtMs: number }
  >();

  const readLiveStats = (
    jobId: string,
    attempt: number | undefined,
    nowMs: number,
  ): JobWorkerStats | null => {
    const entry = jobStats.get(jobId);
    if (!entry) return null;
    if (entry.expiresAtMs <= nowMs) {
      jobStats.delete(jobId);

      return null;
    }
    if (attempt !== undefined && entry.stats.attempt !== attempt) return null;

    return entry.stats;
  };

  const listOnline: WorkerPresence["listOnline"] = async (
    kind,
    now,
    leasedWorkerIds,
  ) => {
    const cutoff = now.getTime() - WORKER_ONLINE_SECONDS * 1_000;
    const staleCutoff = now.getTime() - WORKER_STALE_PRUNE_SECONDS * 1_000;
    const out: OnlineWorker[] = [];

    for (const [id, worker] of workers) {
      const leased = leasedWorkerIds?.has(id) === true;
      if (worker.lastSeenAtMs < staleCutoff && !leased) {
        workers.delete(id);
        continue;
      }
      if (!worker.kinds.includes(kind)) continue;
      if (worker.lastSeenAtMs > cutoff || leased) {
        out.push(worker);
      }
    }

    return out;
  };

  return {
    seeWorker: async ({
      id,
      kinds,
      device,
      gpuMemoryGb,
      capabilities,
      recipes,
      now,
    }) => {
      workers.set(id, {
        id,
        kinds: [...kinds].sort(),
        device,
        gpuMemoryGb,
        capabilities,
        recipes,
        lastSeenAtMs: now.getTime(),
      });
    },

    touchWorker: async (id, now) => {
      const existing = workers.get(id);
      if (existing) {
        existing.lastSeenAtMs = now.getTime();
      }
    },

    listOnline,

    smallestTrainGpuGb: async (now, leasedWorkerIds) =>
      smallestGpu(await listOnline("train", now, leasedWorkerIds)),

    recordJobStats: async (jobId, attempt, kind, stats, ttlSeconds, now) => {
      const nowMs = now.getTime();
      const ttl = Math.max(1, ttlSeconds || DEFAULT_JOB_STATS_TTL_SECONDS);
      if (jobStats.size >= 10_000) {
        for (const [k, v] of jobStats) {
          if (v.expiresAtMs <= nowMs) jobStats.delete(k);
        }
      }
      jobStats.set(jobId, {
        stats: {
          attempt,
          kind,
          ...(stats.phase !== undefined ? { phase: stats.phase } : {}),
          ...(stats.tokens_per_second !== undefined
            ? { tokens_per_second: stats.tokens_per_second }
            : {}),
          ...(stats.gpu_memory_used_bytes !== undefined
            ? { gpu_memory_used_bytes: stats.gpu_memory_used_bytes }
            : {}),
          ...(stats.gpu_utilization !== undefined
            ? { gpu_utilization: stats.gpu_utilization }
            : {}),
          updatedAtMs: nowMs,
        },
        expiresAtMs: nowMs + ttl * 1_000,
      });
    },

    clearJobStats: async (jobId) => {
      jobStats.delete(jobId);
    },

    getJobStats: async (jobId, attempt) =>
      readLiveStats(jobId, attempt, clock.now().getTime()),

    getManyJobStats: async (jobs) => {
      const nowMs = clock.now().getTime();
      const out = new Map<string, JobWorkerStats>();
      for (const { id, attempt } of jobs) {
        const stats = readLiveStats(id, attempt, nowMs);
        if (stats) out.set(id, stats);
      }

      return out;
    },
  };
};

export interface RedisWorkerPresenceOptions {
  keyPrefix?: string | undefined;
}

/**
 * Atomically records a worker sighting and prunes workers whose current score
 * is still `<= staleCutoff` (never pruning the worker being recorded or any
 * worker concurrently refreshed above `staleCutoff`).
 */
const SEE_WORKER_LUA = `
local infoKey = KEYS[1]
local seenKey = KEYS[2]
local workerId = ARGV[1]
local payload = ARGV[2]
local nowMs = tonumber(ARGV[3])
local staleCutoff = tonumber(ARGV[4])
local keyTtl = tonumber(ARGV[5])

-- A heartbeat may refresh only the sighting it read. A newer claim or
-- withdrawal already recorded the current capabilities and timestamp.
if ARGV[6] and redis.call("HGET", infoKey, workerId) ~= ARGV[6] then return 0 end
redis.call("HSET", infoKey, workerId, payload)
redis.call("ZADD", seenKey, nowMs, workerId)

local stale = redis.call("ZRANGEBYSCORE", seenKey, "-inf", staleCutoff, "LIMIT", 0, 100)
for _, id in ipairs(stale) do
  if id ~= workerId then
    redis.call("ZREM", seenKey, id)
    redis.call("HDEL", infoKey, id)
  end
end

redis.call("EXPIRE", infoKey, keyTtl)
redis.call("EXPIRE", seenKey, keyTtl)
return 1
`;

/**
 * Redis/Valkey-backed `WorkerPresence`. Uses a ZSET (`seen`) + Hash (`info`)
 * for online workers (O(online workers), never `KEYS`/`SCAN`) and TTL-expiring
 * string keys for per-job heartbeat stats (`MGET`). Fail-open on transient
 * Redis errors so worker claims and heartbeats never fail.
 */
export const createRedisWorkerPresence = (
  client: Redis,
  options: RedisWorkerPresenceOptions = {},
): WorkerPresence => {
  const prefix = options.keyPrefix ?? "grad:presence:";
  const infoKey = `${prefix}workers:info`;
  const seenKey = `${prefix}workers:seen`;
  const statsKey = (jobId: string) => `${prefix}job-stats:${jobId}`;

  const writeSighting = (record: OnlineWorker, previous?: string) =>
    client.eval(
      SEE_WORKER_LUA,
      2,
      infoKey,
      seenKey,
      record.id,
      JSON.stringify(record),
      String(record.lastSeenAtMs),
      String(record.lastSeenAtMs - WORKER_STALE_PRUNE_SECONDS * 1_000),
      String(WORKER_STALE_PRUNE_SECONDS * 2),
      ...(previous === undefined ? [] : [previous]),
    );

  const parseWorker = (raw: string | null): OnlineWorker | null => {
    if (!raw) return null;
    try {
      const parsed = OnlineWorkerSchema.safeParse(JSON.parse(raw));

      return parsed.success ? parsed.data : null;
    } catch {
      return null;
    }
  };

  const parseStats = (raw: string | null): JobWorkerStats | null => {
    if (!raw) return null;
    try {
      const parsed = JobWorkerStatsSchema.safeParse(JSON.parse(raw));

      return parsed.success ? parsed.data : null;
    } catch {
      return null;
    }
  };

  const listOnline: WorkerPresence["listOnline"] = async (
    kind,
    now,
    leasedWorkerIds,
  ) => {
    const cutoff = now.getTime() - WORKER_ONLINE_SECONDS * 1_000;
    try {
      const recentIds = await client.zrangebyscore(
        seenKey,
        `(${cutoff}`,
        "+inf",
      );
      const idSet = new Set<string>(recentIds);
      if (leasedWorkerIds) {
        for (const id of leasedWorkerIds) idSet.add(id);
      }
      const ids = [...idSet];
      if (ids.length === 0) return [];

      const raws = await client.hmget(infoKey, ...ids);
      const out: OnlineWorker[] = [];
      for (const raw of raws) {
        const w = parseWorker(raw);
        if (!w || !w.kinds.includes(kind)) continue;
        if (w.lastSeenAtMs > cutoff || leasedWorkerIds?.has(w.id)) {
          out.push(w);
        }
      }

      return out;
    } catch (error) {
      log("warn", "redis worker presence listOnline failed", {
        error: sanitizeRedisError(error),
      });

      return [];
    }
  };

  return {
    seeWorker: async ({
      id,
      kinds,
      device,
      gpuMemoryGb,
      capabilities,
      recipes,
      now,
    }) => {
      const nowMs = now.getTime();
      const record: OnlineWorker = {
        id,
        kinds: [...kinds].sort(),
        device,
        gpuMemoryGb,
        capabilities,
        recipes,
        lastSeenAtMs: nowMs,
      };
      try {
        await writeSighting(record);
      } catch (error) {
        log("warn", "redis worker presence seeWorker failed", {
          error: sanitizeRedisError(error),
        });
      }
    },

    touchWorker: async (id, now) => {
      const nowMs = now.getTime();
      try {
        const raw = await client.hget(infoKey, id);
        if (!raw) return;
        const existing = parseWorker(raw);
        if (!existing) return;
        await writeSighting({ ...existing, lastSeenAtMs: nowMs }, raw);
      } catch (error) {
        log("warn", "redis worker presence touchWorker failed", {
          error: sanitizeRedisError(error),
        });
      }
    },

    listOnline,

    smallestTrainGpuGb: async (now, leasedWorkerIds) =>
      smallestGpu(await listOnline("train", now, leasedWorkerIds)),

    recordJobStats: async (jobId, attempt, kind, stats, ttlSeconds, now) => {
      const ttl = Math.max(
        1,
        Math.ceil(ttlSeconds || DEFAULT_JOB_STATS_TTL_SECONDS),
      );
      const record: JobWorkerStats = {
        attempt,
        kind,
        ...(stats.phase !== undefined ? { phase: stats.phase } : {}),
        ...(stats.tokens_per_second !== undefined
          ? { tokens_per_second: stats.tokens_per_second }
          : {}),
        ...(stats.gpu_memory_used_bytes !== undefined
          ? { gpu_memory_used_bytes: stats.gpu_memory_used_bytes }
          : {}),
        ...(stats.gpu_utilization !== undefined
          ? { gpu_utilization: stats.gpu_utilization }
          : {}),
        updatedAtMs: now.getTime(),
      };

      try {
        await client.set(statsKey(jobId), JSON.stringify(record), "EX", ttl);
      } catch (error) {
        log("warn", "redis worker presence recordJobStats failed", {
          error: sanitizeRedisError(error),
        });
      }
    },

    clearJobStats: async (jobId) => {
      try {
        await client.del(statsKey(jobId));
      } catch (error) {
        log("warn", "redis worker presence clearJobStats failed", {
          error: sanitizeRedisError(error),
        });
      }
    },

    getJobStats: async (jobId, attempt) => {
      try {
        const parsed = parseStats(await client.get(statsKey(jobId)));
        if (!parsed) return null;
        if (attempt !== undefined && parsed.attempt !== attempt) return null;

        return parsed;
      } catch (error) {
        log("warn", "redis worker presence getJobStats failed", {
          error: sanitizeRedisError(error),
        });

        return null;
      }
    },

    getManyJobStats: async (jobs) => {
      const out = new Map<string, JobWorkerStats>();
      if (jobs.length === 0) return out;

      try {
        const raws = await client.mget(...jobs.map((j) => statsKey(j.id)));
        for (let i = 0; i < jobs.length; i += 1) {
          const job = jobs[i];
          const parsed = parseStats(raws[i] ?? null);
          if (!job || !parsed || parsed.attempt !== job.attempt) continue;
          out.set(job.id, parsed);
        }
      } catch (error) {
        log("warn", "redis worker presence getManyJobStats failed", {
          error: sanitizeRedisError(error),
        });
      }

      return out;
    },
  };
};
