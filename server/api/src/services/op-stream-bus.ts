import { EventEmitter } from "node:events";

import type { Redis } from "ioredis";

import {
  closeRedisClient,
  createRedisClient,
  sanitizeRedisError,
  validateRedisUrl,
} from "../cache/backend.js";
import { log } from "../telemetry/log.js";

export { validateRedisUrl };

/** One streaming token delta (or an internal `eof` wake-up marker). */
export interface StreamChunk {
  index: number;
  delta_tokens: number[];
  delta_text: string;
  delta_logprobs?: number[] | undefined;
  done?: boolean | undefined;
  /** Internal terminal wake-up marker; never emitted as an SSE `delta` frame. */
  eof?: boolean | undefined;
}

export interface StreamEntry {
  id: string;
  chunk: StreamChunk;
}

export interface AppendChunkOptions {
  /** Optional 1-based monotonic start sequence for atomic cross-replica dedup. */
  startSeq?: number | undefined;
  /** Optional max total chunks accepted for this op across all batches. */
  maxChunks?: number | undefined;
}

export interface OpStreamBus {
  append(
    opId: string,
    chunks: readonly StreamChunk[],
    options?: AppendChunkOptions,
  ): Promise<string[]>;
  read(
    opId: string,
    afterId: string,
    blockMs: number,
    signal?: AbortSignal,
  ): Promise<StreamEntry[]>;
  close(): Promise<void>;
}

export const DEFAULT_OP_STREAM_TTL_SECONDS = 300;
export const DEFAULT_OP_STREAM_MAX_LEN = 2_000;
export const DEFAULT_OP_STREAM_READ_COUNT = 64;
export const DEFAULT_MEMORY_MAX_OPS = 4_096;

const STREAM_KEY_PREFIX = "grad:op-stream:";
const REDIS_STREAM_ID_RE = /^(\d{1,20})-(\d{1,20})$/;
const UINT64_MAX = 0xffff_ffff_ffff_ffffn;
const MAX_IDLE_READERS = 16;
const CLOSE_EVENT = "__close__";

/**
 * Atomic cross-replica `start_seq` deduplication + `maxChunks` cap + `XADD` + `EXPIRE`.
 *
 * KEYS[1] = stream key (`grad:op-stream:<opId>`)
 * KEYS[2] = state hash key (`grad:op-stream-seq:<opId>`)
 * ARGV[1] = maxLen (string for XADD MAXLEN ~)
 * ARGV[2] = ttlSeconds
 * ARGV[3] = startSeq ("-1" when omitted)
 * ARGV[4] = maxChunks ("-1" when unbounded)
 * ARGV[5..] = JSON-serialized StreamChunk payloads
 */
const APPEND_DEDUP_LUA = `
local streamKey = KEYS[1]
local stateKey = KEYS[2]
local maxLen = ARGV[1]
local ttl = tonumber(ARGV[2])
local startSeq = tonumber(ARGV[3])
local maxChunks = tonumber(ARGV[4])

local cur = redis.call("HMGET", stateKey, "maxSeq", "count")
local maxSeq = tonumber(cur[1]) or 0
local count = tonumber(cur[2]) or 0

local ids = {}
local n = #ARGV - 4

if startSeq >= 0 then
  for i = 1, n do
    local seq = startSeq + (i - 1)
    if seq > maxSeq and (maxChunks < 0 or seq <= maxChunks) then
      local id = redis.call("XADD", streamKey, "MAXLEN", "~", maxLen, "*", "payload", ARGV[4 + i])
      table.insert(ids, id)
      maxSeq = seq
      count = count + 1
    end
  end
else
  for i = 1, n do
    if maxChunks >= 0 and count >= maxChunks then
      break
    end
    local id = redis.call("XADD", streamKey, "MAXLEN", "~", maxLen, "*", "payload", ARGV[4 + i])
    table.insert(ids, id)
    count = count + 1
    if count > maxSeq then
      maxSeq = count
    end
  end
end

if #ids > 0 then
  redis.call("HSET", stateKey, "maxSeq", tostring(maxSeq), "count", tostring(count))
  redis.call("EXPIRE", streamKey, ttl)
  redis.call("EXPIRE", stateKey, ttl)
end

return ids
`;

/** True iff `value` is a valid Redis/Valkey Stream ID (`<u64>-<u64>`). */
export const isValidRedisStreamId = (value: string): boolean => {
  const match = REDIS_STREAM_ID_RE.exec(value);
  if (!match?.[1] || !match[2]) return false;

  return BigInt(match[1]) <= UINT64_MAX && BigInt(match[2]) <= UINT64_MAX;
};

const parseMemoryAfterSeq = (afterId: string): number => {
  const trimmed = afterId.trim();
  if (!trimmed || trimmed === "0" || trimmed === "0-0") return 0;
  if (/^\d+$/.test(trimmed)) {
    const n = Number.parseInt(trimmed, 10);

    return Number.isSafeInteger(n) && n > 0 ? n : 0;
  }
  const zeroPrefixed = /^0-(\d+)$/.exec(trimmed);
  if (zeroPrefixed?.[1]) {
    const n = Number.parseInt(zeroPrefixed[1], 10);

    return Number.isSafeInteger(n) && n > 0 ? n : 0;
  }

  return 0;
};

const normalizeRedisCursor = (afterId: string): string => {
  const trimmed = afterId.trim();
  if (!trimmed || trimmed === "0" || trimmed === "0-0") return "0-0";

  return isValidRedisStreamId(trimmed) ? trimmed : "0-0";
};

const parseChunkPayload = (raw: string): StreamChunk | null => {
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return null;
    }

    return parsed as StreamChunk;
  } catch {
    return null;
  }
};

type RawXReadResponse = Array<[string, Array<[string, string[]]>]> | null;

const parseXReadEntries = (raw: RawXReadResponse): StreamEntry[] => {
  if (!raw || raw.length === 0) return [];
  const entries: StreamEntry[] = [];
  for (const [, streamEntries] of raw) {
    for (const [id, fields] of streamEntries) {
      let payloadRaw: string | undefined;
      for (let i = 0; i + 1 < fields.length; i += 2) {
        if (fields[i] === "payload") {
          payloadRaw = fields[i + 1];
          break;
        }
      }
      if (!payloadRaw) continue;
      const chunk = parseChunkPayload(payloadRaw);
      if (chunk) entries.push({ id, chunk });
    }
  }

  return entries;
};

interface MemoryBucket {
  entries: StreamEntry[];
  nextSeq: number;
  maxClientSeq: number;
  acceptedCount: number;
  expiresAt: number;
}

export interface MemoryOpStreamBusOptions {
  ttlSeconds?: number | undefined;
  maxLen?: number | undefined;
  readCount?: number | undefined;
  maxOps?: number | undefined;
  now?: (() => number) | undefined;
}

/**
 * In-memory per-op stream bus used when `REDIS_URL` is unset (single-replica
 * local dev and unit tests). Bounded by per-op length, max tracked ops, and TTL.
 */
export const createMemoryOpStreamBus = (
  options: MemoryOpStreamBusOptions = {},
): OpStreamBus => {
  const ttlMs = (options.ttlSeconds ?? DEFAULT_OP_STREAM_TTL_SECONDS) * 1_000;
  const maxLen = options.maxLen ?? DEFAULT_OP_STREAM_MAX_LEN;
  const readCount = options.readCount ?? DEFAULT_OP_STREAM_READ_COUNT;
  const maxOps = options.maxOps ?? DEFAULT_MEMORY_MAX_OPS;
  const now = options.now ?? (() => Date.now());

  const buckets = new Map<string, MemoryBucket>();
  const emitter = new EventEmitter();
  emitter.setMaxListeners(0);
  let closed = false;

  const sweepExpired = () => {
    const t = now();
    for (const [key, bucket] of buckets) {
      if (bucket.expiresAt <= t) buckets.delete(key);
    }
  };

  const sweepTimer = setInterval(sweepExpired, 60_000);
  sweepTimer.unref();

  const sliceAfter = (opId: string, afterSeq: number): StreamEntry[] => {
    const bucket = buckets.get(opId);
    if (!bucket) return [];
    if (bucket.expiresAt <= now()) {
      buckets.delete(opId);

      return [];
    }
    const out: StreamEntry[] = [];
    for (const entry of bucket.entries) {
      if (Number(entry.id) > afterSeq) {
        out.push(entry);
        if (out.length >= readCount) break;
      }
    }

    return out;
  };

  return {
    append: async (opId, chunks, appendOptions) => {
      if (closed || chunks.length === 0) return [];
      const t = now();
      let bucket = buckets.get(opId);
      if (bucket && bucket.expiresAt <= t) {
        buckets.delete(opId);
        bucket = undefined;
      }

      const existing = bucket !== undefined;
      const target: MemoryBucket = bucket ?? {
        entries: [],
        nextSeq: 0,
        maxClientSeq: 0,
        acceptedCount: 0,
        expiresAt: t + ttlMs,
      };

      const ids: string[] = [];
      const tracked =
        appendOptions !== undefined &&
        (appendOptions.startSeq !== undefined ||
          appendOptions.maxChunks !== undefined);

      if (tracked) {
        const maxChunks = appendOptions.maxChunks;
        if (appendOptions.startSeq !== undefined) {
          for (let i = 0; i < chunks.length; i += 1) {
            const seq = appendOptions.startSeq + i;
            const chunk = chunks[i];
            if (
              !chunk ||
              seq <= target.maxClientSeq ||
              (maxChunks !== undefined && seq > maxChunks)
            ) {
              continue;
            }
            target.nextSeq += 1;
            const id = String(target.nextSeq);
            target.entries.push({ id, chunk });
            ids.push(id);
            target.maxClientSeq = seq;
            target.acceptedCount += 1;
          }
        } else {
          for (const chunk of chunks) {
            if (maxChunks !== undefined && target.acceptedCount >= maxChunks) {
              break;
            }
            target.nextSeq += 1;
            const id = String(target.nextSeq);
            target.entries.push({ id, chunk });
            ids.push(id);
            target.acceptedCount += 1;
            target.maxClientSeq = Math.max(
              target.maxClientSeq,
              target.acceptedCount,
            );
          }
        }
      } else {
        for (const chunk of chunks) {
          target.nextSeq += 1;
          const id = String(target.nextSeq);
          target.entries.push({ id, chunk });
          ids.push(id);
        }
      }

      if (ids.length === 0) return [];

      if (!existing && buckets.size >= maxOps) {
        sweepExpired();
        while (buckets.size >= maxOps) {
          const oldest = buckets.keys().next().value;
          if (oldest === undefined) break;
          buckets.delete(oldest);
        }
      }
      if (existing) buckets.delete(opId);
      target.expiresAt = t + ttlMs;
      buckets.set(opId, target);

      if (target.entries.length > maxLen) {
        target.entries = target.entries.slice(target.entries.length - maxLen);
      }
      emitter.emit(opId);

      return ids;
    },

    read: async (opId, afterId, blockMs, signal) => {
      if (closed || signal?.aborted) return [];
      const afterSeq = parseMemoryAfterSeq(afterId);
      const immediate = sliceAfter(opId, afterSeq);
      if (immediate.length > 0 || blockMs <= 0) return immediate;

      await new Promise<void>((resolve) => {
        let settled = false;
        let timer: NodeJS.Timeout | undefined;
        const done = () => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          emitter.off(opId, done);
          emitter.off(CLOSE_EVENT, done);
          signal?.removeEventListener("abort", done);
          resolve();
        };
        emitter.once(opId, done);
        emitter.once(CLOSE_EVENT, done);
        signal?.addEventListener("abort", done, { once: true });
        timer = setTimeout(done, blockMs);
        timer.unref();
        // Re-check after registering listeners so a concurrent append is never missed.
        if (
          closed ||
          signal?.aborted ||
          sliceAfter(opId, afterSeq).length > 0
        ) {
          done();
        }
      });

      if (closed || signal?.aborted) return [];

      return sliceAfter(opId, afterSeq);
    },

    close: async () => {
      closed = true;
      clearInterval(sweepTimer);
      emitter.emit(CLOSE_EVENT);
      buckets.clear();
    },
  };
};

export interface RedisOpStreamBusOptions {
  /** Existing shared Redis client; when omitted, `url` creates an owned client. */
  client?: Redis | undefined;
  url?: string | undefined;
  caFile?: string | undefined;
  ttlSeconds?: number | undefined;
  maxLen?: number | undefined;
  readCount?: number | undefined;
  keyPrefix?: string | undefined;
}

/**
 * Redis / Valkey Streams implementation of `OpStreamBus` (`XADD` + `XREAD BLOCK`).
 * Safe across multi-replica API deployments (including atomic `start_seq`
 * deduplication via Lua); credentials in `url` are scrubbed from all logs and
 * errors.
 */
export const createRedisOpStreamBus = (
  options: RedisOpStreamBusOptions,
): OpStreamBus => {
  const ttlSeconds = options.ttlSeconds ?? DEFAULT_OP_STREAM_TTL_SECONDS;
  const maxLen = options.maxLen ?? DEFAULT_OP_STREAM_MAX_LEN;
  const readCount = options.readCount ?? DEFAULT_OP_STREAM_READ_COUNT;
  const keyPrefix = options.keyPrefix ?? STREAM_KEY_PREFIX;

  const attachErrorHandler = (conn: Redis, role: string) => {
    conn.on("error", (error: unknown) => {
      if (closed) return;
      log("warn", `redis op-stream ${role} error`, {
        error: sanitizeRedisError(error),
      });
    });
  };

  let closed = false;
  const ownsClient = options.client === undefined;
  const client =
    options.client ??
    (() => {
      if (!options.url) {
        throw new Error("RedisOpStreamBus requires either `client` or `url`.");
      }

      return createRedisClient({ url: options.url, caFile: options.caFile });
    })();

  const idleReaders: Redis[] = [];
  const activeReaders = new Set<Redis>();

  const acquireReader = (): Redis => {
    while (idleReaders.length > 0) {
      const candidate = idleReaders.pop() as Redis;
      if (
        candidate.status === "ready" ||
        candidate.status === "connect" ||
        candidate.status === "connecting"
      ) {
        return candidate;
      }
      candidate.disconnect(false);
    }
    const reader = client.duplicate({
      commandTimeout: undefined,
      maxRetriesPerRequest: 1,
      enableOfflineQueue: true,
      retryStrategy: () => null,
    });
    attachErrorHandler(reader, "reader");

    return reader;
  };

  const releaseReader = (reader: Redis, healthy: boolean) => {
    activeReaders.delete(reader);
    if (healthy && !closed && idleReaders.length < MAX_IDLE_READERS) {
      idleReaders.push(reader);
    } else {
      reader.disconnect(false);
    }
  };

  const keyOf = (opId: string): string => `${keyPrefix}${opId}`;
  const stateKeyOf = (opId: string): string => `${keyPrefix}seq:${opId}`;

  return {
    append: async (opId, chunks, appendOptions) => {
      if (closed || chunks.length === 0) return [];
      const key = keyOf(opId);

      const tracked =
        appendOptions !== undefined &&
        (appendOptions.startSeq !== undefined ||
          appendOptions.maxChunks !== undefined);

      if (tracked) {
        const startSeq =
          appendOptions.startSeq !== undefined
            ? String(appendOptions.startSeq)
            : "-1";
        const maxChunks =
          appendOptions.maxChunks !== undefined
            ? String(appendOptions.maxChunks)
            : "-1";
        const payloads = chunks.map((chunk) => JSON.stringify(chunk));

        try {
          const rawIds = (await client.eval(
            APPEND_DEDUP_LUA,
            2,
            key,
            stateKeyOf(opId),
            String(maxLen),
            String(ttlSeconds),
            startSeq,
            maxChunks,
            ...payloads,
          )) as unknown;

          return Array.isArray(rawIds)
            ? rawIds.filter((id): id is string => typeof id === "string")
            : [];
        } catch (error) {
          throw sanitizeRedisError(error);
        }
      }

      const pipe = client.pipeline();
      for (const chunk of chunks) {
        pipe.xadd(
          key,
          "MAXLEN",
          "~",
          String(maxLen),
          "*",
          "payload",
          JSON.stringify(chunk),
        );
      }
      pipe.expire(key, ttlSeconds);

      let results: [error: Error | null, result: unknown][] | null;
      try {
        results = await pipe.exec();
      } catch (error) {
        throw sanitizeRedisError(error);
      }
      if (!results) return [];

      const ids: string[] = [];
      for (let i = 0; i < chunks.length; i += 1) {
        const pair = results[i];
        if (!pair) continue;
        const [err, id] = pair;
        if (err) throw sanitizeRedisError(err);
        if (typeof id === "string") ids.push(id);
      }
      const expirePair = results[chunks.length];
      if (expirePair?.[0]) throw sanitizeRedisError(expirePair[0]);

      return ids;
    },

    read: async (opId, afterId, blockMs, signal) => {
      if (closed || signal?.aborted) return [];
      const key = keyOf(opId);
      const cursor = normalizeRedisCursor(afterId);

      if (blockMs <= 0) {
        try {
          const raw = (await client.xread(
            "COUNT",
            readCount,
            "STREAMS",
            key,
            cursor,
          )) as RawXReadResponse;

          return parseXReadEntries(raw);
        } catch (error) {
          if (closed || signal?.aborted) return [];
          throw sanitizeRedisError(error);
        }
      }

      const effectiveBlockMs = Math.max(1, Math.floor(blockMs));
      const reader = acquireReader();
      activeReaders.add(reader);
      let aborted = false;
      let timedOut = false;
      const onAbort = () => {
        aborted = true;
        activeReaders.delete(reader);
        reader.disconnect(false);
      };
      signal?.addEventListener("abort", onAbort, { once: true });
      const guard = setTimeout(() => {
        timedOut = true;
        activeReaders.delete(reader);
        reader.disconnect(false);
      }, effectiveBlockMs + 5_000);
      guard.unref();

      try {
        if (closed || signal?.aborted) {
          onAbort();

          return [];
        }
        const raw = (await reader.xread(
          "COUNT",
          readCount,
          "BLOCK",
          effectiveBlockMs,
          "STREAMS",
          key,
          cursor,
        )) as RawXReadResponse;
        releaseReader(reader, !aborted && !timedOut);

        return aborted || timedOut || closed ? [] : parseXReadEntries(raw);
      } catch (error) {
        releaseReader(reader, false);
        if (aborted || timedOut || closed || signal?.aborted) return [];
        throw sanitizeRedisError(error);
      } finally {
        clearTimeout(guard);
        signal?.removeEventListener("abort", onAbort);
      }
    },

    close: async () => {
      if (closed) return;
      closed = true;
      for (const reader of activeReaders) reader.disconnect(false);
      activeReaders.clear();
      while (idleReaders.length > 0) {
        idleReaders.pop()?.disconnect(false);
      }
      if (ownsClient) {
        await closeRedisClient(client);
      }
    },
  };
};

export interface OpStreamBusConfig {
  redisUrl?: string | undefined;
  caFile?: string | undefined;
}

export const createOpStreamBus = (
  config: OpStreamBusConfig = {},
): OpStreamBus =>
  config.redisUrl
    ? createRedisOpStreamBus({ url: config.redisUrl, caFile: config.caFile })
    : createMemoryOpStreamBus();
