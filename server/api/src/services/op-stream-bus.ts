import { EventEmitter } from "node:events";
import { readFileSync } from "node:fs";

import { Redis } from "ioredis";

import { log, redactSecrets } from "../telemetry/log.js";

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

export interface OpStreamBus {
  append(opId: string, chunks: readonly StreamChunk[]): Promise<string[]>;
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

/** True iff `value` is a valid Redis/Valkey Stream ID (`<u64>-<u64>`). */
export const isValidRedisStreamId = (value: string): boolean => {
  const match = REDIS_STREAM_ID_RE.exec(value);
  if (!match?.[1] || !match[2]) return false;

  return BigInt(match[1]) <= UINT64_MAX && BigInt(match[2]) <= UINT64_MAX;
};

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

const sanitizeError = (error: unknown): Error => {
  if (error instanceof Error) {
    const clean = new Error(redactSecrets(error.message));
    clean.name = error.name;

    return clean;
  }

  return new Error(redactSecrets(String(error)));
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
    append: async (opId, chunks) => {
      if (closed || chunks.length === 0) return [];
      const t = now();
      let bucket = buckets.get(opId);
      if (bucket && bucket.expiresAt <= t) {
        buckets.delete(opId);
        bucket = undefined;
      }
      if (!bucket) {
        if (buckets.size >= maxOps) {
          sweepExpired();
          while (buckets.size >= maxOps) {
            const oldest = buckets.keys().next().value;
            if (oldest === undefined) break;
            buckets.delete(oldest);
          }
        }
        bucket = { entries: [], nextSeq: 0, expiresAt: t + ttlMs };
      } else {
        buckets.delete(opId);
        bucket.expiresAt = t + ttlMs;
      }
      buckets.set(opId, bucket);

      const ids: string[] = [];
      for (const chunk of chunks) {
        bucket.nextSeq += 1;
        const id = String(bucket.nextSeq);
        bucket.entries.push({ id, chunk });
        ids.push(id);
      }
      if (bucket.entries.length > maxLen) {
        bucket.entries = bucket.entries.slice(bucket.entries.length - maxLen);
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
  url: string;
  caFile?: string | undefined;
  ttlSeconds?: number | undefined;
  maxLen?: number | undefined;
  readCount?: number | undefined;
  keyPrefix?: string | undefined;
}

/**
 * Redis / Valkey Streams implementation of `OpStreamBus` (`XADD` + `XREAD BLOCK`).
 * Safe across multi-replica API deployments; credentials in `url` are scrubbed
 * from all logs and errors.
 */
export const createRedisOpStreamBus = (
  options: RedisOpStreamBusOptions,
): OpStreamBus => {
  const parsed = validateRedisUrl(options.url);
  const ttlSeconds = options.ttlSeconds ?? DEFAULT_OP_STREAM_TTL_SECONDS;
  const maxLen = options.maxLen ?? DEFAULT_OP_STREAM_MAX_LEN;
  const readCount = options.readCount ?? DEFAULT_OP_STREAM_READ_COUNT;
  const keyPrefix = options.keyPrefix ?? STREAM_KEY_PREFIX;

  const tls =
    parsed.protocol === "rediss:"
      ? options.caFile
        ? { ca: readFileSync(options.caFile) }
        : {}
      : undefined;

  const baseOptions = {
    enableReadyCheck: true,
    maxRetriesPerRequest: 3,
    retryStrategy: (times: number) => Math.min(times * 200, 5_000),
    ...(tls ? { tls } : {}),
  };

  const attachErrorHandler = (conn: Redis, role: string) => {
    conn.on("error", (error: unknown) => {
      if (closed) return;
      log("warn", `redis op-stream ${role} error`, {
        error: sanitizeError(error),
      });
    });
  };

  let closed = false;
  const client = new Redis(options.url, baseOptions);
  attachErrorHandler(client, "client");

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

  return {
    append: async (opId, chunks) => {
      if (closed || chunks.length === 0) return [];
      const key = keyOf(opId);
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
        throw sanitizeError(error);
      }
      if (!results) return [];

      const ids: string[] = [];
      for (let i = 0; i < chunks.length; i += 1) {
        const pair = results[i];
        if (!pair) continue;
        const [err, id] = pair;
        if (err) throw sanitizeError(err);
        if (typeof id === "string") ids.push(id);
      }
      const expirePair = results[chunks.length];
      if (expirePair?.[0]) throw sanitizeError(expirePair[0]);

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
          throw sanitizeError(error);
        }
      }

      const reader = acquireReader();
      activeReaders.add(reader);
      let aborted = false;
      const onAbort = () => {
        aborted = true;
        activeReaders.delete(reader);
        reader.disconnect(false);
      };
      signal?.addEventListener("abort", onAbort, { once: true });

      try {
        if (closed || signal?.aborted) {
          onAbort();

          return [];
        }
        const raw = (await reader.xread(
          "COUNT",
          readCount,
          "BLOCK",
          Math.max(1, Math.floor(blockMs)),
          "STREAMS",
          key,
          cursor,
        )) as RawXReadResponse;
        releaseReader(reader, !aborted);

        return aborted || closed ? [] : parseXReadEntries(raw);
      } catch (error) {
        releaseReader(reader, false);
        if (aborted || closed || signal?.aborted) return [];
        throw sanitizeError(error);
      } finally {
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
      if (client.status === "ready") {
        try {
          await Promise.race([
            client.quit(),
            new Promise<void>((resolve) => {
              setTimeout(resolve, 1_000).unref();
            }),
          ]);
        } catch {
          // Fall through to disconnect below.
        }
      }
      client.disconnect(false);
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
