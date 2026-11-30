import { z } from "zod";

import {
  MemoryCacheBackend,
  ReadThroughCache,
  type CacheBackend,
} from "../../cache/index.js";
import type { Clock } from "../../clock.js";
import type { WorkerTokenRecord, WorkerTokenRepository } from "../types.js";
import type { Db } from "./db.js";

type TokenRow = {
  host_id: string;
  lease_id: string;
  kinds: string[];
  gpu_memory_gb: number | null;
  expires_at: Date;
  revoked_at: Date | null;
  created_by: string;
};

const CachedWorkerTokenSchema = z.object({
  hostId: z.string(),
  leaseId: z.string(),
  kinds: z.array(z.string()),
  gpuMemoryGb: z.number().nullable(),
  expiresAt: z.string(),
  revokedAt: z.string().nullable(),
  createdBy: z.string(),
});

const toRecord = (row: TokenRow): WorkerTokenRecord => ({
  hostId: row.host_id,
  leaseId: row.lease_id,
  kinds: row.kinds,
  gpuMemoryGb: row.gpu_memory_gb === null ? null : Number(row.gpu_memory_gb),
  expiresAt: new Date(row.expires_at),
  revokedAt: row.revoked_at === null ? null : new Date(row.revoked_at),
  createdBy: row.created_by,
});

const WORKER_TOKEN_CACHE_TTL_MS = 60_000;
const WORKER_TOKEN_NEGATIVE_TTL_MS = 5_000;

export const createWorkerTokenRepository = (
  db: Db,
  clock: Pick<Clock, "now">,
  cacheBackend?: CacheBackend,
): WorkerTokenRepository => {
  const tokenCache = new ReadThroughCache<WorkerTokenRecord>({
    namespace: "worker-token",
    backend: cacheBackend ?? new MemoryCacheBackend({ clock }),
    clock,
    ttlMs: WORKER_TOKEN_CACHE_TTL_MS,
    negativeTtlMs: WORKER_TOKEN_NEGATIVE_TTL_MS,
    expiresAt: (record) => record.expiresAt.getTime(),
    serialize: (record) =>
      JSON.stringify({
        hostId: record.hostId,
        leaseId: record.leaseId,
        kinds: record.kinds,
        gpuMemoryGb: record.gpuMemoryGb,
        expiresAt: record.expiresAt.toISOString(),
        revokedAt: record.revokedAt ? record.revokedAt.toISOString() : null,
        createdBy: record.createdBy,
      }),
    deserialize: (raw) => {
      try {
        const parsed = CachedWorkerTokenSchema.safeParse(JSON.parse(raw));
        if (!parsed.success) return undefined;

        const expiresAt = new Date(parsed.data.expiresAt);
        if (!Number.isFinite(expiresAt.getTime())) return undefined;
        const revokedAt =
          parsed.data.revokedAt === null
            ? null
            : new Date(parsed.data.revokedAt);
        if (revokedAt !== null && !Number.isFinite(revokedAt.getTime())) {
          return undefined;
        }

        return {
          hostId: parsed.data.hostId,
          leaseId: parsed.data.leaseId,
          kinds: parsed.data.kinds,
          gpuMemoryGb: parsed.data.gpuMemoryGb,
          expiresAt,
          revokedAt,
          createdBy: parsed.data.createdBy,
        };
      } catch {
        return undefined;
      }
    },
  });

  return {
    create: async (input) => {
      await db.query(
        `INSERT INTO grad_worker_tokens
           (token_sha256, host_id, lease_id, kinds, gpu_memory_gb, expires_at, created_by, created_at)
         VALUES ($1, $2, $3, $4::text[], $5, $6::timestamptz, $7, $8::timestamptz)`,
        [
          input.tokenSha256,
          input.hostId,
          input.leaseId,
          [...input.kinds],
          input.gpuMemoryGb,
          input.expiresAt.toISOString(),
          input.createdBy,
          input.now.toISOString(),
        ],
      );
      await tokenCache.invalidate(input.tokenSha256);
    },
    findByHash: (tokenSha256) =>
      tokenCache.get(tokenSha256, async () => {
        const rows = await db.query<TokenRow>(
          `SELECT host_id, lease_id, kinds, gpu_memory_gb, expires_at, revoked_at, created_by
             FROM grad_worker_tokens WHERE token_sha256 = $1`,
          [tokenSha256],
        );

        return rows[0] ? toRecord(rows[0]) : null;
      }),
    revokeLease: async (leaseId, createdBy, now) => {
      const rows = await db.query<{ token_sha256: string }>(
        `UPDATE grad_worker_tokens SET revoked_at = $3::timestamptz
          WHERE lease_id = $1 AND created_by = $2 AND revoked_at IS NULL
          RETURNING token_sha256`,
        [leaseId, createdBy, now.toISOString()],
      );
      if (rows.length > 0) {
        await tokenCache.invalidateMany(rows.map((r) => r.token_sha256));
      }

      return rows.length;
    },
    deleteExpired: async (now, limit) => {
      const rows = await db.query<{ token_sha256: string }>(
        `DELETE FROM grad_worker_tokens WHERE token_sha256 IN (
           SELECT token_sha256 FROM grad_worker_tokens
            WHERE expires_at < $1::timestamptz LIMIT $2)
         RETURNING token_sha256`,
        [now.toISOString(), limit],
      );
      if (rows.length > 0) {
        await tokenCache.invalidateMany(rows.map((r) => r.token_sha256));
      }

      return rows.length;
    },
  };
};
