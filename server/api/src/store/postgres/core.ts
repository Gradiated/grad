import { randomBytes } from "node:crypto";
import { z } from "zod";

import { hashApiKey } from "../../adapters.js";
import {
  MemoryCacheBackend,
  ReadThroughCache,
  type CacheBackend,
} from "../../cache/index.js";
import type { Clock } from "../../clock.js";
import { ApiKeyScopeSchema } from "../../contracts.js";
import { newId } from "../../ids.js";
import type {
  ApiKeyRepository,
  DatasetPart,
  DatasetRepository,
  IdempotentHit,
  KeyLookupResult,
} from "../types.js";
import { Params, type Db } from "./db.js";
import { toApiKey, toDataset, toPart } from "./mappers.js";
import { filterSql, first, listNewest, nowIso } from "./shared.js";

const findHit = async (
  db: Db,
  sql: string,
  params: unknown[],
): Promise<IdempotentHit | null> =>
  first(await db.query<{ id: string; request_hash: string }>(sql, params));

/** What parts add to a merged count: everything from the last reset on. */
const tally = (
  parts: readonly Pick<DatasetPart, "count" | "resets">[],
): { added: number; resets: boolean } => {
  let added = 0;
  let resets = false;
  for (const part of parts) {
    if (part.resets) {
      added = 0;
      resets = true;
    }
    added += part.count;
  }

  return { added, resets };
};

const API_KEY_CACHE_TTL_MS = 30_000;
const API_KEY_NEGATIVE_TTL_MS = 5_000;
export const API_KEY_CACHE_NAMESPACE = "api-key";

const CachedApiKeySchema = z.object({
  id: z.string(),
  workspace_id: z.string(),
  name: z.string(),
  scopes: z.array(ApiKeyScopeSchema),
});

export const createApiKeyRepository = (
  db: Db,
  clock: Clock,
  cacheBackend?: CacheBackend,
): ApiKeyRepository => {
  const keyCache = new ReadThroughCache<KeyLookupResult>({
    namespace: API_KEY_CACHE_NAMESPACE,
    backend: cacheBackend ?? new MemoryCacheBackend({ clock }),
    clock,
    ttlMs: API_KEY_CACHE_TTL_MS,
    negativeTtlMs: API_KEY_NEGATIVE_TTL_MS,
    validate: (raw) => {
      const parsed = CachedApiKeySchema.safeParse(raw);

      return parsed.success ? parsed.data : undefined;
    },
  });

  return {
    create: async ({ workspaceId, name, scopes, idempotency }) => {
      const secret = `grad_${randomBytes(24).toString("hex")}`;
      const keyHash = hashApiKey(secret);
      const rows = await db.query(
        `INSERT INTO grad_api_keys
           (id, workspace_id, name, prefix, key_hash, scopes, idempotency_key, request_hash, created_at)
         VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7, $8, $9::timestamptz) RETURNING *`,
        [
          newId("key"),
          workspaceId,
          name,
          secret.slice(0, 12),
          keyHash,
          JSON.stringify(scopes),
          idempotency?.key ?? null,
          idempotency?.hash ?? null,
          nowIso(clock),
        ],
      );

      await keyCache.invalidate(keyHash);

      return { key: toApiKey(rows[0] ?? {}), secret };
    },
    list: (workspaceId, page) => {
      const params = new Params();

      return listNewest(db, {
        table: "grad_api_keys",
        where: `workspace_id = ${params.add(workspaceId)}`,
        params,
        page,
        map: toApiKey,
      });
    },
    get: async (workspaceId, id) => {
      const row = first(
        await db.query(
          "SELECT * FROM grad_api_keys WHERE workspace_id = $1 AND id = $2",
          [workspaceId, id],
        ),
      );

      return row ? toApiKey(row) : null;
    },
    revoke: async (workspaceId, id) => {
      const row = first(
        await db.query(
          `UPDATE grad_api_keys SET revoked_at = COALESCE(revoked_at, $3::timestamptz)
           WHERE workspace_id = $1 AND id = $2 RETURNING *`,
          [workspaceId, id, nowIso(clock)],
        ),
      );

      if (!row) return null;
      if (typeof row.key_hash === "string") {
        await keyCache.invalidate(row.key_hash);
      }

      return toApiKey(row);
    },
    findActiveByHash: (hash) =>
      keyCache.get(hash, async () => {
        const row = first(
          await db.query(
            "SELECT id, workspace_id, name, scopes FROM grad_api_keys WHERE key_hash = $1 AND revoked_at IS NULL",
            [hash],
          ),
        );
        if (!row) return null;
        const key = toApiKey({ ...row, prefix: "", created_at: new Date(0) });

        return {
          id: key.id,
          workspace_id: key.workspace_id,
          name: key.name,
          scopes: key.scopes,
        };
      }),
    findIdempotent: (workspaceId, key) =>
      findHit(
        db,
        "SELECT id, request_hash FROM grad_api_keys WHERE workspace_id = $1 AND idempotency_key = $2",
        [workspaceId, key],
      ),
  };
};

export const createDatasetRepository = (
  db: Db,
  clock: Clock,
): DatasetRepository => {
  /** Inserts committed parts as `version`. */
  const insertParts = async (
    datasetId: string,
    version: number,
    parts: readonly DatasetPart[],
    idempotency: { key: string; hash: string } | undefined,
    push = false,
  ): Promise<boolean> => {
    for (const [i, part] of parts.entries()) {
      const inserted = await db.query(
        `INSERT INTO grad_dataset_parts
           (dataset_id, version, key, count, resets, sha256, bytes, idempotency_key, request_hash,
            created_at, push_sha256)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10::timestamptz, $11)
         ON CONFLICT (dataset_id, push_sha256) DO NOTHING RETURNING id`,
        [
          datasetId,
          version,
          part.key,
          part.count,
          part.resets,
          part.sha256,
          part.bytes,
          i === 0 ? (idempotency?.key ?? null) : null,
          i === 0 ? (idempotency?.hash ?? null) : null,
          nowIso(clock),
          push ? part.sha256 : null,
        ],
      );
      if (inserted.length === 0) return false;
    }

    return true;
  };

  /**
   * Bumps the version by one and the count by what `parts` add (a reset
   * restarts it); returns the row (locked).
   */
  const bump = async (
    datasetId: string,
    parts: readonly Pick<DatasetPart, "count" | "resets">[],
    metadata: Record<string, unknown> | undefined,
  ) => {
    const { added, resets } = tally(parts);
    const row = first(
      await db.query(
        `UPDATE grad_datasets
         SET version = version + 1,
             record_count = CASE WHEN $5 THEN $2 ELSE record_count + $2 END,
             metadata = metadata || $3::jsonb, updated_at = $4::timestamptz
         WHERE id = $1 RETURNING *`,
        [
          datasetId,
          added,
          JSON.stringify(metadata ?? {}),
          nowIso(clock),
          resets,
        ],
      ),
    );
    if (!row) throw new Error(`Dataset '${datasetId}' not found.`);

    return toDataset(row);
  };

  const repo: DatasetRepository = {
    create: async ({ id, workspaceId, name, metadata, idempotency }) => {
      const ts = nowIso(clock);
      const row = first(
        await db.query(
          `INSERT INTO grad_datasets
             (id, workspace_id, name, version, record_count, metadata, idempotency_key, request_hash,
              created_at, updated_at)
           VALUES ($1, $2, $3, 0, 0, $4::jsonb, $5, $6, $7::timestamptz, $7::timestamptz)
           ON CONFLICT (workspace_id, name) DO NOTHING RETURNING *`,
          [
            id ?? newId("ds"),
            workspaceId,
            name,
            JSON.stringify(metadata),
            idempotency?.key ?? null,
            idempotency?.hash ?? null,
            ts,
          ],
        ),
      );

      return row ? toDataset(row) : null;
    },
    getOrCreate: async (input) => {
      const existing = await repo.get(input.workspaceId, input.name);
      if (existing) return existing;
      const created = await repo.create(input);
      if (created) return created;
      const raced = await repo.get(input.workspaceId, input.name);
      if (!raced) throw new Error(`Dataset '${input.name}' vanished.`);

      return raced;
    },
    get: async (workspaceId, name) => {
      const row = first(
        await db.query(
          "SELECT * FROM grad_datasets WHERE workspace_id = $1 AND name = $2",
          [workspaceId, name],
        ),
      );

      return row ? toDataset(row) : null;
    },
    getById: async (workspaceId, id) => {
      const row = first(
        await db.query(
          "SELECT * FROM grad_datasets WHERE workspace_id = $1 AND id = $2",
          [workspaceId, id],
        ),
      );

      return row ? toDataset(row) : null;
    },
    list: (workspaceId, page, filter) => {
      const params = new Params();

      return listNewest(db, {
        table: "grad_datasets",
        where: `workspace_id = ${params.add(workspaceId)}${filterSql(params, filter)}`,
        params,
        page,
        map: toDataset,
      });
    },
    findIdempotent: (workspaceId, key) =>
      findHit(
        db,
        "SELECT id, request_hash FROM grad_datasets WHERE workspace_id = $1 AND idempotency_key = $2",
        [workspaceId, key],
      ),
    appendVersion: ({ datasetId, parts, metadata, idempotency }) =>
      db.atomic(async () => {
        const dataset = await bump(datasetId, parts, metadata);
        await insertParts(datasetId, dataset.version, parts, idempotency);

        return dataset;
      }),
    appendPush: async ({ datasetId, part, metadata, idempotency }) => {
      const duplicate = new Error("duplicate push");
      try {
        return await db.atomic(async () => {
          const dataset = await bump(datasetId, [part], metadata);
          // The row lock taken by bump serializes pushes; the unique key
          // makes an identical one roll back to a no-op.
          if (
            !(await insertParts(
              datasetId,
              dataset.version,
              [part],
              idempotency,
              true,
            ))
          ) {
            throw duplicate;
          }

          return dataset;
        });
      } catch (error) {
        if (error === duplicate) return null;
        throw error;
      }
    },
    setRecordCount: async (datasetId, version, count) => {
      const row = first(
        await db.query(
          `UPDATE grad_datasets SET record_count = $3
           WHERE id = $1 AND version = $2 RETURNING *`,
          [datasetId, version, count],
        ),
      );

      return row ? toDataset(row) : null;
    },
    findIdempotentPush: (datasetId, key) =>
      findHit(
        db,
        "SELECT dataset_id AS id, request_hash FROM grad_dataset_parts WHERE dataset_id = $1 AND idempotency_key = $2",
        [datasetId, key],
      ),
    getVersion: async (datasetId, version) => {
      const dataset = first(
        await db.query("SELECT version FROM grad_datasets WHERE id = $1", [
          datasetId,
        ]),
      );
      if (!dataset || version < 0 || version > Number(dataset.version)) {
        return null;
      }
      const parts = (
        await db.query(
          `SELECT * FROM grad_dataset_parts
           WHERE dataset_id = $1 AND version BETWEEN 1 AND $2 AND key IS NOT NULL
           ORDER BY version, settled_at, batch, id`,
          [datasetId, version],
        )
      ).map(toPart);

      return {
        dataset_id: datasetId,
        version,
        parts,
        record_count: tally(parts).added,
      };
    },
    stagePart: async ({ datasetId, jobId, attempt, batch, part, dropped }) =>
      (
        await db.query(
          `INSERT INTO grad_dataset_parts
             (dataset_id, job_id, attempt, batch, key, count, resets, sha256, bytes, dropped,
              created_at)
           VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11::timestamptz)
           ON CONFLICT (job_id, attempt, batch) DO NOTHING RETURNING id`,
          [
            datasetId,
            jobId,
            attempt,
            batch,
            part?.key ?? null,
            part?.count ?? 0,
            part?.resets ?? false,
            part?.sha256 ?? null,
            part?.bytes ?? 0,
            dropped,
            nowIso(clock),
          ],
        )
      ).length > 0,
    listStaged: async (jobId, attempt) => {
      const rows = await db.query(
        `SELECT * FROM grad_dataset_parts WHERE job_id = $1 AND attempt = $2 ORDER BY batch`,
        [jobId, attempt],
      );

      return {
        parts: rows.filter((r) => r.key !== null).map(toPart),
        dropped: rows.reduce((sum, r) => sum + Number(r.dropped), 0),
        count: rows.reduce((sum, r) => sum + Number(r.count), 0),
      };
    },
    commitStaged: ({
      datasetId,
      jobId,
      attempt,
      metadata,
      keepVersionIfEmpty,
      sourceId,
    }) =>
      db.atomic(async () => {
        // A sync's own parts settle now, after the source's earlier ones.
        if (sourceId !== undefined) {
          await db.query(
            `UPDATE grad_dataset_parts SET source_id = $3, settled_at = $4::timestamptz
             WHERE job_id = $1 AND attempt = $2 AND version IS NULL`,
            [jobId, attempt, sourceId, nowIso(clock)],
          );
        }
        const params: unknown[] =
          sourceId !== undefined
            ? [jobId, attempt, sourceId]
            : [jobId, attempt];
        const mine = `((job_id = $1 AND attempt = $2)${
          sourceId !== undefined
            ? " OR (source_id = $3 AND settled_at IS NOT NULL)"
            : ""
        }) AND version IS NULL`;
        const staged = await db.query(
          `SELECT count, resets FROM grad_dataset_parts
           WHERE ${mine} AND key IS NOT NULL
           ORDER BY settled_at, batch, id`,
          params,
        );
        const current =
          keepVersionIfEmpty === true && staged.length === 0
            ? first(
                await db.query("SELECT * FROM grad_datasets WHERE id = $1", [
                  datasetId,
                ]),
              )
            : null;
        const dataset = current
          ? toDataset(current)
          : await bump(
              datasetId,
              staged.map((r) => ({
                count: Number(r.count),
                resets: r.resets === true,
              })),
              metadata,
            );
        await db.query(
          `UPDATE grad_dataset_parts SET version = $${params.length + 1} WHERE ${mine}`,
          [...params, dataset.version],
        );
        const orphans = await db.query<{ key: string | null }>(
          `DELETE FROM grad_dataset_parts
           WHERE job_id = $1 AND version IS NULL RETURNING key`,
          [jobId],
        );

        return {
          dataset,
          orphanKeys: orphans.flatMap((r) => (r.key ? [r.key] : [])),
          created: current === null,
        };
      }),
    deferStaged: ({ jobId, attempt, sourceId }) =>
      db.atomic(async () => {
        await db.query(
          `UPDATE grad_dataset_parts SET source_id = $3, settled_at = $4::timestamptz
           WHERE job_id = $1 AND attempt = $2 AND version IS NULL`,
          [jobId, attempt, sourceId, nowIso(clock)],
        );
        const orphans = await db.query<{ key: string | null }>(
          `DELETE FROM grad_dataset_parts
           WHERE job_id = $1 AND attempt <> $2 AND version IS NULL RETURNING key`,
          [jobId, attempt],
        );

        return {
          orphanKeys: orphans.flatMap((r) => (r.key ? [r.key] : [])),
        };
      }),
    commitSettled: ({ datasetId, sourceId }) =>
      db.atomic(async () => {
        const settled = await db.query(
          `SELECT count, resets FROM grad_dataset_parts
           WHERE source_id = $1 AND settled_at IS NOT NULL AND version IS NULL
             AND key IS NOT NULL
           ORDER BY settled_at, batch, id`,
          [sourceId],
        );
        if (settled.length === 0) return null;
        const dataset = await bump(
          datasetId,
          settled.map((r) => ({
            count: Number(r.count),
            resets: r.resets === true,
          })),
          undefined,
        );
        await db.query(
          `UPDATE grad_dataset_parts SET version = $2
           WHERE source_id = $1 AND settled_at IS NOT NULL AND version IS NULL`,
          [sourceId, dataset.version],
        );

        return dataset;
      }),
    discardStaged: async (jobId) =>
      (
        await db.query<{ key: string | null }>(
          "DELETE FROM grad_dataset_parts WHERE job_id = $1 AND version IS NULL RETURNING key",
          [jobId],
        )
      ).flatMap((r) => (r.key ? [r.key] : [])),
    delete: (workspaceId, name) =>
      db.atomic(async () => {
        const dataset = first(
          await db.query<{ id: string }>(
            "SELECT id FROM grad_datasets WHERE workspace_id = $1 AND name = $2 FOR UPDATE",
            [workspaceId, name],
          ),
        );
        if (!dataset) return { status: "not_found" as const };

        const run = first(
          await db.query<{ id: string }>(
            "SELECT id FROM grad_runs WHERE dataset_id = $1 LIMIT 1",
            [dataset.id],
          ),
        );
        if (run)
          return {
            status: "in_use" as const,
            kind: "run" as const,
            id: run.id,
          };

        const ev = first(
          await db.query<{ id: string }>(
            "SELECT id FROM grad_evals WHERE dataset_id = $1 LIMIT 1",
            [dataset.id],
          ),
        );
        if (ev)
          return {
            status: "in_use" as const,
            kind: "eval" as const,
            id: ev.id,
          };

        const source = first(
          await db.query<{ id: string }>(
            "SELECT id FROM grad_sources WHERE dataset_id = $1 LIMIT 1",
            [dataset.id],
          ),
        );
        if (source) {
          return {
            status: "in_use" as const,
            kind: "source" as const,
            id: source.id,
          };
        }

        const activeImport = first(
          await db.query<{ id: string }>(
            `SELECT id FROM grad_jobs
             WHERE workspace_id = $1 AND kind = 'import'
               AND status IN ('queued', 'running')
               AND payload->>'dataset_id' = $2
             LIMIT 1`,
            [workspaceId, dataset.id],
          ),
        );
        if (activeImport) {
          return {
            status: "in_use" as const,
            kind: "import" as const,
            id: activeImport.id,
          };
        }

        const parts = await db.query<{ key: string }>(
          "SELECT DISTINCT key FROM grad_dataset_parts WHERE dataset_id = $1 AND key IS NOT NULL",
          [dataset.id],
        );

        await db.query("DELETE FROM grad_datasets WHERE id = $1", [dataset.id]);

        return {
          status: "deleted" as const,
          partKeys: parts.map((p) => p.key),
        };
      }),
    deleteIfEmpty: async (workspaceId, datasetId) => {
      const rows = await db.query<{ id: string }>(
        `DELETE FROM grad_datasets d
         WHERE d.workspace_id = $1
           AND d.id = $2
           AND d.version = 0
           AND d.record_count = 0
           AND NOT EXISTS (SELECT 1 FROM grad_dataset_parts p WHERE p.dataset_id = d.id)
           AND NOT EXISTS (SELECT 1 FROM grad_runs r WHERE r.dataset_id = d.id)
           AND NOT EXISTS (SELECT 1 FROM grad_evals e WHERE e.dataset_id = d.id)
           AND NOT EXISTS (SELECT 1 FROM grad_sources s WHERE s.dataset_id = d.id)
           AND NOT EXISTS (
             SELECT 1 FROM grad_jobs j
             WHERE j.workspace_id = d.workspace_id
               AND j.kind = 'import'
               AND j.status IN ('queued', 'running')
               AND j.payload->>'dataset_id' = d.id
           )
         RETURNING d.id`,
        [workspaceId, datasetId],
      );

      return rows.length > 0;
    },
  };

  return repo;
};
