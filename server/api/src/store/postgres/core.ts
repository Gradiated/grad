import { randomBytes } from "node:crypto";
import { z } from "zod";

import { hashApiKey } from "../../adapters.js";
import {
  MemoryCacheBackend,
  ReadThroughCache,
  type CacheBackend,
} from "../../cache/index.js";
import type { Clock } from "../../clock.js";
import {
  ApiKeyScopeSchema,
  DatasetVersionSummarySchema,
} from "../../contracts.js";
import { newId } from "../../ids.js";
import { conflict } from "../../errors.js";
import type {
  ApiKeyRepository,
  DatasetFold,
  DatasetPart,
  DatasetRepository,
  VersionState,
  IdempotentHit,
  KeyLookupResult,
} from "../types.js";
import { Params, type Db } from "./db.js";
import { iso, isoN, toApiKey, toDataset, toPart } from "./mappers.js";

/**
 * The last version a fold of `parts` (in fold order, after the ready version)
 * takes: the head, or the last whole version within `limits` (rows, parts),
 * and at least the first version.
 */
export const chunkEnd = (
  parts: ReadonlyArray<{ version: number; part: { rows: number } }>,
  head: number,
  limits?: { maxRows?: number; maxParts?: number },
): number => {
  const maxRows = limits?.maxRows ?? Infinity;
  const maxParts = limits?.maxParts ?? Infinity;
  let rows = 0;
  let count = 0;
  let end = 0;
  for (let i = 0; i < parts.length; i++) {
    rows += parts[i]!.part.rows;
    count += 1;
    const last =
      i + 1 === parts.length || parts[i + 1]!.version !== parts[i]!.version;
    if (!last) continue;
    if (end > 0 && (rows > maxRows || count > maxParts)) return end;
    end = parts[i]!.version;
  }
  return head;
};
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

/** A part's format and statistics columns, in insert order. */
const partStats = (part: DatasetPart): unknown[] => [
  part.format,
  part.rows,
  part.updates,
  part.min_ts,
  part.max_ts,
  part.score_names,
];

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
            created_at, push_sha256, format, rows, updates, min_ts, max_ts, score_names)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10::timestamptz, $11, $12, $13, $14,
                 $15::timestamptz, $16::timestamptz, $17::text[])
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
          ...partStats(part),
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
    // Pending until a fold job holds it (docs/DATASET_STORAGE.md).
    await db.query(
      `INSERT INTO grad_dataset_versions (dataset_id, version, created_at)
       VALUES ($1, $2, $3::timestamptz) ON CONFLICT DO NOTHING`,
      [datasetId, Number(row.version), nowIso(clock)],
    );

    return toDataset(row);
  };

  /** Folds by id, with their files. */
  const loadFolds = async (
    ids: readonly (string | null)[],
  ): Promise<Map<string, DatasetFold>> => {
    const wanted = ids.filter((id): id is string => id !== null);
    const out = new Map<string, DatasetFold>();
    if (wanted.length === 0) return out;
    const folds = await db.query(
      "SELECT * FROM grad_dataset_folds WHERE id = ANY($1::text[])",
      [wanted],
    );
    const files = await db.query(
      `SELECT * FROM grad_dataset_fold_files WHERE fold_id = ANY($1::text[])
       ORDER BY fold_id, bucket, ordinal`,
      [wanted],
    );
    for (const f of folds) {
      out.set(String(f.id), {
        id: String(f.id),
        kind: f.kind === "base" ? "base" : "delta",
        version: Number(f.version),
        bucket_bits: Number(f.bucket_bits),
        rows: Number(f.rows),
        records: Number(f.records),
        bytes: Number(f.bytes),
        created_at: iso(f.created_at),
        files: files
          .filter((x) => x.fold_id === f.id)
          .map((x) => ({
            bucket: Number(x.bucket),
            ordinal: Number(x.ordinal),
            key: String(x.key),
            rows: Number(x.rows),
            records: Number(x.records),
            bytes: Number(x.bytes),
            min_ts: isoN(x.min_ts),
            max_ts: isoN(x.max_ts),
          })),
      });
    }

    return out;
  };

  /** A version's state row, with its folds. */
  const versionState = async (datasetId: string, version: number) => {
    const row = first(
      await db.query(
        "SELECT * FROM grad_dataset_versions WHERE dataset_id = $1 AND version = $2",
        [datasetId, version],
      ),
    );
    if (!row) return null;
    const folds = await loadFolds([
      row.base_fold as string | null,
      row.delta_fold as string | null,
    ]);

    return {
      state: String(row.state) as VersionState,
      record_count: row.record_count === null ? null : Number(row.record_count),
      base: row.base_fold ? (folds.get(String(row.base_fold)) ?? null) : null,
      delta: row.delta_fold
        ? (folds.get(String(row.delta_fold)) ?? null)
        : null,
    };
  };

  /** Parts after `after` up to `upTo`, in fold order, each with its version. */
  const versionedParts = async (
    datasetId: string,
    after: number,
    upTo: number,
  ): Promise<Array<{ version: number; part: DatasetPart }>> =>
    (
      await db.query(
        `SELECT * FROM grad_dataset_parts
         WHERE dataset_id = $1 AND version > $2 AND version <= $3 AND key IS NOT NULL
         ORDER BY version, settled_at, batch, id`,
        [datasetId, after, upTo],
      )
    ).map((r) => ({ version: Number(r.version), part: toPart(r) }));

  const partsBetween = async (
    datasetId: string,
    after: number,
    upTo: number,
  ): Promise<DatasetPart[]> =>
    (await versionedParts(datasetId, after, upTo)).map((p) => p.part);

  const pendingCount = async (
    datasetId: string,
    version: number,
  ): Promise<number> => {
    const [row] = await db.query(
      `WITH p AS (
         SELECT count, resets,
                row_number() OVER (ORDER BY version, settled_at, batch, id) AS n
         FROM grad_dataset_parts
         WHERE dataset_id = $1 AND version > 0 AND version <= $2 AND key IS NOT NULL)
       SELECT coalesce(sum(count), 0) AS added FROM p
       WHERE n >= coalesce((SELECT max(n) FROM p WHERE resets), 0)`,
      [datasetId, version],
    );

    return Number(row?.added ?? 0);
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
    listLegacyParts: async (limit) =>
      (
        await db.query(
          `SELECT * FROM (
             SELECT DISTINCT ON (p.key) p.dataset_id, d.workspace_id, p.key, p.bytes,
                    p.convert_failures AS failures
             FROM grad_dataset_parts p JOIN grad_datasets d ON d.id = p.dataset_id
             WHERE p.format = 'jsonl' AND p.key IS NOT NULL
             ORDER BY p.key) l
           ORDER BY failures, key LIMIT $1`,
          [limit],
        )
      ).map((r) => ({
        dataset_id: String(r.dataset_id),
        workspace_id: String(r.workspace_id),
        key: String(r.key),
        bytes: Number(r.bytes),
        failures: Number(r.failures),
      })),
    legacyPartFailed: async (key) => {
      await db.query(
        `UPDATE grad_dataset_parts SET convert_failures = convert_failures + 1
         WHERE key = $1 AND format = 'jsonl'`,
        [key],
      );
    },
    convertPart: async (oldKey, part) => {
      await db.query(
        `UPDATE grad_dataset_parts
         SET key = $2, sha256 = $3, bytes = $4, count = $5, resets = $6, format = $7, rows = $8,
             updates = $9, min_ts = $10::timestamptz, max_ts = $11::timestamptz,
             score_names = $12::text[]
         WHERE key = $1 AND format = 'jsonl'`,
        [
          oldKey,
          part.key,
          part.sha256,
          part.bytes,
          part.count,
          part.resets,
          ...partStats(part),
        ],
      );
    },
    getVersion: async (datasetId, version) => {
      const dataset = first(
        await db.query("SELECT version FROM grad_datasets WHERE id = $1", [
          datasetId,
        ]),
      );
      if (!dataset || version < 0 || version > Number(dataset.version)) {
        return null;
      }
      const state =
        version === 0 ? null : await versionState(datasetId, version);
      // A folded version has its count; a pending one sums its parts' counts from the
      // last reset, in SQL (never loading the parts).
      const count =
        state?.record_count ?? (await pendingCount(datasetId, version));

      return {
        dataset_id: datasetId,
        version,
        record_count: count,
        // Version 0 is the empty dataset: always readable.
        state: version === 0 ? "ready" : (state?.state ?? "pending"),
        base: state?.base ?? null,
        delta: state?.delta ?? null,
      };
    },
    listVersions: async (datasetId, before, limit) => {
      const versions = await db.query(
        `WITH versions AS (
           SELECT version, state, created_at, ready_at, record_count,
                  base_fold IS NULL OR delta_fold IS NULL AS count_exact
           FROM grad_dataset_versions WHERE dataset_id = $1
           UNION ALL
           SELECT 0, 'ready', created_at, created_at, 0, true
           FROM grad_datasets WHERE id = $1
         ), page AS (
           SELECT * FROM versions WHERE $2::integer IS NULL OR version < $2
           ORDER BY version DESC LIMIT $3
         )
         SELECT v.*, p.written_rows, j.payload->'sync' AS sync_counts,
                COALESCE(j.id, f.id) AS job_id, e.id AS eval_id,
                j.payload->'source'->>'provider' AS provider,
                CASE WHEN v.version = 0 THEN 'created'
                     WHEN f.id IS NOT NULL THEN 'filter'
                     WHEN p.is_sync THEN 'sync'
                     WHEN j.kind = 'import' THEN 'import'
                     WHEN e.id IS NOT NULL OR p.only_updates THEN 'score'
                     WHEN v.version = 1 AND d.metadata ? 'view' THEN 'filter'
                     WHEN p.has_push THEN 'push'
                     ELSE 'unknown' END AS kind
         FROM page v JOIN grad_datasets d ON d.id = $1
         LEFT JOIN LATERAL (
           SELECT sum(rows) AS written_rows, bool_and(rows = updates) AS only_updates,
                  bool_or(push_sha256 IS NOT NULL) AS has_push,
                  bool_or(source_id IS NOT NULL) AS is_sync,
                  (array_agg(job_id ORDER BY created_at DESC, id DESC)
                    FILTER (WHERE job_id IS NOT NULL))[1] AS job_id
           FROM grad_dataset_parts WHERE dataset_id = $1 AND version = v.version
         ) p ON true
         LEFT JOIN grad_jobs j ON j.id = p.job_id
         LEFT JOIN LATERAL (
           SELECT id FROM grad_evals
           WHERE dataset_id = $1 AND scored_dataset_version = v.version
             AND dataset_version < scored_dataset_version
           ORDER BY id DESC LIMIT 1
         ) e ON p.only_updates
         LEFT JOIN LATERAL (
           -- A view's filter job publishes its matches as a version (grad_jobs_dataset_filter_idx).
           SELECT id FROM grad_jobs
           WHERE kind = 'dataset' AND payload->>'op' = 'filter' AND payload->>'dataset_id' = $1
             AND status = 'completed' AND payload->'result'->>'version' = v.version::text
           ORDER BY created_at DESC, id COLLATE "C" DESC LIMIT 1
         ) f ON d.metadata ? 'view'
         ORDER BY v.version DESC`,
        [datasetId, before, limit],
      );

      return versions.map((row) => {
        const sync = (row.sync_counts ?? {}) as Record<string, unknown>;
        const counts =
          row.written_rows === null
            ? null
            : {
                new_rows: sync.new_rows,
                updated_rows: sync.updated_rows,
                written_rows: Number(row.written_rows),
              };

        return DatasetVersionSummarySchema.parse({
          version: Number(row.version),
          state: row.state,
          created_at: iso(row.created_at),
          ready_at: isoN(row.ready_at),
          record_count:
            row.record_count === null ? null : Number(row.record_count),
          record_count_exact:
            row.record_count !== null && row.count_exact === true,
          kind: row.kind,
          job_id: row.job_id,
          eval_id: row.eval_id,
          provider: row.provider,
          counts,
        });
      });
    },
    versionStateOf: async (datasetId, version) => {
      const row = first(
        await db.query(
          "SELECT state FROM grad_dataset_versions WHERE dataset_id = $1 AND version = $2",
          [datasetId, version],
        ),
      );

      return row ? (String(row.state) as VersionState) : null;
    },
    latestReady: async (datasetId) =>
      Number(
        first(
          await db.query(
            `SELECT coalesce(max(version), 0) AS v FROM grad_dataset_versions
             WHERE dataset_id = $1 AND state = 'ready'`,
            [datasetId],
          ),
        )?.v ?? 0,
      ),
    foldInput: async (datasetId, limits) => {
      const dataset = first(
        await db.query("SELECT * FROM grad_datasets WHERE id = $1", [
          datasetId,
        ]),
      );
      if (!dataset) return null;
      const head = Number(dataset.version);
      // Versions an older pod committed during a rolling upgrade have no state row:
      // add them as pending so a fold can make them ready.
      if (head > 0) {
        await db.query(
          `INSERT INTO grad_dataset_versions (dataset_id, version, created_at)
           SELECT $1, v, $3::timestamptz FROM generate_series(1, $2::int) AS v
           ON CONFLICT (dataset_id, version) DO NOTHING`,
          [datasetId, head, nowIso(clock)],
        );
      }
      const ready = await repo.latestReady(datasetId);
      if (head === 0 || ready >= head) return null;
      const readyState =
        ready > 0 ? await versionState(datasetId, ready) : null;
      let parts = await versionedParts(datasetId, ready, head);
      let base = readyState?.base ?? null;
      let delta = readyState?.delta ?? null;
      let readyVersion = ready;
      // A full resync since: the fold starts over from its resetting part.
      const reset = parts.map((p) => p.part.resets).lastIndexOf(true);
      if (reset >= 0) {
        parts = parts.slice(reset);
        base = null;
        delta = null;
        readyVersion = 0;
      }
      if (ready === 0 && reset < 0) {
        // Never folded: every part from the last reset of the whole history.
        const all = await versionedParts(datasetId, 0, head);
        const from = all.map((p) => p.part.resets).lastIndexOf(true);
        parts = all.slice(Math.max(0, from));
      }
      if (parts.some((p) => p.part.format !== "parquet")) return null;
      // A backlog folds in chunks of whole versions within the limits (at least
      // one version): each chunk commits a ready version, and its completion
      // queues the next. A chunk is at least the base's size, so the base at
      // least doubles per (major) fold: a fixed chunk made every chunk rewrite
      // the whole base (~4.7x the rows). It is at most maxChunkRows, so a fold's
      // change inputs fit the worker's disk; a backlog past that on a base past
      // it folds in maxChunkRows chunks, each rewriting the base.
      const version = chunkEnd(
        parts,
        head,
        limits && {
          ...limits,
          maxRows: Math.min(
            Math.max(limits.maxRows ?? Infinity, base?.rows ?? 0),
            limits.maxChunkRows ?? Infinity,
          ),
        },
      );

      return {
        dataset_id: datasetId,
        workspace_id: String(dataset.workspace_id),
        version,
        ready_version: readyVersion,
        head,
        base,
        delta,
        parts: parts.filter((p) => p.version <= version).map((p) => p.part),
      };
    },
    commitFold: ({
      input,
      jobId,
      kind,
      bucketBits,
      files,
      rewritten,
      rows,
      records,
    }) =>
      db.atomic(async () => {
        // One fold commits per version; a stale one (another fold, or a
        // version folded since) changes nothing.
        const target = first(
          await db.query(
            `SELECT state FROM grad_dataset_versions
             WHERE dataset_id = $1 AND version = $2 FOR UPDATE`,
            [input.dataset_id, input.version],
          ),
        );
        if (target?.state !== "pending") return false;
        const now = nowIso(clock);
        const id = newId("fld");
        // A base keeps the files of the buckets it didn't rewrite.
        const kept =
          kind === "base" && input.base && input.base.bucket_bits === bucketBits
            ? input.base.files.filter((f) => !rewritten.includes(f.bucket))
            : [];
        const all = [...kept, ...files];
        await db.query(
          `INSERT INTO grad_dataset_folds
             (id, dataset_id, kind, version, bucket_bits, rows, records, bytes, job_id, created_at)
           VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10::timestamptz)`,
          [
            id,
            input.dataset_id,
            kind,
            input.version,
            bucketBits,
            kind === "base" ? all.reduce((n, f) => n + f.rows, 0) : rows,
            records,
            all.reduce((n, f) => n + f.bytes, 0),
            jobId,
            now,
          ],
        );
        // One statement for every file (a base of 1,024 buckets has thousands).
        if (all.length > 0) {
          await db.query(
            `INSERT INTO grad_dataset_fold_files
               (fold_id, bucket, ordinal, key, rows, records, bytes, min_ts, max_ts)
             SELECT $1, * FROM unnest($2::int[], $3::int[], $4::text[], $5::bigint[],
               $6::bigint[], $7::bigint[], $8::timestamptz[], $9::timestamptz[])`,
            [
              id,
              all.map((f) => f.bucket),
              all.map((f) => f.ordinal),
              all.map((f) => f.key),
              all.map((f) => f.rows),
              all.map((f) => f.records),
              all.map((f) => f.bytes),
              all.map((f) => f.min_ts),
              all.map((f) => f.max_ts),
            ],
          );
        }
        const baseFold = kind === "base" ? id : (input.base?.id ?? null);
        const deltaFold = kind === "delta" ? id : null;
        await db.query(
          `UPDATE grad_dataset_versions
           SET state = 'ready', record_count = $3, base_fold = $4, delta_fold = $5,
               ready_at = $6::timestamptz
           WHERE dataset_id = $1 AND version = $2`,
          [input.dataset_id, input.version, records, baseFold, deltaFold, now],
        );
        await db.query(
          `UPDATE grad_dataset_versions SET state = 'superseded'
           WHERE dataset_id = $1 AND version < $2 AND state = 'pending'`,
          [input.dataset_id, input.version],
        );
        await db.query(
          `UPDATE grad_datasets SET ready_version = GREATEST(ready_version, $2),
             record_count = CASE WHEN version = $2 THEN $3 ELSE record_count END
           WHERE id = $1`,
          [input.dataset_id, input.version, records],
        );
        return true;
      }),
    unfolded: async (limit) =>
      (
        await db.query(
          `SELECT v.dataset_id, d.workspace_id, min(v.created_at) AS since
           FROM grad_dataset_versions v JOIN grad_datasets d ON d.id = v.dataset_id
           WHERE v.state = 'pending'
             AND NOT EXISTS (
               SELECT 1 FROM grad_jobs j
               WHERE j.kind = 'dataset' AND j.status IN ('queued', 'running')
                 AND j.payload->>'op' = 'fold'
                 AND j.payload->>'dataset_id' = v.dataset_id)
             -- A view folds once its latest filter job completed: one still running, or failed,
             -- has nothing to fold (and must not fill the page others need).
             AND (NOT (d.metadata ? 'view') OR NOT EXISTS (
               SELECT 1 FROM (
                 SELECT j.status FROM grad_jobs j
                 WHERE j.kind = 'dataset' AND j.payload->>'op' = 'filter'
                   AND j.payload->>'dataset_id' = v.dataset_id
                 ORDER BY j.created_at DESC, j.id COLLATE "C" DESC LIMIT 1) f
               WHERE f.status <> 'completed'))
           GROUP BY v.dataset_id, d.workspace_id
           ORDER BY since LIMIT $1`,
          [limit],
        )
      ).map((r) => ({
        dataset_id: String(r.dataset_id),
        workspace_id: String(r.workspace_id),
        since: iso(r.since),
      })),
    partsOf: (datasetId, version, after = 0) =>
      partsBetween(datasetId, after, version),
    oldestPending: async () => {
      const [row] = await db.query(
        // A view's empty version 1 waits for its filter job, not a fold.
        `SELECT min(v.created_at) AS since FROM grad_dataset_versions v
         WHERE v.state = 'pending' AND EXISTS (
           SELECT 1 FROM grad_dataset_parts p
           WHERE p.dataset_id = v.dataset_id AND p.version = v.version)`,
      );

      return isoN(row?.since);
    },
    stagePart: async ({ datasetId, jobId, attempt, batch, part, dropped }) =>
      (
        await db.query(
          `INSERT INTO grad_dataset_parts
             (dataset_id, job_id, attempt, batch, key, count, resets, sha256, bytes, dropped,
              created_at, format, rows, updates, min_ts, max_ts, score_names)
           VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11::timestamptz, $12, $13, $14,
                   $15::timestamptz, $16::timestamptz, $17::text[])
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
            ...(part ? partStats(part) : ["parquet", 0, 0, null, null, []]),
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
      expectedVersion,
    }) =>
      db.atomic(async () => {
        if (expectedVersion !== undefined) {
          const current = first(
            await db.query<{ version: number }>(
              "SELECT version FROM grad_datasets WHERE id = $1 FOR UPDATE",
              [datasetId],
            ),
          );
          if (!current || Number(current.version) !== expectedVersion) {
            throw conflict(
              "source_dataset_version_changed",
              "The dataset changed while the provider sync ran. Retry from the latest published version.",
            );
          }
        }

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
    hasSettled: async (sourceId) =>
      (
        await db.query(
          `SELECT 1 FROM grad_dataset_parts
           WHERE source_id = $1 AND settled_at IS NOT NULL AND version IS NULL LIMIT 1`,
          [sourceId],
        )
      ).length > 0,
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
          `SELECT DISTINCT key FROM grad_dataset_parts WHERE dataset_id = $1 AND key IS NOT NULL
           UNION SELECT DISTINCT ff.key FROM grad_dataset_fold_files ff
             JOIN grad_dataset_folds f ON f.id = ff.fold_id WHERE f.dataset_id = $1`,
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
