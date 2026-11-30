import type { Clock } from "../../clock.js";
import { newId } from "../../ids.js";
import { decodeCursor, toPage } from "../cursor.js";
import type { ArtifactRepository } from "../types.js";
import { jsonParam, Params, type Db } from "./db.js";
import { toArtifact, toArtifactPin, toCheckpoint } from "./mappers.js";
import { filterSql, first, listNewest, nowIso } from "./shared.js";

const UNEXPIRED = "(expires_at IS NULL OR expires_at > $NOW::timestamptz)";

/** Serializes deletes (exclusive) with commits of the same bundle (shared). */
const lockBlob = async (db: Db, key: string, mode: "shared" | "exclusive") => {
  await db.query(
    mode === "shared"
      ? "SELECT pg_advisory_xact_lock_shared(hashtextextended($1, 0))"
      : "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
    [`blob:${key}`],
  );
};

/** A release row's pins as a JSON array (oldest first), selected as `pins`. */
const PINS = `COALESCE((SELECT json_agg(p ORDER BY p.created_at, p.holder)
    FROM grad_artifact_pins p
    WHERE p.workspace_id = grad_artifacts.workspace_id AND p.artifact_id = grad_artifacts.id),
  '[]'::json) AS pins`;

const pinsOf = async (db: Db, workspaceId: string, artifactId: string) =>
  (
    await db.query(
      `SELECT * FROM grad_artifact_pins WHERE workspace_id = $1 AND artifact_id = $2
       ORDER BY created_at, holder`,
      [workspaceId, artifactId],
    )
  ).map(toArtifactPin);

export const createArtifactRepository = (
  db: Db,
  clock: Clock,
): ArtifactRepository => ({
  insertCheckpoint: (input) =>
    db.atomic(async () => {
      const inserted = first(
        await db.query(
          `INSERT INTO grad_artifacts
             (id, workspace_id, kind, run_id, attempt, step, eval_score, format, base_model,
              recipe_kind, storage_key, sha256, size_bytes, manifest, expires_at, created_at)
           VALUES ($1, $2, 'checkpoint', $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13::jsonb,
                   $14::timestamptz, $15::timestamptz)
           ON CONFLICT (run_id, attempt, step) WHERE kind = 'checkpoint' DO NOTHING
           RETURNING *`,
          [
            newId("ckpt"),
            input.workspaceId,
            input.runId,
            input.attempt,
            input.step,
            input.evalScore,
            input.format,
            input.baseModel,
            input.recipeKind,
            input.storageKey,
            input.sha256,
            input.sizeBytes,
            JSON.stringify(input.metadata),
            input.expiresAt,
            nowIso(clock),
          ],
        ),
      );
      if (inserted)
        return { checkpoint: toCheckpoint(inserted), created: true };

      const existing = first(
        await db.query(
          `SELECT * FROM grad_artifacts
           WHERE kind = 'checkpoint' AND run_id = $1 AND attempt = $2 AND step = $3`,
          [input.runId, input.attempt, input.step],
        ),
      );

      return { checkpoint: toCheckpoint(existing ?? {}), created: false };
    }),
  insertTrainerCheckpoint: (input) =>
    db.atomic(async () => {
      const row = first(
        await db.query(
          `INSERT INTO grad_artifacts
             (id, workspace_id, kind, trainer_id, trainer_seq, attempt, step, format, base_model,
              recipe_kind, storage_key, sha256, size_bytes, manifest, expires_at, created_at)
           VALUES ($1, $2, 'checkpoint', $3, $4, $5, $6, 'peft_lora', $7, 'sft', $8, $9, $10,
                   $11::jsonb, $12::timestamptz, $13::timestamptz)
           ON CONFLICT (trainer_id, trainer_seq) WHERE kind = 'checkpoint' AND trainer_id IS NOT NULL
           DO UPDATE SET
             attempt = CASE WHEN grad_artifacts.expired_at IS NOT NULL OR (grad_artifacts.expires_at IS NOT NULL AND grad_artifacts.expires_at <= $13::timestamptz) THEN EXCLUDED.attempt ELSE grad_artifacts.attempt END,
             storage_key = CASE WHEN grad_artifacts.expired_at IS NOT NULL OR (grad_artifacts.expires_at IS NOT NULL AND grad_artifacts.expires_at <= $13::timestamptz) THEN EXCLUDED.storage_key ELSE grad_artifacts.storage_key END,
             sha256 = CASE WHEN grad_artifacts.expired_at IS NOT NULL OR (grad_artifacts.expires_at IS NOT NULL AND grad_artifacts.expires_at <= $13::timestamptz) THEN EXCLUDED.sha256 ELSE grad_artifacts.sha256 END,
             size_bytes = CASE WHEN grad_artifacts.expired_at IS NOT NULL OR (grad_artifacts.expires_at IS NOT NULL AND grad_artifacts.expires_at <= $13::timestamptz) THEN EXCLUDED.size_bytes ELSE grad_artifacts.size_bytes END,
             manifest = CASE WHEN grad_artifacts.expired_at IS NOT NULL OR (grad_artifacts.expires_at IS NOT NULL AND grad_artifacts.expires_at <= $13::timestamptz) THEN EXCLUDED.manifest ELSE grad_artifacts.manifest END,
             expires_at = CASE
               WHEN grad_artifacts.expired_at IS NOT NULL OR (grad_artifacts.expires_at IS NOT NULL AND grad_artifacts.expires_at <= $13::timestamptz) THEN EXCLUDED.expires_at
               WHEN grad_artifacts.expires_at IS NULL OR EXCLUDED.expires_at IS NULL THEN NULL
               ELSE GREATEST(grad_artifacts.expires_at, EXCLUDED.expires_at)
             END,
             expired_at = NULL
           RETURNING *, (xmax = 0) AS was_inserted`,
          [
            newId("ckpt"),
            input.workspaceId,
            input.trainerId,
            input.seq,
            input.attempt,
            input.step,
            input.baseModel,
            input.storageKey,
            input.sha256,
            input.sizeBytes,
            JSON.stringify(input.metadata),
            input.expiresAt,
            nowIso(clock),
          ],
        ),
      );

      return {
        checkpoint: toCheckpoint(row ?? {}),
        created: row?.was_inserted === true,
      };
    }),
  getCheckpoint: async (workspaceId, id) => {
    const row = first(
      await db.query(
        "SELECT * FROM grad_artifacts WHERE kind = 'checkpoint' AND workspace_id = $1 AND id = $2",
        [workspaceId, id],
      ),
    );

    return row ? toCheckpoint(row) : null;
  },
  updateCheckpoint: (input) =>
    db.atomic(async () => {
      const existingRow = first(
        await db.query(
          `SELECT * FROM grad_artifacts
           WHERE kind = 'checkpoint' AND workspace_id = $1 AND id = $2 FOR UPDATE`,
          [input.workspaceId, input.id],
        ),
      );
      if (!existingRow) return { status: "not_found" };
      const existing = toCheckpoint(existingRow);
      if (
        existing.expired_at !== null ||
        (existing.expires_at !== null &&
          Date.parse(existing.expires_at) <= input.now.getTime())
      ) {
        return {
          status: "expired",
          expiredAt: (existing.expires_at ?? existing.expired_at) as string,
        };
      }

      const nextExpiresAt = input.updateExpiresAt
        ? (input.expiresAt ?? null)
        : existing.expires_at;
      let nextManifest = existing.metadata;
      if (input.metadata !== undefined) {
        if (existing.trainer_id !== null) {
          nextManifest = {
            ...existing.metadata,
            user_metadata: input.metadata,
          };
        } else {
          const preserved: Record<string, unknown> = {};
          if (existing.metadata.metric_name !== undefined) {
            preserved.metric_name = existing.metadata.metric_name;
          }
          if (existing.metadata.metric_mode !== undefined) {
            preserved.metric_mode = existing.metadata.metric_mode;
          }
          nextManifest = { ...preserved, ...input.metadata };
        }
      }

      const updated = first(
        await db.query(
          `UPDATE grad_artifacts
           SET expires_at = $3::timestamptz, manifest = $4::jsonb
           WHERE kind = 'checkpoint' AND workspace_id = $1 AND id = $2
           RETURNING *`,
          [
            input.workspaceId,
            input.id,
            nextExpiresAt,
            JSON.stringify(nextManifest),
          ],
        ),
      );

      return { status: "updated", checkpoint: toCheckpoint(updated ?? {}) };
    }),
  listCheckpoints: async (workspaceId, runId, page, now) => {
    const params = new Params();
    const nowRef = params.add(now.toISOString());
    let where = `kind = 'checkpoint' AND workspace_id = ${params.add(workspaceId)} AND run_id = ${params.add(runId)} AND ${UNEXPIRED.replace("$NOW", nowRef)}`;
    const after = decodeCursor(page.cursor, ["int", "int", "text"]);
    if (after) {
      where += ` AND (step, attempt, id COLLATE "C") > (${params.add(after[0])}::int, ${params.add(after[1])}::int, ${params.add(after[2])}::text)`;
    }
    const rows = await db.query(
      `SELECT * FROM grad_artifacts WHERE ${where}
       ORDER BY step, attempt, id COLLATE "C" LIMIT ${params.add(page.limit + 1)}`,
      params.values,
    );

    return toPage(rows.map(toCheckpoint), page.limit, (c) => [
      c.step,
      c.attempt,
      c.id,
    ]);
  },
  allCheckpoints: async (runId, now) =>
    (
      await db.query(
        `SELECT * FROM grad_artifacts
         WHERE kind = 'checkpoint' AND run_id = $1 AND ${UNEXPIRED.replace("$NOW", "$2")}
         ORDER BY step, attempt`,
        [runId, now.toISOString()],
      )
    ).map(toCheckpoint),
  expireCheckpoints: async (runId, ids, at) => {
    if (ids.length === 0) return;
    await db.query(
      `UPDATE grad_artifacts SET expires_at = $3::timestamptz
       WHERE kind = 'checkpoint' AND run_id = $1 AND id = ANY($2::text[])
         AND NOT best AND NOT final AND expires_at IS NOT NULL`,
      [runId, ids, at.toISOString()],
    );
  },
  pinCheckpoints: async (runId, { bestId, finalId }) => {
    await db.query(
      // One best and one final per run: a resumed run's new ones take the flags over.
      // A checkpoint pinned by an earlier attempt keeps expires_at NULL (kept forever).
      `UPDATE grad_artifacts
       SET best = COALESCE(id = $2::text, FALSE),
           final = COALESCE(id = $3::text, FALSE),
           expires_at = CASE WHEN id = $2::text OR id = $3::text THEN NULL ELSE expires_at END
       WHERE kind = 'checkpoint' AND run_id = $1
         AND (best OR final OR id = $2::text OR id = $3::text)`,
      [runId, bestId, finalId],
    );
  },
  deleteExpiredCheckpoints: async (now, limit) => {
    const deleted = await db.query<{ storage_key: string }>(
      `DELETE FROM grad_artifacts WHERE (workspace_id, id) IN (
         SELECT workspace_id, id FROM grad_artifacts
         WHERE kind = 'checkpoint' AND trainer_id IS NULL
           AND expires_at IS NOT NULL AND expires_at <= $1::timestamptz
         ORDER BY expires_at LIMIT $2)
       RETURNING storage_key`,
      [now.toISOString(), limit],
    );
    const keys = [...new Set(deleted.map((r) => r.storage_key))];
    if (keys.length === 0) return [];
    // A release promoted from a checkpoint shares its blob: keep those.
    const shared = new Set(
      (
        await db.query<{ storage_key: string }>(
          "SELECT DISTINCT storage_key FROM grad_artifacts WHERE storage_key = ANY($1::text[]) AND expired_at IS NULL",
          [keys],
        )
      ).map((r) => r.storage_key),
    );

    return keys.filter((key) => !shared.has(key));
  },
  listExpiredCheckpoints: async (now, limit) => {
    const iso = now.toISOString();
    const [runRows, trainerRows] = await Promise.all([
      db.query<{ id: string; storage_key: string }>(
        `SELECT id, storage_key FROM grad_artifacts
         WHERE kind = 'checkpoint' AND trainer_id IS NULL
           AND expires_at IS NOT NULL AND expires_at <= $1::timestamptz
         ORDER BY expires_at LIMIT $2`,
        [iso, limit],
      ),
      db.query<{ id: string; storage_key: string }>(
        `SELECT id, storage_key FROM grad_artifacts
         WHERE kind = 'checkpoint' AND trainer_id IS NOT NULL
           AND expires_at IS NOT NULL AND expires_at <= $1::timestamptz
           AND expired_at IS NULL
         ORDER BY expires_at LIMIT $2`,
        [iso, limit],
      ),
    ]);
    const items = [
      ...runRows.map((r) => ({
        id: r.id,
        storageKey: r.storage_key,
        isTrainer: false,
      })),
      ...trainerRows.map((r) => ({
        id: r.id,
        storageKey: r.storage_key,
        isTrainer: true,
      })),
    ];
    if (items.length === 0) return { items: [], unsharedKeys: [] };

    const ids = items.map((i) => i.id);
    const keys = [...new Set(items.map((i) => i.storageKey))];
    const shared = new Set(
      (
        await db.query<{ storage_key: string }>(
          `SELECT DISTINCT storage_key FROM grad_artifacts
           WHERE storage_key = ANY($1::text[])
             AND expired_at IS NULL
             AND NOT (id = ANY($2::text[]))`,
          [keys, ids],
        )
      ).map((r) => r.storage_key),
    );

    return {
      items,
      unsharedKeys: keys.filter((key) => !shared.has(key)),
    };
  },
  finalizeExpiredCheckpoints: async ({ runIds, trainerIds, now }) => {
    const iso = now.toISOString();
    if (runIds.length > 0) {
      await db.query(
        `DELETE FROM grad_artifacts
         WHERE kind = 'checkpoint' AND trainer_id IS NULL
           AND id = ANY($1::text[])
           AND expires_at IS NOT NULL AND expires_at <= $2::timestamptz`,
        [[...runIds], iso],
      );
    }
    if (trainerIds.length > 0) {
      await db.query(
        `UPDATE grad_artifacts
         SET expired_at = $2::timestamptz
         WHERE kind = 'checkpoint' AND trainer_id IS NOT NULL
           AND id = ANY($1::text[])
           AND expires_at IS NOT NULL AND expires_at <= $2::timestamptz
           AND expired_at IS NULL`,
        [[...trainerIds], iso],
      );
    }
  },

  createRelease: (input) =>
    db.atomic(async () => {
      const at = clock.now();
      const day = at.toISOString().slice(0, 10);
      await db.query("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))", [
        `artifact:${input.workspaceId}:${input.name}`,
      ]);
      const seqRow = first(
        await db.query(
          `SELECT COALESCE(MAX(version_seq), 0) AS seq FROM grad_artifacts
           WHERE kind = 'release' AND workspace_id = $1 AND name = $2 AND version_day = $3`,
          [input.workspaceId, input.name, day],
        ),
      );
      const seq = Number(seqRow?.seq ?? 0) + 1;
      const version = `${day}-${seq}`;
      const rows = await db.query(
        `INSERT INTO grad_artifacts
           (id, workspace_id, kind, name, version, version_day, version_seq, run_id, source_id,
            base_model, recipe_kind, format, storage_key, sha256, size_bytes, manifest,
            eval_report, created_at)
         VALUES ($1, $2, 'release', $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14,
                 $15::jsonb, $16::jsonb, $17::timestamptz)
         ON CONFLICT (workspace_id, source_id, name) WHERE kind = 'release' DO NOTHING
         RETURNING *, ${PINS}`,
        [
          `${input.name}@${version}`,
          input.workspaceId,
          input.name,
          version,
          day,
          seq,
          input.runId,
          input.sourceId,
          input.baseModel,
          input.recipeKind,
          input.format,
          input.storageKey,
          input.sha256,
          input.sizeBytes,
          JSON.stringify(input.manifest),
          jsonParam(input.evalReport),
          at.toISOString(),
        ],
      );
      // Natural key (checkpoint, name): a duplicate promote gets the first.
      const row =
        rows[0] ??
        first(
          await db.query(
            `SELECT *, ${PINS} FROM grad_artifacts
             WHERE kind = 'release' AND workspace_id = $1 AND source_id = $2 AND name = $3`,
            [input.workspaceId, input.sourceId, input.name],
          ),
        );
      if (!row) throw new Error(`Release '${input.name}' was not created.`);

      return toArtifact(row);
    }),
  get: async (workspaceId, reference) => {
    const row = reference.endsWith("@latest")
      ? first(
          await db.query(
            `SELECT *, ${PINS} FROM grad_artifacts
             WHERE kind = 'release' AND workspace_id = $1 AND name = $2
             ORDER BY version_day DESC, version_seq DESC LIMIT 1`,
            [workspaceId, reference.slice(0, -"@latest".length)],
          ),
        )
      : first(
          await db.query(
            `SELECT *, ${PINS} FROM grad_artifacts WHERE kind = 'release' AND workspace_id = $1 AND id = $2`,
            [workspaceId, reference],
          ),
        );

    return row ? toArtifact(row) : null;
  },
  pin: (input) =>
    db.atomic(async () => {
      const inserted = first(
        await db.query(
          `INSERT INTO grad_artifact_pins (workspace_id, artifact_id, holder, reason, created_at)
           SELECT $1, $2, $3, $4, $5::timestamptz
           WHERE EXISTS (SELECT 1 FROM grad_artifacts
                         WHERE kind = 'release' AND workspace_id = $1 AND id = $2)
           ON CONFLICT DO NOTHING
           RETURNING *`,
          [
            input.workspaceId,
            input.artifactId,
            input.holder,
            input.reason,
            nowIso(clock),
          ],
        ),
      );
      if (inserted) return { pin: toArtifactPin(inserted), created: true };
      const existing = first(
        await db.query(
          "SELECT * FROM grad_artifact_pins WHERE workspace_id = $1 AND artifact_id = $2 AND holder = $3",
          [input.workspaceId, input.artifactId, input.holder],
        ),
      );

      return existing ? { pin: toArtifactPin(existing), created: false } : null;
    }),
  unpin: async (workspaceId, artifactId, holder) =>
    (
      await db.query(
        `DELETE FROM grad_artifact_pins
         WHERE workspace_id = $1 AND artifact_id = $2 AND holder = $3 RETURNING holder`,
        [workspaceId, artifactId, holder],
      )
    ).length > 0,
  lockBlob: (key, mode) => lockBlob(db, key, mode),
  deleteRelease: (workspaceId, id) =>
    db.atomic(async () => {
      // The row lock serializes with a concurrent pin (its FK check takes a
      // KEY SHARE lock on this row): a pin either commits first and is seen
      // here, or fails its FK check once the row is gone.
      const row = first(
        await db.query<{ storage_key: string }>(
          `SELECT storage_key FROM grad_artifacts
           WHERE kind = 'release' AND workspace_id = $1 AND id = $2 FOR UPDATE`,
          [workspaceId, id],
        ),
      );
      if (!row) return null;
      const pins = await pinsOf(db, workspaceId, id);
      if (pins.length > 0) return { pins, orphanKey: null };
      // Before the reference check: a release being created on the same
      // bundle (it holds the lock shared) commits first and is seen below.
      await lockBlob(db, row.storage_key, "exclusive");
      await db.query(
        "DELETE FROM grad_artifacts WHERE kind = 'release' AND workspace_id = $1 AND id = $2",
        [workspaceId, id],
      );
      await db.query(
        `UPDATE grad_runs r SET artifact_id = NULL FROM grad_jobs j
         WHERE j.id = r.id AND j.workspace_id = $1 AND r.artifact_id = $2`,
        [workspaceId, id],
      );
      const shared = await db.query(
        "SELECT 1 FROM grad_artifacts WHERE storage_key = $1 AND expired_at IS NULL LIMIT 1",
        [row.storage_key],
      );

      return {
        pins: [],
        orphanKey: shared.length > 0 ? null : row.storage_key,
      };
    }),
  list: (workspaceId, filter, page) => {
    const params = new Params();
    let where = `kind = 'release' AND workspace_id = ${params.add(workspaceId)}`;
    if (filter.name) where += ` AND name = ${params.add(filter.name)}`;
    where += filterSql(params, filter);

    return listNewest(db, {
      table: "grad_artifacts",
      columns: `*, ${PINS}`,
      where,
      params,
      page,
      map: toArtifact,
    });
  },
});
