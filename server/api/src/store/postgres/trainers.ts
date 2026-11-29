import type { Clock } from "../../clock.js";
import { newId } from "../../ids.js";
import { decodeCursor, toPage } from "../cursor.js";
import type {
  TrainerOpRecord,
  TrainerRecord,
  TrainerRepository,
} from "../types.js";
import type { Db, Row } from "./db.js";
import { createJobBackedRepository } from "./jobs.js";
import { iso, isoN, n, nn, sn, toJob } from "./mappers.js";
import { first, nowIso } from "./shared.js";

/** Trainers with their pending ops' count and reservation (the partial pending index). */
const TRAINERS_FROM = `grad_jobs JOIN grad_trainers USING (id)
  LEFT JOIN LATERAL (
    SELECT count(*)::int AS pending_ops, COALESCE(sum(max_tokens), 0)::bigint AS reserved_tokens
    FROM grad_trainer_ops o
    WHERE o.trainer_id = grad_jobs.id AND o.status IN ('queued', 'running')
  ) pending ON true`;

const toTrainer = (r: Row): TrainerRecord => ({
  ...toJob(r),
  name: String(r.name),
  model: String(r.model),
  adapter: r.adapter as TrainerRecord["adapter"],
  step: n(r.step),
  tokens: n(r.tokens),
  cost_usd: n(r.cost_usd),
  max_cost_usd: n(r.max_cost_usd),
  idle_timeout_s: n(r.idle_timeout_s),
  autosave_every: nn(r.autosave_every),
  max_seq_len: n(r.max_seq_len),
  price_per_million_tokens: n(r.price_per_million_tokens),
  price_version: sn(r.price_version),
  from_artifact_id: sn(r.from_artifact_id),
  from_checkpoint_id: sn(r.from_checkpoint_id),
  state_checkpoint_id: sn(r.state_checkpoint_id),
  info: (r.info ?? null) as TrainerRecord["info"],
  ready_attempt: n(r.ready_attempt),
  next_seq: n(r.next_seq),
  applied_seq: n(r.applied_seq),
  close_seq: nn(r.close_seq),
  last_op_at: isoN(r.last_op_at),
  parked_at: isoN(r.parked_at),
  closed_at: isoN(r.closed_at),
  pending_ops: n(r.pending_ops),
  reserved_tokens: n(r.reserved_tokens),
});

const toOp = (r: Row): TrainerOpRecord => ({
  trainer_id: String(r.trainer_id),
  seq: n(r.seq),
  id: String(r.id),
  type: String(r.type),
  status: String(r.status) as TrainerOpRecord["status"],
  request: (r.request ?? null) as TrainerOpRecord["request"],
  request_key: sn(r.request_key),
  result: (r.result ?? null) as TrainerOpRecord["result"],
  result_key: sn(r.result_key),
  error: (r.error ?? null) as TrainerOpRecord["error"],
  max_tokens: n(r.max_tokens),
  tokens: n(r.tokens),
  cost_usd: n(r.cost_usd),
  attempt: nn(r.attempt),
  request_hash: String(r.request_hash),
  created_at: iso(r.created_at),
  started_at: isoN(r.started_at),
  finished_at: isoN(r.finished_at),
});

/**
 * The results kept only 24 hours (services/trainers.ts RESULT_TTL_HOURS;
 * migration 0015's index has this predicate): every result object, and the
 * per-token results of forward, sample and render inline too. A long
 * session's logprobs would otherwise pile up in Postgres (100k ops of
 * 200 KiB is 20 GB); losses, steps and ids stay with their ops.
 */
const EXPIRING_RESULT = `result_key IS NOT NULL
  OR (result IS NOT NULL AND type IN ('forward', 'sample', 'render'))`;

const json = (value: unknown): string | null =>
  value === null || value === undefined ? null : JSON.stringify(value);

export const createTrainerRepository = (
  db: Db,
  clock: Clock,
): TrainerRepository => {
  const repo = createJobBackedRepository<TrainerRecord>(db, clock, {
    kind: "trainer",
    table: "grad_trainers",
    from: TRAINERS_FROM,
    types: {
      json: new Set(["adapter", "info"]),
      timestamps: new Set(["last_op_at", "parked_at", "closed_at"]),
    },
    map: toTrainer,
  });

  const opWhere = async (where: string, params: unknown[]) => {
    const row = first(
      await db.query(`SELECT * FROM grad_trainer_ops WHERE ${where}`, params),
    );

    return row ? toOp(row) : null;
  };

  return {
    get: repo.get,
    getById: repo.getById,
    list: repo.list,
    update: repo.update,

    lock: async (id) => {
      // The job row first, like every job write (grad_jobs, then the domain row).
      const locked = await db.query(
        `SELECT j.id FROM grad_jobs j JOIN grad_trainers t USING (id)
         WHERE j.id = $1 AND j.kind = 'trainer' FOR UPDATE OF j, t`,
        [id],
      );

      return locked.length > 0 ? repo.getById(id) : null;
    },

    create: (input) =>
      repo.insert(
        {
          kind: "trainer",
          workspaceId: input.workspaceId,
          maxAttempts: input.maxAttempts,
          maxQueued: input.maxQueued,
          minGpuMemoryGb: input.minGpuMemoryGb,
          idempotency: input.idempotency,
        },
        {
          name: input.name,
          model: input.model,
          adapter: input.adapter,
          step: input.step,
          max_cost_usd: input.maxCostUsd,
          idle_timeout_s: input.idleTimeoutS,
          autosave_every: input.autosaveEvery,
          max_seq_len: input.maxSeqLen,
          price_per_million_tokens: input.pricePerMillionTokens,
          price_version: input.priceVersion,
          from_artifact_id: input.fromArtifactId,
          from_checkpoint_id: input.fromCheckpointId,
          state_checkpoint_id: input.stateCheckpointId,
        },
      ),

    insertOp: async (input) => {
      const row = first(
        await db.query(
          `WITH bumped AS (
             UPDATE grad_trainers SET next_seq = $2 WHERE id = $1 AND next_seq = $2 - 1 RETURNING id
           )
           INSERT INTO grad_trainer_ops
             (trainer_id, seq, id, type, status, request, request_key, request_hash, max_tokens, created_at)
           SELECT $1, $2, $3, $4, 'queued', $5::json, $6, $7, $8, $9::timestamptz FROM bumped
           RETURNING *`,
          [
            input.trainerId,
            input.seq,
            newId("op"),
            input.type,
            json(input.request),
            input.requestKey,
            input.requestHash,
            input.maxTokens,
            nowIso(clock),
          ],
        ),
      );
      if (!row) {
        throw new Error(
          `Trainer '${input.trainerId}' is not at seq ${input.seq - 1} (insertOp needs the row lock).`,
        );
      }

      return toOp(row);
    },

    getOp: (trainerId, opId) =>
      opWhere("trainer_id = $1 AND id = $2", [trainerId, opId]),

    getOpBySeq: (trainerId, seq) =>
      opWhere("trainer_id = $1 AND seq = $2", [trainerId, seq]),

    listOps: async (trainerId, page) => {
      const after = decodeCursor(page.cursor, ["int"]);
      const rows = await db.query(
        `SELECT * FROM grad_trainer_ops WHERE trainer_id = $1 AND ($2::int IS NULL OR seq < $2)
         ORDER BY seq DESC LIMIT $3`,
        [trainerId, after ? after[0] : null, page.limit + 1],
      );

      return toPage(rows.map(toOp), page.limit, (op) => [op.seq]);
    },

    listFinishedAfter: async (trainerId, afterSeq, limit) =>
      (
        await db.query(
          `SELECT * FROM grad_trainer_ops
           WHERE trainer_id = $1 AND seq > $2 AND status IN ('done', 'failed')
           ORDER BY seq LIMIT $3`,
          [trainerId, afterSeq, limit],
        )
      ).map(toOp),

    startOp: async (trainerId, seq, attempt) => {
      const row = first(
        await db.query(
          `UPDATE grad_trainer_ops SET status = 'running', attempt = $3,
             started_at = COALESCE(started_at, $4::timestamptz)
           WHERE trainer_id = $1 AND seq = $2
             AND (status = 'queued' OR (status = 'running' AND attempt = $3))
           RETURNING *`,
          [trainerId, seq, attempt, nowIso(clock)],
        ),
      );

      return row ? toOp(row) : null;
    },

    requeueRunning: async (trainerId) =>
      (
        await db.query(
          `UPDATE grad_trainer_ops SET status = 'queued', started_at = NULL, attempt = NULL
           WHERE trainer_id = $1 AND status = 'running' RETURNING seq`,
          [trainerId],
        )
      ).length,

    requeueOp: async (trainerId, seq, attempt) =>
      (
        await db.query(
          `UPDATE grad_trainer_ops SET status = 'queued', started_at = NULL, attempt = NULL
           WHERE trainer_id = $1 AND seq = $2 AND status = 'running' AND attempt = $3
           RETURNING seq`,
          [trainerId, seq, attempt],
        )
      ).length > 0,

    pendingBefore: async (trainerId, seq) =>
      (
        await db.query(
          `SELECT 1 FROM grad_trainer_ops
           WHERE trainer_id = $1 AND seq < $2 AND status IN ('queued', 'running') LIMIT 1`,
          [trainerId, seq],
        )
      ).length > 0,

    finishOp: async (trainerId, seq, attempt, patch) => {
      const row = first(
        await db.query(
          `UPDATE grad_trainer_ops
           SET status = $3, result = $4::json, result_key = $5, error = $6::jsonb, tokens = $7,
               cost_usd = $8, finished_at = $9::timestamptz, request = NULL, request_key = NULL
           WHERE trainer_id = $1 AND seq = $2 AND status = 'running' AND attempt = $10
           RETURNING *, (SELECT request_key FROM grad_trainer_ops p
                         WHERE p.trainer_id = $1 AND p.seq = $2) AS old_request_key`,
          [
            trainerId,
            seq,
            patch.status,
            json(patch.result),
            patch.resultKey,
            json(patch.error),
            patch.tokens,
            patch.costUsd,
            nowIso(clock),
            attempt,
          ],
        ),
      );
      if (!row) return null;

      return { ...toOp(row), request_key: sn(row.old_request_key) };
    },

    failPending: async (trainerId, error) =>
      (
        await db.query(
          `WITH failed AS (
             SELECT seq, request_key FROM grad_trainer_ops
             WHERE trainer_id = $1 AND status IN ('queued', 'running') FOR UPDATE
           )
           UPDATE grad_trainer_ops o
           SET status = 'failed', error = $2::jsonb, finished_at = $3::timestamptz,
               request = NULL, request_key = NULL
           FROM failed WHERE o.trainer_id = $1 AND o.seq = failed.seq
           RETURNING failed.request_key`,
          [trainerId, JSON.stringify(error), nowIso(clock)],
        )
      )
        .map((r) => sn(r.request_key))
        .filter((k): k is string => k !== null),

    listParkedBefore: async (cutoff, limit) =>
      (
        await db.query(
          `SELECT * FROM ${TRAINERS_FROM}
           WHERE grad_jobs.kind = 'trainer' AND grad_jobs.status = 'parked'
             AND grad_trainers.parked_at IS NOT NULL AND grad_trainers.closed_at IS NULL
             AND COALESCE(grad_trainers.last_op_at, grad_trainers.parked_at) < $1::timestamptz
           ORDER BY grad_trainers.last_op_at LIMIT $2`,
          [cutoff.toISOString(), limit],
        )
      ).map(toTrainer),

    expireResults: async (cutoff, limit) =>
      (
        await db.query(
          `WITH old AS (
             SELECT trainer_id, seq, result_key FROM grad_trainer_ops
             WHERE (${EXPIRING_RESULT}) AND finished_at < $1::timestamptz
             ORDER BY finished_at LIMIT $2 FOR UPDATE SKIP LOCKED
           )
           UPDATE grad_trainer_ops o
           SET result_key = NULL, result = NULL,
               error = jsonb_build_object('code', 'result_expired', 'message',
                 'This result was kept 24 hours after the op finished and has been deleted.')
           FROM old WHERE o.trainer_id = old.trainer_id AND o.seq = old.seq
           RETURNING old.result_key`,
          [cutoff.toISOString(), limit],
        )
      ).map((r) => sn(r.result_key)),
  };
};
