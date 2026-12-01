import type { NotifyBus, WorkerPresence } from "../../cache/index.js";
import type { Clock } from "../../clock.js";
import { newId } from "../../ids.js";
import { decodeCursor, toPage } from "../cursor.js";
import type {
  TrainerMetricRecord,
  TrainerOpFinish,
  TrainerOpRecord,
  TrainerRecord,
  TrainerRepository,
  TrainerSnapshotRecord,
} from "../types.js";
import type { Db, Row } from "./db.js";
import { createJobBackedRepository } from "./jobs.js";
import { iso, isoN, n, nn, sn, toJob } from "./mappers.js";
import { first, nowIso } from "./shared.js";

/** Trainers with their pending ops per lane and their reservation (the partial pending index). */
const TRAINERS_FROM = `grad_jobs JOIN grad_trainers USING (id)
  LEFT JOIN LATERAL (
    SELECT count(*) FILTER (WHERE o.lane = 'train')::int AS pending_ops,
      count(*) FILTER (WHERE o.lane = 'sample' AND o.status = 'queued')::int AS sample_queued,
      count(*) FILTER (WHERE o.lane = 'sample' AND o.status = 'running')::int AS sample_running,
      COALESCE(sum(max_tokens), 0)::bigint AS reserved_tokens
    FROM grad_trainer_ops o
    WHERE o.trainer_id = grad_jobs.id AND o.status IN ('queued', 'running')
  ) pending ON true`;

/** A queued sample op the worker may claim in a batch now (live snapshot sample, or batchable sample on a mode='sample' trainer). */
const runnable = (alias = "o") =>
  `${alias}.status = 'queued' AND (
    (${alias}.lane = 'sample' AND ${alias}.deadline_at > $2::timestamptz
     AND EXISTS (SELECT 1 FROM grad_trainer_snapshots s
                 WHERE s.trainer_id = ${alias}.trainer_id AND s.seq = ${alias}.snapshot_seq AND s.status = 'live'))
    OR (${alias}.lane = 'train' AND ${alias}.type = 'sample' AND ${alias}.sample_key IS NOT NULL
        AND EXISTS (SELECT 1 FROM grad_trainers tr
                    WHERE tr.id = ${alias}.trainer_id AND tr.mode = 'sample'))
  )`;
const RUNNABLE = runnable();

const toTrainer = (r: Row): TrainerRecord => ({
  ...toJob(r),
  name: String(r.name),
  model: String(r.model),
  mode: r.mode === "sample" ? "sample" : "train",
  adapter: r.adapter as TrainerRecord["adapter"],
  step: n(r.step),
  total_steps: nn(r.total_steps),
  tokens: n(r.tokens),
  prompt_tokens: n(r.prompt_tokens),
  sampled_tokens: n(r.sampled_tokens),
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
  max_snapshots: n(r.max_snapshots),
  snapshot_ttl_s: n(r.snapshot_ttl_s),
  checkpoint_ttl_s: nn(r.checkpoint_ttl_s),
  train_ms: n(r.train_ms),
  sample_ms: n(r.sample_ms),
  ready_ms: n(r.ready_ms),
  ready_at: isoN(r.ready_at),
  pending_ops: n(r.pending_ops),
  sample_queued: n(r.sample_queued),
  sample_running: n(r.sample_running),
  reserved_tokens: n(r.reserved_tokens),
});

const toSnapshot = (r: Row): TrainerSnapshotRecord => ({
  trainer_id: String(r.trainer_id),
  seq: n(r.seq),
  step: nn(r.step),
  status: String(r.status) as TrainerSnapshotRecord["status"],
  created_at: iso(r.created_at),
  last_sample_at: isoN(r.last_sample_at),
  released_at: isoN(r.released_at),
});

const toOp = (r: Row): TrainerOpRecord => ({
  trainer_id: String(r.trainer_id),
  seq: nn(r.seq),
  lane: String(r.lane ?? "train") as TrainerOpRecord["lane"],
  snapshot_seq: nn(r.snapshot_seq),
  client_key: sn(r.client_key),
  sample_key: sn(r.sample_key),
  deadline_at: isoN(r.deadline_at),
  compute_ms: nn(r.compute_ms),
  id: String(r.id),
  type: String(r.type),
  status: String(r.status) as TrainerOpRecord["status"],
  request: (r.request ?? null) as TrainerOpRecord["request"],
  request_key: sn(r.request_key),
  media_ids: Array.isArray(r.media_ids) ? r.media_ids.map(String) : null,
  adapter_ref: (r.adapter_ref ?? null) as TrainerOpRecord["adapter_ref"],
  result: (r.result ?? null) as TrainerOpRecord["result"],
  result_key: sn(r.result_key),
  error: (r.error ?? null) as TrainerOpRecord["error"],
  max_tokens: n(r.max_tokens),
  tokens: n(r.tokens),
  prompt_tokens: n(r.prompt_tokens),
  sampled_tokens: n(r.sampled_tokens),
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
  workers?: WorkerPresence,
  notify?: NotifyBus,
): TrainerRepository => {
  const signalTrainer = (trainerId: string) => {
    if (notify) db.afterCommit(() => notify.publish("trainer", trainerId));
  };

  const repo = createJobBackedRepository<TrainerRecord>(db, clock, {
    kind: "trainer",
    table: "grad_trainers",
    from: TRAINERS_FROM,
    workers,
    notify,
    types: {
      json: new Set(["adapter", "info"]),
      timestamps: new Set(["last_op_at", "parked_at", "closed_at", "ready_at"]),
    },
    map: toTrainer,
  });

  const opWhere = async (where: string, params: unknown[]) => {
    const row = first(
      await db.query(`SELECT * FROM grad_trainer_ops WHERE ${where}`, params),
    );

    return row ? toOp(row) : null;
  };

  /** Finishes the running op `where` names ($2) for `attempt`; its request object's key comes back. */
  const finish = async (
    where: string,
    trainerId: string,
    key: number | string,
    attempt: number,
    patch: TrainerOpFinish,
  ): Promise<TrainerOpRecord | null> => {
    const row = first(
      await db.query(
        `UPDATE grad_trainer_ops
         SET status = $3, result = $4::json, result_key = $5, error = $6::jsonb, tokens = $7,
             prompt_tokens = $12, sampled_tokens = $13, cost_usd = $8, finished_at = $9::timestamptz,
             compute_ms = $11, request = NULL, request_key = NULL
         WHERE trainer_id = $1 AND ${where} AND status = 'running' AND attempt = $10
         RETURNING *, (SELECT request_key FROM grad_trainer_ops p
                       WHERE p.trainer_id = $1 AND p.${where.split(" ")[0]} = $2) AS old_request_key`,
        [
          trainerId,
          key,
          patch.status,
          json(patch.result),
          patch.resultKey,
          json(patch.error),
          patch.tokens,
          patch.costUsd,
          nowIso(clock),
          attempt,
          patch.computeMs,
          patch.promptTokens ?? 0,
          patch.sampledTokens ?? 0,
        ],
      ),
    );
    if (!row) return null;
    signalTrainer(trainerId);

    return { ...toOp(row), request_key: sn(row.old_request_key) };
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
          mode: input.mode,
          adapter: input.adapter,
          step: input.step,
          total_steps: input.totalSteps,
          max_cost_usd: input.maxCostUsd,
          idle_timeout_s: input.idleTimeoutS,
          autosave_every: input.autosaveEvery,
          max_seq_len: input.maxSeqLen,
          price_per_million_tokens: input.pricePerMillionTokens,
          price_version: input.priceVersion,
          from_artifact_id: input.fromArtifactId,
          from_checkpoint_id: input.fromCheckpointId,
          state_checkpoint_id: input.stateCheckpointId,
          max_snapshots: input.maxSnapshots,
          snapshot_ttl_s: input.snapshotTtlS,
          checkpoint_ttl_s: input.checkpointTtlS,
        },
      ),

    insertOp: async (input) => {
      const mediaIds =
        input.mediaIds && input.mediaIds.length > 0
          ? [...input.mediaIds]
          : null;
      const row = first(
        await db.query(
          `WITH bumped AS (
             UPDATE grad_trainers SET next_seq = $2 WHERE id = $1 AND next_seq = $2 - 1 RETURNING id
           )
           INSERT INTO grad_trainer_ops
             (trainer_id, seq, id, type, sample_key, status, request, request_key, media_ids, adapter_ref, request_hash, max_tokens, created_at)
           SELECT $1, $2, $3, $4, $12, 'queued', $5::json, $6, $10::text[], $11::jsonb, $7, $8, $9::timestamptz FROM bumped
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
            mediaIds,
            json(input.adapterRef ?? null),
            input.sampleKey ?? null,
          ],
        ),
      );
      if (!row) {
        throw new Error(
          `Trainer '${input.trainerId}' is not at seq ${input.seq - 1} (insertOp needs the row lock).`,
        );
      }
      signalTrainer(input.trainerId);

      return toOp(row);
    },

    getOp: (trainerId, opId) =>
      opWhere("trainer_id = $1 AND id = $2", [trainerId, opId]),

    getOpBySeq: (trainerId, seq) =>
      opWhere("trainer_id = $1 AND seq = $2", [trainerId, seq]),

    getOpByClientKey: (trainerId, clientKey) =>
      opWhere("trainer_id = $1 AND lane = 'sample' AND client_key = $2", [
        trainerId,
        clientKey,
      ]),

    listFinishedIn: async (trainerId, ids) =>
      (
        await db.query(
          `SELECT * FROM grad_trainer_ops
           WHERE trainer_id = $1 AND id = ANY($2::text[]) AND status IN ('done', 'failed')`,
          [trainerId, ids],
        )
      ).map(toOp),

    insertSampleOp: async (input) => {
      const row = first(
        await db.query(
          `INSERT INTO grad_trainer_ops
             (trainer_id, seq, lane, snapshot_seq, client_key, sample_key, deadline_at, id, type,
              status, request, request_key, media_ids, request_hash, max_tokens, created_at)
           VALUES ($1, NULL, 'sample', $2, $3, $4, $5::timestamptz, $6, 'sample', 'queued',
                   $7::json, $8, $12::text[], $9, $10, $11::timestamptz)
           RETURNING *`,
          [
            input.trainerId,
            input.snapshotSeq,
            input.clientKey,
            input.sampleKey,
            input.deadlineAt,
            newId("op"),
            json(input.request),
            input.requestKey,
            input.requestHash,
            input.maxTokens,
            nowIso(clock),
            input.mediaIds && input.mediaIds.length > 0
              ? [...input.mediaIds]
              : null,
          ],
        ),
      ) as Row;
      signalTrainer(input.trainerId);

      return toOp(row);
    },

    listOps: async (trainerId, page) => {
      const after = decodeCursor(page.cursor, ["bigint"]);
      const rows = await db.query(
        `SELECT * FROM grad_trainer_ops
         WHERE trainer_id = $1 AND ($2::bigint IS NULL OR queue_order < $2)
         ORDER BY queue_order DESC LIMIT $3`,
        [trainerId, after ? after[0] : null, page.limit + 1],
      );

      const paged = toPage(rows, page.limit, (row) => [
        Number(row.queue_order),
      ]);
      return {
        data: paged.data.map(toOp),
        next_cursor: paged.next_cursor,
      };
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
          `WITH target AS (
             SELECT o.seq FROM grad_trainer_ops o
             JOIN grad_trainers tr ON tr.id = o.trainer_id
             WHERE o.trainer_id = $1
               AND (
                 (tr.mode <> 'sample' AND o.seq = $2)
                 OR (tr.mode = 'sample' AND o.seq >= $2)
               )
               AND (
                 o.status = 'queued'
                 OR (o.status = 'running' AND o.attempt = $3 AND o.sample_key IS NULL)
               )
             ORDER BY o.seq ASC LIMIT 1
           )
           UPDATE grad_trainer_ops o SET status = 'running', attempt = $3,
             started_at = COALESCE(o.started_at, $4::timestamptz),
             sample_key = NULL
           FROM target
           WHERE o.trainer_id = $1 AND o.seq = target.seq
             AND (
               o.status = 'queued'
               OR (o.status = 'running' AND o.attempt = $3 AND o.sample_key IS NULL)
             )
           RETURNING o.*`,
          [trainerId, seq, attempt, nowIso(clock)],
        ),
      );
      if (row) signalTrainer(trainerId);

      return row ? toOp(row) : null;
    },

    requeueRunning: async (trainerId) => {
      const rows = await db.query(
        `UPDATE grad_trainer_ops SET status = 'queued', started_at = NULL, attempt = NULL
         WHERE trainer_id = $1 AND status = 'running' RETURNING seq`,
        [trainerId],
      );
      if (rows.length > 0) signalTrainer(trainerId);

      return rows.length;
    },

    requeueOp: async (trainerId, seq, attempt) => {
      const rows = await db.query(
        `UPDATE grad_trainer_ops SET status = 'queued', started_at = NULL, attempt = NULL
         WHERE trainer_id = $1 AND seq = $2 AND status = 'running' AND attempt = $3
         RETURNING seq`,
        [trainerId, seq, attempt],
      );
      if (rows.length > 0) signalTrainer(trainerId);

      return rows.length > 0;
    },

    pendingBefore: async (trainerId, seq) =>
      (
        await db.query(
          `SELECT 1 FROM grad_trainer_ops
           WHERE trainer_id = $1 AND seq < $2 AND status IN ('queued', 'running') LIMIT 1`,
          [trainerId, seq],
        )
      ).length > 0,

    finishOp: (trainerId, seq, attempt, patch) =>
      finish("seq = $2", trainerId, seq, attempt, patch),

    finishSampleOp: (trainerId, opId, attempt, patch) =>
      finish("id = $2 AND type = 'sample'", trainerId, opId, attempt, patch),

    requeueSampleOp: async (trainerId, opId, attempt) => {
      const rows = await db.query(
        `UPDATE grad_trainer_ops SET status = 'queued', started_at = NULL, attempt = NULL
         WHERE trainer_id = $1 AND id = $2 AND type = 'sample' AND status = 'running' AND attempt = $3
         RETURNING id`,
        [trainerId, opId, attempt],
      );
      if (rows.length > 0) signalTrainer(trainerId);

      return rows.length > 0;
    },

    runnableSamples: async (trainerId, now) => {
      const row = first(
        await db.query(
          `SELECT count(*)::int AS count,
                  COALESCE(sum(max_tokens), 0)::bigint AS tokens,
                  COALESCE((SELECT o2.sample_key IS NULL FROM grad_trainer_ops o2
                            WHERE o2.trainer_id = $1 AND ${runnable("o2")}
                            ORDER BY o2.queue_order LIMIT 1), false) AS head_seeded
           FROM grad_trainer_ops o WHERE o.trainer_id = $1 AND ${RUNNABLE}`,
          [trainerId, now.toISOString()],
        ),
      );

      return {
        count: n(row?.count),
        tokens: n(row?.tokens),
        headSeeded: row?.head_seeded === true,
      };
    },

    claimSamples: async (trainerId, attempt, maxTokens, now) => {
      const head = first(
        await db.query(
          `SELECT o.id, o.lane, o.snapshot_seq, o.sample_key, o.max_tokens FROM grad_trainer_ops o
           WHERE o.trainer_id = $1 AND ${RUNNABLE}
           ORDER BY o.queue_order LIMIT 1`,
          [trainerId, now.toISOString()],
        ),
      );
      if (!head) return [];
      // The batch: the head, then (unless it runs alone, e.g. streaming) the
      // queued ops of the same lane, snapshot, and sample_key (generation config
      // + weights for mode='sample'), oldest first, within the budget.
      // Guard the UPDATE with status='queued' and unexpired deadline so a
      // concurrent deadline sweep cannot be overwritten back to 'running'.
      const rows = await db.query(
        `WITH batch AS (
           SELECT o.id, o.queue_order, sum(o.max_tokens) OVER (ORDER BY o.queue_order) AS running_total
           FROM grad_trainer_ops o
           WHERE o.trainer_id = $1 AND ${RUNNABLE}
             AND (
               o.id = $3
               OR (
                 $4::text IS NOT NULL
                 AND o.lane = $8
                 AND o.snapshot_seq IS NOT DISTINCT FROM $5::int
                 AND o.sample_key = $4
               )
             )
         )
         UPDATE grad_trainer_ops t SET status = 'running', attempt = $6, started_at = $2::timestamptz
         FROM batch
         WHERE t.trainer_id = $1 AND t.id = batch.id
           AND t.status = 'queued'
           AND (t.deadline_at IS NULL OR t.deadline_at > $2::timestamptz)
           AND (t.id = $3 OR batch.running_total <= $7)
         RETURNING t.*, batch.queue_order AS claim_order`,
        [
          trainerId,
          now.toISOString(),
          String(head.id),
          sn(head.sample_key),
          nn(head.snapshot_seq),
          attempt,
          Math.max(maxTokens, n(head.max_tokens)),
          String(head.lane ?? "sample"),
        ],
      );

      if (rows.length > 0) signalTrainer(trainerId);

      return [...rows]
        .sort((a, b) => n(a.claim_order) - n(b.claim_order))
        .map(toOp);
    },

    failSamples: async (trainerId, where, error) => {
      const rows = await db.query(
        `UPDATE grad_trainer_ops o
         SET status = 'failed', error = $2::jsonb, finished_at = $3::timestamptz,
             request = NULL, request_key = NULL
         FROM (SELECT id, request_key FROM grad_trainer_ops
               WHERE trainer_id = $1 AND lane = 'sample' AND status = 'queued'
                 AND ${"expiredBefore" in where ? "deadline_at <= $4::timestamptz" : "snapshot_seq = $4"}
               FOR UPDATE) old
         WHERE o.trainer_id = $1 AND o.id = old.id AND o.status = 'queued'
         RETURNING old.request_key`,
        [
          trainerId,
          JSON.stringify(error),
          nowIso(clock),
          "expiredBefore" in where
            ? where.expiredBefore.toISOString()
            : where.snapshotSeq,
        ],
      );
      if (rows.length > 0) signalTrainer(trainerId);

      return rows
        .map((r) => sn(r.request_key))
        .filter((k): k is string => k !== null);
    },

    expireSamples: async (now, limit) => {
      const rows = await db.query(
        `WITH old AS (
           SELECT trainer_id, id, request_key FROM grad_trainer_ops
           WHERE lane = 'sample' AND status = 'queued' AND deadline_at <= $1::timestamptz
           ORDER BY deadline_at LIMIT $2 FOR UPDATE SKIP LOCKED
         )
         UPDATE grad_trainer_ops o
         SET status = 'failed', finished_at = $1::timestamptz, request = NULL, request_key = NULL,
             error = jsonb_build_object('code', 'deadline_exceeded', 'message',
               'This sample was still queued at its deadline (deadline_s), so it did not run and is not billed.')
         FROM old WHERE o.trainer_id = old.trainer_id AND o.id = old.id AND o.status = 'queued'
         RETURNING old.trainer_id, old.request_key`,
        [now.toISOString(), limit],
      );

      const trainerIds = [...new Set(rows.map((r) => String(r.trainer_id)))];
      for (const trainerId of trainerIds) signalTrainer(trainerId);

      return {
        expired: rows.length,
        trainerIds,
        keys: rows
          .map((r) => sn(r.request_key))
          .filter((k): k is string => k !== null),
      };
    },

    insertSnapshot: async (trainerId, seq) => {
      await db.query(
        `INSERT INTO grad_trainer_snapshots (trainer_id, seq, status, created_at)
         VALUES ($1, $2, 'pending', $3::timestamptz)`,
        [trainerId, seq, nowIso(clock)],
      );
    },

    getSnapshot: async (trainerId, seq) => {
      const row = first(
        await db.query(
          `SELECT * FROM grad_trainer_snapshots WHERE trainer_id = $1 AND seq = $2`,
          [trainerId, seq],
        ),
      );

      return row ? toSnapshot(row) : null;
    },

    listSnapshots: async (trainerId) =>
      (
        await db.query(
          `SELECT * FROM grad_trainer_snapshots
           WHERE trainer_id = $1 AND status IN ('pending', 'live') ORDER BY seq`,
          [trainerId],
        )
      ).map(toSnapshot),

    updateSnapshot: async (trainerId, seq, patch) => {
      const row = first(
        await db.query(
          `UPDATE grad_trainer_snapshots SET
             status = COALESCE($3, status), step = COALESCE($4, step),
             last_sample_at = COALESCE($5::timestamptz, last_sample_at),
             released_at = COALESCE($6::timestamptz, released_at)
           WHERE trainer_id = $1 AND seq = $2 RETURNING *`,
          [
            trainerId,
            seq,
            patch.status ?? null,
            patch.step ?? null,
            patch.last_sample_at ?? null,
            patch.released_at ?? null,
          ],
        ),
      );

      return row ? toSnapshot(row) : null;
    },

    releaseSnapshots: async (trainerId) =>
      (
        await db.query(
          `UPDATE grad_trainer_snapshots SET status = 'released', released_at = $2::timestamptz
           WHERE trainer_id = $1 AND status IN ('pending', 'live') RETURNING seq`,
          [trainerId, nowIso(clock)],
        )
      ).length,

    releaseIdleSnapshots: async (now, limit) =>
      (
        await db.query(
          `WITH idle AS (
             SELECT s.trainer_id, s.seq FROM grad_trainer_snapshots s
             JOIN grad_jobs j ON j.id = s.trainer_id
             JOIN grad_trainers t ON t.id = s.trainer_id
             LEFT JOIN grad_trainer_ops snap_op
               ON snap_op.trainer_id = s.trainer_id AND snap_op.seq = s.seq AND snap_op.lane = 'train'
             WHERE s.status = 'live'
               AND COALESCE(s.last_sample_at, s.created_at) < $1::timestamptz - make_interval(secs => t.snapshot_ttl_s)
               AND COALESCE(s.last_sample_at, snap_op.finished_at, s.created_at) < $1::timestamptz - make_interval(secs => t.snapshot_ttl_s)
               AND NOT EXISTS (SELECT 1 FROM grad_trainer_ops o
                               WHERE o.trainer_id = s.trainer_id AND o.lane = 'sample'
                                 AND o.snapshot_seq = s.seq AND o.status IN ('queued', 'running'))
             LIMIT $2 FOR UPDATE OF j, t, s SKIP LOCKED
           )
           UPDATE grad_trainer_snapshots s SET status = 'released', released_at = $1::timestamptz
           FROM idle WHERE s.trainer_id = idle.trainer_id AND s.seq = idle.seq AND s.status = 'live'
           RETURNING s.seq`,
          [now.toISOString(), limit],
        )
      ).length,

    failPending: async (trainerId, error, statuses = ["queued", "running"]) => {
      const rows = await db.query(
        `WITH failed AS (
           SELECT id, seq, type, request_key FROM grad_trainer_ops
           WHERE trainer_id = $1 AND status = ANY($4::text[]) FOR UPDATE
         ),
         updated_ops AS (
           UPDATE grad_trainer_ops o
           SET status = 'failed', error = $2::jsonb, finished_at = $3::timestamptz,
               request = NULL, request_key = NULL
           FROM failed WHERE o.trainer_id = $1 AND o.id = failed.id
         ),
         released_snaps AS (
           UPDATE grad_trainer_snapshots s
           SET status = 'released', released_at = $3::timestamptz
           FROM failed
           WHERE s.trainer_id = $1 AND s.status = 'pending'
             AND failed.type = 'snapshot' AND s.seq = failed.seq
         )
         SELECT request_key FROM failed`,
        [trainerId, JSON.stringify(error), nowIso(clock), statuses],
      );
      if (rows.length > 0) signalTrainer(trainerId);

      return rows
        .map((r) => sn(r.request_key))
        .filter((k): k is string => k !== null);
    },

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
             SELECT trainer_id, id, result_key FROM grad_trainer_ops
             WHERE (${EXPIRING_RESULT}) AND finished_at < $1::timestamptz
             ORDER BY finished_at LIMIT $2 FOR UPDATE SKIP LOCKED
           )
           UPDATE grad_trainer_ops o
           SET result_key = NULL, result = NULL,
               error = jsonb_build_object('code', 'result_expired', 'message',
                 'This result was kept 24 hours after the op finished and has been deleted.')
           FROM old WHERE o.trainer_id = old.trainer_id AND o.id = old.id
           RETURNING old.result_key`,
          [cutoff.toISOString(), limit],
        )
      ).map((r) => sn(r.result_key)),

    insertMetric: async (input) => {
      const row = first(
        await db.query(
          `INSERT INTO grad_trainer_metrics (trainer_id, step, metrics, timestamp, created_at)
           VALUES ($1, $2, $3::jsonb, $4::timestamptz, $5::timestamptz)
           RETURNING step, metrics, timestamp`,
          [
            input.trainerId,
            input.step,
            JSON.stringify(input.metrics),
            input.timestamp,
            nowIso(clock),
          ],
        ),
      );
      if (!row) {
        throw new Error(
          `Failed to insert metric for trainer '${input.trainerId}'.`,
        );
      }

      return {
        step: n(row.step),
        metrics: (row.metrics ?? {}) as TrainerMetricRecord["metrics"],
        timestamp: iso(row.timestamp),
      };
    },

    listMetrics: async (trainerId, limit) => {
      const rows = await db.query(
        `SELECT step, metrics, timestamp
         FROM (
           SELECT seq, step, metrics, timestamp
           FROM grad_trainer_metrics
           WHERE trainer_id = $1
           ORDER BY seq DESC
           LIMIT $2
         ) recent
         ORDER BY seq ASC`,
        [trainerId, limit],
      );

      return rows.map((r) => ({
        step: n(r.step),
        metrics: (r.metrics ?? {}) as TrainerMetricRecord["metrics"],
        timestamp: iso(r.timestamp),
      }));
    },
  };
};
