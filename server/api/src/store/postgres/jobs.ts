import { portableModels, portableRun } from "./portable.js";
import type { NotifyBus, WorkerPresence } from "../../cache/index.js";
import { addSeconds, type Clock } from "../../clock.js";
import { queueLimit, workspaceInactive } from "../../errors.js";
import { newJobId } from "../../ids.js";
import {
  metricKind,
  metrics,
  PREEMPTION_LIMIT_MARK,
} from "../../telemetry/metrics.js";
import {
  CPU_TRAINABLE_GB,
  WORKER_CAPABILITIES as CAPABILITIES,
} from "../../contracts.js";
import { currentTraceparent } from "../../telemetry/tracing.js";
import type {
  IdempotencyInput,
  JobExpectation,
  JobFields,
  JobKind,
  JobPatch,
  JobRepository,
  JobStatus,
  ListFilter,
  Page,
  PageRequest,
  QueueCaps,
} from "../types.js";
import {
  expectClause,
  Params,
  setClause,
  type ColumnTypes,
  type Db,
  type Row,
} from "./db.js";
import { toEvent, toJob } from "./mappers.js";
import { filterSql, first, listNewest, nowIso } from "./shared.js";

/** Record fields stored on grad_jobs (`error` is the last_error column). */
const JOB_FIELDS: Readonly<Record<string, string>> = {
  status: "status",
  attempt: "attempt",
  failed_attempts: "failed_attempts",
  preemptions: "preemptions",
  max_attempts: "max_attempts",
  worker_id: "worker_id",
  worker_key: "worker_key",
  lease_expires_at: "lease_expires_at",
  lease_seconds: "lease_seconds",
  waiting_on: "waiting_on",
  error: "last_error",
  updated_at: "updated_at",
  finished_at: "finished_at",
};

const JOB_TYPES: ColumnTypes = {
  json: new Set(),
  timestamps: new Set(["lease_expires_at", "updated_at", "finished_at"]),
};

/** Splits a record patch into grad_jobs columns and the rest. */
const splitPatch = (
  patch: Readonly<Record<string, unknown>>,
): { job: Record<string, unknown>; rest: Record<string, unknown> } => {
  const job: Record<string, unknown> = {};
  const rest: Record<string, unknown> = {};
  for (const [field, value] of Object.entries(patch)) {
    if (value === undefined) continue;
    const column = JOB_FIELDS[field];
    if (column) job[column] = value;
    else rest[field] = value;
  }

  return { job, rest };
};

/**
 * Set in a queued job's payload once its `waiting_for_compute` phase is
 * written, so the maintenance tick skips it without reading its events
 * (cleared when the job is claimed or re-enters the queue).
 */
const WAITING_MARK = "waiting_marked";

const updateJobRow = async (
  db: Db,
  clock: Clock,
  id: string,
  columns: Record<string, unknown>,
  expect: JobExpectation | undefined,
  payload?: Record<string, unknown>,
  workers?: WorkerPresence,
  notify?: NotifyBus,
): Promise<Row | null> => {
  const params = new Params();
  const sets = setClause(
    { ...columns, updated_at: columns.updated_at ?? nowIso(clock) },
    JOB_TYPES,
    params,
  );
  // A job that (re)enters the queue has not been marked waiting for compute.
  const base =
    columns.status === "queued" ? `(payload - '${WAITING_MARK}')` : "payload";
  if (payload && Object.keys(payload).length > 0) {
    sets.push(
      `payload = ${base} || ${params.add(JSON.stringify(payload))}::jsonb`,
    );
  } else if (base !== "payload") {
    sets.push(`payload = ${base}`);
  }
  const where = `id = ${params.add(id)}${expectClause(expect, params)}`;
  const finishing = typeof columns.finished_at === "string";
  const row = first(
    await db.query(
      `UPDATE grad_jobs SET ${sets.join(", ")} WHERE ${where} RETURNING *${
        finishing
          ? ", (SELECT recipe_kind FROM grad_runs r WHERE r.id = grad_jobs.id) AS recipe_kind"
          : ""
      }`,
      params.values,
    ),
  );
  // Side effects run once committed: a rolled-back update never notifies or clears.
  if (row) {
    if (finishing) db.afterCommit(() => observeJobFinished(row));
    if (
      notify &&
      (columns.status !== undefined || columns.worker_id !== undefined)
    ) {
      db.afterCommit(() => notify.publish("job", id));
    }
    if (workers && columns.worker_id === null) {
      db.afterCommit(() => void workers.clearJobStats(id));
    }
  }

  return row;
};

/**
 * A failed job's grad_job_failures_total error_code, from its row: the
 * artifact import's code, else whether it ran out of attempts or
 * preemptions, else `job_error` (the worker reported the failure, or the job
 * could not be built).
 */
export const failureCode = (
  job: { failed_attempts: number; max_attempts: number; error: string | null },
  payload: unknown,
): string => {
  const artifact = (payload as { artifact?: { error_code?: unknown } } | null)
    ?.artifact;
  if (
    typeof artifact?.error_code === "string" &&
    FAILURE_CODES.has(artifact.error_code)
  ) {
    return artifact.error_code;
  }
  if (job.failed_attempts >= job.max_attempts) return "attempts_exhausted";
  if (job.error?.includes(PREEMPTION_LIMIT_MARK)) {
    return "preemptions_exhausted";
  }

  return "job_error";
};

const FAILURE_CODES = new Set(["invalid_artifact", "source_unavailable"]);

/** grad_job_duration_seconds for a job that just reached a terminal status. */
const observeJobFinished = (row: Row): void => {
  const job = toJob(row);
  if (!job.finished_at) return;
  const kind = metricKind(job);
  if (kind === "sync") {
    const source = (row.payload as { source?: { provider?: unknown } } | null)
      ?.source;
    metrics.sourceSyncs.inc({
      provider:
        typeof source?.provider === "string" ? source.provider : "unknown",
      status: job.status,
    });
  }
  const recipeKind =
    typeof row.recipe_kind === "string" ? row.recipe_kind : "none";
  if (job.status === "failed") {
    metrics.jobFailures.inc({
      kind,
      recipe_kind: recipeKind,
      error_code: failureCode(job, row.payload),
    });
  }
  metrics.jobDuration.observe(
    {
      kind,
      recipe_kind: recipeKind,
      status: job.status,
    },
    Math.max(
      0,
      (Date.parse(job.finished_at) - Date.parse(job.created_at)) / 1000,
    ),
  );
};

const insertJob = async (
  db: Db,
  clock: Clock,
  input: {
    kind: JobKind;
    workspaceId: string;
    maxAttempts: number;
    waitingOn?: string | null | undefined;
    payload?: Record<string, unknown>;
    idempotency?: IdempotencyInput | undefined;
    maxQueued?: number | undefined;
    minGpuMemoryGb?: number | null | undefined;
    status?: JobStatus | undefined;
  },
): Promise<string> => {
  const status = input.status ?? "queued";
  await assertWorkspaceActive(db, input.workspaceId);
  if (input.maxQueued !== undefined && status === "queued") {
    await assertQueueRoom(db, input.workspaceId, input.kind, input.maxQueued);
  }
  const ts = nowIso(clock);
  const id = newJobId(input.kind);
  // A worker's requests for this job join the creating request's trace.
  const traceparent = currentTraceparent();
  await db.query(
    `INSERT INTO grad_jobs
       (id, workspace_id, kind, status, max_attempts, waiting_on, payload,
        idempotency_key, request_hash, created_at, updated_at, min_gpu_memory_gb)
     VALUES ($1, $2, $3, $11, $4, $5, $6::jsonb, $7, $8, $9::timestamptz, $9::timestamptz, $10)`,
    [
      id,
      input.workspaceId,
      input.kind,
      input.maxAttempts,
      input.waitingOn ?? null,
      JSON.stringify({
        ...(input.payload ?? {}),
        ...(traceparent ? { traceparent } : {}),
      }),
      input.idempotency?.key ?? null,
      input.idempotency?.hash ?? null,
      ts,
      input.minGpuMemoryGb ?? null,
      status,
    ],
  );

  return id;
};

/** 403 for a suspended or deleted workspace (Cloud's lifecycle hooks): no new jobs. */
const assertWorkspaceActive = async (
  db: Db,
  workspaceId: string,
): Promise<void> => {
  const row = (
    await db.query(
      `SELECT state FROM grad_workspace_states
        WHERE workspace_id = $1 AND state <> 'active'`,
      [workspaceId],
    )
  )[0];
  if (row) throw workspaceInactive(String(row.state));
};

/** Advisory lock classes (two-key form): serializing per workspace or kind. */
const QUEUED_LOCK = 72_419_031;
const CLAIM_LOCK = 72_419_032;

/**
 * 429 queue_limit once `workspaceId` has `limit` queued jobs. Runs in the
 * insert's transaction under a per-workspace advisory lock, so concurrent
 * creates on several replicas cannot all slip under the cap.
 */
const assertQueueRoom = async (
  db: Db,
  workspaceId: string,
  kind: JobKind,
  limit: number,
): Promise<void> => {
  await db.query("SELECT pg_advisory_xact_lock($1, hashtext($2))", [
    QUEUED_LOCK,
    workspaceId,
  ]);
  const queued = Number(
    first(
      await db.query<{ n: string }>(
        `SELECT count(*) AS n FROM grad_jobs
         WHERE kind IN ('train', 'import', 'eval') AND status = 'queued' AND workspace_id = $1`,
        [workspaceId],
      ),
    )?.n ?? 0,
  );
  if (queued >= limit) {
    metrics.queueLimitRejections.inc({ kind });
    throw queueLimit(limit);
  }
};

/** No cap: a claim without maxRunning (store tests, tools). */
const UNCAPPED: QueueCaps = {
  train: 1e9,
  import: 1e9,
  eval: 1e9,
  trainer: 1e9,
  dataset: 1e9,
};

/** A worker may run train job `j` (alias): its recipe and GPU memory fit. */
const fitsWorker = (j: string, recipes: string, gpuMemory: string): string =>
  `(${recipes}::text[] IS NULL OR ${j}.kind <> 'train'
     OR EXISTS (SELECT 1 FROM grad_runs r WHERE r.id = ${j}.id AND r.recipe_kind = ANY(${recipes}::text[])))
   AND (${gpuMemory}::float8 IS NULL OR ${j}.kind NOT IN ('train', 'trainer') OR ${j}.min_gpu_memory_gb IS NULL
     OR ${j}.min_gpu_memory_gb <= ${gpuMemory}::float8)`;

/**
 * A worker may run job `j` (alias) given its declared capabilities (`caps`,
 * text[]). Jobs that read dataset records (train, eval, dataset jobs) need
 * `dataset_provider_snapshots`: an older worker would ignore a provider
 * sync's snapshot and pending rows (and train on hidden ones). Provider syncs
 * need `source_merge_sync`, exports also `export_include_raw`.
 *
 * A provider sync also waits in the queue, not on a lease, while its dataset
 * has a committed version still to fold, so it commits over its
 * predecessor's version rather than rebasing past it. Only for
 * SYNC_FOLD_WAIT_SECONDS from when it was last queued (a requeue sets
 * updated_at, and waits again): a fold that keeps failing must not hold the
 * sync forever (it then runs, and fails visibly if it must). A mapping replay
 * too: it then replays the readable version, whose provider data the versions
 * still to fold don't change (their syncs mapped with the current mapper, and
 * pushes carry no provider data).
 */
const SYNC_FOLD_WAIT_SECONDS = 600;
const capableOf = (j: string, caps: string, now: string): string =>
  `('portable_sft_v1' <> ALL(${caps}::text[]) OR ${j}.kind IN ('import', 'dataset') OR (${j}.kind = 'train' AND ${portableRun(j, "$10")}))
   AND (${j}.kind <> 'trainer' OR coalesce(${j}.min_gpu_memory_gb, 0) >
        CASE WHEN ${j}.min_gpu_memory_gb <= ${CPU_TRAINABLE_GB}
          THEN ($9::float8[])[1] ELSE ($9::float8[])[2] END)
   AND (${j}.kind <> 'train' OR NOT EXISTS (
      SELECT 1 FROM jsonb_to_recordset($8::jsonb) AS gpu(memory float8, recipes text[], portable boolean, busy boolean)
      WHERE (NOT gpu.busy OR ${j}.min_gpu_memory_gb IS NULL OR ${j}.min_gpu_memory_gb > ${CPU_TRAINABLE_GB})
        AND ${fitsWorker(j, "gpu.recipes", "gpu.memory")}
        AND (NOT gpu.portable OR ${portableRun(j, "$10")})))
   AND (${j}.kind NOT IN ('train', 'eval', 'dataset')
     OR '${CAPABILITIES.datasetProviderSnapshots}' = ANY(${caps}::text[]))
   AND (${j}.kind <> 'import' OR ${j}.payload->'source'->>'kind' IS DISTINCT FROM 'provider'
     OR ('${CAPABILITIES.sourceMergeSync}' = ANY(${caps}::text[])
         AND (${j}.updated_at < ${now}::timestamptz - make_interval(secs => ${SYNC_FOLD_WAIT_SECONDS})
           OR NOT EXISTS (SELECT 1 FROM grad_datasets d
             WHERE d.id = ${j}.payload->>'dataset_id' AND d.version > d.ready_version))))
   AND (${j}.kind <> 'dataset' OR ${j}.payload->>'op' IS DISTINCT FROM 'export'
     OR '${CAPABILITIES.exportIncludeRaw}' = ANY(${caps}::text[]))`;

/**
 * The job a claim takes (CTE chain ending in `pick`; $1 kinds, $2 recipes,
 * $3 the worker's GPU memory, $4 running caps per kind, $5 smallest online
 * train worker GPU memory in GB from `WorkerPresence` or null, $6 the
 * worker's capabilities, $7 now). Fair share:
 * among workspaces below their running cap for the kind, the one with the
 * fewest running jobs (ties: its oldest job this worker can run), then that
 * job. A GPU worker first takes runs no smaller online GPU fits (fair share
 * among those, and before its own workspace's older small runs), so a big run
 * is never starved by small runs that any worker could take.
 */
const pickJob = `WITH RECURSIVE running AS (
    SELECT workspace_id, kind, count(*)::int AS n FROM grad_jobs
    WHERE status = 'running' AND kind = ANY($1::text[])
    GROUP BY workspace_id, kind
  ), spaces AS (
    -- Each kind's workspaces with queued jobs: a loose index scan,
    -- one probe per workspace however long its queue is.
    -- ('' sorts before every workspace id and names none.)
    SELECT k AS kind, ''::text AS workspace_id FROM unnest($1::text[]) k
    UNION ALL
    SELECT s.kind, (
      SELECT min(workspace_id) FROM grad_jobs
      WHERE kind = s.kind AND status = 'queued' AND workspace_id > s.workspace_id
    )
    FROM spaces s WHERE s.workspace_id IS NOT NULL
  ), heads AS (
    -- Each workspace's oldest job this worker can run; on a GPU bigger than
    -- the smallest online, its oldest job no smaller GPU fits comes first
    -- (an older small run is left to a small GPU). Each probe walks the
    -- queue index in order; the first is skipped on other workers.
    SELECT h.* FROM spaces s CROSS JOIN LATERAL (
      (SELECT j.id, j.kind, j.workspace_id, j.created_at, j.min_gpu_memory_gb FROM grad_jobs j
       WHERE j.kind = s.kind AND j.workspace_id = s.workspace_id
         AND j.status = 'queued' AND j.waiting_on IS NULL
         AND ${fitsWorker("j", "$2", "$3")}
         AND ${capableOf("j", "$6", "$7")}
         AND $3::float8 > $5::float8
         AND j.min_gpu_memory_gb > $5::float8
       ORDER BY j.created_at, j.id COLLATE "C" LIMIT 1)
      UNION ALL
      (SELECT j.id, j.kind, j.workspace_id, j.created_at, j.min_gpu_memory_gb FROM grad_jobs j
       WHERE j.kind = s.kind AND j.workspace_id = s.workspace_id
         AND j.status = 'queued' AND j.waiting_on IS NULL
         AND ${fitsWorker("j", "$2", "$3")}
         AND ${capableOf("j", "$6", "$7")}
       ORDER BY j.created_at, j.id COLLATE "C" LIMIT 1)
      LIMIT 1
    ) h
    WHERE s.workspace_id IS NOT NULL AND s.workspace_id <> ''
  ), pick AS (
    SELECT h.id FROM heads h
    LEFT JOIN running r ON r.workspace_id = h.workspace_id AND r.kind = h.kind
    WHERE coalesce(r.n, 0) < coalesce(($4::jsonb ->> h.kind)::int, 1000000000)
    ORDER BY h.kind = 'trainer' DESC,
             ($3::float8 IS NOT NULL
              AND coalesce(h.min_gpu_memory_gb > $5::float8, false)) DESC,
             coalesce(r.n, 0), h.created_at, h.id COLLATE "C"
    LIMIT 1
  )`;

/** Runs `fn` after every earlier call with the same key has settled (an in-process queue). */
const turns = new Map<string, Promise<unknown>>();
const inTurn = <T>(key: string, fn: () => Promise<T>): Promise<T> => {
  const run = (turns.get(key) ?? Promise.resolve()).then(fn, fn);
  const done = run.catch(() => undefined);
  turns.set(key, done);
  void done.then(() => {
    if (turns.get(key) === done) turns.delete(key);
  });

  return run;
};

const listLeasedWorkerIds = async (db: Db, now: Date): Promise<Set<string>> => {
  const rows = await db.query<{ worker_id: string }>(
    `SELECT DISTINCT worker_id FROM grad_jobs
     WHERE worker_id IS NOT NULL AND lease_expires_at > $1::timestamptz`,
    [now.toISOString()],
  );

  return new Set(rows.map((r) => r.worker_id));
};

export const createJobRepository = (
  db: Db,
  clock: Clock,
  workers: WorkerPresence,
  notify: NotifyBus,
): JobRepository => ({
  assertQueueRoom: (workspaceId, kind, limit) =>
    assertQueueRoom(db, workspaceId, kind, limit),

  getById: async (id) => {
    const row = first(
      await db.query("SELECT * FROM grad_jobs WHERE id = $1", [id]),
    );

    return row ? toJob(row) : null;
  },
  update: async (id, patch, expect) => {
    const row = await updateJobRow(
      db,
      clock,
      id,
      splitPatch(patch).job,
      expect,
      undefined,
      workers,
      notify,
    );

    return row ? toJob(row) : null;
  },
  claimNext: async ({
    workerId,
    workerKey,
    leaseSeconds,
    now,
    kinds,
    recipes,
    gpuMemoryGb,
    maxRunning,
    capabilities,
  }) => {
    const smallestOnlineGpuGb =
      kinds.includes("train") &&
      gpuMemoryGb !== undefined &&
      gpuMemoryGb !== null
        ? await workers.smallestTrainGpuGb(
            now,
            await listLeasedWorkerIds(db, now),
          )
        : null;

    const fallback = capabilities?.includes("local_cpu_fallback");
    // Only a known CPU-sized job can bypass a busy compatible GPU.
    const leased =
      fallback && (kinds.includes("train") || kinds.includes("trainer"))
        ? await listLeasedWorkerIds(db, now)
        : new Set<string>();
    const training =
      fallback && kinds.includes("train")
        ? (await workers.listOnline("train", now))
            .filter(
              (w) =>
                w.gpuMemoryGb !== null &&
                w.capabilities?.includes(CAPABILITIES.datasetProviderSnapshots),
            )
            .map((w) => ({
              memory: w.gpuMemoryGb,
              busy: leased.has(w.id),
              recipes: w.recipes,
              portable: w.capabilities?.includes("portable_sft_v1"),
            }))
        : [];
    let idleMemory = -1;
    let onlineMemory = -1;
    if (fallback && kinds.includes("trainer")) {
      for (const w of await workers.listOnline("trainer", now)) {
        if (
          w.capabilities?.includes("portable_sft_v1") ||
          w.gpuMemoryGb === null
        )
          continue;
        onlineMemory = Math.max(onlineMemory, w.gpuMemoryGb);
        if (!leased.has(w.id)) idleMemory = Math.max(idleMemory, w.gpuMemoryGb);
      }
    }

    const params = [
      [...kinds],
      recipes ? [...recipes] : null,
      gpuMemoryGb ?? null,
      JSON.stringify(maxRunning ?? UNCAPPED),
      smallestOnlineGpuGb,
      [...(capabilities ?? [])],
      now.toISOString(),
      JSON.stringify(training),
      [idleMemory, onlineMemory],
      portableModels(),
    ];
    const kindsKey = [...kinds].sort().join(",");
    // A poll that would claim nothing (an empty queue, or every queued job
    // capped or too big for this worker) answers from this unlocked read and
    // never queues on the claim lock: 200 idle workers polling every second
    // would otherwise outrun the lock's ~50 claims/s (p1-scale).
    const candidate = await db.query(`${pickJob} SELECT id FROM pick`, params);
    if (candidate.length === 0) return null;

    // One claim of these kinds at a time per replica, so lock waiters never
    // hold more than one pool connection; the advisory locks below serialize
    // the replicas. Claims of a kind take one advisory lock each (in kind
    // order, so multi-kind claims cannot deadlock), which makes the running
    // counts and caps exact across replicas; SKIP LOCKED leaves rows another
    // writer (a cancel) holds.
    return inTurn(kindsKey, () =>
      db.atomic(async () => {
        for (const kind of [...kinds].sort()) {
          await db.query("SELECT pg_advisory_xact_lock($1, hashtext($2))", [
            CLAIM_LOCK,
            kind,
          ]);
        }
        const row = first(
          await db.query(
            `${pickJob}, locked AS (
               SELECT id FROM grad_jobs
               WHERE id = (SELECT id FROM pick) AND status = 'queued'
               FOR UPDATE SKIP LOCKED
             )
             UPDATE grad_jobs
             SET status = 'running', attempt = attempt + 1, worker_id = $11, worker_key = $12,
                 lease_expires_at = $13::timestamptz, lease_seconds = $14, updated_at = $7::timestamptz,
                 billed_through = 0, billed_cost = 0, billed_at = $7::timestamptz,
                 payload = payload - '${WAITING_MARK}'
             WHERE id = (SELECT id FROM locked)
             RETURNING *`,
            [
              ...params,
              workerId,
              workerKey,
              addSeconds(now, leaseSeconds).toISOString(),
              leaseSeconds,
            ],
          ),
        );
        if (row) {
          const jobId = String(row.id);
          db.afterCommit(() => {
            notify.publish("job", jobId);
            void workers.clearJobStats(jobId);
          });
        }

        return row ? toJob(row) : null;
      }),
    );
  },
  heldBy: async ({ workerId, workerKey, kinds }) => {
    const row = first(
      await db.query(
        `SELECT * FROM grad_jobs
         WHERE worker_id = $1 AND worker_key = $2
           AND status IN ('running', 'cancelled') AND kind = ANY($3::text[])
         ORDER BY updated_at DESC LIMIT 1`,
        [workerId, workerKey, [...kinds]],
      ),
    );

    return row ? toJob(row) : null;
  },
  listExpiredLeases: async (now, limit) =>
    (
      await db.query(
        `SELECT * FROM grad_jobs
         WHERE worker_id IS NOT NULL
           AND lease_expires_at + make_interval(secs => lease_seconds / 3.0) < $1::timestamptz
         ORDER BY lease_expires_at LIMIT $2`,
        [now.toISOString(), limit],
      )
    ).map((r) => toJob(r)),
  advanceBilling: async ({ id, attempt, from, through, cost, at }) =>
    (
      await db.query(
        `UPDATE grad_jobs SET billed_through = $4, billed_cost = $5, billed_at = $6::timestamptz
         WHERE id = $1 AND attempt = $2 AND billed_through = $3 RETURNING id`,
        [id, attempt, from, through, cost, at.toISOString()],
      )
    ).length > 0,
  markWaiting: async (ids) => {
    await db.query(
      `UPDATE grad_jobs SET payload = payload || jsonb_build_object('${WAITING_MARK}', true)
       WHERE id = ANY($1::text[]) AND status = 'queued'`,
      [[...ids]],
    );
  },
  recordWorkerStats: (id, attempt, kind, stats, ttlSeconds = 300) =>
    workers.recordJobStats(id, attempt, kind, stats, ttlSeconds, clock.now()),
  getWorkerPhase: async (id, attempt) =>
    (await workers.getJobStats(id, attempt))?.phase ?? null,
  listWaitingOn: async (jobId) =>
    (
      await db.query(
        `SELECT * FROM grad_jobs WHERE waiting_on = $1 AND status = 'queued'
         ORDER BY created_at, id COLLATE "C"`,
        [jobId],
      )
    ).map((r) => toJob(r)),
  findIdempotent: async (workspaceId, key) =>
    first(
      await db.query<{ id: string; request_hash: string }>(
        "SELECT id, request_hash FROM grad_jobs WHERE workspace_id = $1 AND idempotency_key = $2",
        [workspaceId, key],
      ),
    ),
  appendEvent: async ({ jobId, attempt, type, step, key, payload }) => {
    const natural = key ?? String(step);
    // A job's events commit in seq order: the insert takes the job row's lock
    // (held to the end of the caller's transaction) before it draws a seq. A
    // reader follows a job by `seq > cursor`, so an event that drew a lower
    // seq but committed later (a metric still billing while a checkpoint
    // event commits) would otherwise be skipped by every live stream.
    const inserted = first(
      await db.query(
        `WITH job AS (SELECT id FROM grad_jobs WHERE id = $1 FOR NO KEY UPDATE)
         INSERT INTO grad_job_events (job_id, attempt, type, step, key, payload, created_at)
         SELECT $1::text, $2::int, $3::text, $4::int, $5::text, $6::jsonb, $7::timestamptz
           FROM (SELECT 1) AS one LEFT JOIN job ON true
         ON CONFLICT (job_id, attempt, type, key) DO NOTHING RETURNING *`,
        [
          jobId,
          attempt,
          type,
          step,
          natural,
          JSON.stringify(payload),
          nowIso(clock),
        ],
      ),
    );
    if (inserted) {
      db.afterCommit(() => notify.publish("job", jobId));

      return toEvent(inserted);
    }
    const existing = first(
      await db.query(
        `SELECT * FROM grad_job_events
         WHERE job_id = $1 AND attempt = $2 AND type = $3 AND key = $4`,
        [jobId, attempt, type, natural],
      ),
    );

    return toEvent(
      existing ?? {
        seq: 0,
        attempt,
        type,
        step,
        payload,
        created_at: nowIso(clock),
      },
    );
  },
  listEvents: async (jobId, types, afterSeq, limit) =>
    (
      await db.query(
        `SELECT * FROM grad_job_events WHERE job_id = $1 AND type = ANY($2::text[]) AND seq > $3
         ORDER BY seq LIMIT $4`,
        [
          jobId,
          typeof types === "string" ? [types] : [...types],
          afterSeq,
          limit,
        ],
      )
    ).map(toEvent),
  listMetricCurve: async (jobId, afterSeq, maxPoints) =>
    // Windows over narrow rows (seq, step, has_eval); payloads are read only
    // for the kept points. later_step: the lowest step written after a point
    // (a frame from UNBOUNDED PRECEDING is incremental; one ending at
    // UNBOUNDED FOLLOWING is quadratic). 100k points: ~300 ms.
    (
      await db.query(
        `WITH points AS MATERIALIZED (
           SELECT seq, step,
                  jsonb_typeof(payload->'eval_loss') = 'number'
                    OR (jsonb_typeof(payload->'eval_metrics') = 'object' AND payload->'eval_metrics' <> '{}'::jsonb) AS has_eval
           FROM grad_job_events WHERE job_id = $1 AND type = 'metric' AND seq > $2
         ), curve AS (
           SELECT seq, step, has_eval,
                  min(step) OVER (ORDER BY seq DESC ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS later_step
           FROM points
         ), kept AS (
           SELECT seq, row_number() OVER (PARTITION BY has_eval ORDER BY seq) AS rn,
                  count(*) OVER (PARTITION BY has_eval) AS n
           FROM curve WHERE later_step IS NULL OR step < later_step
         )
         SELECT e.* FROM kept JOIN grad_job_events e ON e.seq = kept.seq
         WHERE (kept.n - kept.rn) % ceil(kept.n::numeric / $3)::bigint = 0
         ORDER BY e.seq`,
        [jobId, afterSeq, maxPoints],
      )
    ).map(toEvent),
  listEventsSince: async (cursors, limitPerJob) =>
    cursors.length === 0
      ? []
      : (
          await db.query(
            `SELECT e.* FROM unnest($1::text[], $2::bigint[]) AS c(job_id, after_seq)
             CROSS JOIN LATERAL (
               SELECT * FROM grad_job_events
               WHERE job_id = c.job_id AND seq > c.after_seq ORDER BY seq LIMIT $3
             ) e
             ORDER BY e.seq`,
            [
              cursors.map((c) => c.jobId),
              cursors.map((c) => c.afterSeq),
              limitPerJob,
            ],
          )
        ).map((r) => ({ ...toEvent(r), job_id: String(r.job_id) })),
  jobStates: async (ids) =>
    ids.length === 0
      ? []
      : (
          await db.query<{
            id: string;
            status: JobStatus;
            worker_id: string | null;
          }>(
            "SELECT id, status, worker_id FROM grad_jobs WHERE id = ANY($1::text[])",
            [[...ids]],
          )
        ).map((r) => ({ id: r.id, status: r.status, worker_id: r.worker_id })),
  countLeasedWorkers: async (kind, now) =>
    Number(
      first(
        await db.query<{ n: string }>(
          `SELECT count(DISTINCT worker_id) AS n FROM grad_jobs
           WHERE kind = $1 AND worker_id IS NOT NULL AND lease_expires_at > $2::timestamptz`,
          [kind, now.toISOString()],
        ),
      )?.n ?? 0,
    ),
  listUnclaimedSince: async (kind, before, limit, maxRunning) =>
    (
      await db.query(
        `SELECT j.* FROM grad_jobs j
         JOIN LATERAL (
           SELECT e.payload->>'phase' AS phase, e.created_at AS phase_at FROM grad_job_events e
           WHERE e.job_id = j.id AND e.type = 'phase' ORDER BY e.seq DESC LIMIT 1
         ) p ON true
         WHERE j.status = 'queued' AND j.waiting_on IS NULL AND j.kind = $1
           AND NOT (j.payload ? '${WAITING_MARK}')
           AND p.phase = 'queued' AND p.phase_at < $2::timestamptz
           AND ($4::int IS NULL OR (
             SELECT count(*) FROM grad_jobs r
             WHERE r.kind = j.kind AND r.status = 'running' AND r.workspace_id = j.workspace_id
           ) < $4::int)
         ORDER BY j.created_at, j.id COLLATE "C" LIMIT $3`,
        [kind, before.toISOString(), limit, maxRunning ?? null],
      )
    ).map((r) => toJob(r)),
  seeWorker: (worker) => workers.seeWorker(worker),
  touchWorker: (id, now) => workers.touchWorker(id, now),
  queueSnapshot: async (kind, ids, now, sftModel) => {
    const shares = await db.query(
      `SELECT workspace_id,
              count(*) FILTER (WHERE status = 'queued' AND waiting_on IS NULL)::int AS queued,
              count(*) FILTER (WHERE status = 'running')::int AS running,
              min(created_at) FILTER (WHERE status = 'queued' AND waiting_on IS NULL) AS oldest
       FROM grad_jobs WHERE kind = $1 AND status IN ('queued', 'running')
       GROUP BY workspace_id`,
      [kind],
    );
    const leasedWorkerIds = await listLeasedWorkerIds(db, now);
    const online = await workers.listOnline(kind, now, leasedWorkerIds);
    const portable = online
      .filter((w) => w.capabilities?.includes("portable_sft_v1"))
      .map((w) => w.gpuMemoryGb);
    const models = portable.length ? portableModels() : [];
    const ranks =
      ids.length === 0
        ? []
        : await db.query(
            `SELECT j.id, ${models.length ? portableRun("j", "$2") : "false"} AS portable, (
               SELECT count(*)::int FROM grad_jobs o
               WHERE o.kind = j.kind AND o.status = 'queued' AND o.waiting_on IS NULL
                 AND o.workspace_id = j.workspace_id
                 AND (o.created_at, o.id COLLATE "C") < (j.created_at, j.id COLLATE "C")
             ) AS rank
             FROM grad_jobs j WHERE j.id = ANY($1::text[])`,
            models.length ? [[...ids], models] : [[...ids]],
          );

    return {
      shares: shares.map((r) => ({
        workspace_id: String(r.workspace_id),
        queued: Number(r.queued),
        running: Number(r.running),
        oldest:
          r.oldest === null || r.oldest === undefined
            ? null
            : new Date(r.oldest as string).toISOString(),
      })),
      ranks: Object.fromEntries(
        ranks.map((r) => [String(r.id), Number(r.rank)]),
      ),
      portableGpusByJob: Object.fromEntries(
        ranks.filter((r) => r.portable).map((r) => [String(r.id), portable]),
      ),
      workerGpus: online
        .filter(
          (w) =>
            !w.capabilities?.includes("portable_sft_v1") ||
            (sftModel && models.includes(sftModel)),
        )
        .map((w) => w.gpuMemoryGb),
      cpuWorkers: online.filter((w) => w.device === "cpu").length,
    };
  },
  deleteEventsBefore: async (before, limit) =>
    (
      await db.query(
        // Oldest first by created_at, not seq: with stale statistics an
        // ORDER BY seq walked the primary key past millions of live rows to
        // find the last few expired ones (6 s a batch, p1-scale).
        `DELETE FROM grad_job_events WHERE seq IN (
           SELECT seq FROM grad_job_events WHERE created_at < $1::timestamptz
           ORDER BY created_at LIMIT $2)
         RETURNING seq`,
        [before.toISOString(), limit],
      )
    ).length,
});

/**
 * Repository for one job kind whose record is the job row joined with its
 * domain table (runs, evals) or its payload (imports). Updates split the
 * patch: queue fields and the expectation go to grad_jobs, the rest to the
 * domain table or payload, in one transaction.
 */
export const createJobBackedRepository = <R extends JobFields<string>>(
  db: Db,
  clock: Clock,
  spec: {
    kind: JobKind;
    /** null: domain fields live in grad_jobs.payload. */
    table: string | null;
    /** The FROM clause reads use (default: grad_jobs joined with `table`). */
    from?: string;
    types: ColumnTypes;
    map: (row: Row) => R;
    workers?: WorkerPresence | undefined;
    notify?: NotifyBus | undefined;
  },
) => {
  const from =
    spec.from ??
    (spec.table ? `grad_jobs JOIN ${spec.table} USING (id)` : "grad_jobs");
  const byId = async (where: string, params: unknown[]): Promise<R | null> => {
    const row = first(
      await db.query(
        `SELECT * FROM ${from} WHERE kind = '${spec.kind}' AND ${where}`,
        params,
      ),
    );

    return row ? spec.map(row) : null;
  };

  return {
    get: (workspaceId: string, id: string) =>
      byId("workspace_id = $1 AND id = $2", [workspaceId, id]),
    getById: (id: string) => byId("id = $1", [id]),
    /** `where` over grad_jobs (and the domain table), first match. */
    find: (where: string, params: unknown[]) => byId(where, params),
    /** Every match of `where`, newest first (at most `limit`). */
    findAll: async (
      where: string,
      params: unknown[],
      limit: number,
    ): Promise<R[]> =>
      (
        await db.query(
          `SELECT * FROM ${from} WHERE kind = '${spec.kind}' AND ${where}
           ORDER BY created_at DESC, id COLLATE "C" DESC LIMIT ${Math.trunc(limit)}`,
          params,
        )
      ).map(spec.map),
    /** `where`: an extra condition (constant SQL) on the listed rows. */
    list: (
      workspaceId: string,
      page: PageRequest,
      filter?: ListFilter,
      where?: string,
    ): Promise<Page<R>> => {
      const params = new Params();

      return listNewest(db, {
        table: from,
        where: `kind = '${spec.kind}' AND workspace_id = ${params.add(workspaceId)}${where ? ` AND ${where}` : ""}${filterSql(params, filter)}`,
        params,
        page,
        map: spec.map,
      });
    },
    update: (
      id: string,
      patch: JobPatch<string> & Record<string, unknown>,
      expect?: JobExpectation<string>,
    ): Promise<R | null> =>
      db.atomic(async () => {
        const { job, rest } = splitPatch(patch);
        const updated = await updateJobRow(
          db,
          clock,
          id,
          job,
          expect as JobExpectation | undefined,
          spec.table ? undefined : rest,
          spec.workers,
          spec.notify,
        );
        if (!updated) return null;
        if (spec.table && Object.keys(rest).length > 0) {
          const params = new Params();
          const sets = setClause(rest, spec.types, params);
          await db.query(
            `UPDATE ${spec.table} SET ${sets.join(", ")} WHERE id = ${params.add(id)}`,
            params.values,
          );
          if (
            spec.table === "grad_trainers" &&
            rest.close_seq !== undefined &&
            spec.notify
          ) {
            const notify = spec.notify;
            db.afterCommit(() => notify.publish("trainer", id));
          }
        }

        return byId("id = $1", [id]);
      }),
    /** Inserts the job row and, with a table, its domain row. */
    insert: (
      job: Parameters<typeof insertJob>[2],
      domain: Record<string, unknown> | null,
    ): Promise<R> =>
      db.atomic(async () => {
        const id = await insertJob(db, clock, job);
        if (spec.table && domain) {
          const params = new Params();
          const columns = ["id", ...Object.keys(domain)];
          const values = [
            params.add(id),
            ...Object.entries(domain).map(([column, value]) =>
              spec.types.json.has(column)
                ? `${params.add(value === null ? null : JSON.stringify(value))}::jsonb`
                : params.add(value),
            ),
          ];
          await db.query(
            `INSERT INTO ${spec.table} (${columns.map((c) => `"${c}"`).join(", ")})
             VALUES (${values.join(", ")})`,
            params.values,
          );
        }
        const created = await byId("id = $1", [id]);
        if (!created) throw new Error(`Job '${id}' vanished.`);

        return created;
      }),
  };
};
