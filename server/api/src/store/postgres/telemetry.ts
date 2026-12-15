import { portableModels, portableRun } from "./portable.js";
import type { WorkerPresence } from "../../cache/index.js";
import type { TelemetryRepository, TelemetrySnapshot } from "../types.js";
import type { Db } from "./db.js";
import { n as num } from "./mappers.js";

/**
 * The few aggregate reads behind grad-server's gauges, run once per
 * maintenance tick (a handful of GROUP BYs over open jobs and sources).
 * Live worker presence and heartbeat stats come from `WorkerPresence`
 * (Redis/memory) rather than Postgres JSONB rewrites.
 */
export const createTelemetryRepository = (
  db: Db,
  workerPresence: WorkerPresence,
): TelemetryRepository => ({
  activeWorkerIds: async (_now, kinds): Promise<string[]> => {
    if (kinds.length === 0) return [];
    // Include every worker that still owns a running job (covering reaper
    // grace and post-revoke checkpointing until the job completes or is reaped).
    const rows = await db.query<{ worker_id: string }>(
      `SELECT DISTINCT worker_id
       FROM grad_jobs
       WHERE worker_id IS NOT NULL
         AND status IN ('running', 'cancelled')
         AND kind = ANY($1::text[])`,
      [[...kinds]],
    );
    return rows.map((r) => r.worker_id);
  },

  snapshot: async (now, options): Promise<TelemetrySnapshot> => {
    const at = now.toISOString();
    // Open jobs. A queued job whose latest phase event is waiting_for_compute
    // reports that state; a job waiting on another job is blocked. Source
    // syncs (imports whose source names a source_id) are kind `sync`.
    const jobs = await db.query(
      `SELECT CASE WHEN j.kind = 'import' AND j.payload->'source' ? 'source_id' THEN 'sync' ELSE j.kind END AS kind,
              CASE WHEN j.status = 'queued' AND j.waiting_on IS NOT NULL THEN 'blocked'
                   WHEN j.status = 'queued' AND p.phase = 'waiting_for_compute' THEN 'waiting_for_compute'
                   ELSE j.status END AS state,
              ${options.byWorkspace ? "j.workspace_id" : "NULL"} AS workspace_id,
              count(*) AS n,
              count(*) FILTER (WHERE (j.status = 'queued' AND j.waiting_on IS NULL) OR j.worker_id IS NOT NULL) AS open,
              max(EXTRACT(EPOCH FROM ($1::timestamptz - j.updated_at)))
                FILTER (WHERE j.status = 'queued' AND j.waiting_on IS NULL) AS oldest
       FROM grad_jobs j
       LEFT JOIN LATERAL (
         SELECT e.payload->>'phase' AS phase FROM grad_job_events e
         WHERE e.job_id = j.id AND e.type = 'phase' ORDER BY e.seq DESC LIMIT 1
       ) p ON j.status = 'queued'
       WHERE j.status IN ('queued', 'running', 'awaiting_outputs', 'awaiting_scores') OR j.worker_id IS NOT NULL
       GROUP BY 1, 2, 3`,
      [at],
    );

    // Active leased jobs (narrow index-backed scan, zero JSONB parsing).
    const leased = await db.query<{
      id: string;
      kind: string;
      attempt: number;
      worker_id: string;
      status: string;
      flush_lag: number | null;
    }>(
      `SELECT id, kind, attempt, worker_id, status,
              CASE WHEN status = 'running'
                   THEN EXTRACT(EPOCH FROM ($1::timestamptz - coalesce(billed_at, updated_at)))
                   ELSE NULL END AS flush_lag
       FROM grad_jobs
       WHERE worker_id IS NOT NULL AND lease_expires_at > $1::timestamptz`,
      [at],
    );

    const jobStats = await workerPresence.getManyJobStats(
      leased.map((r) => ({ id: r.id, attempt: num(r.attempt) })),
    );

    const workerByKind = new Map<
      string,
      {
        workerIds: Set<string>;
        tokensPerSecond: number;
        gpuMemory: number;
        gpuUtilSum: number;
        gpuUtilCount: number;
        flushLag: number | null;
      }
    >();
    const phaseCounts = new Map<
      string,
      { kind: string; phase: string; count: number }
    >();

    for (const row of leased) {
      let agg = workerByKind.get(row.kind);
      if (!agg) {
        agg = {
          workerIds: new Set(),
          tokensPerSecond: 0,
          gpuMemory: 0,
          gpuUtilSum: 0,
          gpuUtilCount: 0,
          flushLag: null,
        };
        workerByKind.set(row.kind, agg);
      }
      agg.workerIds.add(row.worker_id);
      if (row.flush_lag !== null && row.flush_lag !== undefined) {
        const lag = num(row.flush_lag);
        agg.flushLag =
          agg.flushLag === null ? lag : Math.max(agg.flushLag, lag);
      }
      const stats = jobStats.get(row.id);
      if (stats) {
        if (stats.tokens_per_second !== undefined) {
          agg.tokensPerSecond += stats.tokens_per_second;
        }
        if (stats.gpu_memory_used_bytes !== undefined) {
          agg.gpuMemory += stats.gpu_memory_used_bytes;
        }
        if (stats.gpu_utilization !== undefined) {
          agg.gpuUtilSum += stats.gpu_utilization;
          agg.gpuUtilCount += 1;
        }
        if (stats.phase !== undefined) {
          const pk = `${row.kind}\u0000${stats.phase}`;
          const existing = phaseCounts.get(pk);
          if (existing) existing.count += 1;
          else
            phaseCounts.set(pk, {
              kind: row.kind,
              phase: stats.phase,
              count: 1,
            });
        }
      }
    }

    // Fair share: per kind and workspace, the queued jobs its running cap
    // holds back, and how long the next job of each uncapped workspace waits.
    const caps = JSON.stringify(
      options.maxRunning ?? { train: 1e9, import: 1e9, eval: 1e9 },
    );
    const queue = await db.query(
      `WITH s AS (
         SELECT kind, workspace_id,
                count(*) FILTER (WHERE status = 'queued' AND waiting_on IS NULL) AS q,
                count(*) FILTER (WHERE status = 'running') AS r,
                min(updated_at) FILTER (WHERE status = 'queued' AND waiting_on IS NULL) AS oldest,
                coalesce(($2::jsonb ->> kind)::int, 1000000000) AS cap
         FROM grad_jobs WHERE status IN ('queued', 'running')
         GROUP BY kind, workspace_id
       )
       SELECT kind,
              sum(greatest(0, q - greatest(0, cap - r))) AS over_limit,
              max(EXTRACT(EPOCH FROM ($1::timestamptz - oldest))) FILTER (WHERE q > 0 AND r < cap) AS wait
       FROM s GROUP BY kind`,
      [at, caps],
    );

    // A mixed queue cannot safely trigger a portable-only overflow worker.
    const [portable] = await db.query(
      `SELECT CASE WHEN bool_and(j.kind = 'train' AND ${portableRun("j", "$1")})
         THEN greatest(1, max(j.min_gpu_memory_gb)) ELSE 0 END AS required
       FROM grad_jobs j WHERE j.kind IN ('train','trainer') AND j.status = 'queued' AND j.waiting_on IS NULL`,
      [portableModels()],
    );

    const leasedWorkers = new Set(leased.map((r) => r.worker_id));
    const onlineTrain = (
      await workerPresence.listOnline("train", now, leasedWorkers)
    ).filter((w) => !w.capabilities?.includes("portable_sft_v1"));
    let unfit = 0;
    if (
      onlineTrain.length > 0 &&
      onlineTrain.every((w) => w.gpuMemoryGb !== null)
    ) {
      const maxGpuGb = Math.max(
        ...onlineTrain.map((w) => w.gpuMemoryGb as number),
      );
      const unfitRows = await db.query<{ n: string }>(
        `SELECT count(*) AS n FROM grad_jobs j
         WHERE j.kind = 'train' AND j.status = 'queued' AND j.waiting_on IS NULL
           AND j.min_gpu_memory_gb IS NOT NULL
           AND j.min_gpu_memory_gb > $1::float8`,
        [maxGpuGb],
      );
      unfit = num(unfitRows[0]?.n);
    }

    // Sync lag: how long an active scheduled source has gone without a
    // successful sync (since its creation when it never synced).
    const sources = await db.query(
      `SELECT provider, count(*) AS n,
              count(*) FILTER (WHERE status = 'paused') AS paused,
              max(consecutive_failures) AS failures,
              max(EXTRACT(EPOCH FROM ($1::timestamptz - coalesce(last_synced_at, created_at))))
                FILTER (WHERE status = 'active' AND schedule IS NOT NULL) AS lag
       FROM grad_sources GROUP BY provider`,
      [at],
    );

    return {
      sources: sources.map((r) => ({
        provider: String(r.provider),
        count: num(r.n),
        paused: num(r.paused),
        max_consecutive_failures: num(r.failures),
        sync_lag_seconds: num(r.lag),
      })),
      jobs: jobs.map((r) => ({
        kind: String(r.kind),
        state: String(r.state),
        workspace_id: r.workspace_id === null ? null : String(r.workspace_id),
        count: num(r.n),
        open: num(r.open),
        oldest_queued_seconds: r.oldest === null ? null : num(r.oldest),
      })),
      workers: [...workerByKind.entries()].map(([kind, agg]) => ({
        kind,
        online: agg.workerIds.size,
        tokens_per_second: agg.tokensPerSecond,
        gpu_memory_used_bytes: agg.gpuMemory,
        gpu_utilization:
          agg.gpuUtilCount > 0 ? agg.gpuUtilSum / agg.gpuUtilCount : null,
        flush_lag_seconds: agg.flushLag,
      })),
      phases: [...phaseCounts.values()],
      queue: queue.map((r) => ({
        kind: String(r.kind),
        over_limit: num(r.over_limit),
        fair_share_wait_seconds: r.wait === null ? null : num(r.wait),
      })),
      unfit,
      portableSftGb: num(portable?.required),
    };
  },
});
