import { createMemoryLeaderLock, type LeaderLock } from "../cache/index.js";
import { addSeconds } from "../clock.js";
import type { AppDependencies } from "../deps.js";
import { log } from "../telemetry/log.js";
import { metrics, secondsSince } from "../telemetry/metrics.js";
import type { TelemetrySampler } from "../telemetry/sampler.js";
import type { EvalService } from "./evals/service.js";
import type { JobQueue } from "./jobs.js";
import type { CheckpointService } from "./checkpoints.js";
import type { RunLifecycle } from "./runs.js";
import type { TrainerService } from "./trainers.js";
import type { SecretService } from "./secrets.js";
import type { SourceService } from "./sources.js";
import { deleteUnreferencedBlob } from "./artifacts.js";
import { convertLegacyParts } from "./dataset-convert.js";
import type { DatasetJobService } from "./dataset-jobs.js";
import { ARTIFACTS_PREFIX, type UploadService } from "./uploads.js";
import type { UsageService } from "./usage.js";
import type { WorkspaceLifecycle } from "./workspaces.js";

/** Keys checked per tick while a pass over the bucket is in progress. */
const ORPHAN_PAGE = 1000;
/** Job events deleted per statement, and statements per tick. */
const EVENT_GC_BATCH = 5000;
const EVENT_GC_BATCHES = 10;
/** A slow database ends the sweep early: the tick's other steps go on. */
const EVENT_GC_BUDGET_MS = 2000;
/** A finished pass waits this long before the next one starts. */
const ORPHAN_PASS_INTERVAL_MS = 3_600_000;
/** Swept for orphans: job blobs under `ws/`, released bundles under `artifacts/`. */
const ORPHAN_PREFIXES = ["ws", ARTIFACTS_PREFIX];

interface MaintenanceReport {
  expiredJobs: number;
  waitingForCompute: number;
  settledEvals: number;
  deletedCheckpoints: number;
  deletedUploads: number;
  deletedEvents: number;
  deletedOrphanBlobs: number;
  deletedWorkerTokens: number;
  /** Cloud: 1 when the price list is current (polled when due). */
  refreshedPrices: number;
  exportedUsage: number;
  syncedSources: number;
  /** KMS mode: secrets re-sealed under the current key. */
  resealedSecrets: number;
  /** Cloud: deleted workspaces purged this tick. */
  purgedWorkspaces: number;
  /** 1 when the metric gauges were refreshed. */
  sampledMetrics: number;
  /** Parked trainers closed 7 days after their last op. */
  closedTrainers: number;
  /** Large trainer op results deleted 24 hours after their op. */
  expiredTrainerResults: number;
  expiredTrainerSamples: number;
  releasedTrainerSnapshots: number;
  /** Legacy JSONL dataset parts converted to Parquet. */
  convertedDatasetParts: number;
  /** Fold jobs queued for datasets with pending versions. */
  requestedFolds: number;
}

export interface Maintenance {
  /** One pass: lease expiry, eval settling, retention sweeps, usage export, source schedules. */
  tick(): Promise<MaintenanceReport>;
  start(intervalMs: number): void;
  stop(): Promise<void>;
}

export const createMaintenance = (
  deps: AppDependencies,
  services: {
    queue: JobQueue;
    runs: RunLifecycle;
    trainers: TrainerService;
    checkpoints: CheckpointService;
    evals: EvalService;
    uploads: UploadService;
    usage: UsageService;
    sources: SourceService;
    datasetJobs: DatasetJobService;
    secrets: SecretService;
    workspaces: WorkspaceLifecycle;
    telemetry: TelemetrySampler;
    leader?: LeaderLock | undefined;
  },
): Maintenance => {
  const leader = services.leader ?? createMemoryLeaderLock();
  let timer: NodeJS.Timeout | null = null;
  let running: Promise<unknown> | null = null;
  let lockTtlMs = 14_000;

  // The orphaned-blob sweep pages through `ws/` and `artifacts/`, a page of
  // each per tick (this replica's cursors), then rests. Deletes are
  // idempotent, so replicas sweeping the same keys is harmless.
  const orphanCursors = new Map<string, string | undefined>();
  let nextOrphanPass = 0;

  /**
   * The backstop for best-effort blob deletes: deletes job blobs (worker
   * uploads, staged import parts) and released bundles older than
   * ORPHAN_BLOB_DAYS that no artifact or dataset part references (an upload
   * never registered, a delete a crash skipped). A pinned artifact's row
   * can't be deleted, so its bundle is always referenced. Dataset parts are
   * content-addressed and reused by an identical later write, so they are
   * left alone.
   */
  const sweepOrphanBlobs = async (now: Date): Promise<number> => {
    if (orphanCursors.size === 0) {
      if (now.getTime() < nextOrphanPass) return 0;
      for (const prefix of ORPHAN_PREFIXES)
        orphanCursors.set(prefix, undefined);
    }
    const days = deps.settings.orphanBlobDays;
    let deleted = 0;
    for (const [prefix, cursor] of [...orphanCursors]) {
      const keys = await deps.storage.listOlder(
        prefix,
        addSeconds(now, -days * 86_400),
        ORPHAN_PAGE,
        cursor,
      );
      if (keys.length < ORPHAN_PAGE) orphanCursors.delete(prefix);
      else orphanCursors.set(prefix, keys.at(-1));
      const orphans = await deps.store.unreferencedKeys(
        keys.filter(
          (key) =>
            key.startsWith(`${ARTIFACTS_PREFIX}/`) ||
            /^ws\/[^/]+\/jobs\//.test(key),
        ),
      );
      // Each re-checked under its blob lock: a release created on it since
      // the check above keeps it.
      for (const key of orphans) {
        if (await deleteUnreferencedBlob(deps, key)) deleted += 1;
      }
    }
    if (orphanCursors.size === 0) {
      nextOrphanPass = now.getTime() + ORPHAN_PASS_INTERVAL_MS;
    }

    return deleted;
  };

  /**
   * Job events past retention, EVENT_GC_BATCH at a time and at most
   * EVENT_GC_BATCHES batches (or EVENT_GC_BUDGET_MS) a tick: 50k a tick
   * keeps up with ~3k events/s at the default 15 s interval (one batch of
   * 1000 kept up with 66/s).
   */
  const deleteOldEvents = async (before: Date): Promise<number> => {
    const started = performance.now();
    let deleted = 0;
    for (
      let i = 0;
      i < EVENT_GC_BATCHES && performance.now() - started < EVENT_GC_BUDGET_MS;
      i += 1
    ) {
      const n = await deps.store.jobs.deleteEventsBefore(
        before,
        EVENT_GC_BATCH,
      );
      deleted += n;
      if (n < EVENT_GC_BATCH) break;
    }

    return deleted;
  };

  /** One step's failure (an S3 outage, say) is logged and never stops the others. */
  const step = async (name: string, fn: () => Promise<number>) => {
    const start = performance.now();
    try {
      return await fn();
    } catch (error) {
      metrics.maintenanceErrors.inc({ step: name });
      log("error", "maintenance step failed", {
        step: name,
        error,
      });
      return 0;
    } finally {
      metrics.maintenanceDuration.observe({ step: name }, secondsSince(start));
    }
  };

  const tick = async (): Promise<MaintenanceReport> => {
    const now = deps.clock.now();
    const retentionDays = deps.settings.jobEventRetentionDays;

    const report: MaintenanceReport = {
      expiredJobs: await step("expire_jobs", () =>
        services.queue.expireLeases(now),
      ),
      waitingForCompute: await step("waiting_for_compute", () =>
        services.runs.markWaitingForCompute(now),
      ),
      settledEvals: await step("settle_evals", () =>
        services.evals.settleAwaitingScores(now),
      ),
      closedTrainers: await step("close_idle_trainers", () =>
        services.trainers.closeIdle(now),
      ),
      expiredTrainerResults: await step("gc_trainer_results", () =>
        services.trainers.expireResults(now),
      ),
      expiredTrainerSamples: await step("expire_trainer_samples", () =>
        services.trainers.expireSamples(now),
      ),
      releasedTrainerSnapshots: await step("release_idle_snapshots", () =>
        services.trainers.releaseIdleSnapshots(now),
      ),
      deletedCheckpoints: await step("gc_checkpoints", () =>
        services.checkpoints.collectExpired(now),
      ),
      deletedUploads: await step("gc_staged_uploads", () =>
        services.uploads.sweepStaging(now),
      ),
      deletedEvents: await step("gc_job_events", async () => {
        const result = await leader.tryRun(
          "maintenance:gc_job_events",
          lockTtlMs,
          () => deleteOldEvents(addSeconds(now, -retentionDays * 86_400)),
          { holdForTtl: true },
        );

        return result ?? 0;
      }),
      deletedOrphanBlobs: await step("gc_orphan_blobs", async () => {
        const result = await leader.tryRun(
          "maintenance:gc_orphan_blobs",
          lockTtlMs,
          () => sweepOrphanBlobs(now),
          { holdForTtl: true },
        );

        return result ?? 0;
      }),
      convertedDatasetParts: await step("convert_dataset_parts", async () => {
        const result = await leader.tryRun(
          "maintenance:convert_dataset_parts",
          lockTtlMs,
          () => convertLegacyParts(deps),
          { holdForTtl: true },
        );

        return result ?? 0;
      }),
      deletedWorkerTokens: await step("gc_worker_tokens", () =>
        deps.store.workerTokens.deleteExpired(now, 1000),
      ),
      refreshedPrices: await step("refresh_prices", async () =>
        (await deps.prices?.refresh()) ? 1 : 0,
      ),
      exportedUsage: await step("export_usage", () =>
        services.usage.exportPending(),
      ),
      syncedSources: await step("sync_sources", () =>
        services.sources.tick(now),
      ),
      resealedSecrets: await step("reseal_secrets", () =>
        services.secrets.reseal(),
      ),
      purgedWorkspaces: await step("purge_workspaces", () =>
        services.workspaces.purgeDue(now),
      ),
      // After the syncs: their new versions fold.
      requestedFolds: await step("fold_datasets", () =>
        services.datasetJobs.tick(now),
      ),
      // Last: the gauges then reflect this tick's expiries and syncs.
      sampledMetrics: await step("sample_metrics", async () => {
        await services.telemetry.refresh(deps.clock.now());
        return 1;
      }),
    };
    // A stale timestamp means the loop is stuck (GradMaintenanceStalled).
    metrics.maintenanceLastTick.set(Date.now() / 1000);

    return report;
  };

  return {
    tick,
    start: (intervalMs) => {
      if (timer) return;
      lockTtlMs = Math.max(1_000, intervalMs - 1_000);
      timer = setInterval(() => {
        if (running) return;
        running = tick()
          .catch((error: unknown) => {
            log("error", "maintenance tick failed", {
              error,
            });
          })
          .finally(() => {
            running = null;
          });
      }, intervalMs);
      timer.unref();
    },
    stop: async () => {
      if (timer) clearInterval(timer);
      timer = null;
      await running;
    },
  };
};
