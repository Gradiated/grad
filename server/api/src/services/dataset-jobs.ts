import type { z } from "@hono/zod-openapi";

import type { AuthPrincipal } from "../adapters.js";
import type {
  CompleteJobRequestSchema,
  DatasetJobSpec,
  TrainerJob,
  WorkerUploadRequestSchema,
} from "../contracts.js";
import type { AppDependencies } from "../deps.js";
import { conflict, errorMessage, notFound } from "../errors.js";
import { metrics } from "../telemetry/metrics.js";
import { log } from "../telemetry/log.js";
import type {
  DatasetFold,
  DatasetJobRecord,
  FoldFile,
  FoldInput,
} from "../store/types.js";
import {
  assertCompletion,
  closedBy,
  fenceOf,
  holdsLease,
  leaseLost,
  loadForWorker,
  RELEASE,
  requeuePatch,
  type JobKindHandler,
} from "./jobs.js";
import { jobBlobKey, type UploadService } from "./uploads.js";

/**
 * Dataset jobs (docs/DATASET_STORAGE.md): the fold that makes a dataset's
 * new versions readable. Only the worker merges parts (DuckDB): a minor fold
 * folds the parts committed since the last ready version into the delta; a
 * major fold folds the delta into the base, bucket by bucket. Readers then
 * read a version's base and at most one delta.
 */

/** Rows past which a dataset without a base gets one, at SPLIT_BITS. */
const SPLIT_ROWS = 4_000_000;
/** A split dataset has 2^6 = 64 buckets (the top bits of id_hash). */
const SPLIT_BITS = 6;
/** Rows per file a fold writes. */
const MAX_FILE_ROWS = 4_000_000;
/** Presigned GETs of a fold's inputs outlive any fold's lease renewals. */
const INPUT_URL_SECONDS = 7 * 24 * 3600;

export interface FoldSettings {
  /** The delta folds into the base past this fraction of the base's rows... */
  majorRatio: number;
  /** ...or past this many rows, whichever is smaller. */
  majorRows: number;
  /** A dataset with a base folds at most this often (seconds). */
  intervalSeconds: number;
}

/** Postgres unique_violation (a constraint rejected a duplicate). */
const isUniqueViolation = (error: unknown): boolean =>
  typeof error === "object" &&
  error !== null &&
  (error as { code?: unknown }).code === "23505";

export const foldSettings = (): FoldSettings => ({
  majorRatio: Number(process.env.GRAD_DATASET_MAJOR_FOLD_RATIO ?? 0.1),
  majorRows: Number(process.env.GRAD_DATASET_MAJOR_FOLD_ROWS ?? 20_000_000),
  intervalSeconds: Number(
    process.env.GRAD_DATASET_FOLD_INTERVAL_SECONDS ?? 120,
  ),
});

/** Minor or major, and the buckets of the result. */
export const foldPlan = (
  input: Pick<FoldInput, "base" | "delta" | "parts">,
  settings: FoldSettings,
): { mode: "minor" | "major"; bucketBits: number } => {
  const deltaRows =
    (input.delta?.rows ?? 0) + input.parts.reduce((n, p) => n + p.rows, 0);
  if (!input.base) {
    return deltaRows > SPLIT_ROWS
      ? { mode: "major", bucketBits: SPLIT_BITS }
      : { mode: "minor", bucketBits: 0 };
  }
  const cap = Math.min(
    settings.majorRatio * input.base.rows,
    settings.majorRows,
  );

  return {
    mode: deltaRows > cap ? "major" : "minor",
    bucketBits: input.base.bucket_bits,
  };
};

/** A dataset with a base folds at most every interval (each fold rewrites its delta). */
export const throttled = (
  input: Pick<FoldInput, "base" | "delta">,
  settings: FoldSettings,
  now: Date,
): boolean => {
  if (!input.base) return false;
  const last = Math.max(
    Date.parse(input.base.created_at),
    input.delta ? Date.parse(input.delta.created_at) : 0,
  );

  return (now.getTime() - last) / 1000 < settings.intervalSeconds;
};

type CompleteBody = z.infer<typeof CompleteJobRequestSchema>;
type UploadBody = z.infer<typeof WorkerUploadRequestSchema>;

export interface DatasetJobService {
  /**
   * Queues a fold of the dataset's pending versions unless one is queued or
   * running; whether a fold is now queued or running.
   */
  requestFold(
    dataset: { id: string; workspace_id: string },
    /** Ignore the interval of a dataset with a base (maintenance already applied it). */
    force?: boolean,
  ): Promise<boolean>;
  /** Waits up to `timeoutMs` for `version` to be ready; its state then. */
  waitReady(
    datasetId: string,
    version: number,
    timeoutMs: number,
  ): Promise<"pending" | "ready" | "superseded">;
  /** Maintenance: folds for datasets with pending versions (big ones at most every interval). */
  tick(now: Date): Promise<number>;
  createUpload(
    principal: AuthPrincipal,
    id: string,
    body: UploadBody,
  ): ReturnType<UploadService["ticket"]>;
  complete(
    principal: AuthPrincipal,
    id: string,
    body: CompleteBody,
  ): Promise<DatasetJobRecord>;
  handler: JobKindHandler;
}

export const createDatasetJobService = (
  deps: AppDependencies,
  collaborators: { uploads: UploadService },
): DatasetJobService => {
  const { store, storage, clock } = deps;
  const { uploads } = collaborators;

  const load = async (id: string): Promise<DatasetJobRecord> => {
    const job = await store.datasetJobs.getById(id);
    if (!job) throw notFound("trainer_job", id);

    return job;
  };

  const leased = (
    principal: AuthPrincipal,
    job: DatasetJobRecord,
    body: { worker_id: string; attempt: number },
  ): DatasetJobRecord => {
    if (!holdsLease(principal, job, body.worker_id, body.attempt)) {
      throw leaseLost(job.id);
    }

    return job;
  };

  const requestFold: DatasetJobService["requestFold"] = async (
    dataset,
    force = false,
  ) => {
    const current = await store.datasets.getById(
      dataset.workspace_id,
      dataset.id,
    );
    if (!current) return false;
    if (current.version <= (await store.datasets.latestReady(dataset.id))) {
      return false;
    }
    if (await store.datasetJobs.activeFold(dataset.id)) return true;
    // A fold that keeps failing backs off (1 min, doubling, at most an hour) instead of
    // being re-queued on every commit and tick.
    const failures = await store.datasetJobs.foldFailures(dataset.id);
    if (failures.count > 0 && failures.last) {
      const backoffMs = Math.min(60_000 * 2 ** (failures.count - 1), 3_600_000);
      if (clock.now().getTime() - Date.parse(failures.last) < backoffMs)
        return false;
    }
    // Nothing foldable yet (a part still to convert): no job.
    const input = await store.datasets.foldInput(dataset.id);
    if (!input) return false;
    // A dataset with a base that folded recently waits for maintenance's next tick.
    if (!force && throttled(input, foldSettings(), clock.now())) return false;
    try {
      await store.datasetJobs.create({
        workspaceId: dataset.workspace_id,
        datasetId: dataset.id,
        op: "fold",
        maxAttempts: 3,
      });
    } catch (error) {
      // Another replica queued it first (grad_jobs_one_active_fold).
      if (!isUniqueViolation(error)) throw error;
    }

    return true;
  };

  const link = async (ref: { key: string; bytes: number; rows: number }) => ({
    url: await storage.presignDownload(ref.key, INPUT_URL_SECONDS),
    bytes: ref.bytes,
    rows: ref.rows,
  });

  const files = (fold: DatasetFold | null) =>
    Promise.all(
      (fold?.files ?? []).map(async (f) => ({
        bucket: f.bucket,
        records: f.records,
        ...(await link(f)),
      })),
    );

  const finish = (job: DatasetJobRecord, patch: Record<string, unknown>) =>
    store.datasetJobs.update(
      job.id,
      { ...RELEASE, finished_at: clock.now().toISOString(), ...patch },
      fenceOf(job, ["running"]),
    );

  const handler: JobKindHandler = {
    onClaim: async (row) => {
      const job = await load(row.id);
      const input = await store.datasets.foldInput(job.dataset_id);
      if (!input) {
        // Nothing to fold (another fold got there), or a part to convert first.
        await finish(job, { status: "completed" });
        return null;
      }
      const { mode, bucketBits } = foldPlan(input, foldSettings());
      const fold = { ...input, mode, bucket_bits: bucketBits };
      const updated = await store.datasetJobs.update(
        job.id,
        { fold },
        fenceOf(row, ["running"]),
      );
      if (!updated) throw leaseLost(job.id);
      const spec: DatasetJobSpec = {
        id: job.id,
        workspace_id: job.workspace_id,
        dataset_id: job.dataset_id,
        op: "fold",
        version: input.version,
        mode,
        input_bucket_bits: input.base?.bucket_bits ?? 0,
        bucket_bits: bucketBits,
        // A minor fold rewrites the delta only: it never downloads the base.
        base: mode === "major" ? await files(input.base) : [],
        base_records: input.base?.records ?? 0,
        delta: await files(input.delta),
        parts: await Promise.all(input.parts.map(link)),
        max_file_rows: MAX_FILE_ROWS,
      };

      return {
        id: row.id,
        kind: "dataset",
        attempt: row.attempt,
        lease_seconds: row.lease_seconds,
        lease_expires_at: row.lease_expires_at as string,
        run: null,
        import: null,
        eval: null,
        dataset_job: spec,
        price_per_million_tokens: null,
        max_cost_usd: null,
        dataset: null,
        resume: null,
        base: null,
      } satisfies TrainerJob;
    },
    onLeaseLost: async (job, fence, now) => {
      await store.datasetJobs.update(
        job.id,
        {
          ...RELEASE,
          ...requeuePatch(
            job,
            `Attempt ${job.attempt} lost its lease`,
            now.toISOString(),
          ),
        },
        fence,
      );
    },
  };

  return {
    handler,
    requestFold,

    waitReady: async (datasetId, version, timeoutMs) => {
      const deadline = Date.now() + timeoutMs;
      // One indexed row per poll, holding no connection in between.
      for (;;) {
        const state =
          (await store.datasets.versionStateOf(datasetId, version)) ??
          "pending";
        if (state !== "pending" || Date.now() >= deadline) return state;
        await new Promise((resolve) => setTimeout(resolve, 250));
      }
    },

    tick: async (now) => {
      const settings = foldSettings();
      let requested = 0;
      // The backlog's age: the oldest pending version, fold running or not (a stuck fold
      // must still show).
      const oldest = await store.datasets.oldestPending();
      metrics.datasetUnfoldedAge.set(
        oldest ? Math.max(0, (now.getTime() - Date.parse(oldest)) / 1000) : 0,
      );
      const waiting = await store.datasets.unfolded(100);
      for (const d of waiting) {
        // A dataset with a base folds at most every interval (its delta is rewritten each time).
        const sinceFold = d.last_fold_at
          ? (now.getTime() - Date.parse(d.last_fold_at)) / 1000
          : Number.POSITIVE_INFINITY;
        if (d.base_rows > 0 && sinceFold < settings.intervalSeconds) continue;
        await requestFold(
          { id: d.dataset_id, workspace_id: d.workspace_id },
          true,
        );
        requested += 1;
      }

      return requested;
    },

    createUpload: async (principal, id, body) => {
      const job = leased(principal, await load(id), body);
      if (body.kind !== "records") {
        throw conflict(
          "wrong_job_kind",
          "Dataset jobs upload records files (kind records).",
        );
      }

      return uploads.ticket(
        jobBlobKey(job, job.attempt, body.sha256),
        body.size_bytes,
      );
    },

    complete: async (principal, id, body) => {
      const row = await loadForWorker(store, principal, id);
      const job = await load(row.id);
      if (!holdsLease(principal, job, body.worker_id, body.attempt)) {
        if (closedBy(principal, job, body.attempt)) return job;
        throw leaseLost(id);
      }
      assertCompletion(job, body.status);
      const now = clock.now().toISOString();
      if (body.status === "abandoned") {
        return (
          (await store.datasetJobs.update(
            id,
            {
              ...RELEASE,
              ...requeuePatch(
                job,
                `Attempt ${job.attempt} was abandoned by its worker`,
                now,
              ),
            },
            fenceOf(job, ["running"]),
          )) ?? job
        );
      }
      if (body.status !== "completed" || !job.fold || !body.fold) {
        const error =
          body.error ??
          (body.status === "completed"
            ? "The fold completed without its result."
            : `The dataset worker reported '${body.status}'.`);
        log("warn", "dataset fold failed", { job_id: id, error });
        return (
          (await finish(job, { status: "failed", error })) ?? (await load(id))
        );
      }

      const written: FoldFile[] = [];
      for (const f of body.fold.files) {
        const blob = await uploads.commit(f.upload_id, (sha) =>
          jobBlobKey(job, job.attempt, sha),
        );
        written.push({
          bucket: f.bucket,
          ordinal: f.ordinal,
          key: blob.key,
          rows: f.rows,
          records: f.records,
          bytes: blob.sizeBytes,
          min_ts: f.min_ts,
          max_ts: f.max_ts,
        });
      }
      const fold = job.fold;
      const committed = await store.transaction(async () => {
        const done = await finish(job, { status: "completed", error: null });
        if (!done) throw leaseLost(id);
        await store.datasets.commitFold({
          input: fold,
          jobId: id,
          kind: body.fold!.kind,
          bucketBits: body.fold!.bucket_bits,
          files: written,
          rewritten: body.fold!.rewritten,
          rows: body.fold!.rows,
          records: body.fold!.records,
        });
        return done;
      });
      // Versions committed while it ran fold next.
      await requestFold({
        id: job.dataset_id,
        workspace_id: job.workspace_id,
      }).catch((error: unknown) =>
        log("warn", "next dataset fold not queued", {
          dataset_id: job.dataset_id,
          error: errorMessage(error),
        }),
      );

      return committed;
    },
  };
};
