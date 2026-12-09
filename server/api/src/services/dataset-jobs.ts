import type { z } from "@hono/zod-openapi";

import type { AuthPrincipal } from "../adapters.js";
import type {
  CompleteJobRequestSchema,
  DatasetJobSpec,
  DatasetReadPlan,
  TrainerJob,
  WorkerUploadRequestSchema,
} from "../contracts.js";
import type { AppDependencies } from "../deps.js";
import { ApiError, conflict, errorMessage, notFound } from "../errors.js";
import { metrics } from "../telemetry/metrics.js";
import { log } from "../telemetry/log.js";
import type {
  DatasetFold,
  DatasetJobRecord,
  DatasetPart,
  FoldFile,
  FoldInput,
} from "../store/types.js";
import { workerPlan } from "./dataset-plan.js";
import {
  assertCompletion,
  closedBy,
  fenceOf,
  holdsLease,
  leaseLost,
  loadForWorker,
  workerKeyOf,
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

/** Rows past which a major fold splits a dataset into 2^SPLIT_BITS buckets. */
const SPLIT_ROWS = 4_000_000;
/** The first split's bucket bits (64 buckets). */
const SPLIT_BITS = 6;
/**
 * Past SPLIT_ROWS a major fold keeps buckets at or under this many rows, two
 * bits (4x the buckets) at a time: one bucket's merge then stays bounded
 * (measured: a 2M-row bucket peaked at 1.4 GB in a 2 GiB worker, a 4M-row one
 * ran DuckDB out of its 820 MB). 64 buckets to 64M rows, 256 to 256M, 1,024 to 1B.
 */
const BUCKET_ROWS = 1_000_000;
const MAX_BITS = 12;

/** A major fold's bucket bits for `rows` rows. */
export const splitBits = (rows: number): number => {
  if (rows <= SPLIT_ROWS) return 0;
  let bits = SPLIT_BITS;
  while (bits < MAX_BITS && rows > BUCKET_ROWS * 2 ** bits) bits += 2;
  return bits;
};
/** Rows per file a fold writes. */
const MAX_FILE_ROWS = 4_000_000;
/**
 * A base file's rows: a bucket (at most 1M rows) spans a few files sorted by
 * time, so a time-range read skips files by their min/max timestamps.
 */
const FOLD_FILE_ROWS = 256_000;
/** Presigned GETs of a fold's inputs outlive any fold's lease renewals. */
const INPUT_URL_SECONDS = 7 * 24 * 3600;

export interface FoldSettings {
  /** The delta folds into the base past this fraction of the base's rows... */
  majorRatio: number;
  /** ...or past this many rows, whichever is smaller. */
  majorRows: number;
  /** Delta rows past which a dataset without a base gets one (one bucket). */
  baseMinRows: number;
  /** A split dataset folds at most this often (seconds), on commits and in maintenance. */
  intervalSeconds: number;
  /**
   * One fold takes at most this many pending rows and parts (whole versions,
   * at least one): a larger backlog folds in chunks, each making a version
   * readable, so a failure retries one chunk and memory, disk and time per
   * fold stay bounded.
   */
  maxRows: number;
  maxParts: number;
  /**
   * The most pending rows any one fold takes, however big the base: a fold's
   * worker holds its change inputs on disk (~450 bytes a row of Parquet).
   */
  maxChunkRows: number;
}

/** Postgres unique_violation (a constraint rejected a duplicate). */
const isUniqueViolation = (error: unknown): boolean =>
  typeof error === "object" &&
  error !== null &&
  (error as { code?: unknown }).code === "23505";

/** A filter's created_after / created_before as epoch ms (unparseable: open). */
const timeRange = (
  filter: Record<string, unknown>,
): { after?: number; before?: number } => {
  const ms = (value: unknown) => {
    if (typeof value !== "string") return undefined;
    const parsed = Date.parse(value);
    return Number.isNaN(parsed) ? undefined : parsed;
  };
  const after = ms(filter.created_after);
  const before = ms(filter.created_before);

  return {
    ...(after !== undefined ? { after } : {}),
    ...(before !== undefined ? { before } : {}),
  };
};

export const foldSettings = (): FoldSettings => ({
  majorRatio: Number(process.env.GRAD_DATASET_MAJOR_FOLD_RATIO ?? 0.1),
  majorRows: Number(process.env.GRAD_DATASET_MAJOR_FOLD_ROWS ?? 20_000_000),
  baseMinRows: Number(process.env.GRAD_DATASET_BASE_MIN_ROWS ?? 100_000),
  intervalSeconds: Number(
    process.env.GRAD_DATASET_FOLD_INTERVAL_SECONDS ?? 120,
  ),
  maxRows: Number(process.env.GRAD_DATASET_FOLD_MAX_ROWS ?? 16_000_000),
  maxParts: Number(process.env.GRAD_DATASET_FOLD_MAX_PARTS ?? 10_000),
  maxChunkRows: Number(
    process.env.GRAD_DATASET_FOLD_MAX_CHUNK_ROWS ?? 128_000_000,
  ),
});

/**
 * Minor or major, and the buckets of the result. A dataset gets a base (one
 * bucket) once its delta passes `baseMinRows`, so a fold rewrites the delta
 * and not the whole dataset; a major fold past SPLIT_ROWS splits it into
 * 2^SPLIT_BITS buckets.
 */
export const foldPlan = (
  input: Pick<FoldInput, "base" | "delta" | "parts">,
  settings: FoldSettings,
): { mode: "minor" | "major"; bucketBits: number } => {
  const deltaRows =
    (input.delta?.rows ?? 0) + input.parts.reduce((n, p) => n + p.rows, 0);
  const baseRows = input.base?.rows ?? 0;
  const bits = Math.max(
    input.base?.bucket_bits ?? 0,
    splitBits(baseRows + deltaRows),
  );
  if (!input.base) {
    return deltaRows > settings.baseMinRows
      ? { mode: "major", bucketBits: bits }
      : { mode: "minor", bucketBits: 0 };
  }
  const cap = Math.min(settings.majorRatio * baseRows, settings.majorRows);

  return deltaRows > cap
    ? { mode: "major", bucketBits: bits }
    : { mode: "minor", bucketBits: input.base.bucket_bits };
};

/**
 * A split dataset (past SPLIT_ROWS) folds at most every interval, except while
 * a backlog folds in chunks (the next chunk starts at once).
 */
export const throttled = (
  input: Pick<FoldInput, "base" | "delta"> &
    Partial<Pick<FoldInput, "version" | "head">>,
  settings: Pick<FoldSettings, "intervalSeconds">,
  now: Date,
): boolean => {
  if (!input.base || input.base.rows < SPLIT_ROWS) return false;
  if (
    input.head !== undefined &&
    input.version !== undefined &&
    input.head > input.version
  ) {
    return false;
  }
  const last = Math.max(
    Date.parse(input.base.created_at),
    input.delta ? Date.parse(input.delta.created_at) : 0,
  );

  return (now.getTime() - last) / 1000 < settings.intervalSeconds;
};

/**
 * Whether a fold may start now: not throttled, or continuing a backlog (the
 * completion of its previous chunk queues the next, the last one too, at once).
 */
export const mayFold = (
  input: Parameters<typeof throttled>[0],
  settings: Pick<FoldSettings, "intervalSeconds">,
  now: Date,
  continuing = false,
): boolean => continuing || !throttled(input, settings, now);

type CompleteBody = z.infer<typeof CompleteJobRequestSchema>;
type UploadBody = z.infer<typeof WorkerUploadRequestSchema>;

export interface DatasetJobService {
  /**
   * Queues a fold of the dataset's pending versions unless one is queued or
   * running; whether a fold is now queued or running.
   */
  requestFold(
    dataset: { id: string; workspace_id: string },
    options?: { continuing?: boolean },
  ): Promise<boolean>;
  /** Queues the job that writes a filter view's records (its version 1). */
  requestFilter(input: {
    workspaceId: string;
    viewId: string;
    source: { dataset_id: string; version: number };
    filter: Record<string, unknown>;
    sample: { size: number; seed: number } | null;
  }): Promise<DatasetJobRecord>;
  /** The view's filter job, if any. */
  filterOf(datasetId: string): Promise<DatasetJobRecord | null>;
  createExport(
    workspaceId: string,
    source: { dataset_id: string; version: number },
    format: "jsonl" | "parquet",
    includeRaw?: boolean,
  ): Promise<DatasetJobRecord>;
  getExport(workspaceId: string, id: string): Promise<DatasetJobRecord>;
  /** An export's presigned download URLs (empty until it completes). */
  exportFiles(
    job: DatasetJobRecord,
  ): Promise<Array<{ url: string; bytes: number; rows: number }>>;
  /** Waits up to `timeoutMs` for `version` to be ready; its state then. */
  waitReady(
    datasetId: string,
    version: number,
    timeoutMs: number,
  ): Promise<"pending" | "ready" | "superseded">;
  /** A claimed fold's input base and delta as a read plan, freshly signed (lease-checked). */
  inputPlan(
    principal: AuthPrincipal,
    id: string,
    attempt: number,
  ): Promise<DatasetReadPlan>;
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
    options,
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
    // A view folds once its filter job has written its matches, never before (an
    // empty pending version 1 must not read as an empty view).
    if (current.metadata?.view !== undefined) {
      const filter = await store.datasetJobs.filterOf(dataset.id);
      if (filter && filter.status !== "completed") return false;
    }
    // A fold that keeps failing backs off (1 min, doubling, at most an hour) instead of
    // being re-queued on every commit and tick.
    const failures = await store.datasetJobs.foldFailures(dataset.id);
    if (failures.count > 0 && failures.last) {
      const backoffMs = Math.min(60_000 * 2 ** (failures.count - 1), 3_600_000);
      if (clock.now().getTime() - Date.parse(failures.last) < backoffMs)
        return false;
    }
    // Nothing foldable yet (a part still to convert): no job.
    const settings = foldSettings();
    const input = await store.datasets.foldInput(dataset.id, settings);
    if (!input) return false;
    // A split dataset that folded recently waits for maintenance's next tick.
    if (!mayFold(input, settings, clock.now(), options?.continuing))
      return false;
    try {
      // Under its own savepoint: inside a caller's transaction, a duplicate must not
      // leave that transaction aborted.
      await store.transaction(() =>
        store.datasetJobs.create({
          workspaceId: dataset.workspace_id,
          datasetId: dataset.id,
          op: "fold",
          maxAttempts: 3,
        }),
      );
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

  /** A filter's or an export's claim: its source version's read plan and the op's settings. */
  const claimScan = async (
    row: Parameters<NonNullable<JobKindHandler["onClaim"]>>[0],
    job: DatasetJobRecord,
  ): Promise<TrainerJob | null> => {
    const params = job.params;
    const version = params
      ? await store.datasets.getVersion(
          params.source_dataset_id,
          params.version,
        )
      : null;
    if (!params || !version || version.state !== "ready") {
      await finish(job, {
        status: "failed",
        error: "The source dataset version is gone or no longer readable.",
      });
      return null;
    }
    const spec: DatasetJobSpec = {
      id: job.id,
      workspace_id: job.workspace_id,
      dataset_id: job.dataset_id,
      op: job.op,
      plan: await workerPlan(
        storage,
        version,
        job.op === "filter" ? timeRange(params.filter ?? {}) : {},
      ),
      ...(job.op === "filter"
        ? {
            filter: params.filter ?? {},
            sample: params.sample ?? null,
            max_part_rows: MAX_FILE_ROWS / 4,
          }
        : {
            format: params.format ?? "jsonl",
            max_file_rows: MAX_FILE_ROWS,
            include_raw: params.include_raw ?? false,
          }),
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
  };

  const handler: JobKindHandler = {
    onClaim: async (row) => {
      const job = await load(row.id);
      if (job.op !== "fold") return claimScan(row, job);
      const settings = foldSettings();
      const input = await store.datasets.foldInput(job.dataset_id, settings);
      if (!input) {
        // Nothing to fold (another fold got there), or a part to convert first.
        await finish(job, { status: "completed" });
        return null;
      }
      const { mode, bucketBits } = foldPlan(input, settings);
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
        base_rows: input.base?.rows ?? 0,
        delta: await files(input.delta),
        parts: await Promise.all(input.parts.map(link)),
        max_file_rows: FOLD_FILE_ROWS,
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

  /** A filter's parts become its view's next version; an export's files are kept on the job. */
  const completeScan = async (
    job: DatasetJobRecord,
    body: CompleteBody,
  ): Promise<DatasetJobRecord> => {
    const result = body.dataset_result ?? { parts: [], files: [] };
    if (job.op === "filter") {
      const parts: DatasetPart[] = [];
      for (const p of result.parts) {
        const blob = await uploads.commit(p.upload_id, (sha) =>
          jobBlobKey(job, job.attempt, sha),
        );
        parts.push({
          key: blob.key,
          count: p.count,
          resets: false,
          sha256: p.sha256,
          bytes: blob.sizeBytes,
          format: "parquet",
          rows: p.rows,
          updates: 0,
          min_ts: p.min_ts,
          max_ts: p.max_ts,
          score_names: p.score_names,
        });
      }
      const done = await store.transaction(async () => {
        // The matches (none: an empty version) fold into the view's first ready version.
        const view = await store.datasets.appendVersion({
          datasetId: job.dataset_id,
          parts,
        });
        // The version records its job (version history), parts or not.
        const closed = await finish(job, {
          status: "completed",
          error: null,
          result: { files: [], version: view.version },
        });
        if (!closed) throw leaseLost(job.id);
        return closed;
      });
      await requestFold({
        id: job.dataset_id,
        workspace_id: job.workspace_id,
      });
      return done;
    }
    const files: Array<{ key: string; bytes: number; rows: number }> = [];
    for (const f of result.files) {
      const blob = await uploads.commit(f.upload_id, (sha) =>
        jobBlobKey(job, job.attempt, sha),
      );
      files.push({ key: blob.key, bytes: blob.sizeBytes, rows: f.rows });
    }
    const done = await finish(job, {
      status: "completed",
      error: null,
      result: { files },
    });
    if (!done) throw leaseLost(job.id);

    return done;
  };

  return {
    handler,
    requestFold,

    requestFilter: (input) =>
      store.datasetJobs.create({
        workspaceId: input.workspaceId,
        datasetId: input.viewId,
        op: "filter",
        maxAttempts: 3,
        params: {
          source_dataset_id: input.source.dataset_id,
          version: input.source.version,
          filter: input.filter,
          sample: input.sample,
        },
      }),

    filterOf: (datasetId) => store.datasetJobs.filterOf(datasetId),

    createExport: (workspaceId, source, format, includeRaw = false) =>
      store.datasetJobs.create({
        workspaceId,
        datasetId: source.dataset_id,
        op: "export",
        maxAttempts: 3,
        params: {
          source_dataset_id: source.dataset_id,
          version: source.version,
          format,
          include_raw: includeRaw,
        },
      }),

    getExport: async (workspaceId, id) => {
      const job = await store.datasetJobs.get(workspaceId, id);
      if (!job || job.op !== "export") throw notFound("export", id);
      // Its files are job blobs, which the orphan sweep removes after
      // orphanBlobDays: a day before that, the export reads as expired.
      const keepDays = Math.max(1, deps.settings.orphanBlobDays - 1);
      if (
        job.status === "completed" &&
        job.finished_at &&
        clock.now().getTime() - Date.parse(job.finished_at) >
          keepDays * 86_400_000
      ) {
        throw new ApiError(
          410,
          "export_expired",
          "Export expired",
          `Export '${id}' finished more than ${keepDays} days ago and its files are gone; create a new export.`,
        );
      }
      return job;
    },

    exportFiles: async (job) =>
      Promise.all(
        (job.result?.files ?? []).map(async (f) => ({
          url: await storage.presignDownload(f.key, 3600, { forClient: true }),
          bytes: f.bytes,
          rows: f.rows,
        })),
      ),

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

    inputPlan: async (principal, id, attempt) => {
      // The lease is checked on the record whose inputs are signed.
      const job = await load(id);
      if (
        job.attempt !== attempt ||
        job.worker_id === null ||
        job.worker_key !== workerKeyOf(principal)
      ) {
        throw leaseLost(id);
      }
      if (job.op !== "fold" || !job.fold) {
        throw conflict("wrong_job_kind", `Job ${id} is not a claimed fold.`);
      }
      const fold = job.fold;
      const signed = async (f: DatasetFold | null) =>
        (await files(f)).map(({ bucket, url, bytes, rows }) => ({
          bucket,
          url,
          bytes,
          rows,
        }));

      return {
        format: "grad.dataset/2",
        version: fold.version,
        record_count: fold.base?.records ?? 0,
        bucket_bits: fold.base?.bucket_bits ?? 0,
        // A minor fold never reads the base.
        base: fold.mode === "major" ? await signed(fold.base) : [],
        deltas: await signed(fold.delta),
      };
    },

    tick: async (now) => {
      // The backlog's age: the oldest pending version, fold running or not (a stuck fold
      // must still show).
      const oldest = await store.datasets.oldestPending();
      metrics.datasetUnfoldedAge.set(
        oldest ? Math.max(0, (now.getTime() - Date.parse(oldest)) / 1000) : 0,
      );
      let requested = 0;
      // requestFold applies the interval and the back-off.
      for (const d of await store.datasets.unfolded(100)) {
        if (
          await requestFold({ id: d.dataset_id, workspace_id: d.workspace_id })
        ) {
          requested += 1;
        }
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
      if (body.status === "completed" && job.op !== "fold") {
        return completeScan(job, body);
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
      let applied = false;
      const committed = await store.transaction(async () => {
        const done = await finish(job, { status: "completed", error: null });
        if (!done) throw leaseLost(id);
        applied = await store.datasets.commitFold({
          input: fold,
          jobId: id,
          kind: body.fold!.kind,
          bucketBits: body.fold!.bucket_bits,
          files: written,
          rewritten: body.fold!.rewritten,
          rows: body.fold!.rows,
          records: body.fold!.records,
        });
        // Versions committed while it ran fold next, queued in this transaction: a commit
        // during this fold found it active and queued nothing, so between this commit and
        // a later request a reader saw that version pending with no fold running (and
        // served the one before), and a crash there left it to maintenance. A no-op
        // commit queues nothing (the next fold would claim the same input). A failure
        // (a suspended workspace) rolls back to its savepoint, not the fold.
        if (applied) {
          await store
            .transaction(() =>
              requestFold(
                { id: job.dataset_id, workspace_id: job.workspace_id },
                // A chunk of a backlog: the rest folds now, not after the split throttle.
                {
                  continuing:
                    fold.head !== undefined && fold.head > fold.version,
                },
              ),
            )
            .catch((error: unknown) =>
              log("warn", "next dataset fold not queued", {
                dataset_id: job.dataset_id,
                error: errorMessage(error),
              }),
            );
        }
        return done;
      });

      return committed;
    },
  };
};
