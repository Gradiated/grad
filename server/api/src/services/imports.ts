import type { z } from "@hono/zod-openapi";

import type { AuthPrincipal } from "../adapters.js";
import { benchmarkMetadata, benchmarkSource } from "../benchmarks.js";
import type {
  Artifact,
  ArtifactImport,
  CreateImportRequestSchema,
  ImportJob,
  TrainerJob,
  UploadTicket,
  SourceManifest,
  StoredSourceProvider,
} from "../contracts.js";
import type {
  CompleteJobRequestSchema,
  RegisterImportPartRequestSchema,
  WorkerUploadRequestSchema,
} from "../contracts/trainer-jobs.js";
import type { AppDependencies } from "../deps.js";
import {
  ApiError,
  conflict,
  errorMessage,
  invalid,
  isTransient,
  notFound,
} from "../errors.js";
import type { ObjectStore } from "../storage/types.js";
import { log } from "../telemetry/log.js";
import { addSeconds } from "../clock.js";
import { createOnce, type Created } from "../idempotency.js";
import type {
  IdempotencyInput,
  ImportJobPatch,
  ImportJobRecord,
  Page,
  ListFilter,
  PageRequest,
} from "../store/types.js";
import {
  toPublicArtifactImport,
  type ArtifactImportService,
} from "./artifact-imports.js";
import { toPublicArtifact } from "./artifacts.js";
import type { DatasetService } from "./datasets.js";
import {
  assertCompletion,
  fenceOf,
  closedBy,
  holdsLease,
  leaseLost,
  observeInterruption,
  RELEASE,
  requeuePatch,
  type JobKindHandler,
  loadForWorker,
  leased,
} from "./jobs.js";
import type { IntegrationService, IntegrationUse } from "./integrations.js";
import {
  busyError,
  syncFailureOf,
  type SourceService,
  type SyncFailure,
} from "./sources.js";
import {
  artifactKey,
  jobBlobKey,
  stagingKey,
  type UploadService,
  type VerifiedUpload,
} from "./uploads.js";
import { metricKind, metrics } from "../telemetry/metrics.js";

/** Records a worker posted (counted once per batch), and a sync's split. */
const observePart = (job: ImportJobRecord, part: PartBody): void => {
  const kind = metricKind(job);
  metrics.importRecords.inc({ kind, result: "accepted" }, part.records);
  if (kind !== "sync") return;
  const provider = String(job.source.provider ?? "unknown");
  metrics.sourceRecords.inc({ provider }, part.records - part.score_updates);
  metrics.sourceScoreUpdates.inc({ provider }, part.score_updates);
};

/** HF imports send their token to the Hugging Face Hub only. */
export const HF_USE: IntegrationUse = {
  use: "HF import",
  url: "https://huggingface.co",
};

/** An import's source as the API shows it (the integration's id stays internal). */
const publicSource = (
  source: Record<string, unknown>,
): Record<string, unknown> => {
  const { integration_id: _id, ...rest } = source;
  if (isSyncPayload(rest) && rest.manifest?.verified) {
    const { verified: _verified, ...manifest } = rest.manifest;
    return { ...rest, manifest };
  }

  return rest;
};

type CreateImportBody = z.infer<typeof CreateImportRequestSchema>;
type PartBody = z.infer<typeof RegisterImportPartRequestSchema>;
type UploadBody = z.infer<typeof WorkerUploadRequestSchema>;
type CompleteBody = z.infer<typeof CompleteJobRequestSchema>;

const MAX_DROP_REASONS = 101;

/**
 * An uploaded records part is a Parquet file: it ends with the `PAR1` magic
 * (one 4-byte range read; the records themselves are never read here).
 */
const assertParquet = async (
  storage: ObjectStore,
  key: string,
  size: number,
): Promise<void> => {
  const tail =
    size >= 12 ? await storage.getRange(key, size - 4, size) : new Uint8Array();
  if (Buffer.from(tail).toString("latin1") !== "PAR1") {
    throw invalid(
      "invalid_part",
      "A records part must be a grad.dataset/2 Parquet segment (docs/DATASET_STORAGE.md).",
    );
  }
};

/** The `source` payload of a sync's import job (no secret: that is added at claim). */
export interface SyncPayload {
  kind: "provider";
  source_id: string;
  provider: StoredSourceProvider;
  full: boolean;
  from?: string;
  to?: string;
  replay?: boolean;
  /** `verified`: what a claim hashed (sha256 checked), by upload id. */
  manifest?: SourceManifest & { verified?: Record<string, VerifiedUpload> };
  /** Started by the schedule: its version may wait for version_interval. */
  scheduled?: boolean;
}

export const isSyncPayload = (
  source: Record<string, unknown>,
): source is Record<string, unknown> & SyncPayload =>
  source.kind === "provider" && typeof source.source_id === "string";

/** A source sync's payload; throws for any other import job. */
export const syncPayloadOf = (
  job: Pick<ImportJobRecord, "id" | "source">,
): SyncPayload => {
  if (!isSyncPayload(job.source)) {
    throw new Error(`Import job '${job.id}' is not a source sync.`);
  }

  return job.source;
};

/** A sync's counts without its checkpoint (internal: cursors, capped ids). */
export const syncStats = (
  sync: NonNullable<ImportJob["sync"]> & { checkpoint?: unknown },
): NonNullable<ImportJob["sync"]> => {
  const { checkpoint: _checkpoint, ...stats } = sync;

  return stats;
};

export const toPublicImport = (job: ImportJobRecord): ImportJob => ({
  id: job.id,
  workspace_id: job.workspace_id,
  dataset: job.dataset,
  status: job.status,
  source: publicSource(job.source),
  connector: job.connector,
  attempt: job.attempt,
  imported_count: job.imported_count,
  ...(job.sync ? { sync: syncStats(job.sync) } : {}),
  dropped_count: job.dropped_count,
  detected_scores: job.detected_scores,
  drop_reasons: job.drop_reasons,
  dataset_version: job.dataset_version,
  error: job.error,
  created_at: job.created_at,
  updated_at: job.updated_at,
});

export interface ImportService {
  create(
    workspaceId: string,
    datasetName: string,
    body: CreateImportBody,
    idempotency?: IdempotencyInput,
  ): Promise<Created<ImportJob>>;
  get(workspaceId: string, id: string): Promise<ImportJob>;
  list(
    workspaceId: string,
    query: PageRequest & ListFilter,
  ): Promise<Page<ImportJob>>;
  /** A presigned PUT for one Parquet part of the import attempt the worker holds. */
  createUpload(
    principal: AuthPrincipal,
    id: string,
    body: UploadBody,
  ): Promise<UploadTicket>;
  /**
   * Stages an uploaded part once per (job, attempt, seq): grad-server checks
   * the object (prefix, size, checksum) and never reads the records.
   */
  registerPart(
    principal: AuthPrincipal,
    id: string,
    body: PartBody,
  ): Promise<{ staged: boolean }>;
  /** A dataset import's final state, or an artifact import's and its artifact. */
  complete(
    principal: AuthPrincipal,
    id: string,
    body: CompleteBody,
  ): Promise<
    | { import: ImportJob; artifactImport: null; artifact: null }
    | {
        import: null;
        artifactImport: ArtifactImport;
        artifact: Artifact | null;
      }
  >;
  /** The import kind's hooks in the job queue. */
  handler: JobKindHandler;
}

export const createImportService = (
  deps: AppDependencies,
  collaborators: {
    uploads: UploadService;
    sources: SourceService;
    integrations: IntegrationService;
    datasets: Pick<DatasetService, "afterCommit">;
    artifactImports: ArtifactImportService;
  },
): ImportService => {
  const { store, storage, clock, settings } = deps;
  const { uploads } = collaborators;

  const load = async (id: string): Promise<ImportJobRecord> => {
    const job = await store.imports.getById(id);
    if (!job) throw notFound("trainer_job", id);

    return job;
  };

  const deleteObjects = async (keys: readonly string[]): Promise<void> => {
    // Best effort: the orphaned-blob sweep deletes what this misses.
    for (const key of keys) {
      await storage.delete(key).catch((error: unknown) => {
        log("warn", "staged import part not deleted", { key, error });
      });
    }
  };

  /**
   * A sync's source row lock, taken first in every transaction that closes
   * the sync: source before job everywhere, so a completion and the reaper
   * never deadlock, and a source's removal waits for its sync's commit.
   */
  const lockSyncSource = async (
    job: Pick<ImportJobRecord, "workspace_id" | "source">,
  ): Promise<void> => {
    if (isSyncPayload(job.source)) {
      await store.sources.lock(job.workspace_id, job.source.source_id);
    }
  };

  /** Closes the attempt; a terminal failure drops the staged parts. */
  const close = async (
    job: Pick<
      ImportJobRecord,
      "id" | "worker_id" | "attempt" | "workspace_id" | "source"
    >,
    patch: ImportJobPatch,
    extra: { leaseExpiredBefore?: string; syncFailure?: SyncFailure } = {},
  ): Promise<ImportJobRecord> => {
    // The status, the discarded rows and the source's failure count commit
    // together; the objects go after (the orphaned-blob sweep backs it up).
    const { updated, discarded } = await store.transaction(async () => {
      await lockSyncSource(job);
      const { syncFailure, ...fence } = extra;
      const closed = await store.imports.update(
        job.id,
        { ...RELEASE, ...patch },
        { ...fenceOf(job, ["running"]), ...fence },
      );
      if (!closed) throw leaseLost(job.id);
      if (closed.status !== "failed") return { updated: closed, discarded: [] };
      const keys = await store.datasets.discardStaged(job.id);
      if (isSyncPayload(closed.source)) {
        await collaborators.sources.failSync(closed, syncFailure);
      } else if (!closed.artifact && closed.dataset_id) {
        await store.datasets.deleteIfEmpty(
          closed.workspace_id,
          closed.dataset_id,
        );
      }
      return { updated: closed, discarded: keys };
    });
    await deleteObjects(discarded);

    return updated;
  };

  /**
   * The source a worker gets: uploads with a download URL; source syncs and
   * gated HF datasets with their workspace secret (only in this response).
   */
  const claimSource = async (
    job: ImportJobRecord,
  ): Promise<Record<string, unknown>> => {
    if (job.upload_key !== null) {
      return {
        ...job.source,
        download_url: await uploads.downloadUrl(job.upload_key),
      };
    }
    if (isSyncPayload(job.source))
      return collaborators.sources.claimPayload(job);
    const integrationId =
      job.source.kind === "hf" ? job.source.integration_id : undefined;
    if (typeof integrationId === "string") {
      const resolved = await collaborators.integrations.credentials(
        job.workspace_id,
        integrationId,
        HF_USE,
      );
      if (!resolved) {
        throw conflict(
          "integration_deleted",
          `The import's huggingface integration '${String(job.source.integration)}' was deleted.`,
        );
      }

      return {
        ...publicSource(job.source),
        ...(resolved.value !== null ? { token: resolved.value } : {}),
      };
    }

    return job.source;
  };

  const handler: JobKindHandler = {
    onClaim: async (row, renewed) => {
      // Counters describe the current attempt; its parts are staged afresh.
      const job = renewed
        ? await load(row.id)
        : await store.imports.update(
            row.id,
            {
              imported_count: 0,
              dropped_count: 0,
              detected_scores: [],
              drop_reasons: [],
            },
            fenceOf(row, ["running"]),
          );
      if (!job) return null;
      let source: Record<string, unknown> = {};
      try {
        if (job.artifact) return await collaborators.artifactImports.claim(job);
        source = await claimSource(job);
      } catch (error) {
        // A transient failure (storage, KMS, the database) requeues it,
        // spending the attempt, and answers the claim with the error so the
        // worker backs off. Unbuildable (source removed, secret gone): fail it,
        // claim the next.
        const now = clock.now().toISOString();
        const message = errorMessage(error);
        // A sync whose integration can't be resolved ends now: the next
        // scheduled one tries again (an outage of the main API isn't counted
        // against the source; a deleted integration pauses it).
        const syncFailure = isSyncPayload(job.source)
          ? syncFailureOf(error)
          : undefined;
        const closed = await close(
          job,
          isTransient(error) && syncFailure === undefined
            ? requeuePatch(
                job,
                `Attempt ${job.attempt} couldn't start (${message})`,
                now,
              )
            : { status: "failed", finished_at: now, error: message },
          syncFailure ? { syncFailure } : {},
        );
        if (closed.status === "queued") throw error;
        return null;
      }

      return {
        id: job.id,
        kind: "import",
        attempt: job.attempt,
        lease_seconds: job.lease_seconds,
        lease_expires_at: job.lease_expires_at as string,
        run: null,
        import: {
          id: job.id,
          workspace_id: job.workspace_id,
          dataset: job.dataset,
          source,
          connector: job.connector,
        },
        eval: null,
        price_per_million_tokens: null,
        max_cost_usd: null,
        dataset: null,
        resume: null,
        base: null,
      } satisfies TrainerJob;
    },
    onLeaseLost: async (job, fence, now) => {
      const record = await store.imports.getById(job.id);
      if (!record) return;
      await close(
        { ...record, worker_id: job.worker_id, attempt: job.attempt },
        requeuePatch(
          job,
          `Attempt ${job.attempt} lost its lease`,
          now.toISOString(),
        ),
        { leaseExpiredBefore: fence.leaseExpiredBefore as string },
      );
    },
  };

  return {
    handler,

    create: async (workspaceId, datasetName, body, idempotency) =>
      createOnce(
        idempotency,
        (key) => store.jobs.findIdempotent(workspaceId, key),
        async (id) => {
          const job = await store.imports.get(workspaceId, id);
          if (!job) throw notFound("import", id);
          return toPublicImport(job);
        },
        async () => {
          if (body.source.kind === "hf" || body.source.kind === "benchmark") {
            let source: Record<string, unknown>;
            if (body.source.kind === "hf") {
              const { integration: name, ...hf } = body.source;
              const integration = await collaborators.integrations.pick(
                workspaceId,
                "huggingface",
                name,
                { required: false, use: "HF import" },
              );
              source = integration
                ? {
                    ...hf,
                    integration: integration.name,
                    integration_id: integration.id,
                  }
                : hf;
            } else {
              source = benchmarkSource(
                body.source.benchmark,
                body.source.limit,
              );
            }
            const created = await store.transaction(async () => {
              const dataset = await store.datasets.getOrCreate({
                workspaceId,
                name: datasetName,
                metadata: {},
              });

              return store.imports.create({
                workspaceId,
                maxAttempts: settings.maxAttempts,
                maxQueued: settings.queue.maxQueued,
                datasetId: dataset.id,
                datasetName: dataset.name,
                connector: body.connector,
                idempotency,
                source,
                uploadKey: null,
              });
            });

            return toPublicImport(created);
          }

          const blob = await uploads.commit(body.source.upload_id, (sha) =>
            stagingKey(workspaceId, sha),
          );
          // A file is imported into a dataset once (a retry gets that
          // import) unless that import failed.
          const findUploaded = async () => {
            const existingDs = await store.datasets.get(
              workspaceId,
              datasetName,
            );

            return existingDs
              ? store.imports.findByUpload(existingDs.id, blob.sha256)
              : null;
          };
          const existing = await findUploaded();
          if (existing) return toPublicImport(existing);

          const uploadSource = {
            kind: "upload",
            upload_id: blob.sha256,
            format: body.source.format,
            size_bytes: blob.sizeBytes,
            sha256: blob.sha256,
          };

          const created = await store
            .transaction(async () => {
              const dataset = await store.datasets.getOrCreate({
                workspaceId,
                name: datasetName,
                metadata: {},
              });

              return store.imports.create({
                workspaceId,
                maxAttempts: settings.maxAttempts,
                maxQueued: settings.queue.maxQueued,
                datasetId: dataset.id,
                datasetName: dataset.name,
                connector: body.connector,
                idempotency,
                source: uploadSource,
                uploadKey: blob.key,
              });
            })
            .catch(async (error: unknown) => {
              const raced = await findUploaded();
              if (!raced) throw error;
              return raced;
            });

          return toPublicImport(created);
        },
      ),

    get: async (workspaceId, id) => {
      const job = await store.imports.get(workspaceId, id);
      if (!job || job.artifact) throw notFound("import", id);

      return toPublicImport(job);
    },

    list: async (workspaceId, { limit, cursor, ...filter }) => {
      const result = await store.imports.list(
        workspaceId,
        { limit, cursor },
        filter,
      );

      return {
        data: result.data.map(toPublicImport),
        next_cursor: result.next_cursor,
      };
    },

    createUpload: async (principal, id, body) => {
      const job = leased(principal, id, await store.imports.getById(id), body);
      // An artifact import uploads its bundle to the released-artifacts
      // prefix; a dataset import uploads Parquet parts.
      const wants = job.artifact ? "artifact" : "records";
      if (body.kind !== wants) {
        throw conflict(
          "wrong_job_kind",
          job.artifact
            ? "Artifact imports upload their bundle (kind artifact)."
            : "Dataset imports upload records parts (kind records).",
        );
      }

      return uploads.ticket(
        job.artifact
          ? artifactKey(job.workspace_id, body.sha256)
          : jobBlobKey(job, job.attempt, body.sha256),
        body.size_bytes,
      );
    },

    registerPart: async (principal, id, body) => {
      const job = leased(principal, id, await store.imports.getById(id), body);
      if (job.artifact) {
        throw conflict("wrong_job_kind", "Artifact imports stage no parts.");
      }
      const blob = await uploads.commit(body.upload_id, (sha) =>
        jobBlobKey(job, job.attempt, sha),
      );
      await assertParquet(deps.storage, blob.key, blob.sizeBytes);
      // Staged once per (job, attempt, batch): a worker retry adds nothing.
      const staged = await store.datasets.stagePart({
        datasetId: job.dataset_id,
        jobId: job.id,
        attempt: job.attempt,
        batch: body.seq,
        part: {
          key: blob.key,
          count: body.count,
          resets: body.resets,
          sha256: body.sha256,
          bytes: blob.sizeBytes,
          format: "parquet",
          rows: body.records,
          updates: body.score_updates,
          min_ts: body.min_ts,
          max_ts: body.max_ts,
          score_names: [...new Set(body.detected_scores)].sort(),
        },
        dropped: 0,
      });
      const updated = await store.imports.update(
        id,
        {
          // Progress only: completion recounts from the staged parts.
          ...(staged
            ? { imported_count: job.imported_count + body.count }
            : {}),
          detected_scores: [
            ...new Set([...job.detected_scores, ...body.detected_scores]),
          ].sort(),
          lease_expires_at: addSeconds(
            clock.now(),
            job.lease_seconds,
          ).toISOString(),
        },
        {
          workerId: body.worker_id,
          attempt: body.attempt,
          status: ["running"],
        },
      );
      if (!updated) throw leaseLost(id);
      if (staged) {
        observePart(job, body);
        metrics.partBytes.inc({ form: "compressed" }, blob.sizeBytes);
      }

      return { staged };
    },

    complete: async (principal, id, body) => {
      const row = await loadForWorker(store, principal, id);
      const job = await load(row.id);
      const done = async (
        final: ImportJobRecord,
        artifact?: Artifact | null,
      ) =>
        final.artifact
          ? {
              import: null,
              artifactImport: toPublicArtifactImport({
                ...final,
                artifact: final.artifact,
              }),
              artifact:
                artifact !== undefined
                  ? artifact
                  : final.artifact.artifact_id
                    ? await store.artifacts
                        .get(final.workspace_id, final.artifact.artifact_id)
                        .then((a) => (a ? toPublicArtifact(a) : null))
                    : null,
            }
          : {
              import: toPublicImport(final),
              artifactImport: null,
              artifact: null,
            };
      if (!holdsLease(principal, job, body.worker_id, body.attempt)) {
        // Idempotent retry of a completion that already committed.
        if (closedBy(principal, job, body.attempt)) {
          return done(job);
        }
        throw leaseLost(id);
      }
      assertCompletion(job, body.status);

      const now = clock.now().toISOString();
      if (body.status === "abandoned") {
        observeInterruption(job, body.reason ?? "worker_error");
      }
      if (body.status !== "completed") {
        // A manifest sync's unreadable manifest: the request's fault, not counted.
        const manifestFailure =
          body.status === "failed" &&
          body.error_code === "invalid_source_manifest" &&
          isSyncPayload(job.source) &&
          job.source.manifest !== undefined;
        // A sync handed back because its dataset kept changing: if that was
        // its last attempt, it fails uncounted (busy), not as the source's fault.
        const busy =
          body.status === "abandoned" &&
          body.error_code === "source_dataset_busy" &&
          isSyncPayload(job.source);
        const requeued =
          body.status === "abandoned"
            ? requeuePatch(
                job,
                `Attempt ${job.attempt} was abandoned by its worker`,
                now,
                body.reason === "compute_reclaimed"
                  ? {
                      maxPreemptions: settings.maxPreemptions,
                    }
                  : undefined,
              )
            : null;
        return done(
          await close(
            job,
            requeued
              ? busy && requeued.status === "failed"
                ? { ...requeued, error: busyError(syncPayloadOf(job)) }
                : requeued
              : {
                  status: "failed",
                  finished_at: now,
                  error:
                    body.error ??
                    `The import worker reported '${body.status}'.`,
                  ...(job.artifact
                    ? {
                        artifact: {
                          ...job.artifact,
                          error_code: body.error_code ?? null,
                        },
                      }
                    : {}),
                },
            manifestFailure
              ? { syncFailure: "invalid_source_manifest" as const }
              : busy
                ? { syncFailure: "source_dataset_busy" as const }
                : {},
          ),
        );
      }
      if (job.artifact) {
        const published = await collaborators.artifactImports.publish(
          job,
          body,
        );
        return done(published.job, published.artifact);
      }

      const summary = body.import_summary ?? {
        dropped_count: 0,
        detected_scores: [],
        drop_reasons: [],
        sync: undefined,
        dataset_version: undefined,
      };
      const staged = await store.datasets.listStaged(job.id, job.attempt);
      const sourceId = isSyncPayload(job.source)
        ? job.source.source_id
        : undefined;
      if (sourceId !== undefined && staged.parts.some((part) => part.resets)) {
        // A worker from before merge syncs (it claimed this before an upgrade)
        // rescanned with a reset marker, which would drop what the dataset
        // holds beyond the provider's records: another attempt reruns it.
        return done(
          await close(
            job,
            requeuePatch(
              job,
              `Attempt ${job.attempt} ran on a worker without merge syncs (it reset the dataset)`,
              now,
            ),
          ),
        );
      }
      // A merge sync commits on top of writes made since its pinned version
      // when they touch none of its ids (a lost race retries the rebase).
      const pinned =
        sourceId !== undefined ? summary.dataset_version : undefined;
      const commit = (expectedVersion: number | undefined) =>
        store.transaction(async () => {
          await lockSyncSource(job);
          if (sourceId !== undefined && summary.sync) {
            const source = await store.sources.getById(sourceId);
            if (!source || source.sync_job_id !== job.id) {
              throw conflict(
                "source_removed",
                "The source no longer owns this sync.",
              );
            }
          }
          const benchmark = benchmarkMetadata(job.source);
          // A scheduled sync's parts may wait for the source's next version.
          const deferred =
            sourceId !== undefined &&
            !summary.sync &&
            (await collaborators.sources.defersVersion(job, staged.count));
          const { dataset, orphanKeys, created } = deferred
            ? {
                ...(await store.datasets.deferStaged({
                  jobId: job.id,
                  attempt: job.attempt,
                  sourceId,
                })),
                dataset: null,
                created: false,
              }
            : await store.datasets.commitStaged({
                datasetId: job.dataset_id,
                jobId: job.id,
                attempt: job.attempt,
                ...(benchmark ? { metadata: benchmark } : {}),
                // A sync that found nothing new adds no empty version.
                keepVersionIfEmpty: sourceId !== undefined,
                ...(sourceId !== undefined ? { sourceId } : {}),
                ...(expectedVersion !== undefined ? { expectedVersion } : {}),
              });
          const updated = await store.imports.update(
            id,
            {
              ...RELEASE,
              status: "completed",
              finished_at: now,
              imported_count: summary.sync?.new_rows ?? staged.count,
              ...(summary.sync ? { sync: syncStats(summary.sync) } : {}),
              dropped_count: staged.dropped + summary.dropped_count,
              detected_scores: [
                ...new Set([
                  ...job.detected_scores,
                  ...summary.detected_scores,
                ]),
              ].sort(),
              drop_reasons: [
                ...job.drop_reasons,
                ...summary.drop_reasons,
              ].slice(0, MAX_DROP_REASONS),
              // Null while a scheduled sync's parts wait for the next version.
              dataset_version:
                summary.sync && !created ? null : (dataset?.version ?? null),
              error: null,
            },
            fenceOf(job, ["running"]),
          );
          if (!updated) throw leaseLost(id);
          if (sourceId !== undefined) {
            await collaborators.sources.completeSync(job, summary, {
              records: staged.count,
              deferred,
              versioned: created,
            });
          }

          return { completed: updated, orphans: orphanKeys, dataset };
        });
      let committed: Awaited<ReturnType<typeof commit>> | undefined;
      for (let tries = 1; committed === undefined; tries += 1) {
        // A write that lands after the rebase check (the dataset moved, or
        // moved again) checks again; only an overlap refuses the sync.
        const rebase =
          pinned === undefined
            ? { version: summary.dataset_version, overlap: true, busy: false }
            : await collaborators.sources.commitVersion(
                job,
                pinned,
                staged.parts,
              );
        if (rebase.busy) {
          // Not decidable within bounds: the sync fails uncounted, keeping
          // its watermark, and the next sync fetches the same objects again.
          return done(
            await close(
              job,
              {
                status: "failed",
                finished_at: now,
                error: busyError(syncPayloadOf(job)),
              },
              { syncFailure: "source_dataset_busy" },
            ),
          );
        }
        try {
          committed = await commit(rebase.version);
        } catch (error) {
          const raced =
            error instanceof ApiError &&
            error.code === "source_dataset_version_changed" &&
            !rebase.overlap &&
            tries < 3;
          if (!raced) throw error;
        }
      }
      const { completed, orphans, dataset } = committed;
      // Parts staged by earlier attempts are never visible: drop them.
      await deleteObjects(orphans);
      // The new version is readable once a fold job folds it (best effort
      // here: maintenance queues any fold this misses).
      if (dataset) {
        await collaborators.datasets
          .afterCommit(dataset)
          .catch((error: unknown) => {
            log("warn", "dataset fold not queued", {
              dataset_id: dataset.id,
              error,
            });
          });
      }

      return done(completed);
    },
  };
};
