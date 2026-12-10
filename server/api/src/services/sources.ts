import { z } from "@hono/zod-openapi";

import type { AuthPrincipal, TracesPage } from "../adapters.js";
import {
  SOURCE_PROVIDERS,
  isRemovedProvider,
  providerRemovedMessage,
  type CreateSourceRequestSchema,
  type UpdateSourceRequestSchema,
  type ImportJob,
  type Source,
  type SourceManifest,
  type SourceProviderKind,
  type SyncSourceRequestSchema,
} from "../contracts.js";
import { CronError, parseCron } from "../cron.js";
import type { AppDependencies } from "../deps.js";
import {
  ApiError,
  conflict,
  errorMessage,
  invalid,
  isTransient,
  notFound,
  unavailable,
} from "../errors.js";
import { createOnce, type Created } from "../idempotency.js";
import type {
  DatasetPart,
  IdempotencyInput,
  ImportJobRecord,
  Page,
  PageRequest,
  SourcePatch,
  SourceRecord,
  Store,
} from "../store/types.js";
import { log } from "../telemetry/log.js";
import {
  isSyncPayload,
  syncPayloadOf,
  syncStats,
  toPublicImport,
  type SyncPayload,
} from "./imports.js";
import type { IntegrationService } from "./integrations.js";
import { cloudFilters, effectiveFilters } from "./source-filters.js";
import { leased } from "./jobs.js";
import { createPlanReader, START } from "../segments/read.js";
import { rowToRecord } from "../segments/format.js";
import { storeSegment, versionPlan } from "./dataset-plan.js";
import {
  stagingKey,
  uploadIncomplete,
  type UploadService,
  type VerifiedUpload,
} from "./uploads.js";

type CreateSourceBody = z.infer<typeof CreateSourceRequestSchema>;
type UpdateSourceBody = z.infer<typeof UpdateSourceRequestSchema>;
type SyncSourceBody = z.infer<typeof SyncSourceRequestSchema>;
type SyncDisposition = "queued" | "active" | "reused";

/** What a completed sync reports back (the import summary's source fields). */
interface SyncSummary {
  watermark?: Record<string, unknown> | null | undefined;
  /** New traces taken: what the record caps count. */
  traces?: number | undefined;
  /** The provider sync's counts; has_more means its bounded batch stopped early. */
  sync?: { has_more: boolean; capped_rows: number } | undefined;
}

/** What the sync's completion did with its parts. */
interface SyncOutcome {
  /** Records the parts added (staged.count). */
  records: number;
  /** The parts wait for the next version (version_interval). */
  deferred: boolean;
  /** A new dataset version was committed. */
  versioned: boolean;
}

/** The UTC day `records_today` counts. */
const utcDay = (now: Date): string => now.toISOString().slice(0, 10);

const recordsToday = (source: SourceRecord, now: Date): number =>
  source.records_day === utcDay(now) ? source.records_today : 0;

/**
 * New traces the next sync may take: the smaller of the per-sync cap and
 * what is left of today's. Null without a cap.
 */
const syncBudget = (source: SourceRecord, now: Date): number | null => {
  const caps = [
    source.max_records_per_sync,
    source.max_records_per_day === null
      ? null
      : Math.max(0, source.max_records_per_day - recordsToday(source, now)),
  ].filter((cap): cap is number => cap !== null);

  return caps.length > 0 ? Math.min(...caps) : null;
};

/**
 * Rows a rebase reads at most on each side (the sync's parts, the writes
 * since its pin), inside POST /complete; past it the rebase is undecided.
 */
const MAX_REBASE_IDS = 100_000;
const REBASE_CHUNK_ROWS = 16_384;

/** Sources due per transaction; a tick takes up to TICK_BATCHES of them. */
const TICK_BATCH = 50;
/**
 * Batches per tick and replica (1,000 sources per 15 s tick), so a cron
 * minute that many sources share starts them all within a tick or two.
 */
const TICK_BATCHES = 20;

const ACTIVE = new Set(["queued", "running"]);

/** A source starts at most one sync per minute (manual or scheduled). */
const MIN_SYNC_INTERVAL_SECONDS = 60;
/** A failing schedule backs off to at most this. */
export const MAX_BACKOFF_SECONDS = 3600;
/** Consecutive failed syncs that pause a source. */
export const PAUSE_AFTER_FAILURES = 10;
const MAX_ERROR_LENGTH = 2000;

/**
 * When a schedule fires next after `failures` consecutive failed syncs: the
 * cron's next time, pushed out to twice its interval per failure (at most an
 * hour, at least a minute). Null without a schedule.
 */
export const nextScheduledSync = (
  schedule: string | null,
  now: Date,
  failures: number,
): string | null => {
  if (!schedule) return null;
  let cron;
  try {
    cron = parseCron(schedule);
  } catch {
    return null; // validated at create; an unparseable one stops firing
  }
  const next = cron.next(now);
  if (failures <= 0) return next.toISOString();
  const interval = cron.next(next).getTime() - next.getTime();
  const delay = Math.min(
    Math.max(interval * 2 ** failures, MIN_SYNC_INTERVAL_SECONDS * 1000),
    MAX_BACKOFF_SECONDS * 1000,
  );

  return new Date(
    Math.max(next.getTime(), now.getTime() + delay),
  ).toISOString();
};

/** A sync request's job, and how long to wait before asking again. */
interface SyncRequest {
  job: ImportJob;
  /** Seconds until a new sync may start; null when this one is new or active. */
  retryAfter: number | null;
  disposition: SyncDisposition;
}

/** A paused source active again, with a fresh failure count and schedule (call holding its row lock). */
export const resumeSource = async (
  store: Pick<Store, "sources">,
  now: Date,
  source: SourceRecord,
): Promise<SourceRecord> => {
  if (source.status !== "paused") return source;
  const resumed = await store.sources.update(source.id, {
    status: "active",
    paused_reason: null,
    consecutive_failures: 0,
    next_sync_at: nextScheduledSync(source.schedule, now, 0),
  });

  return resumed ?? source;
};

export interface SourceService {
  create(
    workspaceId: string,
    datasetName: string,
    body: CreateSourceBody,
    idempotency: IdempotencyInput | undefined,
  ): Promise<Created<Source>>;
  get(workspaceId: string, id: string): Promise<Source>;
  list(
    workspaceId: string,
    filter: { dataset?: string | undefined },
    page: PageRequest,
  ): Promise<Page<Source>>;
  /** Changes filters, sampling, caps or the schedule; applies from the next sync. */
  update(
    workspaceId: string,
    id: string,
    body: UpdateSourceBody,
  ): Promise<Source>;
  remove(workspaceId: string, id: string): Promise<void>;
  /**
   * Enqueues a sync (resuming a paused source), or returns the one already
   * queued or running (a full request then runs right after it), or, within
   * a minute of the last sync's start, that sync with `retryAfter`.
   */
  sync(
    workspaceId: string,
    id: string,
    body: SyncSourceBody,
  ): Promise<SyncRequest>;
  /** Enqueues due scheduled syncs (SKIP LOCKED: safe on every replica). */
  tick(now: Date): Promise<number>;

  /** The claim-time source of a sync job: provider config, credentials, watermark. */
  claimPayload(job: ImportJobRecord): Promise<Record<string, unknown>>;
  /**
   * In the import's completion transaction: advance the watermark, clear the
   * failure state, queue a pending full sync.
   */
  completeSync(
    job: ImportJobRecord,
    summary: SyncSummary,
    outcome: SyncOutcome,
  ): Promise<void>;
  /**
   * In the completion transaction: whether a sync's parts wait for the next
   * version. Only scheduled incremental syncs wait, until version_interval
   * has passed since the last version or enough records are waiting.
   */
  defersVersion(job: ImportJobRecord, records: number): Promise<boolean>;
  /**
   * The version a merge sync that pinned `pinned` commits on top of: the
   * dataset's current one when nothing written since (another source, a
   * push, scores) touches an id the sync staged. On an `overlap` it is
   * `pinned`, and the commit refuses it with 409
   * source_dataset_version_changed (the worker repins). `busy` when that
   * can't be decided (too much written since, a reset, legacy parts).
   */
  commitVersion(
    job: ImportJobRecord,
    pinned: number,
    staged: readonly DatasetPart[],
  ): Promise<{ version: number; overlap: boolean; busy: boolean }>;
  /**
   * A sync ended failed: record the error, back the schedule off, pause the
   * source after PAUSE_AFTER_FAILURES in a row, else queue a pending full sync.
   */
  failSync(job: ImportJobRecord, reason?: SyncFailure): Promise<void>;
  /** The gradiated provider's next page for the job this worker holds (Cloud only). */
  pullTracesFor(
    principal: AuthPrincipal,
    jobId: string,
    input: { worker_id: string; attempt: number; cursor: string | null },
  ): Promise<TracesPage>;
  readRecordsFor(
    principal: AuthPrincipal,
    jobId: string,
    input: {
      worker_id: string;
      attempt: number;
      version: number;
      replay_version?: number | undefined;
      ids: string[];
      metadata_only: boolean;
      cursor: string | null;
    },
  ): Promise<{ records: Record<string, unknown>[]; cursor: string | null }>;
}

/** Why a sync failed, when it isn't the provider's doing. */
export type SyncFailure =
  | "integration_deleted"
  | "integrations_unavailable"
  | "source_provider_removed"
  | ManifestFailure;

/**
 * Not the source's fault, so not counted (no back-off, no pause): a staged
 * manifest that can't be read, or a dataset that changed too much during the
 * sync to merge it safely (the next sync retries it; the watermark stays).
 */
type ManifestFailure =
  | "invalid_source_manifest"
  | "upload_incomplete"
  | "upload_integrity_error"
  | "source_dataset_busy";

const MANIFEST_FAILURES: ReadonlySet<string> = new Set<ManifestFailure>([
  "invalid_source_manifest",
  "upload_incomplete",
  "upload_integrity_error",
  "source_dataset_busy",
]);

const SYNC_FAILURES: ReadonlySet<string> = new Set<string>([
  "integration_deleted",
  "integrations_unavailable",
  "source_provider_removed",
  ...MANIFEST_FAILURES,
]);

/** The sync's failure reason from its claim error, if it is one of those. */
/**
 * Why a sync failed busy (its dataset changed too much meanwhile to merge
 * safely), and what reruns it.
 */
export const busyError = (payload: SyncPayload): string => {
  const what =
    "The dataset changed too much during this sync to merge it safely";
  if (payload.full) {
    return `${what}. A full sync is the source's next sync (its schedule's, or run 'grad sources sync' again).`;
  }
  if (payload.from || payload.replay || payload.manifest) {
    return `${what}. Run the same sync again.`;
  }
  return `${what}. The source's next scheduled sync resumes it (run 'grad sources sync' again if it has no schedule).`;
};

/** last_error when an uncounted failure's job has no error of its own. */
const UNCOUNTED_FALLBACK: Readonly<Record<string, string>> = {
  integrations_unavailable: "Integrations were unavailable.",
  invalid_source_manifest: "The staged manifest can't be read.",
  upload_incomplete: "A staged manifest file is missing.",
  upload_integrity_error: "A staged manifest file doesn't match its checksum.",
};

export const syncFailureOf = (error: unknown): SyncFailure | undefined =>
  error instanceof ApiError && SYNC_FAILURES.has(error.code)
    ? (error.code as SyncFailure)
    : undefined;

/**
 * Why a source of a provider grad dropped (a self-hosted row from before)
 * is paused; null for any other source.
 */
const removedReason = (source: SourceRecord): string | null =>
  isRemovedProvider(source.provider)
    ? `${providerRemovedMessage(source.provider)} This source no longer syncs: remove it with 'grad sources rm ${source.id}' (its dataset and versions stay).`
    : null;

/** 422 source_provider_removed: the source's provider is gone. */
const providerRemoved = (reason: string) =>
  invalid("source_provider_removed", reason);

/** The source's integration is gone: the sync fails and the source pauses. */
const integrationDeleted = (source: SourceRecord) =>
  conflict(
    "integration_deleted",
    `The integration '${source.integration_name ?? source.integration_id}' this source reads through was deleted.`,
  );

const sourceUnavailable = () =>
  unavailable(
    "source_unavailable",
    "The 'gradiated' source isn't available on this server: it reads traces recorded by the Gradiated Cloud gateway, and is coming soon on Gradiated Cloud. Meanwhile, connect your observability tool instead (langfuse, langsmith, braintrust or posthog).",
  );

export const createSourceService = (
  deps: AppDependencies,
  collaborators: {
    integrations: IntegrationService;
    uploads: UploadService;
    /** Queues the fold that makes a committed version readable. */
    requestFold?: (dataset: {
      id: string;
      workspace_id: string;
    }) => Promise<unknown>;
  },
): SourceService => {
  const { store, clock, settings } = deps;
  const { integrations, requestFold, uploads } = collaborators;
  const reader = createPlanReader({ open: storeSegment(deps.storage) });
  const usesChangeCursor = (provider: string) =>
    provider === "braintrust" || provider === "gradiated";
  const reconciliationSeconds = (source: SourceRecord) =>
    usesChangeCursor(source.provider)
      ? 0
      : settings.sourceReconciliationSeconds;

  /** The source's integration by id (its host keys every record): null without one. */
  const resolveIntegration = async (source: SourceRecord) => {
    if (source.integration_id === null) return null;
    const resolved = await integrations
      .credentials(source.workspace_id, source.integration_id, {
        use: `${source.provider} source`,
      })
      .catch((error: unknown) => {
        if (isTransient(error)) throw error;
        throw conflict(
          "integration_unreadable",
          `The source's integration '${source.integration_name ?? source.integration_id}' can't be read: ${errorMessage(error)}`,
        );
      });
    if (!resolved) throw integrationDeleted(source);

    return resolved;
  };

  const MANIFEST_LIMIT = 64 * 1024;
  const assertManifestSize = (sizeBytes: number) => {
    if (sizeBytes > MANIFEST_LIMIT) {
      throw invalid(
        "invalid_source_manifest",
        "The staged Langfuse manifest exceeds 64 KiB.",
      );
    }
  };

  /**
   * Refuses a manifest whose staged uploads aren't all there (a HEAD each;
   * the claim verifies their checksums).
   */
  const assertStaged = async (
    workspaceId: string,
    manifest: SourceManifest,
  ) => {
    for (const [i, uploadId] of [
      manifest.upload_id,
      ...manifest.files.map((file) => file.upload_id),
    ].entries()) {
      const head = await deps.storage.head(stagingKey(workspaceId, uploadId));
      if (!head) throw uploadIncomplete(uploadId);
      if (i === 0) assertManifestSize(head.sizeBytes);
    }
  };

  /** A staged manifest's upload, received and intact (the manifest itself at most 64 KiB). */
  const stagedUpload = async (
    workspaceId: string,
    uploadId: string,
    limit?: number,
    verified?: VerifiedUpload,
  ) => {
    const blob = await uploads.commit(
      uploadId,
      (sha) => stagingKey(workspaceId, sha),
      verified,
    );
    if (limit !== undefined) assertManifestSize(blob.sizeBytes);
    return blob;
  };

  /** The ids a stored Parquet part writes (records and score updates). */
  async function* partIds(part: DatasetPart): AsyncGenerator<string> {
    for (let at = 0; at < part.rows; at += REBASE_CHUNK_ROWS) {
      const rows = await reader.read(
        part,
        ["id"],
        at,
        Math.min(part.rows, at + REBASE_CHUNK_ROWS),
      );
      for (const { id } of rows) yield id;
    }
  }

  /**
   * Whether `staged` and `between` write an id in common. Undecided (null)
   * when a part since the pin is a reset or legacy JSONL, or either side has
   * more than MAX_REBASE_IDS rows.
   */
  const overlaps = async (
    staged: readonly DatasetPart[],
    between: readonly DatasetPart[],
  ): Promise<boolean | null> => {
    const resets = between.some((part) => part.resets);
    // A sync that staged nothing overlaps nothing, unless a reset since
    // dropped what it read.
    if (staged.every((part) => part.rows === 0)) return resets ? null : false;
    const rows = (side: readonly DatasetPart[]) =>
      side.reduce((sum, part) => sum + part.rows, 0);
    if (
      resets ||
      [...staged, ...between].some((part) => part.format !== "parquet") ||
      rows(staged) > MAX_REBASE_IDS ||
      rows(between) > MAX_REBASE_IDS
    ) {
      return null;
    }
    const ids = new Set<string>();
    for (const part of staged) {
      for await (const id of partIds(part)) ids.add(id);
    }
    for (const part of between) {
      for await (const id of partIds(part)) if (ids.has(id)) return true;
    }
    return false;
  };

  const lastSync = async (
    source: SourceRecord,
  ): Promise<ImportJobRecord | null> =>
    source.sync_job_id
      ? store.imports.get(source.workspace_id, source.sync_job_id)
      : null;

  const toPublic = async (source: SourceRecord): Promise<Source> => {
    const job = await lastSync(source);
    const removed = removedReason(source);

    return {
      id: source.id,
      workspace_id: source.workspace_id,
      dataset: source.dataset,
      provider: {
        // A removed provider's source still reads back (paused) to be removed.
        kind: source.provider as Source["provider"]["kind"],
        integration: source.integration_name,
        project: source.project,
        filters: source.filters,
      },
      schedule: source.schedule,
      sample_rate: source.sample_rate,
      max_records_per_sync: source.max_records_per_sync,
      max_records_per_day: source.max_records_per_day,
      records_today: recordsToday(source, clock.now()),
      version_interval: source.version_interval,
      pending_records: source.pending_records,
      next_sync_at: removed ? null : source.next_sync_at,
      status: removed ? "paused" : source.status,
      paused_reason: removed ?? source.paused_reason,
      last_error: source.last_error,
      last_error_at: source.last_error_at,
      consecutive_failures: source.consecutive_failures,
      pending_full: source.pending_full,
      last_synced_at: source.last_synced_at,
      reconciliation_seconds: reconciliationSeconds(source),
      last_sync: job
        ? {
            import_id: job.id,
            status: job.status,
            full: job.source.full === true,
            dataset_version: job.dataset_version,
            error: job.error,
            created_at: job.created_at,
            finished_at: job.finished_at,
            ...(job.sync ? { sync: syncStats(job.sync) } : {}),
          }
        : null,
      created_at: source.created_at,
      updated_at: source.updated_at,
    };
  };

  const load = async (workspaceId: string, id: string) => {
    const source = await store.sources.get(workspaceId, id);
    if (!source) throw notFound("source", id);

    return source;
  };

  /** One transaction's worth of due sources: each enqueued (or skipped) and rescheduled. */
  const tickBatch = (now: Date): Promise<number> =>
    store.transaction(async () => {
      const due = await store.sources.lockDue(now.toISOString(), TICK_BATCH);
      for (const source of due) {
        const removed = removedReason(source);
        if (removed) {
          await pauseRemoved(source, removed);
          continue;
        }
        // One source that can't enqueue (its workspace suspended under it,
        // say) rolls back only its own savepoint, never the whole batch.
        await store
          .transaction(async () => {
            // Queued, running or started under a minute ago: this firing is skipped.
            await enqueue(source, false, false, true);
          })
          .catch((error: unknown) => {
            log("warn", "scheduled source sync not started", {
              source_id: source.id,
              workspace_id: source.workspace_id,
              error,
            });
          });
        await store.sources.update(source.id, {
          next_sync_at: nextScheduledSync(
            source.schedule,
            now,
            source.consecutive_failures,
          ),
        });
      }

      return due.length;
    });

  /**
   * Inside a transaction holding the source's row lock. At most one sync is
   * queued or running: asking for a full one meanwhile marks it pending. A new
   * one starts at most a minute after the last one did, unless `force` (a
   * pending full sync, queued when the one before it ends).
   */
  const enqueue = async (
    source: SourceRecord,
    full: boolean,
    force = false,
    scheduled = false,
    options: Pick<SyncSourceBody, "from" | "to" | "replay" | "manifest"> = {},
  ): Promise<{
    job: ImportJobRecord;
    retryAfter: number | null;
    disposition: SyncDisposition;
  }> => {
    const current = await lastSync(source);
    // A repair, replay or manifest is never remembered like a pending full
    // sync: refuse it rather than answer with another sync's job.
    const explicit = Boolean(
      options.from || options.replay || options.manifest,
    );
    if (current && ACTIVE.has(current.status)) {
      if (explicit) {
        throw conflict(
          "source_sync_active",
          `Sync ${current.id} is still running. Repeat this request once it finishes.`,
        );
      }
      if (full && current.source.full !== true && !source.pending_full) {
        await store.sources.update(source.id, { pending_full: true });
      }
      return { job: current, retryAfter: null, disposition: "active" };
    }
    if (current && !force) {
      const interval = settings.sourceSyncIntervalSeconds;
      const wait =
        Date.parse(current.created_at) +
        interval * 1000 -
        clock.now().getTime();
      if (wait > 0) {
        if (explicit) {
          throw conflict(
            "source_sync_cooldown",
            `A sync of this source started under ${interval}s ago. Repeat this request in ${Math.ceil(wait / 1000)}s.`,
          );
        }
        return {
          job: current,
          retryAfter: Math.ceil(wait / 1000),
          disposition: "reused",
        };
      }
    }

    const payload: SyncPayload = {
      kind: "provider",
      source_id: source.id,
      provider: source.provider,
      full:
        full ||
        (!options.from &&
          !options.replay &&
          !options.manifest &&
          source.pending_full),
      ...(options.from && options.to
        ? { from: options.from, to: options.to }
        : {}),
      ...(options.replay ? { replay: true } : {}),
      ...(options.manifest ? { manifest: options.manifest } : {}),
      ...(scheduled ? { scheduled: true } : {}),
    };
    const job = await store.imports.create({
      workspaceId: source.workspace_id,
      maxAttempts: settings.maxAttempts,
      datasetId: source.dataset_id,
      datasetName: source.dataset,
      source: { ...payload },
      connector: "auto",
      uploadKey: null,
    });
    await store.sources.update(source.id, {
      sync_job_id: job.id,
      pending_full: payload.full ? false : source.pending_full,
    });

    return { job, retryAfter: null, disposition: "queued" };
  };

  /**
   * The full sync asked for while `source`'s last one ran, queued as that one
   * closes (inside its transaction). Best effort, under a savepoint: a source
   * paused meanwhile (its workspace suspended, say) keeps pending_full, so
   * its next sync is the full one, and the closing sync commits regardless.
   */
  const enqueuePendingFull = async (source: SourceRecord | null) => {
    if (!source?.pending_full || source.status !== "active") return;
    await store
      .transaction(() => enqueue(source, true, true))
      .catch((error: unknown) => {
        log("warn", "pending full sync not queued", {
          source_id: source.id,
          workspace_id: source.workspace_id,
          error,
        });
      });
  };

  /**
   * Commits what scheduled syncs fetched into a version now (holding the
   * source's row lock): when no scheduled sync will (a removed schedule, a
   * paused or removed source), the records must not wait forever.
   */
  const commitWaiting = async (source: SourceRecord): Promise<boolean> => {
    if (source.pending_records === 0 && source.last_version_at === null) {
      return false;
    }
    const dataset = await store.datasets.commitSettled({
      datasetId: source.dataset_id,
      sourceId: source.id,
    });
    if (!dataset) return false;
    await store.sources.update(source.id, {
      pending_records: 0,
      last_version_at: clock.now().toISOString(),
    });
    await requestFold?.(dataset);

    return true;
  };

  const resume = (source: SourceRecord) =>
    resumeSource(store, clock.now(), source);

  /**
   * Pauses a source of a removed provider for good (holding its row lock);
   * what scheduled syncs fetched before becomes a last version.
   */
  const pauseRemoved = async (source: SourceRecord, reason: string) => {
    await commitWaiting(source);
    await store.sources.update(source.id, {
      status: "paused",
      paused_reason: reason,
      last_error: reason,
      last_error_at: clock.now().toISOString(),
      next_sync_at: null,
      pending_full: false,
    });
  };

  /**
   * The source's provider and integration: `integration` names one (its
   * provider is the kind), else the kind's only integration.
   */
  const validateProvider = async (
    workspaceId: string,
    provider: CreateSourceBody["provider"],
  ) => {
    let kind = provider.kind?.trim().toLowerCase();
    if (kind === undefined) {
      if (provider.integration === undefined) {
        throw invalid(
          "source_provider_required",
          "A source needs an integration (or a provider kind with exactly one integration of it).",
        );
      }
      kind = (await integrations.byName(workspaceId, provider.integration))
        .provider;
    }
    if (isRemovedProvider(kind)) {
      throw providerRemoved(
        `${providerRemovedMessage(kind)} grad can't sync from '${kind}'. Supported providers: ${SOURCE_PROVIDERS.join(", ")}.`,
      );
    }
    if (!(SOURCE_PROVIDERS as readonly string[]).includes(kind)) {
      throw invalid(
        "source_provider_unsupported",
        `grad can't sync from '${kind}'. Supported providers: ${SOURCE_PROVIDERS.join(", ")}. For other tools, export traces to a file and import it, or push records with dataset.push().`,
      );
    }

    const filters = effectiveFilters(
      kind as SourceProviderKind,
      provider.filters,
    );
    if (kind === "gradiated") {
      if (!deps.traces) throw sourceUnavailable();
      if (provider.integration !== undefined) {
        throw invalid(
          "source_integration_unsupported",
          "The 'gradiated' source reads this workspace's gateway traces and takes no integration.",
        );
      }

      return { kind: kind as SourceProviderKind, integration: null, filters };
    }

    if ((kind === "braintrust" || kind === "posthog") && !provider.project) {
      throw invalid(
        "source_project_required",
        kind === "braintrust"
          ? "The braintrust source needs project: the Braintrust project id or name whose logs to sync."
          : "The posthog source needs project: the numeric PostHog project id (Project settings > Project ID).",
      );
    }

    if (
      kind === "posthog" &&
      provider.project &&
      !/^\d+$/.test(provider.project)
    ) {
      throw invalid(
        "source_project_invalid",
        `The posthog source project must be the numeric PostHog project id (Project settings > Project ID), got '${provider.project}'.`,
      );
    }

    const integration = await integrations.pick(
      workspaceId,
      kind as Exclude<SourceProviderKind, "gradiated">,
      provider.integration,
      { required: true, use: `${kind} source` },
    );

    return { kind: kind as SourceProviderKind, integration, filters };
  };

  const firstRun = (schedule: string | null | undefined) => {
    if (!schedule) return { schedule: null, nextSyncAt: null };
    try {
      const cron = parseCron(schedule);

      return {
        schedule: cron.expression,
        nextSyncAt: cron.next(clock.now()).toISOString(),
      };
    } catch (error) {
      if (error instanceof CronError) {
        throw invalid(
          "invalid_schedule",
          `Invalid schedule '${schedule}': ${error.message}`,
        );
      }
      throw error;
    }
  };

  return {
    create: async (workspaceId, datasetName, body, idempotency) => {
      const created = await createOnce(
        idempotency,
        (key) => store.sources.findIdempotent(workspaceId, key),
        (id) => load(workspaceId, id),
        async () => {
          const provider = await validateProvider(workspaceId, body.provider);
          const { schedule, nextSyncAt } = firstRun(body.schedule);
          const dataset = await store.datasets.getOrCreate({
            workspaceId,
            name: datasetName,
            metadata: {},
          });

          return store.sources.create({
            workspaceId,
            datasetId: dataset.id,
            provider: provider.kind,
            integrationId: provider.integration?.id ?? null,
            integrationName: provider.integration?.name ?? null,
            project: body.provider.project ?? null,
            filters: provider.filters,
            sampleRate: body.sample_rate ?? 1,
            maxRecordsPerSync: body.max_records_per_sync ?? null,
            maxRecordsPerDay: body.max_records_per_day ?? null,
            versionInterval:
              body.version_interval ?? settings.sourceVersionIntervalSeconds,
            schedule,
            nextSyncAt,
            idempotency,
          });
        },
      );

      return {
        value: await toPublic(created.value),
        replayed: created.replayed,
      };
    },

    get: async (workspaceId, id) => toPublic(await load(workspaceId, id)),

    list: async (workspaceId, filter, page) => {
      let datasetId: string | undefined;
      if (filter.dataset) {
        const dataset = await store.datasets.get(workspaceId, filter.dataset);
        if (!dataset) return { data: [], next_cursor: null };
        datasetId = dataset.id;
      }
      const result = await store.sources.list(workspaceId, { datasetId }, page);

      return {
        data: await Promise.all(result.data.map(toPublic)),
        next_cursor: result.next_cursor,
      };
    },

    update: async (workspaceId, id, body) => {
      const updated = await store.transaction(async () => {
        const source = await store.sources.lock(workspaceId, id);
        if (!source) throw notFound("source", id);
        if (isRemovedProvider(source.provider)) {
          throw providerRemoved(removedReason(source) as string);
        }
        const schedule =
          body.schedule === undefined ? undefined : firstRun(body.schedule);

        const patch: SourcePatch = {};
        if (body.filters !== undefined) {
          patch.filters = effectiveFilters(source.provider, body.filters);
        }
        if (body.sample_rate !== undefined)
          patch.sample_rate = body.sample_rate;
        if (body.max_records_per_sync !== undefined) {
          patch.max_records_per_sync = body.max_records_per_sync;
        }
        if (body.max_records_per_day !== undefined) {
          patch.max_records_per_day = body.max_records_per_day;
        }
        if (body.version_interval !== undefined) {
          patch.version_interval = body.version_interval;
        }
        if (schedule && schedule.schedule === null) await commitWaiting(source);

        return store.sources.update(source.id, {
          ...patch,
          ...(schedule
            ? {
                schedule: schedule.schedule,
                // A paused source stays paused until it is resumed.
                next_sync_at:
                  source.status === "paused" ? null : schedule.nextSyncAt,
              }
            : {}),
        });
      });
      if (!updated) throw notFound("source", id);

      return toPublic(updated);
    },

    remove: async (workspaceId, id) => {
      const removed = await store.transaction(async () => {
        const source = await store.sources.lock(workspaceId, id);
        if (!source) return false;
        // What scheduled syncs fetched stays: it becomes a last version.
        await commitWaiting(source);

        return store.sources.delete(workspaceId, id);
      });
      if (!removed) throw notFound("source", id);
    },

    sync: async (workspaceId, id, body) => {
      const source = await load(workspaceId, id);
      const { from, to, full, replay, manifest } = body;
      if (
        Boolean(from) !== Boolean(to) ||
        (from && to && Date.parse(from) >= Date.parse(to))
      ) {
        throw invalid(
          "invalid_sync_range",
          "Provide both from and to with from earlier than to.",
        );
      }
      if (
        [Boolean(from), full, Boolean(replay), Boolean(manifest)].filter(
          Boolean,
        ).length > 1
      ) {
        throw invalid(
          "invalid_sync_mode",
          "Choose one of a repair range, full rescan, mapping replay, or Langfuse manifest.",
        );
      }
      if (manifest && source.provider !== "langfuse") {
        throw invalid(
          "source_manifest_unsupported",
          "Blob export manifests are supported for Langfuse sources.",
        );
      }
      if (
        manifest &&
        new Set(manifest.files.map(({ key }) => key)).size !==
          manifest.files.length
      ) {
        throw invalid(
          "invalid_source_manifest",
          "Stage each manifest file key once.",
        );
      }
      if (from && usesChangeCursor(source.provider)) {
        throw invalid(
          "source_repair_unsupported",
          "This provider uses a change cursor. Use a full rescan to repair its history.",
        );
      }
      if (source.provider === "gradiated" && !deps.traces)
        throw sourceUnavailable();
      if (manifest) {
        // Refused now rather than queued to fail as the source's own failure:
        // its integration (by id, whose host keys the records) and every
        // staged file must be there.
        if (!(await resolveIntegration(source))) {
          throw integrationDeleted(source);
        }
        await assertStaged(workspaceId, manifest);
      }
      const removed = removedReason(source);
      if (removed) {
        await store.transaction(async () => {
          const locked = await store.sources.lock(workspaceId, id);
          if (locked && locked.status !== "paused") {
            await pauseRemoved(locked, removed);
          }
        });
        throw providerRemoved(removed);
      }

      const { job, retryAfter, disposition } = await store.transaction(
        async () => {
          const locked = await store.sources.lock(workspaceId, id);
          if (!locked) throw notFound("source", id);

          return enqueue(await resume(locked), full, false, false, {
            from,
            to,
            replay,
            manifest,
          });
        },
      );

      return { job: toPublicImport(job), retryAfter, disposition };
    },

    tick: async (now) => {
      let started = 0;
      for (let i = 0; i < TICK_BATCHES; i += 1) {
        const due = await tickBatch(now);
        started += due;
        if (due < TICK_BATCH) break;
      }

      return started;
    },

    claimPayload: async (job) => {
      const payload = syncPayloadOf(job);
      const source = await store.sources.getById(payload.source_id);
      if (!source || source.workspace_id !== job.workspace_id) {
        throw conflict(
          "source_removed",
          `Source ${payload.source_id} was removed; nothing to sync.`,
        );
      }
      // A sync queued before the provider was removed: failSync pauses it.
      const removed = removedReason(source);
      if (removed) throw conflict("source_provider_removed", removed);

      let host: string | null = null;
      let secret: string | null = null;
      const dataset = await store.datasets.getById(
        job.workspace_id,
        source.dataset_id,
      );
      if (!dataset) throw notFound("dataset", source.dataset_id);
      // A manifest's records are keyed by the integration's host like an API
      // sync's, so it resolves the integration the same way (by id); it reads
      // staged files, never the provider, so it gets no key.
      if (!payload.replay) {
        const resolved = await resolveIntegration(source);
        host = resolved?.record.host ?? null;
        secret = payload.manifest ? null : (resolved?.value ?? null);
      }
      if (payload.manifest && host === null) throw integrationDeleted(source);

      const { verified: known = {}, ...manifest } = payload.manifest ?? {};
      // Each upload is hashed once (a backend without checksums): the job
      // records what it verified, and its continuations inherit the record.
      const verified: Record<string, VerifiedUpload> = { ...known };
      const staged = async (uploadId: string, limit?: number) => {
        const blob = await stagedUpload(
          job.workspace_id,
          uploadId,
          limit,
          known[uploadId],
        );
        if (blob.etag !== null) {
          verified[uploadId] = { size_bytes: blob.sizeBytes, etag: blob.etag };
        }
        return {
          download_url: await uploads.downloadUrl(blob.key),
          size_bytes: blob.sizeBytes,
        };
      };

      const manifestClaim = payload.manifest
        ? {
            ...manifest,
            ...(await staged(payload.manifest.upload_id, MANIFEST_LIMIT)),
            files: await Promise.all(
              payload.manifest.files.map(async (file) => ({
                ...file,
                ...(await staged(file.upload_id)),
              })),
            ),
          }
        : null;
      if (
        payload.manifest &&
        JSON.stringify(verified) !== JSON.stringify(known)
      ) {
        await store.imports.update(job.id, {
          source: {
            ...job.source,
            manifest: { ...payload.manifest, verified },
          },
        });
      }

      return {
        kind: "provider",
        source_id: source.id,
        provider: source.provider,
        host,
        secret,
        project: source.project,
        project_scope: source.integration_id ?? source.workspace_id,
        filters: source.filters,
        sample_rate: source.sample_rate,
        max_records: syncBudget(source, clock.now()),
        watermark: payload.full ? null : source.watermark,
        ...(payload.full ? { merge_watermark: source.watermark } : {}),
        full: payload.full,
        from: payload.from ?? null,
        to: payload.to ?? null,
        replay: payload.replay ?? false,
        ...(manifestClaim ? { manifest: manifestClaim } : {}),
        // The latest readable version: a write committed since the claim
        // query leased this job (or any unfolded one) is after the pin, which
        // the commit rebases over, so the worker never waits on a fold.
        dataset_version: dataset.ready_version,
        reconciliation_seconds: reconciliationSeconds(source),
      };
    },

    defersVersion: async (job, records) => {
      const payload = syncPayloadOf(job);
      if (payload.scheduled !== true || payload.full) return false;
      const source = await store.sources.lock(
        job.workspace_id,
        payload.source_id,
      );
      if (!source || source.version_interval <= 0) return false;
      // The first version, and enough waiting records, commit at once.
      if (source.last_version_at === null) return false;
      const max = settings.sourceVersionMaxRecords;
      if (source.pending_records + records >= max) return false;

      return (
        clock.now().getTime() - Date.parse(source.last_version_at) <
        source.version_interval * 1000
      );
    },

    commitVersion: async (job, pinned, staged) => {
      const dataset = await store.datasets.getById(
        job.workspace_id,
        job.dataset_id,
      );
      if (!dataset || dataset.version <= pinned) {
        return { version: pinned, overlap: false, busy: false };
      }
      const between = await store.datasets.partsOf(
        dataset.id,
        dataset.version,
        pinned,
      );
      const overlap = await overlaps(staged, between);

      return overlap === false
        ? { version: dataset.version, overlap: false, busy: false }
        : {
            version: pinned,
            overlap: overlap === true,
            busy: overlap === null,
          };
    },

    completeSync: async (job, { watermark, traces, sync }, outcome) => {
      const payload = syncPayloadOf(job);
      const source = await store.sources.lock(
        job.workspace_id,
        payload.source_id,
      );
      if (!source || source.sync_job_id !== job.id) return;
      const now = clock.now();
      const updated = await store.sources.update(source.id, {
        last_synced_at: now.toISOString(),
        ...(watermark !== undefined && watermark !== null ? { watermark } : {}),
        records_today: recordsToday(source, now) + (traces ?? 0),
        records_day: utcDay(now),
        ...(outcome.deferred
          ? { pending_records: source.pending_records + outcome.records }
          : outcome.versioned
            ? { pending_records: 0, last_version_at: now.toISOString() }
            : {}),
        last_error: null,
        last_error_at: null,
        consecutive_failures: 0,
        // A backed-off schedule returns to its own pace.
        ...(source.consecutive_failures > 0 && source.status === "active"
          ? { next_sync_at: nextScheduledSync(source.schedule, now, 0) }
          : {}),
      });
      // A bounded batch stopped early: continue it now rather than at the next
      // scheduled sync, or a busy project falls further behind every interval.
      // A capped batch waits for a raised cap or the next UTC day instead.
      // One successor only (the source's lock is held throughout): a pending
      // full sync waits for the end of the chain, unless the continuation
      // already became that full sync.
      const continued =
        updated?.status === "active" &&
        sync?.has_more === true &&
        sync.capped_rows === 0 &&
        (await store
          .transaction(() =>
            enqueue(updated, payload.full, true, payload.scheduled === true, {
              ...(payload.from && payload.to
                ? { from: payload.from, to: payload.to }
                : {}),
              ...(payload.replay ? { replay: true } : {}),
              ...(payload.manifest ? { manifest: payload.manifest } : {}),
            }),
          )
          .then(() => true)
          .catch((error: unknown) => {
            log("warn", "source sync continuation not queued", {
              source_id: source.id,
              workspace_id: source.workspace_id,
              error,
            });
            return false;
          }));
      if (!continued) await enqueuePendingFull(updated);
    },

    failSync: async (job, reason) => {
      const payload = syncPayloadOf(job);
      await store.transaction(async () => {
        const source = await store.sources.lock(
          job.workspace_id,
          payload.source_id,
        );
        if (!source || source.sync_job_id !== job.id) return;
        const now = clock.now();
        if (
          reason === "integrations_unavailable" ||
          (reason !== undefined && MANIFEST_FAILURES.has(reason))
        ) {
          // The main API was down, a staged manifest can't be read, or the
          // dataset was busy: not the source's fault, not counted (no
          // back-off, no pause). A busy full sync stays the source's next.
          const updated = await store.sources.update(source.id, {
            last_error: (
              job.error ??
              (reason === "source_dataset_busy"
                ? busyError(payload)
                : UNCOUNTED_FALLBACK[reason]) ??
              "The sync failed."
            ).slice(0, MAX_ERROR_LENGTH),
            last_error_at: now.toISOString(),
            ...(reason === "source_dataset_busy" && payload.full
              ? { pending_full: true }
              : {}),
          });
          if (reason !== "source_dataset_busy") {
            await enqueuePendingFull(updated ?? source);
          }
          return;
        }
        if (reason === "source_provider_removed") {
          await pauseRemoved(source, removedReason(source) ?? job.error ?? "");
          return;
        }
        if (reason === "integration_deleted") {
          await commitWaiting(source);
          const name = source.integration_name ?? source.integration_id;
          await store.sources.update(source.id, {
            consecutive_failures: source.consecutive_failures + 1,
            last_error: `Integration '${name}' was deleted.`,
            last_error_at: now.toISOString(),
            status: "paused",
            paused_reason: `Integration deleted: '${name}' no longer exists. Remove this source and add it again with another integration.`,
            next_sync_at: null,
            pending_full: false,
          });
          return;
        }
        const failures = source.consecutive_failures + 1;
        const paused = failures >= PAUSE_AFTER_FAILURES;
        if (paused) await commitWaiting(source);
        const updated = await store.sources.update(source.id, {
          consecutive_failures: failures,
          // Worker errors are redacted (provider keys never reach them).
          last_error: (job.error ?? "The sync failed.").slice(
            0,
            MAX_ERROR_LENGTH,
          ),
          last_error_at: now.toISOString(),
          ...(paused
            ? {
                status: "paused" as const,
                paused_reason: `${failures} syncs in a row failed. Fix the cause (often the provider key: rotating it with 'grad integrations update ${source.integration_name ?? "NAME"}' resumes the source), or run 'grad sources sync ${source.id}' to resume it.`,
                next_sync_at: null,
                pending_full: false,
              }
            : {
                next_sync_at: nextScheduledSync(source.schedule, now, failures),
              }),
        });
        await enqueuePendingFull(updated);
      });
    },

    pullTracesFor: async (principal, jobId, { worker_id, attempt, cursor }) => {
      if (!deps.traces) throw sourceUnavailable();
      const job = leased(principal, jobId, await store.imports.getById(jobId), {
        worker_id,
        attempt,
      });
      const payload = isSyncPayload(job.source) ? job.source : null;
      if (payload?.provider !== "gradiated") {
        throw invalid(
          "source_page_unavailable",
          `Job '${job.id}' is not a gradiated source sync.`,
        );
      }
      const source = await store.sources.getById(payload.source_id);
      if (!source) throw notFound("source", payload.source_id);

      return deps.traces.pull({
        // Always the job's workspace: never anything the worker sends.
        workspaceId: job.workspace_id,
        filter: cloudFilters(source.filters),
        cursor,
        limit: 500,
      });
    },
    readRecordsFor: async (principal, jobId, input) => {
      const job = leased(
        principal,
        jobId,
        await store.imports.getById(jobId),
        input,
      );
      const source = syncPayloadOf(job);
      const current = await store.sources.getById(source.source_id);
      if (!current || current.sync_job_id !== job.id) {
        throw conflict(
          "source_removed",
          "The source no longer owns this sync.",
        );
      }
      // Records a legacy scheduled sync left waiting (version_interval) are
      // published now, after this sync pinned its version: it repins, or it
      // couldn't see their ids and would stage the same traces again (or its
      // snapshot would land before an older score part that undoes it). The
      // parts themselves decide: score-only ones add no pending_records.
      if (await store.datasets.hasSettled(current.id)) {
        const published = await store.transaction(async () => {
          const locked = await store.sources.lock(
            job.workspace_id,
            source.source_id,
          );
          return locked?.sync_job_id === job.id && commitWaiting(locked);
        });
        if (published) {
          throw conflict(
            "source_dataset_version_changed",
            "Records waiting for this source's next version were published. Retry against the latest dataset version.",
          );
        }
      }
      const dataset = await store.datasets.getById(
        job.workspace_id,
        job.dataset_id,
      );
      if (!dataset || dataset.version < input.version) {
        throw conflict(
          "source_dataset_version_changed",
          "Retry against the latest dataset version.",
        );
      }
      // Writes after the pinned version don't stop the sync: it reads the
      // pinned version, and its commit rebases over writes to other ids.
      const pinned =
        dataset.version === input.version
          ? null
          : await store.datasets.getVersion(job.dataset_id, input.version);
      if (pinned && pinned.state !== "ready") {
        throw conflict(
          "source_dataset_version_changed",
          "Retry against the latest dataset version.",
        );
      }
      if (!pinned && dataset.ready_version !== dataset.version) {
        await requestFold?.(dataset);
        throw unavailable(
          "source_dataset_pending",
          "Wait for the latest dataset version to become readable.",
        );
      }
      if (
        input.replay_version !== undefined &&
        (!source.replay ||
          input.ids.length > 0 ||
          input.metadata_only ||
          input.replay_version > input.version)
      ) {
        throw invalid(
          "invalid_replay_version",
          "Choose a pinned version for replay discovery only.",
        );
      }
      const requested = input.replay_version ?? input.version;
      const version = await store.datasets.getVersion(
        job.dataset_id,
        requested,
      );
      if (!version) throw notFound("dataset_version", String(requested));
      const plan = versionPlan(version);
      if (input.replay_version === undefined) {
        const rows = await reader.byIds(plan, input.ids, {
          metadataOnly: input.metadata_only,
        });
        return { records: rows.map((row) => rowToRecord(row)), cursor: null };
      }

      const Cursor = z.object({
        bucket: z
          .number()
          .int()
          .min(0)
          .max(2 ** plan.bits),
        phase: z.union([z.literal(0), z.literal(1)]),
        file: z.number().int().min(0),
        row: z.number().int().min(0),
      });
      let start = START;
      if (input.cursor !== null) {
        try {
          start = Cursor.parse(JSON.parse(input.cursor));
        } catch {
          throw invalid(
            "invalid_replay_cursor",
            "Retry mapping replay from its first page.",
          );
        }
      }
      const records: Record<string, unknown>[] = [];
      for await (const { row, next } of reader.rows(plan, start, {
        includeHidden: true,
      })) {
        records.push(rowToRecord(row));
        if (records.length === 64)
          return { records, cursor: JSON.stringify(next) };
      }
      return { records, cursor: null };
    },
  };
};
