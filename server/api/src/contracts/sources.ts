import { z } from "@hono/zod-openapi";

import {
  IsoTimestampSchema,
  nullable,
  Sha256HexSchema,
  SlugSchema,
} from "./common.js";
import { IntegrationRefSchema, type RemovedProvider } from "./integrations.js";
import { SourceSyncStatsSchema } from "./source-sync.js";

// --- Sources ------------------------------------------------------------------

/** Providers with a fetcher in `grad_trainer/providers`. */
export const SOURCE_PROVIDERS = [
  "langfuse",
  "langsmith",
  "braintrust",
  "posthog",
  "gradiated",
] as const;

export type SourceProviderKind = (typeof SOURCE_PROVIDERS)[number];

/** A provider as a stored source may hold it. */
export type StoredSourceProvider = SourceProviderKind | RemovedProvider;

/** Filter keys every provider accepts (grad_trainer/providers/filters.py). */
export const COMMON_SOURCE_FILTERS = [
  "tags",
  "environment",
  "model",
  "version",
  "release",
  "name",
  "user_id",
  "session_id",
  "metadata",
  "from",
  "to",
  "has_feedback",
  "min_score",
] as const;

/** Each provider's filter keys: `Provider.filter_keys` in the trainer. */
export const SOURCE_FILTER_KEYS: Record<SourceProviderKind, readonly string[]> =
  {
    langfuse: COMMON_SOURCE_FILTERS,
    langsmith: [...COMMON_SOURCE_FILTERS, "filter"],
    braintrust: COMMON_SOURCE_FILTERS,
    posthog: COMMON_SOURCE_FILTERS,
    gradiated: [...COMMON_SOURCE_FILTERS, "models", "tasks", "versions"],
  };

const FILTERS_DESCRIPTION =
  "Which traces to sync; a trace must match every key. Values are a string or a list (any of which matches) unless noted: `tags` (list: every tag), `environment`, `model`, `version`, `release`, `name` (trace name or route), `user_id`, `session_id`, `metadata` (`{key: value}`, each equal), `from`/`to` (ISO 8601: the trace started in [from, to)), `has_feedback` (true: a score or a correction) and `min_score` (a number every score must reach, or `{name: number}`). Score filters are judged on the merged dataset, so feedback that arrives later still counts. LangSmith also takes `filter` (a LangSmith filter expression, AND-ed); gradiated takes `models`, `tasks` and `versions`. Any other key is 422 source_filter_unsupported. The response holds the effective filters (single values as lists).";

export const SourceProviderSchema = z
  .strictObject({
    kind: z
      .string()
      .min(1)
      .max(40)
      .optional()
      .openapi({
        description: `One of ${SOURCE_PROVIDERS.join(", ")}; anything else is 422 source_provider_unsupported. Optional with \`integration\` (the integration's provider); one of the two is required.`,
        example: "langfuse",
      }),
    integration: IntegrationRefSchema.optional().openapi({
      description:
        "Name of the integration to read through (its host and credentials). Optional when the workspace has exactly one integration of this provider; with several, 422 integration_ambiguous lists them. Not used by 'gradiated'.",
    }),
    project: z.string().min(1).max(200).nullable().optional().openapi({
      description:
        "The provider project to read. Required for braintrust (project id or name) and posthog (numeric project id); optional elsewhere (LangSmith project).",
    }),
    filters: z
      .record(z.string(), z.unknown())
      .optional()
      .openapi({
        description: FILTERS_DESCRIPTION,
        example: { tags: ["prod"], environment: "production", min_score: 0.5 },
      }),
  })
  .openapi("SourceProvider");

const ScheduleSchema = z
  .string()
  .min(1)
  .max(120)
  .nullable()
  .optional()
  .openapi({
    description:
      "Five-field cron in UTC (`*/15 * * * *`); minute resolution, so it fires at most once a minute (a seconds field is rejected). Leave it out to sync only on request.",
  });

const SampleRateSchema = z.number().gt(0).max(1).openapi({
  description:
    "The share of traces to sync, chosen by a hash of the trace id: re-syncs keep the same sample, and a trace's feedback follows it. Default 1.",
  example: 0.1,
});

const RecordCapSchema = (period: string) =>
  z
    .number()
    .int()
    .min(1)
    .max(1_000_000_000)
    .nullable()
    .optional()
    .openapi({
      description: `At most this many new visible records ${period}. A capped batch stays at its current checkpoint and can continue on a later sync. Feedback on existing visible records does not count. Null: no cap.`,
    });

const VersionIntervalSchema = z
  .number()
  .int()
  .min(0)
  .max(7 * 86_400)
  .openapi({
    description:
      "Legacy scheduled-worker publish interval in seconds (default 900). Current source workers publish changes together with their checkpoint on every sync.",
    example: 900,
  });

export const CreateSourceRequestSchema = z
  .strictObject({
    provider: SourceProviderSchema,
    schedule: ScheduleSchema,
    sample_rate: SampleRateSchema.optional(),
    max_records_per_sync: RecordCapSchema("per sync"),
    max_records_per_day: RecordCapSchema("per UTC day"),
    version_interval: VersionIntervalSchema.optional(),
  })
  .openapi("CreateSourceRequest");

export const UpdateSourceRequestSchema = z
  .strictObject({
    filters: z
      .record(z.string(), z.unknown())
      .optional()
      .openapi({
        description: `Replaces the source's filters ({} clears them). ${FILTERS_DESCRIPTION}`,
      }),
    schedule: ScheduleSchema,
    sample_rate: SampleRateSchema.optional(),
    max_records_per_sync: RecordCapSchema("per sync"),
    max_records_per_day: RecordCapSchema("per UTC day"),
    version_interval: VersionIntervalSchema.optional(),
  })
  .openapi("UpdateSourceRequest", {
    description:
      "Fields left out keep their value. Changes apply from the next sync. A full rescan merges provider history with the new settings.",
  });

export const SourceSyncSchema = z
  .object({
    import_id: z.string().min(1),
    status: z.enum(["queued", "running", "completed", "failed"]),
    full: z.boolean(),
    dataset_version: z.number().int().min(0).nullable(),
    error: z.string().nullable(),
    created_at: IsoTimestampSchema,
    finished_at: IsoTimestampSchema.nullable(),
    sync: SourceSyncStatsSchema.optional(),
  })
  .openapi("SourceSync");

export const SourceSchema = z
  .object({
    id: z
      .string()
      .min(1)
      .openapi({ description: "Source id (`src_` and 24 hex characters)." }),
    workspace_id: z.string().min(1),
    dataset: SlugSchema.openapi({
      description: "The dataset the source syncs into (one per source).",
    }),
    provider: z.object({
      kind: z.enum(SOURCE_PROVIDERS),
      integration: z.string().nullable().openapi({
        description: "The integration it reads through (null for 'gradiated').",
      }),
      project: z.string().nullable(),
      filters: z.record(z.string(), z.unknown()).openapi({
        description:
          "The effective filters: validated, with single values as lists.",
      }),
    }),
    schedule: z.string().nullable().openapi({
      description:
        "Five-field UTC cron; null when the source syncs only on request.",
    }),
    sample_rate: z.number().openapi({
      description: "The share of traces synced (1: all).",
    }),
    max_records_per_sync: z.number().int().nullable().openapi({
      description: "At most this many new traces per sync; null for no cap.",
    }),
    max_records_per_day: z.number().int().nullable().openapi({
      description: "At most this many new traces per UTC day; null for no cap.",
    }),
    records_today: z.number().int().min(0).openapi({
      description:
        "New traces synced so far this UTC day (what max_records_per_day counts).",
    }),
    version_interval: z.number().int().min(0).openapi({
      description:
        "Legacy scheduled-worker publish interval in seconds. Current workers publish their changes on every sync.",
    }),
    pending_records: z.number().int().min(0).openapi({
      description:
        "Records scheduled syncs fetched that wait for the next dataset version.",
    }),
    next_sync_at: IsoTimestampSchema.nullable().openapi({
      description:
        "When the schedule fires next (null without a schedule or while paused). After a failed sync the schedule backs off: twice its interval per consecutive failure, at most an hour.",
    }),
    status: z.enum(["active", "paused"]).openapi({
      description:
        "`paused` after 10 consecutive failed syncs: the schedule stops firing. A manual sync, or rotating its integration's credentials, resumes it.",
    }),
    paused_reason: z.string().nullable().openapi({
      description: "Why the source is paused (null while active).",
    }),
    last_error: z.string().nullable().openapi({
      description:
        "The error of the last failed sync (provider keys redacted); cleared by a successful sync.",
    }),
    last_error_at: IsoTimestampSchema.nullable().openapi({
      description: "When the last sync failed; null if none has.",
    }),
    consecutive_failures: z.number().int().min(0).openapi({
      description: "Failed syncs since the last successful one.",
    }),
    pending_full: z.boolean().openapi({
      description:
        "A full sync was requested while another sync ran; it is queued as soon as that one ends.",
    }),
    last_synced_at: IsoTimestampSchema.nullable().openapi({
      description: "When the last successful sync finished.",
    }),
    reconciliation_seconds: z.number().int().min(0).optional().openapi({
      description:
        "How far back incremental syncs periodically reread time-ordered streams. Zero for providers with change cursors.",
    }),
    last_sync: nullable(SourceSyncSchema).openapi({
      description: "The most recent sync, running or finished.",
    }),
    created_at: IsoTimestampSchema,
    updated_at: IsoTimestampSchema,
  })
  .openapi("Source", {
    description:
      "An observability provider synced into one dataset. A source feeds exactly one dataset; a dataset can have several sources. Deleting the dataset deletes its sources; removing a source keeps the dataset.",
  });

export type Source = z.infer<typeof SourceSchema>;

const SourceManifestFileSchema = z
  .strictObject({
    key: z.string().min(1).max(1024),
    upload_id: Sha256HexSchema,
  })
  .openapi("SourceManifestFile");

export const SourceManifestSchema = z
  .strictObject({
    key: z
      .string()
      .min(1)
      .max(1024)
      .openapi({ description: "The original Langfuse manifest object key." }),
    upload_id: Sha256HexSchema,
    files: z.array(SourceManifestFileSchema).max(16).openapi({
      description:
        "Staged uploads of the manifest's nonempty enriched observation and score files, matched by exact object key.",
    }),
  })
  .openapi("SourceManifest");

export type SourceManifest = z.infer<typeof SourceManifestSchema>;

export const SyncSourceRequestSchema = z
  .strictObject({
    full: z.boolean().default(false).openapi({
      description:
        "Rescan the entire provider history using the same merge rules, applying the source's current filters and sample rate to every record it rereads. A record that no longer matches is hidden in the new version; a missing provider object does not remove a dataset record.",
    }),
    from: IsoTimestampSchema.optional().openapi({
      description:
        "Repair events with provider query timestamps at or after this time. Requires to; does not move the forward checkpoint.",
    }),
    to: IsoTimestampSchema.optional().openapi({
      description: "Exclusive end of a repair range. Requires from.",
    }),
    replay: z.boolean().optional().openapi({
      description:
        "Remap raw provider objects stored in the dataset without fetching them from the provider.",
    }),
    manifest: SourceManifestSchema.optional().openapi({
      description:
        "Import a completed Langfuse blob export. Stage its JSON manifest and data files through POST /v1/uploads with purpose dataset_import. Repeat the same manifest to continue a bounded batch.",
    }),
  })
  .openapi("SyncSourceRequest");
