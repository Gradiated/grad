import { z } from "@hono/zod-openapi";

import { BENCHMARK_NAMES } from "../benchmarks.js";
import { IntegrationRefSchema } from "./integrations.js";
import {
  SourceSyncInvocationSchema,
  SourceSyncStatsSchema,
} from "./source-sync.js";
import {
  ChatMessageSchema,
  IsoTimestampSchema,
  ModelIdSchema,
  NextCursorSchema,
  nullable,
  ReasoningEffortSchema,
  Sha256HexSchema,
  SlugSchema,
} from "./common.js";

const TextOrMessagesSchema = z.union([z.string(), z.array(ChatMessageSchema)]);

export const TRAJECTORY_ROLES = [
  "chosen",
  "rejected",
  "anchor",
  "positive",
  "negative",
  "desirable",
  "undesirable",
  "rollout",
] as const;

export const TrajectoryInputSchema = z
  .looseObject({
    messages: z.array(ChatMessageSchema).optional(),
    tools: z.array(z.record(z.string(), z.unknown())).optional(),
    media: z.array(z.record(z.string(), z.unknown())).optional(),
    features: z.record(z.string(), z.unknown()).optional(),
    payload: z.unknown().optional(),
  })
  .openapi("TrajectoryInput");

export const TrajectoryOutputSchema = z
  .looseObject({
    turns: z.array(ChatMessageSchema).optional(),
    payload: z.unknown().optional(),
  })
  .openapi("TrajectoryOutput");

/**
 * One dataset record. Plain chat records (`messages`), preference pairs
 * (`prompt`/`chosen`/`rejected`), retrieval triples (`query`/`positive`/
 * `negatives`), decision records (`state`/`questions`/`expected_output`) and
 * `grad.trajectory/1` objects (`schema`/`input`/`output`/`role`) all validate.
 * Unknown top-level keys are rejected rather than silently dropped; put custom
 * fields under `metadata`.
 */
export const DatasetRecordSchema = z
  .strictObject({
    schema: z.literal("grad.trajectory/1").optional(),
    id: z.string().min(1).max(160).optional(),
    session_id: z.string().min(1).max(160).nullable().optional(),
    group_id: z.string().min(1).max(160).nullable().optional(),
    role: z.enum(TRAJECTORY_ROLES).nullable().optional(),
    source: z.string().max(80).nullable().optional(),
    timestamp: z.string().max(64).nullable().optional(),
    messages: z.array(ChatMessageSchema).optional(),
    tools: z.array(z.record(z.string(), z.unknown())).optional(),
    input: TrajectoryInputSchema.optional(),
    output: nullable(TrajectoryOutputSchema).optional(),
    prompt: TextOrMessagesSchema.optional(),
    completion: TextOrMessagesSchema.optional(),
    chosen: TextOrMessagesSchema.optional(),
    rejected: TextOrMessagesSchema.optional(),
    query: z.string().optional(),
    positive: z.string().optional(),
    negatives: z.array(z.string()).optional(),
    state: z.unknown().optional(),
    questions: z.record(z.string(), z.unknown()).optional(),
    expected_output: z.unknown().optional(),
    scores: z
      .record(
        z.string(),
        z.preprocess(
          (value) => (typeof value === "boolean" ? Number(value) : value),
          z.number(),
        ),
      )
      .optional()
      .openapi({
        description:
          "Named scores, numbers (routers and reward models read them in [0, 1], or rescale them with recipe.score_range). Booleans are stored as 1 and 0.",
      }),
    metrics: z.record(z.string(), z.number()).optional(),
    metadata: z.record(z.string(), z.unknown()).optional(),
    raw: z.record(z.string(), z.unknown()).optional().openapi({
      description:
        "Versioned provider objects and mapping provenance. Omitted from record listings and exports unless include_raw is requested.",
    }),
  })
  .openapi("DatasetRecord");

export type DatasetRecord = z.infer<typeof DatasetRecordSchema>;

export const DatasetSchema = z
  .object({
    id: z
      .string()
      .min(1)
      .openapi({ description: "Dataset id (`ds_` and 24 hex characters)." }),
    workspace_id: z.string().min(1),
    name: SlugSchema.openapi({
      description: "Dataset name, unique in the workspace.",
    }),
    version: z.number().int().min(0).openapi({
      description:
        "Current version. Every push, import, score or sync that changes records adds one; runs and evals pin a version.",
    }),
    ready_version: z.number().int().min(0).openapi({
      description:
        "The latest readable version. A new version is pending until the dataset's fold job merges it (seconds for a small dataset, a few minutes for a large or constantly syncing one); reads, runs and evals use ready versions.",
    }),
    record_count: z.number().int().min(0).openapi({
      description:
        "Records in the current version after merging: score updates fold into their records, and a full source sync restarts the count. Exact once the version is ready for a dataset without a base; for a dataset with one, exact at each major fold and otherwise an upper bound (a record re-sent since then counts twice).",
    }),
    metadata: z
      .record(z.string(), z.unknown())
      .openapi({ description: "Free-form metadata you set at creation." }),
    created_at: IsoTimestampSchema,
    updated_at: IsoTimestampSchema,
    console_url: nullable(z.string()).optional().openapi({
      description:
        "Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise.",
    }),
  })
  .openapi("Dataset");

export type Dataset = z.infer<typeof DatasetSchema>;

export const DatasetVersionSummarySchema = z
  .object({
    version: z.number().int().min(0),
    state: z.enum(["pending", "ready", "superseded"]),
    created_at: IsoTimestampSchema,
    ready_at: nullable(IsoTimestampSchema),
    record_count: nullable(z.number().int().min(0)).openapi({
      description:
        "Total after folding, or null when the version never folded.",
    }),
    record_count_exact: z.boolean(),
    kind: z.enum([
      "created",
      "push",
      "import",
      "sync",
      "score",
      "filter",
      "unknown",
    ]),
    job_id: nullable(z.string()).openapi({
      description:
        "The import, sync or filter job that wrote the version, or null.",
    }),
    eval_id: nullable(z.string()).openapi({
      description: "The eval whose scores wrote the version, or null.",
    }),
    provider: nullable(z.string()),
    counts: nullable(
      z.object({
        new_rows: z.number().int().min(0).optional(),
        updated_rows: z.number().int().min(0).optional(),
        written_rows: z.number().int().min(0).optional(),
      }),
    ),
  })
  .openapi("DatasetVersionSummary");

export type DatasetVersionSummary = z.infer<typeof DatasetVersionSummarySchema>;

export const CreateDatasetRequestSchema = z
  .strictObject({
    name: SlugSchema.openapi({
      description:
        "Dataset name: lowercase letters, digits, `.`, `_` and `-`, unique in the workspace.",
    }),
    metadata: z
      .record(z.string(), z.unknown())
      .optional()
      .openapi({ description: "Free-form metadata stored on the dataset." }),
  })
  .openapi("CreateDatasetRequest");

export const MAX_PUSH_RECORDS = 50_000;
/** Max records accepted in one synchronous staged-upload push. */
export const MAX_STAGED_PUSH_RECORDS = 200_000;
/** Max staged upload size (compressed or raw) accepted by synchronous push. */
export const MAX_STAGED_PUSH_BYTES = 128 * 1024 * 1024;
/** Max uncompressed JSONL size accepted by synchronous staged push. */
export const MAX_STAGED_PUSH_UNCOMPRESSED_BYTES = 256 * 1024 * 1024;

export const PushDatasetFormatSchema = z
  .enum(["jsonl", "jsonl.gz"])
  .openapi("PushDatasetFormat", {
    description:
      "Format of a staged upload (`jsonl` or `jsonl.gz`). When omitted, gzip magic bytes are auto-detected.",
  });

export type PushDatasetFormat = z.infer<typeof PushDatasetFormatSchema>;

export const PushDatasetRequestSchema = z
  .strictObject({
    records: z
      .array(DatasetRecordSchema)
      .min(1)
      .max(MAX_PUSH_RECORDS)
      .optional()
      .openapi({
        description:
          "Records to append inline; together they become the next dataset version. Mutually exclusive with `upload_id`.",
      }),
    upload_id: Sha256HexSchema.optional().openapi({
      description:
        'Staged JSONL or gzipped JSONL uploaded via `POST /v1/uploads` (`purpose: "dataset_import"`). Commits all records atomically as one dataset version; mutually exclusive with `records`.',
    }),
    format: PushDatasetFormatSchema.optional().openapi({
      description:
        "Format of the staged upload (`jsonl` or `jsonl.gz`); only valid with `upload_id`. Defaults to auto-detection via gzip magic bytes.",
    }),
    metadata: z
      .record(z.string(), z.unknown())
      .optional()
      .openapi({ description: "Keys merged into the dataset's metadata." }),
  })
  .superRefine((v, ctx) => {
    const hasRecords = v.records !== undefined;
    const hasUpload = v.upload_id !== undefined;
    if (hasRecords === hasUpload) {
      ctx.addIssue({
        code: "custom",
        message: "Provide exactly one of 'records' or 'upload_id'.",
      });
    }
    if (v.format !== undefined && !hasUpload) {
      ctx.addIssue({
        code: "custom",
        path: ["format"],
        message: "'format' is only valid when 'upload_id' is provided.",
      });
    }
  })
  .openapi("PushDatasetRequest");

export const DatasetRecordsPageSchema = z
  .object({
    dataset: SlugSchema,
    version: z.number().int().min(0),
    total: z.number().int().min(0),
    data: z.array(DatasetRecordSchema),
    next_cursor: NextCursorSchema,
  })
  .openapi("DatasetRecordsPage");

export const RenderDatasetRequestSchema = z
  .strictObject({
    model: ModelIdSchema.default("qwen/qwen3.5-9b"),
    train_on: z.enum(["last", "all_assistant"]).default("last"),
    thinking: z.enum(["auto", "on", "off"]).default("auto"),
    preserve_thinking: z.boolean().default(false),
    reasoning_effort: ReasoningEffortSchema.optional(),
    limit: z.number().int().min(1).max(20).default(3),
  })
  .openapi("RenderDatasetRequest");

export type RenderDatasetRequest = z.infer<typeof RenderDatasetRequestSchema>;

export const RenderedSpanSchema = z.object({
  text: z.string(),
  trained: z.boolean(),
  tokens: z.number().int().min(0),
});

export const RenderedExampleSchema = z.object({
  record_id: z.string(),
  template_revision: z.string(),
  total_tokens: z.number().int().min(0),
  trained_tokens: z.number().int().min(0),
  trained_fraction: z.number().min(0).max(1),
  spans: z.array(RenderedSpanSchema),
});

export const RenderDatasetResponseSchema = z
  .object({
    dataset: SlugSchema,
    model: z.string(),
    template_revision: z.string(),
    token_counts: z.literal("estimated").openapi({
      description:
        "Token counts (total, trained and per span) are estimates (about 4 characters per token); the trainer tokenizes with the model's pinned tokenizer, and the run's metrics report the exact tokens.",
    }),
    examples: z.array(RenderedExampleSchema),
  })
  .openapi("RenderDatasetResponse");

export type RenderDatasetResponse = z.infer<typeof RenderDatasetResponseSchema>;

// --- Uploads ---------------------------------------------------------------

export const MAX_UPLOAD_BYTES = 5 * 1024 * 1024 * 1024;

export const UploadTicketSchema = z
  .object({
    upload_id: z.string().min(1).openapi({
      description:
        "The file's sha256: uploads are content-addressed, so re-uploading the same bytes is harmless.",
    }),
    method: z.literal("PUT"),
    url: z.string().min(1).openapi({
      description:
        "Presigned S3 PUT URL; send exactly `headers` (they bind the length and sha256).",
    }),
    headers: z.record(z.string(), z.string()),
    expires_at: IsoTimestampSchema,
  })
  .openapi("UploadTicket");

export type UploadTicket = z.infer<typeof UploadTicketSchema>;

export const CreateUploadRequestSchema = z
  .strictObject({
    purpose: z
      .enum(["dataset_import", "artifact_import", "environment_bundle"])
      .openapi({
        description:
          "dataset_import (needs datasets:write), artifact_import (artifacts:write), or environment_bundle (runs:write).",
      }),
    filename: z.string().min(1).max(255),
    size_bytes: z.number().int().min(1).max(MAX_UPLOAD_BYTES),
    sha256: Sha256HexSchema,
  })
  .openapi("CreateUploadRequest");

// --- Imports ----------------------------------------------------------------

export const CONNECTOR_NAMES = [
  "auto",
  "grad_trajectories",
  "openai_chat",
  "gradiated",
  "otel",
  "langfuse",
  "posthog",
  "braintrust",
  "langsmith",
] as const;

/** A Hugging Face column name or dotted nested path (e.g. `data.question`): non-empty segments, no `..` or control chars. */
export const HfColumnPathSchema = z
  .string()
  .min(1)
  .max(128)
  .regex(
    /^[^\x00-\x1f\x7f.]+(?:\.[^\x00-\x1f\x7f.]+)*$/,
    "Expected a column name or dotted path with non-empty segments and no control characters.",
  )
  .refine(
    (v) => v.split(".").every((s) => s.trim().length > 0),
    "Column path segments must not be blank.",
  );

export const HfColumnMappingSchema = z
  .strictObject({
    messages: HfColumnPathSchema.optional(),
    system: HfColumnPathSchema.optional().openapi({
      description:
        "System prompt column; prepended to messages or combined with prompt/completion into messages.",
    }),
    prompt: HfColumnPathSchema.optional(),
    completion: HfColumnPathSchema.optional(),
    input: HfColumnPathSchema.optional().openapi({
      description:
        "Alpaca-style secondary input (appended to prompt when both are strings, or mapped to prompt/record input).",
    }),
    output: HfColumnPathSchema.optional().openapi({
      description:
        "Output column (mapped to completion unless completion is also set, or preserved as structured record output).",
    }),
    chosen: HfColumnPathSchema.optional(),
    rejected: HfColumnPathSchema.optional(),
    answer: HfColumnPathSchema.optional(),
    expected_output: HfColumnPathSchema.optional(),
    tools: HfColumnPathSchema.optional(),
    query: HfColumnPathSchema.optional(),
    positive: HfColumnPathSchema.optional(),
    negatives: HfColumnPathSchema.optional(),
    scores: HfColumnPathSchema.optional(),
    label: HfColumnPathSchema.optional().openapi({
      description:
        "Numeric or boolean label column mapped into scores.label when scores is not explicitly set.",
    }),
    id: HfColumnPathSchema.optional(),
    group_id: HfColumnPathSchema.optional(),
    session_id: HfColumnPathSchema.optional(),
  })
  .openapi("HfColumnMapping");

/** A Hugging Face Hub repo id ('owner/name'): never a path on the worker. */
export const HfRepoSchema = z
  .string()
  .min(1)
  .max(200)
  .regex(
    /^[A-Za-z0-9](?:[\w-]|\.(?!\.))*(\/[A-Za-z0-9](?:[\w-]|\.(?!\.))*)?$/,
    "Expected 'owner/name'.",
  );

/** A Hub revision: a branch, tag, commit or `refs/pr/<n>`; never `..` or URL syntax. */
export const HfRevisionSchema = z
  .string()
  .min(1)
  .max(128)
  .regex(
    /^(?!.*\.\.)[A-Za-z0-9][A-Za-z0-9._/-]*$/,
    "Expected a branch, tag or commit.",
  );

export const ImportSourceSchema = z
  .discriminatedUnion("kind", [
    z.strictObject({
      kind: z.literal("upload"),
      upload_id: z.string().min(1).max(160),
      format: z.enum(["auto", "jsonl", "json", "parquet"]).default("auto"),
    }),
    z.strictObject({
      kind: z.literal("hf"),
      repo: HfRepoSchema,
      split: z.string().min(1).max(64).default("train"),
      config: z.string().min(1).max(128).optional(),
      revision: HfRevisionSchema.optional(),
      columns: HfColumnMappingSchema.default({}),
      metadata_columns: z
        .record(z.string().min(1).max(128), HfColumnPathSchema)
        .optional()
        .openapi({
          description:
            "Map of metadata key to Hugging Face column name (or dotted nested path) to preserve in each record's `metadata` object.",
        }),
      keep_extra_metadata: z.boolean().optional().openapi({
        description:
          "Preserve all unmapped Hugging Face columns in each record's `metadata` object.",
      }),
      limit: z.number().int().min(1).max(10_000_000).optional(),
      integration: IntegrationRefSchema.optional().openapi({
        description:
          "A huggingface integration whose token reads gated or private datasets. Default: the workspace's only huggingface integration; with none, public access.",
      }),
    }),
    z.strictObject({
      kind: z.literal("benchmark"),
      benchmark: z.enum(BENCHMARK_NAMES).openapi({
        description:
          "A built-in benchmark, imported from Hugging Face at a pinned revision with fixed prompts; evals on the dataset default to its answer check.",
      }),
      limit: z.number().int().min(1).max(10_000_000).optional().openapi({
        description: "Import the first N problems (the same ones every time).",
      }),
    }),
  ])
  .openapi("ImportSource");

export const CreateImportRequestSchema = z
  .strictObject({
    source: ImportSourceSchema,
    connector: z.enum(CONNECTOR_NAMES).default("auto"),
  })
  .openapi("CreateImportRequest");

export const ImportStatusSchema = z
  .enum(["queued", "running", "completed", "failed"])
  .openapi("ImportStatus");

export type ImportStatus = z.infer<typeof ImportStatusSchema>;

export const ImportJobSchema = z
  .object({
    id: z.string().min(1).openapi({
      description: "Import job id (`imp_` and 24 hex characters).",
    }),
    workspace_id: z.string().min(1),
    dataset: SlugSchema.openapi({
      description: "The dataset the records go into.",
    }),
    status: ImportStatusSchema,
    source: z.record(z.string(), z.unknown()).openapi({
      description:
        "Where the records come from: an upload, a Hugging Face dataset, a benchmark, or a source sync.",
    }),
    connector: z.enum(CONNECTOR_NAMES).openapi({
      description:
        "The parser requested for the records (`auto` detects it from the file).",
    }),
    attempt: z
      .number()
      .int()
      .min(0)
      .openapi({ description: "Attempts started so far." }),
    imported_count: z.number().int().min(0).openapi({
      description:
        "Records this import added to the dataset (score updates for existing records add none).",
    }),
    sync: SourceSyncStatsSchema.optional(),
    sync_request: SourceSyncInvocationSchema.optional(),
    dropped_count: z.number().int().min(0).openapi({
      description: "Rows that couldn't be imported; `drop_reasons` says why.",
    }),
    detected_scores: z
      .array(z.string())
      .openapi({ description: "Score names found on the imported records." }),
    drop_reasons: z.array(z.string()).openapi({
      description:
        "Why rows were dropped, one line per row (`line 12: invalid JSON`), capped at 100 entries. A JSONL record (one line) over 256 MiB is dropped.",
    }),
    dataset_version: z.number().int().min(0).nullable().openapi({
      description: "The dataset version this import produced; null until then.",
    }),
    error: z
      .string()
      .nullable()
      .openapi({ description: "Why the import failed; null otherwise." }),
    created_at: IsoTimestampSchema,
    updated_at: IsoTimestampSchema,
  })
  .openapi("ImportJob");

export type ImportJob = z.infer<typeof ImportJobSchema>;

// --- Filtered views ---------------------------------------------------------

export const MAX_FILTER_IDS = 200_000;

const TimeBoundSchema = z.union([IsoTimestampSchema, z.iso.date()]);

export const DatasetFilterSchema = z
  .strictObject({
    scores: z
      .record(
        z.string().min(1).max(128),
        z.union([z.string().min(1).max(64), z.number()]),
      )
      .optional()
      .openapi({
        description:
          'Conditions on stored scores, `{name: "<op><number>"}` with op one of >=, <=, >, <, ==, != (a bare number means ==). A record without the score does not match.',
        example: { resolved: ">=0.8" },
      }),
    metadata: z
      .record(
        z.string().min(1).max(128),
        z.union([z.string(), z.number(), z.boolean()]),
      )
      .optional()
      .openapi({ description: "Exact matches on `metadata` fields." }),
    created_after: TimeBoundSchema.optional().openapi({
      description:
        "Records whose `timestamp` is at or after this time (a timestamp with offset, or a UTC date `YYYY-MM-DD`).",
    }),
    created_before: TimeBoundSchema.optional().openapi({
      description: "Records whose `timestamp` is before this time.",
    }),
    ids: z
      .array(z.string().min(1).max(160))
      .max(MAX_FILTER_IDS)
      .optional()
      .openapi({
        description:
          "Keep only these record ids (what the SDKs send for a filter function they ran locally).",
      }),
    sample: z
      .strictObject({
        size: z.number().int().min(1).max(100_000_000),
        seed: z.number().int().min(0).max(2_147_483_647).default(0),
      })
      .optional()
      .openapi({
        description:
          "Keep a deterministic random sample of `size` of the matching records (the same `seed` always picks the same ones).",
      }),
  })
  .openapi("DatasetFilter");

export type DatasetFilter = z.infer<typeof DatasetFilterSchema>;

export const FilterDatasetRequestSchema = DatasetFilterSchema.extend({
  version: z.number().int().min(1).optional().openapi({
    description: "Source version to filter (default: the current version).",
  }),
  name: SlugSchema.optional().openapi({
    description:
      "Name of the view. Default: `<dataset>-f-<hash of source, version and filter>`, so the same filter returns the same view.",
  }),
}).openapi("FilterDatasetRequest");

export type FilterDatasetRequest = z.infer<typeof FilterDatasetRequestSchema>;

// --- Exports ----------------------------------------------------------------

export const ExportFormatSchema = z
  .enum(["jsonl", "parquet"])
  .openapi("DatasetExportFormat", {
    description:
      "jsonl: gzip-compressed JSON Lines, one record per line as `GET /records` returns it. parquet: the grad.dataset/2 columns (docs/DATASET_STORAGE.md) without `seq` and `kind`.",
  });

export const CreateExportRequestSchema = z
  .strictObject({
    version: z.number().int().min(0).optional().openapi({
      description: "Version to export (default: the latest ready version).",
    }),
    format: ExportFormatSchema.default("jsonl"),
    include_raw: z.boolean().optional().openapi({
      description: "Include the original provider objects when present.",
    }),
  })
  .openapi("CreateDatasetExportRequest");

export const DatasetExportSchema = z
  .object({
    id: z.string().min(1),
    dataset: SlugSchema,
    version: z.number().int().min(0),
    format: ExportFormatSchema,
    include_raw: z.boolean().optional(),
    status: z.enum(["queued", "running", "completed", "failed", "cancelled"]),
    files: z
      .array(
        z.object({
          url: z.string().min(1).openapi({
            description: "Presigned download URL (valid for an hour).",
          }),
          bytes: z.number().int().min(0),
          rows: z.number().int().min(0),
        }),
      )
      .openapi({ description: "Set once completed, in record order." }),
    error: nullable(z.string()),
    created_at: IsoTimestampSchema,
    finished_at: nullable(IsoTimestampSchema),
  })
  .openapi("DatasetExport");

export type DatasetExport = z.infer<typeof DatasetExportSchema>;
