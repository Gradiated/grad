import { z } from "@hono/zod-openapi";

import { IsoTimestampSchema } from "./common.js";

const Count = z.number().int().min(0);

export const SourceSyncStatsSchema = z
  .object({
    fetched_traces: Count,
    fetched_scores: Count,
    new_rows: Count,
    updated_rows: Count,
    filtered_rows: Count,
    deferred_rows: Count,
    sampled_out_rows: Count,
    capped_rows: Count,
    error_count: Count,
    from: IsoTimestampSchema.nullable(),
    to: IsoTimestampSchema.nullable(),
    reconciled_from: IsoTimestampSchema.nullable(),
    has_more: z.boolean(),
  })
  .openapi("SourceSyncStats");

/** What a worker reports: the counts and its checkpoint (internal, never returned). */
export const WorkerSourceSyncStatsSchema = SourceSyncStatsSchema.extend({
  checkpoint: z.record(z.string(), z.unknown()).optional(),
}).openapi("WorkerSourceSyncStats");

export const SourceSyncInvocationSchema = z
  .object({
    disposition: z.enum(["queued", "active", "reused"]),
    retry_after_seconds: z.number().int().positive().nullable(),
  })
  .openapi("SourceSyncInvocation");
