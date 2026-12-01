import { z } from "@hono/zod-openapi";

import {
  ChatMessageSchema,
  IsoTimestampSchema,
  ModelIdSchema,
  nullable,
  SlugSchema,
} from "./common.js";
import { DatasetRecordSchema } from "./datasets.js";
import { RemoteEnvironmentOptionsSchema } from "./environments.js";

export const VALIDATOR_NAMES = [
  "json",
  "non_empty",
  "exact_match",
  "final_number",
  "choice",
  "math_equivalence",
  "ifeval",
] as const;

export const BINARY_RUBRIC_KINDS = ["regex", "validator"] as const;

export const MAX_REGEX_PATTERN_LENGTH = 256;

export const EvalRubricItemSchema = z
  .strictObject({
    name: z
      .string()
      .min(1)
      .max(80)
      .regex(/^[A-Za-z0-9_.:-]+$/),
    kind: z.enum(["regex", "validator", "code", "judge"]),
    weight: z.number().positive().default(1.0),
    pattern: z.string().max(MAX_REGEX_PATTERN_LENGTH).optional(),
    flags: z
      .string()
      .regex(/^[imsu]*$/)
      .max(4)
      .optional(),
    validator: z.enum(VALIDATOR_NAMES).optional(),
    model: ModelIdSchema.optional(),
    prompt: z.string().max(8000).optional(),
    runtime: z.literal("local").optional().openapi({
      description:
        "Code scorers always run in the SDK process (`local`); the eval waits in `awaiting_scores` until the SDK posts their scores.",
    }),
  })
  .superRefine((item, ctx) => {
    if (item.kind === "judge" && !item.model) {
      ctx.addIssue({
        code: "custom",
        path: ["model"],
        message: "Judge rubric items require an explicit 'model'.",
      });
    }
    if (item.kind === "validator" && !item.validator) {
      ctx.addIssue({
        code: "custom",
        path: ["validator"],
        message: `Validator rubric items require 'validator' (${VALIDATOR_NAMES.join(", ")}).`,
      });
    }
    if (item.kind === "regex") {
      if (!item.pattern) {
        ctx.addIssue({
          code: "custom",
          path: ["pattern"],
          message: "Regex rubric items require 'pattern'.",
        });
        return;
      }
      try {
        new RegExp(item.pattern, item.flags ?? "");
      } catch (err) {
        ctx.addIssue({
          code: "custom",
          path: ["pattern"],
          message: `Invalid regex pattern: ${err instanceof Error ? err.message : String(err)}`,
        });
      }
    }
  })
  .openapi("EvalRubricItem");

export type EvalRubricItem = z.infer<typeof EvalRubricItemSchema>;

export const EVAL_POLICY_LABEL_RE = /^[A-Za-z0-9_.:@/-]{1,200}$/;

export const EvalEnvConfigSchema = z
  .strictObject({
    name: z.string().min(1).max(200).openapi({
      description: "Display name of the client environment (`module:attr`).",
    }),
    max_turns: z.number().int().min(1).max(256).openapi({
      description: "Maximum agent turns per rollout.",
    }),
    fingerprint: z.string().min(1).max(128).optional().openapi({
      description:
        "Client-computed hash of tool schemas and optional environment version, checked when pairing against a baseline_eval.",
    }),
  })
  .openapi("EvalEnvConfig");

export type EvalEnvConfig = z.infer<typeof EvalEnvConfigSchema>;

export const EvalBaselineRefSchema = z
  .strictObject({
    id: z.string().min(1).max(128).openapi({
      description: "Completed eval id to pair per-task scores against.",
    }),
    model: z.string().min(1).max(200).openapi({
      description: "Model label inside `id` whose scores form the baseline.",
    }),
  })
  .openapi("EvalBaselineRef");

export type EvalBaselineRef = z.infer<typeof EvalBaselineRefSchema>;

export const EvalGateRuleSchema = z
  .enum(["significant", "delta"])
  .openapi("EvalGateRule", {
    description:
      "`significant` fails when the paired 95% CI upper bound is below `-max_drop`; `delta` fails when the point estimate is below `-max_drop`.",
  });

export type EvalGateRule = z.infer<typeof EvalGateRuleSchema>;

export const EvalGateInputSchema = z
  .strictObject({
    max_drop: z.number().min(0).max(1).default(0),
    rule: EvalGateRuleSchema.default("significant"),
  })
  .openapi("EvalGateInput");

export type EvalGateInput = z.infer<typeof EvalGateInputSchema>;

export const EvalGateResultSchema = z
  .object({
    max_drop: z.number().min(0).max(1),
    rule: EvalGateRuleSchema,
    passed: z.boolean().nullable(),
    regressed: z.array(z.string()),
    paired_tasks: z.number().int().min(0).nullable(),
    min_detectable_drop: z.number().nullable(),
  })
  .openapi("EvalGateResult");

export type EvalGateResult = z.infer<typeof EvalGateResultSchema>;

export const EvalTrajectorySchema = z
  .strictObject({
    messages: z.array(z.record(z.string(), z.unknown())),
    turns: z.number().int().min(0),
    finish_reason: z.string().min(1).max(64),
    policy: z.record(z.string(), z.unknown()).optional(),
    error: nullable(z.string().max(2000)).optional(),
  })
  .openapi("EvalTrajectory");

export type EvalTrajectory = z.infer<typeof EvalTrajectorySchema>;

export const PlanEvalRequestSchema = z
  .object({
    name: SlugSchema.default("eval-run"),
    models: z.array(z.string().min(1).max(200)).min(1).max(16).openapi({
      description:
        "The models to evaluate: catalog ids, artifacts (`name@version`), models your inference endpoint serves, or policy labels when `env` is set.",
    }),
    baseline: z.string().min(1).max(200).optional().openapi({
      description:
        "One of `models`; the summary reports every other model's difference from it. Mutually exclusive with `baseline_eval`.",
    }),
    baseline_eval: EvalBaselineRefSchema.optional(),
    gate: EvalGateInputSchema.optional(),
    env: EvalEnvConfigSchema.optional(),
    dataset: SlugSchema.optional().openapi({
      description:
        "The dataset whose records are the tasks. Mutually exclusive with `environment`.",
    }),
    dataset_version: z.number().int().min(1).optional().openapi({
      description:
        "The version to evaluate. Default: the current one, pinned when the eval is created.",
    }),
    environment: z.string().min(1).max(200).optional().openapi({
      description:
        "Registered environment (`env_...` id, `name@version`, or `name@latest`) for server-side remote sandbox execution. Mutually exclusive with `dataset`.",
    }),
    environment_options: RemoteEnvironmentOptionsSchema.optional(),
    rubric: z.array(EvalRubricItemSchema).min(1).max(32).optional().openapi({
      description:
        "Default: the dataset's own rubric (a benchmark's answer check), else a non_empty validator.",
    }),
    samples: z.number().int().min(1).max(32).default(1).openapi({
      description:
        "Answers per task and model; 3 or more for decisions you will act on.",
    }),
    temperature: z
      .number()
      .min(0)
      .max(2)
      .default(0.7)
      .openapi({ description: "Sampling temperature of the model calls." }),
    max_tokens: z
      .number()
      .int()
      .min(1)
      .max(32_768)
      .default(1024)
      .openapi({ description: "The most tokens each answer may have." }),
    limit: z
      .number()
      .int()
      .min(1)
      .max(100_000)
      .optional()
      .openapi({ description: "Evaluate only the first `limit` tasks." }),
    pass_threshold: z.number().min(0).max(1).nullable().default(null).openapi({
      description:
        "Defaults to 1.0 when every rubric item is binary (regex/validator) and 0.5 otherwise.",
    }),
  })
  .strict()
  .superRefine((req, ctx) => {
    const hasDataset = req.dataset !== undefined;
    const hasEnv = req.environment !== undefined;
    if (!hasDataset && !hasEnv) {
      ctx.addIssue({
        code: "custom",
        path: ["dataset"],
        message: "Specify either 'dataset' or 'environment'.",
      });
    }
    if (hasDataset && hasEnv) {
      ctx.addIssue({
        code: "custom",
        path: ["environment"],
        message: "Specify either 'dataset' or 'environment', not both.",
      });
    }
    if (hasEnv && req.env !== undefined) {
      ctx.addIssue({
        code: "custom",
        path: ["env"],
        message:
          "Specify either 'environment' (server-side remote environment) or 'env' (client-driven environment), not both.",
      });
    }
    if (!hasEnv && req.environment_options !== undefined) {
      ctx.addIssue({
        code: "custom",
        path: ["environment_options"],
        message: "'environment_options' requires 'environment'.",
      });
    }
  })
  .openapi("PlanEvalRequest");

export type PlanEvalRequest = z.infer<typeof PlanEvalRequestSchema>;

export const PlanEvalResponseSchema = z
  .object({
    task_source_kind: z.enum(["dataset", "environment"]),
    dataset_version: z.number().int().min(0),
    environment_id: nullable(z.string()).optional(),
    environment_ref: nullable(z.string()).optional(),
    estimated_tasks: z.number().int().min(0),
    estimated_model_calls: z.number().int().min(0),
    estimated_judge_calls: z.number().int().min(0),
    estimated_cost_usd: z.number().min(0),
    judge_models: z.array(z.string()),
    local_scorers: z.array(z.string()),
    pass_threshold: z.number().min(0).max(1),
    warnings: z.array(z.string()),
  })
  .openapi("PlanEvalResponse");

export type PlanEvalResponse = z.infer<typeof PlanEvalResponseSchema>;

export const EvalModelSummarySchema = z
  .object({
    model: z
      .string()
      .openapi({ description: "The model this summary is for." }),
    overall: z.number().openapi({
      description: "Mean task score (each task's score averages its samples).",
    }),
    ci_low: z.number().openapi({
      description:
        "Lower bound of the bootstrap 95% confidence interval on `overall`.",
    }),
    ci_high: z.number().openapi({
      description:
        "Upper bound of the bootstrap 95% confidence interval on `overall`.",
    }),
    pass_at_k: z.record(z.string(), z.number()).openapi({
      description:
        "Unbiased pass@k per k (`pass@1`, ...): the chance that one of k samples scores at least `pass_threshold`.",
    }),
    vs_baseline: z
      .object({
        delta: z.number(),
        ci_low: z.number(),
        ci_high: z.number(),
      })
      .nullable()
      .openapi({
        description:
          "The mean paired difference from the baseline over the tasks both answered, with a bootstrap 95% interval; null for the baseline itself or without one.",
      }),
    tasks: z
      .number()
      .int()
      .min(0)
      .openapi({ description: "Tasks this model answered." }),
    errors: z
      .number()
      .int()
      .min(0)
      .openapi({ description: "Model or judge calls that failed." }),
    tokens_per_task: z
      .number()
      .openapi({ description: "Mean tokens per task." }),
    cost_per_1k_tasks_usd: z.number().nullable().openapi({
      description:
        "Cost per 1,000 tasks in USD; null when the model has no price.",
    }),
  })
  .openapi("EvalModelSummary");

export type EvalModelSummary = z.infer<typeof EvalModelSummarySchema>;

export const EvalTaskOutcomeSchema = z
  .object({
    task_id: z.string(),
    model: z.string(),
    score: z.number(),
    passed: z.boolean(),
    sample_scores: z.array(z.number()),
    judge_model: z.string().nullable(),
    record: DatasetRecordSchema,
  })
  .openapi("EvalTaskOutcome");

export type EvalTaskOutcome = z.infer<typeof EvalTaskOutcomeSchema>;

export const EVAL_STATUSES = [
  "queued",
  "running",
  "awaiting_outputs",
  "awaiting_scores",
  "completed",
  "failed",
  "cancelled",
] as const;

export const EvalStatusSchema = z.enum(EVAL_STATUSES).openapi("EvalStatus");
export type EvalStatus = z.infer<typeof EvalStatusSchema>;

export const EvalModeSchema = z
  .enum(["eval", "score", "env", "remote_env"])
  .openapi("EvalMode", {
    description:
      "`eval` generates outputs from `models`; `score` (`dataset.score()`) grades each record's own output (model `record`) and writes the scores to the dataset's next version; `env` is a client-driven agent evaluation whose rollouts post outputs via `/outputs` and `/complete`; `remote_env` executes registered environment bundles server-side against `grad-sandboxd`.",
  });
export type EvalMode = z.infer<typeof EvalModeSchema>;

/** The model name of a scoring job's outputs: the record's own answer. */
export const RECORD_MODEL = "record";

export const EvalRunSchema = z
  .object({
    id: z
      .string()
      .min(1)
      .openapi({ description: "Eval id (`eval_` and 24 hex characters)." }),
    workspace_id: z.string().min(1),
    name: SlugSchema,
    status: EvalStatusSchema,
    mode: EvalModeSchema,
    models: z.array(z.string()).openapi({
      description:
        "The models evaluated: catalog ids, artifacts (`name@version`), models the inference endpoint serves, or policy labels in `env` mode.",
    }),
    baseline: z.string().nullable().openapi({
      description:
        "The model the summary compares the others with (`vs_baseline`); null for none.",
    }),
    baseline_eval: nullable(EvalBaselineRefSchema),
    env: nullable(EvalEnvConfigSchema),
    environment_id: nullable(z.string()).optional(),
    environment_ref: nullable(z.string()).optional(),
    environment_options: nullable(RemoteEnvironmentOptionsSchema).optional(),
    gate: nullable(EvalGateResultSchema),
    task_source: z.object({
      kind: z.enum(["dataset", "environment"]),
      dataset: z.string(),
      version: z.number().int().min(0),
      environment_id: nullable(z.string()).optional(),
      environment_ref: nullable(z.string()).optional(),
    }),
    rubric: z.array(EvalRubricItemSchema),
    samples: z
      .number()
      .int()
      .min(1)
      .openapi({ description: "Answers generated per task and model." }),
    temperature: z
      .number()
      .min(0)
      .max(2)
      .openapi({ description: "Sampling temperature of the model calls." }),
    max_tokens: z
      .number()
      .int()
      .min(1)
      .openapi({ description: "The most tokens each answer may have." }),
    pass_threshold: z
      .number()
      .min(0)
      .max(1)
      .openapi({ description: "Score at or above which a task passes." }),
    judge_models: z
      .array(z.string())
      .openapi({ description: "The judge models the rubric calls." }),
    local_scorers: z.array(z.string()).openapi({
      description:
        "Code scorers that run in the SDK process; the eval waits in `awaiting_scores` until they post their scores.",
    }),
    progress: z.object({
      total_outputs: z.number().int().min(0),
      generated: z.number().int().min(0),
      pending_local_scores: z.number().int().min(0),
    }),
    summary: z.array(EvalModelSummarySchema),
    total_cost_usd: z.number().min(0).openapi({
      description: "Cost of the model and judge calls so far, in USD.",
    }),
    scored_dataset_version: z.number().int().min(1).nullable().openapi({
      description:
        "Scoring jobs: the dataset version holding the new scores (the source version when every record was already scored); null until completed.",
    }),
    error: z
      .string()
      .nullable()
      .openapi({ description: "Why the eval failed; null otherwise." }),
    waiting_reason: z
      .enum(["capacity_unavailable", "rate_limited", "inference_unavailable"])
      .nullable()
      .openapi({
        description:
          "While running: the eval's model calls are waiting for capacity (a serving pool at zero that has not woken yet), for a rate limit (a full eval lane), or for an inference endpoint that is down. The worker keeps its lease and retries; this is not counted as a failed attempt. null otherwise.",
      }),
    last_output_at: IsoTimestampSchema.nullable().openapi({
      description:
        "When the last client output was received in `env` mode; null otherwise.",
    }),
    created_at: IsoTimestampSchema,
    updated_at: IsoTimestampSchema,
    completed_at: IsoTimestampSchema.nullable().openapi({
      description: "When the eval reached a final status; null until then.",
    }),
    console_url: nullable(z.string()).optional().openapi({
      description:
        "Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise.",
    }),
  })
  .openapi("EvalRun");

export const ScoreDatasetRequestSchema = z
  .object({
    rubric: z.array(EvalRubricItemSchema).min(1).max(32),
    version: z.number().int().min(1).optional().openapi({
      description: "Dataset version to score (default: the current version).",
    }),
    name: SlugSchema.optional().openapi({
      description: "Name of the scoring job (default `<dataset>-score`).",
    }),
    limit: z.number().int().min(1).max(100_000).optional(),
  })
  .strict()
  .openapi("ScoreDatasetRequest");

export type ScoreDatasetRequest = z.infer<typeof ScoreDatasetRequestSchema>;

export type EvalRun = z.infer<typeof EvalRunSchema>;

export const EvalOutputSchema = z
  .object({
    id: z.string().min(1),
    eval_id: z.string().min(1),
    task_index: z.number().int().min(0),
    task_id: z.string().min(1),
    model: z.string().min(1),
    sample_index: z.number().int().min(0),
    input: z.array(ChatMessageSchema),
    output: z.string().nullable(),
    expected_output: z.unknown().nullable(),
    record: DatasetRecordSchema,
    score: nullable(z.number()).optional().openapi({
      description:
        "Combined rubric score for this output (null until scored/finalized).",
    }),
    scores: z.record(z.string(), z.number()),
    error: z.string().nullable(),
    usage: z.object({
      prompt_tokens: z.number().int().min(0),
      completion_tokens: z.number().int().min(0),
    }),
    trajectory: nullable(EvalTrajectorySchema).optional(),
    trajectory_url: nullable(z.string()).optional(),
  })
  .openapi("EvalOutput");

export type EvalOutput = z.infer<typeof EvalOutputSchema>;

export const MAX_CLIENT_EVAL_OUTPUTS_PER_BATCH = 256;

export const ClientEvalOutputInputSchema = z
  .strictObject({
    model: z.string().min(1).max(200),
    task_index: z.number().int().min(0),
    task_id: z.string().min(1).max(512),
    sample_index: z.number().int().min(0),
    record: z.record(z.string(), z.unknown()),
    input: z.array(z.record(z.string(), z.unknown())),
    output: z.string().nullable(),
    expected_output: z.unknown().optional(),
    scores: z.record(z.string(), z.number()).default({}),
    error: z.string().max(2000).nullable().default(null),
    trajectory: nullable(EvalTrajectorySchema).optional(),
    usage: z
      .strictObject({
        prompt_tokens: z.number().int().min(0).default(0),
        completion_tokens: z.number().int().min(0).default(0),
        cost_usd: z.number().min(0).optional(),
      })
      .optional(),
  })
  .openapi("ClientEvalOutputInput");

export type ClientEvalOutputInput = z.infer<typeof ClientEvalOutputInputSchema>;

export const PostClientEvalOutputsRequestSchema = z
  .strictObject({
    outputs: z
      .array(ClientEvalOutputInputSchema)
      .min(1)
      .max(MAX_CLIENT_EVAL_OUTPUTS_PER_BATCH),
  })
  .openapi("PostEvalOutputsRequest");

export const PostClientEvalOutputsResponseSchema = z
  .object({
    accepted: z.number().int().min(0),
    generated: z.number().int().min(0),
  })
  .openapi("PostEvalOutputsResponse");

export const CompleteEvalRequestSchema = z
  .strictObject({})
  .default({})
  .openapi("CompleteEvalRequest");

export const PostEvalScoresRequestSchema = z
  .strictObject({
    scores: z
      .array(
        z.strictObject({
          output_id: z.string().min(1),
          scorer: z.string().min(1).max(80),
          score: z.number().min(0).max(1),
        }),
      )
      .min(1)
      .max(10_000),
  })
  .openapi("PostEvalScoresRequest");

export const PostEvalScoresResponseSchema = z
  .object({
    accepted: z.number().int().min(0),
    status: EvalStatusSchema,
    pending_local_scores: z.number().int().min(0),
  })
  .openapi("PostEvalScoresResponse");
