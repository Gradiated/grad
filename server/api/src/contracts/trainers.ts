import { z } from "@hono/zod-openapi";

import {
  ChatMessageSchema,
  IsoTimestampSchema,
  ModelIdSchema,
  nullable,
} from "./common.js";
import { ArtifactSchema } from "./runs.js";

/**
 * Trainers (docs/TRAINER_API.md): a LoRA on one GPU worker that a client
 * drives op by op. Every op POST returns an Op at once (the client's future);
 * ops run strictly in submission order.
 */

export const TRAINER_STATUSES = [
  "queued",
  "loading",
  "ready",
  "parked",
  "closed",
  "failed",
] as const;

export const TrainerStatusSchema = z
  .enum(TRAINER_STATUSES)
  .openapi("TrainerStatus", {
    description:
      "queued (waiting for a GPU), loading (a worker is loading the base and adapter), ready (running ops), parked (idle: its state is saved and no GPU is held; the next op resumes it), closed, failed (see `error`).",
  });
export type TrainerStatus = z.infer<typeof TrainerStatusSchema>;

export const TRAINER_OP_TYPES = [
  "forward_backward",
  "forward",
  "optim_step",
  "sample",
  "save_state",
  "export",
  "render",
] as const;
export const TrainerOpTypeSchema = z
  .enum(TRAINER_OP_TYPES)
  .openapi("TrainerOpType");
export type TrainerOpType = z.infer<typeof TrainerOpTypeSchema>;

export const TrainerOpStatusSchema = z
  .enum(["queued", "running", "done", "failed"])
  .openapi("TrainerOpStatus");
export type TrainerOpStatus = z.infer<typeof TrainerOpStatusSchema>;

export const TrainerAdapterSchema = z
  .strictObject({
    kind: z.literal("lora").default("lora"),
    rank: z.number().int().min(1).max(256).default(32),
    alpha: z.number().int().min(1).max(512).default(32),
  })
  .openapi("TrainerAdapter", {
    description:
      "The LoRA a trainer trains (on every linear layer of the language model, like recipes). A trainer from an artifact or checkpoint keeps that adapter's settings.",
  });
export type TrainerAdapter = z.infer<typeof TrainerAdapterSchema>;

const MAX_IDLE_TIMEOUT_S = 900;

export const CreateTrainerRequestSchema = z
  .strictObject({
    model: ModelIdSchema.optional().openapi({
      description: "A trainable causal-LM catalog id (`qwen/qwen3-8b`).",
    }),
    from_artifact: z.string().min(1).max(200).optional().openapi({
      description:
        "Start from a `peft_lora` artifact's weights (id or `name@version`) with a fresh optimizer: a stage transition.",
    }),
    from_checkpoint: z.string().min(1).max(200).optional().openapi({
      description:
        "Resume a trainer's `save_state` checkpoint: its weights, optimizer, gradients and step.",
    }),
    adapter: TrainerAdapterSchema.optional(),
    max_cost_usd: z.number().positive().openapi({
      description:
        "Hard cap on what the trainer may spend. An op that could pass it is refused (`budget_exceeded`) before it runs.",
    }),
    idle_timeout_s: z
      .number()
      .int()
      .min(30)
      .max(MAX_IDLE_TIMEOUT_S)
      .default(300)
      .openapi({
        description:
          "Seconds without an op after which the trainer parks: it saves its state and gives the GPU back (nothing is billed while parked). The next op resumes it.",
      }),
    name: z.string().min(1).max(128).optional(),
    autosave_every: z.number().int().min(1).max(1_000_000).optional().openapi({
      description:
        "Save the state every N optimizer steps (between ops), so a lost worker costs at most N steps.",
    }),
  })
  .superRefine((body, ctx) => {
    const starts = [body.model, body.from_artifact, body.from_checkpoint];
    if (starts.filter((s) => s !== undefined).length !== 1) {
      ctx.addIssue({
        code: "custom",
        message: "Send exactly one of model, from_artifact or from_checkpoint.",
        path: ["model"],
      });
    }
    if (body.adapter && body.from_checkpoint !== undefined) {
      ctx.addIssue({
        code: "custom",
        message: "A trainer resumed from a checkpoint keeps its adapter.",
        path: ["adapter"],
      });
    }
  })
  .openapi("CreateTrainerRequest");
export type CreateTrainerRequest = z.infer<typeof CreateTrainerRequestSchema>;

const UsageShape = {
  tokens: z.number().int().min(0),
  cost_usd: z.number().min(0),
};

export const TrainerUsageSchema = z.object(UsageShape).openapi("TrainerUsage");

export const TrainerSchema = z
  .object({
    id: z.string().min(1).openapi({ description: "`trn_` and 24 hex." }),
    name: z.string().min(1),
    model: z.string().min(1).openapi({ description: "The base model." }),
    adapter: z.object({
      kind: z.literal("lora"),
      rank: z.number().int().min(1),
      alpha: z.number().int().min(1),
    }),
    status: TrainerStatusSchema,
    step: z.number().int().min(0).openapi({
      description: "Optimizer steps taken.",
    }),
    next_seq: z.number().int().min(1).openapi({
      description: "The `seq` the next op must carry.",
    }),
    pending_ops: z.number().int().min(0).openapi({
      description: "Ops submitted and not finished yet.",
    }),
    usage: TrainerUsageSchema,
    max_cost_usd: z.number().positive(),
    reserved_cost_usd: z.number().min(0).openapi({
      description:
        "The worst-case cost of the pending ops. An op is refused (`budget_exceeded`) when spent + reserved + its worst case would pass `max_cost_usd`.",
    }),
    price_per_million_tokens: z.number().min(0),
    idle_timeout_s: z.number().int().min(1),
    max_seq_len: z.number().int().min(1).openapi({
      description:
        "The longest datum (and sample prompt + max_tokens) it takes.",
    }),
    tokenizer: nullable(
      z.object({ repo: nullable(z.string()), revision: nullable(z.string()) }),
    ).openapi({
      description:
        "The base's tokenizer (Hugging Face repo and revision) for raw-token clients; null until a worker has loaded the trainer once.",
    }),
    template_revision: nullable(z.string()),
    stop_token_ids: nullable(z.array(z.number().int())).openapi({
      description:
        "Where `sample` stops by default (end of turn, end of text).",
    }),
    queue_message: nullable(z.string()).openapi({
      description:
        "While queued: why it waits (GPU capacity, the workspace's limit).",
    }),
    from_artifact: nullable(z.string()),
    from_checkpoint: nullable(z.string()),
    last_checkpoint: nullable(z.string()).openapi({
      description:
        "The latest saved state (a save_state, an autosave, a park or the close): what `from_checkpoint` resumes after a failure.",
    }),
    error: nullable(z.string()),
    created_at: IsoTimestampSchema,
    closed_at: nullable(IsoTimestampSchema),
  })
  .openapi("Trainer");
export type Trainer = z.infer<typeof TrainerSchema>;

// -- data ---------------------------------------------------------------------

/** Per-token arrays travel as little-endian binary: 4 bytes an element, base64. */
export const TensorSchema = z
  .strictObject({
    dtype: z.enum(["int32", "float32"]),
    b64: z
      .string()
      .regex(/^[A-Za-z0-9+/]*={0,2}$/, "Must be standard base64.")
      .refine(
        (v) => v.length % 4 === 0,
        "Base64 length must be a multiple of 4.",
      ),
  })
  .openapi("Tensor", {
    description:
      "A 1-D array: `dtype` (int32 or float32, little-endian) and its bytes in standard base64. The SDKs take and return numpy/torch arrays (Python) or typed arrays.",
  });
export type Tensor = z.infer<typeof TensorSchema>;

/** Elements in a tensor, from its base64 length (nothing is decoded). */
export const tensorLength = (t: Tensor): number => {
  const pad = t.b64.endsWith("==") ? 2 : t.b64.endsWith("=") ? 1 : 0;

  return ((t.b64.length / 4) * 3 - pad) / 4;
};

/** Per-token fields: `key` must be a `dtype` tensor (a superRefine helper). */
const checkDtype = (
  ctx: z.RefinementCtx,
  t: Tensor | undefined,
  dtype: Tensor["dtype"],
  path: string,
): void => {
  if (t !== undefined && t.dtype !== dtype) {
    ctx.addIssue({
      code: "custom",
      message: `Must be a ${dtype} tensor.`,
      path: [path],
    });
  }
};

export const TokensDatumSchema = z
  .strictObject({
    tokens: TensorSchema,
    weights: TensorSchema.optional(),
    coefficients: TensorSchema.optional(),
  })
  .superRefine((d, ctx) => {
    checkDtype(ctx, d.tokens, "int32", "tokens");
    checkDtype(ctx, d.weights, "float32", "weights");
    checkDtype(ctx, d.coefficients, "float32", "coefficients");
    const length = tensorLength(d.tokens);
    if (!Number.isInteger(length) || length < 1) {
      ctx.addIssue({
        code: "custom",
        message: "tokens must hold at least one int32.",
        path: ["tokens"],
      });
    }
    for (const key of ["weights", "coefficients"] as const) {
      const v = d[key];
      if (v !== undefined && tensorLength(v) !== length) {
        ctx.addIssue({
          code: "custom",
          message: `${key} has ${tensorLength(v)} values for ${length} tokens; every per-token array has length T.`,
          path: [key],
        });
      }
    }
  })
  .openapi({
    description:
      "Token ids (`tokens`, int32, length T) and per-token float32 fields of the same length, index i meaning token i: `weights` (how much predicting `tokens[i]` from `tokens[:i]` counts in cross_entropy) and `coefficients` (the linear loss's d(loss)/d(logprob), what a client-side custom loss sends). Index 0 of each must be 0: nothing predicts the first token.",
  });

const ToolsSchema = z.array(z.record(z.string(), z.unknown()));

export const MessagesDatumSchema = z
  .strictObject({
    messages: z.array(ChatMessageSchema).min(1),
    tools: ToolsSchema.optional(),
    train_on: z.enum(["last", "all_assistant"]).default("last").openapi({
      description:
        "Which assistant turns get weight 1 (the rest of the chat is context), as in recipes.",
    }),
    thinking: z.enum(["auto", "on", "off"]).default("auto"),
  })
  .openapi({
    description:
      "A chat the trainer renders with the base's pinned template into tokens, weight 1 on the trained assistant tokens and 0 elsewhere (`render` shows the result).",
  });

export const DatumSchema = z
  .union([TokensDatumSchema, MessagesDatumSchema])
  .openapi("Datum", {
    description:
      "One training sequence: token ids with per-token fields, or a chat the trainer renders.",
  });
export type Datum = z.infer<typeof DatumSchema>;

const ScaleSchema = z.number().positive().optional();

export const LossSchema = z
  .discriminatedUnion("type", [
    z
      .strictObject({
        type: z.literal("cross_entropy"),
        scale: ScaleSchema.openapi({
          description:
            "Multiplies `sum(weights * -logprobs)`. Default `1 / sum(weights)` of this call (the mean over trained tokens, SFTRecipe's per_token). Splitting one batch across calls: pass `1 / sum(weights)` of the whole batch.",
        }),
      })
      .openapi("CrossEntropyLoss"),
    z
      .strictObject({
        type: z.literal("linear"),
        scale: ScaleSchema.openapi({
          description: "Multiplies `sum(coefficients * logprobs)` (default 1).",
        }),
      })
      .openapi("LinearLoss", {
        description:
          "`scale * sum(coefficients * logprobs)` over token datums' `coefficients`: exact for any loss of the tokens' log-probs (not of entropy or other vocabulary-wide outputs).",
      }),
  ])
  .openapi("TrainerLoss", {
    description:
      "A weighted sum over tokens, additive over datums: `scale * sum(w * term)`.",
  });
export type Loss = z.infer<typeof LossSchema>;

/** Seqs are Postgres integers: a bigger one is a 422, never a 500. */
export const MAX_TRAINER_SEQ = 2_147_483_647;

const SeqShape = {
  seq: z.number().int().min(1).max(MAX_TRAINER_SEQ).openapi({
    description:
      "This op's place in the trainer's order: the trainer's `next_seq`, then one more per op. A resend of the same seq and body returns the op it created; any other seq is 409 `seq_conflict`.",
  }),
};

const DataSchema = z.array(DatumSchema).max(4096);

export const ForwardBackwardRequestSchema = z
  .strictObject({ ...SeqShape, data: DataSchema, loss: LossSchema })
  .openapi("ForwardBackwardRequest");

export const ForwardRequestSchema = z
  .strictObject({
    ...SeqShape,
    data: DataSchema,
    weights: z.enum(["current", "base", "initial"]).default("current").openapi({
      description:
        "current: the trained adapter; base: the base model (the LoRA disabled in place); initial: the adapter the trainer started from (a from_artifact's; a fresh LoRA's is the base). Reference log-probs without a second model.",
    }),
  })
  .openapi("ForwardRequest");

export const OptimStepRequestSchema = z
  .strictObject({
    ...SeqShape,
    lr: z.number().positive().max(1),
    beta1: z.number().min(0).lt(1).default(0.9),
    beta2: z.number().min(0).lt(1).default(0.95),
    eps: z.number().positive().default(1e-8),
    weight_decay: z.number().min(0).default(0),
    grad_clip_norm: z.number().min(0).default(1).openapi({
      description: "Clip the gradient's global norm to this (0: no clipping).",
    }),
  })
  .openapi("OptimStepRequest", {
    description:
      "One AdamW step from the gradients accumulated since the last; every field applies to this step (the defaults are the recipes'). With no gradients pending it is skipped.",
  });

export const SamplePromptSchema = z
  .union([
    z
      .strictObject({ tokens: TensorSchema })
      .refine((p) => p.tokens.dtype === "int32", "tokens must be int32."),
    z.strictObject({
      messages: z.array(ChatMessageSchema).min(1),
      tools: ToolsSchema.optional(),
      thinking: z.enum(["auto", "on", "off"]).default("auto"),
    }),
  ])
  .openapi("SamplePrompt", {
    description:
      "Prompt tokens, or a chat rendered with the generation header (the result's `prompt_tokens` are what to train on).",
  });

export const SampleRequestSchema = z
  .strictObject({
    ...SeqShape,
    prompts: z.array(SamplePromptSchema).min(1).max(1024),
    num_samples: z.number().int().min(1).max(64).default(1),
    max_tokens: z.number().int().min(1).max(8192),
    temperature: z.number().min(0).max(2).default(1),
    top_p: z.number().gt(0).max(1).default(1),
    stop: z
      .array(z.union([z.string().min(1).max(64), z.number().int().min(0)]))
      .max(16)
      .optional()
      .openapi({
        description:
          "Stop strings and token ids; they replace the base's stop tokens (the trainer's `stop_token_ids`). `[]`: run to `max_tokens`. A stop token is kept in `tokens`.",
      }),
    seed: z.number().int().min(0).optional(),
  })
  .openapi("SampleRequest");

export const SaveStateRequestSchema = z
  .strictObject({ ...SeqShape, name: z.string().min(1).max(128).optional() })
  .openapi("SaveStateRequest");

export const ExportRequestSchema = z
  .strictObject({
    ...SeqShape,
    name: z.string().min(1).max(128).optional().openapi({
      description: "The artifact's name (default: the trainer's).",
    }),
  })
  .openapi("TrainerExportRequest");

export const RenderRequestSchema = z
  .strictObject({
    ...SeqShape,
    data: z.array(MessagesDatumSchema).min(1).max(256),
  })
  .openapi("TrainerRenderRequest");

export const CloseTrainerRequestSchema = z
  .strictObject({
    abort: z.boolean().default(false).openapi({
      description:
        "Fail the ops not finished yet (`trainer_closed`) instead of running them first.",
    }),
  })
  .openapi("CloseTrainerRequest");

// -- results ------------------------------------------------------------------

const LossShape = {
  loss: z.number().openapi({ description: "`scale * loss_sum`." }),
  loss_sum: z
    .number()
    .openapi({ description: "`sum(w * term)` before scale." }),
  weight_sum: z.number().openapi({
    description: "`sum(w)`: the weights (or coefficients) the loss read.",
  }),
};

const LossMetricsSchema = z
  .object({
    tokens: z.number().int().min(0),
    trained_tokens: z.number().int().min(0).openapi({
      description: "Tokens the loss reads (nonzero weight or coefficient).",
    }),
    token_accuracy: z.number().min(0).max(1),
  })
  .openapi("TrainerLossMetrics");

const SampleSchema = z
  .object({
    tokens: TensorSchema,
    logprobs: TensorSchema,
    text: z.string(),
    finish_reason: z.enum(["stop", "length"]),
  })
  .openapi("TrainerSample", {
    description:
      "`tokens` (int32): the sampled tokens, a stop token included. `logprobs` (float32, aligned with them): each token's log-prob in the distribution it was sampled from (the logits over `temperature`, renormalised over the `top_p` nucleus; at `temperature` 0, the plain log-probs), so importance ratios are exact. At temperature 1 and top_p 1 it is what `forward` scores, close but not bit-equal.",
  });

const RenderedSchema = z
  .object({
    tokens: TensorSchema,
    weights: TensorSchema,
    truncated: z.boolean(),
  })
  .openapi("RenderedDatum");

export const TrainerOpResultSchema = z
  .discriminatedUnion("type", [
    z
      .object({
        type: z.literal("forward_backward"),
        ...LossShape,
        metrics: LossMetricsSchema,
      })
      .openapi("ForwardBackwardResult"),
    z
      .object({
        type: z.literal("forward"),
        logprobs: z.array(TensorSchema),
        loss: nullable(z.number()),
        loss_sum: nullable(z.number()),
        weight_sum: nullable(z.number()),
        metrics: nullable(LossMetricsSchema),
      })
      .openapi("ForwardResult", {
        description:
          "`logprobs`: per datum, float32 length T, the log-prob of `tokens[i]` given `tokens[:i]` (`[0]` is 0). The loss fields and metrics are cross_entropy over the weights when every datum has them, else null.",
      }),
    z
      .object({
        type: z.literal("optim_step"),
        step: z.number().int().min(0),
        grad_norm: nullable(z.number().min(0)),
        skipped: z.boolean().openapi({
          description: "No gradients were pending: nothing changed.",
        }),
      })
      .openapi("OptimStepResult"),
    z
      .object({
        type: z.literal("sample"),
        results: z.array(
          z.object({
            prompt_tokens: TensorSchema,
            samples: z.array(SampleSchema),
          }),
        ),
      })
      .openapi("SampleResult", {
        description:
          "Per prompt: `prompt_tokens` (int32; a chat prompt as rendered with its generation header) and its samples. Train on `prompt_tokens + tokens`, never on re-rendered messages.",
      }),
    z
      .object({
        type: z.literal("save_state"),
        checkpoint: z.object({
          id: z.string().min(1),
          step: z.number().int().min(0),
        }),
      })
      .openapi("SaveStateResult"),
    z
      .object({ type: z.literal("export"), artifact: ArtifactSchema })
      .openapi("ExportResult"),
    z
      .object({ type: z.literal("render"), data: z.array(RenderedSchema) })
      .openapi("RenderResult"),
  ])
  .openapi("TrainerOpResult", {
    description:
      "An op's result once it is done (by `type`); absent while it is pending, and when it is large (then `result_url`).",
  });
export type TrainerOpResult = z.infer<typeof TrainerOpResultSchema>;

export const TrainerOpErrorSchema = z
  .looseObject({ code: z.string().min(1), message: z.string().min(1) })
  .openapi("TrainerOpError", {
    description:
      "`trainer_lost` also carries `checkpoint_id`, `step` and `last_applied_seq`: what to resume from and how many ops that loses.",
  });

export const TrainerOpSchema = z
  .object({
    id: z.string().min(1).openapi({ description: "`op_` and 24 hex." }),
    trainer_id: z.string().min(1),
    seq: z.number().int().min(1),
    type: TrainerOpTypeSchema,
    status: TrainerOpStatusSchema,
    result: TrainerOpResultSchema.optional(),
    result_url: nullable(z.string()).openapi({
      description:
        "A result over 256 KiB (forward log-probs, samples): a presigned GET of its JSON, valid 15 minutes. Results are kept 24 hours.",
    }),
    error: nullable(TrainerOpErrorSchema).openapi({
      description:
        "Why it failed: `invalid_datum`, `trainer_lost` (the worker died; ops after its last saved state are gone), `trainer_closed`, `op_failed`, `result_expired`.",
    }),
    usage: TrainerUsageSchema,
    created_at: IsoTimestampSchema,
    started_at: nullable(IsoTimestampSchema),
    finished_at: nullable(IsoTimestampSchema),
  })
  .openapi("TrainerOp");
export type TrainerOp = z.infer<typeof TrainerOpSchema>;

export const OpWaitQuerySchema = z.object({
  wait: z.coerce.number().min(0).max(30).default(0).openapi({
    description:
      "Seconds to wait for the op to finish (long-poll, at most 30); it answers as soon as it is done or failed.",
  }),
});

// -- worker protocol ---------------------------------------------------------

const AttemptShape = {
  worker_id: z.string().min(1).max(160),
  attempt: z.number().int().min(1),
};

export const TrainerJobSpecSchema = z
  .object({
    id: z.string().min(1),
    workspace_id: z.string().min(1),
    name: z.string().min(1),
    model: z.string().min(1),
    adapter: z.object({
      kind: z.literal("lora"),
      rank: z.number().int(),
      alpha: z.number().int(),
    }),
    idle_timeout_s: z.number().int().min(1),
    max_seq_len: z.number().int().min(1),
    applied_seq: nullable(z.number().int().min(0)).openapi({
      description:
        "The last op this trainer applied: its resumed state must have applied exactly this one. Null when the state is another trainer's (from_checkpoint).",
    }),
    autosave_every: nullable(z.number().int().min(1)),
  })
  .openapi("TrainerJobSpec");

export const TrainerReadyRequestSchema = z
  .object({
    ...AttemptShape,
    tokenizer_repo: nullable(z.string()),
    tokenizer_revision: nullable(z.string()),
    template_revision: z.string().min(1),
    stop_token_ids: z.array(z.number().int().min(0)).max(64),
    max_seq_len: z.number().int().min(1).optional().openapi({
      description:
        "The longest sequence the loaded model takes (at most the trainer's): later ops are checked against it.",
    }),
  })
  .openapi("TrainerReadyRequest");

export const NextOpRequestSchema = z
  .object({
    ...AttemptShape,
    after_seq: z.number().int().min(0).max(MAX_TRAINER_SEQ).openapi({
      description:
        "The last op this worker has taken: the answer is op after_seq + 1 (taken now, prefetched while the previous op runs).",
    }),
    wait_s: z.number().min(0).max(30).default(20),
  })
  .openapi("TrainerNextOpRequest");

export const WorkerOpSchema = z
  .object({
    id: z.string().min(1),
    seq: z.number().int().min(1),
    type: TrainerOpTypeSchema,
    request: nullable(z.record(z.string(), z.unknown())),
    request_url: nullable(z.string()).openapi({
      description: "A large request: a presigned GET of its JSON body.",
    }),
  })
  .openapi("TrainerWorkerOp");

export const NextOpResponseSchema = z
  .object({
    op: nullable(WorkerOpSchema),
    close: z.boolean().openapi({
      description:
        "Every op submitted before close has run: save the final state and complete the attempt.",
    }),
  })
  .openapi("TrainerNextOpResponse");

export const OpResultRequestSchema = z
  .object({
    ...AttemptShape,
    status: z.enum(["done", "failed", "requeue"]).openapi({
      description:
        "requeue: the worker is draining and stopped the op before it changed anything; it runs again on the next attempt.",
    }),
    result: z.record(z.string(), z.unknown()).optional(),
    error: TrainerOpErrorSchema.optional(),
    tokens: z.number().int().min(0).default(0),
    step: z.number().int().min(0),
    checkpoint_id: z.string().min(1).optional().openapi({
      description: "save_state: the checkpoint registered for it.",
    }),
    upload_id: z.string().min(1).max(160).optional().openapi({
      description: "export: the uploaded artifact bundle.",
    }),
    manifest: z.record(z.string(), z.unknown()).optional(),
    fatal: z.boolean().default(false).openapi({
      description:
        "It failed after it may have changed the trainer's state: the trainer fails.",
    }),
  })
  .openapi("TrainerOpResultRequest");

export const OpResultResponseSchema = z
  .object({ accepted: z.boolean() })
  .openapi("TrainerOpResultResponse");

export const TrainerCheckpointRequestSchema = z
  .object({
    ...AttemptShape,
    seq: z.number().int().min(0).openapi({
      description:
        "The last op the saved state applied (one checkpoint per seq).",
    }),
    step: z.number().int().min(0),
    upload_id: z.string().min(1).max(160),
    reason: z.enum(["save_state", "autosave", "park", "close"]),
    name: z.string().min(1).max(128).optional(),
  })
  .openapi("TrainerCheckpointRequest");

export const TrainerCheckpointResponseSchema = z
  .object({ checkpoint_id: z.string().min(1), step: z.number().int().min(0) })
  .openapi("TrainerCheckpointResponse");

export const ParkRequestSchema = z
  .object({
    ...AttemptShape,
    checkpoint_id: z.string().min(1),
    draining: z.boolean().default(false).openapi({
      description:
        "The worker is going away (SIGTERM, a spot notice): release the trainer even with ops queued, which then wait for the next worker.",
    }),
  })
  .openapi("TrainerParkRequest");

export const ParkResponseSchema = z
  .object({
    parked: z.boolean().openapi({
      description:
        "true: the trainer is released (parked, or queued for another worker when draining with ops pending); false: ops arrived while the state was saved, keep the GPU and run them.",
    }),
  })
  .openapi("TrainerParkResponse");
