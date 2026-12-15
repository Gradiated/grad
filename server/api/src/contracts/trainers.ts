import { z } from "@hono/zod-openapi";

import {
  ChatMessageSchema,
  CheckpointMetadataSchema,
  CheckpointTtlSchema,
  IsoTimestampSchema,
  MAX_CHECKPOINT_METADATA_BYTES,
  MAX_CHECKPOINT_TTL_S,
  MIN_CHECKPOINT_TTL_S,
  ModalitySchema,
  ModelIdSchema,
  ReasoningEffortSchema,
  nullable,
} from "./common.js";
import { MediaIdSchema } from "./media.js";
import { ArtifactSchema } from "./runs.js";

export {
  CheckpointMetadataSchema,
  CheckpointTtlSchema,
  MAX_CHECKPOINT_METADATA_BYTES,
  MAX_CHECKPOINT_TTL_S,
  MIN_CHECKPOINT_TTL_S,
};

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
  "snapshot",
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
    train_multimodal_projector: z.boolean().default(false).openapi({
      description:
        "Also attach LoRA adapters to multimodal-to-language projector/merger linear layers while keeping vision/audio encoder backbones frozen (multimodal models only; default false).",
    }),
  })
  .openapi("TrainerAdapter", {
    description:
      "The LoRA a trainer trains (on every linear layer of the language model, plus multimodal projector/merger layers when `train_multimodal_projector` is true). A trainer from an artifact or checkpoint keeps that adapter's settings.",
  });
export type TrainerAdapter = z.infer<typeof TrainerAdapterSchema>;

const MAX_IDLE_TIMEOUT_S = 900;
/** Live or pending snapshots a trainer may hold (create's `max_snapshots`). */
export const MAX_SNAPSHOTS = 8;

export const TRAINER_MODES = ["train", "sample"] as const;
export const TrainerModeSchema = z.enum(TRAINER_MODES).openapi("TrainerMode", {
  description:
    "`train` (default): full LoRA training and sampling; `sample`: inference-only sampling session (no optimizer/gradients, higher vLLM KV-cache headroom, allows sampling any catalog LLM).",
});
export type TrainerMode = z.infer<typeof TrainerModeSchema>;

export const CreateTrainerRequestSchema = z
  .strictObject({
    model: ModelIdSchema.optional().openapi({
      description:
        "A trainable causal-LM catalog id (`qwen/qwen3.5-9b`), or any catalog LLM when `mode` is `sample`.",
    }),
    mode: TrainerModeSchema.default("train"),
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
    max_snapshots: z
      .number()
      .int()
      .min(1)
      .max(MAX_SNAPSHOTS)
      .default(4)
      .openapi({
        description:
          "Snapshots (frozen copies of the adapter to sample from) it may hold at once, pending or live; one more is `409 too_many_snapshots`. Each is an adapter-sized copy in GPU memory (about 350 MB at 8B rank 32).",
      }),
    snapshot_ttl_s: z.number().int().min(30).max(86_400).default(600).openapi({
      description:
        "A snapshot with no sample queued or running for this long is released (a crashed client's snapshots don't hold the slots).",
    }),
    checkpoint_ttl_s: CheckpointTtlSchema.optional().openapi({
      description:
        "TTL in seconds (300 to 7776000) for automatic `autosave` and `park` checkpoints. Explicit `save_state` (without `ttl_s`) and final `close` checkpoints stay permanent.",
    }),
    total_steps: z.number().int().min(1).max(10_000_000).optional().openapi({
      description:
        "Optional target optimizer step count used for progress indicators in the web console and `grad trainers watch` TUI.",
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
    if (
      body.adapter &&
      (body.from_checkpoint !== undefined || body.from_artifact !== undefined)
    ) {
      ctx.addIssue({
        code: "custom",
        message:
          "A trainer started from an artifact or checkpoint keeps its adapter.",
        path: ["adapter"],
      });
    }
  })
  .openapi("CreateTrainerRequest");
export type CreateTrainerRequest = z.infer<typeof CreateTrainerRequestSchema>;

const UsageShape = {
  tokens: z.number().int().min(0),
  cost_usd: z.number().min(0),
  prompt_tokens: z.number().int().min(0).optional(),
  sampled_tokens: z.number().int().min(0).optional(),
};

export const TrainerUsageSchema = z.object(UsageShape).openapi("TrainerUsage");

/** Seqs are Postgres integers: a bigger one is a 422, never a 500. */
export const MAX_TRAINER_SEQ = 2_147_483_647;

export const MAX_TRAINER_METRICS_KEYS = 64;
export const MAX_TRAINER_METRIC_KEY_LEN = 128;
export const MAX_LOGGED_METRICS_RETURNED = 500;

export const TrainerMetricPointSchema = z
  .object({
    step: z.number().int().min(0),
    metrics: z.record(z.string(), z.number()),
    timestamp: IsoTimestampSchema,
  })
  .openapi("TrainerMetricPoint", {
    description:
      "A client-logged scalar metrics snapshot (e.g. `mean_reward`, `mean_turns`, custom RL metrics) at a training step.",
  });
export type TrainerMetricPoint = z.infer<typeof TrainerMetricPointSchema>;

export const LogTrainerMetricsRequestSchema = z
  .strictObject({
    step: z.number().int().min(0).max(MAX_TRAINER_SEQ),
    metrics: z
      .record(
        z
          .string()
          .min(1)
          .max(MAX_TRAINER_METRIC_KEY_LEN)
          .refine(
            (k) => k.trim().length > 0 && !/[\r\n\0]/.test(k),
            "Metric keys must be non-empty single-line strings.",
          ),
        z.number().finite("Metric values must be finite numbers."),
      )
      .refine((m) => {
        const count = Object.keys(m).length;
        return count >= 1 && count <= MAX_TRAINER_METRICS_KEYS;
      }, `Provide between 1 and ${MAX_TRAINER_METRICS_KEYS} finite numeric metrics.`),
    timestamp: IsoTimestampSchema.optional(),
  })
  .openapi("LogTrainerMetricsRequest");
export type LogTrainerMetricsRequest = z.infer<
  typeof LogTrainerMetricsRequestSchema
>;

export const TrainerSchema = z
  .object({
    id: z.string().min(1).openapi({ description: "`trn_` and 24 hex." }),
    name: z.string().min(1),
    model: z.string().min(1).openapi({ description: "The base model." }),
    modalities: z.array(ModalitySchema).min(1).openapi({
      description:
        "Input modalities accepted by this trainer's base model (`text`, `image`, `audio`).",
    }),
    mode: TrainerModeSchema,
    adapter: z.object({
      kind: z.literal("lora"),
      rank: z.number().int().min(1),
      alpha: z.number().int().min(1),
      train_multimodal_projector: z.boolean().optional(),
    }),
    status: TrainerStatusSchema,
    step: z.number().int().min(0).openapi({
      description: "Optimizer steps taken.",
    }),
    total_steps: nullable(z.number().int().min(1)).optional().openapi({
      description:
        "Optional target optimizer step count configured at creation (null if unset).",
    }),
    next_seq: z.number().int().min(1).openapi({
      description: "The `seq` the next op must carry.",
    }),
    pending_ops: z.number().int().min(0).openapi({
      description:
        "Train-lane ops (the seq-ordered ones) submitted and not finished yet.",
    }),
    closing: z.boolean().openapi({
      description:
        "`close` was called: the ops already submitted run (with abort, the ones the worker has not taken fail), then it closes. It takes no new op.",
    }),
    max_snapshots: z.number().int().min(1),
    snapshot_ttl_s: z.number().int().min(1),
    checkpoint_ttl_s: nullable(CheckpointTtlSchema).optional().openapi({
      description:
        "Configured TTL in seconds for automatic `autosave`/`park` checkpoints (null: server default retention).",
    }),
    sample_queue: z
      .object({
        queued: z.number().int().min(0),
        running: z.number().int().min(0),
      })
      .openapi({
        description:
          "Sample-lane ops (snapshot samples) waiting and running. At most 1024 together (`429 sample_queue_full`).",
      }),
    utilization: z
      .object({
        train_s: z.number().min(0),
        sample_s: z.number().min(0),
        ready_s: z.number().min(0),
      })
      .openapi({
        description:
          "Cumulative worker compute time per lane (`train_s`: train-lane ops, `sample_s`: sample-lane batches) and wall time spent loaded (`ready_s`). The GPU's busy fraction over an interval is the change in `train_s + sample_s` over the change in `ready_s`.",
      }),
    usage: TrainerUsageSchema,
    max_cost_usd: z.number().positive(),
    reserved_cost_usd: z.number().min(0).openapi({
      description:
        "The worst-case cost of the pending ops. An op is refused (`budget_exceeded`) when spent + reserved + its worst case would pass `max_cost_usd`.",
    }),
    price_per_million_tokens: z.number().min(0),
    calibrated_lrs: z.record(z.string(), z.number().positive()).openapi({
      description:
        "Calibrated learning rates for this trainer's base model by objective (`sft`, `rl`, `dpo`, ...); empty when uncalibrated.",
    }),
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
    logged_metrics: z.array(TrainerMetricPointSchema).optional().openapi({
      description:
        "Recent client-logged scalar metrics series, ordered oldest to newest (included on GET /v1/trainers/{id}).",
    }),
    console_url: nullable(z.string()).optional().openapi({
      description:
        "Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise.",
    }),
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

export const MAX_MEDIA_ITEMS_PER_DATUM = 8;

export const MediaItemSchema = z
  .strictObject({
    kind: z.enum(["image", "audio"]),
    mime: z.enum(["image/png", "image/jpeg", "image/webp", "audio/wav"]),
    data: z
      .string()
      .min(4)
      .regex(/^[A-Za-z0-9+/]+={0,2}$/, "Must be standard base64.")
      .refine(
        (v) => v.length % 4 === 0,
        "Base64 length must be a multiple of 4.",
      )
      .optional(),
    media_id: MediaIdSchema.optional().openapi({
      description:
        "Content-addressed media upload id (`med_...` from `POST /v1/media`); mutually exclusive with `data`.",
    }),
  })
  .superRefine((m, ctx) => {
    const hasData = m.data !== undefined;
    const hasId = m.media_id !== undefined;
    if (hasData === hasId) {
      ctx.addIssue({
        code: "custom",
        path: [hasData ? "media_id" : "data"],
        message: "Provide exactly one of 'data' or 'media_id'.",
      });
    }
    if (m.kind === "image" && !m.mime.startsWith("image/")) {
      ctx.addIssue({
        code: "custom",
        path: ["mime"],
        message: "Image media requires an image/* mime type.",
      });
    }
    if (m.kind === "audio" && m.mime !== "audio/wav") {
      ctx.addIssue({
        code: "custom",
        path: ["mime"],
        message: "Audio media requires mime 'audio/wav'.",
      });
    }
  })
  .openapi("MediaItem", {
    description:
      "Inline base64-encoded (`data`) or uploaded (`media_id`) image (`image/png`, `image/jpeg`, `image/webp`) or WAV audio (`audio/wav`) payload aligned with expanded media placeholder tokens in `tokens`.",
  });
export type MediaItem = z.infer<typeof MediaItemSchema>;

/** The per-token float32 fields of a token datum (each of length T). */
export const PER_TOKEN_FIELDS = [
  "weights",
  "coefficients",
  "sampling_logprobs",
  "advantages",
  "ref_logprobs",
] as const;

export const TokensDatumSchema = z
  .strictObject({
    tokens: TensorSchema,
    weights: TensorSchema.optional(),
    coefficients: TensorSchema.optional(),
    sampling_logprobs: TensorSchema.optional(),
    advantages: TensorSchema.optional(),
    ref_logprobs: TensorSchema.optional(),
    media: z
      .array(MediaItemSchema)
      .max(MAX_MEDIA_ITEMS_PER_DATUM)
      .optional()
      .openapi({
        description:
          "Multimodal payloads aligned in left-to-right appearance order with expanded media placeholder tokens in `tokens`.",
      }),
  })
  .superRefine((d, ctx) => {
    checkDtype(ctx, d.tokens, "int32", "tokens");
    for (const key of PER_TOKEN_FIELDS) checkDtype(ctx, d[key], "float32", key);
    const length = tensorLength(d.tokens);
    if (!Number.isInteger(length) || length < 1) {
      ctx.addIssue({
        code: "custom",
        message: "tokens must hold at least one int32.",
        path: ["tokens"],
      });
    }
    for (const key of PER_TOKEN_FIELDS) {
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
      "Token ids (`tokens`, int32, length T) and per-token float32 fields of the same length, index i meaning token i: `weights` (how much predicting `tokens[i]` from `tokens[:i]` counts: cross_entropy's weights, the RL/preference/reference losses' mask and weighting), `coefficients` (the linear loss's d(loss)/d(logprob), what a client-side custom loss sends), `sampling_logprobs` (the log-prob each token had when it was sampled: a sample's `logprobs`, 0 on prompt and environment tokens), `advantages` (the RL losses' per-token advantage, or KTO's +1/-1 desirability) and `ref_logprobs` (per-token reference model log-probs for `kto`, `npo` and `kl_anchor`). Index 0 of each must be 0: nothing predicts the first token.",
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
    reasoning_effort: ReasoningEffortSchema.optional(),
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
    z
      .strictObject({
        type: z.literal("importance_sampling"),
        scale: ScaleSchema.openapi({
          description: "Default `1 / sum(weights)` of this call.",
        }),
      })
      .openapi("ImportanceSamplingLoss", {
        description:
          "`scale * sum(w * -(r * A))` with `r = exp(logprob - sampling_logprob)`: the off-policy policy gradient. Reads token datums' `weights`, `sampling_logprobs` and `advantages`; send `temperature` equal to the sampling temperature.",
      }),
    z
      .strictObject({
        type: z.literal("ppo"),
        scale: ScaleSchema.openapi({
          description: "Default `1 / sum(weights)` of this call.",
        }),
        clip_low: z.number().min(0).max(1).default(0.2),
        clip_high: z.number().min(0).max(1).default(0.2),
      })
      .openapi("PpoLoss", {
        description:
          "`scale * sum(w * -min(r * A, clip(r, 1 - clip_low, 1 + clip_high) * A))` with `r = exp(logprob - sampling_logprob)`: PPO's clipped surrogate. Reads `weights`, `sampling_logprobs` and `advantages`.",
      }),
    z
      .strictObject({
        type: z.literal("cispo"),
        scale: ScaleSchema.openapi({
          description: "Default `1 / sum(weights)` of this call.",
        }),
        clip_low: z.number().min(0).max(1).default(0.2),
        clip_high: z.number().min(0).max(1).default(0.2),
      })
      .openapi("CispoLoss", {
        description:
          "`scale * sum(w * -(stop_grad(clip(r, 1 - clip_low, 1 + clip_high)) * A * logprob))` with `r = exp(logprob - sampling_logprob)`: clipped importance-sampling policy optimization. Reads `weights`, `sampling_logprobs` and `advantages`. Prefer `ppo` for async/stale rollouts.",
      }),
    z
      .strictObject({
        type: z.literal("dro"),
        scale: ScaleSchema.openapi({
          description: "Default `1 / sum(weights)` of this call.",
        }),
        beta: z.number().gt(0).max(10).default(0.05),
      })
      .openapi("DroLoss", {
        description:
          "`scale * sum(w * (-r * A + 0.5 * beta * (logprob - sampling_logprob)^2))` with `r = exp(logprob - sampling_logprob)`: direct reward optimization with quadratic log-prob regularization strictly masked by `w`. Reads `weights`, `sampling_logprobs` and `advantages`.",
      }),
    z
      .strictObject({
        type: z.literal("stable_reinforce"),
        scale: ScaleSchema.openapi({
          description: "Default `1 / sum(weights)` of this call.",
        }),
        clip_low: z.number().min(0).max(1).default(0.2),
        clip_high: z.number().min(0).max(1).default(0.28),
        kl_coef: z.number().min(0).max(10).default(0),
      })
      .openapi("StableReinforceLoss", {
        description:
          "`scale * sum(w * (-min(r * A, clip(r, 1 - clip_low, 1 + clip_high) * A) + kl_coef * k3))` with asymmetric clipping (default `clip_low=0.2`, `clip_high=0.28`) and optional non-negative Schulman k3 KL penalty. Reads `weights`, `sampling_logprobs` and `advantages`.",
      }),
    z
      .strictObject({
        type: z.literal("simpo"),
        scale: ScaleSchema.openapi({
          description: "Default `1 / num_pairs` of this call.",
        }),
        beta: z.number().gt(0).max(100).default(2.0),
        gamma: z.number().min(0).max(100).default(0.5),
      })
      .openapi("SimpoLoss", {
        description:
          "Simple Preference Optimization over paired chosen/rejected datums (`[chosen_0, rejected_0, ...]`). Uses length-normalized average log-probs `avg_lp = sum(w * lp) / sum(w)` with per-pair loss `-log_sigmoid(beta * (avg_lp_chosen - avg_lp_rejected) - gamma)`. Reads `weights` (or chat datums).",
      }),
    z
      .strictObject({
        type: z.literal("orpo"),
        scale: ScaleSchema.openapi({
          description: "Default `1 / num_pairs` of this call.",
        }),
        beta: z.number().gt(0).max(100).default(0.1),
      })
      .openapi("OrpoLoss", {
        description:
          "Odds-Ratio Preference Optimization over paired chosen/rejected datums (`[chosen_0, rejected_0, ...]`). Combines length-normalized SFT NLL on chosen (`-avg_lp_chosen`) with `beta * -log_sigmoid(log_odds_chosen - log_odds_rejected)`. Reads `weights` (or chat datums).",
      }),
    z
      .strictObject({
        type: z.literal("kto"),
        scale: ScaleSchema.openapi({
          description: "Default `1 / num_active_datums` of this call.",
        }),
        beta: z.number().gt(0).max(10).default(0.1),
        desirable_weight: z.number().gt(0).max(100).default(1.0),
        undesirable_weight: z.number().gt(0).max(100).default(1.0),
      })
      .openapi("KtoLoss", {
        description:
          "Kahneman-Tversky Optimization on unpaired single datums carrying `weights`, `ref_logprobs`, and binary desirability in `advantages` (`+1` desirable / `-1` undesirable) with batch-wide KL baseline `z_ref`.",
      }),
    z
      .strictObject({
        type: z.literal("npo"),
        scale: ScaleSchema.openapi({
          description: "Default `1 / num_active_datums` of this call.",
        }),
        beta: z.number().gt(0).max(10).default(0.1),
      })
      .openapi("NpoLoss", {
        description:
          "Negative Preference Optimization for unlearning on forget datums carrying `weights` and `ref_logprobs`: `-(2 / beta) * log_sigmoid(-beta * sum(w * (lp - ref_lp)))`.",
      }),
    z
      .strictObject({
        type: z.literal("kl_anchor"),
        scale: ScaleSchema.openapi({
          description: "Default `1 / sum(weights)` of this call.",
        }),
        beta: z.number().min(0).max(100).default(0.1),
        mode: z.enum(["k3", "mse"]).default("k3"),
      })
      .openapi("KlAnchorLoss", {
        description:
          "KL-anchored SFT/retain loss (`scale * sum(w * (-lp + beta * kl(lp, ref_lp)))`) on datums carrying `weights` and `ref_logprobs`, with `mode='k3'` (Schulman non-negative `exp(ref - lp) - (ref - lp) - 1`) or `mode='mse'` (`(lp - ref)^2`).",
      }),
  ])
  .openapi("TrainerLoss", {
    description:
      "A weighted sum over tokens, additive over datums: `scale * sum(w * term)`.",
  });
export type Loss = z.infer<typeof LossSchema>;

const SeqShape = {
  seq: z.number().int().min(1).max(MAX_TRAINER_SEQ).openapi({
    description:
      "This op's place in the trainer's order: the trainer's `next_seq`, then one more per op. A resend of the same seq and body returns the op it created; any other seq is 409 `seq_conflict`.",
  }),
};

const DataSchema = z.array(DatumSchema).max(4096);

const TemperatureSchema = z.number().gt(0).max(2).default(1).openapi({
  description:
    "Divides the (soft-capped) logits before the log-softmax: the log-probs are those of the distribution sampled at this temperature. The RL losses need the sampling temperature here.",
});

export const ForwardBackwardRequestSchema = z
  .strictObject({
    ...SeqShape,
    data: DataSchema,
    loss: LossSchema,
    temperature: TemperatureSchema,
  })
  .openapi("ForwardBackwardRequest");

/** `forward`'s weights: current, base, initial, or `snapshot:<seq>` (a snapshot's frozen weights). */
export const FORWARD_WEIGHTS_RE =
  /^(current|base|initial|snapshot:[1-9][0-9]{0,9})$/;

export const ForwardRequestSchema = z
  .strictObject({
    ...SeqShape,
    data: DataSchema,
    weights: z
      .string()
      .regex(
        FORWARD_WEIGHTS_RE,
        "Use current, base, initial or snapshot:<seq>.",
      )
      .default("current")
      .openapi({
        description:
          "current: the trained adapter; base: the base model (the LoRA disabled in place); initial: the adapter the trainer started from (a from_artifact's; a fresh LoRA's is the base); `snapshot:<seq>`: a live snapshot's frozen weights (exact PPO ratios against the weights that sampled). Reference log-probs without a second model.",
      }),
    temperature: TemperatureSchema,
  })
  .openapi("ForwardRequest");

export const OptimStepObjectiveSchema = z
  .enum(["sft", "rl", "dpo"])
  .openapi("OptimStepObjective");

export const OptimStepRequestSchema = z
  .strictObject({
    ...SeqShape,
    lr: z
      .union([z.number().positive().finite().max(1), z.literal("auto")])
      .openapi({
        description:
          'Positive learning rate (<= 1), or `"auto"` to resolve from the base model\'s calibrated learning rate for `objective` (refused with `422 uncalibrated_model` when uncalibrated).',
      }),
    objective: OptimStepObjectiveSchema.optional().openapi({
      description:
        'Training objective used to resolve `lr: "auto"` (`sft`, `rl`, `dpo`; defaults to `sft`).',
    }),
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

const ENV_ROLES = new Set(["tool", "user"]);

export const ContinuationSchema = z
  .strictObject({
    tokens: TensorSchema.refine(
      (t) => t.dtype === "int32" && tensorLength(t) >= 1,
      "tokens must be a non-empty int32 tensor.",
    ),
    messages: z
      .array(ChatMessageSchema)
      .min(2)
      .refine(
        (m) => ENV_ROLES.has(String(m.at(-1)?.role)),
        "The messages must end with the environment's new messages (tool or user).",
      ),
    tools: ToolsSchema.optional(),
    thinking: z.enum(["auto", "on", "off"]).default("auto"),
    preserve_thinking: z.boolean().default(false).openapi({
      description:
        "Keep earlier turns' reasoning in the render, so a new user turn doesn't rewrite history (no reset) on templates that drop it.",
    }),
    reasoning_effort: ReasoningEffortSchema.optional(),
  })
  .openapi("SampleContinuation", {
    description:
      "The next turn of a multi-turn rollout: `tokens` is the trajectory so far (prompt and sampled tokens, ending with the last sampled turn's end-of-turn token), `messages` the whole conversation ending with the environment's new messages. The worker renders the conversation with the pinned template; when it starts with `decode(tokens)` the prompt is `tokens` plus the rendered rest (sampled tokens are never re-tokenized), else the template rewrote history and the prompt is a fresh render (`reset: true`). `max_tokens` is clamped to what fits `max_seq_len`; no room at all is `finish_reason: context_full` with no tokens.",
  });

export const SamplePromptSchema = z
  .union([
    z
      .strictObject({
        tokens: TensorSchema,
        media: z
          .array(MediaItemSchema)
          .max(MAX_MEDIA_ITEMS_PER_DATUM)
          .optional(),
      })
      .refine((p) => p.tokens.dtype === "int32", "tokens must be int32."),
    z.strictObject({
      messages: z.array(ChatMessageSchema).min(1),
      tools: ToolsSchema.optional(),
      thinking: z.enum(["auto", "on", "off"]).default("auto"),
      reasoning_effort: ReasoningEffortSchema.optional(),
    }),
    z.strictObject({ continue: ContinuationSchema }),
  ])
  .openapi("SamplePrompt", {
    description:
      "Prompt tokens, a chat rendered with the generation header, or the `continue` of a multi-turn rollout (the result's `prompt_tokens` are what to train on).",
  });

/** `sample`'s weights: current, base, initial, or hot-swapped `checkpoint:<id>` / `artifact:<id>` (sample mode only). */
export const SAMPLE_WEIGHTS_RE =
  /^(current|base|initial|(?:checkpoint|artifact):[A-Za-z0-9._@:-]{1,200})$/;

const SampleShape = {
  prompts: z.array(SamplePromptSchema).min(1).max(1024),
  num_samples: z.number().int().min(1).max(64).default(1),
  max_tokens: z.number().int().min(1),
  temperature: z.number().min(0).max(2).default(1),
  top_p: z.number().gt(0).max(1).default(1),
  top_k: nullable(z.number().int().min(1).max(1000)).optional().openapi({
    description:
      "Keep only the top K tokens before sampling (omitted or null: disabled).",
  }),
  top_logprobs: z.number().int().min(0).max(20).optional().openapi({
    description:
      "Number of highest-probability `(token_id, logprob)` pairs to return per generated token from the processed distribution (default 0: omitted).",
  }),
  prompt_logprobs: z.boolean().optional().openapi({
    description:
      "Return per-prompt-token logprobs under the active weights (`float32` length `len(prompt_tokens)`, index 0 is `0.0`; default false).",
  }),
  stop: z
    .array(z.union([z.string().min(1).max(64), z.number().int().min(0)]))
    .max(16)
    .optional()
    .openapi({
      description:
        "Stop strings and token ids; they replace the base's stop tokens (the trainer's `stop_token_ids`). `[]`: run to `max_tokens`. A stop token is kept in `tokens`.",
    }),
  seed: z.number().int().min(0).max(MAX_TRAINER_SEQ).optional().openapi({
    description:
      "Reproducible sampling for the same request. On a snapshot, a seeded op runs alone (not batched with others).",
  }),
  stream: z.boolean().optional().openapi({
    description:
      "Emit incremental token deltas to `GET /v1/trainers/{id}/ops/{op_id}/stream` (SSE) while generating. Streaming snapshot samples run alone (never coalesced) for minimal time-to-first-token.",
  }),
};

export const SampleRequestSchema = z
  .strictObject({
    ...SeqShape,
    ...SampleShape,
    weights: z
      .string()
      .regex(
        SAMPLE_WEIGHTS_RE,
        "Use current, base, initial, checkpoint:<id>, or artifact:<id>.",
      )
      .optional()
      .openapi({
        description:
          'Weights to sample with (default `"current"`). `"base"` disables the LoRA; `"initial"` uses the starting adapter; `"checkpoint:<id>"` or `"artifact:<id>"` hot-swaps a compatible PEFT LoRA adapter on a `mode: "sample"` session.',
      }),
  })
  .openapi("SampleRequest");

export const SnapshotRequestSchema = z
  .strictObject({ ...SeqShape })
  .openapi("SnapshotRequest", {
    description:
      "Freeze the adapter as it is after the ops before this one: a snapshot to sample from (`/snapshots/{seq}/sample`) while training goes on.",
  });

export const SnapshotSampleRequestSchema = z
  .strictObject({
    ...SampleShape,
    request_key: z.string().min(1).max(128).openapi({
      description:
        "Makes the POST idempotent: a resend with the same key and body returns the op it created (200); the same key with another body is `409 request_key_conflict`.",
    }),
    deadline_s: z.number().int().min(1).max(3600).default(900).openapi({
      description:
        "A sample still queued this long after its POST fails `deadline_exceeded`, unrun and unbilled (a crashed client's turns don't run).",
    }),
  })
  .openapi("SnapshotSampleRequest");

export const SnapshotStatusSchema = z
  .enum(["pending", "live", "released"])
  .openapi("SnapshotStatus", {
    description:
      "pending: its op has not run yet (samples queue and run once it has); live: frozen weights on the worker; released: gone (its queued samples failed `snapshot_released`).",
  });

export const SnapshotSchema = z
  .object({
    trainer_id: z.string().min(1),
    seq: z.number().int().min(1).openapi({
      description: "The snapshot op's seq: its id within the trainer.",
    }),
    step: nullable(z.number().int().min(0)).openapi({
      description: "The optimizer step it froze (null while pending).",
    }),
    status: SnapshotStatusSchema,
    created_at: IsoTimestampSchema,
    last_sample_at: nullable(IsoTimestampSchema),
    released_at: nullable(IsoTimestampSchema),
  })
  .openapi("Snapshot");
export type Snapshot = z.infer<typeof SnapshotSchema>;

export const WaitOpsRequestSchema = z
  .strictObject({
    ids: z.array(z.string().min(1).max(64)).min(1).max(1024),
    wait_s: z.number().min(0).max(30).default(20),
  })
  .openapi("WaitTrainerOpsRequest", {
    description:
      "Long-poll many ops of either lane: answers with the finished ones among `ids` as soon as there is one (or none after `wait_s`).",
  });

export const SaveStateRequestSchema = z
  .strictObject({
    ...SeqShape,
    name: z.string().min(1).max(128).optional(),
    ttl_s: nullable(CheckpointTtlSchema).optional().openapi({
      description:
        "Optional TTL in seconds (300 to 7776000). Omitted or null keeps this checkpoint permanent.",
    }),
    metadata: CheckpointMetadataSchema.optional().openapi({
      description:
        "Optional user metadata JSON object (at most 16 KiB serialized UTF-8) stored on the checkpoint.",
    }),
  })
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
        "Fail the ops the worker has not taken yet (`trainer_closed`) instead of running them; the ones it took (the one running, and the next it prefetched) finish.",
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
    truncated: z.number().int().min(0).optional(),
    kl_sample_train: z.number().optional().openapi({
      description:
        "RL losses: mean(sampling_logprob - logprob) over the trained tokens (k1; it can cancel to about 0).",
    }),
    kl_sample_train_v2: z.number().min(0).optional().openapi({
      description: "RL losses: 0.5 * mean((sampling_logprob - logprob)^2).",
    }),
    sample_train_max_diff: z.number().min(0).optional().openapi({
      description: "RL losses: max |sampling_logprob - logprob|.",
    }),
    entropy: z.number().optional().openapi({
      description:
        "RL losses: mean token-level Shannon entropy (`-sum(p * log p)`) of the current policy over the trained tokens.",
    }),
    ratio_mean: z.number().min(0).optional(),
    ratio_max: z.number().min(0).optional(),
    clip_fraction: z.number().min(0).max(1).optional().openapi({
      description:
        "ppo, cispo, and stable_reinforce: the share of trained tokens whose ratio was clipped.",
    }),
    preference_accuracy: z.number().min(0).max(1).optional().openapi({
      description:
        "simpo and orpo: fraction of preference pairs where chosen has higher length-normalized log-prob than rejected.",
    }),
    margin_mean: z.number().optional().openapi({
      description:
        "simpo and orpo: mean reward margin (`beta * (avg_lp_chosen - avg_lp_rejected)`) or log-odds ratio (`log_odds_chosen - log_odds_rejected`).",
    }),
    chosen_reward_mean: z.number().optional().openapi({
      description:
        "simpo and kto: mean implicit reward on chosen / desirable sequences.",
    }),
    rejected_reward_mean: z.number().optional().openapi({
      description:
        "simpo and kto: mean implicit reward on rejected / undesirable sequences.",
    }),
    sft_loss_mean: z.number().optional().openapi({
      description:
        "orpo and kl_anchor: mean SFT negative log-likelihood component.",
    }),
    or_loss_mean: z.number().optional().openapi({
      description: "orpo: mean odds-ratio preference loss component.",
    }),
    kl_ref: z.number().optional().openapi({
      description:
        "kto, npo and kl_anchor: reference divergence diagnostic (batch `z_ref` for kto, mean log-ratio for npo, mean KL penalty for kl_anchor).",
    }),
    ref_diff_max: z.number().min(0).optional().openapi({
      description:
        "kto, npo and kl_anchor: max |logprob - ref_logprob| over trained tokens.",
    }),
  })
  .openapi("TrainerLossMetrics", {
    description:
      "Over the tokens or datums the loss reads. The RL fields come with `importance_sampling`, `ppo`, `cispo`, `dro` and `stable_reinforce`; preference and reference diagnostics come with `simpo`, `orpo`, `kto`, `npo` and `kl_anchor`.",
  });

export const AssistantMessageSchema = z
  .looseObject({
    role: z.literal("assistant"),
    content: z.string(),
    reasoning_content: z.string().optional(),
    tool_calls: z
      .array(
        z.object({
          id: z.string(),
          type: z.literal("function"),
          function: z.object({ name: z.string(), arguments: z.string() }),
        }),
      )
      .optional(),
  })
  .openapi("SampledAssistantMessage", {
    description:
      "The sample parsed with the base's template (reasoning and OpenAI-style tool calls, `arguments` a JSON string), from its tokens decoded with special tokens kept. Unparseable markup stays in `content` and `parsed` is false.",
  });

export const TopLogprobSchema = z
  .object({
    token_id: z.number().int().min(0),
    logprob: z.number(),
  })
  .openapi("TopLogprob");

const SampleSchema = z
  .object({
    tokens: TensorSchema,
    logprobs: TensorSchema,
    top_logprobs: z.array(z.array(TopLogprobSchema)).optional().openapi({
      description:
        "Present when `top_logprobs > 0`: for each sampled token, up to K `(token_id, logprob)` pairs ordered highest logprob first.",
    }),
    text: z.string(),
    finish_reason: z.enum(["stop", "length", "context_full"]).openapi({
      description:
        "stop: a stop token or string; length: `max_tokens` (or, on a `continue`, the room left in `max_seq_len`); context_full: a `continue` with no room left, no tokens.",
    }),
    message: AssistantMessageSchema,
    parsed: z.boolean().openapi({
      description:
        "The reply parsed cleanly (no malformed tool call). False: `message.content` holds the raw text, which an environment gets as text.",
    }),
  })
  .openapi("TrainerSample", {
    description:
      "`tokens` (int32): the sampled tokens, a stop token included. `logprobs` (float32, aligned with them): each token's log-prob in the distribution it was sampled from (the logits over `temperature`, truncated by `top_k` and renormalised over the `top_p` nucleus; at `temperature` 0, the plain log-probs), so importance ratios are exact. At temperature 1, top_p 1 and no top_k it is what `forward` scores, close but not bit-equal.",
  });

const RenderedSchema = z
  .object({
    tokens: TensorSchema,
    weights: TensorSchema,
    truncated: z.boolean(),
    media: z.array(MediaItemSchema).optional(),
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
        lr: z.number().positive().optional().openapi({
          description:
            'The numeric learning rate applied (resolved when `lr: "auto"` was requested).',
        }),
      })
      .openapi("OptimStepResult"),
    z
      .object({
        type: z.literal("sample"),
        results: z.array(
          z.object({
            prompt_tokens: TensorSchema,
            prompt_logprobs: TensorSchema.optional(),
            reset: z.boolean().openapi({
              description:
                "A `continue` whose template rewrote history: `prompt_tokens` are a fresh render, not `tokens` plus a delta (the trajectory starts a new segment). False for other prompts.",
            }),
            samples: z.array(SampleSchema),
          }),
        ),
      })
      .openapi("SampleResult", {
        description:
          "Per prompt: `prompt_tokens` (int32; a chat prompt as rendered with its generation header, a `continue` as `tokens` plus the rendered rest), optional `prompt_logprobs` (float32, length `len(prompt_tokens)`, index 0 is `0.0`, present when `prompt_logprobs: true`), and its samples. Train on `prompt_tokens + tokens`, never on re-rendered messages.",
      }),
    z
      .object({
        type: z.literal("save_state"),
        checkpoint: z.object({
          id: z.string().min(1),
          step: z.number().int().min(0),
          name: nullable(z.string().min(1)).optional(),
          expires_at: nullable(IsoTimestampSchema).optional(),
          metadata: z.record(z.string(), z.unknown()).optional(),
        }),
      })
      .openapi("SaveStateResult"),
    z
      .object({ type: z.literal("export"), artifact: ArtifactSchema })
      .openapi("ExportResult"),
    z
      .object({ type: z.literal("render"), data: z.array(RenderedSchema) })
      .openapi("RenderResult"),
    z
      .object({
        type: z.literal("snapshot"),
        snapshot: z.object({
          seq: z.number().int().min(1),
          step: z.number().int().min(0),
        }),
      })
      .openapi("SnapshotResult"),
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

export const TrainerOpLaneSchema = z
  .enum(["train", "sample"])
  .openapi("TrainerOpLane", {
    description:
      "train: the seq-ordered ops; sample: samples from a snapshot, which take no seq and run between train ops.",
  });

export const TrainerOpSchema = z
  .object({
    id: z.string().min(1).openapi({ description: "`op_` and 24 hex." }),
    trainer_id: z.string().min(1),
    seq: nullable(z.number().int().min(1)).openapi({
      description: "Its place in the train lane; null on the sample lane.",
    }),
    lane: TrainerOpLaneSchema,
    snapshot_seq: nullable(z.number().int().min(1)).openapi({
      description: "A snapshot sample: the snapshot it samples from.",
    }),
    request_key: nullable(z.string()).openapi({
      description: "A snapshot sample's idempotency key.",
    }),
    type: TrainerOpTypeSchema,
    status: TrainerOpStatusSchema,
    result: TrainerOpResultSchema.optional(),
    result_url: nullable(z.string()).openapi({
      description:
        "A result over 256 KiB (forward log-probs, samples): a presigned GET of its JSON, valid 15 minutes. Results are kept 24 hours.",
    }),
    error: nullable(TrainerOpErrorSchema).openapi({
      description:
        "Why it failed: `invalid_datum`, `invalid_continuation`, `trainer_lost` (the worker died; ops after its last saved state are gone), `trainer_closed`, `op_failed`, `result_expired`, `snapshot_released`, `deadline_exceeded`, `result_too_large`.",
    }),
    usage: TrainerUsageSchema,
    compute_ms: nullable(z.number().int().min(0)).openapi({
      description:
        "Worker compute time (a sample-lane op: its batch's, shared by the ops batched together). `started_at` is when the worker took the op, which may be before it ran (prefetch).",
    }),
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
    mode: TrainerModeSchema.default("train"),
    adapter: z.object({
      kind: z.literal("lora"),
      rank: z.number().int(),
      alpha: z.number().int(),
      train_multimodal_projector: z.boolean().optional(),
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
    media_urls: z.record(z.string(), z.string()).optional().openapi({
      description:
        "Short-lived presigned GET URLs for `media_id` blobs referenced by this op.",
    }),
    adapter_url: nullable(z.string()).optional().openapi({
      description:
        "Short-lived presigned GET URL for a hot-swapped LoRA adapter bundle (`checkpoint:<id>` or `artifact:<id>`).",
    }),
    adapter_key: nullable(z.string()).optional().openapi({
      description:
        "Canonical cache key for the hot-swapped adapter (`checkpoint:<id>` or `artifact:<id>`).",
    }),
    adapter_format: nullable(z.string()).optional().openapi({
      description:
        "Bundle format of the hot-swapped adapter (`peft_lora` or `trainer_state`).",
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
    samples: z.number().int().min(0).openapi({
      description:
        "Runnable sample-lane ops queued (their snapshot is live, their deadline not passed): claim them with `samples/claim` between train ops. The long-poll answers early when there are any.",
    }),
    snapshots: z.array(z.number().int().min(1)).openapi({
      description:
        "The trainer's pending and live snapshots: drop any other from memory.",
    }),
  })
  .openapi("TrainerNextOpResponse");

export const SampleClaimRequestSchema = z
  .object({
    ...AttemptShape,
    max_tokens: z.number().int().min(1).openapi({
      description:
        "The batch's budget in worst-case tokens (rows × (prompt + max_tokens)); the first op is taken whatever its size.",
    }),
    gather_ms: z.number().int().min(0).max(500).default(50).openapi({
      description:
        "Wait up to this long for more ops of the same snapshot and generation config while the budget isn't full.",
    }),
  })
  .openapi("TrainerSampleClaimRequest");

export const WorkerSampleOpSchema = z
  .object({
    id: z.string().min(1),
    snapshot_seq: z.number().int().min(1),
    request: nullable(z.record(z.string(), z.unknown())),
    request_url: nullable(z.string()),
    media_urls: z.record(z.string(), z.string()).optional(),
  })
  .openapi("TrainerWorkerSampleOp");

export const MAX_OP_CHUNKS_PER_BATCH = 64;

export const SampleChunkSchema = z
  .strictObject({
    index: z.number().int().min(0),
    delta_tokens: z.array(z.number().int().min(0)).max(512),
    delta_text: z.string().max(16_384),
    delta_logprobs: z.array(z.number()).max(512).optional(),
    done: z.boolean().optional(),
  })
  .openapi("SampleChunk", {
    description:
      "Incremental token delta emitted during a streaming `sample` op.",
  });
export type SampleChunk = z.infer<typeof SampleChunkSchema>;

export const PostOpChunksRequestSchema = z
  .object({
    ...AttemptShape,
    start_seq: z.number().int().min(1).optional(),
    chunks: z.array(SampleChunkSchema).min(1).max(MAX_OP_CHUNKS_PER_BATCH),
  })
  .openapi("TrainerOpChunksRequest");

export const PostOpChunksResponseSchema = z
  .object({ accepted: z.number().int().min(0) })
  .openapi("TrainerOpChunksResponse");

export const SampleClaimResponseSchema = z
  .object({
    ops: z.array(WorkerSampleOpSchema).openapi({
      description:
        "The oldest runnable sample op and the queued ones it batches with (the same snapshot and generation config, none seeded), oldest first, now running for this attempt.",
    }),
  })
  .openapi("TrainerSampleClaimResponse");

export const SampleResultRequestSchema = z
  .object({
    ...AttemptShape,
    status: z.enum(["done", "failed", "requeue"]),
    result: z.record(z.string(), z.unknown()).optional(),
    error: TrainerOpErrorSchema.optional(),
    tokens: z.number().int().min(0).default(0),
    prompt_tokens: z.number().int().min(0).default(0),
    sampled_tokens: z.number().int().min(0).default(0),
    compute_ms: z.number().int().min(0).default(0),
  })
  .openapi("TrainerSampleResultRequest");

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
    prompt_tokens: z.number().int().min(0).default(0),
    sampled_tokens: z.number().int().min(0).default(0),
    step: z.number().int().min(0),
    checkpoint_id: z.string().min(1).optional().openapi({
      description: "save_state: the checkpoint registered for it.",
    }),
    upload_id: z.string().min(1).max(160).optional().openapi({
      description: "export: the uploaded artifact bundle.",
    }),
    manifest: z.record(z.string(), z.unknown()).optional(),
    compute_ms: z.number().int().min(0).default(0),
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
    ttl_s: nullable(CheckpointTtlSchema).optional(),
    metadata: CheckpointMetadataSchema.optional(),
  })
  .openapi("TrainerCheckpointRequest");

export const TrainerCheckpointResponseSchema = z
  .object({
    checkpoint_id: z.string().min(1),
    step: z.number().int().min(0),
    expires_at: nullable(IsoTimestampSchema).optional(),
    metadata: z.record(z.string(), z.unknown()).optional(),
  })
  .openapi("TrainerCheckpointResponse");

export const ParkRequestSchema = z
  .object({
    ...AttemptShape,
    checkpoint_id: nullable(z.string().min(1)).optional(),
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

// -- server-side OpenAI / Anthropic sampling endpoint & session trajectories --

export const CreateTrainerEndpointTokenRequestSchema = z
  .strictObject({
    snapshot_seq: z
      .number()
      .int()
      .min(1)
      .max(MAX_TRAINER_SEQ)
      .optional()
      .openapi({
        description:
          "Optional snapshot seq to bind this token to. When set, the token can only sample from that snapshot.",
      }),
    ttl_s: z.number().int().min(60).max(86_400).default(3600).openapi({
      description:
        "Token lifetime in seconds (60..86400, default 3600). Automatically invalid once the trainer closes.",
    }),
    thinking: z.enum(["auto", "on", "off"]).default("auto").openapi({
      description:
        "Default thinking mode applied to OpenAI/Anthropic requests authenticated with this token.",
    }),
    preserve_thinking: z.boolean().default(false).openapi({
      description:
        "Default preserve_thinking flag applied to multi-turn continuations authenticated with this token.",
    }),
    reasoning_effort: ReasoningEffortSchema.optional(),
  })
  .openapi("CreateTrainerEndpointTokenRequest");
export type CreateTrainerEndpointTokenRequest = z.infer<
  typeof CreateTrainerEndpointTokenRequestSchema
>;

export const TrainerEndpointTokenResponseSchema = z
  .object({
    token: z.string().min(1).openapi({
      description:
        "Short-lived bearer / x-api-key token scoped strictly to OpenAI/Anthropic sampling on this trainer (and optional snapshot).",
    }),
    expires_at: IsoTimestampSchema,
    trainer_id: z.string().min(1),
    snapshot_seq: nullable(z.number().int().min(1)),
    openai_base_url: z.string().min(1).openapi({
      description:
        "OpenAI-compatible base URL (pass as OPENAI_BASE_URL; SDK appends /chat/completions).",
    }),
    anthropic_base_url: z.string().min(1).openapi({
      description:
        "Anthropic-compatible base URL (pass as ANTHROPIC_BASE_URL; SDK appends /v1/messages).",
    }),
  })
  .openapi("TrainerEndpointTokenResponse");
export type TrainerEndpointTokenResponse = z.infer<
  typeof TrainerEndpointTokenResponseSchema
>;

export const TrainerSessionSegmentSchema = z
  .object({
    tokens: TensorSchema,
    weights: TensorSchema,
    sampling_logprobs: TensorSchema,
    turn_ids: TensorSchema,
    media: z.array(MediaItemSchema).optional(),
  })
  .openapi("TrainerSessionSegment", {
    description:
      "One contiguous token segment captured on the trainer's OpenAI/Anthropic sampling endpoint.",
  });
export type TrainerSessionSegment = z.infer<typeof TrainerSessionSegmentSchema>;

export const TrainerSessionTrajectorySchema = z
  .object({
    rollout_id: z.string().min(1),
    session_id: z.string().min(1),
    messages: z.array(z.record(z.string(), z.unknown())),
    tools: nullable(ToolsSchema).optional(),
    segments: z.array(TrainerSessionSegmentSchema),
    turns: z.number().int().min(0),
    finish_reason: z.string(),
    policy: z.record(z.string(), z.unknown()),
    sampling: z.record(z.string(), z.unknown()),
    usage: z.object({
      prompt_tokens: z.number().int().min(0),
      completion_tokens: z.number().int().min(0),
      cost_usd: z.number().min(0),
    }),
    metrics: z.record(z.string(), z.number()),
  })
  .openapi("TrainerSessionTrajectory", {
    description:
      "Token-aligned trajectory captured automatically from OpenAI/Anthropic endpoint turns for a trainer session.",
  });
export type TrainerSessionTrajectory = z.infer<
  typeof TrainerSessionTrajectorySchema
>;

export const TrainerSessionsResponseSchema = z
  .object({
    data: z.array(TrainerSessionTrajectorySchema),
  })
  .openapi("TrainerSessionsResponse");
export type TrainerSessionsResponse = z.infer<
  typeof TrainerSessionsResponseSchema
>;

export const ClearTrainerSessionsResponseSchema = z
  .object({
    cleared: z.number().int().min(0),
  })
  .openapi("ClearTrainerSessionsResponse");
export type ClearTrainerSessionsResponse = z.infer<
  typeof ClearTrainerSessionsResponseSchema
>;
