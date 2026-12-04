import { z } from "@hono/zod-openapi";
import { nullable } from "./common.js";

const score = z.number().nullable();
const count = z.number().int().min(0);
const recipes = (names: string) => ({ description: `Written by: ${names}.` });

export const RouterParetoSummarySchema = z
  .looseObject({
    target_max_drop: z.number(),
    routed_quality: score,
    quality_drop: score,
    quality_drop_ci95: z
      .array(z.number())
      .nullable()
      .openapi({ description: "95% bootstrap interval [low, high]." }),
    offload_rate: score,
    cost_savings_pct: score,
    ece: score,
    threshold: score,
    temperature: z.number(),
  })
  .openapi("RouterParetoSummary", {
    description:
      "Router quality vs. cost on the held-out report fold, against the fallback model. Values are null when no report prompt was scored for every candidate.",
  });

export const DecisionHeadReportSchema = z
  .looseObject({
    type: z.enum(["choice", "noul", "score"]),
    examples: count,
    accuracy: score,
    ece: score,
    temperature: z.number(),
    brier: z.number().optional().openapi(recipes("noul heads")),
    mae: z.number().optional().openapi(recipes("score heads")),
    qwk: score.optional().openapi({
      description:
        "Quadratic weighted kappa of the rounded expected score. Written by: score heads.",
    }),
    auroc: score.optional().openapi(recipes("noul heads")),
    nll: z.number().optional().openapi({
      description: "Negative log-likelihood at the fitted temperature.",
    }),
    init: z.enum(["residual", "cold"]).nullable().optional().openapi({
      description:
        "The head's start: residual (from zero-shot linden-1) or cold (linden-1's logits unused), whichever was better on the selection fold.",
    }),
    zero_shot: z.looseObject({}).optional().openapi({
      description:
        "The same metrics for zero-shot linden-1 on the report fold, as it serves (for comparison).",
    }),
    macro_f1: score.optional(),
    per_option: z
      .record(
        z.string(),
        z.object({
          precision: score,
          recall: score,
          f1: score,
          support: count,
        }),
      )
      .optional(),
    confusion_matrix: z
      .object({
        labels: z.array(z.string()),
        matrix: z.array(z.array(count)),
      })
      .optional(),
  })
  .openapi("DecisionHeadReport");

const curvePoint = z.object({
  epoch: count,
  train_loss: score,
  selection_loss: score,
});

const calibrationBins = z
  .array(
    z.object({
      lo: z.number(),
      hi: z.number(),
      count,
      mean_predicted: score,
      mean_observed: score,
    }),
  )
  .openapi({
    description:
      "Reliability bins on the report fold: equal-width bins of predicted probability, with the mean observed outcome in each.",
  });

const backbone = z.looseObject({
  model: z.string(),
  revision: z.string().nullable().optional(),
  serving_revision: z.string().nullable().optional(),
  layer: count.nullable().optional(),
  frozen: z.boolean(),
  max_seq_len: count.nullable().optional(),
});

const headConfig = z.looseObject({ kind: z.string() });

export const RouterParetoPointSchema = z
  .looseObject({
    policy: z.string().optional(),
    lambda: score.optional(),
    threshold: score.optional(),
    routed_quality: score,
    quality_drop: score,
    offload_rate: score,
    cost_savings_pct: score,
    routed_shares: z.record(z.string(), z.number()).optional(),
  })
  .openapi("RouterParetoPoint");

export const RouterCandidateBreakdownSchema = z
  .looseObject({
    routed_share: score,
    routed_count: count,
    mean_quality: score,
    routed_quality: score,
    mean_cost_usd: score,
    mean_predicted_prob: score,
    temperature: z.number(),
    ece: score,
  })
  .openapi("RouterCandidateBreakdown");

export const RouterReportSchema = z
  .looseObject({
    version: z.literal(1),
    backbone,
    head: headConfig,
    data: z.looseObject({
      records: count,
      prompts: z.object({ train: count, selection: count, report: count }),
      skipped: z.record(z.string(), count).openapi({
        description:
          "Records dropped by reason: no_prompt, unscored (no usable score), not_a_candidate (scores only for other models).",
      }),
      masked_pairs: count.openapi({
        description:
          "(prompt, candidate) pairs without a score: masked out of the loss, not failures.",
      }),
      complete_report_prompts: count,
    }),
    training: z.looseObject({
      lr_grid: z.array(z.number()),
      lr: z.number().nullable(),
      best_epoch: count.nullable(),
      epochs_run: count,
      max_epochs: count.nullable().optional(),
      patience: count.nullable().optional(),
      early_stopped: z.boolean(),
      curves: z.array(
        z.object({ lr: z.number(), epochs: z.array(curvePoint) }),
      ),
    }),
    calibration: z
      .object({
        all: calibrationBins,
        candidates: z.record(z.string(), calibrationBins),
      })
      .nullable(),
  })
  .openapi("RouterReport", {
    description:
      "What a router run trained and how (run-report contract v1, docs/RUN_REPORTS.md). Written by: router.",
  });

export const DecisionQuestionReportSchema = z
  .looseObject({
    type: z.enum(["choice", "noul", "score"]),
    text: z.string().nullable(),
    options: z.array(z.string()),
    option_text: z.record(z.string(), z.string()).optional(),
    levels: z
      .array(z.union([z.string(), z.number()]))
      .optional()
      .openapi({
        description:
          "Score questions trained from a schema: each level's native value, in order (what the SDKs check a schema's scale against).",
      }),
    examples: z.object({ train: count, selection: count, report: count }),
    labels: z.object({
      train: z.record(z.string(), count),
      report: z.record(z.string(), count),
    }),
    training: z
      .looseObject({
        init: z.enum(["residual", "cold"]),
        lr: z.number().nullable(),
        best_epoch: count.nullable(),
        epochs_run: count,
        patience: count.nullable().optional(),
        early_stopped: z.boolean(),
        zero_shot_selection_loss: score,
        selection_loss: score,
        curves: z.array(
          z.object({
            init: z.enum(["residual", "cold"]),
            lr: z.number(),
            epochs: z.array(curvePoint),
          }),
        ),
      })
      .nullable(),
    calibration: calibrationBins.nullable(),
  })
  .openapi("DecisionQuestionReport");

export const DecisionReportSchema = z
  .looseObject({
    version: z.literal(1),
    backbone,
    head: headConfig,
    data: z.looseObject({
      records: count,
      skipped: z.record(z.string(), count),
    }),
    questions: z.record(z.string(), DecisionQuestionReportSchema),
  })
  .openapi("DecisionReport", {
    description:
      "What a decision run trained and how (run-report contract v1, docs/RUN_REPORTS.md). Written by: decision.",
  });

export const RetrievalMetricsSchema = z
  .looseObject({
    recall_at_1: score,
    recall_at_5: score,
    recall_at_10: score,
    ndcg_at_10: score.optional(),
    mrr: score,
  })
  .openapi("RetrievalMetrics");

/**
 * Held-out evaluation report written by the trainer (`eval_report.json`): a
 * common core from the shared training loop plus recipe-specific fields.
 * Unknown keys are kept so newer trainers stay readable.
 */
export const EvalReportSchema = z
  .looseObject({
    metric_name: z.string().openapi({
      description:
        "Selection metric: eval_loss (sft, router, decision, off-policy distill, pointwise-only reward), preference_accuracy (dpo, reward), eval_kl (cartridge, on-policy distill), mrr (embedding), eval_reward (grpo).",
    }),
    metric_mode: z.enum(["min", "max"]).optional().openapi({
      description:
        "Direction of metric_name: min (lower is better: eval_loss, eval_kl) or max (higher is better: preference_accuracy, mrr, eval_reward). best_step and the pinned best checkpoint follow it.",
    }),
    selected_step: count,
    best_step: count.nullable(),
    final_step: count,
    train_records: count,
    eval_records: count,
    warnings: z.array(z.string()),

    eval_loss: score
      .optional()
      .openapi(recipes("sft, dpo, router, decision, distill, reward")),
    eval_token_accuracy: score.optional().openapi(recipes("sft, distill")),
    trained_token_fraction: z.number().optional().openapi(recipes("sft")),
    train_examples: count.optional().openapi(recipes("sft, distill")),
    eval_examples: count
      .optional()
      .openapi(recipes("sft, router, decision, distill")),
    selection_examples: count.optional().openapi(recipes("router, decision")),
    truncated: count.optional().openapi(recipes("sft, dpo")),

    preference_accuracy: score.optional().openapi({
      description:
        "Share of held-out pairs whose chosen answer outscores the rejected one. Written by: dpo, reward.",
    }),
    reward_margin: score.optional().openapi(recipes("dpo, reward")),
    beta: z.number().optional().openapi(recipes("dpo")),
    train_pairs: count.optional().openapi(recipes("dpo, embedding, reward")),
    eval_pairs: count.optional().openapi(recipes("dpo, embedding, reward")),
    dropped_records: count
      .optional()
      .openapi(recipes("dpo, embedding, reward")),
    train_points: count.optional().openapi(recipes("reward (pointwise)")),
    eval_points: count.optional().openapi(recipes("reward (pointwise)")),
    pointwise_brier: score.optional().openapi({
      description:
        "Mean squared error of sigmoid(reward) against the held-out scores. Written by: reward (pointwise).",
    }),

    eval_kl: score.optional().openapi(recipes("cartridge, distill")),
    base_kl: score.optional().openapi({
      description:
        "Held-out KL of the untrained student to the teacher. Written by: distill (on-policy).",
    }),
    no_context_kl: score.optional().openapi(recipes("cartridge")),
    kl_reduction: score.optional().openapi(recipes("cartridge, distill")),
    num_tokens: count.optional().openapi(recipes("cartridge")),
    teacher: z.string().optional().openapi(recipes("cartridge, distill")),
    rollout: z
      .enum(["on_policy", "off_policy"])
      .optional()
      .openapi(recipes("distill")),

    candidates: z.array(z.string()).optional().openapi(recipes("router")),
    fallback_model: z.string().optional().openapi(recipes("router")),
    fallback_quality: score.optional().openapi(recipes("router")),
    routes_any_traffic: z.boolean().optional().openapi(recipes("router")),
    pareto_summary: RouterParetoSummarySchema.optional(),
    selection_eval_loss: score.optional().openapi(recipes("router")),
    pareto_curve: z.array(RouterParetoPointSchema).optional().openapi({
      description:
        "The quality-vs-cost frontier on the report fold (at most 25 points). Written by: router.",
    }),
    candidate_breakdown: z
      .record(z.string(), RouterCandidateBreakdownSchema)
      .optional()
      .openapi(recipes("router")),
    baselines: z
      .record(z.string(), z.record(z.string(), z.unknown()))
      .nullable()
      .optional()
      .openapi({
        description:
          "fallback (always the fallback model), router and oracle (the cheapest candidate keeping the fallback's score) on the report fold. Written by: router.",
      }),
    router: RouterReportSchema.optional(),
    decision: DecisionReportSchema.optional(),

    ece: score.optional().openapi(recipes("decision")),
    heads: z
      .record(z.string(), nullable(DecisionHeadReportSchema))
      .optional()
      .openapi(recipes("decision (one entry per question)")),

    recall_at_1: score.optional().openapi(recipes("embedding")),
    recall_at_5: score.optional().openapi(recipes("embedding")),
    recall_at_10: score.optional().openapi(recipes("embedding")),
    ndcg_at_10: score.optional().openapi(recipes("embedding")),
    mrr: score.optional().openapi(recipes("embedding")),
    corpus_size: count.optional().openapi(recipes("embedding")),
    baseline: nullable(RetrievalMetricsSchema).optional().openapi({
      description:
        "Retrieval metrics of the untrained base encoder. Written by: embedding.",
    }),

    eval_reward: score.optional().openapi(recipes("grpo")),
    eval_pass_at_1: score.optional().openapi(recipes("grpo")),
    baseline_reward: score.optional().openapi({
      description:
        "Held-out reward of the initial policy before GRPO updates. Written by: grpo.",
    }),
    baseline_pass_at_1: score.optional().openapi({
      description:
        "Held-out pass@1 of the initial policy before GRPO updates. Written by: grpo.",
    }),
    final_train_reward: score.optional().openapi(recipes("grpo")),
    mean_train_reward: score.optional().openapi(recipes("grpo")),
    zero_var_skip_rate: score.optional().openapi(recipes("grpo")),
    mean_completion_tokens: score.optional().openapi(recipes("grpo")),
    mean_kl_ref: score.optional().openapi(recipes("grpo")),
    validator: z.string().optional().openapi(recipes("grpo")),
    advantage: z.string().optional().openapi(recipes("grpo")),
    group_size: count.optional().openapi(recipes("grpo")),
    kl_coef: z.number().optional().openapi(recipes("grpo")),
    clip_low: z.number().optional().openapi(recipes("grpo")),
    clip_high: z.number().optional().openapi(recipes("grpo")),
  })
  .openapi("EvalReport");

export type EvalReport = z.infer<typeof EvalReportSchema>;

/**
 * Report data a run may add beyond the shared core (run report contract v1,
 * docs/RUN_REPORTS.md). On completion each is checked on its own: one that
 * doesn't match, or a router/decision section over MAX_REPORT_SECTION_BYTES,
 * is dropped with a warning and never fails the run.
 */
export const OPTIONAL_REPORT_SECTIONS = {
  router: RouterReportSchema,
  decision: DecisionReportSchema,
  pareto_curve: z.array(RouterParetoPointSchema),
  candidate_breakdown: z.record(z.string(), RouterCandidateBreakdownSchema),
  baselines: z.record(z.string(), z.record(z.string(), z.unknown())).nullable(),
} as const;

/** The most a router or decision section may take (it is returned with every run). */
export const MAX_REPORT_SECTION_BYTES = 64 * 1024;

const lenient = z.unknown().optional().openapi({
  description:
    "Checked against EvalReport on completion; a value that doesn't match is dropped with a warning.",
});

/** What a worker sends: the optional report sections are checked by the server, not the request schema. */
export const CompletionEvalReportSchema = EvalReportSchema.extend({
  router: lenient,
  decision: lenient,
  pareto_curve: lenient,
  candidate_breakdown: lenient,
  baselines: lenient,
}).openapi("CompletionEvalReport", {
  description:
    "EvalReport as a worker sends it on completion. Optional sections that don't match the contract (or exceed 64 KiB) are dropped with a warning instead of failing the run.",
});
