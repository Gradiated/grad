import { z } from "@hono/zod-openapi";

import { NextCursorSchema } from "./common.js";

/** Bounds on a run's held-out examples (docs/RUN_REPORTS.md); the trainer truncates to them. */
export const MAX_RUN_EXAMPLES = 500;
export const MAX_EXAMPLE_MESSAGES = 24;
export const MAX_EXAMPLE_CONTENT_CHARS = 4000;
export const MAX_EXAMPLE_BYTES = 32 * 1024;
export const MAX_RUN_EXAMPLES_BYTES = 4 * 1024 * 1024;

/** Below this confidence a decision answer counts as low confidence (`filter=low_confidence`). */
export const LOW_CONFIDENCE = 0.6;

const probability = z.number().min(0).max(1);
const label = z.union([z.string().max(200), z.number(), z.boolean()]);

export const RouterExampleSchema = z
  .object({
    scores: z.record(z.string(), z.number()).openapi({
      description:
        "Each candidate's recorded score (the label); a candidate left out was not scored and was masked.",
    }),
    probabilities: z.record(z.string(), probability).openapi({
      description: "Calibrated predicted success probability per candidate.",
    }),
    pick: z.string().openapi({
      description:
        "The candidate the router picks at the run's threshold or lambda.",
    }),
    oracle: z.string().nullable().openapi({
      description:
        "The cheapest candidate keeping the fallback's score (null unless every candidate was scored).",
    }),
    quality_kept: z.boolean().nullable().openapi({
      description:
        "scores[pick] >= scores[fallback] (null when either is unscored).",
    }),
    cheaper: z.boolean().nullable().openapi({
      description:
        "The pick costs less than the fallback (null without prices).",
    }),
  })
  .openapi("RouterExample");

export const DecisionAnswerSchema = z
  .object({
    gold: label,
    gold_soft: probability.optional().openapi({
      description: "Yes/no questions with a soft label: the label itself.",
    }),
    predicted: label,
    probabilities: z.record(z.string(), probability),
    confidence: probability,
    expected: z.number().optional().openapi({
      description: "Score questions: the expected level index, sum(i * p_i).",
    }),
    correct: z.boolean(),
  })
  .openapi("DecisionAnswer");

export const DecisionExampleSchema = z
  .object({
    answers: z.record(z.string(), DecisionAnswerSchema).openapi({
      description: "The questions this record answered.",
    }),
  })
  .openapi("DecisionExample");

export const ExampleMessageSchema = z
  .object({
    role: z.string().min(1).max(40),
    content: z.string().max(MAX_EXAMPLE_CONTENT_CHARS + 64),
  })
  .openapi("ExampleMessage");

export const RunExampleSchema = z
  .object({
    id: z.string().min(1).max(64),
    record_id: z.string().max(512).nullable(),
    session_id: z.string().max(512).nullable().default(null),
    fold: z.enum(["report", "selection"]),
    messages: z.array(ExampleMessageSchema).max(MAX_EXAMPLE_MESSAGES),
    truncated: z.boolean().default(false).openapi({
      description: "Messages were dropped or shortened to fit the bounds.",
    }),
    router: RouterExampleSchema.nullable().default(null),
    decision: DecisionExampleSchema.nullable().default(null),
  })
  .openapi("RunExample", {
    description:
      "One held-out example with the trained model's prediction (router and decision runs), bounded in size: long messages are shortened.",
  });

export type RunExample = z.infer<typeof RunExampleSchema>;

export const RUN_EXAMPLE_FILTERS = [
  "disagree",
  "cheap",
  "strong",
  "quality_lost",
  "wrong",
  "low_confidence",
] as const;

export const RunExamplesQuerySchema = z.object({
  limit: z.coerce.number().int().min(1).max(MAX_RUN_EXAMPLES).default(50),
  cursor: z.string().min(1).max(64).optional(),
  fold: z.enum(["selection", "report"]).optional().openapi({
    description:
      "Only the tuning (selection) or final evaluation (report) fold.",
  }),
  example_id: z.string().min(1).max(200).optional().openapi({
    description: "Only the example with this exact ID from a previous page.",
  }),
  q: z.string().min(1).max(200).optional().openapi({
    description: "Case-insensitive text in a message or the record id.",
  }),
  filter: z.enum(RUN_EXAMPLE_FILTERS).optional().openapi({
    description:
      "Router: disagree (the pick isn't the oracle's), cheap (not sent to the fallback), strong (sent to the fallback), quality_lost. Decision: wrong, low_confidence (confidence below 0.6); with `question`, only that question's answer counts.",
  }),
  pick: z.string().min(1).max(200).optional().openapi({
    description:
      "Router runs: only examples the router sent to this model. Combines with `filter`.",
  }),
  question: z.string().min(1).max(200).optional().openapi({
    description: "Decision runs: only examples answering this question.",
  }),
  class: z.string().min(1).max(200).optional().openapi({
    description: "With `question`: only examples whose label is this option.",
  }),
});

export type RunExamplesQuery = z.infer<typeof RunExamplesQuerySchema>;

export const RunExamplesPageSchema = z
  .object({
    run_id: z.string(),
    available: z.boolean().openapi({
      description:
        "Whether the run recorded examples: false for other recipes, unfinished runs and runs from before examples existed.",
    }),
    total: z.number().int().min(0).openapi({
      description: "Examples matching the filters (all pages).",
    }),
    data: z.array(RunExampleSchema),
    next_cursor: NextCursorSchema,
  })
  .openapi("RunExamplesPage");

export type RunExamplesPage = z.infer<typeof RunExamplesPageSchema>;
