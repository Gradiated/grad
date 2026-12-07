import type { z } from "@hono/zod-openapi";

import {
  MAX_REPORT_SECTION_BYTES,
  OPTIONAL_REPORT_SECTIONS,
  type EvalReport,
} from "../contracts/eval-report.js";
import {
  LOW_CONFIDENCE,
  MAX_EXAMPLE_BYTES,
  MAX_RUN_EXAMPLES,
  MAX_RUN_EXAMPLES_BYTES,
  RunExampleSchema,
  type RunExample,
  type RunExamplesQuery,
} from "../contracts/run-examples.js";

const bytesOf = (value: unknown): number =>
  Buffer.byteLength(JSON.stringify(value), "utf8");

const issueOf = (error: z.ZodError): string => {
  const first = error.issues[0];
  if (!first) return "it doesn't match the run report contract";
  const path = first.path.length ? `${first.path.join(".")}: ` : "";

  return `${path}${first.message}`;
};

// Older router checkpoints had no loss curves in their task state. Keep the
// existing report shape when their worker sends null or omits training data.
const routerWithoutTraining = (
  value: unknown,
): value is Record<string, unknown> =>
  typeof value === "object" &&
  value !== null &&
  !Array.isArray(value) &&
  (value as Record<string, unknown>).training == null;

/**
 * A completed run's optional report data, checked piece by piece: a section
 * or example that doesn't match the run report contract, or is over its
 * bound, is dropped with a warning. Optional data never fails a run.
 */
export const sanitizeRunReport = (
  report: Record<string, unknown> | null | undefined,
  rawExamples: readonly unknown[] | undefined,
): {
  report: EvalReport | null | undefined;
  examples: RunExample[];
  warnings: string[];
} => {
  const warnings: string[] = [];
  let out = report;
  if (report) {
    const kept: Record<string, unknown> = { ...report };
    for (const [key, schema] of Object.entries(OPTIONAL_REPORT_SECTIONS)) {
      const section = kept[key];
      if (section === undefined) continue;
      const legacyRouter =
        key === "router" && routerWithoutTraining(section) ? section : null;
      const parsed = schema.safeParse(
        legacyRouter
          ? {
              ...legacyRouter,
              training: {
                lr_grid: [],
                lr: null,
                best_epoch: null,
                epochs_run: 0,
                early_stopped: false,
                curves: [],
              },
            }
          : section,
      );
      if (!parsed.success) {
        delete kept[key];
        warnings.push(
          `The run report's ${key} section was dropped: ${issueOf(parsed.error)}.`,
        );
        continue;
      }
      if (
        (key === "router" || key === "decision") &&
        bytesOf(parsed.data) > MAX_REPORT_SECTION_BYTES
      ) {
        delete kept[key];
        warnings.push(
          `The run report's ${key} section was dropped: it is over ${MAX_REPORT_SECTION_BYTES / 1024} KiB.`,
        );
        continue;
      }
      kept[key] = parsed.data;
      if (legacyRouter) {
        warnings.push(
          "The router report contains no saved head-training curves.",
        );
      }
    }
    out = kept;
  }

  const examples: RunExample[] = [];
  let invalid = 0;
  let oversized = 0;
  let overflow = 0;
  let total = 0;
  for (const raw of rawExamples ?? []) {
    const parsed = RunExampleSchema.safeParse(raw);
    if (!parsed.success) {
      invalid++;
      continue;
    }
    const bytes = bytesOf(parsed.data);
    if (bytes > MAX_EXAMPLE_BYTES) {
      oversized++;
      continue;
    }
    if (
      examples.length >= MAX_RUN_EXAMPLES ||
      total + bytes > MAX_RUN_EXAMPLES_BYTES
    ) {
      overflow++;
      continue;
    }
    total += bytes;
    examples.push(parsed.data);
  }
  if (invalid)
    warnings.push(
      `${invalid} held-out examples were dropped: they don't match the run report contract.`,
    );
  if (oversized)
    warnings.push(
      `${oversized} held-out examples were dropped: each is limited to ${MAX_EXAMPLE_BYTES / 1024} KiB.`,
    );
  if (overflow)
    warnings.push(
      `${overflow} held-out examples were dropped: a run keeps at most ${MAX_RUN_EXAMPLES} examples and ${MAX_RUN_EXAMPLES_BYTES / 1024 / 1024} MiB.`,
    );

  if (out && warnings.length) {
    const prior = Array.isArray(out.warnings)
      ? (out.warnings as unknown[]).map(String)
      : [];
    out = { ...out, warnings: [...prior, ...warnings] };
  }

  return { report: out as EvalReport | null | undefined, examples, warnings };
};

const mentions = (example: RunExample, needle: string): boolean =>
  (example.record_id ?? "").toLowerCase().includes(needle) ||
  example.messages.some((m) => m.content.toLowerCase().includes(needle));

const matchesRouter = (
  example: RunExample,
  filter: RunExamplesQuery["filter"],
  fallback: string | null,
): boolean => {
  const r = example.router;
  if (!r) return false;
  switch (filter) {
    case "disagree":
      return r.oracle !== null && r.pick !== r.oracle;
    case "cheap":
      return fallback !== null && r.pick !== fallback;
    case "strong":
      return fallback !== null && r.pick === fallback;
    case "quality_lost":
      return r.quality_kept === false;
    default:
      return false;
  }
};

const matchesDecision = (
  example: RunExample,
  query: RunExamplesQuery,
): boolean => {
  const answers = example.decision?.answers;
  if (!answers) return false;
  const picked = query.question
    ? [answers[query.question]].filter((a) => a !== undefined)
    : Object.values(answers);
  if (picked.length === 0) return false;
  if (
    query.class !== undefined &&
    !picked.some((a) => String(a.gold) === query.class)
  ) {
    return false;
  }
  switch (query.filter) {
    case "wrong":
      return picked.some((a) => !a.correct);
    case "low_confidence":
      return picked.some((a) => a.confidence < LOW_CONFIDENCE);
    case undefined:
      return true;
    default:
      return false;
  }
};

/** The examples matching a query, in stored order. */
export const filterExamples = (
  examples: readonly RunExample[],
  query: RunExamplesQuery,
  fallback: string | null,
): RunExample[] => {
  const needle = query.q?.toLowerCase();
  const decisionQuery =
    query.question !== undefined ||
    query.class !== undefined ||
    query.filter === "wrong" ||
    query.filter === "low_confidence";

  return examples.filter((example) => {
    if (query.fold !== undefined && example.fold !== query.fold) return false;
    if (query.example_id !== undefined && example.id !== query.example_id)
      return false;
    if (needle && !mentions(example, needle)) return false;
    if (query.pick !== undefined && example.router?.pick !== query.pick) {
      return false;
    }
    if (decisionQuery) return matchesDecision(example, query);
    if (query.filter) return matchesRouter(example, query.filter, fallback);

    return true;
  });
};
