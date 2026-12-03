import {
  LOW_CONFIDENCE,
  MAX_EXAMPLE_BYTES,
  MAX_RUN_EXAMPLES_BYTES,
  type RunExample,
  type RunExamplesQuery,
} from "../contracts/run-examples.js";
import { invalid } from "../errors.js";

/** Refuses examples over the size bounds (the trainer truncates to them first). */
export const checkExampleSizes = (examples: readonly RunExample[]): void => {
  let total = 0;
  for (const example of examples) {
    const bytes = Buffer.byteLength(JSON.stringify(example), "utf8");
    if (bytes > MAX_EXAMPLE_BYTES) {
      throw invalid(
        "example_too_large",
        `Example '${example.id}' is ${bytes} bytes; each example is limited to ${MAX_EXAMPLE_BYTES} (shorten its messages).`,
      );
    }
    total += bytes;
  }
  if (total > MAX_RUN_EXAMPLES_BYTES) {
    throw invalid(
      "examples_too_large",
      `The run's examples are ${total} bytes; they are limited to ${MAX_RUN_EXAMPLES_BYTES} in all.`,
    );
  }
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
  if (query.class !== undefined && !picked.some((a) => String(a.gold) === query.class)) {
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
    if (needle && !mentions(example, needle)) return false;
    if (decisionQuery) return matchesDecision(example, query);
    if (query.filter) return matchesRouter(example, query.filter, fallback);

    return true;
  });
};
