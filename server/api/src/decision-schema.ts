import type { DatasetRecord } from "./contracts.js";
import { invalid } from "./errors.js";

/**
 * recipe.questions: the decision questions a DecisionModelRecipe trains, from the
 * caller's schema (every SDK's `DecisionModelRecipe(schema=...)` sends them). Records
 * without their own `questions` are asked these; their `expected_output` keys are the
 * question names. recipes/decision.py applies the same rules.
 */

export const MAX_DECISION_QUESTIONS = 64;
const MAX_OPTIONS = 255;

export type DecisionQuestionSpec = {
  type: "choice" | "noul" | "score";
  instructions?: unknown;
  criteria?: unknown;
};

/** The trained shape of a question: its type and options (choice names, noul true/false, score 0..K-1). */
type Shape = {
  type: DecisionQuestionSpec["type"];
  options: string[];
  levels: string[];
};

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

const bad = (message: string) =>
  invalid("recipe_param_invalid", `recipe.questions: ${message}`);

/** Validates recipe.questions; returns them in the caller's order, choice criteria as an object. */
export const normalizeDecisionQuestions = (
  raw: unknown,
): Record<string, DecisionQuestionSpec> => {
  if (!isRecord(raw)) throw bad("must map question names to questions.");
  const names = Object.keys(raw);
  if (names.length < 1 || names.length > MAX_DECISION_QUESTIONS) {
    throw bad(
      `must name 1 to ${MAX_DECISION_QUESTIONS} questions; got ${names.length}.`,
    );
  }
  const out: Record<string, DecisionQuestionSpec> = {};
  for (const name of names) {
    if (name.length < 1 || name.length > 200 || name.includes(".")) {
      throw bad(
        `question name '${name}' must be 1 to 200 characters without '.'.`,
      );
    }
    const q = raw[name];
    if (!isRecord(q)) throw bad(`question '${name}' must be an object.`);
    const extra = Object.keys(q).filter(
      (k) => !["type", "instructions", "criteria"].includes(k),
    );
    if (extra.length)
      throw bad(
        `question '${name}' has unknown fields ${extra.join(", ")} (type, instructions, criteria).`,
      );
    const { type, instructions } = q;
    let criteria = q.criteria;
    if (type === "choice") {
      if (Array.isArray(criteria))
        criteria = Object.fromEntries(criteria.map((c) => [String(c), null]));
      if (
        !isRecord(criteria) ||
        Object.keys(criteria).length < 2 ||
        Object.keys(criteria).length > MAX_OPTIONS
      ) {
        throw bad(
          `choice question '${name}' needs 2 to ${MAX_OPTIONS} options.`,
        );
      }
    } else if (type === "score") {
      if (
        !Array.isArray(criteria) ||
        criteria.length < 2 ||
        criteria.length > MAX_OPTIONS
      ) {
        throw bad(
          `score question '${name}' needs an ordered list of 2 to ${MAX_OPTIONS} levels.`,
        );
      }
    } else if (type === "noul") {
      if (criteria !== undefined && criteria !== null) {
        if (
          !isRecord(criteria) ||
          Object.keys(criteria).some((k) => k !== "true" && k !== "false")
        ) {
          throw bad(
            `yes/no question '${name}' may only describe 'true' and 'false'.`,
          );
        }
      }
    } else {
      throw bad(
        `question '${name}' has type ${JSON.stringify(type)}; use choice, noul or score.`,
      );
    }
    out[name] = {
      type,
      ...(instructions === undefined ? {} : { instructions }),
      ...(criteria === undefined || criteria === null ? {} : { criteria }),
    };
  }

  return out;
};

const shapeOf = (q: DecisionQuestionSpec): Shape => {
  if (q.type === "choice")
    return {
      type: q.type,
      options: Object.keys(q.criteria as object),
      levels: [],
    };
  if (q.type === "noul")
    return { type: q.type, options: ["true", "false"], levels: [] };
  const levels = (q.criteria as unknown[]).map((l) =>
    typeof l === "string" ? l : JSON.stringify(l),
  );

  return { type: q.type, options: levels.map((_, i) => String(i)), levels };
};

/** An answer recipes/decision.py encode_answer accepts for this question. */
const validAnswer = (shape: Shape, answer: unknown): boolean => {
  if (shape.type === "noul")
    return (
      typeof answer === "boolean" ||
      (typeof answer === "number" && answer >= 0 && answer <= 1)
    );
  if (shape.type === "score") {
    // A number is the level of that name (3 is level "3"); only when no level name is a
    // number is it the level at that index (recipes/decision.py encode_answer).
    if (typeof answer === "number") {
      if (shape.levels.includes(String(answer))) return true;
      const numericNames = shape.levels.some(
        (l) => l.trim() !== "" && Number.isFinite(Number(l)),
      );
      return (
        !numericNames &&
        Number.isInteger(answer) &&
        answer >= 0 &&
        answer < shape.levels.length
      );
    }
    return typeof answer === "string" && shape.levels.includes(answer);
  }

  return shape.options.includes(String(answer));
};

/**
 * Plan-time label checks against recipe.questions, before any GPU time: answers to
 * questions the schema doesn't have, or that aren't one of a question's options (or
 * of the right type), are errors; unanswered questions are counted (they're masked
 * out of training).
 */
export const checkDecisionLabels = (
  records: readonly DatasetRecord[],
  questions: Record<string, DecisionQuestionSpec>,
): { errors: string[]; unanswered: number } => {
  const shapes = Object.fromEntries(
    Object.entries(questions).map(([name, q]) => [name, shapeOf(q)]),
  );
  const unknown = new Map<string, number>();
  const invalidAnswers = new Map<string, { count: number; example: unknown }>();
  let unanswered = 0;

  for (const record of records) {
    if (isRecord(record.questions)) continue; // A record's own questions are checked by the trainer.
    const expected = isRecord(record.expected_output)
      ? record.expected_output
      : {};
    for (const [name, answer] of Object.entries(expected)) {
      const shape = shapes[name];
      if (!shape) {
        unknown.set(name, (unknown.get(name) ?? 0) + 1);
        continue;
      }
      if (answer !== null && !validAnswer(shape, answer)) {
        const seen = invalidAnswers.get(name);
        invalidAnswers.set(name, {
          count: (seen?.count ?? 0) + 1,
          example: seen?.example ?? answer,
        });
      }
    }
    for (const name of Object.keys(shapes)) {
      if (expected[name] === undefined || expected[name] === null)
        unanswered += 1;
    }
  }

  const errors = [
    ...[...unknown].map(
      ([name, n]) =>
        `${n} records answer '${name}', which isn't a question in the schema (${Object.keys(shapes).join(", ")})`,
    ),
    ...[...invalidAnswers].map(
      ([name, { count, example }]) =>
        `${count} records answer '${name}' with a value that isn't one of its options ${JSON.stringify(shapes[name]!.type === "score" ? shapes[name]!.levels : shapes[name]!.options)} (e.g. ${JSON.stringify(example)})`,
    ),
  ];

  return { errors, unanswered };
};

/** A record's questions: its own, else the schema's. */
export const recordQuestions = (
  record: DatasetRecord,
  questions: Record<string, DecisionQuestionSpec> | undefined,
): Record<string, unknown> =>
  isRecord(record.questions) ? record.questions : (questions ?? {});
