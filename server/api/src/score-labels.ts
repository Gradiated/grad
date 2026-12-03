import { invalid } from "./errors.js";

/**
 * Which level of a score question a training label names: the planner's copy of
 * server/trainer/grad_trainer/score_labels.py (same rules, same tests). One module on
 * purpose: grad #62 owns the canonical helper (validateScoreNumber, with score_range); when
 * it lands, scoreLabelValid delegates to it with a one-line import.
 *
 * - With `levels` (a DecisionModelRecipe(schema=...) question: each level's native value), a
 *   label is the level with that value: 3 (or "3") is the level whose value is 3, "low" the
 *   level "low", whatever the levels' descriptions.
 * - Without it, a number is the level of that name (3 is level "3" of a 1-5 rating), and the
 *   level at that index only when no level name is a number; a string is a level name, or an
 *   index written as digits.
 */

/** A level name that reads as a number: digits with an optional sign and decimals (no "0x10", "1_000", "1e3" or spaces). */
export const NUMBER_NAME = /^-?[0-9]+(?:\.[0-9]+)?$/;

const canonical = (value: unknown): string => {
  if (value === null || typeof value !== "object")
    return JSON.stringify(value) ?? "null";
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  const entries = Object.entries(value as Record<string, unknown>).sort(
    ([a], [b]) => (a < b ? -1 : a > b ? 1 : 0),
  );
  return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${canonical(v)}`).join(",")}}`;
};

/** A level as text: a string as written, anything else as compact sorted JSON (Python: json.dumps(sort_keys=True, separators=(",", ":"))). */
export const levelName = (level: unknown): string =>
  typeof level === "string" ? level : canonical(level);

const key = (value: unknown): string => {
  if (typeof value === "boolean") return `b:${value}`;
  if (typeof value === "number" && Number.isFinite(value)) return `n:${value}`;
  if (typeof value === "string" && NUMBER_NAME.test(value))
    return `n:${Number(value)}`;
  return `s:${levelName(value)}`;
};

/** `levels` of a score question: `count` distinct strings or numbers. */
export const checkLevels = (
  levels: unknown,
  count: number,
  name: string,
  where: "recipe" | "record" = "recipe",
): (string | number)[] => {
  const ok =
    Array.isArray(levels) &&
    levels.length === count &&
    levels.every(
      (v) =>
        typeof v === "string" || (typeof v === "number" && Number.isFinite(v)),
    ) &&
    new Set(levels.map(key)).size === levels.length;
  if (!ok) {
    const message = `score question '${name}': levels must be ${count} distinct strings or numbers, one per level.`;
    throw where === "recipe"
      ? invalid("recipe_param_invalid", `recipe.questions: ${message}`)
      : invalid(
          "invalid_decision_schema",
          `Score question '${name}': levels must be ${count} distinct strings or numbers, one per level.`,
        );
  }

  return levels as (string | number)[];
};

/** Whether `answer` names a level of a score question with these level names (and `levels`). */
export const scoreLabelValid = (
  names: readonly string[],
  levels: readonly unknown[] | undefined,
  answer: unknown,
): boolean => {
  // NaN and Infinity name no level (JSON can't carry them; String(NaN) would match a level "NaN").
  if (typeof answer === "number" && !Number.isFinite(answer)) return false;
  if (levels !== undefined)
    return levels.some((level) => key(level) === key(answer));
  const numericNames = names.some((n) => NUMBER_NAME.test(n));
  if (typeof answer === "number") {
    if (names.includes(String(answer))) return true;
    return (
      !numericNames &&
      Number.isInteger(answer) &&
      answer >= 0 &&
      answer < names.length
    );
  }
  if (typeof answer === "string") {
    if (names.includes(answer)) return true;
    return (
      !numericNames && /^[0-9]+$/.test(answer) && Number(answer) < names.length
    );
  }

  return false;
};

/** Released before #68, a number was the level at that index; with numeric names that aren't 0..K-1 it now names a level. */
export const numericNamesShift = (names: readonly string[]): boolean =>
  names.some((n) => NUMBER_NAME.test(n)) &&
  names.some((n, i) => n !== String(i));
