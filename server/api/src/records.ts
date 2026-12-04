import {
  messageText,
  type ChatMessage,
  type DatasetRecord,
  type RecipeKind,
} from "./contracts.js";
import { invalid } from "./errors.js";

const asMessages = (
  value: string | ChatMessage[] | undefined,
  role: ChatMessage["role"],
): ChatMessage[] => {
  if (value === undefined) return [];
  if (typeof value === "string") return [{ role, content: value }];

  return value;
};

const hasAssistantTarget = (messages: readonly ChatMessage[]): boolean =>
  messages.some(
    (m) =>
      m.role === "assistant" &&
      (messageText(m).trim().length > 0 || (m.tool_calls?.length ?? 0) > 0),
  );

const expectedText = (expected: unknown): string | null => {
  if (typeof expected === "string") return expected;
  if (expected && typeof expected === "object") {
    const obj = expected as Record<string, unknown>;
    if (typeof obj.content === "string") return obj.content;
    if (typeof obj.label === "string") return obj.label;
  }

  return null;
};

const assistantTurn = (content: string): ChatMessage => ({
  role: "assistant",
  content,
});

const isObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

/** JSON with sorted keys and no spaces: the trainer's `json.dumps(sort_keys=True, separators=(",", ":"))`. */
const sortedJson = (value: unknown): string => {
  if (Array.isArray(value)) return `[${value.map(sortedJson).join(",")}]`;
  if (isObject(value)) {
    return `{${Object.keys(value)
      .sort()
      .map((k) => `${JSON.stringify(k)}:${sortedJson(value[k])}`)
      .join(",")}}`;
  }

  return JSON.stringify(value);
};

/** Turns from a message, a list of messages or `{messages}`; null when it isn't one (trainer `as_messages`). */
const turnsOf = (value: unknown): ChatMessage[] | null => {
  if (typeof value === "string") return [assistantTurn(value)];
  if (Array.isArray(value)) {
    const out: ChatMessage[] = [];
    for (const item of value) {
      const turns = turnsOf(item);
      if (turns === null) return null;
      out.push(...turns);
    }

    return out;
  }
  if (isObject(value)) {
    if ("role" in value) return [value as ChatMessage];
    if (typeof value.content === "string")
      return [assistantTurn(value.content)];
    if (Array.isArray(value.messages)) return turnsOf(value.messages);
  }

  return null;
};

/**
 * The assistant answer an `expected_output` stands for (a gold answer or a
 * synced correction), or `[]` when it isn't one. Mirrors the trainer's
 * `recipes/data.py::expected_turns`: a string, a number, a message, a list of
 * messages or `{messages}` map directly; a one-key object with a string value
 * (`{"answer": ...}`) is that string; any other object is its JSON.
 */
const expectedTurns = (value: unknown): ChatMessage[] => {
  if (value === null || value === undefined || typeof value === "boolean") {
    return [];
  }
  if (typeof value === "number") return [assistantTurn(String(value))];
  if (typeof value === "string") {
    return value.trim() ? [assistantTurn(value)] : [];
  }
  let turns: ChatMessage[] | null = null;
  if (isObject(value)) {
    const entries = Object.entries(value);
    if (
      "role" in value ||
      Array.isArray(value.messages) ||
      typeof value.content === "string"
    ) {
      turns = turnsOf(value);
    } else if (entries.length === 1 && typeof entries[0]?.[1] === "string") {
      return expectedTurns(entries[0][1]);
    } else if (entries.length === 0) {
      return [];
    } else {
      return [assistantTurn(sortedJson(value))];
    }
  } else if (Array.isArray(value)) {
    turns = turnsOf(value);
  }

  return turns?.some((t) => t.role === "assistant") ? turns : [];
};

/**
 * The conversation as logged, with the record's own answer: `messages`,
 * `input.messages` + `output.turns`, or `prompt` + `completion`.
 */
export const ownConversation = (record: DatasetRecord): ChatMessage[] => {
  if (record.messages && record.messages.length > 0) return record.messages;
  if (
    record.schema === "grad.trajectory/1" ||
    (record.input?.messages?.length ?? 0) > 0
  ) {
    return [...(record.input?.messages ?? []), ...(record.output?.turns ?? [])];
  }
  if (record.prompt !== undefined) {
    return [
      ...asMessages(record.prompt, "user"),
      ...asMessages(record.completion, "assistant"),
    ];
  }

  return [];
};

/** (prompt, answer): the answer is the run of assistant turns ending the conversation. */
const splitAnswer = (
  messages: readonly ChatMessage[],
): [ChatMessage[], ChatMessage[]] => {
  let cut = messages.length;
  while (cut > 0 && messages[cut - 1]?.role === "assistant") cut -= 1;

  return [messages.slice(0, cut), messages.slice(cut)];
};

/**
 * The conversation before its trailing assistant turns: what router,
 * distill and cartridge runs prompt with (trainer `prompt_messages`).
 */
export const promptMessages = (record: DatasetRecord): ChatMessage[] =>
  splitAnswer(ownConversation(record))[0];

/**
 * The conversation a record trains on (trainer `record_messages`).
 * `expected_output` is used as the assistant completion only when the record
 * has no assistant turn yet (e.g. `prompt` + `expected_output` or user-only
 * `messages` + `expected_output`); an existing assistant turn is never
 * overwritten. A record without a prompt trains on nothing.
 */
export const recordConversation = (record: DatasetRecord): ChatMessage[] => {
  const conversation = ownConversation(record);
  const [prompt] = splitAnswer(conversation);
  if (prompt.length === 0) return [];
  if (conversation.some((m) => m.role === "assistant")) return conversation;
  const target = expectedTurns(record.expected_output);

  return target.length > 0 ? [...conversation, ...target] : conversation;
};

/**
 * Prompt (everything before the final assistant turn), the record's own
 * answer (that turn, or `completion`) and its gold `expected_output`.
 */
export const recordPromptAndResponse = (
  record: DatasetRecord,
): {
  prompt: ChatMessage[];
  response: string | null;
  expected: string | null;
} | null => {
  const expected = expectedText(record.expected_output);

  if (record.input?.messages && record.input.messages.length > 0) {
    const turns = record.output?.turns ?? [];
    const last = turns.filter((t) => t.role === "assistant").pop();

    return {
      prompt: record.input.messages,
      response: last ? messageText(last) : null,
      expected,
    };
  }

  if (record.prompt !== undefined) {
    const completion =
      record.completion === undefined
        ? null
        : typeof record.completion === "string"
          ? record.completion
          : record.completion.map(messageText).join("");

    return {
      prompt: asMessages(record.prompt, "user"),
      response: completion,
      expected,
    };
  }

  const messages = record.messages ?? [];
  let lastAssistant = -1;
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (messages[i]?.role === "assistant") {
      lastAssistant = i;
      break;
    }
  }

  const prompt =
    lastAssistant >= 0 ? messages.slice(0, lastAssistant) : messages;
  if (!prompt.some((m) => m.role === "user")) return null;

  const target = lastAssistant >= 0 ? messages[lastAssistant] : undefined;

  return {
    prompt,
    response: target ? messageText(target) : null,
    expected,
  };
};

/** Prompt (everything before the final assistant turn) and the reference answer. */
export const recordPromptAndReference = (
  record: DatasetRecord,
): { prompt: ChatMessage[]; reference: string | null } | null => {
  const parts = recordPromptAndResponse(record);

  return parts
    ? { prompt: parts.prompt, reference: parts.expected ?? parts.response }
    : null;
};

/**
 * A {prompt, chosen, rejected} pair. Like the trainer (recipes/dpo.py), the
 * prompt may instead be `messages`, or the shared opening turns of `chosen`
 * and `rejected` when both are conversations (TRL's implicit-prompt format).
 */
const isPreferencePair = (r: DatasetRecord): boolean =>
  r.chosen !== undefined &&
  r.rejected !== undefined &&
  (r.prompt !== undefined ||
    r.messages !== undefined ||
    (Array.isArray(r.chosen) && Array.isArray(r.rejected)));

export const GRPO_PROMPT_ONLY_VALIDATORS = new Set([
  "json",
  "json_valid",
  "non_empty",
  "regex",
]);

/** Reference target string for verifiable RL (expected_output, else trailing assistant/completion). */
export const grpoReferenceText = (record: DatasetRecord): string | null => {
  const expected = record.expected_output;
  if (typeof expected === "string") {
    return expected.trim().length > 0 ? expected : null;
  }
  if (typeof expected === "number") return String(expected);
  if (isObject(expected)) {
    for (const key of ["content", "answer", "label"] as const) {
      const value = expected[key];
      if (typeof value === "string" && value.trim().length > 0) return value;
    }
    const entries = Object.entries(expected);
    if (
      entries.length === 1 &&
      typeof entries[0]?.[1] === "string" &&
      entries[0][1].trim().length > 0
    ) {
      return entries[0][1];
    }
  }

  const ref = recordPromptAndReference(record)?.reference ?? null;

  return ref !== null && ref.trim().length > 0 ? ref : null;
};

interface RouterLabelOptions {
  /** Score name that measures quality (`scores[rubric]`). */
  rubric?: string | undefined;
  /** The [min, max] the scores use (recipe.score_range); they are rescaled to [0, 1]. */
  scoreRange?: readonly number[] | undefined;
  /** A labeling eval scores the prompts first: records only need a prompt. */
  labelled?: boolean | undefined;
  /** Explicit candidate models (lowercase ids). */
  candidates?: readonly string[] | undefined;
  /** GRPO only: built-in validator name (some validators don't require a reference). */
  validator?: string | undefined;
  /** Decision only: recipe.questions, asked of records without their own questions. */
  decisionQuestions?: Record<string, unknown> | undefined;
}

/**
 * A router score on [0, 1]: `(value - min) / (max - min)` with recipe.score_range
 * (recipes/router.py rescale_score), else the value itself.
 */
export const rescaleRouterScore = (
  value: number,
  range: readonly number[] | undefined,
): number => {
  const [min = 0, max = 1] = range ?? [];

  return (value - min) / (max - min);
};

const looksLikeModelId = (key: string): boolean =>
  key.includes("/") || key.includes("@");

/**
 * Models a router record scores, mirroring the trainer (recipes/router.py):
 * one response per record (`metadata.model` + its score) or one prompt per
 * record with `scores` keyed by model id. Scores must be in [0, 1], or in
 * `scoreRange` (recipe.score_range), which rescales them to [0, 1].
 */
export const routerObservations = (
  r: DatasetRecord,
  options: RouterLabelOptions,
): { models: string[]; reason?: string } => {
  const scores = r.scores ?? {};
  const model = r.metadata?.model;
  let observed: Array<[string, number]>;

  if (typeof model === "string" && model.trim()) {
    const values = Object.entries(scores);
    let value: number | undefined;
    if (options.rubric !== undefined) value = scores[options.rubric];
    else if (values.length === 1) value = values[0]?.[1];
    else if (values.length > 1) {
      return {
        models: [],
        reason: `record has several scores (${values
          .map(([k]) => k)
          .sort()
          .join(", ")}); pass recipe.rubric with the score name to train on`,
      };
    }
    observed = value === undefined ? [] : [[model.trim(), value]];
  } else {
    observed = Object.entries(scores)
      .map(([k, v]): [string, number] => [k.trim(), v])
      .filter(([k]) => (options.candidates ? true : looksLikeModelId(k)));
  }
  const hadObservedBeforeFilter = observed.length > 0;
  if (options.candidates) {
    // Names keep their case; spellings that differ only in case are the candidate's (recipes/router.py).
    const canonical = new Map(
      options.candidates.map((c) => [c.toLowerCase(), c] as const),
    );
    observed = observed.flatMap(([k, v]): Array<[string, number]> => {
      const name = canonical.get(k.toLowerCase());
      return name === undefined ? [] : [[name, v]];
    });
  }

  const outOfRange = observed.find(([, v]) => {
    const scaled = rescaleRouterScore(v, options.scoreRange);
    return !(scaled >= 0 && scaled <= 1);
  });
  if (outOfRange) {
    const [min = 0, max = 1] = options.scoreRange ?? [];
    throw invalid(
      "router_score_out_of_range",
      `Router scores must be in [${min}, ${max}]${options.scoreRange ? " (recipe.score_range; true/false scores are stored as 1 and 0, so don't combine them with it)" : "; pass recipe.score_range for another scale, such as [1, 5]"}; record '${r.id ?? "(no id)"}' has ${outOfRange[1]} for '${outOfRange[0]}'.`,
    );
  }
  if (observed.length === 0) {
    return {
      models: [],
      reason: hadObservedBeforeFilter
        ? typeof model === "string" && model.trim()
          ? `metadata.model '${model.trim()}' is not in recipe.models`
          : "record has no scores for any model in recipe.models"
        : options.rubric !== undefined
          ? `record has no '${options.rubric}' score for a candidate model`
          : "record has no per-model scores (scores keyed by model id, or metadata.model plus a score)",
    };
  }

  return { models: observed.map(([k]) => k) };
};

export interface RecipeUsability {
  /** Training items: records, or pairs for DPO and reward models. */
  usable: number;
  total: number;
  /** Records the recipe can't use (they are skipped). */
  unusable: number;
  /** Why records were unusable (up to 3 distinct reasons). */
  reasons: string[];
  /** Up to 3 unusable records, by id or `#<index>`. */
  examples: string[];
  /** Router only: candidate models discovered from per-model scores. */
  discoveredModels?: string[];
}

/** Questions one decision model answers (recipes/decision.py MAX_QUESTIONS; the runtime's limit). */
export const DECISION_MAX_QUESTIONS = 64;
/**
 * Bytes of the questions' wording (instructions and criteria, as JSON) a decision model may
 * carry: it travels in manifest.json, which Gradiated Cloud's runtime reads up to 1 MiB
 * (recipes/decision.py MAX_WORDING_BYTES).
 */
export const DECISION_MAX_WORDING_BYTES = 256 * 1024;

type DecisionQuestionType = "choice" | "noul" | "score";

export interface DecisionQuestionSpec {
  type: DecisionQuestionType;
  options: string[];
  /** score from recipe.questions: each level's native value (labels map by value). */
  levels?: (string | number)[] | undefined;
  /** Score questions only: numeric answers are min..max, level `answer - min`. */
  score_range?: [number, number];
}

/** A score question's `score_range` as [min, max] integers with min < max (at most 101 levels). */
const parseScoreRange = (
  raw: unknown,
  name: string,
): [number, number] | undefined => {
  if (raw === undefined || raw === null) return undefined;
  const ok =
    Array.isArray(raw) &&
    raw.length === 2 &&
    raw.every((v) => typeof v === "number" && Number.isInteger(v)) &&
    (raw[0] as number) < (raw[1] as number) &&
    (raw[1] as number) - (raw[0] as number) <= 100;
  if (!ok) {
    throw invalid(
      "invalid_decision_schema",
      `Score question '${name}' has score_range ${JSON.stringify(raw)}; it must be [min, max] integers with min < max (at most 101 levels).`,
    );
  }

  return [raw[0] as number, raw[1] as number];
};

/**
 * A level name that reads as a number ("1", "2.5", "-3e2"): numeric answers then name levels,
 * not indexes. Stricter than Number() ("0x1") and Python's float() ("1_0"), so the server and
 * the trainer (recipes/decision.py NUMERIC_NAME) agree.
 */
const NUMERIC_NAME = /^\s*[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?\s*$/;

export const isNumericName = (option: string): boolean =>
  NUMERIC_NAME.test(option);

/**
 * A level value compared by value (a score's `levels`, DecisionModelRecipe(schema=...)): a number
 * and a numeric name are equal ("3" is 3), text as written; NaN and infinities are no level.
 * recipes/decision.py `_level_key` is the same rule.
 */
const levelKey = (value: unknown): string | undefined => {
  if (typeof value === "boolean") return `b:${value}`;
  if (typeof value === "number")
    return Number.isFinite(value) ? `n:${value}` : undefined;
  if (typeof value === "string")
    return isNumericName(value) ? `n:${Number(value)}` : `s:${value}`;
  return undefined;
};

/** `levels` of a score question: `count` distinct strings or finite numbers, one per level. */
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
        (typeof v === "string" || typeof v === "number") &&
        levelKey(v) !== undefined,
    ) &&
    new Set(levels.map(levelKey)).size === levels.length;
  if (!ok) {
    const message = `score question '${name}': levels must be ${count} distinct strings or numbers, one per level.`;
    throw where === "recipe"
      ? invalid("recipe_param_invalid", `recipe.questions: ${message}`)
      : invalid("invalid_decision_schema", `S${message.slice(1)}`);
  }

  return levels as (string | number)[];
};

/** With `levels`, the level a label names by value (no index, no level name), else -1 (recipes/decision.py `level_index`). */
export const levelIndex = (
  levels: readonly (string | number)[],
  answer: unknown,
): number => {
  const key = levelKey(answer);
  return key === undefined ? -1 : levels.findIndex((l) => levelKey(l) === key);
};

export const parseDecisionQuestions = (
  records: readonly DatasetRecord[],
  schema?: Record<string, unknown>,
): Map<string, DecisionQuestionSpec> => {
  const questions = new Map<string, DecisionQuestionSpec>();
  // The first wording of each question: what the trained model carries (recipes/decision.py).
  const wording: Record<string, unknown> = {};
  // recipe.questions (a DecisionModelRecipe schema) come first: records without their
  // own questions are asked these.
  const sources: { questions: unknown; label: string }[] = [
    ...(schema ? [{ questions: schema, label: "recipe.questions" }] : []),
    ...records.map((r, index) => ({
      questions: r.questions,
      label: recordLabel(r, index),
    })),
  ];
  sources.forEach(({ questions: rawQuestions, label }) => {
    if (!isObject(rawQuestions)) return;
    for (const [name, raw] of Object.entries(rawQuestions)) {
      if (!name || name.includes(".")) {
        throw invalid(
          "invalid_decision_schema",
          `Question name '${name}' must be non-empty and contain no '.'.`,
        );
      }
      if (!isObject(raw)) {
        throw invalid(
          "invalid_decision_schema",
          `Record '${label}': question '${name}' must be an object.`,
        );
      }
      const kind = String(raw.type ?? raw.kind ?? "").toLowerCase();
      const criteria = raw.criteria;
      let options: string[];
      let scoreRange: [number, number] | undefined;
      if (kind === "choice") {
        options = Array.isArray(criteria)
          ? criteria.map(String)
          : isObject(criteria)
            ? Object.keys(criteria)
            : [];
        if (options.length < 2) {
          throw invalid(
            "invalid_decision_schema",
            `Choice question '${name}' needs at least two criteria.`,
          );
        }
      } else if (kind === "score") {
        options = Array.isArray(criteria) ? criteria.map(String) : [];
        const range = parseScoreRange(raw.score_range, name);
        if (range) {
          const levels = range[1] - range[0] + 1;
          if (options.length === 0) {
            options = Array.from({ length: levels }, (_, i) =>
              String(range[0] + i),
            );
          } else if (options.length !== levels) {
            throw invalid(
              "invalid_decision_schema",
              `Score question '${name}' has ${options.length} criteria for score_range [${range[0]}, ${range[1]}] (${levels} levels).`,
            );
          }
        }
        if (options.length < 2) {
          throw invalid(
            "invalid_decision_schema",
            `Score question '${name}' needs an ordered list of at least two criteria, or score_range [min, max].`,
          );
        }
        scoreRange = range;
      } else if (kind === "noul") {
        if (
          criteria !== undefined &&
          criteria !== null &&
          (!isObject(criteria) ||
            Object.keys(criteria).some((k) => k !== "true" && k !== "false"))
        ) {
          throw invalid(
            "invalid_decision_schema",
            `Noul question '${name}': criteria must be omitted or an object with only the keys 'true' and 'false'.`,
          );
        }
        options = [];
      } else {
        throw invalid(
          "invalid_decision_schema",
          `Question '${name}' has unknown type '${kind}' (expected choice, noul, or score).`,
        );
      }
      const spec: DecisionQuestionSpec = scoreRange
        ? { type: kind, options, score_range: scoreRange }
        : { type: kind, options };
      const existing = questions.get(name);
      // levels are compared below, once this record's are checked.
      const { levels: _existingLevels, ...existingShape } = existing ?? {};
      if (existing && sortedJson(existingShape) !== sortedJson(spec)) {
        throw invalid(
          "invalid_decision_schema",
          `Question '${name}' is defined differently across records.`,
        );
      }
      if (raw.levels !== undefined && raw.levels !== null) {
        if (kind !== "score") {
          throw invalid(
            "invalid_decision_schema",
            `Question '${name}': levels apply to score questions only.`,
          );
        }
        if (scoreRange) {
          throw invalid(
            "invalid_decision_schema",
            `Score question '${name}': give levels or score_range, not both.`,
          );
        }
        spec.levels = checkLevels(raw.levels, options.length, name, "record");
        if (
          existing?.levels !== undefined &&
          sortedJson(existing.levels) !== sortedJson(spec.levels)
        ) {
          throw invalid(
            "invalid_decision_schema",
            `Question '${name}' is defined differently across records.`,
          );
        }
      }
      if (!existing) questions.set(name, spec);
      if (!(name in wording)) {
        wording[name] = {
          instructions: raw.instructions ?? null,
          criteria: criteria ?? null,
        };
      }
    }
  });
  if (questions.size > DECISION_MAX_QUESTIONS) {
    throw invalid(
      "invalid_decision_schema",
      `A decision model answers at most ${DECISION_MAX_QUESTIONS} questions; the records define ${questions.size}.`,
    );
  }
  const wordingBytes = Buffer.byteLength(JSON.stringify(wording), "utf8");
  if (wordingBytes > DECISION_MAX_WORDING_BYTES) {
    throw invalid(
      "invalid_decision_schema",
      `The questions' instructions and criteria take ${wordingBytes} bytes as JSON; a decision model allows ${DECISION_MAX_WORDING_BYTES} (they travel with the model and every request). Shorten them.`,
    );
  }

  return questions;
};

/**
 * A number answering a score question (recipes/decision.py encode_answer): a
 * level of score_range; else the level of that name ("3" for 3); else, when no
 * level name is a number, the level at that index. A number that is neither is
 * rejected rather than guessed.
 */
export const validateScoreNumber = (
  question: DecisionQuestionSpec,
  answer: number,
  name: string,
): true => {
  const range = question.score_range;
  if (range) {
    if (Number.isInteger(answer) && answer >= range[0] && answer <= range[1]) {
      return true;
    }
    throw invalid(
      "invalid_decision_schema",
      `Answer ${answer} for score question '${name}' is not an integer in its score_range [${range[0]}, ${range[1]}].`,
    );
  }
  if (question.options.includes(String(answer))) return true;
  if (question.options.some(isNumericName)) {
    throw invalid(
      "invalid_decision_schema",
      `Answer ${answer} for score question '${name}' names no level of [${question.options.join(", ")}]. Those levels are numbers, so a number is read as a level name, not an index; answer with a level, or set score_range.`,
    );
  }
  if (
    Number.isInteger(answer) &&
    answer >= 0 &&
    answer < question.options.length
  ) {
    return true;
  }
  throw invalid(
    "invalid_decision_schema",
    `Answer ${answer} for score question '${name}' is neither a level of [${question.options.join(", ")}] nor a level index (0-${question.options.length - 1}).`,
  );
};

export const validateDecisionAnswer = (
  question: DecisionQuestionSpec,
  answer: unknown,
  name: string,
): boolean => {
  if (answer === undefined || answer === null) return false;
  if (question.type === "noul") {
    if (typeof answer === "boolean") return true;
    if (
      typeof answer === "number" &&
      Number.isFinite(answer) &&
      answer >= 0 &&
      answer <= 1
    ) {
      return true;
    }
    throw invalid(
      "invalid_decision_schema",
      `Answer for noul question '${name}' must be in [0, 1], got ${JSON.stringify(answer)}.`,
    );
  }
  if (question.type === "score" && question.levels !== undefined) {
    if (levelIndex(question.levels, answer) >= 0) return true;
    throw invalid(
      "invalid_decision_schema",
      `Answer ${JSON.stringify(answer)} for question '${name}' is not one of its levels ${JSON.stringify(question.levels)}.`,
    );
  }
  if (question.type === "score" && typeof answer === "number") {
    return validateScoreNumber(question, answer, name);
  }
  if (question.options.includes(String(answer))) return true;
  throw invalid(
    "invalid_decision_schema",
    `Answer ${JSON.stringify(answer)} for question '${name}' is not one of [${question.options.join(", ")}].`,
  );
};

const SHAPE_HELP: Record<string, string> = {
  sft: 'SFT needs a prompt and an answer: {"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}, {"input": {"messages": [...]}, "output": {"turns": [...]}}, {"prompt": ..., "completion": ...}, or a prompt with "expected_output" when there is no assistant turn yet.',
  dpo: 'DPO needs explicit preference pairs {"prompt", "chosen", "rejected"} (or grad.trajectory/1 records sharing a group_id with role "chosen" and role "rejected").',
  reward:
    'Reward models need explicit preference pairs {"prompt", "chosen", "rejected"} (or grad.trajectory/1 records sharing a group_id with role "chosen" and role "rejected"), or, with recipe.rubric, answers carrying that score in [0, 1]: {"messages": [..., {"role": "assistant", ...}], "scores": {"resolved": 1.0}}.',
  distill:
    'Distillation needs prompts: {"messages": [{"role": "user", ...}]} (trailing assistant turns are ignored), a grad.trajectory/1 record, or {"prompt": ...}.',
  router:
    'Router training needs scored responses: one record per response with {"messages": [...], "metadata": {"model": "qwen/qwen3-8b"}, "scores": {"resolved": 1.0}} (pass recipe.rubric when records carry several scores), or one record per prompt with "scores" keyed by model id, e.g. {"qwen/qwen3-8b": 0.4, "qwen/qwen3-32b": 0.9}.',
  decision:
    'Decision models need a state, a question schema, and answers: {"state": {...} | "messages": [...], "questions": {"name": {"type": "choice" | "noul" | "score", "criteria": [...], "score_range"?: [min, max]}}, "expected_output": {"name": answer}}.',
  embedding:
    'Embedding training needs {"query": ..., "positive": ..., "negatives"?: [...]}.',
  grpo: 'GRPO needs prompts with a verifiable target: {"prompt": ..., "expected_output": ...} or {"messages": [{"role": "user", ...}], "expected_output": ...} (json, non_empty and regex validators only need a prompt).',
};

export const recordShapeHelp = (kind: RecipeKind): string =>
  SHAPE_HELP[kind] ?? "";

const recordLabel = (r: DatasetRecord, index: number): string =>
  r.id ?? `#${index}`;

/**
 * Counts how many records a recipe can actually train on, and which it can't
 * (with reasons and example ids for the plan warning). Unknown shapes are
 * never silently accepted: callers reject plans with zero usable records.
 */
export const assessRecipeUsability = (
  kind: RecipeKind,
  records: readonly DatasetRecord[],
  routerOptions: RouterLabelOptions = {},
): RecipeUsability => {
  const reasons = new Set<string>();
  const examples: string[] = [];
  let unusable = 0;
  const skip = (label: string, reason: string) => {
    unusable += 1;
    if (examples.length < 3) examples.push(label);
    if (reasons.size < 3) reasons.add(reason);
  };
  const result = (usable: number) => ({
    usable,
    total: records.length,
    unusable,
    reasons: [...reasons],
    examples,
  });

  if (kind === "dpo" || kind === "reward") {
    let usable = 0;
    const groups = new Map<string, { roles: Set<string>; labels: string[] }>();
    const pointwise = kind === "reward" ? routerOptions.rubric : undefined;
    records.forEach((r, index) => {
      if (isPreferencePair(r)) {
        usable += 1;
        return;
      }
      if (pointwise !== undefined && r.scores?.[pointwise] !== undefined) {
        const value = r.scores[pointwise];
        if (value < 0 || value > 1) {
          throw invalid(
            "reward_score_out_of_range",
            `Reward scores must be in [0, 1]; record '${r.id ?? "(no id)"}' has ${value} for '${pointwise}'.`,
          );
        }
        if (hasAssistantTarget(recordConversation(r))) {
          usable += 1;
          return;
        }
      }
      if (r.group_id && (r.role === "chosen" || r.role === "rejected")) {
        const group = groups.get(r.group_id) ?? {
          roles: new Set(),
          labels: [],
        };
        group.roles.add(r.role);
        group.labels.push(recordLabel(r, index));
        groups.set(r.group_id, group);
        return;
      }
      skip(
        recordLabel(r, index),
        pointwise === undefined
          ? "record is neither a {prompt, chosen, rejected} pair nor a chosen/rejected trajectory"
          : `record is neither a {prompt, chosen, rejected} pair, a chosen/rejected trajectory nor an answer with a '${pointwise}' score`,
      );
    });
    for (const { roles, labels } of groups.values()) {
      if (roles.has("chosen") && roles.has("rejected")) usable += 1;
      else {
        for (const label of labels) {
          skip(
            label,
            "trajectory group has only a chosen or only a rejected side",
          );
        }
      }
    }

    return result(usable);
  }

  if (kind === "decision") {
    const questions = parseDecisionQuestions(
      records,
      routerOptions.decisionQuestions,
    );
    let usable = 0;
    records.forEach((r, index) => {
      if (questions.size === 0) {
        skip(
          recordLabel(r, index),
          "record has no 'questions' schema (DecisionModelRecipe needs questions with type choice, noul, or score)",
        );
        return;
      }
      const hasState =
        r.state !== undefined ||
        (Array.isArray(r.messages) && r.messages.length > 0);
      const rawExpected = r.expected_output;
      if (
        rawExpected !== undefined &&
        rawExpected !== null &&
        !isObject(rawExpected)
      ) {
        throw invalid(
          "invalid_decision_schema",
          `Record '${recordLabel(r, index)}': expected_output must map question -> answer.`,
        );
      }
      const expected = rawExpected ?? {};
      let hasAnswer = false;
      for (const [name, q] of questions) {
        if (validateDecisionAnswer(q, expected[name], name)) {
          hasAnswer = true;
        }
      }
      if (hasState && hasAnswer) {
        usable += 1;
      } else {
        skip(
          recordLabel(r, index),
          !hasState
            ? "record needs 'state' or non-empty 'messages'"
            : "record has no expected_output answers for any declared question",
        );
      }
    });

    return result(usable);
  }

  let usable = 0;
  // Discovered router models by lowercased name: the first spelling seen wins, as in the trainer.
  const models = new Map<string, string>();
  records.forEach((r, index) => {
    let ok = false;
    let reason = "";
    if (kind === "sft") {
      const conversation = recordConversation(r);
      ok = hasAssistantTarget(conversation);
      if (!ok) {
        reason =
          splitAnswer(ownConversation(r))[0].length === 0
            ? "record has no prompt (a user or system turn before the answer)"
            : "record has no assistant answer (an assistant turn, completion or expected_output) to train on";
      }
    } else if (kind === "cartridge") {
      ok = splitAnswer(ownConversation(r))[0].at(-1)?.role === "user";
      if (!ok) reason = "record has no user question as its last prompt turn";
    } else if (kind === "distill") {
      ok =
        recordPromptAndReference(r)?.prompt.some((m) => m.role === "user") ??
        false;
      if (!ok) reason = "record has no user prompt";
    } else if (kind === "router") {
      const hasPrompt =
        recordConversation(r).length > 0 ||
        typeof r.prompt === "string" ||
        typeof r.query === "string";
      const observed = routerOptions.labelled
        ? { models: [] }
        : routerObservations(r, routerOptions);
      ok = hasPrompt && (routerOptions.labelled || observed.models.length > 0);
      if (ok)
        observed.models.forEach((m) => {
          if (!models.has(m.toLowerCase())) models.set(m.toLowerCase(), m);
        });
      else reason = observed.reason ?? "record has no prompt";
    } else if (kind === "embedding") {
      const q =
        r.query !== undefined
          ? r.query
          : typeof r.prompt === "string"
            ? r.prompt
            : undefined;
      ok =
        typeof q === "string" &&
        q.trim().length > 0 &&
        typeof r.positive === "string" &&
        r.positive.trim().length > 0;
      if (!ok) reason = "record needs non-empty 'query' and 'positive'";
    } else if (kind === "grpo") {
      const parts = recordPromptAndReference(r);
      const hasPrompt =
        parts !== null && parts.prompt.some((m) => m.role === "user");
      const needsRef = !GRPO_PROMPT_ONLY_VALIDATORS.has(
        routerOptions.validator ?? "exact_match",
      );
      const hasRef = grpoReferenceText(r) !== null;
      ok = hasPrompt && (!needsRef || hasRef);
      if (!ok) {
        reason = !hasPrompt
          ? "record has no user prompt"
          : "record has no verifiable expected_output (or assistant answer)";
      }
    }
    if (ok) usable += 1;
    else
      skip(
        recordLabel(r, index),
        reason || `record has no shape '${kind}' can use`,
      );
  });

  return {
    ...result(usable),
    ...(kind === "router"
      ? { discoveredModels: [...models.values()].sort() }
      : {}),
  };
};

const prefixLength = (a: readonly ChatMessage[], b: readonly ChatMessage[]) => {
  let n = 0;
  while (
    n < a.length &&
    n < b.length &&
    sortedJson(a[n]) === sortedJson(b[n])
  ) {
    n += 1;
  }

  return n;
};

const leadingSystemTurns = (
  messages: readonly ChatMessage[],
): ChatMessage[] => {
  const out: ChatMessage[] = [];
  for (const turn of messages) {
    if (turn.role !== "system") break;
    out.push(turn);
  }

  return out;
};

const messagesEqual = (
  a: readonly ChatMessage[],
  b: readonly ChatMessage[],
): boolean =>
  a.length === b.length &&
  a.every((msg, i) => sortedJson(msg) === sortedJson(b[i]));

/**
 * Strips a shared conversation prefix from `chosen`/`rejected` when an
 * explicit `prompt` or `messages` field is also present (e.g.
 * `HuggingFaceH4/ultrafeedback_binarized` single- and multi-turn rows).
 * Mirrors `server/trainer/grad_trainer/recipes/data.py::_strip_shared_prefix`.
 */
export const stripSharedPairPrefix = (
  prompt: ChatMessage[],
  chosen: ChatMessage[],
  rejected: ChatMessage[],
): [ChatMessage[], ChatMessage[], ChatMessage[]] => {
  let shared = prefixLength(chosen, rejected);
  if (shared > 0) {
    if (shared === chosen.length || shared === rejected.length) {
      while (shared > 0 && chosen[shared - 1]?.role === "assistant") {
        shared -= 1;
      }
    }
    let prefix = chosen.slice(0, shared);
    const remChosen = chosen.slice(shared);
    const remRejected = rejected.slice(shared);
    const startsWithPrompt =
      prompt.length > 0 &&
      prefix.length >= prompt.length &&
      messagesEqual(prefix.slice(0, prompt.length), prompt);
    const hasNonAssistant = prefix.some((turn) => turn.role !== "assistant");
    if (
      shared > 0 &&
      remChosen.length > 0 &&
      remRejected.length > 0 &&
      (hasNonAssistant || startsWithPrompt)
    ) {
      const leadingSystem = leadingSystemTurns(prompt);
      if (
        leadingSystem.length > 0 &&
        !prefix.some((turn) => turn.role === "system")
      ) {
        prefix = [...leadingSystem, ...prefix];
      }

      return [prefix, remChosen, remRejected];
    }
  }
  if (
    prompt.length > 0 &&
    chosen.length >= prompt.length &&
    rejected.length >= prompt.length &&
    messagesEqual(chosen.slice(0, prompt.length), prompt) &&
    messagesEqual(rejected.slice(0, prompt.length), prompt)
  ) {
    return [prompt, chosen.slice(prompt.length), rejected.slice(prompt.length)];
  }

  return [prompt, chosen, rejected];
};

/**
 * The training items of a dpo or reward run, each as the sequences the
 * trainer runs through the model (recipes/data.py::extract_pairs and
 * reward.py::split_pointwise): prompt + chosen and prompt + rejected for a
 * pair, the scored conversation for a pointwise reward record. A
 * chosen/rejected trajectory group is one pair per rejected side.
 */
export const preferenceItems = (
  records: readonly DatasetRecord[],
  pointwise?: string,
): ChatMessage[][][] => {
  const items: ChatMessage[][][] = [];
  const groups = new Map<
    string,
    { chosen: DatasetRecord[]; rejected: DatasetRecord[] }
  >();
  const pair = (
    prompt: ChatMessage[],
    chosen: ChatMessage[],
    rejected: ChatMessage[],
  ) => {
    if (prompt.length === 0 || chosen.length === 0 || rejected.length === 0) {
      return;
    }
    if (sortedJson(chosen) === sortedJson(rejected)) return;
    items.push([
      [...prompt, ...chosen],
      [...prompt, ...rejected],
    ]);
  };
  for (const r of records) {
    const trajectory =
      r.schema === "grad.trajectory/1" &&
      (r.role === "chosen" || r.role === "rejected") &&
      r.group_id != null;
    if (trajectory) {
      const group = groups.get(r.group_id as string) ?? {
        chosen: [],
        rejected: [],
      };
      group[r.role as "chosen" | "rejected"].push(r);
      groups.set(r.group_id as string, group);
      continue;
    }
    const score = pointwise === undefined ? undefined : r.scores?.[pointwise];
    if (score !== undefined && r.chosen === undefined) {
      const own = ownConversation(r);
      const scored =
        splitAnswer(own)[1].length > 0 ? own : recordConversation(r);
      if (hasAssistantTarget(scored)) items.push([scored]);
      continue;
    }
    if (r.chosen === undefined || r.rejected === undefined) {
      continue;
    }
    let chosen = asMessages(r.chosen, "assistant");
    let rejected = asMessages(r.rejected, "assistant");
    let prompt: ChatMessage[];
    if (r.prompt !== undefined) {
      [prompt, chosen, rejected] = stripSharedPairPrefix(
        asMessages(r.prompt, "user"),
        chosen,
        rejected,
      );
    } else if (r.messages && r.messages.length > 0) {
      [prompt, chosen, rejected] = stripSharedPairPrefix(
        r.messages,
        chosen,
        rejected,
      );
    } else {
      const shared = prefixLength(chosen, rejected);
      prompt = chosen.slice(0, shared);
      chosen = chosen.slice(shared);
      rejected = rejected.slice(shared);
    }
    pair(prompt, chosen, rejected);
  }
  for (const [, { chosen, rejected }] of [...groups].sort(([a], [b]) =>
    a < b ? -1 : 1,
  )) {
    const [first] = chosen;
    if (chosen.length !== 1 || !first) continue;
    const [prompt, answer] = [
      first.input?.messages ?? [],
      first.output?.turns ?? [],
    ];
    for (const rej of rejected) pair(prompt, answer, rej.output?.turns ?? []);
  }

  return items;
};
