import { type Contract, type ContractCheck, type ContractQuestion } from "./contracts.js";
import type { Core } from "./core.js";
import { CONTRACT_LOAD_TIMEOUT_MS, DeadlineExceeded, DeployedModel, type DeployedModelOptions, DEFAULT_CONCURRENCY, InvalidInput, ModelNotFound, RateLimited, record, runMany, systemOneLatency, systemOneRequestId, Unavailable, type Usage, usageFrom, withDeadline } from "./deployed.js";
import { WorkspaceKeyError } from "./transport.js";
import { DecisionSchemaError, decisionQuestions, type Infer, jsonSchemaOf, type LocalQuestion, localFingerprint, questionJson } from "./schemas.js";

/** A yes/no answer: `value` is `probability >= threshold` (0.5 by default). */
export interface YesNoAnswer {
  kind: "yes_no";
  value: boolean;
  probability: number;
}
/** A choice: `value` is the most likely option, `confidence` its probability. */
export interface ChoiceAnswer<V = string> {
  kind: "choice";
  value: V;
  confidence: number;
  probabilities: Record<string, number>;
}
/** A score: `value` is the most likely level, `expected` the probability-weighted mean level when levels are numbers. */
export interface ScoreAnswer<V = number | string> {
  kind: "score";
  value: V;
  expected: number | null;
  confidence: number;
  probabilities: Record<string, number>;
}
export type Answer = YesNoAnswer | ChoiceAnswer<unknown> | ScoreAnswer<unknown>;

type AnswerFor<V> = V extends boolean ? YesNoAnswer : V extends number ? ScoreAnswer<V> : ChoiceAnswer<V> | ScoreAnswer<V>;

/** Metadata on every decision. */
export interface DecisionMeta<T> {
  /** Each answer with its probabilities, by field name. */
  answers: { [K in keyof T]?: AnswerFor<T[K]> };
  /** The gateway's generation ID: log it beside your own outcome. */
  id: string | null;
  /** The version that answered. */
  version: string | null;
  model: string;
  usage: Usage;
  /** True when `default` answered because the call failed. */
  fallback: boolean;
  fallbackReason: string | null;
  requestId: string | null;
  serverLatencyMs: number | null;
  /** The only answer's value (one-question schemas or `only: [name]`). */
  value: T[keyof T];
}

/** One decision: your schema's fields (`r.category`) plus {@link DecisionMeta}. */
export type DecisionResult<T> = T & DecisionMeta<T>;

type BooleanQuestionName<T> = string extends keyof T ? string : {
  [K in keyof T]-?: T[K] extends boolean ? K : never;
}[keyof T] & string;

export interface DecisionOptions<S> extends DeployedModelOptions {
  /** Your schema: a Zod or Standard Schema object, or a JSON Schema object. */
  schema: S;
  /** Per-question yes/no cutoffs in [0, 1]. Defaults to 0.5 for each boolean question. */
  thresholds?: Readonly<Partial<Record<BooleanQuestionName<Infer<S>>, number>>> | undefined;
}

export interface DecideOptions<T> {
  /** Ask only these fields. */
  only?: readonly (keyof T & string)[] | undefined;
  /** Returned (with `fallback: true` and a warning) when the call fails; without it failures throw. */
  default?: T | undefined;
  timeoutMs?: number | undefined;
}

/** A decision model on Gradiated Cloud, typed by your schema; see `grad.decision()`. */
export class DecisionModel<S, T extends Record<string, unknown> = Infer<S> & Record<string, unknown>> extends DeployedModel {
  readonly schema: S;
  #questions: Promise<LocalQuestion[]>;
  #thresholds = new Map<string, number>();

  constructor(core: Core, name: string, options: DecisionOptions<S>) {
    super(core, name, options);
    if (options?.schema === undefined) throw new TypeError("grad.decision(name, { schema }) needs your schema.");
    this.shape = "decision";
    this.schema = options.schema;
    const thresholds = Object.entries(options.thresholds ?? {});
    this.#questions = jsonSchemaOf(options.schema).then((schema) => {
      const questions = decisionQuestions(schema, { requireDescriptions: false });
      for (const [field, threshold] of thresholds) {
        if (!questions.some((question) => question.name === field && question.kind === "yes_no")) {
          throw new TypeError(`thresholds.${field}: must name a boolean question in the schema`);
        }
        if (!isProbability(threshold)) throw new TypeError(`thresholds.${field}: expected a probability from 0 to 1`);
        this.#thresholds.set(field, threshold);
      }
      return questions;
    });
    this.#questions.catch(() => undefined);
  }

  /** Your schema's questions (rejects with DecisionSchemaError naming an unsupported field). */
  questions(): Promise<LocalQuestion[]> {
    return this.#questions;
  }

  /**
   * Answer your schema's questions about `x`: text, a JSON object or an array such as chat messages.
   * Throws ModelNotFound, ContractMismatch, RateLimited, Unavailable (DeadlineExceeded past the
   * inference timeout) or InvalidInput, unless `default` is given. Credential checks
   * run before that timeout. If loading credentials times out, the supplied
   * default applies. A confirmed training-only CLI login raises `api_key_required`
   * even when a default is provided.
   */
  async decide(x: unknown, options: DecideOptions<T> = {}): Promise<DecisionResult<T>> {
    const state = stateOf(x);
    const questions = await this.#questions;
    const asked = this.asked(questions, options.only);
    try {
      // Resolve credentials before starting the inference deadline, even for short calls.
      const trainingOnly = await withDeadline(
        this.core.usesCliLogin(),
        Date.now() + CONTRACT_LOAD_TIMEOUT_MS,
        () => new DeadlineExceeded("Timed out loading Grad credentials.", { code: "timeout" }),
      );
      if (trainingOnly) throw new WorkspaceKeyError();
      const deadline = Date.now() + (options.timeoutMs ?? this.timeoutMs);
      const contract = await this.checkedContract(deadline);
      const body = { model: contract.servedAs, state, questions: Object.fromEntries(asked.map((q) => [q.name, this.wording(contract, q)])) };
      const { data, id, headers } = await this.post("/v1/systemone", body, deadline);
      return this.result(record(data), id, headers, contract, asked);
    } catch (error) {
      // Only an outage falls back: ContractMismatch and argument errors are bugs a default would hide.
      const outage = error instanceof ModelNotFound || error instanceof RateLimited || error instanceof Unavailable || error instanceof InvalidInput;
      if (options.default === undefined || !outage) throw error;
      this.warn(`decision model ${this.ref.model} failed (${error.message}); using default`);
      return this.fallbackResult(options.default, asked, error.message, error.requestId ?? null);
    }
  }

  /** `decide` for each of `xs`, `concurrency` at a time; results in input order. */
  decideMany(xs: readonly unknown[], options: DecideOptions<T> & { concurrency?: number } = {}): Promise<DecisionResult<T>[]> {
    return runMany(xs, (x) => this.decide(x, options), options.concurrency ?? DEFAULT_CONCURRENCY);
  }

  /** Compare your schema with the deployed version's contract (what `grad check` runs). */
  async check(): Promise<ContractCheck> {
    return checkDecision(await this.#questions, await this.contract());
  }

  protected override async checkContract(contract: Contract): Promise<ContractCheck> {
    return checkDecision(await this.#questions, contract);
  }

  private asked(questions: LocalQuestion[], only: readonly string[] | undefined): LocalQuestion[] {
    if (only === undefined) return questions;
    const names = [...only];
    const unknown = names.filter((n) => !questions.some((q) => q.name === n));
    if (unknown.length || names.length === 0 || new Set(names).size !== names.length) {
      throw new InvalidInput(`only must name distinct fields of your schema (${questions.map((q) => q.name).join(", ")}); got ${JSON.stringify(names)}.`, { code: "invalid_only" });
    }
    return names.map((n) => questions.find((q) => q.name === n)!);
  }

  private wording(contract: Contract, local: LocalQuestion): Record<string, unknown> {
    const trained = contract.questions.find((q) => q.name === local.name)!;
    if (!trained.defined) {
      if (!local.instructions.trim()) throw new DecisionSchemaError(`Field '${local.name}': trained wording is unavailable for this version; add a field description.`, local.name);
      this.warn(`${refString(this)}: the trained wording of '${local.name}' is unavailable; sending your schema's`);
      return questionJson(local);
    }
    return { type: trained.type, ...(trained.instructions === null ? {} : { instructions: trained.instructions }), ...(trained.criteria === null ? {} : { criteria: trained.criteria }) };
  }

  private result(data: Record<string, unknown>, id: string | null, headers: Headers | undefined, contract: Contract, asked: LocalQuestion[]): DecisionResult<T> {
    const answers = data.answers;
    if (answers === null || typeof answers !== "object") throw this.invalid("the answers are missing");
    const parsed: Record<string, Answer> = {};
    for (const q of asked) parsed[q.name] = this.answer(q, contract.questions.find((t) => t.name === q.name)!, record(answers)[q.name]);
    const values = Object.fromEntries(Object.entries(parsed).map(([k, a]) => [k, a.value]));
    return build<T>(values, { answers: parsed, id, version: contract.version, model: contract.model, usage: usageFrom(data.usage), fallback: false, fallbackReason: null, requestId: systemOneRequestId(headers), serverLatencyMs: systemOneLatency(data, headers) });
  }

  private fallbackResult(fallback: T, asked: LocalQuestion[], fallbackReason: string, requestId: string | null): DecisionResult<T> {
    const values = Object.fromEntries(asked.map((q) => [q.name, fallback[q.name]]));
    return build<T>(values, { answers: {}, id: null, version: null, model: this.ref.model, usage: usageFrom(undefined), fallback: true, fallbackReason, requestId, serverLatencyMs: null });
  }

  private invalid(what: string): Unavailable {
    return new Unavailable(`${refString(this)} answered invalidly: ${what}.`, { code: "invalid_answer" });
  }

  private answer(local: LocalQuestion, trained: ContractQuestion, raw: unknown): Answer {
    const a = record(raw);
    const bad = (what: string) => this.invalid(`${local.name}'s ${what} is invalid`);
    if (a.type !== trained.type) throw bad("answer type");
    if (trained.type === "noul") {
      if (!isProbability(a.noul)) throw bad("probability");
      return { kind: "yes_no", value: a.noul >= (this.#thresholds.get(local.name) ?? 0.5), probability: a.noul };
    }
    const probs = record(a.probabilities);
    if (!isProbability(a.confidence) || Object.keys(probs).length === 0 || !Object.entries(probs).every(([k, v]) => trained.options.includes(k) && isProbability(v))) {
      throw bad("probabilities");
    }
    if (trained.type === "choice") {
      if (typeof a.choice !== "string" || !trained.options.includes(a.choice) || !local.options.includes(a.choice)) throw bad("choice");
      return { kind: "choice", value: a.choice, confidence: a.confidence, probabilities: probs as Record<string, number> };
    }
    const byLevel = Object.entries(probs as Record<string, number>).map(([k, p]) => [Number(k), p] as const).sort((x, y) => x[0] - y[0]);
    let best = byLevel[0]!;
    for (const entry of byLevel) if (entry[1] > best[1]) best = entry;
    const numeric = local.values.every((v) => typeof v === "number");
    const total = byLevel.reduce((s, [, p]) => s + p, 0) || 1;
    const expected = numeric ? byLevel.reduce((s, [i, p]) => s + p * (local.values[i] as number), 0) / total : null;
    return {
      kind: "score",
      value: local.values[best[0]]!,
      expected,
      confidence: a.confidence,
      probabilities: Object.fromEntries(byLevel.map(([i, p]) => [String(local.values[i]), p])),
    };
  }
}

/** The structural and wording differences between your schema's questions and `contract`. */
export const checkDecision = async (local: LocalQuestion[], contract: Contract): Promise<ContractCheck> => {
  const errors: string[] = [];
  const warnings = new Set<string>();
  const trainedNames = contract.questions.map((q) => q.name);
  for (const q of local) {
    const trained = contract.questions.find((t) => t.name === q.name);
    if (!trained) {
      errors.push(`${q.name}: not a question the deployed model was trained on (trained: ${trainedNames.join(", ")})`);
      continue;
    }
    if (trained.type !== q.type) {
      errors.push(`${q.name}: trained as ${trained.type === "noul" ? "yes_no" : trained.type}, your schema makes it ${q.kind}`);
      continue;
    }
    if (q.type === "choice") {
      const extra = q.options.filter((o) => !trained.options.includes(o));
      const missing = trained.options.filter((o) => !q.options.includes(o));
      for (const o of extra) errors.push(`${q.name}: '${o}' is not an option the deployed model was trained on`);
      for (const o of missing) errors.push(`${q.name}: the deployed model can answer '${o}', which your schema doesn't allow`);
      if (!extra.length && !missing.length && q.options.join("\u0000") !== trained.options.join("\u0000")) warnings.add(`${q.name}: options are in another order than training (harmless)`);
      if (trained.defined && wordingDiffers(q, trained)) warnings.add(`${q.name}: the wording differs from training; the trained wording is sent`);
    } else if (q.type === "score" && q.options.length !== trained.options.length) {
      errors.push(`${q.name}: trained with ${trained.options.length} levels, your schema has ${q.options.length}`);
    } else if (q.type === "score" && scaleError(q, trained) !== undefined) {
      errors.push(scaleError(q, trained)!);
    } else if (trained.defined && wordingDiffers(q, trained)) {
      warnings.add(`${q.name}: the wording differs from training; the trained wording is sent`);
    }
  }
  for (const name of trainedNames) if (!local.some((q) => q.name === name)) warnings.add(`${name}: trained, but not in your schema (never asked)`);
  return { contract, localFingerprint: await localFingerprint(local), errors, warnings: [...warnings], ok: errors.length === 0 };
};

const NUMBER = /^-?[0-9]+(?:\.[0-9]+)?$/;
/** A level name that numbers its level: "2", "1 - calm", "3: furious", "1. low" (not "1-2 issues"). */
const NUMBERED = /^(-?[0-9]+(?:\.[0-9]+)?)\s*(?:[-\u2013\u2014:.)]\s+\S[\s\S]*|\s+\S[\s\S]*)?$/;

/** A level value compared across languages: numbers by value, everything else as text. */
const levelKey = (v: unknown): string =>
  typeof v === "number" ? `n:${v}` : typeof v === "string" && NUMBER.test(v) ? `n:${Number(v)}` : `s:${String(v)}`;

const levelText = (v: unknown): string => (typeof v === "string" ? v : JSON.stringify(v));

const sameList = (a: readonly string[], b: readonly string[]): boolean =>
  a.length === b.length && a.every((v, i) => v === b[i]);

/**
 * A score whose levels mean other values than your schema's (renumbered, reversed, shifted) maps
 * every answer to the wrong level: an error, not a wording difference.
 *
 * With `levels` (a schema-trained model) the trained values are compared with yours. Without them,
 * the trained level names are: identical wording in order is the same scale; numeric names, or
 * names that start with a number ("1 - calm"), must number the levels as your values do; the same
 * names in another order is a reordered scale; and an undescribed string ordinal's values are its
 * level names, so they must match in order.
 */
const scaleError = (local: LocalQuestion, trained: ContractQuestion): string | undefined => {
  const mismatch = (values: readonly unknown[]) =>
    `${local.name}: trained on levels ${JSON.stringify(values)}, your schema's are ${JSON.stringify(local.values)} (a renumbered or reordered scale maps answers to the wrong level)`;
  if (trained.levels) {
    return sameList(trained.levels.map(levelKey), local.values.map(levelKey)) ? undefined : mismatch(trained.levels);
  }
  if (!trained.defined || !Array.isArray(trained.criteria) || trained.criteria.length !== local.values.length) return undefined;
  const names = trained.criteria.map(levelText);
  const localNames = Array.isArray(local.criteria) ? (local.criteria as unknown[]).map(levelText) : undefined;
  if (localNames && sameList(names, localNames)) return undefined;
  const numbered = names.map((n) => NUMBERED.exec(n.trim())?.[1]);
  if (numbered.some((n) => n !== undefined)) {
    return numbered.every((n, i) => n === undefined || levelKey(n) === levelKey(local.values[i])) ? undefined : mismatch(names);
  }
  if (localNames && sameList([...names].sort(), [...localNames].sort())) return mismatch(names);
  const undescribed = localNames !== undefined && sameList(localNames, local.values.map(levelText));
  if (undescribed && local.values.every((v) => typeof v === "string")) return mismatch(names);
  return undefined;
};

const same = (a: unknown, b: unknown): boolean => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);

const wordingDiffers = (local: LocalQuestion, trained: ContractQuestion): boolean => {
  if (!local.instructions.trim()) return false;
  if (!same(local.instructions, trained.instructions)) return true;
  if (local.type === "choice") {
    const t = record(trained.criteria);
    const l = record(local.criteria);
    return trained.options.some((o) => !same(l[o], t[o]));
  }
  return !same(local.criteria, trained.criteria);
};

const build = <T>(values: Record<string, unknown>, meta: Omit<DecisionMeta<T>, "value" | "answers"> & { answers: Record<string, Answer> }): DecisionResult<T> => {
  const out = { ...values, ...meta } as Record<string, unknown>;
  Object.defineProperty(out, "value", {
    enumerable: false,
    get: () => {
      const keys = Object.keys(values);
      if (keys.length !== 1) throw new Error(`value needs exactly one answer; this decision has ${keys.join(", ") || "none"}.`);
      return values[keys[0]!];
    },
  });
  return out as DecisionResult<T>;
};

const isProbability = (v: unknown): v is number => typeof v === "number" && v >= 0 && v <= 1;

const refString = (m: DeployedModel): string => `${m.ref.model}${m.ref.version ? `@${m.ref.version}` : ""}`;

const stateOf = (x: unknown): unknown => {
  if (typeof x === "string" || Array.isArray(x)) return x;
  if (x !== null && typeof x === "object") return x;
  throw new TypeError("decide() takes text, a JSON object or an array such as chat messages.");
};
