import { createHash } from "node:crypto";

import { nanoUsd, type ModelCatalog } from "./catalog.js";
import { isArtifactRef, resolveContinuation } from "./continued-training.js";
import { planDistill, type DistillPlan } from "./distill-plan.js";
import { analyzeRouterPlan } from "./router-plan.js";
import {
  messageText,
  V0_RECIPE_KINDS,
  type AdapterSpec,
  type Artifact,
  type BaseArtifact,
  type ChatMessage,
  type DatasetRecord,
  type PlanRunRequest,
  type PlanRunResponse,
  type RecipeKind,
  type ResolvedRunConfig,
  type RouterPlanSummary,
  type TrainableModel,
} from "./contracts.js";
import { closest, invalid } from "./errors.js";
import { assertModalitiesSupported, validateRecordsMedia } from "./media.js";
import {
  assertFitsOneGpu,
  assertMergedExportFits,
  estimateDurationS,
  requiredGpuMemoryGb,
} from "./gpu-profile.js";
import {
  checkDecisionLabels,
  type DecisionQuestionSpec,
  normalizeDecisionQuestions,
  numericLevelWarnings,
  recordQuestions,
} from "./decision-schema.js";
import { resolveRecipeParams, withRouterCandidates } from "./recipe-params.js";
import {
  assessRecipeUsability,
  GRPO_PROMPT_ONLY_VALIDATORS,
  grpoReferenceText,
  promptMessages,
  recordConversation,
  recordPromptAndReference,
  recordShapeHelp,
  preferenceItems,
  routerObservations,
  type RecipeUsability,
} from "./records.js";
import {
  estimateEmbeddingRecordTokens,
  estimateRecordTokens,
  estimateTextTokens,
  promptTokens,
  renderMessages,
  type RenderOptions,
} from "./render.js";

const AUTO_RULE_VERSION = "auto@2";

const hashFraction = (key: string, seed: number): number =>
  createHash("sha256").update(`${seed}:${key}`).digest().readUInt32BE(0) /
  0x1_0000_0000;

/** Split key shared with the trainer: empty ids fall through like missing ones. */
const splitKey = (
  record: DatasetRecord,
  index: number,
  strategy: "by_session" | "by_group" | "random",
): string => {
  const pick = (...values: Array<string | null | undefined>) =>
    values.find((v) => typeof v === "string" && v.length > 0);

  if (strategy === "by_session") {
    return pick(record.session_id, record.id) ?? `row:${index}`;
  }
  if (strategy === "by_group") {
    return (
      pick(record.group_id, record.session_id, record.id) ?? `row:${index}`
    );
  }

  return pick(record.id) ?? `row:${index}`;
};

export const splitRecords = (
  records: readonly DatasetRecord[],
  options: {
    strategy: "by_session" | "by_group" | "random";
    eval_fraction: number;
    seed: number;
  },
): { train: DatasetRecord[]; eval: DatasetRecord[] } => {
  const keys = records.map((record, index) =>
    splitKey(record, index, options.strategy),
  );
  const fractions = keys.map((key) => hashFraction(key, options.seed));
  const inEval = fractions.map((f) => f < options.eval_fraction);

  if (inEval.length > 0 && inEval.every(Boolean)) {
    // Everything hashed into eval: the first record's whole group trains, so
    // no session or group straddles the two sides.
    keys.forEach((key, i) => {
      if (key === keys[0]) inEval[i] = false;
    });
  } else if (options.eval_fraction > 0 && !inEval.some(Boolean)) {
    // With two or more groups the eval side is never empty: the group that
    // hashes lowest is held out (tiny datasets otherwise trained unevaluated).
    let lowest = 0;
    fractions.forEach((f, i) => {
      if (f < (fractions[lowest] as number)) lowest = i;
    });
    const held = keys[lowest];
    if (keys.some((key) => key !== held)) {
      keys.forEach((key, i) => {
        if (key === held) inEval[i] = true;
      });
    }
  }

  return {
    train: records.filter((_, i) => !inEval[i]),
    eval: records.filter((_, i) => inEval[i]),
  };
};

/** The trainer cuts every sequence to this many tokens (torch_common.model_max_len). */
export const TRAINER_MAX_SEQ_LEN = 32768;

/** USD for a message: cents, or two significant digits below a cent ($0.00041). */
export const formatUsd = (usd: number): string => {
  if (usd === 0 || Math.abs(usd) >= 0.01) return `$${usd.toFixed(2)}`;
  const decimals = Math.min(8, 1 - Math.floor(Math.log10(Math.abs(usd))));

  return `$${usd.toFixed(decimals)}`;
};

/** The batch size the auto learning rates were calibrated at, and the default. */
const CALIBRATED_BATCH_SIZE = 128;

/**
 * The default batch size: 128, or a quarter of the training items (at least
 * 8) when that's smaller, so a small dataset still takes about 4 optimizer
 * steps per epoch. Embedding keeps 128: its in-batch negatives need the
 * batch.
 */
const defaultBatchSize = (kind: RecipeKind, items: number): number =>
  kind === "embedding"
    ? CALIBRATED_BATCH_SIZE
    : kind === "grpo"
      ? Math.min(32, Math.max(4, Math.floor(items / 4)))
      : Math.min(CALIBRATED_BATCH_SIZE, Math.max(8, Math.floor(items / 4)));

/** Minimum batch size we will ever recommend for InfoNCE contrastive training. */
const MIN_CONTRASTIVE_BATCH_ADVICE = 16;
/** Tiny trailing remainder batches (< 8 examples) are dropped in contrastive training when >1 batch exists. */
const MIN_CONTRASTIVE_REMAINDER = 8;

const effectiveEmbeddingTrainItems = (
  items: number,
  batchSize: number,
): number => {
  if (items <= batchSize) return items;
  const remainder = items % batchSize;
  const floor = Math.min(MIN_CONTRASTIVE_REMAINDER, batchSize);

  return remainder > 0 && remainder < floor ? items - remainder : items;
};

/** The "too few steps" warning: the step count, and a batch size only when one reaches 100 steps. */
const fewStepsWarning = (p: {
  kind: RecipeKind;
  steps: number;
  stepsPerEpoch: number;
  items: number;
  epochs: number;
  batchSize: number;
}): string => {
  const minBatch = p.kind === "embedding" ? MIN_CONTRASTIVE_BATCH_ADVICE : 1;
  const reach = Math.floor((p.items * p.epochs) / 100);
  const advice =
    reach >= minBatch && reach < p.batchSize
      ? `use batch_size=${reach} (or add epochs or data)`
      : p.kind === "embedding"
        ? `add more epochs or more training examples (contrastive InfoNCE needs in-batch negatives; keep batch_size >= ${MIN_CONTRASTIVE_BATCH_ADVICE})`
        : "consider more data, more epochs or a smaller batch_size";
  const perEpoch = `${p.stepsPerEpoch} step${p.stepsPerEpoch === 1 ? "" : "s"} per epoch`;
  const total = p.epochs === 1 ? "" : ` (${p.steps} over ${p.epochs} epochs)`;

  return `${p.items} training example${p.items === 1 ? "" : "s"} at batch ${p.batchSize} is ${perEpoch}${total}, below the 100 steps we recommend; ${advice}.`;
};

const isThinkingModel = (model: TrainableModel): boolean =>
  model.family === "llm" &&
  (/(?:^|\/)(?:qwen3|gemma-4)/i.test(model.id) ||
    /^(?:qwen3(?:\.\d+)?@|gemma4(?:-e)?@)/i.test(model.template_revision));

const hasAssistantReasoning = (message: ChatMessage): boolean => {
  const fields = message as {
    reasoning_content?: unknown;
    reasoning?: unknown;
  };
  if (
    typeof fields.reasoning_content === "string" &&
    fields.reasoning_content.trim().length > 0
  ) {
    return true;
  }
  if (
    typeof fields.reasoning === "string" &&
    fields.reasoning.trim().length > 0
  ) {
    return true;
  }
  const content = messageText(message);

  return content.includes("<think>") || content.includes("</think>");
};

const thinkingAutoGuardrailWarning = (
  model: TrainableModel,
  records: readonly DatasetRecord[],
): string | null => {
  if (!isThinkingModel(model)) return null;
  let assistantTurns = 0;
  let withReasoning = 0;
  for (const record of records) {
    for (const msg of recordConversation(record)) {
      if (msg.role !== "assistant") continue;
      assistantTurns += 1;
      if (hasAssistantReasoning(msg)) withReasoning += 1;
    }
  }
  if (assistantTurns === 0 || withReasoning > 0) return null;

  return `Training thinking model '${model.id}' with thinking='auto', but 0% of assistant turns contain <think> reasoning. Pass thinking='off' if non-thinking answers are intended, or verify your traces include <think>...</think> reasoning.`;
};

/** Python's json.dumps(value, sort_keys=True, ensure_ascii=False). */
const pythonJson = (value: unknown): string => {
  if (Array.isArray(value)) return `[${value.map(pythonJson).join(", ")}]`;
  if (value !== null && typeof value === "object") {
    const obj = value as Record<string, unknown>;
    const keys = Object.keys(obj)
      .filter((k) => obj[k] !== undefined)
      .sort();

    return `{${keys.map((k) => `${JSON.stringify(k)}: ${pythonJson(obj[k])}`).join(", ")}}`;
  }

  return JSON.stringify(value) ?? "null";
};

/**
 * The router's prompt group, as recipes/router.py prompt_key: the record's
 * group_id, else a hash of its prompt messages.
 */
export const routerGroupKey = (record: DatasetRecord): string => {
  if (record.group_id !== undefined && record.group_id !== null) {
    return record.group_id;
  }
  const digest = createHash("sha256")
    .update(pythonJson(promptMessages(record)))
    .digest("hex");

  return `prompt:${digest.slice(0, 24)}`;
};

/**
 * The train/eval split the trainer uses for a recipe. Router runs keep prompt
 * groups whole: with `by_session`, prompt groups whose records agree on a
 * single `session_id` stay together by that session (preventing multi-turn
 * conversation leakage), while groups without a `session_id` or with distinct
 * per-record `session_id`s fall back to their prompt `group_id`. Matches
 * `RouterRunner`.
 */
export const splitForRecipe = (
  kind: RecipeKind,
  records: readonly DatasetRecord[],
  options: {
    strategy: "by_session" | "by_group" | "random";
    eval_fraction: number;
    seed: number;
  },
): { train: DatasetRecord[]; eval: DatasetRecord[] } => {
  if (kind !== "router") return splitRecords(records, options);

  const groupIds = records.map((r) =>
    r.group_id !== undefined && r.group_id !== null
      ? r.group_id
      : routerGroupKey(r),
  );
  const groupSessions = new Map<string, Set<string>>();
  if (options.strategy === "by_session") {
    for (let i = 0; i < records.length; i += 1) {
      const sid = records[i]!.session_id;
      if (typeof sid === "string" && sid.length > 0) {
        const gid = groupIds[i]!;
        let set = groupSessions.get(gid);
        if (!set) {
          set = new Set();
          groupSessions.set(gid, set);
        }
        set.add(sid);
      }
    }
  }

  const keyed = records.map((r, i) => {
    const groupId = groupIds[i]!;
    if (options.strategy === "by_session") {
      const sids = groupSessions.get(groupId);
      const canonicalSid =
        sids && sids.size === 1
          ? (sids.values().next().value as string)
          : groupId;
      return r.group_id === groupId && r.session_id === canonicalSid
        ? r
        : { ...r, group_id: groupId, session_id: canonicalSid };
    }
    return r.group_id === groupId ? r : { ...r, group_id: groupId };
  });
  const original = new Map(
    keyed.map((r, i) => [r, records[i] as DatasetRecord]),
  );
  const { train, eval: evalSet } = splitRecords(keyed, options);
  const back = (rs: DatasetRecord[]) =>
    rs.map((r) => original.get(r) as DatasetRecord);

  return { train: back(train), eval: back(evalSet) };
};

/**
 * Each router prompt group's prompt tokens (uncapped): one training item per
 * scored group with a prompt, metered on its prompt only (recipes/router.py
 * collect_groups).
 */
const routerGroups = (
  records: readonly DatasetRecord[],
  recipe: PlanRunRequest["recipe"],
  options: RenderOptions,
): number[] => {
  const tokens = new Map<string, number>();
  const labelled = Array.isArray(recipe.rubric);
  for (const record of records) {
    const key = routerGroupKey(record);
    if (tokens.has(key)) continue;
    const scored =
      labelled ||
      routerObservations(record, {
        rubric: typeof recipe.rubric === "string" ? recipe.rubric : undefined,
        scoreRange: recipe.score_range,
        candidates: recipe.models?.map((m) => m.trim()),
      }).models.length > 0;
    const prompt = promptMessages(record);
    if (scored && prompt.length > 0) {
      tokens.set(key, promptTokens(prompt, options));
    }
  }

  return [...tokens.values()];
};

/**
 * The one backbone the router recipe trains: frozen Qwen3.5-2B cut after layer
 * ROUTER_LAYER, read at the last prompt token, with a trained head
 * (recipes/router.py ROUTER_BASE_MODEL / ROUTER_LAYER / ROUTER_ADAPTER_KIND).
 * Dev models (`test/*`) stay allowed for local trials.
 */
export const ROUTER_BASE_MODEL = "qwen/qwen3.5-2b";
export const ROUTER_LAYER = 12;
export const ROUTER_ADAPTER_KIND = "frozen_head";

const routerBackbone = `frozen ${ROUTER_BASE_MODEL} cut after layer ${ROUTER_LAYER}, with a trained head (adapter '${ROUTER_ADAPTER_KIND}')`;

const assertRouterModel = (model: TrainableModel): void => {
  if (model.id === ROUTER_BASE_MODEL || model.id.startsWith("test/")) return;
  throw invalid(
    "recipe_not_supported_for_model",
    `The router recipe trains ${routerBackbone} and no other base model; got '${model.id}'. Omit recipe.model.`,
  );
};

/**
 * The one backbone the decision recipe trains: per-question heads on frozen
 * linden-1 (recipes/decision.py DECISION_BASE_MODEL / DECISION_ADAPTER_KIND).
 * Dev models (`test/*`) stay allowed for local trials.
 */
export const DECISION_BASE_MODEL = "gradiated/linden-1";
export const DECISION_ADAPTER_KIND = "frozen_head";

const decisionBackbone = `per-question heads on frozen ${DECISION_BASE_MODEL} (adapter '${DECISION_ADAPTER_KIND}')`;

const assertDecisionModel = (model: TrainableModel): void => {
  if (model.id === DECISION_BASE_MODEL || model.id.startsWith("test/")) return;
  throw invalid(
    "recipe_not_supported_for_model",
    `DecisionModelRecipe trains ${decisionBackbone} and no other base model; got '${model.id}'. Omit recipe.model.`,
  );
};

/** Template, instruction and option-label tokens around each decision question block (linden_prompt.py). */
const DECISION_PROMPT_OVERHEAD_TOKENS = 64;
/** linden_prompt.READ_TWICE_MAX_TOKENS: shorter requests are written twice into each prompt. */
const DECISION_READ_TWICE_MAX_TOKENS = 3000;

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

/**
 * A decision record's question prompts, estimated: one per answered question,
 * each the state (twice when the whole request is short) plus its question
 * (recipes/decision.py renders them with linden-1's prompt.py).
 */
const decisionPrompts = (
  record: DatasetRecord,
  charsPerToken: number | undefined,
  schema?: Record<string, DecisionQuestionSpec>,
): number[] => {
  const questions = recordQuestions(record, schema);
  const expected = isRecord(record.expected_output)
    ? record.expected_output
    : {};
  const state = record.state ?? record.messages ?? "";
  const tokens = (value: unknown): number =>
    estimateTextTokens(
      typeof value === "string" ? value : (JSON.stringify(value) ?? ""),
      charsPerToken,
    );
  const stateTokens = tokens(state);
  const blocks = Object.entries(questions).map(([name, question]) => ({
    name,
    tokens: tokens(question) + DECISION_PROMPT_OVERHEAD_TOKENS,
  }));
  const once = stateTokens + blocks.reduce((sum, b) => sum + b.tokens, 0);
  const reads = once <= DECISION_READ_TWICE_MAX_TOKENS ? 2 : 1;

  return blocks
    .filter((b) => expected[b.name] !== undefined && expected[b.name] !== null)
    .map((b) => reads * (stateTokens + b.tokens));
};

const isV0Recipe = (kind: RecipeKind): boolean =>
  (V0_RECIPE_KINDS as readonly string[]).includes(kind);

const assertRecipeSupported = (
  kind: RecipeKind,
  model: TrainableModel,
  catalog: ModelCatalog,
): void => {
  if (model.recipes.includes(kind)) return;

  const supported = catalog
    .list()
    .filter((m) => m.recipes.includes(kind))
    .map((m) => m.id);
  throw invalid(
    "recipe_not_supported_for_model",
    `Model '${model.id}' does not support recipe '${kind}'. Models that do: ${supported.join(", ") || "none"}.`,
  );
};

/** "Not in the catalog", the closest id, and how to list the catalog. */
const unknownModelMessage = (
  requested: string,
  catalog: ModelCatalog,
): string => {
  const near = closest(
    requested,
    catalog.list().map((m) => m.id),
  );

  return `Model '${requested}' is not in the trainable catalog${near ? `; did you mean '${near}'?` : "."} Run \`grad models list\` (GET /v1/base-models) to see it; self-hosted servers can add models with GRAD_EXTRA_MODELS_JSON.`;
};

const resolveModel = (
  request: PlanRunRequest,
  catalog: ModelCatalog,
): TrainableModel => {
  const { kind } = request.recipe;
  const requested = request.recipe.model;
  const model = requested
    ? catalog.find(requested)
    : catalog.defaultModelFor(kind);
  if (!model) {
    if (requested) {
      throw invalid("unknown_model", unknownModelMessage(requested, catalog));
    }
    const supported = catalog
      .list()
      .filter((m) => m.recipes.includes(kind))
      .map((m) => m.id);
    throw invalid(
      "unknown_model",
      supported.length > 0
        ? `No default model is configured for recipe '${kind}'; pass recipe.model (supported: ${supported.join(", ")}).`
        : `No built-in model is configured for recipe '${kind}'; self-hosted servers can register a compatible model with GRAD_EXTRA_MODELS_JSON and pass recipe.model.`,
    );
  }
  if (kind === "router") assertRouterModel(model);

  if (kind === "decision") assertDecisionModel(model);

  assertRecipeSupported(kind, model, catalog);

  return model;
};

const resolveAdapter = (
  request: PlanRunRequest,
  model: TrainableModel,
): ResolvedRunConfig["adapter"] => {
  const { recipe } = request;
  let adapter: ResolvedRunConfig["adapter"];

  if (recipe.kind === "embedding") {
    if (recipe.adapter !== undefined) {
      throw invalid(
        "adapter_not_supported",
        `Embedding recipes train all encoder weights ('encoder_full') and do not accept recipe.adapter ('${recipe.adapter.kind}'); omit recipe.adapter.`,
      );
    }
    adapter = { kind: "encoder_full" };
  } else if (recipe.kind === "router") {
    // Router runs are head-only: the model's adapter list (LoRA for its other recipes) doesn't apply.
    if (
      recipe.adapter !== undefined &&
      recipe.adapter.kind !== ROUTER_ADAPTER_KIND
    ) {
      throw invalid(
        "adapter_not_supported",
        `The router recipe trains ${routerBackbone}; adapter '${recipe.adapter.kind}' is not supported. Omit recipe.adapter.`,
      );
    }
    return { kind: ROUTER_ADAPTER_KIND };
  } else if (recipe.kind === "decision") {
    if (
      recipe.adapter !== undefined &&
      recipe.adapter.kind !== DECISION_ADAPTER_KIND
    ) {
      throw invalid(
        "adapter_not_supported",
        `DecisionModelRecipe trains ${decisionBackbone}; adapter '${recipe.adapter.kind}' is not supported. Omit recipe.adapter.`,
      );
    }
    return { kind: DECISION_ADAPTER_KIND };
  } else if (recipe.kind === "cartridge") {
    adapter =
      recipe.adapter?.kind === "prefix_kv"
        ? recipe.adapter
        : ({
            kind: "prefix_kv",
            num_tokens: recipe.num_tokens ?? 256,
          } satisfies AdapterSpec);
  } else {
    adapter = recipe.adapter ?? {
      kind: "lora",
      rank: 32,
      alpha: 32,
      merge_on_export: false,
      train_multimodal_projector: false,
    };
  }

  if (!model.adapters.includes(adapter.kind)) {
    throw invalid(
      "adapter_not_supported",
      `Model '${model.id}' does not support adapter '${adapter.kind}' (supported: ${model.adapters.join(", ")}).`,
    );
  }

  if (
    adapter.kind === "lora" &&
    adapter.train_multimodal_projector &&
    !model.modalities.some((m) => m !== "text")
  ) {
    throw invalid(
      "unsupported_modality",
      `Model '${model.id}' is text-only (modalities: [${model.modalities.join(", ")}]); train_multimodal_projector requires a multimodal model.`,
    );
  }

  return adapter;
};

/** Router candidates (explicit or discovered) checked against fallback and pricing. */
const resolveRouterCandidates = (
  recipe: PlanRunRequest["recipe"],
  usability: RecipeUsability,
): string[] => {
  const candidates = recipe.models ?? usability.discoveredModels ?? [];
  if (candidates.length < 2) {
    throw invalid(
      "router_candidates_required",
      "Router training needs scores for at least two candidate models: pass recipe.models or include scored responses from two or more models.",
    );
  }
  const known = new Set(candidates.map((c) => c.toLowerCase()));
  if (
    recipe.fallback !== undefined &&
    !known.has(recipe.fallback.trim().toLowerCase())
  ) {
    throw invalid(
      "router_fallback_not_candidate",
      `recipe.fallback '${recipe.fallback}' is not one of the candidates (${candidates.join(", ")}).`,
    );
  }
  const unknownPrices = Object.keys(recipe.pricing ?? {}).filter(
    (m) => !known.has(m.trim().toLowerCase()),
  );
  if (unknownPrices.length > 0) {
    throw invalid(
      "router_pricing_not_candidate",
      `recipe.pricing names models that are not candidates: ${unknownPrices.join(", ")}.`,
    );
  }

  return candidates;
};

export type LabelingPlan = NonNullable<PlanRunResponse["labeling"]>;

interface PlanContext {
  /** Router runs with rubric items: the labeling eval's estimate. */
  labeling?: LabelingPlan | null;
  catalog: ModelCatalog;
  datasetVersion: number;
  /** The artifact `recipe.model` names (continued training). */
  baseArtifact?: Artifact | null;
  /**
   * The version's record count when `records` is a sample of it: counts,
   * tokens and cost scale up by totalRecords / records.length.
   */
  totalRecords?: number;
}

type Start = {
  model: TrainableModel;
  adapter: ResolvedRunConfig["adapter"];
  base: BaseArtifact | null;
};

/** Base model, adapter and (for continued training) the starting artifact. */
const resolveStart = (request: PlanRunRequest, context: PlanContext): Start => {
  if (!isArtifactRef(request.recipe.model)) {
    const model = resolveModel(request, context.catalog);

    return { model, adapter: resolveAdapter(request, model), base: null };
  }

  const start = resolveContinuation(
    request.recipe,
    context.baseArtifact ?? null,
    context.catalog,
  );
  assertRecipeSupported(request.recipe.kind, start.model, context.catalog);

  return start;
};

/**
 * What one epoch puts through the model: the train items (records, pairs or
 * router prompt groups) and their tokens, each sequence capped at
 * `maxSeqLen` (`truncated` counts the capped ones), and the eval split's.
 */
const countTokens = (
  recipe: PlanRunRequest["recipe"],
  split: { train: readonly DatasetRecord[]; eval: readonly DatasetRecord[] },
  renderOptions: RenderOptions,
  maxSeqLen: number,
): {
  trainItems: number;
  totalTokens: number;
  trainedTokens: number;
  truncated: number;
  evalTokens: number;
} => {
  const { train, eval: evalSet } = split;
  let totalTokens = 0;
  let trainedTokens = 0;
  let truncated = 0;
  let evalTokens = 0;
  let trainItems = train.length;
  if (recipe.kind === "router") {
    // One item per prompt group, prompt tokens only (recipes/router.py).
    // Capped at the model's sequence length, like every sequence.
    const groups = routerGroups(train, recipe, renderOptions);
    trainItems = groups.length;
    totalTokens = groups.reduce((sum, t) => sum + Math.min(t, maxSeqLen), 0);
    trainedTokens = totalTokens;
    truncated = groups.filter((t) => t > maxSeqLen).length;
    evalTokens = routerGroups(evalSet, recipe, renderOptions).reduce(
      (sum, t) => sum + Math.min(t, maxSeqLen),
      0,
    );
  } else if (recipe.kind === "decision") {
    // One item per (record, answered question): a frozen forward of its prompt
    // (recipes/decision.py prepare). Records with a prompt over maxSeqLen are
    // skipped, not truncated: `truncated` counts them.
    trainItems = 0;
    const schema = recipe.questions as
      | Record<string, DecisionQuestionSpec>
      | undefined;
    for (const record of train) {
      const prompts = decisionPrompts(
        record,
        renderOptions.charsPerToken,
        schema,
      );
      if (prompts.some((t) => t > maxSeqLen)) {
        truncated += 1;
        continue;
      }
      trainItems += prompts.length;
      totalTokens += prompts.reduce((sum, t) => sum + t, 0);
    }
    trainedTokens = totalTokens;
    for (const record of evalSet) {
      const prompts = decisionPrompts(
        record,
        renderOptions.charsPerToken,
        schema,
      );
      if (prompts.every((t) => t <= maxSeqLen)) {
        evalTokens += prompts.reduce((sum, t) => sum + t, 0);
      }
    }
  } else if (recipe.kind === "dpo" || recipe.kind === "reward") {
    // One item per pair: prompt + chosen and prompt + rejected both go through the model.
    const pointwise =
      recipe.kind === "reward" && typeof recipe.rubric === "string"
        ? recipe.rubric
        : undefined;
    const sequenceTokens = (items: ChatMessage[][][]) =>
      items.map((sequences) =>
        sequences.map((messages) =>
          renderMessages("pair", messages, renderOptions),
        ),
      );
    const trainSides = sequenceTokens(preferenceItems(train, pointwise));
    trainItems = trainSides.length;
    for (const sides of trainSides) {
      for (const side of sides) {
        totalTokens += Math.min(side.total_tokens, maxSeqLen);
        trainedTokens += Math.min(side.trained_tokens, maxSeqLen);
        if (side.total_tokens > maxSeqLen) truncated += 1;
      }
    }
    for (const sides of sequenceTokens(preferenceItems(evalSet, pointwise))) {
      for (const side of sides) {
        evalTokens += Math.min(side.total_tokens, maxSeqLen);
      }
    }
  } else if (recipe.kind === "embedding") {
    trainItems = 0;
    const embOpts = {
      charsPerToken: renderOptions.charsPerToken,
      maxSeqLen,
      queryPrefix: recipe.query_prefix,
      docPrefix: recipe.doc_prefix,
    };
    for (const record of train) {
      const counts = estimateEmbeddingRecordTokens(record, embOpts);
      if (!counts) continue;
      trainItems += 1;
      totalTokens += counts.total;
      trainedTokens += counts.trained;
      if (counts.truncated > 0) truncated += 1;
    }
    for (const record of evalSet) {
      const counts = estimateEmbeddingRecordTokens(record, embOpts);
      if (counts) evalTokens += counts.total;
    }
  } else if (recipe.kind === "grpo") {
    trainItems = 0;
    const groupSize = recipe.group_size ?? 8;
    const maxTokens = recipe.max_tokens ?? 1024;
    const passes = (recipe.kl_coef ?? 0.04) > 0 ? 3 : 2;
    const needsRef = !GRPO_PROMPT_ONLY_VALIDATORS.has(
      recipe.validator ?? "exact_match",
    );
    const withSystem = (prompt: ChatMessage[]): ChatMessage[] => {
      if (!recipe.system_prompt) return prompt;
      if (prompt[0]?.role === "system") {
        return [
          {
            role: "system",
            content: `${recipe.system_prompt}\n\n${messageText(prompt[0])}`,
          },
          ...prompt.slice(1),
        ];
      }

      return [{ role: "system", content: recipe.system_prompt }, ...prompt];
    };
    const promptLen = (record: DatasetRecord): number | null => {
      const parts = recordPromptAndReference(record);
      if (!parts || !parts.prompt.some((m) => m.role === "user")) return null;
      if (needsRef && grpoReferenceText(record) === null) return null;

      return promptTokens(withSystem(parts.prompt), renderOptions);
    };
    for (const record of train) {
      const p = promptLen(record);
      if (p === null) continue;
      trainItems += 1;
      const seq = Math.min(p + maxTokens, maxSeqLen);
      const completion = Math.max(0, seq - p);
      totalTokens += groupSize * seq * passes;
      trainedTokens += groupSize * completion * passes;
      if (p + maxTokens > maxSeqLen) truncated += 1;
    }
    for (const record of evalSet) {
      const p = promptLen(record);
      if (p !== null) evalTokens += Math.min(p + maxTokens, maxSeqLen);
    }
  } else {
    for (const record of train) {
      const counts = estimateRecordTokens(record, renderOptions);
      totalTokens += Math.min(counts.total, maxSeqLen);
      trainedTokens += Math.min(counts.trained, maxSeqLen);
      if (counts.total > maxSeqLen) truncated += 1;
    }
    for (const record of evalSet) {
      evalTokens += Math.min(
        estimateRecordTokens(record, renderOptions).total,
        maxSeqLen,
      );
    }
  }

  return { trainItems, totalTokens, trainedTokens, truncated, evalTokens };
};

/** recipe.lr "auto": the model's calibrated rate for the recipe, scaled by sqrt(batch / calibration batch). */
const resolveLr = (
  recipe: PlanRunRequest["recipe"],
  model: TrainableModel,
  batchSize: number,
): { lr: number; lrSource: string } => {
  if (recipe.lr !== "auto") {
    return { lr: recipe.lr * recipe.lr_scale, lrSource: "explicit" };
  }
  const baseLr = (model.calibrated_lrs[recipe.kind] ??
    (recipe.kind === "grpo" ? model.calibrated_lrs.rl : undefined)) as number;
  const scale = Math.sqrt(batchSize / CALIBRATED_BATCH_SIZE) * recipe.lr_scale;

  return {
    lr: Number((baseLr * scale).toPrecision(3)),
    lrSource: `${AUTO_RULE_VERSION}: calibrated for ${model.id} at batch ${CALIBRATED_BATCH_SIZE}, sqrt batch scaling`,
  };
};

/** How often the trainer checkpoints and evaluates the held-out split, in steps. */
const cadence = (
  recipe: PlanRunRequest["recipe"],
  estimatedSteps: number,
): { checkpointEvery: number; evalEvery: number } => ({
  // Every 10% of steps and at least every 20 steps for LLM recipes; full
  // encoder checkpoints are larger and steps are fast, so small embedding runs
  // checkpoint every 25% of steps (at least every 10 steps, at most every 50).
  // The trainer also checkpoints every 5 minutes, and uploads in the background.
  checkpointEvery:
    recipe.kind === "embedding"
      ? Math.max(
          1,
          Math.min(
            estimatedSteps,
            Math.max(10, Math.min(50, Math.ceil(estimatedSteps * 0.25))),
          ),
        )
      : Math.max(1, Math.min(20, Math.floor(estimatedSteps * 0.1))),
  // auto: every 25% of the run, at most every 20 steps
  // (trainer.default_eval_every). An eval costs far more than a checkpoint,
  // so it doesn't follow the checkpoints; the trainer checkpoints at every
  // eval step.
  evalEvery:
    recipe.eval_every === "auto"
      ? Math.max(
          1,
          Math.min(
            estimatedSteps,
            Math.max(20, Math.ceil(estimatedSteps * 0.25)),
          ),
        )
      : recipe.eval_every,
});

/** Resolves every default for a run and estimates its cost. Throws ApiError(422). */
export const planRun = (
  sent: PlanRunRequest,
  records: readonly DatasetRecord[],
  context: PlanContext,
): PlanRunResponse => {
  const request = withRouterCandidates(sent);
  const { recipe } = request;
  const warnings: string[] = [];

  if (!isV0Recipe(recipe.kind)) {
    throw invalid(
      "recipe_deferred",
      `Recipe '${recipe.kind}' is deferred past v0 (it arrives in Wave 2); supported v0 recipes are ${V0_RECIPE_KINDS.join(", ")}.`,
    );
  }

  const { model, adapter, base } = resolveStart(request, context);
  assertMergedExportFits(recipe.kind, model, adapter);
  if (
    recipe.kind === "cartridge" &&
    recipe.teacher !== undefined &&
    context.catalog.find(recipe.teacher)?.family !== model.family
  ) {
    throw invalid(
      "unknown_model",
      `Teacher '${recipe.teacher}' is not a ${model.family} model in the trainable catalog; run \`grad models list\` (GET /v1/base-models).`,
    );
  }

  if (recipe.kind === "cartridge" && !recipe.context_text) {
    throw invalid(
      "cartridge_context_required",
      "Cartridge recipes need the document to compress: pass recipe.context_text (Context.from_file reads a local file).",
    );
  }

  if (records.length === 0) {
    throw invalid(
      "empty_dataset",
      `Dataset '${request.dataset}' has zero records.`,
    );
  }

  const observedModalities = validateRecordsMedia(records);
  if (observedModalities.has("image") || observedModalities.has("audio")) {
    const isMultimodalDistill =
      recipe.kind === "distill" && recipe.rollout?.kind === "off_policy";
    const supportsMultimodal =
      recipe.kind === "sft" ||
      recipe.kind === "dpo" ||
      recipe.kind === "reward" ||
      isMultimodalDistill;
    if (!supportsMultimodal) {
      throw invalid(
        "unsupported_modality",
        recipe.kind === "distill"
          ? "On-policy distillation only supports text records; pass rollout.kind='off_policy' for multimodal distillation."
          : `Recipe '${recipe.kind}' only supports text records; use 'sft', 'dpo', 'reward', off-policy 'distill', or the Trainer API for multimodal data.`,
      );
    }
    assertModalitiesSupported(model.id, model.modalities, observedModalities);
  }

  // A big version is planned from a spread sample; counts scale up.
  const total = Math.max(context.totalRecords ?? 0, records.length);
  const scale = total / records.length;
  const scaled = (n: number): number => Math.round(n * scale);
  if (scale > 1) {
    warnings.push(
      `Estimated from ${records.length} of the ${total} records (pages spread over the dataset); the run trains on all of them.`,
    );
  }

  const labelled = Array.isArray(recipe.rubric);
  const offPolicy =
    recipe.kind === "distill" && recipe.rollout?.kind === "off_policy";
  // recipe.questions are validated first: usability asks them of records without their own.
  const decisionSchema =
    recipe.kind === "decision" && recipe.questions !== undefined
      ? normalizeDecisionQuestions(recipe.questions)
      : undefined;
  const sampled = assessRecipeUsability(recipe.kind, records, {
    rubric: typeof recipe.rubric === "string" ? recipe.rubric : undefined,
    scoreRange: recipe.score_range,
    labelled,
    candidates: recipe.models,
    validator: recipe.validator,
    decisionQuestions: decisionSchema,
  });
  const usability = {
    ...sampled,
    usable: scaled(sampled.usable),
    unusable: total - scaled(sampled.usable),
    total,
  };
  if (usability.usable === 0) {
    throw invalid(
      "no_usable_records",
      `None of the ${usability.total} records in '${request.dataset}' can train recipe '${recipe.kind}' (${usability.reasons.join("; ")}). ${recordShapeHelp(recipe.kind)}`,
    );
  }
  const paired = recipe.kind === "dpo" || recipe.kind === "reward";
  if (usability.unusable > 0) {
    warnings.push(
      `${usability.unusable} of ${usability.total} records cannot be used by '${recipe.kind}' and will be skipped (${usability.reasons.join("; ")}); for example ${usability.examples.map((e) => `'${e}'`).join(", ")}.`,
    );
  }

  const resolvedParams = resolveRecipeParams(recipe, {
    defaultPooling: model.default_pooling,
    maxContextTokens: model.max_context_tokens,
    modelId: model.id,
  });
  const recipeParams = resolvedParams.params;
  if (recipe.kind === "decision") {
    warnings.push(
      ...numericLevelWarnings(
        records,
        recipeParams.questions as
          | Record<string, DecisionQuestionSpec>
          | undefined,
      ),
    );
  }
  if (recipe.kind === "decision" && recipeParams.questions !== undefined) {
    const labels = checkDecisionLabels(
      records,
      recipeParams.questions as Record<string, DecisionQuestionSpec>,
    );
    if (labels.errors.length > 0) {
      throw invalid(
        "decision_labels_invalid",
        `Records don't fit recipe.questions: ${labels.errors.join("; ")}. Fix the labels or the schema before training.`,
      );
    }
    if (labels.unanswered > 0) {
      warnings.push(
        `${labels.unanswered} answers are missing across the sampled records (a question a record doesn't answer is masked out of training).`,
      );
    }
  }
  if ((labelled || offPolicy) && !context.labeling) {
    throw new Error("This run trains on a labeling eval and needs its plan.");
  }
  let routerCandidates: string[] | null = null;
  if (recipe.kind === "router") {
    routerCandidates = resolveRouterCandidates(recipe, usability);
    recipeParams.models = routerCandidates;
  }

  const evalFraction =
    request.split?.eval_fraction ??
    (recipe.kind === "router" || recipe.kind === "decision" ? 0.15 : 0.1);
  const splitStrategy =
    request.split?.strategy ?? (paired ? "by_group" : "by_session");
  const splitSeed = request.split?.seed ?? 42;
  const { train, eval: evalSet } = splitForRecipe(recipe.kind, records, {
    strategy: splitStrategy,
    eval_fraction: evalFraction,
    seed: splitSeed,
  });

  if (evalSet.length === 0) {
    warnings.push(
      "The eval split is empty; eval metrics will be unavailable. Add records or raise split.eval_fraction.",
    );
  }

  const trainOn = recipe.train_on ?? "last";
  const thinking = recipe.thinking ?? "auto";
  const preserveThinking = recipe.preserve_thinking ?? false;
  const reduction = resolvedParams.reduction;
  const renderOptions: RenderOptions = {
    templateRevision: model.template_revision,
    train_on: trainOn,
    thinking,
    preserve_thinking: preserveThinking,
    charsPerToken: context.catalog.charsPerToken(model.id),
  };

  const maxSeqLen =
    recipe.kind === "decision" && typeof recipeParams.max_seq_len === "number"
      ? recipeParams.max_seq_len
      : (recipe.kind === "embedding" || recipe.kind === "router") &&
          typeof resolvedParams.params.max_seq_len === "number"
        ? Math.min(
            resolvedParams.params.max_seq_len,
            model.max_context_tokens,
            TRAINER_MAX_SEQ_LEN,
          )
        : Math.min(model.max_context_tokens, TRAINER_MAX_SEQ_LEN);
  const counted = countTokens(
    recipe,
    { train, eval: evalSet },
    renderOptions,
    maxSeqLen,
  );
  const trainItems = scaled(counted.trainItems);
  const totalTokens = scaled(counted.totalTokens);
  const trainedTokens = scaled(counted.trainedTokens);
  const evalTokens = scaled(counted.evalTokens);
  const truncated = scaled(counted.truncated);

  if (recipe.kind === "sft" && thinking === "auto") {
    const thinkingWarning = thinkingAutoGuardrailWarning(model, train);
    if (thinkingWarning) warnings.push(thinkingWarning);
  }

  let routerSummary: RouterPlanSummary | null = null;
  if (recipe.kind === "router" && routerCandidates) {
    const analyzed = analyzeRouterPlan({
      recipe,
      candidates: routerCandidates,
      allRecords: records,
      trainRecords: train,
      evalRecords: evalSet,
      splitStrategy,
      splitSeed,
      maxSeqLen,
      renderOptions,
      scale,
      groupKeyOf: routerGroupKey,
    });
    routerSummary = analyzed.summary;
    warnings.push(...analyzed.warnings);
  }

  let distill: DistillPlan | null = null;
  if (recipe.kind === "distill") {
    distill = planDistill(
      request,
      model,
      context.catalog,
      { train, eval: evalSet },
      renderOptions,
      scale,
    );
    warnings.push(...distill.warnings);
    recipeParams.rollout = distill.rollout;
    if (distill.teacherTokenWeight !== null) {
      recipeParams.teacher_token_weight = distill.teacherTokenWeight;
    }
  }

  const batchSize =
    recipe.batch_size ?? defaultBatchSize(recipe.kind, trainItems);
  const resolvedLr = resolveLr(recipe, model, batchSize);
  const { lr } = resolvedLr;
  // A router's head trains on cached states with its own schedule (recipes/router.py
  // MLPHead): the run's lr, epochs and batch size don't apply, so say so.
  const lrSource =
    recipe.kind === "router"
      ? "unused: the router's MLP head trains at its own learning rates (3e-4 and 1e-3, early-stopped)"
      : resolvedLr.lrSource;
  if (recipe.kind === "router") {
    const ignored = [
      ...(recipe.lr !== "auto" || recipe.lr_scale !== 1 ? ["lr"] : []),
      ...(recipe.epochs !== 1 ? ["epochs"] : []),
      ...(recipe.batch_size !== undefined ? ["batch_size"] : []),
    ];
    if (ignored.length > 0) {
      warnings.push(
        `The router recipe ignores ${ignored.map((f) => `recipe.${f}`).join(", ")}: it encodes each prompt once and trains its MLP head with its own schedule (AdamW at learning rates 3e-4 and 1e-3, batch 256, early-stopped on held-out prompts). Omit them.`,
      );
    }
  }

  // As the trainer's loop: whole batches per epoch (contrastive embedding
  // drops tiny trailing remainder batches < 8 when there is >1 batch).
  const effectiveTrainItems =
    recipe.kind === "embedding"
      ? effectiveEmbeddingTrainItems(trainItems, batchSize)
      : trainItems;
  const stepsPerEpoch = Math.max(1, Math.ceil(effectiveTrainItems / batchSize));
  // Router and decision training is one step, the head fits (recipes/router.py and
  // recipes/decision.py fixed_steps), whatever the epochs and batch size.
  const rawSteps =
    recipe.kind === "router" || recipe.kind === "decision"
      ? 1
      : stepsPerEpoch * recipe.epochs;
  const estimatedSteps =
    recipe.kind === "grpo" && recipe.max_steps !== undefined
      ? Math.min(rawSteps, recipe.max_steps)
      : rawSteps;
  if (
    estimatedSteps < 100 &&
    recipe.max_steps === undefined &&
    recipe.kind !== "router" &&
    recipe.kind !== "decision"
  ) {
    warnings.push(
      fewStepsWarning({
        kind: recipe.kind,
        steps: estimatedSteps,
        stepsPerEpoch,
        items: trainItems,
        epochs: recipe.epochs,
        batchSize,
      }),
    );
  }
  if (truncated > 0) {
    warnings.push(
      recipe.kind === "decision"
        ? `${truncated} training records have a question prompt over ${maxSeqLen} tokens and will be skipped (raise recipe.max_seq_len, up to ${model.max_context_tokens}).`
        : `${truncated} training records exceed ${maxSeqLen} tokens and will be truncated.`,
    );
  }

  const fullEpochs = Math.floor(estimatedSteps / stepsPerEpoch);
  const remSteps = estimatedSteps % stepsPerEpoch;
  const processedItems =
    fullEpochs * effectiveTrainItems +
    Math.min(effectiveTrainItems, remSteps * batchSize);
  const effectiveEpochs =
    effectiveTrainItems > 0 ? processedItems / effectiveTrainItems : 0;
  // Router and decision backbones are frozen: each training prompt is read once
  // (recipes/router.py and recipes/decision.py prepare); the heads are fitted on
  // the cached states.
  const estimatedTokens = distill
    ? distill.estimatedTokens
    : recipe.kind === "router" || recipe.kind === "decision"
      ? totalTokens
      : estimatedSteps < rawSteps
        ? Math.round(totalTokens * effectiveEpochs)
        : totalTokens * recipe.epochs;
  const price = model.price_per_million_tokens_usd;
  const labeling = context.labeling ?? null;
  // What the run bills: every token through the model on a training step, at
  // the base's price (on-policy teacher tokens weighted to it). Held-out evals
  // during training aren't billed; labeling and recipe.evals bill as evals.
  const runCostUsd = (estimatedTokens / 1_000_000) * price;
  const teacherUsd = distill?.teacher?.estimated_cost_usd ?? 0;
  const evalUsd = labeling?.estimated_cost_usd ?? 0;
  const estimatedCostUsd = Number((runCostUsd + evalUsd).toFixed(6));
  if (labeling && offPolicy) {
    warnings.push(
      `Before training, the teacher '${recipe.teacher ?? ""}' answers each prompt in a labeling eval: ${labeling.estimated_model_calls} model calls, about $${labeling.estimated_cost_usd.toFixed(4)} (billed as an eval).`,
    );
  } else if (labeling) {
    warnings.push(
      `Before training, a labeling eval replays each prompt against ${(recipe.models ?? []).join(", ")} and scores the answers with your rubric: ${labeling.estimated_model_calls} model calls and ${labeling.estimated_judge_calls} judge calls, about $${labeling.estimated_cost_usd.toFixed(4)} (billed as an eval).`,
    );
  }
  if (
    request.max_cost_usd !== undefined &&
    nanoUsd(runCostUsd) > nanoUsd(request.max_cost_usd)
  ) {
    warnings.push(
      `Estimated training cost (${formatUsd(runCostUsd)}) exceeds max_cost_usd (${formatUsd(request.max_cost_usd)}); the run will stop early with status stopped_budget.`,
    );
  }

  const { checkpointEvery, evalEvery } = cadence(recipe, estimatedSteps);
  if (evalEvery > estimatedSteps) {
    warnings.push(
      `eval_every=${evalEvery} is more than the ${estimatedSteps} estimated steps; the held-out split is evaluated only at the end.`,
    );
  }

  const teacherId =
    distill?.teacher?.model ??
    (recipe.kind === "cartridge" ? recipe.teacher : undefined);
  const teacher = teacherId ? (context.catalog.find(teacherId) ?? null) : null;
  const minGpuMemoryGb = requiredGpuMemoryGb(model, teacher);
  assertFitsOneGpu(recipe.kind, model, teacher, minGpuMemoryGb);
  const evals = Math.ceil(estimatedSteps / evalEvery) + 1;
  const estimatedDurationS = estimateDurationS({
    kind: recipe.kind,
    model,
    trainTokens: estimatedTokens,
    evalTokens,
    evals,
    stepCheckpoints: Math.ceil(estimatedSteps / checkpointEvery),
  });

  const resolvedConfig: ResolvedRunConfig = {
    rule_version: AUTO_RULE_VERSION,
    dataset: request.dataset,
    dataset_version: context.datasetVersion,
    name: request.name,
    recipe_kind: recipe.kind,
    model: model.id,
    template_revision: model.template_revision,
    adapter,
    lr,
    lr_source: lrSource,
    batch_size: batchSize,
    epochs: recipe.epochs,
    schedule: recipe.schedule,
    warmup: recipe.warmup,
    train_on: trainOn,
    thinking,
    preserve_thinking: preserveThinking,
    reduction,
    select: recipe.select,
    checkpoint_every_steps: checkpointEvery,
    eval_every_steps: evalEvery,
    optimizer: resolvedParams.optimizer,
    checkpoint_ttl_days: recipe.checkpoint_ttl_days,
    split: {
      strategy: splitStrategy,
      eval_fraction: evalFraction,
      seed: splitSeed,
      train_records: scaled(train.length),
      eval_records: scaled(evalSet.length),
    },
    label_eval_id: null,
    base_artifact: base,
    recipe_params: recipeParams,
  };

  return {
    resolved_config: resolvedConfig,
    dataset_version: context.datasetVersion,
    usable_records: usability.usable,
    total_records: usability.total,
    estimated_steps: estimatedSteps,
    estimated_tokens: estimatedTokens,
    estimated_cost_usd: estimatedCostUsd,
    estimated_duration_s: estimatedDurationS,
    min_gpu_memory_gb: minGpuMemoryGb,
    price_per_million_tokens: price,
    trained_token_fraction:
      totalTokens > 0 ? Number((trainedTokens / totalTokens).toFixed(4)) : 0,
    labeling,
    teacher: distill?.teacher ?? null,
    cost_breakdown: {
      train_usd: Number(Math.max(0, runCostUsd - teacherUsd).toFixed(6)),
      teacher_usd: teacherUsd,
      eval_usd: Number(evalUsd.toFixed(6)),
    },
    router_summary: routerSummary,
    warnings,
  };
};
