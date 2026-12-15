import type {
  LossSpec,
  OptimizerSpec,
  RecipeKind,
  RecipeSpec,
  TrainableModel,
} from "./contracts.js";
import { normalizeDecisionQuestions } from "./decision-schema.js";
import { invalid } from "./errors.js";

/** Recipe-specific RecipeSpec fields and the recipes that use them. */
const RECIPE_FIELDS = {
  beta: ["dpo"],
  candidates: ["router"],
  models: ["router"],
  max_quality_drop: ["router"],
  rubric: ["router", "reward"],
  pricing: ["router"],
  fallback: ["router"],
  score_range: ["router"],
  context_text: ["cartridge", "distill"],
  num_tokens: ["cartridge"],
  max_new_tokens: ["cartridge"],
  slot_token: ["cartridge"],
  teacher: ["cartridge", "distill"],
  rollout: ["distill"],
  temp: ["embedding"],
  pool: ["embedding"],
  matryoshka_dims: ["embedding"],
  query_prefix: ["embedding"],
  doc_prefix: ["embedding"],
  max_seq_len: ["embedding", "router", "decision"],
  questions: ["decision"],
  validator: ["grpo"],
  validator_pattern: ["grpo"],
  system_prompt: ["grpo"],
  group_size: ["grpo"],
  max_tokens: ["grpo"],
  temperature: ["grpo"],
  advantage: ["grpo"],
  kl_coef: ["grpo"],
  clip_low: ["grpo"],
  clip_high: ["grpo"],
  skip_zero_var: ["grpo"],
  max_steps: ["grpo"],
} as const satisfies Partial<Record<keyof RecipeSpec, readonly RecipeKind[]>>;

const LLM_ONLY_FIELDS = [
  "thinking",
  "train_on",
  "preserve_thinking",
  "reasoning_effort",
  "reduction",
] as const;

const LOSS_RECIPES: Record<LossSpec["kind"], readonly RecipeKind[]> = {
  cross_entropy: ["sft", "distill"],
  dpo: ["dpo"],
  infonce: ["embedding"],
  top_k_kl_distill: ["cartridge", "distill"],
  grpo: ["grpo"],
};

export const normalizeGrpoValidator = (
  validator: RecipeSpec["validator"] | undefined,
): string => {
  if (validator === undefined) return "exact_match";
  if (validator === "math") return "math_equivalence";
  if (validator === "json_valid") return "json";

  return validator;
};

/**
 * A request whose router `candidates` (the name SDKs use) are folded into
 * `models`, the name the planner, labeling and the trainer read. Sending both
 * with different lists is a 422.
 */
export const withRouterCandidates = <T extends { recipe: RecipeSpec }>(
  request: T,
): T => {
  const { candidates, models } = request.recipe;
  if (candidates === undefined) return request;
  if (
    models !== undefined &&
    JSON.stringify(models) !== JSON.stringify(candidates)
  ) {
    throw invalid(
      "recipe_param_invalid",
      "recipe.candidates and recipe.models (its deprecated alias) differ; send only candidates.",
    );
  }
  const { candidates: _alias, ...recipe } = request.recipe;

  return { ...request, recipe: { ...recipe, models: candidates } };
};

/**
 * Prompt tokens a router reads when recipe.max_seq_len is unset (its last ones:
 * recipes/router.py ROUTER_MAX_SEQ_LEN).
 */
export const ROUTER_MAX_SEQ_LEN = 8192;

/**
 * Prompt tokens a decision question may take when recipe.max_seq_len is unset:
 * longer records are skipped (recipes/decision.py DECISION_MAX_SEQ_LEN).
 */
export const DECISION_MAX_SEQ_LEN = 8192;

const DEFAULT_OPTIMIZER: OptimizerSpec = {
  kind: "adamw",
  betas: [0.9, 0.95],
  weight_decay: 0,
  grad_clip: 1.0,
};

interface ResolvedRecipeParams {
  /** Recipe-specific values forwarded to the trainer as `recipe_params`. */
  params: Record<string, unknown>;
  optimizer: OptimizerSpec;
  reduction: "per_example" | "per_token";
}

const conflict = (field: string, lossField: string): never => {
  throw invalid(
    "recipe_param_conflict",
    `recipe.${field} conflicts with recipe.loss.${lossField}; set one of them.`,
  );
};

const pick = <T>(
  shorthand: T | undefined,
  fromLoss: T | undefined,
  names: [string, string],
): T | undefined => {
  if (
    shorthand !== undefined &&
    fromLoss !== undefined &&
    shorthand !== fromLoss
  ) {
    conflict(...names);
  }

  return fromLoss ?? shorthand;
};

const assertFieldsApply = (recipe: RecipeSpec): void => {
  for (const [field, kinds] of Object.entries(RECIPE_FIELDS)) {
    if (recipe[field as keyof RecipeSpec] === undefined) continue;
    if (!(kinds as readonly string[]).includes(recipe.kind)) {
      throw invalid(
        "recipe_param_unsupported",
        `recipe.${field} does not apply to recipe '${recipe.kind}' (it is a parameter of: ${kinds.join(", ")}).`,
      );
    }
  }

  if (recipe.kind === "embedding") {
    for (const field of LLM_ONLY_FIELDS) {
      if (recipe[field] !== undefined) {
        throw invalid(
          "recipe_param_unsupported",
          `recipe.${field} does not apply to recipe 'embedding' (it is an LLM training parameter).`,
        );
      }
    }
  }

  if (recipe.loss && !LOSS_RECIPES[recipe.loss.kind].includes(recipe.kind)) {
    const own = Object.entries(LOSS_RECIPES)
      .filter(([, kinds]) => kinds.includes(recipe.kind))
      .map(([kind]) => kind);
    throw invalid(
      "loss_unsupported",
      own.length > 0
        ? `Recipe '${recipe.kind}' trains with loss kind ${own.join(" or ")}, not '${recipe.loss.kind}'.`
        : `Recipe '${recipe.kind}' chooses its loss itself (per question type for decision models); remove recipe.loss.`,
    );
  }
};

const ROUTER_KEYS = ["pricing", "fallback", "max_quality_drop"];

/** The score a labeling eval writes on router records (its combined rubric score). */
export const LABEL_SCORE = "rubric";
const CARTRIDGE_KEYS = [
  "context_text",
  "num_tokens",
  "teacher",
  "max_new_tokens",
  "slot_token",
];

export interface ResolveRecipeParamsOptions {
  defaultPooling?: TrainableModel["default_pooling"];
  maxContextTokens?: number | undefined;
  modelId?: string | undefined;
}

/**
 * Validates the recipe-specific parameters of a RecipeSpec and maps them to the
 * trainer's `recipe_params`. A parameter a recipe cannot honour is a 422, never
 * a silent drop.
 */
export const resolveRecipeParams = (
  recipe: RecipeSpec,
  options: ResolveRecipeParamsOptions = {},
): ResolvedRecipeParams => {
  assertFieldsApply(recipe);

  const params: Record<string, unknown> = {};
  const copy = (keys: readonly string[]) => {
    for (const key of keys) {
      const value = recipe[key as keyof RecipeSpec];
      if (value !== undefined) params[key] = value;
    }
  };

  const loss = recipe.loss;
  const reduction =
    pick(
      recipe.reduction,
      loss?.kind === "cross_entropy" ? loss.reduction : undefined,
      ["reduction", "reduction"],
    ) ?? "per_example";

  switch (recipe.kind) {
    case "dpo": {
      const beta = pick(
        recipe.beta,
        loss?.kind === "dpo" ? loss.beta : undefined,
        ["beta", "beta"],
      );
      params.loss = { kind: "dpo", beta: beta ?? 0.1 };
      break;
    }
    case "embedding": {
      const temp = pick(
        recipe.temp,
        loss?.kind === "infonce" ? loss.temp : undefined,
        ["temp", "temp"],
      );
      params.loss = { kind: "infonce", temp: temp ?? 0.05 };
      params.pool = recipe.pool?.kind ?? options.defaultPooling ?? "mean";

      if (recipe.matryoshka_dims !== undefined) {
        const unique = new Set(recipe.matryoshka_dims);
        if (unique.size !== recipe.matryoshka_dims.length) {
          throw invalid(
            "recipe_param_invalid",
            "recipe.matryoshka_dims must not contain duplicate dimensions.",
          );
        }
        params.matryoshka_dims = [...recipe.matryoshka_dims].sort(
          (a, b) => a - b,
        );
      }

      if (recipe.query_prefix !== undefined) {
        params.query_prefix = recipe.query_prefix;
      }

      if (recipe.doc_prefix !== undefined) {
        params.doc_prefix = recipe.doc_prefix;
      }

      if (recipe.max_seq_len !== undefined) {
        if (
          options.maxContextTokens !== undefined &&
          recipe.max_seq_len > options.maxContextTokens
        ) {
          throw invalid(
            "max_seq_len_exceeds_context",
            `recipe.max_seq_len (${recipe.max_seq_len}) exceeds model '${options.modelId ?? "encoder"}' max context (${options.maxContextTokens} tokens).`,
          );
        }
        params.max_seq_len = recipe.max_seq_len;
      }
      break;
    }
    case "cartridge":
      copy(CARTRIDGE_KEYS);
      params.loss = {
        kind: "top_k_kl_distill",
        top_k: loss?.kind === "top_k_kl_distill" ? (loss.top_k ?? 20) : 20,
      };
      break;
    case "distill": {
      const rollout = recipe.rollout ?? { kind: "on_policy" };
      const onPolicy = rollout.kind === "on_policy";
      if (onPolicy && loss?.kind === "cross_entropy") {
        throw invalid(
          "loss_unsupported",
          "On-policy distillation trains with losses.TopKKLDistill against the teacher's logits; losses.CrossEntropy needs rollout=OffPolicy().",
        );
      }
      if (!onPolicy && loss?.kind === "top_k_kl_distill") {
        throw invalid(
          "loss_unsupported",
          "Off-policy distillation trains on the teacher's answers with losses.CrossEntropy (the inference endpoint returns text, not logits); use rollout=OnPolicy() for losses.TopKKLDistill.",
        );
      }
      if (!onPolicy && recipe.context_text !== undefined) {
        throw invalid(
          "distill_context_needs_on_policy",
          "recipe.context is read by the teacher during on-policy distillation; it can't be combined with rollout=OffPolicy().",
        );
      }
      copy(["teacher", "context_text"]);
      params.rollout = rollout;
      params.loss = onPolicy
        ? {
            kind: "top_k_kl_distill",
            top_k: loss?.kind === "top_k_kl_distill" ? (loss.top_k ?? 32) : 32,
          }
        : { kind: "cross_entropy" };
      break;
    }
    case "reward":
      if (recipe.rubric !== undefined && typeof recipe.rubric !== "string") {
        throw invalid(
          "reward_rubric_unsupported",
          "RewardModelRecipe(rubric=...) takes the name of a score in [0, 1] already on your records, not Judge or validator items.",
        );
      }
      if (recipe.rubric !== undefined) params.rubric = recipe.rubric;
      break;
    case "router": {
      copy(ROUTER_KEYS);
      if (recipe.score_range !== undefined) {
        const [min = Number.NaN, max = Number.NaN] = recipe.score_range;
        if (!Number.isFinite(min) || !Number.isFinite(max) || !(min < max)) {
          throw invalid(
            "recipe_param_invalid",
            `recipe.score_range must be [min, max] with min < max, got [${min}, ${max}].`,
          );
        }
        if (Array.isArray(recipe.rubric)) {
          throw invalid(
            "recipe_param_unsupported",
            "recipe.score_range rescales scores already on your records; a Judge or validator rubric labels them in [0, 1]. Omit score_range.",
          );
        }
        if (min !== 0 || max !== 1) params.score_range = [min, max];
      }
      if (
        recipe.max_seq_len !== undefined &&
        options.maxContextTokens !== undefined &&
        recipe.max_seq_len > options.maxContextTokens
      ) {
        throw invalid(
          "max_seq_len_exceeds_context",
          `recipe.max_seq_len (${recipe.max_seq_len}) exceeds model '${options.modelId ?? "router"}' max context (${options.maxContextTokens} tokens).`,
        );
      }
      params.max_seq_len = Math.min(
        recipe.max_seq_len ?? ROUTER_MAX_SEQ_LEN,
        options.maxContextTokens ?? Number.POSITIVE_INFINITY,
      );
      if (recipe.rubric !== undefined) {
        params.rubric =
          typeof recipe.rubric === "string" ? recipe.rubric : LABEL_SCORE;
      }
      break;
    }
    case "grpo": {
      const validator = normalizeGrpoValidator(recipe.validator);
      if (validator === "regex") {
        if (!recipe.validator_pattern) {
          throw invalid(
            "recipe_param_invalid",
            "recipe.validator='regex' requires recipe.validator_pattern.",
          );
        }
        try {
          new RegExp(recipe.validator_pattern);
        } catch (err) {
          throw invalid(
            "recipe_param_invalid",
            `Invalid recipe.validator_pattern: ${err instanceof Error ? err.message : String(err)}`,
          );
        }
        params.validator_pattern = recipe.validator_pattern;
      } else if (recipe.validator_pattern !== undefined) {
        throw invalid(
          "recipe_param_unsupported",
          `recipe.validator_pattern only applies when recipe.validator is 'regex' (got '${validator}').`,
        );
      }

      const maxTokens = recipe.max_tokens ?? 1024;
      if (
        options.maxContextTokens !== undefined &&
        maxTokens >= options.maxContextTokens
      ) {
        throw invalid(
          "recipe_param_invalid",
          `recipe.max_tokens (${maxTokens}) must be less than model '${options.modelId ?? "llm"}' max context (${options.maxContextTokens} tokens).`,
        );
      }

      const clipLow =
        pick(
          recipe.clip_low,
          loss?.kind === "grpo" ? loss.clip_low : undefined,
          ["clip_low", "clip_low"],
        ) ?? 0.2;
      const clipHigh =
        pick(
          recipe.clip_high,
          loss?.kind === "grpo" ? loss.clip_high : undefined,
          ["clip_high", "clip_high"],
        ) ?? 0.2;

      params.validator = validator;
      if (recipe.system_prompt !== undefined) {
        params.system_prompt = recipe.system_prompt;
      }
      params.group_size = recipe.group_size ?? 8;
      params.max_tokens = maxTokens;
      params.temperature = recipe.temperature ?? 1.0;
      params.advantage = recipe.advantage ?? "group_std";
      params.kl_coef = recipe.kl_coef ?? 0.04;
      params.skip_zero_var = recipe.skip_zero_var ?? true;
      if (recipe.max_steps !== undefined) {
        params.max_steps = recipe.max_steps;
      }
      params.loss = { kind: "grpo", clip_low: clipLow, clip_high: clipHigh };
      break;
    }
    case "decision":
      if (
        recipe.max_seq_len !== undefined &&
        options.maxContextTokens !== undefined &&
        recipe.max_seq_len > options.maxContextTokens
      ) {
        throw invalid(
          "max_seq_len_exceeds_context",
          `recipe.max_seq_len (${recipe.max_seq_len}) exceeds model '${options.modelId ?? "decision"}' max context (${options.maxContextTokens} tokens).`,
        );
      }
      params.max_seq_len = Math.min(
        recipe.max_seq_len ?? DECISION_MAX_SEQ_LEN,
        options.maxContextTokens ?? Number.POSITIVE_INFINITY,
      );
      if (recipe.questions !== undefined) {
        params.questions = normalizeDecisionQuestions(recipe.questions);
      }
      break;
    default:
      // sft: cross_entropy (reduction above).
      break;
  }

  return {
    params,
    optimizer: { ...DEFAULT_OPTIMIZER, ...recipe.optimizer },
    reduction,
  };
};
