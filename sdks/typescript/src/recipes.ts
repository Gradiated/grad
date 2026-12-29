import type { AdapterSpec, LoggerSpec, LossSpec, OptimizerSpec, PoolingSpec, RecipeEval, RecipeKind, RecipeSpec, RolloutSpec, SplitSpec } from "./generated/models.js";
import { isNodeRuntime } from "./core.js";
import { GradUsageError } from "./errors.js";
import { toRubric, type RubricInput } from "./rubrics.js";
import { integrationName, type IntegrationLike } from "./resources/integrations.js";
import { type Candidates, nativeCandidates } from "./routing.js";
import { decisionQuestions, jsonSchemaOf, recipeQuestionJson } from "./schemas.js";

/** A catalog model id, or an Artifact (`name@version`) to keep training its adapter (SFT and DPO). */
export type ModelRef = string | { name: string; version: string };

const modelId = (model: ModelRef): string => (typeof model === "string" ? model : `${model.name}@${model.version}`);

export const adapters = {
  /** LoRA adapter (`rank` default 32; `alpha` is fixed at 32 by the server's lr table). */
  lora: (
    options: {
      rank?: number;
      alpha?: number;
      mergeOnExport?: boolean;
      trainMultimodalProjector?: boolean;
    } = {},
  ): AdapterSpec => ({
    kind: "lora",
    ...(options.rank !== undefined ? { rank: options.rank } : {}),
    ...(options.alpha !== undefined ? { alpha: options.alpha } : {}),
    ...(options.mergeOnExport !== undefined ? { mergeOnExport: options.mergeOnExport } : {}),
    ...(options.trainMultimodalProjector !== undefined
      ? { trainMultimodalProjector: options.trainMultimodalProjector }
      : {}),
  }),
  /** Trainable prefix KV tokens (cartridges); default 256 tokens. */
  prefixKv: (options: { numTokens?: number } = {}): AdapterSpec => ({
    kind: "prefix_kv",
    ...(options.numTokens !== undefined ? { numTokens: options.numTokens } : {}),
  }),
  /** Frozen backbone with a trained head (routers, decision models). */
  frozenHead: (): AdapterSpec => ({ kind: "frozen_head" }),
};

const split =
  (strategy: NonNullable<SplitSpec["strategy"]>) =>
  (options: { evalFraction?: number; seed?: number } = {}): SplitSpec => ({
    strategy,
    ...(options.evalFraction !== undefined ? { evalFraction: options.evalFraction } : {}),
    ...(options.seed !== undefined ? { seed: options.seed } : {}),
  });

/** Train/eval splits (pass as `runs.create({ split })`). Default: by session, 10% held out (15% for routers and decision models). */
export const splits = {
  bySession: split("by_session"),
  byGroup: split("by_group"),
  random: split("random"),
};

/** The loss each recipe trains with (only its parameters are tunable), and a trainer's `forwardBackward` losses. */
export const losses = {
  /** `reduction` is a recipe option; `scale` (default 1 / the call's weight sum) a trainer's. */
  crossEntropy: (options: { reduction?: "per_example" | "per_token"; scale?: number } = {}) => ({ kind: "cross_entropy" as const, ...options }),
  /** A trainer loss: `scale * sum(coefficients * logprob)` over token datums' `coefficients` (scale 1 by default). */
  linear: (options: { scale?: number } = {}) => ({ kind: "linear" as const, ...options }),
  /** A trainer RL loss: `scale * sum(w * -ratio * advantage)`, `ratio = exp(logprob - samplingLogprob)`; reads `weights`, `samplingLogprobs`, `advantages`. */
  importanceSampling: (options: { scale?: number } = {}) => ({ kind: "importance_sampling" as const, ...options }),
  /** A trainer RL loss: PPO's clipped surrogate (clips 0.2 / 0.2 by default) over the same datum fields as `importanceSampling`. */
  ppo: (options: { clipLow?: number; clipHigh?: number; scale?: number } = {}) => ({ kind: "ppo" as const, ...options }),
  /** A trainer RL loss: clipped importance-sampling policy optimization (clips 0.2 / 0.2 by default). Prefer `ppo` for async/stale rollouts. */
  cispo: (options: { clipLow?: number; clipHigh?: number; scale?: number } = {}) => ({ kind: "cispo" as const, ...options }),
  /** A trainer RL loss: direct reward optimization with quadratic log-prob penalty (`beta` default 0.05), strictly masked by `weights`. */
  dro: (options: { beta?: number; scale?: number } = {}) => ({ kind: "dro" as const, ...options }),
  /** A trainer RL loss: asymmetric clipped REINFORCE (`clipLow` 0.2, `clipHigh` 0.28) with optional k3 KL penalty (`klCoef` 0.0). */
  stableReinforce: (options: { clipLow?: number; clipHigh?: number; klCoef?: number; scale?: number } = {}) => ({ kind: "stable_reinforce" as const, ...options }),
  /** A trainer preference loss: SimPO over paired `[chosen_0, rejected_0, ...]` datums (`beta` 2.0, `gamma` 0.5). */
  simpo: (options: { beta?: number; gamma?: number; scale?: number } = {}) => ({ kind: "simpo" as const, ...options }),
  /** A trainer preference loss: ORPO over paired `[chosen_0, rejected_0, ...]` datums (`beta` 0.1). */
  orpo: (options: { beta?: number; scale?: number } = {}) => ({ kind: "orpo" as const, ...options }),
  /** A trainer alignment loss: KTO on unpaired datums with `refLogprobs` and `+1`/`-1` `advantages` (`beta` 0.1). */
  kto: (options: { beta?: number; desirableWeight?: number; undesirableWeight?: number; scale?: number } = {}) => ({ kind: "kto" as const, ...options }),
  /** A trainer unlearning loss: Negative Preference Optimization on forget datums with `refLogprobs` (`beta` 0.1). */
  npo: (options: { beta?: number; scale?: number } = {}) => ({ kind: "npo" as const, ...options }),
  /** A trainer retain/SFT loss: `cross_entropy + beta * kl(lp, ref_lp)` with `mode` `"k3"` (default) or `"mse"`. */
  klAnchor: (options: { beta?: number; mode?: "k3" | "mse"; scale?: number } = {}) => ({ kind: "kl_anchor" as const, ...options }),
  dpo: (options: { beta?: number } = {}) => ({ kind: "dpo" as const, ...options }),
  grpo: (options: { clipLow?: number; clipHigh?: number } = {}): LossSpec => ({ kind: "grpo", ...options }),
  infoNCE: (options: { temp?: number } = {}) => ({ kind: "infonce" as const, ...options }),
  topKKLDistill: (options: { topK?: number } = {}): LossSpec => ({ kind: "top_k_kl_distill", ...options }),
};

/** Distillation rollouts (`recipes.distill({ rollout })`). */
export const rollouts = {
  /** The student writes each answer (default "auto": sized from your records) and the teacher scores those tokens. */
  onPolicy: (options: { maxNewTokens?: number | "auto" } = {}): RolloutSpec => ({
    kind: "on_policy",
    ...(options.maxNewTokens !== undefined && options.maxNewTokens !== "auto" ? { maxNewTokens: options.maxNewTokens } : {}),
  }),
  /** The teacher answers each prompt once through the inference endpoint (a labeling eval) and the student trains on them. */
  offPolicy: (options: { maxNewTokens?: number } = {}): RolloutSpec => ({
    kind: "off_policy",
    ...(options.maxNewTokens !== undefined ? { maxNewTokens: options.maxNewTokens } : {}),
  }),
};

/** AdamW settings (`lr` here is the same as the recipe's `lr`; `eps` and `objective` are trainer settings). */
export const optim = {
  adamW: (options: { lr?: number | "auto"; objective?: "sft" | "rl" | "dpo"; betas?: [number, number]; eps?: number; weightDecay?: number; gradClip?: number } = {}) => ({ kind: "adamw" as const, ...options }),
};

/** Embedding pooling. */
export const pooling = {
  mean: (): PoolingSpec => ({ kind: "mean" }),
  cls: (): PoolingSpec => ({ kind: "cls" }),
};

/** Text baked into a cartridge. */
export class Context {
  private readonly source: { text: string } | { file: string };

  private constructor(source: { text: string } | { file: string }) {
    this.source = source;
  }

  static fromText(text: string): Context {
    return new Context({ text });
  }

  /** Read from disk when the run is submitted (Node only). */
  static fromFile(path: string): Context {
    return new Context({ file: path });
  }

  /** The RecipeSpec fields for this context. */
  async toSpec(): Promise<Pick<RecipeSpec, "contextText">> {
    if ("text" in this.source) return { contextText: this.source.text };
    if (!isNodeRuntime()) throw new GradUsageError("Context.fromFile needs Node.js; use Context.fromText in a browser.", "node_only");
    const { readTextFile } = await import("./node/files.js");
    return { contextText: await readTextFile(this.source.file) };
  }
}

/** Options every recipe accepts (each language's casing of the documented names). */
export interface CommonRecipeOptions {
  model?: ModelRef;
  /** Training seed. Defaults to the split seed. */
  seed?: number;
  adapter?: AdapterSpec;
  lr?: number | "auto";
  lrScale?: number;
  optimizer?: ReturnType<typeof optim.adamW>;
  batchSize?: number;
  epochs?: number;
  schedule?: "linear" | "cosine" | "constant";
  warmup?: number;
  trainOn?: "last" | "all_assistant";
  thinking?: "auto" | "on" | "off";
  preserveThinking?: boolean;
  reasoningEffort?: "low" | "medium" | "xhigh";
  reduction?: "per_example" | "per_token";
  select?: "best" | "last";
  checkpointTtlDays?: number;
  /** "auto" (every 25% of the run, at most every 20 steps) or a number of optimizer steps. */
  evalEvery?: number | "auto";
  /** Extra evals on each checkpoint: a dataset (or its name), or `{ dataset, rubric?, limit?, name?, version? }`. */
  evals?: Array<string | { name: string; recordCount: number } | CheckpointEvalOptions>;
  /** Experiment trackers: `[loggers.wandb({ project })]` or `[loggers.mlflow({ experiment })]`. */
  loggers?: LoggerSpec[];
}

/** One of a recipe's `evals`, scored on every checkpoint during training. */
export interface CheckpointEvalOptions {
  dataset: string | { name: string };
  /** Judges, regexes and validators (local functions can't run during training). */
  rubric?: RubricInput;
  limit?: number;
  name?: string;
  version?: number;
}

const checkpointEval = (item: NonNullable<CommonRecipeOptions["evals"]>[number]): RecipeEval => {
  if (typeof item === "string") return { dataset: item };
  if ("recordCount" in item) return { dataset: item.name };
  const { dataset, rubric, ...rest } = item;
  const out: RecipeEval = { dataset: typeof dataset === "string" ? dataset : dataset.name, ...rest };
  if (rubric !== undefined) {
    const built = toRubric(rubric);
    if (built.local.size > 0) {
      throw usage(`evals: local scorers (${[...built.local.keys()].join(", ")}) can't run during training; use judges, regexes and validators.`);
    }
    out.rubric = built.wire;
  }
  return out;
};

/**
 * Experiment trackers for recipe `loggers`; the host and key come from an integration (default:
 * the workspace's only one of that provider). A failing tracker never fails the run.
 */
export const loggers = {
  /** Weights & Biases, through a `wandb` integration (its API key and host). */
  wandb: (options: { project: string; entity?: string; integration?: IntegrationLike; runName?: string }): LoggerSpec => {
    const { integration, ...rest } = options;
    return { kind: "wandb", ...rest, ...(integration !== undefined ? { integration: integrationName(integration) } : {}) };
  },
  /** MLflow, through an `mlflow` integration (its tracking URI and optional token). */
  mlflow: (options: { experiment?: string; integration?: IntegrationLike; runName?: string } = {}): LoggerSpec => {
    const { integration, ...rest } = options;
    return { kind: "mlflow", ...rest, ...(integration !== undefined ? { integration: integrationName(integration) } : {}) };
  },
};

const COMMON_KEYS = [
  "model", "seed", "adapter", "lr", "lrScale", "optimizer", "batchSize", "epochs", "schedule", "warmup", "trainOn", "thinking",
  "preserveThinking", "reasoningEffort", "reduction", "select", "checkpointTtlDays", "evalEvery", "evals", "loggers",
] as const;

/** A recipe ready to submit; build one with `recipes.*`. */
export class Recipe {
  readonly kind: RecipeKind;
  private readonly fields: Partial<RecipeSpec>;
  private readonly context: Context | undefined;
  private readonly deferred: (() => Promise<Partial<RecipeSpec>>) | undefined;

  constructor(
    kind: RecipeKind,
    fields: Partial<RecipeSpec>,
    context?: Context,
    deferred?: () => Promise<Partial<RecipeSpec>>,
  ) {
    this.kind = kind;
    this.fields = fields;
    this.context = context;
    this.deferred = deferred;
  }

  /** The wire RecipeSpec (only the fields you set; the server applies documented defaults). */
  async toSpec(): Promise<RecipeSpec> {
    const extra = this.context ? await this.context.toSpec() : {};
    const later = this.deferred ? await this.deferred() : {};
    return { kind: this.kind, ...this.fields, ...extra, ...later };
  }
}

const usage = (message: string): GradUsageError => new GradUsageError(message, "unsupported_recipe_option");

const common = (options: CommonRecipeOptions): Partial<RecipeSpec> => {
  const out: Record<string, unknown> = {};
  for (const key of COMMON_KEYS) if (options[key] !== undefined) out[key] = options[key];
  if (options.model !== undefined) out.model = modelId(options.model);
  if (options.evalEvery === "auto") delete out.evalEvery;
  if (options.evals !== undefined) out.evals = options.evals.map(checkpointEval);
  if (options.optimizer !== undefined) {
    const { lr, objective, kind, betas, eps, weightDecay, gradClip } = options.optimizer;
    if (eps !== undefined && eps !== 1e-8) throw usage("optim.adamW({ eps }) is a trainer setting; recipes train with eps 1e-8.");
    if (objective !== undefined) throw usage("optim.adamW({ objective }) is a trainer setting; recipes pick their own objective.");
    if (lr !== undefined) {
      if (options.lr !== undefined && options.lr !== lr) throw usage(`lr ${String(options.lr)} conflicts with optim.adamW({ lr: ${lr} }).`);
      out.lr = lr;
    }
    const optimizer: OptimizerSpec = { kind, betas: betas ?? [0.9, 0.95], weightDecay: weightDecay ?? 0, gradClip: gradClip ?? 1 };
    out.optimizer = optimizer;
  }
  return out as Partial<RecipeSpec>;
};

const build = <O extends CommonRecipeOptions>(recipe: string, options: O, extra: readonly string[]): Partial<RecipeSpec> => {
  const known = new Set<string>([...COMMON_KEYS, ...extra]);
  const unknown = Object.keys(options).filter((k) => !known.has(k));
  if (unknown.length > 0) {
    throw usage(`recipes.${recipe}() does not support ${unknown.map((k) => `'${k}'`).join(", ")}; it would be ignored, so it is rejected.`);
  }
  return common(options);
};

/** A loss shorthand: `loss` sets the same field as the recipe's own option, which must agree. */
const fromLoss = <T>(recipe: string, field: string, direct: T | undefined, viaLoss: T | undefined): T | undefined => {
  if (direct !== undefined && viaLoss !== undefined && direct !== viaLoss) throw usage(`recipes.${recipe}(): ${field} conflicts with loss.${field}.`);
  return direct ?? viaLoss;
};

const set = <K extends keyof RecipeSpec>(key: K, value: RecipeSpec[K] | undefined): Partial<RecipeSpec> =>
  value === undefined ? {} : ({ [key]: value } as Partial<RecipeSpec>);

export const recipes = {
  /** Supervised fine-tuning on chat records. */
  sft: (options: CommonRecipeOptions & { mergeOnExport?: boolean; loss?: ReturnType<typeof losses.crossEntropy> } = {}): Recipe => {
    const fields = build("sft", options, ["mergeOnExport", "loss"]);
    const reduction = fromLoss("sft", "reduction", options.reduction, options.loss?.reduction);
    if (options.loss?.scale !== undefined) throw usage("recipes.sft(): loss scale is a trainer setting; recipes use reduction.");
    if (options.mergeOnExport !== undefined) {
      const adapter = fields.adapter ?? { kind: "lora" };
      if (adapter.kind !== "lora") throw usage("mergeOnExport needs a LoRA adapter.");
      fields.adapter = { ...adapter, mergeOnExport: options.mergeOnExport };
    }
    return new Recipe("sft", { ...fields, ...set("reduction", reduction) });
  },
  /** Direct preference optimization on chosen/rejected pairs (pass `model: sftRun.artifact` to continue an SFT run). */
  dpo: (options: CommonRecipeOptions & { beta?: number; loss?: ReturnType<typeof losses.dpo> } = {}): Recipe => {
    const fields = build("dpo", options, ["beta", "loss"]);
    return new Recipe("dpo", { ...fields, ...set("beta", fromLoss("dpo", "beta", options.beta, options.loss?.beta)) });
  },
  /** Learned router across candidate models: frozen qwen/qwen3.5-2b cut after layer 12 with a trained head, the only backbone the server accepts. */
  router: (
    options: CommonRecipeOptions & {
      /** Candidate models: an `as const` array or `z.enum([...])` of model IDs (what `grad.router(name, { candidates })` checks against the trained router). `models` is an alias. */
      candidates?: Candidates<string>;
      models?: ModelRef[];
      maxQualityDrop?: number;
      /** A score name on your records, or Judge/validator items (the server labels your prompts with an eval first). */
      rubric?: string | RubricInput;
      /** USD per request for each candidate. */
      pricing?: Record<string, number>;
      fallback?: ModelRef;
      /** The [min, max] your scores use, such as [1, 5]; they are rescaled to [0, 1] (default [0, 1]; booleans count as 1 and 0). */
      scoreRange?: [number, number];
      /** Prompt tokens the router reads, keeping the last ones (server default 8192). */
      maxSeqLen?: number;
    } = {},
  ): Recipe => {
    const fields = build("router", options, ["candidates", "models", "maxQualityDrop", "rubric", "pricing", "fallback", "scoreRange", "maxSeqLen"]);
    let models = options.models?.map(modelId);
    if (options.candidates !== undefined) {
      const listed = nativeCandidates(options.candidates);
      if (models !== undefined && JSON.stringify(models) !== JSON.stringify(listed)) {
        throw usage("recipes.router() takes candidates (or its alias models), not two different lists.");
      }
      models = listed;
    }
    if (options.scoreRange !== undefined) {
      const [min, max] = options.scoreRange;
      if (!Number.isFinite(min) || !Number.isFinite(max) || !(min < max)) throw usage("recipes.router({ scoreRange }) must be [min, max] with min < max.");
      if (options.rubric !== undefined && typeof options.rubric !== "string") throw usage("recipes.router({ scoreRange }) rescales scores on your records; a Judge rubric labels them in [0, 1].");
    }
    let rubric: RecipeSpec["rubric"];
    if (typeof options.rubric === "string") rubric = options.rubric;
    else if (options.rubric !== undefined) {
      const { wire, local } = toRubric(options.rubric);
      if (local.size > 0) throw usage("recipes.router({ rubric }) cannot run local scorer functions (that needs a sandbox, post-v0); use a Judge or validators.");
      if (models === undefined) throw usage("recipes.router({ rubric: Judge }) replays your prompts against the candidates: pass candidates.");
      rubric = wire;
    }
    return new Recipe("router", {
      ...fields,
      ...set("models", models),
      ...set("maxQualityDrop", options.maxQualityDrop),
      ...set("rubric", rubric),
      ...set("pricing", options.pricing),
      ...set("fallback", options.fallback === undefined ? undefined : modelId(options.fallback)),
      ...set("scoreRange", options.scoreRange),
      ...set("maxSeqLen", options.maxSeqLen),
    });
  },
  /**
   * Decision model: one head per question on frozen gradiated/linden-1 (the only backbone; omit
   * `model`). `maxSeqLen`: maximum tokens of one question's prompt (default 8192); longer records
   * are skipped. `schema`: the questions to train, as the Zod/Standard Schema you'll call the
   * deployed model with (`grad.decision(name, { schema })`); records then need only a state and
   * `expected_output` keyed by field name, checked against the schema at plan time.
   */
  decisionModel: (options: CommonRecipeOptions & { maxSeqLen?: number; schema?: unknown } = {}): Recipe =>
    new Recipe(
      "decision",
      { ...build("decisionModel", options, ["maxSeqLen", "schema"]), ...set("maxSeqLen", options.maxSeqLen) },
      undefined,
      options.schema === undefined
        ? undefined
        : async () => ({
            questions: Object.fromEntries(decisionQuestions(await jsonSchemaOf(options.schema)).map((q) => [q.name, recipeQuestionJson(q)])) as RecipeSpec["questions"],
          }),
    ),
  /** Context cartridge: compress a document into trainable prefix KV tokens (requires a self-hosted prefix_kv model via GRAD_EXTRA_MODELS_JSON). */
  cartridge: (
    options: CommonRecipeOptions & { context: Context; numTokens?: number; teacher?: ModelRef; loss?: LossSpec; maxNewTokens?: number },
  ): Recipe => {
    const fields = build("cartridge", options, ["context", "numTokens", "teacher", "loss", "maxNewTokens"]);
    if (!(options.context instanceof Context)) throw new GradUsageError("recipes.cartridge() needs context: Context.fromText/fromFile(...).", "invalid_recipe");
    return new Recipe(
      "cartridge",
      {
        ...fields,
        ...set("numTokens", options.numTokens),
        ...set("teacher", options.teacher === undefined ? undefined : modelId(options.teacher)),
        ...set("loss", options.loss),
        ...set("maxNewTokens", options.maxNewTokens),
      },
      options.context,
    );
  },
  /**
   * Distillation: a LoRA student learns a teacher on your prompts. On-policy (default) the teacher
   * must be a catalog model sharing the student's tokenizer; off-policy it can be an Artifact or any
   * model the inference endpoint serves.
   */
  distill: (
    options: CommonRecipeOptions & { teacher: ModelRef; rollout?: RolloutSpec; loss?: LossSpec; context?: Context },
  ): Recipe => {
    const fields = build("distill", options, ["teacher", "rollout", "loss", "context"]);
    if (options.teacher === undefined) throw new GradUsageError("recipes.distill() needs teacher: a catalog model or an Artifact.", "invalid_recipe");
    const offPolicy = options.rollout?.kind === "off_policy";
    const expected = offPolicy ? "cross_entropy" : "top_k_kl_distill";
    if (options.loss !== undefined && options.loss.kind !== expected) {
      throw usage(`recipes.distill(): ${offPolicy ? "off" : "on"}-policy distillation trains with loss kind '${expected}', not '${options.loss.kind}'.`);
    }
    if (options.context !== undefined && offPolicy) throw usage("recipes.distill(): context is read by the teacher on-policy; drop rollout: rollouts.offPolicy().");
    return new Recipe(
      "distill",
      { ...fields, teacher: modelId(options.teacher), ...set("rollout", options.rollout), ...set("loss", options.loss) },
      options.context,
    );
  },
  /** Reward model: a scalar head trained on chosen/rejected pairs (and, with `rubric`, scored answers). */
  rewardModel: (options: CommonRecipeOptions & { rubric?: string } = {}): Recipe => {
    const fields = build("rewardModel", options, ["rubric"]);
    return new Recipe("reward", { ...fields, ...set("rubric", options.rubric) });
  },
  /** Embedding model (full encoder fine-tune; requires a self-hosted encoder model via GRAD_EXTRA_MODELS_JSON). */
  embedding: (options: CommonRecipeOptions & { temp?: number; loss?: ReturnType<typeof losses.infoNCE>; pool?: PoolingSpec } = {}): Recipe => {
    const fields = build("embedding", options, ["temp", "loss", "pool"]);
    return new Recipe("embedding", {
      ...fields,
      ...set("temp", fromLoss("embedding", "temp", options.temp, options.loss?.temp)),
      ...set("pool", options.pool),
    });
  },
  /** Verifiable single-turn RL (GRPO, Dr. GRPO, DAPO Clip-Higher, RLOO). */
  grpo: (options: GRPORecipeOptions = {}): Recipe => {
    const fields = build("grpo", options, [
      "validator",
      "validatorPattern",
      "systemPrompt",
      "groupSize",
      "maxTokens",
      "temperature",
      "advantage",
      "klCoef",
      "clipLow",
      "clipHigh",
      "skipZeroVar",
      "maxSteps",
      "loss",
    ]);
    if (options.loss !== undefined && options.loss.kind !== "grpo") {
      throw usage(`recipes.grpo(): GRPO trains with loss kind 'grpo', not '${options.loss.kind}'.`);
    }
    const lossGrpo = options.loss?.kind === "grpo" ? options.loss : undefined;
    const clipLow = fromLoss("grpo", "clipLow", options.clipLow, lossGrpo?.clipLow);
    const clipHigh = fromLoss("grpo", "clipHigh", options.clipHigh, lossGrpo?.clipHigh);
    return new Recipe("grpo", {
      ...fields,
      ...set("validator", options.validator),
      ...set("validatorPattern", options.validatorPattern),
      ...set("systemPrompt", options.systemPrompt),
      ...set("groupSize", options.groupSize),
      ...set("maxTokens", options.maxTokens),
      ...set("temperature", options.temperature),
      ...set("advantage", options.advantage),
      ...set("klCoef", options.klCoef),
      ...set("clipLow", clipLow),
      ...set("clipHigh", clipHigh),
      ...set("skipZeroVar", options.skipZeroVar),
      ...set("maxSteps", options.maxSteps),
    });
  },
};

export interface GRPORecipeOptions extends CommonRecipeOptions {
  validator?: RecipeSpec["validator"];
  validatorPattern?: string;
  systemPrompt?: string;
  groupSize?: number;
  maxTokens?: number;
  temperature?: number;
  advantage?: RecipeSpec["advantage"];
  klCoef?: number;
  clipLow?: number;
  clipHigh?: number;
  skipZeroVar?: boolean;
  maxSteps?: number;
  loss?: LossSpec;
}

/** Alias of `recipes.grpo` for constructing a managed GRPO recipe. */
export const GRPORecipe = recipes.grpo;

export const toRecipeSpec = async (recipe: Recipe | RecipeSpec): Promise<RecipeSpec> => (recipe instanceof Recipe ? recipe.toSpec() : recipe);
