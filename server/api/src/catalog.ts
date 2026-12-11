import { createHash } from "node:crypto";

import { z } from "zod";

import {
  ModalitySchema,
  TrainableModelSchema,
  V0_RECIPE_KINDS,
  type Modality,
  type RecipeKind,
  type TrainableModel,
} from "./contracts.js";
import { issuesOf } from "./errors.js";

/**
 * `chars_per_token`: the base tokenizer's average characters per token on chat
 * text, which plan token estimates divide by (default 4: Qwen3 measures 4.64,
 * so plans err about 16% high; the 512-token dev tokenizer measures 1.5).
 * Internal: it isn't part of the public model listing.
 */
type CatalogEntry = Omit<TrainableModel, "recipes"> & {
  chars_per_token?: number | undefined;
  /** The id a gateway serves it under (see ModelCatalog.servingId). */
  serving_id?: string | undefined;
  /** Total (or effective, for E2B/E4B) parameter count in billions for size checks. */
  param_billions?: number | undefined;
};

export const DEFAULT_CHARS_PER_TOKEN = 4;

/**
 * Production trainable LLM bases: multimodal checkpoints the trainer trains as
 * language models (LoRA on the text decoder, with optional multimodal
 * projector/merger LoRA adaptation), supporting SFT, DPO, GRPO, distill, and
 * reward modeling (plus the pinned Qwen3.5-2B router backbone).
 * min_gpu_memory_gb: measured peak reserved + max(4 GB, 20%), rounded up to 4.
 * LRs: calibrated LoRA r32, alpha 32 curve by size.
 * Prices match the production training rate card (per million tokens).
 */
const base = (
  id: string,
  hfRepo: string,
  template: string,
  maxContextTokens: number,
  price: number,
  minGpuMemoryGb: number,
  lrs: Partial<Record<RecipeKind | "rl", number>>,
  charsPerToken: number,
  modalities: Modality[],
  paramBillions: number,
  defaultFor: RecipeKind[] = [],
): CatalogEntry => ({
  id,
  hf_repo: hfRepo,
  family: "llm",
  modalities,
  adapters: ["lora"],
  default_for: defaultFor,
  price_per_million_tokens_usd: price,
  max_context_tokens: maxContextTokens,
  template_revision: template,
  calibrated_lrs: lrs,
  min_gpu_memory_gb: minGpuMemoryGb,
  chars_per_token: charsPerToken,
  param_billions: paramBillions,
});

const BUILTIN_MODELS: readonly CatalogEntry[] = [
  // min_gpu_memory_gb: peak reserved memory at the defaults (SFT, the most demanding
  // recipe), measured on an H100 80 GB, plus headroom; see server/trainer/README.md.
  // prettier-ignore
  ...[
    base("qwen/qwen3.5-0.8b", "Qwen/Qwen3.5-0.8B", "qwen3.5@1", 262_144, 0.2, 12, { sft: 8e-4, rl: 5e-5, grpo: 5e-5, dpo: 3e-5, distill: 3e-4, reward: 1.5e-4 }, 4.5, ["text", "image"], 0.8),
    // The router recipe's only backbone (frozen, cut after layer 12; its MLP head picks its own LR from a grid, so this one is unused).
    base("qwen/qwen3.5-2b", "Qwen/Qwen3.5-2B", "qwen3.5@1", 262_144, 0.4, 16, { sft: 7e-4, rl: 4e-5, grpo: 4e-5, dpo: 3e-5, distill: 2.5e-4, reward: 1.2e-4, router: 5e-4 }, 4.5, ["text", "image"], 2, ["router"]),
    base("qwen/qwen3.5-4b", "Qwen/Qwen3.5-4B", "qwen3.5@1", 262_144, 0.8, 28, { sft: 6e-4, rl: 3e-5, grpo: 3e-5, dpo: 2.5e-5, distill: 2e-4, reward: 1e-4 }, 4.5, ["text", "image"], 4, ["distill"]),
    base("qwen/qwen3.5-9b", "Qwen/Qwen3.5-9B", "qwen3.5@1", 262_144, 1.5, 40, { sft: 5e-4, rl: 2.5e-5, grpo: 2.5e-5, dpo: 2e-5, distill: 2e-4, reward: 1e-4 }, 4.5, ["text", "image"], 9, ["sft", "dpo", "reward", "grpo"]),
    base("qwen/qwen3.8-27b", "Qwen/Qwen3.8-27B", "qwen3.8@1", 262_144, 4.2, 76, { sft: 3e-4, rl: 1.5e-5, grpo: 1.5e-5, dpo: 1e-5, distill: 1e-4, reward: 6e-5 }, 4.5, ["text", "image"], 27),
  ],
  // The decision recipe's only backbone (recipes/decision.py): frozen, read once per
  // (record, question) prompt, with per-question heads fitted on the cached states (its
  // LR is unused). The trainer pins the BF16 commit (models.py). min_gpu_memory_gb, an
  // estimate: 62.5 GB of BF16 weights, about 7 GB of activations for a 4,096-token batch
  // (16,384 tokens peaked at 90.3 GB on a B300), up to about 13 GB for one 8,192-token
  // prompt, plus the CUDA context: an 80 GB GPU. Context: linden-1's own request limit.
  {
    id: "gradiated/linden-1",
    hf_repo: "gradiated/linden-1",
    family: "llm",
    modalities: ["text"],
    adapters: ["frozen_head"],
    default_for: ["decision"],
    price_per_million_tokens_usd: 0.5,
    max_context_tokens: 32_768,
    template_revision: "gemma4@1",
    calibrated_lrs: { decision: 3e-4 },
    min_gpu_memory_gb: 78,
    param_billions: 31,
  },
];

/**
 * Retired built-in models kept out of `GET /v1/base-models` (`list()`) and new
 * training runs (`find()`), so existing artifacts, checkpoints, evals, and
 * self-hosted judges trained on them keep their metadata, prices, and serving ids.
 */
const RETIRED_MODELS: readonly CatalogEntry[] = [
  // prettier-ignore
  ...[
    base("qwen/qwen3-0.6b", "Qwen/Qwen3-0.6B", "qwen3@3", 32_768, 0.1, 8, { sft: 8e-4, rl: 5e-5, grpo: 5e-5, dpo: 3e-5, distill: 3e-4, reward: 1.5e-4 }, 4, ["text"], 0.6),
    base("qwen/qwen3-1.7b", "Qwen/Qwen3-1.7B", "qwen3@3", 32_768, 0.2, 12, { sft: 7e-4, rl: 4e-5, grpo: 4e-5, dpo: 3e-5, distill: 2.5e-4, reward: 1.2e-4 }, 4, ["text"], 1.7),
    { ...base("qwen/qwen3-4b", "Qwen/Qwen3-4B", "qwen3@3", 32_768, 0.3, 20, { sft: 6e-4, rl: 3e-5, grpo: 3e-5, dpo: 2.5e-5, cartridge: 1.2e-2, distill: 2e-4, reward: 1e-4 }, 4, ["text"], 4), adapters: ["lora", "prefix_kv"] as TrainableModel["adapters"] },
    { ...base("qwen/qwen3-8b", "Qwen/Qwen3-8B", "qwen3@3", 32_768, 0.5, 36, { sft: 5e-4, rl: 2.5e-5, grpo: 2.5e-5, dpo: 2e-5, cartridge: 1e-2, distill: 2e-4, reward: 1e-4 }, 4, ["text"], 8), adapters: ["lora", "prefix_kv"] as TrainableModel["adapters"] },
    { ...base("qwen/qwen3-14b", "Qwen/Qwen3-14B", "qwen3@3", 32_768, 0.8, 56, { sft: 4e-4, rl: 2e-5, grpo: 2e-5, dpo: 1.5e-5, cartridge: 1e-2, distill: 1.5e-4, reward: 8e-5 }, 4, ["text"], 14), adapters: ["lora", "prefix_kv"] as TrainableModel["adapters"] },
    { ...base("qwen/qwen3-32b", "Qwen/Qwen3-32B", "qwen3@3", 32_768, 1.5, 96, {}, 4, ["text"], 32), adapters: ["lora", "prefix_kv"] as TrainableModel["adapters"] },
    base("qwen/qwen3.6-35b-a3b", "Qwen/Qwen3.6-35B-A3B", "qwen3.6@1", 262_144, 1.2, 76, { sft: 3e-4, rl: 1.5e-5, grpo: 1.5e-5, dpo: 1e-5, distill: 1e-4, reward: 6e-5 }, 4.5, ["text", "image"], 35),
    base("google/gemma-4-e2b-it", "google/gemma-4-E2B-it", "gemma4-e@1", 131_072, 0.4, 24, { sft: 1e-3, rl: 4e-5, grpo: 4e-5, dpo: 3e-5, distill: 3.5e-4, reward: 1.5e-4 }, 4.5, ["text", "image", "audio"], 2),
    base("google/gemma-4-e4b-it", "google/gemma-4-E4B-it", "gemma4-e@1", 131_072, 0.8, 32, { sft: 9e-4, rl: 3e-5, grpo: 3e-5, dpo: 2.5e-5, distill: 3e-4, reward: 1.2e-4 }, 4.5, ["text", "image", "audio"], 4),
    base("google/gemma-4-12b-it", "google/gemma-4-12B-it", "gemma4@1", 262_144, 2.0, 48, { sft: 6e-4, rl: 2e-5, grpo: 2e-5, dpo: 1.5e-5, distill: 2e-4, reward: 1e-4 }, 4.5, ["text", "image"], 12),
    base("google/gemma-4-26b-a4b-it", "google/gemma-4-26B-A4B-it", "gemma4@1", 262_144, 1.2, 68, { sft: 4.5e-4, rl: 1.5e-5, grpo: 1.5e-5, dpo: 1e-5, distill: 1.5e-4, reward: 8e-5 }, 4.5, ["text", "image"], 26),
    base("google/gemma-4-31b-it", "google/gemma-4-31B-it", "gemma4@1", 262_144, 4.8, 96, {}, 4.5, ["text", "image"], 31),
  ],
  {
    id: "baai/bge-small-en-v1.5",
    hf_repo: "BAAI/bge-small-en-v1.5",
    family: "encoder",
    modalities: ["text"],
    adapters: ["encoder_full"],
    default_for: [],
    price_per_million_tokens_usd: 0.1,
    max_context_tokens: 512,
    template_revision: "bge@1",
    calibrated_lrs: { embedding: 2e-5 },
    min_gpu_memory_gb: 4,
    default_pooling: "cls",
  },
  {
    id: "baai/bge-base-en-v1.5",
    hf_repo: "BAAI/bge-base-en-v1.5",
    family: "encoder",
    modalities: ["text"],
    adapters: ["encoder_full"],
    default_for: [],
    price_per_million_tokens_usd: 0.1,
    max_context_tokens: 512,
    template_revision: "bge@1",
    calibrated_lrs: { embedding: 2e-5 },
    min_gpu_memory_gb: 4,
    default_pooling: "cls",
  },
  {
    id: "baai/bge-large-en-v1.5",
    hf_repo: "BAAI/bge-large-en-v1.5",
    family: "encoder",
    modalities: ["text"],
    adapters: ["encoder_full"],
    default_for: [],
    price_per_million_tokens_usd: 0.2,
    max_context_tokens: 512,
    template_revision: "bge@1",
    calibrated_lrs: { embedding: 1.5e-5 },
    min_gpu_memory_gb: 8,
    default_pooling: "cls",
  },
  {
    id: "baai/bge-m3",
    hf_repo: "BAAI/bge-m3",
    family: "encoder",
    modalities: ["text"],
    adapters: ["encoder_full"],
    default_for: [],
    price_per_million_tokens_usd: 0.2,
    max_context_tokens: 8192,
    template_revision: "bge@1",
    calibrated_lrs: { embedding: 1e-5 },
    min_gpu_memory_gb: 16,
    default_pooling: "cls",
  },
  {
    id: "nomic-ai/nomic-embed-text-v1.5",
    hf_repo: "nomic-ai/nomic-embed-text-v1.5",
    family: "encoder",
    modalities: ["text"],
    adapters: ["encoder_full"],
    default_for: [],
    price_per_million_tokens_usd: 0.1,
    max_context_tokens: 8192,
    template_revision: "nomic@1",
    calibrated_lrs: { embedding: 2e-5 },
    min_gpu_memory_gb: 8,
    default_pooling: "mean",
  },
  {
    id: "qwen/qwen3-embedding-0.6b",
    hf_repo: "Qwen/Qwen3-Embedding-0.6B",
    family: "encoder",
    modalities: ["text"],
    adapters: ["encoder_full"],
    default_for: [],
    price_per_million_tokens_usd: 0.2,
    max_context_tokens: 32_768,
    template_revision: "qwen3-embedding@1",
    calibrated_lrs: { embedding: 1e-5 },
    min_gpu_memory_gb: 16,
    default_pooling: "last_token",
  },
];

// Ids are lowercased for lookups and prices; the casing as configured is the
// serving id unless `serving_id` (or `hf_repo`) names one.
const ExtraModelSchema = TrainableModelSchema.omit({ recipes: true }).extend({
  id: z
    .string()
    .min(1)
    .max(160)
    .transform((v) => v.trim()),
  serving_id: z.string().min(1).max(200).optional(),
  hf_repo: z.string().min(1).max(200).nullable().default(null),
  modalities: TrainableModelSchema.shape.modalities.default(["text"]),
  default_for: TrainableModelSchema.shape.default_for.default([]),
  template_revision: z.string().min(1).default("qwen3@3"),
  max_context_tokens: z.number().int().positive().default(32_768),
  min_gpu_memory_gb: z.number().positive().nullable().default(null),
  chars_per_token: z.number().positive().optional(),
  param_billions: z.number().positive().optional(),
});

export interface ModelCatalog {
  list(): readonly TrainableModel[];
  find(modelId: string): TrainableModel | undefined;
  /** Retired built-in model metadata for existing artifacts, checkpoints, and evals. */
  findRetired?(modelId: string): TrainableModel | undefined;
  defaultModelFor(kind: RecipeKind): TrainableModel | undefined;
  priceFor(modelId: string): number | undefined;
  /** Non-throwing price lookup for retired built-in models (for existing runs/evals). */
  retiredPriceFor?(modelId: string): number | undefined;
  /**
   * A judge's price: a catalog model's, or an operator-configured judge's
   * (`GRAD_JUDGE_MODELS_JSON`, e.g. a frontier model behind the gateway).
   * Undefined for a model nobody priced: such judges are refused.
   */
  judgePriceFor(modelId: string): number | undefined;
  /** Input modalities supported by a judge model (defaults to `["text"]`). */
  judgeModalities(modelId: string): readonly Modality[];
  /** The ids `judgePriceFor` knows, for error messages. */
  judgeModels(): readonly string[];
  /** The tokenizer's characters per token that plan estimates use (default 4). */
  charsPerToken(modelId: string): number;
  /** Parameter count in billions when known, used for teacher-vs-student size warnings. */
  paramCountBillions(modelId: string): number | undefined;
  /**
   * The id an exact-match gateway (Gradiated Cloud's) serves a catalog model
   * or configured judge under, in its canonical casing: a judge's id as
   * configured; a model's `serving_id`, else its Hugging Face repo, else its
   * id as configured (`qwen/qwen3.5-0.8b` → `Qwen/Qwen3.5-0.8B`). Grad's own ids
   * (lookups, prices, SKUs) stay lowercase. Undefined for unknown models.
   */
  servingId(modelId: string): string | undefined;
  /** Short hash of every model's price: recorded on each usage row. */
  readonly priceVersion: string;
}

const RECIPE_KIND_SET = new Set<string>(V0_RECIPE_KINDS);

const withRecipes = ({
  chars_per_token: _density,
  serving_id: _serving,
  param_billions: _params,
  ...entry
}: CatalogEntry): TrainableModel => ({
  ...entry,
  recipes: Object.keys(entry.calibrated_lrs)
    .filter((k) => RECIPE_KIND_SET.has(k))
    .sort() as RecipeKind[],
});

const JudgeModelSchema = z
  .object({
    id: z
      .string()
      .min(1)
      .max(160)
      .transform((v) => v.trim()),
    price_per_million_tokens_usd: z.number().positive(),
    modalities: z.array(ModalitySchema).min(1).default(["text"]),
  })
  .strict();

const parseJsonEnv = <T>(
  name: string,
  value: string | undefined,
  schema: z.ZodType<T>,
): T[] => {
  if (!value?.trim()) return [];
  let raw: unknown;
  try {
    raw = JSON.parse(value);
  } catch (error) {
    throw new Error(
      `${name} is not valid JSON: ${error instanceof Error ? error.message : String(error)}`,
    );
  }
  const parsed = z.array(schema).safeParse(raw);
  if (!parsed.success) {
    throw new Error(`${name} is invalid: ${issuesOf(parsed.error)}`);
  }

  return parsed.data;
};

/**
 * Builds the trainable-model catalog. `extraModelsJson` (from
 * `GRAD_EXTRA_MODELS_JSON`) adds or overrides entries; tests use it to register
 * tiny models. The catalog is the single price source for billing.
 */
export const createModelCatalog = (
  extraModelsJson?: string,
  judgeModelsJson?: string,
): ModelCatalog => {
  const extras = parseJsonEnv(
    "GRAD_EXTRA_MODELS_JSON",
    extraModelsJson,
    ExtraModelSchema,
  );
  const judgeList = parseJsonEnv(
    "GRAD_JUDGE_MODELS_JSON",
    judgeModelsJson,
    JudgeModelSchema,
  );
  const judges = new Map(
    judgeList.map((j) => [j.id.toLowerCase(), j.price_per_million_tokens_usd]),
  );
  const judgeMods = new Map<string, readonly Modality[]>(
    judgeList.map((j) => [j.id.toLowerCase(), j.modalities]),
  );

  const byId = new Map<string, TrainableModel>();
  const retiredById = new Map<string, TrainableModel>();
  const density = new Map<string, number>();
  const serving = new Map<string, string>();
  const params = new Map<string, number>();
  for (const raw of RETIRED_MODELS) {
    const entry = { ...raw, id: raw.id.toLowerCase() };
    retiredById.set(entry.id, withRecipes(entry));
    density.set(entry.id, entry.chars_per_token ?? DEFAULT_CHARS_PER_TOKEN);
    serving.set(entry.id, raw.serving_id ?? raw.hf_repo ?? raw.id);
    if (entry.param_billions !== undefined) {
      params.set(entry.id, entry.param_billions);
    }
  }
  for (const raw of [...BUILTIN_MODELS, ...extras]) {
    const entry = { ...raw, id: raw.id.toLowerCase() };
    byId.set(entry.id, withRecipes(entry));
    retiredById.delete(entry.id);
    density.set(entry.id, entry.chars_per_token ?? DEFAULT_CHARS_PER_TOKEN);
    serving.set(entry.id, raw.serving_id ?? raw.hf_repo ?? raw.id);
    if (entry.param_billions !== undefined) {
      params.set(entry.id, entry.param_billions);
    }
  }
  for (const judge of judgeList) serving.set(judge.id.toLowerCase(), judge.id);

  const models = Array.from(byId.values());
  const priceVersion = `p_${createHash("sha256")
    .update(
      [
        ...models.map((m) => `${m.id}=${m.price_per_million_tokens_usd}`),
        ...[...judges].map(([id, price]) => `judge:${id}=${price}`),
      ]
        .sort()
        .join("\n"),
    )
    .digest("hex")
    .slice(0, 12)}`;

  return {
    list: () => models,
    priceVersion,
    find: (modelId) => byId.get(modelId.trim().toLowerCase()),
    findRetired: (modelId) => retiredById.get(modelId.trim().toLowerCase()),
    defaultModelFor: (kind) => models.find((m) => m.default_for.includes(kind)),
    priceFor: (modelId) =>
      byId.get(modelId.trim().toLowerCase())?.price_per_million_tokens_usd,
    retiredPriceFor: (modelId) =>
      retiredById.get(modelId.trim().toLowerCase())
        ?.price_per_million_tokens_usd,
    judgePriceFor: (modelId) => {
      const id = modelId.trim().toLowerCase();

      return (
        judges.get(id) ??
        byId.get(id)?.price_per_million_tokens_usd ??
        retiredById.get(id)?.price_per_million_tokens_usd
      );
    },
    judgeModalities: (modelId) => {
      const id = modelId.trim().toLowerCase();

      return (
        judgeMods.get(id) ??
        byId.get(id)?.modalities ??
        retiredById.get(id)?.modalities ?? ["text"]
      );
    },
    judgeModels: () => [...new Set([...judges.keys(), ...byId.keys()])].sort(),
    charsPerToken: (modelId) =>
      density.get(modelId.trim().toLowerCase()) ?? DEFAULT_CHARS_PER_TOKEN,
    paramCountBillions: (modelId) => params.get(modelId.trim().toLowerCase()),
    servingId: (modelId) => serving.get(modelId.trim().toLowerCase()),
  };
};

/** The billing SKU a base model trains at. */
export const trainSku = (model: string): string => `train:${model}`;
/** The SKU eval estimates price a gateway model's tokens at (Cloud). */
export const inferenceSku = (model: string): string => `inference:${model}`;
/** USD as integer nano-USD (billing's unit). */
export const nanoUsd = (usd: number): number => Math.round(usd * 1e9);

export const costForTokens = (
  tokens: number,
  pricePerMillion: number,
): number => Number(((tokens / 1_000_000) * pricePerMillion).toFixed(6));
