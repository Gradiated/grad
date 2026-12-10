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
};

export const DEFAULT_CHARS_PER_TOKEN = 4;

/**
 * Production trainable LLM bases: multimodal checkpoints the trainer trains as
 * language models (LoRA on the text decoder, with optional multimodal
 * projector/merger LoRA adaptation), supporting SFT, DPO, GRPO, distill, and
 * reward modeling (plus the pinned Qwen3.5-2B router backbone).
 * min_gpu_memory_gb: measured peak reserved + max(4 GB, 20%), rounded up to 4.
 * LRs: calibrated LoRA r32, alpha 32 curve by size. Prices are placeholders.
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
});

const BUILTIN_MODELS: readonly CatalogEntry[] = [
  // min_gpu_memory_gb: peak reserved memory at the defaults (SFT, the most demanding
  // recipe), measured on an H100 80 GB, plus headroom; see server/trainer/README.md.
  // prettier-ignore
  ...[
    base("qwen/qwen3.5-0.8b", "Qwen/Qwen3.5-0.8B", "qwen3.5@1", 262_144, 0.15, 12, { sft: 8e-4, rl: 5e-5, grpo: 5e-5, dpo: 3e-5, distill: 3e-4, reward: 1.5e-4 }, 4.5, ["text", "image"]),
    // The router recipe's only backbone (frozen, cut after layer 12; its MLP head picks its own LR from a grid, so this one is unused).
    base("qwen/qwen3.5-2b", "Qwen/Qwen3.5-2B", "qwen3.5@1", 262_144, 0.22, 16, { sft: 7e-4, rl: 4e-5, grpo: 4e-5, dpo: 3e-5, distill: 2.5e-4, reward: 1.2e-4, router: 5e-4 }, 4.5, ["text", "image"], ["router"]),
    base("qwen/qwen3.5-4b", "Qwen/Qwen3.5-4B", "qwen3.5@1", 262_144, 0.3, 28, { sft: 6e-4, rl: 3e-5, grpo: 3e-5, dpo: 2.5e-5, distill: 2e-4, reward: 1e-4 }, 4.5, ["text", "image"], ["distill"]),
    base("qwen/qwen3.5-9b", "Qwen/Qwen3.5-9B", "qwen3.5@1", 262_144, 0.45, 40, { sft: 5e-4, rl: 2.5e-5, grpo: 2.5e-5, dpo: 2e-5, distill: 2e-4, reward: 1e-4 }, 4.5, ["text", "image"], ["sft", "dpo", "reward", "grpo"]),
    base("qwen/qwen3.8-27b", "Qwen/Qwen3.8-27B", "qwen3.8@1", 262_144, 1.0, 76, { sft: 3e-4, rl: 1.5e-5, grpo: 1.5e-5, dpo: 1e-5, distill: 1e-4, reward: 6e-5 }, 4.5, ["text", "image"]),
    // 26.4B total MoE (3.4B active, 5.4B effective active across 3 looped passes; 1M context).
    base("thinkingmachines/inkling-2-mini", "thinkingmachines/Inkling-2-Mini", "inkling2@1", 1_048_576, 0.9, 68, { sft: 3e-4, rl: 1.5e-5, grpo: 1.5e-5, dpo: 1e-5, distill: 1e-4, reward: 6e-5 }, 4.5, ["text", "image"]),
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
    price_per_million_tokens_usd: 0.2,
    max_context_tokens: 32_768,
    template_revision: "gemma4@1",
    calibrated_lrs: { decision: 3e-4 },
    min_gpu_memory_gb: 78,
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
});

export interface ModelCatalog {
  list(): readonly TrainableModel[];
  find(modelId: string): TrainableModel | undefined;
  defaultModelFor(kind: RecipeKind): TrainableModel | undefined;
  priceFor(modelId: string): number | undefined;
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
  /**
   * The id an exact-match gateway (Gradiated Cloud's) serves a catalog model
   * or configured judge under, in its canonical casing: a judge's id as
   * configured; a model's `serving_id`, else its Hugging Face repo, else its
   * id as configured (`qwen/qwen3-0.6b` → `Qwen/Qwen3-0.6B`). Grad's own ids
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
  const density = new Map<string, number>();
  const serving = new Map<string, string>();
  for (const raw of [...BUILTIN_MODELS, ...extras]) {
    const entry = { ...raw, id: raw.id.toLowerCase() };
    byId.set(entry.id, withRecipes(entry));
    density.set(entry.id, entry.chars_per_token ?? DEFAULT_CHARS_PER_TOKEN);
    serving.set(entry.id, raw.serving_id ?? raw.hf_repo ?? raw.id);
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
    defaultModelFor: (kind) => models.find((m) => m.default_for.includes(kind)),
    priceFor: (modelId) =>
      byId.get(modelId.trim().toLowerCase())?.price_per_million_tokens_usd,
    judgePriceFor: (modelId) => {
      const id = modelId.trim().toLowerCase();

      return judges.get(id) ?? byId.get(id)?.price_per_million_tokens_usd;
    },
    judgeModalities: (modelId) => {
      const id = modelId.trim().toLowerCase();

      return judgeMods.get(id) ?? byId.get(id)?.modalities ?? ["text"];
    },
    judgeModels: () => [...new Set([...judges.keys(), ...byId.keys()])].sort(),
    charsPerToken: (modelId) =>
      density.get(modelId.trim().toLowerCase()) ?? DEFAULT_CHARS_PER_TOKEN,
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
