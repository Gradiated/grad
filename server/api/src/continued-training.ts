import type { ModelCatalog } from "./catalog.js";
import type {
  Artifact,
  BaseArtifact,
  RecipeKind,
  RecipeSpec,
  ResolvedRunConfig,
  TrainableModel,
} from "./contracts.js";
import { invalid } from "./errors.js";

/** Recipes that can keep training a LoRA adapter from an earlier artifact. */
const LORA_CONTINUABLE_RECIPES: readonly RecipeKind[] = ["sft", "dpo", "grpo"];

/** Artifact recipe kinds whose PEFT LoRA adapters can be continued. */
const LORA_CONTINUABLE_ARTIFACT_RECIPES: readonly RecipeKind[] = [
  "sft",
  "dpo",
  "grpo",
  "rl",
  "trainer",
];

export const isArtifactRef = (model: string | undefined): model is string =>
  model?.includes("@") ?? false;

interface Continuation {
  model: TrainableModel;
  adapter: ResolvedRunConfig["adapter"];
  base: BaseArtifact;
}

const loraOf = (
  artifact: Artifact,
): { rank: number; alpha: number; train_multimodal_projector: boolean } => {
  const adapter = artifact.manifest.adapter as
    | {
        kind?: unknown;
        rank?: unknown;
        alpha?: unknown;
        merge_on_export?: unknown;
        train_multimodal_projector?: unknown;
      }
    | undefined;
  if (
    adapter?.kind !== "lora" ||
    typeof adapter.rank !== "number" ||
    typeof adapter.alpha !== "number"
  ) {
    throw invalid(
      "continued_training_unsupported",
      `Artifact '${artifact.id}' has no recorded LoRA adapter (rank and alpha), so it can't be continued.`,
    );
  }
  if (adapter.merge_on_export === true) {
    throw invalid(
      "continued_training_unsupported",
      `Artifact '${artifact.id}' exports a merged model (merge_on_export=true), which can't be continued; train it with merge_on_export=false.`,
    );
  }

  return {
    rank: adapter.rank,
    alpha: adapter.alpha,
    train_multimodal_projector: adapter.train_multimodal_projector === true,
  };
};

const toBaseArtifact = (
  artifact: Artifact,
  format: BaseArtifact["format"],
): BaseArtifact => ({
  id: artifact.id,
  recipe_kind: artifact.recipe_kind,
  format,
  sha256: artifact.sha256,
});

/**
 * Continued training (`recipe.model` = an artifact): the base model and
 * starting weights come from the starting artifact, which the trainer loads
 * before training. Supports PEFT LoRA artifacts for SFT/DPO and
 * `encoder_safetensors` artifacts for embedding recipes.
 */
export const resolveContinuation = (
  recipe: RecipeSpec,
  artifact: Artifact | null,
  catalog: ModelCatalog,
): Continuation => {
  if (!artifact) {
    throw invalid(
      "unknown_model",
      `Artifact '${recipe.model}' was not found in this workspace; pass an artifact id ('name@version' or 'name@latest') or a base model id from GET /v1/base-models.`,
    );
  }

  if (recipe.kind === "embedding") {
    if (artifact.format !== "encoder_safetensors") {
      throw invalid(
        "continued_training_unsupported",
        `Artifact '${artifact.id}' has format '${artifact.format}'; continued embedding training requires an encoder_safetensors artifact.`,
      );
    }
    if (artifact.recipe_kind !== "embedding") {
      throw invalid(
        "continued_training_unsupported",
        `Artifact '${artifact.id}' comes from recipe '${artifact.recipe_kind}'; embedding runs can only continue from embedding artifacts.`,
      );
    }

    const model = catalog.find(artifact.base_model);
    if (!model) {
      throw invalid(
        "unknown_model",
        `Artifact '${artifact.id}' was trained on '${artifact.base_model}', which is no longer in the trainable catalog.`,
      );
    }

    if (recipe.adapter !== undefined) {
      throw invalid(
        "adapter_not_supported",
        `Embedding recipes train all encoder weights ('encoder_full') and do not accept recipe.adapter ('${recipe.adapter.kind}'); omit recipe.adapter.`,
      );
    }

    return {
      model,
      adapter: { kind: "encoder_full" },
      base: toBaseArtifact(artifact, "encoder_safetensors"),
    };
  }

  if (!LORA_CONTINUABLE_RECIPES.includes(recipe.kind)) {
    throw invalid(
      "continued_training_unsupported",
      `Recipe '${recipe.kind}' trains from a base model; continuing from an artifact works for ${LORA_CONTINUABLE_RECIPES.join(", ")} (LoRA adapters) and embedding (encoder_safetensors).`,
    );
  }
  if (artifact.format !== "peft_lora") {
    throw invalid(
      "continued_training_unsupported",
      `Artifact '${artifact.id}' has format '${artifact.format}'; continued training loads PEFT LoRA adapters (a merged export can't be continued, train it with merge_on_export=false).`,
    );
  }
  if (!LORA_CONTINUABLE_ARTIFACT_RECIPES.includes(artifact.recipe_kind)) {
    throw invalid(
      "continued_training_unsupported",
      `Artifact '${artifact.id}' comes from recipe '${artifact.recipe_kind}'; only ${LORA_CONTINUABLE_ARTIFACT_RECIPES.join(", ")} adapters can be continued.`,
    );
  }

  const model = catalog.find(artifact.base_model);
  if (!model) {
    throw invalid(
      "unknown_model",
      `Artifact '${artifact.id}' was trained on '${artifact.base_model}', which is no longer in the trainable catalog.`,
    );
  }

  const inherited = loraOf(artifact);
  const requested = recipe.adapter;
  if (
    requested !== undefined &&
    (requested.kind !== "lora" ||
      requested.rank !== inherited.rank ||
      requested.alpha !== inherited.alpha ||
      requested.train_multimodal_projector !==
        inherited.train_multimodal_projector)
  ) {
    throw invalid(
      "adapter_conflict",
      `Continued training keeps the starting adapter (LoRA rank ${inherited.rank}, alpha ${inherited.alpha}, train_multimodal_projector=${inherited.train_multimodal_projector}); omit recipe.adapter or match it.`,
    );
  }

  return {
    model,
    adapter: {
      kind: "lora",
      ...inherited,
      merge_on_export:
        requested?.kind === "lora" ? requested.merge_on_export : false,
    },
    base: toBaseArtifact(artifact, "peft_lora"),
  };
};
