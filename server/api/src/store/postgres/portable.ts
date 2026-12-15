export const portableModels = () =>
  (process.env.GRAD_PORTABLE_SFT_MODELS ?? "test/tiny-qwen3")
    .split(",")
    .map((id) => id.trim())
    .filter(Boolean);

export const portableRun = (job: string, models: string) =>
  `EXISTS (SELECT 1 FROM grad_runs r WHERE r.id = ${job}.id AND r.recipe_kind = 'sft'
    AND r.resolved_config->>'model' = ANY(${models}::text[]))`;
