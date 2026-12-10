import { createHash } from "node:crypto";
import { z } from "@hono/zod-openapi";

import {
  BINARY_RUBRIC_KINDS,
  EVAL_POLICY_LABEL_RE,
  EvalRubricItemSchema,
  messageText,
  NON_DEPLOYABLE_FORMATS,
  RECORD_MODEL,
  type DatasetRecord,
  type EvalMode,
  type EvalRubricItem,
  type Modality,
  type PlanEvalRequest,
  type PlanEvalResponse,
} from "../../contracts.js";
import { isCloudMode } from "../../cloud/gateway.js";
import type { AppDependencies } from "../../deps.js";
import {
  ApiError,
  invalid,
  issuesOf,
  unavailable,
  validationFailed,
} from "../../errors.js";
import {
  assertModalitiesSupported,
  ESTIMATED_TOKENS_PER_AUDIO,
  ESTIMATED_TOKENS_PER_IMAGE,
  validateMessagesMedia,
} from "../../media.js";
import {
  recordPromptAndReference,
  recordPromptAndResponse,
} from "../../records.js";
import { estimateTextTokens } from "../../render.js";
import type { EvalRecord, EvalTask } from "../../store/types.js";
import type { DatasetService, ResolvedDatasetVersion } from "../datasets.js";
import { MIN_GATE_PAIRED_TASKS } from "./aggregate.js";

/** Deterministic canonical hash of a rubric for baseline_eval comparability checks. */
export const rubricHash = (rubric: readonly EvalRubricItem[]): string => {
  const canonical = [...rubric]
    .sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
    .map((item) => ({
      name: item.name,
      kind: item.kind,
      weight: item.weight,
      pattern: item.pattern ?? null,
      flags: item.flags ? [...new Set(item.flags)].sort().join("") : null,
      validator: item.validator ?? null,
      model: item.model ? item.model.trim().toLowerCase() : null,
      prompt: item.prompt ?? null,
      runtime: item.kind === "code" ? "local" : (item.runtime ?? null),
    }));
  return createHash("sha256").update(JSON.stringify(canonical)).digest("hex");
};

type ModelTargets = EvalRecord["model_targets"];
type JudgeTargets = EvalRecord["judge_targets"];

interface ResolvedEvalPlan {
  response: PlanEvalResponse;
  mode: EvalMode;
  dataset: ResolvedDatasetVersion;
  targets: ModelTargets;
  /** Usable records (at most the request's limit): one task each. */
  taskCount: number;
  /** The request's rubric, or the dataset's own (benchmarks), or non_empty. */
  rubric: EvalRubricItem[];
  judgeModels: string[];
  judgeTargets: JudgeTargets;
  localScorers: string[];
  passThreshold: number;
}

export const resolvePassThreshold = (
  rubric: readonly EvalRubricItem[],
  explicit: number | null,
): number => {
  if (explicit !== null) return explicit;

  return rubric.every((item) =>
    (BINARY_RUBRIC_KINDS as readonly string[]).includes(item.kind),
  )
    ? 1.0
    : 0.5;
};

/** Resolves catalog ids and workspace artifact refs to inference model names, prices, and modalities. */
const resolveModelTargets = async (
  deps: Pick<AppDependencies, "catalog" | "store">,
  workspaceId: string,
  models: readonly string[],
): Promise<{
  targets: ModelTargets;
  modalities: Record<string, readonly Modality[]>;
}> => {
  const targets: ModelTargets = {};
  const modalities: Record<string, readonly Modality[]> = {};

  for (const ref of models) {
    if (targets[ref]) continue;

    const catalogModel = deps.catalog.find(ref);
    if (catalogModel) {
      targets[ref] = {
        inference_model: catalogModel.id,
        price_per_million_tokens: catalogModel.price_per_million_tokens_usd,
      };
      modalities[ref] = catalogModel.modalities;
      continue;
    }

    const artifact = ref.includes("@")
      ? await deps.store.artifacts.get(workspaceId, ref)
      : null;
    if (!artifact) {
      throw invalid(
        "unknown_model",
        `Model '${ref}' is neither a catalog model (run \`grad models list\`, GET /v1/base-models) nor an artifact in this workspace ('name@version' or 'name@latest').`,
      );
    }
    if (NON_DEPLOYABLE_FORMATS.includes(artifact.format)) {
      throw invalid(
        "artifact_not_servable",
        `Artifact '${artifact.id}' has format '${artifact.format}' and cannot be served for evaluation.`,
      );
    }

    const baseEntry =
      deps.catalog.find(artifact.base_model) ??
      deps.catalog.findRetired?.(artifact.base_model);
    targets[ref] = {
      inference_model: artifact.id,
      price_per_million_tokens:
        deps.catalog.priceFor(artifact.base_model) ??
        baseEntry?.price_per_million_tokens_usd ??
        null,
    };
    modalities[ref] = baseEntry?.modalities ?? ["text"];
  }

  return { targets, modalities };
};

/**
 * Resolves judge models like eval models, but stricter: a judge is a priced
 * catalog model, an operator-configured judge (GRAD_JUDGE_MODELS_JSON), or a
 * servable artifact of this workspace priced at its base model. Anything else
 * is 422 unknown_judge_model, so no judge runs unbilled and no workspace can
 * judge with another's artifact.
 */
const resolveJudgeTargets = async (
  deps: Pick<AppDependencies, "catalog" | "store">,
  workspaceId: string,
  judges: readonly string[],
): Promise<JudgeTargets> => {
  const targets: JudgeTargets = {};
  for (const ref of judges) {
    if (targets[ref]) continue;
    const price = deps.catalog.judgePriceFor(ref);
    if (price !== undefined) {
      targets[ref] = {
        inference_model: ref.trim().toLowerCase(),
        price_per_million_tokens: price,
        modalities: [...deps.catalog.judgeModalities(ref)],
      };
      continue;
    }
    const artifact = ref.includes("@")
      ? await deps.store.artifacts.get(workspaceId, ref)
      : null;
    const baseEntry = artifact
      ? (deps.catalog.find(artifact.base_model) ??
        deps.catalog.findRetired?.(artifact.base_model))
      : undefined;
    const base =
      artifact &&
      (deps.catalog.priceFor(artifact.base_model) ??
        baseEntry?.price_per_million_tokens_usd);
    if (!artifact || base === undefined || base === null) {
      throw invalid(
        "unknown_judge_model",
        `Judge model '${ref}' is neither a priced judge on this server (${deps.catalog.judgeModels().join(", ")}) nor an artifact in this workspace ('name@version'). Operators add judges with GRAD_JUDGE_MODELS_JSON.`,
      );
    }
    if (NON_DEPLOYABLE_FORMATS.includes(artifact.format)) {
      throw invalid(
        "artifact_not_servable",
        `Artifact '${artifact.id}' has format '${artifact.format}' and cannot be served as a judge.`,
      );
    }
    targets[ref] = {
      inference_model: artifact.id,
      price_per_million_tokens: base,
      modalities: [...(baseEntry?.modalities ?? ["text"])],
    };
  }

  return targets;
};

/** Records an eval plan reads (spread estimates past them): the API never scans a version. */
const PLAN_SAMPLE_RECORDS = 100_000;

interface BuiltTasks {
  count: number;
  skipped: number;
  alreadyScored: number;
  promptTokens: number;
  referenceTokens: number;
  modalities: Set<Modality>;
}

/**
 * A scoring job's task: a record with an id (scores merge by id) and its own
 * answer, missing at least one of the rubric's scores (scored rows are skipped).
 */
const scoreTask = (
  record: DatasetRecord,
  names: readonly string[],
):
  | {
      prompt: string;
      reference: string;
      promptMessages: DatasetRecord["messages"];
    }
  | "skip"
  | "scored" => {
  const parts = recordPromptAndResponse(record);
  if (!record.id || !parts || parts.response === null) return "skip";
  if (names.every((name) => record.scores?.[name] !== undefined)) {
    return "scored";
  }

  return {
    prompt: parts.prompt.map(messageText).join("\n"),
    reference: parts.response,
    promptMessages: parts.prompt,
  };
};

/** Counts `record` into `built` and returns the task it makes, or null (skipped). */
const addTask = (
  built: BuiltTasks,
  record: DatasetRecord,
  score: readonly string[] | null,
  validateMedia = false,
): EvalTask | null => {
  const index = built.count;
  if (score) {
    const task = scoreTask(record, score);
    if (task === "skip") built.skipped += 1;
    if (task === "scored") built.alreadyScored += 1;
    if (typeof task === "string") return null;

    let mediaTokens = 0;
    if (validateMedia && task.promptMessages) {
      const summary = validateMessagesMedia(
        task.promptMessages,
        `records[${record.id ?? index}]`,
        { allowMediaRefs: false },
      );
      for (const m of summary.modalities) built.modalities.add(m);
      mediaTokens =
        summary.images * ESTIMATED_TOKENS_PER_IMAGE +
        summary.audios * ESTIMATED_TOKENS_PER_AUDIO;
    }

    built.count += 1;
    built.promptTokens += estimateTextTokens(task.prompt) + mediaTokens;
    built.referenceTokens += estimateTextTokens(task.reference);
    return { task_index: index, task_id: record.id as string, record };
  }

  const pr = recordPromptAndReference(record);
  if (!pr || pr.prompt.length === 0) {
    built.skipped += 1;
    return null;
  }

  let mediaTokens = 0;
  if (validateMedia) {
    const summary = validateMessagesMedia(
      pr.prompt,
      `records[${record.id ?? index}]`,
      { allowMediaRefs: false },
    );
    for (const m of summary.modalities) built.modalities.add(m);
    mediaTokens =
      summary.images * ESTIMATED_TOKENS_PER_IMAGE +
      summary.audios * ESTIMATED_TOKENS_PER_AUDIO;
  }

  built.count += 1;
  built.promptTokens +=
    estimateTextTokens(pr.prompt.map(messageText).join("\n")) + mediaTokens;
  built.referenceTokens +=
    pr.reference === null ? 256 : estimateTextTokens(pr.reference);
  return {
    task_index: index,
    task_id: record.id ?? `task_${index + 1}`,
    record,
  };
};

const noTasks = (): BuiltTasks => ({
  count: 0,
  skipped: 0,
  alreadyScored: 0,
  promptTokens: 0,
  referenceTokens: 0,
  modalities: new Set<Modality>(["text"]),
});

/**
 * An eval's tasks: the usable records of its pinned dataset version, in
 * order, as they stream in (the first `limit`); `built` counts them.
 */
export async function* evalTasks(
  records: AsyncIterable<DatasetRecord>,
  limit: number | undefined,
  score: readonly string[] | null,
  built: BuiltTasks = noTasks(),
  validateMedia = false,
): AsyncGenerator<EvalTask> {
  for await (const record of records) {
    if (limit !== undefined && built.count >= limit) return;
    const task = addTask(built, record, score, validateMedia);
    if (task) yield task;
  }
}

/** `evalTasks` counted: a plan keeps no records. */
const countTasks = async (
  records: AsyncIterable<DatasetRecord>,
  limit: number | undefined,
  score: readonly string[] | null,
  envMode = false,
): Promise<BuiltTasks> => {
  const built = noTasks();
  if (envMode) {
    for await (const record of records) {
      if (limit !== undefined && built.count >= limit) break;
      const idx = built.count;
      built.count += 1;
      const pr = recordPromptAndReference(record);
      if (pr) {
        const summary = validateMessagesMedia(
          pr.prompt,
          `records[${record.id ?? idx}]`,
          { allowMediaRefs: false },
        );
        for (const m of summary.modalities) built.modalities.add(m);
        const mediaTokens =
          summary.images * ESTIMATED_TOKENS_PER_IMAGE +
          summary.audios * ESTIMATED_TOKENS_PER_AUDIO;
        built.promptTokens +=
          estimateTextTokens(pr.prompt.map(messageText).join("\n")) +
          mediaTokens;
        built.referenceTokens +=
          pr.reference === null ? 256 : estimateTextTokens(pr.reference);
      } else {
        built.promptTokens += 256;
        built.referenceTokens += 256;
      }
    }
    return built;
  }
  for await (const _ of evalTasks(records, limit, score, built, true));

  return built;
};

const INFERENCE_UNAVAILABLE_DETAIL =
  "Evals need model outputs: set GRAD_INFERENCE_BASE_URL on the server (an OpenAI-compatible vLLM/SGLang endpoint serving your base models and LoRA artifacts by name, or the Gradiated gateway; for `grad local up`, export it before starting the stack) and optionally GRAD_JUDGE_BASE_URL.";

/** Gradiated Cloud before its gateway's eval lane is connected: nothing for the caller to set. */
const CLOUD_EVALS_UNAVAILABLE_DETAIL =
  "Server-side evals aren't available on Gradiated Cloud yet: run local/BYO scoring or wait for Cloud evals. Training, datasets and artifact downloads work now.";

const CLOUD_JUDGE_UNAVAILABLE_DETAIL =
  "Server-side LLM judges aren't available on Gradiated Cloud yet: use regex, validator, or local/BYO scoring (or score records locally before pushing).";

const DEFAULT_RUBRIC: EvalRubricItem[] = [
  { name: "non_empty", kind: "validator", weight: 1, validator: "non_empty" },
];

const DatasetRubricSchema = z.object({
  metadata: z.object({ rubric: z.array(EvalRubricItemSchema).min(1) }),
});

/**
 * A dataset's own rubric (`metadata.rubric`, set by benchmark imports), else
 * non_empty. One that doesn't parse is a 422, never a silent non_empty.
 */
const datasetRubric = (dataset: {
  name: string;
  metadata: Record<string, unknown>;
}): EvalRubricItem[] => {
  const rubric = dataset.metadata.rubric;
  if (rubric === undefined || rubric === null) return DEFAULT_RUBRIC;

  const parsed = DatasetRubricSchema.safeParse({ metadata: { rubric } });
  if (parsed.success) return parsed.data.metadata.rubric;

  throw validationFailed(
    `Dataset '${dataset.name}' has a metadata.rubric that isn't a list of rubric items (fix the dataset's metadata, or pass rubric with the eval): ${issuesOf(parsed.error)}`,
  );
};

const JUDGE_UNAVAILABLE_DETAIL =
  "Judges need a model endpoint: set GRAD_INFERENCE_BASE_URL on the server and the eval workers (and GRAD_JUDGE_BASE_URL on the eval workers when judges are served elsewhere). Regex, validator and code scorers need no endpoint.";

/**
 * Plans an eval. `mode: "score"` (`dataset.score()`) grades the records' own
 * answers under the model name `record`, so it calls no model and only needs
 * an endpoint for judges.
 */
export const planEvalRequest = async (
  deps: AppDependencies,
  datasets: DatasetService,
  workspaceId: string,
  request: PlanEvalRequest,
  mode: EvalMode = "eval",
  fixedTargets?: ModelTargets,
): Promise<ResolvedEvalPlan> => {
  const effectiveMode: EvalMode = request.env ? "env" : mode;
  const scoring = effectiveMode === "score";
  const envMode = effectiveMode === "env";

  if (new Set(request.models).size !== request.models.length) {
    throw invalid("duplicate_model", "Eval models must be unique.");
  }
  if (request.baseline && request.baseline_eval) {
    throw invalid(
      "invalid_baseline",
      "Specify either 'baseline' or 'baseline_eval', not both.",
    );
  }
  if (request.gate) {
    if (!request.baseline && !request.baseline_eval) {
      throw invalid(
        "invalid_gate",
        "A regression gate requires either 'baseline' or 'baseline_eval'.",
      );
    }
    if (request.baseline && !request.models.includes(request.baseline)) {
      throw invalid(
        "invalid_gate",
        `Gate baseline '${request.baseline}' must be listed in 'models'.`,
      );
    }
    if (
      request.baseline &&
      request.models.every((m) => m === request.baseline)
    ) {
      throw invalid(
        "invalid_gate",
        "A gate against an in-eval baseline requires at least one other model to evaluate.",
      );
    }
  }
  if (envMode) {
    for (const label of request.models) {
      if (!EVAL_POLICY_LABEL_RE.test(label)) {
        throw invalid(
          "invalid_model_label",
          `Env-eval policy label '${label}' must match ${EVAL_POLICY_LABEL_RE.source}.`,
        );
      }
    }
  }

  if (!deps.inferenceConfigured && !scoring && !envMode) {
    throw unavailable(
      "inference_unavailable",
      isCloudMode(deps)
        ? CLOUD_EVALS_UNAVAILABLE_DETAIL
        : INFERENCE_UNAVAILABLE_DETAIL,
    );
  }

  const dataset = await datasets.resolve(
    workspaceId,
    request.dataset,
    request.dataset_version,
  );
  const rubric = request.rubric ?? datasetRubric(dataset.dataset);

  const judgeItems = rubric.filter((r) => r.kind === "judge");
  if (!deps.inferenceConfigured && judgeItems.length > 0) {
    throw unavailable(
      "inference_unavailable",
      isCloudMode(deps)
        ? CLOUD_JUDGE_UNAVAILABLE_DETAIL
        : JUDGE_UNAVAILABLE_DETAIL,
    );
  }

  const names = rubric.map((r) => r.name);
  if (new Set(names).size !== names.length) {
    throw invalid("duplicate_scorer", "Rubric item names must be unique.");
  }

  let baselineTaskCount: number | null = null;
  if (request.baseline_eval) {
    const base = await deps.store.evals.get(
      workspaceId,
      request.baseline_eval.id,
    );
    if (!base) {
      throw invalid(
        "baseline_mismatch",
        `Baseline eval '${request.baseline_eval.id}' was not found in this workspace.`,
      );
    }
    if (base.status !== "completed") {
      throw invalid(
        "baseline_mismatch",
        `Baseline eval '${base.id}' has status '${base.status}'; only completed evals can be used as a baseline.`,
      );
    }
    if (!base.models.includes(request.baseline_eval.model)) {
      throw invalid(
        "baseline_mismatch",
        `Baseline eval '${base.id}' did not evaluate model '${request.baseline_eval.model}' (models: ${base.models.join(", ")}).`,
      );
    }
    const mismatches: string[] = [];
    if (base.mode !== effectiveMode) {
      mismatches.push(`mode (${base.mode} vs ${effectiveMode})`);
    }
    if (
      base.dataset_id !== dataset.dataset.id ||
      base.dataset_name !== dataset.dataset.name ||
      base.dataset_version !== dataset.version.version
    ) {
      mismatches.push(
        `dataset (${base.dataset_name}@v${base.dataset_version} vs ${dataset.dataset.name}@v${dataset.version.version})`,
      );
    }
    if (rubricHash(base.rubric) !== rubricHash(rubric)) {
      mismatches.push("rubric");
    }
    if (
      (base.env?.fingerprint ?? null) !== (request.env?.fingerprint ?? null)
    ) {
      mismatches.push("env.fingerprint");
    }
    if (base.samples !== request.samples) {
      mismatches.push(`samples (${base.samples} vs ${request.samples})`);
    }
    if ((base.env?.max_turns ?? null) !== (request.env?.max_turns ?? null)) {
      mismatches.push(
        `env.max_turns (${base.env?.max_turns ?? "none"} vs ${request.env?.max_turns ?? "none"})`,
      );
    }
    if (base.temperature !== request.temperature) {
      mismatches.push(
        `temperature (${base.temperature} vs ${request.temperature})`,
      );
    }
    if (mismatches.length > 0) {
      throw invalid(
        "baseline_mismatch",
        `Baseline eval '${base.id}' does not match this eval on: ${mismatches.join(", ")}.`,
      );
    }
    baselineTaskCount =
      base.summary.find((s) => s.model === request.baseline_eval?.model)
        ?.tasks ?? 0;
  }

  const judgeModels = [...new Set(judgeItems.map((r) => r.model ?? ""))];
  const judgeTargets = await resolveJudgeTargets(
    deps,
    workspaceId,
    judgeModels,
  );
  let targetModalities: Record<string, readonly Modality[]> = {};
  let targets: ModelTargets;
  if (scoring) {
    targets = {
      [RECORD_MODEL]: {
        inference_model: RECORD_MODEL,
        price_per_million_tokens: 0,
      },
    };
  } else if (envMode) {
    targets = {};
  } else if (fixedTargets) {
    targets = fixedTargets;
  } else {
    const resolved = await resolveModelTargets(
      deps,
      workspaceId,
      request.models,
    );
    targets = resolved.targets;
    targetModalities = resolved.modalities;
  }

  // A sample of the version (never a scan of it: the API reads small
  // pages), scaled by the version's merged count when there are more.
  const sampled = await datasets.sample(dataset.version, PLAN_SAMPLE_RECORDS);
  const built = await countTasks(
    (async function* () {
      yield* sampled.records;
    })(),
    request.limit,
    scoring ? names : null,
    envMode,
  );
  if (
    sampled.records.length > 0 &&
    sampled.total > sampled.records.length &&
    (request.limit === undefined || built.count < request.limit)
  ) {
    const factor = sampled.total / sampled.records.length;
    built.count = Math.min(
      request.limit ?? Number.POSITIVE_INFINITY,
      Math.round(built.count * factor),
    );
    built.promptTokens *= factor;
    built.referenceTokens *= factor;
  }
  const taskCount = built.count;

  const hasMedia =
    built.modalities.has("image") || built.modalities.has("audio");
  if (hasMedia && !scoring && !envMode && !fixedTargets) {
    for (const model of request.models) {
      assertModalitiesSupported(
        model,
        targetModalities[model] ?? ["text"],
        built.modalities,
      );
    }
  }

  if (request.gate) {
    const pairable =
      baselineTaskCount !== null
        ? Math.min(taskCount, baselineTaskCount)
        : taskCount;
    const minRequired =
      request.gate.rule === "significant" ? MIN_GATE_PAIRED_TASKS : 1;
    if (pairable < minRequired) {
      throw invalid(
        "insufficient_paired_tasks",
        request.gate.rule === "significant"
          ? `Gating with rule 'significant' requires at least ${MIN_GATE_PAIRED_TASKS} paired tasks; this eval has ${pairable} (or use rule 'delta').`
          : `Gating requires at least 1 paired task; this eval has ${pairable}.`,
      );
    }
  }

  const localScorers = rubric
    .filter((r) => r.kind === "code")
    .map((r) => r.name);
  const passThreshold = resolvePassThreshold(rubric, request.pass_threshold);

  const outputs = taskCount * request.models.length * request.samples;
  const modelCalls = scoring || envMode ? 0 : outputs;
  const judgeCalls = outputs * judgeItems.length;
  const perCallTokens =
    taskCount > 0
      ? (built.promptTokens + built.referenceTokens) / taskCount
      : 0;

  let cost = 0;
  if (!envMode) {
    for (const model of request.models) {
      const price = targets[model]?.price_per_million_tokens ?? 0;
      cost +=
        ((taskCount * request.samples * perCallTokens) / 1_000_000) * price;
    }
  }
  for (const item of judgeItems) {
    const price = judgeTargets[item.model ?? ""]?.price_per_million_tokens ?? 0;
    cost += ((outputs * (perCallTokens + 400)) / 1_000_000) * price;
  }
  const estimatedCost = Number(cost.toFixed(6));

  const warnings: string[] = [];
  if (built.skipped > 0) {
    warnings.push(
      scoring
        ? `${built.skipped} record(s) have no id, prompt or answer to score and are skipped.`
        : `${built.skipped} record(s) have no usable prompt (a user turn) and are skipped.`,
    );
  }
  if (built.alreadyScored > 0) {
    warnings.push(
      `${built.alreadyScored} record(s) already have every score (${names.join(", ")}) and are skipped.`,
    );
  }
  if (taskCount === 0 && !scoring) {
    warnings.push(
      envMode
        ? "The dataset has no records; nothing would be evaluated."
        : "The dataset has no records with a usable prompt; nothing would be evaluated.",
    );
  }
  if (request.samples === 1 && !scoring) {
    warnings.push(
      "samples=1 is fine for a quick check; use samples>=3 for decisions you will act on.",
    );
  }
  if (
    request.baseline !== undefined &&
    !request.models.includes(request.baseline)
  ) {
    warnings.push(
      `baseline '${request.baseline}' is not in models; paired vs_baseline diff will be omitted.`,
    );
  }
  if (localScorers.length > 0 && !envMode) {
    warnings.push(
      `Code scorers (${localScorers.join(", ")}) run in your SDK process: the eval waits in 'awaiting_scores' until their scores are posted.`,
    );
  }
  const unpriced = envMode
    ? []
    : request.models.filter(
        (m) => targets[m]?.price_per_million_tokens === null,
      );
  if (unpriced.length > 0) {
    warnings.push(
      `No catalog price for ${unpriced.join(", ")}; their cost is not included.`,
    );
  }
  if (hasMedia) {
    for (const judgeRef of judgeModels) {
      const mods = judgeTargets[judgeRef]?.modalities ?? ["text"];
      const missing = [...built.modalities].filter((m) => !mods.includes(m));
      if (missing.length > 0) {
        if (mods.every((m) => m === "text")) {
          warnings.push(
            `Judge model '${judgeRef}' is text-only; image/audio parts will be omitted from judge prompts.`,
          );
        } else {
          warnings.push(
            `Judge model '${judgeRef}' does not support ${missing.join("/")}; those parts will be omitted from judge prompts.`,
          );
        }
      }
    }
  }

  return {
    response: {
      task_source_kind: "dataset",
      dataset_version: dataset.version.version,
      estimated_tasks: taskCount,
      estimated_model_calls: modelCalls,
      estimated_judge_calls: judgeCalls,
      estimated_cost_usd: estimatedCost,
      judge_models: judgeModels,
      local_scorers: localScorers,
      pass_threshold: passThreshold,
      warnings,
    },
    mode: effectiveMode,
    dataset,
    targets,
    taskCount,
    rubric,
    judgeModels,
    judgeTargets,
    localScorers,
    passThreshold,
  };
};

export const assertNonEmptyPlan = (plan: ResolvedEvalPlan): void => {
  if (plan.taskCount === 0) {
    throw new ApiError(
      422,
      "empty_eval",
      "Nothing to evaluate",
      plan.mode === "env"
        ? `Dataset '${plan.dataset.dataset.name}' version ${plan.dataset.version.version} has no records.`
        : `Dataset '${plan.dataset.dataset.name}' version ${plan.dataset.version.version} has no records with a usable prompt.`,
    );
  }
};
