import type { DatasetVersion } from "../store/types.js";
import {
  checkpointEvalsUnsupported,
  evalsOnCloud,
  isCloudMode,
} from "../cloud/gateway.js";
import { isArtifactRef } from "../continued-training.js";
import {
  PlanEvalRequestSchema,
  type CheckpointEvalSpec,
  type LoggerSpec,
  type PlanRunRequest,
  type PlanRunResponse,
} from "../contracts.js";
import type { AppDependencies } from "../deps.js";
import { invalid, unavailable } from "../errors.js";
import { planRun } from "../planner.js";
import type { RunRecord } from "../store/types.js";
import { toPublicArtifact } from "./artifacts.js";
import type { DatasetService } from "./datasets.js";
import { assertNonEmptyPlan, planEvalRequest } from "./evals/planner.js";
import type { EvalService } from "./evals/service.js";
import type { IntegrationService } from "./integrations.js";
import { withRouterCandidates } from "../recipe-params.js";
import { labelingEvalRequest, toLabelingPlan } from "./router-labels.js";

/**
 * Planning a run: resolving its dataset and recipe into a plan (planner.ts)
 * and checking what the plan alone can't (checkpoint evals, logger
 * secrets, the workers online). `create` and `plan` share it.
 */

/**
 * Run names aren't unique (artifacts get versioned names), so a second run
 * under a busy name only warns: "run support-sft is already running (run_abc);
 * this starts a second one".
 */
const sameNameWarning = (
  active: readonly Pick<RunRecord, "id" | "name" | "status">[],
): string => {
  const [first] = active;
  if (active.length === 1 && first) {
    return `run ${first.name} is already ${first.status} (${first.id}); this starts a second one.`;
  }

  return `${active.length} runs named ${first?.name ?? ""} are already queued or running (${active.map((r) => r.id).join(", ")}); this starts another one.`;
};

/**
 * The trainer merges a version into one local Parquet file (about its stored
 * size, next to the downloaded files: twice it at the peak). A version past
 * GRAD_TRAIN_MAX_DATASET_GB of stored size is refused at plan time instead of
 * filling a worker's disk: a filtered or sampled view of it trains.
 */
const assertFitsTrainer = (
  name: string,
  version: Pick<DatasetVersion, "base" | "delta">,
): void => {
  const bytes = (version.base?.bytes ?? 0) + (version.delta?.bytes ?? 0);
  const maxGb = Number(process.env.GRAD_TRAIN_MAX_DATASET_GB ?? 200);
  if (bytes / 1e9 <= maxGb) return;
  throw invalid(
    "dataset_too_large_for_training",
    `Dataset '${name}' is ${(bytes / 1e9).toFixed(1)} GB stored, over the ${maxGb} GB a trainer copies locally (GRAD_TRAIN_MAX_DATASET_GB). Train on a filtered or sampled view: dataset.filter(..., sample={"size": N}) or POST /v1/datasets/${name}/filter.`,
  );
};

/** Base models up to this much GPU memory (an encoder) train fine on a CPU worker. */
const CPU_TRAINABLE_GB = 4;

/**
 * A plan reads at most this many records (spread over the version) and
 * scales its counts: 1M records read whole took 1.9 GB of a 1 GiB API pod.
 */
const PLAN_SAMPLE_RECORDS = 100_000;

export const createRunPlanner = (
  deps: AppDependencies,
  collaborators: {
    datasets: DatasetService;
    evals: EvalService;
    integrations: IntegrationService;
  },
) => {
  const { store, catalog, clock } = deps;
  const { datasets, evals, integrations } = collaborators;

  const planFor = async (workspaceId: string, sent: PlanRunRequest) => {
    const request = withRouterCandidates(sent);
    const resolved = await datasets.resolve(workspaceId, request.dataset);
    assertFitsTrainer(request.dataset, resolved.version);
    // A bounded sample of a big version: the plan never holds it all.
    const { records, total } = await datasets.sample(
      resolved.version,
      PLAN_SAMPLE_RECORDS,
    );
    const baseArtifact = isArtifactRef(request.recipe.model)
      ? await store.artifacts.get(workspaceId, request.recipe.model)
      : null;
    const labelRequest = labelingEvalRequest(request, resolved.version.version);
    if (labelRequest && !deps.inferenceConfigured) {
      const cloud = isCloudMode(deps);
      throw unavailable(
        "inference_unavailable",
        request.recipe.kind === "router"
          ? cloud
            ? 'Server-side prompt labeling and judging aren\'t available on Gradiated Cloud yet. Pre-score your records locally and pass rubric="<score_name>" (e.g. rubric="resolved") to train a router.'
            : 'This router labels your prompts with an eval (it replays them through recipe.models and scores the answers), which needs a model endpoint: set GRAD_INFERENCE_BASE_URL on the server (for `grad local up`, export it before starting the stack), or train on scores already in your records (rubric="resolved", a score name).'
          : cloud
            ? "Server-side teacher generation for off-policy distillation isn't available on Gradiated Cloud yet. Use rollout=OnPolicy(...) instead."
            : "Off-policy distillation generates the teacher's answers with an eval, which needs a model endpoint: set GRAD_INFERENCE_BASE_URL on the server (for `grad local up`, export it before starting the stack), or use rollout=OnPolicy(...).",
      );
    }
    const labeling = labelRequest
      ? toLabelingPlan(await evals.plan(workspaceId, labelRequest))
      : null;
    const plan = planRun(request, records, {
      catalog,
      datasetVersion: resolved.version.version,
      totalRecords: total,
      baseArtifact: baseArtifact && toPublicArtifact(baseArtifact),
      labeling,
    });
    await planCheckpointEvals(workspaceId, request, plan);
    const active = await store.runs.listActiveByName(
      workspaceId,
      request.name,
      20,
    );
    if (active.length > 0) plan.warnings.unshift(sameNameWarning(active));
    const cpuOnly = await cpuOnlyWarning(plan, request.recipe.kind === "sft");
    if (cpuOnly) plan.warnings.push(cpuOnly);
    if (request.recipe.loggers) {
      plan.resolved_config.loggers = await resolveLoggers(workspaceId, request);
    }

    return { plan, dataset: resolved.dataset, labelRequest };
  };

  /**
   * recipe.evals: pins each eval's dataset version and rubric into the
   * resolved config (judges need an inference endpoint, code scorers can't
   * run during training) and warns with the cost per checkpoint.
   */
  const planCheckpointEvals = async (
    workspaceId: string,
    request: PlanRunRequest,
    plan: PlanRunResponse,
  ): Promise<void> => {
    const specs = request.recipe.evals;
    if (!specs) return;
    // Gradiated Cloud serves evals only from published artifacts, never a
    // checkpoint (ckpt_…): fail at plan and create, not at the first one.
    if (evalsOnCloud(deps)) throw checkpointEvalsUnsupported();

    const names = specs.map((s) => s.name ?? s.dataset);
    if (new Set(names).size !== names.length) {
      throw invalid(
        "duplicate_checkpoint_eval",
        `recipe.evals names must be unique (got ${names.join(", ")}); pass name= to tell evals on the same dataset apart.`,
      );
    }
    const pinned: CheckpointEvalSpec[] = [];
    let costPerCheckpoint = 0;
    for (const [i, spec] of specs.entries()) {
      // Planned against the base model: the checkpoints share its price.
      const evalPlan = await planEvalRequest(
        deps,
        datasets,
        workspaceId,
        PlanEvalRequestSchema.parse({
          name: names[i],
          models: [plan.resolved_config.model],
          dataset: spec.dataset,
          ...(spec.version !== undefined
            ? { dataset_version: spec.version }
            : {}),
          ...(spec.rubric ? { rubric: spec.rubric } : {}),
          ...(spec.limit !== undefined ? { limit: spec.limit } : {}),
          samples: 1,
          temperature: 0,
        }),
      );
      if (evalPlan.localScorers.length > 0) {
        throw invalid(
          "checkpoint_eval_code_scorer",
          `recipe.evals '${names[i]}' has code scorers (${evalPlan.localScorers.join(", ")}); evals during training take judges, regexes and validators. Run code scorers in an eval on run.artifact after training.`,
        );
      }
      assertNonEmptyPlan(evalPlan);
      pinned.push({
        name: names[i] as string,
        dataset: evalPlan.dataset!.dataset.name,
        dataset_version: evalPlan.dataset!.version.version,
        rubric: evalPlan.rubric,
        limit: spec.limit ?? null,
      });
      costPerCheckpoint += evalPlan.response.estimated_cost_usd;
    }
    plan.resolved_config.checkpoint_evals = pinned;
    const points = Math.max(
      1,
      Math.ceil(plan.estimated_steps / plan.resolved_config.eval_every_steps),
    );
    const evalsUsd = costPerCheckpoint * points;
    plan.cost_breakdown.eval_usd = Number(
      (plan.cost_breakdown.eval_usd + evalsUsd).toFixed(6),
    );
    plan.estimated_cost_usd = Number(
      (plan.estimated_cost_usd + evalsUsd).toFixed(6),
    );
    plan.warnings.push(
      `recipe.evals run ${pinned.length} eval(s) on each checkpoint (about ${points}), estimated $${costPerCheckpoint.toFixed(4)} per checkpoint, billed as evals and not capped by max_cost_usd.`,
    );
  };

  /**
   * A GPU-sized base model when every online training worker is CPU-only (`grad local up`
   * with the grad-trainer-gpu pane off): the run would download the full model and crawl, or run out of memory.
   */
  const cpuOnlyWarning = async (
    plan: PlanRunResponse,
    sft: boolean,
  ): Promise<string | null> => {
    const need = plan.min_gpu_memory_gb;
    if (need === null || need <= CPU_TRAINABLE_GB) return null;
    const { workerGpus, cpuWorkers } = await store.jobs.queueSnapshot(
      "train",
      [],
      clock.now(),
      sft ? plan.resolved_config.model : undefined,
    );
    if (workerGpus.length === 0 || cpuWorkers < workerGpus.length) return null;
    const model = plan.resolved_config.model;
    return `Every online training worker is CPU-only, and ${model} is sized for a GPU (about ${Math.ceil(need)} GB): on a CPU it downloads the full model and trains very slowly, if it fits in memory at all. Add a GPU worker (the grad-trainer-gpu pane of \`grad local up\`), or try the workflow on a dev model (test/tiny-qwen3).`;
  };

  /**
   * recipe.loggers with their integration pinned: the one each names, else
   * the workspace's only one of its kind (422 with none or several).
   */
  const resolveLoggers = async (
    workspaceId: string,
    request: PlanRunRequest,
  ) => {
    const out: Array<LoggerSpec & { integration_id: string }> = [];
    for (const logger of request.recipe.loggers ?? []) {
      const integration = await integrations.pick(
        workspaceId,
        logger.kind,
        logger.integration,
        { required: true, use: `${logger.kind} logger` },
      );
      if (integration) {
        out.push({
          ...logger,
          integration: integration.name,
          integration_id: integration.id,
        });
      }
    }

    return out;
  };

  return planFor;
};
