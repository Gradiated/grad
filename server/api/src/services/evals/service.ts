import { createHash } from "node:crypto";
import type { z } from "@hono/zod-openapi";

import type { AuthPrincipal } from "../../adapters.js";
import { costForTokens } from "../../catalog.js";
import {
  checkpointEvalsUnsupported,
  evalsOnCloud,
} from "../../cloud/gateway.js";
import { addSeconds } from "../../clock.js";
import {
  EvalTrajectorySchema,
  NON_DEPLOYABLE_FORMATS,
  PlanEvalRequestSchema,
  RECORD_MODEL,
  type CheckpointEvalResult,
  type DatasetRecord,
  type EvalMode,
  type EvalOutput,
  type EvalRun,
  type EvalStatus,
  type EvalTaskOutcome,
  type EvalTrajectory,
  type PlanEvalRequest,
  type PlanEvalResponse,
  type PostClientEvalOutputsRequestSchema,
  type ScoreDatasetRequest,
  type TrainerJob,
} from "../../contracts.js";
import type {
  CompleteJobRequestSchema,
  PostEvalOutputsRequestSchema,
  PostWorkerEvalScoresRequestSchema,
  WorkerListEvalOutputsRequestSchema,
  WorkerListEvalOutputsResponseSchema,
} from "../../contracts/trainer-jobs.js";
import { consoleUrlField, type AppDependencies } from "../../deps.js";
import {
  conflict,
  errorMessage,
  forbidden,
  invalid,
  isTransient,
  notFound,
  unavailable,
} from "../../errors.js";
import { createOnce, type Created } from "../../idempotency.js";
import { newId } from "../../ids.js";
import {
  ObjectExistsError,
  ObjectNotFoundError,
  type ObjectStore,
} from "../../storage/types.js";
import type {
  CheckpointRecord,
  DatasetPart,
  EvalOutputRow,
  EvalScoreRow,
  EvalRecord,
  EvalRepository,
  IdempotencyInput,
  JobExpectation,
  Page,
  ListFilter,
  PageRequest,
  RunRecord,
} from "../../store/types.js";

import { streamVersionGzip, writeRecordsPart } from "../dataset-records.js";
import { datasetPartKey, type DatasetService } from "../datasets.js";
import type { EnvironmentService } from "../environments.js";
import {
  assertCompletion,
  fenceOf,
  closedBy,
  holdsLease,
  leaseLost,
  observeInterruption,
  RELEASE,
  requeuePatch,
  leased,
  loadForReader,
  type JobKindHandler,
  loadForWorker,
  isTerminal,
} from "../jobs.js";
import { log } from "../../telemetry/log.js";
import { metrics } from "../../telemetry/metrics.js";
import { scoreUpdate } from "../record-merge.js";
import { settleLabelledRuns } from "../router-labels.js";
import type { UsageService } from "../usage.js";
import { createEvalAggregator } from "./aggregate.js";
import {
  assertNonEmptyPlan,
  planEvalRequest,
  SANDBOX_UNAVAILABLE_DETAIL,
} from "./planner.js";
import { combineScores } from "./scoring.js";

/** Outputs' score fields read at a time while an eval completes. */
const SCORE_ROWS_PAGE = 5_000;
/** Score updates per dataset part a scoring job writes. */
const SCORE_PART_RECORDS = 50_000;
/** Trajectories larger than this go to object storage (design §3.5). */
export const INLINE_TRAJECTORY_BYTES = 16 * 1024;
const TRAJECTORY_URL_TTL_SECONDS = 3600;

const sha256 = (text: string): string =>
  createHash("sha256").update(text).digest("hex");

const trajectoryKey = (workspaceId: string, evalId: string, sha: string) =>
  `ws/${encodeURIComponent(workspaceId)}/evals/${evalId}/trajectories/${sha}.json`;

const putOnce = async (
  storage: ObjectStore,
  key: string,
  text: string,
): Promise<void> => {
  try {
    await storage.put(key, Buffer.from(text, "utf8"));
  } catch (error) {
    if (!(error instanceof ObjectExistsError)) throw error;
  }
};

/** An eval row ready to insert: planned, balance-checked and resolved. */
export type NewEval = Parameters<EvalRepository["create"]>[0];

export interface EvalService {
  plan(
    workspaceId: string,
    request: PlanEvalRequest,
  ): Promise<PlanEvalResponse>;
  create(
    workspaceId: string,
    request: PlanEvalRequest,
    idempotency?: IdempotencyInput,
  ): Promise<Created<EvalRun>>;
  /**
   * `dataset.score()`: a scoring job (mode `score`) over the records' own
   * answers; on completion their scores are the dataset's next version.
   */
  scoreDataset(
    workspaceId: string,
    dataset: string,
    request: ScoreDatasetRequest,
    idempotency?: IdempotencyInput,
  ): Promise<Created<EvalRun>>;
  /**
   * Plans an eval (dataset reads, the balance check, Cloud model resolution)
   * into the row `store.evals.create` inserts, so a caller can insert it in
   * its own short transaction.
   */
  planRecord(workspaceId: string, request: PlanEvalRequest): Promise<NewEval>;
  /** recipe.evals: queues the run's checkpoint evals on a new checkpoint. */
  evaluateCheckpoint(
    run: Pick<RunRecord, "id" | "workspace_id" | "name" | "resolved_config">,
    checkpoint: Pick<CheckpointRecord, "id" | "step" | "format">,
  ): Promise<void>;
  get(workspaceId: string, id: string): Promise<EvalRun>;
  list(
    workspaceId: string,
    query: PageRequest & ListFilter,
  ): Promise<Page<EvalRun>>;
  listOutputs(
    workspaceId: string,
    id: string,
    input: PageRequest & {
      model?: string | undefined;
      missingScorer?: string | undefined;
      fields?: "key" | undefined;
    },
  ): Promise<Page<EvalOutput>>;
  /** Env mode: client posts rollout outputs (and trajectories) idempotently. */
  postClientOutputs(
    workspaceId: string,
    id: string,
    body: z.infer<typeof PostClientEvalOutputsRequestSchema>,
  ): Promise<{ accepted: number; generated: number }>;
  /** Env mode: finalize (or queue for judging when rubric has judges) once all outputs exist. */
  completeClientEval(workspaceId: string, id: string): Promise<EvalRun>;
  postScores(
    workspaceId: string,
    id: string,
    scores: ReadonlyArray<{ output_id: string; scorer: string; score: number }>,
  ): Promise<{
    accepted: number;
    status: EvalStatus;
    pending_local_scores: number;
  }>;
  listResults(
    workspaceId: string,
    id: string,
    input: PageRequest & {
      model?: string | undefined;
      maxScore?: number | undefined;
    },
  ): Promise<Page<EvalTaskOutcome>>;
  /** Results scoring below `threshold` (default: the eval's pass_threshold). */
  listFailures(
    workspaceId: string,
    id: string,
    input: PageRequest & {
      model?: string | undefined;
      threshold?: number | undefined;
    },
  ): Promise<Page<EvalTaskOutcome>>;
  cancel(workspaceId: string, id: string): Promise<EvalRun>;
  /** Eval worker: stores a batch of outputs (once per key), prices and bills them. */
  postOutputs(
    principal: AuthPrincipal,
    id: string,
    body: z.infer<typeof PostEvalOutputsRequestSchema>,
  ): Promise<{ accepted: number; generated: number; should_stop: boolean }>;
  /** Eval worker (env mode with judges): page through stored outputs awaiting judge scores. */
  listWorkerOutputs(
    principal: AuthPrincipal,
    id: string,
    body: z.infer<typeof WorkerListEvalOutputsRequestSchema>,
  ): Promise<z.infer<typeof WorkerListEvalOutputsResponseSchema>>;
  /** Eval worker (env mode with judges): post judge scores and bill judge tokens. */
  postWorkerScores(
    principal: AuthPrincipal,
    id: string,
    body: z.infer<typeof PostWorkerEvalScoresRequestSchema>,
  ): Promise<{ accepted: number; should_stop: boolean }>;
  /** Eval worker: ends the attempt (aggregates a completed eval). */
  complete(
    principal: AuthPrincipal,
    id: string,
    body: z.infer<typeof CompleteJobRequestSchema>,
  ): Promise<EvalRun>;
  /** Eval worker: the eval's pinned dataset version as gzip JSONL. */
  datasetStream(
    principal: AuthPrincipal,
    id: string,
    attempt: number,
  ): Promise<ReadableStream<Uint8Array>>;
  /** The eval kind's hooks in the job queue. */
  handler: JobKindHandler;
  /**
   * Finalizes awaiting_scores evals that have every score (a crash between the
   * last scores and finalize) and fails those the SDK stopped scoring.
   */
  settleAwaitingScores(now: Date): Promise<number>;
}

/** An eval no SDK has posted scores to for this long fails. */
export const AWAITING_SCORES_TIMEOUT_SECONDS = 24 * 3600;

/** Thrown inside finalize's transaction when another caller finalized first. */
class LostRace extends Error {}
const ACTIVE: readonly EvalStatus[] = [
  "queued",
  "running",
  "awaiting_outputs",
  "awaiting_scores",
];

const resolvedOutputScore = (
  row: EvalOutputRow,
  evalRecord: Pick<EvalRecord, "mode" | "rubric" | "judge_models">,
): number | null => {
  if (row.score !== undefined && row.score !== null) return row.score;
  if (row.output === null && row.error !== null) return 0;
  if (evalRecord.mode === "env") {
    const hasScores = Object.keys(row.scores).length > 0;
    const allJudgesScored = evalRecord.rubric.every(
      (item) => item.kind !== "judge" || Object.hasOwn(row.scores, item.name),
    );
    if (
      hasScores &&
      (evalRecord.judge_models.length === 0 || allJudgesScored)
    ) {
      return combineScores(evalRecord.rubric, row.scores);
    }
  }

  return null;
};

const toPublicOutput = async (
  row: EvalOutputRow,
  storage: ObjectStore,
  evalRecord?: Pick<EvalRecord, "mode" | "rubric" | "judge_models">,
): Promise<EvalOutput> => ({
  id: row.id,
  eval_id: row.eval_id,
  task_index: row.task_index,
  task_id: row.task_id,
  model: row.model,
  sample_index: row.sample_index,
  input: row.input,
  output: row.output,
  expected_output: row.expected_output ?? null,
  record: row.record,
  score: evalRecord
    ? resolvedOutputScore(row, evalRecord)
    : (row.score ?? null),
  scores: row.scores,
  error: row.error,
  usage: {
    prompt_tokens: row.prompt_tokens,
    completion_tokens: row.completion_tokens,
  },
  ...(row.trajectory !== undefined && row.trajectory !== null
    ? { trajectory: row.trajectory }
    : {}),
  ...(row.trajectory_key
    ? {
        trajectory_url: await storage.presignDownload(
          row.trajectory_key,
          TRAJECTORY_URL_TTL_SECONDS,
          { forClient: true },
        ),
      }
    : {}),
});

/** The heartbeat phases an eval worker reports while its calls wait. */
const WAITING_REASONS: Readonly<
  Record<string, NonNullable<EvalRun["waiting_reason"]>>
> = {
  waiting_for_capacity: "capacity_unavailable",
  waiting_for_rate_limit: "rate_limited",
  waiting_for_inference: "inference_unavailable",
};

export const createEvalService = (
  deps: AppDependencies,
  collaborators: {
    datasets: DatasetService;
    usage: UsageService;
    environments?: EnvironmentService;
  },
): EvalService => {
  const { datasets, usage, environments } = collaborators;
  const { store, clock } = deps;

  const load = async (workspaceId: string, id: string): Promise<EvalRecord> => {
    const record = await store.evals.get(workspaceId, id);
    if (!record) throw notFound("eval", id);

    return record;
  };

  const pendingScores = (record: EvalRecord): Promise<number> =>
    record.status === "awaiting_scores"
      ? store.evals.countMissingScores(record.id, record.local_scorers)
      : Promise.resolve(0);

  const toPublic = async (record: EvalRecord): Promise<EvalRun> => ({
    id: record.id,
    workspace_id: record.workspace_id,
    name: record.name,
    status: record.status,
    mode: record.mode,
    models: record.models,
    baseline: record.baseline,
    baseline_eval: record.baseline_eval,
    env: record.env,
    ...(record.environment_id !== null
      ? {
          environment_id: record.environment_id,
          environment_ref: record.environment_ref,
          environment_options: record.environment_options,
        }
      : {}),
    gate: record.gate,
    task_source:
      record.mode === "remote_env" && record.environment_id !== null
        ? {
            kind: "environment",
            dataset: record.environment_ref ?? "",
            version: 0,
            environment_id: record.environment_id,
            environment_ref: record.environment_ref,
          }
        : {
            kind: "dataset",
            dataset: record.dataset_name ?? "",
            version: record.dataset_version ?? 0,
          },
    rubric: record.rubric,
    samples: record.samples,
    temperature: record.temperature,
    max_tokens: record.max_tokens,
    pass_threshold: record.pass_threshold,
    judge_models: record.judge_models,
    local_scorers: record.local_scorers,
    progress: {
      total_outputs: record.total_outputs,
      generated: record.generated,
      pending_local_scores: await pendingScores(record),
    },
    summary: record.summary,
    total_cost_usd: record.total_cost_usd,
    scored_dataset_version: record.scored_dataset_version,
    error: record.error,
    waiting_reason:
      record.status !== "running"
        ? null
        : (WAITING_REASONS[
            (await store.jobs.getWorkerPhase(record.id, record.attempt)) ?? ""
          ] ?? null),
    last_output_at: record.last_output_at,
    created_at: record.created_at,
    updated_at: record.updated_at,
    completed_at: record.finished_at,
    ...consoleUrlField(deps.settings.consoleUrl, `/evals/${record.id}`),
  });

  /**
   * Bills what `record`'s attempt generated beyond what it already billed:
   * at its close (`final`), and in increments while it runs.
   */
  const billAttempt = async (
    record: Pick<EvalRecord, "id" | "kind" | "workspace_id" | "attempt">,
    final = true,
  ): Promise<void> => {
    if (record.attempt < 1) return;
    const spent = await store.evals.attemptUsage(record.id, record.attempt);
    await usage.flush(
      record,
      { tokens: spent.tokens, costUsd: spent.cost_usd },
      final,
    );
  };

  /**
   * A finished eval: bills its open attempt and starts or cancels the router
   * run waiting on it as a labeling eval.
   */
  const onFinished = async (
    record: Pick<
      EvalRecord,
      "id" | "kind" | "workspace_id" | "status" | "error" | "attempt"
    >,
  ): Promise<void> => {
    await billAttempt(record);
    await settleLabelledRuns(store, record, clock.now().toISOString());
    const full = await store.evals.getById(record.id);
    const result = full && checkpointResult(full);
    if (result && full?.run_id) await recordCheckpointEval(full.run_id, result);
  };

  /**
   * Aggregates outputs and marks the eval completed; CAS on `expect`.
   *
   * Outputs are read a page of score fields at a time (never their records
   * or answers); each page's combined scores are stored as it goes, and a
   * scoring job's score updates (one per scored task, without scores that
   * failed) go to content-addressed parts, so a retried finalize writes the
   * same rows and objects. Status, usage, the scored version and the
   * labelled run then commit together, or not at all.
   */
  const finalize = async (
    record: EvalRecord,
    expect: JobExpectation,
  ): Promise<EvalRecord | null> => {
    const baselineScores = record.baseline_eval
      ? await store.evals.listTaskMeanScores(
          record.baseline_eval.id,
          record.baseline_eval.model,
        )
      : undefined;
    const aggregator = createEvalAggregator(record, baselineScores);
    const scoreParts: DatasetPart[] = [];
    let updates: DatasetRecord[] = [];
    const flushUpdates = async () => {
      if (updates.length === 0 || !record.dataset_id) return;
      scoreParts.push(
        await writeRecordsPart(
          deps.storage,
          (sha) =>
            datasetPartKey(
              record.workspace_id,
              record.dataset_id as string,
              sha,
            ),
          updates,
        ),
      );
      updates = [];
    };
    for (let after: EvalScoreRow | null = null; ; ) {
      const page = await store.evals.listScoreRows(
        record.id,
        after,
        SCORE_ROWS_PAGE,
      );
      await store.evals.setCombinedScores(record.id, aggregator.add(page));
      if (record.mode === "score") {
        for (const o of page) {
          if (o.answered && Object.keys(o.scores).length > 0) {
            updates.push(scoreUpdate(o.task_id, o.scores));
          }
        }
        if (updates.length >= SCORE_PART_RECORDS) await flushUpdates();
      }
      if (page.length < SCORE_ROWS_PAGE) break;
      after = page.at(-1) as EvalScoreRow;
    }
    await flushUpdates();
    const aggregation = aggregator.finish();

    return store
      .transaction(async () => {
        const scoredVersion =
          record.mode !== "score" || !record.dataset_id
            ? null
            : scoreParts.length > 0
              ? (
                  await store.datasets.appendVersion({
                    datasetId: record.dataset_id,
                    parts: scoreParts,
                  })
                ).version
              : record.dataset_version;
        const done = await store.evals.update(
          record.id,
          {
            ...RELEASE,
            status: "completed",
            // A requeue's note ("lost its lease; requeued") is history now.
            error: null,
            summary: aggregation.summary,
            gate: aggregation.gate,
            total_cost_usd: aggregation.totalCostUsd,
            generated: aggregation.generated,
            finished_at: clock.now().toISOString(),
            scored_dataset_version: scoredVersion,
          },
          expect,
        );
        if (!done) throw new LostRace();
        await onFinished(done);

        return done;
      })
      .catch((error: unknown) => {
        if (error instanceof LostRace) return null;
        throw error;
      });
  };

  /** A judge's tokens at the price resolved at plan time (judges are always priced). */
  const judgeCost = (record: EvalRecord, judge: string, tokens: number) =>
    costForTokens(
      tokens,
      record.judge_targets[judge]?.price_per_million_tokens ??
        deps.catalog.judgePriceFor(judge) ??
        0,
    );

  /** What an output costs: its model's tokens plus its judges', at plan-time prices. */
  const outputCost = (
    record: EvalRecord,
    output: Pick<
      EvalOutputRow,
      "model" | "prompt_tokens" | "completion_tokens"
    > & { judge_tokens: Record<string, number> },
  ): number => {
    let cost = costForTokens(
      output.prompt_tokens + output.completion_tokens,
      record.model_targets[output.model]?.price_per_million_tokens ?? 0,
    );
    for (const [judge, tokens] of Object.entries(output.judge_tokens)) {
      cost += judgeCost(record, judge, tokens);
    }

    return Number(cost.toFixed(8));
  };

  /**
   * Ends the open attempt without a result: requeued, or failed at
   * max_attempts (or, for reclaimed compute, at MAX_PREEMPTIONS).
   */
  const requeueAttempt = async (
    row: Parameters<typeof requeuePatch>[0] & { id: string },
    what: string,
    fence: Parameters<typeof store.evals.update>[2],
    now: string,
    preempted = false,
  ): Promise<EvalRecord | null> =>
    store.transaction(async () => {
      const closed = await store.evals.update(
        row.id,
        requeuePatch(
          row,
          what,
          now,
          preempted
            ? {
                maxPreemptions: deps.settings.maxPreemptions,
                // Outputs outlive the attempt: the next one skips them.
                progressed:
                  (await store.evals.attemptUsage(row.id, row.attempt)).tokens >
                  0,
              }
            : undefined,
        ) as Parameters<typeof store.evals.update>[1],
        fence,
      );
      if (closed) await billAttempt({ ...closed, attempt: row.attempt });
      if (closed?.status === "failed") await onFinished(closed);

      return closed;
    });

  /** Ends a cancelled eval's attempt: the lease goes, the outputs it posted bill. */
  const releaseCancelled = async (
    row: Pick<EvalRecord, "id" | "attempt">,
    fence: JobExpectation,
  ): Promise<void> => {
    await store.transaction(async () => {
      const released = await store.evals.update(row.id, { ...RELEASE }, fence);
      if (released) await billAttempt({ ...released, attempt: row.attempt });
    });
  };

  /** The job an eval worker gets: what to generate, and what is already stored. */
  const claimJob = async (row: EvalRecord): Promise<TrainerJob> => {
    const inferenceModels = (
      targets: Record<string, { inference_model: string }>,
    ) =>
      Object.fromEntries(
        Object.entries(targets).map(([ref, t]) => [
          ref,
          { inference_model: t.inference_model },
        ]),
      );
    const judgeTargetsWire = (targets: EvalRecord["judge_targets"]) =>
      Object.fromEntries(
        Object.entries(targets).map(([ref, t]) => [
          ref,
          {
            inference_model: t.inference_model,
            ...(t.modalities ? { modalities: t.modalities } : {}),
          },
        ]),
      );

    if (row.mode === "remote_env" && row.environment_id) {
      const envRecord = await store.environments.getById(row.environment_id);
      if (!envRecord) {
        throw notFound("environment", row.environment_id);
      }
      const bundleUrl = await deps.storage.presignDownload(
        envRecord.bundle_key,
        3600,
      );

      return {
        id: row.id,
        kind: "eval",
        attempt: row.attempt,
        lease_seconds: row.lease_seconds,
        lease_expires_at: row.lease_expires_at as string,
        run: null,
        import: null,
        eval: {
          id: row.id,
          workspace_id: row.workspace_id,
          name: row.name,
          mode: row.mode,
          models: row.models,
          model_targets: inferenceModels(row.model_targets),
          judge_targets: judgeTargetsWire(row.judge_targets),
          rubric: row.rubric,
          samples: row.samples,
          temperature: row.temperature,
          max_tokens: row.max_tokens,
          limit: row.limit,
          done: await store.evals.listDoneOutputs(row.id, row.samples),
          environment_id: envRecord.id,
          environment_ref:
            row.environment_ref ?? `${envRecord.name}@${envRecord.version}`,
          environment_bundle_url: bundleUrl,
          environment_tasks: envRecord.tasks_meta,
          environment_options: row.environment_options,
          environment_default_spec: envRecord.default_spec,
        },
        price_per_million_tokens: null,
        max_cost_usd: null,
        dataset: null,
        resume: null,
        base: null,
      };
    }

    const resolved = await datasets.resolve(
      row.workspace_id,
      row.dataset_name ?? "",
      row.dataset_version ?? undefined,
    );

    return {
      id: row.id,
      kind: "eval",
      attempt: row.attempt,
      lease_seconds: row.lease_seconds,
      lease_expires_at: row.lease_expires_at as string,
      run: null,
      import: null,
      eval: {
        id: row.id,
        workspace_id: row.workspace_id,
        name: row.name,
        mode: row.mode,
        models: row.models,
        model_targets: inferenceModels(row.model_targets),
        judge_targets: judgeTargetsWire(row.judge_targets),
        rubric: row.rubric,
        samples: row.samples,
        temperature: row.temperature,
        max_tokens: row.max_tokens,
        limit: row.limit,
        done:
          row.mode === "env"
            ? {}
            : await store.evals.listDoneOutputs(row.id, row.samples),
      },
      price_per_million_tokens: null,
      max_cost_usd: null,
      dataset: {
        version: resolved.version.version,
        record_count: resolved.version.record_count,
        download_url: `/v1/trainer-jobs/${row.id}/dataset?attempt=${row.attempt}`,
      },
      resume: null,
      base: null,
    };
  };

  const handler: JobKindHandler = {
    onClaim: async (row) => {
      const record = await store.evals.getById(row.id);
      if (!record) return null;
      try {
        return await claimJob(record);
      } catch (error) {
        // As for runs and imports: a transient failure (storage, the
        // database) requeues it, spending the attempt, and answers the claim
        // with the error so the worker backs off. Unbuildable (its dataset
        // was deleted): fail it, claim the next.
        const now = clock.now().toISOString();
        const fence = fenceOf(record, ["running"]);
        if (isTransient(error)) {
          const closed = await requeueAttempt(
            record,
            `Eval attempt ${record.attempt} couldn't start (${errorMessage(error)})`,
            fence,
            now,
          );
          if (closed?.status === "queued") throw error;
          return null;
        }
        await failAttempt(record, fence, errorMessage(error));
        return null;
      }
    },
    stopReason: async (row) =>
      row.status === "cancelled" ? "cancelled" : null,
    onLeaseLost: async (row, fence, now) => {
      if (row.status === "cancelled") {
        await releaseCancelled(row, fence);
        return;
      }
      await requeueAttempt(
        row,
        `Eval attempt ${row.attempt} lost its lease`,
        fence,
        now.toISOString(),
      );
    },
  };

  /** A completed attempt: aggregate, wait for local scores, or fail. */
  const completeGenerated = async (
    job: EvalRecord,
    expect: JobExpectation,
  ): Promise<void> => {
    const failed =
      job.mode === "eval" ? await store.evals.everyCallFailed(job.id) : null;
    if (failed) {
      await failAttempt(
        job,
        expect,
        `Every model call failed; first error: ${failed.error ?? "unknown"}`,
      );
      return;
    }
    const generated = await store.evals.countOutputs(job.id);

    if (job.mode !== "env" && job.local_scorers.length > 0) {
      const missing = await store.evals.countMissingScores(
        job.id,
        job.local_scorers,
      );
      if (missing > 0) {
        await store.transaction(async () => {
          const waiting = await store.evals.update(
            job.id,
            {
              ...RELEASE,
              status: "awaiting_scores",
              generated,
            },
            expect,
          );
          if (waiting) await billAttempt(waiting);
        });
        return;
      }
    }

    await finalize({ ...job, generated }, expect);
  };

  /** Fails the eval (false: `expect` no longer held); the status and its bill commit together. */
  const failAttempt = (
    job: Pick<EvalRecord, "id">,
    expect: JobExpectation,
    error: string,
  ): Promise<boolean> =>
    store.transaction(async () => {
      const failed = await store.evals.update(
        job.id,
        {
          ...RELEASE,
          status: "failed",
          error: error.slice(0, 4000),
          finished_at: clock.now().toISOString(),
        },
        expect,
      );
      if (failed) await onFinished(failed);

      return failed !== null;
    });

  const postOutputs: EvalService["postOutputs"] = async (
    principal,
    id,
    body,
  ) => {
    const job = leased(principal, id, await store.evals.getById(id), body);
    const judges = new Set(Object.keys(job.judge_targets));
    for (const o of body.outputs) {
      const known =
        job.models.includes(o.model) &&
        o.sample_index < job.samples &&
        Object.keys(o.judge_tokens).every((j) => judges.has(j));
      if (!known) {
        throw invalid(
          "unknown_eval_output",
          `Output (${o.model}, task ${o.task_index}, sample ${o.sample_index}) is not part of eval '${id}' (models ${job.models.join(", ")}, ${job.samples} sample(s), judges ${[...judges].join(", ") || "none"}).`,
        );
      }
    }
    const now = clock.now().toISOString();
    const rows: EvalOutputRow[] = [];
    for (const o of body.outputs) {
      let inlineTraj: EvalTrajectory | null = null;
      let trajKey: string | null = null;
      if (o.trajectory !== undefined && o.trajectory !== null) {
        const text = JSON.stringify(o.trajectory);
        if (Buffer.byteLength(text, "utf8") > INLINE_TRAJECTORY_BYTES) {
          trajKey = trajectoryKey(job.workspace_id, id, sha256(text));
          await putOnce(deps.storage, trajKey, text);
        } else {
          inlineTraj = o.trajectory;
        }
      }
      rows.push({
        id: newId("evout"),
        eval_id: id,
        attempt: job.attempt,
        record: o.record as EvalOutputRow["record"],
        task_index: o.task_index,
        task_id: o.task_id,
        model: o.model,
        sample_index: o.sample_index,
        input: o.input as EvalOutputRow["input"],
        output: o.output,
        expected_output: o.expected_output ?? null,
        scores: o.scores,
        error: o.error,
        prompt_tokens: o.prompt_tokens,
        completion_tokens: o.completion_tokens,
        cost_usd: outputCost(job, o),
        created_at: now,
        trajectory: inlineTraj,
        trajectory_key: trajKey,
      });
    }

    // The outputs, the progress and the bill commit together, fenced on
    // the lease: a worker that lost it stores nothing. The fence comes first
    // and locks the eval, so a retried batch racing its original waits and
    // then counts its new outputs on top of what that one committed (no
    // count(*) per batch: 220 ms at 1M outputs, p2-data).
    const fence = fenceOf(job, ["running", "cancelled"]);
    const result = await store.transaction(async () => {
      const held = await store.evals.update(id, {}, fence);
      if (!held) throw leaseLost(id);
      const accepted = await store.evals.insertOutputs(rows);
      const generated = held.generated + accepted;
      const progressed =
        accepted > 0
          ? await store.evals.update(id, { generated }, fence)
          : held;
      if (!progressed) throw leaseLost(id);
      // A cancelled eval's last outputs bill now: its close may never come.
      await billAttempt(progressed, progressed.status === "cancelled");

      return {
        accepted,
        generated,
        should_stop: progressed.status === "cancelled",
      };
    });
    if (result.accepted > 0 && body.calls) {
      const c = body.calls;
      if (c.model_ok) metrics.evalOutputs.inc({ result: "ok" }, c.model_ok);
      if (c.model_error) {
        metrics.evalOutputs.inc({ result: "error" }, c.model_error);
      }
      if (c.judge_ok) metrics.judgeCalls.inc({ result: "ok" }, c.judge_ok);
      if (c.judge_error) {
        metrics.judgeCalls.inc({ result: "error" }, c.judge_error);
      }
      for (const [target, errors] of [
        ["model", c.model_errors],
        ["judge", c.judge_errors],
      ] as const) {
        for (const [reason, n] of Object.entries(errors ?? {})) {
          if (n) metrics.evalInferenceErrors.inc({ target, reason }, n);
        }
      }
    }

    return result;
  };

  const complete: EvalService["complete"] = async (principal, id, body) => {
    const row = await loadForWorker(store, principal, id);
    const job = row.kind === "eval" ? await store.evals.getById(id) : null;
    if (!job) throw notFound("trainer_job", id);
    if (!holdsLease(principal, job, body.worker_id, body.attempt)) {
      // Idempotent retry of a completion that already committed.
      if (closedBy(principal, job, body.attempt)) {
        return toPublic(job);
      }
      throw leaseLost(id);
    }
    assertCompletion(job, body.status);
    const now = clock.now().toISOString();
    const expect = fenceOf(job, ["running"]);

    if (job.status === "cancelled") {
      // Released below.
    } else if (body.status === "completed") {
      await completeGenerated(job, expect);
    } else if (body.status === "abandoned") {
      const reason = body.reason ?? "worker_error";
      observeInterruption(job, reason);
      await requeueAttempt(
        job,
        `Eval attempt ${job.attempt} was handed back by its worker${body.error ? ` (${body.error.slice(0, 200)})` : ""}`,
        expect,
        now,
        reason === "compute_reclaimed",
      );
    } else {
      await failAttempt(
        job,
        expect,
        body.error ?? "The eval worker reported a failure.",
      );
    }

    // Cancelled while it ran, or during this completion (its fences above
    // lose to the cancel): whatever the worker reports, it ends here.
    const after = await load(job.workspace_id, id);
    if (
      after.status === "cancelled" &&
      holdsLease(principal, after, body.worker_id, body.attempt)
    ) {
      await releaseCancelled(after, fenceOf(after, ["cancelled"]));
      return toPublic(await load(job.workspace_id, id));
    }

    return toPublic(after);
  };

  const resultsPage = async (
    record: EvalRecord,
    input: PageRequest & {
      model?: string | undefined;
      maxScore?: number | undefined;
    },
  ): Promise<Page<EvalTaskOutcome>> => {
    if (record.status !== "completed") {
      throw conflict(
        "eval_not_completed",
        `Eval '${record.id}' is ${record.status}; results are available once it completes.`,
      );
    }
    const page = await store.evals.listResults(
      record.id,
      {
        model: input.model,
        maxScore: input.maxScore,
        passThreshold: record.pass_threshold,
      },
      { limit: input.limit, cursor: input.cursor },
    );
    const judgeModel = record.judge_models[0] ?? null;

    return {
      data: page.data.map((row) => ({
        task_id: row.task_id,
        model: row.model,
        score: row.score,
        passed: row.passed,
        sample_scores: row.sample_scores,
        judge_model: judgeModel,
        record: row.record,
      })),
      next_cursor: page.next_cursor,
    };
  };

  /**
   * Cloud: artifact targets (`name@version`) are served by the gateway under
   * the eval-only Version the product publishes for them; catalog models and
   * judges under their canonical-case serving id (the gateway matches ids
   * exactly; grad's own ids are lowercase).
   */
  const servedTargets = async <T extends { inference_model: string }>(
    workspaceId: string,
    targets: Record<string, T>,
  ): Promise<Record<string, T>> => {
    const resolver = deps.evalModels;
    if (!resolver) return targets;
    const served: Record<string, T> = {};
    for (const [ref, target] of Object.entries(targets)) {
      served[ref] = target.inference_model.includes("@")
        ? {
            ...target,
            inference_model: await resolver.servingModel(
              workspaceId,
              target.inference_model,
            ),
          }
        : {
            ...target,
            inference_model:
              deps.catalog.servingId(target.inference_model) ??
              target.inference_model,
          };
    }

    return served;
  };

  const planRecord = async (
    workspaceId: string,
    request: PlanEvalRequest,
    idempotency?: IdempotencyInput,
    mode: EvalMode = "eval",
    checkpoint?: {
      runId: string;
      step: number;
      targets: EvalRecord["model_targets"];
    },
  ): Promise<NewEval> => {
    if (checkpoint && evalsOnCloud(deps)) throw checkpointEvalsUnsupported();
    if (request.environment !== undefined && !deps.sandboxConfigured) {
      throw unavailable("sandbox_unavailable", SANDBOX_UNAVAILABLE_DETAIL);
    }
    const plan = await planEvalRequest(
      deps,
      datasets,
      workspaceId,
      request,
      mode,
      checkpoint?.targets,
      environments,
    );
    if (
      plan.mode === "eval" ||
      plan.mode === "env" ||
      plan.mode === "remote_env"
    ) {
      assertNonEmptyPlan(plan);
    }
    // Evals, dataset.score() and env evals with judges spend on the platform's
    // inference/judge endpoints: the same start-time balance check as runs.
    // Env evals without judges bill nothing on the server.
    if (plan.mode !== "env" || plan.judgeModels.length > 0) {
      const check = await deps.billing.checkCanStartRun(
        workspaceId,
        plan.response.estimated_cost_usd,
      );
      if (!check.allowed) {
        throw forbidden(
          "billing_denied",
          check.reason ??
            `Insufficient balance to start this ${plan.mode === "score" ? "scoring job" : "eval"}.`,
        );
      }
    }
    const modelTargets = await servedTargets(workspaceId, plan.targets);
    const judgeTargets = await servedTargets(workspaceId, plan.judgeTargets);

    return {
      workspaceId,
      maxAttempts: deps.settings.maxAttempts,
      maxQueued: deps.settings.queue.maxQueued,
      idempotency,
      status: plan.mode === "env" ? "awaiting_outputs" : "queued",
      name: request.name,
      models: request.models,
      model_targets: modelTargets,
      baseline: request.baseline ?? null,
      baseline_eval: request.baseline_eval ?? null,
      env: request.env ?? null,
      environment_id: plan.environment?.id ?? null,
      environment_ref: plan.environmentRef ?? null,
      environment_options: request.environment_options ?? null,
      gate: request.gate
        ? {
            max_drop: request.gate.max_drop,
            rule: request.gate.rule,
            passed: null,
            regressed: [],
            paired_tasks: null,
            min_detectable_drop: null,
          }
        : null,
      dataset_id: plan.dataset?.dataset.id ?? null,
      dataset_name: plan.dataset?.dataset.name ?? null,
      dataset_version: plan.dataset?.version.version ?? null,
      rubric: plan.rubric,
      mode: plan.mode,
      samples: request.samples,
      temperature: request.temperature,
      max_tokens: request.max_tokens,
      limit: request.limit ?? null,
      pass_threshold: plan.passThreshold,
      judge_models: plan.judgeModels,
      judge_targets: judgeTargets,
      local_scorers: plan.localScorers,
      run_id: checkpoint?.runId ?? null,
      run_step: checkpoint?.step ?? null,
      totalOutputs: plan.taskCount * request.models.length * request.samples,
    };
  };

  const createRecord = async (
    ...args: Parameters<typeof planRecord>
  ): Promise<EvalRecord> => store.evals.create(await planRecord(...args));

  /** Records a recipe.evals result on its run: in run.checkpoint_evals and a job event. */
  const recordCheckpointEval = async (
    runId: string,
    result: CheckpointEvalResult,
  ): Promise<void> => {
    await store.runs.appendCheckpointEval(runId, result);
    await store.jobs.appendEvent({
      jobId: runId,
      attempt: 0,
      type: `checkpoint_eval:${result.name}`,
      step: result.step,
      payload: result,
    });
  };

  const checkpointResult = (
    record: EvalRecord,
  ): CheckpointEvalResult | null => {
    if (record.run_id === null || record.run_step === null) return null;
    if (!isTerminal(record.status)) return null;

    return {
      name: record.name,
      step: record.run_step,
      checkpoint_id: record.models[0] ?? "",
      eval_id: record.id,
      dataset: record.dataset_name ?? "",
      dataset_version: record.dataset_version ?? 0,
      status: record.status as CheckpointEvalResult["status"],
      score:
        record.status === "completed"
          ? (record.summary[0]?.overall ?? null)
          : null,
      cost_usd: record.total_cost_usd,
      error: record.error,
    };
  };

  /**
   * recipe.evals: queues one eval per spec on a new checkpoint (served by
   * the inference endpoint under the checkpoint id). A checkpoint that can't
   * be served, or an eval that can't be created, is recorded as failed; the
   * run itself never fails for it.
   */
  const evaluateCheckpoint = async (
    run: Pick<RunRecord, "id" | "workspace_id" | "name" | "resolved_config">,
    checkpoint: Pick<CheckpointRecord, "id" | "step" | "format">,
  ): Promise<void> => {
    for (const spec of run.resolved_config.checkpoint_evals ?? []) {
      const failed = (error: string): CheckpointEvalResult => ({
        name: spec.name,
        step: checkpoint.step,
        checkpoint_id: checkpoint.id,
        eval_id: null,
        dataset: spec.dataset,
        dataset_version: spec.dataset_version,
        status: "failed",
        score: null,
        cost_usd: 0,
        error,
      });
      if (
        checkpoint.format === null ||
        NON_DEPLOYABLE_FORMATS.includes(checkpoint.format)
      ) {
        await recordCheckpointEval(
          run.id,
          failed(
            `Checkpoint ${checkpoint.id} has format '${checkpoint.format ?? "none"}', which an inference endpoint can't serve.`,
          ),
        );
        continue;
      }
      try {
        await createRecord(
          run.workspace_id,
          PlanEvalRequestSchema.parse({
            name: spec.name,
            models: [checkpoint.id],
            dataset: spec.dataset,
            dataset_version: spec.dataset_version,
            rubric: spec.rubric,
            samples: 1,
            temperature: 0,
            ...(spec.limit !== null ? { limit: spec.limit } : {}),
          }),
          undefined,
          "eval",
          {
            runId: run.id,
            step: checkpoint.step,
            targets: {
              [checkpoint.id]: {
                inference_model: checkpoint.id,
                price_per_million_tokens:
                  deps.catalog.priceFor(run.resolved_config.model) ?? null,
              },
            },
          },
        );
      } catch (error) {
        await recordCheckpointEval(run.id, failed(errorMessage(error)));
      }
    }
  };

  return {
    plan: async (workspaceId, request) =>
      (
        await planEvalRequest(
          deps,
          datasets,
          workspaceId,
          request,
          "eval",
          undefined,
          environments,
        )
      ).response,

    create: (workspaceId, request, idempotency) =>
      createOnce(
        idempotency,
        (key) => store.jobs.findIdempotent(workspaceId, key),
        async (id) => toPublic(await load(workspaceId, id)),
        async () =>
          toPublic(await createRecord(workspaceId, request, idempotency)),
      ),

    planRecord: (workspaceId, request) => planRecord(workspaceId, request),

    evaluateCheckpoint,

    scoreDataset: (workspaceId, dataset, request, idempotency) =>
      createOnce(
        idempotency,
        (key) => store.jobs.findIdempotent(workspaceId, key),
        async (id) => toPublic(await load(workspaceId, id)),
        async () =>
          toPublic(
            await createRecord(
              workspaceId,
              {
                name: request.name ?? `${dataset.slice(0, 58)}-score`,
                models: [RECORD_MODEL],
                dataset,
                dataset_version: request.version,
                rubric: request.rubric,
                samples: 1,
                temperature: 0,
                max_tokens: 1,
                limit: request.limit,
                pass_threshold: null,
              } as PlanEvalRequest,
              idempotency,
              "score",
            ),
          ),
      ),

    handler,

    get: async (workspaceId, id) => toPublic(await load(workspaceId, id)),

    list: async (workspaceId, { limit, cursor, ...filter }) => {
      const rows = await store.evals.list(
        workspaceId,
        { limit, cursor },
        filter,
      );

      return {
        data: await Promise.all(rows.data.map(toPublic)),
        next_cursor: rows.next_cursor,
      };
    },

    listOutputs: async (workspaceId, id, input) => {
      const record = await load(workspaceId, id);
      if (input.fields === "key") {
        const keys = await store.evals.listOutputKeys(
          id,
          { model: input.model },
          { limit: input.limit, cursor: input.cursor },
        );

        return {
          data: keys.data as unknown as EvalOutput[],
          next_cursor: keys.next_cursor,
        };
      }
      if (
        input.missingScorer !== undefined &&
        !record.local_scorers.includes(input.missingScorer)
      ) {
        throw invalid(
          "unknown_scorer",
          `'${input.missingScorer}' is not a code scorer of eval '${id}' (local scorers: ${record.local_scorers.join(", ") || "none"}).`,
        );
      }
      const page = await store.evals.listOutputs(
        id,
        { model: input.model, missingScorer: input.missingScorer },
        { limit: input.limit, cursor: input.cursor },
      );

      return {
        data: await Promise.all(
          page.data.map((row) => toPublicOutput(row, deps.storage, record)),
        ),
        next_cursor: page.next_cursor,
      };
    },

    postClientOutputs: async (workspaceId, id, body) => {
      const record = await load(workspaceId, id);
      if (record.mode !== "env") {
        throw conflict(
          "eval_not_client_driven",
          `Eval '${id}' has mode '${record.mode}'; only env evals accept client outputs.`,
        );
      }
      if (record.status !== "awaiting_outputs") {
        throw conflict(
          "eval_not_awaiting_outputs",
          `Eval '${id}' is ${record.status}; outputs can only be posted while it is awaiting_outputs.`,
        );
      }
      const perTaskCells = record.models.length * record.samples;
      const expectedTasks =
        perTaskCells > 0 ? Math.floor(record.total_outputs / perTaskCells) : 0;
      for (const o of body.outputs) {
        const known =
          record.models.includes(o.model) &&
          o.sample_index < record.samples &&
          o.task_index < expectedTasks;
        if (!known) {
          throw invalid(
            "unknown_eval_output",
            `Output (${o.model}, task ${o.task_index}, sample ${o.sample_index}) is not part of eval '${id}' (models ${record.models.join(", ")}, ${expectedTasks} task(s), ${record.samples} sample(s)).`,
          );
        }
      }

      const now = clock.now().toISOString();
      const rows: EvalOutputRow[] = [];
      for (const o of body.outputs) {
        let inlineTraj: EvalTrajectory | null = null;
        let trajKey: string | null = null;
        if (o.trajectory !== undefined && o.trajectory !== null) {
          const text = JSON.stringify(o.trajectory);
          if (Buffer.byteLength(text, "utf8") > INLINE_TRAJECTORY_BYTES) {
            trajKey = trajectoryKey(workspaceId, id, sha256(text));
            await putOnce(deps.storage, trajKey, text);
          } else {
            inlineTraj = o.trajectory;
          }
        }
        rows.push({
          id: newId("evout"),
          eval_id: id,
          attempt: 0,
          record: o.record as EvalOutputRow["record"],
          task_index: o.task_index,
          task_id: o.task_id,
          model: o.model,
          sample_index: o.sample_index,
          input: o.input as EvalOutputRow["input"],
          output: o.output,
          expected_output: o.expected_output ?? null,
          scores: o.scores,
          error: o.error,
          prompt_tokens: o.usage?.prompt_tokens ?? 0,
          completion_tokens: o.usage?.completion_tokens ?? 0,
          // Client outputs never bill on the server (policy tokens were billed at source).
          cost_usd: 0,
          created_at: now,
          trajectory: inlineTraj,
          trajectory_key: trajKey,
        });
      }

      return store.transaction(async () => {
        const held = await store.evals.update(
          id,
          { last_output_at: now, updated_at: now },
          { status: ["awaiting_outputs"] },
        );
        if (!held) {
          const cur = await load(workspaceId, id);
          throw conflict(
            "eval_not_awaiting_outputs",
            `Eval '${id}' is ${cur.status}; outputs can only be posted while it is awaiting_outputs.`,
          );
        }
        const accepted = await store.evals.insertOutputs(rows);
        const generated = held.generated + accepted;
        if (accepted > 0) {
          await store.evals.update(
            id,
            { generated, last_output_at: now },
            { status: ["awaiting_outputs"] },
          );
        }

        return { accepted, generated };
      });
    },

    completeClientEval: async (workspaceId, id) => {
      const record = await load(workspaceId, id);
      if (record.mode !== "env") {
        throw conflict(
          "eval_not_client_driven",
          `Eval '${id}' has mode '${record.mode}'; only env evals use /complete.`,
        );
      }
      if (
        record.status === "queued" ||
        record.status === "running" ||
        record.status === "completed"
      ) {
        return toPublic(record);
      }
      if (record.status !== "awaiting_outputs") {
        throw conflict(
          "eval_not_awaiting_outputs",
          `Eval '${id}' is ${record.status} and cannot be completed.`,
        );
      }
      const count = await store.evals.countOutputs(id);
      if (count < record.total_outputs) {
        throw conflict(
          "eval_incomplete",
          `Eval '${id}' has ${count} of ${record.total_outputs} expected outputs; post the remaining outputs before completing.`,
        );
      }

      if (record.judge_models.length > 0) {
        // Hand off to the eval worker to run judge items over the stored trajectories.
        await store.evals.update(
          id,
          { status: "queued", generated: count },
          { status: ["awaiting_outputs"] },
        );
      } else {
        await finalize(
          { ...record, generated: count },
          { status: ["awaiting_outputs"] },
        );
      }

      const after = await load(workspaceId, id);
      if (
        after.status !== "queued" &&
        after.status !== "running" &&
        after.status !== "completed"
      ) {
        throw conflict(
          "eval_not_awaiting_outputs",
          `Eval '${id}' is ${after.status} and cannot be completed.`,
        );
      }

      return toPublic(after);
    },

    listWorkerOutputs: async (principal, id, body) => {
      leased(principal, id, await store.evals.getById(id), body);
      const page = await store.evals.listOutputsForJudging(id, {
        limit: body.limit,
        cursor: body.cursor ?? undefined,
      });
      const data = await Promise.all(
        page.data.map(async (row) => {
          let trajectory: EvalTrajectory | null = row.trajectory ?? null;
          if (trajectory === null && row.trajectory_key) {
            try {
              const bytes = await deps.storage.get(row.trajectory_key);
              const parsed = EvalTrajectorySchema.safeParse(
                JSON.parse(Buffer.from(bytes).toString("utf8")),
              );
              if (parsed.success) {
                trajectory = parsed.data;
              } else {
                log(
                  "warn",
                  "corrupt eval trajectory payload; falling back to output text",
                  {
                    eval_id: id,
                    output_id: row.id,
                    trajectory_key: row.trajectory_key,
                  },
                );
              }
            } catch (error) {
              // Missing or unparseable S3 trajectory falls back to row.output;
              // transient S3 outages (StorageUnavailableError) still bubble for retry.
              if (
                error instanceof ObjectNotFoundError ||
                error instanceof SyntaxError
              ) {
                log(
                  "warn",
                  "eval trajectory unreadable; falling back to output text",
                  {
                    eval_id: id,
                    output_id: row.id,
                    trajectory_key: row.trajectory_key,
                    error: errorMessage(error),
                  },
                );
              } else {
                throw error;
              }
            }
          }
          return {
            id: row.id,
            task_index: row.task_index,
            task_id: row.task_id,
            model: row.model,
            sample_index: row.sample_index,
            input: row.input,
            output: row.output,
            expected_output: row.expected_output ?? null,
            record: row.record,
            scores: row.scores,
            error: row.error,
            trajectory,
          };
        }),
      );

      return { data, next_cursor: page.next_cursor };
    },

    postWorkerScores: async (principal, id, body) => {
      const job = leased(principal, id, await store.evals.getById(id), body);
      const judges = new Set(Object.keys(job.judge_targets));
      for (const entry of body.scores) {
        if (!Object.keys(entry.judge_tokens).every((j) => judges.has(j))) {
          throw invalid(
            "unknown_eval_output",
            `Unknown judge model in score batch for eval '${id}' (judges: ${[...judges].join(", ") || "none"}).`,
          );
        }
      }
      const pricedEntries = body.scores.map((entry) => {
        let tokens = 0;
        let cost = 0;
        for (const [judge, count] of Object.entries(entry.judge_tokens)) {
          tokens += count;
          cost += judgeCost(job, judge, count);
        }
        return {
          output_id: entry.output_id,
          scores: entry.scores,
          judge_tokens: tokens,
          judge_cost_usd: Number(cost.toFixed(8)),
          error: entry.error ?? null,
        };
      });

      const fence = fenceOf(job, ["running", "cancelled"]);
      const result = await store.transaction(async () => {
        const held = await store.evals.update(id, {}, fence);
        if (!held) throw leaseLost(id);
        const accepted = await store.evals.setWorkerJudgeScores(
          id,
          job.attempt,
          pricedEntries,
        );
        await billAttempt(held, held.status === "cancelled");

        return { accepted, should_stop: held.status === "cancelled" };
      });
      if (result.accepted > 0 && body.calls) {
        const c = body.calls;
        if (c.judge_ok) metrics.judgeCalls.inc({ result: "ok" }, c.judge_ok);
        if (c.judge_error) {
          metrics.judgeCalls.inc({ result: "error" }, c.judge_error);
        }
        for (const [reason, n] of Object.entries(c.judge_errors ?? {})) {
          if (n) {
            metrics.evalInferenceErrors.inc({ target: "judge", reason }, n);
          }
        }
      }

      return result;
    },

    postScores: async (workspaceId, id, scores) => {
      const record = await load(workspaceId, id);
      if (record.status !== "awaiting_scores") {
        throw conflict(
          "eval_not_awaiting_scores",
          `Eval '${id}' is ${record.status}; scores can only be posted while it is awaiting_scores.`,
        );
      }
      const unknown = [
        ...new Set(
          scores
            .map((s) => s.scorer)
            .filter((s) => !record.local_scorers.includes(s)),
        ),
      ];
      if (unknown.length > 0) {
        throw invalid(
          "unknown_scorer",
          `Scorer(s) ${unknown.join(", ")} are not code scorers of eval '${id}' (local scorers: ${record.local_scorers.join(", ") || "none"}).`,
        );
      }

      const accepted = await store.evals.setScores(id, scores);
      const pending = await store.evals.countMissingScores(
        id,
        record.local_scorers,
      );
      if (pending > 0) {
        // Scoring is alive: restart the awaiting_scores timeout.
        await store.evals.update(
          id,
          { updated_at: clock.now().toISOString() },
          { status: ["awaiting_scores"] },
        );
        return {
          accepted,
          status: "awaiting_scores",
          pending_local_scores: pending,
        };
      }

      const finalized = await finalize(record, { status: ["awaiting_scores"] });
      const status = finalized?.status ?? (await load(workspaceId, id)).status;

      return { accepted, status, pending_local_scores: 0 };
    },

    listResults: async (workspaceId, id, input) =>
      resultsPage(await load(workspaceId, id), input),

    listFailures: async (workspaceId, id, input) => {
      const record = await load(workspaceId, id);

      return resultsPage(record, {
        ...input,
        maxScore: input.threshold ?? record.pass_threshold,
      });
    },

    cancel: async (workspaceId, id) => {
      const record = await load(workspaceId, id);
      // A replayed cancel (lost response, SDK retry) gets the current state.
      if (record.status === "cancelled") return toPublic(record);
      // A running eval keeps its lease, so the worker can still post (and
      // bill) the outputs in flight; it stops at its next batch or beat.
      const leased = record.status === "running" && record.worker_id !== null;
      // The status and its bill commit together.
      const updated = await store.transaction(async () => {
        const cancelled = await store.evals.update(
          id,
          {
            status: "cancelled",
            ...(leased ? {} : RELEASE),
            finished_at: clock.now().toISOString(),
          },
          leased
            ? { status: ["running"], workerId: record.worker_id }
            : { status: ACTIVE },
        );
        if (cancelled) await onFinished(cancelled);
        return cancelled;
      });
      if (!updated) {
        const now = await load(workspaceId, id);
        if (now.status === "cancelled") return toPublic(now);
        throw conflict(
          "eval_not_cancellable",
          `Eval '${id}' is already ${now.status}.`,
        );
      }

      return toPublic(updated);
    },

    postOutputs,

    complete,

    datasetStream: async (principal, id, attempt) => {
      const row = await loadForReader(store, principal, id, attempt);
      if (row.kind !== "eval") throw notFound("trainer_job", id);
      const record = await load(row.workspace_id, id);
      if (record.dataset_name === null || record.dataset_version === null) {
        throw notFound("dataset", id);
      }
      const resolved = await datasets.resolve(
        record.workspace_id,
        record.dataset_name,
        record.dataset_version,
      );

      return streamVersionGzip(deps.storage, resolved.version);
    },

    settleAwaitingScores: async (now) => {
      const cutoff = addSeconds(now, -AWAITING_SCORES_TIMEOUT_SECONDS);
      let settled = 0;
      for (const record of await store.evals.listAwaitingScores(100)) {
        const missing = await store.evals.countMissingScores(
          record.id,
          record.local_scorers,
        );
        if (missing === 0) {
          if (await finalize(record, { status: ["awaiting_scores"] })) {
            settled += 1;
          }
          continue;
        }
        if (Date.parse(record.updated_at) > cutoff.getTime()) continue;
        const failed = await failAttempt(
          record,
          { status: ["awaiting_scores"] },
          `Timed out after ${AWAITING_SCORES_TIMEOUT_SECONDS / 3600} h waiting for ${missing} local score(s) (code scorers ${record.local_scorers.join(", ")}). They are computed by the SDK: keep ev.wait() running until the eval completes, or run the scorers server-side.`,
        );
        if (failed) settled += 1;
      }

      for (const record of await store.evals.listAwaitingOutputs(100)) {
        const touched = Date.parse(record.last_output_at ?? record.created_at);
        if (touched > cutoff.getTime()) continue;
        const failed = await failAttempt(
          record,
          { status: ["awaiting_outputs"] },
          `Timed out after ${AWAITING_SCORES_TIMEOUT_SECONDS / 3600} h waiting for client outputs (${record.generated}/${record.total_outputs} received). Resume with \`--resume ${record.id}\` before this window expires.`,
        );
        if (failed) settled += 1;
      }

      return settled;
    },
  };
};
