import type { z } from "@hono/zod-openapi";

import {
  RECORD_MODEL,
  type ChatMessage,
  type EvalCallCountsSchema,
  type EvalOutputInputSchema,
  type TrainerJob,
  type WorkerEvalScoreInputSchema,
} from "../contracts.js";
import { errorMessage } from "../errors.js";
import { inferenceErrorReason } from "../services/evals/inference.js";
import {
  recordPromptAndReference,
  recordPromptAndResponse,
} from "../records.js";
import {
  CapacityUnavailable,
  InferenceError,
  InferenceOutage,
  isInferenceUnavailable,
  sleep,
} from "../services/evals/inference.js";
import { evalTasks } from "../services/evals/planner.js";
import {
  renderTrajectoryTranscript,
  scoreOutput,
  type ScoringContext,
} from "../services/evals/scoring.js";
import type {
  ChatCompletionClient,
  InferenceClients,
  RegexEvaluator,
} from "../services/evals/types.js";
import type { EvalTask } from "../store/types.js";
import { log, withLogContext } from "../telemetry/log.js";
import {
  LeaseLost,
  ServerUnavailable,
  WorkerAuthRejected,
  type AttemptRef,
  type WorkerClient,
} from "./client.js";
import { openDownloadedVersion } from "./dataset-file.js";
import {
  loadRemoteEnvironmentTasks,
  runRemoteEnvRollout,
  type SandboxdConfig,
} from "./remote-env-runner.js";

/**
 * The eval worker (`grad-server worker --kinds eval`): claims eval jobs
 * (evals, dataset.score(), router labelling, checkpoint evals) from the job
 * queue, generates and scores each (task, model, sample) against the
 * OpenAI-compatible inference and judge endpoints, and posts the outputs in
 * batches. grad-server prices and bills them, and aggregates the eval when
 * the worker completes the attempt.
 */

type EvalJob = NonNullable<TrainerJob["eval"]>;
type OutputInput = z.input<typeof EvalOutputInputSchema>;
type ScoreInput = z.input<typeof WorkerEvalScoreInputSchema>;
type CallCounts = z.infer<typeof EvalCallCountsSchema>;

interface EvalWorkerOptions {
  client: WorkerClient;
  inference: InferenceClients;
  regex: RegexEvaluator;
  /** Concurrent generations per eval (EVAL_CONCURRENCY). */
  concurrency: number;
  /** Concurrent sandboxed rollouts per remote_env eval (GRAD_EVAL_SANDBOX_CONCURRENCY). */
  sandboxConcurrency?: number | undefined;
  leaseSeconds?: number;
  /** Outputs per batch (at most 200). */
  batchSize?: number;
  /** A batch is sent after this long even when not full. */
  batchMaxAgeMs?: number;
  /**
   * An endpoint outage (5xx, 429, unreachable past the client's own
   * retries): the call waits from this delay (doubling, at most 30 s) and
   * retries in place. Default 2 s.
   */
  outageRetryMs?: number;
  /** After this long down, the attempt is handed back (default 10 min). */
  outageMaxMs?: number;
  /**
   * `503 capacity_unavailable` (a pool at zero still waking) or a full eval
   * lane (429 past the client's retries): the call waits the response's
   * Retry-After (at most 5 min) and retries in place, for at most this long
   * in all (default 12 min, GRAD_EVAL_CAPACITY_WAIT_SECONDS); then the eval
   * fails with it as its error. Never counted as an attempt.
   */
  capacityMaxMs?: number;
  /**
   * The most temporary disk a dataset version may take (its uncompressed
   * JSONL; GRAD_EVAL_TMP_MAX_GB): a larger one fails the eval instead of
   * filling the disk. No limit by default.
   */
  tmpMaxBytes?: number | undefined;
  /** Remote sandbox daemon config (GRAD_SANDBOX_URL / GRAD_SANDBOX_TOKEN) for remote_env evals. */
  sandboxd?: SandboxdConfig | undefined;
  /** Custom fetch for downloading environment bundles (defaults to global fetch). */
  bundleFetch?: typeof fetch | undefined;
}

export interface EvalWorker {
  /** Claims and runs eval jobs until none is claimable; returns how many ran. */
  drain(): Promise<number>;
  /** Claims and runs jobs, polling every `pollMs`, until `stop()`. */
  run(pollMs: number): Promise<void>;
  /** Hands an eval in progress back to the queue and ends `run`/`drain`. */
  stop(): Promise<void>;
}

const TASK_PAGE = 200;
const DEFAULT_LEASE_SECONDS = 180;
export const DEFAULT_SANDBOX_CONCURRENCY = 4;
const OUTAGE_RETRY_MAX_MS = 30_000;
/** The longest wait between two failed rounds of the worker loop. */
const FAILURE_BACKOFF_MAX_MS = 60_000;
const CAPACITY_RETRY_MAX_MS = 300_000;
/** How soon a halt (stop, cancel, lost lease, outage) aborts a call in flight or a wait. */
const HALT_POLL_MS = 500;

/** What a waiting call waits for; the heartbeat reports it as the worker's phase. */
type EvalWait =
  | "capacity_unavailable"
  | "rate_limited"
  | "inference_unavailable";

/** The eval's `waiting_reason` comes back from these heartbeat phases. */
const WAIT_PHASES = {
  capacity_unavailable: "waiting_for_capacity",
  rate_limited: "waiting_for_rate_limit",
  inference_unavailable: "waiting_for_inference",
} as const satisfies Record<EvalWait, string>;

/** What a failed call waits for, or null when it is the task's own failure. */
const waitOf = (error: unknown): EvalWait | null =>
  error instanceof CapacityUnavailable
    ? "capacity_unavailable"
    : error instanceof InferenceError && error.reason === "rate_limited"
      ? "rate_limited"
      : isInferenceUnavailable(error)
        ? "inference_unavailable"
        : null;

/**
 * Waits out an inference outage: a call that failed only because the
 * endpoint was down, had no capacity (a cold pool) or shed it (a full eval
 * lane, 429) retries in place, so none becomes a stored error or a zero
 * judge score. It sleeps the response's Retry-After when there is one.
 * Gives up (InferenceOutage) when `halted()`, after `maxMs` down, or after
 * `capacityMaxMs` of no capacity or a full lane (then terminally). `onWait`
 * hears what the call waits for, and null once it is answered.
 */
const patient = (
  client: ChatCompletionClient,
  halted: () => boolean,
  limits: { retryMs: number; maxMs: number; capacityMaxMs: number },
  onWait: (wait: EvalWait | null) => void,
): ChatCompletionClient => ({
  ...(client.baseUrl ? { baseUrl: client.baseUrl } : {}),
  ...(client.apiKey ? { apiKey: client.apiKey } : {}),
  complete: async (input) => {
    // A halt aborts the call in flight and any wait at once: a stopping
    // worker must hand its eval back within the pod's grace period, not
    // after a 120 s call (or a 5 min Retry-After) runs out.
    const abort = new AbortController();
    const watch = setInterval(() => {
      if (halted()) abort.abort();
    }, HALT_POLL_MS);
    try {
      const since = Date.now();
      for (let i = 0; ; i += 1) {
        try {
          const result = await client.complete({
            ...input,
            signal: abort.signal,
          });
          if (i > 0) onWait(null);
          return result;
        } catch (error) {
          const wait = waitOf(error);
          if (wait === null) throw error;
          const shed = wait !== "inference_unavailable";
          const down = Date.now() - since;
          if (
            halted() ||
            down >= (shed ? limits.capacityMaxMs : limits.maxMs)
          ) {
            throw new InferenceOutage(
              `${wait} for ${Math.round(down / 1000)} s: ${errorMessage(error)}`,
              shed && !halted(),
            );
          }
          onWait(wait);
          const retryAfter = (error as { retryAfterMs?: number | null })
            .retryAfterMs;
          await sleep(
            retryAfter !== null && retryAfter !== undefined
              ? Math.min(CAPACITY_RETRY_MAX_MS, retryAfter)
              : Math.min(OUTAGE_RETRY_MAX_MS, limits.retryMs * 2 ** i),
            abort.signal,
          );
        }
      }
    } finally {
      clearInterval(watch);
    }
  },
});

/** The attempt halted (a stop, a cancel, a lost lease) while its dataset version downloaded. */
class Halted extends Error {}

/** The next `n` items of `items` (fewer at its end). */
const take = async <T>(items: AsyncIterator<T>, n: number): Promise<T[]> => {
  const out: T[] = [];
  while (out.length < n) {
    const next = await items.next();
    if (next.done) break;
    out.push(next.value);
  }

  return out;
};

/** Runs `fn` over `items`, `concurrency` at a time; the first failure stops every lane. */
const runPool = async <T>(
  items: readonly T[],
  concurrency: number,
  fn: (item: T) => Promise<void>,
): Promise<void> => {
  let next = 0;
  let failed = false;
  const workers = Array.from(
    { length: Math.min(concurrency, items.length) },
    async () => {
      while (next < items.length && !failed) {
        const item = items[next] as T;
        next += 1;
        try {
          await fn(item);
        } catch (error) {
          failed = true;
          throw error;
        }
      }
    },
  );
  const results = await Promise.allSettled(workers);
  const rejected = results.find((r) => r.status === "rejected");
  if (rejected) throw rejected.reason;
};

const emptyCounts = (): CallCounts => ({
  model_ok: 0,
  model_error: 0,
  judge_ok: 0,
  judge_error: 0,
});

/** Counts a client's calls into `counts[ok|error]`. */
const counted = (
  client: ChatCompletionClient,
  counts: () => CallCounts,
  prefix: "model" | "judge",
): ChatCompletionClient => ({
  ...(client.baseUrl ? { baseUrl: client.baseUrl } : {}),
  ...(client.apiKey ? { apiKey: client.apiKey } : {}),
  complete: async (input) => {
    try {
      const reply = await client.complete(input);
      counts()[`${prefix}_ok`] += 1;

      return reply;
    } catch (error) {
      const c = counts();
      c[`${prefix}_error`] += 1;
      const reason = inferenceErrorReason(error);
      const byReason = (c[`${prefix}_errors`] ??= {});
      byReason[reason] = (byReason[reason] ?? 0) + 1;
      throw error;
    }
  },
});

const KINDS = ["eval"];

/** `--kinds eval` (the default; the trainer image runs train and import jobs). */
export const parseWorkerArgs = (args: readonly string[]): string[] => {
  let kinds = KINDS;
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i] as string;
    const value = arg.startsWith("--kinds=")
      ? arg.slice("--kinds=".length)
      : arg === "--kinds"
        ? args[(i += 1)]
        : undefined;
    if (value === undefined) {
      throw new Error(
        `Unknown worker argument '${arg}'. Usage: worker [--kinds eval]`,
      );
    }
    kinds = value
      .split(",")
      .map((k) => k.trim())
      .filter(Boolean);
  }
  const other = kinds.filter((k) => !KINDS.includes(k));
  if (kinds.length === 0 || other.length > 0) {
    throw new Error(
      `grad-server worker runs eval jobs only, not ${other.join(", ") || "nothing"}; train and import jobs run on the grad-trainer image.`,
    );
  }

  return kinds;
};

/**
 * Clients for a worker without GRAD_INFERENCE_BASE_URL: validators, regexes
 * and code scorers still run (dataset.score()); every model call fails.
 */
export const unconfiguredInference = (): InferenceClients => {
  const client: ChatCompletionClient = {
    complete: async () => {
      throw new Error(
        "This eval worker has no model endpoint: set GRAD_INFERENCE_BASE_URL (and GRAD_JUDGE_BASE_URL for judges) on it.",
      );
    },
  };

  return { models: client, judge: client };
};

export const createEvalWorker = (options: EvalWorkerOptions): EvalWorker => {
  const { client } = options;
  const leaseSeconds = options.leaseSeconds ?? DEFAULT_LEASE_SECONDS;
  const sandboxConcurrency = Math.max(
    1,
    options.sandboxConcurrency ?? DEFAULT_SANDBOX_CONCURRENCY,
  );
  const batchSize = Math.min(200, options.batchSize ?? 25);
  const batchMaxAgeMs = options.batchMaxAgeMs ?? 5_000;
  let counts = emptyCounts();
  let stopping = false;
  // The attempt in progress halted (cancelled, lease lost) or the worker stopping.
  let halted = () => stopping;
  // What the attempt's calls wait for; reported on the next heartbeat.
  let waiting: EvalWait | null = null;
  let onWait = (wait: EvalWait | null) => {
    waiting = wait;
  };
  const limits = {
    retryMs: options.outageRetryMs ?? 2_000,
    maxMs: options.outageMaxMs ?? 600_000,
    capacityMaxMs: options.capacityMaxMs ?? 720_000,
  };
  const wait = (client: ChatCompletionClient) =>
    patient(
      client,
      () => halted(),
      limits,
      (w) => onWait(w),
    );
  const inference: InferenceClients = {
    // Counted inside the wait: every refused call shows up by reason, the
    // ones an outage or a cold pool retries included.
    models: wait(counted(options.inference.models, () => counts, "model")),
    judge: wait(counted(options.inference.judge, () => counts, "judge")),
  };
  let running: Promise<unknown> | null = null;

  const scoreOne = async (
    ev: EvalJob,
    task: EvalTask,
    ctx: ScoringContext,
  ): Promise<OutputInput> => {
    const parts = recordPromptAndResponse(task.record);
    const base: OutputInput = {
      model: RECORD_MODEL,
      task_index: task.task_index,
      task_id: task.task_id,
      sample_index: 0,
      record: task.record,
      input: parts?.prompt ?? [],
      output: parts?.response ?? null,
      expected_output: task.record.expected_output ?? null,
      scores: {},
      error: null,
      prompt_tokens: 0,
      completion_tokens: 0,
      judge_tokens: {},
    };
    if (!parts || parts.response === null) {
      return { ...base, error: "record has no answer to score" };
    }

    const scored = await scoreOutput(
      ev.rubric,
      {
        prompt: parts.prompt,
        output: parts.response,
        reference: parts.expected,
      },
      ctx,
    );
    const judgeTokens = Object.values(scored.judgeTokens).reduce(
      (a, b) => a + b,
      0,
    );

    return {
      ...base,
      scores: Object.fromEntries(
        Object.entries(scored.scores).filter(
          ([name]) => !scored.failed.includes(name),
        ),
      ),
      error:
        scored.errors.length > 0
          ? scored.errors.join("; ").slice(0, 2000)
          : null,
      // A scoring job's tokens are its judges' (it calls no model).
      prompt_tokens: judgeTokens,
      judge_tokens: scored.judgeTokens,
    };
  };

  const generateOne = async (
    ev: EvalJob,
    task: EvalTask,
    model: string,
    sampleIndex: number,
    ctx: ScoringContext,
  ): Promise<OutputInput> => {
    if (ev.mode === "score") return scoreOne(ev, task, ctx);
    const pr = recordPromptAndReference(task.record);
    const target = ev.model_targets[model];
    const base: OutputInput = {
      model,
      task_index: task.task_index,
      task_id: task.task_id,
      sample_index: sampleIndex,
      record: task.record,
      input: pr?.prompt ?? [],
      output: null,
      expected_output: task.record.expected_output ?? pr?.reference ?? null,
      scores: {},
      error: null,
      prompt_tokens: 0,
      completion_tokens: 0,
      judge_tokens: {},
    };
    if (!pr || !target) {
      return { ...base, error: "record has no usable prompt" };
    }

    let completion;
    try {
      completion = await inference.models.complete({
        model: target.inference_model,
        workspace: ev.workspace_id,
        evalId: ev.id,
        messages: pr.prompt,
        temperature: ev.temperature,
        max_tokens: ev.max_tokens,
        tools: task.record.tools ?? task.record.input?.tools,
      });
    } catch (error) {
      if (error instanceof InferenceOutage) throw error;
      return { ...base, error: errorMessage(error).slice(0, 2000) };
    }

    const scored = await scoreOutput(
      ev.rubric,
      { prompt: pr.prompt, output: completion.text, reference: pr.reference },
      ctx,
    );

    return {
      ...base,
      output: completion.text,
      scores: scored.scores,
      error:
        scored.errors.length > 0
          ? scored.errors.join("; ").slice(0, 2000)
          : null,
      prompt_tokens: completion.usage.prompt_tokens,
      completion_tokens: completion.usage.completion_tokens,
      judge_tokens: scored.judgeTokens,
    };
  };

  const runJob = (job: TrainerJob): Promise<void> =>
    withLogContext(
      {
        job_id: job.id,
        attempt: job.attempt,
        ...(job.eval ? { workspace_id: job.eval.workspace_id } : {}),
      },
      async () => {
        const started = Date.now();
        log("info", "eval claimed", { kind: job.kind });
        const outcome = await runAttempt(job);
        log("info", "eval attempt finished", {
          outcome,
          duration_ms: Date.now() - started,
        });
      },
    );

  /** Runs one attempt; returns how it ended (completed, cancelled, handed_back, lease_lost, failed). */
  const runAttempt = async (job: TrainerJob): Promise<string> => {
    const ev = job.eval;
    const ref: AttemptRef = { id: job.id, attempt: job.attempt };
    const isRemoteEnv = ev?.mode === "remote_env";
    if (
      !ev ||
      (!isRemoteEnv && !job.dataset) ||
      (isRemoteEnv && !ev.environment_bundle_url)
    ) {
      await client
        .complete(ref, {
          status: "failed",
          error: isRemoteEnv
            ? "The claimed remote environment eval job carries no environment_bundle_url."
            : "The claimed eval job carries no eval or dataset.",
        })
        .catch(() => undefined);
      return "failed";
    }
    // lost: the lease is gone, drop everything; cancelled: post what is in
    // flight, then close the attempt.
    let halt: "lost" | "cancelled" | null = null;
    // The endpoint stayed down past outageMaxMs: hand the attempt back.
    let outage = null as InferenceOutage | null;
    halted = () => halt !== null || stopping || outage !== null;
    const beat = async () => {
      try {
        const res = await client.heartbeat(ref, {
          phase: waiting === null ? "evaluating" : WAIT_PHASES[waiting],
        });
        if (res.should_stop) halt ??= "cancelled";
      } catch (error) {
        if (error instanceof LeaseLost) halt = "lost";
      }
    };
    // Not unref'd: it also keeps the process alive while the only pending
    // work is unref'd (the regex sandbox thread), so the worker can't exit
    // mid-eval. Cleared when the attempt ends.
    const heartbeat = setInterval(() => void beat(), (leaseSeconds * 1000) / 3);
    // Calls a previous attempt counted but never stored are not this eval's.
    counts = emptyCounts();
    // A change in what the calls wait for shows on the eval at once.
    waiting = null;
    onWait = (wait) => {
      if (wait === waiting) return;
      waiting = wait;
      void beat();
    };

    // Outputs go out in batches; one send at a time.
    let buffer: OutputInput[] = [];
    let lastSent = Date.now();
    let sending: Promise<void> = Promise.resolve();
    const send = () => {
      sending = sending.then(async () => {
        const outputs = buffer;
        buffer = [];
        lastSent = Date.now();
        // The server counts calls only with stored outputs (so a replayed
        // batch counts once): calls that stored nothing, such as an
        // outage's, ride on the next batch.
        if (halt === "lost" || outputs.length === 0) return;
        const calls = counts;
        counts = emptyCounts();
        try {
          const res = await client.postOutputs(ref, { outputs, calls });
          if (res.should_stop) halt ??= "cancelled";
        } catch (error) {
          if (!(error instanceof LeaseLost)) throw error;
          halt = "lost";
        }
      });

      return sending;
    };
    const add = async (output: OutputInput) => {
      buffer.push(output);
      if (
        buffer.length >= batchSize ||
        Date.now() - lastSent >= batchMaxAgeMs
      ) {
        await send();
      }
    };

    // Regex items that timed out once score 0 without running again.
    const ctx: ScoringContext = {
      regex: options.regex,
      timedOutRegex: new Set(),
      judge: inference.judge,
      workspace: ev.workspace_id,
      evalId: ev.id,
      judgeTargets: ev.judge_targets,
    };

    let version: Awaited<ReturnType<typeof openDownloadedVersion>> | null =
      null;
    try {
      if (ev.mode === "remote_env") {
        if (!options.sandboxd) {
          throw new Error(
            "This eval worker has no GRAD_SANDBOX_URL configured for remote environment evals.",
          );
        }
        const sandboxd = options.sandboxd;
        const envTasks = await loadRemoteEnvironmentTasks(
          ev.environment_bundle_url as string,
          {
            name: ev.environment_ref ?? ev.name,
            defaultSpec: ev.environment_default_spec,
            limit: ev.limit,
            fetchImpl: options.bundleFetch,
          },
        );
        const done = new Map(
          Object.entries(ev.done).map(([model, indices]) => [
            model,
            new Set(indices),
          ]),
        );
        const work: Array<{
          taskIndex: number;
          model: string;
          sample: number;
        }> = [];
        for (let taskIndex = 0; taskIndex < envTasks.length; taskIndex += 1) {
          for (const model of ev.models) {
            for (let sample = 0; sample < ev.samples; sample += 1) {
              const idx = taskIndex * ev.samples + sample;
              if (!done.get(model)?.has(idx)) {
                work.push({ taskIndex, model, sample });
              }
            }
          }
        }
        await runPool(work, sandboxConcurrency, async (item) => {
          if (halted()) return;
          const task = envTasks[item.taskIndex];
          if (!task) return;
          try {
            await add(
              await runRemoteEnvRollout({
                ev,
                task,
                taskIndex: item.taskIndex,
                model: item.model,
                sampleIndex: item.sample,
                sandboxd,
                modelClient: inference.models,
                scoringCtx: ctx,
                halted: () => halted(),
              }),
            );
          } catch (error) {
            if (!(error instanceof InferenceOutage)) throw error;
            outage ??= error;
          }
        });
        await send();
      } else if (ev.mode === "env") {
        // Env eval with judges: judge stored trajectories and write judge scores back.
        const judgeRubric = ev.rubric.filter((r) => r.kind === "judge");
        let scoreBuf: ScoreInput[] = [];
        let lastScoreSent = Date.now();
        let sendingScores: Promise<void> = Promise.resolve();
        const sendScores = () => {
          sendingScores = sendingScores.then(async () => {
            const scores = scoreBuf;
            scoreBuf = [];
            lastScoreSent = Date.now();
            if (halt === "lost" || scores.length === 0) return;
            const calls = counts;
            counts = emptyCounts();
            try {
              const res = await client.postEvalScores!(ref, { scores, calls });
              if (res.should_stop) halt ??= "cancelled";
            } catch (error) {
              if (!(error instanceof LeaseLost)) throw error;
              halt = "lost";
            }
          });
          return sendingScores;
        };
        const addScore = async (entry: ScoreInput) => {
          scoreBuf.push(entry);
          if (
            scoreBuf.length >= batchSize ||
            Date.now() - lastScoreSent >= batchMaxAgeMs
          ) {
            await sendScores();
          }
        };

        let cursor: string | null = null;
        while (!halted()) {
          const page = await client.listEvalOutputs!(ref, {
            cursor,
            limit: batchSize,
          });
          if (page.data.length === 0) break;
          await runPool(page.data, options.concurrency, async (row) => {
            if (halted()) return;
            try {
              const transcript = renderTrajectoryTranscript(
                row.trajectory,
                row.output,
              );
              const reference =
                typeof row.expected_output === "string"
                  ? row.expected_output
                  : row.expected_output !== null &&
                      row.expected_output !== undefined
                    ? JSON.stringify(row.expected_output)
                    : null;
              const scored = await scoreOutput(
                judgeRubric,
                {
                  prompt: row.input as ChatMessage[],
                  output: transcript,
                  reference,
                },
                ctx,
              );
              await addScore({
                output_id: row.id,
                scores: scored.scores,
                judge_tokens: scored.judgeTokens,
                error:
                  scored.errors.length > 0
                    ? scored.errors.join("; ").slice(0, 2000)
                    : null,
              });
            } catch (error) {
              if (!(error instanceof InferenceOutage)) throw error;
              outage ??= error;
            }
          });
          await sendScores();
          if (!page.next_cursor || halted()) break;
          cursor = page.next_cursor;
        }
      } else {
        // The version is read from local disk a page at a time and its tasks
        // made as they come: memory is bounded by the page, not the dataset.
        // A halt ends the download (minutes for a large version) at once:
        // a stopping worker hands its eval back within the pod's grace period.
        const url = job.dataset!.download_url;
        const lines = async function* () {
          for await (const line of client.datasetLines(url)) {
            if (halted()) throw new Halted();
            yield line;
          }
        };
        version = await openDownloadedVersion(lines(), {
          maxBytes: options.tmpMaxBytes,
        }).catch((error: unknown) => {
          if (error instanceof Halted) return null;
          throw error;
        });
        const tasks =
          version &&
          evalTasks(
            version.records(),
            ev.limit ?? undefined,
            ev.mode === "score" ? ev.rubric.map((r) => r.name) : null,
          );
        // Per model: a million done outputs are 21 MB as number sets, 93 as string keys.
        const done = new Map(
          Object.entries(ev.done).map(([model, indices]) => [
            model,
            new Set(indices),
          ]),
        );

        let page = tasks ? await take(tasks, TASK_PAGE) : [];
        while (page.length > 0) {
          const work: Array<{ task: EvalTask; model: string; sample: number }> =
            [];
          for (const task of page) {
            for (const model of ev.models) {
              for (let sample = 0; sample < ev.samples; sample += 1) {
                const index = task.task_index * ev.samples + sample;
                if (!done.get(model)?.has(index)) {
                  work.push({ task, model, sample });
                }
              }
            }
          }
          await runPool(work, options.concurrency, async (item) => {
            if (halted()) return;
            try {
              await add(
                await generateOne(ev, item.task, item.model, item.sample, ctx),
              );
            } catch (error) {
              if (!(error instanceof InferenceOutage)) throw error;
              // Not stored: the next attempt (or this one, resumed) redoes it.
              outage ??= error;
            }
          });
          await send();
          if (halted() || !tasks) break;
          page = await take(tasks, TASK_PAGE);
        }
      }
      if (halt === "lost") return "lease_lost";
      if (outage && halt === null && !stopping) {
        // No capacity through the whole wait: the eval fails (one attempt,
        // never retried into more cold starts). Any other outage hands the
        // attempt back, counted against MAX_ATTEMPTS; the next attempt
        // resumes after the outputs already stored.
        await client.complete(
          ref,
          outage.terminal
            ? { status: "failed", error: outage.message.slice(0, 4000) }
            : {
                status: "abandoned",
                reason: "worker_error",
                error: outage.message.slice(0, 4000),
              },
        );
        return outage.terminal ? "failed" : "handed_back";
      }

      // A graceful stop (deploy, scale-down) hands the eval back: the next
      // attempt resumes after the outputs already stored.
      const status =
        halt === "cancelled"
          ? "cancelled"
          : stopping
            ? "handed_back"
            : "completed";
      await client.complete(
        ref,
        status === "handed_back"
          ? { status: "abandoned", reason: "compute_reclaimed" }
          : { status },
      );

      return status;
    } catch (error) {
      if (error instanceof LeaseLost || halt === "lost") return "lease_lost";
      // A revoked or expired token: the eval isn't at fault. Its lease
      // expires and another worker resumes it.
      if (error instanceof WorkerAuthRejected) throw error;
      log("warn", "eval attempt failed", { error });
      // grad-server unreachable: hand the attempt back (counted), or let
      // its lease expire; anything else is the eval's failure.
      await client
        .complete(
          ref,
          error instanceof ServerUnavailable
            ? {
                status: "abandoned",
                reason: "worker_error",
                error: errorMessage(error).slice(0, 4000),
              }
            : { status: "failed", error: errorMessage(error).slice(0, 4000) },
        )
        .catch(() => undefined);

      return error instanceof ServerUnavailable ? "handed_back" : "failed";
    } finally {
      await version?.close();
      clearInterval(heartbeat);
      halted = () => stopping;
      waiting = null;
      onWait = (wait) => {
        waiting = wait;
      };
    }
  };

  const drainOnce = async (): Promise<number> => {
    let ran = 0;
    while (!stopping) {
      const job = await client.claim(["eval"], leaseSeconds);
      if (!job) break;
      await runJob(job);
      ran += 1;
    }

    return ran;
  };

  const drain = async (): Promise<number> => {
    const current = drainOnce();
    running = current;
    try {
      return await current;
    } finally {
      if (running === current) running = null;
    }
  };

  return {
    drain,

    run: async (pollMs) => {
      // Consecutive failed drains (a refused token, the API down) back off
      // up to a minute instead of retrying every poll.
      let failures = 0;
      while (!stopping) {
        try {
          await drain();
          failures = 0;
        } catch (error) {
          failures += 1;
          log("warn", "eval worker loop failed", { error, failures });
        }
        const wait =
          failures === 0
            ? pollMs
            : Math.min(FAILURE_BACKOFF_MAX_MS, pollMs * 2 ** failures);
        if (!stopping) await sleep(wait);
      }
    },

    stop: async () => {
      stopping = true;
      await running?.catch(() => undefined);
    },
  };
};
