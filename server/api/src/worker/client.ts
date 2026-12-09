import type { z } from "@hono/zod-openapi";
import type { AsyncBuffer } from "hyparquet";

import type {
  ClaimJobResponseSchema,
  CompleteJobRequestSchema,
  DatasetReadPlan,
  HeartbeatResponseSchema,
  PostEvalOutputsRequestSchema,
  PostEvalOutputsResponseSchema,
  PostWorkerEvalScoresRequestSchema,
  PostWorkerEvalScoresResponseSchema,
  TrainerJob,
  WorkerListEvalOutputsResponseSchema,
} from "../contracts.js";
import { WORKER_CAPABILITIES } from "../contracts.js";
import { errorMessage } from "../errors.js";
import type { SegmentRef } from "../segments/read.js";

/**
 * The worker side of grad.trainer-protocol/1, for the TypeScript eval
 * worker. Every write is keyed on the server ((job, attempt), outputs by
 * (eval, model, task, sample)), so a request whose response was lost is
 * simply sent again.
 */

/** This worker no longer holds the job's lease: stop work on it. */
export class LeaseLost extends Error {}

/** grad-server stayed unreachable (or 5xx) through every retry. */
export class ServerUnavailable extends Error {}

/** grad-server refused the worker token (401/403): expired, revoked or wrong. */
export class WorkerAuthRejected extends Error {}

interface WorkerClientOptions {
  serverUrl: string;
  /** The bearer token, or a source read on every request (GRAD_WORKER_TOKEN_FILE rotation). */
  apiKey?: string | (() => string | undefined) | undefined;
  workerId: string;
  fetch?: typeof fetch;
  /** Waits between retries of a failed request (default about 30 s in total). */
  retryDelaysMs?: readonly number[];
  timeoutMs?: number;
}

export interface AttemptRef {
  id: string;
  attempt: number;
}

type Complete = Omit<
  z.input<typeof CompleteJobRequestSchema>,
  "worker_id" | "attempt"
>;
type OutputsBody = Omit<
  z.input<typeof PostEvalOutputsRequestSchema>,
  "worker_id" | "attempt"
>;
type ScoresBody = Omit<
  z.input<typeof PostWorkerEvalScoresRequestSchema>,
  "worker_id" | "attempt"
>;

const RETRYABLE = new Set([408, 425, 429, 500, 502, 503, 504]);
const DEFAULT_RETRY_DELAYS_MS = [1_000, 2_000, 4_000, 8_000, 16_000];

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export interface WorkerClient {
  workerId: string;
  claim(
    kinds: readonly string[],
    leaseSeconds: number,
  ): Promise<TrainerJob | null>;
  heartbeat(
    job: AttemptRef,
    stats?: Record<string, unknown>,
  ): Promise<z.infer<typeof HeartbeatResponseSchema>>;
  /** The job's pinned dataset version as a read plan of presigned segment URLs. */
  datasetPlan(downloadUrl: string): Promise<DatasetReadPlan>;
  /** Range reads of a plan's segment (`ref.key` is its presigned URL). */
  segment(ref: SegmentRef): AsyncBuffer;
  postOutputs(
    job: AttemptRef,
    body: OutputsBody,
  ): Promise<z.infer<typeof PostEvalOutputsResponseSchema>>;
  listEvalOutputs?(
    job: AttemptRef,
    body: { cursor: string | null; limit: number },
  ): Promise<z.infer<typeof WorkerListEvalOutputsResponseSchema>>;
  postEvalScores?(
    job: AttemptRef,
    body: ScoresBody,
  ): Promise<z.infer<typeof PostWorkerEvalScoresResponseSchema>>;
  complete(job: AttemptRef, body: Complete): Promise<Record<string, unknown>>;
}

export const createWorkerClient = (
  options: WorkerClientOptions,
): WorkerClient => {
  const base = options.serverUrl.trim().replace(/\/+$/, "");
  const fetchImpl = options.fetch ?? globalThis.fetch;
  const delays = options.retryDelaysMs ?? DEFAULT_RETRY_DELAYS_MS;
  const timeoutMs = options.timeoutMs ?? 120_000;
  const { workerId } = options;

  const send = async (
    path: string,
    init: { method?: string; body?: unknown; signal?: AbortSignal } = {},
    retry = true,
  ): Promise<Response> => {
    const headers: Record<string, string> = {};
    if (init.body !== undefined) headers["Content-Type"] = "application/json";
    let last = "";
    let sent: string | undefined;
    for (let i = 0; ; i += 1) {
      const token =
        typeof options.apiKey === "function"
          ? options.apiKey()
          : options.apiKey;
      sent = token;
      if (token) headers.Authorization = `Bearer ${token}`;
      else delete headers.Authorization;
      let res: Response | null = null;
      try {
        res = await fetchImpl(`${base}${path}`, {
          method: init.method ?? (init.body === undefined ? "GET" : "POST"),
          headers,
          redirect: "error",
          signal: init.signal ?? AbortSignal.timeout(timeoutMs),
          ...(init.body !== undefined
            ? { body: JSON.stringify(init.body) }
            : {}),
        });
      } catch (error) {
        last = errorMessage(error);
      }
      if (res?.ok) return res;
      if (res) {
        const detail = `HTTP ${res.status}: ${(await res.text()).slice(0, 300)}`;
        // lease_lost, or a job this key can no longer see.
        if (res.status === 409 || res.status === 404) {
          throw new LeaseLost(`${path}: ${detail}`);
        }
        if (res.status === 401 || res.status === 403) {
          // A token file rotated between the read and the request: once more
          // with the new token.
          const fresh =
            typeof options.apiKey === "function" ? options.apiKey() : sent;
          if (res.status === 401 && fresh !== sent && i === 0) continue;
          throw new WorkerAuthRejected(
            `grad-server refused ${path}: ${detail}`,
          );
        }
        if (!RETRYABLE.has(res.status)) {
          throw new Error(`grad-server refused ${path}: ${detail}`);
        }
        last = detail;
      }
      if (!retry || i >= delays.length) {
        throw new ServerUnavailable(`grad-server ${path}: ${last}`);
      }
      await sleep(delays[i] as number);
    }
  };

  const json = async <T>(
    path: string,
    body: unknown,
    retry = true,
  ): Promise<T> => (await (await send(path, { body }, retry)).json()) as T;

  const ref = (job: AttemptRef) => ({
    worker_id: workerId,
    attempt: job.attempt,
  });

  return {
    workerId,

    claim: async (kinds, leaseSeconds) =>
      (
        await json<z.infer<typeof ClaimJobResponseSchema>>(
          "/v1/trainer-jobs/claim",
          {
            worker_id: workerId,
            lease_seconds: leaseSeconds,
            kinds,
            // Its reads honor provider snapshots (segments/read.ts).
            capabilities: [WORKER_CAPABILITIES.datasetProviderSnapshots],
          },
        )
      ).job,

    // One try: the next beat retries, and a lease that really expired shows up then.
    heartbeat: (job, stats) =>
      json(
        `/v1/trainer-jobs/${job.id}/heartbeat`,
        { ...ref(job), ...(stats ? { stats } : {}) },
        false,
      ),

    datasetPlan: async (downloadUrl) =>
      (await (
        await send(downloadUrl.replace(/^\/?/, "/"), {
          signal: AbortSignal.timeout(timeoutMs),
        })
      ).json()) as DatasetReadPlan,

    segment: (ref) => ({
      byteLength: ref.bytes,
      // A presigned GET with a Range: storage down, a dropped connection or
      // an expired URL hands the attempt back (the next one gets fresh URLs).
      slice: async (start, end) => {
        const res = await fetchImpl(ref.key, {
          headers: { Range: `bytes=${start}-${(end ?? ref.bytes) - 1}` },
          redirect: "error",
          signal: AbortSignal.timeout(timeoutMs),
        }).catch((error: unknown) => {
          throw new ServerUnavailable(
            `dataset segment read: ${errorMessage(error)}`,
          );
        });
        if (res.status !== 206 && res.status !== 200) {
          throw new ServerUnavailable(
            `dataset segment read: HTTP ${res.status}`,
          );
        }
        const bytes = await res.arrayBuffer().catch((error: unknown) => {
          throw new ServerUnavailable(
            `dataset segment read: ${errorMessage(error)}`,
          );
        });
        const want = (end ?? ref.bytes) - start;
        // A server that ignored the Range sent the whole object.
        return res.status === 200 && bytes.byteLength > want
          ? bytes.slice(start, start + want)
          : bytes;
      },
    }),

    postOutputs: (job, body) =>
      json(`/v1/trainer-jobs/${job.id}/outputs`, { ...ref(job), ...body }),

    listEvalOutputs: (job, body) =>
      json(`/v1/trainer-jobs/${job.id}/eval-outputs`, { ...ref(job), ...body }),

    postEvalScores: (job, body) =>
      json(`/v1/trainer-jobs/${job.id}/eval-scores`, { ...ref(job), ...body }),

    complete: (job, body) =>
      json(`/v1/trainer-jobs/${job.id}/complete`, { ...ref(job), ...body }),
  };
};
