import { createContext, useContext } from "react";

import { ApiClient, CODEC } from "@sdk/generated/client.js";
import type { Checkpoint, MediaKind, MediaMime, MediaObject, Run, TrainerOp, UpdateCheckpointRequest } from "@sdk/generated/models.js";
import { APIError, convertKeys, Transport, type TransportLike } from "@sdk/transport.js";

export { APIError, CODEC, convertKeys };
export type { TransportLike };

/** Bounds for checkpoint TTLs (5 min to 90 days) and user metadata size (16 KiB). */
export const MIN_CHECKPOINT_TTL_S = 300;
export const MAX_CHECKPOINT_TTL_S = 7_776_000;
export const MAX_CHECKPOINT_METADATA_BYTES = 16 * 1024;

export interface UpdateCheckpointInput {
  ttl_s?: number | null | undefined;
  ttlS?: number | null | undefined;
  metadata?: Record<string, unknown> | undefined;
}

/** Updates an active checkpoint's TTL (`ttl_s`: seconds or null for permanent) and/or metadata via `PATCH /v1/checkpoints/{id}`. */
export const updateCheckpoint = (api: Pick<Api, "client">, id: string, input: UpdateCheckpointInput): Promise<Checkpoint> => {
  const ttlS = input.ttl_s !== undefined ? input.ttl_s : input.ttlS;
  const body: UpdateCheckpointRequest = {
    ...(ttlS !== undefined ? { ttlS } : {}),
    ...(input.metadata !== undefined ? { metadata: input.metadata } : {}),
  };
  return api.client.updateCheckpoint(id, body);
};

export const isCheckpointExpired = (error: unknown): boolean => error instanceof APIError && (error.status === 410 || error.code === "checkpoint_expired");

/** Uploads a content-addressed image or WAV audio blob via `POST /v1/media`. */
export const uploadMedia = (
  api: Pick<Api, "client">,
  kind: MediaKind,
  mime: MediaMime,
  data: string,
  signal?: AbortSignal,
): Promise<MediaObject> => api.client.uploadMedia({ kind, mime, data }, signal ? { signal } : undefined);

export interface SampleStreamDelta {
  seq: number;
  index: number;
  deltaText: string;
  deltaTokens: number[];
  deltaLogprobs: number[];
  done: boolean;
}

export type SampleStreamOutcome =
  | { kind: "done"; op: TrainerOp }
  | { kind: "error"; error: { code: string; message: string } }
  | { kind: "incomplete" };

const raceAbort = <T,>(promise: Promise<T>, signal?: AbortSignal): Promise<T> => {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(signal.reason ?? new Error("Aborted"));
  return new Promise<T>((resolve, reject) => {
    const onAbort = () => reject(signal.reason ?? new Error("Aborted"));
    signal.addEventListener("abort", onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener("abort", onAbort);
        resolve(value);
      },
      (err: unknown) => {
        signal.removeEventListener("abort", onAbort);
        reject(err);
      },
    );
  });
};

/**
 * Streams incremental token deltas from `GET /v1/trainers/{id}/ops/{op_id}/stream` via
 * fetch + ReadableStream SSE with `Authorization: Bearer ...` headers (never query keys).
 * Returns `{ kind: "incomplete" }` if SSE drops or is unavailable so callers can fall back to polling.
 */
export const streamSampleOp = async (
  api: Pick<Api, "client">,
  trainerId: string,
  opId: string,
  onDelta: (delta: SampleStreamDelta) => void,
  signal?: AbortSignal,
): Promise<SampleStreamOutcome> => {
  let lastSeq = 0;
  let lastStreamId: readonly [number, number] | undefined;
  let lastEventId: string | undefined;
  const iter = api.client.streamTrainerOp(trainerId, opId, {
    ...(signal ? { signal } : {}),
    idleTimeoutMs: 90_000,
  });

  try {
    for (;;) {
      const step = await raceAbort(iter.next(), signal);
      if (step.done) break;
      const msg = step.value;
      if (!msg.data) continue;

      let raw: Record<string, unknown>;
      try {
        const parsed: unknown = JSON.parse(msg.data);
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) continue;
        raw = parsed as Record<string, unknown>;
      } catch {
        continue;
      }

      const ev = msg.event || "delta";
      if (ev === "delta" || ev === "message") {
        const rawId = msg.id?.trim() ?? "";
        let seq: number;
        const streamMatch = /^(\d+)-(\d+)$/.exec(rawId);
        if (streamMatch) {
          const cur: readonly [number, number] = [Number(streamMatch[1]), Number(streamMatch[2])];
          if (lastStreamId && (cur[0] < lastStreamId[0] || (cur[0] === lastStreamId[0] && cur[1] <= lastStreamId[1]))) {
            continue;
          }
          lastStreamId = cur;
          lastEventId = rawId;
          seq = lastSeq + 1;
        } else if (rawId && /^\d+$/.test(rawId)) {
          seq = Number(rawId);
          if (seq <= lastSeq) continue;
          lastEventId = rawId;
        } else {
          if (rawId && rawId === lastEventId) continue;
          if (rawId) lastEventId = rawId;
          seq = lastSeq + 1;
        }
        lastSeq = seq;
        onDelta({
          seq,
          index: Number(raw.index ?? 0),
          deltaText: typeof raw.delta_text === "string" ? raw.delta_text : "",
          deltaTokens: Array.isArray(raw.delta_tokens) ? raw.delta_tokens.map(Number) : [],
          deltaLogprobs: Array.isArray(raw.delta_logprobs) ? raw.delta_logprobs.map(Number) : [],
          done: Boolean(raw.done),
        });
      } else if (ev === "done") {
        return { kind: "done", op: convertKeys(CODEC, "TrainerOp", raw, "decode") as TrainerOp };
      } else if (ev === "error") {
        const nested = raw.error && typeof raw.error === "object" && !Array.isArray(raw.error)
          ? (raw.error as Record<string, unknown>)
          : raw;
        return {
          kind: "error",
          error: {
            code: typeof nested.code === "string" ? nested.code : "op_failed",
            message: typeof nested.message === "string" ? nested.message : "Sample op failed.",
          },
        };
      }
    }
  } catch (error) {
    if (signal?.aborted) throw error;
    return { kind: "incomplete" };
  } finally {
    void iter.return().catch(() => {});
  }

  return { kind: "incomplete" };
};

/** The generated REST client plus its transport (for the run events stream). */
export interface Api {
  client: ApiClient;
  transport: TransportLike;
  baseURL: string;
  apiKey: string | undefined;
  fetch: typeof fetch;
}

export const createApi = (baseURL: string, apiKey: string | undefined, fetchImpl?: typeof fetch): Api => {
  const rawFetch: typeof fetch = fetchImpl ?? ((input, init) => globalThis.fetch(input, init));
  const transport = new Transport({
    baseURL,
    apiKey,
    // Same-origin browser requests: keep retries short so the UI stays snappy.
    maxRetries: 1,
    timeoutMs: 30_000,
    fetch: rawFetch,
  });
  return { client: new ApiClient(transport), transport, baseURL, apiKey, fetch: rawFetch };
};

export const ApiContext = createContext<Api | null>(null);

export const useApi = (): Api => {
  const api = useContext(ApiContext);
  if (!api) throw new Error("useApi outside <ApiContext.Provider>");
  return api;
};

export const isUnauthorized = (error: unknown): boolean => error instanceof APIError && error.status === 401;

export const errorMessage = (error: unknown): string => {
  if (error instanceof APIError) return error.detail || error.title || error.message;
  if (error instanceof Error) return error.message;
  return String(error);
};

// ------------------------------------------------------------ run lifecycle

export type RunPhase = NonNullable<Run["phase"]>;

export const TERMINAL_RUN = new Set(["completed", "failed", "cancelled", "stopped_budget", "stopped_balance"]);
export const isTerminalRun = (run: Pick<Run, "status">): boolean => TERMINAL_RUN.has(run.status);
