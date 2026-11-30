import { createContext, useContext } from "react";

import { ApiClient, CODEC } from "@sdk/generated/client.js";
import type { Checkpoint, Run, UpdateCheckpointRequest } from "@sdk/generated/models.js";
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

/** The generated REST client plus its transport (for the run events stream). */
export interface Api {
  client: ApiClient;
  transport: TransportLike;
  baseURL: string;
}

export const createApi = (baseURL: string, apiKey: string | undefined, fetchImpl?: typeof fetch): Api => {
  const transport = new Transport({
    baseURL,
    apiKey,
    // Same-origin browser requests: keep retries short so the UI stays snappy.
    maxRetries: 1,
    timeoutMs: 30_000,
    fetch: fetchImpl ?? ((input, init) => globalThis.fetch(input, init)),
  });
  return { client: new ApiClient(transport), transport, baseURL };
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
