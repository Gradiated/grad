import { randomBytes } from "node:crypto";
import { createRoute, type OpenAPIHono, z } from "@hono/zod-openapi";
import type { Context } from "hono";
import { streamSSE } from "hono/streaming";

import { hasScope } from "../adapters.js";
import {
  ClearTrainerSessionsResponseSchema,
  CreateTrainerEndpointTokenRequestSchema,
  MAX_TRAINER_SEQ,
  TrainerEndpointTokenResponseSchema,
  TrainerSessionsResponseSchema,
  type ReasoningEffort,
} from "../contracts.js";
import type { AppDependencies } from "../deps.js";
import type { Services } from "../services/index.js";
import {
  anthropicToOpenAIMessages,
  anthropicToOpenAITools,
  EndpointHttpError,
  mapServiceError,
  normalizeOpenAIMessage,
  normalizeOpenAITools,
  parseToolInputObject,
  type NormalizedSample,
} from "../services/trainer-endpoint.js";
import {
  generateToolCallId,
  missingSuffix,
  StreamTagParser,
  type ParsedToolCall,
  type StreamTagEvent,
} from "../services/trainer-endpoint-parser.js";
import { MAX_SAMPLE_TOKENS } from "../services/trainers.js";
import {
  defaultErrors,
  IdParamSchema,
  jsonResponse,
  optionalJson,
  workspaceOf,
  type AppEnv,
} from "./helpers.js";

const DEFAULT_MAX_TOKENS = 1024;
const THINKING_PLACEHOLDER_SIGNATURE = "grad-local-thinking-signature";

const SessionParamSchema = z.object({
  id: z.string().min(1).max(200),
  session_id: z.string().min(1).max(200),
});

const SessionQuerySchema = z.object({
  session: z.string().min(1).max(200).optional(),
});

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

const parseSessionHeader = (
  c: Context<AppEnv>,
): { sessionId: string; explicitSession: boolean } => {
  for (const header of [
    "x-grad-session",
    "x-grad-session-id",
    "x-session-id",
  ]) {
    const val = c.req.header(header)?.trim();
    if (val) return { sessionId: val, explicitSession: true };
  }

  return { sessionId: "default", explicitSession: false };
};

const parseSnapshotSeqParam = (raw: string | undefined): number | null => {
  if (raw === undefined) return null;
  if (!/^\d+$/.test(raw)) {
    throw new EndpointHttpError(400, `Invalid snapshot seq '${raw}'.`);
  }
  const n = Number.parseInt(raw, 10);
  if (!Number.isSafeInteger(n) || n < 1 || n > MAX_TRAINER_SEQ) {
    throw new EndpointHttpError(400, `Snapshot seq '${raw}' is out of range.`);
  }

  return n;
};

const parseNumber = (
  val: unknown,
  name: string,
  fallback: number,
  bounds: { low?: number; high?: number } = {},
): number => {
  if (val === undefined || val === null) return fallback;
  if (typeof val !== "number" || !Number.isFinite(val)) {
    throw new EndpointHttpError(400, `'${name}' must be a finite number.`);
  }
  if (bounds.low !== undefined && val < bounds.low) {
    throw new EndpointHttpError(400, `'${name}' must be >= ${bounds.low}.`);
  }
  if (bounds.high !== undefined && val > bounds.high) {
    throw new EndpointHttpError(400, `'${name}' must be <= ${bounds.high}.`);
  }

  return val;
};

const parseIntOpt = (
  val: unknown,
  name: string,
  fallback: number | null,
  bounds: { low?: number; high?: number } = {},
): number | null => {
  if (val === undefined || val === null) return fallback;
  if (typeof val !== "number" || !Number.isInteger(val)) {
    throw new EndpointHttpError(400, `'${name}' must be an integer.`);
  }
  if (bounds.low !== undefined && val < bounds.low) {
    throw new EndpointHttpError(400, `'${name}' must be >= ${bounds.low}.`);
  }
  if (bounds.high !== undefined && val > bounds.high) {
    throw new EndpointHttpError(400, `'${name}' must be <= ${bounds.high}.`);
  }

  return val;
};

const parseBool = (val: unknown, name: string, fallback: boolean): boolean => {
  if (val === undefined || val === null) return fallback;
  if (typeof val !== "boolean") {
    throw new EndpointHttpError(400, `'${name}' must be a boolean.`);
  }

  return val;
};

const parseStopList = (val: unknown, name: string): string[] | null => {
  if (val === undefined || val === null) return null;
  if (typeof val === "string") return val ? [val] : [];
  if (Array.isArray(val) && val.every((x) => typeof x === "string")) {
    return val;
  }
  throw new EndpointHttpError(
    400,
    `'${name}' must be a string or list of strings.`,
  );
};

const parseOpenAIThinking = (
  raw: unknown,
  fallback: "auto" | "on" | "off",
): "auto" | "on" | "off" => {
  if (raw === undefined || raw === null) return fallback;
  if (raw === true) return "on";
  if (raw === false) return "off";
  if (raw === "auto" || raw === "on" || raw === "off") return raw;
  throw new EndpointHttpError(
    400,
    `Unsupported thinking mode '${String(raw)}'; expected 'auto', 'on', 'off', or boolean.`,
  );
};

const parseAnthropicThinking = (
  raw: unknown,
  fallback: "auto" | "on" | "off",
): "auto" | "on" | "off" => {
  if (raw === undefined || raw === null) return fallback;
  if (isRecord(raw)) {
    if (raw.type === "enabled") return "on";
    if (raw.type === "disabled") return "off";
    if (raw.type === "adaptive") return "auto";
    throw new EndpointHttpError(
      400,
      `Unsupported thinking.type '${String(raw.type)}'; expected 'enabled', 'disabled', or 'adaptive'.`,
    );
  }

  return parseOpenAIThinking(raw, fallback);
};

const parseReasoningEffort = (
  raw: unknown,
  fallback: ReasoningEffort | undefined,
): ReasoningEffort | undefined => {
  if (raw === undefined || raw === null) return fallback;
  if (raw === "low" || raw === "medium" || raw === "xhigh") return raw;
  throw new EndpointHttpError(
    400,
    `Unsupported reasoning_effort '${String(raw)}'; expected 'low', 'medium', or 'xhigh'.`,
  );
};

const openaiErrorResponse = (err: EndpointHttpError): Response =>
  new Response(
    JSON.stringify({
      error: {
        message: err.message,
        type: err.errorType,
        code: err.code,
      },
    }),
    {
      status: err.status,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
      },
    },
  );

const anthropicErrorResponse = (err: EndpointHttpError): Response =>
  new Response(
    JSON.stringify({
      type: "error",
      error: {
        type: err.errorType,
        message: err.message,
      },
    }),
    {
      status: err.status,
      headers: {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
      },
    },
  );

export const isTrainerEndpointPath = (
  path: string,
): "openai" | "anthropic" | null => {
  if (
    /^\/v1\/trainers\/[^/]+(?:\/snapshots\/[^/]+)?\/openai\/v1(?:\/|$)/.test(
      path,
    )
  ) {
    return "openai";
  }
  if (
    /^\/v1\/trainers\/[^/]+(?:\/snapshots\/[^/]+)?\/anthropic\/v1(?:\/|$)/.test(
      path,
    )
  ) {
    return "anthropic";
  }

  return null;
};

export const formatProtocolError = (
  kind: "openai" | "anthropic",
  status: number,
  message: string,
  errorType: string,
  code = errorType,
): Response => {
  const err = new EndpointHttpError(status, message, errorType, code);

  return kind === "anthropic"
    ? anthropicErrorResponse(err)
    : openaiErrorResponse(err);
};

const openaiFinishReason = (smp: NormalizedSample): string => {
  if (smp.finishReason === "length" || smp.finishReason === "context_full") {
    return "length";
  }
  if (
    Array.isArray(smp.message.tool_calls) &&
    smp.message.tool_calls.length > 0
  ) {
    return "tool_calls";
  }

  return "stop";
};

interface AnthropicBlock {
  type: "thinking" | "text" | "tool_use";
  thinking?: string;
  signature?: string;
  text?: string;
  id?: string;
  name?: string;
  input?: Record<string, unknown>;
}

const anthropicBlocksAndStop = (
  smp: NormalizedSample,
  stopSequences: readonly string[] | null,
): {
  blocks: AnthropicBlock[];
  stopReason: string;
  stopSequence: string | null;
} => {
  const blocks: AnthropicBlock[] = [];
  const reasoning = smp.message.reasoning_content;
  if (typeof reasoning === "string" && reasoning) {
    blocks.push({
      type: "thinking",
      thinking: reasoning,
      signature: THINKING_PLACEHOLDER_SIGNATURE,
    });
  }
  let text = typeof smp.message.content === "string" ? smp.message.content : "";
  let matchedStop: string | null = null;
  if (stopSequences && stopSequences.length > 0) {
    for (const seq of stopSequences) {
      if (!seq) continue;
      if (text.endsWith(seq)) {
        text = text.slice(0, -seq.length);
        matchedStop = seq;
        break;
      }
      if (smp.text.endsWith(seq)) {
        matchedStop = seq;
        break;
      }
    }
  }
  const toolCalls = Array.isArray(smp.message.tool_calls)
    ? (smp.message.tool_calls as ParsedToolCall[])
    : [];
  if (text || (blocks.length === 0 && toolCalls.length === 0)) {
    blocks.push({ type: "text", text });
  }
  for (const tc of toolCalls) {
    blocks.push({
      type: "tool_use",
      id: tc.id || generateToolCallId("toolu_"),
      name: tc.function.name,
      input: parseToolInputObject(tc.function.arguments),
    });
  }

  if (smp.finishReason === "length" || smp.finishReason === "context_full") {
    return { blocks, stopReason: "max_tokens", stopSequence: null };
  }
  if (toolCalls.length > 0) {
    return { blocks, stopReason: "tool_use", stopSequence: null };
  }
  if (matchedStop !== null) {
    return { blocks, stopReason: "stop_sequence", stopSequence: matchedStop };
  }

  return { blocks, stopReason: "end_turn", stopSequence: null };
};

const readJsonObject = async (
  c: Context<AppEnv>,
): Promise<Record<string, unknown>> => {
  let raw: unknown;
  try {
    raw = await c.req.json();
  } catch {
    throw new EndpointHttpError(400, "Request body must be valid JSON.");
  }
  if (!isRecord(raw)) {
    throw new EndpointHttpError(400, "Request body must be a JSON object.");
  }

  return raw;
};

const authorizeEndpoint = (
  c: Context<AppEnv>,
  trainerId: string,
  snapshotSeq: number | null,
  write: boolean,
): {
  workspaceId: string;
  defaultThinking: "auto" | "on" | "off";
  defaultPreserveThinking: boolean;
  defaultReasoningEffort: ReasoningEffort | undefined;
} => {
  const principal = c.get("principal");
  if (principal.endpointToken) {
    const claim = principal.endpointToken;
    if (claim.trainerId !== trainerId) {
      throw new EndpointHttpError(
        403,
        "Endpoint token is not valid for this trainer.",
        "permission_error",
        "forbidden",
      );
    }
    if (claim.snapshotSeq !== null && claim.snapshotSeq !== snapshotSeq) {
      throw new EndpointHttpError(
        403,
        "Endpoint token is bound to a different snapshot.",
        "permission_error",
        "forbidden",
      );
    }

    return {
      workspaceId: principal.workspaceId,
      defaultThinking: claim.thinking,
      defaultPreserveThinking: claim.preserveThinking,
      defaultReasoningEffort: claim.reasoningEffort,
    };
  }

  const required = write ? "runs:write" : "runs:read";
  if (!hasScope(principal, required)) {
    throw new EndpointHttpError(
      403,
      `This endpoint requires the '${required}' scope.`,
      "permission_error",
      "insufficient_scope",
    );
  }

  return {
    workspaceId: principal.workspaceId,
    defaultThinking: "auto",
    defaultPreserveThinking: false,
    defaultReasoningEffort: undefined,
  };
};

export interface TrainerEndpointRouteOptions {
  maxConcurrency?: number | undefined;
}

export const registerTrainerEndpointRoutes = (
  app: OpenAPIHono<AppEnv>,
  deps: AppDependencies,
  services: Services,
  options: TrainerEndpointRouteOptions = {},
): void => {
  const tags = ["Trainers"];
  const maxConcurrency = Math.max(
    1,
    options.maxConcurrency ?? deps.settings.trainerEndpointMaxConcurrency,
  );
  let activeRequests = 0;

  const acquireSlot = (anthropic: boolean): (() => void) => {
    if (activeRequests >= maxConcurrency) {
      throw new EndpointHttpError(
        anthropic ? 529 : 503,
        "Trainer endpoint concurrency limit reached; retry shortly.",
        "overloaded_error",
        "overloaded",
      );
    }
    activeRequests += 1;
    let released = false;

    return () => {
      if (released) return;
      released = true;
      activeRequests = Math.max(0, activeRequests - 1);
    };
  };

  // -- OpenAPI routes (token minting + session trajectory management) --------

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/trainers/{id}/endpoint-tokens",
      operationId: "createTrainerEndpointToken",
      summary:
        "Mint a short-lived token scoped strictly to OpenAI/Anthropic sampling on this trainer",
      tags,
      request: {
        params: IdParamSchema,
        body: {
          required: false,
          content: {
            "application/json": {
              schema: CreateTrainerEndpointTokenRequestSchema,
            },
          },
        },
      },
      responses: {
        201: jsonResponse(
          TrainerEndpointTokenResponseSchema,
          "Scoped endpoint token and OpenAI/Anthropic base URLs.",
        ),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const workspaceId = workspaceOf(c, "runs:write");
      const { id } = c.req.valid("param");
      const body = await optionalJson(
        c,
        CreateTrainerEndpointTokenRequestSchema,
      );
      const parsedUrl = new URL(c.req.url);
      const forwardedProto = c.req
        .header("x-forwarded-proto")
        ?.split(",")[0]
        ?.trim()
        .toLowerCase();
      const protocol =
        forwardedProto === "https" || forwardedProto === "http"
          ? `${forwardedProto}:`
          : parsedUrl.protocol;
      const forwardedHost = c.req
        .header("x-forwarded-host")
        ?.split(",")[0]
        ?.trim();
      const host =
        forwardedHost &&
        (/^[a-zA-Z0-9._-]+(?::\d+)?$/.test(forwardedHost) ||
          /^\[[a-fA-F0-9:]+\](?::\d+)?$/.test(forwardedHost))
          ? forwardedHost
          : parsedUrl.host;
      const origin = `${protocol}//${host}`;
      const minted = await services.trainerEndpoint.mintToken(
        workspaceId,
        id,
        body,
        origin,
      );

      return c.json(minted, 201);
    },
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/trainers/{id}/sessions",
      operationId: "listTrainerSessionTrajectories",
      summary:
        "List recorded token-aligned trajectories from this trainer's OpenAI/Anthropic endpoint",
      tags,
      request: {
        params: IdParamSchema,
        query: SessionQuerySchema,
      },
      responses: {
        200: jsonResponse(
          TrainerSessionsResponseSchema,
          "Recorded session trajectories.",
        ),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const workspaceId = workspaceOf(c, "runs:read");
      const { id } = c.req.valid("param");
      const { session } = c.req.valid("query");
      const data = await services.trainerEndpoint.listTrajectories(
        workspaceId,
        id,
        session,
      );

      return c.json({ data }, 200);
    },
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/trainers/{id}/sessions/{session_id}/trajectories",
      operationId: "getTrainerSessionTrajectories",
      summary:
        "Get recorded token-aligned trajectories for one trainer session",
      tags,
      request: { params: SessionParamSchema },
      responses: {
        200: jsonResponse(
          TrainerSessionsResponseSchema,
          "Trajectories recorded for this session.",
        ),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const workspaceId = workspaceOf(c, "runs:read");
      const { id, session_id } = c.req.valid("param");
      const data = await services.trainerEndpoint.listTrajectories(
        workspaceId,
        id,
        session_id,
      );

      return c.json({ data }, 200);
    },
  );

  app.openapi(
    createRoute({
      method: "delete",
      path: "/v1/trainers/{id}/sessions",
      operationId: "clearTrainerSessions",
      summary:
        "Clear recorded trajectories for all sessions (or one ?session=...) on a trainer",
      tags,
      request: {
        params: IdParamSchema,
        query: SessionQuerySchema,
      },
      responses: {
        200: jsonResponse(
          ClearTrainerSessionsResponseSchema,
          "Cleared session count.",
        ),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const workspaceId = workspaceOf(c, "runs:write");
      const { id } = c.req.valid("param");
      const { session } = c.req.valid("query");

      return c.json(
        await services.trainerEndpoint.clearSessions(workspaceId, id, session),
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      method: "delete",
      path: "/v1/trainers/{id}/sessions/{session_id}",
      operationId: "deleteTrainerSession",
      summary: "Clear recorded trajectories for one trainer session",
      tags,
      request: { params: SessionParamSchema },
      responses: {
        200: jsonResponse(
          ClearTrainerSessionsResponseSchema,
          "Cleared session count.",
        ),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const workspaceId = workspaceOf(c, "runs:write");
      const { id, session_id } = c.req.valid("param");

      return c.json(
        await services.trainerEndpoint.clearSessions(
          workspaceId,
          id,
          session_id,
        ),
        200,
      );
    },
  );

  // -- OpenAI-compatible routes ----------------------------------------------

  const handleOpenAIModels = async (
    c: Context<AppEnv>,
    snapshotSeqRaw?: string,
  ): Promise<Response> => {
    try {
      const trainerId = c.req.param("id") ?? "";
      const snapshotSeq = parseSnapshotSeqParam(snapshotSeqRaw);
      const auth = authorizeEndpoint(c, trainerId, snapshotSeq, false);
      const trainer = await services.trainerEndpoint.getTrainerInfo(
        auth.workspaceId,
        trainerId,
      );
      const ids: string[] = [trainer.model];
      if (snapshotSeq !== null) {
        const snapId = `snapshot:${snapshotSeq}`;
        if (!ids.includes(snapId)) ids.push(snapId);
      }
      const created = Math.floor(deps.clock.now().getTime() / 1000);

      return c.json(
        {
          object: "list",
          data: ids.map((mid) => ({
            id: mid,
            object: "model",
            created,
            owned_by: "grad",
          })),
        },
        200,
      );
    } catch (error) {
      return openaiErrorResponse(mapServiceError(error));
    }
  };

  const handleOpenAIChat = async (
    c: Context<AppEnv>,
    snapshotSeqRaw?: string,
  ): Promise<Response> => {
    let release: (() => void) | null = null;
    try {
      const trainerId = c.req.param("id") ?? "";
      const snapshotSeq = parseSnapshotSeqParam(snapshotSeqRaw);
      const auth = authorizeEndpoint(c, trainerId, snapshotSeq, true);
      release = acquireSlot(false);

      const body = await readJsonObject(c);
      const rawMessages = body.messages;
      if (!Array.isArray(rawMessages) || rawMessages.length === 0) {
        throw new EndpointHttpError(
          400,
          "'messages' must be a non-empty list.",
        );
      }
      const messages = rawMessages.map((m) => normalizeOpenAIMessage(m));
      const tools = normalizeOpenAITools(body.tools);
      const maxTokens =
        parseIntOpt(
          body.max_completion_tokens ?? body.max_tokens,
          "max_tokens",
          DEFAULT_MAX_TOKENS,
          { low: 1, high: MAX_SAMPLE_TOKENS },
        ) ?? DEFAULT_MAX_TOKENS;
      const temperature = parseNumber(body.temperature, "temperature", 1.0, {
        low: 0,
        high: 2,
      });
      const topP = parseNumber(body.top_p, "top_p", 1.0, { low: 0, high: 1 });
      const topK = parseIntOpt(body.top_k, "top_k", null, {
        low: 1,
        high: 1000,
      });
      const n = parseIntOpt(body.n, "n", 1, { low: 1, high: 64 }) ?? 1;
      const seed = parseIntOpt(body.seed, "seed", null, { low: 0 });
      const stop = parseStopList(body.stop, "stop");
      const stream = parseBool(body.stream, "stream", false);
      const thinking = parseOpenAIThinking(body.thinking, auth.defaultThinking);
      const preserveThinking = parseBool(
        body.preserve_thinking,
        "preserve_thinking",
        auth.defaultPreserveThinking,
      );
      const reasoningEffort = parseReasoningEffort(
        body.reasoning_effort,
        auth.defaultReasoningEffort,
      );
      const { sessionId, explicitSession } = parseSessionHeader(c);

      const trainer = await services.trainerEndpoint.getTrainerInfo(
        auth.workspaceId,
        trainerId,
      );
      const modelId =
        typeof body.model === "string" && body.model
          ? body.model
          : trainer.model;
      const compId = `chatcmpl-${randomBytes(12).toString("hex")}`;
      const created = Math.floor(deps.clock.now().getTime() / 1000);

      if (!stream) {
        const result = await services.trainerEndpoint.sampleTurn({
          workspaceId: auth.workspaceId,
          trainerId,
          snapshotSeq,
          sessionId,
          explicitSession,
          messages,
          tools,
          maxTokens,
          numSamples: n,
          temperature,
          topP,
          topK,
          stop,
          seed,
          thinking,
          preserveThinking,
          reasoningEffort,
          idPrefix: "call_",
          stream: false,
          signal: c.req.raw.signal,
        });
        const promptCount = result.promptTokens.length;
        const compCount = result.samples.reduce(
          (acc, s) => acc + s.tokens.length,
          0,
        );
        release();
        release = null;

        return c.json(
          {
            id: compId,
            object: "chat.completion",
            created,
            model: modelId,
            choices: result.samples.map((smp, idx) => ({
              index: idx,
              message: smp.message,
              finish_reason: openaiFinishReason(smp),
            })),
            usage: {
              prompt_tokens: promptCount,
              completion_tokens: compCount,
              total_tokens: promptCount + compCount,
            },
          },
          200,
        );
      }

      const startInThink = services.trainerEndpoint.startsInThink(
        trainer,
        thinking,
      );
      const holdRelease = release;
      release = null;

      c.header("X-Accel-Buffering", "no");
      const sseRes = streamSSE(c, async (sse) => {
        const abort = new AbortController();
        const stopFn = () => abort.abort();
        c.req.raw.signal.addEventListener("abort", stopFn, { once: true });
        sse.onAbort(stopFn);

        const baseChunk = {
          id: compId,
          object: "chat.completion.chunk",
          created,
          model: modelId,
        };
        const parsers = new Map<number, StreamTagParser>();
        const started = new Set<number>();
        const emittedReasoning = new Map<number, string>();
        const emittedContent = new Map<number, string>();
        const emittedCalls = new Map<number, ParsedToolCall[]>();

        const ensureStarted = async (idx: number) => {
          if (started.has(idx)) return;
          started.add(idx);
          await sse.writeSSE({
            data: JSON.stringify({
              ...baseChunk,
              choices: [
                {
                  index: idx,
                  delta: { role: "assistant", content: "" },
                  finish_reason: null,
                },
              ],
            }),
          });
        };

        const emitEvents = async (idx: number, events: StreamTagEvent[]) => {
          if (events.length === 0) return;
          await ensureStarted(idx);
          for (const ev of events) {
            if (ev.kind === "reasoning" && ev.text) {
              emittedReasoning.set(
                idx,
                (emittedReasoning.get(idx) ?? "") + ev.text,
              );
              await sse.writeSSE({
                data: JSON.stringify({
                  ...baseChunk,
                  choices: [
                    {
                      index: idx,
                      delta: { reasoning_content: ev.text },
                      finish_reason: null,
                    },
                  ],
                }),
              });
            } else if (ev.kind === "content" && ev.text) {
              emittedContent.set(
                idx,
                (emittedContent.get(idx) ?? "") + ev.text,
              );
              await sse.writeSSE({
                data: JSON.stringify({
                  ...baseChunk,
                  choices: [
                    {
                      index: idx,
                      delta: { content: ev.text },
                      finish_reason: null,
                    },
                  ],
                }),
              });
            } else if (ev.kind === "tool_call") {
              const list = emittedCalls.get(idx) ?? [];
              const tcIdx = list.length;
              list.push(ev.call);
              emittedCalls.set(idx, list);
              await sse.writeSSE({
                data: JSON.stringify({
                  ...baseChunk,
                  choices: [
                    {
                      index: idx,
                      delta: {
                        tool_calls: [
                          {
                            index: tcIdx,
                            id: ev.call.id,
                            type: "function",
                            function: {
                              name: ev.call.function.name,
                              arguments: ev.call.function.arguments,
                            },
                          },
                        ],
                      },
                      finish_reason: null,
                    },
                  ],
                }),
              });
            }
          }
        };

        try {
          const result = await services.trainerEndpoint.sampleTurn({
            workspaceId: auth.workspaceId,
            trainerId,
            snapshotSeq,
            sessionId,
            explicitSession,
            messages,
            tools,
            maxTokens,
            numSamples: n,
            temperature,
            topP,
            topK,
            stop,
            seed,
            thinking,
            preserveThinking,
            reasoningEffort,
            idPrefix: "call_",
            stream: true,
            signal: abort.signal,
            onDelta: async (chunk) => {
              let parser = parsers.get(chunk.index);
              if (!parser) {
                parser = new StreamTagParser({
                  startInThink,
                  idPrefix: "call_",
                });
                parsers.set(chunk.index, parser);
              }
              if (chunk.delta_text) {
                await emitEvents(chunk.index, parser.feed(chunk.delta_text));
              }
            },
          });

          for (const [idx, parser] of [...parsers.entries()].sort(
            (a, b) => a[0] - b[0],
          )) {
            await emitEvents(idx, parser.finish());
          }

          const promptCount = result.promptTokens.length;
          const compCount = result.samples.reduce(
            (acc, s) => acc + s.tokens.length,
            0,
          );
          const usage = {
            prompt_tokens: promptCount,
            completion_tokens: compCount,
            total_tokens: promptCount + compCount,
          };

          for (let idx = 0; idx < result.samples.length; idx += 1) {
            const smp = result.samples[idx]!;
            await ensureStarted(idx);

            const finalReasoning =
              typeof smp.message.reasoning_content === "string"
                ? smp.message.reasoning_content
                : "";
            const remReasoning = missingSuffix(
              finalReasoning,
              emittedReasoning.get(idx) ?? "",
            );
            if (remReasoning) {
              await emitEvents(idx, [
                { kind: "reasoning", text: remReasoning },
              ]);
            }

            const finalContent =
              typeof smp.message.content === "string"
                ? smp.message.content
                : "";
            const remContent = missingSuffix(
              finalContent,
              emittedContent.get(idx) ?? "",
            );
            if (remContent) {
              await emitEvents(idx, [{ kind: "content", text: remContent }]);
            }

            const alreadyCalls = emittedCalls.get(idx) ?? [];
            if (alreadyCalls.length > 0) {
              await services.trainerEndpoint.reconcileStreamedToolIds(
                auth.workspaceId,
                trainerId,
                sessionId,
                idx,
                alreadyCalls,
              );
            }
            const finalCalls = Array.isArray(smp.message.tool_calls)
              ? (smp.message.tool_calls as ParsedToolCall[])
              : [];
            for (
              let tcIdx = alreadyCalls.length;
              tcIdx < finalCalls.length;
              tcIdx += 1
            ) {
              const tc = finalCalls[tcIdx]!;
              await emitEvents(idx, [{ kind: "tool_call", call: tc }]);
            }

            await sse.writeSSE({
              data: JSON.stringify({
                ...baseChunk,
                choices: [
                  {
                    index: idx,
                    delta: {},
                    finish_reason: openaiFinishReason(smp),
                  },
                ],
                ...(idx === result.samples.length - 1 ? { usage } : {}),
              }),
            });
          }
          await sse.writeSSE({ data: "[DONE]" });
        } catch (error) {
          const mapped = mapServiceError(error);
          await sse.writeSSE({
            data: JSON.stringify({
              error: {
                message: mapped.message,
                type: mapped.errorType,
                code: mapped.code,
              },
            }),
          });
        } finally {
          c.req.raw.signal.removeEventListener("abort", stopFn);
          holdRelease();
        }
      });
      sseRes.headers.set("Cache-Control", "no-store");

      return sseRes;
    } catch (error) {
      if (release) release();

      return openaiErrorResponse(mapServiceError(error));
    }
  };

  // -- Anthropic-compatible routes -------------------------------------------

  const handleAnthropicMessages = async (
    c: Context<AppEnv>,
    snapshotSeqRaw?: string,
  ): Promise<Response> => {
    let release: (() => void) | null = null;
    try {
      const trainerId = c.req.param("id") ?? "";
      const snapshotSeq = parseSnapshotSeqParam(snapshotSeqRaw);
      const auth = authorizeEndpoint(c, trainerId, snapshotSeq, true);
      release = acquireSlot(true);

      const body = await readJsonObject(c);
      const messages = anthropicToOpenAIMessages(body);
      const tools = anthropicToOpenAITools(body.tools);
      const maxTokens =
        parseIntOpt(body.max_tokens, "max_tokens", DEFAULT_MAX_TOKENS, {
          low: 1,
          high: MAX_SAMPLE_TOKENS,
        }) ?? DEFAULT_MAX_TOKENS;
      const temperature = parseNumber(body.temperature, "temperature", 1.0, {
        low: 0,
        high: 2,
      });
      const topP = parseNumber(body.top_p, "top_p", 1.0, { low: 0, high: 1 });
      const topK = parseIntOpt(body.top_k, "top_k", null, {
        low: 1,
        high: 1000,
      });
      const stopSequences = parseStopList(
        body.stop_sequences,
        "stop_sequences",
      );
      const thinking = parseAnthropicThinking(
        body.thinking,
        auth.defaultThinking,
      );
      const preserveThinking = parseBool(
        body.preserve_thinking,
        "preserve_thinking",
        auth.defaultPreserveThinking,
      );
      const reasoningEffort = parseReasoningEffort(
        body.reasoning_effort,
        auth.defaultReasoningEffort,
      );
      const stream = parseBool(body.stream, "stream", false);
      const { sessionId, explicitSession } = parseSessionHeader(c);

      const trainer = await services.trainerEndpoint.getTrainerInfo(
        auth.workspaceId,
        trainerId,
      );
      const modelId =
        typeof body.model === "string" && body.model
          ? body.model
          : trainer.model;
      const msgId = `msg_${randomBytes(12).toString("hex")}`;

      if (!stream) {
        const result = await services.trainerEndpoint.sampleTurn({
          workspaceId: auth.workspaceId,
          trainerId,
          snapshotSeq,
          sessionId,
          explicitSession,
          messages,
          tools,
          maxTokens,
          numSamples: 1,
          temperature,
          topP,
          topK,
          stop: stopSequences,
          seed: null,
          thinking,
          preserveThinking,
          reasoningEffort,
          idPrefix: "toolu_",
          stopSequences: stopSequences ?? undefined,
          stream: false,
          signal: c.req.raw.signal,
        });
        const smp = result.samples[0]!;
        const { blocks, stopReason, stopSequence } = anthropicBlocksAndStop(
          smp,
          stopSequences,
        );
        release();
        release = null;

        return c.json(
          {
            id: msgId,
            type: "message",
            role: "assistant",
            model: modelId,
            content: blocks,
            stop_reason: stopReason,
            stop_sequence: stopSequence,
            usage: {
              input_tokens: result.promptTokens.length,
              output_tokens: smp.tokens.length,
            },
          },
          200,
        );
      }

      const startInThink = services.trainerEndpoint.startsInThink(
        trainer,
        thinking,
      );
      const holdRelease = release;
      release = null;

      c.header("X-Accel-Buffering", "no");
      const sseRes = streamSSE(c, async (sse) => {
        const abort = new AbortController();
        const stopFn = () => abort.abort();
        c.req.raw.signal.addEventListener("abort", stopFn, { once: true });
        sse.onAbort(stopFn);

        const parser = new StreamTagParser({
          startInThink,
          idPrefix: "toolu_",
          stopSequences: stopSequences ?? undefined,
        });
        let messageStarted = false;
        let blockIndex = 0;
        let openBlockType: "thinking" | "text" | null = null;
        let emittedAnyBlock = false;
        let emittedThinking = "";
        let emittedText = "";
        const emittedCalls: ParsedToolCall[] = [];

        const ensureMessageStart = async (inTokens: number) => {
          if (messageStarted) return;
          messageStarted = true;
          await sse.writeSSE({
            event: "message_start",
            data: JSON.stringify({
              type: "message_start",
              message: {
                id: msgId,
                type: "message",
                role: "assistant",
                model: modelId,
                content: [],
                stop_reason: null,
                stop_sequence: null,
                usage: {
                  input_tokens: Math.max(1, inTokens),
                  output_tokens: 0,
                },
              },
            }),
          });
        };

        const closeOpenBlock = async () => {
          if (openBlockType === null) return;
          await sse.writeSSE({
            event: "content_block_stop",
            data: JSON.stringify({
              type: "content_block_stop",
              index: blockIndex,
            }),
          });
          blockIndex += 1;
          openBlockType = null;
        };

        const emitEvents = async (
          events: StreamTagEvent[],
          inTokens: number,
        ) => {
          if (events.length === 0) return;
          await ensureMessageStart(inTokens);
          for (const ev of events) {
            if (ev.kind === "reasoning" && ev.text) {
              if (openBlockType !== "thinking") {
                await closeOpenBlock();
                await sse.writeSSE({
                  event: "content_block_start",
                  data: JSON.stringify({
                    type: "content_block_start",
                    index: blockIndex,
                    content_block: {
                      type: "thinking",
                      thinking: "",
                      signature: THINKING_PLACEHOLDER_SIGNATURE,
                    },
                  }),
                });
                openBlockType = "thinking";
                emittedAnyBlock = true;
              }
              emittedThinking += ev.text;
              await sse.writeSSE({
                event: "content_block_delta",
                data: JSON.stringify({
                  type: "content_block_delta",
                  index: blockIndex,
                  delta: { type: "thinking_delta", thinking: ev.text },
                }),
              });
            } else if (ev.kind === "content" && ev.text) {
              if (openBlockType !== "text") {
                await closeOpenBlock();
                await sse.writeSSE({
                  event: "content_block_start",
                  data: JSON.stringify({
                    type: "content_block_start",
                    index: blockIndex,
                    content_block: { type: "text", text: "" },
                  }),
                });
                openBlockType = "text";
                emittedAnyBlock = true;
              }
              emittedText += ev.text;
              await sse.writeSSE({
                event: "content_block_delta",
                data: JSON.stringify({
                  type: "content_block_delta",
                  index: blockIndex,
                  delta: { type: "text_delta", text: ev.text },
                }),
              });
            } else if (ev.kind === "tool_call") {
              await closeOpenBlock();
              emittedCalls.push(ev.call);
              emittedAnyBlock = true;
              const parsedInput = parseToolInputObject(
                ev.call.function.arguments,
              );
              await sse.writeSSE({
                event: "content_block_start",
                data: JSON.stringify({
                  type: "content_block_start",
                  index: blockIndex,
                  content_block: {
                    type: "tool_use",
                    id: ev.call.id,
                    name: ev.call.function.name,
                    input: {},
                  },
                }),
              });
              await sse.writeSSE({
                event: "content_block_delta",
                data: JSON.stringify({
                  type: "content_block_delta",
                  index: blockIndex,
                  delta: {
                    type: "input_json_delta",
                    partial_json: JSON.stringify(parsedInput),
                  },
                }),
              });
              await sse.writeSSE({
                event: "content_block_stop",
                data: JSON.stringify({
                  type: "content_block_stop",
                  index: blockIndex,
                }),
              });
              blockIndex += 1;
            }
          }
        };

        const emitBlocks = async (blocks: readonly AnthropicBlock[]) => {
          for (const block of blocks) {
            if (block.type === "thinking") {
              await sse.writeSSE({
                event: "content_block_start",
                data: JSON.stringify({
                  type: "content_block_start",
                  index: blockIndex,
                  content_block: {
                    type: "thinking",
                    thinking: "",
                    signature:
                      block.signature ?? THINKING_PLACEHOLDER_SIGNATURE,
                  },
                }),
              });
              await sse.writeSSE({
                event: "content_block_delta",
                data: JSON.stringify({
                  type: "content_block_delta",
                  index: blockIndex,
                  delta: {
                    type: "thinking_delta",
                    thinking: block.thinking ?? "",
                  },
                }),
              });
            } else if (block.type === "text") {
              await sse.writeSSE({
                event: "content_block_start",
                data: JSON.stringify({
                  type: "content_block_start",
                  index: blockIndex,
                  content_block: { type: "text", text: "" },
                }),
              });
              await sse.writeSSE({
                event: "content_block_delta",
                data: JSON.stringify({
                  type: "content_block_delta",
                  index: blockIndex,
                  delta: { type: "text_delta", text: block.text ?? "" },
                }),
              });
            } else if (block.type === "tool_use") {
              await sse.writeSSE({
                event: "content_block_start",
                data: JSON.stringify({
                  type: "content_block_start",
                  index: blockIndex,
                  content_block: {
                    type: "tool_use",
                    id: block.id ?? generateToolCallId("toolu_"),
                    name: block.name ?? "",
                    input: {},
                  },
                }),
              });
              await sse.writeSSE({
                event: "content_block_delta",
                data: JSON.stringify({
                  type: "content_block_delta",
                  index: blockIndex,
                  delta: {
                    type: "input_json_delta",
                    partial_json: JSON.stringify(block.input ?? {}),
                  },
                }),
              });
            }
            await sse.writeSSE({
              event: "content_block_stop",
              data: JSON.stringify({
                type: "content_block_stop",
                index: blockIndex,
              }),
            });
            blockIndex += 1;
          }
        };

        try {
          const result = await services.trainerEndpoint.sampleTurn({
            workspaceId: auth.workspaceId,
            trainerId,
            snapshotSeq,
            sessionId,
            explicitSession,
            messages,
            tools,
            maxTokens,
            numSamples: 1,
            temperature,
            topP,
            topK,
            stop: stopSequences,
            seed: null,
            thinking,
            preserveThinking,
            reasoningEffort,
            idPrefix: "toolu_",
            stopSequences: stopSequences ?? undefined,
            stream: true,
            signal: abort.signal,
            onDelta: async (chunk) => {
              if (chunk.index !== 0 || !chunk.delta_text) return;
              await emitEvents(parser.feed(chunk.delta_text), 1);
            },
          });

          const smp = result.samples[0]!;
          const inputTokens = result.promptTokens.length;
          const outputTokens = smp.tokens.length;
          const { blocks, stopReason, stopSequence } = anthropicBlocksAndStop(
            smp,
            stopSequences,
          );

          await emitEvents(parser.finish(), inputTokens);

          // Backfill any missing thinking/text suffix into the open block BEFORE closing it.
          const finalThinking = blocks
            .filter((b) => b.type === "thinking")
            .map((b) => b.thinking ?? "")
            .join("");
          const remThinking = missingSuffix(finalThinking, emittedThinking);
          if (remThinking) {
            await emitEvents(
              [{ kind: "reasoning", text: remThinking }],
              inputTokens,
            );
          }

          const finalText = blocks
            .filter((b) => b.type === "text")
            .map((b) => b.text ?? "")
            .join("");
          const remText = missingSuffix(finalText, emittedText);
          if (remText) {
            await emitEvents([{ kind: "content", text: remText }], inputTokens);
          }

          await closeOpenBlock();
          await ensureMessageStart(inputTokens);

          if (emittedCalls.length > 0) {
            await services.trainerEndpoint.reconcileStreamedToolIds(
              auth.workspaceId,
              trainerId,
              sessionId,
              0,
              emittedCalls,
            );
          }

          if (!emittedAnyBlock) {
            await emitBlocks(blocks);
          } else {
            const remainingTools = blocks
              .filter((b) => b.type === "tool_use")
              .slice(emittedCalls.length);
            if (remainingTools.length > 0) {
              await emitBlocks(remainingTools);
            }
          }

          await sse.writeSSE({
            event: "message_delta",
            data: JSON.stringify({
              type: "message_delta",
              delta: {
                stop_reason: stopReason,
                stop_sequence: stopSequence,
              },
              usage: {
                input_tokens: inputTokens,
                output_tokens: outputTokens,
              },
            }),
          });
          await sse.writeSSE({
            event: "message_stop",
            data: JSON.stringify({ type: "message_stop" }),
          });
        } catch (error) {
          const mapped = mapServiceError(error, { anthropic: true });
          await sse.writeSSE({
            event: "error",
            data: JSON.stringify({
              type: "error",
              error: {
                type: mapped.errorType,
                message: mapped.message,
              },
            }),
          });
        } finally {
          c.req.raw.signal.removeEventListener("abort", stopFn);
          holdRelease();
        }
      });
      sseRes.headers.set("Cache-Control", "no-store");

      return sseRes;
    } catch (error) {
      if (release) release();

      return anthropicErrorResponse(
        mapServiceError(error, { anthropic: true }),
      );
    }
  };

  app.get("/v1/trainers/:id/openai/v1/models", (c) => handleOpenAIModels(c));
  app.get("/v1/trainers/:id/snapshots/:seq/openai/v1/models", (c) =>
    handleOpenAIModels(c, c.req.param("seq")),
  );
  app.post("/v1/trainers/:id/openai/v1/chat/completions", (c) =>
    handleOpenAIChat(c),
  );
  app.post("/v1/trainers/:id/snapshots/:seq/openai/v1/chat/completions", (c) =>
    handleOpenAIChat(c, c.req.param("seq")),
  );
  app.post("/v1/trainers/:id/anthropic/v1/messages", (c) =>
    handleAnthropicMessages(c),
  );
  app.post("/v1/trainers/:id/snapshots/:seq/anthropic/v1/messages", (c) =>
    handleAnthropicMessages(c, c.req.param("seq")),
  );
};
