import { createHash, randomBytes, randomUUID } from "node:crypto";
import { z } from "zod";

import type { AuthPrincipal, TrainerEndpointTokenClaim } from "../adapters.js";
import {
  MemoryCacheBackend,
  ReadThroughCache,
  type CacheBackend,
} from "../cache/index.js";
import { addSeconds } from "../clock.js";
import type {
  CreateTrainerEndpointTokenRequest,
  MediaItem,
  ReasoningEffort,
  Tensor,
  Trainer,
  TrainerEndpointTokenResponse,
  TrainerOp,
  TrainerSessionSegment,
  TrainerSessionTrajectory,
} from "../contracts.js";
import type { AppDependencies } from "../deps.js";
import { ApiError, conflict, notFound } from "../errors.js";
import {
  DEFAULT_OP_STREAM_READ_COUNT,
  type StreamChunk,
} from "./op-stream-bus.js";
import {
  generateToolCallId,
  parseCompletionText,
  type ParsedToolCall,
} from "./trainer-endpoint-parser.js";
import type { TrainerService } from "./trainers.js";

const ENDPOINT_TOKEN_PREFIX = "grad_ep_";
const SESSION_CACHE_TTL_MS = 24 * 60 * 60 * 1_000;
const MAX_SESSION_HEADS = 32;
const MAX_SESSIONS_PER_TRAINER = 1_024;
const OP_POLL_WAIT_S = 20;
const OP_STREAM_POLL_MS = 2_000;
const OP_STREAM_TERMINAL_DRAIN_MS = 300;
const MAX_SEQ_RETRIES = 6;

const SECRET_RE = /(Bearer\s+)[^\s"']+|(grad_[A-Za-z0-9_-]{8,})/gi;
const URL_RE = /https?:\/\/[^\s"'<>)]+/gi;

export const sanitizeEndpointError = (message: string): string =>
  message
    .replace(SECRET_RE, (_, bearer?: string) =>
      bearer ? `${bearer}[REDACTED]` : "[REDACTED]",
    )
    .replace(URL_RE, "[upstream]");

export class EndpointHttpError extends Error {
  constructor(
    readonly status: number,
    message: string,
    readonly errorType = "invalid_request_error",
    readonly code = errorType,
  ) {
    super(message);
  }
}

const OP_ERROR_MAP: Record<string, readonly [number, string]> = {
  invalid_continuation: [422, "invalid_request_error"],
  invalid_datum: [422, "invalid_request_error"],
  datum_too_long: [422, "invalid_request_error"],
  snapshot_released: [409, "conflict_error"],
  snapshot_not_found: [404, "not_found_error"],
  deadline_exceeded: [504, "timeout_error"],
  sample_queue_full: [429, "rate_limit_error"],
  budget_exceeded: [402, "billing_error"],
};

export const mapServiceError = (
  error: unknown,
  options: { anthropic?: boolean | undefined } = {},
): EndpointHttpError => {
  if (error instanceof EndpointHttpError) return error;
  if (error instanceof ApiError) {
    const msg = sanitizeEndpointError(error.detail || error.message);
    if (error.status === 429 && options.anthropic) {
      return new EndpointHttpError(
        529,
        msg,
        "overloaded_error",
        error.code || "overloaded",
      );
    }
    if (error.status === 503 && options.anthropic) {
      return new EndpointHttpError(
        529,
        msg,
        "overloaded_error",
        error.code || "overloaded",
      );
    }
    const etype =
      error.status === 401
        ? "authentication_error"
        : error.status === 403
          ? "permission_error"
          : error.status === 404
            ? "not_found_error"
            : error.status === 429
              ? "rate_limit_error"
              : error.status >= 500
                ? "api_error"
                : "invalid_request_error";

    return new EndpointHttpError(error.status, msg, etype, error.code);
  }
  const msg = sanitizeEndpointError(
    error instanceof Error ? error.message : String(error),
  );

  return new EndpointHttpError(
    500,
    msg || "Internal server error.",
    "api_error",
  );
};

const sha256 = (text: string): string =>
  createHash("sha256").update(text).digest("hex");

// -- tensor encoding / decoding -----------------------------------------------

export const encodeInt32Tensor = (values: readonly number[]): Tensor => {
  const buf = Buffer.allocUnsafe(values.length * 4);
  for (let i = 0; i < values.length; i += 1) {
    buf.writeInt32LE(values[i] ?? 0, i * 4);
  }

  return { dtype: "int32", b64: buf.toString("base64") };
};

export const encodeFloat32Tensor = (values: readonly number[]): Tensor => {
  const buf = Buffer.allocUnsafe(values.length * 4);
  for (let i = 0; i < values.length; i += 1) {
    buf.writeFloatLE(values[i] ?? 0, i * 4);
  }

  return { dtype: "float32", b64: buf.toString("base64") };
};

export const decodeInt32Tensor = (t: Tensor): number[] => {
  const buf = Buffer.from(t.b64, "base64");
  const n = Math.floor(buf.length / 4);
  const out = new Array<number>(n);
  for (let i = 0; i < n; i += 1) {
    out[i] = buf.readInt32LE(i * 4);
  }

  return out;
};

export const decodeFloat32Tensor = (t: Tensor): number[] => {
  const buf = Buffer.from(t.b64, "base64");
  const n = Math.floor(buf.length / 4);
  const out = new Array<number>(n);
  for (let i = 0; i < n; i += 1) {
    out[i] = buf.readFloatLE(i * 4);
  }

  return out;
};

// -- message & tool normalization ---------------------------------------------

export type ChatMsg = Record<string, unknown>;

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

export const extractText = (content: unknown): string => {
  if (content === null || content === undefined) return "";
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    const parts: string[] = [];
    for (const item of content) {
      if (typeof item === "string") {
        parts.push(item);
      } else if (isRecord(item)) {
        const t = item.type;
        if (
          (t === undefined ||
            t === null ||
            t === "text" ||
            t === "output_text" ||
            t === "input_text") &&
          typeof item.text === "string"
        ) {
          parts.push(item.text);
        } else if (
          typeof item.content === "string" &&
          item.text === undefined
        ) {
          parts.push(item.content);
        }
      }
    }

    return parts.join("");
  }

  return String(content);
};

const hasMediaParts = (content: unknown): boolean =>
  Array.isArray(content) &&
  content.some(
    (item) =>
      isRecord(item) &&
      (item.type === "image_url" || item.type === "input_audio"),
  );

export const normalizeToolCall = (
  raw: Record<string, unknown>,
  idPrefix: "call_" | "toolu_" = "call_",
): ParsedToolCall => {
  const fn = isRecord(raw.function) ? raw.function : {};
  const rawArgs = fn.arguments;
  const args =
    typeof rawArgs === "string"
      ? rawArgs
      : rawArgs === undefined
        ? "{}"
        : JSON.stringify(rawArgs);
  const rawId = raw.id;

  return {
    id:
      typeof rawId === "string" && rawId ? rawId : generateToolCallId(idPrefix),
    type: "function",
    function: {
      name: typeof fn.name === "string" ? fn.name : "",
      arguments: args,
    },
  };
};

export const normalizeOpenAIMessage = (raw: unknown): ChatMsg => {
  if (!isRecord(raw)) {
    throw new EndpointHttpError(
      400,
      "Each entry in 'messages' must be an object.",
    );
  }
  const rawRole = raw.role;
  if (typeof rawRole !== "string" || !rawRole) {
    throw new EndpointHttpError(
      400,
      "Each message must include a non-empty string 'role'.",
    );
  }
  const role = rawRole === "developer" ? "system" : rawRole;
  const rawContent = raw.content;
  const content: unknown = hasMediaParts(rawContent)
    ? structuredClone(rawContent)
    : extractText(rawContent);
  const msg: ChatMsg = { role, content };
  if (raw.name !== undefined && raw.name !== null) {
    msg.name = String(raw.name);
  }
  if (raw.tool_call_id !== undefined && raw.tool_call_id !== null) {
    msg.tool_call_id = String(raw.tool_call_id);
  }
  if (raw.is_error === true) {
    msg.is_error = true;
  }
  if (raw.reasoning_content !== undefined && raw.reasoning_content !== null) {
    msg.reasoning_content = String(raw.reasoning_content);
  }
  if (Array.isArray(raw.tool_calls) && raw.tool_calls.length > 0) {
    const calls = raw.tool_calls
      .filter(isRecord)
      .map((tc) => normalizeToolCall(tc, "call_"));
    if (calls.length > 0) msg.tool_calls = calls;
  }

  return msg;
};

export const normalizeOpenAITools = (
  rawTools: unknown,
): Record<string, unknown>[] | null => {
  if (rawTools === undefined || rawTools === null) return null;
  if (!Array.isArray(rawTools)) {
    throw new EndpointHttpError(
      400,
      "'tools' must be a list of tool definitions.",
    );
  }
  if (rawTools.length === 0) return null;
  const out: Record<string, unknown>[] = [];
  for (const item of rawTools) {
    if (!isRecord(item)) {
      throw new EndpointHttpError(
        400,
        "Each entry in 'tools' must be an object.",
      );
    }
    out.push(structuredClone(item));
  }

  return out;
};

const anthropicSystemText = (system: unknown): string => {
  if (system === undefined || system === null) return "";
  if (typeof system === "string") return system;
  if (Array.isArray(system)) {
    const parts: string[] = [];
    for (const block of system) {
      if (typeof block === "string") {
        parts.push(block);
      } else if (
        isRecord(block) &&
        (block.type === undefined ||
          block.type === null ||
          block.type === "text") &&
        typeof block.text === "string"
      ) {
        parts.push(block.text);
      }
    }

    return parts.join("\n");
  }
  throw new EndpointHttpError(
    400,
    "'system' must be a string or a list of text blocks.",
  );
};

export const anthropicToOpenAIMessages = (
  body: Record<string, unknown>,
): ChatMsg[] => {
  const messages: ChatMsg[] = [];
  const sysText = anthropicSystemText(body.system);
  if (sysText) {
    messages.push({ role: "system", content: sysText });
  }
  const rawMessages = body.messages;
  if (!Array.isArray(rawMessages) || rawMessages.length === 0) {
    throw new EndpointHttpError(400, "'messages' must be a non-empty list.");
  }
  for (const item of rawMessages) {
    if (!isRecord(item)) {
      throw new EndpointHttpError(
        400,
        "Each entry in 'messages' must be an object.",
      );
    }
    const role = item.role;
    const content = item.content;
    if (role !== "user" && role !== "assistant") {
      throw new EndpointHttpError(
        400,
        `Unsupported Anthropic message role '${String(role)}'; expected 'user' or 'assistant'.`,
      );
    }
    if (typeof content === "string") {
      messages.push({ role, content });
      continue;
    }
    if (!Array.isArray(content)) {
      throw new EndpointHttpError(
        400,
        "Message 'content' must be a string or a list of content blocks.",
      );
    }
    if (role === "user") {
      const beforeLen = messages.length;
      const userParts: Record<string, unknown>[] = [];
      let hasMedia = false;

      const flushUserParts = () => {
        if (userParts.length === 0) return;
        if (hasMedia) {
          messages.push({ role: "user", content: [...userParts] });
        } else {
          messages.push({
            role: "user",
            content: userParts.map((p) => String(p.text ?? "")).join(""),
          });
        }
        userParts.length = 0;
        hasMedia = false;
      };

      for (const block of content) {
        if (typeof block === "string") {
          userParts.push({ type: "text", text: block });
          continue;
        }
        if (!isRecord(block)) {
          throw new EndpointHttpError(
            400,
            "Each content block must be an object.",
          );
        }
        const btype = block.type;
        if (btype === "tool_result") {
          flushUserParts();
          const toolUseId = block.tool_use_id;
          if (typeof toolUseId !== "string" || !toolUseId) {
            throw new EndpointHttpError(
              400,
              "'tool_result' block requires a non-empty 'tool_use_id'.",
            );
          }
          let resText = extractText(block.content);
          const isErr = block.is_error === true;
          if (isErr) {
            resText = resText ? `[error] ${resText}` : "[error]";
          }
          const toolMsg: ChatMsg = {
            role: "tool",
            tool_call_id: toolUseId,
            content: resText,
          };
          if (isErr) toolMsg.is_error = true;
          messages.push(toolMsg);
        } else if (btype === "image") {
          const source = block.source;
          if (!isRecord(source)) {
            throw new EndpointHttpError(
              400,
              "'image' block requires a 'source' object.",
            );
          }
          if (source.type === "base64") {
            const mediaType =
              typeof source.media_type === "string" && source.media_type
                ? source.media_type
                : "image/png";
            if (typeof source.data !== "string" || !source.data) {
              throw new EndpointHttpError(
                400,
                "Anthropic base64 'image' block requires non-empty 'data'.",
              );
            }
            userParts.push({
              type: "image_url",
              image_url: { url: `data:${mediaType};base64,${source.data}` },
            });
            hasMedia = true;
          } else if (source.type === "url") {
            if (typeof source.url !== "string" || !source.url) {
              throw new EndpointHttpError(
                400,
                "Anthropic url 'image' block requires non-empty 'url'.",
              );
            }
            userParts.push({
              type: "image_url",
              image_url: { url: source.url },
            });
            hasMedia = true;
          } else {
            throw new EndpointHttpError(
              400,
              `Unsupported Anthropic image source type '${String(source.type)}'; expected 'base64' or 'url'.`,
            );
          }
        } else if (btype === "text") {
          userParts.push({ type: "text", text: String(block.text ?? "") });
        } else if (typeof block.text === "string") {
          userParts.push({ type: "text", text: block.text });
        }
      }
      flushUserParts();
      if (messages.length === beforeLen) {
        messages.push({ role: "user", content: "" });
      }
    } else {
      const thinkingParts: string[] = [];
      const textParts: string[] = [];
      const toolCalls: ParsedToolCall[] = [];
      for (const block of content) {
        if (typeof block === "string") {
          textParts.push(block);
          continue;
        }
        if (!isRecord(block)) {
          throw new EndpointHttpError(
            400,
            "Each content block must be an object.",
          );
        }
        const btype = block.type;
        if (btype === "thinking") {
          thinkingParts.push(String(block.thinking ?? ""));
        } else if (btype === "text") {
          textParts.push(String(block.text ?? ""));
        } else if (btype === "tool_use") {
          const name = block.name;
          if (typeof name !== "string" || !name) {
            throw new EndpointHttpError(
              400,
              "'tool_use' block requires a non-empty 'name'.",
            );
          }
          const inputObj = isRecord(block.input) ? block.input : {};
          const rawId = block.id;
          toolCalls.push({
            id:
              typeof rawId === "string" && rawId
                ? rawId
                : generateToolCallId("toolu_"),
            type: "function",
            function: { name, arguments: JSON.stringify(inputObj) },
          });
        }
      }
      const msg: ChatMsg = { role: "assistant", content: textParts.join("") };
      if (thinkingParts.length > 0) {
        msg.reasoning_content = thinkingParts.join("\n");
      }
      if (toolCalls.length > 0) {
        msg.tool_calls = toolCalls;
      }
      messages.push(msg);
    }
  }

  return messages;
};

export const anthropicToOpenAITools = (
  rawTools: unknown,
): Record<string, unknown>[] | null => {
  if (rawTools === undefined || rawTools === null) return null;
  if (!Array.isArray(rawTools)) {
    throw new EndpointHttpError(
      400,
      "'tools' must be a list of tool definitions.",
    );
  }
  if (rawTools.length === 0) return null;
  const out: Record<string, unknown>[] = [];
  for (const item of rawTools) {
    if (!isRecord(item)) {
      throw new EndpointHttpError(
        400,
        "Each entry in 'tools' must be an object.",
      );
    }
    if (item.type === "function" && isRecord(item.function)) {
      out.push(structuredClone(item));
      continue;
    }
    const name = item.name;
    if (typeof name !== "string" || !name) {
      throw new EndpointHttpError(
        400,
        "Each Anthropic tool definition requires a non-empty 'name'.",
      );
    }
    const schema = isRecord(item.input_schema)
      ? structuredClone(item.input_schema)
      : { type: "object", properties: {} };
    out.push({
      type: "function",
      function: {
        name,
        description:
          typeof item.description === "string" ? item.description : "",
        parameters: schema,
      },
    });
  }

  return out;
};

export const parseToolInputObject = (
  rawArgs: unknown,
): Record<string, unknown> => {
  if (isRecord(rawArgs)) return { ...rawArgs };
  if (typeof rawArgs === "string") {
    const stripped = rawArgs.trim();
    if (!stripped) return {};
    try {
      const parsed: unknown = JSON.parse(stripped);
      if (isRecord(parsed)) return parsed;

      return { _value: parsed };
    } catch {
      return { _raw: rawArgs };
    }
  }

  return {};
};

// -- canonical prefix matching ------------------------------------------------

const deepEqual = (a: unknown, b: unknown): boolean => {
  if (Object.is(a, b)) return true;
  if (typeof a !== typeof b || a === null || b === null) return false;
  if (Array.isArray(a) || Array.isArray(b)) {
    if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) {
      return false;
    }
    for (let i = 0; i < a.length; i += 1) {
      if (!deepEqual(a[i], b[i])) return false;
    }

    return true;
  }
  if (isRecord(a) && isRecord(b)) {
    const ka = Object.keys(a);
    const kb = Object.keys(b);
    if (ka.length !== kb.length) return false;
    for (const k of ka) {
      if (!Object.hasOwn(b, k) || !deepEqual(a[k], b[k])) return false;
    }

    return true;
  }

  return false;
};

interface CanonicalCall {
  id: string;
  name: string;
  arguments: unknown;
}

const canonicalToolCalls = (rawCalls: unknown): CanonicalCall[] => {
  if (!Array.isArray(rawCalls)) return [];
  const out: CanonicalCall[] = [];
  for (const raw of rawCalls) {
    if (!isRecord(raw)) continue;
    const fn = isRecord(raw.function) ? raw.function : {};
    const args = fn.arguments ?? "{}";
    let parsed: unknown = args;
    if (typeof args === "string") {
      const stripped = args.trim();
      if (!stripped) {
        parsed = {};
      } else {
        try {
          parsed = JSON.parse(stripped);
        } catch {
          parsed = args;
        }
      }
    }
    out.push({
      id: typeof raw.id === "string" ? raw.id : "",
      name: typeof fn.name === "string" ? fn.name : "",
      arguments: parsed,
    });
  }

  return out;
};

const toolArgsMatch = (prevArgs: unknown, incomingArgs: unknown): boolean => {
  if (deepEqual(prevArgs, incomingArgs)) return true;
  if (
    typeof prevArgs === "string" &&
    isRecord(incomingArgs) &&
    deepEqual(incomingArgs, { _raw: prevArgs })
  ) {
    return true;
  }
  if (
    !isRecord(prevArgs) &&
    isRecord(incomingArgs) &&
    deepEqual(incomingArgs, { _value: prevArgs })
  ) {
    return true;
  }

  return false;
};

const messagesExtend = (
  prev: readonly ChatMsg[],
  incoming: readonly ChatMsg[],
): boolean => {
  if (prev.length === 0 || incoming.length <= prev.length) return false;
  for (let idx = 0; idx < prev.length; idx += 1) {
    const p = prev[idx];
    const i = incoming[idx];
    if (!p || !i) return false;
    if (String(p.role ?? "") !== String(i.role ?? "")) return false;
    const pContent = hasMediaParts(p.content)
      ? p.content
      : extractText(p.content);
    const iContent = hasMediaParts(i.content)
      ? i.content
      : extractText(i.content);
    if (!deepEqual(pContent, iContent)) return false;
    if ((p.name ?? null) !== (i.name ?? null)) return false;
    if ((p.tool_call_id ?? null) !== (i.tool_call_id ?? null)) return false;
    if (Boolean(p.is_error) !== Boolean(i.is_error)) return false;

    const pCalls = canonicalToolCalls(p.tool_calls);
    const iCalls = canonicalToolCalls(i.tool_calls);
    if (pCalls.length !== iCalls.length) return false;
    for (let c = 0; c < pCalls.length; c += 1) {
      const pc = pCalls[c];
      const ic = iCalls[c];
      if (!pc || !ic || pc.id !== ic.id || pc.name !== ic.name) return false;
      if (!toolArgsMatch(pc.arguments, ic.arguments)) return false;
    }

    const pReason = String(p.reasoning_content ?? "");
    const iReason = String(i.reasoning_content ?? "");
    if (iReason && pReason !== iReason) return false;
  }

  return true;
};

// -- session trajectory data structures ---------------------------------------

interface InternalSegment {
  tokens: number[];
  weights: number[];
  sampling_logprobs: number[];
  turn_ids: number[];
  media: MediaItem[];
}

interface InternalTrajectory {
  rollout_id: string;
  session_id: string;
  messages: ChatMsg[];
  tools: Record<string, unknown>[] | null;
  segments: InternalSegment[];
  turns: number;
  finish_reason: string;
  policy: Record<string, unknown>;
  sampling: Record<string, unknown>;
  usage: {
    prompt_tokens: number;
    completion_tokens: number;
    cost_usd: number;
  };
  metrics: Record<string, number>;
}

interface BranchHead {
  trajIndex: number;
  lastMessages: ChatMsg[];
  lastTools: Record<string, unknown>[] | null;
  continuable: boolean;
}

interface SessionState {
  sessionId: string;
  trajectories: InternalTrajectory[];
  heads: BranchHead[];
}

export interface NormalizedSample {
  tokens: number[];
  logprobs: number[];
  text: string;
  finishReason: string;
  parsed: boolean;
  message: ChatMsg;
}

export interface SampleTurnInput {
  workspaceId: string;
  trainerId: string;
  snapshotSeq: number | null;
  sessionId: string;
  explicitSession: boolean;
  messages: ChatMsg[];
  tools: Record<string, unknown>[] | null;
  maxTokens: number;
  numSamples: number;
  temperature: number;
  topP: number;
  topK: number | null;
  stop: string[] | null;
  seed: number | null;
  thinking: "auto" | "on" | "off";
  preserveThinking: boolean;
  reasoningEffort?: ReasoningEffort | undefined;
  idPrefix: "call_" | "toolu_";
  stopSequences?: readonly string[] | undefined;
  stream: boolean;
  onDelta?: ((chunk: StreamChunk) => void | Promise<void>) | undefined;
  signal?: AbortSignal | undefined;
}

export interface SampleTurnResult {
  trainer: Trainer;
  promptTokens: number[];
  samples: NormalizedSample[];
}

const appendPromptTokens = (
  seg: InternalSegment,
  tokens: readonly number[],
) => {
  for (const tok of tokens) {
    seg.tokens.push(tok);
    seg.weights.push(0);
    seg.sampling_logprobs.push(0);
    seg.turn_ids.push(-1);
  }
};

const appendSampledTokens = (
  seg: InternalSegment,
  tokens: readonly number[],
  logprobs: readonly number[],
  turnIdx: number,
) => {
  for (let i = 0; i < tokens.length; i += 1) {
    seg.tokens.push(tokens[i] ?? 0);
    seg.weights.push(1);
    seg.sampling_logprobs.push(logprobs[i] ?? 0);
    seg.turn_ids.push(turnIdx);
  }
};

const toWireTrajectory = (t: InternalTrajectory): TrainerSessionTrajectory => ({
  rollout_id: t.rollout_id,
  session_id: t.session_id,
  messages: structuredClone(t.messages),
  tools: t.tools ? structuredClone(t.tools) : null,
  segments: t.segments.map(
    (seg): TrainerSessionSegment => ({
      tokens: encodeInt32Tensor(seg.tokens),
      weights: encodeFloat32Tensor(seg.weights),
      sampling_logprobs: encodeFloat32Tensor(seg.sampling_logprobs),
      turn_ids: encodeInt32Tensor(seg.turn_ids),
      ...(seg.media.length > 0 ? { media: seg.media } : {}),
    }),
  ),
  turns: t.turns,
  finish_reason: t.finish_reason,
  policy: { ...t.policy },
  sampling: { ...t.sampling },
  usage: { ...t.usage },
  metrics: { ...t.metrics },
});

const startsInThinkFor = (
  templateRevision: string | null | undefined,
  thinking: "auto" | "on" | "off",
): boolean => {
  if (thinking === "off") return false;
  if (!templateRevision) return false;

  return (
    templateRevision.startsWith("qwen3.5@") ||
    templateRevision.startsWith("qwen3.6@") ||
    templateRevision.startsWith("qwen3.8@")
  );
};

const CachedTokenSchema = z.object({
  workspaceId: z.string().min(1),
  trainerId: z.string().min(1),
  snapshotSeq: z.number().int().min(1).nullable(),
  thinking: z.enum(["auto", "on", "off"]),
  preserveThinking: z.boolean(),
  reasoningEffort: z.enum(["low", "medium", "xhigh"]).optional(),
  expiresAt: z.string().min(1),
});
type CachedToken = z.infer<typeof CachedTokenSchema>;

const CachedSessionIndexSchema = z.array(z.string());

interface WireSampleEntry {
  tokens: Tensor;
  logprobs: Tensor;
  text: string;
  finish_reason: string;
  message?: ChatMsg | undefined;
  parsed?: boolean | undefined;
}

interface WireSampleGroup {
  prompt_tokens: Tensor;
  reset?: boolean | undefined;
  samples: WireSampleEntry[];
}

export interface TrainerEndpointService {
  mintToken(
    workspaceId: string,
    trainerId: string,
    body: CreateTrainerEndpointTokenRequest,
    origin: string,
  ): Promise<TrainerEndpointTokenResponse>;
  authenticateToken(rawToken: string): Promise<AuthPrincipal | null>;
  getTrainerInfo(workspaceId: string, trainerId: string): Promise<Trainer>;
  startsInThink(trainer: Trainer, thinking: "auto" | "on" | "off"): boolean;
  sampleTurn(input: SampleTurnInput): Promise<SampleTurnResult>;
  reconcileStreamedToolIds(
    workspaceId: string,
    trainerId: string,
    sessionId: string,
    sampleIdx: number,
    streamedCalls: readonly ParsedToolCall[],
  ): Promise<void>;
  listTrajectories(
    workspaceId: string,
    trainerId: string,
    sessionId?: string | undefined,
  ): Promise<TrainerSessionTrajectory[]>;
  clearSessions(
    workspaceId: string,
    trainerId: string,
    sessionId?: string | undefined,
  ): Promise<{ cleared: number }>;
}

export const createTrainerEndpointService = (
  deps: AppDependencies,
  {
    trainers,
    cacheBackend,
  }: {
    trainers: TrainerService;
    cacheBackend?: CacheBackend | undefined;
  },
): TrainerEndpointService => {
  const { store, storage, clock } = deps;
  const backend = cacheBackend ?? new MemoryCacheBackend({ clock });

  const tokenCache = new ReadThroughCache<CachedToken>({
    namespace: "trainer-endpoint-token",
    backend,
    clock,
    ttlMs: 3600_000,
    validate: (raw) => {
      const parsed = CachedTokenSchema.safeParse(raw);

      return parsed.success ? parsed.data : undefined;
    },
  });

  const sessionIndexCache = new ReadThroughCache<string[]>({
    namespace: "trainer-endpoint-sessions-idx",
    backend,
    clock,
    ttlMs: SESSION_CACHE_TTL_MS,
    validate: (raw) => {
      const parsed = CachedSessionIndexSchema.safeParse(raw);

      return parsed.success ? parsed.data : undefined;
    },
  });

  const sessionStateCache = new ReadThroughCache<SessionState>({
    namespace: "trainer-endpoint-session",
    backend,
    clock,
    ttlMs: SESSION_CACHE_TTL_MS,
    validate: (raw) =>
      isRecord(raw) &&
      typeof raw.sessionId === "string" &&
      Array.isArray(raw.trajectories) &&
      Array.isArray(raw.heads)
        ? (raw as unknown as SessionState)
        : undefined,
  });

  const localSessions = new Map<string, SessionState>();
  const localIndex = new Map<string, Set<string>>();
  const sessionLocks = new Map<string, Promise<void>>();

  const sessionKey = (
    workspaceId: string,
    trainerId: string,
    sessionId: string,
  ): string => `${workspaceId}:${trainerId}:${sessionId}`;

  const indexKey = (workspaceId: string, trainerId: string): string =>
    `${workspaceId}:${trainerId}`;

  const withSessionLock = async <T>(
    key: string,
    fn: () => Promise<T>,
  ): Promise<T> => {
    const prev = sessionLocks.get(key) ?? Promise.resolve();
    let release!: () => void;
    const next = new Promise<void>((resolve) => {
      release = resolve;
    });
    const tail = prev.then(() => next);
    sessionLocks.set(key, tail);
    await prev;
    try {
      return await fn();
    } finally {
      release();
      if (sessionLocks.get(key) === tail) {
        sessionLocks.delete(key);
      }
    }
  };

  const loadSession = async (
    workspaceId: string,
    trainerId: string,
    sessionId: string,
  ): Promise<SessionState> => {
    const key = sessionKey(workspaceId, trainerId, sessionId);
    const local = localSessions.get(key);
    if (local) return local;
    const cached = await sessionStateCache.getOrNull(key);
    const state: SessionState = cached ?? {
      sessionId,
      trajectories: [],
      heads: [],
    };
    localSessions.set(key, state);

    return state;
  };

  const saveSession = async (
    workspaceId: string,
    trainerId: string,
    state: SessionState,
  ): Promise<void> => {
    const key = sessionKey(workspaceId, trainerId, state.sessionId);
    localSessions.set(key, state);
    await sessionStateCache.set(key, state, SESSION_CACHE_TTL_MS);

    const idxKey = indexKey(workspaceId, trainerId);
    let ids = localIndex.get(idxKey);
    if (!ids) {
      const existing = await sessionIndexCache.getOrNull(idxKey);
      ids = new Set(existing ?? []);
      localIndex.set(idxKey, ids);
    }
    if (!ids.has(state.sessionId)) {
      if (ids.size >= MAX_SESSIONS_PER_TRAINER) {
        const oldest = ids.values().next().value;
        if (oldest !== undefined) {
          ids.delete(oldest);
          const oldKey = sessionKey(workspaceId, trainerId, oldest);
          localSessions.delete(oldKey);
          await sessionStateCache.invalidate(oldKey);
        }
      }
      ids.add(state.sessionId);
      await sessionIndexCache.set(idxKey, [...ids], SESSION_CACHE_TTL_MS);
    }
  };

  const resolveSampleResultPayload = async (
    workspaceId: string,
    trainerId: string,
    op: TrainerOp,
  ): Promise<WireSampleGroup[]> => {
    let rawResult: Record<string, unknown> | undefined = op.result as
      | Record<string, unknown>
      | undefined;
    if (!rawResult) {
      const rec = await trainers.getOpRecord(workspaceId, trainerId, op.id);
      if (rec.result) {
        rawResult = rec.result;
      } else if (rec.result_key) {
        const bytes = await storage.get(rec.result_key);
        rawResult = JSON.parse(Buffer.from(bytes).toString("utf8")) as Record<
          string,
          unknown
        >;
      }
    }
    const groups = rawResult?.results;
    if (!Array.isArray(groups) || groups.length === 0) {
      throw new EndpointHttpError(
        502,
        "Trainer sample returned no results.",
        "api_error",
        "invalid_result",
      );
    }

    return groups as WireSampleGroup[];
  };

  const submitSampleOp = async (
    workspaceId: string,
    trainerId: string,
    snapshotSeq: number | null,
    sampleBody: Record<string, unknown>,
  ): Promise<TrainerOp> => {
    if (snapshotSeq !== null) {
      const reqBody = {
        ...sampleBody,
        request_key: `ep_${randomUUID()}`,
        deadline_s: 900,
      };
      const raw = JSON.stringify(reqBody);
      const { op } = await trainers.submitSample(
        workspaceId,
        trainerId,
        snapshotSeq,
        reqBody,
        raw,
      );

      return op;
    }

    for (let attempt = 0; attempt < MAX_SEQ_RETRIES; attempt += 1) {
      const current = await trainers.get(workspaceId, trainerId);
      const reqBody = {
        seq: current.next_seq,
        ...sampleBody,
      };
      const raw = JSON.stringify(reqBody);
      try {
        const { op } = await trainers.submit(
          workspaceId,
          trainerId,
          "sample",
          reqBody,
          raw,
        );

        return op;
      } catch (error) {
        if (
          error instanceof ApiError &&
          error.code === "seq_conflict" &&
          attempt + 1 < MAX_SEQ_RETRIES
        ) {
          continue;
        }
        throw error;
      }
    }
    throw conflict(
      "seq_conflict",
      "Could not acquire next trainer op seq after retries.",
    );
  };

  const awaitSampleOp = async (
    workspaceId: string,
    trainerId: string,
    opId: string,
    stream: boolean,
    onDelta: ((chunk: StreamChunk) => void | Promise<void>) | undefined,
    signal: AbortSignal | undefined,
  ): Promise<TrainerOp> => {
    if (!stream || !onDelta) {
      while (!signal?.aborted) {
        const op = await trainers.getOp(
          workspaceId,
          trainerId,
          opId,
          OP_POLL_WAIT_S,
          signal,
        );
        if (op.status === "done" || op.status === "failed") {
          return op;
        }
      }
      throw new EndpointHttpError(499, "Client disconnected.", "cancelled");
    }

    let cursor = "0-0";
    let sawEof = false;
    let terminalDrainDeadline: number | null = null;
    while (!signal?.aborted) {
      const pollTimeoutMs =
        terminalDrainDeadline !== null
          ? Math.max(0, terminalDrainDeadline - Date.now())
          : OP_STREAM_POLL_MS;
      const step = await trainers.pollOpStream(
        workspaceId,
        trainerId,
        opId,
        cursor,
        pollTimeoutMs,
        signal,
      );
      for (const entry of step.entries) {
        if (signal?.aborted) {
          throw new EndpointHttpError(499, "Client disconnected.", "cancelled");
        }
        cursor = entry.id;
        if (entry.chunk.eof) {
          sawEof = true;
          continue;
        }
        await onDelta(entry.chunk);
      }
      if (step.terminal && step.op) {
        if (step.entries.length >= DEFAULT_OP_STREAM_READ_COUNT) {
          continue;
        }
        if (!sawEof && !step.busError) {
          if (terminalDrainDeadline === null) {
            terminalDrainDeadline = Date.now() + OP_STREAM_TERMINAL_DRAIN_MS;
          }
          if (step.entries.length > 0) {
            continue;
          }
        }

        return step.op;
      }
    }
    throw new EndpointHttpError(499, "Client disconnected.", "cancelled");
  };

  const normalizeSampleEntry = (
    entry: WireSampleEntry,
    startInThink: boolean,
    idPrefix: "call_" | "toolu_",
    stopSequences?: readonly string[] | undefined,
  ): NormalizedSample => {
    const tokens = decodeInt32Tensor(entry.tokens);
    const logprobs = decodeFloat32Tensor(entry.logprobs);
    const finishReason = entry.finish_reason || "stop";
    const parsed = entry.parsed !== false;

    let msg: ChatMsg;
    if (parsed && isRecord(entry.message)) {
      let content = extractText(entry.message.content);
      if (stopSequences && stopSequences.length > 0) {
        for (const seq of stopSequences) {
          if (seq && content.endsWith(seq)) {
            content = content.slice(0, -seq.length);
            break;
          }
        }
      }
      msg = { role: "assistant", content };
      if (
        typeof entry.message.reasoning_content === "string" &&
        entry.message.reasoning_content
      ) {
        msg.reasoning_content = entry.message.reasoning_content;
      }
      if (
        Array.isArray(entry.message.tool_calls) &&
        entry.message.tool_calls.length > 0
      ) {
        msg.tool_calls = entry.message.tool_calls
          .filter(isRecord)
          .map((tc) => ({
            ...normalizeToolCall(tc, idPrefix),
            id: generateToolCallId(idPrefix),
          }));
      }
    } else {
      // Truncated mid-<think> / mid-<tool_call> or unparsed: run the shared tag parser
      // so raw <think> / <tool_call> markup never leaks into content/text blocks.
      const clean = parseCompletionText(entry.text || "", {
        startInThink,
        idPrefix,
        stopSequences,
      });
      msg = { role: "assistant", content: clean.content };
      if (clean.reasoning) {
        msg.reasoning_content = clean.reasoning;
      }
      if (clean.toolCalls.length > 0) {
        msg.tool_calls = clean.toolCalls;
      }
    }

    return {
      tokens,
      logprobs,
      text: entry.text || "",
      finishReason,
      parsed,
      message: msg,
    };
  };

  const throwOpError = (op: TrainerOp): never => {
    const code = op.error?.code ?? "op_failed";
    const msg = sanitizeEndpointError(op.error?.message ?? "The op failed.");
    const mapped = OP_ERROR_MAP[code];
    if (mapped) {
      throw new EndpointHttpError(mapped[0], msg, mapped[1], code);
    }
    throw new EndpointHttpError(502, msg, "api_error", code);
  };

  return {
    mintToken: async (workspaceId, trainerId, body, origin) => {
      const trainer = await trainers.get(workspaceId, trainerId);
      if (trainer.status === "closed" || trainer.status === "failed") {
        throw conflict(
          trainer.status === "failed" ? "trainer_failed" : "trainer_closed",
          `Trainer '${trainer.id}' is ${trainer.status}; cannot mint an endpoint token.`,
        );
      }
      let snapshotSeq: number | null = null;
      if (body.snapshot_seq !== undefined) {
        const snaps = await trainers.listSnapshots(workspaceId, trainerId);
        const snap = snaps.find((s) => s.seq === body.snapshot_seq);
        if (!snap) {
          throw notFound("snapshot", `${trainerId}@${body.snapshot_seq}`);
        }
        if (snap.status === "released") {
          throw conflict(
            "snapshot_released",
            `Snapshot ${body.snapshot_seq} of trainer '${trainerId}' was released.`,
          );
        }
        snapshotSeq = snap.seq;
      }

      const token = `${ENDPOINT_TOKEN_PREFIX}${randomBytes(24).toString("base64url")}`;
      const expiresAt = addSeconds(clock.now(), body.ttl_s).toISOString();
      const record: CachedToken = {
        workspaceId,
        trainerId: trainer.id,
        snapshotSeq,
        thinking: body.thinking,
        preserveThinking: body.preserve_thinking,
        ...(body.reasoning_effort !== undefined
          ? { reasoningEffort: body.reasoning_effort }
          : {}),
        expiresAt,
      };
      await tokenCache.set(sha256(token), record, body.ttl_s * 1_000);

      const base = origin.replace(/\/+$/, "");
      const prefix =
        snapshotSeq !== null
          ? `${base}/v1/trainers/${trainer.id}/snapshots/${snapshotSeq}`
          : `${base}/v1/trainers/${trainer.id}`;

      return {
        token,
        expires_at: expiresAt,
        trainer_id: trainer.id,
        snapshot_seq: snapshotSeq,
        openai_base_url: `${prefix}/openai/v1`,
        anthropic_base_url: `${prefix}/anthropic`,
      };
    },

    authenticateToken: async (rawToken) => {
      if (!rawToken.startsWith(ENDPOINT_TOKEN_PREFIX)) return null;
      const record = await tokenCache.getOrNull(sha256(rawToken));
      if (!record) return null;
      if (Date.parse(record.expiresAt) <= clock.now().getTime()) {
        await tokenCache.invalidate(sha256(rawToken));

        return null;
      }
      const trainer = await store.trainers.get(
        record.workspaceId,
        record.trainerId,
      );
      if (
        !trainer ||
        trainer.status === "completed" ||
        trainer.status === "failed"
      ) {
        return null;
      }
      if (record.snapshotSeq !== null) {
        const snap = await store.trainers.getSnapshot(
          trainer.id,
          record.snapshotSeq,
        );
        if (!snap || snap.status === "released") {
          return null;
        }
      }
      const claim: TrainerEndpointTokenClaim = {
        trainerId: record.trainerId,
        snapshotSeq: record.snapshotSeq,
        thinking: record.thinking,
        preserveThinking: record.preserveThinking,
        reasoningEffort: record.reasoningEffort,
      };

      return {
        kind: "workspace",
        authKind: "api_key",
        workspaceId: record.workspaceId,
        actor: `endpoint-token:${record.trainerId}`,
        scopes: [],
        endpointToken: claim,
      };
    },

    getTrainerInfo: (workspaceId, trainerId) =>
      trainers.get(workspaceId, trainerId),

    startsInThink: (trainer, thinking) =>
      startsInThinkFor(trainer.template_revision, thinking),

    sampleTurn: async (input) => {
      const key = sessionKey(
        input.workspaceId,
        input.trainerId,
        input.sessionId,
      );

      return withSessionLock(key, async () => {
        const trainer = await trainers.get(input.workspaceId, input.trainerId);
        const state = await loadSession(
          input.workspaceId,
          input.trainerId,
          input.sessionId,
        );

        let matched: BranchHead | null = null;
        for (const head of state.heads) {
          if (
            deepEqual(head.lastTools, input.tools) &&
            messagesExtend(head.lastMessages, input.messages)
          ) {
            if (
              !matched ||
              head.lastMessages.length > matched.lastMessages.length
            ) {
              matched = head;
            }
          }
        }

        // Explicit session rewrite/compaction: keep 1 Trajectory per explicit session
        // by reusing the active head and recording a compaction reset segment.
        let compactionHead: BranchHead | null = null;
        if (!matched && input.explicitSession && state.heads.length > 0) {
          compactionHead = state.heads[0] ?? null;
        }

        const freshPrompt: Record<string, unknown> = {
          messages: input.messages,
          thinking: input.thinking,
          ...(input.reasoningEffort !== undefined
            ? { reasoning_effort: input.reasoningEffort }
            : {}),
          ...(input.tools ? { tools: input.tools } : {}),
        };

        const baseSampleBody: Record<string, unknown> = {
          num_samples: input.numSamples,
          max_tokens: input.maxTokens,
          temperature: input.temperature,
          top_p: input.topP,
          ...(input.topK !== null ? { top_k: input.topK } : {}),
          ...(input.stop !== null ? { stop: input.stop } : {}),
          ...(input.seed !== null ? { seed: input.seed } : {}),
          ...(input.stream ? { stream: true } : {}),
        };

        const runOne = async (
          promptObj: Record<string, unknown>,
        ): Promise<TrainerOp> => {
          const submitted = await submitSampleOp(
            input.workspaceId,
            input.trainerId,
            input.snapshotSeq,
            { ...baseSampleBody, prompts: [promptObj] },
          );

          return awaitSampleOp(
            input.workspaceId,
            input.trainerId,
            submitted.id,
            input.stream,
            input.onDelta,
            input.signal,
          );
        };

        let forceTemplateReset = false;
        let finishedOp: TrainerOp;
        if (matched && matched.continuable) {
          const matchedTraj = state.trajectories[matched.trajIndex];
          const lastSeg = matchedTraj?.segments.at(-1);
          if (lastSeg && lastSeg.tokens.length > 0) {
            const contPrompt: Record<string, unknown> = {
              continue: {
                tokens: encodeInt32Tensor(lastSeg.tokens),
                messages: input.messages,
                thinking: input.thinking,
                preserve_thinking: input.preserveThinking,
                ...(input.reasoningEffort !== undefined
                  ? { reasoning_effort: input.reasoningEffort }
                  : {}),
                ...(input.tools ? { tools: input.tools } : {}),
              },
            };
            const contOp = await runOne(contPrompt);
            if (
              contOp.status === "failed" &&
              contOp.error?.code === "invalid_continuation"
            ) {
              forceTemplateReset = true;
              finishedOp = await runOne(freshPrompt);
            } else {
              finishedOp = contOp;
            }
          } else {
            forceTemplateReset = true;
            finishedOp = await runOne(freshPrompt);
          }
        } else {
          if (matched && !matched.continuable) {
            forceTemplateReset = true;
          }
          finishedOp = await runOne(freshPrompt);
        }

        if (finishedOp.status === "failed") {
          throwOpError(finishedOp);
        }

        const groups = await resolveSampleResultPayload(
          input.workspaceId,
          input.trainerId,
          finishedOp,
        );
        const group = groups[0];
        if (
          !group ||
          !Array.isArray(group.samples) ||
          group.samples.length === 0
        ) {
          throw new EndpointHttpError(
            502,
            "Trainer sample returned no samples.",
            "api_error",
            "invalid_result",
          );
        }

        const promptTokens = decodeInt32Tensor(group.prompt_tokens);
        const startInThink = startsInThinkFor(
          trainer.template_revision,
          input.thinking,
        );
        const normalizedSamples = group.samples.map((entry) =>
          normalizeSampleEntry(
            entry,
            startInThink,
            input.idPrefix,
            input.stopSequences,
          ),
        );

        const isCompactionReset = compactionHead !== null;
        const didTemplateReset = Boolean(group.reset) || forceTemplateReset;
        const didReset = isCompactionReset || didTemplateReset;
        const activeHead = matched ?? compactionHead;
        const perSampleCost =
          (finishedOp.usage?.cost_usd ?? 0) /
          Math.max(1, normalizedSamples.length);
        const policyInfo: Record<string, unknown> = {
          label:
            input.snapshotSeq !== null
              ? `${trainer.id}@${input.snapshotSeq}`
              : trainer.id,
          trainer_id: trainer.id,
          model: trainer.model,
          ...(input.snapshotSeq !== null
            ? { snapshot_seq: input.snapshotSeq }
            : {}),
          step: trainer.step,
        };
        const samplingInfo: Record<string, unknown> = {
          temperature: input.temperature,
          top_p: input.topP,
          max_tokens: input.maxTokens,
          ...(input.topK !== null ? { top_k: input.topK } : {}),
        };

        const baseTrajCopy =
          activeHead && normalizedSamples.length > 1
            ? structuredClone(state.trajectories[activeHead.trajIndex]!)
            : null;
        const newHeads: BranchHead[] = [];

        for (let idx = 0; idx < normalizedSamples.length; idx += 1) {
          const smp = normalizedSamples[idx]!;
          let trajIndex: number;
          let traj: InternalTrajectory;
          let seg: InternalSegment | null;

          if (activeHead && idx === 0) {
            trajIndex = activeHead.trajIndex;
            traj = state.trajectories[trajIndex]!;
            seg = traj.segments.at(-1) ?? null;
          } else if (baseTrajCopy) {
            traj = structuredClone(baseTrajCopy);
            traj.rollout_id = `ep_${randomBytes(8).toString("hex")}`;
            trajIndex = state.trajectories.length;
            state.trajectories.push(traj);
            seg = traj.segments.at(-1) ?? null;
          } else {
            traj = {
              rollout_id: `ep_${randomBytes(8).toString("hex")}`,
              session_id: input.sessionId,
              messages: structuredClone(input.messages),
              tools: input.tools ? structuredClone(input.tools) : null,
              segments: [],
              turns: 0,
              finish_reason: "done",
              policy: { ...policyInfo },
              sampling: { ...samplingInfo },
              usage: {
                prompt_tokens: 0,
                completion_tokens: 0,
                cost_usd: 0,
              },
              metrics: {},
            };
            trajIndex = state.trajectories.length;
            state.trajectories.push(traj);
            seg = null;
          }

          if (!smp.parsed) {
            traj.metrics.parse_failures =
              (traj.metrics.parse_failures ?? 0) + 1;
          }
          traj.usage.prompt_tokens += promptTokens.length;
          traj.usage.completion_tokens += smp.tokens.length;
          traj.usage.cost_usd += perSampleCost;

          const turnIdx = traj.turns;
          if (!seg || didReset) {
            if (seg) {
              traj.metrics.resets = (traj.metrics.resets ?? 0) + 1;
              if (isCompactionReset) {
                traj.metrics.compaction_resets =
                  (traj.metrics.compaction_resets ?? 0) + 1;
              } else {
                traj.metrics.template_resets =
                  (traj.metrics.template_resets ?? 0) + 1;
              }
            }
            seg = {
              tokens: [],
              weights: [],
              sampling_logprobs: [],
              turn_ids: [],
              media: [],
            };
            appendPromptTokens(seg, promptTokens);
            traj.segments.push(seg);
          } else {
            appendPromptTokens(seg, promptTokens.slice(seg.tokens.length));
          }
          appendSampledTokens(seg, smp.tokens, smp.logprobs, turnIdx);

          if (input.topP !== 1 && Number(traj.sampling.top_p ?? 1) === 1) {
            traj.sampling.top_p = input.topP;
          }
          if (input.topK !== null && traj.sampling.top_k === undefined) {
            traj.sampling.top_k = input.topK;
          }
          traj.messages = [
            ...structuredClone(input.messages),
            structuredClone(smp.message),
          ];
          traj.turns = turnIdx + 1;
          traj.finish_reason =
            smp.finishReason === "stop" ? "done" : smp.finishReason;
          traj.policy = { ...policyInfo };

          newHeads.push({
            trajIndex,
            lastMessages: structuredClone(traj.messages),
            lastTools: input.tools ? structuredClone(input.tools) : null,
            continuable: smp.finishReason === "stop" && smp.tokens.length > 0,
          });
        }

        const remaining = state.heads.filter((h) => h !== activeHead);
        state.heads = [...newHeads, ...remaining].slice(0, MAX_SESSION_HEADS);
        await saveSession(input.workspaceId, input.trainerId, state);

        return {
          trainer,
          promptTokens,
          samples: normalizedSamples,
        };
      });
    },

    reconcileStreamedToolIds: async (
      workspaceId,
      trainerId,
      sessionId,
      sampleIdx,
      streamedCalls,
    ) => {
      if (streamedCalls.length === 0) return;
      const key = sessionKey(workspaceId, trainerId, sessionId);
      await withSessionLock(key, async () => {
        const state = await loadSession(workspaceId, trainerId, sessionId);
        const head = state.heads[sampleIdx];
        if (!head) return;
        const traj = state.trajectories[head.trajIndex];
        for (const msgs of [head.lastMessages, traj?.messages]) {
          if (!msgs || msgs.length === 0) continue;
          const last = msgs[msgs.length - 1];
          if (!last || !Array.isArray(last.tool_calls)) continue;
          for (let i = 0; i < streamedCalls.length; i += 1) {
            const existing = last.tool_calls[i];
            const streamed = streamedCalls[i];
            if (isRecord(existing) && streamed) {
              existing.id = streamed.id;
            }
          }
        }
        await saveSession(workspaceId, trainerId, state);
      });
    },

    listTrajectories: async (workspaceId, trainerId, sessionId) => {
      await trainers.get(workspaceId, trainerId);
      if (sessionId !== undefined) {
        const state = await loadSession(workspaceId, trainerId, sessionId);

        return state.trajectories.map(toWireTrajectory);
      }
      const idxKey = indexKey(workspaceId, trainerId);
      const cachedIds = await sessionIndexCache.getOrNull(idxKey);
      const ids = new Set<string>([
        ...(localIndex.get(idxKey) ?? []),
        ...(cachedIds ?? []),
      ]);
      const out: TrainerSessionTrajectory[] = [];
      for (const sid of ids) {
        const state = await loadSession(workspaceId, trainerId, sid);
        for (const traj of state.trajectories) {
          out.push(toWireTrajectory(traj));
        }
      }

      return out;
    },

    clearSessions: async (workspaceId, trainerId, sessionId) => {
      await trainers.get(workspaceId, trainerId);
      const idxKey = indexKey(workspaceId, trainerId);
      const cachedIds = await sessionIndexCache.getOrNull(idxKey);
      const ids = new Set<string>([
        ...(localIndex.get(idxKey) ?? []),
        ...(cachedIds ?? []),
      ]);
      if (sessionId !== undefined) {
        const key = sessionKey(workspaceId, trainerId, sessionId);
        const existed =
          ids.delete(sessionId) ||
          localSessions.has(key) ||
          (await sessionStateCache.getOrNull(key)) !== null;
        localSessions.delete(key);
        await sessionStateCache.invalidate(key);
        localIndex.set(idxKey, ids);
        await sessionIndexCache.set(idxKey, [...ids], SESSION_CACHE_TTL_MS);

        return { cleared: existed ? 1 : 0 };
      }

      let cleared = 0;
      for (const sid of ids) {
        const key = sessionKey(workspaceId, trainerId, sid);
        localSessions.delete(key);
        await sessionStateCache.invalidate(key);
        cleared += 1;
      }
      localIndex.delete(idxKey);
      await sessionIndexCache.invalidate(idxKey);

      return { cleared };
    },
  };
};
