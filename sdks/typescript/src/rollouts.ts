import crypto from "node:crypto";
import fs from "node:fs/promises";
import http from "node:http";
import type { AddressInfo } from "node:net";
import path from "node:path";

import type { ChatMessage, DatasetRecord } from "./generated/models.js";
import type { Trajectory } from "./trajectory.js";

const DEFAULT_OPENAI_UPSTREAM = "https://api.openai.com";
const DEFAULT_ANTHROPIC_UPSTREAM = "https://api.anthropic.com";
const DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024;
const TRAJECTORY_SCHEMA = "grad.trajectory/1" as const;

const SECRET_RE =
  /(Bearer\s+)[^\s"',;]+|(x-api-key\s*[:=]\s*)[^\s"',;]+|(api[_-]?key\s*[:=]\s*)[^\s"',;]+|(sk-ant-[A-Za-z0-9_-]{6,})|(sk-[A-Za-z0-9_-]{8,})|(grad_[A-Za-z0-9_-]{8,})/gi;

const HOP_BY_HOP = new Set([
  "connection",
  "keep-alive",
  "proxy-authenticate",
  "proxy-authorization",
  "te",
  "trailer",
  "transfer-encoding",
  "upgrade",
  "host",
  "content-length",
  "accept-encoding",
]);

type ApiKind = "openai_chat" | "openai_responses" | "anthropic_messages";

interface RecordedSessionState {
  messages: ChatMessage[];
  tools?: Array<Record<string, unknown>>;
  model?: string;
  turns: number;
  latencyMs: number;
  inputTokens: number;
  outputTokens: number;
  finishReason?: string;
  promptOverrideHash?: string;
}

export interface RolloutProxyOptions {
  host?: string;
  port?: number;
  openaiUpstream?: string;
  anthropicUpstream?: string;
  gradiatedBaseUrl?: string;
  gradiatedApiKey?: string;
  gradiatedModels?: readonly string[];
  routes?: Record<string, string>;
  systemPrompt?: string;
  promptOverrides?: Record<string, string>;
  maxBodyBytes?: number;
}

export interface StartRolloutOptions {
  taskId?: string;
  sessionId?: string;
  model?: string;
  proxy?: RolloutProxy;
  systemPrompt?: string;
  metadata?: Record<string, unknown>;
}

export interface RolloutFinishInput {
  reward: number;
  scores?: Record<string, number>;
  metrics?: Record<string, number>;
  groupId?: string;
  feedback?: string;
  model?: string;
  messages?: readonly ChatMessage[];
  transcript?: readonly ChatMessage[];
  metadata?: Record<string, unknown>;
  finishReason?: string;
  error?: string;
}

export interface RolloutSession {
  readonly sessionId: string;
  readonly taskId: string | undefined;
  readonly model: string | undefined;
  readonly openaiUrl: string | undefined;
  readonly anthropicUrl: string | undefined;
  readonly trajectory: Trajectory | undefined;
  env: () => Record<string, string>;
  addMessage: (message: ChatMessage) => void;
  finish: (input: RolloutFinishInput) => Trajectory;
  close: () => void;
}

export interface RolloutProxy {
  readonly url: string;
  readonly openaiUrl: string;
  readonly anthropicUrl: string;
  sessionOpenaiUrl: (sessionId: string) => string;
  sessionAnthropicUrl: (sessionId: string) => string;
  session: (options?: Omit<StartRolloutOptions, "proxy">) => RolloutSession;
  setPromptOverride: (sessionId: string, prompt: string) => void;
  clearPromptOverride: (sessionId: string) => void;
  trajectories: (sessionId?: string) => Trajectory[];
  resetTrajectories: (sessionId?: string) => void;
  close: () => Promise<void>;
}

export interface NormalizedScore {
  reward: number;
  scores: Record<string, number>;
  feedback?: string;
}

export interface BraintrustScoreInput {
  score?: number | null;
  name?: string;
  metadata?: Record<string, unknown> | string | null;
}

export interface LangSmithFeedbackInput {
  key?: string;
  score?: number | boolean | null;
  comment?: string | null;
}

export type ByoEvalCallbackResult = Trajectory | RolloutFinishInput | number | void | undefined;

export interface ModelEvalSummary {
  model: string;
  total: number;
  passed: number;
  errors: number;
  passRate: number;
  meanReward: number;
  metricAverages: Record<string, number>;
  p50LatencyMs: number;
  p95LatencyMs: number;
  totalInputTokens: number;
  totalOutputTokens: number;
}

export interface ByoEvalReport {
  models: Record<string, ModelEvalSummary>;
  passRate: number;
  meanReward: number;
  metricAverages: Record<string, number>;
  p50LatencyMs: number;
  p95LatencyMs: number;
  totalInputTokens: number;
  totalOutputTokens: number;
  passThreshold: number;
  trajectories: Trajectory[];
  formatTable: () => string;
  saveJsonl: (filePath: string) => Promise<string>;
}

export interface DatasetPushClient {
  datasets: {
    push: (name: string, records: readonly DatasetRecord[]) => Promise<unknown>;
  };
}

export interface RunByoEvalOptions<TTask> {
  tasks: readonly TTask[];
  fn: (task: TTask, rollout: RolloutSession) => Promise<ByoEvalCallbackResult> | ByoEvalCallbackResult;
  models?: readonly string[];
  proxy?: RolloutProxy;
  systemPrompt?: string;
  passThreshold?: number;
  concurrency?: number;
  timeoutMs?: number;
  retries?: number;
  uploadDataset?: string;
  client?: DatasetPushClient;
}

export interface DpoPairRecord extends DatasetRecord {
  prompt: string | ChatMessage[];
  chosen: ChatMessage[];
  rejected: ChatMessage[];
  groupId: string;
  metadata: Record<string, unknown>;
}

interface InternalProxyHooks {
  readonly readSessionState: (sessionId: string) => RecordedSessionState | undefined;
}

const proxyHooksMap = new WeakMap<RolloutProxy, InternalProxyHooks>();

const redactSecrets = (text: string): string =>
  text.replace(SECRET_RE, (_m, g1?: string, g2?: string, g3?: string) => {
    const prefix = g1 ?? g2 ?? g3;
    return prefix ? `${prefix}[REDACTED]` : "[REDACTED]";
  });

const promptHash = (prompt: string): string => crypto.createHash("sha256").update(prompt, "utf8").digest("hex").slice(0, 16);

const isLoopbackHost = (host: string): boolean => {
  const cleaned = host.trim().replace(/^\[|\]$/g, "").toLowerCase();
  return cleaned === "localhost" || cleaned.endsWith(".localhost") || cleaned === "127.0.0.1" || cleaned === "::1" || cleaned.startsWith("127.");
};

const isValidLoopbackHostHeader = (rawHost: string | undefined): boolean => {
  if (!rawHost) return false;
  const trimmed = rawHost.trim();
  if (!trimmed || /[\s/\\@?#]/.test(trimmed)) return false;
  try {
    const parsed = new URL(`http://${trimmed}`);
    return isLoopbackHost(parsed.hostname);
  } catch {
    return false;
  }
};

const asRecord = (val: unknown): Record<string, unknown> | undefined =>
  val !== null && typeof val === "object" && !Array.isArray(val) ? (val as Record<string, unknown>) : undefined;

const intOrZero = (val: unknown): number => (typeof val === "number" && Number.isFinite(val) && val > 0 ? Math.trunc(val) : 0);

const extractText = (content: unknown): string => {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  const parts: string[] = [];
  for (const item of content) {
    if (typeof item === "string") {
      parts.push(item);
    } else {
      const obj = asRecord(item);
      if (obj && typeof obj.text === "string") parts.push(obj.text);
    }
  }
  return parts.join("");
};

const parseRoutePath = (rawUrl: string): { sessionId: string | undefined; apiPath: string } => {
  const urlPath = new URL(rawUrl, "http://127.0.0.1").pathname;
  if (urlPath.startsWith("/s/")) {
    const rest = urlPath.slice(3);
    const slash = rest.indexOf("/");
    if (slash <= 0) throw new Error("Invalid session-scoped proxy path; expected /s/<session_id>/v1/...");
    const sessionId = decodeURIComponent(rest.slice(0, slash)).trim();
    if (!sessionId || sessionId.includes("/")) throw new Error("Invalid session_id in proxy path.");
    return { sessionId, apiPath: rest.slice(slash) };
  }
  return { sessionId: undefined, apiPath: urlPath };
};

const applyPromptOverride = (
  apiKind: ApiKind,
  body: Record<string, unknown>,
  override: string,
): { body: Record<string, unknown>; hash: string } => {
  const copy = structuredClone(body);
  const hash = promptHash(override);

  if (apiKind === "openai_chat") {
    const rawMsgs = Array.isArray(copy.messages) ? copy.messages : [];
    const next: Array<Record<string, unknown>> = [];
    let replaced = false;
    for (const item of rawMsgs) {
      const msg = asRecord(item);
      if (!msg) continue;
      if (msg.role === "system" || msg.role === "developer") {
        if (!replaced) {
          next.push({ role: "system", content: override });
          replaced = true;
        }
        continue;
      }
      next.push(msg);
    }
    if (!replaced) next.unshift({ role: "system", content: override });
    copy.messages = next;
  } else if (apiKind === "openai_responses") {
    copy.instructions = override;
  } else {
    copy.system = override;
  }

  return { body: copy, hash };
};

const normalizeRole = (role: unknown): ChatMessage["role"] => {
  if (role === "system" || role === "user" || role === "assistant" || role === "tool") return role;
  if (role === "developer") return "system";
  return "user";
};

const normalizeRequestMessages = (
  apiKind: ApiKind,
  body: Record<string, unknown>,
): { messages: ChatMessage[]; tools?: Array<Record<string, unknown>> } => {
  const rawTools = Array.isArray(body.tools) ? body.tools.filter((t): t is Record<string, unknown> => asRecord(t) !== undefined) : undefined;

  if (apiKind === "openai_chat") {
    const rawMsgs = Array.isArray(body.messages) ? body.messages : [];
    const messages: ChatMessage[] = [];
    for (const item of rawMsgs) {
      const m = asRecord(item);
      if (!m) continue;
      const msg: ChatMessage = { role: normalizeRole(m.role), content: extractText(m.content) };
      if (Array.isArray(m.tool_calls)) msg.tool_calls = m.tool_calls;
      if (typeof m.tool_call_id === "string") msg.tool_call_id = m.tool_call_id;
      if (typeof m.name === "string") msg.name = m.name;
      messages.push(msg);
    }
    return rawTools && rawTools.length > 0 ? { messages, tools: rawTools } : { messages };
  }

  if (apiKind === "openai_responses") {
    const messages: ChatMessage[] = [];
    if (typeof body.instructions === "string" && body.instructions) {
      messages.push({ role: "system", content: body.instructions });
    }
    if (typeof body.input === "string") {
      messages.push({ role: "user", content: body.input });
    } else if (Array.isArray(body.input)) {
      for (const item of body.input) {
        if (typeof item === "string") {
          messages.push({ role: "user", content: item });
        } else {
          const obj = asRecord(item);
          if (!obj) continue;
          if (obj.type === "function_call_output") {
            messages.push({
              role: "tool",
              tool_call_id: String(obj.call_id ?? ""),
              content: extractText(obj.output),
            });
          } else if (typeof obj.role === "string") {
            messages.push({ role: normalizeRole(obj.role), content: extractText(obj.content) });
          }
        }
      }
    }
    return rawTools && rawTools.length > 0 ? { messages, tools: rawTools } : { messages };
  }

  // anthropic_messages
  const messages: ChatMessage[] = [];
  if (typeof body.system === "string" && body.system) {
    messages.push({ role: "system", content: body.system });
  } else if (Array.isArray(body.system)) {
    const sysText = extractText(body.system);
    if (sysText) messages.push({ role: "system", content: sysText });
  }

  const rawMsgs = Array.isArray(body.messages) ? body.messages : [];
  for (const item of rawMsgs) {
    const m = asRecord(item);
    if (!m) continue;
    const role = normalizeRole(m.role);
    if (typeof m.content === "string") {
      messages.push({ role, content: m.content });
      continue;
    }
    if (!Array.isArray(m.content)) continue;
    const texts: string[] = [];
    const toolCalls: Array<Record<string, unknown>> = [];
    for (const blkRaw of m.content) {
      const blk = asRecord(blkRaw);
      if (!blk) continue;
      if (blk.type === "text" && typeof blk.text === "string") {
        texts.push(blk.text);
      } else if (blk.type === "tool_use") {
        toolCalls.push({
          id: String(blk.id ?? `toolu_${crypto.randomBytes(6).toString("hex")}`),
          type: "function",
          function: {
            name: String(blk.name ?? ""),
            arguments: JSON.stringify(blk.input ?? {}),
          },
        });
      } else if (blk.type === "tool_result") {
        messages.push({
          role: "tool",
          tool_call_id: String(blk.tool_use_id ?? ""),
          content: extractText(blk.content),
        });
      }
    }
    if (texts.length > 0 || toolCalls.length > 0) {
      const msg: ChatMessage = { role, content: texts.join("") };
      if (toolCalls.length > 0) msg.tool_calls = toolCalls;
      messages.push(msg);
    }
  }

  return rawTools && rawTools.length > 0 ? { messages, tools: rawTools } : { messages };
};

interface ParsedTurnOutput {
  assistantMsg: ChatMessage;
  model?: string;
  inputTokens: number;
  outputTokens: number;
  finishReason?: string;
}

const extractNonStreamingOutput = (apiKind: ApiKind, parsed: Record<string, unknown>): ParsedTurnOutput => {
  const model = typeof parsed.model === "string" ? parsed.model : undefined;
  const usage = asRecord(parsed.usage);

  if (apiKind === "openai_chat") {
    const inputTokens = intOrZero(usage?.prompt_tokens ?? usage?.input_tokens);
    const outputTokens = intOrZero(usage?.completion_tokens ?? usage?.output_tokens);
    const choices = Array.isArray(parsed.choices) ? parsed.choices : [];
    const c0 = asRecord(choices[0]);
    const finishReason = typeof c0?.finish_reason === "string" ? c0.finish_reason : undefined;
    const rawMsg = asRecord(c0?.message);
    const assistantMsg: ChatMessage = {
      role: "assistant",
      content: extractText(rawMsg?.content),
    };
    if (typeof rawMsg?.reasoning_content === "string" && rawMsg.reasoning_content) {
      assistantMsg.reasoning_content = rawMsg.reasoning_content;
    }
    if (Array.isArray(rawMsg?.tool_calls) && rawMsg.tool_calls.length > 0) {
      assistantMsg.tool_calls = rawMsg.tool_calls;
    }
    return {
      assistantMsg,
      ...(model !== undefined ? { model } : {}),
      inputTokens,
      outputTokens,
      ...(finishReason !== undefined ? { finishReason } : {}),
    };
  }

  if (apiKind === "openai_responses") {
    const inputTokens = intOrZero(usage?.input_tokens ?? usage?.prompt_tokens);
    const outputTokens = intOrZero(usage?.output_tokens ?? usage?.completion_tokens);
    const finishReason = parsed.status === "completed" ? "stop" : typeof parsed.status === "string" ? parsed.status : undefined;
    const textParts: string[] = [];
    const toolCalls: Array<Record<string, unknown>> = [];
    if (typeof parsed.output_text === "string") textParts.push(parsed.output_text);
    const output = Array.isArray(parsed.output) ? parsed.output : [];
    for (const itemRaw of output) {
      const item = asRecord(itemRaw);
      if (!item) continue;
      if (item.type === "message" && textParts.length === 0) {
        textParts.push(extractText(item.content));
      } else if (item.type === "function_call") {
        toolCalls.push({
          id: String(item.call_id ?? item.id ?? `call_${crypto.randomBytes(6).toString("hex")}`),
          type: "function",
          function: { name: String(item.name ?? ""), arguments: String(item.arguments ?? "{}") },
        });
      }
    }
    const assistantMsg: ChatMessage = { role: "assistant", content: textParts.join("") };
    if (toolCalls.length > 0) assistantMsg.tool_calls = toolCalls;
    return {
      assistantMsg,
      ...(model !== undefined ? { model } : {}),
      inputTokens,
      outputTokens,
      ...(finishReason !== undefined ? { finishReason } : {}),
    };
  }

  // anthropic_messages
  const inputTokens = intOrZero(usage?.input_tokens);
  const outputTokens = intOrZero(usage?.output_tokens);
  const finishReason = typeof parsed.stop_reason === "string" ? parsed.stop_reason : undefined;
  const textParts: string[] = [];
  const thinkingParts: string[] = [];
  const toolCalls: Array<Record<string, unknown>> = [];
  const blocks = Array.isArray(parsed.content) ? parsed.content : [];
  for (const blkRaw of blocks) {
    const blk = asRecord(blkRaw);
    if (!blk) continue;
    if (blk.type === "text" && typeof blk.text === "string") textParts.push(blk.text);
    else if (blk.type === "thinking" && typeof blk.thinking === "string") thinkingParts.push(blk.thinking);
    else if (blk.type === "tool_use") {
      toolCalls.push({
        id: String(blk.id ?? `toolu_${crypto.randomBytes(6).toString("hex")}`),
        type: "function",
        function: {
          name: String(blk.name ?? ""),
          arguments: typeof blk.input === "string" ? blk.input : JSON.stringify(blk.input ?? {}),
        },
      });
    }
  }
  const assistantMsg: ChatMessage = { role: "assistant", content: textParts.join("") };
  if (thinkingParts.length > 0) assistantMsg.reasoning_content = thinkingParts.join("\n");
  if (toolCalls.length > 0) assistantMsg.tool_calls = toolCalls;
  return {
    assistantMsg,
    ...(model !== undefined ? { model } : {}),
    inputTokens,
    outputTokens,
    ...(finishReason !== undefined ? { finishReason } : {}),
  };
};

const createSseAccumulator = (apiKind: ApiKind) => {
  let buf = "";
  let model: string | undefined;
  let inputTokens = 0;
  let outputTokens = 0;
  let finishReason: string | undefined;
  const contentParts: string[] = [];
  const reasoningParts: string[] = [];
  const openaiToolCalls = new Map<number, { id: string; type: string; function: { name: string; arguments: string } }>();
  const anthropicBlocks = new Map<number, { type: string; id: string; name: string; partialJson: string[] }>();

  const processLine = (line: string): void => {
    if (!line.startsWith("data:")) return;
    const payload = line.slice(5).trim();
    if (!payload || payload === "[DONE]") return;
    let obj: Record<string, unknown> | undefined;
    try {
      obj = asRecord(JSON.parse(payload));
    } catch {
      return;
    }
    if (!obj) return;

    if (apiKind === "openai_chat") {
      if (typeof obj.model === "string") model = obj.model;
      const usage = asRecord(obj.usage);
      if (usage) {
        inputTokens = Math.max(inputTokens, intOrZero(usage.prompt_tokens ?? usage.input_tokens));
        outputTokens = Math.max(outputTokens, intOrZero(usage.completion_tokens ?? usage.output_tokens));
      }
      const choices = Array.isArray(obj.choices) ? obj.choices : [];
      const c0 = asRecord(choices[0]);
      if (!c0) return;
      if (typeof c0.finish_reason === "string") finishReason = c0.finish_reason;
      const delta = asRecord(c0.delta);
      if (!delta) return;
      if (typeof delta.content === "string") contentParts.push(delta.content);
      if (typeof delta.reasoning_content === "string") reasoningParts.push(delta.reasoning_content);
      if (Array.isArray(delta.tool_calls)) {
        for (const tcRaw of delta.tool_calls) {
          const tc = asRecord(tcRaw);
          if (!tc) continue;
          const idx = typeof tc.index === "number" ? tc.index : openaiToolCalls.size;
          const existing = openaiToolCalls.get(idx) ?? {
            id: `call_${idx}`,
            type: "function",
            function: { name: "", arguments: "" },
          };
          if (typeof tc.id === "string" && tc.id) existing.id = tc.id;
          if (typeof tc.type === "string" && tc.type) existing.type = tc.type;
          const fn = asRecord(tc.function);
          if (fn) {
            if (typeof fn.name === "string") existing.function.name += fn.name;
            if (typeof fn.arguments === "string") existing.function.arguments += fn.arguments;
          }
          openaiToolCalls.set(idx, existing);
        }
      }
      return;
    }

    if (apiKind === "openai_responses") {
      if (obj.type === "response.output_text.delta" && typeof obj.delta === "string") {
        contentParts.push(obj.delta);
      } else if (obj.type === "response.completed") {
        const resp = asRecord(obj.response);
        if (!resp) return;
        const parsed = extractNonStreamingOutput("openai_responses", resp);
        if (parsed.model) model = parsed.model;
        inputTokens = Math.max(inputTokens, parsed.inputTokens);
        outputTokens = Math.max(outputTokens, parsed.outputTokens);
        if (parsed.finishReason) finishReason = parsed.finishReason;
        if (contentParts.length === 0 && typeof parsed.assistantMsg.content === "string" && parsed.assistantMsg.content) {
          contentParts.push(parsed.assistantMsg.content);
        }
      }
      return;
    }

    // anthropic_messages
    if (obj.type === "message_start") {
      const m = asRecord(obj.message);
      if (m && typeof m.model === "string") model = m.model;
      const usage = asRecord(m?.usage);
      if (usage) inputTokens = Math.max(inputTokens, intOrZero(usage.input_tokens));
    } else if (obj.type === "content_block_start") {
      const idx = typeof obj.index === "number" ? obj.index : anthropicBlocks.size;
      const cb = asRecord(obj.content_block);
      if (cb?.type === "tool_use") {
        anthropicBlocks.set(idx, {
          type: "tool_use",
          id: String(cb.id ?? `toolu_${idx}`),
          name: String(cb.name ?? ""),
          partialJson: [],
        });
      }
    } else if (obj.type === "content_block_delta") {
      const idx = typeof obj.index === "number" ? obj.index : 0;
      const delta = asRecord(obj.delta);
      if (!delta) return;
      if (delta.type === "text_delta" && typeof delta.text === "string") contentParts.push(delta.text);
      else if (delta.type === "thinking_delta" && typeof delta.thinking === "string") reasoningParts.push(delta.thinking);
      else if (delta.type === "input_json_delta" && typeof delta.partial_json === "string") {
        const blk = anthropicBlocks.get(idx);
        if (blk && blk.type === "tool_use") blk.partialJson.push(delta.partial_json);
      }
    } else if (obj.type === "message_delta") {
      const delta = asRecord(obj.delta);
      if (typeof delta?.stop_reason === "string") finishReason = delta.stop_reason;
      const usage = asRecord(obj.usage);
      if (usage) {
        inputTokens = Math.max(inputTokens, intOrZero(usage.input_tokens));
        outputTokens = Math.max(outputTokens, intOrZero(usage.output_tokens));
      }
    }
  };

  const feed = (chunk: Uint8Array): void => {
    buf += Buffer.from(chunk).toString("utf8");
    let nl = buf.indexOf("\n");
    while (nl !== -1) {
      const line = buf.slice(0, nl).replace(/\r$/, "");
      buf = buf.slice(nl + 1);
      processLine(line);
      nl = buf.indexOf("\n");
    }
  };

  const finalize = (): ParsedTurnOutput => {
    if (buf.trim()) {
      processLine(buf.trim());
      buf = "";
    }
    const assistantMsg: ChatMessage = { role: "assistant", content: contentParts.join("") };
    if (reasoningParts.length > 0) assistantMsg.reasoning_content = reasoningParts.join("");
    const toolCalls: Array<Record<string, unknown>> = [];
    if (openaiToolCalls.size > 0) {
      for (const idx of [...openaiToolCalls.keys()].sort((a, b) => a - b)) {
        const tc = openaiToolCalls.get(idx);
        if (tc) toolCalls.push(tc);
      }
    } else if (anthropicBlocks.size > 0) {
      for (const idx of [...anthropicBlocks.keys()].sort((a, b) => a - b)) {
        const blk = anthropicBlocks.get(idx);
        if (blk && blk.type === "tool_use") {
          toolCalls.push({
            id: blk.id,
            type: "function",
            function: { name: blk.name, arguments: blk.partialJson.join("") || "{}" },
          });
        }
      }
    }
    if (toolCalls.length > 0) assistantMsg.tool_calls = toolCalls;
    return {
      assistantMsg,
      ...(model !== undefined ? { model } : {}),
      inputTokens,
      outputTokens,
      ...(finishReason !== undefined ? { finishReason } : {}),
    };
  };

  return { feed, finalize };
};

const joinUpstreamUrl = (base: string, apiPath: string): string => {
  const cleanBase = base.replace(/\/+$/, "");
  if (cleanBase.endsWith("/v1") && apiPath.startsWith("/v1/")) {
    return `${cleanBase}${apiPath.slice(3)}`;
  }
  return `${cleanBase}${apiPath}`;
};

const readBody = async (req: http.IncomingMessage, maxBytes: number): Promise<Buffer> => {
  const chunks: Buffer[] = [];
  let total = 0;
  for await (const chunk of req) {
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    total += buf.length;
    if (total > maxBytes) {
      throw Object.assign(new Error(`Request body exceeds ${maxBytes} bytes.`), { statusCode: 413 });
    }
    chunks.push(buf);
  }
  return Buffer.concat(chunks);
};

const sendJsonError = (res: http.ServerResponse, status: number, message: string, anthropic = false): void => {
  const safe = redactSecrets(message);
  const body = JSON.stringify(
    anthropic
      ? { type: "error", error: { type: "api_error", message: safe } }
      : { error: { message: safe, type: "proxy_error", code: status } },
  );
  res.writeHead(status, { "content-type": "application/json", "content-length": Buffer.byteLength(body) });
  res.end(body);
};

const stateToTrajectory = (sessionId: string, state: RecordedSessionState): Trajectory => {
  const metadata: Record<string, unknown> = {};
  if (state.model) metadata.model = state.model;
  if (state.promptOverrideHash) metadata.prompt_override_hash = state.promptOverrideHash;
  if (state.finishReason) metadata.finish_reason = state.finishReason;

  return {
    schema: TRAJECTORY_SCHEMA,
    sessionId,
    timestamp: new Date().toISOString(),
    messages: structuredClone(state.messages),
    ...(state.tools ? { tools: structuredClone(state.tools) } : {}),
    scores: {},
    metrics: {
      latency_ms: Math.round(state.latencyMs * 1000) / 1000,
      input_tokens: state.inputTokens,
      output_tokens: state.outputTokens,
      turns: state.turns,
    },
    metadata,
  };
};

export const createRolloutProxy = async (options: RolloutProxyOptions = {}): Promise<RolloutProxy> => {
  const host = options.host ?? "127.0.0.1";
  const port = options.port ?? 0;
  const loopback = isLoopbackHost(host);
  const maxBodyBytes = options.maxBodyBytes ?? DEFAULT_MAX_BODY_BYTES;
  const openaiUpstream = (options.openaiUpstream ?? DEFAULT_OPENAI_UPSTREAM).replace(/\/+$/, "");
  const anthropicUpstream = (options.anthropicUpstream ?? DEFAULT_ANTHROPIC_UPSTREAM).replace(/\/+$/, "");
  const gradiatedBaseUrl = (options.gradiatedBaseUrl ?? process.env.GRADIATED_INFERENCE_BASE_URL ?? "").replace(/\/+$/, "") || undefined;
  const gradiatedApiKey = options.gradiatedApiKey ?? process.env.GRADIATED_API_KEY;
  const gradiatedModels = [...(options.gradiatedModels ?? [])];
  const routes: Record<string, string> = {};
  for (const [prefix, target] of Object.entries(options.routes ?? {})) {
    routes[prefix] = target.replace(/\/+$/, "");
  }

  const globalSystemPrompt = options.systemPrompt;
  const promptOverrides = new Map<string, string>(Object.entries(options.promptOverrides ?? {}));
  const sessions = new Map<string, RecordedSessionState>();

  const resolveUpstream = (apiKind: ApiKind, model: string): { kind: string; baseUrl: string } => {
    if (model) {
      let bestPrefix = "";
      let bestUrl: string | undefined;
      for (const [prefix, target] of Object.entries(routes)) {
        if ((model === prefix || model.startsWith(prefix)) && prefix.length > bestPrefix.length) {
          bestPrefix = prefix;
          bestUrl = target;
        }
      }
      if (bestUrl !== undefined) return { kind: "custom", baseUrl: bestUrl };
    }

    if (
      gradiatedBaseUrl &&
      model &&
      (gradiatedModels.some((m) => model === m || model.startsWith(m)) || model.startsWith("gradiated/") || model.includes("@"))
    ) {
      return { kind: "gradiated", baseUrl: gradiatedBaseUrl };
    }

    return apiKind === "anthropic_messages"
      ? { kind: "anthropic", baseUrl: anthropicUpstream }
      : { kind: "openai", baseUrl: openaiUpstream };
  };

  const recordTurn = (
    sessionId: string,
    reqMessages: ChatMessage[],
    reqTools: Array<Record<string, unknown>> | undefined,
    output: ParsedTurnOutput,
    fallbackModel: string | undefined,
    latencyMs: number,
    overrideHash: string | undefined,
  ): void => {
    let state = sessions.get(sessionId);
    if (!state) {
      state = { messages: [], turns: 0, latencyMs: 0, inputTokens: 0, outputTokens: 0 };
      sessions.set(sessionId, state);
    }

    const nextMessages = [...structuredClone(reqMessages), structuredClone(output.assistantMsg)];
    if (state.messages.length === 0 || reqMessages.length >= state.messages.length) {
      state.messages = nextMessages;
    } else {
      state.messages.push(...nextMessages);
    }
    if (reqTools) state.tools = structuredClone(reqTools);
    const resolvedModel = output.model ?? fallbackModel;
    if (resolvedModel) state.model = resolvedModel;
    state.turns += 1;
    state.latencyMs += latencyMs;
    state.inputTokens += output.inputTokens;
    state.outputTokens += output.outputTokens;
    if (output.finishReason) {
      state.finishReason = output.finishReason === "stop" || output.finishReason === "end_turn" ? "done" : output.finishReason;
    }
    if (overrideHash) state.promptOverrideHash = overrideHash;
  };

  const server = http.createServer(async (req, res) => {
    let isAnthropic = false;
    try {
      if (loopback && !isValidLoopbackHostHeader(req.headers.host)) {
        sendJsonError(res, 403, "Rejected non-loopback Host header.");
        return;
      }

      let pathSession: string | undefined;
      let apiPath: string;
      try {
        const parsedRoute = parseRoutePath(req.url ?? "/");
        pathSession = parsedRoute.sessionId;
        apiPath = parsedRoute.apiPath;
      } catch (err) {
        sendJsonError(res, 400, err instanceof Error ? err.message : "Invalid proxy path.");
        return;
      }

      if (req.method === "GET") {
        if (apiPath === "/health") {
          const raw = JSON.stringify({ ok: true });
          res.writeHead(200, { "content-type": "application/json", "content-length": Buffer.byteLength(raw) });
          res.end(raw);
          return;
        }
        if (apiPath === "/v1/models") {
          const now = Math.floor(Date.now() / 1000);
          const data = [
            ...gradiatedModels.map((id) => ({ id, object: "model", created: now, owned_by: "gradiated" })),
            ...Object.keys(routes).map((id) => ({ id, object: "model", created: now, owned_by: "custom" })),
          ];
          const raw = JSON.stringify({ object: "list", data });
          res.writeHead(200, { "content-type": "application/json", "content-length": Buffer.byteLength(raw) });
          res.end(raw);
          return;
        }
        sendJsonError(res, 404, `Unsupported GET path: ${apiPath}`);
        return;
      }

      if (req.method !== "POST") {
        sendJsonError(res, 405, `Unsupported method: ${req.method ?? ""}`);
        return;
      }

      let apiKind: ApiKind;
      if (apiPath === "/v1/chat/completions") {
        apiKind = "openai_chat";
      } else if (apiPath === "/v1/responses") {
        apiKind = "openai_responses";
      } else if (apiPath === "/v1/messages") {
        apiKind = "anthropic_messages";
        isAnthropic = true;
      } else {
        sendJsonError(res, 404, `Unsupported POST path: ${apiPath}`);
        return;
      }

      const rawBytes = await readBody(req, maxBodyBytes);
      let bodyObj: Record<string, unknown> | undefined;
      try {
        bodyObj = asRecord(JSON.parse(rawBytes.toString("utf8")));
      } catch {
        sendJsonError(res, 400, "Request body must be valid JSON.", isAnthropic);
        return;
      }
      if (!bodyObj) {
        sendJsonError(res, 400, "Request body must be a JSON object.", isAnthropic);
        return;
      }

      const headerSession =
        (typeof req.headers["x-grad-session"] === "string" ? req.headers["x-grad-session"].trim() : "") ||
        (typeof req.headers["x-session-id"] === "string" ? req.headers["x-session-id"].trim() : "");
      const sessionId = pathSession ?? (headerSession || "default");

      const override = promptOverrides.get(sessionId) ?? globalSystemPrompt;
      let overrideHash: string | undefined;
      if (override !== undefined) {
        const applied = applyPromptOverride(apiKind, bodyObj, override);
        bodyObj = applied.body;
        overrideHash = applied.hash;
      }

      const modelName = typeof bodyObj.model === "string" ? bodyObj.model : "";
      const upstreamRoute = resolveUpstream(apiKind, modelName);
      const targetUrl = joinUpstreamUrl(upstreamRoute.baseUrl, apiPath);

      const forwardHeaders: Record<string, string> = { "content-type": "application/json" };
      for (const [k, v] of Object.entries(req.headers)) {
        const lower = k.toLowerCase();
        if (HOP_BY_HOP.has(lower) || lower === "content-type" || v === undefined) continue;
        forwardHeaders[k] = Array.isArray(v) ? v.join(", ") : v;
      }

      if (upstreamRoute.kind === "gradiated" && gradiatedApiKey) {
        const currentAuth = forwardHeaders.authorization ?? "";
        if (!currentAuth || currentAuth === "Bearer grad-local" || currentAuth === "Bearer dummy" || currentAuth === "Bearer test") {
          forwardHeaders.authorization = `Bearer ${gradiatedApiKey}`;
        }
      }

      const { messages: reqMessages, tools: reqTools } = normalizeRequestMessages(apiKind, bodyObj);
      const t0 = performance.now();
      const upstreamRes = await fetch(targetUrl, {
        method: "POST",
        headers: forwardHeaders,
        body: JSON.stringify(bodyObj),
      });

      const contentType = upstreamRes.headers.get("content-type") ?? "application/json";
      const isSse = contentType.toLowerCase().includes("text/event-stream");

      if (isSse && upstreamRes.status < 400 && upstreamRes.body) {
        res.writeHead(upstreamRes.status, {
          "content-type": contentType,
          "cache-control": "no-cache",
          connection: "close",
        });
        const acc = createSseAccumulator(apiKind);
        const reader = upstreamRes.body.getReader();
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value && value.length > 0) {
            acc.feed(value);
            res.write(Buffer.from(value));
          }
        }
        res.end();
        const latencyMs = performance.now() - t0;
        recordTurn(sessionId, reqMessages, reqTools, acc.finalize(), modelName || undefined, latencyMs, overrideHash);
        return;
      }

      const respBuf = Buffer.from(await upstreamRes.arrayBuffer());
      const latencyMs = performance.now() - t0;
      res.writeHead(upstreamRes.status, {
        "content-type": contentType,
        "content-length": respBuf.length,
        connection: "close",
      });
      res.end(respBuf);

      if (upstreamRes.status < 400) {
        try {
          const parsed = asRecord(JSON.parse(respBuf.toString("utf8")));
          if (parsed) {
            const output = extractNonStreamingOutput(apiKind, parsed);
            recordTurn(sessionId, reqMessages, reqTools, output, modelName || undefined, latencyMs, overrideHash);
          }
        } catch {
          // Non-JSON 2xx response ignored for trajectory parsing
        }
      }
    } catch (err) {
      const status = typeof (err as { statusCode?: unknown })?.statusCode === "number" ? (err as { statusCode: number }).statusCode : 502;
      const msg = err instanceof Error ? err.message : String(err);
      sendJsonError(res, status, `Proxy error: ${msg}`, isAnthropic);
    }
  });

  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, host, () => {
      server.off("error", reject);
      resolve();
    });
  });

  const addr = server.address() as AddressInfo;
  const displayHost = addr.address === "0.0.0.0" || addr.address === "" ? "127.0.0.1" : addr.address === "::" ? "::1" : addr.address;
  const formattedHost = displayHost.includes(":") && !displayHost.startsWith("[") ? `[${displayHost}]` : displayHost;
  const baseUrl = `http://${formattedHost}:${addr.port}`;

  const proxy: RolloutProxy = {
    url: baseUrl,
    openaiUrl: `${baseUrl}/v1`,
    anthropicUrl: baseUrl,
    sessionOpenaiUrl: (sessionId) => `${baseUrl}/s/${encodeURIComponent(sessionId)}/v1`,
    sessionAnthropicUrl: (sessionId) => `${baseUrl}/s/${encodeURIComponent(sessionId)}`,
    session: (opts = {}) => startRollout({ ...opts, proxy }),
    setPromptOverride: (sessionId, prompt) => {
      promptOverrides.set(sessionId, prompt);
    },
    clearPromptOverride: (sessionId) => {
      promptOverrides.delete(sessionId);
    },
    trajectories: (sessionId) => {
      if (sessionId !== undefined) {
        const st = sessions.get(sessionId);
        return st ? [stateToTrajectory(sessionId, st)] : [];
      }
      return [...sessions.entries()].map(([sid, st]) => stateToTrajectory(sid, st));
    },
    resetTrajectories: (sessionId) => {
      if (sessionId === undefined) sessions.clear();
      else sessions.delete(sessionId);
    },
    close: async () => {
      await new Promise<void>((resolve) => {
        server.close(() => resolve());
      });
    },
  };

  proxyHooksMap.set(proxy, {
    readSessionState: (sessionId) => sessions.get(sessionId),
  });

  return proxy;
};

export const startRollout = (options: StartRolloutOptions = {}): RolloutSession => {
  const sessionId = options.sessionId ?? `s_${crypto.randomBytes(8).toString("hex")}`;
  const proxy = options.proxy;
  const systemPrompt = options.systemPrompt;
  const startedAt = performance.now();
  const manualMessages: ChatMessage[] = [];
  let finishedTrajectory: Trajectory | undefined;

  if (proxy && systemPrompt !== undefined) {
    proxy.setPromptOverride(sessionId, systemPrompt);
  }

  const session: RolloutSession = {
    sessionId,
    taskId: options.taskId,
    model: options.model,
    openaiUrl: proxy ? proxy.sessionOpenaiUrl(sessionId) : undefined,
    anthropicUrl: proxy ? proxy.sessionAnthropicUrl(sessionId) : undefined,
    get trajectory() {
      return finishedTrajectory;
    },
    env: () => {
      const out: Record<string, string> = { GRAD_SESSION_ID: sessionId };
      if (proxy) {
        out.OPENAI_BASE_URL = proxy.sessionOpenaiUrl(sessionId);
        out.ANTHROPIC_BASE_URL = proxy.sessionAnthropicUrl(sessionId);
      }
      return out;
    },
    addMessage: (message) => {
      manualMessages.push(structuredClone(message));
    },
    finish: (input) => {
      if (!Number.isFinite(input.reward)) {
        throw new Error(`reward must be a finite number, got ${String(input.reward)}.`);
      }

      const elapsedMs = performance.now() - startedAt;
      const proxiedState = proxy ? proxyHooksMap.get(proxy)?.readSessionState(sessionId) : undefined;
      const explicitMsgs = input.messages ?? input.transcript;
      const finalMessages = explicitMsgs
        ? explicitMsgs.map((m) => structuredClone(m))
        : proxiedState && proxiedState.messages.length > 0
          ? structuredClone(proxiedState.messages)
          : structuredClone(manualMessages);

      const metadata: Record<string, unknown> = { ...(options.metadata ?? {}) };
      if (proxiedState?.model) metadata.model = proxiedState.model;
      if (proxiedState?.promptOverrideHash) metadata.prompt_override_hash = proxiedState.promptOverrideHash;
      if (input.metadata) Object.assign(metadata, input.metadata);

      const effectiveModel = input.model ?? (typeof metadata.model === "string" ? metadata.model : undefined) ?? options.model;
      if (effectiveModel) metadata.model = effectiveModel;
      if (options.taskId !== undefined && metadata.task_id === undefined) metadata.task_id = options.taskId;
      if (input.feedback !== undefined) metadata.feedback = redactSecrets(input.feedback);
      if (systemPrompt !== undefined && metadata.prompt_override_hash === undefined) {
        metadata.prompt_override_hash = promptHash(systemPrompt);
      }
      const finishReason = input.finishReason ?? proxiedState?.finishReason ?? "done";
      metadata.finish_reason = finishReason;
      if (input.error !== undefined) metadata.error = redactSecrets(input.error);

      const turns =
        proxiedState && proxiedState.turns > 0
          ? proxiedState.turns
          : finalMessages.filter((m) => m.role === "assistant").length;

      const scores: Record<string, number> = { ...(input.scores ?? {}) };
      if (scores.reward === undefined) scores.reward = input.reward;

      const metrics: Record<string, number> = {
        latency_ms: Math.round((proxiedState ? proxiedState.latencyMs : elapsedMs) * 1000) / 1000,
        input_tokens: proxiedState ? proxiedState.inputTokens : 0,
        output_tokens: proxiedState ? proxiedState.outputTokens : 0,
        turns,
      };
      if (input.metrics !== undefined) {
        for (const [k, v] of Object.entries(input.metrics)) {
          if (typeof v !== "number" || !Number.isFinite(v)) {
            throw new Error(`metrics['${k}'] must be a finite number, got ${String(v)}.`);
          }
          metrics[k] = v;
        }
      }

      const effectiveGroupId = input.groupId ?? options.taskId;
      const traj: Trajectory = {
        schema: TRAJECTORY_SCHEMA,
        sessionId,
        ...(effectiveGroupId !== undefined ? { groupId: effectiveGroupId } : {}),
        timestamp: new Date().toISOString(),
        messages: finalMessages,
        ...(proxiedState?.tools ? { tools: structuredClone(proxiedState.tools) } : {}),
        scores,
        metrics,
        metadata,
      };

      finishedTrajectory = traj;
      return traj;
    },
    close: () => {
      if (proxy && systemPrompt !== undefined) {
        proxy.clearPromptOverride(sessionId);
      }
    },
  };

  return session;
};

export const fromBraintrustScorer = (result: BraintrustScoreInput, name?: string): NormalizedScore => {
  const reward = typeof result.score === "number" && Number.isFinite(result.score) ? result.score : 0;
  const metricName = name ?? result.name ?? "score";
  let feedback: string | undefined;

  if (typeof result.metadata === "string" && result.metadata) {
    feedback = result.metadata;
  } else {
    const meta = asRecord(result.metadata);
    if (meta) {
      for (const key of ["rationale", "reason", "comment", "feedback", "explanation"]) {
        if (typeof meta[key] === "string" && meta[key]) {
          feedback = meta[key] as string;
          break;
        }
      }
      if (feedback === undefined && Object.keys(meta).length > 0) {
        feedback = JSON.stringify(meta);
      }
    }
  }

  return {
    reward,
    scores: { [metricName]: reward },
    ...(feedback !== undefined ? { feedback } : {}),
  };
};

export const fromLangSmithFeedback = (
  feedback: LangSmithFeedbackInput | readonly LangSmithFeedbackInput[],
): NormalizedScore => {
  const items = Array.isArray(feedback) ? feedback : [feedback];
  const scores: Record<string, number> = {};
  const comments: string[] = [];

  for (const item of items) {
    const key = item.key || "score";
    if (typeof item.score === "boolean") scores[key] = item.score ? 1 : 0;
    else if (typeof item.score === "number" && Number.isFinite(item.score)) scores[key] = item.score;
    if (typeof item.comment === "string" && item.comment.trim()) {
      comments.push(items.length > 1 ? `${key}: ${item.comment.trim()}` : item.comment.trim());
    }
  }

  const values = Object.values(scores);
  const reward = values.length > 0 ? values.reduce((a, b) => a + b, 0) / values.length : 0;
  return {
    reward,
    scores,
    ...(comments.length > 0 ? { feedback: comments.join("\n") } : {}),
  };
};

const percentile = (sorted: readonly number[], p: number): number => {
  if (sorted.length === 0) return 0;
  if (sorted.length === 1) return sorted[0] ?? 0;
  const rank = (sorted.length - 1) * p;
  const low = Math.floor(rank);
  const high = Math.ceil(rank);
  const loVal = sorted[low] ?? 0;
  const hiVal = sorted[high] ?? loVal;
  if (low === high) return loVal;
  return loVal * (1 - (rank - low)) + hiVal * (rank - low);
};

const taskIdOf = (task: unknown, index: number): string => {
  const obj = asRecord(task);
  if (obj && obj.id !== undefined && obj.id !== null) return String(obj.id);
  return `task-${index}`;
};

const isTrajectoryObject = (value: unknown): value is Trajectory => {
  const obj = asRecord(value);
  return obj !== undefined && obj.schema === TRAJECTORY_SCHEMA && Array.isArray(obj.messages);
};

const withTimeout = async <T>(promise: Promise<T>, timeoutMs: number): Promise<T> => {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      promise,
      new Promise<never>((_resolve, reject) => {
        timer = setTimeout(() => reject(new Error(`Task timed out after ${timeoutMs}ms`)), timeoutMs);
      }),
    ]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
};

const summarizeGroup = (model: string, group: readonly Trajectory[], passThreshold: number): ModelEvalSummary => {
  const total = group.length;
  let passed = 0;
  let errors = 0;
  let rewardSum = 0;
  let totalInputTokens = 0;
  let totalOutputTokens = 0;
  const latencies: number[] = [];
  const metricBuckets = new Map<string, number[]>();

  for (const t of group) {
    const failed = t.metadata.finish_reason === "error" || t.metadata.finish_reason === "timeout";
    const reward = t.scores.reward ?? 0;
    rewardSum += reward;
    if (failed) errors += 1;
    else if (reward >= passThreshold) passed += 1;
    latencies.push(t.metrics.latency_ms ?? 0);
    totalInputTokens += Math.trunc(t.metrics.input_tokens ?? 0);
    totalOutputTokens += Math.trunc(t.metrics.output_tokens ?? 0);
    for (const [k, v] of Object.entries(t.scores)) {
      if (k === "reward" && Object.keys(t.scores).length > 1) continue;
      const list = metricBuckets.get(k) ?? [];
      list.push(v);
      metricBuckets.set(k, list);
    }
  }

  latencies.sort((a, b) => a - b);
  const metricAverages: Record<string, number> = {};
  for (const [k, vals] of metricBuckets.entries()) {
    metricAverages[k] = vals.reduce((a, b) => a + b, 0) / vals.length;
  }

  return {
    model,
    total,
    passed,
    errors,
    passRate: total > 0 ? passed / total : 0,
    meanReward: total > 0 ? rewardSum / total : 0,
    metricAverages,
    p50LatencyMs: percentile(latencies, 0.5),
    p95LatencyMs: percentile(latencies, 0.95),
    totalInputTokens,
    totalOutputTokens,
  };
};

const serializeWireRecord = (traj: Trajectory): Record<string, unknown> => {
  const out: Record<string, unknown> = {
    schema: TRAJECTORY_SCHEMA,
    messages: traj.messages ?? [],
  };
  if (traj.id !== undefined) out.id = traj.id;
  if (traj.sessionId !== undefined && traj.sessionId !== null) out.session_id = traj.sessionId;
  if (traj.groupId !== undefined && traj.groupId !== null) out.group_id = traj.groupId;
  if (traj.role !== undefined && traj.role !== null) out.role = traj.role;
  if (traj.source !== undefined && traj.source !== null) out.source = traj.source;
  if (traj.timestamp !== undefined && traj.timestamp !== null) out.timestamp = traj.timestamp;
  if (traj.tools !== undefined) out.tools = traj.tools;
  if (Object.keys(traj.scores).length > 0) out.scores = traj.scores;
  if (Object.keys(traj.metrics).length > 0) out.metrics = traj.metrics;
  if (Object.keys(traj.metadata).length > 0) out.metadata = traj.metadata;
  return out;
};

export const runByoEval = async <TTask>(options: RunByoEvalOptions<TTask>): Promise<ByoEvalReport> => {
  const passThreshold = options.passThreshold ?? 0.5;
  const concurrency = options.concurrency ?? 4;
  const retries = options.retries ?? 0;

  if (concurrency < 1) throw new Error(`concurrency must be >= 1, got ${concurrency}.`);
  if (retries < 0) throw new Error(`retries must be >= 0, got ${retries}.`);

  const modelList: Array<string | undefined> = options.models ? [...options.models] : [undefined];
  const items: Array<{ seq: number; model: string | undefined; taskIndex: number; task: TTask }> = [];
  let seq = 0;
  for (const model of modelList) {
    for (let i = 0; i < options.tasks.length; i += 1) {
      items.push({ seq, model, taskIndex: i, task: options.tasks[i] as TTask });
      seq += 1;
    }
  }

  const results = new Array<Trajectory>(items.length);
  let cursor = 0;

  const runItem = async (item: (typeof items)[number]): Promise<Trajectory> => {
    const taskId = taskIdOf(item.task, item.taskIndex);
    for (let attempt = 0; attempt <= retries; attempt += 1) {
      const rollout = startRollout({
        taskId,
        ...(item.model !== undefined ? { model: item.model } : {}),
        ...(options.proxy !== undefined ? { proxy: options.proxy } : {}),
        ...(options.systemPrompt !== undefined ? { systemPrompt: options.systemPrompt } : {}),
        metadata: { task_index: item.taskIndex, attempt },
      });

      try {
        const execPromise = Promise.resolve(options.fn(item.task, rollout));
        const raw = options.timeoutMs !== undefined ? await withTimeout(execPromise, options.timeoutMs) : await execPromise;
        let traj: Trajectory;
        if (isTrajectoryObject(raw)) {
          traj = raw;
        } else if (rollout.trajectory !== undefined) {
          traj = rollout.trajectory;
        } else if (typeof raw === "number") {
          traj = rollout.finish({ reward: raw });
        } else if (asRecord(raw) && typeof (raw as RolloutFinishInput).reward === "number") {
          traj = rollout.finish(raw as RolloutFinishInput);
        } else {
          traj = rollout.finish({
            reward: 0,
            finishReason: "error",
            error: "Eval callback returned without calling rollout.finish(...).",
          });
        }
        if (item.model && traj.metadata.model === undefined) traj.metadata.model = item.model;
        return traj;
      } catch (err) {
        if (attempt === retries) {
          const msg = err instanceof Error ? err.message : String(err);
          const isTimeout = msg.includes("timed out");
          return rollout.finish({
            reward: 0,
            finishReason: isTimeout ? "timeout" : "error",
            error: redactSecrets(msg),
            ...(item.model !== undefined ? { model: item.model } : {}),
          });
        }
      } finally {
        rollout.close();
      }
    }
    throw new Error(`Unreachable retry exit for ${taskId}`);
  };

  const workers = Array.from({ length: Math.min(concurrency, Math.max(1, items.length)) }, async () => {
    while (cursor < items.length) {
      const idx = cursor;
      cursor += 1;
      const item = items[idx];
      if (!item) break;
      results[item.seq] = await runItem(item);
    }
  });

  await Promise.all(workers);

  const grouped = new Map<string, Trajectory[]>();
  for (const traj of results) {
    const label = typeof traj.metadata.model === "string" ? traj.metadata.model : "default";
    const list = grouped.get(label) ?? [];
    list.push(traj);
    grouped.set(label, list);
  }

  const models: Record<string, ModelEvalSummary> = {};
  for (const [label, group] of grouped.entries()) {
    models[label] = summarizeGroup(label, group, passThreshold);
  }
  const overall = summarizeGroup("overall", results, passThreshold);

  if (options.uploadDataset !== undefined) {
    if (!options.client) {
      throw new Error("uploadDataset requires passing `client: new Grad(...)` to runByoEval.");
    }
    await options.client.datasets.push(options.uploadDataset, results);
  }

  return {
    models,
    passRate: overall.passRate,
    meanReward: overall.meanReward,
    metricAverages: overall.metricAverages,
    p50LatencyMs: overall.p50LatencyMs,
    p95LatencyMs: overall.p95LatencyMs,
    totalInputTokens: overall.totalInputTokens,
    totalOutputTokens: overall.totalOutputTokens,
    passThreshold,
    trajectories: results,
    formatTable: () => {
      const headers = ["Model", "Tasks", "Pass%", "Mean", "P50 ms", "P95 ms", "In Tok", "Out Tok", "Err"];
      const rows = Object.values(models).map((s) => [
        s.model,
        String(s.total),
        `${(s.passRate * 100).toFixed(1)}%`,
        s.meanReward.toFixed(3),
        s.p50LatencyMs.toFixed(0),
        s.p95LatencyMs.toFixed(0),
        String(s.totalInputTokens),
        String(s.totalOutputTokens),
        String(s.errors),
      ]);
      const widths = headers.map((h, i) => Math.max(h.length, ...rows.map((r) => (r[i] ?? "").length)));
      const fmt = (cols: readonly string[]) =>
        cols.map((c, i) => (i === 0 ? c.padEnd(widths[i] ?? 0) : c.padStart(widths[i] ?? 0))).join("  ");
      const lines = [fmt(headers), widths.map((w) => "-".repeat(w)).join("  "), ...rows.map(fmt)];
      const metricLines = Object.values(models)
        .filter((s) => Object.keys(s.metricAverages).length > 0)
        .map(
          (s) =>
            `  ${s.model}: ${Object.entries(s.metricAverages)
              .sort(([a], [b]) => a.localeCompare(b))
              .map(([k, v]) => `${k}=${v.toFixed(3)}`)
              .join(", ")}`,
        );
      if (metricLines.length > 0) {
        lines.push("", "Metrics:", ...metricLines);
      }
      return lines.join("\n");
    },
    saveJsonl: async (filePath) => {
      await fs.mkdir(path.dirname(filePath), { recursive: true });
      const content = results.map((t) => JSON.stringify(serializeWireRecord(t))).join("\n") + (results.length > 0 ? "\n" : "");
      await fs.writeFile(filePath, content, "utf8");
      return filePath;
    },
  };
};

const splitMessages = (messages: readonly ChatMessage[]): { prompt: ChatMessage[]; output: ChatMessage[] } => {
  let idx = messages.length;
  while (idx > 0 && messages[idx - 1]?.role === "assistant") {
    idx -= 1;
  }
  return {
    prompt: messages.slice(0, idx).map((m) => structuredClone(m)),
    output: messages.slice(idx).map((m) => structuredClone(m)),
  };
};

export const toSftRecords = (
  trajectories: readonly Trajectory[],
  options: { minReward?: number } = {},
): Trajectory[] => {
  const minReward = options.minReward ?? 0.8;
  return trajectories
    .filter((t) => {
      const failed = t.metadata.finish_reason === "error" || t.metadata.finish_reason === "timeout";
      return !failed && (t.messages?.length ?? 0) > 0 && (t.scores.reward ?? 0) >= minReward;
    })
    .map((t) => structuredClone(t));
};

export const toDpoPairs = (
  trajectories: readonly Trajectory[],
  options: { minMargin?: number } = {},
): DpoPairRecord[] => {
  const minMargin = options.minMargin ?? 0.2;
  const byTask = new Map<string, Trajectory[]>();

  for (const t of trajectories) {
    const failed = t.metadata.finish_reason === "error" || t.metadata.finish_reason === "timeout";
    if (failed || !t.messages || t.messages.length === 0) continue;
    const key =
      (typeof t.metadata.task_id === "string" && t.metadata.task_id) ||
      (typeof t.groupId === "string" && t.groupId) ||
      (typeof t.sessionId === "string" && t.sessionId) ||
      "default";
    const list = byTask.get(key) ?? [];
    list.push(t);
    byTask.set(key, list);
  }

  const pairs: DpoPairRecord[] = [];
  for (const [taskKey, group] of byTask.entries()) {
    if (group.length < 2) continue;
    const ranked = [...group].sort((a, b) => (a.scores.reward ?? 0) - (b.scores.reward ?? 0));
    const worst = ranked[0];
    const best = ranked[ranked.length - 1];
    if (!worst || !best) continue;
    const margin = (best.scores.reward ?? 0) - (worst.scores.reward ?? 0);
    if (margin < minMargin) continue;
    const bestSplit = splitMessages(best.messages ?? []);
    const worstSplit = splitMessages(worst.messages ?? []);
    if (bestSplit.output.length === 0 || worstSplit.output.length === 0) continue;
    pairs.push({
      prompt: bestSplit.prompt.length > 0 ? bestSplit.prompt : worstSplit.prompt,
      chosen: bestSplit.output,
      rejected: worstSplit.output,
      groupId: taskKey,
      metadata: {
        task_id: taskKey,
        chosen_reward: best.scores.reward ?? 0,
        rejected_reward: worst.scores.reward ?? 0,
        margin: Math.round(margin * 1e6) / 1e6,
      },
    });
  }

  return pairs;
};
