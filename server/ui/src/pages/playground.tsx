import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent, type KeyboardEvent as ReactKeyboardEvent } from "react";

import type { Artifact, ChatMessage, Checkpoint, MediaMime, Project, SampleResult, Tensor, TopLogprob, TrainableModel, Trainer, TrainerOp, TrainerSample } from "@sdk/generated/models.js";

import { IconCheck, IconChevron, IconClose, IconCopy, IconPaperclip, IconPlay, IconPlayground, IconStop } from "../components/icons.js";
import { Badge, Banner, Card, Empty, ErrorBanner, Segmented, StatusBadge, useToast } from "../components/ui.js";
import { APIError, CODEC, convertKeys, errorMessage, streamSampleOp, uploadMedia, useApi, type Api } from "../lib/api.js";
import { bytes, compact, int, usd } from "../lib/format.js";
import { safeUrl, useLocation } from "../lib/router.js";

// ------------------------------------------------------------ pure helpers

export type TargetKind = "checkpoint" | "artifact" | "model";

export interface PlaygroundTarget {
  kind: TargetKind;
  id: string;
}

export interface CheckpointOption {
  id: string;
  label: string;
  source: "trainer" | "run";
  model?: string | undefined;
}

export interface PlaygroundAttachment {
  id: string;
  kind: "image" | "audio";
  mime?: MediaMime | undefined;
  name: string;
  size: number;
  previewUrl?: string | undefined;
  mediaId?: string | undefined;
  part: Record<string, unknown>;
}

export interface TopLogprobEntry {
  tokenId: number;
  logprob: number;
  prob: number;
  text?: string | undefined;
}

export interface TokenEntry {
  index: number;
  tokenId: number;
  text: string;
  logprob: number;
  prob: number;
  topLogprobs: TopLogprobEntry[];
}

export interface SlotReply {
  loading: boolean;
  streaming?: boolean | undefined;
  stopped?: boolean | undefined;
  error?: string | undefined;
  content: string;
  thinking: string | null;
  finishReason?: TrainerSample["finishReason"] | undefined;
  tokens: TokenEntry[];
  sampledTokens?: number | undefined;
  computeMs?: number | null | undefined;
}

export interface ChatTurn {
  id: string;
  userText: string;
  attachments: PlaygroundAttachment[];
  userContent: string | Array<Record<string, unknown>>;
  replies: Partial<Record<"A" | "B", SlotReply>>;
}

export const MAX_IMAGE_BYTES = 5 * 1024 * 1024;
export const MAX_AUDIO_BYTES = 10 * 1024 * 1024;

const IMAGE_MIMES = new Set(["image/png", "image/jpeg", "image/webp"]);
const AUDIO_MIMES = new Set(["audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"]);

/** Validates a local image (PNG/JPEG/WebP <= 5 MiB) or audio (WAV <= 10 MiB) attachment. */
export const validateAttachment = (
  file: Pick<File, "name" | "type" | "size">,
): { ok: true; kind: "image" | "audio"; mime: MediaMime } | { ok: false; error: string } => {
  const lower = file.name.toLowerCase();
  const mime = file.type.toLowerCase();
  const opaqueMime = !mime || mime === "application/octet-stream";
  const isImage = IMAGE_MIMES.has(mime) || (opaqueMime && /\.(png|jpe?g|webp)$/.test(lower));
  const isAudio = AUDIO_MIMES.has(mime) || (opaqueMime && /\.wav$/.test(lower));

  if (file.size <= 0) {
    return { ok: false, error: `${file.name} is empty.` };
  }

  if (isImage) {
    if (file.size > MAX_IMAGE_BYTES) {
      return { ok: false, error: `${file.name} is ${bytes(file.size)}; images must be at most 5 MB.` };
    }
    const resolved: MediaMime = IMAGE_MIMES.has(mime)
      ? (mime as MediaMime)
      : lower.endsWith(".png")
        ? "image/png"
        : lower.endsWith(".webp")
          ? "image/webp"
          : "image/jpeg";
    return { ok: true, kind: "image", mime: resolved };
  }

  if (isAudio) {
    if (file.size > MAX_AUDIO_BYTES) {
      return { ok: false, error: `${file.name} is ${bytes(file.size)}; WAV audio must be at most 10 MB.` };
    }
    return { ok: true, kind: "audio", mime: "audio/wav" };
  }

  return { ok: false, error: `${file.name}: unsupported file type. Choose PNG, JPEG, WebP, or WAV.` };
};

/** Reads a validated File via FileReader into an OpenAI-compatible multimodal content part. */
export const readAttachment = (file: File): Promise<PlaygroundAttachment> =>
  new Promise((resolve, reject) => {
    const check = validateAttachment(file);
    if (!check.ok) {
      reject(new Error(check.error));
      return;
    }
    const reader = new FileReader();
    reader.onerror = () => reject(new Error(`Failed to read ${file.name}.`));
    reader.onload = () => {
      const dataUrl = typeof reader.result === "string" ? reader.result : "";
      const comma = dataUrl.indexOf(",");
      const base64 = comma >= 0 ? dataUrl.slice(comma + 1) : dataUrl;
      const id = `att_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
      if (check.kind === "image") {
        const normalizedUrl = `data:${check.mime};base64,${base64}`;
        resolve({
          id,
          kind: "image",
          mime: check.mime,
          name: file.name,
          size: file.size,
          previewUrl: normalizedUrl,
          part: { type: "image_url", image_url: { url: normalizedUrl } },
        });
        return;
      }
      resolve({
        id,
        kind: "audio",
        mime: check.mime,
        name: file.name,
        size: file.size,
        part: { type: "input_audio", input_audio: { data: base64, format: "wav" } },
      });
    };
    reader.readAsDataURL(file);
  });

const inlineBase64Of = (att: PlaygroundAttachment): string => {
  if (att.kind === "image") {
    const url = (att.part.image_url as { url?: unknown } | undefined)?.url;
    if (typeof url === "string") {
      const comma = url.indexOf(",");
      return comma >= 0 ? url.slice(comma + 1) : "";
    }
    return "";
  }
  const data = (att.part.input_audio as { data?: unknown } | undefined)?.data;
  return typeof data === "string" ? data : "";
};

/**
 * Validates, reads, and uploads a local image/WAV attachment once via `POST /v1/media`,
 * returning a compact `grad://media/<id>` or `media_id` content part. Falls back to inline
 * base64 when the upload endpoint is unavailable on the server.
 */
export const uploadAttachment = async (
  api: Pick<Api, "client">,
  file: File,
  signal?: AbortSignal,
): Promise<PlaygroundAttachment> => {
  const att = await readAttachment(file);
  const base64 = inlineBase64Of(att);
  const mime: MediaMime = att.mime ?? (att.kind === "audio" ? "audio/wav" : "image/png");
  if (!base64) return att;

  try {
    const media = await uploadMedia(api, att.kind, mime, base64, signal);
    if (att.kind === "image") {
      return {
        ...att,
        mediaId: media.id,
        part: { type: "image_url", image_url: { url: `grad://media/${media.id}` } },
      };
    }
    return {
      ...att,
      mediaId: media.id,
      part: { type: "input_audio", input_audio: { media_id: media.id, format: "wav" } },
    };
  } catch (err) {
    if (signal?.aborted) throw err;
    if (err instanceof APIError && (err.status === 400 || err.status === 413 || err.status === 422)) {
      throw err;
    }
    return att;
  }
};

/** Separates `<think>...</think>` blocks or explicit `reasoningContent` from the visible assistant reply. */
export const splitThinking = (content: string, reasoningContent?: string | null): { thinking: string | null; answer: string } => {
  const parts: string[] = [];
  if (reasoningContent && reasoningContent.trim()) parts.push(reasoningContent.trim());

  let answer = content;
  const thinkRe = /<think>([\s\S]*?)(?:<\/think>|$)/gi;
  let match: RegExpExecArray | null;
  let found = false;
  while ((match = thinkRe.exec(content)) !== null) {
    found = true;
    const inner = (match[1] ?? "").trim();
    if (inner) parts.push(inner);
  }
  if (found) {
    answer = content.replace(thinkRe, "").trim();
  }
  return { thinking: parts.length > 0 ? parts.join("\n\n") : null, answer };
};

export const probTone = (prob: number): "high" | "mid" | "low" => (prob >= 0.7 ? "high" : prob >= 0.3 ? "mid" : "low");

/** Segments `text` cleanly across `count` tokens so concatenated pills match `text` when server token strings aren't provided. */
const segmentTextForTokens = (text: string, count: number, tokenIds: Int32Array): string[] => {
  if (count <= 0) return [];
  if (count === 1) return [text || `#${tokenIds[0] ?? 0}`];
  if (!text) return Array.from({ length: count }, (_, i) => `#${tokenIds[i] ?? 0}`);

  const units = text.match(/\s*\S+|\s+/g) ?? [text];
  if (units.length === count) return units;

  const out: string[] = [];
  let pos = 0;
  for (let i = 0; i < count; i++) {
    const remaining = count - i;
    const left = text.length - pos;
    if (left <= 0) {
      out.push(`#${tokenIds[i] ?? 0}`);
      continue;
    }
    const take = i === count - 1 ? left : Math.max(1, Math.round(left / remaining));
    out.push(text.slice(pos, pos + take));
    pos += take;
  }
  return out;
};

/** Browser-safe little-endian base64 tensor decoder (int32 / float32). */
const decodeTensor = (tensor: Tensor): Int32Array | Float32Array => {
  const bin = atob(tensor.b64);
  if (bin.length % 4 !== 0) throw new Error(`Invalid ${tensor.dtype} tensor byte length ${bin.length}`);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const view = new DataView(bytes.buffer);
  const n = bytes.length / 4;
  if (tensor.dtype === "int32") {
    const out = new Int32Array(n);
    for (let i = 0; i < n; i++) out[i] = view.getInt32(i * 4, true);
    return out;
  }
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = view.getFloat32(i * 4, true);
  return out;
};

/** Decodes a TrainerSample's int32 tokens, float32 logprobs, and optional topLogprobs into inspector entries. */
export const decodeSampleTokens = (sample: TrainerSample): TokenEntry[] => {
  if (!sample.tokens?.b64 || !sample.logprobs?.b64) return [];
  let ids: Int32Array;
  let lps: Float32Array;
  try {
    ids = decodeTensor(sample.tokens) as Int32Array;
    lps = decodeTensor(sample.logprobs) as Float32Array;
  } catch {
    return [];
  }
  const n = Math.min(ids.length, lps.length);
  if (n === 0) return [];

  const maybeTexts = (sample as TrainerSample & { tokenTexts?: string[] }).tokenTexts;
  const labels = Array.isArray(maybeTexts) && maybeTexts.length >= n ? maybeTexts : segmentTextForTokens(sample.text, n, ids);

  const out: TokenEntry[] = [];
  for (let i = 0; i < n; i++) {
    const tokenId = ids[i] ?? 0;
    const logprob = lps[i] ?? 0;
    const prob = Number.isFinite(logprob) ? Math.min(1, Math.max(0, Math.exp(logprob))) : 0;
    const rawTop = sample.topLogprobs?.[i] ?? [];
    const topLogprobs: TopLogprobEntry[] = rawTop.slice(0, 5).map((alt: TopLogprob & { text?: string }) => ({
      tokenId: alt.tokenId,
      logprob: alt.logprob,
      prob: Number.isFinite(alt.logprob) ? Math.min(1, Math.max(0, Math.exp(alt.logprob))) : 0,
      text: alt.text ?? (alt.tokenId === tokenId ? labels[i] : undefined),
    }));
    out.push({
      index: i,
      tokenId,
      text: labels[i] ?? `#${tokenId}`,
      logprob,
      prob,
      topLogprobs,
    });
  }
  return out;
};

/** Builds multi-turn ChatMessage array for one slot's conversation history plus the new user message. */
export const buildMessages = (
  systemPrompt: string,
  turns: ChatTurn[],
  slot: "A" | "B",
  userContent: string | Array<Record<string, unknown>>,
): ChatMessage[] => {
  const messages: ChatMessage[] = [];
  if (systemPrompt.trim()) messages.push({ role: "system", content: systemPrompt.trim() });
  for (const t of turns) {
    const reply = t.replies[slot];
    if (!reply || reply.loading || reply.error) continue;
    messages.push({ role: "user", content: t.userContent });
    messages.push({ role: "assistant", content: reply.content });
  }
  messages.push({ role: "user", content: userContent });
  return messages;
};

const formatTokenDisplay = (text: string): string => text.replace(/\n/g, "↵\n");

export interface PlaygroundExample {
  label: string;
  prompt: string;
  compare?: boolean;
}

export const PLAYGROUND_EXAMPLES: readonly PlaygroundExample[] = [
  {
    label: "Reasoning / Math",
    prompt: "Solve step by step: A train travels 180 km in 2.5 hours, then 120 km in 1.5 hours. What is its average speed?",
  },
  {
    label: "JSON Output",
    prompt: "Extract name, role, and skills as valid JSON only from: 'Maya Chen is a Staff ML Engineer specializing in PyTorch, Triton, and RLHF.'",
  },
  {
    label: "Explain Code",
    prompt:
      "Explain what this Python decorator does and list one edge case:\ndef once(fn):\n    done, val = False, None\n    def wrap(*a, **kw):\n        nonlocal done, val\n        if not done:\n            done, val = True, fn(*a, **kw)\n        return val\n    return wrap",
  },
  {
    label: "Compare A vs B",
    prompt: "Summarize the trade-offs between LoRA rank 8 and rank 64 in 3 concise bullet points.",
    compare: true,
  },
];

export interface PythonSnippetInput {
  project?: string;
  target: PlaygroundTarget;
  baseModel?: string | null | undefined;
  hotSwapWeights?: string | undefined;
  attachments?: readonly PlaygroundAttachment[] | undefined;
  systemPrompt: string;
  turns: ChatTurn[];
  draft: string;
  temperature: number;
  topP: number;
  topK: string;
  maxTokens: number;
  topLogprobs: number;
  maxCostUsd: number;
  idleTimeoutS: number;
}

/** Resolves the base catalog model id for a model, artifact, or checkpoint target when known. */
export const resolveTargetBaseModel = (
  target: PlaygroundTarget,
  artifacts: readonly Artifact[],
  checkpoints: readonly CheckpointOption[],
  trainer?: Trainer | null,
): string | null => {
  const id = target.id.trim();
  if (!id) return null;
  if (target.kind === "model") return id;
  if (target.kind === "artifact") {
    const fromList = artifacts.find((a) => a.id === id)?.baseModel;
    if (fromList) return fromList;
    return trainer && trainer.fromArtifact === id ? trainer.model : null;
  }
  const fromList = checkpoints.find((c) => c.id === id)?.model;
  if (fromList) return fromList;
  return trainer && trainer.fromCheckpoint === id ? trainer.model : null;
};

/** Wire `weights` selector for a Playground target (`"base"`, `"checkpoint:<id>"`, or `"artifact:<id>"`). */
export const targetWeights = (target: PlaygroundTarget): string => {
  const id = target.id.trim();
  if (target.kind === "checkpoint") return `checkpoint:${id}`;
  if (target.kind === "artifact") return `artifact:${id}`;
  return "base";
};

const isSessionActive = (trainer: Trainer | null): boolean => Boolean(trainer && trainer.status !== "closed" && trainer.status !== "failed");

/** Clamps `maxTokens` below the trainer's `maxSeqLen` when known so small-context models (e.g. 512) always leave room for the prompt. */
export const clampPlaygroundMaxTokens = (requested: number, maxSeqLen?: number | null): number => {
  const bounded = Math.max(1, Math.min(8192, Math.round(requested)));
  if (!maxSeqLen || maxSeqLen <= 1 || bounded < maxSeqLen) return bounded;
  return Math.max(1, Math.min(8192, Math.floor(maxSeqLen / 2)));
};

/** True when `target` differs from the warm session's initially loaded weights (requires `weights` hot-swap). */
export const isHotSwappedTarget = (target: PlaygroundTarget, trainer: Trainer | null): boolean => {
  if (!trainer || !isSessionActive(trainer)) return false;
  const id = target.id.trim();
  if (!id) return false;
  if (target.kind === "checkpoint") return trainer.fromCheckpoint !== id;
  if (target.kind === "artifact") return trainer.fromArtifact !== id;
  return Boolean(trainer.fromCheckpoint || trainer.fromArtifact);
};

/** True when Compare A/B targets resolve to the same base model and can share Slot A's single warm GPU session. */
export const canShareWarmSession = (
  compare: boolean,
  targetA: PlaygroundTarget,
  targetB: PlaygroundTarget,
  artifacts: readonly Artifact[],
  checkpoints: readonly CheckpointOption[],
  trainerA: Trainer | null,
): boolean => {
  if (!compare) return false;
  const baseA = resolveTargetBaseModel(targetA, artifacts, checkpoints, trainerA);
  const baseB = resolveTargetBaseModel(targetB, artifacts, checkpoints, null);
  return Boolean(baseA && baseB && baseA === baseB);
};

/** Builds a runnable Phase 11 Python snippet for the current Playground state; never embeds session credentials. */
export const buildPythonSnippet = (input: PythonSnippetInput): string => {
  const targetId = input.target.id.trim() || "qwen/qwen3-8b";
  const openBase = input.hotSwapWeights && input.baseModel ? input.baseModel : null;
  const targetArg = openBase
    ? JSON.stringify(openBase)
    : input.target.kind === "checkpoint"
      ? `checkpoint=${JSON.stringify(targetId)}`
      : JSON.stringify(targetId);

  const uploads: Array<{ varName: string; kind: "image" | "audio"; name: string }> = [];
  const registerUpload = (att: Pick<PlaygroundAttachment, "kind" | "name">): string => {
    const idx = uploads.length + 1;
    const varName = att.kind === "image" ? `img_${idx}` : `aud_${idx}`;
    uploads.push({ varName, kind: att.kind, name: att.name });
    return varName;
  };

  const formatUserContent = (text: string, atts: readonly PlaygroundAttachment[]): string => {
    if (atts.length === 0) return JSON.stringify(text);
    const parts: string[] = [];
    if (text) parts.push(`{"type": "text", "text": ${JSON.stringify(text)}}`);
    for (const att of atts) {
      parts.push(`${registerUpload(att)}.to_content_part()`);
    }
    return `[${parts.join(", ")}]`;
  };

  const messageLines: string[] = [];
  let hasUserMessage = false;
  if (input.systemPrompt.trim()) {
    messageLines.push(`{"role": "system", "content": ${JSON.stringify(input.systemPrompt.trim())}},`);
  }
  for (const t of input.turns) {
    const reply = t.replies.A;
    if (!reply || reply.loading || reply.error) continue;
    hasUserMessage = true;
    messageLines.push(`{"role": "user", "content": ${formatUserContent(t.userText, t.attachments)}},`);
    messageLines.push(`{"role": "assistant", "content": ${JSON.stringify(reply.content)}},`);
  }
  const pendingAtts = input.attachments ?? [];
  if (input.draft.trim() || pendingAtts.length > 0 || !hasUserMessage) {
    messageLines.push(`{"role": "user", "content": ${formatUserContent(input.draft.trim() || (pendingAtts.length > 0 ? "" : "Hello!"), pendingAtts)}},`);
  }

  const sampleArgs = [
    `max_tokens=${Math.max(1, Math.min(8192, Math.round(input.maxTokens)))}`,
    `temperature=${Number(input.temperature.toFixed(2))}`,
    `top_p=${Number(input.topP.toFixed(2))}`,
  ];
  const parsedTopK = input.topK.trim() ? Math.max(1, Math.min(1000, Math.round(Number(input.topK)))) : undefined;
  if (parsedTopK !== undefined && Number.isFinite(parsedTopK)) {
    sampleArgs.push(`top_k=${parsedTopK}`);
  }
  if (input.topLogprobs > 0) {
    sampleArgs.push(`top_logprobs=${input.topLogprobs}`);
  }
  if (input.hotSwapWeights) {
    sampleArgs.push(`weights=${JSON.stringify(input.hotSwapWeights)}`);
  }

  const clientLine = `with grad.Grad(${input.project ? `project=${JSON.stringify(input.project)}` : ""}) as client:`;
  const openLine = `    with client.open_sampler(${targetArg}, max_cost_usd=${Math.max(0.01, input.maxCostUsd)}, idle_timeout_s=${Math.min(900, Math.max(30, Math.round(input.idleTimeoutS)))}) as sampler:`;
  const streamLines = [
    `        with sampler.sample_stream([{"messages": messages}], ${sampleArgs.join(", ")}) as stream:`,
    '            for delta in stream:',
    '                print(delta.text, end="", flush=True)',
    "            print()",
    "            out = stream.result()",
  ];

  if (uploads.length > 0) {
    const uploadLines = uploads.map(
      (u) => `    ${u.varName} = grad.${u.kind === "image" ? "Image" : "Audio"}.upload(client, ${JSON.stringify(u.name)})`,
    );
    const indentedMessages = messageLines.map((line) => `        ${line}`).join("\n");
    return [
      "# Uses GRADIATED_API_KEY (or `grad login` credentials) — never hardcode secrets.",
      "import grad",
      "",
      clientLine,
      ...uploadLines,
      "    messages = [",
      indentedMessages,
      "    ]",
      openLine,
      ...streamLines,
    ].join("\n");
  }

  const indentedMessages = messageLines.map((line) => `    ${line}`).join("\n");
  return [
    "# Uses GRADIATED_API_KEY (or `grad login` credentials) — never hardcode secrets.",
    "import grad",
    "",
    "messages = [",
    indentedMessages,
    "]",
    "",
    clientLine,
    openLine,
    ...streamLines,
  ].join("\n");
};

const targetLabel = (t: PlaygroundTarget): string => `${t.kind}: ${t.id}`;

const sleep = (ms: number, signal?: AbortSignal): Promise<void> =>
  new Promise((resolve) => {
    if (signal?.aborted) {
      resolve();
      return;
    }
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        resolve();
      },
      { once: true },
    );
  });

// ------------------------------------------------------------ slot state

interface SlotState {
  target: PlaygroundTarget;
  trainer: Trainer | null;
  hotSwapped: boolean;
  starting: boolean;
  closing: boolean;
  sending: boolean;
  error: unknown;
  pendingSwitch: PlaygroundTarget | null;
}

const emptySlot = (target: PlaygroundTarget): SlotState => ({
  target,
  trainer: null,
  hotSwapped: false,
  starting: false,
  closing: false,
  sending: false,
  error: null,
  pendingSwitch: null,
});

// ------------------------------------------------------------ page

export const PlaygroundPage = ({ pollMs = 400 }: { pollMs?: number }) => {
  const api = useApi();
  const toast = useToast();
  const { query } = useLocation();

  const initialTargetA = useMemo<PlaygroundTarget>(() => {
    const ckpt = query.get("checkpoint");
    if (ckpt) return { kind: "checkpoint", id: ckpt };
    const art = query.get("artifact");
    if (art) return { kind: "artifact", id: art };
    const model = query.get("model");
    if (model) return { kind: "model", id: model };
    return { kind: "model", id: "" };
  }, [query]);

  const [compare, setCompare] = useState(() => query.get("compare") === "1");
  const [projects, setProjects] = useState<Project[] | null>();
  // Only send an explicit choice. The server infers a sole project at creation time.
  const [project, setProject] = useState("");
  const [projectRevision, setProjectRevision] = useState(0);
  const projectReady = projects !== undefined && (!projects || projects.length < 2 || Boolean(project));

  const [models, setModels] = useState<TrainableModel[]>([]);
  const [artifacts, setArtifacts] = useState<Artifact[]>([]);
  const [checkpoints, setCheckpoints] = useState<CheckpointOption[]>([]);
  const [loadingTargets, setLoadingTargets] = useState(true);

  const [slotA, setSlotA] = useState<SlotState>(() => emptySlot(initialTargetA));
  const [slotB, setSlotB] = useState<SlotState>(() => emptySlot({ kind: "model", id: "" }));

  const [systemPrompt, setSystemPrompt] = useState("");
  const [temperature, setTemperature] = useState(0.7);
  const [topP, setTopP] = useState(0.95);
  const [topK, setTopK] = useState("");
  const [maxTokens, setMaxTokens] = useState(512);
  const [topLogprobs, setTopLogprobs] = useState<0 | 5>(5);
  const [maxCostUsd, setMaxCostUsd] = useState(1.0);
  const [idleTimeoutS, setIdleTimeoutS] = useState(300);

  const [draft, setDraft] = useState("");
  const [attachments, setAttachments] = useState<PlaygroundAttachment[]>([]);
  const [uploadingAttachments, setUploadingAttachments] = useState(false);
  const [attachError, setAttachError] = useState<string | null>(null);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [copiedSnippet, setCopiedSnippet] = useState(false);

  const promptRef = useRef<HTMLTextAreaElement>(null);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const abortRef = useRef<AbortController | null>(null);
  const turnAbortRef = useRef<AbortController | null>(null);
  const seqRef = useRef<{ A: number; B: number }>({ A: 1, B: 1 });
  const genRef = useRef<{ A: number; B: number }>({ A: 0, B: 0 });
  const sendingRef = useRef(false);
  const startingRef = useRef<{ A: Promise<Trainer | null> | null; B: Promise<Trainer | null> | null }>({ A: null, B: null });
  const slotRef = useRef<{ A: SlotState; B: SlotState }>({ A: slotA, B: slotB });
  slotRef.current = { A: slotA, B: slotB };
  const artifactsRef = useRef<Artifact[]>(artifacts);
  artifactsRef.current = artifacts;
  const checkpointsRef = useRef<CheckpointOption[]>(checkpoints);
  checkpointsRef.current = checkpoints;

  useEffect(() => {
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    return () => {
      clearTimeout(copyTimerRef.current);
      turnAbortRef.current?.abort();
      ctrl.abort();
      genRef.current.A += 1;
      genRef.current.B += 1;
      const toClose = new Set<string>();
      for (const key of ["A", "B"] as const) {
        const active = slotRef.current[key].trainer;
        if (isSessionActive(active) && active) {
          toClose.add(active.id);
        }
      }
      for (const id of toClose) {
        void api.client.closeTrainer(id, { abort: true }).catch(() => {});
      }
    };
  }, [api]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (slotRef.current.A.pendingSwitch) setSlotA((s) => ({ ...s, pendingSwitch: null }));
      if (slotRef.current.B.pendingSwitch) setSlotB((s) => ({ ...s, pendingSwitch: null }));
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    const ctrl = new AbortController();
    setProjects(undefined);
    setProject("");
    void api.client.listProjects({}, { signal: ctrl.signal, timeoutMs: 5000, maxRetries: 0 }).then(
      (index) => {
        if (!ctrl.signal.aborted) setProjects(index.projects ?? null);
      },
      (error: unknown) => {
        if (ctrl.signal.aborted) return;
        // Older servers have no project routes. For other failures, allow manual entry.
        const unsupported = error instanceof APIError && (error.status === 404 || error.status === 501);
        setProjects(unsupported ? [] : null);
      },
    );
    return () => ctrl.abort();
  }, [api, projectRevision]);

  // Load models, peft_lora artifacts, and unexpired checkpoints (trainer + recent runs).
  useEffect(() => {
    const ctrl = new AbortController();
    const nowMs = Date.now();
    const load = async () => {
      setLoadingTargets(true);
      const [modelsRes, artifactsRes, trainersRes, runsRes] = await Promise.all([
        api.client.listBaseModels({ signal: ctrl.signal }).catch(() => ({ data: [] as TrainableModel[] })),
        api.client.listArtifacts({ limit: 100 }, { signal: ctrl.signal }).catch(() => ({ data: [] as Artifact[], nextCursor: null })),
        api.client.listTrainers({ limit: 50 }, { signal: ctrl.signal }).catch(() => ({ data: [] as Trainer[], nextCursor: null })),
        api.client.listRuns({ limit: 5 }, { signal: ctrl.signal }).catch(() => ({ data: [], nextCursor: null })),
      ]);
      if (ctrl.signal.aborted) return;

      const llms = modelsRes.data.filter((m) => m.family === "llm");
      const loraArts = artifactsRes.data.filter((a) => a.format === "peft_lora");

      const ckptMap = new Map<string, CheckpointOption>();
      for (const t of trainersRes.data) {
        if (t.lastCheckpoint && !ckptMap.has(t.lastCheckpoint)) {
          ckptMap.set(t.lastCheckpoint, {
            id: t.lastCheckpoint,
            label: `${t.name} · step ${int(t.step)} (${t.model})`,
            source: "trainer",
            model: t.model,
          });
        }
      }

      const candidateRuns = runsRes.data.filter((r) => r.currentStep > 0).slice(0, 3);
      const runCkpts = await Promise.all(
        candidateRuns.map((r) =>
          api.client
            .listRunCheckpoints(r.id, { limit: 10 }, { signal: ctrl.signal })
            .then((p) => ({ run: r, data: p.data }))
            .catch(() => ({ run: r, data: [] as Checkpoint[] })),
        ),
      );
      if (ctrl.signal.aborted) return;

      for (const { run, data } of runCkpts) {
        for (const c of data) {
          if (c.expiresAt && Date.parse(c.expiresAt) <= nowMs) continue;
          if (!ckptMap.has(c.id)) {
            ckptMap.set(c.id, {
              id: c.id,
              label: `${run.name} · step ${int(c.step)}${c.best ? " (best)" : c.final ? " (final)" : ""}`,
              source: "run",
              model: run.resolvedConfig.model,
            });
          }
        }
      }

      const ckptList = [...ckptMap.values()];
      setModels(llms);
      setArtifacts(loraArts);
      setCheckpoints(ckptList);
      setLoadingTargets(false);

      // Default Target A / B if unset.
      const defaultA: PlaygroundTarget | null = llms[0]
        ? { kind: "model", id: llms[0].id }
        : loraArts[0]
          ? { kind: "artifact", id: loraArts[0].id }
          : ckptList[0]
            ? { kind: "checkpoint", id: ckptList[0].id }
            : null;
      const defaultB: PlaygroundTarget | null = llms[1]
        ? { kind: "model", id: llms[1].id }
        : loraArts[0]
          ? { kind: "artifact", id: loraArts[0].id }
          : defaultA;

      if (defaultA) {
        setSlotA((s) => (s.target.id ? s : { ...s, target: defaultA }));
      }
      if (defaultB) {
        setSlotB((s) => (s.target.id ? s : { ...s, target: defaultB }));
      }
    };
    void load();
    return () => ctrl.abort();
  }, [api]);

  const setSlot = useCallback((key: "A" | "B", updater: (prev: SlotState) => SlotState) => {
    if (key === "A") setSlotA(updater);
    else setSlotB(updater);
  }, []);

  const pollSession = useCallback(
    async (key: "A" | "B", initial: Trainer, gen: number, until: "ready" | "closed" = "ready"): Promise<Trainer> => {
      let current = initial;
      const signal = abortRef.current?.signal;
      for (let i = 0; i < 300; i++) {
        if (signal?.aborted || genRef.current[key] !== gen) return current;
        if (current.status === "failed" || current.status === "closed") return current;
        if (until === "ready" && current.status === "ready" && !current.closing) return current;
        await sleep(pollMs, signal);
        if (signal?.aborted || genRef.current[key] !== gen) return current;
        current = await api.client.getTrainer(current.id, { signal });
        if (signal?.aborted || genRef.current[key] !== gen) return current;
        seqRef.current[key] = current.nextSeq;
        setSlot(key, (s) => (s.trainer?.id === current.id ? { ...s, trainer: current } : s));
      }
      return current;
    },
    [api, pollMs, setSlot],
  );

  const startSession = useCallback(
    async (key: "A" | "B"): Promise<Trainer | null> => {
      const inflight = startingRef.current[key];
      if (inflight) return inflight;

      const state = slotRef.current[key];
      const target = state.target;
      if (!target.id.trim()) {
        setSlot(key, (s) => ({ ...s, error: new Error("Select a checkpoint, artifact, or model first.") }));
        return null;
      }

      const gen = genRef.current[key];
      const run = (async (): Promise<Trainer | null> => {
        setSlot(key, (s) => ({ ...s, starting: true, hotSwapped: false, error: null, pendingSwitch: null }));
        try {
          const created = await api.client.createTrainer(
            {
              mode: "sample",
              ...(project && { project }),
              ...(target.kind === "checkpoint"
                ? { fromCheckpoint: target.id.trim() }
                : target.kind === "artifact"
                  ? { fromArtifact: target.id.trim() }
                  : { model: target.id.trim() }),
              maxCostUsd: Math.max(0.01, maxCostUsd),
              idleTimeoutS: Math.min(900, Math.max(30, Math.round(idleTimeoutS))),
              name: `playground-${key.toLowerCase()}`,
            },
            { signal: abortRef.current?.signal },
          );
          if (abortRef.current?.signal.aborted || genRef.current[key] !== gen) {
            void api.client.closeTrainer(created.id, { abort: true }).catch(() => {});
            return null;
          }
          seqRef.current[key] = created.nextSeq;
          setSlot(key, (s) => ({ ...s, trainer: created }));

          const ready = await pollSession(key, created, gen);
          if (abortRef.current?.signal.aborted || genRef.current[key] !== gen) return null;
          setSlot(key, (s) => (s.trainer?.id === ready.id ? { ...s, trainer: ready, starting: false } : { ...s, starting: false }));
          if (ready.status === "failed") {
            setSlot(key, (s) => ({ ...s, error: new Error(ready.error ?? "Session failed while loading.") }));
            return null;
          }
          return ready;
        } catch (e) {
          if (!abortRef.current?.signal.aborted && genRef.current[key] === gen) {
            if (!project && e instanceof APIError && e.status === 422) {
              setProjectRevision((revision) => revision + 1);
            }
            setSlot(key, (s) => ({ ...s, starting: false, error: e }));
          }
          return null;
        }
      })();
      startingRef.current[key] = run;
      void run.finally(() => {
        if (startingRef.current[key] === run) startingRef.current[key] = null;
      });
      return run;
    },
    [api, idleTimeoutS, maxCostUsd, pollSession, project, setSlot],
  );

  const stopStreaming = useCallback(() => {
    turnAbortRef.current?.abort();
    turnAbortRef.current = null;
    sendingRef.current = false;
    setSlotA((s) => ({ ...s, sending: false }));
    setSlotB((s) => ({ ...s, sending: false }));
    setTurns((prev) =>
      prev.map((t) => {
        const nextReplies = { ...t.replies };
        let changed = false;
        for (const key of ["A", "B"] as const) {
          const r = nextReplies[key];
          if (r && (r.loading || r.streaming)) {
            nextReplies[key] = { ...r, loading: false, streaming: false, stopped: true };
            changed = true;
          }
        }
        return changed ? { ...t, replies: nextReplies } : t;
      }),
    );
  }, []);

  const closeSession = useCallback(
    async (key: "A" | "B", nextTarget?: PlaygroundTarget) => {
      if (sendingRef.current) {
        stopStreaming();
      }
      const gen = ++genRef.current[key];
      startingRef.current[key] = null;
      const current = slotRef.current[key].trainer;
      if (!current) {
        setSlot(key, (s) => ({ ...s, target: nextTarget ?? s.target, starting: false, hotSwapped: false, pendingSwitch: null }));
        return;
      }
      setSlot(key, (s) => ({ ...s, closing: true, sending: false, starting: false, error: null }));
      try {
        const response = await api.client.closeTrainer(current.id, { abort: true });
        if (genRef.current[key] !== gen) return;
        setSlot(key, (s) => ({ ...s, trainer: response }));
        const closed = await pollSession(key, response, gen, "closed");
        if (genRef.current[key] !== gen) return;
        if (isSessionActive(closed)) throw new Error("Session is still closing. Retry Close Session to check again.");

        setSlot(key, (s) => ({
          ...s,
          trainer: nextTarget ? null : closed,
          target: nextTarget ?? s.target,
          hotSwapped: false,
          closing: false,
          pendingSwitch: null,
        }));
        toast(`Closed session ${current.id}`);
      } catch (e) {
        if (genRef.current[key] === gen) setSlot(key, (s) => ({ ...s, closing: false, error: e }));
      }
    },
    [api, pollSession, setSlot, stopStreaming, toast],
  );

  const requestTargetChange = useCallback(
    (key: "A" | "B", next: PlaygroundTarget) => {
      const cur = slotRef.current[key];
      if (isSessionActive(cur.trainer) && cur.trainer) {
        const nextBase = resolveTargetBaseModel(next, artifactsRef.current, checkpointsRef.current, cur.trainer);
        if (nextBase && nextBase === cur.trainer.model) {
          const changed = next.kind !== cur.target.kind || next.id.trim() !== cur.target.id.trim();
          setSlot(key, (s) => ({
            ...s,
            target: next,
            hotSwapped: s.hotSwapped || changed || isHotSwappedTarget(next, cur.trainer),
            error: null,
            pendingSwitch: null,
          }));
          return;
        }
        setSlot(key, (s) => ({ ...s, pendingSwitch: next }));
      } else {
        genRef.current[key] += 1;
        startingRef.current[key] = null;
        setSlot(key, (s) => ({ ...s, target: next, trainer: null, starting: false, hotSwapped: false, error: null, pendingSwitch: null }));
      }
    },
    [setSlot],
  );

  const prevQueryTargetRef = useRef<string>(`${initialTargetA.kind}:${initialTargetA.id}`);
  useEffect(() => {
    const key = `${initialTargetA.kind}:${initialTargetA.id}`;
    if (key === prevQueryTargetRef.current) return;
    prevQueryTargetRef.current = key;
    if (initialTargetA.id) {
      requestTargetChange("A", initialTargetA);
    }
  }, [initialTargetA, requestTargetChange]);

  const onAttachFiles = async (e: ChangeEvent<HTMLInputElement>) => {
    const files = [...(e.target.files ?? [])];
    e.target.value = "";
    if (files.length === 0) return;
    setAttachError(null);
    setUploadingAttachments(true);
    try {
      for (const file of files) {
        try {
          const att = await uploadAttachment(api, file, abortRef.current?.signal);
          if (abortRef.current?.signal.aborted) return;
          setAttachments((prev) => [...prev, att]);
        } catch (err) {
          if (abortRef.current?.signal.aborted) return;
          setAttachError(errorMessage(err));
        }
      }
    } finally {
      if (!abortRef.current?.signal.aborted) setUploadingAttachments(false);
    }
  };

  const baseA = useMemo(
    () => resolveTargetBaseModel(slotA.target, artifacts, checkpoints, slotA.trainer),
    [artifacts, checkpoints, slotA.target, slotA.trainer],
  );
  const sharedSession = useMemo(
    () => canShareWarmSession(compare, slotA.target, slotB.target, artifacts, checkpoints, slotA.trainer) && !isSessionActive(slotB.trainer),
    [artifacts, checkpoints, compare, slotA.target, slotA.trainer, slotB.target, slotB.trainer],
  );
  const activeMaxSeqLen = useMemo(() => {
    const lens: number[] = [];
    if (isSessionActive(slotA.trainer) && slotA.trainer && slotA.trainer.maxSeqLen > 0) {
      lens.push(slotA.trainer.maxSeqLen);
    }
    if (compare && !sharedSession && isSessionActive(slotB.trainer) && slotB.trainer && slotB.trainer.maxSeqLen > 0) {
      lens.push(slotB.trainer.maxSeqLen);
    }
    return lens.length > 0 ? Math.min(...lens) : null;
  }, [compare, sharedSession, slotA.trainer, slotB.trainer]);
  const maxTokensCap = activeMaxSeqLen && activeMaxSeqLen > 1 ? Math.min(8192, activeMaxSeqLen - 1) : 8192;

  useEffect(() => {
    if (!activeMaxSeqLen || activeMaxSeqLen <= 1) return;
    setMaxTokens((cur) => clampPlaygroundMaxTokens(cur, activeMaxSeqLen));
  }, [activeMaxSeqLen]);

  const hotSwapA = isSessionActive(slotA.trainer) && (slotA.hotSwapped || isHotSwappedTarget(slotA.target, slotA.trainer));
  const hotSwapB = !sharedSession && isSessionActive(slotB.trainer) && (slotB.hotSwapped || isHotSwappedTarget(slotB.target, slotB.trainer));

  const ensureTrainerReady = useCallback(
    async (ownerKey: "A" | "B", gen: number): Promise<Trainer | null> => {
      let trainer = slotRef.current[ownerKey].trainer;
      if (!trainer || trainer.status === "closed" || trainer.status === "failed") {
        trainer = await startSession(ownerKey);
      } else if (trainer.status === "queued" || trainer.status === "loading") {
        trainer = await pollSession(ownerKey, trainer, gen);
      }
      return trainer;
    },
    [pollSession, startSession],
  );

  const submitSampleOp = useCallback(
    async (
      ownerKey: "A" | "B",
      trainer: Trainer,
      slotKey: "A" | "B",
      historyBefore: ChatTurn[],
      userContent: string | Array<Record<string, unknown>>,
      weights: string | undefined,
      signal: AbortSignal,
    ): Promise<TrainerOp> => {
      const messages = buildMessages(systemPrompt, historyBefore, slotKey, userContent);
      const parsedTopK = topK.trim() ? Math.max(1, Math.min(1000, Math.round(Number(topK)))) : undefined;
      const sendWithSeq = (seq: number) =>
        api.client.trainerSample(
          trainer.id,
          {
            seq,
            prompts: [{ messages }],
            numSamples: 1,
            maxTokens: clampPlaygroundMaxTokens(maxTokens, trainer.maxSeqLen),
            temperature,
            topP,
            stream: true,
            ...(weights ? { weights } : {}),
            ...(parsedTopK !== undefined && Number.isFinite(parsedTopK) ? { topK: parsedTopK } : {}),
            ...(topLogprobs > 0 ? { topLogprobs } : {}),
          },
          { signal },
        );

      let seq = seqRef.current[ownerKey];
      try {
        const op = await sendWithSeq(seq);
        // Only advance local seq once the server accepted the op so a 4xx rejection never desyncs seq.
        seqRef.current[ownerKey] = Math.max(seqRef.current[ownerKey], (op.seq ?? seq) + 1);
        return op;
      } catch (e) {
        if (signal.aborted) throw e;
        if (e instanceof APIError && (e.status === 409 || e.code === "seq_conflict")) {
          const fresh = await api.client.getTrainer(trainer.id, { signal }).catch(() => null);
          if (fresh) {
            seqRef.current[ownerKey] = fresh.nextSeq;
            seq = fresh.nextSeq;
            const op = await sendWithSeq(seq);
            seqRef.current[ownerKey] = Math.max(seqRef.current[ownerKey], (op.seq ?? seq) + 1);
            return op;
          }
        }
        const definite4xx = e instanceof APIError && e.status >= 400 && e.status < 500 && e.status !== 408 && e.status !== 429;
        if (!definite4xx) {
          const fresh = await api.client.getTrainer(trainer.id, { signal }).catch(() => null);
          if (fresh) seqRef.current[ownerKey] = fresh.nextSeq;
        }
        throw e;
      }
    },
    [api, maxTokens, systemPrompt, temperature, topK, topLogprobs, topP],
  );

  const refreshTrainer = useCallback(
    async (ownerKey: "A" | "B", trainer: Trainer, op: TrainerOp | null, fallbackTokens: number, gen: number, signal?: AbortSignal) => {
      const refreshed = await api.client.getTrainer(trainer.id, signal ? { signal } : undefined).catch(() => null);
      if (abortRef.current?.signal.aborted || genRef.current[ownerKey] !== gen) return;
      if (refreshed) {
        seqRef.current[ownerKey] = refreshed.nextSeq;
        setSlot(ownerKey, (s) => (s.trainer?.id === refreshed.id ? { ...s, trainer: refreshed } : s));
        return;
      }
      if (!op) return;
      setSlot(ownerKey, (s) =>
        s.trainer?.id === trainer.id
          ? {
              ...s,
              trainer: {
                ...s.trainer,
                usage: {
                  tokens: s.trainer.usage.tokens + op.usage.tokens,
                  costUsd: s.trainer.usage.costUsd + op.usage.costUsd,
                  sampledTokens: (s.trainer.usage.sampledTokens ?? 0) + (op.usage.sampledTokens ?? fallbackTokens),
                  promptTokens: (s.trainer.usage.promptTokens ?? 0) + (op.usage.promptTokens ?? 0),
                },
              },
            }
          : s,
      );
    },
    [api, setSlot],
  );

  const resolveSampleOp = useCallback(
    async (
      ownerKey: "A" | "B",
      trainer: Trainer,
      slotKey: "A" | "B",
      turnId: string,
      initialOp: TrainerOp,
      gen: number,
      signal: AbortSignal,
    ): Promise<{ op: TrainerOp | null; tokenCount: number }> => {
      const setReply = (updater: SlotReply | ((prev: SlotReply | undefined) => SlotReply)) =>
        setTurns((prev) =>
          prev.map((t) =>
            t.id === turnId
              ? { ...t, replies: { ...t.replies, [slotKey]: typeof updater === "function" ? updater(t.replies[slotKey]) : updater } }
              : t,
          ),
        );

      let op = initialOp;
      let streamedText = "";
      let streamedTokens = 0;

      try {
        if (op.status === "queued" || op.status === "running") {
          const outcome = await streamSampleOp(
            api,
            trainer.id,
            op.id,
            (delta) => {
              if (signal.aborted || genRef.current[ownerKey] !== gen || delta.index !== 0) return;
              streamedText += delta.deltaText;
              streamedTokens += delta.deltaTokens.length > 0 ? delta.deltaTokens.length : delta.deltaText ? 1 : 0;
              const { thinking, answer } = splitThinking(streamedText);
              setReply({
                loading: true,
                streaming: true,
                content: answer,
                thinking,
                tokens: [],
                sampledTokens: streamedTokens,
              });
            },
            signal,
          );
          if (signal.aborted || genRef.current[ownerKey] !== gen) {
            if (!abortRef.current?.signal.aborted && genRef.current[ownerKey] === gen) {
              setReply((prev) => ({
                ...(prev ?? { loading: false, content: "", thinking: null, tokens: [] }),
                loading: false,
                streaming: false,
                stopped: true,
              }));
            }
            return { op: null, tokenCount: streamedTokens };
          }
          if (outcome.kind === "done") {
            op = outcome.op;
          } else if (outcome.kind === "error") {
            setReply({
              loading: false,
              streaming: false,
              content: "",
              thinking: null,
              tokens: [],
              error: `${outcome.error.code}: ${outcome.error.message}`,
            });
            return { op: null, tokenCount: 0 };
          } else {
            // Graceful fallback to existing op polling when SSE drops or is unavailable.
            while ((op.status === "queued" || op.status === "running") && !signal.aborted && genRef.current[ownerKey] === gen) {
              op = await api.client.getTrainerOp(trainer.id, op.id, { wait: 20 }, { signal });
            }
          }
        }
        if (signal.aborted || genRef.current[ownerKey] !== gen) {
          if (!abortRef.current?.signal.aborted && genRef.current[ownerKey] === gen) {
            setReply((prev) => ({
              ...(prev ?? { loading: false, content: "", thinking: null, tokens: [] }),
              loading: false,
              streaming: false,
              stopped: true,
            }));
          }
          return { op: null, tokenCount: streamedTokens };
        }

        if (op.status === "failed") {
          setReply({
            loading: false,
            streaming: false,
            content: "",
            thinking: null,
            tokens: [],
            error: op.error ? `${op.error.code}: ${op.error.message}` : "Sample op failed.",
          });
          return { op, tokenCount: 0 };
        }

        let sampleResult: SampleResult | undefined = op.result?.type === "sample" ? op.result : undefined;
        const safeResultUrl = safeUrl(op.resultUrl);
        if (!sampleResult && safeResultUrl) {
          const res = await fetch(safeResultUrl, { credentials: "omit", signal });
          if (res.ok) {
            sampleResult = convertKeys(CODEC, "SampleResult", await res.json(), "decode") as SampleResult;
          }
        }
        if (signal.aborted || genRef.current[ownerKey] !== gen) return { op: null, tokenCount: streamedTokens };

        const first = sampleResult?.results[0]?.samples[0];
        if (!first) {
          setReply({ loading: false, streaming: false, content: "", thinking: null, tokens: [], error: "No completion returned." });
          return { op, tokenCount: 0 };
        }

        const { thinking, answer } = splitThinking(first.message?.content ?? first.text, first.message?.reasoningContent);
        const tokens = decodeSampleTokens(first);
        setReply({
          loading: false,
          streaming: false,
          content: answer,
          thinking,
          finishReason: first.finishReason,
          tokens,
          sampledTokens: op.usage.sampledTokens ?? tokens.length,
          computeMs: op.computeMs,
        });
        return { op, tokenCount: tokens.length };
      } catch (e) {
        if (abortRef.current?.signal.aborted || genRef.current[ownerKey] !== gen) return { op: null, tokenCount: 0 };
        if (signal.aborted) {
          setReply((prev) => ({
            ...(prev ?? { loading: false, content: "", thinking: null, tokens: [] }),
            loading: false,
            streaming: false,
            stopped: true,
          }));
          return { op: null, tokenCount: streamedTokens };
        }
        setReply({ loading: false, streaming: false, content: "", thinking: null, tokens: [], error: errorMessage(e) });
        setSlot(slotKey, (s) => ({ ...s, error: e }));
        return { op: null, tokenCount: 0 };
      }
    },
    [api, setSlot],
  );

  const runIndependentSlot = useCallback(
    async (
      key: "A" | "B",
      turnId: string,
      historyBefore: ChatTurn[],
      userContent: string | Array<Record<string, unknown>>,
      signal: AbortSignal,
    ) => {
      const gen = genRef.current[key];
      setSlot(key, (s) => ({ ...s, sending: true, error: null }));
      const setErrReply = (error: string) =>
        setTurns((prev) =>
          prev.map((t) =>
            t.id === turnId
              ? { ...t, replies: { ...t.replies, [key]: { loading: false, streaming: false, content: "", thinking: null, tokens: [], error } } }
              : t,
          ),
        );

      try {
        const trainer = await ensureTrainerReady(key, gen);
        if (signal.aborted || abortRef.current?.signal.aborted || genRef.current[key] !== gen) return;
        if (!trainer || trainer.status === "failed" || trainer.status === "closed") {
          setErrReply(errorMessage(slotRef.current[key].error ?? "Session unavailable."));
          return;
        }
        const curSlot = slotRef.current[key];
        const useWeights = curSlot.hotSwapped || isHotSwappedTarget(curSlot.target, trainer) ? targetWeights(curSlot.target) : undefined;
        const op = await submitSampleOp(key, trainer, key, historyBefore, userContent, useWeights, signal);
        const { op: finalOp, tokenCount } = await resolveSampleOp(key, trainer, key, turnId, op, gen, signal);
        if (!signal.aborted && !abortRef.current?.signal.aborted && genRef.current[key] === gen) {
          await refreshTrainer(key, trainer, finalOp, tokenCount, gen, abortRef.current?.signal);
        }
      } catch (e) {
        if (abortRef.current?.signal.aborted || genRef.current[key] !== gen) return;
        if (signal.aborted) {
          setTurns((prev) =>
            prev.map((t) =>
              t.id === turnId
                ? {
                    ...t,
                    replies: {
                      ...t.replies,
                      [key]: {
                        ...(t.replies[key] ?? { loading: false, content: "", thinking: null, tokens: [] }),
                        loading: false,
                        streaming: false,
                        stopped: true,
                      },
                    },
                  }
                : t,
            ),
          );
          return;
        }
        setErrReply(errorMessage(e));
        setSlot(key, (s) => ({ ...s, error: e }));
      } finally {
        if (!abortRef.current?.signal.aborted) {
          setSlot(key, (s) => ({ ...s, sending: false }));
        }
      }
    },
    [ensureTrainerReady, refreshTrainer, resolveSampleOp, setSlot, submitSampleOp],
  );

  const closingSession = slotA.closing || (slotA.trainer?.closing && isSessionActive(slotA.trainer)) || (compare && (slotB.closing || (slotB.trainer?.closing && isSessionActive(slotB.trainer))));
  const send = useCallback(async () => {
    if (!projectReady || closingSession || sendingRef.current || uploadingAttachments) return;
    const text = draft.trim();
    if (!text && attachments.length === 0) return;

    const userContent: string | Array<Record<string, unknown>> =
      attachments.length === 0 ? text : [...(text ? [{ type: "text", text }] : []), ...attachments.map((a) => a.part)];

    const activeSlots: ("A" | "B")[] = compare ? ["A", "B"] : ["A"];
    const turnId = `turn_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
    const historyBefore = turns;
    const newTurn: ChatTurn = {
      id: turnId,
      userText: text,
      attachments: [...attachments],
      userContent,
      replies: Object.fromEntries(activeSlots.map((k) => [k, { loading: true, content: "", thinking: null, tokens: [] }])),
    };

    const turnCtrl = new AbortController();
    turnAbortRef.current = turnCtrl;
    const onUnmountAbort = () => turnCtrl.abort();
    abortRef.current?.signal.addEventListener("abort", onUnmountAbort, { once: true });

    sendingRef.current = true;
    setTurns((prev) => [...prev, newTurn]);
    setDraft("");
    setAttachments([]);
    setAttachError(null);

    try {
      if (sharedSession) {
        const genA = genRef.current.A;
        setSlotA((s) => ({ ...s, sending: true, error: null }));
        setSlotB((s) => ({ ...s, sending: true, error: null }));
        const setSharedErr = (slotKey: "A" | "B", error: string) =>
          setTurns((prev) =>
            prev.map((t) =>
              t.id === turnId
                ? { ...t, replies: { ...t.replies, [slotKey]: { loading: false, streaming: false, content: "", thinking: null, tokens: [], error } } }
                : t,
            ),
          );

        try {
          const trainer = await ensureTrainerReady("A", genA);
          if (turnCtrl.signal.aborted || abortRef.current?.signal.aborted || genRef.current.A !== genA) return;
          if (!trainer || trainer.status === "failed" || trainer.status === "closed") {
            const msg = errorMessage(slotRef.current.A.error ?? "Session unavailable.");
            setSharedErr("A", msg);
            setSharedErr("B", msg);
            return;
          }

          // Submit A then B in seq order on the shared trainer so they never 409 seq_conflict,
          // then stream both SSE op streams concurrently!
          const submitted: Array<{ slotKey: "A" | "B"; op: TrainerOp }> = [];
          for (const slotKey of ["A", "B"] as const) {
            const weights = targetWeights(slotRef.current[slotKey].target);
            try {
              const op = await submitSampleOp("A", trainer, slotKey, historyBefore, userContent, weights, turnCtrl.signal);
              submitted.push({ slotKey, op });
            } catch (e) {
              if (turnCtrl.signal.aborted || abortRef.current?.signal.aborted) break;
              setSharedErr(slotKey, errorMessage(e));
              setSlot(slotKey, (s) => ({ ...s, error: e }));
            }
          }

          const settled = await Promise.all(
            submitted.map(({ slotKey, op }) => resolveSampleOp("A", trainer, slotKey, turnId, op, genA, turnCtrl.signal)),
          );
          if (!turnCtrl.signal.aborted && !abortRef.current?.signal.aborted && genRef.current.A === genA) {
            const lastOp = [...settled].reverse().find((r) => r.op)?.op ?? null;
            const totalFallback = settled.reduce((acc, r) => acc + r.tokenCount, 0);
            await refreshTrainer("A", trainer, lastOp, totalFallback, genA, abortRef.current?.signal);
          }
        } finally {
          if (!abortRef.current?.signal.aborted) {
            setSlotA((s) => ({ ...s, sending: false }));
            setSlotB((s) => ({ ...s, sending: false }));
          }
        }
      } else {
        await Promise.all(activeSlots.map((k) => runIndependentSlot(k, turnId, historyBefore, userContent, turnCtrl.signal)));
      }
    } finally {
      abortRef.current?.signal.removeEventListener("abort", onUnmountAbort);
      if (turnAbortRef.current === turnCtrl) {
        turnAbortRef.current = null;
        sendingRef.current = false;
      }
    }
  }, [attachments, closingSession, compare, draft, ensureTrainerReady, projectReady, refreshTrainer, resolveSampleOp, runIndependentSlot, setSlot, sharedSession, submitSampleOp, turns, uploadingAttachments]);

  const anyBusy = slotA.sending || (compare && slotB.sending);

  const projectLocked = anyBusy || slotA.starting || slotB.starting || isSessionActive(slotA.trainer) || isSessionActive(slotB.trainer);

  const onComposerKeyDown = (e: ReactKeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      if (!anyBusy && !uploadingAttachments && !sendingRef.current) void send();
    }
  };

  const toggleCompare = useCallback(() => {
    setCompare((prev) => {
      const trainerB = slotRef.current.B.trainer;
      const trainerA = slotRef.current.A.trainer;
      if (prev && isSessionActive(trainerB) && trainerB && trainerB.id !== trainerA?.id) {
        void closeSession("B");
      }
      return !prev;
    });
  }, [closeSession]);

  const copyPython = useCallback(async () => {
    const snippet = buildPythonSnippet({
      project,
      target: slotA.target,
      baseModel: baseA,
      hotSwapWeights: hotSwapA ? targetWeights(slotA.target) : undefined,
      attachments,
      systemPrompt,
      turns,
      draft,
      temperature,
      topP,
      topK,
      maxTokens,
      topLogprobs,
      maxCostUsd,
      idleTimeoutS,
    });
    try {
      await navigator.clipboard.writeText(snippet);
      setCopiedSnippet(true);
      clearTimeout(copyTimerRef.current);
      copyTimerRef.current = setTimeout(() => setCopiedSnippet(false), 1500);
      toast("Copied Python snippet");
    } catch {
      toast("Copy failed: clipboard unavailable");
    }
  }, [attachments, baseA, draft, hotSwapA, idleTimeoutS, maxCostUsd, maxTokens, project, slotA.target, systemPrompt, temperature, toast, topK, topLogprobs, topP, turns]);

  const applyExample = useCallback((example: PlaygroundExample) => {
    if (example.compare) setCompare(true);
    setDraft(example.prompt);
    promptRef.current?.focus();
  }, []);

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Playground</h1>
          <div className="page-sub">Chat with checkpoints, LoRA artifacts, or base models, compare A/B, and inspect logprobs.</div>
        </div>
        <div className="actions">
          <button type="button" className="btn" aria-label="Copy as Python" disabled={!projectReady} onClick={() => void copyPython()}>
            {copiedSnippet ? <IconCheck /> : <IconCopy />}
            {copiedSnippet ? "Copied Python" : "Copy as Python"}
          </button>
          <button
            type="button"
            className={`btn${compare ? " primary" : ""}`}
            aria-pressed={compare}
            onClick={toggleCompare}
          >
            {compare ? "Compare A/B: On" : "Compare A/B"}
          </button>
          {turns.length > 0 && (
            <button type="button" className="btn ghost" onClick={() => setTurns([])} disabled={anyBusy}>
              Clear chat
            </button>
          )}
        </div>
      </div>

      {projects === undefined ? (
        <p role="status">Loading projects…</p>
      ) : projects === null || projects.length > 1 ? (
        <div className="actions">
          <label htmlFor="pg-project">Project</label>
          {projects ? (
            <select id="pg-project" className="input pg-target-select" disabled={projectLocked} value={project} onChange={(e) => setProject(e.target.value)}>
              <option value="">Choose a project</option>
              {projects.map((p) => <option key={p.id} value={p.name}>{p.name}</option>)}
            </select>
          ) : (
            <>
              <input id="pg-project" className="input pg-target-select" disabled={projectLocked} value={project} onChange={(e) => setProject(e.target.value)} />
              <span role="status">Could not list projects. Enter a name if this workspace has several.</span>
            </>
          )}
          {projectLocked && <span>Close active sessions to change project.</span>}
        </div>
      ) : null}

      <div className={compare ? "grid-2" : "stack"}>
        <TargetSlotCard
          slotKey="A"
          title={compare ? "Target A" : "Target"}
          state={slotA}
          hotSwapped={hotSwapA}
          activeWeights={hotSwapA || sharedSession ? targetWeights(slotA.target) : undefined}
          loadingTargets={loadingTargets}
          models={models}
          artifacts={artifacts}
          checkpoints={checkpoints}
          onChangeTarget={(next) => requestTargetChange("A", next)}
          onStart={projectReady ? () => void startSession("A") : undefined}
          onClose={() => void closeSession("A")}
          onConfirmSwitch={() => slotA.pendingSwitch && void closeSession("A", slotA.pendingSwitch)}
          onCancelSwitch={() => setSlotA((s) => ({ ...s, pendingSwitch: null }))}
        />
        {compare && (
          <TargetSlotCard
            slotKey="B"
            title="Target B"
            state={slotB}
            hotSwapped={hotSwapB}
            sharedWithA={sharedSession}
            sharedTrainer={sharedSession ? slotA.trainer : null}
            sharedStarting={sharedSession ? slotA.starting : false}
            activeWeights={hotSwapB || sharedSession ? targetWeights(slotB.target) : undefined}
            loadingTargets={loadingTargets}
            models={models}
            artifacts={artifacts}
            checkpoints={checkpoints}
            onChangeTarget={(next) => requestTargetChange("B", next)}
            onStart={projectReady ? () => void startSession(sharedSession ? "A" : "B") : undefined}
            onClose={() => void closeSession("B")}
            onConfirmSwitch={() => slotB.pendingSwitch && void closeSession("B", slotB.pendingSwitch)}
            onCancelSwitch={() => setSlotB((s) => ({ ...s, pendingSwitch: null }))}
          />
        )}
      </div>

      <details className="card disclosure">
        <summary className="card-header">
          <h2 className="card-title">
            <IconChevron className="chev" />
            Sampling &amp; session controls
          </h2>
          <span className="small muted mono">
            temp {temperature.toFixed(1)} · top-p {topP} · max {maxTokens}
            {systemPrompt.trim() ? " · system prompt" : ""}
          </span>
        </summary>
        <div className="card-body">
          <div className="pg-controls">
            <label className="field pg-system">
              System prompt
              <textarea
                id="pg-system-prompt"
                className="input textarea"
                rows={2}
                placeholder="Optional system instruction…"
                value={systemPrompt}
                onChange={(e) => setSystemPrompt(e.target.value)}
              />
            </label>
            <div className="pg-params">
              <label className="field">
                Temperature ({temperature.toFixed(1)})
                <input
                  id="pg-temp"
                  className="input num"
                  type="number"
                  min={0}
                  max={2}
                  step={0.1}
                  value={temperature}
                  onChange={(e) => setTemperature(Math.min(2, Math.max(0, Number(e.target.value) || 0)))}
                />
              </label>
              <label className="field">
                Top-p
                <input
                  id="pg-top-p"
                  className="input num"
                  type="number"
                  min={0.05}
                  max={1}
                  step={0.05}
                  value={topP}
                  onChange={(e) => setTopP(Math.min(1, Math.max(0.05, Number(e.target.value) || 1)))}
                />
              </label>
              <label className="field">
                Top-k
                <input
                  id="pg-top-k"
                  className="input num"
                  type="number"
                  min={1}
                  max={1000}
                  placeholder="off"
                  value={topK}
                  onChange={(e) => setTopK(e.target.value)}
                />
              </label>
              <label className="field">
                Max tokens
                <input
                  id="pg-max-tokens"
                  className="input num"
                  type="number"
                  min={1}
                  max={maxTokensCap}
                  value={maxTokens}
                  onChange={(e) => setMaxTokens(Math.min(maxTokensCap, Math.max(1, Number(e.target.value) || 1)))}
                />
              </label>
              <div className="field">
                <span className="field-label">Top logprobs</span>
                <Segmented<"0" | "5">
                  label="Top logprobs"
                  value={String(topLogprobs) as "0" | "5"}
                  onChange={(v) => setTopLogprobs(v === "5" ? 5 : 0)}
                  options={[
                    { value: "0", label: "Off (0)" },
                    { value: "5", label: "Top 5" },
                  ]}
                />
              </div>
              <label className="field">
                Max cost ($)
                <input
                  id="pg-max-cost"
                  className="input num"
                  type="number"
                  min={0.05}
                  step={0.25}
                  value={maxCostUsd}
                  onChange={(e) => setMaxCostUsd(Math.max(0.05, Number(e.target.value) || 1))}
                />
              </label>
              <label className="field">
                Idle timeout (s)
                <input
                  id="pg-idle-timeout"
                  className="input num"
                  type="number"
                  min={30}
                  max={900}
                  step={30}
                  value={idleTimeoutS}
                  onChange={(e) => setIdleTimeoutS(Math.min(900, Math.max(30, Number(e.target.value) || 300)))}
                />
              </label>
            </div>
          </div>
        </div>
      </details>

      <Card title="Conversation" count={turns.length > 0 ? `${int(turns.length)} turn${turns.length === 1 ? "" : "s"}` : undefined}>
        <div className="pg-chat">
          {turns.length === 0 ? (
            <Empty title="Start a conversation" icon={<IconPlayground />}>
              <div>Pick a checkpoint, artifact, or base model above and send a prompt.</div>
              <div className="pg-starters" role="group" aria-label="Quick-start prompts">
                {PLAYGROUND_EXAMPLES.map((ex) => (
                  <button key={ex.label} type="button" className="btn sm" onClick={() => applyExample(ex)}>
                    {ex.label}
                  </button>
                ))}
              </div>
            </Empty>
          ) : (
            <div className="pg-turns">
              {turns.map((turn) => (
                <div key={turn.id} className="pg-turn">
                  <div className="pg-bubble pg-user">
                    <div className="pg-bubble-head">
                      <span className="caps faint">User</span>
                    </div>
                    {turn.attachments.length > 0 && (
                      <div className="pg-attachments">
                        {turn.attachments.map((att) => (
                          <div key={att.id} className="pg-att-chip">
                            {att.kind === "image" && att.previewUrl ? (
                              <img src={att.previewUrl} alt={att.name} className="pg-att-thumb" />
                            ) : (
                              <span className="chip">WAV</span>
                            )}
                            <span className="small">{att.name}</span>
                            {att.mediaId && <span className="chip mono">{att.mediaId}</span>}
                          </div>
                        ))}
                      </div>
                    )}
                    {turn.userText && <div className="pg-text">{turn.userText}</div>}
                  </div>

                  <div className={compare ? "grid-2" : "stack"}>
                    {turn.replies.A && (
                      <AssistantBubble
                        label={compare ? `Target A · ${slotA.target.id || "unselected"}` : slotA.target.id || "Assistant"}
                        reply={turn.replies.A}
                      />
                    )}
                    {compare && turn.replies.B && (
                      <AssistantBubble
                        label={`Target B · ${slotB.target.id || "unselected"}`}
                        reply={turn.replies.B}
                      />
                    )}
                  </div>
                </div>
              ))}
            </div>
          )}

          <div className="pg-composer">
            {attachError && <Banner tone="error">{attachError}</Banner>}
            {attachments.length > 0 && (
              <div className="pg-attachments">
                {attachments.map((att) => (
                  <div key={att.id} className="pg-att-chip">
                    {att.kind === "image" && att.previewUrl ? (
                      <img src={att.previewUrl} alt={att.name} className="pg-att-thumb" />
                    ) : (
                      <span className="chip">WAV</span>
                    )}
                    <span className="small">{att.name}</span>
                    <span className="faint small">{bytes(att.size)}</span>
                    {att.mediaId && <span className="chip mono">{att.mediaId}</span>}
                    <button
                      type="button"
                      className="btn ghost sm icon"
                      aria-label={`Remove ${att.name}`}
                      onClick={() => setAttachments((prev) => prev.filter((a) => a.id !== att.id))}
                    >
                      <IconClose />
                    </button>
                  </div>
                ))}
              </div>
            )}
            <label className="sr-only" htmlFor="pg-prompt">
              Message
            </label>
            <textarea
              ref={promptRef}
              id="pg-prompt"
              className="input textarea"
              rows={3}
              placeholder="Write a prompt… (Ctrl/Cmd+Enter to send)"
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={onComposerKeyDown}
            />
            <div className="pg-composer-foot">
              <label className="btn sm" title="Attach image (PNG/JPEG/WebP, max 5 MB) or audio (WAV, max 10 MB)">
                {uploadingAttachments ? <span className="spinner" /> : <IconPaperclip />}
                {uploadingAttachments ? "Uploading…" : "Attach"}
                <input
                  type="file"
                  className="sr-only"
                  aria-label="Attach image or audio"
                  accept="image/png,image/jpeg,image/webp,audio/wav,.wav"
                  multiple
                  disabled={uploadingAttachments}
                  onChange={(e) => void onAttachFiles(e)}
                />
              </label>
              <div className="grow" />
              {anyBusy && (
                <button type="button" className="btn danger sm" onClick={stopStreaming}>
                  <IconStop />
                  Stop
                </button>
              )}
              <button
                type="button"
                className="btn primary"
                disabled={!projectReady || closingSession || anyBusy || uploadingAttachments || (!draft.trim() && attachments.length === 0)}
                onClick={() => void send()}
              >
                {anyBusy && <span className="spinner" />}
                {compare ? "Send to A & B" : "Send"}
              </button>
            </div>
          </div>
        </div>
      </Card>
    </div>
  );
};

// ------------------------------------------------------------ target slot card

const TargetSlotCard = ({
  slotKey,
  title,
  state,
  hotSwapped = false,
  sharedWithA = false,
  sharedTrainer = null,
  sharedStarting = false,
  activeWeights,
  loadingTargets,
  models,
  artifacts,
  checkpoints,
  onChangeTarget,
  onStart,
  onClose,
  onConfirmSwitch,
  onCancelSwitch,
}: {
  slotKey: "A" | "B";
  title: string;
  state: SlotState;
  hotSwapped?: boolean;
  sharedWithA?: boolean;
  sharedTrainer?: Trainer | null;
  sharedStarting?: boolean;
  activeWeights?: string | undefined;
  loadingTargets: boolean;
  models: TrainableModel[];
  artifacts: Artifact[];
  checkpoints: CheckpointOption[];
  onChangeTarget: (next: PlaygroundTarget) => void;
  onStart: (() => void) | undefined;
  onClose: () => void;
  onConfirmSwitch: () => void;
  onCancelSwitch: () => void;
}) => {
  const t = sharedWithA ? sharedTrainer : state.trainer;
  const active = isSessionActive(t);
  const kind = state.target.kind;

  const switchKind = (nextKind: TargetKind) => {
    const firstId =
      nextKind === "model"
        ? (models[0]?.id ?? "")
        : nextKind === "artifact"
          ? (artifacts[0]?.id ?? "")
          : (checkpoints[0]?.id ?? "");
    onChangeTarget({ kind: nextKind, id: firstId });
  };

  return (
    <Card
      title={title}
      actions={
        <div className="actions">
          {sharedWithA && <Badge tone="green">1 GPU · shared warm session</Badge>}
          {!sharedWithA && hotSwapped && <Badge tone="green">Warm hot-swap</Badge>}
          {t && <StatusBadge status={t.status} />}
          {sharedWithA ? (
            !active && (
              <button type="button" className="btn sm primary" disabled={sharedStarting || state.starting || !state.target.id.trim() || !onStart} onClick={onStart}>
                {sharedStarting || state.starting ? <span className="spinner" /> : <IconPlay />}
                Start Session
              </button>
            )
          ) : active ? (
            <button type="button" className="btn danger sm" disabled={state.closing} onClick={onClose}>
              {state.closing ? <span className="spinner" /> : <IconStop />}
              Close Session
            </button>
          ) : (
            <button type="button" className="btn sm primary" disabled={state.starting || !state.target.id.trim() || !onStart} onClick={onStart}>
              {state.starting ? <span className="spinner" /> : <IconPlay />}
              Start Session
            </button>
          )}
        </div>
      }
    >
      <div className="stack">
        <div className="pg-target-row">
          <Segmented<TargetKind>
            label={`${title} source`}
            value={kind}
            onChange={switchKind}
            options={[
              { value: "checkpoint", label: "Checkpoint" },
              { value: "artifact", label: "Artifact" },
              { value: "model", label: "Model" },
            ]}
          />
          {kind === "model" && (
            <select
              className="input mono pg-target-select"
              aria-label={`${title} model`}
              value={state.target.id}
              disabled={loadingTargets && models.length === 0}
              onChange={(e) => onChangeTarget({ kind: "model", id: e.target.value })}
            >
              {models.length === 0 && <option value="">No catalog LLMs</option>}
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.id}
                  {!m.recipes.includes("sft") ? " (eval-only)" : ""}
                </option>
              ))}
            </select>
          )}
          {kind === "artifact" && (
            <select
              className="input mono pg-target-select"
              aria-label={`${title} artifact`}
              value={state.target.id}
              onChange={(e) => onChangeTarget({ kind: "artifact", id: e.target.value })}
            >
              {artifacts.length === 0 && <option value="">No peft_lora artifacts</option>}
              {state.target.id && !artifacts.some((a) => a.id === state.target.id) && (
                <option value={state.target.id}>{state.target.id}</option>
              )}
              {artifacts.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.id} ({a.baseModel})
                </option>
              ))}
            </select>
          )}
          {kind === "checkpoint" && (
            <div className="pg-ckpt-picker">
              {checkpoints.length > 0 && (
                <select
                  className="input mono pg-target-select"
                  aria-label={`${title} checkpoint list`}
                  value={checkpoints.some((c) => c.id === state.target.id) ? state.target.id : ""}
                  onChange={(e) => e.target.value && onChangeTarget({ kind: "checkpoint", id: e.target.value })}
                >
                  <option value="">Choose checkpoint…</option>
                  {checkpoints.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.id} — {c.label}
                    </option>
                  ))}
                </select>
              )}
              <input
                id={`pg-ckpt-id-${slotKey}`}
                className="input mono pg-target-select"
                placeholder="Paste checkpoint id (ckpt_…)"
                aria-label={`${title} checkpoint id`}
                value={state.target.id}
                onChange={(e) => onChangeTarget({ kind: "checkpoint", id: e.target.value })}
              />
            </div>
          )}
        </div>

        {t && (
          <div className="pg-session-meta">
            <span className="mono small">{t.id}</span>
            {activeWeights && (
              <>
                <span className="sep" />
                <span className="mono small">{activeWeights}</span>
              </>
            )}
            <span className="sep" />
            <span className="small muted num">
              {compact(t.usage.sampledTokens ?? 0)} sampled tok
            </span>
            <span className="sep" />
            <span className="small muted num">
              {usd(t.usage.costUsd)} / {usd(t.maxCostUsd)}
            </span>
          </div>
        )}

        {state.pendingSwitch && (
          <Banner
            tone="warn"
            action={
              <div className="actions">
                <button type="button" className="btn sm" onClick={onCancelSwitch}>
                  Keep
                </button>
                <button type="button" className="btn danger sm" disabled={state.closing} onClick={onConfirmSwitch}>
                  Close &amp; switch
                </button>
              </div>
            }
          >
            Session <span className="mono">{t?.id}</span> is still active. Close it before switching to <span className="mono">{targetLabel(state.pendingSwitch)}</span>?
          </Banner>
        )}

        <ErrorBanner error={state.error} />
      </div>
    </Card>
  );
};

// ------------------------------------------------------------ assistant message + logprob inspector

const AssistantBubble = ({ label, reply }: { label: string; reply: SlotReply }) => {
  const [showThinking, setShowThinking] = useState(false);
  const [showLogprobs, setShowLogprobs] = useState(false);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const selected = selectedIdx !== null ? (reply.tokens[selectedIdx] ?? null) : null;

  useEffect(() => {
    if (selectedIdx === null) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setSelectedIdx(null);
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, [selectedIdx]);

  return (
    <div className="pg-bubble pg-assistant">
      <div className="pg-bubble-head">
        <span className="mono small">{label}</span>
        <div className="actions">
          {reply.streaming && (
            <Badge tone="accent" live>
              Streaming
            </Badge>
          )}
          {!reply.streaming && reply.stopped && !reply.finishReason && <span className="chip">stopped</span>}
          {reply.finishReason && <span className="chip">{reply.finishReason}</span>}
          {reply.sampledTokens !== undefined && reply.sampledTokens > 0 && (
            <span className="chip num">{int(reply.sampledTokens)} tok</span>
          )}
          {!reply.streaming && reply.tokens.length > 0 && (
            <button
              type="button"
              className={`btn sm${showLogprobs ? " primary" : ""}`}
              aria-pressed={showLogprobs}
              onClick={() => {
                setShowLogprobs((v) => !v);
                setSelectedIdx(null);
              }}
            >
              Logprobs
            </button>
          )}
        </div>
      </div>

      {reply.loading && !reply.streaming && (
        <div className="traj-loading muted small">
          <span className="spinner" /> Sampling…
        </div>
      )}

      {reply.error && <Banner tone="error">{reply.error}</Banner>}

      {!reply.error && (!reply.loading || reply.streaming) && (
        <>
          {reply.thinking && (
            <div className="traj-thinking">
              <button type="button" className="btn ghost sm" aria-expanded={showThinking} onClick={() => setShowThinking((v) => !v)}>
                <IconChevron className={`traj-chev${showThinking ? " open" : ""}`} width={12} height={12} />
                {reply.streaming && !reply.content ? "Thinking…" : "Thinking"}
              </button>
              {showThinking && <div className="pg-text muted small">{reply.thinking}</div>}
            </div>
          )}

          {showLogprobs && !reply.streaming && reply.tokens.length > 0 ? (
            <div className="lp-wrap">
              <div className="lp-tokens" role="group" aria-label="Generated tokens colored by probability">
                {reply.tokens.map((tok) => {
                  const tone = probTone(tok.prob);
                  const isSelected = selectedIdx === tok.index;
                  return (
                    <button
                      key={tok.index}
                      type="button"
                      className={`lp-tok ${tone}${isSelected ? " selected" : ""}`}
                      aria-pressed={isSelected}
                      title={`#${tok.tokenId} · logprob ${tok.logprob.toFixed(4)} (${(tok.prob * 100).toFixed(1)}%)`}
                      onClick={() => setSelectedIdx((cur) => (cur === tok.index ? null : tok.index))}
                      onFocus={() => setSelectedIdx(tok.index)}
                    >
                      {formatTokenDisplay(tok.text)}
                    </button>
                  );
                })}
              </div>

              {selected && (
                <div className="lp-inspector" role="region" aria-label="Token logprob inspector">
                  <div className="lp-inspector-head">
                    <div className="actions">
                      <span className="mono lp-chosen">{JSON.stringify(selected.text)}</span>
                      <span className="chip mono">id #{selected.tokenId}</span>
                      <span className="chip num">logprob {selected.logprob.toFixed(4)}</span>
                      <Badge tone={probTone(selected.prob) === "high" ? "green" : probTone(selected.prob) === "mid" ? "amber" : "red"}>
                        {(selected.prob * 100).toFixed(1)}%
                      </Badge>
                    </div>
                    <button type="button" className="btn ghost sm icon" aria-label="Close token inspector" onClick={() => setSelectedIdx(null)}>
                      <IconClose />
                    </button>
                  </div>

                  {selected.topLogprobs.length > 0 ? (
                    <ol className="lp-alts">
                      {selected.topLogprobs.map((alt, rank) => (
                        <li key={`${alt.tokenId}-${rank}`} className={`lp-alt${alt.tokenId === selected.tokenId ? " chosen" : ""}`}>
                          <span className="mono small faint">#{rank + 1}</span>
                          <span className="mono small truncate">
                            {alt.text !== undefined ? `${JSON.stringify(alt.text)} ` : ""}
                            <span className="faint">#{alt.tokenId}</span>
                          </span>
                          <div className="lp-bar-track" aria-hidden="true">
                            <span className="lp-bar-fill" style={{ width: `${(alt.prob * 100).toFixed(1)}%` }} />
                          </div>
                          <span className="mono small num right">{(alt.prob * 100).toFixed(1)}%</span>
                          <span className="mono small faint num right">{alt.logprob.toFixed(3)}</span>
                        </li>
                      ))}
                    </ol>
                  ) : (
                    <div className="small muted">Enable Top 5 logprobs before sending to inspect ranked alternative tokens.</div>
                  )}
                </div>
              )}
            </div>
          ) : reply.streaming ? (
            reply.content ? (
              <div className="pg-text">
                {reply.content}
                <span className="pg-cursor" aria-hidden="true" />
              </div>
            ) : !reply.thinking ? (
              <div className="traj-loading muted small">
                <span className="spinner" /> Streaming…
              </div>
            ) : null
          ) : (
            <div className="pg-text">{reply.content || <span className="faint">(empty response)</span>}</div>
          )}
        </>
      )}
    </div>
  );
};
