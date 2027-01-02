import type {
  AdapterSpec,
  ChatMessage,
  ForwardBackwardResult,
  ForwardResult as ForwardResultData,
  MediaItem,
  OptimStepResult,
  SaveStateResult,
  SampledAssistantMessage,
  Snapshot as SnapshotData,
  Tensor,
  TopLogprob,
  Trainer as TrainerData,
  TrainerLoss,
  TrainerMetricPoint,
  TrainerOp,
  TrainerOpType,
  TrainerSessionTrajectory,
} from "../generated/models.js";
import { CODEC } from "../generated/client.js";
import { APIConnectionError, APIError, convertKeys, GradError, type RequestOptions } from "../transport.js";
import type { Core } from "../core.js";
import { GradUsageError, WaitTimeoutError } from "../errors.js";
import { extractMedia } from "../media.js";
import { Paginator } from "../pagination.js";
import { canReconnect, isTransient } from "../polling.js";
import { type losses, type optim } from "../recipes.js";
import { Artifact, artifactRef, type ArtifactRef } from "./artifacts.js";
import { Checkpoint } from "./runs.js";

// ---------------------------------------------------------------- tensors

export type TokenArray = readonly number[] | Int32Array;
export type FloatArray = readonly number[] | Float32Array | Float64Array;

const toBase64 = (bytes: Uint8Array): string => {
  const B = (globalThis as { Buffer?: { from(b: Uint8Array): { toString(enc: string): string } } }).Buffer;
  if (B) return B.from(bytes).toString("base64");
  let text = "";
  for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(text);
};

const fromBase64 = (b64: string): Uint8Array => {
  const B = (globalThis as { Buffer?: { from(s: string, enc: string): Uint8Array } }).Buffer;
  if (B) return new Uint8Array(B.from(b64, "base64"));
  return Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
};

/** Little-endian int32 tensor; refuses values that are not int32 integers (a cast would change them silently). */
export const int32Tensor = (values: TokenArray, field = "tokens"): Tensor => {
  const view = new DataView(new ArrayBuffer(values.length * 4));
  for (let i = 0; i < values.length; i++) {
    const v = values[i] as number;
    if (!Number.isInteger(v) || v < -0x80000000 || v > 0x7fffffff) {
      throw new GradUsageError(`${field}[${i}] is ${v}, not an int32 token id.`, "invalid_datum");
    }
    view.setInt32(i * 4, v, true);
  }
  return { dtype: "int32", b64: toBase64(new Uint8Array(view.buffer)) };
};

/** Little-endian float32 tensor; refuses values that are not numbers (they would encode as NaN). */
export const float32Tensor = (values: FloatArray, field = "weights"): Tensor => {
  const view = new DataView(new ArrayBuffer(values.length * 4));
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (typeof v !== "number") throw new GradUsageError(`${field}[${i}] is ${String(v)}, not a number.`, "invalid_datum");
    view.setFloat32(i * 4, v, true);
  }
  return { dtype: "float32", b64: toBase64(new Uint8Array(view.buffer)) };
};

/** A wire tensor as an Int32Array or Float32Array. */
export function decodeTensor(tensor: Tensor & { dtype: "int32" }): Int32Array;
export function decodeTensor(tensor: Tensor & { dtype: "float32" }): Float32Array;
export function decodeTensor(tensor: Tensor): Int32Array | Float32Array;
export function decodeTensor(tensor: Tensor): Int32Array | Float32Array {
  const bytes = fromBase64(tensor.b64);
  if (bytes.length % 4 !== 0) throw new GradError(`A ${tensor.dtype} tensor has ${bytes.length} bytes, not a multiple of 4.`, { code: "invalid_tensor" });
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const n = bytes.length / 4;
  if (tensor.dtype === "int32") {
    const out = new Int32Array(n);
    for (let i = 0; i < n; i++) out[i] = view.getInt32(i * 4, true);
    return out;
  }
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = view.getFloat32(i * 4, true);
  return out;
}

const ints = (t: Tensor): Int32Array => decodeTensor(t) as Int32Array;
const floats = (t: Tensor): Float32Array => decodeTensor(t) as Float32Array;

// ---------------------------------------------------------------- data

/**
 * Token ids and per-token arrays: `weights` (cross_entropy; the RL losses' mask), `coefficients`
 * (linear), and for the RL losses `samplingLogprobs` (each token's log-prob when it was sampled)
 * and `advantages`. Index 0 of every array must be 0.
 */
export interface TokenDatum {
  tokens: TokenArray;
  weights?: FloatArray | undefined;
  coefficients?: FloatArray | undefined;
  samplingLogprobs?: FloatArray | undefined;
  advantages?: FloatArray | undefined;
  refLogprobs?: FloatArray | undefined;
  /** Multimodal payloads aligned in left-to-right appearance order with placeholder tokens in `tokens`. */
  media?: readonly MediaItem[] | undefined;
}

/** A chat, rendered on the worker with the base's pinned chat template. */
export interface MessagesDatum {
  messages: readonly ChatMessage[];
  tools?: readonly Record<string, unknown>[] | undefined;
  trainOn?: "last" | "all_assistant" | undefined;
  thinking?: "auto" | "on" | "off" | undefined;
  reasoningEffort?: "low" | "medium" | "xhigh" | undefined;
}

export type DatumInput = TokenDatum | MessagesDatum;

/**
 * The next turn of a multi-turn rollout: the trajectory's tokens so far (ending with the last
 * sampled turn), the whole conversation ending with the environment's new `tool` or `user`
 * messages. The result's `promptTokens` are `tokens` plus the rendered new turns (or a fresh
 * render with `reset`), so sampled tokens are never re-tokenized.
 */
export interface ContinuePrompt {
  continue: {
    tokens: TokenArray;
    messages: readonly ChatMessage[];
    tools?: readonly Record<string, unknown>[] | undefined;
    thinking?: "auto" | "on" | "off" | undefined;
    preserveThinking?: boolean | undefined;
    reasoningEffort?: "low" | "medium" | "xhigh" | undefined;
  };
}

/** A prompt to sample from: token ids, `{ tokens, media? }`, a chat or a `{ continue }`. */
export type PromptInput = TokenArray | { tokens: TokenArray; media?: readonly MediaItem[] | undefined } | Omit<MessagesDatum, "trainOn"> | ContinuePrompt;

export const Datum = {
  /**
   * The datum that trains a sample exactly as it was generated: `promptTokens + sample.tokens`,
   * weight 0 on the prompt and 1 on the sample (never re-render the messages). When `prompt` is a
   * sampled prompt result carrying `media`, those media items are preserved automatically.
   */
  fromSample(
    prompt: TokenArray | { promptTokens: TokenArray; media?: readonly MediaItem[] | undefined },
    sample: { tokens: TokenArray },
    options?: { media?: readonly MediaItem[] | undefined },
  ): TokenDatum {
    const promptTokens = "promptTokens" in prompt ? prompt.promptTokens : prompt;
    const tokens = new Int32Array(promptTokens.length + sample.tokens.length);
    tokens.set(promptTokens, 0);
    tokens.set(sample.tokens, promptTokens.length);
    const weights = new Float32Array(tokens.length);
    weights.fill(1, promptTokens.length);
    const media = options?.media ?? ("promptTokens" in prompt ? prompt.media : undefined);
    return {
      tokens,
      weights,
      ...(media !== undefined && media.length > 0 ? { media: [...media] } : {}),
    };
  },
};

const isMessages = (d: object): d is MessagesDatum => "messages" in d;

/**
 * A dataset record's fields that say nothing about how its chat trains (`dataset.records()`
 * yields them): dropped, so a record trains as its chat. Anything else unknown is refused.
 */
const RECORD_ENVELOPE = new Set(["id", "sessionId", "session_id", "metadata", "scores", "metrics", "source", "timestamp", "groupId", "group_id", "schema", "state", "expectedOutput", "expected_output"]);

const encodeMessages = (given: Partial<MessagesDatum>, allowed: readonly string[]) => {
  const d = Object.fromEntries(Object.entries(given).filter(([k]) => !RECORD_ENVELOPE.has(k)));
  const extra = Object.keys(d).filter((k) => !allowed.includes(k));
  if (extra.length > 0) throw new GradUsageError(`A chat datum does not take ${extra.map((k) => `'${k}'`).join(", ")}.`, "invalid_datum");
  return Object.fromEntries(Object.entries(d).filter(([, v]) => v !== undefined));
};

const encodeDatum = (d: DatumInput, i: number) => {
  if (isMessages(d)) return encodeMessages(d, ["messages", "tools", "trainOn", "thinking", "reasoningEffort"]);
  if (!d || d.tokens === undefined) throw new GradUsageError(`data[${i}] needs tokens or messages.`, "invalid_datum");
  return {
    tokens: int32Tensor(d.tokens, `data[${i}].tokens`),
    ...(d.weights !== undefined ? { weights: float32Tensor(d.weights, `data[${i}].weights`) } : {}),
    ...(d.coefficients !== undefined ? { coefficients: float32Tensor(d.coefficients, `data[${i}].coefficients`) } : {}),
    ...(d.samplingLogprobs !== undefined ? { samplingLogprobs: float32Tensor(d.samplingLogprobs, `data[${i}].samplingLogprobs`) } : {}),
    ...(d.advantages !== undefined ? { advantages: float32Tensor(d.advantages, `data[${i}].advantages`) } : {}),
    ...(d.refLogprobs !== undefined ? { refLogprobs: float32Tensor(d.refLogprobs, `data[${i}].refLogprobs`) } : {}),
    ...(d.media !== undefined && d.media.length > 0 ? { media: [...d.media] } : {}),
  };
};

const encodeData = (data: readonly DatumInput[]) => {
  if (!Array.isArray(data)) throw new GradUsageError("data must be an array of datums.", "invalid_datum");
  return data.map(encodeDatum);
};

const encodePrompt = (p: PromptInput, i: number) => {
  if (Array.isArray(p) || ArrayBuffer.isView(p)) return { tokens: int32Tensor(p as TokenArray, `prompts[${i}]`) };
  if (typeof p !== "object" || p === null) throw new GradUsageError(`prompts[${i}] is ${String(p)}: a prompt is token ids, { tokens } or { messages }.`, "invalid_datum");
  const prompt = p as { tokens: TokenArray; media?: readonly MediaItem[] | undefined } | Omit<MessagesDatum, "trainOn"> | ContinuePrompt;
  if ("continue" in prompt) {
    const { tokens, ...rest } = prompt.continue;
    const turns = encodeMessages(rest, ["messages", "tools", "thinking", "preserveThinking", "reasoningEffort"]);
    return { continue: { tokens: int32Tensor(tokens, `prompts[${i}].continue.tokens`), ...turns } };
  }
  if ("tokens" in prompt) {
    return {
      tokens: int32Tensor(prompt.tokens, `prompts[${i}].tokens`),
      ...(prompt.media !== undefined && prompt.media.length > 0 ? { media: [...prompt.media] } : {}),
    };
  }
  return encodeMessages(prompt, ["messages", "tools", "thinking", "reasoningEffort"]);
};

const promptMediaList = (prompts: readonly PromptInput[] | TokenArray): MediaItem[][] => {
  const items: readonly PromptInput[] = onePrompt(prompts) ? [prompts] : (prompts as readonly PromptInput[]);
  return items.map((p) => {
    if (Array.isArray(p) || ArrayBuffer.isView(p) || typeof p !== "object" || p === null) return [];
    const prompt = p as { tokens?: TokenArray; media?: readonly MediaItem[] | undefined; messages?: readonly ChatMessage[]; continue?: { messages: readonly ChatMessage[] } };
    if (prompt.continue !== undefined) return extractMedia(prompt.continue.messages);
    if (prompt.tokens !== undefined) return prompt.media ? [...prompt.media] : [];
    if (prompt.messages !== undefined) return extractMedia(prompt.messages);
    return [];
  });
};

// ---------------------------------------------------------------- losses and optimizer

export type LossInput =
  | ReturnType<typeof losses.crossEntropy>
  | ReturnType<typeof losses.linear>
  | ReturnType<typeof losses.importanceSampling>
  | ReturnType<typeof losses.ppo>
  | ReturnType<typeof losses.cispo>
  | ReturnType<typeof losses.dro>
  | ReturnType<typeof losses.stableReinforce>
  | ReturnType<typeof losses.simpo>
  | ReturnType<typeof losses.orpo>
  | ReturnType<typeof losses.kto>
  | ReturnType<typeof losses.npo>
  | ReturnType<typeof losses.klAnchor>
  | TrainerLoss;

const RL_LOSSES = new Set(["importance_sampling", "ppo", "cispo", "dro", "stable_reinforce"]);
const BETA_LOSSES = new Set(["dro", "simpo", "orpo", "kto", "npo", "kl_anchor"]);
const TRAINER_LOSS_KINDS = new Set(["cross_entropy", "linear", ...RL_LOSSES, "simpo", "orpo", "kto", "npo", "kl_anchor"]);

const toLoss = (loss: LossInput): TrainerLoss => {
  if ("type" in loss) return loss;
  const { kind, scale, clipLow, clipHigh, klCoef, beta, gamma, desirableWeight, undesirableWeight, mode, ...rest } = loss as {
    kind: string;
    scale?: number;
    clipLow?: number;
    clipHigh?: number;
    klCoef?: number;
    beta?: number;
    gamma?: number;
    desirableWeight?: number;
    undesirableWeight?: number;
    mode?: "k3" | "mse";
    reduction?: string;
  };
  if (rest.reduction !== undefined) {
    throw new GradUsageError("A trainer loss takes `scale`, not `reduction` (a recipe option): pass scale = 1 / the batch's weight sum to average.", "invalid_loss");
  }
  if (!TRAINER_LOSS_KINDS.has(kind)) {
    throw new GradUsageError(
      `A trainer's loss is losses.crossEntropy(), linear(), importanceSampling(), ppo(), cispo(), dro(), stableReinforce(), simpo(), orpo(), kto(), npo() or klAnchor(), not ${kind}.`,
      "invalid_loss",
    );
  }
  if (kind !== "ppo" && kind !== "cispo" && kind !== "stable_reinforce" && (clipLow !== undefined || clipHigh !== undefined)) {
    throw new GradUsageError(`clipLow and clipHigh are ppo/cispo/stable_reinforce's, not ${kind}'s.`, "invalid_loss");
  }
  if (kind !== "stable_reinforce" && klCoef !== undefined) {
    throw new GradUsageError(`klCoef is stable_reinforce's, not ${kind}'s.`, "invalid_loss");
  }
  if (!BETA_LOSSES.has(kind) && beta !== undefined) {
    throw new GradUsageError(`beta is dro/simpo/orpo/kto/npo/kl_anchor's, not ${kind}'s.`, "invalid_loss");
  }
  if (kind !== "simpo" && gamma !== undefined) {
    throw new GradUsageError(`gamma is simpo's, not ${kind}'s.`, "invalid_loss");
  }
  if (kind !== "kto" && (desirableWeight !== undefined || undesirableWeight !== undefined)) {
    throw new GradUsageError(`desirableWeight and undesirableWeight are kto's, not ${kind}'s.`, "invalid_loss");
  }
  if (kind !== "kl_anchor" && mode !== undefined) {
    throw new GradUsageError(`mode is kl_anchor's, not ${kind}'s.`, "invalid_loss");
  }
  return {
    type: kind,
    ...(scale !== undefined ? { scale } : {}),
    ...(clipLow !== undefined ? { clipLow } : {}),
    ...(clipHigh !== undefined ? { clipHigh } : {}),
    ...(klCoef !== undefined ? { klCoef } : {}),
    ...(beta !== undefined ? { beta } : {}),
    ...(gamma !== undefined ? { gamma } : {}),
    ...(desirableWeight !== undefined ? { desirableWeight } : {}),
    ...(undesirableWeight !== undefined ? { undesirableWeight } : {}),
    ...(mode !== undefined ? { mode } : {}),
  } as TrainerLoss;
};

export type AdamWInput = ReturnType<typeof optim.adamW>;

const toOptimStep = (adam: AdamWInput) => {
  if (typeof adam.lr !== "number" && adam.lr !== "auto") {
    throw new GradUsageError('optimStep needs optim.adamW({ lr }) with a positive number lr or lr: "auto".', "invalid_optimizer");
  }
  const [beta1, beta2] = adam.betas ?? [0.9, 0.95];
  return {
    lr: adam.lr,
    ...(adam.objective !== undefined ? { objective: adam.objective } : {}),
    beta1,
    beta2,
    eps: adam.eps ?? 1e-8,
    weightDecay: adam.weightDecay ?? 0,
    gradClipNorm: adam.gradClip ?? 1,
  };
};

// ---------------------------------------------------------------- results

export type ForwardBackwardOutput = Omit<ForwardBackwardResult, "type">;
export type ForwardOutput = Omit<ForwardResultData, "type" | "logprobs"> & { logprobs: Float32Array[] };
export type OptimStepOutput = Omit<OptimStepResult, "type">;

/** Options for `trainer.trainStep(data, options)`. */
export interface StepOptions {
  /** Loss to optimize (default: `losses.crossEntropy()`). */
  loss?: LossInput | undefined;
  optim: AdamWInput;
  temperature?: number | undefined;
  /** Extra client-side scalars logged alongside `loss` at `optimStep.step` when `log` is `true`. */
  metrics?: Record<string, number> | undefined;
  /** Best-effort log `{ loss, ...metrics }` at `optimStep.step` (default: `true`). */
  log?: boolean | undefined;
}

/** Result of one pipelined `forwardBackward` + `optimStep` call via `trainer.trainStep(...)`. */
export interface StepResult {
  step: number;
  loss: number;
  gradNorm: number | null;
  /** Server-side `forwardBackward` loss diagnostics (e.g. `tokenAccuracy`, `marginMean`, `klRef`). */
  metrics: ForwardBackwardOutput["metrics"];
  forwardBackward: ForwardBackwardOutput;
  optimStep: OptimStepOutput;
}
/** One sample: its tokens and log-probs, optional per-token `topLogprobs`, `text`, the parsed assistant `message` (`parsed` false: a malformed tool call, raw text in `content`). */
export interface Sample {
  tokens: Int32Array;
  logprobs: Float32Array;
  topLogprobs?: TopLogprob[][] | undefined;
  text: string;
  finishReason: "stop" | "length" | "context_full";
  message: SampledAssistantMessage;
  parsed: boolean;
}
/** Per prompt: `promptTokens` (what to train on), optional `promptLogprobs` (when requested), optional client-attached `media`, `reset` (a continue's template rewrote history: a fresh render) and the samples. */
export interface SampleOutput {
  results: {
    promptTokens: Int32Array;
    promptLogprobs?: Float32Array | undefined;
    media?: MediaItem[] | undefined;
    reset: boolean;
    samples: Sample[];
  }[];
  /** Every prompt's samples, flattened in prompt order (parity with Python's `SampleResult.samples`). */
  readonly samples: Sample[];
}
export interface SaveStateOutput {
  checkpoint: Checkpoint;
}
export interface ExportOutput {
  artifact: Artifact;
}
export interface RenderOutput {
  data: { tokens: Int32Array; weights: Float32Array; truncated: boolean; media?: MediaItem[] | undefined }[];
}

/** A trainer op that finished `failed`: `code` is the op error's (`trainer_lost`, `invalid_datum`, ...). */
export class TrainerOpError extends GradError {
  readonly op: TrainerOp;
  /** The op error's extra fields (`trainer_lost`: `checkpointId`, `step`, `lastAppliedSeq`, as sent). */
  readonly details: Record<string, unknown>;

  constructor(op: TrainerOp) {
    const { code, message, ...details } = op.error ?? { code: "op_failed", message: "The op failed." };
    const where = op.seq !== null && op.seq !== undefined ? `seq ${op.seq}` : "sample lane";
    super(`Trainer op ${op.id} (${op.type}, ${where}) failed: ${code}: ${message}`, { code });
    this.op = op;
    this.details = details;
  }
}

export interface SampleDelta {
  index: number;
  text: string;
  tokens: number[];
  logprobs: number[];
  done: boolean;
  seq: number;
}

export interface SampleStream extends AsyncIterable<SampleDelta> {
  readonly future: OpFuture<SampleOutput>;
  result(): Promise<SampleOutput>;
}

/** A queued op. `result()` waits for it (and throws its error); `done` says whether it has
 * finished. Every op of a trainer resolves through one long-poll, so many futures cost one request.
 * It is a `PromiseLike`: `await fut` and `Promise.all([a, b])` work like `result()`.
 */
export class OpFuture<T> implements PromiseLike<T> {
  readonly type: TrainerOpType;
  #done = false;
  #op: TrainerOp | undefined;
  readonly #promise: Promise<T>;
  #resolve!: (value: T) => void;
  #reject!: (error: unknown) => void;
  readonly #trackedPromise: Promise<TrainerOp>;
  #resolveTracked!: (op: TrainerOp) => void;
  #rejectTracked!: (error: unknown) => void;

  /** @internal */
  constructor(type: TrainerOpType) {
    this.type = type;
    this.#promise = new Promise<T>((resolve, reject) => {
      this.#resolve = resolve;
      this.#reject = reject;
    });
    // An error nobody reads stays on the future; it must not crash the process as unhandled.
    this.#promise.catch(() => {});
    this.#trackedPromise = new Promise<TrainerOp>((resolve, reject) => {
      this.#resolveTracked = resolve;
      this.#rejectTracked = reject;
    });
    this.#trackedPromise.catch(() => {});
  }

  /** True once the op finished (done or failed) or could not be submitted. */
  get done(): boolean {
    return this.#done;
  }

  /** The op as the server last returned it (undefined until its POST is answered). */
  get op(): TrainerOp | undefined {
    return this.#op;
  }

  /** The op's result; throws TrainerOpError for a failed op and the request error if it was never queued. */
  result(): Promise<T> {
    this._wanted = true;
    return this.#promise;
  }

  /** `await fut` (and `Promise.all`, `Promise.race`) wait for the result, as `result()` does. */
  then<A = T, B = never>(onfulfilled?: ((value: T) => A | PromiseLike<A>) | null, onrejected?: ((reason: unknown) => B | PromiseLike<B>) | null): Promise<A | B> {
    return this.result().then(onfulfilled, onrejected);
  }

  /** @internal Someone awaits it: the long-poll waits on this op, not on the next one to finish. */
  _wanted = false;

  /** @internal Resolves as soon as the op POST returns its TrainerOp (or rejects if POST failed). */
  _tracked(): Promise<TrainerOp> {
    return this.#trackedPromise;
  }

  /** @internal */
  _track(op: TrainerOp): void {
    this.#op = op;
    this.#resolveTracked(op);
  }

  /** @internal */
  _settle(outcome: { value: T } | { error: unknown }): void {
    if (this.#done) return;
    this.#done = true;
    if ("value" in outcome) {
      this.#resolve(outcome.value);
    } else {
      if (this.#op === undefined) this.#rejectTracked(outcome.error);
      this.#reject(outcome.error);
    }
  }
}

// ---------------------------------------------------------------- trainer

interface Entry {
  future: OpFuture<unknown>;
  decode: (result: unknown) => unknown;
}

const FINISHED = new Set(["done", "failed"]);
const LONG_POLL_S = 30;
/** The ops/wait long-poll while snapshot samples are outstanding, and the ids it takes at most. */
const LANE_POLL_S = 2;
const WAIT_IDS_MAX = 1024;
/** A snapshot sample's server deadline: queued longer, it fails deadline_exceeded unrun and unbilled. */
const SAMPLE_DEADLINE_S = 900;
/** How often close() re-reads the trainer while the server finishes its ops and saves the state. */
const CLOSE_POLL_MS = 1_000;
/** Consecutive failed long-polls (each already retried by the transport) before the futures fail: about 3 minutes. */
const MAX_POLL_FAILURES = 20;
/** Dropped or transiently failed SSE connections before `sampleStream` gives up (matches Python `SampleStream`). */
const MAX_SAMPLE_STREAM_RECONNECTS = 10;

/** A definite refusal: the server answered 4xx (not 408/429), so the op was not created and its seq is free. */
const isDefinite = (error: unknown): boolean =>
  (error instanceof APIError && error.status >= 400 && error.status < 500 && error.status !== 408 && error.status !== 429) ||
  // Login renewal can fail on a retry after the first POST landed.
  (error instanceof GradUsageError && error.code !== "login_unavailable");

/**
 * A LoRA on one GPU worker that you drive op by op. Every op method returns an OpFuture at
 * once; the SDK sends the POSTs one at a time in `seq` order and resolves the futures with one
 * long-poll. Always `close()` it (in `finally`): that runs the ops already sent, saves the final
 * state and releases the GPU.
 */
export interface Trainer extends TrainerData {}
export class Trainer {
  readonly #core: Core;
  #nextSeq: number;
  #resync = false;
  #tail: Promise<void> = Promise.resolve();
  readonly #outstanding = new Map<number, Entry>();
  /** Snapshot samples by op id: they have no seq. */
  readonly #lane = new Map<string, Entry>();
  readonly #entries = new WeakMap<OpFuture<unknown>, Entry>();
  #polling = false;

  constructor(core: Core, data: TrainerData) {
    this.#core = core;
    Object.assign(this, data);
    this.#nextSeq = data.nextSeq;
  }

  /** Re-reads the trainer (status, step, usage, ...). */
  async refresh(options?: RequestOptions): Promise<this> {
    Object.assign(this, await this.#core.api.getTrainer(this.id, options));
    return this;
  }

  /** Logs client-side scalar metrics (e.g. `mean_reward`, `mean_turns`) at `options.step` (defaults to `this.step`). */
  async logMetrics(
    metrics: Record<string, number>,
    options?: { step?: number; timestamp?: string } & RequestOptions,
  ): Promise<TrainerMetricPoint> {
    const { step, timestamp, ...request } = options ?? {};
    return this.#core.api.logTrainerMetrics(
      this.id,
      { step: step ?? this.step, metrics, ...(timestamp !== undefined ? { timestamp } : {}) },
      request,
    );
  }

  /**
   * Gradients of `loss` over `data`, added to the pending gradients (default loss: cross-entropy,
   * mean over trained tokens). `temperature` divides the logits first: the RL losses need the
   * sampling temperature (1 when not given).
   */
  forwardBackward(data: readonly DatumInput[], loss: LossInput = { type: "cross_entropy" }, options: { temperature?: number } = {}): OpFuture<ForwardBackwardOutput> {
    return this.#submit(
      "forward_backward",
      () => {
        const wire = toLoss(loss);
        const temperature = options.temperature ?? (RL_LOSSES.has(wire.type) ? 1 : undefined);
        return { data: encodeData(data), loss: wire, ...(temperature !== undefined ? { temperature } : {}) };
      },
      (r) => strip(r as ForwardBackwardResult),
    );
  }

  /** Per-token log-probs (`logprobs[i]` predicts `tokens[i]`) under the current, base or initial weights, a live snapshot, or (on `mode: "sample"`) a hot-swapped adapter; nothing is trained. */
  forward(data: readonly DatumInput[], options: { weights?: SampleWeights | Snapshot; temperature?: number } = {}): OpFuture<ForwardOutput> {
    const rawWeights = options.weights;
    const snapshot = rawWeights instanceof Snapshot ? rawWeights : undefined;
    const weights = rawWeights instanceof Snapshot ? undefined : (resolveSampleWeights(rawWeights) ?? "current");
    return this.#submit(
      "forward",
      () => {
        const encoded = encodeData(data);
        const temperature = options.temperature !== undefined ? { temperature: options.temperature } : {};
        if (!snapshot) return { data: encoded, weights, ...temperature };
        return async () => {
          const seq = await snapshot.ready();
          return { data: encoded, weights: `snapshot:${seq}`, ...temperature };
        };
      },
      (r) => {
        const { logprobs, ...rest } = strip(r as ForwardResultData);
        return { ...rest, logprobs: logprobs.map(floats) };
      },
    );
  }

  /** One AdamW step on the pending gradients (`optim.adamW({ lr })`; betas 0.9/0.95, eps 1e-8, gradClip 1 by default). */
  optimStep(adamW: AdamWInput): OpFuture<OptimStepOutput> {
    return this.#submit("optim_step", () => toOptimStep(adamW), (r) => strip(r as OptimStepResult));
  }

  /** Pipelines `forwardBackward` + `optimStep`, awaits both, optionally logs metrics (best-effort) at `optimStep.step`, and returns a `StepResult`. */
  async trainStep(data: readonly DatumInput[], options: StepOptions): Promise<StepResult> {
    const fb = this.forwardBackward(
      data,
      options.loss,
      options.temperature !== undefined ? { temperature: options.temperature } : {},
    );
    const opt = this.optimStep(options.optim);
    const [fbRes, optRes] = await Promise.all([fb.result(), opt.result()]);
    if (options.log ?? true) {
      try {
        await this.logMetrics({ loss: fbRes.loss, ...(options.metrics ?? {}) }, { step: optRes.step });
      } catch {
        // Best-effort telemetry: never fail a completed optimizer step.
      }
    }
    return {
      step: optRes.step,
      loss: fbRes.loss,
      gradNorm: optRes.gradNorm,
      metrics: fbRes.metrics,
      forwardBackward: fbRes,
      optimStep: optRes,
    };
  }

  /** Samples from the current weights, in op order. Train a sample with `Datum.fromSample(result, sample)`. */
  sample(prompts: readonly PromptInput[] | TokenArray, options: SampleOptions): OpFuture<SampleOutput> {
    let media: MediaItem[][] = [];
    return this.#submit(
      "sample",
      () => {
        const body = sampleBody(prompts, options);
        media = promptMediaList(prompts);
        return body;
      },
      (r) => decodeSample(r, media),
    );
  }

  /** Streams token-by-token deltas from a sample op (SSE), with `.result()` returning the exact final `SampleOutput`. */
  sampleStream(prompts: readonly PromptInput[] | TokenArray, options: SampleOptions & { signal?: AbortSignal }): SampleStream {
    const { signal, ...rest } = options;
    const future = this.sample(prompts, { ...rest, stream: true });
    return this._streamSample(future, signal);
  }

  /** @internal */
  _streamSample(future: OpFuture<SampleOutput>, signal?: AbortSignal): SampleStream {
    const core = this.#core;
    const trainer = this;
    const trainerId = this.id;
    async function* iterate(): AsyncGenerator<SampleDelta, void, undefined> {
      const op = await future._tracked();
      let lastSeq = 0;
      let lastStreamId: readonly [number, number] | undefined;
      let lastEventId: string | undefined;
      let failures = 0;
      let connected = false;
      let lastError: unknown;
      const onOpen = () => {
        connected = true;
      };
      while (true) {
        try {
          for await (const sse of core.api.streamTrainerOp(trainerId, op.id, {
            ...(signal ? { signal } : {}),
            onOpen,
            ...(lastEventId !== undefined ? { lastEventId } : {}),
          })) {
            failures = 0;
            lastError = undefined;
            if (!sse.data) continue;
            const payload = JSON.parse(sse.data) as Record<string, unknown>;
            const ev = sse.event || "delta";
            if (ev === "delta") {
              const rawId = sse.id?.trim() ?? "";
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
              yield {
                index: Number(payload.index ?? 0),
                text: String(payload.delta_text ?? ""),
                tokens: Array.isArray(payload.delta_tokens) ? payload.delta_tokens.map(Number) : [],
                logprobs: Array.isArray(payload.delta_logprobs) ? payload.delta_logprobs.map(Number) : [],
                done: Boolean(payload.done ?? false),
                seq,
              };
            } else if (ev === "done") {
              if (
                typeof payload === "object" &&
                payload !== null &&
                ("status" in payload || "result" in payload || "result_url" in payload)
              ) {
                const doneOp = convertKeys(CODEC, "TrainerOp", payload, "decode") as TrainerOp;
                await trainer.#settleFromStream(future, doneOp);
              }
              return;
            } else if (ev === "error") {
              let errOp: TrainerOp;
              if (
                typeof payload === "object" &&
                payload !== null &&
                (payload.status === "failed" || (typeof payload.error === "object" && payload.error !== null))
              ) {
                errOp = convertKeys(CODEC, "TrainerOp", payload, "decode") as TrainerOp;
              } else {
                const base = future.op ?? op;
                const rawErr =
                  typeof payload === "object" && payload !== null
                    ? payload
                    : { code: "op_failed", message: String(payload) };
                errOp = {
                  ...base,
                  id: op.id,
                  trainerId,
                  type: future.type,
                  status: "failed",
                  error: {
                    code: typeof rawErr.code === "string" && rawErr.code !== "" ? rawErr.code : "op_failed",
                    message: typeof rawErr.message === "string" && rawErr.message !== "" ? rawErr.message : "The op failed.",
                    ...rawErr,
                  },
                };
              }
              await trainer.#settleFromStream(future, errOp);
              throw new TrainerOpError(errOp);
            }
          }
          if (future.done) {
            await future.result();
            return;
          }
        } catch (error) {
          if (error instanceof TrainerOpError) throw error;
          if (signal?.aborted || !canReconnect(error, connected)) throw error;
          lastError = error;
        }
        failures += 1;
        if (failures > MAX_SAMPLE_STREAM_RECONNECTS) {
          throw (
            lastError ??
            new APIConnectionError(`Lost the sample stream for op ${op.id} ${failures} times in a row.`, {
              code: "connection_error",
            })
          );
        }
        await core.poll.sleep(Math.min(250 * failures, 2_000), signal);
      }
    }
    return {
      future,
      [Symbol.asyncIterator]: () => iterate(),
      result: () => future.result(),
    };
  }

  async #settleFromStream(future: OpFuture<SampleOutput>, op: TrainerOp): Promise<void> {
    if (op.seq !== null && op.seq !== undefined) this.#outstanding.delete(op.seq);
    this.#lane.delete(op.id);
    const entry = this.#entries.get(future as OpFuture<unknown>) ?? {
      future: future as OpFuture<unknown>,
      decode: (r: unknown) => decodeSample(r),
    };
    await this.#settle(entry, op);
  }

  /**
   * Freezes the adapter as it is after the ops sent so far: a `Snapshot` to sample from while
   * training goes on (its samples queue until it is applied). Release it when done; a trainer
   * holds `maxSnapshots` (4) at most, and the server releases one unused for `snapshotTtlS`.
   */
  snapshot(): Snapshot {
    const future = this.#submit("snapshot", () => ({}), (r) => (r as { snapshot: { seq: number; step: number } }).snapshot);
    const posted = this.#tail.then(async () => {
      const seq = future.op?.seq;
      if (seq !== undefined && seq !== null) return seq;
      await future.result(); // the POST was refused: its error
      throw new GradError("The snapshot op has no seq; this is a server bug.", { code: "missing_seq" });
    });
    posted.catch(() => {});
    return new Snapshot(this, future, posted);
  }

  /** The trainer's pending and live snapshots. */
  async snapshots(options?: RequestOptions): Promise<SnapshotData[]> {
    return (await this.#core.api.listTrainerSnapshots(this.id, options)).data;
  }

  /** Mints a scoped server-side OpenAI + Anthropic sampling endpoint bound to this trainer (or snapshot). */
  async endpoint(options: TrainerEndpointOptions = {}): Promise<TrainerEndpoint> {
    const { snapshot, ttlS, thinking, preserveThinking, reasoningEffort, ...request } = options;
    let snapshotSeq: number | undefined;
    if (snapshot instanceof Snapshot) {
      snapshotSeq = await snapshot.posted;
    } else if (typeof snapshot === "number") {
      snapshotSeq = snapshot;
    } else if (snapshot !== undefined) {
      snapshotSeq = snapshot.seq;
    }
    const resp = await this.#core.api.createTrainerEndpointToken(
      this.id,
      {
        ...(snapshotSeq !== undefined ? { snapshotSeq } : {}),
        ...(ttlS !== undefined ? { ttlS } : {}),
        ...(thinking !== undefined ? { thinking } : {}),
        ...(preserveThinking !== undefined ? { preserveThinking } : {}),
        ...(reasoningEffort !== undefined ? { reasoningEffort } : {}),
      },
      request,
    );
    const resolveUrl = async (raw: string): Promise<string> => {
      if (raw.startsWith("http://") || raw.startsWith("https://")) return raw;
      const base = (await this.#core.baseURL()).replace(/\/+$/, "");
      return `${base}${raw}`;
    };
    const openaiBaseUrl = await resolveUrl(resp.openaiBaseUrl);
    const anthropicBaseUrl = await resolveUrl(resp.anthropicBaseUrl);
    return {
      trainerId: resp.trainerId,
      snapshotSeq: resp.snapshotSeq,
      openaiBaseUrl,
      anthropicBaseUrl,
      apiKey: resp.token,
      expiresAt: resp.expiresAt,
      trajectories: (sessionId, req) => this.trajectories(sessionId, req),
      clearSessions: (sessionId, req) => this.clearSessions(sessionId, req),
    };
  }

  /** Fetches recorded token-aligned trajectories captured on this trainer's server-side endpoint. */
  async trajectories(sessionId?: string, options?: RequestOptions): Promise<DecodedSessionTrajectory[]> {
    const resp =
      sessionId !== undefined
        ? await this.#core.api.getTrainerSessionTrajectories(this.id, sessionId, options)
        : await this.#core.api.listTrainerSessionTrajectories(this.id, undefined, options);
    return resp.data.map(decodeSessionTrajectory);
  }

  /** Clears recorded endpoint session trajectories (all sessions, or one `sessionId`). */
  async clearSessions(sessionId?: string, options?: RequestOptions): Promise<number> {
    const resp =
      sessionId !== undefined
        ? await this.#core.api.deleteTrainerSession(this.id, sessionId, options)
        : await this.#core.api.clearTrainerSessions(this.id, undefined, options);
    return resp.cleared;
  }

  /** @internal A snapshot sample: no seq, its requestKey makes a resend return the same op. Resolved through ops/wait. */
  _submitLane(snapshotSeq: Promise<number>, body: Record<string, unknown>, media: MediaItem[][] = []): OpFuture<SampleOutput> {
    const future = new OpFuture<SampleOutput>("sample");
    const entry: Entry = { future: future as OpFuture<unknown>, decode: (r) => decodeSample(r, media) };
    this.#entries.set(entry.future, entry);
    void (async () => {
      try {
        const seq = await snapshotSeq;
        const api = this.#core.api;
        const send = () => api.sampleTrainerSnapshot(this.id, seq, body as unknown as Parameters<typeof api.sampleTrainerSnapshot>[2]);
        let op: TrainerOp;
        try {
          op = await send();
        } catch (error) {
          if (isDefinite(error)) throw error;
          op = await send(); // the same requestKey: the op it created, if it did
        }
        entry.future._track(op);
        if (FINISHED.has(op.status)) {
          await this.#settle(entry, op);
          return;
        }
        this.#lane.set(op.id, entry);
        void this.#poll();
      } catch (error) {
        entry.future._settle({ error });
      }
    })();
    return future;
  }

  /** @internal */
  get _core(): Core {
    return this.#core;
  }

  /** Saves the full state (weights, AdamW state, pending gradients, step) as a bound Checkpoint to resume from, update, or promote. */
  saveState(options: { name?: string; ttlS?: number | null; metadata?: Record<string, unknown> } = {}): OpFuture<SaveStateOutput> {
    return this.#submit(
      "save_state",
      () => ({
        ...(options.name !== undefined ? { name: options.name } : {}),
        ...(options.ttlS !== undefined ? { ttlS: options.ttlS } : {}),
        ...(options.metadata !== undefined ? { metadata: options.metadata } : {}),
      }),
      (r) => {
        const raw = (r as SaveStateResult).checkpoint;
        return {
          checkpoint: new Checkpoint(this.#core, {
            workspaceId: "",
            runId: null,
            trainerId: this.id,
            attempt: 0,
            evalScore: null,
            format: null,
            sha256: "",
            sizeBytes: 0,
            metadata: raw.metadata ?? {},
            best: false,
            final: false,
            expiresAt: raw.expiresAt ?? null,
            createdAt: "",
            id: raw.id,
            step: raw.step,
          }),
        };
      },
    );
  }

  /** Exports the current adapter as a `peft_lora` artifact (default name: the trainer's). */
  export(options: { name?: string } = {}): OpFuture<ExportOutput> {
    return this.#submit("export", () => named(options), (r) => ({ artifact: new Artifact(this.#core, (r as { artifact: ConstructorParameters<typeof Artifact>[1] }).artifact) }));
  }

  /** Exactly the tokens and weights the worker trains for these chats. */
  render(data: readonly MessagesDatum[]): OpFuture<RenderOutput> {
    return this.#submit(
      "render",
      () => ({ data: data.map((d) => encodeMessages(d, ["messages", "tools", "trainOn", "thinking", "reasoningEffort"])) }),
      (r): RenderOutput => ({
        data: (r as RenderOutputWire).data.map((d) => ({
          tokens: ints(d.tokens),
          weights: floats(d.weights),
          truncated: d.truncated,
          ...(d.media !== undefined && d.media.length > 0 ? { media: d.media } : {}),
        })),
      }),
    );
  }

  /**
   * Closes the trainer once every op method called so far has been sent: the server runs them,
   * saves the final state (`lastCheckpoint`) and releases the GPU, and this waits until it has
   * (`status` closed or failed; `signal` stops waiting, not closing; `timeoutMs` bounds the total wait).
   * `abort: true` fails the ops the worker has not taken yet instead and returns at once (the ones it took finish).
   * Idempotent. Pending futures still resolve.
   */
  async close(options: { abort?: boolean; timeoutMs?: number } & RequestOptions = {}): Promise<this> {
    const { abort, timeoutMs, ...request } = options;
    const deadline = timeoutMs !== undefined ? this.#core.poll.now() + timeoutMs : undefined;
    const remaining = (): number | undefined => {
      if (deadline === undefined) return undefined;
      const left = deadline - this.#core.poll.now();
      if (left <= 0) throw new WaitTimeoutError(`trainer ${this.id} to close`, timeoutMs as number);
      return left;
    };
    const reqWithBudget = (left: number | undefined): RequestOptions =>
      left === undefined ? request : { ...request, timeoutMs: left };
    await this.#tail;
    const firstLeft = remaining();
    Object.assign(this, await this.#core.api.closeTrainer(this.id, { abort: abort ?? false }, reqWithBudget(firstLeft)));
    while (!abort && this.status !== "closed" && this.status !== "failed") {
      const left = remaining();
      const sleepMs = left === undefined ? CLOSE_POLL_MS : Math.min(CLOSE_POLL_MS, left);
      await this.#core.poll.sleep(sleepMs, request.signal);
      const refreshLeft = remaining();
      await this.refresh(reqWithBudget(refreshLeft));
    }
    return this;
  }

  async [Symbol.asyncDispose](): Promise<void> {
    await this.close();
  }

  #submit<T>(
    type: TrainerOpType,
    body: () => Record<string, unknown> | (() => Promise<Record<string, unknown>>),
    decode: (result: unknown) => T | Promise<T>,
  ): OpFuture<T> {
    const future = new OpFuture<T>(type);
    let payload: Record<string, unknown> | (() => Promise<Record<string, unknown>>);
    try {
      payload = body();
    } catch (error) {
      future._settle({ error });
      return future;
    }
    const entry: Entry = { future: future as OpFuture<unknown>, decode };
    this.#entries.set(entry.future, entry);
    this.#tail = this.#tail.then(() => this.#post(type, payload, entry));
    return future;
  }

  /** Sends one op POST (the transport retries it with the same seq and body). Never throws. */
  async #post(
    type: TrainerOpType,
    payloadOrFn: Record<string, unknown> | (() => Promise<Record<string, unknown>>),
    entry: Entry,
  ): Promise<void> {
    let payload: Record<string, unknown>;
    try {
      payload = typeof payloadOrFn === "function" ? await payloadOrFn() : payloadOrFn;
    } catch (error) {
      entry.future._settle({ error });
      return;
    }
    if (this.#resync) {
      try {
        this.#nextSeq = (await this.#core.api.getTrainer(this.id)).nextSeq;
        this.#resync = false;
      } catch (error) {
        entry.future._settle({ error });
        return;
      }
    }
    const seq = this.#nextSeq;
    try {
      const op = await this.#send(type, { seq, ...payload });
      this.#nextSeq = seq + 1;
      this.#track(seq, entry, op);
    } catch (error) {
      if (isDefinite(error)) {
        // Another sender took this seq: the next op re-reads next_seq instead of conflicting forever.
        if (error instanceof APIError && error.code === "seq_conflict") this.#resync = true;
        entry.future._settle({ error });
        return;
      }
      // No answer: the op may exist. If next_seq moved past it, a resend of the same body returns
      // it (another sender's op at this seq is a 409 instead, never mistaken for ours).
      try {
        const next = (await this.#core.api.getTrainer(this.id)).nextSeq;
        if (next > seq) {
          const op = await this.#send(type, { seq, ...payload });
          this.#nextSeq = seq + 1;
          this.#track(seq, entry, op);
          return;
        }
      } catch {
        this.#resync = true;
      }
      entry.future._settle({ error });
    }
  }

  #send(type: TrainerOpType, body: Record<string, unknown> & { seq: number }): Promise<TrainerOp> {
    const api = this.#core.api;
    const id = this.id;
    switch (type) {
      case "forward_backward":
        return api.trainerForwardBackward(id, body as unknown as Parameters<typeof api.trainerForwardBackward>[1]);
      case "forward":
        return api.trainerForward(id, body as unknown as Parameters<typeof api.trainerForward>[1]);
      case "optim_step":
        return api.trainerOptimStep(id, body as unknown as Parameters<typeof api.trainerOptimStep>[1]);
      case "sample":
        return api.trainerSample(id, body as unknown as Parameters<typeof api.trainerSample>[1]);
      case "save_state":
        return api.trainerSaveState(id, body as unknown as Parameters<typeof api.trainerSaveState>[1]);
      case "export":
        return api.trainerExport(id, body as unknown as Parameters<typeof api.trainerExport>[1]);
      case "render":
        return api.trainerRender(id, body as unknown as Parameters<typeof api.trainerRender>[1]);
      case "snapshot":
        return api.trainerSnapshot(id, body as unknown as Parameters<typeof api.trainerSnapshot>[1]);
    }
  }

  #track(seq: number, entry: Entry, op: TrainerOp | undefined): void {
    if (op) entry.future._track(op);
    if (op && FINISHED.has(op.status)) {
      void this.#settle(entry, op);
      return;
    }
    this.#outstanding.set(seq, entry);
    void this.#poll();
  }

  async #settle(entry: Entry, op: TrainerOp): Promise<void> {
    entry.future._track(op);
    if (op.status === "failed" || op.error) {
      entry.future._settle({ error: new TrainerOpError(op) });
      return;
    }
    try {
      const result = op.result ?? (op.resultUrl ? await this.#fetchResult(op) : undefined);
      if (result === undefined) throw new GradError(`Trainer op ${op.id} is done without a result; this is a server bug.`, { code: "missing_result" });
      entry.future._settle({ value: await entry.decode(result) });
      // Keep trainer.step current without a refresh().
      if (op.type === "optim_step") this.step = Math.max(this.step, (result as { step?: number }).step ?? 0);
    } catch (error) {
      entry.future._settle({ error });
    }
  }

  async #fetchResult(op: TrainerOp): Promise<unknown> {
    try {
      return convertKeys(CODEC, "TrainerOpResult", await this.#core.presignedJson(op.resultUrl as string), "decode");
    } catch (error) {
      if (error instanceof APIError && (error.status === 403 || error.status === 404)) {
        throw new GradError(`Trainer op ${op.id}'s result is gone (large results are kept 24 h).`, { code: "result_expired", cause: error });
      }
      throw error;
    }
  }

  /** One long-poll for every outstanding future, until none is left. */
  async #poll(): Promise<void> {
    if (this.#polling) return;
    this.#polling = true;
    let backoff = 500;
    let failures = 0;
    try {
      while (this.#outstanding.size > 0 || this.#lane.size > 0) {
        try {
          if (this.#lane.size > 0) {
            await this.#waitOps();
            backoff = 500;
            failures = 0;
            continue;
          }
          const lowest = Math.min(...this.#outstanding.keys());
          if (await this.#pollAwaited(lowest)) {
            backoff = 500;
            failures = 0;
            continue;
          }
          const page = await this.#core.api.listTrainerOps(this.id, { afterSeq: lowest - 1, wait: LONG_POLL_S, limit: 200 });
          for (const op of page.data) {
            const entry = this.#outstanding.get(op.seq ?? 0);
            if (!entry || !FINISHED.has(op.status)) continue;
            this.#outstanding.delete(op.seq ?? 0);
            await this.#settle(entry, op);
          }
          // A long-poll that answered empty at once (a proxy or an old server ignoring wait) must not spin.
          if (page.data.length === 0) await this.#core.poll.sleep(250);
          // Finished ops after a still-running one (an abort fails the queued ones first): the
          // listing would answer at once from now on, so wait on the lowest op itself.
          const entry = this.#outstanding.get(lowest);
          if (entry && page.data.length > 0) {
            const id = entry.future.op?.id;
            if (id === undefined) await this.#core.poll.sleep(1_000);
            else {
              const op = await this.#core.api.getTrainerOp(this.id, id, { wait: LONG_POLL_S });
              if (FINISHED.has(op.status) && this.#outstanding.delete(lowest)) await this.#settle(entry, op);
            }
          }
          backoff = 500;
          failures = 0;
        } catch (error) {
          if (!isTransient(error) || ++failures >= MAX_POLL_FAILURES) {
            for (const entry of [...this.#outstanding.values(), ...this.#lane.values()]) entry.future._settle({ error });
            this.#outstanding.clear();
            this.#lane.clear();
            return;
          }
          await this.#core.poll.sleep(backoff);
          backoff = Math.min(backoff * 2, 10_000);
        }
      }
    } finally {
      this.#polling = false;
    }
  }

  /**
   * While snapshot samples are outstanding: one ops/wait over every outstanding op of both lanes,
   * which answers as soon as one finished. Short (2 s), because it covers only the ops known when
   * it starts and rollouts keep sending new samples.
   */
  async #waitOps(): Promise<void> {
    const ids: string[] = [];
    for (const entry of this.#outstanding.values()) if (entry.future.op?.id) ids.push(entry.future.op.id);
    for (const id of this.#lane.keys()) ids.push(id);
    if (ids.length === 0) return;
    const page = await this.#core.api.waitTrainerOps(this.id, { ids: ids.slice(0, WAIT_IDS_MAX), waitS: LANE_POLL_S });
    for (const op of page.data) {
      if (!FINISHED.has(op.status)) continue;
      const seq = op.seq;
      const entry = seq === null || seq === undefined ? this.#lane.get(op.id) : this.#outstanding.get(seq);
      if (!entry) continue;
      if (seq === null || seq === undefined) this.#lane.delete(op.id);
      else this.#outstanding.delete(seq);
      await this.#settle(entry, op);
    }
  }

  /**
   * Waits on the lowest awaited op when an earlier one is still outstanding: its own long-poll,
   * then one listing (no wait) settles every op before it (they run in seq order). Waiting on the
   * listing instead would cost one request per op that finishes first. False: nothing to do here.
   */
  async #pollAwaited(lowest: number): Promise<boolean> {
    let target: number | undefined;
    for (const [seq, entry] of this.#outstanding) if (entry.future._wanted && (target === undefined || seq < target)) target = seq;
    const entry = target === undefined ? undefined : this.#outstanding.get(target);
    const id = entry?.future.op?.id;
    if (target === undefined || target === lowest || entry === undefined || id === undefined) return false;
    const op = await this.#core.api.getTrainerOp(this.id, id, { wait: LONG_POLL_S });
    if (!FINISHED.has(op.status)) return true;
    const page = await this.#core.api.listTrainerOps(this.id, { afterSeq: lowest - 1, limit: 200 });
    for (const done of [...page.data, op]) {
      const pending = this.#outstanding.get(done.seq ?? 0);
      if (!pending || !FINISHED.has(done.status)) continue;
      this.#outstanding.delete(done.seq ?? 0);
      await this.#settle(pending, done);
    }
    return true;
  }

  toJSON(): TrainerData {
    return { ...this } as TrainerData;
  }
}

type SampleOutputWire = {
  results: {
    promptTokens: Tensor;
    promptLogprobs?: Tensor | undefined;
    reset?: boolean;
    samples: {
      tokens: Tensor;
      logprobs: Tensor;
      topLogprobs?: TopLogprob[][] | undefined;
      text: string;
      finishReason: Sample["finishReason"];
      message?: SampledAssistantMessage;
      parsed?: boolean;
    }[];
  }[];
};

export type SampleWeights = string | Checkpoint | Artifact | SaveStateOutput | ExportOutput;

export interface SampleOptions {
  maxTokens: number;
  numSamples?: number;
  temperature?: number;
  topP?: number;
  topK?: number | null;
  topLogprobs?: number;
  promptLogprobs?: boolean;
  stop?: (string | number)[];
  seed?: number;
  /** Weights selector (`"current"`, `"base"`, `"initial"`, `"checkpoint:<id>"`, `"artifact:<id>"`, or a `Checkpoint`, `Artifact`, `SaveStateOutput`, or `ExportOutput`). */
  weights?: SampleWeights;
  /** Stream token-by-token deltas over `GET /v1/trainers/{id}/ops/{op_id}/stream`. */
  stream?: boolean;
}

const resolveSampleWeights = (weights: SampleWeights | undefined): string | undefined => {
  if (weights === undefined) return undefined;
  if (typeof weights === "string") return weights;
  if (weights instanceof Checkpoint) return `checkpoint:${weights.id}`;
  if (weights instanceof Artifact) return `artifact:${weights.id}`;
  if (typeof weights === "object" && weights !== null) {
    if ("checkpoint" in weights && weights.checkpoint?.id) return `checkpoint:${weights.checkpoint.id}`;
    if ("artifact" in weights && weights.artifact?.id) return `artifact:${weights.artifact.id}`;
  }
  throw new GradUsageError(
    "weights must be 'current', 'base', 'initial', 'checkpoint:<id>', 'artifact:<id>', Checkpoint, Artifact, SaveStateOutput, or ExportOutput.",
    "invalid_weights",
  );
};

const sampleBody = (prompts: readonly PromptInput[] | TokenArray, options: SampleOptions): Record<string, unknown> => {
  const weights = resolveSampleWeights(options.weights);
  return {
    prompts: onePrompt(prompts) ? [encodePrompt(prompts, 0)] : (prompts as readonly PromptInput[]).map(encodePrompt),
    numSamples: options.numSamples ?? 1,
    maxTokens: options.maxTokens,
    temperature: options.temperature ?? 1,
    topP: options.topP ?? 1,
    ...(options.topK !== undefined && options.topK !== null ? { topK: options.topK } : {}),
    ...(options.topLogprobs !== undefined && options.topLogprobs !== 0 ? { topLogprobs: options.topLogprobs } : {}),
    ...(options.promptLogprobs ? { promptLogprobs: true } : {}),
    ...(options.stop !== undefined ? { stop: options.stop } : {}),
    ...(options.seed !== undefined ? { seed: options.seed } : {}),
    ...(weights !== undefined ? { weights } : {}),
    ...(options.stream ? { stream: true } : {}),
  };
};

const decodeSample = (r: unknown, promptMedia: readonly MediaItem[][] = []): SampleOutput => {
  const results = (r as SampleOutputWire).results.map((res, idx) => {
    const media = promptMedia[idx];
    return {
      promptTokens: ints(res.promptTokens),
      ...(res.promptLogprobs !== undefined ? { promptLogprobs: floats(res.promptLogprobs) } : {}),
      ...(media !== undefined && media.length > 0 ? { media: [...media] } : {}),
      reset: res.reset ?? false,
      samples: res.samples.map((s) => ({
        tokens: ints(s.tokens),
        logprobs: floats(s.logprobs),
        ...(s.topLogprobs !== undefined ? { topLogprobs: s.topLogprobs } : {}),
        text: s.text,
        finishReason: s.finishReason,
        message: s.message ?? { role: "assistant", content: s.text },
        parsed: s.parsed ?? true,
      })),
    };
  });
  const out = { results } as SampleOutput;
  Object.defineProperty(out, "samples", {
    get: (): Sample[] => results.flatMap((item) => item.samples),
    enumerable: false,
    configurable: true,
  });
  return out;
};

const randomKey = (): string => {
  const bytes = new Uint8Array(16);
  globalThis.crypto.getRandomValues(bytes);
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
};

/**
 * Frozen weights of a trainer (`trainer.snapshot()`): an exact copy of the adapter after the ops
 * before it, to sample from while training goes on. `sample()` runs on the trainer's sample lane
 * (no seq; batched with other rollouts' turns, between training ops). Multi-turn rollouts send
 * `{ continue: { tokens, messages } }` prompts. Release it when done.
 */
export class Snapshot {
  readonly trainer: Trainer;
  readonly op: OpFuture<{ seq: number; step: number }>;
  readonly posted: Promise<number>;
  /** The snapshot op's seq (its id in the trainer), once its POST is answered. */
  seq: number | undefined;
  #released = false;

  /** @internal */
  constructor(trainer: Trainer, op: OpFuture<{ seq: number; step: number }>, posted: Promise<number>) {
    this.trainer = trainer;
    this.op = op;
    this.posted = posted;
    void posted.then((seq) => {
      this.seq = seq;
    }, () => {});
  }

  /** The seq, once the snapshot op is accepted (throws the POST's error if it was refused). */
  ready(): Promise<number> {
    return this.posted;
  }

  /** The optimizer step it froze (waits until the snapshot is applied). */
  async step(): Promise<number> {
    return (await this.op.result()).step;
  }

  /**
   * Samples from the snapshot. `requestKey` (default: random) makes a resend return the same op;
   * a sample still queued `deadlineS` (900) after it was sent fails `deadline_exceeded`, unrun and unbilled.
   */
  sample(prompts: readonly PromptInput[] | TokenArray, options: SampleOptions & { requestKey?: string; deadlineS?: number }): OpFuture<SampleOutput> {
    if (this.#released) {
      const refused = new OpFuture<SampleOutput>("sample");
      refused._settle({ error: new GradUsageError("This snapshot was released.", "snapshot_released") });
      return refused;
    }
    let body: Record<string, unknown>;
    let mediaList: MediaItem[][];
    try {
      body = { ...sampleBody(prompts, options), requestKey: options.requestKey ?? randomKey(), deadlineS: options.deadlineS ?? SAMPLE_DEADLINE_S };
      mediaList = promptMediaList(prompts);
    } catch (error) {
      const refused = new OpFuture<SampleOutput>("sample");
      refused._settle({ error });
      return refused;
    }
    return this.trainer._submitLane(this.posted, body, mediaList);
  }

  /** Streams token-by-token deltas from this snapshot (SSE). */
  sampleStream(
    prompts: readonly PromptInput[] | TokenArray,
    options: SampleOptions & { requestKey?: string; deadlineS?: number; signal?: AbortSignal },
  ): SampleStream {
    const { signal, ...rest } = options;
    const future = this.sample(prompts, { ...rest, stream: true });
    return this.trainer._streamSample(future, signal);
  }

  /** Mints a scoped server-side OpenAI + Anthropic sampling endpoint bound to this snapshot. */
  endpoint(options: Omit<TrainerEndpointOptions, "snapshot"> = {}): Promise<TrainerEndpoint> {
    return this.trainer.endpoint({ ...options, snapshot: this });
  }

  /** Fetches recorded token-aligned trajectories for this snapshot's trainer. */
  trajectories(sessionId?: string, options?: RequestOptions): Promise<DecodedSessionTrajectory[]> {
    return this.trainer.trajectories(sessionId, options);
  }

  /** Clears recorded endpoint session trajectories on this snapshot's trainer. */
  clearSessions(sessionId?: string, options?: RequestOptions): Promise<number> {
    return this.trainer.clearSessions(sessionId, options);
  }

  /** Releases it (idempotent): its queued samples fail `snapshot_released`. */
  async release(options?: RequestOptions): Promise<SnapshotData | undefined> {
    if (this.#released) return undefined;
    let seq: number;
    try {
      seq = await this.posted;
    } catch {
      this.#released = true; // never created
      return undefined;
    }
    const out = await this.trainer._core.api.releaseTrainerSnapshot(this.trainer.id, seq, options);
    this.#released = true;
    return out;
  }
}
type RenderOutputWire = { data: { tokens: Tensor; weights: Tensor; truncated: boolean; media?: MediaItem[] | undefined }[] };

const strip = <R extends { type: string }>(result: R): Omit<R, "type"> => {
  const { type: _type, ...rest } = result;
  return rest;
};

const named = (options: { name?: string }) => (options.name !== undefined ? { name: options.name } : {});

/** `sample([5, 6], ...)`: one prompt's token ids, not a list of prompts. */
const onePrompt = (prompts: readonly PromptInput[] | TokenArray): prompts is TokenArray =>
  ArrayBuffer.isView(prompts) || (prompts.length > 0 && typeof prompts[0] === "number");

export interface TrainerEndpointOptions extends RequestOptions {
  snapshot?: number | Snapshot | SnapshotData | undefined;
  ttlS?: number | undefined;
  thinking?: "auto" | "on" | "off" | undefined;
  preserveThinking?: boolean | undefined;
  reasoningEffort?: "low" | "medium" | "xhigh" | undefined;
}

export interface DecodedSessionSegment {
  tokens: Int32Array;
  weights: Float32Array;
  samplingLogprobs: Float32Array;
  turnIds: Int32Array;
  media?: MediaItem[] | undefined;
}

export interface DecodedSessionTrajectory {
  rolloutId: string;
  sessionId: string;
  messages: Record<string, unknown>[];
  tools?: TrainerSessionTrajectory["tools"];
  segments: DecodedSessionSegment[];
  turns: number;
  finishReason: string;
  policy: Record<string, unknown>;
  sampling: Record<string, unknown>;
  usage: TrainerSessionTrajectory["usage"];
  metrics: Record<string, number>;
}

export interface TrainerEndpoint {
  readonly trainerId: string;
  readonly snapshotSeq: number | null;
  readonly openaiBaseUrl: string;
  readonly anthropicBaseUrl: string;
  readonly apiKey: string;
  readonly expiresAt: string;
  trajectories(sessionId?: string, options?: RequestOptions): Promise<DecodedSessionTrajectory[]>;
  clearSessions(sessionId?: string, options?: RequestOptions): Promise<number>;
}

const decodeSessionTrajectory = (raw: TrainerSessionTrajectory): DecodedSessionTrajectory => ({
  rolloutId: raw.rolloutId,
  sessionId: raw.sessionId,
  messages: raw.messages,
  ...(raw.tools !== undefined ? { tools: raw.tools } : {}),
  segments: raw.segments.map((seg) => ({
    tokens: decodeTensor(seg.tokens) as Int32Array,
    weights: decodeTensor(seg.weights) as Float32Array,
    samplingLogprobs: decodeTensor(seg.samplingLogprobs) as Float32Array,
    turnIds: decodeTensor(seg.turnIds) as Int32Array,
    ...(seg.media !== undefined ? { media: seg.media } : {}),
  })),
  turns: raw.turns,
  finishReason: raw.finishReason,
  policy: raw.policy,
  sampling: raw.sampling,
  usage: raw.usage,
  metrics: raw.metrics,
});

// ---------------------------------------------------------------- resource

export interface TrainerOptions {
  project?: string | undefined;
  /** A hard spend cap: an op that could pass it is refused before it runs. */
  maxCostUsd: number;
  /** `"train"` (default) or `"sample"` (sample-only session without optimizer/grad buffers). */
  mode?: "train" | "sample" | undefined;
  /** `adapters.lora({ rank, alpha })` (the server's default: rank 32, alpha 32). */
  adapter?: AdapterSpec | undefined;
  /** Park (save the state, release the GPU) after this long with no op; 300 s by default, 30 to 900. */
  idleTimeoutS?: number | undefined;
  /** Save the state every N optimizer steps (bounds what a lost worker costs). */
  autosaveEvery?: number | undefined;
  /** Maximum concurrent pending or live snapshots (1 to 8; default 4). */
  maxSnapshots?: number | undefined;
  /** Release an idle snapshot after this many seconds without a sample (30 to 86400; default 600). */
  snapshotTtlS?: number | undefined;
  /** TTL in seconds (300 to 7776000) for automatic `autosave` and `park` checkpoints. */
  checkpointTtlS?: number | undefined;
  /** Optional target optimizer step count for console/TUI progress indicators. */
  totalSteps?: number | undefined;
  name?: string | undefined;
}

const trainerBody = (options: TrainerOptions, withAdapter: boolean) => {
  const { maxCostUsd, mode, adapter, idleTimeoutS, autosaveEvery, maxSnapshots, snapshotTtlS, checkpointTtlS, totalSteps, name, project, ...rest } = options as TrainerOptions & Record<string, unknown>;
  const unknown = Object.keys(rest).filter((k) => rest[k] !== undefined);
  if (unknown.length > 0) throw new GradUsageError(`trainers do not take ${unknown.map((k) => `'${k}'`).join(", ")}.`, "invalid_trainer");
  if (mode !== undefined && mode !== "train" && mode !== "sample") {
    throw new GradUsageError(`trainer mode must be "train" or "sample", got ${String(mode)}.`, "invalid_trainer");
  }
  let wireAdapter:
    | { kind: "lora"; rank?: number; alpha?: number; trainMultimodalProjector?: boolean }
    | undefined;
  if (adapter !== undefined) {
    if (!withAdapter) throw new GradUsageError("A resumed trainer keeps its checkpoint's adapter; adapter is refused.", "invalid_trainer");
    const { kind, rank, alpha, trainMultimodalProjector, ...other } = adapter as AdapterSpec & Record<string, unknown>;
    const extra = Object.keys(other).filter((k) => other[k] !== undefined);
    if (kind !== "lora" || extra.length > 0) throw new GradUsageError(`A trainer's adapter is adapters.lora({ rank, alpha, trainMultimodalProjector }) (no ${extra.join(", ") || kind}).`, "invalid_trainer");
    wireAdapter = {
      kind,
      ...(rank !== undefined ? { rank } : {}),
      ...(alpha !== undefined ? { alpha } : {}),
      ...(trainMultimodalProjector !== undefined
        ? { trainMultimodalProjector: Boolean(trainMultimodalProjector) }
        : {}),
    };
  }
  return {
    maxCostUsd,
    ...(mode !== undefined ? { mode } : {}),
    ...(wireAdapter !== undefined ? { adapter: wireAdapter } : {}),
    ...(idleTimeoutS !== undefined ? { idleTimeoutS } : {}),
    ...(autosaveEvery !== undefined ? { autosaveEvery } : {}),
    ...(maxSnapshots !== undefined ? { maxSnapshots } : {}),
    ...(snapshotTtlS !== undefined ? { snapshotTtlS } : {}),
    ...(checkpointTtlS !== undefined ? { checkpointTtlS } : {}),
    ...(totalSteps !== undefined ? { totalSteps } : {}),
    ...(project !== undefined ? { project } : {}),
    ...(name !== undefined ? { name } : {}),
  };
};

export type OpenSamplerParams =
  | ({ model: string | ArtifactRef | ExportOutput; checkpoint?: undefined } & Omit<TrainerOptions, "mode" | "adapter" | "autosaveEvery" | "checkpointTtlS">)
  | ({ checkpoint: string | { id: string } | { checkpoint: { id: string } } | SaveStateOutput; model?: undefined } & Omit<TrainerOptions, "mode" | "adapter" | "autosaveEvery" | "checkpointTtlS">);

/**
 * Decoupled sample-only client wrapping a `mode: "sample"` trainer.
 * Allocates no optimizer or gradient buffers; supports `await using sampler = await grad.openSampler(...)`.
 */
export class SamplingClient {
  readonly trainer: Trainer;

  constructor(trainer: Trainer) {
    this.trainer = trainer;
  }

  get id(): string {
    return this.trainer.id;
  }

  get model(): string {
    return this.trainer.model;
  }

  get modalities(): TrainerData["modalities"] {
    return this.trainer.modalities;
  }

  get mode(): TrainerData["mode"] {
    return this.trainer.mode;
  }

  get status(): TrainerData["status"] {
    return this.trainer.status;
  }

  get consoleUrl(): string | null | undefined {
    return this.trainer.consoleUrl;
  }

  get usage(): TrainerData["usage"] {
    return this.trainer.usage;
  }

  async refresh(options?: RequestOptions): Promise<this> {
    await this.trainer.refresh(options);
    return this;
  }

  sample(prompts: readonly PromptInput[] | TokenArray, options: SampleOptions): OpFuture<SampleOutput> {
    return this.trainer.sample(prompts, options);
  }

  sampleStream(prompts: readonly PromptInput[] | TokenArray, options: SampleOptions & { signal?: AbortSignal }): SampleStream {
    return this.trainer.sampleStream(prompts, options);
  }

  forward(data: readonly DatumInput[], options?: { weights?: SampleWeights | Snapshot; temperature?: number }): OpFuture<ForwardOutput> {
    return this.trainer.forward(data, options);
  }

  render(data: readonly MessagesDatum[]): OpFuture<RenderOutput> {
    return this.trainer.render(data);
  }

  snapshot(): Snapshot {
    return this.trainer.snapshot();
  }

  snapshots(options?: RequestOptions): Promise<SnapshotData[]> {
    return this.trainer.snapshots(options);
  }

  endpoint(options: TrainerEndpointOptions = {}): Promise<TrainerEndpoint> {
    return this.trainer.endpoint(options);
  }

  trajectories(sessionId?: string, options?: RequestOptions): Promise<DecodedSessionTrajectory[]> {
    return this.trainer.trajectories(sessionId, options);
  }

  clearSessions(sessionId?: string, options?: RequestOptions): Promise<number> {
    return this.trainer.clearSessions(sessionId, options);
  }

  async close(options?: { abort?: boolean; timeoutMs?: number } & RequestOptions): Promise<this> {
    await this.trainer.close(options);
    return this;
  }

  async [Symbol.asyncDispose](): Promise<void> {
    await this.close();
  }
}

export class TrainersResource {
  private readonly core: Core;

  constructor(core: Core) {
    this.core = core;
  }

  /**
   * Starts a trainer (queued until a GPU worker loads it; ops can be sent right away). `model` is
   * a catalog id (`qwen/qwen3-8b`) or a `peft_lora` artifact (`name@version` or an Artifact) to
   * keep training with a fresh optimizer (an Artifact, or `export()`'s result).
   */
  async create(params: { model: string | ArtifactRef | ExportOutput } & TrainerOptions, options?: RequestOptions): Promise<Trainer> {
    const { model: given, ...rest } = params;
    const model = typeof given === "object" && "artifact" in given ? given.artifact : given;
    const ref = typeof model === "string" ? model : artifactRef(model);
    const source = typeof model !== "string" || ref.includes("@") ? { fromArtifact: ref } : { model: ref };
    return new Trainer(this.core, await this.core.api.createTrainer({ ...source, ...trainerBody(rest, true) }, options));
  }

  /** A new trainer from a saved state (`saveState()`, an autosave, or a lost trainer's checkpoint): weights, AdamW state, pending gradients and step. */
  async resume(checkpoint: string | { id: string } | { checkpoint: { id: string } } | SaveStateOutput, params: Omit<TrainerOptions, "adapter">, options?: RequestOptions): Promise<Trainer> {
    const fromCheckpoint = typeof checkpoint === "string" ? checkpoint : "checkpoint" in checkpoint ? checkpoint.checkpoint.id : checkpoint.id;
    return new Trainer(this.core, await this.core.api.createTrainer({ fromCheckpoint, ...trainerBody(params, false) }, options));
  }

  /** Opens a decoupled sample-only client (`mode: "sample"`) on a model, artifact or checkpoint. */
  async openSampler(params: OpenSamplerParams, options?: RequestOptions): Promise<SamplingClient> {
    if (params.checkpoint !== undefined) {
      const { checkpoint, ...rest } = params;
      return new SamplingClient(await this.resume(checkpoint, { ...rest, mode: "sample" }, options));
    }
    const { model, ...rest } = params;
    return new SamplingClient(await this.create({ model, ...rest, mode: "sample" }, options));
  }

  async get(id: string, options?: RequestOptions): Promise<Trainer> {
    return new Trainer(this.core, await this.core.api.getTrainer(id, options));
  }

  /** Trainers, newest first; `search` matches names (any case) or the exact id. */
  list(options: { search?: string; limit?: number } & RequestOptions = {}): Paginator<Trainer> {
    const { search, limit, ...request } = options;
    return new Paginator(async (cursor) => {
      const page = await this.core.api.listTrainers({ q: search, limit, cursor }, request);
      return { data: page.data.map((t) => new Trainer(this.core, t)), nextCursor: page.nextCursor };
    }, request.signal);
  }

  /** Closes a trainer by id (see `Trainer.close`). */
  async close(id: string, options: { abort?: boolean } & RequestOptions = {}): Promise<Trainer> {
    const { abort, ...request } = options;
    return new Trainer(this.core, await this.core.api.closeTrainer(id, { abort: abort ?? false }, request));
  }
}
