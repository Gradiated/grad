import type {
  AdapterSpec,
  ChatMessage,
  ForwardBackwardResult,
  ForwardResult as ForwardResultData,
  OptimStepResult,
  SaveStateResult,
  Tensor,
  Trainer as TrainerData,
  TrainerLoss,
  TrainerOp,
  TrainerOpType,
} from "../generated/models.js";
import { CODEC } from "../generated/client.js";
import { APIError, convertKeys, GradError, type RequestOptions } from "../transport.js";
import type { Core } from "../core.js";
import { GradUsageError } from "../errors.js";
import { Paginator } from "../pagination.js";
import { isTransient } from "../polling.js";
import { type losses, type optim } from "../recipes.js";
import { Artifact, artifactRef, type ArtifactRef } from "./artifacts.js";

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

/** Token ids, and per-token `weights` (cross_entropy) or `coefficients` (linear); index 0 of both must be 0. */
export interface TokenDatum {
  tokens: TokenArray;
  weights?: FloatArray | undefined;
  coefficients?: FloatArray | undefined;
}

/** A chat, rendered on the worker with the base's pinned chat template. */
export interface MessagesDatum {
  messages: readonly ChatMessage[];
  tools?: readonly Record<string, unknown>[] | undefined;
  trainOn?: "last" | "all_assistant" | undefined;
  thinking?: "auto" | "on" | "off" | undefined;
}

export type DatumInput = TokenDatum | MessagesDatum;

/** A prompt to sample from: token ids, `{ tokens }` or a chat. */
export type PromptInput = TokenArray | { tokens: TokenArray } | Omit<MessagesDatum, "trainOn">;

export const Datum = {
  /**
   * The datum that trains a sample exactly as it was generated: `promptTokens + sample.tokens`,
   * weight 0 on the prompt and 1 on the sample (never re-render the messages).
   */
  fromSample(prompt: TokenArray | { promptTokens: TokenArray }, sample: { tokens: TokenArray }): TokenDatum {
    const promptTokens = "promptTokens" in prompt ? prompt.promptTokens : prompt;
    const tokens = new Int32Array(promptTokens.length + sample.tokens.length);
    tokens.set(promptTokens, 0);
    tokens.set(sample.tokens, promptTokens.length);
    const weights = new Float32Array(tokens.length);
    weights.fill(1, promptTokens.length);
    return { tokens, weights };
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
  if (isMessages(d)) return encodeMessages(d, ["messages", "tools", "trainOn", "thinking"]);
  if (!d || d.tokens === undefined) throw new GradUsageError(`data[${i}] needs tokens or messages.`, "invalid_datum");
  return {
    tokens: int32Tensor(d.tokens, `data[${i}].tokens`),
    ...(d.weights !== undefined ? { weights: float32Tensor(d.weights, `data[${i}].weights`) } : {}),
    ...(d.coefficients !== undefined ? { coefficients: float32Tensor(d.coefficients, `data[${i}].coefficients`) } : {}),
  };
};

const encodeData = (data: readonly DatumInput[]) => {
  if (!Array.isArray(data)) throw new GradUsageError("data must be an array of datums.", "invalid_datum");
  return data.map(encodeDatum);
};

const encodePrompt = (p: PromptInput, i: number) => {
  if (Array.isArray(p) || ArrayBuffer.isView(p)) return { tokens: int32Tensor(p as TokenArray, `prompts[${i}]`) };
  if (typeof p !== "object" || p === null) throw new GradUsageError(`prompts[${i}] is ${String(p)}: a prompt is token ids, { tokens } or { messages }.`, "invalid_datum");
  const prompt = p as { tokens: TokenArray } | Omit<MessagesDatum, "trainOn">;
  if ("tokens" in prompt) return { tokens: int32Tensor(prompt.tokens, `prompts[${i}].tokens`) };
  return encodeMessages(prompt, ["messages", "tools", "thinking"]);
};

// ---------------------------------------------------------------- losses and optimizer

export type LossInput = ReturnType<typeof losses.crossEntropy> | ReturnType<typeof losses.linear> | TrainerLoss;

const toLoss = (loss: LossInput): TrainerLoss => {
  if ("type" in loss) return loss;
  const { kind, ...rest } = loss as { kind: string; scale?: number; reduction?: string };
  if (rest.reduction !== undefined) {
    throw new GradUsageError("A trainer loss takes `scale`, not `reduction` (a recipe option): pass scale = 1 / the batch's weight sum to average.", "invalid_loss");
  }
  if (kind !== "cross_entropy" && kind !== "linear") throw new GradUsageError(`A trainer's loss is losses.crossEntropy() or losses.linear(), not ${kind}.`, "invalid_loss");
  return { type: kind, ...(rest.scale !== undefined ? { scale: rest.scale } : {}) };
};

export type AdamWInput = ReturnType<typeof optim.adamW>;

const toOptimStep = (adam: AdamWInput) => {
  if (typeof adam.lr !== "number") throw new GradUsageError("optimStep needs optim.adamW({ lr }) with a number lr (lr \"auto\" is for recipes).", "invalid_optimizer");
  const [beta1, beta2] = adam.betas ?? [0.9, 0.95];
  return { lr: adam.lr, beta1, beta2, eps: adam.eps ?? 1e-8, weightDecay: adam.weightDecay ?? 0, gradClipNorm: adam.gradClip ?? 1 };
};

// ---------------------------------------------------------------- results

export type ForwardBackwardOutput = Omit<ForwardBackwardResult, "type">;
export type ForwardOutput = Omit<ForwardResultData, "type" | "logprobs"> & { logprobs: Float32Array[] };
export type OptimStepOutput = Omit<OptimStepResult, "type">;
export interface Sample {
  tokens: Int32Array;
  logprobs: Float32Array;
  text: string;
  finishReason: "stop" | "length";
}
export interface SampleOutput {
  results: { promptTokens: Int32Array; samples: Sample[] }[];
}
export type SaveStateOutput = Omit<SaveStateResult, "type">;
export interface ExportOutput {
  artifact: Artifact;
}
export interface RenderOutput {
  data: { tokens: Int32Array; weights: Float32Array; truncated: boolean }[];
}

/** A trainer op that finished `failed`: `code` is the op error's (`trainer_lost`, `invalid_datum`, ...). */
export class TrainerOpError extends GradError {
  /** The op error's extra fields (`trainer_lost`: `checkpointId`, `step`, `lastAppliedSeq`, as sent). */
  readonly details: Record<string, unknown>;

  constructor(readonly op: TrainerOp) {
    const { code, message, ...details } = op.error ?? { code: "op_failed", message: "The op failed." };
    super(`Trainer op ${op.id} (${op.type}, seq ${op.seq}) failed: ${code}: ${message}`, { code });
    this.details = details;
  }
}

/**
 * A queued op. `result()` waits for it (and throws its error); `done` says whether it has
 * finished. Every op of a trainer resolves through one long-poll, so many futures cost one request.
 * It is a `PromiseLike`: `await fut` and `Promise.all([a, b])` work like `result()`.
 */
export class OpFuture<T> implements PromiseLike<T> {
  #done = false;
  #op: TrainerOp | undefined;
  readonly #promise: Promise<T>;
  #resolve!: (value: T) => void;
  #reject!: (error: unknown) => void;

  /** @internal */
  constructor(readonly type: TrainerOpType) {
    this.#promise = new Promise<T>((resolve, reject) => {
      this.#resolve = resolve;
      this.#reject = reject;
    });
    // An error nobody reads stays on the future; it must not crash the process as unhandled.
    this.#promise.catch(() => {});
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

  /** @internal */
  _track(op: TrainerOp): void {
    this.#op = op;
  }

  /** @internal */
  _settle(outcome: { value: T } | { error: unknown }): void {
    if (this.#done) return;
    this.#done = true;
    if ("value" in outcome) this.#resolve(outcome.value);
    else this.#reject(outcome.error);
  }
}

// ---------------------------------------------------------------- trainer

interface Entry {
  future: OpFuture<unknown>;
  decode: (result: unknown) => unknown;
}

const FINISHED = new Set(["done", "failed"]);
const LONG_POLL_S = 30;
/** How often close() re-reads the trainer while the server finishes its ops and saves the state. */
const CLOSE_POLL_MS = 1_000;
/** Consecutive failed long-polls (each already retried by the transport) before the futures fail: about 3 minutes. */
const MAX_POLL_FAILURES = 20;

/** A definite refusal: the server answered 4xx (not 408/429), so the op was not created and its seq is free. */
const isDefinite = (error: unknown): boolean =>
  (error instanceof APIError && error.status >= 400 && error.status < 500 && error.status !== 408 && error.status !== 429) ||
  error instanceof GradUsageError;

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

  /** Gradients of `loss` over `data`, added to the pending gradients (default loss: cross-entropy, mean over trained tokens). */
  forwardBackward(data: readonly DatumInput[], loss: LossInput = { type: "cross_entropy" }): OpFuture<ForwardBackwardOutput> {
    return this.#submit("forward_backward", () => ({ data: encodeData(data), loss: toLoss(loss) }), (r) => strip(r as ForwardBackwardResult));
  }

  /** Per-token log-probs (`logprobs[i]` predicts `tokens[i]`) under the current, base or initial weights; nothing is trained. */
  forward(data: readonly DatumInput[], options: { weights?: "current" | "base" | "initial" } = {}): OpFuture<ForwardOutput> {
    return this.#submit("forward", () => ({ data: encodeData(data), weights: options.weights ?? "current" }), (r) => {
      const { logprobs, ...rest } = strip(r as ForwardResultData);
      return { ...rest, logprobs: logprobs.map(floats) };
    });
  }

  /** One AdamW step on the pending gradients (`optim.adamW({ lr })`; betas 0.9/0.95, eps 1e-8, gradClip 1 by default). */
  optimStep(adamW: AdamWInput): OpFuture<OptimStepOutput> {
    return this.#submit("optim_step", () => toOptimStep(adamW), (r) => strip(r as OptimStepResult));
  }

  /** Samples from the current weights, in op order. Train a sample with `Datum.fromSample(result, sample)`. */
  sample(
    prompts: readonly PromptInput[] | TokenArray,
    options: { maxTokens: number; numSamples?: number; temperature?: number; topP?: number; stop?: (string | number)[]; seed?: number },
  ): OpFuture<SampleOutput> {
    return this.#submit(
      "sample",
      () => ({
        prompts: onePrompt(prompts) ? [encodePrompt(prompts, 0)] : (prompts as readonly PromptInput[]).map(encodePrompt),
        numSamples: options.numSamples ?? 1,
        maxTokens: options.maxTokens,
        temperature: options.temperature ?? 1,
        topP: options.topP ?? 1,
        ...(options.stop !== undefined ? { stop: options.stop } : {}),
        ...(options.seed !== undefined ? { seed: options.seed } : {}),
      }),
      (r) => ({
        results: (r as SampleOutputWire).results.map((res) => ({
          promptTokens: ints(res.promptTokens),
          samples: res.samples.map((s) => ({ tokens: ints(s.tokens), logprobs: floats(s.logprobs), text: s.text, finishReason: s.finishReason })),
        })),
      }),
    );
  }

  /** Saves the full state (weights, AdamW state, pending gradients, step) as a checkpoint to resume from. */
  saveState(options: { name?: string } = {}): OpFuture<SaveStateOutput> {
    return this.#submit("save_state", () => named(options), (r) => strip(r as SaveStateResult));
  }

  /** Exports the current adapter as a `peft_lora` artifact (default name: the trainer's). */
  export(options: { name?: string } = {}): OpFuture<ExportOutput> {
    return this.#submit("export", () => named(options), (r) => ({ artifact: new Artifact(this.#core, (r as { artifact: ConstructorParameters<typeof Artifact>[1] }).artifact) }));
  }

  /** Exactly the tokens and weights the worker trains for these chats. */
  render(data: readonly MessagesDatum[]): OpFuture<RenderOutput> {
    return this.#submit(
      "render",
      () => ({ data: data.map((d) => encodeMessages(d, ["messages", "tools", "trainOn", "thinking"])) }),
      (r) => ({ data: (r as RenderOutputWire).data.map((d) => ({ tokens: ints(d.tokens), weights: floats(d.weights), truncated: d.truncated })) }),
    );
  }

  /**
   * Closes the trainer once every op method called so far has been sent: the server runs them,
   * saves the final state (`lastCheckpoint`) and releases the GPU, and this waits until it has
   * (`status` closed or failed; `signal` stops waiting, not closing). `abort: true` fails the
   * unfinished ops instead and returns at once. Idempotent. Pending futures still resolve.
   */
  async close(options: { abort?: boolean } & RequestOptions = {}): Promise<this> {
    const { abort, ...request } = options;
    await this.#tail;
    Object.assign(this, await this.#core.api.closeTrainer(this.id, { abort: abort ?? false }, request));
    while (!abort && this.status !== "closed" && this.status !== "failed") {
      await this.#core.poll.sleep(CLOSE_POLL_MS, request.signal);
      await this.refresh(request);
    }
    return this;
  }

  #submit<T>(type: TrainerOpType, body: () => Record<string, unknown>, decode: (result: unknown) => T | Promise<T>): OpFuture<T> {
    const future = new OpFuture<T>(type);
    let payload: Record<string, unknown>;
    try {
      payload = body();
    } catch (error) {
      future._settle({ error });
      return future;
    }
    const entry: Entry = { future: future as OpFuture<unknown>, decode };
    this.#tail = this.#tail.then(() => this.#post(type, payload, entry));
    return future;
  }

  /** Sends one op POST (the transport retries it with the same seq and body). Never throws. */
  async #post(type: TrainerOpType, payload: Record<string, unknown>, entry: Entry): Promise<void> {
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
    if (op.status === "failed") {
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
      while (this.#outstanding.size > 0) {
        const lowest = Math.min(...this.#outstanding.keys());
        try {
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
            for (const entry of this.#outstanding.values()) entry.future._settle({ error });
            this.#outstanding.clear();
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

type SampleOutputWire = { results: { promptTokens: Tensor; samples: { tokens: Tensor; logprobs: Tensor; text: string; finishReason: "stop" | "length" }[] }[] };
type RenderOutputWire = { data: { tokens: Tensor; weights: Tensor; truncated: boolean }[] };

const strip = <R extends { type: string }>(result: R): Omit<R, "type"> => {
  const { type: _type, ...rest } = result;
  return rest;
};

const named = (options: { name?: string }) => (options.name !== undefined ? { name: options.name } : {});

/** `sample([5, 6], ...)`: one prompt's token ids, not a list of prompts. */
const onePrompt = (prompts: readonly PromptInput[] | TokenArray): prompts is TokenArray =>
  ArrayBuffer.isView(prompts) || (prompts.length > 0 && typeof prompts[0] === "number");

// ---------------------------------------------------------------- resource

export interface TrainerOptions {
  /** A hard spend cap: an op that could pass it is refused before it runs. */
  maxCostUsd: number;
  /** `adapters.lora({ rank, alpha })` (the server's default: rank 32, alpha 32). */
  adapter?: AdapterSpec | undefined;
  /** Park (save the state, release the GPU) after this long with no op; 300 s by default, 30 to 900. */
  idleTimeoutS?: number | undefined;
  /** Save the state every N optimizer steps (bounds what a lost worker costs). */
  autosaveEvery?: number | undefined;
  name?: string | undefined;
}

const trainerBody = (options: TrainerOptions, withAdapter: boolean) => {
  const { maxCostUsd, adapter, idleTimeoutS, autosaveEvery, name, ...rest } = options as TrainerOptions & Record<string, unknown>;
  const unknown = Object.keys(rest).filter((k) => rest[k] !== undefined);
  if (unknown.length > 0) throw new GradUsageError(`trainers do not take ${unknown.map((k) => `'${k}'`).join(", ")}.`, "invalid_trainer");
  let wireAdapter: { kind: "lora"; rank?: number; alpha?: number } | undefined;
  if (adapter !== undefined) {
    if (!withAdapter) throw new GradUsageError("A resumed trainer keeps its checkpoint's adapter; adapter is refused.", "invalid_trainer");
    const { kind, rank, alpha, ...other } = adapter as AdapterSpec & Record<string, unknown>;
    const extra = Object.keys(other).filter((k) => other[k] !== undefined);
    if (kind !== "lora" || extra.length > 0) throw new GradUsageError(`A trainer's adapter is adapters.lora({ rank, alpha }) (no ${extra.join(", ") || kind}).`, "invalid_trainer");
    wireAdapter = { kind, ...(rank !== undefined ? { rank } : {}), ...(alpha !== undefined ? { alpha } : {}) };
  }
  return {
    maxCostUsd,
    ...(wireAdapter !== undefined ? { adapter: wireAdapter } : {}),
    ...(idleTimeoutS !== undefined ? { idleTimeoutS } : {}),
    ...(autosaveEvery !== undefined ? { autosaveEvery } : {}),
    ...(name !== undefined ? { name } : {}),
  };
};

export class TrainersResource {
  constructor(private readonly core: Core) {}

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
  async resume(checkpoint: string | { id: string } | SaveStateOutput, params: Omit<TrainerOptions, "adapter">, options?: RequestOptions): Promise<Trainer> {
    const fromCheckpoint = typeof checkpoint === "string" ? checkpoint : "checkpoint" in checkpoint ? checkpoint.checkpoint.id : checkpoint.id;
    return new Trainer(this.core, await this.core.api.createTrainer({ fromCheckpoint, ...trainerBody(params, false) }, options));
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
