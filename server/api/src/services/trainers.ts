import { createHash } from "node:crypto";
import { z } from "zod";

import type { AuthPrincipal } from "../adapters.js";
import {
  MemoryCacheBackend,
  ReadThroughCache,
  type CacheBackend,
} from "../cache/index.js";
import { costForTokens, nanoUsd, trainSku } from "../catalog.js";
import { addDays, addSeconds } from "../clock.js";
import {
  RecipeKindSchema,
  type CreateTrainerRequest,
  type Datum,
  type LogTrainerMetricsRequest,
  type RecipeKind,
  type Snapshot,
  type Trainer,
  type TrainerJob,
  type TrainerMetricPoint,
  type TrainerOp,
  type TrainerStatus,
} from "../contracts.js";
import {
  MAX_LOGGED_METRICS_RETURNED,
  MAX_TRAINER_SEQ,
  tensorLength,
  type PER_TOKEN_FIELDS,
  type SampleChunk,
  type TRAINER_OP_TYPES,
} from "../contracts/trainers.js";
import { consolePath, consoleUrlField, type AppDependencies } from "../deps.js";
import { ApiError, conflict, forbidden, invalid, notFound } from "../errors.js";
import {
  MAX_MEDIA_BYTES_PER_OP,
  chatMediaAwareTokenBound,
  validateTrainerOpMedia,
  type MediaSummary,
} from "../media.js";
import { ObjectExistsError } from "../storage/types.js";
import { createOnce, type Created } from "../idempotency.js";
import { TRAINER_MAX_SEQ_LEN } from "../planner.js";
import { log } from "../telemetry/log.js";
import type {
  CheckpointRecord,
  IdempotencyInput,
  JobKind,
  JobRow,
  Page,
  TrainerOpAdapterRef,
  TrainerOpError,
  TrainerOpRecord,
  TrainerRecord,
  TrainerSnapshotRecord,
} from "../store/types.js";
import { holdBlob, toPublicArtifact } from "./artifacts.js";
import {
  closedBy,
  fenceOf,
  holdsLease,
  leased,
  leaseLost,
  loadForWorker,
  queueView,
  RELEASE,
  type JobKindHandler,
} from "./jobs.js";
import type { OpStreamBus, StreamEntry } from "./op-stream-bus.js";
import type { TrainerSignals } from "./trainer-signals.js";
import {
  artifactKey,
  jobBlobKey,
  uploadIncomplete,
  type UploadService,
} from "./uploads.js";
import { amountNanoUsd } from "./usage.js";

/**
 * Trainers (docs/TRAINER_API.md): a LoRA a client drives op by op on one GPU
 * worker. A trainer is a `trainer` job on the one queue; its ops are rows run
 * in seq order. Every change to a trainer (an op's enqueue and budget
 * reservation, its result, parking, close) takes the trainer row's lock.
 */

type OpType = (typeof TRAINER_OP_TYPES)[number];

/** Requests and results over this are objects in storage, never rows. */
export const INLINE_PAYLOAD_BYTES = 256 * 1024;
/** Large results are kept this long after their op finished. */
const RESULT_TTL_HOURS = 24;
/** Maximum streaming chunks accepted for a single op (hard cap). */
export const MAX_CHUNKS_PER_OP = 32_768;
const CHUNK_LEASE_CACHE_TTL_MS = 5_000;

interface ChunkLeaseEntry {
  kind: JobKind;
  worker_id: string | null;
  worker_key: string | null;
  attempt: number;
  op_status: TrainerOpRecord["status"];
  op_attempt: number | null;
}
/** A parked trainer closes this long after its last op. */
const PARKED_DAYS = 7;
/** Saved states expire like run checkpoints (checkpoint_ttl_days' default). */
const CHECKPOINT_TTL_DAYS = 30;
const URL_SECONDS = 900;
/**
 * Generated tokens a sample op may ask for (num_samples × prompts ×
 * max_tokens). Each comes back as a token id, a logprob and its text, about
 * 16 bytes of JSON, so this keeps a result well under the 32 MiB a worker can
 * post; more would fail the op after the GPU did the work.
 */
export const MAX_SAMPLE_TOKENS = 1024 * 1024;
/** Queued plus running sample-lane ops a trainer holds (429 sample_queue_full past it). */
export const MAX_SAMPLE_QUEUE = 1024;
/** How long a sample claim may wait for its batch to fill. */
const MAX_GATHER_MS = 500;

const BILLING_DENIED: TrainerOpError = {
  code: "billing_denied",
  message:
    "The workspace is out of balance, so this op did not run; top up and send it again.",
};

const chatTokenBound = chatMediaAwareTokenBound;

/** The per-token fields each loss reads (a token datum without one is refused). */
const LOSS_READS: Record<string, readonly (typeof PER_TOKEN_FIELDS)[number][]> =
  {
    cross_entropy: ["weights"],
    linear: ["coefficients"],
    importance_sampling: ["weights", "sampling_logprobs", "advantages"],
    ppo: ["weights", "sampling_logprobs", "advantages"],
    cispo: ["weights", "sampling_logprobs", "advantages"],
    dro: ["weights", "sampling_logprobs", "advantages"],
    stable_reinforce: ["weights", "sampling_logprobs", "advantages"],
    simpo: ["weights"],
    orpo: ["weights"],
    kto: ["weights", "ref_logprobs", "advantages"],
    npo: ["weights", "ref_logprobs"],
    kl_anchor: ["weights", "ref_logprobs"],
  };

/** Losses that accept rendered chat datums (they only read `weights`). */
const CHAT_COMPATIBLE_LOSSES = new Set(["cross_entropy", "simpo", "orpo"]);

/** Losses that require an even, non-empty list of paired `[chosen_0, rejected_0, ...]` datums. */
const PAIRED_LOSSES = new Set(["simpo", "orpo"]);

/** Ops rejected on `mode: "sample"` trainers with `422 sample_only_trainer`. */
const SAMPLE_ONLY_REJECTED_OPS: ReadonlySet<OpType> = new Set([
  "forward_backward",
  "optim_step",
  "save_state",
  "export",
]);

type Wire = Record<string, unknown>;

/**
 * A sample prompt's tokens at most: its tokens, or a chat's bound. A continue
 * is its trajectory plus the rest of the render, which is at most the whole
 * conversation's bound (a reset renders it all).
 */
const promptBound = (p: Wire): number => {
  if ("tokens" in p)
    return tensorLength(p.tokens as { dtype: "int32"; b64: string });
  if ("continue" in p) {
    const c = p.continue as Wire & { messages: unknown[]; tools?: unknown };

    return (
      tensorLength(c.tokens as { dtype: "int32"; b64: string }) +
      chatTokenBound(c)
    );
  }

  return chatTokenBound(p as { messages: unknown[] });
};

const isTokens = (d: Datum): d is Extract<Datum, { tokens: unknown }> =>
  "tokens" in d;

const sha256 = (text: string): string =>
  createHash("sha256").update(text).digest("hex");

/**
 * Writes a payload object at a key its content names; one already there is
 * the same bytes (a resend, a retried result), so it is left as it is.
 */
const putOnce = async (
  storage: AppDependencies["storage"],
  key: string,
  text: string,
): Promise<void> => {
  try {
    await storage.put(key, Buffer.from(text, "utf8"), {
      contentType: "application/json",
    });
  } catch (error) {
    if (!(error instanceof ObjectExistsError)) throw error;
  }
};

/** Dynamic USD formatting so small nonzero costs (e.g. $0.0042, $0.000042) never round to $0.00. */
export const formatUsd = (amount: number): string => {
  if (!Number.isFinite(amount) || amount === 0) return "$0.00";
  const abs = Math.abs(amount);
  let decimals = 2;
  if (abs < 0.01) {
    decimals = Math.min(8, Math.max(4, Math.ceil(-Math.log10(abs)) + 1));
  } else if (Math.round(abs * 100) / 100 !== abs) {
    decimals = 4;
  }
  const fixed = amount.toFixed(decimals);
  const trimmed = fixed.replace(/(\.\d{2}\d*?)0+$/, "$1");

  return `$${trimmed}`;
};

const payloadKey = (
  t: Pick<TrainerRecord, "workspace_id" | "id">,
  name: string,
): string =>
  `ws/${encodeURIComponent(t.workspace_id)}/trainers/${t.id}/ops/${name}.json`;

export const statusOf = (
  t: Pick<TrainerRecord, "status" | "attempt" | "ready_attempt">,
): TrainerStatus => {
  switch (t.status) {
    case "running":
      return t.ready_attempt === t.attempt ? "ready" : "loading";
    case "parked":
      return "parked";
    case "completed":
      return "closed";
    case "failed":
      return "failed";
    default:
      return "queued";
  }
};

/** Sample-lane ops pending (queued or running). */
const samplesPending = (t: TrainerRecord): number =>
  t.sample_queued + t.sample_running;

const SNAPSHOT_RELEASED: TrainerOpError = {
  code: "snapshot_released",
  message:
    "The snapshot this sample was queued on was released before it ran (its context manager exited, DELETE, its TTL, or the trainer stopped); take a new snapshot.",
};

/** What one generate call shares (sample-lane batching): every field but prompts and seed. */
export const sampleKey = (
  request: Record<string, unknown>,
  options?: { includeWeights?: boolean },
): string | null => {
  if (request.stream === true) return null; // streaming ops never coalesce (minimal TTFT)
  const { prompts: _, seed: _seed, weights, ...rest } = request;
  const config: Record<string, unknown> = {
    ...rest,
    ...(options?.includeWeights ? { weights: weights ?? "current" } : {}),
    num_samples: rest.num_samples ?? 1,
    temperature: rest.temperature ?? 1,
    top_p: rest.top_p ?? 1,
    top_k: rest.top_k ?? null,
    top_logprobs: rest.top_logprobs ?? 0,
    prompt_logprobs: rest.prompt_logprobs ?? false,
    stop: Array.isArray(rest.stop) && rest.stop.length > 0 ? rest.stop : null,
  };

  return sha256(JSON.stringify(config, Object.keys(config).sort()));
};

const snapshotOf = (weights: unknown): number | null => {
  const m = /^snapshot:(\d+)$/.exec(String(weights ?? ""));

  return m ? Number(m[1]) : null;
};

const tooManyRequests = (code: string, detail: string): ApiError =>
  new ApiError(429, code, "Too many requests", detail, 1);

const isOpen = (t: TrainerRecord): boolean =>
  t.status !== "completed" && t.status !== "failed";

export interface TrainerService {
  handler: JobKindHandler;
  create(
    workspaceId: string,
    body: CreateTrainerRequest,
    idempotency: IdempotencyInput | undefined,
  ): Promise<Created<Trainer>>;
  get(workspaceId: string, id: string): Promise<Trainer>;
  list(
    workspaceId: string,
    query: {
      limit: number;
      cursor?: string | undefined;
      q?: string | undefined;
    },
  ): Promise<Page<Trainer>>;
  close(workspaceId: string, id: string, abort: boolean): Promise<Trainer>;
  logMetrics(
    workspaceId: string,
    id: string,
    body: LogTrainerMetricsRequest,
  ): Promise<TrainerMetricPoint>;
  /** Enqueues op `body.seq`; `raw` is the request body as sent (its hash makes a resend idempotent). */
  submit(
    workspaceId: string,
    id: string,
    type: OpType,
    body: { seq: number } & Record<string, unknown>,
    raw: string,
  ): Promise<{ op: TrainerOp; created: boolean }>;
  getOp(
    workspaceId: string,
    id: string,
    opId: string,
    waitS: number,
    signal?: AbortSignal,
  ): Promise<TrainerOp>;
  listOps(
    workspaceId: string,
    id: string,
    query: {
      limit: number;
      cursor?: string | undefined;
      after_seq?: number | undefined;
      wait: number;
    },
    signal?: AbortSignal,
  ): Promise<Page<TrainerOp>>;
  /** The finished ops among `ids` (either lane), waiting up to `waitS` for the first. */
  waitOps(
    workspaceId: string,
    id: string,
    ids: string[],
    waitS: number,
    signal?: AbortSignal,
  ): Promise<TrainerOp[]>;
  listSnapshots(workspaceId: string, id: string): Promise<Snapshot[]>;
  releaseSnapshot(
    workspaceId: string,
    id: string,
    seq: number,
  ): Promise<Snapshot>;
  /** Enqueues a sample-lane op on snapshot `seq`; idempotent on `body.request_key`. */
  submitSample(
    workspaceId: string,
    id: string,
    seq: number,
    body: { request_key: string; deadline_s: number } & Record<string, unknown>,
    raw: string,
  ): Promise<{ op: TrainerOp; created: boolean }>;

  // Worker protocol.
  ready(
    principal: AuthPrincipal,
    id: string,
    body: {
      worker_id: string;
      attempt: number;
      tokenizer_repo: string | null;
      tokenizer_revision: string | null;
      template_revision: string;
      stop_token_ids: number[];
      max_seq_len?: number | undefined;
    },
  ): Promise<void>;
  /** Verifies trainer + op exist in `workspaceId` and returns the op (for SSE streaming). */
  getOpRecord(
    workspaceId: string,
    id: string,
    opId: string,
  ): Promise<TrainerOpRecord>;
  /** Reads streaming delta entries after `afterId` and returns the terminal `TrainerOp` once finished. */
  pollOpStream(
    workspaceId: string,
    id: string,
    opId: string,
    afterId: string,
    timeoutMs: number,
    signal?: AbortSignal,
  ): Promise<{
    entries: StreamEntry[];
    op: TrainerOp | null;
    terminal: boolean;
    busError?: boolean;
  }>;
  /** Worker: appends streaming delta chunks for a running op. */
  postOpChunks(
    principal: AuthPrincipal,
    id: string,
    opId: string,
    body: {
      worker_id: string;
      attempt: number;
      start_seq?: number | undefined;
      chunks: readonly SampleChunk[];
    },
  ): Promise<{ accepted: number }>;
  nextOp(
    principal: AuthPrincipal,
    id: string,
    body: {
      worker_id: string;
      attempt: number;
      after_seq: number;
      wait_s: number;
    },
    signal?: AbortSignal,
  ): Promise<{
    op: {
      id: string;
      seq: number;
      type: OpType;
      request: Record<string, unknown> | null;
      request_url: string | null;
      media_urls?: Record<string, string> | undefined;
      adapter_url?: string | null | undefined;
      adapter_key?: string | null | undefined;
      adapter_format?: string | null | undefined;
    } | null;
    close: boolean;
    samples: number;
    snapshots: number[];
  }>;
  opResult(
    principal: AuthPrincipal,
    id: string,
    seq: number,
    body: {
      worker_id: string;
      attempt: number;
      status: "done" | "failed" | "requeue";
      result?: Record<string, unknown> | undefined;
      error?: TrainerOpError | undefined;
      tokens: number;
      prompt_tokens?: number | undefined;
      sampled_tokens?: number | undefined;
      step: number;
      checkpoint_id?: string | undefined;
      upload_id?: string | undefined;
      manifest?: Record<string, unknown> | undefined;
      compute_ms: number;
    },
  ): Promise<{ accepted: boolean }>;
  claimSamples(
    principal: AuthPrincipal,
    id: string,
    body: {
      worker_id: string;
      attempt: number;
      max_tokens: number;
      gather_ms: number;
    },
    signal?: AbortSignal,
  ): Promise<{
    ops: {
      id: string;
      snapshot_seq: number;
      request: Record<string, unknown> | null;
      request_url: string | null;
      media_urls?: Record<string, string> | undefined;
      adapter_url?: string | null | undefined;
      adapter_key?: string | null | undefined;
      adapter_format?: string | null | undefined;
    }[];
  }>;
  sampleResult(
    principal: AuthPrincipal,
    id: string,
    opId: string,
    body: {
      worker_id: string;
      attempt: number;
      status: "done" | "failed" | "requeue";
      result?: Record<string, unknown> | undefined;
      error?: TrainerOpError | undefined;
      tokens: number;
      prompt_tokens?: number | undefined;
      sampled_tokens?: number | undefined;
      compute_ms: number;
    },
  ): Promise<{ accepted: boolean }>;
  saveState(
    principal: AuthPrincipal,
    id: string,
    body: {
      worker_id: string;
      attempt: number;
      seq: number;
      step: number;
      upload_id: string;
      reason: "save_state" | "autosave" | "park" | "close";
      name?: string | undefined;
      ttl_s?: number | null | undefined;
      metadata?: Record<string, unknown> | undefined;
    },
  ): Promise<{
    checkpoint_id: string;
    step: number;
    name: string | null;
    expires_at: string | null;
    metadata: Record<string, unknown>;
  }>;
  park(
    principal: AuthPrincipal,
    id: string,
    body: {
      worker_id: string;
      attempt: number;
      checkpoint_id?: string | null | undefined;
      draining: boolean;
    },
  ): Promise<{ parked: boolean }>;
  complete(
    principal: AuthPrincipal,
    id: string,
    body: {
      worker_id: string;
      attempt: number;
      status: string;
      error?: string | undefined;
    },
  ): Promise<Trainer>;
  createUpload(
    principal: AuthPrincipal,
    id: string,
    body: {
      worker_id: string;
      attempt: number;
      kind: string;
      sha256: string;
      size_bytes: number;
    },
  ): ReturnType<UploadService["ticket"]>;

  // Maintenance.
  /** Closes parked trainers PARKED_DAYS past their last op; returns how many. */
  closeIdle(now: Date): Promise<number>;
  /** Deletes large results RESULT_TTL_HOURS old; returns how many. */
  expireResults(now: Date): Promise<number>;
  /** Fails queued samples past their deadline (and re-parks trainers they woke); returns how many. */
  expireSamples(now: Date): Promise<number>;
  /** Releases live snapshots idle past their trainer's snapshot_ttl_s; returns how many. */
  releaseIdleSnapshots(now: Date): Promise<number>;
}

export const createTrainerService = (
  deps: AppDependencies,
  {
    uploads,
    signals,
    opStreamBus,
    cacheBackend,
  }: {
    uploads: UploadService;
    signals: TrainerSignals;
    opStreamBus: OpStreamBus;
    cacheBackend?: CacheBackend | undefined;
  },
): TrainerService => {
  const { store, storage, clock, catalog, settings } = deps;
  const CachedChunkLeaseSchema = z.object({
    kind: z.enum(["train", "import", "eval", "trainer"]),
    worker_id: z.string().nullable(),
    worker_key: z.string().nullable(),
    attempt: z.number().int(),
    op_status: z.enum(["queued", "running", "done", "failed"]),
    op_attempt: z.number().int().nullable(),
  });
  const chunkLeaseCache = new ReadThroughCache<ChunkLeaseEntry>({
    namespace: "trainer-chunk-lease",
    backend: cacheBackend ?? new MemoryCacheBackend({ clock }),
    clock,
    ttlMs: CHUNK_LEASE_CACHE_TTL_MS,
    validate: (raw) => {
      const parsed = CachedChunkLeaseSchema.safeParse(raw);

      return parsed.success ? parsed.data : undefined;
    },
  });

  const notifyStreamEof = async (opId: string, trainerId: string) => {
    await chunkLeaseCache.invalidate(`${trainerId}:${opId}`);
    try {
      await opStreamBus.append(opId, [
        { index: 0, delta_tokens: [], delta_text: "", eof: true },
      ]);
    } catch (error) {
      log("warn", "op-stream eof append failed", { error, job_id: trainerId });
    }
  };

  const load = async (workspaceId: string, id: string) => {
    const t = await store.trainers.get(workspaceId, id);
    if (!t) throw notFound("trainer", id);

    return t;
  };

  const loadById = async (id: string) => {
    const t = await store.trainers.getById(id);
    if (!t) throw notFound("trainer", id);

    return t;
  };

  /** The trainer locked for a write, in the caller's transaction. */
  const lock = async (id: string) => {
    const t = await store.trainers.lock(id);
    if (!t) throw notFound("trainer", id);

    return t;
  };

  const lookupExistingModel = (modelId: string) =>
    catalog.find(modelId) ?? catalog.findRetired?.(modelId);

  const toPublic = (
    t: TrainerRecord,
    queueMessage: string | null,
  ): Trainer => ({
    id: t.id,
    name: t.name,
    model: t.model,
    modalities: [...(lookupExistingModel(t.model)?.modalities ?? ["text"])],
    mode: t.mode,
    adapter: t.adapter,
    status: statusOf(t),
    step: t.step,
    total_steps: t.total_steps,
    next_seq: t.next_seq + 1,
    pending_ops: t.pending_ops,
    closing: t.close_seq !== null && isOpen(t),
    max_snapshots: t.max_snapshots,
    snapshot_ttl_s: t.snapshot_ttl_s,
    checkpoint_ttl_s: t.checkpoint_ttl_s,
    sample_queue: { queued: t.sample_queued, running: t.sample_running },
    utilization: {
      train_s: t.train_ms / 1000,
      sample_s: t.sample_ms / 1000,
      ready_s:
        (t.ready_ms +
          (t.ready_at
            ? Math.max(0, clock.now().getTime() - Date.parse(t.ready_at))
            : 0)) /
        1000,
    },
    usage: {
      tokens: t.tokens,
      cost_usd: t.cost_usd,
      ...(t.prompt_tokens > 0 || t.sampled_tokens > 0
        ? {
            prompt_tokens: t.prompt_tokens,
            sampled_tokens: t.sampled_tokens,
          }
        : {}),
    },
    max_cost_usd: t.max_cost_usd,
    reserved_cost_usd: costForTokens(
      t.reserved_tokens,
      t.price_per_million_tokens,
    ),
    price_per_million_tokens: t.price_per_million_tokens,
    calibrated_lrs: { ...(lookupExistingModel(t.model)?.calibrated_lrs ?? {}) },
    idle_timeout_s: t.idle_timeout_s,
    max_seq_len: t.max_seq_len,
    tokenizer: t.info
      ? { repo: t.info.tokenizer_repo, revision: t.info.tokenizer_revision }
      : null,
    template_revision:
      t.info?.template_revision ??
      lookupExistingModel(t.model)?.template_revision ??
      null,
    stop_token_ids: t.info?.stop_token_ids ?? null,
    queue_message: queueMessage,
    from_artifact: t.from_artifact_id,
    from_checkpoint: t.from_checkpoint_id,
    last_checkpoint: t.state_checkpoint_id,
    error: t.error,
    created_at: t.created_at,
    closed_at: t.closed_at,
    ...consoleUrlField(settings.consoleUrl, consolePath.trainer(t.id)),
  });

  const isCheckpointExpired = (
    ckpt: CheckpointRecord,
    nowMs: number,
  ): boolean =>
    ckpt.expired_at !== null ||
    (ckpt.expires_at !== null && Date.parse(ckpt.expires_at) <= nowMs);

  const userMetadataOf = (ckpt: CheckpointRecord): Record<string, unknown> => {
    const raw = ckpt.metadata.user_metadata;
    return raw && typeof raw === "object" && !Array.isArray(raw)
      ? (raw as Record<string, unknown>)
      : {};
  };

  /**
   * Verifies every referenced `media_id` exists in `workspaceId`, matches its
   * usage kind, and stays within `MAX_MEDIA_BYTES_PER_OP`. Returns the unique ids.
   */
  const verifyMediaRefs = async (
    workspaceId: string,
    summary: MediaSummary,
    where: string,
  ): Promise<string[] | null> => {
    if (summary.mediaIds.size === 0) return null;
    const ids = [...summary.mediaIds.keys()];
    const found = await store.media.getMany(workspaceId, ids);
    const byId = new Map(found.map((m) => [m.id, m]));
    let totalBytes = summary.totalBytes;
    for (const [mediaId, expectedKind] of summary.mediaIds) {
      const rec = byId.get(mediaId);
      if (!rec) throw notFound("media", mediaId);
      if (rec.kind !== expectedKind) {
        throw invalid(
          "invalid_media",
          `${where}: media '${mediaId}' has kind '${rec.kind}', expected '${expectedKind}'.`,
        );
      }
      totalBytes += rec.size_bytes;
    }
    if (totalBytes > MAX_MEDIA_BYTES_PER_OP) {
      throw invalid(
        "media_too_large",
        `${where}: total media (${totalBytes} bytes) exceeds the ${MAX_MEDIA_BYTES_PER_OP}-byte per-op limit.`,
      );
    }

    return ids;
  };

  /** Presigns GET URLs for `mediaIds` owned by `workspaceId` (for worker op claims). */
  const presignMediaUrls = async (
    workspaceId: string,
    mediaIds: readonly string[] | null,
  ): Promise<Record<string, string> | undefined> => {
    if (!mediaIds || mediaIds.length === 0) return undefined;
    const found = await store.media.getMany(workspaceId, mediaIds);
    const byId = new Map(found.map((m) => [m.id, m]));
    const urls: Record<string, string> = {};
    for (const id of mediaIds) {
      const rec = byId.get(id);
      if (!rec) throw notFound("media", id);
      urls[id] = await uploads.downloadUrl(rec.storage_key, URL_SECONDS);
    }

    return urls;
  };

  /**
   * Resolves hot-swapped `weights` (`checkpoint:<id>` / `artifact:<id>`) on a
   * `mode: "sample"` trainer; returns null for `current` / `base` / `initial`.
   */
  const resolveSampleAdapter = async (
    t: TrainerRecord,
    rawWeights: unknown,
  ): Promise<TrainerOpAdapterRef | null> => {
    if (typeof rawWeights !== "string") return null;
    if (
      rawWeights === "current" ||
      rawWeights === "base" ||
      rawWeights === "initial"
    ) {
      return null;
    }
    if (t.mode !== "sample") {
      throw invalid(
        "invalid_weights",
        `Hot-swapping weights '${rawWeights}' on sample is only supported on mode="sample" trainers (create one with mode="sample" or client.open_sampler(...)).`,
      );
    }
    if (rawWeights.startsWith("checkpoint:")) {
      const ckptId = rawWeights.slice("checkpoint:".length);
      const ckpt = await store.artifacts.getCheckpoint(t.workspace_id, ckptId);
      if (!ckpt) throw notFound("checkpoint", ckptId);
      if (isCheckpointExpired(ckpt, clock.now().getTime())) {
        throw new ApiError(
          410,
          "checkpoint_expired",
          "Checkpoint expired",
          `Checkpoint '${ckpt.id}' expired at ${ckpt.expires_at ?? ckpt.expired_at} and is no longer available.`,
        );
      }
      const isTrainerState = ckpt.trainer_id !== null;
      const fmt = ckpt.format ?? (ckpt.metadata.format as string | undefined);
      if (!isTrainerState && fmt !== "peft_lora") {
        throw invalid(
          "incompatible_adapter",
          `Checkpoint '${ckpt.id}' has format '${fmt ?? "unknown"}'; sample hot-swap requires a peft_lora or trainer_state checkpoint.`,
        );
      }
      const ckptModel =
        ckpt.base_model ||
        (typeof ckpt.metadata.model === "string" ? ckpt.metadata.model : "");
      if (ckptModel !== t.model) {
        throw invalid(
          "incompatible_base_model",
          `Checkpoint '${ckpt.id}' was trained on '${ckptModel}', which does not match this session's base model '${t.model}'.`,
        );
      }

      return {
        key: `checkpoint:${ckpt.id}`,
        storage_key: ckpt.storage_key,
        format: isTrainerState ? "trainer_state" : "peft_lora",
        checkpoint_id: ckpt.id,
      };
    }
    if (rawWeights.startsWith("artifact:")) {
      const artRef = rawWeights.slice("artifact:".length);
      const artifact = await store.artifacts.get(t.workspace_id, artRef);
      if (!artifact) throw notFound("artifact", artRef);
      if (artifact.format !== "peft_lora") {
        throw invalid(
          "incompatible_adapter",
          `Artifact '${artifact.id}' is '${artifact.format}'; sample hot-swap requires a 'peft_lora' artifact.`,
        );
      }
      if (artifact.base_model !== t.model) {
        throw invalid(
          "incompatible_base_model",
          `Artifact '${artifact.id}' is for base model '${artifact.base_model}', which does not match this session's base model '${t.model}'.`,
        );
      }

      return {
        key: `artifact:${artifact.id}`,
        storage_key: artifact.storage_key,
        format: "peft_lora",
      };
    }

    throw invalid(
      "invalid_weights",
      `Unsupported sample weights '${rawWeights}'.`,
    );
  };

  /** Public trainers, with the queue's view for the queued ones. */
  const publicAll = async (
    rows: readonly TrainerRecord[],
  ): Promise<Trainer[]> => {
    const queued = rows.filter((t) => t.status === "queued");
    const snapshot = queued.length
      ? await store.jobs.queueSnapshot(
          "trainer",
          queued.map((t) => t.id),
          clock.now(),
        )
      : null;

    return rows.map((t) =>
      toPublic(
        t,
        snapshot && t.status === "queued"
          ? (queueView(
              t,
              snapshot,
              settings.queue.maxRunning.trainer,
              "trainer",
            ).queue_message ?? "Waiting for a GPU worker")
          : null,
      ),
    );
  };

  const publicOne = async (t: TrainerRecord): Promise<Trainer> =>
    (await publicAll([t]))[0] as Trainer;

  const publicOp = async (op: TrainerOpRecord): Promise<TrainerOp> => ({
    id: op.id,
    trainer_id: op.trainer_id,
    seq: op.seq,
    lane: op.lane,
    snapshot_seq: op.snapshot_seq,
    request_key: op.client_key,
    type: op.type as OpType,
    status: op.status,
    ...(op.result
      ? { result: op.result as NonNullable<TrainerOp["result"]> }
      : {}),
    result_url: op.result_key
      ? await storage.presignDownload(op.result_key, URL_SECONDS, {
          forClient: true,
        })
      : null,
    error: op.error,
    usage: {
      tokens: op.tokens,
      cost_usd: op.cost_usd,
      ...(op.prompt_tokens > 0 || op.sampled_tokens > 0
        ? {
            prompt_tokens: op.prompt_tokens,
            sampled_tokens: op.sampled_tokens,
          }
        : {}),
    },
    compute_ms: op.compute_ms,
    created_at: op.created_at,
    started_at: op.started_at,
    finished_at: op.finished_at,
  });

  const deleteQuietly = async (keys: readonly (string | null)[]) => {
    for (const key of keys) {
      if (!key) continue;
      await storage.delete(key).catch((error: unknown) => {
        // The workspace purge (ws/<ws>/) and the TTL sweep catch what this misses.
        log("warn", "trainer payload not deleted", { key, error });
      });
    }
  };

  /**
   * What a lost trainer still has: its last saved state, the step it is at
   * and the last op it applied (the ops after it are lost).
   */
  const lostError = async (t: TrainerRecord): Promise<TrainerOpError> => {
    const ckpt = t.state_checkpoint_id
      ? await store.artifacts.getCheckpoint(
          t.workspace_id,
          t.state_checkpoint_id,
        )
      : null;

    return {
      code: "trainer_lost",
      message: ckpt
        ? `The trainer's worker was lost. Its last saved state is checkpoint '${ckpt.id}' (step ${ckpt.step}); resume with from_checkpoint (the ops after it are gone).`
        : "The trainer's worker was lost before it saved any state; create a new trainer.",
      checkpoint_id: ckpt?.id ?? null,
      step: ckpt?.step ?? 0,
      last_applied_seq: ckpt ? Number(ckpt.metadata.seq ?? 0) : 0,
    };
  };

  /** Fails the trainer and its pending ops (in the caller's transaction). */
  const fail = async (
    t: TrainerRecord,
    message: string,
    opError: TrainerOpError,
    fence = fenceOf(t, ["running", "queued", "parked"]),
  ): Promise<void> => {
    const now = clock.now().toISOString();
    const updated = await store.trainers.update(
      t.id,
      {
        ...RELEASE,
        ...unloaded(t),
        status: "failed",
        error: message,
        finished_at: now,
        closed_at: now,
      },
      fence,
    );
    if (!updated) throw leaseLost(t.id);
    const keys = await store.trainers.failPending(t.id, opError);
    await store.trainers.releaseSnapshots(t.id);
    await deleteQuietly(keys);
  };

  /** The patch that ends a loaded interval (utilization's ready time). */
  const unloaded = (t: TrainerRecord) =>
    t.ready_at
      ? {
          ready_ms:
            t.ready_ms +
            Math.max(0, clock.now().getTime() - Date.parse(t.ready_at)),
          ready_at: null,
        }
      : {};

  const publicSnapshot = (s: TrainerSnapshotRecord): Snapshot => ({
    trainer_id: s.trainer_id,
    seq: s.seq,
    step: s.step,
    status: s.status,
    created_at: s.created_at,
    last_sample_at: s.last_sample_at,
    released_at: s.released_at,
  });

  /** Releases a snapshot and fails its queued samples (in the caller's transaction); returns their request keys. */
  const release = async (trainerId: string, seq: number) => {
    await store.trainers.updateSnapshot(trainerId, seq, {
      status: "released",
      released_at: clock.now().toISOString(),
    });

    return store.trainers.failSamples(
      trainerId,
      { snapshotSeq: seq },
      SNAPSHOT_RELEASED,
    );
  };

  /**
   * Settles a queued trainer that has no pending ops left on either lane (in
   * the caller's transaction, with the trainer locked): closes it if close was
   * called, else returns it to parked if a sample/op had woken it from parked.
   */
  const settleQueuedIfEmpty = async (t: TrainerRecord): Promise<void> => {
    if (t.status !== "queued" || t.pending_ops + samplesPending(t) > 0) return;
    if (t.close_seq !== null) {
      const now = clock.now().toISOString();
      await store.trainers.update(
        t.id,
        { status: "completed", closed_at: now, finished_at: now },
        fenceOf(t, ["queued"]),
      );
      await store.trainers.releaseSnapshots(t.id);
    } else if (t.parked_at !== null) {
      await store.trainers.update(
        t.id,
        { status: "parked" },
        fenceOf(t, ["queued"]),
      );
    }
  };

  /** A snapshot an op names, refused when it can't run (404 / 409 snapshot_released). */
  const usableSnapshot = async (t: TrainerRecord, seq: number) => {
    const snap = await store.trainers.getSnapshot(t.id, seq);
    if (!snap) throw notFound("snapshot", `${t.id}@${seq}`);
    if (snap.status === "released") {
      throw conflict(
        "snapshot_released",
        `Snapshot ${seq} of trainer '${t.id}' was released${snap.released_at ? ` at ${snap.released_at}` : ""}; take a new one.`,
      );
    }

    return snap;
  };

  /** The worst-case tokens of an op (its budget reservation), after checking its shape. */
  const worstTokens = (
    t: TrainerRecord,
    type: OpType,
    body: Record<string, unknown>,
  ): number => {
    const tooLong = (where: string, n: number) =>
      invalid(
        "datum_too_long",
        `${where} has ${n} tokens; this trainer takes at most ${t.max_seq_len} (max_seq_len).`,
      );
    if (type === "forward_backward" || type === "forward") {
      const data = body.data as Datum[];
      const loss = body.loss as { type: string } | undefined;
      if (
        loss &&
        PAIRED_LOSSES.has(loss.type) &&
        (data.length < 2 || data.length % 2 !== 0)
      ) {
        throw invalid(
          "invalid_datum",
          `The ${loss.type} loss expects an even, non-empty list of paired [chosen_0, rejected_0, ...] datums; got ${data.length}.`,
        );
      }
      let total = 0;
      const reads = loss ? LOSS_READS[loss.type] : undefined;
      data.forEach((d, i) => {
        if (!isTokens(d)) {
          if (loss && !CHAT_COMPATIBLE_LOSSES.has(loss.type)) {
            throw invalid(
              "invalid_datum",
              `data[${i}] is a chat; the ${loss.type} loss reads per-token ${(reads ?? []).join(", ")}, so send tokens.`,
            );
          }
          total += chatTokenBound(d);
          return;
        }
        const n = tensorLength(d.tokens);
        if (n > t.max_seq_len) throw tooLong(`data[${i}]`, n);
        const missing = (reads ?? []).filter((k) => d[k] === undefined);
        if (loss && missing.length > 0) {
          throw invalid(
            "invalid_datum",
            `data[${i}] has no ${missing.join(" or ")}: the ${loss.type} loss reads ${(reads ?? []).join(", ")}.`,
          );
        }
        total += n;
      });

      return total;
    }
    if (type === "sample") {
      const prompts = body.prompts as Array<Record<string, unknown>>;
      const samples = body.num_samples as number;
      const maxTokens = body.max_tokens as number;
      const generated = prompts.length * samples * maxTokens;
      if (generated > MAX_SAMPLE_TOKENS) {
        throw invalid(
          "sample_too_large",
          `This sample asks for up to ${generated} generated tokens (prompts × num_samples × max_tokens); one sample op takes at most ${MAX_SAMPLE_TOKENS}. Split the prompts across several sample ops.`,
        );
      }
      let total = 0;
      prompts.forEach((p, i) => {
        const n = promptBound(p);
        // A continue clamps max_tokens to the room left (the worker's check).
        if ("tokens" in p && n + maxTokens > t.max_seq_len) {
          throw tooLong(
            `prompts[${i}] with max_tokens ${maxTokens}`,
            n + maxTokens,
          );
        }
        total += samples * (n + maxTokens);
      });

      return total;
    }

    return 0;
  };

  /** One usage row per op that processed tokens (in the caller's transaction, under the lock). */
  const recordUsage = (
    t: TrainerRecord,
    attempt: number,
    tokens: number,
    cost: number,
    promptTokens = 0,
    sampledTokens = 0,
  ) =>
    store.usage.record({
      idempotencyKey: `trainer-usage:${t.id}:${attempt}:${t.tokens + tokens}`,
      workspaceId: t.workspace_id,
      kind: "trainer",
      refId: t.id,
      attempt,
      tokensFrom: t.tokens,
      tokensThrough: t.tokens + tokens,
      promptTokens,
      sampledTokens,
      costUsd: cost,
      amountNanoUsd: amountNanoUsd(tokens, nanoUsd(t.price_per_million_tokens)),
      priceVersion: t.price_version ?? catalog.priceVersion,
      sku: trainSku(t.model),
    });

  const DEADLINE_EXCEEDED: TrainerOpError = {
    code: "deadline_exceeded",
    message:
      "This sample was still queued at its deadline (deadline_s), so it did not run and is not billed.",
  };

  /** Fails this trainer's queued samples past their deadline (unrun, unbilled). */
  const expireOwnSamples = async (id: string) => {
    const keys = await store.trainers.failSamples(
      id,
      { expiredBefore: clock.now() },
      DEADLINE_EXCEEDED,
    );
    await deleteQuietly(keys);
  };

  const handler: JobKindHandler = {
    onClaim: async (job, renewed) => {
      const t = await loadById(job.id);
      if (!renewed) {
        // Out of balance: its ops fail now and it parks, before a GPU loads
        // it for nothing (a draining worker's requeue would otherwise bounce
        // it between workers). Topped up, the next op resumes it.
        if ((await deps.billing.canContinue?.(t.workspace_id)) === false) {
          const keys: string[] = [];
          await store.transaction(async () => {
            const locked = await lock(t.id);
            const now = clock.now().toISOString();
            const closing = locked.close_seq !== null;
            const released = await store.trainers.update(
              t.id,
              {
                ...RELEASE,
                status: closing ? "completed" : "parked",
                ...(closing
                  ? { closed_at: now, finished_at: now }
                  : { parked_at: now }),
              },
              fenceOf(job),
            );
            if (released) {
              keys.push(
                ...(await store.trainers.failPending(t.id, BILLING_DENIED)),
              );
              if (closing) await store.trainers.releaseSnapshots(t.id);
            }
          });
          await deleteQuietly(keys);
          return null;
        }
        await store.trainers.update(t.id, { parked_at: null }, fenceOf(job));
      }
      const rawState = t.state_checkpoint_id
        ? await store.artifacts.getCheckpoint(
            t.workspace_id,
            t.state_checkpoint_id,
          )
        : null;
      const state =
        rawState && !isCheckpointExpired(rawState, clock.now().getTime())
          ? rawState
          : null;
      // A saved state carries the starting adapter (forward weights="initial"):
      // the artifact is loaded only by a trainer that has none yet.
      const base =
        !state && t.from_artifact_id
          ? await store.artifacts.get(t.workspace_id, t.from_artifact_id)
          : null;
      if (
        (t.state_checkpoint_id && !state) ||
        (!state && t.from_artifact_id && !base)
      ) {
        const reason =
          t.state_checkpoint_id && !state
            ? `The trainer's saved state '${t.state_checkpoint_id}' expired or was deleted; it can't resume.`
            : `The starting artifact '${t.from_artifact_id}' was deleted.`;
        await store.transaction(async () =>
          fail(
            t,
            reason,
            { ...(await lostError(t)), message: reason },
            fenceOf(job),
          ),
        );
        return null;
      }

      const ownState = state !== null && state.trainer_id === t.id;
      const job_: TrainerJob = {
        id: t.id,
        kind: "trainer",
        attempt: job.attempt,
        lease_seconds: job.lease_seconds,
        lease_expires_at: job.lease_expires_at as string,
        run: null,
        import: null,
        artifact_import: null,
        eval: null,
        price_per_million_tokens: t.price_per_million_tokens,
        max_cost_usd: Math.max(0, t.max_cost_usd - t.cost_usd),
        dataset: null,
        resume: state
          ? {
              checkpoint_id: state.id,
              step: state.step,
              download_url: await uploads.downloadUrl(state.storage_key),
            }
          : null,
        base: base
          ? {
              artifact_id: base.id,
              sha256: base.sha256,
              download_url: await uploads.downloadUrl(base.storage_key),
            }
          : null,
        trainer: {
          id: t.id,
          workspace_id: t.workspace_id,
          name: t.name,
          model: t.model,
          mode: t.mode,
          adapter: t.adapter,
          idle_timeout_s: t.idle_timeout_s,
          max_seq_len: t.max_seq_len,
          // A state of another trainer (from_checkpoint) applied that trainer's ops.
          // A sample-only trainer parks without saving a checkpoint, so it always
          // resumes from its own applied_seq on the server.
          applied_seq:
            t.mode === "sample" || ownState ? t.applied_seq : state ? null : 0,
          autosave_every: t.autosave_every,
        },
      };

      return job_;
    },

    stopReason: async (job) =>
      (await deps.billing.canContinue?.(job.workspace_id)) === false
        ? "insufficient_balance"
        : null,

    onLeaseLost: async (job: JobRow, fence) => {
      const t = await loadById(job.id);
      // Fail loud: the GPU state since the last save is gone, and replaying
      // ops (or dropping optimizer steps) would train something else.
      await fail(
        t,
        `The trainer's worker was lost (lease expired)${
          t.state_checkpoint_id
            ? `; resume from checkpoint '${t.state_checkpoint_id}' with from_checkpoint`
            : ""
        }.`,
        await lostError(t),
        fence,
      );
    },
  };

  /** The release a trainer's export creates, from the uploaded bundle. */
  /** Creates the release in the caller's transaction (the blob lock holds the bundle until it commits). */
  const exportArtifact = async (
    t: TrainerRecord,
    seq: number,
    name: string,
    blob: { key: string; sha256: string; sizeBytes: number },
    manifest: Record<string, unknown>,
  ) => {
    if (!(await holdBlob(deps, blob.key))) throw uploadIncomplete(blob.sha256);

    const parsedKind = RecipeKindSchema.safeParse(manifest.recipe_kind);
    const recipeKind: RecipeKind = parsedKind.success
      ? parsedKind.data
      : "trainer";

    return store.artifacts.createRelease({
      workspaceId: t.workspace_id,
      name,
      runId: null,
      sourceId: null,
      baseModel: t.model,
      recipeKind,
      format: "peft_lora",
      storageKey: blob.key,
      sha256: blob.sha256,
      sizeBytes: blob.sizeBytes,
      manifest: {
        ...manifest,
        schema: "grad.artifact/1",
        format: "peft_lora",
        recipe_kind: recipeKind,
        provenance: { source: "trainer", trainer_id: t.id },
        trainer_id: t.id,
        trainer_seq: seq,
      },
      evalReport: null,
    });
  };

  return {
    handler,

    create: (workspaceId, body, idempotency) =>
      createOnce(
        idempotency,
        (key) => store.jobs.findIdempotent(workspaceId, key),
        async (id) => publicOne(await load(workspaceId, id)),
        async () => {
          let model = body.model;
          let adapter: TrainerRecord["adapter"] = {
            kind: "lora" as const,
            rank: body.adapter?.rank ?? 32,
            alpha: body.adapter?.alpha ?? 32,
            ...(body.adapter?.train_multimodal_projector
              ? { train_multimodal_projector: true }
              : {}),
          };
          let fromArtifact: string | null = null;
          let state: string | null = null;
          let step = 0;
          if (body.from_artifact) {
            const artifact = await store.artifacts.get(
              workspaceId,
              body.from_artifact,
            );
            if (!artifact) throw notFound("artifact", body.from_artifact);
            if (artifact.format !== "peft_lora") {
              throw invalid(
                "artifact_not_trainable",
                `Artifact '${artifact.id}' is ${artifact.format}; a trainer continues a peft_lora adapter.`,
              );
            }
            const a = (artifact.manifest.adapter ?? {}) as Record<
              string,
              unknown
            >;
            model = artifact.base_model;
            adapter = {
              kind: "lora",
              rank: Number(a.rank ?? adapter.rank),
              alpha: Number(a.alpha ?? adapter.alpha),
              ...(a.train_multimodal_projector === true
                ? { train_multimodal_projector: true }
                : {}),
            };
            fromArtifact = artifact.id;
          }
          if (body.from_checkpoint) {
            const ckpt = await store.artifacts.getCheckpoint(
              workspaceId,
              body.from_checkpoint,
            );
            if (!ckpt) {
              throw notFound("checkpoint", body.from_checkpoint);
            }
            if (isCheckpointExpired(ckpt, clock.now().getTime())) {
              throw new ApiError(
                410,
                "checkpoint_expired",
                "Checkpoint expired",
                `Checkpoint '${ckpt.id}' expired at ${ckpt.expires_at ?? ckpt.expired_at} and its saved state is no longer available.`,
              );
            }
            if (!ckpt.trainer_id) {
              throw invalid(
                "checkpoint_not_resumable",
                `Checkpoint '${ckpt.id}' is a run's; a trainer resumes a trainer's saved state (start a stage from an artifact with from_artifact).`,
              );
            }
            const m = ckpt.metadata;
            model = String(m.model);
            adapter = m.adapter as typeof adapter;
            state = ckpt.id;
            step = ckpt.step;
            if (typeof m.from_artifact_id === "string" && m.from_artifact_id) {
              fromArtifact = m.from_artifact_id;
            } else if (ckpt.trainer_id) {
              const origin = await store.trainers.getById(ckpt.trainer_id);
              fromArtifact = origin?.from_artifact_id ?? null;
            }
          }
          const mode = body.mode;
          const allowRetired =
            Boolean(body.from_checkpoint) ||
            (Boolean(body.from_artifact) && mode === "sample");
          const entry = model
            ? (catalog.find(model) ??
              (allowRetired ? catalog.findRetired?.(model) : undefined))
            : undefined;
          const price = model
            ? (catalog.priceFor(model) ??
              (allowRetired ? entry?.price_per_million_tokens_usd : undefined))
            : undefined;
          const allowedForMode =
            mode === "sample"
              ? entry?.family === "llm"
              : entry?.recipes.includes("sft") === true;
          if (!model || !entry || !allowedForMode || price === undefined) {
            throw invalid(
              "unknown_model",
              mode === "sample"
                ? `'${model}' is not a causal LM in this catalog; GET /v1/base-models lists them.`
                : `'${model}' is not a trainable causal LM here; GET /v1/base-models lists them.`,
            );
          }
          if (
            adapter.train_multimodal_projector &&
            !entry.modalities.some((m) => m !== "text")
          ) {
            throw invalid(
              "unsupported_modality",
              `Model '${entry.id}' is text-only (modalities: [${entry.modalities.join(", ")}]); train_multimodal_projector requires a multimodal model.`,
            );
          }
          // Cloud: the workspace must have balance for what the trainer may spend.
          const check = await deps.billing.checkCanStartRun(
            workspaceId,
            body.max_cost_usd,
          );
          if (!check.allowed) {
            throw forbidden(
              "billing_denied",
              check.reason ?? "Insufficient balance to start this trainer.",
            );
          }

          const created = await store.trainers.create({
            workspaceId,
            maxAttempts: settings.maxAttempts,
            maxQueued: settings.queue.maxQueued,
            idempotency,
            name:
              body.name ??
              `${model.split("/").at(-1)}-${mode === "sample" ? "sampler" : "trainer"}`,
            model,
            mode,
            adapter,
            maxCostUsd: body.max_cost_usd,
            idleTimeoutS: body.idle_timeout_s,
            autosaveEvery: body.autosave_every ?? null,
            maxSeqLen: Math.min(entry.max_context_tokens, TRAINER_MAX_SEQ_LEN),
            pricePerMillionTokens: price,
            priceVersion: catalog.priceVersion,
            fromArtifactId: fromArtifact,
            fromCheckpointId: body.from_checkpoint ?? null,
            stateCheckpointId: state,
            step,
            totalSteps: body.total_steps ?? null,
            minGpuMemoryGb: entry.min_gpu_memory_gb,
            maxSnapshots: body.max_snapshots,
            snapshotTtlS: body.snapshot_ttl_s,
            checkpointTtlS: body.checkpoint_ttl_s ?? null,
          });

          return publicOne(created);
        },
      ),

    get: async (workspaceId, id) => {
      const record = await load(workspaceId, id);
      const [trainer, loggedMetrics] = await Promise.all([
        publicOne(record),
        store.trainers.listMetrics(record.id, MAX_LOGGED_METRICS_RETURNED),
      ]);

      return { ...trainer, logged_metrics: loggedMetrics };
    },

    logMetrics: async (workspaceId, id, body) => {
      const record = await load(workspaceId, id);

      return store.trainers.insertMetric({
        trainerId: record.id,
        step: body.step,
        metrics: body.metrics,
        timestamp: body.timestamp ?? clock.now().toISOString(),
      });
    },

    list: async (workspaceId, { limit, cursor, q }) => {
      const page = await store.trainers.list(
        workspaceId,
        { limit, cursor },
        { q },
      );

      return {
        data: await publicAll(page.data),
        next_cursor: page.next_cursor,
      };
    },

    close: async (workspaceId, id, abort) => {
      const t0 = await load(workspaceId, id);
      const keys: string[] = [];
      await store.transaction(async () => {
        const t = await lock(t0.id);
        if (!isOpen(t)) return;
        if (abort) {
          // The ops no worker has taken fail now. The ones it took (the op it
          // runs and the one it prefetched) finish and report like any other:
          // it applies them, so failing them would hide steps the final
          // state has.
          keys.push(
            ...(await store.trainers.failPending(
              t.id,
              {
                code: "trainer_closed",
                message:
                  "The trainer was closed with abort before this op ran.",
              },
              ["queued"],
            )),
          );
        }
        // Without a worker no op is running: abort leaves none pending.
        const pending = abort ? 0 : t.pending_ops + samplesPending(t);
        const now = clock.now().toISOString();
        // No worker holds it: it closes now (its last saved state stays).
        if (t.status !== "running" && pending === 0) {
          await store.trainers.update(
            t.id,
            {
              status: "completed",
              close_seq: t.next_seq,
              closed_at: now,
              finished_at: now,
            },
            fenceOf(t, ["queued", "parked"]),
          );
          await store.trainers.releaseSnapshots(t.id);
          return;
        }
        await store.trainers.update(t.id, {
          close_seq: t.close_seq ?? t.next_seq,
        });
      });
      await deleteQuietly(keys);

      return publicOne(await loadById(t0.id));
    },

    submit: async (workspaceId, id, type, body, raw) => {
      const t0 = await load(workspaceId, id);
      if (t0.mode === "sample" && SAMPLE_ONLY_REJECTED_OPS.has(type)) {
        throw invalid(
          "sample_only_trainer",
          `Trainer '${t0.id}' was created in sample mode and does not accept '${type}' ops (allowed: sample, forward, render, snapshot).`,
        );
      }
      const hash = sha256(raw);
      const mediaSummary = validateTrainerOpMedia(
        t0.model,
        lookupExistingModel(t0.model)?.modalities ?? ["text"],
        type,
        body,
      );
      const mediaIds = await verifyMediaRefs(workspaceId, mediaSummary, type);
      const adapterRef =
        type === "sample" ? await resolveSampleAdapter(t0, body.weights) : null;
      const maxTokens = worstTokens(t0, type, body);
      if (
        maxTokens > 0 &&
        (await deps.billing.canContinue?.(workspaceId)) === false
      ) {
        throw forbidden(
          "billing_denied",
          "Insufficient balance: top up to run token ops.",
        );
      }
      const { seq, ...request } = body;
      if (adapterRef) {
        request.weights = adapterRef.key;
      }
      if (type === "optim_step" && request.lr === "auto") {
        const objective =
          typeof request.objective === "string" ? request.objective : "sft";
        const lrs = lookupExistingModel(t0.model)?.calibrated_lrs;
        const calibrated =
          lrs && Object.hasOwn(lrs, objective) ? lrs[objective] : undefined;
        if (calibrated === undefined) {
          throw invalid(
            "uncalibrated_model",
            `Model '${t0.model}' has no calibrated learning rate for objective '${objective}'; pass a numeric lr.`,
          );
        }
        request.lr = calibrated;
      }
      // A large request is an object at a key its seq and hash name, written
      // before the trainer's lock: a storage stall never holds the lock (and
      // a database connection) that every op, result and close of the
      // trainer waits on. A resend writes the same bytes; a refused op's
      // object is deleted below.
      const requestKey =
        Buffer.byteLength(raw, "utf8") > INLINE_PAYLOAD_BYTES
          ? payloadKey(t0, `${seq}-${hash}-in`)
          : null;
      let created = false;
      try {
        if (requestKey) {
          await putOnce(storage, requestKey, JSON.stringify(request));
        }
        const out = await store.transaction(async () => {
          const t = await lock(t0.id);
          const existing = await store.trainers.getOpBySeq(t.id, seq);
          if (existing) {
            if (existing.request_hash === hash && existing.type === type) {
              return { op: await publicOp(existing), created: false };
            }
            throw conflict(
              "seq_conflict",
              `Op seq ${seq} already exists with a different body; the next op must carry seq ${t.next_seq + 1}.`,
            );
          }
          if (!isOpen(t) || t.close_seq !== null) {
            throw conflict(
              t.status === "failed" ? "trainer_failed" : "trainer_closed",
              t.status === "failed"
                ? `Trainer '${t.id}' failed: ${t.error ?? "see its error"}.`
                : `Trainer '${t.id}' is ${t.status === "completed" ? "closed" : "closing"}; it takes no more ops.`,
            );
          }
          if (seq !== t.next_seq + 1) {
            throw conflict(
              "seq_conflict",
              `Op seq ${seq} is out of order: the next op must carry seq ${t.next_seq + 1}.`,
            );
          }
          const reads = snapshotOf(body.weights);
          if (type === "forward" && reads !== null) {
            await usableSnapshot(t, reads);
          }
          if (type === "snapshot") {
            const held = await store.trainers.listSnapshots(t.id);
            if (held.length >= t.max_snapshots) {
              throw conflict(
                "too_many_snapshots",
                `Trainer '${t.id}' holds ${held.length} snapshots (seqs ${held.map((x) => x.seq).join(", ")}), its max_snapshots; release one (DELETE /v1/trainers/${t.id}/snapshots/{seq}, or exit its context manager) first.`,
              );
            }
          }
          if (maxTokens > 0) {
            const reserved = costForTokens(
              t.reserved_tokens,
              t.price_per_million_tokens,
            );
            const worst = costForTokens(maxTokens, t.price_per_million_tokens);
            if (t.cost_usd + reserved + worst > t.max_cost_usd) {
              throw conflict(
                "budget_exceeded",
                `This op could cost ${formatUsd(worst)} (${maxTokens} tokens at most); the trainer has spent ${formatUsd(t.cost_usd)} and reserved ${formatUsd(reserved)} of its ${formatUsd(t.max_cost_usd)} cap. save_state, export and close still work.`,
              );
            }
          }
          const op = await store.trainers.insertOp({
            trainerId: t.id,
            seq,
            type,
            sampleKey:
              t.mode === "sample" && type === "sample"
                ? sampleKey(request, { includeWeights: true })
                : null,
            request: requestKey ? null : request,
            requestKey,
            requestHash: hash,
            maxTokens,
            mediaIds,
            adapterRef,
          });
          if (type === "snapshot")
            await store.trainers.insertSnapshot(t.id, seq);
          // A parked trainer resumes: its job is claimable again.
          if (t.status === "parked") {
            await store.trainers.update(
              t.id,
              { status: "queued" },
              fenceOf(t, ["parked"]),
            );
          }

          return { op: await publicOp(op), created: true };
        });
        created = out.created;

        return out;
      } finally {
        // Not this request's op: unless a row names the object (a resend of a
        // pending op, a commit whose answer was lost), it is an orphan.
        if (requestKey && !created) {
          const kept = await store.trainers
            .getOpBySeq(t0.id, seq)
            .catch(() => null);
          if (kept?.request_key !== requestKey) {
            await deleteQuietly([requestKey]);
          }
        }
      }
    },

    getOpRecord: async (workspaceId, id, opId) => {
      const t = await load(workspaceId, id);
      const op = await store.trainers.getOp(t.id, opId);
      if (!op) throw notFound("trainer_op", opId);

      return op;
    },

    pollOpStream: async (workspaceId, id, opId, afterId, timeoutMs, signal) => {
      const t = await load(workspaceId, id);
      const op = await store.trainers.getOp(t.id, opId);
      if (!op) throw notFound("trainer_op", opId);
      const terminal = op.status === "done" || op.status === "failed";
      let entries: StreamEntry[] = [];
      try {
        if (terminal) {
          entries = await opStreamBus.read(opId, afterId, 0, signal);
          if (entries.length === 0 && timeoutMs > 0) {
            const finishedAtMs = op.finished_at
              ? Date.parse(op.finished_at)
              : Number.NaN;
            const recentlyFinished =
              !Number.isFinite(finishedAtMs) ||
              clock.now().getTime() - finishedAtMs <= 5_000;
            if (recentlyFinished) {
              entries = await opStreamBus.read(
                opId,
                afterId,
                Math.min(timeoutMs, 300),
                signal,
              );
            }
          }
        } else {
          entries = await opStreamBus.read(opId, afterId, timeoutMs, signal);
        }
      } catch (error) {
        if (signal?.aborted) return { entries: [], op: null, terminal: false };
        log("warn", "op-stream read failed", { error, job_id: t.id });
        if (terminal) {
          return {
            entries: [],
            op: await publicOp(op),
            terminal: true,
            busError: true,
          };
        }
        const waitMs = Math.min(Math.max(timeoutMs, 0), 250);
        if (waitMs > 0) {
          await new Promise<void>((resolve) => {
            const done = () => {
              clearTimeout(timer);
              signal?.removeEventListener("abort", done);
              resolve();
            };
            const timer = setTimeout(done, waitMs);
            timer.unref();
            signal?.addEventListener("abort", done, { once: true });
          });
        }

        return { entries: [], op: null, terminal: false };
      }
      if (!terminal && entries.some((e) => e.chunk.eof)) {
        const latest = await store.trainers.getOp(t.id, opId);
        if (
          latest &&
          (latest.status === "done" || latest.status === "failed")
        ) {
          return { entries, op: await publicOp(latest), terminal: true };
        }
      }

      return {
        entries,
        op: terminal ? await publicOp(op) : null,
        terminal,
      };
    },

    postOpChunks: async (principal, id, opId, body) => {
      const cacheKey = `${id}:${opId}`;
      const cached = await chunkLeaseCache.getOrNull(cacheKey);
      if (
        cached &&
        cached.worker_id === body.worker_id &&
        cached.attempt === body.attempt &&
        cached.op_status === "running" &&
        cached.op_attempt === body.attempt
      ) {
        leased(principal, id, cached, body);
      } else {
        const job = await store.jobs.getById(id);
        leased(principal, id, job, body);
        const op = await store.trainers.getOp(id, opId);
        if (!op) throw notFound("trainer_op", opId);
        if (op.status !== "running" || op.attempt !== body.attempt) {
          if (cached) await chunkLeaseCache.invalidate(cacheKey);

          return { accepted: 0 };
        }
        if (job) {
          await chunkLeaseCache.set(cacheKey, {
            kind: job.kind,
            worker_id: job.worker_id,
            worker_key: job.worker_key,
            attempt: job.attempt,
            op_status: op.status,
            op_attempt: op.attempt,
          });
        }
      }

      const ids = await opStreamBus.append(opId, body.chunks, {
        startSeq: body.start_seq,
        maxChunks: MAX_CHUNKS_PER_OP,
      });

      return { accepted: ids.length };
    },

    getOp: async (workspaceId, id, opId, waitS, signal) => {
      const t = await load(workspaceId, id);
      const read = async () => {
        const op = await store.trainers.getOp(t.id, opId);
        if (!op) throw notFound("trainer_op", opId);

        return op;
      };
      const op =
        (await signals.waitFor(
          t.id,
          waitS * 1000,
          async () => {
            const op = await read();
            return op.status === "done" || op.status === "failed" ? op : null;
          },
          signal,
        )) ?? (await read());

      return publicOp(op);
    },

    listOps: async (
      workspaceId,
      id,
      { limit, cursor, after_seq, wait },
      signal,
    ) => {
      const t = await load(workspaceId, id);
      if (after_seq === undefined) {
        const page = await store.trainers.listOps(t.id, { limit, cursor });

        return {
          data: await Promise.all(page.data.map(publicOp)),
          next_cursor: page.next_cursor,
        };
      }
      // One long-poll resolves every future that finished: ops after
      // after_seq, in order, once the first of them is done.
      const finished =
        (await signals.waitFor(
          t.id,
          wait * 1000,
          async () => {
            const rows = await store.trainers.listFinishedAfter(
              t.id,
              after_seq,
              limit,
            );
            return rows.length > 0 ? rows : null;
          },
          signal,
        )) ?? [];

      return {
        data: await Promise.all(finished.map(publicOp)),
        next_cursor: null,
      };
    },

    waitOps: async (workspaceId, id, ids, waitS, signal) => {
      const t = await load(workspaceId, id);
      const unique = [...new Set(ids)];
      const finished =
        (await signals.waitFor(
          t.id,
          waitS * 1000,
          async () => {
            const rows = await store.trainers.listFinishedIn(t.id, unique);
            return rows.length > 0 ? rows : null;
          },
          signal,
        )) ?? [];

      return Promise.all(finished.map(publicOp));
    },

    listSnapshots: async (workspaceId, id) => {
      const t = await load(workspaceId, id);

      return (await store.trainers.listSnapshots(t.id)).map(publicSnapshot);
    },

    releaseSnapshot: async (workspaceId, id, seq) => {
      const t0 = await load(workspaceId, id);
      const keys: string[] = [];
      const snap = await store.transaction(async () => {
        await lock(t0.id);
        const found = await store.trainers.getSnapshot(t0.id, seq);
        if (!found) throw notFound("snapshot", `${t0.id}@${seq}`);
        if (found.status === "released") return found;
        keys.push(...(await release(t0.id, seq)));
        // If failing this snapshot's samples drained a queued trainer woken from
        // parked (or closing), settle it now instead of loading a GPU for nothing.
        await settleQueuedIfEmpty(await lock(t0.id));

        return (await store.trainers.getSnapshot(
          t0.id,
          seq,
        )) as TrainerSnapshotRecord;
      });
      await deleteQuietly(keys);

      return publicSnapshot(snap);
    },

    submitSample: async (workspaceId, id, snapshotSeq, body, raw) => {
      const t0 = await load(workspaceId, id);
      const {
        request_key: clientKey,
        deadline_s: deadlineS,
        ...request
      } = body;
      const hash = sha256(raw);
      const mediaSummary = validateTrainerOpMedia(
        t0.model,
        lookupExistingModel(t0.model)?.modalities ?? ["text"],
        "sample",
        request,
      );
      const mediaIds = await verifyMediaRefs(
        workspaceId,
        mediaSummary,
        "sample",
      );
      const maxTokens = worstTokens(t0, "sample", request);
      if ((await deps.billing.canContinue?.(workspaceId)) === false) {
        throw forbidden(
          "billing_denied",
          "Insufficient balance: top up to run token ops.",
        );
      }
      // Large request written before acquiring the trainer lock (mirrors submit()).
      const requestKey =
        Buffer.byteLength(raw, "utf8") > INLINE_PAYLOAD_BYTES
          ? payloadKey(t0, `sample-${hash}-in`)
          : null;
      let created = false;
      try {
        if (requestKey) {
          await putOnce(storage, requestKey, JSON.stringify(request));
        }
        const out = await store.transaction(async () => {
          const t = await lock(t0.id);
          const existing = await store.trainers.getOpByClientKey(
            t.id,
            clientKey,
          );
          if (existing) {
            if (
              existing.request_hash === hash &&
              existing.snapshot_seq === snapshotSeq
            ) {
              return { op: await publicOp(existing), created: false };
            }
            throw conflict(
              "request_key_conflict",
              `request_key '${clientKey}' already made op '${existing.id}' with a different body; use a new key for a new sample.`,
            );
          }
          if (!isOpen(t) || t.close_seq !== null) {
            throw conflict(
              t.status === "failed" ? "trainer_failed" : "trainer_closed",
              t.status === "failed"
                ? `Trainer '${t.id}' failed: ${t.error ?? "see its error"}.`
                : `Trainer '${t.id}' is ${t.status === "completed" ? "closed" : "closing"}; it takes no more ops.`,
            );
          }
          await usableSnapshot(t, snapshotSeq);
          if (samplesPending(t) >= MAX_SAMPLE_QUEUE) {
            throw tooManyRequests(
              "sample_queue_full",
              `Trainer '${t.id}' has ${samplesPending(t)} sample-lane ops queued or running, the most it takes (${MAX_SAMPLE_QUEUE}); retry once some finish.`,
            );
          }
          const reserved = costForTokens(
            t.reserved_tokens,
            t.price_per_million_tokens,
          );
          const worst = costForTokens(maxTokens, t.price_per_million_tokens);
          if (t.cost_usd + reserved + worst > t.max_cost_usd) {
            throw conflict(
              "budget_exceeded",
              `This sample could cost ${formatUsd(worst)} (${maxTokens} tokens at most); the trainer has spent ${formatUsd(t.cost_usd)} and reserved ${formatUsd(reserved)} of its ${formatUsd(t.max_cost_usd)} cap.`,
            );
          }
          const now = clock.now();
          const op = await store.trainers.insertSampleOp({
            trainerId: t.id,
            snapshotSeq,
            clientKey,
            sampleKey: sampleKey(request, {
              includeWeights: t.mode === "sample",
            }),
            deadlineAt: new Date(
              now.getTime() + deadlineS * 1000,
            ).toISOString(),
            request: requestKey ? null : request,
            requestKey,
            requestHash: hash,
            maxTokens,
            mediaIds,
          });
          await store.trainers.updateSnapshot(t.id, snapshotSeq, {
            last_sample_at: now.toISOString(),
          });
          if (t.status === "parked") {
            await store.trainers.update(
              t.id,
              { status: "queued" },
              fenceOf(t, ["parked"]),
            );
          }

          return { op: await publicOp(op), created: true };
        });
        created = out.created;

        return out;
      } finally {
        if (requestKey && !created) {
          const kept = await store.trainers
            .getOpByClientKey(t0.id, clientKey)
            .catch(() => null);
          if (kept?.request_key !== requestKey) {
            await deleteQuietly([requestKey]);
          }
        }
      }
    },

    ready: async (principal, id, body) => {
      const job = leased(principal, id, await store.jobs.getById(id), body);
      const t0 = await loadById(id);
      await store.trainers.update(
        id,
        {
          ready_attempt: body.attempt,
          ...unloaded(t0),
          ready_at: clock.now().toISOString(),
          ...(body.max_seq_len !== undefined
            ? { max_seq_len: Math.min(body.max_seq_len, t0.max_seq_len) }
            : {}),
          info: {
            tokenizer_repo: body.tokenizer_repo,
            tokenizer_revision: body.tokenizer_revision,
            template_revision: body.template_revision,
            stop_token_ids: body.stop_token_ids,
          },
        },
        fenceOf(job),
      );
    },

    nextOp: async (principal, id, body, signal) => {
      leased(principal, id, await store.jobs.getById(id), body);
      await expireOwnSamples(id);
      const seq = body.after_seq + 1;
      // Wakes on either lane: the next train op, or runnable samples to claim.
      const answer = await signals.waitFor(
        id,
        body.wait_s * 1000,
        async () => {
          const t = await loadById(id);
          if (!holdsLease(principal, t, body.worker_id, body.attempt))
            throw leaseLost(id);
          if (t.mode === "sample") {
            const runnable = await store.trainers.runnableSamples(
              id,
              clock.now(),
            );
            if (runnable.count > 1) {
              return { op: null, close: false, samples: runnable.count };
            }
          }
          const op = await store.trainers.startOp(id, seq, body.attempt);
          const samples = (
            await store.trainers.runnableSamples(id, clock.now())
          ).count;
          if (op || samples > 0) return { op, close: false, samples };
          // Closing: once it has taken every op before the close, or none is
          // left to take (close(abort) failed the ones it had not taken), and
          // the sample lane has run dry.
          if (
            t.close_seq !== null &&
            (body.after_seq >= t.close_seq || t.pending_ops === 0) &&
            samplesPending(t) === 0
          ) {
            return { op: null, close: true, samples: 0 };
          }

          return null;
        },
        signal,
      );
      const snapshots = (await store.trainers.listSnapshots(id)).map(
        (x) => x.seq,
      );
      const op = answer?.op;
      let workerOp: {
        id: string;
        seq: number;
        type: OpType;
        request: Record<string, unknown> | null;
        request_url: string | null;
        media_urls?: Record<string, string> | undefined;
        adapter_url?: string | null | undefined;
        adapter_key?: string | null | undefined;
        adapter_format?: string | null | undefined;
      } | null = null;
      if (op) {
        const t = await loadById(id);
        const mediaUrls = await presignMediaUrls(t.workspace_id, op.media_ids);
        let adapterUrl: string | undefined;
        let adapterKey: string | undefined;
        let adapterFormat: string | undefined;
        if (op.adapter_ref) {
          let expired = false;
          if (op.adapter_ref.checkpoint_id) {
            const ckpt = await store.artifacts.getCheckpoint(
              t.workspace_id,
              op.adapter_ref.checkpoint_id,
            );
            expired = !ckpt || isCheckpointExpired(ckpt, clock.now().getTime());
          }
          adapterUrl = expired
            ? undefined
            : await uploads.downloadUrl(
                op.adapter_ref.storage_key,
                URL_SECONDS,
              );
          adapterKey = op.adapter_ref.key;
          adapterFormat = op.adapter_ref.format;
        }
        workerOp = {
          id: op.id,
          seq: op.seq as number,
          type: op.type as OpType,
          request: op.request,
          request_url: op.request_key
            ? await uploads.downloadUrl(op.request_key, URL_SECONDS)
            : null,
          ...(mediaUrls ? { media_urls: mediaUrls } : {}),
          ...(op.adapter_ref
            ? {
                adapter_url: adapterUrl ?? null,
                adapter_key: adapterKey ?? null,
                adapter_format: adapterFormat ?? null,
              }
            : {}),
        };
      }

      return {
        op: workerOp,
        close: answer?.close ?? false,
        samples: answer?.samples ?? 0,
        snapshots,
      };
    },

    claimSamples: async (principal, id, body, signal) => {
      leased(principal, id, await store.jobs.getById(id), body);
      await expireOwnSamples(id);
      // Gather: wait briefly for the batch to fill (other rollouts' turns),
      // unless the oldest runnable sample is seeded (it always runs alone).
      const gather = Math.min(body.gather_ms, MAX_GATHER_MS);
      if (gather > 0) {
        await signals.waitFor(
          id,
          gather,
          async () => {
            const runnable = await store.trainers.runnableSamples(
              id,
              clock.now(),
            );
            return runnable.tokens >= body.max_tokens || runnable.headSeeded
              ? true
              : null;
          },
          signal,
        );
      }
      const ops = await store.transaction(async () => {
        const t = await lock(id);
        if (!holdsLease(principal, t, body.worker_id, body.attempt))
          throw leaseLost(id);

        return store.trainers.claimSamples(
          id,
          body.attempt,
          body.max_tokens,
          clock.now(),
        );
      });

      const trainerRow = ops.length > 0 ? await loadById(id) : null;

      return {
        ops: await Promise.all(
          ops.map(async (op) => {
            const mediaUrls = trainerRow
              ? await presignMediaUrls(trainerRow.workspace_id, op.media_ids)
              : undefined;
            let adapterUrl: string | undefined;
            let adapterKey: string | undefined;
            let adapterFormat: string | undefined;
            if (trainerRow && op.adapter_ref) {
              let expired = false;
              if (op.adapter_ref.checkpoint_id) {
                const ckpt = await store.artifacts.getCheckpoint(
                  trainerRow.workspace_id,
                  op.adapter_ref.checkpoint_id,
                );
                expired =
                  !ckpt || isCheckpointExpired(ckpt, clock.now().getTime());
              }
              adapterUrl = expired
                ? undefined
                : await uploads.downloadUrl(
                    op.adapter_ref.storage_key,
                    URL_SECONDS,
                  );
              adapterKey = op.adapter_ref.key;
              adapterFormat = op.adapter_ref.format;
            }

            return {
              id: op.id,
              snapshot_seq: op.snapshot_seq ?? 0,
              request: op.request,
              request_url: op.request_key
                ? await uploads.downloadUrl(op.request_key, URL_SECONDS)
                : null,
              ...(mediaUrls ? { media_urls: mediaUrls } : {}),
              ...(op.adapter_ref
                ? {
                    adapter_url: adapterUrl ?? null,
                    adapter_key: adapterKey ?? null,
                    adapter_format: adapterFormat ?? null,
                  }
                : {}),
            };
          }),
        ),
      };
    },

    sampleResult: async (principal, id, opId, body) => {
      leased(principal, id, await store.jobs.getById(id), body);
      const t0 = await loadById(id);
      const op = await store.trainers.getOp(id, opId);
      const isSampleModeSample =
        t0.mode === "sample" && op?.lane === "train" && op.type === "sample";
      if (!op || (op.lane !== "sample" && !isSampleModeSample))
        throw notFound("trainer_op", opId);
      if (op.status !== "running" || op.attempt !== body.attempt) {
        return { accepted: false };
      }
      if (body.status === "requeue") {
        const accepted = await store.trainers.requeueSampleOp(
          id,
          opId,
          body.attempt,
        );
        if (accepted) await chunkLeaseCache.invalidate(`${id}:${opId}`);

        return { accepted };
      }
      const result: Record<string, unknown> | null =
        body.status === "done"
          ? { ...(body.result ?? {}), type: "sample" }
          : null;
      const tokens = Math.min(body.tokens, op.max_tokens);
      const sampledTokens = Math.min(body.sampled_tokens ?? 0, tokens);
      const promptTokens = Math.min(
        body.prompt_tokens ?? 0,
        Math.max(0, tokens - sampledTokens),
      );
      const resultText = result ? JSON.stringify(result) : "";
      const resultKey =
        Buffer.byteLength(resultText, "utf8") > INLINE_PAYLOAD_BYTES
          ? payloadKey(t0, `${opId}-${sha256(resultText)}-out`)
          : null;
      if (resultKey) await putOnce(storage, resultKey, resultText);

      const finished = await store.transaction(async () => {
        const t = await lock(id);
        if (!holdsLease(principal, t, body.worker_id, body.attempt)) {
          throw leaseLost(id);
        }
        const computeMs = Math.min(body.compute_ms, MAX_TRAINER_SEQ);
        const cost = costForTokens(tokens, t.price_per_million_tokens);
        const done = await store.trainers.finishSampleOp(
          id,
          opId,
          body.attempt,
          {
            status: body.status === "done" ? "done" : "failed",
            result: resultKey ? null : result,
            resultKey,
            error:
              body.status === "failed"
                ? (body.error ?? {
                    code: "op_failed",
                    message: "The op failed.",
                  })
                : null,
            tokens,
            promptTokens,
            sampledTokens,
            costUsd: cost,
            computeMs,
          },
        );
        if (!done) return null;
        const now = clock.now().toISOString();
        const appliedSeq =
          op.seq !== null && !(await store.trainers.pendingBefore(id, op.seq))
            ? Math.max(t.applied_seq, op.seq)
            : undefined;
        await store.trainers.update(
          id,
          {
            last_op_at: now,
            sample_ms: t.sample_ms + computeMs,
            ...(appliedSeq !== undefined ? { applied_seq: appliedSeq } : {}),
            ...(tokens > 0
              ? {
                  tokens: t.tokens + tokens,
                  prompt_tokens: t.prompt_tokens + promptTokens,
                  sampled_tokens: t.sampled_tokens + sampledTokens,
                  cost_usd: Number((t.cost_usd + cost).toFixed(8)),
                }
              : {}),
          },
          fenceOf(t),
        );
        if (op.snapshot_seq !== null) {
          await store.trainers.updateSnapshot(id, op.snapshot_seq, {
            last_sample_at: now,
          });
        }
        if (tokens > 0) {
          await recordUsage(
            t,
            body.attempt,
            tokens,
            cost,
            promptTokens,
            sampledTokens,
          );
        }

        return done;
      });
      if (!finished && resultKey) await deleteQuietly([resultKey]);
      if (finished) {
        await notifyStreamEof(opId, id);
        await deleteQuietly([finished.request_key]);
      }

      return { accepted: finished !== null };
    },

    opResult: async (principal, id, seq, body) => {
      leased(principal, id, await store.jobs.getById(id), body);
      const t0 = await loadById(id);
      const op = await store.trainers.getOpBySeq(id, seq);
      if (!op) throw notFound("trainer_op", `${id}#${seq}`);
      if (op.status === "done" || op.status === "failed")
        return { accepted: false };
      if (body.status === "requeue") {
        const accepted = await store.trainers.requeueOp(id, seq, body.attempt);
        if (accepted) await chunkLeaseCache.invalidate(`${id}:${op.id}`);

        return { accepted };
      }

      let result: Record<string, unknown> | null =
        body.status === "done"
          ? { ...(body.result ?? {}), type: op.type }
          : null;
      if (result && op.type === "optim_step") {
        if (result.lr === undefined && typeof op.request?.lr === "number") {
          result.lr = op.request.lr;
        }
      }
      if (result && op.type === "save_state") {
        const ckpt = body.checkpoint_id
          ? await store.artifacts.getCheckpoint(
              t0.workspace_id,
              body.checkpoint_id,
            )
          : null;
        if (!ckpt || ckpt.trainer_id !== id) {
          throw invalid(
            "invalid_result",
            "A save_state result names the checkpoint it registered.",
          );
        }
        result = {
          type: "save_state",
          checkpoint: {
            id: ckpt.id,
            step: ckpt.step,
            name: ckpt.name ?? null,
            expires_at: ckpt.expires_at,
            metadata: userMetadataOf(ckpt),
          },
        };
      }
      // An export's bundle, checked here; its release is created with the
      // op's result below, so a result posted twice releases it once.
      let bundle: Awaited<ReturnType<UploadService["commit"]>> | null = null;
      if (result && op.type === "export") {
        if (!body.upload_id) {
          throw invalid(
            "invalid_result",
            "An export result references its uploaded bundle (upload_id).",
          );
        }
        bundle = await uploads.commit(body.upload_id, (sha) =>
          artifactKey(t0.workspace_id, sha),
        );
      }
      // The worker counts real tokens; the reservation bounds what it may bill.
      const tokens = Math.min(body.tokens, op.max_tokens);
      const sampledTokens =
        op.type === "sample" ? Math.min(body.sampled_tokens ?? 0, tokens) : 0;
      const promptTokens =
        op.type === "sample"
          ? Math.min(
              body.prompt_tokens ?? 0,
              Math.max(0, tokens - sampledTokens),
            )
          : 0;
      if (body.tokens > op.max_tokens) {
        log("warn", "trainer op reported more tokens than it reserved", {
          trainer_id: id,
          seq,
          tokens: body.tokens,
          reserved: op.max_tokens,
        });
      }
      const resultText = result ? JSON.stringify(result) : "";
      const resultKey =
        Buffer.byteLength(resultText, "utf8") > INLINE_PAYLOAD_BYTES
          ? payloadKey(t0, `${seq}-${sha256(resultText)}-out`)
          : null;
      if (resultKey) await putOnce(storage, resultKey, resultText);

      const sampleKeys: string[] = [];
      const finished = await store.transaction(async () => {
        const t = await lock(id);
        // Checked again under the lock: a drain or a lost lease since the
        // read above handed the op on, and a write now would be the new
        // holder's.
        if (!holdsLease(principal, t, body.worker_id, body.attempt)) {
          throw leaseLost(id);
        }
        const current = await store.trainers.getOpBySeq(id, seq);
        if (current?.status !== "running" || current.attempt !== body.attempt) {
          return null; // finished, requeued, or never taken by this attempt
        }
        if (await store.trainers.pendingBefore(id, seq)) {
          throw conflict(
            "op_out_of_order",
            `Op ${seq}'s result came before an earlier op's; post results in seq order.`,
          );
        }
        if (bundle) {
          const name = String(
            (op.request?.name as string | undefined) ?? t.name,
          );
          const artifact = await exportArtifact(
            t,
            seq,
            name,
            bundle,
            body.manifest ?? {},
          );
          result = { type: "export", artifact: toPublicArtifact(artifact) };
        }
        const computeMs = Math.min(body.compute_ms, MAX_TRAINER_SEQ);
        const cost = costForTokens(tokens, t.price_per_million_tokens);
        const failed = body.status !== "done";
        const done = await store.trainers.finishOp(id, seq, body.attempt, {
          status: failed ? "failed" : "done",
          result: resultKey ? null : result,
          resultKey,
          error: failed
            ? (body.error ?? { code: "op_failed", message: "The op failed." })
            : null,
          tokens,
          promptTokens,
          sampledTokens,
          costUsd: cost,
          computeMs,
        });
        if (!done) return null;
        const now = clock.now().toISOString();
        await store.trainers.update(
          id,
          {
            step: body.step,
            applied_seq: seq,
            last_op_at: now,
            train_ms: t.train_ms + computeMs,
            ...(tokens > 0
              ? {
                  tokens: t.tokens + tokens,
                  prompt_tokens: t.prompt_tokens + promptTokens,
                  sampled_tokens: t.sampled_tokens + sampledTokens,
                  cost_usd: Number((t.cost_usd + cost).toFixed(8)),
                }
              : {}),
          },
          fenceOf(t),
        );
        if (op.type === "snapshot") {
          // Live once its op ran (unless released meanwhile); its samples become runnable.
          const snap = await store.trainers.getSnapshot(id, seq);
          if (failed && snap?.status !== "released") {
            sampleKeys.push(...(await release(id, seq)));
          } else if (!failed && snap?.status === "pending") {
            await store.trainers.updateSnapshot(id, seq, {
              status: "live",
              step: body.step,
            });
          }
        }
        if (tokens > 0) {
          await recordUsage(
            t,
            body.attempt,
            tokens,
            cost,
            promptTokens,
            sampledTokens,
          );
        }

        return done;
      });
      if (!finished && resultKey) await deleteQuietly([resultKey]);
      if (finished) {
        if (op.type === "sample") await notifyStreamEof(op.id, id);
        await deleteQuietly([finished.request_key, ...sampleKeys]);
      }

      return { accepted: finished !== null };
    },

    saveState: async (principal, id, body) => {
      const job = leased(principal, id, await store.jobs.getById(id), body);
      const t = await loadById(id);
      const blob = await uploads.commit(body.upload_id, (sha) =>
        jobBlobKey(job, body.attempt, sha),
      );
      let reqName = body.name;
      let reqTtl = body.ttl_s;
      let reqMeta = body.metadata;
      if (
        body.reason === "save_state" &&
        (reqName === undefined || reqTtl === undefined || reqMeta === undefined)
      ) {
        const op = await store.trainers.getOpBySeq(id, body.seq);
        if (op?.type === "save_state" && op.request) {
          if (reqName === undefined && typeof op.request.name === "string") {
            reqName = op.request.name;
          }
          if (
            reqTtl === undefined &&
            (typeof op.request.ttl_s === "number" || op.request.ttl_s === null)
          ) {
            reqTtl = op.request.ttl_s;
          }
          if (
            reqMeta === undefined &&
            op.request.metadata &&
            typeof op.request.metadata === "object" &&
            !Array.isArray(op.request.metadata)
          ) {
            reqMeta = op.request.metadata as Record<string, unknown>;
          }
        }
      }
      const now = clock.now();
      let expiresAt: string | null;
      if (body.reason === "save_state") {
        expiresAt =
          typeof reqTtl === "number"
            ? addSeconds(now, reqTtl).toISOString()
            : null;
      } else if (body.reason === "close") {
        expiresAt = null;
      } else {
        expiresAt =
          t.checkpoint_ttl_s !== null
            ? addSeconds(now, t.checkpoint_ttl_s).toISOString()
            : addDays(now, CHECKPOINT_TTL_DAYS).toISOString();
      }
      const userMetadata = reqMeta ?? {};
      const { checkpoint } = await store.artifacts.insertTrainerCheckpoint({
        workspaceId: t.workspace_id,
        trainerId: id,
        seq: body.seq,
        attempt: body.attempt,
        step: body.step,
        baseModel: t.model,
        storageKey: blob.key,
        sha256: blob.sha256,
        sizeBytes: blob.sizeBytes,
        metadata: {
          reason: body.reason,
          ...(reqName ? { name: reqName } : {}),
          ...(t.from_artifact_id
            ? { from_artifact_id: t.from_artifact_id }
            : {}),
          model: t.model,
          adapter: t.adapter,
          seq: body.seq,
          format: "trainer_state",
          user_metadata: userMetadata,
        },
        expiresAt,
      });
      await store.trainers.update(
        id,
        { state_checkpoint_id: checkpoint.id },
        fenceOf(job),
      );

      return {
        checkpoint_id: checkpoint.id,
        step: checkpoint.step,
        name: checkpoint.name ?? null,
        expires_at: checkpoint.expires_at,
        metadata: userMetadataOf(checkpoint),
      };
    },

    park: async (principal, id, body) => {
      await expireOwnSamples(id);

      return store.transaction(async () => {
        const t = await lock(id);
        if (!holdsLease(principal, t, body.worker_id, body.attempt))
          throw leaseLost(id);
        // Ops that arrived while the state was being saved (either lane):
        // keep the GPU, unless the worker is going away (then they wait for
        // the next one).
        const pending = t.pending_ops + samplesPending(t);
        if (pending > 0 && !body.draining) return { parked: false };
        const now = clock.now().toISOString();
        const closing = t.close_seq !== null && pending === 0;
        if (t.mode !== "sample" && !body.checkpoint_id) {
          throw invalid(
            "missing_checkpoint",
            "Parking a train-mode trainer requires a saved checkpoint_id.",
          );
        }
        // An op it had taken (prefetched) but not run waits for the next worker.
        await store.trainers.requeueRunning(id);
        if (closing) await store.trainers.releaseSnapshots(id);
        await store.trainers.update(
          id,
          {
            ...RELEASE,
            ...unloaded(t),
            status: closing ? "completed" : pending > 0 ? "queued" : "parked",
            ...(body.checkpoint_id
              ? { state_checkpoint_id: body.checkpoint_id }
              : {}),
            ...(closing
              ? { closed_at: now, finished_at: now }
              : { parked_at: now }),
          },
          fenceOf(t),
        );

        return { parked: true };
      });
    },

    complete: async (principal, id, body) => {
      await loadForWorker(store, principal, id);
      const t0 = await loadById(id);
      if (!holdsLease(principal, t0, body.worker_id, body.attempt)) {
        if (closedBy(principal, t0, body.attempt) && !isOpen(t0))
          return publicOne(t0);
        throw leaseLost(id);
      }
      await store.transaction(async () => {
        const t = await lock(id);
        // Again under the lock: the reaper may have failed it since.
        if (!holdsLease(principal, t, body.worker_id, body.attempt)) {
          throw leaseLost(id);
        }
        const now = clock.now().toISOString();
        if (body.status === "completed") {
          if (t.close_seq === null || t.pending_ops + samplesPending(t) > 0) {
            throw invalid(
              "unsupported_completion",
              "A trainer attempt completes only after close, once every op before it ran.",
            );
          }
          await store.trainers.update(
            id,
            {
              ...RELEASE,
              ...unloaded(t),
              status: "completed",
              closed_at: now,
              finished_at: now,
            },
            fenceOf(t),
          );
          await store.trainers.releaseSnapshots(id);
          return;
        }
        if (body.status === "failed") {
          const message = body.error ?? "The trainer failed.";
          await fail(
            t,
            message,
            { ...(await lostError(t)), message },
            fenceOf(t),
          );
          return;
        }
        // An attempt handed back without a result: as loud as a lost lease.
        await fail(
          t,
          `The trainer's worker stopped without saving (${body.error ?? "handed back"}).`,
          await lostError(t),
          fenceOf(t),
        );
      });

      return publicOne(await loadById(id));
    },

    createUpload: async (principal, id, body) => {
      const job = leased(principal, id, await store.jobs.getById(id), body);
      if (body.kind !== "checkpoint" && body.kind !== "artifact") {
        throw invalid(
          "wrong_upload_kind",
          "Trainers upload checkpoints and artifacts.",
        );
      }

      return uploads.ticket(
        body.kind === "artifact"
          ? artifactKey(job.workspace_id, body.sha256)
          : jobBlobKey(job, body.attempt, body.sha256),
        body.size_bytes,
      );
    },

    closeIdle: async (now) => {
      const cutoff = addDays(now, -PARKED_DAYS);
      let closed = 0;
      for (const t of await store.trainers.listParkedBefore(cutoff, 100)) {
        const ok = await store.transaction(async () => {
          const updated = await store.trainers.update(
            t.id,
            {
              status: "completed",
              closed_at: now.toISOString(),
              finished_at: now.toISOString(),
              error: `Closed after ${PARKED_DAYS} days without an op${
                t.state_checkpoint_id
                  ? `; its last state is checkpoint '${t.state_checkpoint_id}'`
                  : ""
              }.`,
            },
            { status: ["parked"] },
          );
          if (updated) await store.trainers.releaseSnapshots(t.id);

          return updated !== null;
        });
        if (ok) closed += 1;
      }

      return closed;
    },

    expireSamples: async (now) => {
      const { expired, trainerIds, keys } = await store.trainers.expireSamples(
        now,
        500,
      );
      await deleteQuietly(keys);
      // A parked trainer that only expired samples made claimable goes back
      // to parked (or closes if close() was called): they never load it.
      for (const id of trainerIds) {
        await store.transaction(async () => {
          await settleQueuedIfEmpty(await lock(id));
        });
      }

      return expired;
    },

    releaseIdleSnapshots: (now) =>
      store.trainers.releaseIdleSnapshots(now, 500),

    expireResults: async (now) => {
      const keys = await store.trainers.expireResults(
        new Date(now.getTime() - RESULT_TTL_HOURS * 3_600_000),
        500,
      );
      await deleteQuietly(keys);

      return keys.length;
    },
  };
};
