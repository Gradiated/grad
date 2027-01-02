// AUTO-GENERATED from spec/openapi.yaml by scripts/generate-sdks.mjs. DO NOT EDIT.
/* eslint-disable */

export type AdapterSpec = {
  kind: "lora";
  rank?: number | undefined;
  alpha?: number | undefined;
  mergeOnExport?: boolean | undefined;
  /** Also attach LoRA adapters to multimodal-to-language projector/merger linear layers while keeping vision/audio encoder backbones frozen (multimodal models only; default false). */
  trainMultimodalProjector?: boolean | undefined;
} | {
  kind: "prefix_kv";
  numTokens?: number | undefined;
} | {
  kind: "frozen_head";
};

export interface ApiKey {
  /** Key id (`key_` and 24 hex characters). */
  id: string;
  workspaceId: string;
  /** Key name. */
  name: string;
  /** The first 12 characters of the secret, to tell keys apart (`grad_` on Gradiated Cloud, which keeps no prefix). */
  prefix: string;
  /** What the key may do; a `:write` scope includes its `:read`, and `admin` includes every workspace scope. Empty on Gradiated Cloud, where a key has its creator's role. */
  scopes: Array<ApiKeyScope>;
  createdAt: string;
  /** When the key was revoked; null while it works. */
  revokedAt: string | null;
  /** Gradiated Cloud: when the key stops working; null if it does not expire. */
  expiresAt?: string | null | undefined;
}

/** `x:write` implies `x:read`; `admin` implies every workspace scope. `artifacts:pin`, `deployments:write`, `feedback:write` and `env:serve` are Gradiated Cloud or compatibility scopes: grad-server accepts them on a key but none of its public endpoints checks them. */
export type ApiKeyScope = "admin" | "datasets:read" | "datasets:write" | "runs:read" | "runs:write" | "artifacts:read" | "artifacts:write" | "artifacts:pin" | "integrations:read" | "integrations:write" | "sources:read" | "sources:write" | "deployments:write" | "feedback:write" | "env:serve";

export const ApiKeyScopeValues = ["admin", "datasets:read", "datasets:write", "runs:read", "runs:write", "artifacts:read", "artifacts:write", "artifacts:pin", "integrations:read", "integrations:write", "sources:read", "sources:write", "deployments:write", "feedback:write", "env:serve"] as const;

export interface Artifact {
  /** Artifact id: `name@version`. */
  id: string;
  workspaceId: string;
  /** Artifact name, usually the run name. */
  name: string;
  /** Version, `YYYY-MM-DD-N`: the release date and its sequence that day. */
  version: string;
  /** The run that trained it; null for uploads and imports. */
  runId: string | null;
  /** The checkpoint it was promoted from; null when it is a run's final artifact or was uploaded or imported. */
  checkpointId: string | null;
  /** The base model the weights apply to. */
  baseModel: string;
  recipeKind: RecipeKind;
  format: ArtifactFormat;
  /** SHA-256 of the bundle; downloads verify it. */
  sha256: string;
  /** Bundle size in bytes. */
  sizeBytes: number;
  /** The bundle's manifest.json: format, base model, adapter and training settings. */
  manifest: Record<string, unknown>;
  provenance: ArtifactProvenance;
  evalReport: EvalReport | null;
  /** When it was released. */
  createdAt: string;
  /** Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise. */
  consoleUrl?: string | null | undefined;
}

export interface ArtifactDownloadUrl {
  /** A presigned GET of the bundle (.grad.tar.gz) straight from storage; no Authorization header. Verify its SHA-256. */
  url: string;
  expiresAt: string;
  sha256: string;
  sizeBytes: number;
  filename: string;
}

export type ArtifactFormat = "peft_lora" | "merged_safetensors" | "prefix_kv" | "cartridge" | "encoder_safetensors" | "router_bundle" | "decision_bundle" | "reward_bundle" | "reference";

export const ArtifactFormatValues = ["peft_lora", "merged_safetensors", "prefix_kv", "cartridge", "encoder_safetensors", "router_bundle", "decision_bundle", "reward_bundle", "reference"] as const;

export interface ArtifactImport {
  id: string;
  workspaceId: string;
  status: ArtifactImportStatus;
  name: string;
  baseModel: string;
  format: ArtifactFormat;
  source: {
    kind: "upload" | "hf";
    uploadId: string | null;
    repo: string | null;
    /** HF imports: the requested revision, then the pinned commit once imported. */
    revision: string | null;
    /** HF imports: the huggingface integration used, if any. */
    integration: string | null;
  };
  /** The artifact (name@version) once the import completed. */
  artifactId: string | null;
  /** Why it failed. Validation failures name the file and the problem (`adapter_config.json: ...`). */
  error: string | null;
  /** invalid_artifact (the files don't match the format spec or the base model), source_unavailable, or null. */
  errorCode: string | null;
  attempt: number;
  createdAt: string;
  updatedAt: string;
}

export type ArtifactImportSource = {
  kind: "upload";
  /** A tar (optionally gzip) of the artifact's files, uploaded with POST /v1/uploads. */
  uploadId: string;
} | {
  kind: "hf";
  repo: string;
  /** Branch, tag or commit (default main). The import pins the commit it resolves. */
  revision?: string | undefined;
  /** A huggingface integration whose token reads gated or private repos. Default: the workspace's only huggingface integration; with none, public access. */
  integration?: string | undefined;
};

export type ArtifactImportStatus = "queued" | "running" | "completed" | "failed";

export const ArtifactImportStatusValues = ["queued", "running", "completed", "failed"] as const;

export interface ArtifactProvenance {
  /** Project of the producing run or trainer at artifact creation. Unset for external models. */
  projectId?: string | null | undefined;
  /** run: trained by a grad run; trainer: exported by a trainer (`trainer.export`); upload: files uploaded with `grad artifacts upload`; import: pulled from the Hugging Face Hub with `grad artifacts import`. */
  source: "run" | "trainer" | "upload" | "import";
  /** source=run: the run that trained it. */
  runId: string | null;
  /** source=trainer: the trainer that exported it. */
  trainerId: string | null;
  /** source=upload: the API key (principal) that uploaded it. */
  uploader: string | null;
  /** source=import: `hf://owner/name@<40-hex commit>`, the pinned revision it was imported from. */
  uri: string | null;
}

export interface AttemptEvent {
  type: "attempt";
  runId: string;
  /** Position in the run's event sequence (the SSE event id; pass it as Last-Event-ID or `cursor` to resume). `completed` repeats the last stored seq. */
  seq: number;
  attempt: number;
  timestamp: string;
  /** started: a worker claimed attempt N (resume_step: the checkpoint it resumes from). interrupted: attempt N ended without a result at `step` (resume_step: where the next attempt resumes). gave_up: no attempts left; the run failed. */
  event: "started" | "interrupted" | "gave_up";
  reason: InterruptionReason | null;
  step: number | null;
  /** Checkpoint step to resume from; null starts from scratch. */
  resumeStep: number | null;
  maxAttempts: number;
  message: string;
}

export interface BaseArtifact {
  id: string;
  recipeKind: RecipeKind;
  format: "peft_lora" | "encoder_safetensors";
  sha256: string;
}

export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content?: (string | Array<Record<string, unknown>>) | null | undefined;
  reasoningContent?: string | undefined;
  toolCalls?: Array<Record<string, unknown>> | undefined;
  toolCallId?: string | undefined;
  name?: string | undefined;
  train?: boolean | undefined;
  [key: string]: unknown;
}

export interface Checkpoint {
  /** Checkpoint id (`ckpt_` and 24 hex characters). */
  id: string;
  workspaceId: string;
  /** The run that saved it (null for a trainer's). */
  runId: string | null;
  /** The trainer that saved it (a save_state, autosave, park or close); null for a run's. */
  trainerId: string | null;
  /** Optional human-readable label passed to `trainer.save_state(name=...)`. */
  name?: string | null | undefined;
  /** The attempt that saved it. */
  attempt: number;
  /** Optimizer step it was saved at. */
  step: number;
  /** Held-out score at this step; null when it wasn't evaluated. */
  evalScore: number | null;
  /** Artifact format when this checkpoint is exportable (promotable); `trainer_state` for an interactive trainer's optimizer-bearing saved state (export weights via `trainer.export()`), or null for training state only. */
  format: CheckpointFormat | null;
  /** SHA-256 of the checkpoint bundle. */
  sha256: string;
  /** Bundle size in bytes. */
  sizeBytes: number;
  metadata: Record<string, unknown>;
  /** True for the checkpoint `select="best"` picks; it never expires. */
  best: boolean;
  /** True for the run's last checkpoint; it never expires. */
  final: boolean;
  /** When it expires (after `checkpoint_ttl_days`, 30 by default); null for checkpoints that never expire, such as the best and final. */
  expiresAt: string | null;
  createdAt: string;
  /** Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise. */
  consoleUrl?: string | null | undefined;
}

export interface CheckpointEvalResult {
  name: string;
  step: number;
  checkpointId: string;
  evalId: string | null;
  dataset: string;
  datasetVersion: number;
  status: "completed" | "failed" | "cancelled";
  /** The checkpoint's overall rubric score (null unless completed). */
  score: number | null;
  costUsd: number;
  error: string | null;
}

export interface CheckpointEvent {
  type: "checkpoint";
  runId: string;
  /** Position in the run's event sequence (the SSE event id; pass it as Last-Event-ID or `cursor` to resume). `completed` repeats the last stored seq. */
  seq: number;
  attempt: number;
  timestamp: string;
  step: number;
  checkpointId: string;
  evalScore: number | null;
  /** Artifact format when this checkpoint is exportable (promotable); `trainer_state` for an interactive trainer's optimizer-bearing saved state (export weights via `trainer.export()`), or null for training state only. */
  format: CheckpointFormat | null;
}

export type CheckpointFormat = "peft_lora" | "merged_safetensors" | "prefix_kv" | "cartridge" | "encoder_safetensors" | "router_bundle" | "decision_bundle" | "reward_bundle" | "reference" | "trainer_state";

export const CheckpointFormatValues = ["peft_lora", "merged_safetensors", "prefix_kv", "cartridge", "encoder_safetensors", "router_bundle", "decision_bundle", "reward_bundle", "reference", "trainer_state"] as const;

/** `scale * sum(w * -(stop_grad(clip(r, 1 - clip_low, 1 + clip_high)) * A * logprob))` with `r = exp(logprob - sampling_logprob)`: clipped importance-sampling policy optimization. Reads `weights`, `sampling_logprobs` and `advantages`. Prefer `ppo` for async/stale rollouts. */
export interface CispoLoss {
  type: "cispo";
  /** Default `1 / sum(weights)` of this call. */
  scale?: number | undefined;
  clipLow?: number | undefined;
  clipHigh?: number | undefined;
}

export interface ClearTrainerSessionsResponse {
  cleared: number;
}

export interface ClientEvalOutputInput {
  /** Mode used for this rollout. Required for pinned evaluations, even when auto. Must match the evaluation. */
  thinking?: "auto" | "on" | "off" | undefined;
  /** Whether previous thinking was retained. Required for pinned evaluations, even when false. Must match the evaluation. */
  preserveThinking?: boolean | undefined;
  model: string;
  taskIndex: number;
  taskId: string;
  sampleIndex: number;
  record: Record<string, unknown>;
  input: Array<Record<string, unknown>>;
  output: string | null;
  expectedOutput?: unknown | undefined;
  scores?: Record<string, number> | undefined;
  error?: string | null | undefined;
  trajectory?: EvalTrajectory | null | undefined;
  usage?: {
    promptTokens?: number | undefined;
    completionTokens?: number | undefined;
    costUsd?: number | undefined;
  } | undefined;
}

export interface CloseTrainerRequest {
  /** Fail the ops the worker has not taken yet (`trainer_closed`) instead of running them; the ones it took (the one running, and the next it prefetched) finish. */
  abort?: boolean | undefined;
}

export type CompleteEvalRequest = Record<string, never>;

export interface CompletedEvent {
  type: "completed";
  runId: string;
  /** Position in the run's event sequence (the SSE event id; pass it as Last-Event-ID or `cursor` to resume). `completed` repeats the last stored seq. */
  seq: number;
  attempt: number;
  timestamp: string;
  status: RunStatus;
  run: Run;
}

export interface CreateApiKeyRequest {
  /** Key name. */
  name: string;
  /** The scopes the key gets (at least one); a `:write` scope includes its `:read`, and `admin` includes every workspace scope. Omit for an `admin` key. Gradiated Cloud refuses scopes for now: its keys have their creator's role, like keys made in the console. */
  scopes?: Array<ApiKeyScope> | undefined;
  /** Gradiated Cloud only: when the key stops working (a future time). Omit for a key that works until revoked. A self-hosted server answers `422 key_expiry_unsupported`. */
  expiresAt?: string | null | undefined;
}

export interface CreateArtifactImportRequest {
  source: ArtifactImportSource;
  /** The catalog base model (GET /v1/base-models) the files were trained on. */
  baseModel: string;
  format?: ImportableArtifactFormat | undefined;
  /** The artifact name (name@YYYY-MM-DD-n). Required for uploads; HF imports default to the repo's name. */
  name?: string | undefined;
}

export interface CreateDatasetExportRequest {
  /** Version to export (default: the latest ready version). */
  version?: number | undefined;
  format?: DatasetExportFormat | undefined;
  /** Include the original provider objects when present. */
  includeRaw?: boolean | undefined;
}

export interface CreateDatasetRequest {
  /** Dataset name: lowercase letters, digits, `.`, `_` and `-`, unique in the workspace. */
  name: string;
  /** Free-form metadata stored on the dataset. */
  metadata?: Record<string, unknown> | undefined;
}

export interface CreateEnvironmentRequest {
  /** Environment name slug (unique per workspace with version). */
  name: string;
  /** Optional version tag; auto-increments `v1`, `v2`, ... when omitted. */
  version?: string | undefined;
  format?: EnvironmentFormat | undefined;
  /** Staged `.tar.gz` bundle uploaded via `POST /v1/uploads` (`purpose: "environment_bundle"`, max 64 MiB). Mutually exclusive with `bundle_tar_gz_b64`. */
  uploadId?: string | undefined;
  /** Base64-encoded gzipped tar archive for small inline uploads (max 2 MiB decoded). Prefer `upload_id` for larger bundles; mutually exclusive with `upload_id`. */
  bundleTarGzB64?: string | undefined;
  /** Optional default sandbox spec overrides (cpus, memory_mb, network, env, workdir, etc.). */
  defaultSpec?: Record<string, unknown> | undefined;
}

export interface CreateImportRequest {
  /** Fields merged on success. A new key can update metadata on a completed upload without adding rows. Replaying the same key leaves metadata unchanged. Grad reserves view and benchmark. Custom rubrics must be valid evaluation rubrics. */
  metadata?: Record<string, unknown> | undefined;
  source: ImportSource;
  connector?: "auto" | "grad_trajectories" | "openai_chat" | "gradiated" | "otel" | "langfuse" | "posthog" | "braintrust" | "langsmith" | undefined;
}

export interface CreateIntegrationRequest {
  provider: IntegrationProvider;
  /** Unique per workspace; how sources, imports and loggers refer to it. Default: the provider (`langfuse`), then `langfuse-2`, `langfuse-3`, ... */
  name?: string | undefined;
  /** The provider's base URL (https). Defaults to its public host: https://cloud.langfuse.com, https://api.smith.langchain.com, https://api.braintrust.dev, https://us.posthog.com, https://huggingface.co, https://api.wandb.ai. Required for mlflow (the tracking URI). Credentials are only ever sent to this host. */
  host?: string | undefined;
  credentials?: IntegrationCredentials | undefined;
}

export interface CreateProjectRequest {
  name: string;
}

export interface CreateSourceRequest {
  provider: SourceProvider;
  /** Five-field cron in UTC (`*\/15 * * * *`); minute resolution, so it fires at most once a minute (a seconds field is rejected). Leave it out to sync only on request. */
  schedule?: string | null | undefined;
  /** The share of traces to sync, chosen by a hash of the trace id: re-syncs keep the same sample, and a trace's feedback follows it. Default 1. */
  sampleRate?: number | undefined;
  /** At most this many new visible records per sync. A capped batch stays at its current checkpoint and can continue on a later sync. Feedback on existing visible records does not count. Null: no cap. */
  maxRecordsPerSync?: number | null | undefined;
  /** At most this many new visible records per UTC day. A capped batch stays at its current checkpoint and can continue on a later sync. Feedback on existing visible records does not count. Null: no cap. */
  maxRecordsPerDay?: number | null | undefined;
  /** Legacy scheduled-worker publish interval in seconds (default 900). Current source workers publish changes together with their checkpoint on every sync. */
  versionInterval?: number | undefined;
}

export interface CreateTrainerEndpointTokenRequest {
  /** Optional snapshot seq to bind this token to. When set, the token can only sample from that snapshot. */
  snapshotSeq?: number | undefined;
  /** Token lifetime in seconds (60..86400, default 3600). Automatically invalid once the trainer closes. */
  ttlS?: number | undefined;
  /** Default thinking mode applied to OpenAI/Anthropic requests authenticated with this token. */
  thinking?: "auto" | "on" | "off" | undefined;
  /** Default preserve_thinking flag applied to multi-turn continuations authenticated with this token. */
  preserveThinking?: boolean | undefined;
  reasoningEffort?: ReasoningEffort | undefined;
}

/** Requests default to language. Select task embedding for an encoder. Saved starts inherit the adapter. The preview adapter kind encoder_full also selects embedding. */
export interface CreateTrainerRequest {
  /** Workspace project slug. Required when several projects exist. */
  project?: string | null | undefined;
  /** A trainable LLM or encoder catalog id, or any catalog LLM when `mode` is `sample`. */
  model?: string | undefined;
  /** Require this task before creating or replaying a session. */
  task?: TrainerTask | undefined;
  mode?: TrainerMode | undefined;
  /** Start from a LoRA or Grad encoder artifact (id or `name@version`) with a fresh optimizer. */
  fromArtifact?: string | undefined;
  /** Resume a trainer's `save_state` checkpoint: its weights, optimizer, gradients and step. */
  fromCheckpoint?: string | undefined;
  adapter?: TrainerAdapter | undefined;
  /** Hard cap on what the trainer may spend. An op that could pass it is refused (`budget_exceeded`) before it runs. */
  maxCostUsd: number;
  /** Seconds without an op after which the trainer parks: it saves its state and gives the GPU back (nothing is billed while parked). The next op resumes it. */
  idleTimeoutS?: number | undefined;
  name?: string | undefined;
  /** Save the state every N optimizer steps (between ops), so a lost worker costs at most N steps. */
  autosaveEvery?: number | undefined;
  /** Snapshots (frozen copies of the adapter to sample from) it may hold at once, pending or live; one more is `409 too_many_snapshots`. Each is an adapter-sized copy in GPU memory (about 350 MB at 8B rank 32). */
  maxSnapshots?: number | undefined;
  /** A snapshot with no sample queued or running for this long is released (a crashed client's snapshots don't hold the slots). */
  snapshotTtlS?: number | undefined;
  /** TTL in seconds (300 to 7776000) for automatic `autosave` and `park` checkpoints. Explicit `save_state` (without `ttl_s`) and final `close` checkpoints stay permanent. */
  checkpointTtlS?: number | undefined;
  /** Optional target optimizer step count used for progress indicators in the web console and `grad trainers watch` TUI. */
  totalSteps?: number | undefined;
}

export interface CreateUploadRequest {
  /** Reject a device upload before issuing a ticket if the active account or workspace changed. */
  executionIdentity?: string | undefined;
  /** dataset_import (needs datasets:write), artifact_import (artifacts:write), or environment_bundle (runs:write). */
  purpose: "dataset_import" | "artifact_import" | "environment_bundle";
  filename: string;
  sizeBytes: number;
  sha256: string;
}

export interface CreatedApiKey {
  key: ApiKey;
  /** The full key (`grad_` and 48 hex characters). Shown only in this response. */
  secret: string;
}

export interface CrossEntropyLoss {
  type: "cross_entropy";
  /** Multiplies `sum(weights * -logprobs)`. Default `1 / sum(weights)` of this call (the mean over trained tokens, SFTRecipe's per_token). Splitting one batch across calls: pass `1 / sum(weights)` of the whole batch. */
  scale?: number | undefined;
}

export interface Dataset {
  /** Dataset id (`ds_` and 24 hex characters). */
  id: string;
  workspaceId: string;
  /** Dataset name, unique in the workspace. */
  name: string;
  /** Current version. Every push, import, score or sync that changes records adds one; runs and evals pin a version. */
  version: number;
  /** The latest readable version. A new version is pending until the dataset's fold job merges it (seconds for a small dataset, a few minutes for a large or constantly syncing one); reads, runs and evals use ready versions. */
  readyVersion: number;
  /** Records in the current version after merging: score updates fold into their records, and a full source sync restarts the count. Exact once the version is ready for a dataset without a base; for a dataset with one, exact at each major fold and otherwise an upper bound (a record re-sent since then counts twice). */
  recordCount: number;
  /** Free-form metadata you set at creation. */
  metadata: Record<string, unknown>;
  createdAt: string;
  updatedAt: string;
  /** Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise. */
  consoleUrl?: string | null | undefined;
}

export interface DatasetExport {
  id: string;
  dataset: string;
  version: number;
  format: DatasetExportFormat;
  includeRaw?: boolean | undefined;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  /** Set once completed, in record order. */
  files: Array<{
    /** Presigned download URL (valid for an hour). */
    url: string;
    bytes: number;
    rows: number;
  }>;
  error: string | null;
  createdAt: string;
  finishedAt: string | null;
}

/** jsonl: gzip-compressed JSON Lines, one record per line as `GET /records` returns it. parquet: the grad.dataset/2 columns (docs/DATASET_STORAGE.md) without `seq` and `kind`. */
export type DatasetExportFormat = "jsonl" | "parquet";

export const DatasetExportFormatValues = ["jsonl", "parquet"] as const;

export interface DatasetRecord {
  schema?: "grad.trajectory/1" | undefined;
  id?: string | undefined;
  sessionId?: string | null | undefined;
  groupId?: string | null | undefined;
  role?: ("chosen" | "rejected" | "anchor" | "positive" | "negative" | "desirable" | "undesirable" | "rollout") | null | undefined;
  source?: string | null | undefined;
  timestamp?: string | null | undefined;
  messages?: Array<ChatMessage> | undefined;
  tools?: Array<Record<string, unknown>> | undefined;
  input?: TrajectoryInput | undefined;
  output?: TrajectoryOutput | null | undefined;
  prompt?: string | Array<ChatMessage> | undefined;
  completion?: string | Array<ChatMessage> | undefined;
  chosen?: string | Array<ChatMessage> | undefined;
  rejected?: string | Array<ChatMessage> | undefined;
  query?: string | undefined;
  positive?: string | undefined;
  negatives?: Array<string> | undefined;
  state?: unknown | undefined;
  questions?: Record<string, unknown> | undefined;
  expectedOutput?: unknown | undefined;
  /** Named scores, numbers (routers and reward models read them in [0, 1], or rescale them with recipe.score_range). Booleans are stored as 1 and 0. */
  scores?: Record<string, number> | undefined;
  metrics?: Record<string, number> | undefined;
  metadata?: Record<string, unknown> | undefined;
  /** Versioned provider objects and mapping provenance. Omitted from record listings and exports unless include_raw is requested. */
  raw?: Record<string, unknown> | undefined;
}

export interface DatasetRecordsPage {
  dataset: string;
  version: number;
  total: number;
  data: Array<DatasetRecord>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
}

export interface DatasetSnapshot {
  id: string;
  version: number;
}

export interface DatasetVersionSummary {
  version: number;
  state: "pending" | "ready" | "superseded";
  createdAt: string;
  readyAt: string | null;
  /** Total after folding, or null when the version never folded. */
  recordCount: number | null;
  recordCountExact: boolean;
  kind: "created" | "push" | "import" | "sync" | "score" | "filter" | "unknown";
  /** The import, sync or filter job that wrote the version, or null. */
  jobId: string | null;
  /** The eval whose scores wrote the version, or null. */
  evalId: string | null;
  provider: string | null;
  counts: {
    newRows?: number | undefined;
    updatedRows?: number | undefined;
    writtenRows?: number | undefined;
  } | null;
}

/** One training sequence: token ids with per-token fields, or a chat the trainer renders. */
export type Datum = {
  document: string;
} | {
  query: string;
  positive?: string | undefined;
  negatives?: Array<string> | undefined;
} | {
  tokens: Tensor;
  weights?: Tensor | undefined;
  coefficients?: Tensor | undefined;
  samplingLogprobs?: Tensor | undefined;
  advantages?: Tensor | undefined;
  refLogprobs?: Tensor | undefined;
  /** Multimodal payloads aligned in left-to-right appearance order with expanded media placeholder tokens in `tokens`. */
  media?: Array<MediaItem> | undefined;
} | {
  messages: Array<ChatMessage>;
  tools?: Array<Record<string, unknown>> | undefined;
  /** Which assistant turns get weight 1 (the rest of the chat is context), as in recipes. */
  trainOn?: "last" | "all_assistant" | undefined;
  thinking?: "auto" | "on" | "off" | undefined;
  reasoningEffort?: ReasoningEffort | undefined;
};

export interface DecisionAnswer {
  gold: string | number | boolean;
  /** Yes/no questions with a soft label: the label itself. */
  goldSoft?: number | undefined;
  predicted: string | number | boolean;
  probabilities: Record<string, number>;
  confidence: number;
  /** Score questions: the expected level index, sum(i * p_i). */
  expected?: number | undefined;
  correct: boolean;
}

export interface DecisionExample {
  /** The questions this record answered. */
  answers: Record<string, DecisionAnswer>;
}

export interface DecisionHeadReport {
  type: "choice" | "noul" | "score";
  examples: number;
  accuracy: number | null;
  ece: number | null;
  temperature: number;
  /** Written by: noul heads. */
  brier?: number | undefined;
  /** Written by: score heads. */
  mae?: number | undefined;
  /** Quadratic weighted kappa of the rounded expected score. Written by: score heads. */
  qwk?: number | null | undefined;
  /** Written by: noul heads. */
  auroc?: number | null | undefined;
  /** Negative log-likelihood at the fitted temperature. */
  nll?: number | undefined;
  /** The head's start: residual (from zero-shot linden-1) or cold (linden-1's logits unused), whichever was better on the selection fold. */
  init?: ("residual" | "cold") | null | undefined;
  /** The same metrics for zero-shot linden-1 on the report fold, as it serves (for comparison). */
  zeroShot?: Record<string, unknown> | undefined;
  macroF1?: number | null | undefined;
  perOption?: Record<string, {
    precision: number | null;
    recall: number | null;
    f1: number | null;
    support: number;
  }> | undefined;
  confusionMatrix?: {
    labels: Array<string>;
    matrix: Array<Array<number>>;
  } | undefined;
  [key: string]: unknown;
}

export interface DecisionQuestionReport {
  type: "choice" | "noul" | "score";
  text: string | null;
  options: Array<string>;
  optionText?: Record<string, string> | undefined;
  /** Score questions trained from a schema: each level's native value, in order (what the SDKs check a schema's scale against). */
  levels?: Array<string | number> | undefined;
  examples: {
    train: number;
    selection: number;
    report: number;
  };
  labels: {
    train: Record<string, number>;
    report: Record<string, number>;
  };
  training: {
    init: "residual" | "cold";
    lr: number | null;
    bestEpoch: number | null;
    epochsRun: number;
    patience?: number | null | undefined;
    earlyStopped: boolean;
    zeroShotSelectionLoss: number | null;
    selectionLoss: number | null;
    curves: Array<{
      init: "residual" | "cold";
      lr: number;
      epochs: Array<{
        epoch: number;
        trainLoss: number | null;
        selectionLoss: number | null;
      }>;
    }>;
    [key: string]: unknown;
  } | null;
  /** Reliability bins on the report fold: equal-width bins of predicted probability, with the mean observed outcome in each. */
  calibration: Array<{
    lo: number;
    hi: number;
    count: number;
    meanPredicted: number | null;
    meanObserved: number | null;
  }> | null;
  [key: string]: unknown;
}

/** What a decision run trained and how (run-report contract v1, docs/RUN_REPORTS.md). Written by: decision. */
export interface DecisionReport {
  version: 1;
  backbone: {
    model: string;
    revision?: string | null | undefined;
    servingRevision?: string | null | undefined;
    layer?: number | null | undefined;
    frozen: boolean;
    maxSeqLen?: number | null | undefined;
    [key: string]: unknown;
  };
  head: {
    kind: string;
    [key: string]: unknown;
  };
  data: {
    records: number;
    skipped: Record<string, number>;
    [key: string]: unknown;
  };
  questions: Record<string, DecisionQuestionReport>;
  [key: string]: unknown;
}

export interface DeleteEnvironmentResponse {
  id: string;
  deleted: boolean;
}

/** A served model (the Cloud API's task record). */
export interface DeployedModel {
  id: string;
  name: string;
  productionVersionId?: string | null | undefined;
  [key: string]: unknown;
}

/** A version of a served model. For artifact-backed LoRA publication, adapter.source.artifact_id is the immutable NAME@VERSION and adapter.source.sha256 is the lowercase hexadecimal SHA-256 of that Grad bundle. Clients must verify both before sending inference input. Older servers without these fields cannot be used for automatic chat. */
export interface DeployedModelVersion {
  id: string;
  name: string;
  [key: string]: unknown;
}

export interface DeploymentIdentity {
  userId: string;
  /** `admin` or `member`. */
  role: string;
  workspaceId: string;
  workspaceName?: string | null | undefined;
  organizationId: string;
  organizationName?: string | null | undefined;
  /** The organization's slug: served models are `<slug>/<model>`. */
  organizationSlug: string;
  [key: string]: unknown;
}

/** Whether this server is Gradiated Cloud (`cloud`) or a self-hosted deployment (`self-hosted`). */
export type DeploymentMode = "cloud" | "self-hosted";

export const DeploymentModeValues = ["cloud", "self-hosted"] as const;

export interface DeploymentPlaygroundCredential {
  /** A one-hour hidden inference API key (`grad_…`). */
  secret: string;
  /** ISO-8601 expiry timestamp of the key. */
  expiresAt: string;
  [key: string]: unknown;
}

export interface DeviceCheckpointRequest {
  executionIdentity: string;
  step: number;
  runId: string;
  uploadId: string;
}

export interface DeviceMetric {
  step: number;
  tokens: number;
  loss: number;
  lr?: number | undefined;
  evalLoss?: number | undefined;
  tokensPerSec?: number | undefined;
}

export interface DeviceModelRequest {
  executionIdentity: string;
  runId: string;
  uploadId: string;
}

export interface DeviceRunAck {
  offset: number;
  cancelRequested: boolean;
  projectId: string;
}

export interface DeviceRunReport {
  runId: string;
  executionIdentity: string;
  project?: string | undefined;
  datasetSha256: string;
  config: ResolvedRunConfig;
  totalSteps: number;
  status: "running" | "completed" | "failed" | "cancelled";
  /** Number of metrics already acknowledged for this execution. */
  offset: number;
  metrics: Array<DeviceMetric>;
}

/** `scale * sum(w * (-r * A + 0.5 * beta * (logprob - sampling_logprob)^2))` with `r = exp(logprob - sampling_logprob)`: direct reward optimization with quadratic log-prob regularization strictly masked by `w`. Reads `weights`, `sampling_logprobs` and `advantages`. */
export interface DroLoss {
  type: "dro";
  /** Default `1 / sum(weights)` of this call. */
  scale?: number | undefined;
  beta?: number | undefined;
}

export interface EmbeddingExample {
  positive: string;
  /** The highest-ranked relevant document before training. */
  baselinePositive?: string | undefined;
  baselineRank: number;
  rank: number;
  baselineResults: Array<string>;
  results: Array<string>;
}

export interface Environment {
  /** Environment id (`env_` and 24 hex characters). */
  id: string;
  workspaceId: string;
  name: string;
  version: string;
  format: EnvironmentFormat;
  bundleSha256: string;
  bundleBytes: number;
  taskCount: number;
  tasksMeta: Array<EnvironmentTaskMeta>;
  defaultSpec: Record<string, unknown>;
  requiresCompose: boolean;
  createdAt: string;
  /** Short-lived presigned bundle download URL (returned only when `include_bundle_url=true`). */
  bundleUrl?: string | null | undefined;
}

/** Environment bundle format: `harbor` (Harbor task or benchmark suite) or `sandbox` (Dockerfile/Compose workspace). */
export type EnvironmentFormat = "harbor" | "sandbox";

export const EnvironmentFormatValues = ["harbor", "sandbox"] as const;

export interface EnvironmentTaskMeta {
  name: string;
  instructionSummary: string;
  timeoutS: number;
  cpus: number;
  memoryMb: number;
  requiresCompose: boolean;
}

export interface EvalBaselineRef {
  /** Completed eval id to pair per-task scores against. */
  id: string;
  /** Model label inside `id` whose scores form the baseline. */
  model: string;
}

export interface EvalEnvConfig {
  /** Display name of the client environment (`module:attr`). */
  name: string;
  /** Maximum agent turns per rollout. */
  maxTurns: number;
  /** Setting either thinking field pins both for all outputs (defaults auto and false). Omitting both creates an unverified eval that cannot be paired with a pinned baseline. */
  thinking?: "auto" | "on" | "off" | undefined;
  /** Whether to keep thinking from previous turns. When set, every output must confirm both thinking fields. */
  preserveThinking?: boolean | undefined;
  reasoningEffort?: ReasoningEffort | undefined;
  /** Client-computed hash of tool schemas and optional environment version, checked when pairing against a baseline_eval. */
  fingerprint?: string | undefined;
}

export interface EvalGateInput {
  maxDrop?: number | undefined;
  rule?: EvalGateRule | undefined;
}

export interface EvalGateResult {
  maxDrop: number;
  rule: EvalGateRule;
  passed: boolean | null;
  regressed: Array<string>;
  pairedTasks: number | null;
  minDetectableDrop: number | null;
}

/** `significant` fails when the paired 95% CI upper bound is below `-max_drop` (requires at least 30 paired tasks); `delta` fails when the point estimate is below `-max_drop` (works on any non-empty paired set). */
export type EvalGateRule = "significant" | "delta";

export const EvalGateRuleValues = ["significant", "delta"] as const;

/** `eval` generates outputs from `models`; `score` (`dataset.score()`) grades each record's own output (model `record`) and writes the scores to the dataset's next version; `env` is a client-driven agent evaluation whose rollouts post outputs via `/outputs` and `/complete`. */
export type EvalMode = "eval" | "score" | "env";

export const EvalModeValues = ["eval", "score", "env"] as const;

export interface EvalModelSummary {
  /** The model this summary is for. */
  model: string;
  /** Mean task score (each task's score averages its samples). */
  overall: number;
  /** Lower bound of the bootstrap 95% confidence interval on `overall`. */
  ciLow: number;
  /** Upper bound of the bootstrap 95% confidence interval on `overall`. */
  ciHigh: number;
  /** Unbiased pass@k per k (`pass@1`, ...): the chance that one of k samples scores at least `pass_threshold`. */
  passAtK: Record<string, number>;
  /** The mean paired difference from the baseline over the tasks both answered, with a bootstrap 95% interval; null for the baseline itself or without one. */
  vsBaseline: {
    delta: number;
    ciLow: number;
    ciHigh: number;
  } | null;
  /** Tasks this model answered. */
  tasks: number;
  /** Model or judge calls that failed. */
  errors: number;
  /** Mean tokens per task. */
  tokensPerTask: number;
  /** Cost per 1,000 tasks in USD; null when the model has no price. */
  costPer1kTasksUsd: number | null;
  /** Mean score per rubric scorer over outputs carrying that scorer. */
  byScorer?: Record<string, number> | undefined;
  /** Mean agent turns per rollout (present when outputs include trajectories with turns). */
  meanTurns?: number | null | undefined;
}

export interface EvalOutput {
  id: string;
  evalId: string;
  taskIndex: number;
  taskId: string;
  model: string;
  sampleIndex: number;
  input: Array<ChatMessage>;
  output: string | null;
  expectedOutput?: unknown | undefined;
  record: DatasetRecord;
  /** Combined rubric score for this output (null until scored/finalized). */
  score?: number | null | undefined;
  scores: Record<string, number>;
  error: string | null;
  usage: {
    promptTokens: number;
    completionTokens: number;
  };
  trajectory?: EvalTrajectory | null | undefined;
  trajectoryUrl?: string | null | undefined;
}

export interface EvalReport {
  /** Selection metric: eval_loss (sft, router, decision, off-policy distill, pointwise-only reward), preference_accuracy (dpo, reward), eval_kl (cartridge, on-policy distill), mrr (embedding), eval_reward (grpo). */
  metricName: string;
  /** Direction of metric_name: min (lower is better: eval_loss, eval_kl) or max (higher is better: preference_accuracy, mrr, eval_reward). best_step and the pinned best checkpoint follow it. */
  metricMode?: "min" | "max" | undefined;
  selectedStep: number;
  bestStep: number | null;
  finalStep: number;
  trainRecords: number;
  evalRecords: number;
  warnings: Array<string>;
  /** Written by: sft, dpo, router, decision, distill, reward. */
  evalLoss?: number | null | undefined;
  /** Written by: sft, distill. */
  evalTokenAccuracy?: number | null | undefined;
  /** Written by: sft. */
  trainedTokenFraction?: number | undefined;
  /** Written by: sft, distill. */
  trainExamples?: number | undefined;
  /** Written by: sft, router, decision, distill. */
  evalExamples?: number | undefined;
  /** Written by: router, decision. */
  selectionExamples?: number | undefined;
  /** Written by: sft, dpo. */
  truncated?: number | undefined;
  /** Share of held-out pairs whose chosen answer outscores the rejected one. Written by: dpo, reward. */
  preferenceAccuracy?: number | null | undefined;
  /** Written by: dpo, reward. */
  rewardMargin?: number | null | undefined;
  /** Written by: dpo. */
  beta?: number | undefined;
  /** Written by: dpo, embedding, reward. */
  trainPairs?: number | undefined;
  /** Written by: dpo, embedding, reward. */
  evalPairs?: number | undefined;
  /** Written by: dpo, embedding, reward. */
  droppedRecords?: number | undefined;
  /** Written by: reward (pointwise). */
  trainPoints?: number | undefined;
  /** Written by: reward (pointwise). */
  evalPoints?: number | undefined;
  /** Mean squared error of sigmoid(reward) against the held-out scores. Written by: reward (pointwise). */
  pointwiseBrier?: number | null | undefined;
  /** Written by: cartridge, distill. */
  evalKl?: number | null | undefined;
  /** Held-out KL of the untrained student to the teacher. Written by: distill (on-policy). */
  baseKl?: number | null | undefined;
  /** Written by: cartridge. */
  noContextKl?: number | null | undefined;
  /** Written by: cartridge, distill. */
  klReduction?: number | null | undefined;
  /** Written by: cartridge. */
  numTokens?: number | undefined;
  /** Written by: cartridge, distill. */
  teacher?: string | undefined;
  /** Written by: distill. */
  rollout?: "on_policy" | "off_policy" | undefined;
  /** Written by: router. */
  candidates?: Array<string> | undefined;
  /** Written by: router. */
  fallbackModel?: string | undefined;
  /** Written by: router. */
  fallbackQuality?: number | null | undefined;
  /** Written by: router. */
  routesAnyTraffic?: boolean | undefined;
  paretoSummary?: RouterParetoSummary | undefined;
  /** Written by: router. */
  selectionEvalLoss?: number | null | undefined;
  /** The quality-vs-cost frontier on the report fold (at most 25 points). Written by: router. */
  paretoCurve?: Array<RouterParetoPoint> | undefined;
  /** Written by: router. */
  candidateBreakdown?: Record<string, RouterCandidateBreakdown> | undefined;
  /** fallback (always the fallback model), router and oracle (the cheapest candidate keeping the fallback's score) on the report fold. Written by: router. */
  baselines?: Record<string, Record<string, unknown>> | null | undefined;
  router?: RouterReport | undefined;
  decision?: DecisionReport | undefined;
  /** Written by: decision. */
  ece?: number | null | undefined;
  /** Written by: decision (one entry per question). */
  heads?: Record<string, DecisionHeadReport | null> | undefined;
  /** Written by: embedding. */
  recallAt1?: number | null | undefined;
  /** Written by: embedding. */
  recallAt5?: number | null | undefined;
  /** Written by: embedding. */
  recallAt10?: number | null | undefined;
  /** Written by: embedding. */
  ndcgAt10?: number | null | undefined;
  /** Written by: embedding. */
  mrr?: number | null | undefined;
  /** Written by: embedding. */
  corpusSize?: number | undefined;
  /** Retrieval metrics of the untrained base encoder. Written by: embedding. */
  baseline?: RetrievalMetrics | null | undefined;
  /** Written by: grpo. */
  evalReward?: number | null | undefined;
  /** Written by: grpo. */
  evalPassAt1?: number | null | undefined;
  /** Held-out reward of the initial policy before GRPO updates. Written by: grpo. */
  baselineReward?: number | null | undefined;
  /** Held-out pass@1 of the initial policy before GRPO updates. Written by: grpo. */
  baselinePassAt1?: number | null | undefined;
  /** Written by: grpo. */
  finalTrainReward?: number | null | undefined;
  /** Written by: grpo. */
  meanTrainReward?: number | null | undefined;
  /** Written by: grpo. */
  zeroVarSkipRate?: number | null | undefined;
  /** Written by: grpo. */
  meanCompletionTokens?: number | null | undefined;
  /** Written by: grpo. */
  meanKlRef?: number | null | undefined;
  /** Written by: grpo. */
  validator?: string | undefined;
  /** Written by: grpo. */
  advantage?: string | undefined;
  /** Written by: grpo. */
  groupSize?: number | undefined;
  /** Written by: grpo. */
  klCoef?: number | undefined;
  /** Written by: grpo. */
  clipLow?: number | undefined;
  /** Written by: grpo. */
  clipHigh?: number | undefined;
  /** Image prompts left out at encoding because they exceed the context minus max_tokens (never truncated). Written by: grpo. */
  skippedMediaOverContext?: number | undefined;
  /** Training image prompts skipped because the active sampler context shrank below their length. Written by: grpo. */
  rolloutMediaSkips?: number | undefined;
  /** Training prompts not sampled because they no longer fit the active sampler. Written by: grpo. */
  contextSkippedPrompts?: number | undefined;
  /** Training batches attempted, including batches that made no update. Written by: grpo. */
  attemptedSteps?: number | undefined;
  /** Training steps that applied an optimizer update. Written by: grpo. */
  optimizerUpdates?: number | undefined;
  /** Rollout groups left out of training because a completion generated an image or audio placeholder token. Written by: grpo. */
  mediaTokenGroupsSkipped?: number | undefined;
  [key: string]: unknown;
}

export interface EvalRubricItem {
  name: string;
  kind: "regex" | "validator" | "code" | "judge";
  weight?: number | undefined;
  pattern?: string | undefined;
  flags?: string | undefined;
  validator?: "json" | "json_fenced" | "non_empty" | "exact_match" | "final_number" | "choice" | "math_equivalence" | "ifeval" | undefined;
  model?: string | undefined;
  prompt?: string | undefined;
  /** Code scorers always run in the SDK process (`local`); the eval waits in `awaiting_scores` until the SDK posts their scores. */
  runtime?: "local" | undefined;
}

export interface EvalRun {
  /** Eval id (`eval_` and 24 hex characters). */
  id: string;
  workspaceId: string;
  name: string;
  status: EvalStatus;
  mode: EvalMode;
  /** The models evaluated: catalog ids, artifacts (`name@version`), models the inference endpoint serves, or policy labels in `env` mode. */
  models: Array<string>;
  /** The model the summary compares the others with (`vs_baseline`); null for none. */
  baseline: string | null;
  baselineEval: EvalBaselineRef | null;
  env: EvalEnvConfig | null;
  gate: EvalGateResult | null;
  taskSource: {
    kind: "dataset";
    dataset: string;
    version: number;
  };
  rubric: Array<EvalRubricItem>;
  /** Answers generated per task and model. */
  samples: number;
  /** Sampling temperature of the model calls. */
  temperature: number;
  /** The most tokens each answer may have. */
  maxTokens: number;
  /** Score at or above which a task passes. */
  passThreshold: number;
  /** The judge models the rubric calls. */
  judgeModels: Array<string>;
  /** Code scorers that run in the SDK process; the eval waits in `awaiting_scores` until they post their scores. */
  localScorers: Array<string>;
  progress: {
    totalOutputs: number;
    generated: number;
    pendingLocalScores: number;
  };
  summary: Array<EvalModelSummary>;
  /** Cost of the model and judge calls so far, in USD. */
  totalCostUsd: number;
  /** Scoring jobs: the dataset version holding the new scores (the source version when every record was already scored); null until completed. */
  scoredDatasetVersion: number | null;
  /** Why the eval failed; null otherwise. */
  error: string | null;
  /** Reason model calls are delayed, or null. A queued eval waiting for an endpoint's Retry-After interval reports rate_limited until it becomes eligible for another attempt. */
  waitingReason: ("capacity_unavailable" | "rate_limited" | "inference_unavailable") | null;
  /** When the last client output was received in `env` mode; null otherwise. */
  lastOutputAt: string | null;
  createdAt: string;
  updatedAt: string;
  /** When the eval reached a final status; null until then. */
  completedAt: string | null;
  /** Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise. */
  consoleUrl?: string | null | undefined;
}

export type EvalStatus = "queued" | "running" | "awaiting_outputs" | "awaiting_scores" | "completed" | "failed" | "cancelled";

export const EvalStatusValues = ["queued", "running", "awaiting_outputs", "awaiting_scores", "completed", "failed", "cancelled"] as const;

export interface EvalTaskOutcome {
  taskId: string;
  model: string;
  score: number;
  passed: boolean;
  sampleScores: Array<number>;
  judgeModel: string | null;
  record: DatasetRecord;
}

export interface EvalTrajectory {
  messages: Array<Record<string, unknown>>;
  turns: number;
  finishReason: string;
  policy?: Record<string, unknown> | undefined;
  error?: string | null | undefined;
}

export interface ExampleMessage {
  role: string;
  content: string;
}

export interface ExportResult {
  type: "export";
  artifact: Artifact;
}

export interface FilterDatasetRequest {
  /** Conditions on stored scores, `{name: "<op><number>"}` with op one of >=, <=, >, <, ==, != (a bare number means ==). A record without the score does not match. */
  scores?: Record<string, string | number> | undefined;
  /** Exact matches on `metadata` fields. */
  metadata?: Record<string, string | number | boolean> | undefined;
  /** Records whose `timestamp` is at or after this time (a timestamp with offset, or a UTC date `YYYY-MM-DD`). */
  createdAfter?: string | string | undefined;
  /** Records whose `timestamp` is before this time. */
  createdBefore?: string | string | undefined;
  /** Keep only these record ids (what the SDKs send for a filter function they ran locally). */
  ids?: Array<string> | undefined;
  /** Keep a deterministic random sample of `size` of the matching records (the same `seed` always picks the same ones). */
  sample?: {
    size: number;
    seed?: number | undefined;
  } | undefined;
  /** Source version to filter (default: the current version). */
  version?: number | undefined;
  /** Name of the view. Default: `<dataset>-f-<hash of source, version and filter>`, so the same filter returns the same view. */
  name?: string | undefined;
}

export interface ForwardBackwardRequest {
  /** This op's place in the trainer's order: the trainer's `next_seq`, then one more per op. A resend of the same seq and body returns the op it created; any other seq is 409 `seq_conflict`. */
  seq: number;
  data: Array<Datum>;
  loss: TrainerLoss;
  /** Divides the (soft-capped) logits before the log-softmax: the log-probs are those of the distribution sampled at this temperature. The RL losses need the sampling temperature here. */
  temperature?: number | undefined;
}

export interface ForwardBackwardResult {
  type: "forward_backward";
  /** `scale * loss_sum`. */
  loss: number;
  /** `sum(w * term)` before scale. */
  lossSum: number;
  /** `sum(w)`: the weights (or coefficients) the loss read. */
  weightSum: number;
  metrics: TrainerLossMetrics;
}

export interface ForwardRequest {
  /** This op's place in the trainer's order: the trainer's `next_seq`, then one more per op. A resend of the same seq and body returns the op it created; any other seq is 409 `seq_conflict`. */
  seq: number;
  data: Array<Datum>;
  /** current: the trained adapter; base: the base model (the LoRA disabled in place); initial: the adapter the trainer started from (a from_artifact's; a fresh LoRA's is the base); `snapshot:<seq>`: a live snapshot's frozen weights (exact PPO ratios against the weights that sampled). Reference log-probs without a second model. */
  weights?: string | undefined;
  /** Divides the (soft-capped) logits before the log-softmax: the log-probs are those of the distribution sampled at this temperature. The RL losses need the sampling temperature here. */
  temperature?: number | undefined;
}

/** `logprobs`: per datum, float32 length T, the log-prob of `tokens[i]` given `tokens[:i]` (`[0]` is 0). The loss fields and metrics are cross_entropy over the weights when every datum has them, else null. */
export interface ForwardResult {
  type: "forward";
  embeddings?: Array<Array<number>> | undefined;
  logprobs: Array<Tensor>;
  loss: number | null;
  lossSum: number | null;
  weightSum: number | null;
  metrics: TrainerLossMetrics | null;
}

export interface GpuInfo {
  name: string;
  memoryGb: number;
}

export interface HfColumnMapping {
  messages?: string | undefined;
  /** System prompt column; prepended to messages or combined with prompt/completion into messages. */
  system?: string | undefined;
  prompt?: string | undefined;
  completion?: string | undefined;
  /** Alpaca-style secondary input (appended to prompt when both are strings, or mapped to prompt/record input). */
  input?: string | undefined;
  /** Output column (mapped to completion unless completion is also set, or preserved as structured record output). */
  output?: string | undefined;
  chosen?: string | undefined;
  rejected?: string | undefined;
  answer?: string | undefined;
  expectedOutput?: string | undefined;
  tools?: string | undefined;
  query?: string | undefined;
  positive?: string | undefined;
  negatives?: string | undefined;
  scores?: string | undefined;
  /** Numeric or boolean label column mapped into scores.label when scores is not explicitly set. */
  label?: string | undefined;
  id?: string | undefined;
  groupId?: string | undefined;
  sessionId?: string | undefined;
}

export interface ImportJob {
  /** Import job id (`imp_` and 24 hex characters). */
  id: string;
  workspaceId: string;
  /** The dataset the records go into. */
  dataset: string;
  status: ImportStatus;
  /** Where the records come from: an upload, a Hugging Face dataset, a benchmark, or a source sync. */
  source: Record<string, unknown>;
  /** The parser requested for the records (`auto` detects it from the file). */
  connector: "auto" | "grad_trajectories" | "openai_chat" | "gradiated" | "otel" | "langfuse" | "posthog" | "braintrust" | "langsmith";
  /** Attempts started so far. */
  attempt: number;
  /** Records this import added to the dataset (score updates for existing records add none). */
  importedCount: number;
  sync?: SourceSyncStats | undefined;
  syncRequest?: SourceSyncInvocation | undefined;
  /** Rows that couldn't be imported; `drop_reasons` says why. */
  droppedCount: number;
  /** Score names found on the imported records. */
  detectedScores: Array<string>;
  /** Why rows were dropped, one line per row (`line 12: invalid JSON`), capped at 100 entries. A JSONL record (one line) over 256 MiB is dropped. */
  dropReasons: Array<string>;
  /** The dataset version this import produced; null until then. */
  datasetVersion: number | null;
  /** Why the import failed; null otherwise. */
  error: string | null;
  createdAt: string;
  updatedAt: string;
}

export type ImportSource = {
  kind: "upload";
  uploadId: string;
  format?: "auto" | "jsonl" | "json" | "parquet" | undefined;
} | {
  kind: "hf";
  repo: string;
  split?: string | undefined;
  config?: string | undefined;
  revision?: string | undefined;
  columns?: HfColumnMapping | undefined;
  /** Map of metadata key to Hugging Face column name (or dotted nested path) to preserve in each record's `metadata` object. */
  metadataColumns?: Record<string, string> | undefined;
  /** Preserve all unmapped Hugging Face columns in each record's `metadata` object. */
  keepExtraMetadata?: boolean | undefined;
  limit?: number | undefined;
  /** A huggingface integration whose token reads gated or private datasets. Default: the workspace's only huggingface integration; with none, public access. */
  integration?: string | undefined;
} | {
  kind: "benchmark";
  /** A built-in benchmark, imported from Hugging Face at a pinned revision with fixed prompts; evals on the dataset default to its answer check. */
  benchmark: "gsm8k" | "mmlu" | "mmlu_pro" | "arc_challenge" | "arc_easy" | "hellaswag" | "winogrande" | "truthfulqa_mc1" | "boolq" | "openbookqa" | "commonsense_qa" | "math500" | "aime24" | "aime25" | "ifeval";
  /** Import the first N problems (the same ones every time). */
  limit?: number | undefined;
};

export type ImportStatus = "queued" | "running" | "completed" | "failed";

export const ImportStatusValues = ["queued", "running", "completed", "failed"] as const;

export type ImportableArtifactFormat = "peft_lora" | "merged_safetensors" | "cartridge" | "encoder_safetensors" | "router_bundle" | "decision_bundle" | "reward_bundle";

export const ImportableArtifactFormatValues = ["peft_lora", "merged_safetensors", "cartridge", "encoder_safetensors", "router_bundle", "decision_bundle", "reward_bundle"] as const;

/** `scale * sum(w * -(r * A))` with `r = exp(logprob - sampling_logprob)`: the off-policy policy gradient. Reads token datums' `weights`, `sampling_logprobs` and `advantages`; send `temperature` equal to the sampling temperature. */
export interface ImportanceSamplingLoss {
  type: "importance_sampling";
  /** Default `1 / sum(weights)` of this call. */
  scale?: number | undefined;
}

export interface InfoNCELoss {
  type: "infonce";
  temp: number;
}

/** A connection to a provider (Langfuse, Hugging Face, W&B, ...), used by sources, HF imports and training loggers. Its credentials are write-only. */
export interface Integration {
  /** Opaque id: `int_…` on a self-hosted server, a UUID on Gradiated Cloud. Never parse it. */
  id: string;
  workspaceId: string;
  name: string;
  provider: IntegrationProvider;
  /** Where its credentials go: the provider's base URL. */
  host: string;
  status: IntegrationStatus;
  /** Why the last connection test failed (null otherwise). */
  lastError: string | null;
  /** When the connection was last tested. */
  lastCheckedAt: string | null;
  usedBy: IntegrationUsage;
  createdAt: string;
  updatedAt: string;
}

/** Write-only: stored encrypted and never returned. Each provider takes its own fields: langfuse `public_key` + `secret_key`; langsmith, braintrust and wandb `api_key`; posthog `personal_api_key`; huggingface `token`; mlflow `token` (optional). Any other field is 422 integration_credentials_invalid. */
export interface IntegrationCredentials {
  /** Langfuse public key (`pk-lf-...`). */
  publicKey?: string | undefined;
  /** Langfuse secret key (`sk-lf-...`). */
  secretKey?: string | undefined;
  /** LangSmith, Braintrust or W&B API key. */
  apiKey?: string | undefined;
  /** PostHog personal API key (`phx_...`). */
  personalApiKey?: string | undefined;
  /** Hugging Face access token; MLflow tracking-server bearer token (optional). */
  token?: string | undefined;
}

export type IntegrationProvider = "langfuse" | "langsmith" | "braintrust" | "posthog" | "huggingface" | "wandb" | "mlflow";

export const IntegrationProviderValues = ["langfuse", "langsmith", "braintrust", "posthog", "huggingface", "wandb", "mlflow"] as const;

/** `pending`: not verified yet (created or changed since its last connection test). `active`: the last connection test passed. `failing`: it failed (`last_error` says why). */
export type IntegrationStatus = "pending" | "active" | "failing";

export const IntegrationStatusValues = ["pending", "active", "failing"] as const;

export interface IntegrationUsage {
  /** Everything that uses the integration: sources, plus imports and runs that have not finished. At most 100 of each kind are listed. */
  count: number;
  /** Sources syncing through it. */
  sources: Array<{
    id: string;
    dataset: string;
  }>;
  /** Queued or running HF imports. */
  imports: Array<{
    id: string;
  }>;
  /** Queued or running runs logging through it. */
  runs: Array<{
    id: string;
    name: string;
  }>;
}

/** Why an attempt ended without a result: lease_lost (the worker was lost: it stopped heartbeating after a crash, kill or network failure), compute_reclaimed (the GPU was reclaimed; the worker saved a checkpoint when it had time and handed the run back), worker_error (the worker hit an unexpected error and handed the run back), oom (CUDA out of memory). */
export type InterruptionReason = "lease_lost" | "compute_reclaimed" | "worker_error" | "oom";

export const InterruptionReasonValues = ["lease_lost", "compute_reclaimed", "worker_error", "oom"] as const;

/** KL-anchored SFT/retain loss (`scale * sum(w * (-lp + beta * kl(lp, ref_lp)))`) on datums carrying `weights` and `ref_logprobs`, with `mode='k3'` (Schulman non-negative `exp(ref - lp) - (ref - lp) - 1`) or `mode='mse'` (`(lp - ref)^2`). */
export interface KlAnchorLoss {
  type: "kl_anchor";
  /** Default `1 / sum(weights)` of this call. */
  scale?: number | undefined;
  beta?: number | undefined;
  mode?: "k3" | "mse" | undefined;
}

/** Kahneman-Tversky Optimization on unpaired single datums carrying `weights`, `ref_logprobs`, and binary desirability in `advantages` (`+1` desirable / `-1` undesirable) with batch-wide KL baseline `z_ref`. */
export interface KtoLoss {
  type: "kto";
  /** Default `1 / num_active_datums` of this call. */
  scale?: number | undefined;
  beta?: number | undefined;
  desirableWeight?: number | undefined;
  undesirableWeight?: number | undefined;
}

/** `scale * sum(coefficients * logprobs)` over token datums' `coefficients`: exact for any loss of the tokens' log-probs (not of entropy or other vocabulary-wide outputs). */
export interface LinearLoss {
  type: "linear";
  /** Multiplies `sum(coefficients * logprobs)` (default 1). */
  scale?: number | undefined;
}

export interface LogEvent {
  type: "log";
  runId: string;
  /** Position in the run's event sequence (the SSE event id; pass it as Last-Event-ID or `cursor` to resume). `completed` repeats the last stored seq. */
  seq: number;
  attempt: number;
  timestamp: string;
  step: number | null;
  message: string;
}

export interface LogTrainerMetricsRequest {
  step: number;
  metrics: Record<string, number>;
  timestamp?: string | undefined;
}

export type LoggerSpec = {
  kind: "wandb";
  project: string;
  entity?: string | undefined;
  /** The wandb integration (API key and host). Default: the workspace's only wandb integration. */
  integration?: string | undefined;
  /** Tracker run name (default: the grad run name). */
  runName?: string | undefined;
} | {
  kind: "mlflow";
  experiment?: string | undefined;
  /** The mlflow integration (tracking URI and optional token). Default: the workspace's only mlflow integration. */
  integration?: string | undefined;
  /** Tracker run name (default: the grad run name). */
  runName?: string | undefined;
};

export type LossSpec = {
  kind: "cross_entropy";
  reduction?: "per_example" | "per_token" | undefined;
} | {
  kind: "dpo";
  beta?: number | undefined;
} | {
  kind: "infonce";
  temp?: number | undefined;
} | {
  kind: "top_k_kl_distill";
  topK?: number | undefined;
} | {
  kind: "grpo";
  clipLow?: number | undefined;
  clipHigh?: number | undefined;
};

/** Inline base64-encoded (`data`) or uploaded (`media_id`) image (`image/png`, `image/jpeg`, `image/webp`) or WAV audio (`audio/wav`) payload aligned with expanded media placeholder tokens in `tokens`. */
export interface MediaItem {
  kind: "image" | "audio";
  mime: "image/png" | "image/jpeg" | "image/webp" | "audio/wav";
  data?: string | undefined;
  /** Content-addressed media upload id (`med_...` from `POST /v1/media`); mutually exclusive with `data`. */
  mediaId?: string | undefined;
}

export type MediaKind = "image" | "audio";

export const MediaKindValues = ["image", "audio"] as const;

export type MediaMime = "image/png" | "image/jpeg" | "image/webp" | "audio/wav";

export const MediaMimeValues = ["image/png", "image/jpeg", "image/webp", "audio/wav"] as const;

/** Content-addressed uploaded media blob scoped to the caller's workspace; reference as `grad://media/<id>` in `image_url.url` or `media_id` in `input_audio` / `MediaItem`. */
export interface MediaObject {
  /** `med_` and 24 hex. */
  id: string;
  kind: MediaKind;
  mime: MediaMime;
  sizeBytes: number;
  sha256: string;
  createdAt: string;
}

export interface MetricEvent {
  type: "metric";
  runId: string;
  /** Position in the run's event sequence (the SSE event id; pass it as Last-Event-ID or `cursor` to resume). `completed` repeats the last stored seq. */
  seq: number;
  attempt: number;
  timestamp: string;
  step: number;
  metric: MetricPoint;
}

export interface MetricPoint {
  seq: number;
  attempt: number;
  step: number;
  loss: number;
  evalLoss?: number | null | undefined;
  /** Held-out metrics of an eval step by name (including the recipe's selection metric, eval_report.metric_name); absent on steps without an eval. */
  evalMetrics?: Record<string, number | null> | null | undefined;
  gradNorm?: number | null | undefined;
  lr?: number | null | undefined;
  tokensPerSec?: number | null | undefined;
  tokens: number;
  costUsd: number;
  timestamp: string;
  [key: string]: unknown;
}

export interface MetricsPage {
  runId: string;
  status: RunStatus;
  data: Array<MetricPoint>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
  /** Cursor after the newest point returned so far; pass it back as `cursor` to poll for points written later (tailing a running run). */
  tailCursor: string;
}

/** Input modality supported by a model (`text`, `image`, `audio`). */
export type Modality = "text" | "image" | "audio";

export const ModalityValues = ["text", "image", "audio"] as const;

/** Negative Preference Optimization for unlearning on forget datums carrying `weights` and `ref_logprobs`: `-(2 / beta) * log_sigmoid(-beta * sum(w * (lp - ref_lp)))`. */
export interface NpoLoss {
  type: "npo";
  /** Default `1 / num_active_datums` of this call. */
  scale?: number | undefined;
  beta?: number | undefined;
}

/** Training objective used to resolve `lr: "auto"` (omit for encoders to use the embedding rate, defaults to `sft` for language models). */
export type OptimStepObjective = "sft" | "rl" | "dpo";

export const OptimStepObjectiveValues = ["sft", "rl", "dpo"] as const;

/** One AdamW step from the gradients accumulated since the last; every field applies to this step (the defaults are the recipes'). With no gradients pending it is skipped. */
export interface OptimStepRequest {
  /** This op's place in the trainer's order: the trainer's `next_seq`, then one more per op. A resend of the same seq and body returns the op it created; any other seq is 409 `seq_conflict`. */
  seq: number;
  /** Positive learning rate (<= 1), or `"auto"` to resolve from the base model's calibrated learning rate for `objective` (refused with `422 uncalibrated_model` when uncalibrated). */
  lr: number | "auto";
  objective?: OptimStepObjective | undefined;
  beta1?: number | undefined;
  beta2?: number | undefined;
  eps?: number | undefined;
  weightDecay?: number | undefined;
  /** Clip the gradient's global norm to this (0: no clipping). */
  gradClipNorm?: number | undefined;
}

export interface OptimStepResult {
  type: "optim_step";
  step: number;
  gradNorm: number | null;
  /** No gradients were pending: nothing changed. */
  skipped: boolean;
  /** The numeric learning rate applied (resolved when `lr: "auto"` was requested). */
  lr?: number | undefined;
}

export interface OptimizerSpec {
  kind?: "adamw" | undefined;
  betas?: Array<unknown> | undefined;
  weightDecay?: number | undefined;
  /** Max global gradient norm; 0 disables clipping. */
  gradClip?: number | undefined;
}

/** Odds-Ratio Preference Optimization over paired chosen/rejected datums (`[chosen_0, rejected_0, ...]`). Combines length-normalized SFT NLL on chosen (`-avg_lp_chosen`) with `beta * -log_sigmoid(log_odds_chosen - log_odds_rejected)`. Reads `weights` (or chat datums). */
export interface OrpoLoss {
  type: "orpo";
  /** Default `1 / num_pairs` of this call. */
  scale?: number | undefined;
  beta?: number | undefined;
}

export interface PhaseEvent {
  type: "phase";
  runId: string;
  /** Position in the run's event sequence (the SSE event id; pass it as Last-Event-ID or `cursor` to resume). `completed` repeats the last stored seq. */
  seq: number;
  attempt: number;
  timestamp: string;
  phase: RunPhase;
  /** Training step when the phase began (0 before training; the resume step on a resumed attempt). */
  step: number;
  /** queued and waiting_for_compute: workers of this job kind holding a lease (all busy; an idle worker would have claimed the run). */
  workersOnline: number | null;
  /** queued and waiting_for_compute: true when workers scale from zero (KEDA), so one is starting rather than missing. */
  autoscaling: boolean | null;
  /** queued and waiting_for_compute: about how many runs start before this one when the phase began (fair share across workspaces). Run.queue_position is the live value. */
  queuePosition: number | null;
  /** queued and waiting_for_compute: why the run waits, ready to show ("Queued behind 3 runs", "Queued: workspace concurrency limit (8 running)", "Waiting for a GPU with ≥46 GB; online workers have 24 GB"); null when it is next in line. stopping: what the run waits for. Null for other phases. */
  message: string | null;
  /** starting: the claiming worker's GPU (null without one, e.g. the reference backend). Never the worker id or host. */
  gpu: GpuInfo | null;
}

/** estimated_cost_usd split by what bills it; the parts sum to it (to rounding). */
export interface PlanCostBreakdown {
  /** The base model's tokens on every training step: each record (or both sides of a preference pair) once per epoch, at price_per_million_tokens. Held-out evaluation during training is not billed. */
  trainUsd: number;
  /** The teacher's tokens (on-policy distill), at its price. */
  teacherUsd: number;
  /** Evals the run starts, billed as evals: the labeling eval before training and recipe.evals on every checkpoint. */
  evalUsd: number;
}

export interface PlanEvalRequest {
  name?: string | undefined;
  /** The models to evaluate: catalog ids, artifacts (`name@version`), models your inference endpoint serves, or policy labels when `env` is set. */
  models: Array<string>;
  /** One of `models`; the summary reports every other model's difference from it. Mutually exclusive with `baseline_eval`. */
  baseline?: string | undefined;
  baselineEval?: EvalBaselineRef | undefined;
  gate?: EvalGateInput | undefined;
  env?: EvalEnvConfig | undefined;
  /** The dataset whose records are the tasks. */
  dataset: string;
  /** The version to evaluate. Default: the current one, pinned when the eval is created. */
  datasetVersion?: number | undefined;
  /** Default: the dataset's own rubric (a benchmark's answer check), else a non_empty validator. */
  rubric?: Array<EvalRubricItem> | undefined;
  /** Answers per task and model; 3 or more for decisions you will act on. */
  samples?: number | undefined;
  /** Sampling temperature of the model calls. */
  temperature?: number | undefined;
  /** The most tokens each answer may have. */
  maxTokens?: number | undefined;
  /** Evaluate only the first `limit` tasks. */
  limit?: number | undefined;
  /** Defaults to 1.0 when every rubric item is binary (regex/validator) and 0.5 otherwise. */
  passThreshold?: number | null | undefined;
}

export interface PlanEvalResponse {
  taskSourceKind: "dataset";
  datasetVersion: number;
  estimatedTasks: number;
  estimatedModelCalls: number;
  estimatedJudgeCalls: number;
  estimatedCostUsd: number;
  judgeModels: Array<string>;
  localScorers: Array<string>;
  passThreshold: number;
  warnings: Array<string>;
}

export interface PlanRunRequest {
  /** Workspace project slug. Required when several projects exist. */
  project?: string | null | undefined;
  /** Dataset to train on. Defaults to its current version. */
  dataset: string;
  datasetSnapshot?: DatasetSnapshot | undefined;
  /** Run name; the artifact it produces is released as `name@version`. */
  name: string;
  recipe: RecipeSpec;
  split?: SplitSpec | undefined;
  /** Hard spend cap in USD. The run stops with `stopped_budget` and keeps its checkpoint when it reaches the cap, and is never billed past it. Default: no cap. */
  maxCostUsd?: number | undefined;
}

export interface PlanRunResponse {
  resolvedConfig: ResolvedRunConfig;
  /** Saved settings of the run that POST /v1/runs would replay for this request and Idempotency-Key. Unless replay_only is true, resolved_config and estimates describe a new run. */
  existingRunConfig?: ResolvedRunConfig | undefined;
  /** True when the accepted run's pinned dataset has expired or been deleted. Both configuration fields contain the saved settings. No new training is possible. Counts and estimates are zero for the additional work, pricing and resource fields are zero or null, and warnings explain why. Use the run's cost_usd for historical cost. */
  replayOnly?: boolean | undefined;
  /** The dataset version the run would pin. */
  datasetVersion: number;
  /** Records eligible for the recipe. For SFT, this counts records with a trained target before truncation. Warnings identify uncertain estimates. The trainer checks the actual tokenized context. */
  usableRecords: number;
  /** Records in the dataset version. */
  totalRecords: number;
  /** Optimizer steps the run would take. */
  estimatedSteps: number;
  /** Tokens the run would process (billed tokens). */
  estimatedTokens: number;
  /** Everything the run is expected to bill: training (and teacher) tokens, plus the evals it starts (labeling, recipe.evals). See cost_breakdown. */
  estimatedCostUsd: number;
  /** Estimated wall-clock seconds on one H100 80 GB including setup, training, evaluations and export. Excludes queueing and labeling. Zero means no estimate is available, including for local workspaces. */
  estimatedDurationS: number;
  /** GPU memory (GB) this run needs: the base's min_gpu_memory_gb plus a teacher loaded beside it. Null when the base's requirement is unknown. */
  minGpuMemoryGb: number | null;
  /** The base model's price, USD per million tokens. Zero for the local workspace. */
  pricePerMillionTokens: number;
  /** The share of tokens that are trained on (the loss mask), the rest being prompt context. */
  trainedTokenFraction: number;
  /** The labeling eval that runs before training (billed as an eval, included in estimated_cost_usd): router runs with a Judge/validator rubric replay prompts against the candidates; off-policy distill runs have the teacher answer each prompt. */
  labeling: {
    estimatedModelCalls: number;
    estimatedJudgeCalls: number;
    estimatedCostUsd: number;
  } | null;
  /** On-policy distill runs: the teacher's scoring tokens at the teacher's price (included in estimated_tokens as student-price tokens, and in estimated_cost_usd). */
  teacher: {
    model: string;
    pricePerMillionTokens: number;
    estimatedTokens: number;
    estimatedCostUsd: number;
  } | null;
  costBreakdown: PlanCostBreakdown;
  /** Pre-flight router data health summary (populated for router recipes; null otherwise). */
  routerSummary?: RouterPlanSummary | null | undefined;
  warnings: Array<string>;
}

export interface PoolingSpec {
  kind: "mean" | "cls" | "last_token";
}

export interface PostEvalOutputsRequest {
  outputs: Array<ClientEvalOutputInput>;
}

export interface PostEvalOutputsResponse {
  accepted: number;
  generated: number;
}

export interface PostEvalScoresRequest {
  scores: Array<{
    outputId: string;
    scorer: string;
    score: number;
  }>;
}

export interface PostEvalScoresResponse {
  accepted: number;
  status: EvalStatus;
  pendingLocalScores: number;
}

/** `scale * sum(w * -min(r * A, clip(r, 1 - clip_low, 1 + clip_high) * A))` with `r = exp(logprob - sampling_logprob)`: PPO's clipped surrogate. Reads `weights`, `sampling_logprobs` and `advantages`. */
export interface PpoLoss {
  type: "ppo";
  /** Default `1 / sum(weights)` of this call. */
  scale?: number | undefined;
  clipLow?: number | undefined;
  clipHigh?: number | undefined;
}

export interface Project {
  id: string;
  name: string;
}

export interface ProjectList {
  /** The requested slug when Grad applied the name filter. */
  matchedName?: string | undefined;
  projects: Array<Project>;
}

export interface PromoteCheckpointRequest {
  name?: string | undefined;
}

export interface PromoteModelVersion {
  /** The version's name or id. */
  versionId: string;
}

export interface PublishModelVersion {
  /** The grad artifact to publish: `name@version`. */
  artifact: string;
  /** Version name. Defaults to the artifact's. */
  name?: string | undefined;
}

/** Format of the staged upload (`jsonl` or `jsonl.gz`); only valid with `upload_id`. Defaults to auto-detection via gzip magic bytes. */
export type PushDatasetFormat = "jsonl" | "jsonl.gz";

export const PushDatasetFormatValues = ["jsonl", "jsonl.gz"] as const;

export interface PushDatasetRequest {
  /** Records to append inline; together they become the next dataset version. Mutually exclusive with `upload_id`. */
  records?: Array<DatasetRecord> | undefined;
  /** Staged JSONL or gzipped JSONL uploaded via `POST /v1/uploads` (`purpose: "dataset_import"`). Commits all records atomically as one dataset version. Mutually exclusive with `records`. For the configured Cloud encryption canary, send inline `records` instead. Committing an `upload_id` returns HTTP 422 even if staging succeeded. */
  uploadId?: string | undefined;
  format?: PushDatasetFormat | undefined;
  /** Keys merged into the dataset's metadata. A custom rubric must be a nonempty list of valid evaluation rubric items. */
  metadata?: Record<string, unknown> | undefined;
}

/** Reasoning effort level for chat templates that support it (e.g. `qwen3.8@1`: `low`, `medium`, `xhigh`; template default when omitted). */
export type ReasoningEffort = "low" | "medium" | "xhigh";

export const ReasoningEffortValues = ["low", "medium", "xhigh"] as const;

export interface RecipeEval {
  dataset: string;
  /** Dataset version (default: the current one, pinned at plan time). */
  version?: number | undefined;
  /** Judges, regexes and validators (default: the dataset's own rubric, such as a benchmark's answer check). Code scorers can't run during training. */
  rubric?: Array<EvalRubricItem> | undefined;
  /** Evaluate the first N tasks at each checkpoint. */
  limit?: number | undefined;
  /** Name of this eval in the report (default: the dataset name). */
  name?: string | undefined;
}

export type RecipeKind = "sft" | "dpo" | "router" | "decision" | "cartridge" | "embedding" | "distill" | "reward" | "grpo" | "rl" | "trainer";

export const RecipeKindValues = ["sft", "dpo", "router", "decision", "cartridge", "embedding", "distill", "reward", "grpo", "rl", "trainer"] as const;

export interface RecipeSpec {
  kind: RecipeKind;
  model?: string | undefined;
  /** Controls training randomness such as example order. Defaults to split.seed. Setting it leaves the train/eval split unchanged. */
  seed?: number | undefined;
  adapter?: AdapterSpec | undefined;
  lr?: "auto" | number | undefined;
  lrScale?: number | undefined;
  /** Examples per optimizer step. When omitted, SFT uses the largest multiple of 8 up to 128 that gives at least 100 steps over usable training examples across the requested epochs, or 8 if none does. */
  batchSize?: number | undefined;
  epochs?: number | undefined;
  schedule?: "linear" | "cosine" | "constant" | undefined;
  warmup?: number | undefined;
  /** Which assistant turns are trained (default 'last'; LLM recipes only). */
  trainOn?: "last" | "all_assistant" | undefined;
  /** Thinking mode for chat rendering (default 'auto'; LLM recipes only). */
  thinking?: "auto" | "on" | "off" | undefined;
  /** Whether earlier assistant turns keep their reasoning in the prompt (default false; LLM recipes only). */
  preserveThinking?: boolean | undefined;
  reasoningEffort?: ReasoningEffort | undefined;
  /** Default per_example (LLM recipes only). */
  reduction?: "per_example" | "per_token" | undefined;
  select?: "best" | "last" | undefined;
  checkpointTtlDays?: number | undefined;
  beta?: number | undefined;
  /** RouterRecipe: the candidate models the router chooses between (default: those scored in your records). */
  candidates?: Array<string> | undefined;
  /** RouterRecipe: deprecated alias of candidates (the same list; sending both with different values is a 422). */
  models?: Array<string> | undefined;
  maxQualityDrop?: number | undefined;
  /** RouterRecipe: the [min, max] your router scores use, for example [1, 5] or [1, 10]. Scores must lie in it and are rescaled to [0, 1] as (score - min) / (max - min). Default [0, 1]. */
  scoreRange?: Array<number> | undefined;
  contextText?: string | undefined;
  numTokens?: number | undefined;
  temp?: number | undefined;
  /** CartridgeRecipe and DistillRecipe: the model to learn from. DistillRecipe also takes an artifact (name@version) with rollout off_policy. */
  teacher?: string | undefined;
  rollout?: RolloutSpec | undefined;
  optimizer?: OptimizerSpec | undefined;
  /** Optimizer steps between held-out evaluations; auto = every 25% of the run, at most every 20 steps; each eval step is also a checkpoint. */
  evalEvery?: "auto" | number | undefined;
  loss?: LossSpec | undefined;
  pool?: PoolingSpec | undefined;
  /** EmbeddingRecipe: Matryoshka Representation Learning truncation dimensions (e.g. [64, 128, 256, 512]). */
  matryoshkaDims?: Array<number> | undefined;
  /** EmbeddingRecipe: text prepended to every query before tokenization. */
  queryPrefix?: string | undefined;
  /** EmbeddingRecipe: text prepended to every positive and negative document before tokenization. */
  docPrefix?: string | undefined;
  /** DecisionModelRecipe: the questions to train (at most 64), in SystemOne's shape: `{name: {type: choice|noul|score, instructions?, criteria}}` (choice criteria name the options; score criteria list the ordered levels; noul criteria may describe true and false). Every SDK's `DecisionModelRecipe(schema=...)` sends them from your schema. Records without their own `questions` are asked these, and `expected_output` keys are the question names; answers are checked against them at plan time. */
  questions?: Record<string, {
    type: "choice" | "noul" | "score";
    instructions?: unknown | undefined;
    criteria?: unknown | undefined;
    /** score only: each level's native value in level order, as your schema gives them (a bounded int's [1, 2, 3], ordinal strings). Labels map to levels by value, and the trained model's contract carries them so the SDKs map answers back. */
    levels?: Array<string | number> | undefined;
  }> | undefined;
  /** EmbeddingRecipe: maximum token length per text (capped at the encoder's context window). RouterRecipe: prompt tokens the router reads, keeping the last ones (default 8192). DecisionModelRecipe: maximum tokens of one question's prompt (default 8192); longer records are skipped. */
  maxSeqLen?: number | undefined;
  /** RouterRecipe: a score name on your records (scores[rubric]), or Judge/validator items: the server then replays each prompt against recipe.models and scores the answers in a labeling eval before training. RewardModelRecipe: a score name in [0, 1] on records ending in an assistant turn, trained pointwise next to the chosen/rejected pairs. */
  rubric?: string | Array<EvalRubricItem> | undefined;
  /** RouterRecipe: USD per request for each candidate; overrides metrics.cost_usd on your records. */
  pricing?: Record<string, number> | undefined;
  /** RouterRecipe: the candidate that gets every request the router does not offload (default: the best-scoring candidate). */
  fallback?: string | undefined;
  /** CartridgeRecipe: teacher answer length per prompt during distillation (default 256). */
  maxNewTokens?: number | undefined;
  /** CartridgeRecipe: a reserved token that marks where the cartridge goes (default: the first reserved token that tokenizes atomically). */
  slotToken?: string | undefined;
  /** GRPORecipe: built-in deterministic reward validator (default 'exact_match'; 'math' aliases 'math_equivalence', 'json_valid' aliases 'json'). */
  validator?: "exact_match" | "contains" | "math" | "math_equivalence" | "final_number" | "choice" | "json" | "json_valid" | "json_fenced" | "non_empty" | "regex" | undefined;
  /** GRPORecipe: regular expression pattern used when validator is 'regex'. */
  validatorPattern?: string | undefined;
  /** GRPORecipe: optional system prompt prepended to every prompt before rollout generation. */
  systemPrompt?: string | undefined;
  /** GRPORecipe: completions sampled per prompt in each rollout group (default 8, min 2). */
  groupSize?: number | undefined;
  /** GRPORecipe: maximum generated tokens per sampled completion (default 1024). */
  maxTokens?: number | undefined;
  /** GRPORecipe: rollout sampling temperature in (0, 2] (default 1.0; top_p is fixed at 1.0 for exact importance sampling). */
  temperature?: number | undefined;
  /** GRPORecipe: group advantage estimator: 'group_std' (GRPO, default), 'dr_grpo' (mean-centered without std division), or 'rloo' (leave-one-out). */
  advantage?: "group_std" | "dr_grpo" | "rloo" | undefined;
  /** GRPORecipe: Schulman k3 KL penalty coefficient against initial/base weights (default 0.04; 0 disables KL). */
  klCoef?: number | undefined;
  /** GRPORecipe: lower PPO/GRPO importance-ratio clip epsilon (default 0.2). */
  clipLow?: number | undefined;
  /** GRPORecipe: upper PPO/GRPO importance-ratio clip epsilon (default 0.2; e.g. 0.28 for DAPO Clip-Higher). */
  clipHigh?: number | undefined;
  /** GRPORecipe: skip prompt groups whose rollout rewards have near-zero variance (default true). */
  skipZeroVar?: boolean | undefined;
  /** GRPORecipe: optional maximum number of optimizer steps (caps epochs * steps_per_epoch). */
  maxSteps?: number | undefined;
  /** Extra evals on each checkpoint during training (the eval executor, billed like any eval). Results are in run.checkpoint_evals, the run's checkpoint_eval events and eval_report.checkpoint_evals. */
  evals?: Array<RecipeEval> | undefined;
  /** Self-hosted managed workers export metrics to these trackers. Tracker failures do not fail training. Cloud still validates integration references and warns that export is paused. Metrics remain available in Grad. */
  loggers?: Array<LoggerSpec> | undefined;
}

export interface RegisteredWorker {
  id: string;
  name: string;
  workspaceId: string;
  createdAt: string;
  lastSeenAt?: string | null | undefined;
  /** The training run with an unexpired lease on this registration, when listed. */
  activeRunId?: string | null | undefined;
}

export interface RenderDatasetRequest {
  model?: string | undefined;
  trainOn?: "last" | "all_assistant" | undefined;
  thinking?: "auto" | "on" | "off" | undefined;
  preserveThinking?: boolean | undefined;
  reasoningEffort?: ReasoningEffort | undefined;
  limit?: number | undefined;
}

export interface RenderDatasetResponse {
  dataset: string;
  model: string;
  templateRevision: string;
  /** Token counts (total, trained and per span) are estimates (about 4 characters per token); the trainer tokenizes with the model's pinned tokenizer, and the run's metrics report the exact tokens. */
  tokenCounts: "estimated";
  examples: Array<{
    recordId: string;
    templateRevision: string;
    totalTokens: number;
    trainedTokens: number;
    trainedFraction: number;
    spans: Array<{
      text: string;
      trained: boolean;
      tokens: number;
    }>;
  }>;
}

export interface RenderResult {
  type: "render";
  data: Array<RenderedDatum>;
}

export interface RenderedDatum {
  tokens: Tensor;
  weights: Tensor;
  truncated: boolean;
  media?: Array<MediaItem> | undefined;
}

export interface ResolvedRunConfig {
  /** Version of the automatic defaults. New DPO plans use `auto@5` to exclude blank preference responses and use dimension-aware image estimates. Other new image plans use `auto@4`. Without images, SFT uses `auto@3` and other recipes use `auto@2`. Resumed runs keep their original rule. */
  ruleVersion: string;
  dataset: string;
  /** The pinned dataset version. */
  datasetVersion: number;
  name: string;
  recipeKind: RecipeKind;
  /** The base model trained. */
  model: string;
  /** Explicit training seed. When absent, training uses the resolved split seed. */
  seed?: number | undefined;
  /** The pinned chat template (`qwen3@3`); evals of the run's checkpoints use it too. */
  templateRevision: string;
  adapter: {
    kind: "lora";
    rank?: number | undefined;
    alpha?: number | undefined;
    mergeOnExport?: boolean | undefined;
    /** Also attach LoRA adapters to multimodal-to-language projector/merger linear layers while keeping vision/audio encoder backbones frozen (multimodal models only; default false). */
    trainMultimodalProjector?: boolean | undefined;
  } | {
    kind: "prefix_kv";
    numTokens?: number | undefined;
  } | {
    kind: "frozen_head";
  } | {
    kind: "encoder_full";
  };
  /** The resolved learning rate. */
  lr: number;
  /** Where `lr` came from: the versioned calibration rule with square-root batch scaling or the value you passed. */
  lrSource: string;
  /** Training examples per optimizer step. */
  batchSize: number;
  /** Passes over the training split. */
  epochs: number;
  /** Learning-rate schedule after warmup. */
  schedule: "linear" | "cosine" | "constant";
  /** The fraction of steps spent warming up the learning rate. */
  warmup: number;
  /** Which assistant turns are trained: the last one, or every one. */
  trainOn: "last" | "all_assistant";
  /** Thinking mode the records are rendered with. */
  thinking: "auto" | "on" | "off";
  /** Whether earlier assistant turns keep their reasoning in the prompt. */
  preserveThinking: boolean;
  reasoningEffort?: ReasoningEffort | undefined;
  /** How the loss averages: per example, then across the batch, or per token. */
  reduction: "per_example" | "per_token";
  /** Which checkpoint becomes the artifact: the best by the held-out metric, or the last. */
  select: "best" | "last";
  /** Steps between checkpoints. */
  checkpointEverySteps: number;
  /** Steps between held-out evaluations. */
  evalEverySteps: number;
  optimizer: OptimizerSpec;
  /** Days an intermediate checkpoint is kept; the best and final never expire. */
  checkpointTtlDays: number;
  split: {
    strategy: "by_session" | "by_group" | "random";
    evalFraction: number;
    seed: number;
    trainRecords: number;
    evalRecords: number;
  };
  /** The labeling eval whose answers the run trains on: router runs with a Judge/validator rubric, and off-policy distill runs (the teacher's answers). */
  labelEvalId: string | null;
  /** Continued training: the artifact whose adapter the run starts from (recipe.model was an artifact reference). */
  baseArtifact: BaseArtifact | null;
  /** The recipe's own settings (router candidates, DPO `beta`, a cartridge's context, ...). */
  recipeParams: Record<string, unknown>;
  /** recipe.evals, with the dataset version and rubric pinned. */
  checkpointEvals?: Array<{
    name: string;
    dataset: string;
    datasetVersion: number;
    rubric: Array<EvalRubricItem>;
    limit: number | null;
  }> | undefined;
  loggers?: Array<LoggerSpec> | undefined;
  /** Effective sequence length cap passed to the trainer worker so truncation matches the planner's catalog context limit. */
  maxSeqLen?: number | undefined;
}

export interface ResumeRunRequest {
  maxCostUsd?: number | undefined;
}

export interface RetrievalMetrics {
  recallAt1: number | null;
  recallAt5: number | null;
  recallAt10: number | null;
  ndcgAt10?: number | null | undefined;
  mrr: number | null;
  [key: string]: unknown;
}

/** DistillRecipe: on_policy (default) samples answers from the student and the trainer scores them with the teacher's top-k logits; off_policy has the teacher answer each prompt once through the inference endpoint and trains the student on those answers. */
export type RolloutSpec = {
  kind: "on_policy";
  /** Length of each student answer; auto (default) sizes it from the assistant turns in your records (256 without any). */
  maxNewTokens?: "auto" | number | undefined;
} | {
  kind: "off_policy";
  maxNewTokens?: number | undefined;
};

export interface RouterCandidateBreakdown {
  routedShare: number | null;
  routedCount: number;
  meanQuality: number | null;
  routedQuality: number | null;
  meanCostUsd: number | null;
  meanPredictedProb: number | null;
  temperature: number;
  ece: number | null;
  [key: string]: unknown;
}

export interface RouterExample {
  /** Each candidate's recorded score (the label); a candidate left out was not scored and was masked. */
  scores: Record<string, number>;
  /** Calibrated predicted success probability per candidate. */
  probabilities: Record<string, number>;
  /** The candidate the router picks at the run's threshold or lambda. */
  pick: string;
  /** The cheapest candidate keeping the fallback's score (null unless every candidate was scored). */
  oracle: string | null;
  /** scores[pick] >= scores[fallback] (null when either is unscored). */
  qualityKept: boolean | null;
  /** The pick costs less than the fallback (null without prices). */
  cheaper: boolean | null;
}

export interface RouterModelSummary {
  records: number;
  groups: number;
  meanScore: number | null;
  missingCostRecords: number;
}

export interface RouterParetoPoint {
  policy?: string | undefined;
  lambda?: number | null | undefined;
  threshold?: number | null | undefined;
  routedQuality: number | null;
  qualityDrop: number | null;
  offloadRate: number | null;
  costSavingsPct: number | null;
  routedShares?: Record<string, number> | undefined;
  [key: string]: unknown;
}

/** Router quality vs. cost on the held-out report fold, against the fallback model. Values are null when no report prompt was scored for every candidate. */
export interface RouterParetoSummary {
  targetMaxDrop: number;
  routedQuality: number | null;
  qualityDrop: number | null;
  /** 95% bootstrap interval [low, high]. */
  qualityDropCi95: Array<number> | null;
  offloadRate: number | null;
  costSavingsPct: number | null;
  ece: number | null;
  threshold: number | null;
  temperature: number;
  [key: string]: unknown;
}

export interface RouterPlanSummary {
  /** True when the plan inspected a bounded sample of the dataset version (counts are scaled to the dataset size). */
  sampled: boolean;
  totalGroups: number;
  completeGroups: number;
  partialGroups: number;
  fallbackModel: string;
  missingFallbackGroups: number;
  missingCostRecords: number;
  allCandidatesPriced: boolean;
  perModel: Record<string, RouterModelSummary>;
  splitCounts: RouterSplitCounts;
  sessionSkew: RouterSessionSkew | null;
  estimatedPromptTokens: RouterPromptTokensSummary;
}

export interface RouterPromptTokensSummary {
  p50: number;
  p95: number;
  max: number;
  estimatedTruncatedGroups: number;
  maxSeqLen: number;
  truncationSide: "left";
  estimationMethod: "chars_div_4";
}

/** What a router run trained and how (run-report contract v1, docs/RUN_REPORTS.md). Written by: router. */
export interface RouterReport {
  version: 1;
  backbone: {
    model: string;
    revision?: string | null | undefined;
    servingRevision?: string | null | undefined;
    layer?: number | null | undefined;
    frozen: boolean;
    maxSeqLen?: number | null | undefined;
    [key: string]: unknown;
  };
  head: {
    kind: string;
    [key: string]: unknown;
  };
  data: {
    records: number;
    prompts: {
      train: number;
      selection: number;
      report: number;
    };
    /** Records dropped by reason: no_prompt, unscored (no usable score), not_a_candidate (scores only for other models). */
    skipped: Record<string, number>;
    /** (prompt, candidate) pairs without a score: masked out of the loss, not failures. */
    maskedPairs: number;
    completeReportPrompts: number;
    [key: string]: unknown;
  };
  training: {
    lrGrid: Array<number>;
    lr: number | null;
    bestEpoch: number | null;
    epochsRun: number;
    maxEpochs?: number | null | undefined;
    patience?: number | null | undefined;
    earlyStopped: boolean;
    curves: Array<{
      lr: number;
      epochs: Array<{
        epoch: number;
        trainLoss: number | null;
        selectionLoss: number | null;
      }>;
    }>;
    [key: string]: unknown;
  };
  calibration: {
    /** Reliability bins on the report fold: equal-width bins of predicted probability, with the mean observed outcome in each. */
    all: Array<{
      lo: number;
      hi: number;
      count: number;
      meanPredicted: number | null;
      meanObserved: number | null;
    }>;
    candidates: Record<string, Array<{
      lo: number;
      hi: number;
      count: number;
      meanPredicted: number | null;
      meanObserved: number | null;
    }>>;
  } | null;
  [key: string]: unknown;
}

export interface RouterSessionSkew {
  uniqueSessions: number;
  topSessionShare: number;
  maxSessionRecords: number;
}

export interface RouterSplitCounts {
  trainGroups: number;
  selectionGroups: number;
  heldoutGroups: number;
}

export interface Run {
  /** True for runs queued in the SQLite workspace. Workspace IDs alone do not identify the execution environment. */
  localWorkspace?: boolean | undefined;
  /** Execution origin. Local for a device reporting progress. */
  compute?: string | undefined;
  /** The device has been asked to cancel and has not confirmed yet. */
  cancelRequested?: boolean | undefined;
  /** Digest of the local input snapshot, when reported. */
  datasetSha256?: string | undefined;
  /** Project containing this run in its workspace. */
  projectId?: string | undefined;
  /** Run id (`run_` and 24 hex characters). */
  id: string;
  workspaceId: string;
  /** Run name; its artifact is released as `name@version`. */
  name: string;
  /** Id of the dataset trained on. */
  datasetId: string;
  /** Name of the dataset trained on. */
  datasetName: string;
  /** The dataset version the run pinned when it was created. */
  datasetVersion: number;
  recipeKind: RecipeKind;
  status: RunStatus;
  resolvedConfig: ResolvedRunConfig;
  /** Hard spend cap in USD (null: none). The run is never billed past it. */
  maxCostUsd: number | null;
  /** USD per million tokens processed, fixed when the run was created. Zero for the local workspace. */
  pricePerMillionTokens: number;
  /** Training tokens processed so far, over every attempt. */
  tokensProcessed: number;
  /** Cost of the tokens processed so far, in USD. It counts the whole step that crossed max_cost_usd; billing stops at the cap. */
  costUsd: number;
  /** Last optimizer step reported. */
  currentStep: number;
  /** Planned optimizer steps. */
  totalSteps: number;
  /** Attempts started so far (every start on a worker counts, including ones whose GPU was reclaimed). */
  attempt: number;
  /** The run fails once this many attempts end without a result (lost worker, worker error, OOM). Attempts whose GPU was reclaimed don't count toward it. */
  maxAttempts: number;
  /** What the run is doing now; null once it has finished (finished_at is set). A cancelled run whose worker hasn't stopped yet reads stopping. The run's events keep every phase it went through. */
  phase: ("queued" | "waiting_for_compute" | "starting" | "loading_model" | "training" | "evaluating" | "checkpointing" | "uploading" | "completing" | "stopping") | null;
  /** When the run entered its phase; null with phase. */
  phaseSince: string | null;
  lastInterruption: RunInterruption | null;
  /** While queued: workers of this kind holding a lease (all busy). Null otherwise. */
  workersOnline: number | null;
  /** While queued: true when workers scale from zero (KEDA), so a worker is starting. Null otherwise. */
  autoscaling: boolean | null;
  /** While queued for a worker: about how many runs start before this one. Claims are fair across workspaces (the workspace with the fewest running runs goes next), so this counts other workspaces' runs too. Approximate; null otherwise. */
  queuePosition: number | null;
  /** While queued for a worker: why it waits, ready to show: "Queued behind 3 runs", "Queued: workspace concurrency limit (8 running)" (the workspace runs as many as it may at once), or "Waiting for a GPU with ≥46 GB; online workers have 24 GB". Also explains a hold for secure checkpoint delivery. Null when it is next in line, and once it is claimed. */
  queueMessage: string | null;
  /** GPU memory (GB) the run needs (its plan's min_gpu_memory_gb): only workers with at least this much claim it. Null when unknown. */
  minGpuMemoryGb: number | null;
  latestMetric: MetricPoint | null;
  evalReport: EvalReport | null;
  /** recipe.evals results, one per finished eval: a checkpoint (step) on a dataset. */
  checkpointEvals: Array<CheckpointEvalResult>;
  /** The released artifact (`name@version`). Null until publication succeeds. */
  artifactId: string | null;
  /** Why the run failed or stopped. On a completed device or registered run this can report a later model publication failure. Null otherwise. */
  error: string | null;
  /** When the run was created. */
  createdAt: string;
  /** When the run last changed. */
  updatedAt: string;
  /** When the run reached a final status; null while it is queued or running. */
  finishedAt: string | null;
  /** Only on the response that created the run (POST /v1/runs): the plan's warnings, such as another queued or running run with the same name. They're also the run's first warning events. */
  warnings?: Array<string> | undefined;
  /** Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise. */
  consoleUrl?: string | null | undefined;
}

export interface RunCounts {
  total: number;
  /** Runs per status (0 when none). */
  byStatus: {
    queued: number;
    running: number;
    completed: number;
    failed: number;
    cancelled: number;
    stoppedBudget: number;
    stoppedBalance: number;
  };
}

/** One event of a run's lifecycle, discriminated by `type`. `completed` is always last. */
export type RunEvent = PhaseEvent | MetricEvent | CheckpointEvent | AttemptEvent | WarningEvent | LogEvent | CompletedEvent;

export interface RunEventsPage {
  runId: string;
  status: RunStatus;
  data: Array<RunEvent>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
  /** Cursor after the newest event returned so far; pass it back as `cursor` to poll for later events. */
  tailCursor: string;
}

/** One held-out example with the trained model's prediction (router, decision and embedding runs), bounded in size: long messages are shortened. */
export interface RunExample {
  id: string;
  recordId: string | null;
  sessionId?: string | null | undefined;
  fold: "report" | "selection";
  messages: Array<ExampleMessage>;
  /** Messages were dropped or shortened to fit the bounds. */
  truncated?: boolean | undefined;
  embedding?: EmbeddingExample | undefined;
  router?: RouterExample | null | undefined;
  decision?: DecisionExample | null | undefined;
}

export interface RunExamplesPage {
  runId: string;
  /** Whether the run recorded examples: false for other recipes, unfinished runs and runs from before examples existed. */
  available: boolean;
  /** Examples matching the filters (all pages). */
  total: number;
  data: Array<RunExample>;
  /** Pass back as `cursor` for the next page; null on the last page (every list endpoint). */
  nextCursor: string | null;
}

export interface RunInterruption {
  attempt: number;
  reason: InterruptionReason;
  step: number;
  resumeStep: number | null;
  at: string;
  message: string;
}

/** Where a run is in its lifecycle. queued, waiting_for_compute (queued for longer than the server's threshold with no worker claiming it), starting (a worker claimed it) and stopping (cancelled while a worker holds it: the run ends once the worker stops, or once its lease expires if the worker is gone) come from the server; the worker reports the rest. training, evaluating and checkpointing repeat. */
export type RunPhase = "queued" | "waiting_for_compute" | "starting" | "loading_model" | "training" | "evaluating" | "checkpointing" | "uploading" | "completing" | "stopping";

export const RunPhaseValues = ["queued", "waiting_for_compute", "starting", "loading_model", "training", "evaluating", "checkpointing", "uploading", "completing", "stopping"] as const;

export interface RunProject {
  project: string;
}

/** stopped_budget: the run reached its max_cost_usd (resume with a higher cap). stopped_balance: the workspace ran out of balance on Cloud (top up, then resume; the cap is unchanged). Both keep their checkpoints. */
export type RunStatus = "queued" | "running" | "completed" | "failed" | "cancelled" | "stopped_budget" | "stopped_balance";

export const RunStatusValues = ["queued", "running", "completed", "failed", "cancelled", "stopped_budget", "stopped_balance"] as const;

/** The next turn of a multi-turn rollout: `tokens` is the trajectory so far (prompt and sampled tokens, ending with the last sampled turn's end-of-turn token), `messages` the whole conversation ending with the environment's new messages. The worker renders the conversation with the pinned template; when it starts with `decode(tokens)` the prompt is `tokens` plus the rendered rest (sampled tokens are never re-tokenized), else the template rewrote history and the prompt is a fresh render (`reset: true`). Inkling compares complete assistant turns, ignoring display names filtered from the response. A prefix ending inside an edited turn resets even if its text matches. Later complete turns can follow the matched history. `max_tokens` is clamped to what fits `max_seq_len`; no room at all is `finish_reason: context_full` with no tokens. */
export interface SampleContinuation {
  tokens: Tensor;
  messages: Array<ChatMessage>;
  tools?: Array<Record<string, unknown>> | undefined;
  thinking?: "auto" | "on" | "off" | undefined;
  /** Keep earlier turns' reasoning in the render, so a new user turn doesn't rewrite history (no reset) on templates that drop it. */
  preserveThinking?: boolean | undefined;
  reasoningEffort?: ReasoningEffort | undefined;
}

/** Prompt tokens, a chat rendered with the generation header, or the `continue` of a multi-turn rollout (the result's `prompt_tokens` are what to train on). */
export type SamplePrompt = {
  tokens: Tensor;
  media?: Array<MediaItem> | undefined;
} | {
  messages: Array<ChatMessage>;
  tools?: Array<Record<string, unknown>> | undefined;
  thinking?: "auto" | "on" | "off" | undefined;
  reasoningEffort?: ReasoningEffort | undefined;
} | {
  continue: SampleContinuation;
};

export interface SampleRequest {
  /** This op's place in the trainer's order: the trainer's `next_seq`, then one more per op. A resend of the same seq and body returns the op it created; any other seq is 409 `seq_conflict`. */
  seq: number;
  prompts: Array<SamplePrompt>;
  numSamples?: number | undefined;
  maxTokens: number;
  temperature?: number | undefined;
  topP?: number | undefined;
  /** Keep only the top K tokens before sampling (omitted or null: disabled). */
  topK?: number | null | undefined;
  /** Number of highest-probability `(token_id, logprob)` pairs to return per generated token from the processed distribution (default 0: omitted). */
  topLogprobs?: number | undefined;
  /** Return per-prompt-token logprobs under the active weights (`float32` length `len(prompt_tokens)`, index 0 is `0.0`; default false). */
  promptLogprobs?: boolean | undefined;
  /** Stop strings and token ids; they replace the base's stop tokens (the trainer's `stop_token_ids`). `[]`: run to `max_tokens`. A stop token is kept in `tokens`. */
  stop?: Array<string | number> | undefined;
  /** Reproducible sampling for the same request. On a snapshot, a seeded op runs alone (not batched with others). */
  seed?: number | undefined;
  /** Emit incremental token deltas to `GET /v1/trainers/{id}/ops/{op_id}/stream` (SSE) while generating. Streaming snapshot samples run alone (never coalesced) for minimal time-to-first-token. */
  stream?: boolean | undefined;
  /** Weights to sample with (default `"current"`). `"base"` disables the LoRA; `"initial"` uses the starting adapter; `"checkpoint:<id>"` or `"artifact:<id>"` hot-swaps a compatible PEFT LoRA adapter on a `mode: "sample"` session. */
  weights?: string | undefined;
}

/** Per prompt: `prompt_tokens` (int32; a chat prompt as rendered with its generation header, a `continue` as `tokens` plus the rendered rest), optional `prompt_logprobs` (float32, length `len(prompt_tokens)`, index 0 is `0.0`, present when `prompt_logprobs: true`), and its samples. Train on `prompt_tokens + tokens`, never on re-rendered messages. */
export interface SampleResult {
  type: "sample";
  results: Array<{
    promptTokens: Tensor;
    promptLogprobs?: Tensor | undefined;
    /** A `continue` whose template rewrote history: `prompt_tokens` are a fresh render, not `tokens` plus a delta (the trajectory starts a new segment). False for other prompts. */
    reset: boolean;
    samples: Array<TrainerSample>;
  }>;
}

/** The sample parsed with the base's template (reasoning and OpenAI-style tool calls, `arguments` a JSON string), from its tokens decoded with special tokens kept. Unparseable markup stays in `content` and `parsed` is false. */
export interface SampledAssistantMessage {
  role: "assistant";
  content: string;
  reasoningContent?: string | undefined;
  toolCalls?: Array<{
    id: string;
    type: "function";
    function: {
      name: string;
      arguments: string;
    };
  }> | undefined;
  [key: string]: unknown;
}

export interface SaveStateRequest {
  /** This op's place in the trainer's order: the trainer's `next_seq`, then one more per op. A resend of the same seq and body returns the op it created; any other seq is 409 `seq_conflict`. */
  seq: number;
  name?: string | undefined;
  /** Optional TTL in seconds (300 to 7776000). Omitted or null keeps this checkpoint permanent. */
  ttlS?: number | null | undefined;
  /** Optional user metadata JSON object (at most 16 KiB serialized UTF-8) stored on the checkpoint. */
  metadata?: Record<string, unknown> | undefined;
}

export interface SaveStateResult {
  type: "save_state";
  checkpoint: {
    id: string;
    step: number;
    name?: string | null | undefined;
    expiresAt?: string | null | undefined;
    metadata?: Record<string, unknown> | undefined;
  };
}

export interface ScoreDatasetRequest {
  rubric: Array<EvalRubricItem>;
  /** Dataset version to score (default: the current version). */
  version?: number | undefined;
  /** Name of the scoring job (default `<dataset>-score`). */
  name?: string | undefined;
  limit?: number | undefined;
}

/** Simple Preference Optimization over paired chosen/rejected datums (`[chosen_0, rejected_0, ...]`). Uses length-normalized average log-probs `avg_lp = sum(w * lp) / sum(w)` with per-pair loss `-log_sigmoid(beta * (avg_lp_chosen - avg_lp_rejected) - gamma)`. Reads `weights` (or chat datums). */
export interface SimpoLoss {
  type: "simpo";
  /** Default `1 / num_pairs` of this call. */
  scale?: number | undefined;
  beta?: number | undefined;
  gamma?: number | undefined;
}

export interface Snapshot {
  trainerId: string;
  /** The snapshot op's seq: its id within the trainer. */
  seq: number;
  /** The optimizer step it froze (null while pending). */
  step: number | null;
  status: SnapshotStatus;
  createdAt: string;
  lastSampleAt: string | null;
  releasedAt: string | null;
}

/** Freeze the adapter as it is after the ops before this one: a snapshot to sample from (`/snapshots/{seq}/sample`) while training goes on. */
export interface SnapshotRequest {
  /** This op's place in the trainer's order: the trainer's `next_seq`, then one more per op. A resend of the same seq and body returns the op it created; any other seq is 409 `seq_conflict`. */
  seq: number;
}

export interface SnapshotResult {
  type: "snapshot";
  snapshot: {
    seq: number;
    step: number;
  };
}

export interface SnapshotSampleRequest {
  prompts: Array<SamplePrompt>;
  numSamples?: number | undefined;
  maxTokens: number;
  temperature?: number | undefined;
  topP?: number | undefined;
  /** Keep only the top K tokens before sampling (omitted or null: disabled). */
  topK?: number | null | undefined;
  /** Number of highest-probability `(token_id, logprob)` pairs to return per generated token from the processed distribution (default 0: omitted). */
  topLogprobs?: number | undefined;
  /** Return per-prompt-token logprobs under the active weights (`float32` length `len(prompt_tokens)`, index 0 is `0.0`; default false). */
  promptLogprobs?: boolean | undefined;
  /** Stop strings and token ids; they replace the base's stop tokens (the trainer's `stop_token_ids`). `[]`: run to `max_tokens`. A stop token is kept in `tokens`. */
  stop?: Array<string | number> | undefined;
  /** Reproducible sampling for the same request. On a snapshot, a seeded op runs alone (not batched with others). */
  seed?: number | undefined;
  /** Emit incremental token deltas to `GET /v1/trainers/{id}/ops/{op_id}/stream` (SSE) while generating. Streaming snapshot samples run alone (never coalesced) for minimal time-to-first-token. */
  stream?: boolean | undefined;
  /** Makes the POST idempotent: a resend with the same key and body returns the op it created (200); the same key with another body is `409 request_key_conflict`. */
  requestKey: string;
  /** A sample still queued this long after its POST fails `deadline_exceeded`, unrun and unbilled (a crashed client's turns don't run). */
  deadlineS?: number | undefined;
}

/** pending: its op has not run yet (samples queue and run once it has); live: frozen weights on the worker; released: gone (its queued samples failed `snapshot_released`). */
export type SnapshotStatus = "pending" | "live" | "released";

export const SnapshotStatusValues = ["pending", "live", "released"] as const;

/** An observability provider synced into one dataset. A source feeds exactly one dataset; a dataset can have several sources. Deleting the dataset deletes its sources; removing a source keeps the dataset. */
export interface Source {
  /** Source id (`src_` and 24 hex characters). */
  id: string;
  workspaceId: string;
  /** The dataset the source syncs into (one per source). */
  dataset: string;
  provider: {
    kind: "langfuse" | "langsmith" | "braintrust" | "posthog" | "gradiated";
    /** The integration it reads through (null for 'gradiated'). */
    integration: string | null;
    project: string | null;
    /** The effective filters: validated, with single values as lists. */
    filters: Record<string, unknown>;
  };
  /** Five-field UTC cron; null when the source syncs only on request. */
  schedule: string | null;
  /** The share of traces synced (1: all). */
  sampleRate: number;
  /** At most this many new traces per sync; null for no cap. */
  maxRecordsPerSync: number | null;
  /** At most this many new traces per UTC day; null for no cap. */
  maxRecordsPerDay: number | null;
  /** New traces synced so far this UTC day (what max_records_per_day counts). */
  recordsToday: number;
  /** Legacy scheduled-worker publish interval in seconds. Current workers publish their changes on every sync. */
  versionInterval: number;
  /** Records scheduled syncs fetched that wait for the next dataset version. */
  pendingRecords: number;
  /** When the schedule fires next (null without a schedule or while paused). After a failed sync the schedule backs off: twice its interval per consecutive failure, at most an hour. */
  nextSyncAt: string | null;
  /** `paused` after 10 consecutive failed syncs: the schedule stops firing. A manual sync, or rotating its integration's credentials, resumes it. */
  status: "active" | "paused";
  /** Why the source is paused (null while active). */
  pausedReason: string | null;
  /** The error of the last failed sync (provider keys redacted); cleared by a successful sync. */
  lastError: string | null;
  /** When the last sync failed; null if none has. */
  lastErrorAt: string | null;
  /** Failed syncs since the last successful one. */
  consecutiveFailures: number;
  /** A full sync was requested while another sync ran; it is queued as soon as that one ends. */
  pendingFull: boolean;
  /** When the last successful sync finished. */
  lastSyncedAt: string | null;
  /** How far back incremental syncs periodically reread time-ordered streams. Zero for providers with change cursors. */
  reconciliationSeconds?: number | undefined;
  /** The most recent sync, running or finished. */
  lastSync: SourceSync | null;
  createdAt: string;
  updatedAt: string;
}

/** Import a completed Langfuse blob export. Stage its JSON manifest and data files through POST /v1/uploads with purpose dataset_import. Repeat the same manifest to continue a bounded batch. */
export interface SourceManifest {
  /** The original Langfuse manifest object key. */
  key: string;
  uploadId: string;
  /** Staged uploads of the manifest's nonempty enriched observation and score files, matched by exact object key. */
  files: Array<SourceManifestFile>;
}

export interface SourceManifestFile {
  key: string;
  uploadId: string;
}

export interface SourceProvider {
  /** One of langfuse, langsmith, braintrust, posthog, gradiated; anything else is 422 source_provider_unsupported. Optional with `integration` (the integration's provider); one of the two is required. */
  kind?: string | undefined;
  /** Name of the integration to read through (its host and credentials). Optional when the workspace has exactly one integration of this provider; with several, 422 integration_ambiguous lists them. Not used by 'gradiated'. */
  integration?: string | undefined;
  /** The provider project to read. Required for braintrust (project id or name) and posthog (numeric project id); optional elsewhere (LangSmith project). */
  project?: string | null | undefined;
  /** Which traces to sync; a trace must match every key. Values are a string or a list (any of which matches) unless noted: `tags` (list: every tag), `environment`, `model`, `version`, `release`, `name` (trace name or route), `user_id`, `session_id`, `metadata` (`{key: value}`, each equal), `from`/`to` (ISO 8601: the trace started in [from, to)), `has_feedback` (true: a score or a correction) and `min_score` (a number every score must reach, or `{name: number}`). Score filters are judged on the merged dataset, so feedback that arrives later still counts. LangSmith also takes `filter` (a LangSmith filter expression, AND-ed); gradiated takes `models`, `tasks` and `versions`. Any other key is 422 source_filter_unsupported. The response holds the effective filters (single values as lists). */
  filters?: Record<string, unknown> | undefined;
}

export interface SourceSync {
  importId: string;
  status: "queued" | "running" | "completed" | "failed";
  full: boolean;
  datasetVersion: number | null;
  error: string | null;
  createdAt: string;
  finishedAt: string | null;
  sync?: SourceSyncStats | undefined;
}

export interface SourceSyncInvocation {
  disposition: "queued" | "active" | "reused";
  retryAfterSeconds: number | null;
}

export interface SourceSyncStats {
  fetchedTraces: number;
  fetchedScores: number;
  newRows: number;
  updatedRows: number;
  filteredRows: number;
  deferredRows: number;
  sampledOutRows: number;
  cappedRows: number;
  errorCount: number;
  from: string | null;
  to: string | null;
  reconciledFrom: string | null;
  hasMore: boolean;
}

export interface SplitSpec {
  strategy?: "by_session" | "by_group" | "random" | undefined;
  evalFraction?: number | undefined;
  seed?: number | undefined;
}

/** `scale * sum(w * (-min(r * A, clip(r, 1 - clip_low, 1 + clip_high) * A) + kl_coef * k3))` with asymmetric clipping (default `clip_low=0.2`, `clip_high=0.28`) and optional non-negative Schulman k3 KL penalty. Reads `weights`, `sampling_logprobs` and `advantages`. */
export interface StableReinforceLoss {
  type: "stable_reinforce";
  /** Default `1 / sum(weights)` of this call. */
  scale?: number | undefined;
  clipLow?: number | undefined;
  clipHigh?: number | undefined;
  klCoef?: number | undefined;
}

export interface SyncSourceRequest {
  /** Rescan the entire provider history using the same merge rules, applying the source's current filters and sample rate to every record it rereads. A record that no longer matches is hidden in the new version; a missing provider object does not remove a dataset record. */
  full?: boolean | undefined;
  /** Repair events with provider query timestamps at or after this time. Requires to; does not move the forward checkpoint. */
  from?: string | undefined;
  /** Exclusive end of a repair range. Requires from. */
  to?: string | undefined;
  /** Remap raw provider objects stored in the dataset without fetching them from the provider. */
  replay?: boolean | undefined;
  manifest?: SourceManifest | undefined;
}

/** A 1-D array: `dtype` (int32 or float32, little-endian) and its bytes in standard base64. The SDKs take and return numpy/torch arrays (Python) or typed arrays. */
export interface Tensor {
  dtype: "int32" | "float32";
  b64: string;
}

export interface TopLogprob {
  tokenId: number;
  logprob: number;
}

export interface TrainableModel {
  id: string;
  hfRepo: string | null;
  family: "llm" | "encoder";
  /** Input modalities the model accepts (`text`, `image`, `audio`). */
  modalities: Array<Modality>;
  adapters: Array<"lora" | "prefix_kv" | "frozen_head" | "encoder_full">;
  recipes: Array<RecipeKind>;
  defaultFor: Array<RecipeKind>;
  pricePerMillionTokensUsd: number;
  maxContextTokens: number;
  templateRevision: string;
  calibratedLrs: Record<string, number>;
  /** GPU memory (GB) training this base needs at the recipe defaults, measured on an H100 80 GB. v0 trains on one GPU, and runs.plan refuses (422 model_exceeds_gpu_memory) a run that needs more than 80 GB. Null when unknown. */
  minGpuMemoryGb: number | null;
  /** Encoder models only: native pooling mode used when recipe.pool is omitted ('cls' for BGE, 'mean' for mean-pooled encoders, 'last_token' for causal-architecture encoders). */
  defaultPooling?: "mean" | "cls" | "last_token" | undefined;
}

export interface Trainer {
  /** Project containing this run in its workspace. */
  projectId?: string | undefined;
  /** `trn_` and 24 hex. */
  id: string;
  name: string;
  /** The base model. */
  model: string;
  /** Input modalities accepted by this trainer's base model (`text`, `image`, `audio`). */
  modalities: Array<Modality>;
  mode: TrainerMode;
  task?: TrainerTask | undefined;
  adapter: {
    kind: "lora" | "encoder_full";
    rank?: number | undefined;
    alpha?: number | undefined;
    trainMultimodalProjector?: boolean | undefined;
    pooling?: string | undefined;
  };
  status: TrainerStatus;
  /** Optimizer steps taken. */
  step: number;
  /** Optional target optimizer step count configured at creation (null if unset). */
  totalSteps?: number | null | undefined;
  /** The `seq` the next op must carry. */
  nextSeq: number;
  /** Train-lane ops (the seq-ordered ones) submitted and not finished yet. */
  pendingOps: number;
  /** `close` was called: the ops already submitted run (with abort, the ones the worker has not taken fail), then it closes. It takes no new op. */
  closing: boolean;
  maxSnapshots: number;
  snapshotTtlS: number;
  /** Configured TTL in seconds for automatic `autosave`/`park` checkpoints (null: server default retention). */
  checkpointTtlS?: number | null | undefined;
  /** Sample-lane ops (snapshot samples) waiting and running. At most 1024 together (`429 sample_queue_full`). */
  sampleQueue: {
    queued: number;
    running: number;
  };
  /** Cumulative worker compute time per lane (`train_s`: train-lane ops, `sample_s`: sample-lane batches) and wall time spent loaded (`ready_s`). The GPU's busy fraction over an interval is the change in `train_s + sample_s` over the change in `ready_s`. */
  utilization: {
    trainS: number;
    sampleS: number;
    readyS: number;
  };
  usage: TrainerUsage;
  maxCostUsd: number;
  /** The worst-case cost of the pending ops. An op is refused (`budget_exceeded`) when spent + reserved + its worst case would pass `max_cost_usd`. */
  reservedCostUsd: number;
  pricePerMillionTokens: number;
  /** Calibrated learning rates for this trainer's base model by objective (`sft`, `rl`, `dpo`, ...); empty when uncalibrated. */
  calibratedLrs: Record<string, number>;
  idleTimeoutS: number;
  /** The longest datum (and sample prompt + max_tokens) it takes. */
  maxSeqLen: number;
  /** The base's tokenizer (Hugging Face repo and revision) for raw-token clients; null until a worker has loaded the trainer once. */
  tokenizer: {
    repo: string | null;
    revision: string | null;
  } | null;
  templateRevision: string | null;
  /** Where `sample` stops by default (end of turn, end of text). */
  stopTokenIds: Array<number> | null;
  /** While queued: why it waits (GPU capacity, the workspace's limit). */
  queueMessage: string | null;
  fromArtifact: string | null;
  fromCheckpoint: string | null;
  /** The latest saved state (a save_state, an autosave, a park or the close): what `from_checkpoint` resumes after a failure. */
  lastCheckpoint: string | null;
  error: string | null;
  createdAt: string;
  closedAt: string | null;
  /** Recent client-logged scalar metrics series, ordered oldest to newest (included on GET /v1/trainers/{id}). */
  loggedMetrics?: Array<TrainerMetricPoint> | undefined;
  /** Web console deep-link when GRAD_CONSOLE_URL is configured; null otherwise. */
  consoleUrl?: string | null | undefined;
}

/** Which weights to update. Language models use LoRA. Encoders update all weights with encoder_full. A trainer from an artifact or checkpoint inherits those settings. */
export interface TrainerAdapter {
  kind?: "lora" | "encoder_full" | undefined;
  /** LoRA rank. Inkling 2 Mini supports ranks up to 32. */
  rank?: number | undefined;
  alpha?: number | undefined;
  /** Also attach LoRA adapters to multimodal-to-language projector/merger linear layers while keeping vision/audio encoder backbones frozen (multimodal models only; default false). */
  trainMultimodalProjector?: boolean | undefined;
}

export interface TrainerEndpointTokenResponse {
  /** Short-lived bearer / x-api-key token scoped strictly to OpenAI/Anthropic sampling on this trainer (and optional snapshot). */
  token: string;
  expiresAt: string;
  trainerId: string;
  snapshotSeq: number | null;
  /** OpenAI-compatible base URL (pass as OPENAI_BASE_URL; SDK appends /chat/completions). */
  openaiBaseUrl: string;
  /** Anthropic-compatible base URL (pass as ANTHROPIC_BASE_URL; SDK appends /v1/messages). */
  anthropicBaseUrl: string;
}

export interface TrainerExportRequest {
  /** This op's place in the trainer's order: the trainer's `next_seq`, then one more per op. A resend of the same seq and body returns the op it created; any other seq is 409 `seq_conflict`. */
  seq: number;
  /** The artifact's name (default: the trainer's). */
  name?: string | undefined;
}

/** A weighted sum over tokens, additive over datums: `scale * sum(w * term)`. */
export type TrainerLoss = InfoNCELoss | CrossEntropyLoss | LinearLoss | ImportanceSamplingLoss | PpoLoss | CispoLoss | DroLoss | StableReinforceLoss | SimpoLoss | OrpoLoss | KtoLoss | NpoLoss | KlAnchorLoss;

/** Token accuracy is only available for language models. Over the tokens or datums the loss reads. The RL fields come with `importance_sampling`, `ppo`, `cispo`, `dro` and `stable_reinforce`; preference and reference diagnostics come with `simpo`, `orpo`, `kto`, `npo` and `kl_anchor`. */
export interface TrainerLossMetrics {
  tokens: number;
  /** Tokens the loss reads (nonzero weight or coefficient). */
  trainedTokens: number;
  tokenAccuracy?: number | undefined;
  truncated?: number | undefined;
  /** RL losses: mean(sampling_logprob - logprob) over the trained tokens (k1; it can cancel to about 0). */
  klSampleTrain?: number | undefined;
  /** RL losses: 0.5 * mean((sampling_logprob - logprob)^2). */
  klSampleTrainV2?: number | undefined;
  /** RL losses: max |sampling_logprob - logprob|. */
  sampleTrainMaxDiff?: number | undefined;
  /** RL losses: mean token-level Shannon entropy (`-sum(p * log p)`) of the current policy over the trained tokens. */
  entropy?: number | undefined;
  ratioMean?: number | undefined;
  ratioMax?: number | undefined;
  /** ppo, cispo, and stable_reinforce: the share of trained tokens whose ratio was clipped. */
  clipFraction?: number | undefined;
  /** simpo and orpo: fraction of preference pairs where chosen has higher length-normalized log-prob than rejected. */
  preferenceAccuracy?: number | undefined;
  /** simpo and orpo: mean reward margin (`beta * (avg_lp_chosen - avg_lp_rejected)`) or log-odds ratio (`log_odds_chosen - log_odds_rejected`). */
  marginMean?: number | undefined;
  /** simpo and kto: mean implicit reward on chosen / desirable sequences. */
  chosenRewardMean?: number | undefined;
  /** simpo and kto: mean implicit reward on rejected / undesirable sequences. */
  rejectedRewardMean?: number | undefined;
  /** orpo and kl_anchor: mean SFT negative log-likelihood component. */
  sftLossMean?: number | undefined;
  /** orpo: mean odds-ratio preference loss component. */
  orLossMean?: number | undefined;
  /** kto, npo and kl_anchor: reference divergence diagnostic (batch `z_ref` for kto, mean log-ratio for npo, mean KL penalty for kl_anchor). */
  klRef?: number | undefined;
  /** kto, npo and kl_anchor: max |logprob - ref_logprob| over trained tokens. */
  refDiffMax?: number | undefined;
}

/** A client-logged scalar metrics snapshot (e.g. `mean_reward`, `mean_turns`, custom RL metrics) at a training step. */
export interface TrainerMetricPoint {
  step: number;
  metrics: Record<string, number>;
  timestamp: string;
}

/** `train` (default): training and supported inference operations; `sample`: inference-only sampling session (no optimizer/gradients, higher vLLM KV-cache headroom, allows sampling any catalog LLM). */
export type TrainerMode = "train" | "sample";

export const TrainerModeValues = ["train", "sample"] as const;

export interface TrainerOp {
  /** `op_` and 24 hex. */
  id: string;
  trainerId: string;
  /** Its place in the train lane; null on the sample lane. */
  seq: number | null;
  lane: TrainerOpLane;
  /** A snapshot sample: the snapshot it samples from. */
  snapshotSeq: number | null;
  /** A snapshot sample's idempotency key. */
  requestKey: string | null;
  type: TrainerOpType;
  status: TrainerOpStatus;
  result?: TrainerOpResult | undefined;
  /** A result over 256 KiB (forward log-probs, samples): a presigned GET of its JSON, valid 15 minutes. Results are kept 24 hours. */
  resultUrl: string | null;
  /** Why it failed: `invalid_datum`, `invalid_continuation`, `trainer_lost` (the worker died; ops after its last saved state are gone), `trainer_closed`, `op_failed`, `result_expired`, `snapshot_released`, `deadline_exceeded`, `result_too_large`. */
  error: TrainerOpError | null;
  usage: TrainerUsage;
  /** Worker compute time (a sample-lane op: its batch's, shared by the ops batched together). `started_at` is when the worker took the op, which may be before it ran (prefetch). */
  computeMs: number | null;
  createdAt: string;
  startedAt: string | null;
  finishedAt: string | null;
}

/** `trainer_lost` also carries `checkpoint_id`, `step` and `last_applied_seq`: what to resume from and how many ops that loses. */
export interface TrainerOpError {
  code: string;
  message: string;
  [key: string]: unknown;
}

/** train: the seq-ordered ops; sample: samples from a snapshot, which take no seq and run between train ops. */
export type TrainerOpLane = "train" | "sample";

export const TrainerOpLaneValues = ["train", "sample"] as const;

/** An op's result once it is done (by `type`); absent while it is pending, and when it is large (then `result_url`). */
export type TrainerOpResult = ForwardBackwardResult | ForwardResult | OptimStepResult | SampleResult | SaveStateResult | ExportResult | RenderResult | SnapshotResult;

export type TrainerOpStatus = "queued" | "running" | "done" | "failed";

export const TrainerOpStatusValues = ["queued", "running", "done", "failed"] as const;

export type TrainerOpType = "forward_backward" | "forward" | "optim_step" | "sample" | "save_state" | "export" | "render" | "snapshot";

export const TrainerOpTypeValues = ["forward_backward", "forward", "optim_step", "sample", "save_state", "export", "render", "snapshot"] as const;

export interface TrainerRenderRequest {
  /** This op's place in the trainer's order: the trainer's `next_seq`, then one more per op. A resend of the same seq and body returns the op it created; any other seq is 409 `seq_conflict`. */
  seq: number;
  data: Array<{
    messages: Array<ChatMessage>;
    tools?: Array<Record<string, unknown>> | undefined;
    /** Which assistant turns get weight 1 (the rest of the chat is context), as in recipes. */
    trainOn?: "last" | "all_assistant" | undefined;
    thinking?: "auto" | "on" | "off" | undefined;
    reasoningEffort?: ReasoningEffort | undefined;
  }>;
}

/** `tokens` (int32): the sampled tokens, a stop token included. `logprobs` (float32, aligned with them): each token's log-prob in the distribution it was sampled from (the logits over `temperature`, truncated by `top_k` and renormalised over the `top_p` nucleus; at `temperature` 0, the plain log-probs), so importance ratios are exact. At temperature 1, top_p 1 and no top_k it is what `forward` scores, close but not bit-equal. */
export interface TrainerSample {
  tokens: Tensor;
  logprobs: Tensor;
  /** Present when `top_logprobs > 0`: for each sampled token, up to K `(token_id, logprob)` pairs ordered highest logprob first. */
  topLogprobs?: Array<Array<TopLogprob>> | undefined;
  text: string;
  /** stop: a stop token or string; length: `max_tokens` (or, on a `continue`, the room left in `max_seq_len`); context_full: a `continue` with no room left, no tokens. */
  finishReason: "stop" | "length" | "context_full";
  message: SampledAssistantMessage;
  /** The reply parsed cleanly (no malformed tool call). False: `message.content` holds the raw text, which an environment gets as text. */
  parsed: boolean;
}

/** One contiguous token segment captured on the trainer's OpenAI/Anthropic sampling endpoint. */
export interface TrainerSessionSegment {
  tokens: Tensor;
  weights: Tensor;
  samplingLogprobs: Tensor;
  turnIds: Tensor;
  media?: Array<MediaItem> | undefined;
}

/** Token-aligned trajectory captured automatically from OpenAI/Anthropic endpoint turns for a trainer session. */
export interface TrainerSessionTrajectory {
  rolloutId: string;
  sessionId: string;
  messages: Array<Record<string, unknown>>;
  tools?: Array<Record<string, unknown>> | null | undefined;
  segments: Array<TrainerSessionSegment>;
  turns: number;
  finishReason: string;
  policy: Record<string, unknown>;
  sampling: Record<string, unknown>;
  usage: {
    promptTokens: number;
    completionTokens: number;
    costUsd: number;
  };
  metrics: Record<string, number>;
}

export interface TrainerSessionsResponse {
  data: Array<TrainerSessionTrajectory>;
}

/** queued (waiting for a GPU), loading (a worker is loading the base and adapter), ready (running ops), parked (idle: its state is saved and no GPU is held; the next op resumes it), closed, failed (see `error`). */
export type TrainerStatus = "queued" | "loading" | "ready" | "parked" | "closed" | "failed";

export const TrainerStatusValues = ["queued", "loading", "ready", "parked", "closed", "failed"] as const;

/** The model operations available in this session, determined by the base model. */
export type TrainerTask = "language" | "embedding";

export const TrainerTaskValues = ["language", "embedding"] as const;

export interface TrainerUsage {
  tokens: number;
  costUsd: number;
  promptTokens?: number | undefined;
  sampledTokens?: number | undefined;
}

export interface TrainingInputRequest {
  /** Digest of the validated UTF-8 JSONL snapshot. */
  sha256: string;
  /** If absent in this workspace, consume the existing staged upload with this digest. */
  commit: boolean;
}

export interface TrainingInputResult {
  uploadRequired: boolean;
  dataset?: Dataset | undefined;
}

export interface TrajectoryInput {
  messages?: Array<ChatMessage> | undefined;
  tools?: Array<Record<string, unknown>> | undefined;
  media?: Array<Record<string, unknown>> | undefined;
  features?: Record<string, unknown> | undefined;
  payload?: unknown | undefined;
  [key: string]: unknown;
}

export interface TrajectoryOutput {
  turns?: Array<ChatMessage> | undefined;
  payload?: unknown | undefined;
  [key: string]: unknown;
}

export interface UpdateCheckpointRequest {
  /** New TTL in seconds (300 to 7776000) from now, or null to make the checkpoint permanent (never expires). */
  ttlS?: number | null | undefined;
  /** Replacement user metadata JSON object (at most 16 KiB serialized UTF-8). */
  metadata?: Record<string, unknown> | undefined;
}

/** Changes the host or rotates credentials; the status returns to `pending`. Credential fields left out keep their value (send only `secret_key` to rotate a Langfuse secret key). Rotating resumes every paused source that uses the integration. */
export interface UpdateIntegrationRequest {
  /** The provider's base URL (https). Defaults to its public host: https://cloud.langfuse.com, https://api.smith.langchain.com, https://api.braintrust.dev, https://us.posthog.com, https://huggingface.co, https://api.wandb.ai. Required for mlflow (the tracking URI). Credentials are only ever sent to this host. Null resets it to the provider's public host. Changing the host of an integration that holds credentials needs every credential again, in this request. */
  host?: string | null | undefined;
  credentials?: IntegrationCredentials | undefined;
}

/** Fields left out keep their value. Changes apply from the next sync. A full rescan merges provider history with the new settings. */
export interface UpdateSourceRequest {
  /** Replaces the source's filters ({} clears them). Which traces to sync; a trace must match every key. Values are a string or a list (any of which matches) unless noted: `tags` (list: every tag), `environment`, `model`, `version`, `release`, `name` (trace name or route), `user_id`, `session_id`, `metadata` (`{key: value}`, each equal), `from`/`to` (ISO 8601: the trace started in [from, to)), `has_feedback` (true: a score or a correction) and `min_score` (a number every score must reach, or `{name: number}`). Score filters are judged on the merged dataset, so feedback that arrives later still counts. LangSmith also takes `filter` (a LangSmith filter expression, AND-ed); gradiated takes `models`, `tasks` and `versions`. Any other key is 422 source_filter_unsupported. The response holds the effective filters (single values as lists). */
  filters?: Record<string, unknown> | undefined;
  /** Five-field cron in UTC (`*\/15 * * * *`); minute resolution, so it fires at most once a minute (a seconds field is rejected). Leave it out to sync only on request. */
  schedule?: string | null | undefined;
  /** The share of traces to sync, chosen by a hash of the trace id: re-syncs keep the same sample, and a trace's feedback follows it. Default 1. */
  sampleRate?: number | undefined;
  /** At most this many new visible records per sync. A capped batch stays at its current checkpoint and can continue on a later sync. Feedback on existing visible records does not count. Null: no cap. */
  maxRecordsPerSync?: number | null | undefined;
  /** At most this many new visible records per UTC day. A capped batch stays at its current checkpoint and can continue on a later sync. Feedback on existing visible records does not count. Null: no cap. */
  maxRecordsPerDay?: number | null | undefined;
  /** Legacy scheduled-worker publish interval in seconds (default 900). Current source workers publish changes together with their checkpoint on every sync. */
  versionInterval?: number | undefined;
}

/** Content-addressed image (<= 5 MiB: PNG, JPEG, WebP) or WAV audio (<= 10 MiB) upload. Also accepts raw binary bodies with Content-Type image/png, image/jpeg, image/webp, or audio/wav. */
export interface UploadMediaRequest {
  kind: MediaKind;
  mime: MediaMime;
  data: string;
}

export interface UploadTicket {
  /** The file's sha256: uploads are content-addressed, so re-uploading the same bytes is harmless. */
  uploadId: string;
  method: "PUT";
  /** Presigned S3 PUT URL; send exactly `headers` (they bind the length and sha256). */
  url: string;
  headers: Record<string, string>;
  expiresAt: string;
}

export interface UsageGroup {
  /** The group: a UTC day or week start (YYYY-MM-DD), a month (YYYY-MM), a model, a recipe or a kind. Null for usage with no recipe (plain evals, scoring). */
  key: string | null;
  costUsd: number;
  tokens: number;
  records: number;
}

export type UsageGroupBy = "day" | "week" | "month" | "model" | "recipe" | "kind";

export const UsageGroupByValues = ["day", "week", "month", "model", "recipe", "kind"] as const;

/** What the tokens paid for: `training` (a run's attempts), `trainer` (a trainer's ops), `eval` (evals, including a run's checkpoint evals), `scoring` (dataset.score), `labeling` (a router run's labeling eval) or `teacher` (an off-policy distill run's teacher answers). */
export type UsageKind = "training" | "trainer" | "eval" | "scoring" | "labeling" | "teacher";

export const UsageKindValues = ["training", "trainer", "eval", "scoring", "labeling", "teacher"] as const;

export interface UsageKindTotal {
  kind: UsageKind;
  costUsd: number;
  tokens: number;
  records: number;
}

export interface UsageRecord {
  /** Usage row id. */
  id: string;
  kind: UsageKind;
  /** The run (kind `training`) or eval this usage belongs to. */
  refId: string;
  /** The run's or eval's name. */
  refName: string | null;
  /** The run the usage was billed for: the run itself, or the run whose labeling, teacher or checkpoint eval it is. */
  runId: string | null;
  /** The attempt the tokens belong to. */
  attempt: number;
  /** The attempt's tokens this row starts after (usage is billed in increments while an attempt runs). */
  tokensFrom: number;
  /** The attempt's tokens this row ends at; `tokens` is the difference from `tokens_from`. */
  tokensThrough: number;
  /** Tokens billed in this row. */
  tokens: number;
  /** Prompt tokens processed by sample ops in this row (0 for non-sample usage). */
  promptTokens?: number | undefined;
  /** Generated/completion tokens produced by sample ops in this row (0 for non-sample usage). */
  sampledTokens?: number | undefined;
  /** The charge, in USD. */
  costUsd: number;
  /** The version of the catalog price the charge was computed with. */
  priceVersion: string;
  /** Who bills this usage: `grad` (training, and evals on a self-hosted server) or `gateway` (on Gradiated Cloud, eval model and judge tokens are billed once by the inference gateway; shown here, not charged twice). */
  billedBy: "grad" | "gateway";
  /** `run-usage:{id}:{attempt}:{tokens_through}` (`eval-usage:` for evals); unique, so an increment is never billed twice. */
  idempotencyKey: string;
  /** When the increment was billed. */
  createdAt: string;
}

export interface UsageRefTotal {
  id: string;
  name: string | null;
  kind: UsageKind;
  costUsd: number;
  tokens: number;
}

export interface UsageSummary {
  /** Start of the period (inclusive). */
  from: string;
  /** End of the period (exclusive). */
  to: string;
  costUsd: number;
  tokens: number;
  /** Generated/completion tokens produced by trainer sample ops in this period. */
  sampledTokens: number;
  records: number;
  /** One entry per kind with usage, costliest first. */
  byKind: Array<UsageKindTotal>;
  /** The costliest runs' training in the period (up to 5). */
  topRuns: Array<UsageRefTotal>;
  /** The costliest evals, scoring, labeling and teacher jobs in the period (up to 5). */
  topEvals: Array<UsageRefTotal>;
  groupBy: UsageGroupBy | null;
  /** With group_by: one entry per group with usage, oldest first for time groups and costliest first otherwise. */
  groups: Array<UsageGroup>;
}

/** Long-poll many ops of either lane: answers with the finished ones among `ids` as soon as there is one (or none after `wait_s`). */
export interface WaitTrainerOpsRequest {
  ids: Array<string>;
  waitS?: number | undefined;
}

export interface WarningEvent {
  type: "warning";
  runId: string;
  /** Position in the run's event sequence (the SSE event id; pass it as Last-Event-ID or `cursor` to resume). `completed` repeats the last stored seq. */
  seq: number;
  attempt: number;
  timestamp: string;
  step: number | null;
  message: string;
}

export interface WhoamiResponse {
  /** This identity can save recovery checkpoints through the device run API. */
  deviceCheckpointUpload?: boolean | undefined;
  /** This identity can save trained LoRA bundles through the device run API. */
  deviceModelUpload?: boolean | undefined;
  /** Opaque binding of the authenticated principal and workspace for reporting device runs. Never a credential. */
  executionIdentity?: string | undefined;
  /** Authenticated workspace id. */
  workspaceId: string;
  /** Workspace display name when available, else null. */
  workspaceName: string | null;
  /** How the request authenticated (e.g. `"api_key"`, `"session"`, `"dev"`, `"worker"`). */
  authKind: string;
  deploymentMode: DeploymentMode;
  /** The web console's runs page for this workspace when GRAD_CONSOLE_URL is configured; null otherwise. `grad ui` opens it on Gradiated Cloud. */
  consoleUrl?: string | null | undefined;
}

export interface WorkerList {
  data: Array<RegisteredWorker>;
}

export interface WorkerRegistration {
  name: string;
  tokenSha256: string;
}
