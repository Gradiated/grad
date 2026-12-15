import type {
  ApiKey,
  CheckpointEvalResult,
  ApiKeyScope,
  Artifact,
  ArtifactProvenance,
  ArtifactFormat,
  ChatMessage,
  Checkpoint,
  Dataset,
  DatasetRecord,
  DatasetVersionSummary,
  EnvironmentFormat,
  EnvironmentTaskMeta,
  EvalBaselineRef,
  EvalEnvConfig,
  EvalGateResult,
  EvalMode,
  EvalModelSummary,
  EvalReport,
  EvalRubricItem,
  EvalStatus,
  EvalTrajectory,
  ImportJob,
  IntegrationProvider,
  IntegrationStatus,
  IntegrationUsage,
  ImportStatus,
  MetricPoint,
  Modality,
  RecipeKind,
  ResolvedRunConfig,
  RunExample,
  RunStatus,
  SourceProviderKind,
  StoredIntegrationProvider,
  StoredSourceProvider,
  UsageGroupBy,
  UsageKind,
  UsageRecord,
  UsageSummary,
  JobKind,
} from "../contracts.js";

export interface PageRequest {
  limit: number;
  cursor?: string | undefined;
}

/** Narrows a list; every field set must match. */
export interface ListFilter {
  status?: readonly string[] | undefined;
  /** A case-insensitive substring of the name, or an exact id. */
  q?: string | undefined;
  /** Imports: the target dataset's name. */
  dataset?: string | undefined;
}

export interface Page<T> {
  data: T[];
  next_cursor: string | null;
}

/**
 * A create request's Idempotency-Key and the hash of its body, stored on the
 * row it creates (unique per workspace, or per dataset for pushes).
 */
export interface IdempotencyInput {
  key: string;
  hash: string;
}

/** The row an Idempotency-Key already created, and the request that did. */
export interface IdempotentHit {
  id: string;
  request_hash: string;
}

// --- API keys ----------------------------------------------------------------

export interface KeyLookupResult {
  id: string;
  workspace_id: string;
  name: string;
  scopes: ApiKeyScope[];
}

export interface ApiKeyRepository {
  create(input: {
    workspaceId: string;
    name: string;
    scopes: ApiKeyScope[];
    idempotency?: IdempotencyInput | undefined;
  }): Promise<{ key: ApiKey; secret: string }>;
  list(workspaceId: string, page: PageRequest): Promise<Page<ApiKey>>;
  get(workspaceId: string, id: string): Promise<ApiKey | null>;
  revoke(workspaceId: string, id: string): Promise<ApiKey | null>;
  findActiveByHash(keyHash: string): Promise<KeyLookupResult | null>;
  findIdempotent(
    workspaceId: string,
    key: string,
  ): Promise<IdempotentHit | null>;
}

// --- Datasets ----------------------------------------------------------------

/** One immutable dataset segment (a grad.dataset/2 Parquet file). */
export interface DatasetPart {
  key: string;
  /**
   * The distinct records it adds to the merged dataset: score updates and a
   * full sync's reset marker add none.
   */
  count: number;
  /** It starts with a reset marker: the version's count restarts here. */
  resets: boolean;
  /** Content hash: sha256 of the part's records as JSONL, in arrival order. */
  sha256: string;
  /** Stored size. */
  bytes: number;
  /** `parquet` (a grad.dataset/2 segment) or `jsonl` (legacy, until converted). */
  format: "parquet" | "jsonl";
  /** Stored rows: records plus score updates. */
  rows: number;
  updates: number;
  /** Over its record rows; ISO timestamps or null. */
  min_ts: string | null;
  max_ts: string | null;
  score_names: string[];
}

/** A legacy gzip JSONL part waiting for its conversion to Parquet. */
export interface LegacyPart {
  dataset_id: string;
  workspace_id: string;
  key: string;
  bytes: number;
  /** Failed conversion attempts so far. */
  failures: number;
}

/** One file of a fold: a base bucket's (time-sorted) or a delta's (id_hash-sorted). */
export interface FoldFile {
  bucket: number;
  ordinal: number;
  key: string;
  rows: number;
  records: number;
  bytes: number;
  min_ts: string | null;
  max_ts: string | null;
}

/** A fold's merged state (docs/DATASET_STORAGE.md): a base or a delta over one. */
export interface DatasetFold {
  id: string;
  kind: "base" | "delta";
  version: number;
  bucket_bits: number;
  rows: number;
  records: number;
  bytes: number;
  files: FoldFile[];
  /** When the fold committed. */
  created_at: string;
}

/** pending until a fold holds it; superseded when a later version was folded first. */
export type VersionState = "pending" | "ready" | "superseded";

/**
 * A pinned version: its state and, once folded, the base and delta readers
 * read. Ingest parts belong to folds only (FoldInput), never to readers.
 */
export interface DatasetVersion {
  dataset_id: string;
  version: number;
  /** Exact or approximate once folded (docs/DATASET_STORAGE.md); its parts' tally while pending. */
  record_count: number;
  state: VersionState;
  base: DatasetFold | null;
  delta: DatasetFold | null;
}

/** What a fold job folds: the latest ready state and the parts after it. */
export interface FoldInput {
  dataset_id: string;
  workspace_id: string;
  /**
   * The version the fold makes ready: the head when it is claimed, or, when
   * the pending parts pass the fold limits, the last whole version within them.
   */
  version: number;
  /** The ready version it builds on (0: none, or a reset since). */
  ready_version: number;
  /** The dataset's head when the input was taken: past `version` while a backlog folds in chunks. */
  head?: number;
  base: DatasetFold | null;
  delta: DatasetFold | null;
  parts: DatasetPart[];
}

export interface DatasetRepository {
  /** Returns null when a dataset with that name already exists. */
  create(input: {
    /** Chosen by the caller when it writes the dataset's parts first. */
    id?: string;
    workspaceId: string;
    name: string;
    metadata: Record<string, unknown>;
    idempotency?: IdempotencyInput | undefined;
  }): Promise<Dataset | null>;
  getOrCreate(input: {
    workspaceId: string;
    name: string;
    metadata: Record<string, unknown>;
  }): Promise<Dataset>;
  get(workspaceId: string, name: string): Promise<Dataset | null>;
  getById(workspaceId: string, id: string): Promise<Dataset | null>;
  list(
    workspaceId: string,
    page: PageRequest,
    filter?: ListFilter,
  ): Promise<Page<Dataset>>;
  findIdempotent(
    workspaceId: string,
    key: string,
  ): Promise<IdempotentHit | null>;
  /**
   * Appends `parts` as the next version (row lock on the dataset, so
   * concurrent appends from several replicas serialize).
   */
  appendVersion(input: {
    datasetId: string;
    parts: DatasetPart[];
    metadata?: Record<string, unknown>;
    idempotency?: IdempotencyInput | undefined;
  }): Promise<Dataset>;
  /**
   * Appends a pushed part as the next version, or returns null (and changes
   * nothing) when the dataset already holds a push with the same content.
   */
  appendPush(input: {
    datasetId: string;
    part: DatasetPart;
    metadata?: Record<string, unknown>;
    idempotency?: IdempotencyInput | undefined;
  }): Promise<Dataset | null>;
  /**
   * Sets the merged record count while `version` is still current; null
   * when a newer version superseded it (its writer settles its own count).
   */
  setRecordCount(
    datasetId: string,
    version: number,
    count: number,
  ): Promise<Dataset | null>;
  /** The push an Idempotency-Key already appended to this dataset. */
  findIdempotentPush(
    datasetId: string,
    key: string,
  ): Promise<IdempotentHit | null>;
  /** A version's state (one row read: what a waiting push polls), null past the head. */
  versionStateOf(
    datasetId: string,
    version: number,
  ): Promise<VersionState | null>;
  /** The latest ready version (0 when none is). */
  latestReady(datasetId: string): Promise<number>;
  /**
   * The input of a fold to the head version, or null when there is nothing
   * to fold (the head is ready) or a part still waits for its conversion.
   */
  foldInput(
    datasetId: string,
    limits?: { maxRows?: number; maxParts?: number; maxChunkRows?: number },
  ): Promise<FoldInput | null>;
  /**
   * Commits a fold: the fold and its files, `version` ready (with its merged
   * count) and the pending versions before it superseded. A base fold keeps
   * the previous base's files of the buckets it didn't rewrite.
   */
  /** Commits a fold; false (a no-op) when its version is no longer pending. */
  commitFold(input: {
    input: FoldInput;
    jobId: string;
    kind: "base" | "delta";
    bucketBits: number;
    files: FoldFile[];
    rewritten: readonly number[];
    rows: number;
    records: number;
  }): Promise<boolean>;
  /**
   * Every ingest part after version `after` (default 0) up to `version`, in
   * order (maintenance, a provider sync's rebase, tests; readers use folds).
   */
  partsOf(
    datasetId: string,
    version: number,
    after?: number,
  ): Promise<DatasetPart[]>;
  /** When the oldest pending version was committed (null when none): the fold backlog's age. */
  oldestPending(): Promise<string | null>;
  /** Datasets with pending versions and no queued or running fold, oldest first. */
  unfolded(limit: number): Promise<
    Array<{
      dataset_id: string;
      workspace_id: string;
      since: string;
    }>
  >;
  /** Legacy JSONL parts to convert (any datasets), fewest failures first, up to `limit`. */
  listLegacyParts(limit: number): Promise<LegacyPart[]>;
  /** Counts a failed conversion of the legacy part `key`. */
  legacyPartFailed(key: string): Promise<void>;
  /** Points every row of a legacy part at its Parquet segment. */
  convertPart(oldKey: string, part: DatasetPart): Promise<void>;
  /** Version 0 is the empty dataset; null past the current version. */
  getVersion(
    datasetId: string,
    version: number,
  ): Promise<DatasetVersion | null>;
  listVersions(
    datasetId: string,
    before: number | null,
    limit: number,
  ): Promise<DatasetVersionSummary[]>;
  /**
   * Stages batch `batch` of an import attempt once: false when (job,
   * attempt, batch) already exists (a worker retry). `part` is null when
   * every record of the batch was dropped.
   */
  stagePart(input: {
    datasetId: string;
    jobId: string;
    attempt: number;
    batch: number;
    part: DatasetPart | null;
    dropped: number;
  }): Promise<boolean>;
  /** An attempt's staged parts (batch order) and the records they dropped. */
  listStaged(
    jobId: string,
    attempt: number,
  ): Promise<{ parts: DatasetPart[]; dropped: number; count: number }>;
  /**
   * Makes an attempt's staged parts the dataset's next version and deletes
   * the staged rows of every other attempt of the job, returning their keys
   * so the caller can delete the objects.
   */
  commitStaged(input: {
    datasetId: string;
    jobId: string;
    attempt: number;
    metadata?: Record<string, unknown>;
    /** Nothing staged: keep the current version instead of an empty new one (source syncs). */
    keepVersionIfEmpty?: boolean;
    /** A source sync: the source's settled parts go first, in the order they settled. */
    sourceId?: string;
    /** A provider sync built its rows against exactly this version. */
    expectedVersion?: number;
  }): Promise<{ dataset: Dataset; orphanKeys: string[]; created: boolean }>;
  /**
   * A source sync whose version waits (version_interval): its attempt's
   * parts become the source's settled parts, unversioned; the other
   * attempts' staged rows go (their keys are returned).
   */
  deferStaged(input: {
    jobId: string;
    attempt: number;
    sourceId: string;
  }): Promise<{ orphanKeys: string[] }>;
  /** Whether the source has settled parts waiting for a version (score-only ones too). */
  hasSettled(sourceId: string): Promise<boolean>;
  /** The source's settled parts as a new version, if it has any (the source is going away). */
  commitSettled(input: {
    datasetId: string;
    sourceId: string;
  }): Promise<Dataset | null>;
  /** Deletes every staged part of a job (it failed); returns their keys. */
  discardStaged(jobId: string): Promise<string[]>;
  /**
   * Deletes a dataset and its parts when unreferenced by runs, evals, sources,
   * or active imports. Returns the deleted part keys (for best-effort storage
   * cleanup) or the blocking reference.
   */
  delete(
    workspaceId: string,
    name: string,
  ): Promise<
    | { status: "deleted"; partKeys: string[] }
    | { status: "not_found" }
    | {
        status: "in_use";
        kind: "run" | "eval" | "source" | "import";
        id: string;
      }
  >;
  /**
   * Deletes an empty (version 0, 0 records) dataset if it has no parts, no
   * referencing runs/evals/sources, and no active imports. Used to avoid
   * leaving zombie v0 datasets behind when an initial import fails.
   */
  deleteIfEmpty(workspaceId: string, datasetId: string): Promise<boolean>;
}

// --- Jobs (the one queue) -----------------------------------------------------

export type { JobKind };
export type JobStatus = RunStatus | EvalStatus | ImportStatus | "parked";

/** The queue columns every job has. */
export interface JobFields<S extends string = JobStatus> {
  id: string;
  workspace_id: string;
  kind: JobKind;
  status: S;
  /** Every claim bumps it: the fencing token, and part of billing keys. */
  attempt: number;
  /** Attempts that ended without a result since creation or the last resume. */
  failed_attempts: number;
  /** Preempted attempts since creation or the last resume (a separate cap). */
  preemptions: number;
  max_attempts: number;
  worker_id: string | null;
  /** The claiming key's identity (`workerKeyOf`), set with worker_id. */
  worker_key: string | null;
  lease_expires_at: string | null;
  lease_seconds: number;
  /** Not claimable until this job finishes (a router run's labeling eval). */
  waiting_on: string | null;
  /** Tokens and cost the open attempt already billed, and when it last did. */
  billed_through: number;
  billed_cost: number;
  billed_at: string | null;
  error: string | null;
  created_at: string;
  updated_at: string;
  finished_at: string | null;
  /** GPU memory (GB) a train job needs; null: any worker may claim it. */
  min_gpu_memory_gb: number | null;
  /** W3C traceparent of the request that created the job (tracing on). */
  traceparent: string | null;
  /** `source`: an import a source sync started. */
  origin: "api" | "source";
}

export type JobRow = JobFields;

export type JobPatch<S extends string = JobStatus> = Partial<
  Omit<
    JobFields<S>,
    | "id"
    | "workspace_id"
    | "kind"
    | "created_at"
    | "billed_through"
    | "billed_cost"
    | "billed_at"
    | "traceparent"
    | "min_gpu_memory_gb"
    | "origin"
  >
>;

export interface JobExpectation<S extends string = JobStatus> {
  /** Only a lease that expired before this instant (the reaper's re-check). */
  leaseExpiredBefore?: string;
  status?: readonly S[];
  workerId?: string | null;
  attempt?: number;
}

interface ClaimInput {
  workerId: string;
  /** The claiming key's identity (`workerKeyOf`), stored on the lease. */
  workerKey: string;
  leaseSeconds: number;
  now: Date;
  kinds: readonly JobKind[];
  /** Restrict train jobs to these recipes. */
  recipes?: readonly RecipeKind[] | undefined;
  /** The worker's GPU memory: train jobs needing more are left queued (null: no filter). */
  gpuMemoryGb?: number | null | undefined;
  /** Running jobs per workspace and kind past which its queued jobs wait (absent: no cap). */
  maxRunning?: QueueCaps | undefined;
  /**
   * What the worker declared (`WORKER_CAPABILITIES`): train, eval and dataset
   * jobs need `dataset_provider_snapshots`, provider syncs
   * `source_merge_sync`, and exports also `export_include_raw`.
   */
  capabilities?: readonly string[] | undefined;
}

/** A per-workspace limit for each job kind. */
export type QueueCaps = Readonly<Record<JobKind, number>>;

/** One workspace's share of a kind's queue (queue position and phase text). */
interface QueueShare {
  workspace_id: string;
  /** Claimable queued jobs (not waiting on another job). */
  queued: number;
  running: number;
  /** created_at of its oldest claimable queued job (null: none queued). */
  oldest: string | null;
}

/** What a queued job's position and phase text are computed from. */
export interface QueueSnapshot {
  shares: QueueShare[];
  /** Per job asked about: claimable queued jobs of its workspace and kind ahead of it. */
  ranks: Record<string, number>;
  /** GPU memory (GB) of each online worker of the kind (null: a CPU or unreporting worker). */
  workerGpus: (number | null)[];
  portableGpusByJob?: Record<string, (number | null)[]>;
  /** How many of those workers said they have no GPU (device "cpu"). */
  cpuWorkers: number;
}

/** What a claiming worker said about itself (grad_workers). */
interface WorkerSighting {
  capabilities?: readonly string[] | undefined;
  recipes?: readonly string[] | undefined;
  id: string;
  kinds: readonly JobKind[];
  device: "cpu" | "gpu" | null;
  gpuMemoryGb: number | null;
  now: Date;
}

export interface JobEvent {
  seq: number;
  attempt: number;
  type: string;
  step: number;
  payload: Record<string, unknown>;
  created_at: string;
}

export interface JobRepository {
  getById(id: string): Promise<JobRow | null>;
  /**
   * 429 queue_limit when `workspaceId` already has `limit` queued jobs. Call
   * it in the transaction that queues one: it holds the workspace's queue
   * lock until that commits.
   */
  assertQueueRoom(
    workspaceId: string,
    kind: JobKind,
    limit: number,
  ): Promise<void>;
  /** Conditional update; null when the expectation does not hold. */
  update(
    id: string,
    patch: JobPatch,
    expect?: JobExpectation,
  ): Promise<JobRow | null>;
  /**
   * Oldest claimable job of `kinds` → running, attempt + 1, lease set
   * (FOR UPDATE SKIP LOCKED, one query for every kind).
   */
  claimNext(input: ClaimInput): Promise<JobRow | null>;
  /**
   * The job `workerId` holds a lease on under the same key, if any (a claim
   * retried after a lost response). Scoped like a claim: its kinds.
   */
  heldBy(input: {
    workerId: string;
    workerKey: string;
    kinds: readonly JobKind[];
  }): Promise<JobRow | null>;
  /** Jobs with an open attempt whose lease expired more than lease/3 ago. */
  listExpiredLeases(now: Date, limit: number): Promise<JobRow[]>;
  /**
   * Advances the open attempt's billed mark from `from` to `through` (CAS on
   * attempt and `from`): true when this caller may write that usage row.
   */
  advanceBilling(input: {
    id: string;
    attempt: number;
    from: number;
    through: number;
    cost: number;
    at: Date;
  }): Promise<boolean>;
  /** Queued jobs waiting on `jobId`. */
  listWaitingOn(jobId: string): Promise<JobRow[]>;
  /** Stores ephemeral live stats an attempt's last heartbeat carried (Redis/memory `WorkerPresence`). */
  recordWorkerStats(
    id: string,
    attempt: number,
    kind: JobKind,
    stats: {
      phase?: string | undefined;
      tokens_per_second?: number | undefined;
      gpu_memory_used_bytes?: number | undefined;
      gpu_utilization?: number | undefined;
    },
    ttlSeconds?: number,
  ): Promise<void>;
  /** Reads the latest ephemeral heartbeat phase for a running attempt, or null. */
  getWorkerPhase(id: string, attempt: number): Promise<string | null>;
  findIdempotent(
    workspaceId: string,
    key: string,
  ): Promise<IdempotentHit | null>;
  /**
   * Appends an event once per (job, attempt, type, key), key defaulting to
   * the step: a replay returns the stored event.
   */
  appendEvent(input: {
    jobId: string;
    attempt: number;
    type: string;
    step: number;
    key?: string | undefined;
    payload: Record<string, unknown>;
  }): Promise<JobEvent>;
  /** Events of these types with seq > afterSeq, ascending. */
  listEvents(
    jobId: string,
    types: string | readonly string[],
    afterSeq: number,
    limit: number,
  ): Promise<JobEvent[]>;
  /**
   * A job's metric curve after `afterSeq`, thinned to about `maxPoints`: the
   * points a later attempt replaced (step <= a later point's step) are left
   * out, then every k-th point is kept, counting back from the newest, with
   * points that carry eval metrics thinned separately so a sparse eval curve
   * survives. Ascending by seq.
   */
  listMetricCurve(
    jobId: string,
    afterSeq: number,
    maxPoints: number,
  ): Promise<JobEvent[]>;
  /**
   * Events of every type after each job's cursor, ascending by seq, at most
   * `limitPerJob` per job (the SSE hub's one query for all its streams).
   */
  listEventsSince(
    cursors: ReadonlyArray<{ jobId: string; afterSeq: number }>,
    limitPerJob: number,
  ): Promise<Array<JobEvent & { job_id: string }>>;
  /** Status and holder of each existing job (missing ids are left out). */
  jobStates(
    ids: readonly string[],
  ): Promise<
    Array<{ id: string; status: JobStatus; worker_id: string | null }>
  >;
  /** Distinct workers holding an unexpired lease on a job of `kind`. */
  countLeasedWorkers(kind: JobKind, now: Date): Promise<number>;
  /**
   * Claimable queued jobs of `kind` whose latest `phase` event is `queued`
   * and older than `before` (nobody claimed them in time), in workspaces
   * below their running cap (the others wait on themselves, not on compute).
   */
  listUnclaimedSince(
    kind: JobKind,
    before: Date,
    limit: number,
    maxRunning?: number,
  ): Promise<JobRow[]>;
  /** Queued jobs whose `waiting_for_compute` phase is written: listUnclaimedSince skips them. */
  markWaiting(ids: readonly string[]): Promise<void>;
  /** Records a claiming worker in ephemeral `WorkerPresence` (Redis/memory). */
  seeWorker(worker: WorkerSighting): Promise<void>;
  /** Refreshes a worker's liveness timestamp on heartbeat. */
  touchWorker(id: string, now: Date): Promise<void>;
  /** The queue of `kind` as the fair claim sees it, plus each of `ids`' rank. */
  queueSnapshot(
    kind: JobKind,
    ids: readonly string[],
    now: Date,
    sftModel?: string,
  ): Promise<QueueSnapshot>;
  /** Retention: deletes up to `limit` events created before `before`. */
  deleteEventsBefore(before: Date, limit: number): Promise<number>;
}

/** Fields a job-backed create shares. */
interface JobCreate {
  workspaceId: string;
  maxAttempts: number;
  /**
   * Refuse (429 queue_limit) when the workspace already has this many queued
   * jobs. Absent for server-started jobs (source syncs: one per source).
   */
  maxQueued?: number | undefined;
  waitingOn?: string | null | undefined;
  idempotency?: IdempotencyInput | undefined;
  status?: JobStatus | undefined;
}

// --- Imports (a job and its payload) -------------------------------------------

/** An artifact import's own fields (`payload.artifact`). */
export interface ArtifactImportPayload {
  name: string;
  base_model: string;
  format: ArtifactFormat;
  source:
    | { kind: "upload"; upload_id: string; size_bytes: number }
    | {
        kind: "hf";
        repo: string;
        revision: string | null;
        /** The huggingface integration whose token it uses (name for display). */
        integration: string | null;
        integration_id?: string | null | undefined;
      };
  /** Set at create (run/upload/import); an HF import's `uri` once pinned. */
  provenance: ArtifactProvenance;
  artifact_id: string | null;
  error_code: string | null;
}

/** The fields an import keeps in its job's payload. */
export interface ImportPayload {
  dataset_id: string;
  dataset: string;
  source: Record<string, unknown>;
  connector: ImportJob["connector"];
  upload_key: string | null;
  imported_count: number;
  dropped_count: number;
  detected_scores: string[];
  drop_reasons: string[];
  dataset_version: number | null;
  sync?: ImportJob["sync"];
  /** Set for artifact imports (their dataset fields are empty). */
  artifact: ArtifactImportPayload | null;
}

export type ImportJobRecord = JobFields<ImportStatus> & ImportPayload;

export type ImportJobPatch = JobPatch & Partial<ImportPayload>;

export interface ImportJobRepository {
  create(
    input: JobCreate & {
      datasetId: string;
      datasetName: string;
      source: Record<string, unknown>;
      connector: ImportJob["connector"];
      uploadKey: string | null;
    },
  ): Promise<ImportJobRecord>;
  /** An import job that writes an artifact instead of a dataset version. */
  createArtifactImport(
    input: JobCreate & {
      artifact: ArtifactImportPayload;
      uploadKey: string | null;
    },
  ): Promise<ImportJobRecord>;
  get(workspaceId: string, id: string): Promise<ImportJobRecord | null>;
  getById(id: string): Promise<ImportJobRecord | null>;
  /** The import of the uploaded file `sha256` into `datasetId` that has not failed, if any. */
  findByUpload(
    datasetId: string,
    sha256: string,
  ): Promise<ImportJobRecord | null>;
  /** Dataset imports only (artifact imports are left out). */
  list(
    workspaceId: string,
    page: PageRequest,
    filter?: ListFilter,
  ): Promise<Page<ImportJobRecord>>;
  /** Artifact imports only (dataset imports are left out). */
  listArtifactImports(
    workspaceId: string,
    page: PageRequest,
    filter?: ListFilter,
  ): Promise<Page<ImportJobRecord>>;
  update(
    id: string,
    patch: ImportJobPatch,
    expect?: JobExpectation,
  ): Promise<ImportJobRecord | null>;
}

// --- Runs ------------------------------------------------------------------------

export interface RunDomain {
  name: string;
  dataset_id: string;
  dataset_name: string;
  dataset_version: number;
  recipe_kind: RecipeKind;
  resolved_config: ResolvedRunConfig;
  max_cost_usd: number | null;
  price_per_million_tokens: number;
  /** The price list version the run was created with (null: before 0008). */
  price_version: string | null;
  total_steps: number;
  current_step: number;
  /** Tokens of closed (billed) attempts; their cost is derived from them. */
  billed_tokens: number;
  /** Latest tokens reported by the open attempt (0 when none is open). */
  attempt_tokens: number;
  latest_metric: MetricPoint | null;
  eval_report: EvalReport | null;
  checkpoint_evals: CheckpointEvalResult[];
  artifact_id: string | null;
}

/** Read-only lifecycle view of a run, from its latest phase and interruption events. */
export interface RunEventsView {
  phase_event: JobEvent | null;
  interruption_event: JobEvent | null;
}

export type RunRecord = JobFields<RunStatus> & RunDomain & RunEventsView;

export type RunPatch = JobPatch &
  Partial<
    Omit<
      RunDomain,
      | "name"
      | "dataset_id"
      | "dataset_name"
      | "dataset_version"
      | "recipe_kind"
      | "resolved_config"
      | "price_per_million_tokens"
      | "price_version"
    >
  >;

export interface RunRepository {
  create(
    input: JobCreate & {
      name: string;
      datasetId: string;
      datasetName: string;
      datasetVersion: number;
      recipeKind: RecipeKind;
      resolvedConfig: ResolvedRunConfig;
      maxCostUsd: number | null;
      pricePerMillionTokens: number;
      priceVersion?: string | null;
      totalSteps: number;
      /** GPU memory (GB) it needs; absent or null: any worker. */
      minGpuMemoryGb?: number | null | undefined;
    },
  ): Promise<RunRecord>;
  get(workspaceId: string, id: string): Promise<RunRecord | null>;
  getById(id: string): Promise<RunRecord | null>;
  list(
    workspaceId: string,
    page: PageRequest,
    filter?: ListFilter,
  ): Promise<Page<RunRecord>>;
  /** The workspace's runs per status (statuses without runs are left out), narrowed by `q` like `list`. */
  countByStatus(
    workspaceId: string,
    q?: string,
  ): Promise<Array<{ status: string; n: number }>>;
  /** Queued and running runs with this name, newest first (at most `limit`). */
  listActiveByName(
    workspaceId: string,
    name: string,
    limit: number,
  ): Promise<RunRecord[]>;
  update(
    id: string,
    patch: RunPatch,
    expect?: JobExpectation,
  ): Promise<RunRecord | null>;
  /** Appends a checkpoint eval result once per eval_id (a replay is a no-op). */
  appendCheckpointEval(id: string, result: CheckpointEvalResult): Promise<void>;
  /** Stores a finished run's held-out examples (replacing any stored before). */
  putExamples(id: string, examples: RunExample[]): Promise<void>;
  /** The run's held-out examples; null when it stored none. */
  getExamples(id: string): Promise<RunExample[] | null>;
}

// --- Artifacts: checkpoints and releases --------------------------------------

export interface CheckpointRecord extends Checkpoint {
  base_model: string | null;
  storage_key: string;
  expired_at: string | null;
}

export interface ArtifactRecord extends Artifact {
  storage_key: string;
}

export interface ArtifactRepository {
  /**
   * Inserts a checkpoint unless one exists for (run, attempt, step); then the
   * existing row is returned with `created: false`.
   */
  insertCheckpoint(input: {
    workspaceId: string;
    runId: string;
    attempt: number;
    step: number;
    evalScore: number | null;
    format: ArtifactFormat | null;
    baseModel: string;
    recipeKind: RecipeKind;
    storageKey: string;
    sha256: string;
    sizeBytes: number;
    metadata: Record<string, unknown>;
    expiresAt: string | null;
  }): Promise<{ checkpoint: CheckpointRecord; created: boolean }>;
  /**
   * A trainer's saved state (peft_lora files plus trainer_state/), one per
   * (trainer, last op seq it applied): a repeat returns the first.
   */
  insertTrainerCheckpoint(input: {
    workspaceId: string;
    trainerId: string;
    seq: number;
    attempt: number;
    step: number;
    baseModel: string;
    storageKey: string;
    sha256: string;
    sizeBytes: number;
    metadata: Record<string, unknown>;
    expiresAt: string | null;
  }): Promise<{ checkpoint: CheckpointRecord; created: boolean }>;
  getCheckpoint(
    workspaceId: string,
    id: string,
  ): Promise<CheckpointRecord | null>;
  /**
   * Atomically updates an active checkpoint's `expires_at` and/or `manifest`.
   * Returns `not_found`, `expired`, or the updated checkpoint.
   */
  updateCheckpoint(input: {
    workspaceId: string;
    id: string;
    now: Date;
    expiresAt?: string | null | undefined;
    updateExpiresAt: boolean;
    metadata?: Record<string, unknown> | undefined;
  }): Promise<
    | { status: "not_found" }
    | { status: "expired"; expiredAt: string }
    | { status: "updated"; checkpoint: CheckpointRecord }
  >;
  /** Unexpired checkpoints, ordered by (step, attempt, id) ascending. */
  listCheckpoints(
    workspaceId: string,
    runId: string,
    page: PageRequest,
    now: Date,
  ): Promise<Page<CheckpointRecord>>;
  /** Unexpired checkpoints of a run, ordered by (step, attempt). */
  allCheckpoints(runId: string, now: Date): Promise<CheckpointRecord[]>;
  /**
   * Expires the given checkpoints of a run at `at` (retention), except pinned
   * best/final ones; the expired-checkpoint GC then deletes them.
   */
  expireCheckpoints(runId: string, ids: string[], at: Date): Promise<void>;
  /** Marks best/final (they never expire: `expires_at = null`). */
  pinCheckpoints(
    runId: string,
    input: { bestId: string | null; finalId: string | null },
  ): Promise<void>;
  /**
   * Deletes up to `limit` run checkpoints past their expiry; returns the
   * storage keys no remaining active row references (the caller deletes those objects).
   */
  deleteExpiredCheckpoints(now: Date, limit: number): Promise<string[]>;
  /**
   * Lists up to `limit` expired run checkpoints and `limit` expired trainer checkpoints
   * without mutating them, plus the subset of their `storage_key`s not referenced by
   * any active row outside this batch (so the caller can delete S3 blobs outside DB locks).
   */
  listExpiredCheckpoints(
    now: Date,
    limit: number,
  ): Promise<{
    items: Array<{ id: string; storageKey: string; isTrainer: boolean }>;
    unsharedKeys: string[];
  }>;
  /**
   * Finalizes expired checkpoints whose S3 blobs have been deleted (or were shared):
   * deletes run checkpoint rows and marks trainer checkpoint tombstones with `expired_at = now`.
   */
  finalizeExpiredCheckpoints(input: {
    runIds: readonly string[];
    trainerIds: readonly string[];
    now: Date;
  }): Promise<void>;

  /** Allocates `name@YYYY-MM-DD-n` (UTC day of `now`) atomically. */
  createRelease(input: {
    workspaceId: string;
    name: string;
    runId: string | null;
    sourceId: string | null;
    baseModel: string;
    recipeKind: RecipeKind;
    format: ArtifactFormat;
    storageKey: string;
    sha256: string;
    sizeBytes: number;
    manifest: Record<string, unknown>;
    evalReport: EvalReport | null;
  }): Promise<ArtifactRecord>;
  /** `reference` is a release id or `name@latest`. */
  get(workspaceId: string, reference: string): Promise<ArtifactRecord | null>;
  /**
   * The blob lock on `key` until the enclosing transaction ends (call inside
   * one). A row that will reference a blob takes it shared and then checks
   * the object exists; deleting an unreferenced blob takes it exclusively
   * and re-checks the references, so a delete never removes an object that
   * a row committed alongside it references.
   */
  lockBlob(key: string, mode: "shared" | "exclusive"): Promise<void>;
  list(
    workspaceId: string,
    filter: ListFilter & { name?: string | undefined },
    page: PageRequest,
  ): Promise<Page<ArtifactRecord>>;
}

// --- Evals -----------------------------------------------------------------------

export interface EvalDomain {
  name: string;
  models: string[];
  /** model ref → inference model name and price (resolved at create). */
  model_targets: Record<
    string,
    { inference_model: string; price_per_million_tokens: number | null }
  >;
  baseline: string | null;
  baseline_eval: EvalBaselineRef | null;
  env: EvalEnvConfig | null;
  gate: EvalGateResult | null;
  last_output_at: string | null;
  dataset_id: string;
  dataset_name: string;
  dataset_version: number;
  rubric: EvalRubricItem[];
  /** `score`: `dataset.score()` grades the records' own outputs (model `record`). */
  mode: EvalMode;
  /** The dataset version a completed scoring job wrote its scores to. */
  scored_dataset_version: number | null;
  /** recipe.evals: the run and checkpoint step this eval scores. */
  run_id: string | null;
  run_step: number | null;
  samples: number;
  temperature: number;
  max_tokens: number;
  limit: number | null;
  pass_threshold: number;
  judge_models: string[];
  /** judge ref → inference model name, price and optional modalities (resolved at create; always priced). */
  judge_targets: Record<
    string,
    {
      inference_model: string;
      price_per_million_tokens: number;
      modalities?: Modality[] | undefined;
    }
  >;
  local_scorers: string[];
  total_outputs: number;
  generated: number;
  summary: EvalModelSummary[];
  total_cost_usd: number;
}

export type EvalRecord = JobFields<EvalStatus> & EvalDomain;

type EvalPatch = JobPatch &
  Partial<
    Pick<
      EvalDomain,
      | "total_outputs"
      | "generated"
      | "summary"
      | "total_cost_usd"
      | "scored_dataset_version"
      | "gate"
      | "last_output_at"
    >
  >;

/** One eval task: a usable record of the pinned dataset version. */
export interface EvalTask {
  task_index: number;
  task_id: string;
  record: DatasetRecord;
}

export interface EvalOutputRow {
  id: string;
  eval_id: string;
  attempt: number;
  task_index: number;
  task_id: string;
  model: string;
  sample_index: number;
  record: DatasetRecord;
  input: ChatMessage[];
  output: string | null;
  expected_output: unknown;
  scores: Record<string, number>;
  error: string | null;
  prompt_tokens: number;
  completion_tokens: number;
  cost_usd: number;
  created_at: string;
  score?: number | null | undefined;
  trajectory?: EvalTrajectory | null | undefined;
  trajectory_key?: string | null | undefined;
  judge_attempt?: number | null | undefined;
  judge_tokens?: number | undefined;
  judge_cost_usd?: number | undefined;
}

export interface EvalOutputKeyRow {
  id: string;
  eval_id: string;
  task_index: number;
  task_id: string;
  model: string;
  sample_index: number;
}

/** What aggregating an output reads: no record, prompt or answer text. */
export type EvalScoreRow = Pick<
  EvalOutputRow,
  | "id"
  | "task_index"
  | "task_id"
  | "model"
  | "sample_index"
  | "scores"
  | "error"
  | "prompt_tokens"
  | "completion_tokens"
  | "cost_usd"
> & {
  /** The model answered (output is not null). */
  answered: boolean;
  /** Number of agent turns when the output carries a trajectory with turns. */
  turns?: number | null;
};

/** Per-(task, model) result, aggregated from the outputs' combined scores. */
export interface EvalResultRow {
  task_index: number;
  task_id: string;
  model: string;
  score: number;
  passed: boolean;
  sample_scores: number[];
  record: DatasetRecord;
}

export interface EvalRepository {
  create(
    input: JobCreate &
      Omit<
        EvalDomain,
        | "total_outputs"
        | "generated"
        | "summary"
        | "total_cost_usd"
        | "scored_dataset_version"
        | "last_output_at"
      > & {
        totalOutputs: number;
      },
  ): Promise<EvalRecord>;
  get(workspaceId: string, id: string): Promise<EvalRecord | null>;
  getById(id: string): Promise<EvalRecord | null>;
  list(
    workspaceId: string,
    page: PageRequest,
    filter?: ListFilter,
  ): Promise<Page<EvalRecord>>;
  update(
    id: string,
    patch: EvalPatch,
    expect?: JobExpectation,
  ): Promise<EvalRecord | null>;
  /** Evals waiting for SDK-posted scores, least recently touched first. */
  listAwaitingScores(limit: number): Promise<EvalRecord[]>;
  /** Env evals waiting for SDK-posted outputs, least recently touched first. */
  listAwaitingOutputs(limit: number): Promise<EvalRecord[]>;

  /**
   * First write wins on (eval, model, task, sample): a replay is a no-op.
   * Returns how many rows were new.
   */
  insertOutputs(outputs: readonly EvalOutputRow[]): Promise<number>;
  countOutputs(evalId: string): Promise<number>;
  /**
   * When the eval has outputs and none has an answer (every model call
   * failed): the first one's error. Null otherwise.
   */
  everyCallFailed(evalId: string): Promise<{ error: string | null } | null>;
  /** A page of outputs' score fields after `after`, in task, model, sample order. */
  listScoreRows(
    evalId: string,
    after: Pick<EvalScoreRow, "task_index" | "model" | "sample_index"> | null,
    limit: number,
  ): Promise<EvalScoreRow[]>;
  /** The outputs already generated, per model, as task_index * samples + sample_index (any order). */
  listDoneOutputs(
    evalId: string,
    samples: number,
  ): Promise<Record<string, number[]>>;
  /** Ordered by (task_index, model, sample_index). */
  listOutputs(
    evalId: string,
    filter: { model?: string | undefined; missingScorer?: string | undefined },
    page: PageRequest,
  ): Promise<Page<EvalOutputRow>>;
  /** Lightweight key projection for env-eval resume (`?fields=key`). */
  listOutputKeys(
    evalId: string,
    filter: { model?: string | undefined },
    page: PageRequest,
  ): Promise<Page<EvalOutputKeyRow>>;
  /** Env-eval outputs without an error that still need worker judge scoring. */
  listOutputsForJudging(
    evalId: string,
    page: PageRequest,
  ): Promise<Page<EvalOutputRow>>;
  /** Tokens and cost of the outputs an attempt generated (or judged in env mode). */
  attemptUsage(
    evalId: string,
    attempt: number,
  ): Promise<{ tokens: number; cost_usd: number }>;
  /** Merges `scorer: score` into outputs of this eval; returns accepted count. */
  setScores(
    evalId: string,
    entries: ReadonlyArray<{
      output_id: string;
      scorer: string;
      score: number;
    }>,
  ): Promise<number>;
  /**
   * Worker twin of `setScores` for env evals with judges: merges judge scores,
   * records judge_attempt/tokens/cost once per output (idempotent on retries).
   */
  setWorkerJudgeScores(
    evalId: string,
    attempt: number,
    entries: ReadonlyArray<{
      output_id: string;
      scores: Record<string, number>;
      judge_tokens: number;
      judge_cost_usd: number;
      error: string | null;
    }>,
  ): Promise<number>;
  /** Per-task mean combined scores for one model of a completed baseline eval. */
  listTaskMeanScores(
    evalId: string,
    model: string,
  ): Promise<Map<string, number>>;
  /** Outputs missing at least one of `scorers` (outputs with an error excluded). */
  countMissingScores(
    evalId: string,
    scorers: readonly string[],
  ): Promise<number>;
  /** Stores each output's combined rubric score (at completion). */
  setCombinedScores(
    evalId: string,
    scores: ReadonlyArray<{ id: string; score: number }>,
  ): Promise<void>;
  /**
   * Per-(task, model) results ordered by (task_index, model);
   * `maxScore` keeps results scoring below it.
   */
  listResults(
    evalId: string,
    filter: {
      model?: string | undefined;
      maxScore?: number | undefined;
      passThreshold: number;
    },
    page: PageRequest,
  ): Promise<Page<EvalResultRow>>;
}

// --- Usage ledger ----------------------------------------------------------------

/** A ledger row as stored: it bills a run attempt or an eval attempt. */
export interface LedgerRow {
  id: string;
  kind: "run" | "eval" | "trainer";
  ref_id: string;
  attempt: number;
  tokens_from: number;
  tokens_through: number;
  tokens: number;
  prompt_tokens: number;
  sampled_tokens: number;
  cost_usd: number;
  price_version: string;
  /** `gateway`: a Cloud eval's tokens, billed by the inference gateway (never pushed). */
  billed_by: "grad" | "gateway";
  idempotency_key: string;
  created_at: string;
}

/** A ledger row as the Cloud usage exporter reads it. */
export interface ExportableUsage {
  seq: number;
  idempotency_key: string;
  workspace_id: string;
  kind: LedgerRow["kind"];
  ref_id: string;
  attempt: number;
  tokens: number;
  amount_nano_usd: number;
  sku: string | null;
  price_version: string;
  recipe_kind: string | null;
  created_at: string;
}

/** A row billing ingest refused for good, and its refusal code. */
export interface ParkedUsage {
  seq: number;
  code: string;
}

/** `[from, to)`; either end may be open. */
interface UsageFilter {
  from?: Date | undefined;
  to?: Date | undefined;
  runId?: string | undefined;
  evalId?: string | undefined;
  kind?: UsageKind | undefined;
}

export interface UsageRepository {
  /** Idempotent on idempotency_key; returns the stored row. */
  record(input: {
    idempotencyKey: string;
    workspaceId: string;
    kind: LedgerRow["kind"];
    refId: string;
    attempt: number;
    tokensFrom: number;
    tokensThrough: number;
    promptTokens?: number | undefined;
    sampledTokens?: number | undefined;
    costUsd: number;
    /** What billing charges for the row, in nano-USD (default: cost_usd's). */
    amountNanoUsd?: number;
    priceVersion: string;
    sku?: string | null;
    /** Default `grad`. */
    billedBy?: LedgerRow["billed_by"];
  }): Promise<LedgerRow>;
  /** The workspace's rows matching `filter`, newest first, with their kind and names. */
  list(
    workspaceId: string,
    filter: UsageFilter,
    page: PageRequest,
  ): Promise<Page<UsageRecord>>;
  /** Totals, kinds, top runs and evals, and `groupBy` groups over `[from, to)`. */
  summarize(
    workspaceId: string,
    period: { from: Date; to: Date },
    groupBy: UsageGroupBy | undefined,
  ): Promise<UsageSummary>;
  /**
   * Cloud export: under the exporter cursor's row lock (SKIP LOCKED: null
   * when another replica holds it), passes the next `limit` grad-billed rows
   * from committed transactions to `push`. Once it resolves, parks the rows
   * it returns (billing refused them for good) and advances the cursor past
   * all of them; returns how many rows it read. A throw leaves the cursor
   * where it was.
   */
  exportBatch(
    limit: number,
    push: (rows: readonly ExportableUsage[]) => Promise<ParkedUsage[]>,
  ): Promise<number | null>;
  /**
   * Grad-billed rows not exported yet, the oldest one's created_at, and the
   * rows parked after a permanent refusal.
   */
  exportBacklog(): Promise<{
    rows: number;
    oldest: Date | null;
    parked: number;
  }>;
}

// --- Secrets and sources --------------------------------------------------------

export interface SealedSecretRow {
  keyId: string;
  nonce: Buffer;
  ciphertext: Buffer;
  /** KMS envelope mode: the wrapped data key. */
  wrappedKey?: Buffer | null | undefined;
}

/** A sealed secret's metadata (internal storage of integration credentials). */
export interface Secret {
  name: string;
  workspace_id: string;
  allowed_hosts: string[];
  created_at: string;
  updated_at: string;
}

export interface SecretRepository {
  /** Creates or replaces the value of (workspace, name). */
  put(input: {
    workspaceId: string;
    name: string;
    sealed: SealedSecretRow;
    /** The hosts the value may be sent to (the integration's own). */
    allowedHosts: readonly string[];
  }): Promise<Secret>;
  get(workspaceId: string, name: string): Promise<Secret | null>;
  getSealed(workspaceId: string, name: string): Promise<SealedSecretRow | null>;
  delete(workspaceId: string, name: string): Promise<boolean>;
  /** Up to `limit` values sealed under a key other than `keyId`, by id after `afterId` (re-seal backlog). */
  listSealedNotUnder(
    keyId: string,
    afterId: string,
    limit: number,
  ): Promise<
    Array<{
      id: string;
      workspaceId: string;
      name: string;
      sealed: SealedSecretRow;
    }>
  >;
  /** Replaces a value's sealing if it is still sealed under `fromKeyId` (a concurrent write wins). */
  replaceSealed(
    workspaceId: string,
    name: string,
    fromKeyId: string,
    sealed: SealedSecretRow,
  ): Promise<boolean>;
}

/** A locally stored integration (grad_integrations). */
export interface IntegrationRow {
  id: string;
  workspace_id: string;
  name: string;
  provider: StoredIntegrationProvider;
  host: string;
  /** The grad_secrets row holding its credentials; null without any. */
  secret_name: string | null;
  status: IntegrationStatus;
  last_error: string | null;
  last_checked_at: string | null;
  created_at: string;
  updated_at: string;
}

export type IntegrationRowPatch = Partial<
  Pick<
    IntegrationRow,
    "host" | "secret_name" | "status" | "last_error" | "last_checked_at"
  >
>;

export interface IntegrationRepository {
  /** 409 integration_exists when the name (or id) is taken. */
  create(input: {
    id: string;
    workspaceId: string;
    name: string;
    provider: IntegrationProvider;
    host: string;
    secretName: string | null;
  }): Promise<IntegrationRow>;
  get(workspaceId: string, id: string): Promise<IntegrationRow | null>;
  getByName(workspaceId: string, name: string): Promise<IntegrationRow | null>;
  list(
    workspaceId: string,
    filter: { provider?: IntegrationProvider | undefined },
    page: PageRequest,
  ): Promise<Page<IntegrationRow>>;
  update(
    workspaceId: string,
    id: string,
    patch: IntegrationRowPatch,
  ): Promise<IntegrationRow | null>;
  delete(workspaceId: string, id: string): Promise<boolean>;
  /** Integrations other than `exceptId` whose credentials are `secretName`. */
  sharingSecret(
    workspaceId: string,
    secretName: string,
    exceptId: string,
  ): Promise<number>;
  /** Rows in every workspace (Cloud ignores them and says how many). */
  countAll(): Promise<number>;
  /** What references `integrationId`: sources, and unfinished imports and runs. */
  usage(
    workspaceId: string,
    integrationId: string,
    limit: number,
  ): Promise<IntegrationUsage>;
}

export interface SourceRecord {
  id: string;
  workspace_id: string;
  dataset_id: string;
  dataset: string;
  provider: StoredSourceProvider;
  /** The integration it reads through (null for 'gradiated'). */
  integration_id: string | null;
  integration_name: string | null;
  project: string | null;
  filters: Record<string, unknown>;
  sample_rate: number;
  max_records_per_sync: number | null;
  max_records_per_day: number | null;
  /** New traces synced on `records_day` (UTC `YYYY-MM-DD`). */
  records_today: number;
  records_day: string | null;
  /** Seconds between the versions scheduled syncs commit (0: every sync). */
  version_interval: number;
  last_version_at: string | null;
  /** Records in settled parts waiting for the next version. */
  pending_records: number;
  schedule: string | null;
  next_sync_at: string | null;
  watermark: Record<string, unknown> | null;
  sync_job_id: string | null;
  last_synced_at: string | null;
  /** A full sync asked for while another ran: queued when that one ends. */
  pending_full: boolean;
  status: SourceStatus;
  paused_reason: string | null;
  last_error: string | null;
  last_error_at: string | null;
  consecutive_failures: number;
  created_at: string;
  updated_at: string;
}

type SourceStatus = "active" | "paused";

export type SourcePatch = Partial<
  Pick<
    SourceRecord,
    | "filters"
    | "sample_rate"
    | "max_records_per_sync"
    | "max_records_per_day"
    | "records_today"
    | "records_day"
    | "version_interval"
    | "last_version_at"
    | "pending_records"
    | "schedule"
    | "next_sync_at"
    | "watermark"
    | "sync_job_id"
    | "last_synced_at"
    | "pending_full"
    | "status"
    | "paused_reason"
    | "last_error"
    | "last_error_at"
    | "consecutive_failures"
  >
>;

export interface SourceRepository {
  create(input: {
    workspaceId: string;
    datasetId: string;
    provider: SourceProviderKind;
    integrationId: string | null;
    integrationName: string | null;
    project: string | null;
    filters: Record<string, unknown>;
    sampleRate: number;
    maxRecordsPerSync: number | null;
    maxRecordsPerDay: number | null;
    versionInterval: number;
    schedule: string | null;
    nextSyncAt: string | null;
    idempotency?: IdempotencyInput | undefined;
  }): Promise<SourceRecord>;
  get(workspaceId: string, id: string): Promise<SourceRecord | null>;
  getById(id: string): Promise<SourceRecord | null>;
  /** Locks the row for the enclosing transaction (one sync enqueue at a time). */
  lock(workspaceId: string, id: string): Promise<SourceRecord | null>;
  list(
    workspaceId: string,
    filter: { datasetId?: string | undefined },
    page: PageRequest,
  ): Promise<Page<SourceRecord>>;
  delete(workspaceId: string, id: string): Promise<boolean>;
  findIdempotent(
    workspaceId: string,
    key: string,
  ): Promise<IdempotentHit | null>;
  /**
   * Active scheduled sources due at `now`, locked FOR UPDATE SKIP LOCKED so
   * each replica's tick takes different ones (call inside a transaction).
   */
  lockDue(now: string, limit: number): Promise<SourceRecord[]>;
  /** `expectJobId`: only while that job is still the source's latest sync. */
  update(
    id: string,
    patch: SourcePatch,
    expectJobId?: string | undefined,
  ): Promise<SourceRecord | null>;
  /** Ids of sources that read through integration `integrationId`. */
  usingIntegration(
    workspaceId: string,
    integrationId: string,
  ): Promise<string[]>;
}

// --- Worker tokens -----------------------------------------------------------------

/** A lease-scoped worker token (grad_worker_tokens); the token itself is never stored. */
export interface WorkerTokenRecord {
  hostId: string;
  leaseId: string;
  kinds: string[];
  gpuMemoryGb: number | null;
  expiresAt: Date;
  revokedAt: Date | null;
  createdBy: string;
}

export interface WorkerTokenRepository {
  create(
    input: Omit<WorkerTokenRecord, "revokedAt"> & {
      tokenSha256: string;
      now: Date;
    },
  ): Promise<void>;
  findByHash(tokenSha256: string): Promise<WorkerTokenRecord | null>;
  /** Revokes the lease's live tokens that `createdBy` minted; returns how many. */
  revokeLease(leaseId: string, createdBy: string, now: Date): Promise<number>;
  /** Deletes up to `limit` tokens that expired before `now`. */
  deleteExpired(now: Date, limit: number): Promise<number>;
}

// --- Composition ----------------------------------------------------------------------

export interface MediaRecord {
  id: string;
  workspace_id: string;
  kind: "image" | "audio";
  mime: "image/png" | "image/jpeg" | "image/webp" | "audio/wav";
  sha256: string;
  size_bytes: number;
  storage_key: string;
  created_at: string;
}

export interface MediaRepository {
  /** Inserts a workspace-scoped media row, or returns the existing row for `(workspaceId, sha256)`. */
  upsert(input: {
    workspaceId: string;
    kind: MediaRecord["kind"];
    mime: MediaRecord["mime"];
    sha256: string;
    sizeBytes: number;
    storageKey: string;
  }): Promise<{ media: MediaRecord; created: boolean }>;
  get(workspaceId: string, id: string): Promise<MediaRecord | null>;
  getMany(workspaceId: string, ids: readonly string[]): Promise<MediaRecord[]>;
}

export interface EnvironmentRecord {
  id: string;
  workspace_id: string;
  name: string;
  version: string;
  format: EnvironmentFormat;
  bundle_key: string;
  bundle_sha256: string;
  bundle_bytes: number;
  task_count: number;
  tasks_meta: EnvironmentTaskMeta[];
  default_spec: Record<string, unknown>;
  requires_compose: boolean;
  created_at: string;
  deleted_at: string | null;
}

export interface EnvironmentRepository {
  create(input: {
    id: string;
    workspaceId: string;
    name: string;
    version?: string | undefined;
    format: EnvironmentFormat;
    bundleKey: string;
    bundleSha256: string;
    bundleBytes: number;
    taskCount: number;
    tasksMeta: EnvironmentTaskMeta[];
    defaultSpec: Record<string, unknown>;
    requiresCompose: boolean;
  }): Promise<EnvironmentRecord>;
  get(workspaceId: string, ref: string): Promise<EnvironmentRecord | null>;
  getById(id: string): Promise<EnvironmentRecord | null>;
  list(
    workspaceId: string,
    filter: { name?: string | undefined; q?: string | undefined },
    page: PageRequest,
  ): Promise<Page<EnvironmentRecord>>;
  softDelete(
    workspaceId: string,
    ref: string,
  ): Promise<EnvironmentRecord | null>;
}

export interface Repositories {
  apiKeys: ApiKeyRepository;
  datasets: DatasetRepository;
  environments: EnvironmentRepository;
  jobs: JobRepository;
  imports: ImportJobRepository;
  datasetJobs: DatasetJobRepository;
  runs: RunRepository;
  artifacts: ArtifactRepository;
  evals: EvalRepository;
  usage: UsageRepository;
  secrets: SecretRepository;
  integrations: IntegrationRepository;
  sources: SourceRepository;
  workerTokens: WorkerTokenRepository;
  workspaces: WorkspaceRepository;
  trainers: TrainerRepository;
  media: MediaRepository;
}

// --- Trainers ------------------------------------------------------------------

/** What the worker reports once the trainer is loaded (raw-token clients need it). */
export interface TrainerInfo {
  tokenizer_repo: string | null;
  tokenizer_revision: string | null;
  template_revision: string;
  stop_token_ids: number[];
}

export interface TrainerRecord extends JobFields {
  name: string;
  model: string;
  mode: "train" | "sample";
  adapter: {
    kind: "lora";
    rank: number;
    alpha: number;
    train_multimodal_projector?: boolean;
  };
  step: number;
  total_steps: number | null;
  tokens: number;
  prompt_tokens: number;
  sampled_tokens: number;
  cost_usd: number;
  max_cost_usd: number;
  idle_timeout_s: number;
  autosave_every: number | null;
  max_seq_len: number;
  price_per_million_tokens: number;
  price_version: string | null;
  from_artifact_id: string | null;
  from_checkpoint_id: string | null;
  state_checkpoint_id: string | null;
  info: TrainerInfo | null;
  ready_attempt: number;
  /** Ops created so far (the next op's seq is next_seq + 1). */
  next_seq: number;
  /** The highest seq that finished done (what a saved state has applied). */
  applied_seq: number;
  close_seq: number | null;
  last_op_at: string | null;
  parked_at: string | null;
  closed_at: string | null;
  max_snapshots: number;
  snapshot_ttl_s: number;
  checkpoint_ttl_s: number | null;
  /** Worker compute per lane, and time loaded (closed intervals; ready_at is the open one). */
  train_ms: number;
  sample_ms: number;
  ready_ms: number;
  ready_at: string | null;
  /** Queued and running train-lane ops; the sample lane's queued and running; every pending op's worst-case tokens. */
  pending_ops: number;
  sample_queued: number;
  sample_running: number;
  reserved_tokens: number;
}

export interface TrainerMetricRecord {
  step: number;
  metrics: Record<string, number>;
  timestamp: string;
}

export interface TrainerSnapshotRecord {
  trainer_id: string;
  seq: number;
  step: number | null;
  status: "pending" | "live" | "released";
  created_at: string;
  last_sample_at: string | null;
  released_at: string | null;
}

export interface TrainerOpError {
  code: string;
  message: string;
  [key: string]: unknown;
}

export interface TrainerOpAdapterRef {
  key: string;
  storage_key: string;
  format: "peft_lora" | "trainer_state";
  checkpoint_id?: string | undefined;
}

export interface TrainerOpRecord {
  trainer_id: string;
  /** Null on the sample lane. */
  seq: number | null;
  lane: "train" | "sample";
  snapshot_seq: number | null;
  /** A sample-lane op's idempotency key (the wire's request_key). */
  client_key: string | null;
  /** Sample-lane ops with the same key batch into one generate (null: alone). */
  sample_key: string | null;
  deadline_at: string | null;
  compute_ms: number | null;
  id: string;
  type: string;
  status: "queued" | "running" | "done" | "failed";
  /** Inline when small; else in storage at request_key (until the op finishes). */
  request: Record<string, unknown> | null;
  request_key: string | null;
  /** Uploaded `med_...` ids referenced by this op (resolved to presigned URLs on claim). */
  media_ids: string[] | null;
  /** Hot-swapped LoRA adapter metadata (resolved to presigned URL on claim). */
  adapter_ref: TrainerOpAdapterRef | null;
  result: Record<string, unknown> | null;
  result_key: string | null;
  error: TrainerOpError | null;
  max_tokens: number;
  tokens: number;
  prompt_tokens: number;
  sampled_tokens: number;
  cost_usd: number;
  attempt: number | null;
  request_hash: string;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}

export type TrainerPatch = JobPatch &
  Partial<
    Pick<
      TrainerRecord,
      | "step"
      | "tokens"
      | "prompt_tokens"
      | "sampled_tokens"
      | "cost_usd"
      | "state_checkpoint_id"
      | "info"
      | "max_seq_len"
      | "ready_attempt"
      | "applied_seq"
      | "close_seq"
      | "last_op_at"
      | "parked_at"
      | "closed_at"
      | "train_ms"
      | "sample_ms"
      | "ready_ms"
      | "ready_at"
    >
  >;

/** A finished op's outcome (both lanes). */
export interface TrainerOpFinish {
  status: "done" | "failed";
  result: Record<string, unknown> | null;
  resultKey: string | null;
  error: TrainerOpError | null;
  tokens: number;
  promptTokens?: number | undefined;
  sampledTokens?: number | undefined;
  costUsd: number;
  computeMs: number;
}

export interface TrainerRepository {
  create(
    input: JobCreate & {
      name: string;
      model: string;
      mode: "train" | "sample";
      adapter: TrainerRecord["adapter"];
      maxCostUsd: number;
      idleTimeoutS: number;
      autosaveEvery: number | null;
      maxSeqLen: number;
      pricePerMillionTokens: number;
      priceVersion: string | null;
      fromArtifactId: string | null;
      fromCheckpointId: string | null;
      stateCheckpointId: string | null;
      step: number;
      totalSteps: number | null;
      minGpuMemoryGb: number | null;
      maxSnapshots: number;
      snapshotTtlS: number;
      checkpointTtlS: number | null;
    },
  ): Promise<TrainerRecord>;
  get(workspaceId: string, id: string): Promise<TrainerRecord | null>;
  getById(id: string): Promise<TrainerRecord | null>;
  /** The row, locked FOR UPDATE until the caller's transaction ends: every state change takes it. */
  lock(id: string): Promise<TrainerRecord | null>;
  list(
    workspaceId: string,
    page: PageRequest,
    filter?: ListFilter,
  ): Promise<Page<TrainerRecord>>;
  update(
    id: string,
    patch: TrainerPatch,
    expect?: JobExpectation,
  ): Promise<TrainerRecord | null>;
  /** Appends op `seq` (= next_seq + 1); call with the trainer locked. */
  insertOp(input: {
    trainerId: string;
    seq: number;
    type: string;
    sampleKey?: string | null | undefined;
    request: Record<string, unknown> | null;
    requestKey: string | null;
    requestHash: string;
    maxTokens: number;
    mediaIds?: readonly string[] | null | undefined;
    adapterRef?: TrainerOpAdapterRef | null | undefined;
  }): Promise<TrainerOpRecord>;
  /** Appends a sample-lane op on snapshot `snapshotSeq`; call with the trainer locked. */
  insertSampleOp(input: {
    trainerId: string;
    snapshotSeq: number;
    clientKey: string;
    sampleKey: string | null;
    deadlineAt: string;
    request: Record<string, unknown> | null;
    requestKey: string | null;
    requestHash: string;
    maxTokens: number;
    mediaIds?: readonly string[] | null | undefined;
  }): Promise<TrainerOpRecord>;
  getOp(trainerId: string, opId: string): Promise<TrainerOpRecord | null>;
  getOpBySeq(trainerId: string, seq: number): Promise<TrainerOpRecord | null>;
  getOpByClientKey(
    trainerId: string,
    clientKey: string,
  ): Promise<TrainerOpRecord | null>;
  /** The finished ones among `ids`. */
  listFinishedIn(trainerId: string, ids: string[]): Promise<TrainerOpRecord[]>;
  /** Train-lane ops, newest first. */
  listOps(trainerId: string, page: PageRequest): Promise<Page<TrainerOpRecord>>;
  /** Finished ops after `afterSeq`, in seq order (at most `limit`). */
  listFinishedAfter(
    trainerId: string,
    afterSeq: number,
    limit: number,
  ): Promise<TrainerOpRecord[]>;
  /** Marks op `seq` running for `attempt` if it is queued (or already running for it). */
  startOp(
    trainerId: string,
    seq: number,
    attempt: number,
  ): Promise<TrainerOpRecord | null>;
  /** Every running op back to queued (the worker released the trainer; none of them ran). */
  requeueRunning(trainerId: string): Promise<number>;
  /** A running op back to queued (a draining worker aborted it; it changed nothing). */
  requeueOp(trainerId: string, seq: number, attempt: number): Promise<boolean>;
  /** True while an op before `seq` is queued or running (a result for `seq` would be out of order). */
  pendingBefore(trainerId: string, seq: number): Promise<boolean>;
  /** Finishes op `seq` running for `attempt`; null when it isn't (finished, requeued, never taken). */
  finishOp(
    trainerId: string,
    seq: number,
    attempt: number,
    patch: TrainerOpFinish,
  ): Promise<TrainerOpRecord | null>;
  /** Finishes sample-lane op `opId` running for `attempt` (else null), like finishOp. */
  finishSampleOp(
    trainerId: string,
    opId: string,
    attempt: number,
    patch: TrainerOpFinish,
  ): Promise<TrainerOpRecord | null>;
  /** A running sample-lane op back to queued. */
  requeueSampleOp(
    trainerId: string,
    opId: string,
    attempt: number,
  ): Promise<boolean>;
  /** Runnable sample-lane ops queued (live snapshot, deadline ahead), their worst-case tokens, and whether the oldest is seeded. */
  runnableSamples(
    trainerId: string,
    now: Date,
  ): Promise<{ count: number; tokens: number; headSeeded: boolean }>;
  /**
   * Marks running for `attempt` the oldest runnable sample-lane op and the
   * queued ones batching with it (same snapshot and sample_key; a null key
   * runs alone), oldest first, while their worst-case tokens stay within
   * `maxTokens` (the first is taken whatever its size). Call with the trainer locked.
   */
  claimSamples(
    trainerId: string,
    attempt: number,
    maxTokens: number,
    now: Date,
  ): Promise<TrainerOpRecord[]>;
  /**
   * Fails queued sample-lane ops: `where` picks them (a trainer's past their
   * deadline, or those of one snapshot). Returns their request objects' keys.
   */
  failSamples(
    trainerId: string,
    where: { expiredBefore: Date } | { snapshotSeq: number },
    error: TrainerOpError,
  ): Promise<string[]>;
  /** Fails queued sample-lane ops past their deadline, across trainers (oldest first). */
  expireSamples(
    now: Date,
    limit: number,
  ): Promise<{ expired: number; trainerIds: string[]; keys: string[] }>;
  /** Fails every pending op (both lanes), or those in `statuses`; returns their request objects' keys. */
  failPending(
    trainerId: string,
    error: TrainerOpError,
    statuses?: readonly ("queued" | "running")[],
  ): Promise<string[]>;
  insertSnapshot(trainerId: string, seq: number): Promise<void>;
  getSnapshot(
    trainerId: string,
    seq: number,
  ): Promise<TrainerSnapshotRecord | null>;
  /** Pending and live snapshots, oldest first. */
  listSnapshots(trainerId: string): Promise<TrainerSnapshotRecord[]>;
  updateSnapshot(
    trainerId: string,
    seq: number,
    patch: Partial<
      Pick<
        TrainerSnapshotRecord,
        "status" | "step" | "last_sample_at" | "released_at"
      >
    >,
  ): Promise<TrainerSnapshotRecord | null>;
  /** Releases every pending and live snapshot of a trainer that has no worker any more. */
  releaseSnapshots(trainerId: string): Promise<number>;
  /**
   * Releases live snapshots with no sample queued or running whose last
   * sample (or creation) is older than their trainer's snapshot_ttl_s.
   */
  releaseIdleSnapshots(now: Date, limit: number): Promise<number>;
  /** Parked trainers whose last op is older than `cutoff` (oldest first). */
  listParkedBefore(cutoff: Date, limit: number): Promise<TrainerRecord[]>;
  /**
   * Clears the results of ops finished before `cutoff` that are objects or
   * per-token (forward, sample, render: inline ones too); returns one entry
   * per op cleared, its result object's key or null.
   */
  expireResults(cutoff: Date, limit: number): Promise<Array<string | null>>;
  /** Appends a client-logged scalar metric point for a trainer. */
  insertMetric(input: {
    trainerId: string;
    step: number;
    metrics: Record<string, number>;
    timestamp: string;
  }): Promise<TrainerMetricRecord>;
  /** Returns the most recent `limit` client-logged metric points, ordered oldest to newest. */
  listMetrics(trainerId: string, limit: number): Promise<TrainerMetricRecord[]>;
}

// --- Workspace lifecycle (Cloud) ---------------------------------------------------

export type WorkspaceStateName = "active" | "suspended" | "deleted";

export interface WorkspaceStateRecord {
  workspace_id: string;
  state: WorkspaceStateName;
  /** Deleted: when the purge may start. */
  purge_after: string | null;
  /** Deleted: when the purge finished (null while pending). */
  purged_at: string | null;
  last_error: string | null;
  updated_at: string;
}

/** What one bounded purge pass deleted, and what still blocks it. */
interface PurgePass {
  deletedRows: number;
  /** Jobs still running (they stop at their next heartbeat or lease expiry). */
  runningJobs: number;
  /** Rows of any kind still left to delete after this pass. */
  remainingRows: number;
  /** Storage keys of artifacts not yet deleted in this pass: the bucket sweep leaves them. */
  keepKeys: string[];
}

export interface WorkspaceRepository {
  get(workspaceId: string): Promise<WorkspaceStateRecord | null>;
  /** `active` when the workspace has no row. */
  state(workspaceId: string): Promise<WorkspaceStateName>;
  /**
   * Upserts the state. A deleted workspace stays deleted (returns the
   * current row). `purgeAfter` is set with `deleted`.
   */
  set(
    workspaceId: string,
    state: WorkspaceStateName,
    purgeAfter: Date | null,
  ): Promise<WorkspaceStateRecord>;
  /** Pauses the workspace's active sources (`workspace_suspended`), or resumes only those. */
  pauseSources(workspaceId: string): Promise<number>;
  resumeSources(workspaceId: string): Promise<number>;
  /** Open jobs of `kinds` (queued, running, awaiting scores). */
  openJobs(
    workspaceId: string,
    kinds: readonly JobKind[],
  ): Promise<Array<{ id: string; kind: JobKind; status: string }>>;
  /** Leases one deleted workspace whose purge is due for `leaseSeconds`; null when none. */
  claimPurge(now: Date, leaseSeconds: number): Promise<string | null>;
  /** One bounded pass over the rows (never a pinned artifact, never the usage ledger). */
  purgeRows(workspaceId: string, limit: number): Promise<PurgePass>;
  /** Marks the purge done, or schedules the next pass at `nextAt`. */
  finishPurge(
    workspaceId: string,
    outcome: { done: boolean; nextAt: Date; error: string | null; now: Date },
  ): Promise<void>;
}

// --- Telemetry -------------------------------------------------------------------

/** Aggregates behind the queue and worker gauges (one maintenance tick's read). */
export interface TelemetrySnapshot {
  jobs: Array<{
    /** A job kind, with source-initiated imports reported as sync. */
    kind: string;
    /** queued, blocked, waiting_for_compute, running, awaiting_outputs, awaiting_scores, or a leased terminal status. */
    state: string;
    /** Only with `byWorkspace`. */
    workspace_id: string | null;
    count: number;
    /** Claimable queued or leased (what KEDA scales on). */
    open: number;
    oldest_queued_seconds: number | null;
  }>;
  workers: Array<{
    kind: string;
    online: number;
    tokens_per_second: number;
    gpu_memory_used_bytes: number;
    gpu_utilization: number | null;
    flush_lag_seconds: number | null;
  }>;
  phases: Array<{ kind: string; phase: string; count: number }>;
  /** Fair-share queue state per stored job kind. Source syncs share the import cap. */
  queue: Array<{
    kind: string;
    /** Queued jobs beyond what their workspace's running cap lets start. */
    over_limit: number;
    /** Longest wait of a workspace's next job, among workspaces below their cap. */
    fair_share_wait_seconds: number | null;
  }>;
  /** Queued train jobs no online train worker has the GPU memory for. */
  unfit: number;
  portableSftGb?: number;
  sources: Array<{
    provider: string;
    count: number;
    paused: number;
    max_consecutive_failures: number;
    /** Longest an active scheduled source has gone without a successful sync. */
    sync_lag_seconds: number;
  }>;
}

export interface TelemetryRepository {
  snapshot(
    now: Date,
    options: { byWorkspace: boolean; maxRunning?: QueueCaps | undefined },
  ): Promise<TelemetrySnapshot>;
  activeWorkerIds(now: Date, kinds: readonly string[]): Promise<string[]>;
}

export interface Store extends Repositories {
  telemetry: TelemetryRepository;
  /**
   * Runs `fn` atomically: one transaction on one connection, which every
   * store call made inside it joins (it is ambient, so there is no `tx` to
   * pass around). Nested calls join the outer transaction; an error thrown
   * inside a nested call rolls back only that call (savepoint).
   */
  transaction<T>(fn: () => Promise<T>): Promise<T>;
  migrate(): Promise<void>;
  ping(): Promise<boolean>;
  /** The database clock (`SELECT now()`). */
  dbNow(): Promise<Date>;
  /** The storage keys no artifact or dataset part references. */
  unreferencedKeys(keys: readonly string[]): Promise<string[]>;
  close(): Promise<void>;
}

// --- Dataset jobs (folds, filters, exports) -------------------------------------

export type DatasetJobStatus =
  | "queued"
  | "running"
  | "completed"
  | "failed"
  | "cancelled";

/** The fields a dataset job keeps in its job's payload. */
export interface DatasetJobPayload {
  /** The dataset it writes (a fold's, a filter's view) or reads (an export's). */
  dataset_id: string;
  op: "fold" | "filter" | "export";
  /** Fold jobs: what the claim decided to fold (set at claim). */
  fold: (FoldInput & { mode: "minor" | "major"; bucket_bits: number }) | null;
  /** Filter and export jobs: the source version and what to do with it. */
  params: {
    source_dataset_id: string;
    version: number;
    filter?: Record<string, unknown>;
    sample?: { size: number; seed: number } | null;
    format?: "jsonl" | "parquet";
    include_raw?: boolean;
  } | null;
  /**
   * Once completed: an export's files (job blobs); a filter's view version it
   * published (no files).
   */
  result: {
    files: Array<{ key: string; bytes: number; rows: number }>;
    version?: number;
  } | null;
}

export type DatasetJobRecord = JobFields<DatasetJobStatus> & DatasetJobPayload;

export interface DatasetJobRepository {
  create(
    input: JobCreate & {
      datasetId: string;
      op: DatasetJobPayload["op"];
      params?: DatasetJobPayload["params"];
    },
  ): Promise<DatasetJobRecord>;
  get(workspaceId: string, id: string): Promise<DatasetJobRecord | null>;
  /** The view's filter job (the latest), if any. */
  filterOf(datasetId: string): Promise<DatasetJobRecord | null>;
  getById(id: string): Promise<DatasetJobRecord | null>;
  /** Whether any dataset job is queued (`running` too: whether any is active). */
  anyQueued(options?: { running?: boolean }): Promise<boolean>;
  /** A queued or running fold of the dataset, if any. */
  activeFold(datasetId: string): Promise<DatasetJobRecord | null>;
  /** Failed folds of the dataset since its last successful one, and when the latest failed. */
  foldFailures(
    datasetId: string,
  ): Promise<{ count: number; last: string | null }>;
  update(
    id: string,
    patch: JobPatch & Partial<DatasetJobPayload>,
    expect?: JobExpectation,
  ): Promise<DatasetJobRecord | null>;
}
