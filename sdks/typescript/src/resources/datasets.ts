import { CODEC } from "../generated/client.js";
import type {
  Dataset as DatasetData,
  FilterDatasetRequest,
  DatasetRecord,
  DatasetVersionSummary,
  HfColumnMapping,
  ImportJob as ImportJobData,
  ImportStatus,
  ImportSource,
  RenderDatasetRequest,
  RenderDatasetResponse,
} from "../generated/models.js";
import { convertKeys, type RequestOptions } from "../transport.js";
import { isNodeRuntime, type Core } from "../core.js";
import { GradUsageError, ImportFailedError } from "../errors.js";
import { Paginator, statusQuery } from "../pagination.js";
import { Pending } from "../pending.js";
import { pollUntil, type WaitOptions } from "../polling.js";
import { toRubric, type RubricInput } from "../rubrics.js";
import { DatasetScoring, type PendingScoring } from "./evals.js";
import { integrationName, type IntegrationLike } from "./integrations.js";
import { addSource, type AddSourceOptions, type Source } from "./sources.js";

export type DatasetRef = string | { name: string };
export const datasetName = (ref: DatasetRef): string => (typeof ref === "string" ? ref : ref.name);

type Connector = NonNullable<ImportJobData["connector"]>;

export interface ImportFileOptions extends RequestOptions {
  metadata?: Record<string, unknown>;
  /** Trace format; `auto` detects OpenAI chat, OTel, Langfuse, PostHog, Braintrust, LangSmith and grad.trajectory/1. */
  connector?: Connector;
  format?: "auto" | "jsonl" | "json" | "parquet";
}

export interface FromHfOptions extends WaitOptions {
  /** Dataset name to create (default: derived from the repo and split). */
  name?: string;
  split?: string;
  /** HF config / subset name. */
  subset?: string;
  revision?: string;
  limit?: number;
  connector?: Connector;
  /** Column mapping (common shorthands are also accepted at the top level; full 19-field mapping goes in `columns`). */
  columns?: HfColumnMapping;
  messages?: string;
  prompt?: string;
  completion?: string;
  chosen?: string;
  rejected?: string;
  answer?: string;
  query?: string;
  positive?: string;
  /** Map of metadata key to HF column name to preserve in each record's `metadata`. */
  metadataColumns?: Record<string, string>;
  /** Preserve all unmapped HF columns in each record's `metadata`. */
  keepExtraMetadata?: boolean;
  /**
   * A Hugging Face integration whose token reads gated or private datasets (default: the
   * workspace's only one; with none, public access).
   */
  integration?: IntegrationLike;
}

export interface PushOptions extends RequestOptions {
  metadata?: Record<string, unknown>;
  /** Records per request (default 1000). */
  batchSize?: number;
  /** Approximate JSON bytes per request (default 8 MiB; the server caps bodies at 32 MiB). */
  maxBatchBytes?: number;
}

export interface ScoreOptions extends RequestOptions {
  /** Version to score (default: the current one). */
  version?: number;
  /** Name of the scoring job (default `<dataset>-score`). */
  name?: string;
  limit?: number;
}

/** Options of a filter function run locally: the source version and the view name. */
export interface ViewOptions extends RequestOptions {
  /** Source version (default: the current one). */
  version?: number;
  /** View name (default `<dataset>-f-<hash>`, the same for the same filter). */
  name?: string;
}

/** Field filters run on the server; `scores` conditions look like `">=0.8"`. */
export interface FilterOptions extends ViewOptions, Omit<FilterDatasetRequest, "createdAfter" | "createdBefore" | "version" | "name" | "sample"> {
  /** On the record `timestamp`: a Date, an ISO timestamp or a UTC date `YYYY-MM-DD`. */
  createdAfter?: string | Date;
  createdBefore?: string | Date;
  /** Keep a deterministic random sample of this many of the matches. */
  sample?: number;
  /** The sample's seed (the same seed picks the same records; default 0). */
  seed?: number;
}

/** Waits until a dataset's current version is readable (its fold ran: docs/DATASET_STORAGE.md). */
export const waitReady = async (core: Core, dataset: DatasetData, options: WaitOptions = {}): Promise<DatasetData> => {
  const ready = (d: DatasetData) => d.readyVersion === undefined || d.readyVersion === null || d.readyVersion >= d.version;
  if (ready(dataset)) return dataset;

  return pollUntil(`dataset ${dataset.name} version ${dataset.version}`, (signal) => core.api.getDataset(dataset.name, { signal }), ready, options, core.poll);
};

export interface DownloadDatasetOptions extends WaitOptions {
  /** `jsonl` (default; gzip-compressed when the path ends in `.gz`) or `parquet`. */
  format?: "jsonl" | "parquet";
  /** Default: the latest readable version. */
  version?: number;
  /** Include original provider payloads, when available. */
  includeRaw?: boolean;
}

export type DatasetRecordOptions = RequestOptions & {
  /** The latest ready version is used when omitted. */
  version?: number;
  includeRaw?: boolean;
};

export type RecordPredicate = (record: DatasetRecord) => boolean | Promise<boolean>;

const DEFAULT_BATCH = 1000;
const DEFAULT_BATCH_BYTES = 8 * 1024 * 1024;

/** An async import job; `wait()` resolves when the records are in the dataset. */
export interface ImportJob extends ImportJobData {}
export class ImportJob {
  readonly #core: Core;

  constructor(core: Core, data: ImportJobData) {
    this.#core = core;
    Object.assign(this, data);
  }

  async refresh(options?: RequestOptions): Promise<this> {
    Object.assign(this, await this.#core.api.getImport(this.id, options));
    return this;
  }

  /** Polls until `completed` (throws ImportFailedError on `failed`). */
  async wait(options: WaitOptions = {}): Promise<ImportJob> {
    const done = await pollUntil(
      `import ${this.id}`,
      (signal) => this.#core.api.getImport(this.id, { signal }),
      (job) => job.status === "completed" || job.status === "failed",
      options,
      this.#core.poll,
    );
    Object.assign(this, done);
    if (done.status === "failed") throw new ImportFailedError({ ...done, syncRequest: this.syncRequest });
    // Its version is readable once the dataset's fold job has run.
    if (done.datasetVersion !== null && done.datasetVersion !== undefined) {
      const version = done.datasetVersion;
      await pollUntil(
        `dataset ${done.dataset} version ${version}`,
        (signal) => this.#core.api.getDataset(done.dataset, { signal }),
        (d) => d.readyVersion === undefined || d.readyVersion === null || d.readyVersion >= version,
        options,
        this.#core.poll,
      );
    }
    return this;
  }
}

export type PendingImport = Pending<ImportJob, ImportJob, WaitOptions>;

/** A named, versioned set of records. */
export interface Dataset extends DatasetData {}
export class Dataset {
  readonly #core: Core;

  constructor(core: Core, data: DatasetData) {
    this.#core = core;
    Object.assign(this, data);
  }

  async refresh(options?: RequestOptions): Promise<this> {
    Object.assign(this, await this.#core.api.getDataset(this.name, options));
    return this;
  }

  /** Deletes this dataset and its versions (409 ConflictError while referenced). */
  async delete(options?: RequestOptions): Promise<void> {
    await this.#core.api.deleteDataset(this.name, options);
  }

  /** Current record count (refreshes from the server). */
  async count(options?: RequestOptions): Promise<number> {
    await this.refresh(options);
    return this.recordCount;
  }

  /** Appends records (or a JSONL file path in Node). */
  async push(records: DatasetRecord[] | Iterable<DatasetRecord> | AsyncIterable<DatasetRecord> | string, options?: PushOptions): Promise<this> {
    Object.assign(this, await pushRecords(this.#core, this.name, records, options));
    return this;
  }

  /** Uploads a JSONL/JSON/Parquet trace file and starts an import (Node only). */
  importFile(path: string, options: ImportFileOptions = {}): PendingImport {
    return new Pending(importFile(this.#core, this.name, path, options));
  }

  /** Imports a Hugging Face dataset into this dataset. */
  importHf(repo: string, options: Omit<FromHfOptions, "name"> = {}): PendingImport {
    return new Pending(importHf(this.#core, this.name, repo, options));
  }

  /** Records of the current (or a given) version, page by page. */
  records(options: { version?: number; limit?: number } & RequestOptions = {}): Paginator<DatasetRecord> {
    const { version, limit, ...request } = options;
    return new Paginator(async (cursor) => {
      const page = await this.#core.api.listDatasetRecords(
        this.name,
        { ...(version !== undefined ? { version } : {}), ...(limit !== undefined ? { limit } : {}), ...(cursor ? { cursor } : {}) },
        request,
      );
      return { data: page.data, nextCursor: page.nextCursor };
    }, request.signal);
  }

  /** Dataset versions, newest first. */
  versions(options: { limit?: number } & RequestOptions = {}): Paginator<DatasetVersionSummary> {
    return new DatasetsResource(this.#core).versions(this, options);
  }

  /** Exact record lookup. Returns null when the record ID is absent. */
  record(id: string, options: DatasetRecordOptions = {}): Promise<DatasetRecord | null> {
    return new DatasetsResource(this.#core).record(this, id, options);
  }

  /** Syncs traces from an integration: `dataset.addSource({ integration: "langfuse", schedule: "*\/15 * * * *" })`. */
  addSource(options: AddSourceOptions): Promise<Source> {
    return addSource(this.#core, this.name, options);
  }

  /** Shows exactly which tokens train for the first few records. */
  render(options: RenderDatasetRequest = {}, request?: RequestOptions): Promise<RenderDatasetResponse> {
    return this.#core.api.renderDataset(this.name, options, request);
  }

  /**
   * Scores the records' own answers with judges, validators or local scorers
   * (server-side, billed like an eval); `.wait()` resolves to the dataset whose
   * next version carries the scores. Records with every score are skipped.
   */
  score(rubric: RubricInput, options: ScoreOptions = {}): PendingScoring {
    return scoreDataset(this.#core, this.name, rubric, options);
  }

  /**
   * Saves a filtered view: field filters (`{ scores: { resolved: ">=0.8" } }`)
   * run on the server for free; a function runs here over the streamed records
   * and the matching ids are saved as the view.
   */
  filter(filter: FilterOptions | RecordPredicate, options: ViewOptions = {}): Promise<Dataset> {
    return filterDataset(this.#core, this.name, filter, options);
  }

  toJSON(): DatasetData {
    return { ...this } as DatasetData;
  }
}

const jsonEncoder = new TextEncoder();
const jsonSize = (value: unknown): number => jsonEncoder.encode(JSON.stringify(value)).byteLength;

async function* iterate<T>(source: Iterable<T> | AsyncIterable<T>): AsyncGenerator<T> {
  yield* source as AsyncIterable<T>;
}

export const scoreDataset = (core: Core, name: string, rubric: RubricInput, options: ScoreOptions = {}): PendingScoring => {
  const { version, name: jobName, limit, ...request } = options;
  const { wire, local } = toRubric(rubric);
  if (wire.length === 0) throw new GradUsageError("dataset.score() needs a Judge, Scorer, validator or Rubric.", "invalid_rubric");
  return new Pending(
    (async () => {
      const run = await core.api.scoreDataset(
        name,
        {
          rubric: wire,
          ...(version !== undefined ? { version } : {}),
          ...(jobName !== undefined ? { name: jobName } : {}),
          ...(limit !== undefined ? { limit } : {}),
        },
        request,
      );
      return new DatasetScoring(core, run, local);
    })(),
  );
};

const isoBound = (value: string | Date | undefined): string | undefined => (value instanceof Date ? value.toISOString() : value);

export const filterDataset = async (
  core: Core,
  name: string,
  filter: FilterOptions | RecordPredicate,
  options: ViewOptions = {},
): Promise<Dataset> => {
  const merged: FilterOptions = typeof filter === "function" ? options : { ...filter, ...options };
  const { scores, metadata, createdAfter, createdBefore, ids, sample, seed, version, name: viewName, ...request } = merged;
  if (sample !== undefined && (!Number.isInteger(sample) || sample < 1)) {
    throw new GradUsageError(`sample must be a positive integer, got ${String(sample)}.`, "invalid_argument");
  }
  let pinned = version;
  let selected = ids;
  if (typeof filter === "function") {
    pinned = version ?? (await core.api.getDataset(name, request)).version;
    selected = [];
    for await (const record of new Dataset(core, { name } as DatasetData).records({ version: pinned, ...request })) {
      if (record.id !== undefined && (await filter(record))) selected.push(record.id);
    }
  }
  const after = isoBound(createdAfter);
  const before = isoBound(createdBefore);
  const body = {
    ...(scores !== undefined ? { scores } : {}),
    ...(metadata !== undefined ? { metadata } : {}),
    ...(after !== undefined ? { createdAfter: after } : {}),
    ...(before !== undefined ? { createdBefore: before } : {}),
    ...(selected !== undefined ? { ids: selected } : {}),
    ...(sample !== undefined ? { sample: { size: sample, seed: seed ?? 0 } } : {}),
    ...(pinned !== undefined ? { version: pinned } : {}),
    ...(viewName !== undefined ? { name: viewName } : {}),
  };
  // The filter runs as a dataset job: wait until the view is readable.
  return new Dataset(core, await waitReady(core, await core.api.filterDataset(name, body, request), { signal: request.signal }));
};

export const pushRecords = async (
  core: Core,
  name: string,
  records: DatasetRecord[] | Iterable<DatasetRecord> | AsyncIterable<DatasetRecord> | string,
  options: PushOptions = {},
): Promise<DatasetData> => {
  const { metadata, batchSize = DEFAULT_BATCH, maxBatchBytes = DEFAULT_BATCH_BYTES, ...request } = options;
  let source: AsyncIterable<DatasetRecord>;
  if (typeof records === "string") {
    if (!isNodeRuntime()) throw new GradUsageError("Pushing a file path needs Node.js; pass records in a browser.", "node_only");
    const { readJsonl } = await import("../node/files.js");
    source = readJsonl(records) as AsyncIterable<DatasetRecord>;
  } else {
    source = iterate(records);
  }

  const iterator = source[Symbol.asyncIterator]();
  return pushFromIterator(core, name, iterator, request, metadata, batchSize, maxBatchBytes).catch((error: unknown) => {
    // Cleanup can depend on the caller handling the rejection (e.g. a tee'd stream).
    void closeIterator(iterator);
    throw error;
  });
};

const closeIterator = async (iterator: AsyncIterator<DatasetRecord>): Promise<void> => {
  try {
    await iterator.return?.();
  } catch {
    // Preserve the original push error if cleanup fails.
  }
};

const pushFromIterator = async (
  core: Core,
  name: string,
  iterator: AsyncIterator<DatasetRecord>,
  request: RequestOptions,
  metadata: PushOptions["metadata"],
  batchSize: number,
  maxBatchBytes: number,
): Promise<DatasetData> => {
  const firstBatch: DatasetRecord[] = [];
  let bytes = 0;
  let overflow: DatasetRecord | undefined;

  while (true) {
    const next = await iterator.next();
    if (next.done) break;
    const record = next.value;
    const size = jsonSize(record);
    if (firstBatch.length > 0 && (firstBatch.length >= batchSize || bytes + size > maxBatchBytes)) {
      overflow = record;
      break;
    }
    firstBatch.push(record);
    bytes += size;
  }

  if (firstBatch.length === 0) {
    throw new GradUsageError(`No records to push to dataset '${name}'.`, "empty_push");
  }

  if (overflow === undefined) {
    return core.api.pushDatasetRecords(
      name,
      { records: firstBatch, ...(metadata !== undefined ? { metadata } : {}) },
      request,
    );
  }

  if (isNodeRuntime()) {
    const { packJsonlGz } = await import("../node/files.js");
    const lines = async function* (): AsyncGenerator<string> {
      for (const rec of firstBatch) {
        yield `${JSON.stringify(convertKeys(CODEC, "DatasetRecord", rec, "encode"))}\n`;
      }
      yield `${JSON.stringify(convertKeys(CODEC, "DatasetRecord", overflow, "encode"))}\n`;
      while (true) {
        const next = await iterator.next();
        if (next.done) break;
        yield `${JSON.stringify(convertKeys(CODEC, "DatasetRecord", next.value, "encode"))}\n`;
      }
    };
    const packed = await packJsonlGz(lines(), `${name}.jsonl.gz`);
    const { idempotencyKey: _ignored, ...uploadRequest } = request;
    try {
      const ticket = await core.api.createUpload(
        {
          purpose: "dataset_import",
          filename: packed.filename,
          sizeBytes: packed.sizeBytes,
          sha256: packed.sha256,
        },
        uploadRequest,
      );
      const put = await core.upload(
        ticket.url,
        ticket.headers,
        { path: packed.path, sizeBytes: packed.sizeBytes },
        uploadRequest,
      );
      await put.cancel();
      return await core.api.pushDatasetRecords(
        name,
        {
          uploadId: ticket.uploadId,
          format: "jsonl.gz",
          ...(metadata !== undefined ? { metadata } : {}),
        },
        request,
      );
    } finally {
      await packed.cleanup();
    }
  }

  // Non-Node (browser) fallback: chunk inline.
  let result = await core.api.pushDatasetRecords(
    name,
    { records: firstBatch, ...(metadata !== undefined ? { metadata } : {}) },
    request,
  );
  let batch: DatasetRecord[] = [overflow];
  let batchNumber = 1;
  bytes = jsonSize(overflow);
  const flush = async () => {
    if (batch.length === 0) return;
    const batchRequest = request.idempotencyKey === undefined
      ? request
      : { ...request, idempotencyKey: `${request.idempotencyKey}:batch:${batchNumber}` };
    result = await core.api.pushDatasetRecords(name, { records: batch }, batchRequest);
    batchNumber++;
    batch = [];
    bytes = 0;
  };
  while (true) {
    const next = await iterator.next();
    if (next.done) break;
    const record = next.value;
    const size = jsonSize(record);
    if (batch.length > 0 && (batch.length >= batchSize || bytes + size > maxBatchBytes)) await flush();
    batch.push(record);
    bytes += size;
  }
  await flush();
  return result;
};

const importFile = async (core: Core, name: string, path: string, options: ImportFileOptions): Promise<ImportJob> => {
  if (!isNodeRuntime()) throw new GradUsageError("importFile needs Node.js (it reads the file from disk).", "node_only");
  const { connector, format, metadata, idempotencyKey, ...request } = options;
  const { describeFile } = await import("../node/files.js");
  const file = await describeFile(path);
  const ticket = await core.api.createUpload(
    { purpose: "dataset_import", filename: file.filename, sizeBytes: file.sizeBytes, sha256: file.sha256 },
    request,
  );
  const put = await core.upload(ticket.url, ticket.headers, { path: file.path, sizeBytes: file.sizeBytes }, request);
  await put.cancel();
  const job = await core.api.createDatasetImport(
    name,
    {
      source: { kind: "upload", uploadId: ticket.uploadId, ...(format !== undefined ? { format } : {}) },
      ...(connector !== undefined ? { connector } : {}),
      ...(metadata !== undefined ? { metadata } : {}),
    },
    idempotencyKey === undefined ? request : { ...request, idempotencyKey },
  );
  return new ImportJob(core, job);
};

const hfColumns = (options: FromHfOptions): HfColumnMapping => {
  const columns: HfColumnMapping = { ...(options.columns ?? {}) };
  for (const key of ["messages", "prompt", "completion", "chosen", "rejected", "answer", "query", "positive"] as const) {
    const value = options[key];
    if (value !== undefined) columns[key] = value;
  }
  return columns;
};

const importHf = async (core: Core, name: string, repo: string, options: Omit<FromHfOptions, "name">): Promise<ImportJob> => {
  const columns = hfColumns(options);
  const job = await core.api.createDatasetImport(name, {
    source: {
      kind: "hf",
      repo,
      ...(options.split !== undefined ? { split: options.split } : {}),
      ...(options.subset !== undefined ? { config: options.subset } : {}),
      ...(options.revision !== undefined ? { revision: options.revision } : {}),
      ...(options.limit !== undefined ? { limit: options.limit } : {}),
      ...(Object.keys(columns).length > 0 ? { columns } : {}),
      ...(options.metadataColumns && Object.keys(options.metadataColumns).length > 0 ? { metadataColumns: options.metadataColumns } : {}),
      ...(options.keepExtraMetadata ? { keepExtraMetadata: true } : {}),
      ...(options.integration !== undefined ? { integration: integrationName(options.integration) } : {}),
    },
    ...(options.connector !== undefined ? { connector: options.connector } : {}),
  });
  return new ImportJob(core, job);
};

export const hfDatasetName = (repo: string, split = "train"): string =>
  `${repo}-${split}`
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, "-")
    .replace(/^[^a-z0-9]+/, "")
    .slice(0, 64)
    .replace(/[-.]+$/, "");

export type BenchmarkName = Extract<ImportSource, { kind: "benchmark" }>["benchmark"];

export interface FromBenchmarkOptions extends WaitOptions {
  /** Import the first N problems (the same ones every time). */
  limit?: number;
  /** Dataset name (default `<benchmark>-<limit>`, or `<benchmark>`). */
  name?: string;
  /** `false` returns once the import is queued (default: wait for it). */
  wait?: boolean;
}

export class DatasetsResource {
  private readonly core: Core;

  constructor(core: Core) {
    this.core = core;
  }

  /**
   * Imports a built-in benchmark (`gsm8k`, `mmlu`, `mmlu_pro`, `arc_challenge`,
   * `arc_easy`, `hellaswag`, `winogrande`, `truthfulqa_mc1`, `boolq`,
   * `openbookqa`, `commonsense_qa`, `math500`, `aime24`, `aime25`, `ifeval`) from
   * Hugging Face at a pinned revision with fixed prompts. Evals without a
   * rubric use the benchmark's answer check.
   */
  async fromBenchmark(benchmark: BenchmarkName, options: FromBenchmarkOptions = {}): Promise<Dataset> {
    const { limit, name, wait, ...waitOptions } = options;
    const target = name ?? (limit !== undefined ? `${benchmark}-${limit}` : benchmark);
    const job = await this.core.api.createDatasetImport(target, {
      source: { kind: "benchmark", benchmark, ...(limit !== undefined ? { limit } : {}) },
      connector: "auto",
    });
    if (wait !== false) await new ImportJob(this.core, job).wait(waitOptions);
    return this.get(target);
  }

  /** Creates an empty dataset (409 ConflictError if the name exists). */
  async create(name: string, options: { metadata?: Record<string, unknown> } & RequestOptions = {}): Promise<Dataset> {
    const { metadata, ...request } = options;
    return new Dataset(this.core, await this.core.api.createDataset({ name, ...(metadata !== undefined ? { metadata } : {}) }, request));
  }

  async get(name: string, options?: RequestOptions): Promise<Dataset> {
    return new Dataset(this.core, await this.core.api.getDataset(name, options));
  }

  /** Dataset versions, newest first. */
  versions(name: DatasetRef, options: { limit?: number } & RequestOptions = {}): Paginator<DatasetVersionSummary> {
    const { limit, ...request } = options;
    return new Paginator(async (cursor) => {
      const page = await this.core.api.listDatasetVersions(datasetName(name), { limit, cursor }, request);
      return { data: page.data, nextCursor: page.nextCursor };
    }, request.signal);
  }

  /** Find one record in a pinned version, optionally including original provider payloads. */
  async record(name: DatasetRef, id: string, options: DatasetRecordOptions = {}): Promise<DatasetRecord | null> {
    const { version, includeRaw, ...request } = options;
    const page = await this.core.api.listDatasetRecords(datasetName(name), { id, version, includeRaw, limit: 1 }, request);
    return page.data.find((entry) => entry.id === id) ?? null;
  }

  /** Deletes a dataset and its versions (409 ConflictError while referenced). */
  async delete(name: DatasetRef, options?: RequestOptions): Promise<void> {
    await this.core.api.deleteDataset(datasetName(name), options);
  }

  /**
   * Downloads a dataset version (Node only): `jsonl` writes JSON Lines to `path` (gzip when it
   * ends in `.gz`); `parquet` writes one file at `path`, or a directory of `part-*.parquet`
   * when the export has several. It runs as an export job on the server, then streams the
   * files from storage. Returns `path`.
   */
  async download(name: DatasetRef, path: string, options: DownloadDatasetOptions = {}): Promise<string> {
    if (!isNodeRuntime()) throw new GradUsageError("datasets.download writes files and needs Node.js.", "node_only");
    const { format = "jsonl", version, includeRaw, ...wait } = options;
    if (format !== "jsonl" && format !== "parquet") throw new GradUsageError(`format must be jsonl or parquet, got ${String(format)}.`, "invalid_argument");
    const ds = datasetName(name);
    const created = await this.core.api.createDatasetExport(ds, {
      format,
      ...(version !== undefined ? { version } : {}),
      ...(includeRaw ? { includeRaw } : {}),
    });
    const finished = (e: { status: string }) => e.status !== "queued" && e.status !== "running";
    const done = finished(created)
      ? created
      : await pollUntil(`export ${created.id}`, (signal) => this.core.api.getDatasetExport(ds, created.id, { signal }), finished, wait, this.core.poll);
    if (done.status !== "completed") throw new GradUsageError(`Export ${done.id} of '${ds}' ${done.status}: ${done.error ?? "no detail"}`, "export_failed");
    const { writeExport } = await import("../node/files.js");
    // The URLs last an hour: after the first file, each one is fetched fresh.
    const urlOf = async (i: number) => (i === 0 ? done.files[0]!.url : (await this.core.api.getDatasetExport(ds, done.id)).files[i]!.url);
    await writeExport(done.files.length, urlOf, path, format);
    return path;
  }

  /** Record count of the dataset's latest version. */
  async count(name: DatasetRef, options?: RequestOptions): Promise<number> {
    return (await this.get(datasetName(name), options)).recordCount;
  }

  /** Datasets, newest first; `search` keeps names containing it (any case) or the exact id. */
  list(options: { search?: string; limit?: number } & RequestOptions = {}): Paginator<Dataset> {
    const { search, limit, ...request } = options;
    return new Paginator(async (cursor) => {
      const page = await this.core.api.listDatasets({ q: search, limit, cursor }, request);
      return { data: page.data.map((d) => new Dataset(this.core, d)), nextCursor: page.nextCursor };
    }, request.signal);
  }

  /** Pushes records (or a JSONL path in Node), creating the dataset if needed. Large inputs go in batches. */
  async push(
    name: string,
    records: DatasetRecord[] | Iterable<DatasetRecord> | AsyncIterable<DatasetRecord> | string,
    options?: PushOptions,
  ): Promise<Dataset> {
    return new Dataset(this.core, await pushRecords(this.core, name, records, options));
  }

  records(name: string, options: { version?: number; limit?: number } & RequestOptions = {}): Paginator<DatasetRecord> {
    return new Dataset(this.core, { name } as DatasetData).records(options);
  }

  render(name: string, options: RenderDatasetRequest = {}, request?: RequestOptions): Promise<RenderDatasetResponse> {
    return this.core.api.renderDataset(name, options, request);
  }

  /** See `Dataset.score`. */
  score(name: DatasetRef, rubric: RubricInput, options: ScoreOptions = {}): PendingScoring {
    return scoreDataset(this.core, datasetName(name), rubric, options);
  }

  /** See `Dataset.filter`. */
  filter(name: DatasetRef, filter: FilterOptions | RecordPredicate, options: ViewOptions = {}): Promise<Dataset> {
    return filterDataset(this.core, datasetName(name), filter, options);
  }

  importFile(name: DatasetRef, path: string, options: ImportFileOptions = {}): PendingImport {
    return new Pending(importFile(this.core, datasetName(name), path, options));
  }

  /**
   * Imports a Hugging Face dataset into a new (or existing) dataset and waits
   * for it: `await grad.datasets.fromHf("openai/gsm8k", { subset: "main", prompt: "question", answer: "answer" })`.
   */
  async fromHf(repo: string, options: FromHfOptions = {}): Promise<Dataset> {
    const name = options.name ?? hfDatasetName(repo, options.split);
    try {
      await this.core.api.createDataset({ name, metadata: { source: `hf:${repo}` } });
    } catch (error) {
      if ((error as { status?: number }).status !== 409) throw error;
    }
    const { timeoutMs, signal, pollIntervalMs, maxPollIntervalMs, ...rest } = options;
    const job = await importHf(this.core, name, repo, rest);
    await job.wait({ timeoutMs, signal, pollIntervalMs, maxPollIntervalMs });
    return this.get(name);
  }
}

export class ImportsResource {
  private readonly core: Core;

  constructor(core: Core) {
    this.core = core;
  }

  async get(id: string, options?: RequestOptions): Promise<ImportJob> {
    return new ImportJob(this.core, await this.core.api.getImport(id, options));
  }

  /** Import jobs, newest first; `status` keeps these statuses, `dataset` one dataset's imports. */
  list(options: { status?: ImportStatus | readonly ImportStatus[]; dataset?: DatasetRef; limit?: number } & RequestOptions = {}): Paginator<ImportJob> {
    const { status, dataset, limit, ...request } = options;
    const filters = { status: statusQuery(status), dataset: dataset === undefined ? undefined : datasetName(dataset), limit };
    return new Paginator(async (cursor) => {
      const page = await this.core.api.listImports({ ...filters, cursor }, request);
      return { data: page.data.map((j) => new ImportJob(this.core, j)), nextCursor: page.nextCursor };
    }, request.signal);
  }

  async wait(id: string, options?: WaitOptions): Promise<ImportJob> {
    return (await this.get(id)).wait(options);
  }
}
