import { createHash } from "node:crypto";
import { Readable } from "node:stream";
import { createGunzip } from "node:zlib";

import {
  DatasetRecordSchema,
  MAX_STAGED_PUSH_BYTES,
  MAX_STAGED_PUSH_RECORDS,
  MAX_STAGED_PUSH_UNCOMPRESSED_BYTES,
  type Dataset,
  type DatasetRecord,
  type DatasetVersionSummary,
  type FilterDatasetRequest,
  type PushDatasetFormat,
  type RenderDatasetRequest,
  type RenderDatasetResponse,
} from "../contracts.js";
import type { AppDependencies } from "../deps.js";
import {
  conflict,
  invalid,
  issuesOf,
  notFound,
  validationFailed,
} from "../errors.js";
import { createOnce, type Created } from "../idempotency.js";
import {
  assertModalitiesSupported,
  validateMessagesMedia,
  validateRecordsMedia,
} from "../media.js";
import { renderMessages } from "../render.js";
import { recordConversation } from "../records.js";
import type { ObjectStore } from "../storage/types.js";
import { decodeCursor, encodeCursor } from "../store/cursor.js";
import type {
  DatasetPart,
  DatasetVersion,
  IdempotencyInput,
  Page,
  ListFilter,
  PageRequest,
} from "../store/types.js";
import { passesScoreFilter, visibleRecord } from "../segments/merge.js";
import { createPlanReader, START, type PlanCursor } from "../segments/read.js";
import type { DatasetJobService } from "./dataset-jobs.js";
import { canonicalJson, compileFilter, viewName } from "./dataset-filter.js";
import { storeSegment, versionNotReady, versionPlan } from "./dataset-plan.js";
import { writeRecordsPart } from "./dataset-records.js";
import { stagingKey, type UploadService } from "./uploads.js";

/**
 * Whether a write waits (bounded) for its version's fold before returning:
 * by default it does; a route frees its request's resources first and waits
 * itself (`waitReadable`).
 */
export interface WaitOption {
  wait?: boolean;
}

export interface ResolvedDatasetVersion {
  dataset: Dataset;
  version: DatasetVersion;
}

export interface DatasetService {
  create(
    workspaceId: string,
    name: string,
    metadata: Record<string, unknown>,
    idempotency?: IdempotencyInput,
  ): Promise<Created<Dataset>>;
  get(workspaceId: string, name: string): Promise<Dataset>;
  /** The dataset for a reader (tests: after its pending head's fold). */
  show(workspaceId: string, name: string): Promise<Dataset>;
  delete(workspaceId: string, name: string): Promise<void>;
  list(
    workspaceId: string,
    query: PageRequest & ListFilter,
  ): Promise<Page<Dataset>>;
  listVersions(
    workspaceId: string,
    name: string,
    page: PageRequest,
  ): Promise<Page<DatasetVersionSummary>>;
  /**
   * Creates the dataset if needed and appends records as a new version; a
   * retry with the same Idempotency-Key returns the dataset, appending nothing.
   */
  push(
    workspaceId: string,
    name: string,
    records: readonly DatasetRecord[],
    metadata?: Record<string, unknown>,
    idempotency?: IdempotencyInput,
    options?: WaitOption,
  ): Promise<Created<Dataset>>;
  /**
   * Commits a staged JSONL / gzipped JSONL upload (`upload_id`) as one single
   * atomic dataset version, validating every record before writing.
   */
  pushStaged(
    workspaceId: string,
    name: string,
    input: {
      uploadId: string;
      format?: PushDatasetFormat | undefined;
      metadata?: Record<string, unknown> | undefined;
    },
    idempotency?: IdempotencyInput,
    options?: WaitOption,
  ): Promise<Created<Dataset>>;
  /** Pins `version` (default: current) of a dataset; throws 404 / 422. */
  resolve(
    workspaceId: string,
    name: string,
    version?: number,
  ): Promise<ResolvedDatasetVersion>;
  /**
   * Queues the fold that makes a just-committed version readable; with
   * `wait`, waits for it (GRAD_DATASET_PUSH_WAIT_SECONDS) and returns the
   * dataset as it is then.
   */
  afterCommit<D extends Pick<Dataset, "id" | "workspace_id" | "version">>(
    dataset: D,
  ): Promise<D>;
  /**
   * Waits (GRAD_DATASET_PUSH_WAIT_SECONDS, polling one row, holding nothing)
   * for the dataset's current version to be readable; the dataset then.
   */
  waitReadable(dataset: Dataset): Promise<Dataset>;
  /** Waits (bounded) for a new filter view's records to be readable. */
  waitFiltered(dataset: Dataset): Promise<Dataset>;
  /**
   * A version's merged records (docs/DATASET_STORAGE.md), read bucket by
   * bucket with range reads: memory is a bucket's delta heads and a chunk of
   * rows, never the version.
   */
  records(version: DatasetVersion): AsyncGenerator<DatasetRecord>;
  /**
   * Up to `max` of a version's merged records (every one when it has no
   * more); `total` counts them all.
   */
  sample(
    version: DatasetVersion,
    max: number,
  ): Promise<{ records: DatasetRecord[]; total: number }>;
  /**
   * A filtered view: a dataset holding the source version's matching records.
   * Its default name hashes the filter, so the same filter returns the same
   * view (`created: false`) without writing anything.
   */
  filter(
    workspaceId: string,
    name: string,
    request: FilterDatasetRequest,
    options?: WaitOption,
  ): Promise<{ dataset: Dataset; created: boolean }>;
  listRecords(
    workspaceId: string,
    name: string,
    input: {
      version?: number | undefined;
      limit: number;
      cursor?: string | undefined;
      id?: string | undefined;
      include_raw?: boolean | undefined;
    },
  ): Promise<{
    dataset: string;
    version: number;
    total: number;
    data: DatasetRecord[];
    next_cursor: string | null;
  }>;
  /**
   * The first `limit` conversational records of the head version rendered
   * with `model`'s chat template and loss masks (estimated token counts).
   */
  render(
    workspaceId: string,
    name: string,
    input: RenderDatasetRequest,
  ): Promise<RenderDatasetResponse>;
  /** Writes records as a content-addressed part of `datasetId`. */
  writePart(
    workspaceId: string,
    datasetId: string,
    records: readonly DatasetRecord[],
  ): Promise<DatasetPart>;
}

/**
 * Parts are Parquet segments content-addressed by their records:
 * `ws/<ws>/datasets/<dataset>/<sha256>.parquet`.
 */
export const datasetPartKey = (
  workspaceId: string,
  datasetId: string,
  sha256: string,
): string =>
  `ws/${encodeURIComponent(workspaceId)}/datasets/${datasetId}/${sha256}.parquet`;

/** How long a read of a small dataset waits for a pending head's fold (seconds). */
const readWaitMs = (): number =>
  Number(process.env.GRAD_DATASET_READ_WAIT_SECONDS ?? 10) * 1000;

/** How long a push waits for its version to be readable (seconds). */
const pushWaitMs = (): number =>
  Number(process.env.GRAD_DATASET_PUSH_WAIT_SECONDS ?? 30) * 1000;

/** A records page cursor: the version it pages and the position in its plan. */
const encodePlanCursor = (version: number, c: PlanCursor): string =>
  encodeCursor([version, c.bucket, c.phase, c.file, c.row]);

const decodePlanCursor = (
  cursor: string | undefined,
): { version: number | null; at: PlanCursor } => {
  const decoded = cursor
    ? decodeCursor(cursor, ["int", "int", "int", "int", "bigint"] as const)
    : null;
  if (!decoded) return { version: null, at: START };
  const [version, bucket, phase, file, row] = decoded;
  if (
    version < 0 ||
    bucket < 0 ||
    (phase !== 0 && phase !== 1) ||
    file < 0 ||
    row < 0
  ) {
    throw invalid("invalid_cursor", "The pagination cursor is malformed.");
  }

  return { version, at: { bucket, phase, file, row } };
};

/**
 * Ids for the records of one push that have none: a hash of the whole batch
 * and the record's position in it. The same batch pushed again gets the same
 * ids, so its part is byte-identical and the push is a no-op; identical
 * records within a batch, or in different batches, stay distinct records.
 */
const pushRecordIds = (records: readonly DatasetRecord[]): DatasetRecord[] => {
  if (records.every((record) => Boolean(record.id))) {
    return [...records];
  }

  const hash = createHash("sha256");
  hash.update("[");
  for (let i = 0; i < records.length; i += 1) {
    if (i > 0) hash.update(",");
    hash.update(canonicalJson(records[i]));
  }
  hash.update("]");
  const batch = hash.digest("hex");

  return records.map((record, i) =>
    record.id
      ? record
      : {
          ...record,
          id: `rec_${createHash("sha256").update(`${batch}:${i}`).digest("hex").slice(0, 16)}`,
        },
  );
};

const isGzipBytes = (bytes: Uint8Array): boolean =>
  bytes.byteLength >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;

const gunzipBounded = async (
  compressed: Uint8Array,
  maxBytes: number,
): Promise<Buffer> =>
  new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let total = 0;
    let settled = false;
    const gunzip = createGunzip();
    const source = Readable.from([compressed]);

    const fail = (error: unknown) => {
      if (settled) return;
      settled = true;
      source.destroy();
      gunzip.destroy();
      reject(error);
    };

    gunzip.on("data", (chunk: Buffer) => {
      total += chunk.byteLength;
      if (total > maxBytes) {
        fail(
          invalid(
            "upload_too_large",
            `Staged dataset upload exceeds the ${maxBytes / (1024 * 1024)} MiB uncompressed limit; use POST /v1/datasets/{name}/imports for larger files.`,
          ),
        );
        return;
      }
      chunks.push(chunk);
    });
    gunzip.on("error", () =>
      fail(
        invalid(
          "invalid_upload_format",
          "Staged dataset upload is not valid gzip (jsonl.gz).",
        ),
      ),
    );
    gunzip.on("end", () => {
      if (settled) return;
      settled = true;
      resolve(Buffer.concat(chunks, total));
    });
    source.on("error", fail);
    source.pipe(gunzip);
  });

const loadStagedPushRecords = async (
  storage: ObjectStore,
  staged: { key: string; sizeBytes: number },
  format?: PushDatasetFormat,
): Promise<DatasetRecord[]> => {
  if (staged.sizeBytes > MAX_STAGED_PUSH_BYTES) {
    throw invalid(
      "upload_too_large",
      `Staged dataset upload (${staged.sizeBytes} bytes) exceeds the ${MAX_STAGED_PUSH_BYTES / (1024 * 1024)} MiB limit for synchronous push; use POST /v1/datasets/{name}/imports for larger files.`,
    );
  }

  const raw = await storage.get(staged.key);
  const useGzip = format === "jsonl.gz" || isGzipBytes(raw);
  const jsonlBytes = useGzip
    ? await gunzipBounded(raw, MAX_STAGED_PUSH_UNCOMPRESSED_BYTES)
    : Buffer.from(raw.buffer, raw.byteOffset, raw.byteLength);

  if (!useGzip && jsonlBytes.byteLength > MAX_STAGED_PUSH_UNCOMPRESSED_BYTES) {
    throw invalid(
      "upload_too_large",
      `Staged dataset upload exceeds the ${MAX_STAGED_PUSH_UNCOMPRESSED_BYTES / (1024 * 1024)} MiB uncompressed limit; use POST /v1/datasets/{name}/imports for larger files.`,
    );
  }

  const lines = jsonlBytes.toString("utf8").split("\n");
  const records: DatasetRecord[] = [];
  for (let i = 0; i < lines.length; i += 1) {
    const trimmed = (lines[i] ?? "").trim();
    if (!trimmed) continue;

    if (records.length >= MAX_STAGED_PUSH_RECORDS) {
      throw invalid(
        "too_many_records",
        `Staged dataset upload exceeds the ${MAX_STAGED_PUSH_RECORDS} record limit for synchronous push; use POST /v1/datasets/{name}/imports for larger files.`,
      );
    }

    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch (error) {
      const msg = error instanceof Error ? error.message : "invalid JSON";
      throw validationFailed(`Line ${i + 1}: invalid JSON (${msg}).`);
    }

    const checked = DatasetRecordSchema.safeParse(parsed);
    if (!checked.success) {
      throw validationFailed(
        `Line ${i + 1} (records.${records.length}): ${issuesOf(checked.error)}`,
      );
    }

    records.push(checked.data);
  }

  if (records.length === 0) {
    throw validationFailed("Staged dataset upload contains no records.");
  }

  return records;
};

export const createDatasetService = (
  deps: AppDependencies,
  collaborators: { uploads: UploadService; datasetJobs: DatasetJobService },
): DatasetService => {
  const { store, storage } = deps;
  const { uploads, datasetJobs } = collaborators;
  const reader = createPlanReader({ open: storeSegment(storage) });

  const get = async (workspaceId: string, name: string): Promise<Dataset> => {
    const dataset = await store.datasets.get(workspaceId, name);
    if (!dataset) throw notFound("dataset", name);

    return dataset;
  };

  /** A view whose filter job failed never becomes ready: 409, never an empty view. */
  const assertFilterNotFailed = async (dataset: Dataset): Promise<void> => {
    if (dataset.metadata.view === undefined) return;
    if (dataset.ready_version >= dataset.version) return;
    const job = await datasetJobs.filterOf(dataset.id);
    if (job && (job.status === "failed" || job.status === "cancelled")) {
      throw conflict(
        "dataset_filter_failed",
        `The filter job for view '${dataset.name}' ${job.status}${job.error ? `: ${job.error}` : ""}. Run the same filter again to retry.`,
      );
    }
  };

  /**
   * `get` for readers of the latest version: a small dataset (no base yet:
   * its folds take seconds) waits briefly for a fold already queued or
   * running, so a read right after an import or a sync sees it. A large one
   * serves its last ready version at once. A failed view is 409.
   */
  const show = async (workspaceId: string, name: string): Promise<Dataset> => {
    const dataset = await get(workspaceId, name);
    if (dataset.ready_version >= dataset.version) return dataset;
    await assertFilterNotFailed(dataset);
    const small =
      deps.settings.waitForFolds ||
      !(await store.datasets.getVersion(dataset.id, dataset.ready_version))
        ?.base;
    // Waits only for a fold already queued or running (a GET never queues one).
    if (small && (await store.datasetJobs.activeFold(dataset.id))) {
      await datasetJobs.waitReady(
        dataset.id,
        dataset.version,
        deps.settings.waitForFolds ? pushWaitMs() : readWaitMs(),
      );
    }
    // Read the row again either way: a fold that finished after the first read
    // and before activeFold() looked (so found nothing running) made the head
    // ready, and the first read's ready_version would serve the version before.
    return (await store.datasets.getById(workspaceId, dataset.id)) ?? dataset;
  };

  const writePart = (
    workspaceId: string,
    datasetId: string,
    records: readonly DatasetRecord[],
  ) =>
    writeRecordsPart(
      storage,
      (sha) => datasetPartKey(workspaceId, datasetId, sha),
      records,
    );

  async function* records(
    version: DatasetVersion,
  ): AsyncGenerator<DatasetRecord> {
    for await (const { row } of reader.rows(versionPlan(version))) {
      yield visibleRecord(row);
    }
  }

  const sample = async (version: DatasetVersion, max: number) => {
    const out: DatasetRecord[] = [];
    if (max > 0) {
      for await (const record of records(version)) {
        out.push(record);
        if (out.length >= max) break;
      }
    }

    return { records: out, total: version.record_count };
  };

  /**
   * Queues the fold that makes a dataset's new version readable; a small
   * push then waits for it (bounded), so push-then-read still reads it.
   */
  const afterCommit = async <
    D extends Pick<Dataset, "id" | "workspace_id" | "version">,
  >(
    dataset: D,
  ): Promise<D> => {
    await datasetJobs.requestFold(dataset);

    return dataset;
  };

  const waitReadable = async (dataset: Dataset): Promise<Dataset> => {
    if (dataset.version === 0 || dataset.ready_version >= dataset.version) {
      return dataset;
    }
    // No fold queued or running (throttled, backing off): nothing to wait for.
    if (await store.datasetJobs.activeFold(dataset.id)) {
      await datasetJobs.waitReady(dataset.id, dataset.version, pushWaitMs());
    }

    return (
      (await store.datasets.getById(dataset.workspace_id, dataset.id)) ??
      dataset
    );
  };

  /** Waits (bounded) for a view's filter job and its version's fold. */
  const waitFiltered = async (view: Dataset): Promise<Dataset> => {
    const deadline = Date.now() + pushWaitMs();
    for (;;) {
      const now =
        (await store.datasets.getById(view.workspace_id, view.id)) ?? view;
      const job = await datasetJobs.filterOf(view.id);
      // A failed filter is an error, never an empty view; asking again re-runs it.
      if (job && (job.status === "failed" || job.status === "cancelled")) {
        throw conflict(
          "dataset_filter_failed",
          `The filter job for view '${now.name}' ${job.status}${job.error ? `: ${job.error}` : ""}. Run the same filter again to retry.`,
        );
      }
      const finished = job !== null && job.status === "completed";
      if (
        (finished && now.ready_version >= now.version) ||
        Date.now() >= deadline
      ) {
        return now;
      }
      await new Promise((resolve) => setTimeout(resolve, 250));
    }
  };

  const resolve = async (
    workspaceId: string,
    name: string,
    version?: number,
  ): Promise<ResolvedDatasetVersion> => {
    const dataset =
      version === undefined
        ? await show(workspaceId, name)
        : await get(workspaceId, name);
    await assertFilterNotFailed(dataset);
    // The latest readable version unless one is asked for. A dataset whose first
    // version is still folding has none yet: 409, never an empty read.
    if (
      version === undefined &&
      dataset.ready_version === 0 &&
      dataset.version > 0
    ) {
      const head = await store.datasets.getVersion(dataset.id, dataset.version);
      if (head) throw versionNotReady(head);
    }
    const wanted = version ?? dataset.ready_version;
    const row = await store.datasets.getVersion(dataset.id, wanted);
    if (!row) {
      throw invalid(
        "dataset_version_not_found",
        `Dataset '${name}' has no version ${wanted} (current version is ${dataset.version}).`,
      );
    }
    if (row.state !== "ready") throw versionNotReady(row);

    return { dataset, version: row };
  };

  const listRecords: DatasetService["listRecords"] = async (
    workspaceId,
    name,
    input,
  ) => {
    if (input.id && input.cursor) {
      throw invalid("invalid_cursor", "Pass either id or cursor, not both.");
    }
    // A cursor pages the version it started on, even after a newer one is ready.
    const cursor = decodePlanCursor(input.cursor);
    if (
      input.version !== undefined &&
      cursor.version !== null &&
      cursor.version !== input.version
    ) {
      throw invalid(
        "invalid_cursor",
        `The cursor pages version ${cursor.version}, not ${input.version}.`,
      );
    }
    const { dataset, version } = await resolve(
      workspaceId,
      name,
      input.version ?? cursor.version ?? undefined,
    );
    const plan = versionPlan(version);
    if (input.id) {
      // Read as the listing reads it, so one record never differs between the two.
      const [row] = await reader.byIds(plan, [input.id], { provisional: true });
      const data =
        row?.kind === "record" && passesScoreFilter(row)
          ? [visibleRecord(row, input.include_raw)]
          : [];

      return {
        dataset: dataset.name,
        version: version.version,
        total: data.length,
        data,
        next_cursor: null,
      };
    }
    const page = await reader.page(
      plan,
      cursor.at,
      input.limit,
      input.include_raw,
    );

    return {
      dataset: dataset.name,
      version: version.version,
      total: version.record_count,
      data: page.records,
      next_cursor: page.next
        ? encodePlanCursor(version.version, page.next)
        : null,
    };
  };

  const render: DatasetService["render"] = async (workspaceId, name, input) => {
    const model = deps.catalog.find(input.model);
    if (!model || model.family !== "llm") {
      throw invalid(
        "render_unsupported_model",
        `Model '${input.model}' is not a chat model in the catalog; run \`grad models list\` (GET /v1/base-models).`,
      );
    }

    // Reads the merged records a page at a time, only until `limit` conversations.
    const { version } = await resolve(workspaceId, name);
    const examples: RenderDatasetResponse["examples"] = [];
    let position = 0;
    for await (const record of records(version)) {
      position += 1;
      const messages = recordConversation(record);
      if (messages.length === 0) continue;
      const recordId = record.id ?? `rec_${position}`;
      const media = validateMessagesMedia(messages, `records[${recordId}]`, {
        allowMediaRefs: false,
      });
      assertModalitiesSupported(model.id, model.modalities, media.modalities);
      examples.push(
        renderMessages(
          recordId,
          messages,
          {
            templateRevision: model.template_revision,
            train_on: input.train_on,
            thinking: input.thinking,
            preserve_thinking: input.preserve_thinking,
            reasoning_effort: input.reasoning_effort,
            // The plan's density, so render and plan token counts agree.
            charsPerToken: deps.catalog.charsPerToken(model.id),
          },
          record.tools,
        ),
      );
      if (examples.length === input.limit) break;
    }

    return {
      dataset: name,
      model: model.id,
      template_revision: model.template_revision,
      token_counts: "estimated",
      examples,
    };
  };

  return {
    create: (workspaceId, name, metadata, idempotency) =>
      createOnce(
        idempotency,
        (key) => store.datasets.findIdempotent(workspaceId, key),
        async (id) => {
          const dataset = await store.datasets.getById(workspaceId, id);
          if (!dataset) throw notFound("dataset", id);
          return dataset;
        },
        async () => {
          const created = await store.datasets.create({
            workspaceId,
            name,
            metadata,
            idempotency,
          });
          if (!created) {
            throw conflict(
              "dataset_exists",
              `Dataset '${name}' already exists.`,
            );
          }
          return created;
        },
      ),
    get,
    show,
    delete: async (workspaceId, name) => {
      const result = await store.datasets.delete(workspaceId, name);
      if (result.status === "not_found") throw notFound("dataset", name);
      if (result.status === "in_use") {
        const why =
          result.kind === "import"
            ? `active import ${result.id}; wait for it to finish first`
            : `${result.kind} ${result.id}`;
        throw conflict(
          "dataset_in_use",
          `Dataset '${name}' is referenced by ${why} and cannot be deleted.`,
        );
      }

      if (result.partKeys.length > 0) {
        const unreferenced = await store.unreferencedKeys(result.partKeys);
        for (const key of unreferenced) {
          await storage.delete(key).catch(() => undefined);
        }
      }
    },
    list: (workspaceId, { limit, cursor, ...filter }) =>
      store.datasets.list(workspaceId, { limit, cursor }, filter),
    push: async (
      workspaceId,
      name,
      records,
      metadata,
      idempotency,
      options,
    ) => {
      validateRecordsMedia(records);

      const dataset = await store.datasets.getOrCreate({
        workspaceId,
        name,
        metadata: {},
      });

      return createOnce(
        idempotency,
        (key) => store.datasets.findIdempotentPush(dataset.id, key),
        () => get(workspaceId, name),
        async () => {
          const part = await writePart(
            workspaceId,
            dataset.id,
            pushRecordIds(records),
          );
          // Re-pushing records the dataset already holds is a no-op: the
          // current version is returned and no new one is created.
          const appended = await store.datasets.appendPush({
            datasetId: dataset.id,
            part,
            ...(metadata ? { metadata } : {}),
            idempotency,
          });
          if (!appended) return get(workspaceId, name);
          // The caller waits (a route, after freeing its body) or this does.
          await datasetJobs.requestFold(appended);

          return options?.wait === false ? appended : waitReadable(appended);
        },
      );
    },
    pushStaged: async (workspaceId, name, input, idempotency, options) => {
      const findExistingPush = async (key: string) => {
        const existing = await store.datasets.get(workspaceId, name);
        return existing
          ? store.datasets.findIdempotentPush(existing.id, key)
          : null;
      };

      return createOnce(
        idempotency,
        findExistingPush,
        () => get(workspaceId, name),
        async () => {
          const staged = await uploads.commit(input.uploadId, (sha) =>
            stagingKey(workspaceId, sha),
          );
          const records = await loadStagedPushRecords(
            storage,
            staged,
            input.format,
          );
          validateRecordsMedia(records);

          const dataset = await store.datasets.getOrCreate({
            workspaceId,
            name,
            metadata: {},
          });
          const part = await writePart(
            workspaceId,
            dataset.id,
            pushRecordIds(records),
          );
          const appended = await store.datasets.appendPush({
            datasetId: dataset.id,
            part,
            ...(input.metadata ? { metadata: input.metadata } : {}),
            idempotency,
          });
          await storage.delete(staged.key).catch(() => undefined);

          if (!appended) return get(workspaceId, name);
          // The caller waits (a route, after freeing its body) or this does.
          await datasetJobs.requestFold(appended);

          return options?.wait === false ? appended : waitReadable(appended);
        },
      );
    },
    resolve,
    afterCommit,
    waitReadable,
    waitFiltered,
    records,
    sample,
    filter: async (workspaceId, name, request, options) => {
      const { version: wanted, name: given, ...filter } = request;
      const source = await resolve(workspaceId, name, wanted);
      const target =
        given ?? viewName(source.dataset, source.version.version, filter);
      const existing = await store.datasets.get(workspaceId, target);
      const view = {
        source: source.dataset.name,
        version: source.version.version,
        filter,
      };
      const queue = (viewId: string) =>
        datasetJobs.requestFilter({
          workspaceId,
          viewId,
          source: {
            dataset_id: source.dataset.id,
            version: source.version.version,
          },
          filter: filter as Record<string, unknown>,
          sample: filter.sample
            ? { size: filter.sample.size, seed: filter.sample.seed ?? 0 }
            : null,
        });
      if (existing) {
        if (canonicalJson(existing.metadata.view) === canonicalJson(view)) {
          // The same filter again: a view whose job failed (or never ran) runs it again.
          const job = await datasetJobs.filterOf(existing.id);
          if (
            existing.ready_version === 0 &&
            (!job || job.status === "failed" || job.status === "cancelled")
          ) {
            await queue(existing.id);
            return {
              dataset:
                options?.wait === false
                  ? existing
                  : await waitFiltered(existing),
              created: false,
            };
          }
          return { dataset: existing, created: false };
        }
        throw conflict(
          "dataset_exists",
          `Dataset '${target}' already exists and is not this view; pick another name.`,
        );
      }

      // A dataset job writes the matches (docs/DATASET_STORAGE.md): the view
      // exists at once with a pending version 1, and its matches fold as version 2.
      compileFilter(filter); // 422 on a malformed condition, before anything exists
      // The view and its job commit together: never a view without the job that fills it.
      // Version 1 is pending until the job's matches fold (an empty view too), so a
      // client waits for ready_version >= version as for any write.
      const dataset = await store.transaction(async () => {
        const created = await store.datasets.create({
          workspaceId,
          name: target,
          metadata: { view },
        });
        if (!created) return null;
        await queue(created.id);
        return store.datasets.appendVersion({
          datasetId: created.id,
          parts: [],
        });
      });
      // A concurrent identical filter won the race.
      if (!dataset)
        return { dataset: await get(workspaceId, target), created: false };

      return {
        dataset:
          options?.wait === false ? dataset : await waitFiltered(dataset),
        created: true,
      };
    },
    listVersions: async (workspaceId, name, page) => {
      const before = page.cursor === undefined ? null : Number(page.cursor);
      if (
        before !== null &&
        (!/^\d+$/.test(page.cursor!) || before > 2_147_483_647)
      ) {
        throw invalid(
          "invalid_cursor",
          "Use the cursor from a dataset version page.",
        );
      }
      const dataset = await get(workspaceId, name);
      const versions = await store.datasets.listVersions(
        dataset.id,
        before,
        page.limit + 1,
      );
      const data = versions.slice(0, page.limit);
      const tail = data.at(-1);

      return {
        data,
        next_cursor:
          versions.length > data.length && tail ? String(tail.version) : null,
      };
    },
    listRecords,
    render,
    writePart,
  };
};
