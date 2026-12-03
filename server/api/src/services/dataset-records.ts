import type { DatasetRecord } from "../contracts.js";
import { ApiError, conflict } from "../errors.js";
import {
  contentDigest,
  encodeSegment,
  recordToRow,
  SORT_ABOVE_ROWS,
  sortByHash,
  type SegmentRow,
} from "../segments/format.js";
import {
  ObjectExistsError,
  ObjectNotFoundError,
  type ObjectStore,
} from "../storage/types.js";
import type { DatasetPart } from "../store/types.js";
import { isReset, isScoreUpdate } from "./record-merge.js";
import { metrics } from "../telemetry/metrics.js";

/**
 * The records a part stores, and whether it restarts the dataset: rows
 * before a reset marker (a full source resync) are dropped here, the marker
 * itself is not stored, and the catalog's `resets` makes readers start at
 * this part.
 */
export const partRecords = (
  records: readonly DatasetRecord[],
): { records: readonly DatasetRecord[]; resets: boolean } => {
  let last = -1;
  for (let i = 0; i < records.length; i += 1) {
    if (isReset(records[i] as DatasetRecord)) last = i;
  }

  return last < 0
    ? { records, resets: false }
    : { records: records.slice(last + 1), resets: true };
};

const toIso = (micros: bigint | null): string | null =>
  micros === null ? null : new Date(Number(micros / 1000n)).toISOString();

/** A segment's catalog statistics. */
export const segmentStats = (
  rows: readonly SegmentRow[],
): Pick<
  DatasetPart,
  "count" | "rows" | "updates" | "min_ts" | "max_ts" | "score_names"
> => {
  const ids = new Set<string>();
  const names = new Set<string>();
  let updates = 0;
  let min: bigint | null = null;
  let max: bigint | null = null;
  for (const row of rows) {
    if (row.kind === "update") updates += 1;
    else {
      ids.add(row.id);
      if (row.ts !== null) {
        if (min === null || row.ts < min) min = row.ts;
        if (max === null || row.ts > max) max = row.ts;
      }
    }
    for (const name of Object.keys(row.scores ?? {})) names.add(name);
  }

  return {
    count: ids.size,
    rows: rows.length,
    updates,
    min_ts: toIso(min),
    max_ts: toIso(max),
    score_names: [...names].sort(),
  };
};

/**
 * Writes records (each with an id) as one immutable Parquet segment at
 * `keyFor(sha256)`, where `sha256` is the records' content hash, so the same
 * records always name the same object and a retried write is a no-op. A
 * segment over SORT_ABOVE_ROWS rows is sorted by id hash (every bucket is a
 * row range); a smaller one keeps arrival order.
 */
export const encodePart = (
  input: readonly DatasetRecord[],
): {
  bytes: Uint8Array;
  /** The records as JSONL: what the segment encodes. */
  logicalBytes: number;
  part: Omit<DatasetPart, "key" | "bytes">;
} => {
  const { records, resets } = partRecords(input);
  const rows = records.map((record, i) => recordToRow(record, i));
  const sorted = rows.length > SORT_ABOVE_ROWS;
  if (sorted) sortByHash(rows);

  const digest = contentDigest(records);

  return {
    bytes: encodeSegment(rows, { sorted }),
    logicalBytes: digest.bytes,
    part: {
      resets,
      sha256: digest.sha256,
      format: "parquet",
      ...segmentStats(rows),
    },
  };
};

export const writeRecordsPart = async (
  storage: ObjectStore,
  keyFor: (sha256: string) => string,
  input: readonly DatasetRecord[],
): Promise<DatasetPart> => {
  const { bytes, logicalBytes, part } = encodePart(input);
  const key = keyFor(part.sha256);
  try {
    await storage.put(key, bytes, {
      contentType: "application/vnd.apache.parquet",
    });
    metrics.partBytes.inc({ form: "compressed" }, bytes.byteLength);
    metrics.partBytes.inc({ form: "uncompressed" }, logicalBytes);
  } catch (error) {
    // A retried write of the same deterministic key: fine if it is the same size.
    if (!(error instanceof ObjectExistsError)) throw error;
    const head = await storage.head(key);
    if (head?.sizeBytes !== bytes.byteLength) {
      throw conflict(
        "records_batch_conflict",
        `Records part '${key}' already exists with different contents; a batch number was reused for different records.`,
      );
    }
  }

  return { key, bytes: bytes.byteLength, ...part };
};

/**
 * A part whose object is gone (a bucket lost or restored without the
 * database) answers 410 dataset_part_missing: the version's records can't be
 * read again, so a retry would not help.
 */
export const partMissing = (key: string): ApiError =>
  new ApiError(
    410,
    "dataset_part_missing",
    "Dataset records missing",
    `A part of this dataset version is missing from object storage (${key}), so its records can't be read. Push or import them again as a new version.`,
  );

export const isMissing = (error: unknown): boolean =>
  error instanceof ObjectNotFoundError;

/** Whether a record adds content (not a score update or a reset marker). */
export const isContent = (record: DatasetRecord): boolean =>
  !isScoreUpdate(record) && !isReset(record);
