import { createHash } from "node:crypto";

import { parquetWriteBuffer } from "hyparquet-writer";

import type { DatasetRecord } from "../contracts.js";

/**
 * The `grad.dataset/2` segment: one Parquet file of dataset rows
 * (docs/DATASET_STORAGE.md). A row is a record (`kind: "record"`) or a score
 * update (`kind: "update"`); typed columns carry what filters and the merge
 * read, and `payload` holds the rest of the record as JSON, so a record
 * round-trips exactly. `grad_trainer/segments.py` writes the same columns.
 */
export const SEGMENT_FORMAT = "grad.dataset/2";

export const SCORE_UPDATE = "score_update";
export const SCORE_FILTER = "score_filter";
export const DATASET_RESET = "dataset_reset";

export type RowKind = "record" | "update";

/** One stored row, as the reader decodes it. */
export interface SegmentRow {
  id: string;
  id_hash: bigint;
  seq: bigint;
  kind: RowKind;
  /** Microseconds since the epoch (UTC). */
  ts: bigint | null;
  session_id: string | null;
  source: string | null;
  tags: string[] | null;
  scores: Record<string, number> | null;
  /** Values are JSON texts. */
  metadata: Record<string, string> | null;
  score_filter: string | null;
  expected_output: string | null;
  payload: string | null;
}

/** Columns in file order. */
export const SEGMENT_COLUMNS = [
  "id",
  "id_hash",
  "seq",
  "kind",
  "ts",
  "session_id",
  "source",
  "tags",
  "scores",
  "metadata",
  "score_filter",
  "expected_output",
  "payload",
] as const;

/** Fields kept in typed columns, not the payload. */
const SPLIT_FIELDS = new Set(["id", "scores", "expected_output", "metadata"]);
/** Flags carried by columns (or the catalog), never stored in `metadata`. */
const FLAG_KEYS = new Set([SCORE_UPDATE, SCORE_FILTER, DATASET_RESET]);

/** First 8 bytes of md5(utf8(id)), big-endian. */
export const idHash = (id: string): bigint =>
  createHash("md5").update(id, "utf8").digest().readBigUInt64BE(0);

/** The bucket of a hash with `bits` bucket bits: its top bits. */
export const bucketOf = (hash: bigint, bits: number): number =>
  bits === 0 ? 0 : Number(hash >> BigInt(64 - bits));

/** The [lo, hi) hash range of `bucket` at `bits` (hi is 2^64 for the last). */
export const bucketRange = (
  bucket: number,
  bits: number,
): { lo: bigint; hi: bigint } => {
  if (bits === 0) return { lo: 0n, hi: 1n << 64n };
  const shift = BigInt(64 - bits);

  return { lo: BigInt(bucket) << shift, hi: BigInt(bucket + 1) << shift };
};

const ISO =
  /^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?)?\s*(Z|z|[+-]\d{2}:?\d{2})?$/;

/**
 * An ISO 8601 timestamp as microseconds since the epoch (UTC), or null.
 * A missing zone is UTC; fractions past microseconds are truncated.
 * `grad_trainer/segments.py::parse_ts` follows the same rule.
 */
export const parseTimestamp = (text: unknown): bigint | null => {
  if (typeof text !== "string") return null;
  const m = ISO.exec(text.trim());
  if (!m) return null;
  const [, y, mo, d, h = "0", mi = "0", s = "0", frac = "", zone] = m;
  const year = Number(y);
  const month = Number(mo) - 1;
  const day = Number(d);
  if (year < 1 || month > 11 || Number(h) > 23 || Number(mi) > 59) return null;
  if (Number(s) > 59) return null;
  // setUTCFullYear: Date.UTC maps years 0-99 to 1900-1999.
  const date = new Date(0);
  date.setUTCFullYear(year, month, day);
  date.setUTCHours(Number(h), Number(mi), Number(s), 0);
  // Reject calendar overflow (2024-02-31 would roll into March).
  if (date.getUTCMonth() !== month || date.getUTCDate() !== day) return null;
  const ms = date.getTime();
  let offsetMinutes = 0;
  if (zone && zone.toUpperCase() !== "Z") {
    const sign = zone.startsWith("-") ? -1 : 1;
    const digits = zone.slice(1).replace(":", "");
    offsetMinutes =
      sign * (Number(digits.slice(0, 2)) * 60 + Number(digits.slice(2, 4)));
  }
  const micros = BigInt((frac + "000000").slice(0, 6));

  return BigInt(ms) * 1000n + micros - BigInt(offsetMinutes) * 60n * 1_000_000n;
};

const isObject = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value);

const stringOrNull = (value: unknown): string | null =>
  typeof value === "string" ? value : null;

/** A wire record as a stored row (`seq`: its arrival position in the segment). */
export const recordToRow = (
  record: DatasetRecord,
  seq: number | bigint,
): SegmentRow => {
  const id = record.id;
  if (!id) throw new Error("A stored record needs an id.");
  const meta = isObject(record.metadata) ? record.metadata : undefined;
  const kind: RowKind = meta?.[SCORE_UPDATE] === true ? "update" : "record";

  let metadata: Record<string, string> | null = null;
  if (meta) {
    metadata = {};
    for (const [key, value] of Object.entries(meta)) {
      if (FLAG_KEYS.has(key) || value === undefined) continue;
      metadata[key] = JSON.stringify(value);
    }
  }
  const tags = meta?.tags;
  const rest: Record<string, unknown> = {};
  for (const [key, value] of Object.entries(record)) {
    if (!SPLIT_FIELDS.has(key) && value !== undefined) rest[key] = value;
  }

  return {
    id,
    id_hash: idHash(id),
    seq: BigInt(seq),
    kind,
    ts: parseTimestamp(record.timestamp),
    session_id: stringOrNull(record.session_id),
    source: stringOrNull(record.source),
    tags:
      Array.isArray(tags) && tags.every((t) => typeof t === "string")
        ? (tags as string[])
        : null,
    scores: record.scores ? { ...record.scores } : null,
    metadata,
    score_filter:
      meta && meta[SCORE_FILTER] !== undefined
        ? JSON.stringify(meta[SCORE_FILTER])
        : null,
    expected_output:
      "expected_output" in record && record.expected_output !== undefined
        ? JSON.stringify(record.expected_output)
        : null,
    payload: Object.keys(rest).length > 0 ? JSON.stringify(rest) : null,
  };
};

/**
 * A stored row as the wire record it was written from. `admitted`: a merged
 * record that passed its score filter, so the rule is not shown.
 */
export const rowToRecord = (
  row: SegmentRow,
  options: { admitted?: boolean } = {},
): DatasetRecord => {
  const record: Record<string, unknown> = { id: row.id };
  if (row.payload !== null) {
    Object.assign(record, JSON.parse(row.payload) as Record<string, unknown>);
  }
  if (row.scores !== null) record.scores = { ...row.scores };
  if (row.expected_output !== null) {
    record.expected_output = JSON.parse(row.expected_output) as unknown;
  }
  const flags: Record<string, unknown> = {};
  if (row.kind === "update") flags[SCORE_UPDATE] = true;
  if (row.score_filter !== null && !options.admitted) {
    flags[SCORE_FILTER] = JSON.parse(row.score_filter) as unknown;
  }
  if (row.metadata !== null || Object.keys(flags).length > 0) {
    const metadata: Record<string, unknown> = {};
    for (const [key, value] of Object.entries(row.metadata ?? {})) {
      metadata[key] = JSON.parse(value) as unknown;
    }
    record.metadata = { ...metadata, ...flags };
  }

  return record as DatasetRecord;
};

const compareHash = (a: SegmentRow, b: SegmentRow): number =>
  a.id_hash < b.id_hash
    ? -1
    : a.id_hash > b.id_hash
      ? 1
      : a.seq < b.seq
        ? -1
        : a.seq > b.seq
          ? 1
          : 0;

/**
 * Ingest segments over this many rows are sorted by (id_hash, seq), so every
 * bucket is a row range; smaller ones keep arrival order (a small push reads
 * back as pushed), and readers filter their hash column instead.
 */
export const SORT_ABOVE_ROWS = 65_536;

/** Footer key marking a segment sorted by (id_hash, seq). */
export const SORTED_KEY = "grad.sorted";

/** Sorts rows by (id_hash, seq) in place. */
export const sortByHash = (rows: SegmentRow[]): SegmentRow[] =>
  rows.sort(compareHash);

const utf8 = (name: string, required = false) => ({
  name,
  type: "BYTE_ARRAY" as const,
  converted_type: "UTF8" as const,
  repetition_type: required ? ("REQUIRED" as const) : ("OPTIONAL" as const),
});

/** The Parquet schema of a segment (flat column list, depth-first). */
export const SEGMENT_SCHEMA = [
  { name: "schema", num_children: SEGMENT_COLUMNS.length },
  utf8("id", true),
  {
    name: "id_hash",
    type: "INT64" as const,
    converted_type: "UINT_64" as const,
    repetition_type: "REQUIRED" as const,
  },
  { name: "seq", type: "INT64" as const, repetition_type: "REQUIRED" as const },
  utf8("kind", true),
  {
    name: "ts",
    type: "INT64" as const,
    converted_type: "TIMESTAMP_MICROS" as const,
    logical_type: {
      type: "TIMESTAMP" as const,
      isAdjustedToUTC: true,
      unit: "MICROS" as const,
    },
    repetition_type: "OPTIONAL" as const,
  },
  utf8("session_id"),
  utf8("source"),
  {
    name: "tags",
    converted_type: "LIST" as const,
    repetition_type: "OPTIONAL" as const,
    num_children: 1,
  },
  { name: "list", repetition_type: "REPEATED" as const, num_children: 1 },
  utf8("element"),
  {
    name: "scores",
    converted_type: "MAP" as const,
    repetition_type: "OPTIONAL" as const,
    num_children: 1,
  },
  { name: "key_value", repetition_type: "REPEATED" as const, num_children: 2 },
  utf8("key", true),
  {
    name: "value",
    type: "DOUBLE" as const,
    repetition_type: "OPTIONAL" as const,
  },
  {
    name: "metadata",
    converted_type: "MAP" as const,
    repetition_type: "OPTIONAL" as const,
    num_children: 1,
  },
  { name: "key_value", repetition_type: "REPEATED" as const, num_children: 2 },
  utf8("key", true),
  utf8("value"),
  utf8("score_filter"),
  utf8("expected_output"),
  utf8("payload"),
];

/** Rows per row group the API writes (small pushes and score parts). */
const ROW_GROUP_ROWS = 65_536;

/**
 * Rows as one Parquet segment (snappy: there is no pure-JS zstd encoder; the
 * maintenance job rewrites segments as zstd when it compacts them). Rows are
 * written in the order given.
 */
export const encodeSegment = (
  rows: readonly SegmentRow[],
  options: { sorted?: boolean; rowGroupRows?: number; pageBytes?: number } = {},
): Uint8Array => {
  const column = <K extends keyof SegmentRow>(name: K) =>
    rows.map((row) => row[name]);
  const buffer = parquetWriteBuffer({
    schema: SEGMENT_SCHEMA,
    codec: "SNAPPY",
    rowGroupSize: options.rowGroupRows ?? ROW_GROUP_ROWS,
    ...(options.pageBytes ? { pageSize: options.pageBytes } : {}),
    statisticsTruncateLength: 64,
    createdBy: `grad-server ${SEGMENT_FORMAT}`,
    kvMetadata: [
      { key: "grad.format", value: SEGMENT_FORMAT },
      ...(options.sorted ? [{ key: SORTED_KEY, value: "id_hash" }] : []),
    ],
    columnData: [
      { name: "id", data: column("id") },
      { name: "id_hash", data: column("id_hash") },
      { name: "seq", data: column("seq") },
      { name: "kind", data: column("kind") },
      { name: "ts", data: column("ts") },
      { name: "session_id", data: column("session_id") },
      { name: "source", data: column("source") },
      { name: "tags", data: column("tags") },
      { name: "scores", data: column("scores") },
      { name: "metadata", data: column("metadata") },
      { name: "score_filter", data: column("score_filter") },
      { name: "expected_output", data: column("expected_output") },
      { name: "payload", data: column("payload") },
    ],
  });

  return new Uint8Array(buffer);
};

/**
 * The logical content hash of records: sha256 of their canonical JSONL in
 * arrival order. Segments are content-addressed by it, so pushing the same
 * records again names the same object.
 */
export const contentSha256 = (records: readonly DatasetRecord[]): string =>
  contentDigest(records).sha256;

/** `contentSha256`, and the size of the records as JSONL (their logical bytes). */
export const contentDigest = (
  records: readonly DatasetRecord[],
): { sha256: string; bytes: number } => {
  const hash = createHash("sha256");
  let bytes = 0;
  for (const record of records) {
    const line = `${JSON.stringify(record)}\n`;
    hash.update(line, "utf8");
    bytes += Buffer.byteLength(line);
  }

  return { sha256: hash.digest("hex"), bytes };
};
