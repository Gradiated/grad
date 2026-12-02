import {
  parquetMetadataAsync,
  parquetReadObjects,
  type AsyncBuffer,
  type FileMetaData,
} from "hyparquet";
import { compressors } from "hyparquet-compressors";

import type { DatasetRecord } from "../contracts.js";
import type { RowKind, SegmentRow } from "./format.js";
import {
  applyRow,
  combineFacts,
  emptyFacts,
  mergedRow,
  passesScoreFilter,
  visibleRecord,
  type Facts,
} from "./merge.js";

/** One stored segment of a read plan. */
export interface SegmentRef {
  key: string;
  /** Stored size (the reader never needs a HEAD). */
  bytes: number;
  rows: number;
}

/**
 * A ready version as readers see it (docs/DATASET_STORAGE.md): per bucket,
 * the base's files (merged, one row per id, time-sorted) and at most one
 * delta file (merged too: one row per id). Only the worker's fold job merges
 * ingest parts; a reader overlays the delta on the base and nothing else.
 */
export interface ReadPlan {
  /** Identifies the plan's files (caches key on it). */
  key: string;
  bits: number;
  /** `base[b]`: bucket b's files in order (empty when there is no base). */
  base: SegmentRef[][];
  /** `delta[b]`: bucket b's delta file, or null. */
  delta: (SegmentRef | null)[];
}

/** Opens a segment's bytes for range reads. */
export type OpenSegment = (ref: SegmentRef) => AsyncBuffer;

export const ROW_COLUMNS = [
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
];
const HEAD_COLUMNS = ["id", "kind", "scores", "expected_output"];

type RawRow = Record<string, unknown>;

const toBigInt = (value: unknown): bigint =>
  typeof value === "bigint" ? value : BigInt(value as number);

const toRow = (raw: RawRow): SegmentRow => {
  const ts = raw.ts;

  return {
    id: raw.id as string,
    id_hash: raw.id_hash === undefined ? 0n : toBigInt(raw.id_hash),
    seq: toBigInt(raw.seq ?? 0),
    kind: (raw.kind ?? "record") as RowKind,
    ts:
      ts instanceof Date
        ? BigInt(ts.getTime()) * 1000n
        : ts === null || ts === undefined
          ? null
          : toBigInt(ts),
    session_id: (raw.session_id ?? null) as string | null,
    source: (raw.source ?? null) as string | null,
    tags: (raw.tags ?? null) as string[] | null,
    scores: (raw.scores ?? null) as Record<string, number> | null,
    metadata: (raw.metadata ?? null) as Record<string, string> | null,
    score_filter: (raw.score_filter ?? null) as string | null,
    expected_output: (raw.expected_output ?? null) as string | null,
    payload: (raw.payload ?? null) as string | null,
  };
};

/** A size-bounded LRU of promises (failed loads are forgotten). */
const lruOf = <V>(max: number) => {
  const cached = new Map<string, Promise<V>>();

  return (key: string, load: () => Promise<V>): Promise<V> => {
    const hit = cached.get(key);
    if (hit) {
      cached.delete(key);
      cached.set(key, hit);
      return hit;
    }
    const loading = load();
    cached.set(key, loading);
    loading.catch(() => cached.delete(key));
    for (const oldest of cached.keys()) {
      if (cached.size <= max) break;
      cached.delete(oldest);
    }

    return loading;
  };
};

/** One id of a bucket's delta: whether it has content, and its facts. */
interface DeltaHead {
  content: boolean;
  facts: Facts;
}

/** Position in a plan's merged order. */
export interface PlanCursor {
  bucket: number;
  /** 0: the bucket's base files; 1: its delta's content rows. */
  phase: 0 | 1;
  /** Base: file index (0 in the delta phase). */
  file: number;
  /** Row in that file. */
  row: number;
}

export const START: PlanCursor = { bucket: 0, phase: 0, file: 0, row: 0 };

/** Rows read at a time. */
const CHUNK = 2048;

/**
 * Reads plans' merged records bucket by bucket: holds one bucket's delta
 * heads (ids, scores, expected outputs; never payloads) and a chunk of rows.
 * Shared by grad-server's pages and the eval worker's full reads.
 */
export const createPlanReader = (options: { open: OpenSegment }) => {
  const footers = lruOf<FileMetaData>(512);
  const deltas = lruOf<Map<string, DeltaHead>>(16);
  const befores = lruOf<Map<string, Facts>>(16);

  const read = async (
    ref: SegmentRef,
    columns: string[],
    rowStart: number,
    rowEnd: number,
  ): Promise<SegmentRow[]> => {
    const file = options.open(ref);
    // Every file read exists (410 for a missing one), even an empty one.
    const metadata = await footers(ref.key, () => parquetMetadataAsync(file));
    if (rowEnd <= rowStart) return [];
    const rows = (await parquetReadObjects({
      file,
      metadata,
      columns,
      rowStart,
      rowEnd,
      compressors,
      useOffsetIndex: true,
    })) as RawRow[];

    return rows.map(toRow);
  };

  async function* chunks(
    ref: SegmentRef,
    columns: string[],
    from = 0,
  ): AsyncGenerator<{ at: number; rows: SegmentRow[] }> {
    if (from >= ref.rows) {
      await read(ref, columns, 0, 0);
      return;
    }
    for (let at = from; at < ref.rows; at += CHUNK) {
      yield {
        at,
        rows: await read(ref, columns, at, Math.min(ref.rows, at + CHUNK)),
      };
    }
  }

  /** A bucket's delta heads (the delta is one row per id). */
  const delta = (
    plan: ReadPlan,
    bucket: number,
  ): Promise<Map<string, DeltaHead>> =>
    deltas(`${plan.key}:${bucket}`, async () => {
      const heads = new Map<string, DeltaHead>();
      const ref = plan.delta[bucket];
      if (!ref) return heads;
      for await (const { rows } of chunks(ref, HEAD_COLUMNS)) {
        for (const row of rows) {
          heads.set(row.id, {
            content: row.kind === "record",
            facts: applyRow(emptyFacts(), row),
          });
        }
      }
      return heads;
    });

  /** The base facts of the ids the delta replaces (for its content phase). */
  const baseFacts = (
    plan: ReadPlan,
    bucket: number,
    heads: Map<string, DeltaHead>,
  ): Promise<Map<string, Facts>> =>
    befores(`${plan.key}:${bucket}`, async () => {
      const out = new Map<string, Facts>();
      if (![...heads.values()].some((h) => h.content)) return out;
      for (const ref of plan.base[bucket] ?? []) {
        for await (const { rows } of chunks(ref, [
          "id",
          "scores",
          "expected_output",
        ])) {
          for (const row of rows) {
            if (heads.get(row.id)?.content) {
              out.set(row.id, applyRow(emptyFacts(), row));
            }
          }
        }
      }
      return out;
    });

  /**
   * Merged visible rows of the plan from `from`, each with the cursor just
   * after it. Order: bucket; its base files in order (a row the delta
   * replaces is skipped); then the delta's content rows in file order.
   */
  async function* rows(
    plan: ReadPlan,
    from: PlanCursor = START,
  ): AsyncGenerator<{ row: SegmentRow; next: PlanCursor }> {
    const buckets = 2 ** plan.bits;
    for (let bucket = from.bucket; bucket < buckets; bucket += 1) {
      const heads = await delta(plan, bucket);
      const start = bucket === from.bucket ? from : { ...START, bucket };

      if (start.phase === 0) {
        const files = plan.base[bucket] ?? [];
        for (let file = start.file; file < files.length; file += 1) {
          const ref = files[file] as SegmentRef;
          const first = file === start.file ? start.row : 0;
          for await (const { at, rows: chunk } of chunks(
            ref,
            ROW_COLUMNS,
            first,
          )) {
            for (const [i, base] of chunk.entries()) {
              const head = heads.get(base.id);
              if (head?.content || base.kind !== "record") continue;
              const facts = head
                ? combineFacts(applyRow(emptyFacts(), base), head.facts)
                : applyRow(emptyFacts(), base);
              const merged = mergedRow(base, facts);
              if (!passesScoreFilter(merged)) continue;
              yield {
                row: merged,
                next: { bucket, phase: 0, file, row: at + i + 1 },
              };
            }
          }
        }
      }

      const ref = plan.delta[bucket];
      if (!ref) continue;
      const before = await baseFacts(plan, bucket, heads);
      const first = start.phase === 1 ? start.row : 0;
      for await (const { at, rows: chunk } of chunks(ref, ROW_COLUMNS, first)) {
        for (const [i, content] of chunk.entries()) {
          // An update: overlaid on its base row above, or pending.
          if (content.kind !== "record") continue;
          const facts = combineFacts(
            before.get(content.id) ?? emptyFacts(),
            applyRow(emptyFacts(), content),
          );
          const merged = mergedRow(content, facts);
          if (!passesScoreFilter(merged)) continue;
          yield {
            row: merged,
            next: { bucket, phase: 1, file: 0, row: at + i + 1 },
          };
        }
      }
    }
  }

  /** Up to `limit` merged records from `cursor`, and the cursor after them. */
  const page = async (
    plan: ReadPlan,
    cursor: PlanCursor,
    limit: number,
  ): Promise<{ records: DatasetRecord[]; next: PlanCursor | null }> => {
    const records: DatasetRecord[] = [];
    if (limit <= 0) return { records, next: cursor };
    for await (const item of rows(plan, cursor)) {
      records.push(visibleRecord(item.row));
      if (records.length >= limit) return { records, next: item.next };
    }

    return { records, next: null };
  };

  return { rows, page, read };
};

export type PlanReader = ReturnType<typeof createPlanReader>;

/** A worker's read plan (`DatasetReadPlan`, presigned URLs as keys) as a ReadPlan. */
export const planFromWire = (
  wire: {
    bucket_bits: number;
    base: Array<{ bucket: number; url: string; bytes: number; rows: number }>;
    deltas: Array<{ bucket: number; url: string; bytes: number; rows: number }>;
  },
  key: string,
): ReadPlan => {
  const buckets = 2 ** wire.bucket_bits;
  const ref = (f: { url: string; bytes: number; rows: number }) => ({
    key: f.url,
    bytes: f.bytes,
    rows: f.rows,
  });

  return {
    key,
    bits: wire.bucket_bits,
    base: Array.from({ length: buckets }, (_, b) =>
      wire.base.filter((f) => f.bucket === b).map(ref),
    ),
    delta: Array.from({ length: buckets }, (_, b) => {
      const d = wire.deltas.find((f) => f.bucket === b);
      return d ? ref(d) : null;
    }),
  };
};
