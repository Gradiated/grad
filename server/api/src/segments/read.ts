import {
  parquetMetadataAsync,
  parquetReadObjects,
  type AsyncBuffer,
  type FileMetaData,
} from "hyparquet";
import { compressors } from "hyparquet-compressors";

import type { DatasetRecord } from "../contracts.js";
import {
  bucketRange,
  SORTED_KEY,
  type RowKind,
  type SegmentRow,
} from "./format.js";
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
 * What a reader needs to read a version (docs/DATASET_STORAGE.md, "Resolving
 * version N"): the base files of each bucket (merged, one row per id, in
 * order) and the delta segments after the base, in ingestion order (each
 * sorted by id_hash). With no compaction, `bits` is 0 and every part is a
 * delta.
 */
export interface ReadPlan {
  /** Identifies the plan's segments (caches key on it). */
  key: string;
  bits: number;
  /** `base[b]`: bucket b's files; empty when there is no base. */
  base: SegmentRef[][];
  deltas: SegmentRef[];
}

/** Opens a segment's bytes for range reads. */
export type OpenSegment = (ref: SegmentRef) => AsyncBuffer;

/**
 * A bucket's delta holds more rows than this reader keeps in memory (the
 * API, between a very large push or import and its compaction).
 */
export class DeltaTooLarge extends Error {
  constructor(readonly rows: number) {
    super(
      `This dataset version has ${rows} rows waiting for compaction in one bucket; it can be read once its maintenance job compacts it.`,
    );
    this.name = "DeltaTooLarge";
  }
}

const HEAD_COLUMNS = [
  "id",
  "id_hash",
  "seq",
  "kind",
  "scores",
  "expected_output",
];
const ROW_COLUMNS = [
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

/** An LRU of parsed footers (segments never change). */
const footerCache = (maxEntries = 512) => {
  const cache = lruOf<FileMetaData>(maxEntries);

  return (key: string, file: AsyncBuffer): Promise<FileMetaData> =>
    cache(key, () => parquetMetadataAsync(file));
};

/** Where an id's latest delta content row is. */
interface DeltaEntry {
  /** Delta segment index and row, or -1 when the id has no delta content. */
  segment: number;
  row: number;
  facts: Facts;
}

export interface BucketDelta {
  entries: Map<string, DeltaEntry>;
  /** Per delta segment, the bucket's rows in file order. */
  rows: number[][];
  /** Ids the delta has content for. */
  contentIds: number;
  total: number;
}

/** Position in a plan's merged order. */
export interface PlanCursor {
  bucket: number;
  /** 0: the bucket's base files; 1: its delta content. */
  phase: 0 | 1;
  /** Base: file index; delta: segment index. */
  file: number;
  /** Base: row in the file; delta: index into the segment's bucket rows. */
  row: number;
}

export const START: PlanCursor = { bucket: 0, phase: 0, file: 0, row: 0 };

/** Rows read at a time. */
const CHUNK = 2048;

export interface PlanReaderOptions {
  open: OpenSegment;
  /** Delta rows one bucket may hold in memory (DeltaTooLarge past it). */
  maxDeltaRows?: number;
  /** Cached bucket deltas (by plan and bucket). */
  deltaCacheEntries?: number;
}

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

/** Contiguous runs of ascending row indices: [start, end) pairs. */
const runs = (rows: readonly number[]): Array<[number, number]> => {
  const out: Array<[number, number]> = [];
  for (const row of rows) {
    const last = out.at(-1);
    if (last && last[1] === row) last[1] = row + 1;
    else out.push([row, row + 1]);
  }

  return out;
};

/**
 * Reads plans' merged records bucket by bucket, holding one bucket's delta
 * heads (ids, scores, expected outputs: never payloads) and a chunk of rows.
 * Shared by grad-server's pages and the eval worker's full reads.
 */
export const createPlanReader = (options: PlanReaderOptions) => {
  const footers = footerCache();
  const maxDeltaRows = options.maxDeltaRows ?? Number.POSITIVE_INFINITY;
  const deltas = lruOf<BucketDelta>(options.deltaCacheEntries ?? 64);
  const hashColumns = lruOf<BigUint64Array>(64);
  const befores = lruOf<Map<string, Facts>>(16);

  const open = (ref: SegmentRef) => {
    const file = options.open(ref);

    return { file, metadata: footers(ref.key, file) };
  };

  const read = async (
    ref: SegmentRef,
    columns: string[],
    rowStart: number,
    rowEnd: number,
  ): Promise<SegmentRow[]> => {
    if (rowEnd <= rowStart) return [];
    const { file, metadata } = open(ref);
    const rows = (await parquetReadObjects({
      file,
      metadata: await metadata,
      columns,
      rowStart,
      rowEnd,
      compressors,
      useOffsetIndex: true,
    })) as RawRow[];

    return rows.map(toRow);
  };

  /** Selected rows (ascending) of a segment, read run by run in chunks. */
  async function* readRows(
    ref: SegmentRef,
    columns: string[],
    rows: readonly number[],
  ): AsyncGenerator<{ index: number; row: SegmentRow }> {
    let index = 0;
    for (const [start, end] of runs(rows)) {
      for (let from = start; from < end; from += CHUNK) {
        const chunk = await read(
          ref,
          columns,
          from,
          Math.min(end, from + CHUNK),
        );
        for (const row of chunk) {
          yield { index, row };
          index += 1;
        }
      }
    }
  }

  const isSorted = async (ref: SegmentRef): Promise<boolean> => {
    const md = await open(ref).metadata;

    return Boolean(
      md.key_value_metadata?.some(
        (kv) => kv.key === SORTED_KEY && kv.value === "id_hash",
      ),
    );
  };

  /** Rows of a segment whose id_hash is in [lo, hi), ascending. */
  const bucketRows = async (
    ref: SegmentRef,
    lo: bigint,
    hi: bigint,
  ): Promise<number[]> => {
    if (lo === 0n && hi === 1n << 64n) {
      return Array.from({ length: ref.rows }, (_, i) => i);
    }
    const { file, metadata } = open(ref);
    const md = await metadata;
    if (!(await isSorted(ref))) {
      // A small segment in arrival order: filter its (cached) hash column.
      const hashes = await hashColumns(ref.key, async () => {
        const raw = (await parquetReadObjects({
          file,
          metadata: md,
          columns: ["id_hash"],
          compressors,
        })) as RawRow[];
        return BigUint64Array.from(raw.map((r) => toBigInt(r.id_hash)));
      });
      const out: number[] = [];
      for (let i = 0; i < hashes.length; i += 1) {
        const h = hashes[i] as bigint;
        if (h >= lo && h < hi) out.push(i);
      }
      return out;
    }

    const column = md.schema.findIndex((s) => s.name === "id_hash") - 1;
    let start = -1;
    let end = -1;
    let first = 0;
    for (const group of md.row_groups) {
      const rows = Number(group.num_rows);
      const stats = group.columns[column]?.meta_data?.statistics;
      const min = stats?.min_value as bigint | undefined;
      const max = stats?.max_value as bigint | undefined;
      const overlaps =
        min === undefined || max === undefined || (max >= lo && min < hi);
      if (overlaps) {
        if (start < 0) start = first;
        end = first + rows;
      }
      first += rows;
    }
    if (start < 0) return [];

    // Narrow to the exact rows inside the candidate row groups.
    const hashes = (await parquetReadObjects({
      file,
      metadata: md,
      columns: ["id_hash"],
      rowStart: start,
      rowEnd: end,
      compressors,
    })) as RawRow[];
    let a = 0;
    while (a < hashes.length && toBigInt(hashes[a]?.id_hash) < lo) a += 1;
    let b = hashes.length;
    while (b > a && toBigInt(hashes[b - 1]?.id_hash) >= hi) b -= 1;

    return Array.from({ length: b - a }, (_, i) => start + a + i);
  };

  /** The bucket's delta heads, folded in ingestion order. */
  const loadDelta = async (
    plan: ReadPlan,
    bucket: number,
  ): Promise<BucketDelta> => {
    const { lo, hi } = bucketRange(bucket, plan.bits);
    const entries = new Map<string, DeltaEntry>();
    const perSegment: number[][] = [];
    let total = 0;
    for (const ref of plan.deltas) {
      const rows = await bucketRows(ref, lo, hi);
      perSegment.push(rows);
      total += rows.length;
      if (total > maxDeltaRows) throw new DeltaTooLarge(total);
    }
    // Ingestion order: segment by segment, and by seq within one (a sorted
    // segment keeps an id's rows in seq order, which is all the fold needs).
    for (const [segment, ref] of plan.deltas.entries()) {
      const rows = perSegment[segment] as number[];
      for await (const { index, row: head } of readRows(
        ref,
        HEAD_COLUMNS,
        rows,
      )) {
        const entry = entries.get(head.id) ?? {
          segment: -1,
          row: -1,
          facts: emptyFacts(),
        };
        applyRow(entry.facts, head);
        if (head.kind === "record") {
          entry.segment = segment;
          entry.row = rows[index] as number;
        }
        entries.set(head.id, entry);
      }
    }
    let contentIds = 0;
    for (const entry of entries.values())
      if (entry.segment >= 0) contentIds += 1;

    return { entries, rows: perSegment, contentIds, total };
  };

  const delta = (plan: ReadPlan, bucket: number): Promise<BucketDelta> =>
    deltas(`${plan.key}:${bucket}`, () => loadDelta(plan, bucket));

  /**
   * The base facts of the ids the delta replaces, for its content phase (one
   * read of the base's narrow columns, cached with the bucket).
   */
  const baseFacts = (
    plan: ReadPlan,
    bucket: number,
    d: BucketDelta,
  ): Promise<Map<string, Facts>> =>
    befores(`${plan.key}:${bucket}`, async () => {
      const out = new Map<string, Facts>();
      if (d.contentIds === 0) return out;
      for (const ref of plan.base[bucket] ?? []) {
        for (let from = 0; from < ref.rows; from += CHUNK * 8) {
          const heads = await read(
            ref,
            ["id", "scores", "expected_output"],
            from,
            Math.min(ref.rows, from + CHUNK * 8),
          );
          for (const head of heads) {
            const entry = d.entries.get(head.id);
            if (entry && entry.segment >= 0) {
              out.set(head.id, applyRow(emptyFacts(), head));
            }
          }
        }
      }
      return out;
    });

  /**
   * Merged visible rows of the plan from `cursor`, each with the cursor just
   * after it. Order: bucket; its base files in order; then its delta
   * segments in ingestion order, each id at its latest content row.
   */
  async function* rows(
    plan: ReadPlan,
    from: PlanCursor = START,
  ): AsyncGenerator<{ row: SegmentRow; next: PlanCursor }> {
    const buckets = 2 ** plan.bits;
    for (let bucket = from.bucket; bucket < buckets; bucket += 1) {
      const d = await delta(plan, bucket);
      const start = bucket === from.bucket ? from : { ...START, bucket };

      if (start.phase === 0) {
        const files = plan.base[bucket] ?? [];
        for (let file = start.file; file < files.length; file += 1) {
          const ref = files[file] as SegmentRef;
          let row = file === start.file ? start.row : 0;
          while (row < ref.rows) {
            const chunk = await read(
              ref,
              ROW_COLUMNS,
              row,
              Math.min(ref.rows, row + CHUNK),
            );
            for (const base of chunk) {
              row += 1;
              const entry = d.entries.get(base.id);
              if (entry && entry.segment >= 0) continue; // newer content in the delta
              if (base.kind !== "record") continue; // pending: no content yet
              const facts = entry
                ? combineFacts(applyRow(emptyFacts(), base), entry.facts)
                : applyRow(emptyFacts(), base);
              const merged = mergedRow(base, facts);
              if (!passesScoreFilter(merged)) continue;
              yield { row: merged, next: { bucket, phase: 0, file, row } };
            }
          }
        }
      }

      if (d.contentIds === 0) continue;
      const before = await baseFacts(plan, bucket, d);
      const first = start.phase === 1 ? start.file : 0;
      for (let segment = first; segment < plan.deltas.length; segment += 1) {
        const ref = plan.deltas[segment] as SegmentRef;
        const all = d.rows[segment] as number[];
        const skip = segment === first && start.phase === 1 ? start.row : 0;
        const wanted = all.slice(skip);
        for await (const { index, row: content } of readRows(
          ref,
          ROW_COLUMNS,
          wanted,
        )) {
          const at = skip + index;
          const entry = d.entries.get(content.id);
          if (
            content.kind !== "record" ||
            !entry ||
            entry.segment !== segment ||
            entry.row !== all[at]
          ) {
            continue; // not this id's latest content
          }
          const facts = combineFacts(
            before.get(content.id) ?? emptyFacts(),
            entry.facts,
          );
          const merged = mergedRow(content, facts);
          if (!passesScoreFilter(merged)) continue;
          yield {
            row: merged,
            next: { bucket, phase: 1, file: segment, row: at + 1 },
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

  return { rows, page, delta, read, bucketRows };
};

export type PlanReader = ReturnType<typeof createPlanReader>;
