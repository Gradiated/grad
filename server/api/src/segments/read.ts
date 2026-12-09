import {
  parquetMetadataAsync,
  parquetReadObjects,
  type AsyncBuffer,
  type FileMetaData,
} from "hyparquet";
import { compressors } from "hyparquet-compressors";

import type { DatasetRecord } from "../contracts.js";
import { bucketOf, idHash, type RowKind, type SegmentRow } from "./format.js";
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
const PROBE_COLUMNS = ["id", "kind", "metadata"];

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

/** Rows of base-file id indexes one reader keeps: 8 bytes each. */
const INDEX_ROWS = 4_000_000;
/** Rows apart that one ranged read still covers when reading matches. */
const RUN_GAP = 64;

/** FNV-1a: a cheap 32-bit hash for the id index (collisions are verified). */
const idKey = (id: string): number => {
  let hash = 0x811c9dc5;
  for (let i = 0; i < id.length; i += 1) {
    hash ^= id.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
};

/** A base file's ids as sorted 32-bit keys, each with its row. */
interface IdIndex {
  keys: Uint32Array;
  rows: Uint32Array;
}

/** Rows of `index` whose key matches one of `ids`, ascending. */
const candidateRows = (index: IdIndex, ids: Iterable<string>): number[] => {
  const found = new Set<number>();
  for (const id of ids) {
    const key = idKey(id);
    let lo = 0;
    let hi = index.keys.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (index.keys[mid]! < key) lo = mid + 1;
      else hi = mid;
    }
    for (let i = lo; i < index.keys.length && index.keys[i] === key; i += 1) {
      found.add(index.rows[i]!);
    }
  }

  return [...found].sort((a, b) => a - b);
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
/** Id-column rows read at a time when looking ids up. */
const SCAN_ROWS = 16_384;

/**
 * Reads plans' merged records bucket by bucket: holds one bucket's delta
 * heads (ids, scores, expected outputs; never payloads) and a chunk of rows.
 * It never looks up base rows for the delta's records.
 * Shared by grad-server's pages and the eval worker's full reads.
 */
export const createPlanReader = (options: { open: OpenSegment }) => {
  const footers = lruOf<FileMetaData>(512);
  const deltas = lruOf<Map<string, DeltaHead>>(16);
  // Base files are immutable (keyed by content), so an id index built once
  // serves every later lookup: a probe for ids a file lacks costs no scan.
  const indexes = new Map<string, { rows: number; index: Promise<IdIndex> }>();
  let indexedRows = 0;

  const read = async (
    ref: SegmentRef,
    columns: string[],
    rowStart: number,
    rowEnd: number,
    file = options.open(ref),
  ): Promise<SegmentRow[]> => {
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

  const buildIndex = async (
    ref: SegmentRef,
    file: AsyncBuffer,
  ): Promise<IdIndex> => {
    const keys = new Uint32Array(ref.rows);
    for (let at = 0; at < ref.rows; at += SCAN_ROWS) {
      const rows = await read(
        ref,
        ["id"],
        at,
        Math.min(ref.rows, at + SCAN_ROWS),
        file,
      );
      rows.forEach(({ id }, offset) => {
        keys[at + offset] = idKey(id);
      });
    }
    const order = new Uint32Array(ref.rows);
    for (let row = 0; row < ref.rows; row += 1) order[row] = row;
    order.sort((a, b) => keys[a]! - keys[b]!);

    return { keys: order.map((row) => keys[row]!), rows: order };
  };

  const indexOf = (ref: SegmentRef, file: AsyncBuffer): Promise<IdIndex> => {
    const hit = indexes.get(ref.key);
    if (hit) {
      indexes.delete(ref.key);
      indexes.set(ref.key, hit);
      return hit.index;
    }
    const entry = { rows: ref.rows, index: buildIndex(ref, file) };
    indexes.set(ref.key, entry);
    indexedRows += entry.rows;
    entry.index.catch(() => {
      if (indexes.get(ref.key) !== entry) return;
      indexes.delete(ref.key);
      indexedRows -= entry.rows;
    });
    for (const [key, oldest] of indexes) {
      if (indexedRows <= INDEX_ROWS || key === ref.key) break;
      indexes.delete(key);
      indexedRows -= oldest.rows;
    }

    return entry.index;
  };

  /** Rows of an indexed file with one of `remaining`'s ids (found ones are removed). */
  const indexedRowsOf = async (
    ref: SegmentRef,
    remaining: Set<string>,
    columns: string[],
    file: AsyncBuffer,
  ): Promise<SegmentRow[]> => {
    const positions = candidateRows(await indexOf(ref, file), remaining);
    const matches: SegmentRow[] = [];
    for (let first = 0; first < positions.length; ) {
      let last = first;
      while (
        last + 1 < positions.length &&
        positions[last + 1]! - positions[last]! <= RUN_GAP
      )
        last += 1;
      const start = positions[first]!;
      const wanted = new Set(positions.slice(first, last + 1));
      const rows = await read(ref, columns, start, positions[last]! + 1, file);
      rows.forEach((row, offset) => {
        if (wanted.has(start + offset) && remaining.delete(row.id))
          matches.push(row);
      });
      first = last + 1;
    }

    return matches;
  };

  const matchingRows = async (
    ref: SegmentRef,
    remaining: Set<string>,
    columns: string[],
    { indexed = false }: { indexed?: boolean } = {},
  ): Promise<SegmentRow[]> => {
    const source = options.open(ref);
    const ranges = new Map<string, Promise<ArrayBuffer>>();
    const maxCached = 8 * 1024 * 1024;
    let cached = 0;
    const file: AsyncBuffer = {
      byteLength: source.byteLength,
      slice: async (start, end = source.byteLength) => {
        const key = `${start}:${end}`;
        const found = ranges.get(key);
        if (found) return found;
        const bytes = end - start;
        const data = Promise.resolve(source.slice(start, end));
        if (bytes <= maxCached) {
          if (cached + bytes > maxCached) {
            ranges.clear();
            cached = 0;
          }
          ranges.set(key, data);
          cached += bytes;
        }
        return data;
      },
    };
    if (indexed && ref.rows <= INDEX_ROWS)
      return indexedRowsOf(ref, remaining, columns, file);
    const matches: SegmentRow[] = [];
    for (let at = 0; at < ref.rows; at += SCAN_ROWS) {
      const rows = await read(
        ref,
        ["id"],
        at,
        Math.min(ref.rows, at + SCAN_ROWS),
        file,
      );
      const positions = rows.flatMap(({ id }, index) =>
        remaining.delete(id) ? [at + index] : [],
      );

      if (columns === PROBE_COLUMNS && positions.length > 1) {
        const first = positions[0]!;
        const wanted = new Set(positions);
        const rows = await read(
          ref,
          columns,
          first,
          positions.at(-1)! + 1,
          file,
        );
        matches.push(...rows.filter((_, offset) => wanted.has(first + offset)));
        if (remaining.size === 0) break;
        continue;
      }

      for (let first = 0; first < positions.length; ) {
        let last = first + 1;
        while (positions[last] === positions[first]! + last - first) last += 1;
        matches.push(
          ...(await read(
            ref,
            columns,
            positions[first]!,
            positions[last - 1]! + 1,
            file,
          )),
        );
        first = last;
      }
      if (remaining.size === 0) break;
    }

    return matches;
  };

  /**
   * The merged rows of `ids`. `provisional` reads them as `rows` does: a
   * delta record as the delta has it, without its base row's scores (docs/
   * DATASET_STORAGE.md, "Provisional reads"); otherwise base and delta merge
   * exactly (what a provider sync merges with).
   */
  const byIds = async (
    plan: ReadPlan,
    ids: readonly string[],
    {
      metadataOnly = false,
      provisional = false,
    }: { metadataOnly?: boolean; provisional?: boolean } = {},
  ): Promise<SegmentRow[]> => {
    const buckets = new Map<number, Set<string>>();
    for (const id of ids) {
      const bucket = bucketOf(idHash(id), plan.bits);
      const wanted = buckets.get(bucket) ?? new Set<string>();
      wanted.add(id);
      buckets.set(bucket, wanted);
    }

    const columns = metadataOnly ? PROBE_COLUMNS : ROW_COLUMNS;
    const records = new Map<string, SegmentRow>();
    for (const [bucket, wanted] of buckets) {
      const remaining = new Set(wanted);
      for (const ref of plan.base[bucket] ?? []) {
        for (const row of await matchingRows(ref, remaining, columns, {
          indexed: true,
        })) {
          records.set(row.id, row);
        }
        if (remaining.size === 0) break;
      }

      const ref = plan.delta[bucket];
      if (!ref) continue;
      for (const row of await matchingRows(ref, wanted, columns, {
        indexed: true,
      })) {
        const base = records.get(row.id);
        if (!base || (provisional && row.kind === "record")) {
          records.set(row.id, row);
          continue;
        }
        const facts = applyRow(applyRow(emptyFacts(), base), row);
        records.set(
          row.id,
          mergedRow(row.kind === "record" ? row : base, facts),
        );
      }
    }

    return [...records.values()];
  };

  /** Which of `ids` (all in `bucket`) the bucket's base files hold (id index reads). */
  const baseIdsOf = async (
    plan: ReadPlan,
    bucket: number,
    ids: readonly string[],
  ): Promise<Set<string>> => {
    const found = new Set<string>();
    const remaining = new Set(ids);
    for (const ref of plan.base[bucket] ?? []) {
      if (remaining.size === 0) break;
      for (const row of await matchingRows(ref, remaining, ["id"], {
        indexed: true,
      })) {
        found.add(row.id);
      }
    }

    return found;
  };

  /**
   * Merged visible rows of the plan from `from`, each with the cursor just
   * after it. Order: bucket; its base files in order (a row the delta
   * replaces is skipped); then the delta's content rows in file order.
   */
  async function* rows(
    plan: ReadPlan,
    from: PlanCursor = START,
    { includeHidden = false }: { includeHidden?: boolean } = {},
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
              if (head?.content || (!includeHidden && base.kind !== "record"))
                continue;
              const facts = head
                ? combineFacts(applyRow(emptyFacts(), base), head.facts)
                : applyRow(emptyFacts(), base);
              const merged = mergedRow(base, facts);
              if (!includeHidden && !passesScoreFilter(merged)) continue;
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
      // With hidden rows, a delta update of a base id was overlaid on that
      // base row above, even when an earlier page did it (a resumed cursor):
      // only the others are yielded on their own.
      const overlaid = includeHidden
        ? await baseIdsOf(
            plan,
            bucket,
            [...heads].flatMap(([id, head]) => (head.content ? [] : [id])),
          )
        : null;
      const first = start.phase === 1 ? start.row : 0;
      for await (const { at, rows: chunk } of chunks(ref, ROW_COLUMNS, first)) {
        for (const [i, content] of chunk.entries()) {
          // An update: overlaid on its base row above, or pending. A record is read as the
          // delta has it (no base lookup): score names only the base has show again after
          // the next major fold (docs/DATASET_STORAGE.md, "Provisional reads").
          if (
            content.kind !== "record" &&
            (!includeHidden || overlaid?.has(content.id))
          )
            continue;
          const merged = mergedRow(content, applyRow(emptyFacts(), content));
          if (!includeHidden && !passesScoreFilter(merged)) continue;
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
    includeRaw = false,
  ): Promise<{ records: DatasetRecord[]; next: PlanCursor | null }> => {
    const records: DatasetRecord[] = [];
    if (limit <= 0) return { records, next: cursor };
    for await (const item of rows(plan, cursor)) {
      records.push(visibleRecord(item.row, includeRaw));
      if (records.length >= limit) return { records, next: item.next };
    }

    return { records, next: null };
  };

  return { rows, page, read, byIds };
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

  // One pass over the files, not one per bucket (1,024 buckets x thousands of files).
  const base: Array<Array<ReturnType<typeof ref>>> = Array.from(
    { length: buckets },
    () => [],
  );
  for (const f of wire.base) base[f.bucket]?.push(ref(f));
  const delta: Array<ReturnType<typeof ref> | null> = Array.from(
    { length: buckets },
    () => null,
  );
  for (const f of wire.deltas) {
    if (f.bucket < buckets && delta[f.bucket] === null)
      delta[f.bucket] = ref(f);
  }

  return { key, bits: wire.bucket_bits, base, delta };
};
