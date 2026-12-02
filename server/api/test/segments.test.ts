import { readFileSync, writeFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

import type { DatasetRecord } from "../src/contracts.js";
import {
  bucketOf,
  bucketRange,
  encodeSegment,
  idHash,
  parseTimestamp,
  recordToRow,
  rowToRecord,
  sortByHash,
  type SegmentRow,
} from "../src/segments/format.js";
import { mergeRows, visibleRecord } from "../src/segments/merge.js";
import {
  createPlanReader,
  DeltaTooLarge,
  START,
  type PlanCursor,
  type ReadPlan,
  type SegmentRef,
} from "../src/segments/read.js";

const FIXTURES = new URL(
  "../../trainer/tests/fixtures/segments/",
  import.meta.url,
);
const fixture = (name: string) => new URL(name, FIXTURES);

/** Segments held in memory, opened like the API opens S3 objects. */
const memorySegments = () => {
  const files = new Map<string, Uint8Array>();
  const open = (ref: SegmentRef) => {
    const bytes = files.get(ref.key);
    if (!bytes) throw new Error(`no segment ${ref.key}`);
    return {
      byteLength: bytes.byteLength,
      slice: (start: number, end?: number) =>
        bytes.buffer.slice(
          bytes.byteOffset + start,
          bytes.byteOffset + (end ?? bytes.byteLength),
        ) as ArrayBuffer,
    };
  };
  const add = (key: string, bytes: Uint8Array, rows: number): SegmentRef => {
    files.set(key, bytes);
    return { key, bytes: bytes.byteLength, rows };
  };

  return { open, add };
};

const ingest = (
  segs: ReturnType<typeof memorySegments>,
  key: string,
  records: DatasetRecord[],
  sorted = false,
): SegmentRef => {
  const rows = records.map((r, i) => recordToRow(r, i));
  if (sorted) sortByHash(rows);
  return segs.add(key, encodeSegment(rows, { sorted }), rows.length);
};

const readAll = async (
  reader: ReturnType<typeof createPlanReader>,
  plan: ReadPlan,
): Promise<DatasetRecord[]> => {
  const out: DatasetRecord[] = [];
  for await (const { row } of reader.rows(plan)) out.push(visibleRecord(row));
  return out;
};

const RECORDS: DatasetRecord[] = [
  {
    id: "a",
    messages: [{ role: "user", content: "hé" }],
    timestamp: "2024-01-02T03:04:05.123456Z",
    scores: { x: 1 },
    metadata: { env: "prod", n: 3, tags: ["t"], nested: { k: [1, null] } },
  },
  {
    id: "b",
    metadata: { score_update: true },
    scores: { y: 0.5 },
    expected_output: null,
  },
  {
    id: "c",
    prompt: "p",
    chosen: "c",
    rejected: "r",
    metadata: { score_filter: { min_score: 0.5 } },
  },
  {
    id: "d",
    schema: "grad.trajectory/1",
    input: { messages: [] },
    output: null,
    metadata: {},
  },
  { id: "e", scores: {} },
];

describe("dataset segments", () => {
  it("round-trips records exactly through Parquet", async () => {
    const segs = memorySegments();
    const ref = ingest(segs, "s", RECORDS);
    const reader = createPlanReader({ open: segs.open });
    const rows = await reader.read(
      ref,
      [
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
      ],
      0,
      ref.rows,
    );

    expect(rows.map((row) => rowToRecord(row))).toEqual(RECORDS);
    expect(rows[0]?.ts).toBe(1704164645123000n); // hyparquet reads Dates (ms)
    expect(rows[1]?.kind).toBe("update");
  });

  it("hashes ids and parses timestamps like grad_trainer.segments", () => {
    expect(idHash("a")).toBe(0x0cc175b9c0f1b6a8n);
    expect(bucketOf(1n << 63n, 1)).toBe(1);
    expect(bucketRange(1, 2)).toEqual({ lo: 1n << 62n, hi: 2n << 62n });
    expect(bucketRange(0, 0)).toEqual({ lo: 0n, hi: 1n << 64n });
    const cases: Array<[unknown, bigint | null]> = [
      ["2024-01-02T03:04:05Z", 1704164645000000n],
      ["2024-01-02T03:04:05.1234567+01:00", 1704164645123456n - 3600000000n],
      ["2024-01-02", 1704153600000000n],
      ["2024-01-02 03:04", 1704164640000000n],
      ["0024-01-01T00:00:00Z", -61409836800000000n],
      ["2024-02-30T00:00:00Z", null],
      ["yesterday", null],
      [null, null],
    ];
    for (const [text, micros] of cases) {
      expect([text, parseTimestamp(text)]).toEqual([text, micros]);
    }
  });

  it("reads a version Python wrote (a bucketed base and deltas) in merged order", async () => {
    const plan = JSON.parse(readFileSync(fixture("py_plan.json"), "utf8")) as {
      bits: number;
      base: Array<Array<{ file: string; rows: number }>>;
      deltas: Array<{ file: string; rows: number }>;
    };
    const expected = JSON.parse(
      readFileSync(fixture("py_expected.json"), "utf8"),
    ) as DatasetRecord[];
    const segs = memorySegments();
    const load = (f: { file: string; rows: number }) =>
      segs.add(f.file, new Uint8Array(readFileSync(fixture(f.file))), f.rows);
    const read: ReadPlan = {
      key: "py",
      bits: plan.bits,
      base: plan.base.map((files) => files.map(load)),
      deltas: plan.deltas.map(load),
    };
    const reader = createPlanReader({ open: segs.open });

    expect(await readAll(reader, read)).toEqual(expected);

    // Page by page with cursors, from a fresh reader each time.
    const paged: DatasetRecord[] = [];
    let cursor: PlanCursor | null = START;
    while (cursor) {
      const page = await createPlanReader({ open: segs.open }).page(
        read,
        cursor,
        7,
      );
      paged.push(...page.records);
      cursor = page.next;
    }
    expect(paged).toEqual(expected);

    await expect(
      readAll(createPlanReader({ open: segs.open, maxDeltaRows: 50 }), read),
    ).rejects.toBeInstanceOf(DeltaTooLarge);
  });

  it("merges deltas like the reference merge, sorted or in arrival order", async () => {
    const records: DatasetRecord[] = [];
    let seed = 3;
    const rand = () => {
      seed = (seed * 1103515245 + 12345) % 2 ** 31;
      return seed / 2 ** 31;
    };
    for (let i = 0; i < 900; i += 1) {
      const id = `r${Math.floor(rand() * 200)}`;
      if (rand() < 0.35) {
        records.push({
          id,
          metadata: { score_update: true },
          scores: { [["a", "b"][Math.floor(rand() * 2)] as string]: rand() },
          ...(rand() < 0.3 ? { expected_output: `fix ${i}` } : {}),
        });
      } else {
        records.push({
          id,
          prompt: `p${i}`,
          ...(rand() < 0.5 ? { scores: { a: rand() } } : {}),
          ...(rand() < 0.2
            ? { metadata: { score_filter: { min_score: 0.4 } } }
            : {}),
        });
      }
    }
    const reference = mergeRows(
      records.map((r, i) => recordToRow(r, i) as SegmentRow),
    ).map(visibleRecord);
    const segs = memorySegments();
    const chunks = [0, 300, 600].map((at) => records.slice(at, at + 300));

    const arrival: ReadPlan = {
      key: "arrival",
      bits: 0,
      base: [[]],
      deltas: chunks.map((c, i) => ingest(segs, `u${i}`, c)),
    };
    expect(
      await readAll(createPlanReader({ open: segs.open }), arrival),
    ).toEqual(reference);

    const byId = (rs: DatasetRecord[]) =>
      new Map(rs.map((r) => [r.id as string, r]));
    for (const bits of [0, 2]) {
      const sorted: ReadPlan = {
        key: `sorted${bits}`,
        bits,
        base: Array.from({ length: 2 ** bits }, () => []),
        deltas: chunks.map((c, i) => ingest(segs, `s${i}`, c, true)),
      };
      expect(
        byId(await readAll(createPlanReader({ open: segs.open }), sorted)),
      ).toEqual(byId(reference));
    }
  });

  it("writes the segment grad_trainer reads (fixtures/segments/ts_segment.parquet)", () => {
    const rows = RECORDS.map((r, i) => recordToRow(r, i));
    const bytes = encodeSegment(rows);
    if (process.env.GRAD_UPDATE_FIXTURES === "1") {
      writeFileSync(fixture("ts_segment.parquet"), bytes);
      writeFileSync(
        fixture("ts_records.json"),
        `${JSON.stringify(RECORDS, null, 1)}\n`,
      );
    }
    expect(
      JSON.parse(readFileSync(fixture("ts_records.json"), "utf8")),
    ).toEqual(RECORDS);
    expect(Buffer.from(readFileSync(fixture("ts_segment.parquet")))).toEqual(
      Buffer.from(bytes),
    );
  });
});
