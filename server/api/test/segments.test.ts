import { readFileSync, writeFileSync } from "node:fs";
import { gunzipSync, gzipSync } from "node:zlib";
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
import { passesScoreFilter, visibleRecord } from "../src/segments/merge.js";
import {
  createPlanReader,
  START,
  type PlanCursor,
  type ReadPlan,
  type SegmentRef,
} from "../src/segments/read.js";
import { mergeRows, provisionalRows } from "./fixtures/merge-reference.js";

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

  it("reads a version Python folded (a bucketed base and a delta) in merged order", async () => {
    const plan = JSON.parse(readFileSync(fixture("py_plan.json"), "utf8")) as {
      bits: number;
      base: Array<Array<{ file: string; rows: number }>>;
      delta: Array<{ file: string; rows: number } | null>;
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
      delta: plan.delta.map((f) => (f ? load(f) : null)),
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
  });

  it("overlays a merged delta like the reference merge", async () => {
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
    const rows = records.map((r, i) => recordToRow(r, i) as SegmentRow);
    const reference = mergeRows(rows).map((row) => visibleRecord(row));
    const byId = (rs: DatasetRecord[]) =>
      new Map(rs.map((r) => [r.id as string, r]));
    // The first half folded into a base, the second into a delta over it.
    const half = rows.slice(0, 450);
    const base = mergeRows(half, { keepAll: true });
    const delta = mergeRows(rows.slice(450), { keepAll: true });
    const segs = memorySegments();
    const plan: ReadPlan = {
      key: "overlay",
      bits: 0,
      base: [[segs.add("base", encodeSegment(base), base.length)]],
      delta: [segs.add("delta", encodeSegment(delta), delta.length)],
    };
    // Before the next major fold, a record re-sent in the delta is read as the delta has it.
    const provisional = provisionalRows(half, rows.slice(450)).map((row) =>
      visibleRecord(row),
    );
    expect(byId(provisional)).not.toEqual(byId(reference));
    expect(
      byId(await readAll(createPlanReader({ open: segs.open }), plan)),
    ).toEqual(byId(provisional));
    // An exact lookup by id reads each record as the listing does; a provider
    // sync's lookup merges base and delta exactly.
    const ids = [...new Set(rows.map((row) => row.id))];
    const lookup = async (provisional: boolean) =>
      byId(
        (
          await createPlanReader({ open: segs.open }).byIds(plan, ids, {
            provisional,
          })
        )
          .filter((row) => row.kind === "record" && passesScoreFilter(row))
          .map((row) => visibleRecord(row)),
      );
    expect(await lookup(true)).toEqual(byId(provisional));
    expect(await lookup(false)).toEqual(byId(reference));
    // A major fold (base and delta merged) restores the exact merge.
    expect(
      byId(mergeRows([...base, ...delta]).map((row) => visibleRecord(row))),
    ).toEqual(byId(reference));
  });

  it("loads only the requested hash bucket and preserves score overlays", async () => {
    const id = "r1";
    const content = recordToRow(
      { id, prompt: "hello", raw: { version: 1 }, scores: { first: 1 } },
      0,
    );
    const update = recordToRow(
      { id, metadata: { score_update: true }, scores: { late: 2 } },
      0,
    );
    const segs = memorySegments();
    const bucket = Number(content.id_hash >> 63n);
    const plan: ReadPlan = {
      key: "target",
      bits: 1,
      base: [[], []],
      delta: [null, null],
    };
    plan.base[bucket] = [segs.add("base", encodeSegment([content]), 1)];
    plan.base[1 - bucket] = [{ key: "unreadable", bytes: 1, rows: 1 }];
    plan.delta[bucket] = segs.add("delta", encodeSegment([update]), 1);
    const reader = createPlanReader({ open: segs.open });

    const [head] = await reader.byIds(plan, [id, id], { metadataOnly: true });
    expect(head).toMatchObject({
      id,
      payload: null,
      scores: null,
    });
    const [row] = await reader.byIds(plan, [id]);
    expect(visibleRecord(row!, true)).toMatchObject({
      id,
      prompt: "hello",
      raw: { version: 1 },
      scores: { first: 1, late: 2 },
    });
    expect(visibleRecord(row!)).not.toHaveProperty("raw");
  });

  it("resumes a replay with hidden rows from any cursor without repeating overlaid updates", async () => {
    const segs = memorySegments();
    const row = (record: DatasetRecord, seq: number) =>
      recordToRow(record, seq);
    const base = [
      row({ id: "a", prompt: "pa", scores: { x: 1 } }, 0),
      row({ id: "b", prompt: "pb" }, 1),
    ];
    const delta = [
      row({ id: "a", metadata: { score_update: true }, scores: { y: 2 } }, 0),
      row({ id: "p", metadata: { score_update: true }, scores: { z: 3 } }, 1),
      row({ id: "c", prompt: "pc" }, 2),
    ];
    const plan: ReadPlan = {
      key: "resume",
      bits: 0,
      base: [[segs.add("base", encodeSegment(base), base.length)]],
      delta: [segs.add("delta", encodeSegment(delta), delta.length)],
    };
    const reader = createPlanReader({ open: segs.open });
    const all: Array<{ id: string; kind: string; next: PlanCursor }> = [];
    for await (const { row: r, next } of reader.rows(plan, START, {
      includeHidden: true,
    })) {
      all.push({ id: r.id, kind: r.kind, next });
    }
    // a's update is overlaid on a; p's (no base row) is yielded on its own.
    expect(all.map(({ id, kind }) => `${id}:${kind}`)).toEqual([
      "a:record",
      "b:record",
      "p:update",
      "c:record",
    ]);
    // Paged one row at a time, every resume (phase 1 included) yields the rest.
    for (const [i, item] of all.entries()) {
      const rest: string[] = [];
      for await (const { row: r } of reader.rows(plan, item.next, {
        includeHidden: true,
      })) {
        rest.push(r.id);
      }
      expect(rest).toEqual(all.slice(i + 1).map(({ id }) => id));
    }
  });

  it("indexes a base file's ids once, so later probes for missing ids read no rows", async () => {
    const rows = Array.from({ length: 5_000 }, (_, i) =>
      recordToRow({ id: `trace-${i}`, prompt: `p${i}` }, i),
    ).sort((a, b) => (a.id_hash < b.id_hash ? -1 : 1));
    const segs = memorySegments();
    const ref = segs.add("indexed-base", encodeSegment(rows), rows.length);
    let slices = 0;
    const reader = createPlanReader({
      open: (target) => {
        const file = segs.open(target);
        return {
          byteLength: file.byteLength,
          slice: (start: number, end?: number) => {
            slices += 1;
            return file.slice(start, end);
          },
        };
      },
    });
    const plan: ReadPlan = {
      key: "indexed",
      bits: 0,
      base: [[ref]],
      delta: [null],
    };

    const wanted = ["trace-7", "trace-4999", "trace-2500", "missing-1"];
    const found = await reader.byIds(plan, wanted, { metadataOnly: true });
    expect(found.map((row) => row.id).sort()).toEqual([
      "trace-2500",
      "trace-4999",
      "trace-7",
    ]);
    const full = await reader.byIds(plan, ["trace-42"]);
    expect(visibleRecord(full[0]!)).toMatchObject({
      id: "trace-42",
      prompt: "p42",
    });

    // Ids the file lacks: answered from the index without reading the file.
    slices = 0;
    const missing = Array.from({ length: 500 }, (_, i) => `absent-${i}`);
    expect(await reader.byIds(plan, missing, { metadataOnly: true })).toEqual(
      [],
    );
    expect(slices).toBe(0);

    // A delta file is content-keyed too: indexed the same way.
    const delta = segs.add("indexed-delta", encodeSegment(rows), rows.length);
    const overDelta: ReadPlan = {
      key: "indexed-delta",
      bits: 0,
      base: [[]],
      delta: [delta],
    };
    const inDelta = await reader.byIds(overDelta, ["trace-9"]);
    expect(inDelta.map((row) => row.id)).toEqual(["trace-9"]);
    slices = 0;
    expect(
      await reader.byIds(overDelta, missing, { metadataOnly: true }),
    ).toEqual([]);
    expect(slices).toBe(0);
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

describe("realistic segments across languages", () => {
  const ALL = [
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
  const gunzipJson = (name: string) =>
    JSON.parse(
      gunzipSync(readFileSync(fixture(name))).toString("utf8"),
    ) as DatasetRecord[];

  it("reads a multi-row-group zstd segment with a page index that Python wrote", async () => {
    const expected = gunzipJson("py_realistic.json.gz");
    const bytes = new Uint8Array(readFileSync(fixture("py_realistic.parquet")));
    const segs = memorySegments();
    const ref = segs.add("py-real", bytes, expected.length);
    const reader = createPlanReader({ open: segs.open });

    const whole = await reader.read(ref, ALL, 0, ref.rows);
    expect(whole.map((r) => rowToRecord(r))).toEqual(expected);
    // Ranges inside and across row groups and data pages.
    for (const [a, b] of [
      [0, 1],
      [99, 101],
      [150, 420],
      [ref.rows - 3, ref.rows],
    ] as const) {
      const part = await reader.read(ref, ALL, a, b);
      expect(part.map((r) => rowToRecord(r))).toEqual(expected.slice(a, b));
    }
  });

  it("writes a multi-row-group segment grad_trainer reads (fixtures/segments/ts_realistic.parquet)", async () => {
    let seed = 41;
    const rand = () => {
      seed = (seed * 1103515245 + 12345) % 2 ** 31;
      return seed / 2 ** 31;
    };
    const words = ["héllo", "日本語", "😀", "tab\tnew\nline", '"q"', "plain"];
    const pick = <T>(xs: readonly T[]) =>
      xs[Math.floor(rand() * xs.length)] as T;
    const records: DatasetRecord[] = Array.from({ length: 500 }, (_, i) => {
      const text = Array.from({ length: 1 + Math.floor(rand() * 200) }, () =>
        pick(words),
      ).join(" ");
      return i % 9 === 0
        ? {
            id: `t${i - 1}`,
            metadata: { score_update: true },
            scores: { ok: rand() },
          }
        : {
            id: `t${i}`,
            session_id: i % 4 === 0 ? null : `s${i % 5}`,
            timestamp: `2025-03-${String(1 + (i % 28)).padStart(2, "0")}T00:00:00Z`,
            messages: [
              { role: "user", content: text },
              { role: "assistant", content: text.slice(0, 50) },
            ],
            metadata: {
              env: pick(["prod", "dev"]),
              tags: ["x", pick(words)],
              nested: { a: [1, null, { b: "c" }] },
              ...Object.fromEntries(
                Array.from({ length: Math.floor(rand() * 50) }, (_, j) => [
                  `k${j}`,
                  pick([j, `v${j}`, null]),
                ]),
              ),
            },
            ...(rand() < 0.5 ? { scores: { a: rand(), b: rand() } } : {}),
            ...(rand() < 0.3
              ? { expected_output: { answer: text.slice(0, 9) } }
              : {}),
          };
    });
    const rows = records.map((r, i) => recordToRow(r, i));
    const bytes = encodeSegment(rows, { rowGroupRows: 64, pageBytes: 8192 });
    if (process.env.GRAD_UPDATE_FIXTURES === "1") {
      writeFileSync(fixture("ts_realistic.parquet"), bytes);
      writeFileSync(
        fixture("ts_realistic.json.gz"),
        gzipSync(JSON.stringify(records)),
      );
    }
    expect(gunzipJson("ts_realistic.json.gz")).toEqual(records);
    const segs = memorySegments();
    const ref = segs.add("ts-real", bytes, rows.length);
    const back = await createPlanReader({ open: segs.open }).read(
      ref,
      ALL,
      0,
      ref.rows,
    );
    expect(back.map((r) => rowToRecord(r))).toEqual(records);
  });
});
