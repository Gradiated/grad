import { createHash } from "node:crypto";
import { mkdir, open, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { performance } from "node:perf_hooks";
import {
  bucketOf,
  encodeSegment,
  idHash,
  recordToRow,
} from "../src/segments/format.js";
import { createPlanReader, type ReadPlan } from "../src/segments/read.js";

const [mode, dir, count = "262144"] = process.argv.slice(2);
if (!dir || !mode)
  throw new Error(
    "usage: benchmark-source-lookup prepare|small|replay|bulk DIRECTORY [ROWS]",
  );
const rows = Number(count);
const bits = 6;
const ident = (i: number) =>
  `record_${createHash("sha256").update(String(i)).digest("hex").slice(0, 40)}`;
const checksum = (seed: string) =>
  createHash("sha256").update(seed).digest("hex");
const base = Array.from({ length: 1 << bits }, () => [] as string[]);

if (mode === "prepare") {
  await mkdir(dir, { recursive: true });
  const ids = Array.from({ length: rows }, (_, i) => ident(i));
  for (const id of ids) base[bucketOf(idHash(id), bits)]?.push(id);
  const plan: ReadPlan = {
    bits,
    key: "benchmark@1",
    base: [],
    delta: base.map(() => null),
  };
  for (const [bucket, ids] of base.entries()) {
    const key = join(dir, `base-${bucket}.parquet`);
    const segment = encodeSegment(
      ids.map((id, seq) => {
        const payload = Array.from({ length: 8 }, (_, j) =>
          checksum(`${id}:${j}`),
        ).join("");
        return recordToRow(
          {
            id,
            messages: [{ role: "user", content: payload }],
            scores: { review: 0.9 },
            raw: {
              version: 1,
              mapper_version: 1,
              provider: "synthetic",
              objects: [{ id, payload: { input: payload } }],
            },
            metadata: {
              _grad_provider_revisions: [
                ["observation", id, "2026-12-01T10:00:00Z", checksum(id)],
              ],
            },
          },
          seq,
        );
      }),
      { rowGroupRows: 4096, pageBytes: 64 * 1024 },
    );
    await writeFile(key, segment);
    plan.base.push([{ key, bytes: segment.length, rows: ids.length }]);
  }
  await writeFile(join(dir, "plan.json"), JSON.stringify(plan));
} else {
  const plan = JSON.parse(
    await readFile(join(dir, "plan.json"), "utf8"),
  ) as ReadPlan;
  const planRows = plan.base.flat().reduce((sum, ref) => sum + ref.rows, 0);
  const planBytes = plan.base.flat().reduce((sum, ref) => sum + ref.bytes, 0);
  let bytesRead = 0;
  let bytesWritten = 0;
  let rangeReads = 0;
  const reader = createPlanReader({
    open: (ref) => ({
      byteLength: ref.bytes,
      slice: async (start, end = ref.bytes) => {
        const reader = await open(ref.key, "r");
        try {
          const bytes = new ArrayBuffer(end - start);
          const { bytesRead: read } = await reader.read(
            new Uint8Array(bytes),
            0,
            bytes.byteLength,
            start,
          );
          if (read !== bytes.byteLength) throw new Error("short read");
          bytesRead += read;
          rangeReads += 1;
          return bytes;
        } finally {
          await reader.close();
        }
      },
    }),
  });
  const inputs = mode === "bulk" ? 8192 : 8;
  const wanted = Array.from({ length: inputs }, (_, i) =>
    ident(planRows - 1 - i * 7),
  );
  const revisions = new Set(
    mode === "replay" ? [] : wanted.filter((_, i) => i % 8 === 0),
  );
  wanted.sort((a, b) => (idHash(a) < idHash(b) ? -1 : 1));
  let changes = 0;
  let probed = 0;
  const start = performance.now();
  for (let at = 0; at < wanted.length; at += 128) {
    const ids = wanted.slice(at, at + 128);
    const probe = await reader.byIds(plan, ids, { metadataOnly: true });
    probed += probe.length;
    const affected = probe
      .filter((row) => revisions.has(row.id))
      .map((row) => row.id);
    if (!affected.length) continue;
    const changed = await reader.byIds(plan, affected);
    changes += changed.length;
    const delta = encodeSegment(
      changed.map((row) => ({ ...row, scores: { review: 0.95 } })),
    );
    await writeFile(join(dir, `${mode}-delta-${at}.parquet`), delta);
    bytesWritten += delta.length;
  }
  if (probed !== inputs || changes !== revisions.size)
    throw new Error("unexpected probe or change count");
  console.log(
    JSON.stringify({
      mode,
      dataset_rows: planRows,
      dataset_bytes: planBytes,
      probed,
      changes,
      range_reads: rangeReads,
      bytes_read: bytesRead,
      bytes_written: bytesWritten,
      duration_ms: Math.round(performance.now() - start),
      peak_rss_bytes: process.resourceUsage().maxRSS * 1024,
    }),
  );
}
