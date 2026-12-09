import { createHash } from "node:crypto";

import {
  WORKER_CAPABILITIES,
  type DatasetJobSpec,
} from "../../src/contracts.js";
import {
  bucketOf,
  encodeSegment,
  type SegmentRow,
} from "../../src/segments/format.js";
import { gzipSync } from "node:zlib";

import type { DatasetFilter, DatasetRecord } from "../../src/contracts.js";
import { visibleRecord } from "../../src/segments/merge.js";
import {
  createPlanReader,
  planFromWire,
  ROW_COLUMNS,
} from "../../src/segments/read.js";
import { compileFilter } from "../../src/services/dataset-filter.js";
import { encodePart } from "../../src/services/dataset-records.js";
import { createWorkerClient } from "../../src/worker/client.js";
import { mergeRows } from "./merge-reference.js";

type Json = Record<string, unknown>;

/**
 * The fold jobs of a test app, run in-process the way grad_trainer's
 * dataset_jobs.run_fold runs them (tests only: production folds are the
 * Python worker's, held to the same results by the segment parity fixtures).
 * It folds with the reference merge and rewrites every bucket on a major fold.
 */
export const startFoldWorker = (t: {
  request: (
    path: string,
    init?: { method?: string; body?: unknown; token?: string | null },
  ) => Promise<Response>;
  token: string;
  /** Whether a dataset job is queued: the worker claims only then, so it never runs lease expiry behind a test's back. */
  queued: () => Promise<boolean>;
}) => {
  let stopped = false;
  const client = createWorkerClient({
    serverUrl: "http://unused.test",
    apiKey: "unused",
    workerId: "fold-worker",
  });
  const reader = createPlanReader({ open: client.segment });
  const call = async (path: string, body: Json): Promise<Json> => {
    const res = await t.request(path, { body, token: t.token });
    const text = await res.text();
    if (!res.ok) throw new Error(`${path}: ${res.status} ${text}`);
    return (text ? JSON.parse(text) : {}) as Json;
  };

  const upload = async (
    job: { id: string; attempt: number },
    bytes: Uint8Array,
  ): Promise<string> => {
    const ref = { worker_id: "fold-worker", attempt: job.attempt };
    const sha256 = createHash("sha256").update(bytes).digest("hex");
    const ticket = await call(`/v1/trainer-jobs/${job.id}/uploads`, {
      ...ref,
      kind: "records",
      sha256,
      size_bytes: bytes.byteLength,
    });
    const put = await fetch(String(ticket.url), {
      method: "PUT",
      headers: ticket.headers as Record<string, string>,
      body: Buffer.from(bytes),
    });
    if (!put.ok) throw new Error(`upload: ${put.status}`);
    return String(ticket.upload_id);
  };

  /** A filter or an export: the source version's merged records, then the op. */
  const scan = async (job: {
    id: string;
    attempt: number;
    dataset_job: DatasetJobSpec;
  }) => {
    const spec = job.dataset_job;
    const ref = { worker_id: "fold-worker", attempt: job.attempt };
    let records: DatasetRecord[] = [];
    for await (const { row } of reader.rows(
      planFromWire(spec.plan!, `${job.id}:${job.attempt}`),
    )) {
      records.push(
        visibleRecord(row, spec.op === "filter" || spec.include_raw === true),
      );
    }
    if (spec.op === "filter") {
      const matches = compileFilter((spec.filter ?? {}) as DatasetFilter);
      records = records.filter(matches);
      const sample = spec.sample;
      if (sample) {
        const key = (r: DatasetRecord) =>
          createHash("md5").update(`${sample.seed}:${r.id}`).digest("hex");
        const keep = new Set(
          [...records]
            .sort((a, b) => (key(a) < key(b) ? -1 : 1))
            .slice(0, sample.size),
        );
        records = records.filter((r) => keep.has(r));
      }
      const parts = [];
      if (records.length > 0) {
        const { bytes, part } = encodePart(records);
        parts.push({
          upload_id: await upload(job, bytes),
          sha256: part.sha256,
          rows: part.rows,
          count: part.count,
          min_ts: part.min_ts,
          max_ts: part.max_ts,
          score_names: part.score_names,
        });
      }
      await call(`/v1/trainer-jobs/${job.id}/complete`, {
        ...ref,
        status: "completed",
        dataset_result: { parts },
      });
      return;
    }
    const bytes =
      spec.format === "parquet"
        ? encodePart(records).bytes
        : gzipSync(records.map((r) => `${JSON.stringify(r)}\n`).join(""));
    await call(`/v1/trainer-jobs/${job.id}/complete`, {
      ...ref,
      status: "completed",
      dataset_result: {
        files: [
          {
            upload_id: await upload(job, bytes),
            rows: records.length,
            bytes: bytes.byteLength,
          },
        ],
      },
    });
  };

  const rowsOf = async (files: NonNullable<DatasetJobSpec["parts"]>) => {
    const out: SegmentRow[] = [];
    for (const f of files) {
      const ref = { key: f.url, bytes: f.bytes, rows: f.rows };
      out.push(...(await reader.read(ref, ROW_COLUMNS, 0, f.rows)));
    }
    return out;
  };

  const fold = async (job: {
    id: string;
    attempt: number;
    dataset_job: DatasetJobSpec;
  }) => {
    if (job.dataset_job.op !== "fold") return scan(job);
    const spec = {
      ...job.dataset_job,
      base: job.dataset_job.base ?? [],
      delta: job.dataset_job.delta ?? [],
      parts: job.dataset_job.parts ?? [],
      bucket_bits: job.dataset_job.bucket_bits ?? 0,
      mode: job.dataset_job.mode ?? "minor",
    };
    const ref = { worker_id: "fold-worker", attempt: job.attempt };
    // Test apps on one schema share the jobs table but not their storage
    // prefix: a job whose inputs aren't in this app's storage is another
    // app's, so hand it back (as a preemption) for that app's fold worker.
    const first = spec.parts[0] ?? spec.delta[0] ?? spec.base[0];
    if (first) {
      const probe = await fetch(first.url, { headers: { Range: "bytes=0-0" } });
      if (probe.status === 404) {
        await call(`/v1/trainer-jobs/${job.id}/complete`, {
          ...ref,
          status: "abandoned",
          reason: "compute_reclaimed",
        });
        await new Promise((resolve) => setTimeout(resolve, 50));
        return;
      }
    }
    const base = await rowsOf(spec.base);
    const changes = [
      ...(await rowsOf(spec.delta)),
      ...(await rowsOf(spec.parts)),
    ];
    const merged = mergeRows(
      spec.mode === "major" ? [...base, ...changes] : changes,
      { keepAll: true },
    );
    // As run_fold counts: a major fold exactly, a minor one (which never gets the base)
    // as the base's records plus the delta's.
    const visible =
      spec.mode === "major"
        ? mergeRows([...base, ...changes]).length
        : (() => {
            // As run_fold bounds it: the base's records, the delta's, and as many of the
            // base's hidden rows as the delta has other rows.
            const baseRecords = job.dataset_job.base_records ?? 0;
            const hidden = Math.max(
              0,
              (job.dataset_job.base_rows ?? 0) - baseRecords,
            );
            const shown = mergeRows(changes).length;
            return (
              baseRecords + shown + Math.min(merged.length - shown, hidden)
            );
          })();
    const buckets = 2 ** spec.bucket_bits;
    const files: Json[] = [];
    for (let bucket = 0; bucket < buckets; bucket += 1) {
      const rows = merged.filter(
        (r) => bucketOf(r.id_hash, spec.bucket_bits) === bucket,
      );
      if (rows.length === 0) continue;
      const sorted =
        spec.mode === "minor"
          ? rows
          : rows.sort((a, b) =>
              (a.ts ?? -1n) === (b.ts ?? -1n)
                ? a.id_hash < b.id_hash
                  ? -1
                  : 1
                : (a.ts ?? -1n) < (b.ts ?? -1n)
                  ? -1
                  : 1,
            );
      const bytes = encodeSegment(sorted);
      const sha256 = createHash("sha256").update(bytes).digest("hex");
      const ticket = await call(`/v1/trainer-jobs/${job.id}/uploads`, {
        ...ref,
        kind: "records",
        sha256,
        size_bytes: bytes.byteLength,
      });
      const put = await fetch(String(ticket.url), {
        method: "PUT",
        headers: ticket.headers as Record<string, string>,
        body: Buffer.from(bytes),
      });
      if (!put.ok) throw new Error(`fold upload: ${put.status}`);
      files.push({
        upload_id: ticket.upload_id,
        bucket,
        ordinal: 0,
        rows: sorted.length,
        records: mergeRows(sorted).length,
      });
    }
    await call(`/v1/trainer-jobs/${job.id}/complete`, {
      ...ref,
      status: "completed",
      fold: {
        kind: spec.mode === "major" ? "base" : "delta",
        bucket_bits: spec.bucket_bits,
        files,
        rewritten: Array.from({ length: buckets }, (_, b) => b),
        rows: spec.mode === "minor" ? merged.length : 0,
        records: visible,
      },
    });
  };

  const loop = (async () => {
    while (!stopped) {
      let claimed: {
        id: string;
        attempt: number;
        dataset_job: DatasetJobSpec;
      } | null = null;
      try {
        if (!(await t.queued())) {
          await new Promise((resolve) => setTimeout(resolve, 10));
          continue;
        }
        const res = await call("/v1/trainer-jobs/claim", {
          worker_id: "fold-worker",
          lease_seconds: 3600,
          kinds: ["dataset"],
          capabilities: Object.values(WORKER_CAPABILITIES),
        });
        claimed = res.job as typeof claimed;
        if (claimed) await fold(claimed);
      } catch (error) {
        // A closing app, or a test that broke storage on purpose: try again.
        if (process.env.GRAD_TEST_FOLD_DEBUG)
          console.error("fold worker", error);
      }
      if (!claimed) await new Promise((resolve) => setTimeout(resolve, 10));
    }
  })();

  return {
    stop: async () => {
      stopped = true;
      await loop;
    },
  };
};

/** Waits until no dataset job is queued or running (before a test moves the clock). */
export const settleFolds = async (store: {
  datasetJobs: { anyQueued(options?: { running?: boolean }): Promise<boolean> };
}): Promise<void> => {
  const deadline = Date.now() + 20_000;
  while (
    Date.now() < deadline &&
    (await store.datasetJobs.anyQueued({ running: true }))
  ) {
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
};
