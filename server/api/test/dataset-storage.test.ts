import { gunzipSync, gzipSync } from "node:zlib";

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { encodeSegment, recordToRow } from "../src/segments/format.js";
import { convertLegacyParts } from "../src/services/dataset-convert.js";
import {
  foldPlan,
  foldSettings,
  mayFold,
  splitBits,
  throttled,
} from "../src/services/dataset-jobs.js";
import { chunkEnd } from "../src/store/postgres/core.js";
import { ServerUnavailable, createWorkerClient } from "../src/worker/client.js";
import {
  makeTestApp,
  TRAINER_KEY,
  WORKSPACE_A,
  type TestApp,
} from "./fixtures/app.js";
import { startFoldWorker } from "./fixtures/fold-worker.js";
import { workerPlan } from "../src/services/dataset-plan.js";
import pg from "pg";

import { fileSchemaName, postgresUrl, sql } from "./fixtures/postgres.js";
import { FakeWorker, sftRecords, sha256Hex } from "./fixtures/worker.js";
import { WORKER_CAPABILITIES } from "../src/contracts.js";

describe("dataset storage (Parquet segments)", () => {
  let t: TestApp;

  beforeEach(async () => {
    t = await makeTestApp();
  });

  afterEach(async () => {
    vi.unstubAllEnvs();
    await t.close();
  });

  /** A dataset whose one version is a legacy gzip JSONL part. */
  const legacy = async (name: string, lines: unknown[], put = true) => {
    const dataset = await t.deps.store.datasets.getOrCreate({
      workspaceId: WORKSPACE_A,
      name,
      metadata: {},
    });
    // A string is written as is (a malformed line).
    const jsonl = Buffer.from(
      lines
        .map((l) => `${typeof l === "string" ? l : JSON.stringify(l)}\n`)
        .join(""),
    );
    const key = `ws/${WORKSPACE_A}/datasets/${dataset.id}/${sha256Hex(jsonl)}.jsonl.gz`;
    const bytes = gzipSync(jsonl);
    if (put) await t.deps.storage.put(key, bytes);
    await t.deps.store.datasets.appendVersion({
      datasetId: dataset.id,
      parts: [
        {
          key,
          count: lines.length,
          resets: false,
          sha256: sha256Hex(jsonl),
          bytes: bytes.byteLength,
          format: "jsonl",
          rows: 0,
          updates: 0,
          min_ts: null,
          max_ts: null,
          score_names: [],
        },
      ],
    });

    return key;
  };

  it("converts a legacy part that keeps failing as empty, after three tries", async () => {
    const key = await legacy("corrupt", [{ id: "a", prompt: "p" }], false);
    await t.deps.storage.put(key, Buffer.from("not gzip at all"));
    for (let i = 0; i < 3; i += 1) await convertLegacyParts(t.deps);
    expect((await t.deps.store.datasets.listLegacyParts(10))[0]).toMatchObject({
      key,
      failures: 3,
    });
    await convertLegacyParts(t.deps);
    expect(await t.deps.store.datasets.listLegacyParts(10)).toEqual([]);
    await t.services.datasetJobs.tick(t.clock.now());
    const page = await t.json<{ data: unknown[] }>(
      "/v1/datasets/corrupt/records",
    );
    expect([page.status, page.body.data]).toEqual([200, []]);
  });

  it("converts a legacy part around a malformed line", async () => {
    await legacy("mixed", [
      { id: "a", messages: [{ role: "user", content: "hi" }] },
      "{not json",
      { id: "b", messages: [{ role: "user", content: "yo" }] },
    ]);
    await convertLegacyParts(t.deps);
    await t.services.datasetJobs.tick(t.clock.now());
    const page = await t.json<{ data: Array<{ id: string }> }>(
      "/v1/datasets/mixed/records",
    );
    expect(page.status).toBe(200);
    expect(page.body.data.map((r) => r.id).sort()).toEqual(["a", "b"]);
  });

  it("converts legacy JSONL parts to Parquet segments with the same records", async () => {
    const key = await legacy("old", [
      { id: "a", messages: [{ role: "user", content: "hi" }] },
      { messages: [{ role: "user", content: "no id" }] },
      { id: "a", scores: { ok: 1 }, metadata: { score_update: true } },
    ]);
    const missing = await legacy("gone", [{ id: "x", prompt: "p" }], false);

    // Until it is converted and folded, a version with JSONL parts is pending.
    const before = await t.json("/v1/datasets/old/records?version=1");
    expect([before.status, before.body.code]).toEqual([
      409,
      "dataset_version_pending",
    ]);

    expect(await convertLegacyParts(t.deps)).toBe(2);
    expect(await convertLegacyParts(t.deps)).toBe(0);
    // Maintenance then folds the converted versions.
    expect(await t.services.datasetJobs.tick(new Date())).toBe(2);
    for (const name of ["old", "gone"]) {
      const ds = await t.deps.store.datasets.get(WORKSPACE_A, name);
      await t.services.datasetJobs.waitReady(ds!.id, 1, 10_000);
    }
    const page = await t.json<{
      total: number;
      data: Array<Record<string, unknown>>;
    }>("/v1/datasets/old/records");
    expect(page.status).toBe(200);
    expect(page.body.total).toBe(2);
    expect(page.body.data[0]).toMatchObject({ id: "a", scores: { ok: 1 } });
    expect(page.body.data[1]?.id).toMatch(/^rec_[0-9a-f]{16}$/);
    await expect(t.deps.storage.head(key)).resolves.toBeNull();

    // A part whose object was already gone converts as empty.
    const gone = await t.json<{ version: number; data: unknown[] }>(
      "/v1/datasets/gone/records",
    );
    expect([gone.status, gone.body.version, gone.body.data]).toEqual([
      200,
      1,
      [],
    ]);
    expect(missing).toMatch(/\.jsonl\.gz$/);
  });

  it("registers only Parquet parts from import workers", async () => {
    const worker = new FakeWorker(t);
    const imp = await t.json<{ id: string }>("/v1/datasets/hf/imports", {
      body: { source: { kind: "hf", repo: "acme/data" } },
    });
    expect(imp.status).toBe(202);
    const job = await worker.claim();
    const notParquet = gzipSync(Buffer.from('{"id":"a"}\n'));
    const uploadId = await worker.upload(job!, "records", notParquet);
    const res = await worker.call(`/v1/trainer-jobs/${job!.id}/parts`, {
      ...worker.ref(job!),
      seq: 0,
      upload_id: uploadId,
      sha256: sha256Hex(notParquet),
      count: 1,
      records: 1,
    });
    expect([res.status, res.body.code]).toEqual([422, "invalid_part"]);
    const ok = await worker.records(job!, 0, sftRecords(2));
    expect(ok.body).toEqual({ staged: true });
  });

  it("never lets a burst of waiting pushes block the fold that frees them", async () => {
    // In-process requests carry no Content-Length, so each counts against the
    // large-body gate (2 slots): a push must free its slot before it waits.
    const started = Date.now();
    const pushed = await Promise.all(
      Array.from({ length: 8 }, (_, i) =>
        t.json<{ version: number; ready_version: number }>(
          `/v1/datasets/burst-${i % 2}/records`,
          { body: { records: sftRecords(2, `b${i}`) } },
        ),
      ),
    );
    expect(Date.now() - started).toBeLessThan(15_000);
    for (const p of pushed) {
      expect(p.status).toBe(200);
      expect(p.body.ready_version).toBeGreaterThanOrEqual(p.body.version);
    }
  });

  it("reports a failed filter instead of an empty view, and runs it again when asked", async () => {
    await t.close();
    vi.stubEnv("GRAD_DATASET_PUSH_WAIT_SECONDS", "0.2");
    t = await makeTestApp({ foldWorker: false });
    // A ready source: fold its push with a worker, then stop the worker.
    const worker = startFoldWorker({
      request: t.request,
      token: TRAINER_KEY,
      queued: () => t.deps.store.datasetJobs.anyQueued(),
    });
    const src = await t.json<{ id: string }>("/v1/datasets/src/records", {
      body: { records: sftRecords(4) },
    });
    await t.services.datasetJobs.waitReady(src.body.id, 1, 10_000);
    await worker.stop();

    const first = await t.json<{ id: string; version: number }>(
      "/v1/datasets/src/filter",
      { body: { name: "picked" } },
    );
    // Its job is still queued: version 1 is pending (clients wait), not an empty view.
    expect(first.body).toMatchObject({ version: 1, ready_version: 0 });
    const early = await t.json(`/v1/datasets/picked/records`);
    expect([early.status, early.body.code]).toEqual([
      409,
      "dataset_version_pending",
    ]);
    const job = await t.services.datasetJobs.filterOf(first.body.id);
    expect(job?.status).toBe("queued");
    await t.deps.store.datasetJobs.update(job!.id, {
      status: "failed",
      error: "worker crashed",
    });
    const view = await t.deps.store.datasets.getById(
      WORKSPACE_A,
      first.body.id,
    );
    await expect(t.services.datasets.waitFiltered(view!)).rejects.toMatchObject(
      {
        code: "dataset_filter_failed",
      },
    );
    for (const path of ["/v1/datasets/picked", "/v1/datasets/picked/records"]) {
      const failed = await t.json(path);
      expect([failed.status, failed.body.code]).toEqual([
        409,
        "dataset_filter_failed",
      ]);
    }

    // The same filter again: the view is kept and its job queued anew (later).
    t.clock.advanceSeconds(1);
    const again = await t.json<{ id: string }>("/v1/datasets/src/filter", {
      body: { name: "picked" },
    });
    expect(again.body.id).toBe(first.body.id);
    const rerun = await t.services.datasetJobs.filterOf(first.body.id);
    expect(rerun?.id).not.toBe(job!.id);
    expect(rerun?.status).toBe("queued");
  });

  it("filters and samples in a dataset job, into a readable view", async () => {
    const records = Array.from({ length: 40 }, (_, i) => ({
      id: `r${i}`,
      prompt: `p${i}`,
      scores: { q: i / 40 },
      metadata: { env: i % 2 ? "prod" : "dev" },
    }));
    await t.json("/v1/datasets/src/records", { body: { records } });
    const view = await t.json<{
      name: string;
      version: number;
      record_count: number;
      metadata: Record<string, unknown>;
    }>("/v1/datasets/src/filter", {
      body: { scores: { q: ">=0.5" }, metadata: { env: "prod" } },
    });
    expect(view.status).toBe(201);
    // Version 1 (pending at creation), then the job's matches as version 2, ready.
    expect(view.body).toMatchObject({
      version: 2,
      ready_version: 2,
      record_count: 10,
    });
    const again = await t.json("/v1/datasets/src/filter", {
      body: { scores: { q: ">=0.5" }, metadata: { env: "prod" } },
    });
    expect([again.status, again.body.name]).toEqual([200, view.body.name]);
    // Version history credits the filter job with the version it published.
    const filterJob = await t.deps.store.datasetJobs.filterOf(
      String(
        (await t.deps.store.datasets.get(WORKSPACE_A, view.body.name))!.id,
      ),
    );
    const history = await t.json<{
      data: Array<{ version: number; kind: string; job_id: string | null }>;
    }>(`/v1/datasets/${view.body.name}/versions`);
    expect(
      history.body.data.map(({ version, kind, job_id }) => ({
        version,
        kind,
        job_id,
      })),
    ).toEqual([
      { version: 2, kind: "filter", job_id: filterJob!.id },
      { version: 1, kind: "filter", job_id: null },
      { version: 0, kind: "created", job_id: null },
    ]);

    const sampled = await t.json<{ name: string; record_count: number }>(
      "/v1/datasets/src/filter",
      { body: { sample: { size: 7, seed: 1 } } },
    );
    expect(sampled.body.record_count).toBe(7);
    const page = await t.json<{ data: Array<{ id: string }> }>(
      `/v1/datasets/${sampled.body.name}/records`,
    );
    expect(page.body.data).toHaveLength(7);

    const bad = await t.json("/v1/datasets/src/filter", {
      body: { scores: { q: "about half" } },
    });
    expect([bad.status, bad.body.code]).toEqual([422, "invalid_filter"]);
  });

  it("exports a version as JSONL or Parquet files", async () => {
    await t.json("/v1/datasets/out/records", {
      body: { records: sftRecords(5).map((r, i) => ({ ...r, id: `e${i}` })) },
    });
    let exportId = "";
    for (const format of ["jsonl", "parquet"] as const) {
      const created = await t.json<{ id: string; status: string }>(
        "/v1/datasets/out/exports",
        { body: { format } },
      );
      expect(created.status).toBe(202);
      exportId = created.body.id;
      let done: {
        status: string;
        files: Array<{ url: string; rows: number }>;
      } | null = null;
      for (let i = 0; i < 200 && done?.status !== "completed"; i += 1) {
        done = (
          await t.json<{
            status: string;
            files: Array<{ url: string; rows: number }>;
          }>(`/v1/datasets/out/exports/${created.body.id}`)
        ).body;
        await new Promise((resolve) => setTimeout(resolve, 25));
      }
      expect(done?.status).toBe("completed");
      expect(done?.files.reduce((n, f) => n + f.rows, 0)).toBe(5);
      const bytes = Buffer.from(
        await (await t.request(done!.files[0]!.url)).arrayBuffer(),
      );
      if (format === "jsonl") {
        const lines = gunzipSync(bytes).toString("utf8").trim().split("\n");
        expect(
          lines.map((l) => (JSON.parse(l) as { id: string }).id).sort(),
        ).toEqual(["e0", "e1", "e2", "e3", "e4"]);
      } else {
        expect(bytes.subarray(-4).toString("latin1")).toBe("PAR1");
      }
    }
    const missing = await t.json("/v1/datasets/out/exports/dsj_nope");
    expect(missing.status).toBe(404);
    // A day before the orphan sweep removes its files, an export reads as expired.
    t.clock.advanceDays(7);
    const expired = await t.json(`/v1/datasets/out/exports/${exportId}`);
    expect([expired.status, expired.body.code]).toEqual([
      410,
      "export_expired",
    ]);
  });

  it("hands dataset jobs only to workers that honor provider snapshots, and exports only with include_raw", async () => {
    await t.close();
    t = await makeTestApp({ foldWorker: false });
    const dataset = await t.deps.store.datasets.getOrCreate({
      workspaceId: WORKSPACE_A,
      name: "out",
      metadata: {},
    });
    const created = await t.services.datasetJobs.createExport(
      WORKSPACE_A,
      { dataset_id: dataset.id, version: 0 },
      "jsonl",
    );
    // A worker from before include_raw (no capabilities) would copy raw
    // provider payloads into the files: it gets nothing.
    const worker = new FakeWorker(t);
    const claim = (capabilities: string[]) =>
      worker.claim({ kinds: ["dataset"], capabilities });
    const { datasetProviderSnapshots, exportIncludeRaw } = WORKER_CAPABILITIES;
    expect(await claim([])).toBeNull();
    expect(
      await claim([datasetProviderSnapshots, "future_feature"]),
    ).toBeNull();
    expect(await claim([exportIncludeRaw])).toBeNull();
    const job = await worker.claim({ kinds: ["dataset"] });
    expect(job?.id).toBe(created.id);

    // Folds and filters too: an older worker would write back the scores a
    // provider snapshot cleared and count its pending rows as visible.
    const view = await t.deps.store.datasets.getOrCreate({
      workspaceId: WORKSPACE_A,
      name: "out-view",
      metadata: {},
    });
    const filter = await t.services.datasetJobs.requestFilter({
      workspaceId: WORKSPACE_A,
      viewId: view.id,
      source: { dataset_id: dataset.id, version: 0 },
      filter: {},
      sample: null,
    });
    const other = new FakeWorker(t, "worker-2");
    expect(
      await other.claim({
        kinds: ["dataset"],
        capabilities: [exportIncludeRaw],
      }),
    ).toBeNull();
    expect(
      (
        await other.claim({
          kinds: ["dataset"],
          capabilities: [datasetProviderSnapshots],
        })
      )?.id,
    ).toBe(filter.id);
  });

  it("refuses to train on a dataset bigger than a trainer copies locally", async () => {
    await t.json("/v1/datasets/huge/records", {
      body: { records: sftRecords(3) },
    });
    vi.stubEnv("GRAD_TRAIN_MAX_DATASET_GB", "0.000000001");
    const plan = await t.json("/v1/runs/plan", {
      body: {
        dataset: "huge",
        name: "r",
        recipe: { kind: "sft", model: "test/tiny-qwen3" },
      },
    });
    expect([plan.status, plan.body.code]).toEqual([
      422,
      "dataset_too_large_for_training",
    ]);
  });

  it("folds every push into a readable version, and refuses pending ones", async () => {
    await t.close();
    vi.stubEnv("GRAD_DATASET_PUSH_WAIT_SECONDS", "0.2");
    t = await makeTestApp({ foldWorker: false });
    const pushed = await t.json<{ version: number; ready_version: number }>(
      "/v1/datasets/slow/records",
      { body: { records: sftRecords(2) } },
    );
    // No fold worker: the push returns once its wait runs out, still pending.
    expect(pushed.body).toMatchObject({ version: 1, ready_version: 0 });
    const pending = await t.json("/v1/datasets/slow/records?version=1");
    expect([pending.status, pending.body.code]).toEqual([
      409,
      "dataset_version_pending",
    ]);
    // No version is readable yet: 409 too, never an empty read.
    const none = await t.json("/v1/datasets/slow/records");
    expect([none.status, none.body.code]).toEqual([
      409,
      "dataset_version_pending",
    ]);
  });

  it("folds a backlog in chunks of whole versions, each one readable", async () => {
    await t.close();
    vi.stubEnv("GRAD_DATASET_PUSH_WAIT_SECONDS", "0");
    vi.stubEnv("GRAD_DATASET_FOLD_MAX_ROWS", "4");
    t = await makeTestApp({ foldWorker: false });
    // Three versions of three rows wait with no worker: one fold would take 9 rows.
    let id = "";
    for (const prefix of ["a", "b", "c"]) {
      const pushed = await t.json<{ id: string; ready_version: number }>(
        "/v1/datasets/backlog/records",
        { body: { records: sftRecords(3, prefix) } },
      );
      expect(pushed.body.ready_version).toBe(0);
      id = pushed.body.id;
    }
    const input = await t.deps.store.datasets.foldInput(id, { maxRows: 4 });
    expect([input?.version, input?.head, input?.parts.length]).toEqual([
      1, 3, 1,
    ]);
    const worker = startFoldWorker({
      request: t.request,
      token: TRAINER_KEY,
      queued: () => t.deps.store.datasetJobs.anyQueued(),
    });
    try {
      await t.services.datasetJobs.waitReady(id, 3, 10_000);
    } finally {
      await worker.stop();
    }
    // Each chunk made its own version ready (one fold would supersede 1 and 2).
    for (const v of [1, 2, 3]) {
      expect(await t.deps.store.datasets.versionStateOf(id, v)).toBe("ready");
    }
    const read = await t.json<{ total: number }>(
      "/v1/datasets/backlog/records",
    );
    expect(read.body.total).toBe(9);
  });

  it("queues a version committed during a fold before that fold's completion commits", async () => {
    // Version 2 commits while version 1's fold runs, so its request finds that fold active
    // and queues nothing. When the fold's completion commits, version 2 must already have
    // its fold queued: queued after the commit, a read in between saw version 2 pending
    // with no fold running and served version 1 (sources.test.ts on CI).
    await t.close();
    vi.stubEnv("GRAD_DATASET_PUSH_WAIT_SECONDS", "0");
    t = await makeTestApp({ foldWorker: false });
    const call = async (path: string, body: Record<string, unknown>) => {
      const res = await t.request(path, { body, token: TRAINER_KEY });
      expect(res.status).toBe(200);
      return (await res.json()) as Record<string, any>;
    };
    const first = await t.json<{ id: string }>(
      "/v1/datasets/coalesce/records",
      {
        body: { records: sftRecords(2, "a") },
      },
    );
    const id = first.body.id;
    const claimed = await call("/v1/trainer-jobs/claim", {
      worker_id: "fold-worker",
      lease_seconds: 600,
      kinds: ["dataset"],
      capabilities: Object.values(WORKER_CAPABILITIES),
    });
    const job = claimed.job as {
      id: string;
      attempt: number;
      dataset_job: { version: number };
    };
    expect(job.dataset_job.version).toBe(1);
    const second = await t.json<{ version: number }>(
      "/v1/datasets/coalesce/records",
      {
        body: { records: sftRecords(2, "b") },
      },
    );
    expect(second.body.version).toBe(2);
    expect((await t.deps.store.datasetJobs.activeFold(id))?.id).toBe(job.id);

    // At each outermost commit: the head is ready, or a fold for it is queued or running.
    const store = t.deps.store;
    const transaction = store.transaction.bind(store);
    let depth = 0;
    const gaps: string[] = [];
    vi.spyOn(store, "transaction").mockImplementation(async (fn) => {
      depth += 1;
      try {
        return await transaction(fn);
      } finally {
        depth -= 1;
        if (depth === 0) {
          const d = await store.datasets.getById(WORKSPACE_A, id);
          const active = await store.datasetJobs.activeFold(id);
          if (d && d.ready_version < d.version && !active) {
            gaps.push(
              `version ${d.version} pending, ready ${d.ready_version}, no fold`,
            );
          }
        }
      }
    });
    await call(`/v1/trainer-jobs/${job.id}/complete`, {
      worker_id: "fold-worker",
      attempt: job.attempt,
      status: "completed",
      fold: {
        kind: "delta",
        bucket_bits: 0,
        files: [],
        rewritten: [],
        rows: 0,
        records: 0,
      },
    });
    expect(gaps).toEqual([]);
    expect(await store.datasets.versionStateOf(id, 1)).toBe("ready");
    const next = await store.datasetJobs.activeFold(id);
    expect(next?.id).not.toBe(job.id);
    expect(next?.status).toBe("queued");
  });

  it("folds the 100M run's backlog through foldInput in base-doubling chunks", async () => {
    // The scale run's fold 2 in the catalog only (rows, no files): a 6M base in 64
    // buckets, then 16 versions of 5.875M. Each fold takes foldInput's chunk.
    const store = t.deps.store.datasets;
    const settings = foldSettings();
    const run = async (name: string, maxChunkRows: number) => {
      const ds = await store.getOrCreate({
        workspaceId: WORKSPACE_A,
        name,
        metadata: {},
      });
      const part = (rows: number, i: number) => ({
        key: `${name}/p${i}`,
        count: rows,
        resets: false,
        sha256: `${name}-${i}`,
        bytes: 1,
        format: "parquet" as const,
        rows,
        updates: 0,
        min_ts: null,
        max_ts: null,
        score_names: [],
      });
      let n = 0;
      let written = 0;
      const fold = async (limits: Parameters<typeof store.foldInput>[1]) => {
        const input = await store.foldInput(ds.id, limits);
        if (!input) return false;
        const plan = foldPlan(input, settings);
        const changes =
          (input.delta?.rows ?? 0) +
          input.parts.reduce((r, p) => r + p.rows, 0);
        const rows =
          plan.mode === "major" ? (input.base?.rows ?? 0) + changes : changes;
        n += 1;
        written += rows;
        const file = {
          bucket: 0,
          ordinal: 0,
          key: `${name}/f${n}`,
          rows,
          records: rows,
          bytes: 1,
          min_ts: null,
          max_ts: null,
        };
        await store.commitFold({
          input,
          jobId: `${name}-${n}`,
          kind: plan.mode === "major" ? "base" : "delta",
          bucketBits: plan.bucketBits,
          files: [file],
          rewritten: [0],
          rows: plan.mode === "major" ? 0 : rows,
          records: rows,
        });
        return true;
      };
      await store.appendVersion({
        datasetId: ds.id,
        parts: [part(6_000_000, 0)],
      });
      await fold(undefined);
      [n, written] = [0, 0];
      for (let i = 1; i <= 16; i++) {
        await store.appendVersion({
          datasetId: ds.id,
          parts: [part(5_875_000, i)],
        });
      }
      while (
        await fold({
          maxRows: settings.maxRows,
          maxParts: settings.maxParts,
          maxChunkRows,
        })
      ) {
        if (n > 40) throw new Error("no progress");
      }
      return { folds: n, written };
    };
    // Base-scaled chunks: 16M (2 versions), 17.6M (3), 35.3M (6), the rest (5).
    expect(await run("bl-100m", 128_000_000)).toEqual({
      folds: 4,
      written: 223_750_000,
    });
    // An 18M chunk cap: 16M, then 18M chunks (2, 3, 3, 3, 3, 2 versions), each a major fold.
    expect(await run("bl-100m-capped", 18_000_000)).toEqual({
      folds: 6,
      written: 365_000_000,
    });
  });

  it("reads the head a fold made ready between the read's two looks", async () => {
    // The read loads the dataset (head pending), then asks whether a fold is
    // running. A fold that finishes in between is neither running nor in the
    // first snapshot: the read must look at the row again, not serve the
    // version before (sources.test.ts hit this on fast CI runners).
    await t.close();
    vi.stubEnv("GRAD_DATASET_PUSH_WAIT_SECONDS", "0");
    t = await makeTestApp({ foldWorker: false });
    const foldAll = async (datasetId: string, version: number) => {
      const worker = startFoldWorker({
        request: t.request,
        token: TRAINER_KEY,
        queued: () => t.deps.store.datasetJobs.anyQueued(),
      });
      await t.services.datasetJobs.waitReady(datasetId, version, 10_000);
      await worker.stop();
    };
    const first = await t.json<{ id: string }>("/v1/datasets/race/records", {
      body: { records: sftRecords(2, "a") },
    });
    await foldAll(first.body.id, 1);
    // Version 2: committed, its fold queued, no worker running it yet.
    const second = await t.json<{ version: number; ready_version: number }>(
      "/v1/datasets/race/records",
      { body: { records: sftRecords(2, "b") } },
    );
    expect(second.body).toMatchObject({ version: 2, ready_version: 1 });

    // The fold runs to the end exactly between the read's two looks.
    const jobs = t.deps.store.datasetJobs;
    const activeFold = jobs.activeFold.bind(jobs);
    const spy = vi
      .spyOn(jobs, "activeFold")
      .mockImplementationOnce(async (datasetId: string) => {
        await foldAll(datasetId, 2);
        return activeFold(datasetId);
      });
    const read = await t.json<{
      total: number;
      data: Array<{ id: string }>;
    }>("/v1/datasets/race/records?limit=10");
    expect(spy).toHaveBeenCalledTimes(1);
    expect(read.status).toBe(200);
    expect(read.body.total).toBe(4);
    expect(read.body.data).toHaveLength(4);
  });

  it("heals a rolling upgrade: old pods' parts are legacy, their versions fold", async () => {
    // A part an older pod writes names no format: it lands as legacy JSONL and converts.
    const [column] = await sql(
      `SELECT column_default FROM information_schema.columns
       WHERE table_schema = current_schema() AND table_name = 'grad_dataset_parts'
         AND column_name = 'format'`,
    );
    expect(String(column!.column_default)).toContain("jsonl");

    const pushed = await t.json<{ id: string }>("/v1/datasets/rolled/records", {
      body: { records: sftRecords(3) },
    });
    await t.services.datasetJobs.waitReady(pushed.body.id, 1, 10_000);
    // An older pod committed version 2 without its state row.
    await sql("UPDATE grad_datasets SET version = 2 WHERE id = $1", [
      pushed.body.id,
    ]);
    const dataset = { id: pushed.body.id, workspace_id: WORKSPACE_A };
    expect(await t.services.datasetJobs.requestFold(dataset)).toBe(true);
    expect(
      await t.services.datasetJobs.waitReady(pushed.body.id, 2, 10_000),
    ).toBe("ready");
    // A commit whose version is no longer pending is a no-op, reported as such.
    expect(
      await t.deps.store.datasets.commitFold({
        input: {
          dataset_id: pushed.body.id,
          workspace_id: WORKSPACE_A,
          version: 2,
          ready_version: 1,
          base: null,
          delta: null,
          parts: [],
        },
        jobId: "dsj_stale",
        kind: "delta",
        bucketBits: 0,
        files: [],
        rewritten: [],
        rows: 0,
        records: 0,
      }),
    ).toBe(false);
  });

  it("looks up a view's latest filter job by index (migration 0029)", async () => {
    const [index] = await sql(
      "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema() AND indexname = 'grad_jobs_dataset_filter_idx'",
    );
    expect(String(index?.indexdef)).toContain("created_at DESC");
    const client = new pg.Client({
      connectionString: postgresUrl(),
      options: `-c search_path=${await fileSchemaName()}`,
    });
    await client.connect();
    try {
      // Tiny tables favour a scan; the planner must still be able to use the index.
      await client.query("SET enable_seqscan = off");
      const { rows } = await client.query<{ "QUERY PLAN": string }>(
        `EXPLAIN SELECT j.status FROM grad_jobs j
         WHERE j.kind = 'dataset' AND j.payload->>'op' = 'filter'
           AND j.payload->>'dataset_id' = 'ds_x'
         ORDER BY j.created_at DESC, j.id COLLATE "C" DESC LIMIT 1`,
      );
      expect(rows.map((r) => r["QUERY PLAN"]).join("\n")).toContain(
        "grad_jobs_dataset_filter_idx",
      );
    } finally {
      await client.end();
    }
  });

  it("never lets views whose filter failed starve maintenance's folds", async () => {
    await t.close();
    vi.stubEnv("GRAD_DATASET_PUSH_WAIT_SECONDS", "0");
    t = await makeTestApp({ foldWorker: false });
    const worker = startFoldWorker({
      request: t.request,
      token: TRAINER_KEY,
      queued: () => t.deps.store.datasetJobs.anyQueued(),
    });
    const src = await t.json<{ id: string }>("/v1/datasets/src/records", {
      body: { records: sftRecords(3) },
    });
    await t.services.datasetJobs.waitReady(src.body.id, 1, 10_000);
    await worker.stop();
    // 101 views whose filter jobs failed: each has a pending version 1 forever.
    for (let i = 0; i < 101; i += 1) {
      const view = await t.json("/v1/datasets/src/filter", {
        body: { name: `v${i}`, ids: [`x${i}`] },
      });
      expect(view.status).toBe(201);
    }
    await sql(
      `UPDATE grad_jobs SET status = 'failed'
       WHERE kind = 'dataset' AND payload->>'op' = 'filter'`,
    );
    // A dataset whose version waits for maintenance (committed without a fold request).
    const other = await t.json<{ id: string }>("/v1/datasets/other/records", {
      body: { records: sftRecords(2) },
    });
    await sql(
      "UPDATE grad_jobs SET status = 'cancelled' WHERE kind = 'dataset' AND payload->>'op' = 'fold'",
    );
    expect(await t.deps.store.datasetJobs.activeFold(other.body.id)).toBeNull();
    await t.services.datasetJobs.tick(t.clock.now());
    expect(
      await t.deps.store.datasetJobs.activeFold(other.body.id),
    ).not.toBeNull();
  });

  it("signs a claimed fold's inputs again for its worker", async () => {
    await t.close();
    vi.stubEnv("GRAD_DATASET_PUSH_WAIT_SECONDS", "0");
    t = await makeTestApp({ foldWorker: false });
    await t.json("/v1/datasets/long/records", {
      body: { records: sftRecords(3) },
    });
    const claim = await t.json<{
      job: { id: string; attempt: number; dataset_job: { op: string } };
    }>("/v1/trainer-jobs/claim", {
      token: TRAINER_KEY,
      body: {
        worker_id: "w1",
        lease_seconds: 600,
        kinds: ["dataset"],
        capabilities: Object.values(WORKER_CAPABILITIES),
      },
    });
    const job = claim.body.job;
    expect(job.dataset_job.op).toBe("fold");
    const plan = await t.json<{ version: number; base: unknown[] }>(
      `/v1/trainer-jobs/${job.id}/dataset?attempt=${job.attempt}`,
      { token: TRAINER_KEY },
    );
    expect(plan.status).toBe(200);
    expect(plan.body).toMatchObject({ version: 1, base: [], deltas: [] });
    const stale = await t.json(
      `/v1/trainer-jobs/${job.id}/dataset?attempt=${job.attempt + 1}`,
      { token: TRAINER_KEY },
    );
    expect(stale.status).toBe(409);
  });

  it("queues one fold per dataset, and backs off a fold that keeps failing", async () => {
    await t.close();
    vi.stubEnv("GRAD_DATASET_PUSH_WAIT_SECONDS", "0");
    t = await makeTestApp({ foldWorker: false });
    const pushed = await t.json<{ id: string }>("/v1/datasets/once/records", {
      body: { records: sftRecords(2) },
    });
    const dataset = { id: pushed.body.id, workspace_id: WORKSPACE_A };
    const jobs = t.deps.store.datasetJobs;
    // Replicas' maintenance and commits asking at once: one active fold.
    const asked = await Promise.all(
      Array.from({ length: 5 }, () =>
        t.services.datasetJobs.requestFold(dataset),
      ),
    );
    expect(asked).toEqual([true, true, true, true, true]);
    const active = await jobs.activeFold(dataset.id);
    await expect(
      jobs.create({
        workspaceId: WORKSPACE_A,
        datasetId: dataset.id,
        op: "fold",
        maxAttempts: 3,
      }),
    ).rejects.toThrow();
    // The backlog's age shows while a fold is queued or running.
    expect(await t.deps.store.datasets.oldestPending()).not.toBeNull();

    // A failed fold waits a minute before the next, then doubles.
    await jobs.update(active!.id, {
      status: "failed",
      finished_at: t.clock.now().toISOString(),
    });
    expect(await t.services.datasetJobs.requestFold(dataset)).toBe(false);
    t.clock.advanceSeconds(61);
    expect(await t.services.datasetJobs.requestFold(dataset)).toBe(true);
    const second = await jobs.activeFold(dataset.id);
    expect(second!.id).not.toBe(active!.id);
    await jobs.update(second!.id, {
      status: "failed",
      finished_at: t.clock.now().toISOString(),
    });
    t.clock.advanceSeconds(61);
    expect(await t.services.datasetJobs.requestFold(dataset)).toBe(false);
    t.clock.advanceSeconds(60);
    expect(await t.services.datasetJobs.requestFold(dataset)).toBe(true);
  });

  it("pages a version from its cursor even after a newer one is ready", async () => {
    const records = sftRecords(5).map((r, i) => ({ ...r, id: `c${i}` }));
    await t.json("/v1/datasets/paged/records", { body: { records } });
    const first = await t.json<{ version: number; next_cursor: string }>(
      "/v1/datasets/paged/records?limit=2",
    );
    expect(first.body.version).toBe(1);
    await t.json("/v1/datasets/paged/records", {
      body: { records: sftRecords(3, "late") },
    });
    const next = await t.json<{ version: number; data: unknown[] }>(
      `/v1/datasets/paged/records?limit=10&cursor=${first.body.next_cursor}`,
    );
    expect(next.body).toMatchObject({ version: 1 });
    expect(next.body.data).toHaveLength(3);
    const mismatched = await t.json(
      `/v1/datasets/paged/records?version=2&cursor=${first.body.next_cursor}`,
    );
    expect([mismatched.status, mismatched.body.code]).toEqual([
      422,
      "invalid_cursor",
    ]);
  });
});

describe("eval worker segment reads", () => {
  const bytes = encodeSegment([recordToRow({ id: "a", prompt: "p" }, 0)]);
  const client = (fetchImpl: typeof fetch) =>
    createWorkerClient({
      serverUrl: "http://grad.test",
      apiKey: "k",
      workerId: "w",
      fetch: fetchImpl,
      retryDelaysMs: [],
      timeoutMs: 2_000,
    });
  const ref = { key: "https://s3.test/seg", bytes: bytes.byteLength, rows: 1 };

  it("reads byte ranges of a presigned URL", async () => {
    const seen: string[] = [];
    const file = client(async (_url, init) => {
      const range = new Headers(init?.headers).get("Range") ?? "";
      seen.push(range);
      const [, a, b] = /bytes=(\d+)-(\d+)/.exec(range) ?? [];
      return new Response(Buffer.from(bytes.slice(Number(a), Number(b) + 1)), {
        status: 206,
      });
    }).segment(ref);
    const tail = await file.slice(bytes.byteLength - 4);
    expect(Buffer.from(tail).toString("latin1")).toBe("PAR1");
    expect(seen).toEqual([
      `bytes=${bytes.byteLength - 4}-${bytes.byteLength - 1}`,
    ]);
  });

  it("takes a whole object from a server that ignores Range", async () => {
    const file = client(
      async () => new Response(Buffer.from(bytes), { status: 200 }),
    ).segment(ref);
    const head = await file.slice(0, 4);
    expect(Buffer.from(head).toString("latin1")).toBe("PAR1");
  });

  it("hands the attempt back when storage fails or the URL expired", async () => {
    const expired = client(async () => new Response("denied", { status: 403 }));
    await expect(expired.segment(ref).slice(0, 4)).rejects.toBeInstanceOf(
      ServerUnavailable,
    );
    const down = client(async () => {
      throw new TypeError("fetch failed");
    });
    await expect(down.segment(ref).slice(0, 4)).rejects.toBeInstanceOf(
      ServerUnavailable,
    );
  });
});

describe("fold chunks", () => {
  const p = (version: number, rows: number) => ({ version, part: { rows } });

  it("grows a dataset's buckets with it, keeping each at or under 1M rows", () => {
    expect(splitBits(4_000_000)).toBe(0);
    expect(splitBits(4_000_001)).toBe(6);
    expect(splitBits(64_000_000)).toBe(6);
    expect(splitBits(64_000_001)).toBe(8);
    expect(splitBits(100_000_000)).toBe(8);
    expect(splitBits(1_000_000_000)).toBe(10);
    expect(splitBits(1e13)).toBe(12);
  });

  it("cuts a backlog at the last whole version within the limits", () => {
    const parts = [p(1, 3), p(1, 3), p(2, 3), p(3, 3), p(3, 3)];
    expect(chunkEnd(parts, 3)).toBe(3);
    expect(chunkEnd(parts, 3, { maxRows: 9 })).toBe(2);
    expect(chunkEnd(parts, 3, { maxRows: 100, maxParts: 4 })).toBe(2);
    // One version past the limits still folds: never less than one version.
    expect(chunkEnd(parts, 3, { maxRows: 1 })).toBe(1);
    // Empty versions after the last part fold with it.
    expect(chunkEnd(parts, 5)).toBe(5);
    expect(chunkEnd([], 4, { maxRows: 1 })).toBe(4);
  });

  it("lets a chunked backlog's next chunk past the split throttle", () => {
    const base = {
      id: "b",
      kind: "base" as const,
      version: 1,
      bucket_bits: 6,
      rows: 50_000_000,
      records: 50_000_000,
      bytes: 1,
      created_at: "2026-12-03T00:00:00.000Z",
      files: [],
    };
    const now = new Date("2026-12-03T00:00:10.000Z");
    const settings = { intervalSeconds: 120 };
    expect(
      throttled({ base, delta: null, version: 5, head: 5 }, settings, now),
    ).toBe(true);
    expect(
      throttled({ base, delta: null, version: 5, head: 9 }, settings, now),
    ).toBe(false);
    // The last chunk (version = head) is queued by its previous chunk: not throttled either.
    const last = { base, delta: null, version: 9, head: 9 };
    expect(mayFold(last, settings, now)).toBe(false);
    expect(mayFold(last, settings, now, true)).toBe(true);
  });
});

describe("fold policy", () => {
  const settings = {
    majorRatio: 0.1,
    majorRows: 20_000_000,
    baseMinRows: 100_000,
    intervalSeconds: 120,
    maxRows: 16_000_000,
    maxParts: 10_000,
    maxChunkRows: 128_000_000,
  };
  const at = "2026-12-03T00:00:00.000Z";
  const fold = (kind: "base" | "delta", rows: number, bits = 0) => ({
    id: `${kind}-${rows}`,
    kind,
    version: 1,
    bucket_bits: bits,
    rows,
    records: rows,
    bytes: rows * 400,
    files: [],
    created_at: at,
  });
  const parts = (rows: number) =>
    [{ rows }] as unknown as Parameters<typeof foldPlan>[0]["parts"];

  it("gives a dataset a one-bucket base past the floor, then splits it past 4M rows", () => {
    const plan = (
      base: ReturnType<typeof fold> | null,
      delta: number,
      add: number,
    ) =>
      foldPlan(
        { base, delta: delta ? fold("delta", delta) : null, parts: parts(add) },
        settings,
      );
    expect(plan(null, 50_000, 40_000)).toEqual({
      mode: "minor",
      bucketBits: 0,
    });
    expect(plan(null, 90_000, 20_000)).toEqual({
      mode: "major",
      bucketBits: 0,
    });
    expect(plan(null, 3_000_000, 2_000_000)).toEqual({
      mode: "major",
      bucketBits: 6,
    });
    // With a base, the delta is capped at 10% of it.
    expect(plan(fold("base", 1_000_000), 50_000, 40_000)).toEqual({
      mode: "minor",
      bucketBits: 0,
    });
    expect(plan(fold("base", 1_000_000), 90_000, 20_000)).toEqual({
      mode: "major",
      bucketBits: 0,
    });
    expect(plan(fold("base", 3_900_000), 300_000, 100_000)).toEqual({
      mode: "major",
      bucketBits: 6,
    });
    expect(plan(fold("base", 3_900_000), 300_000, 0)).toEqual({
      mode: "minor",
      bucketBits: 0,
    });
    // A split base keeps its buckets; the delta cap stops at 20M rows.
    expect(plan(fold("base", 500_000_000, 6), 15_000_000, 4_000_000)).toEqual({
      mode: "minor",
      bucketBits: 6,
    });
    // A major fold grows the buckets with the data: 521M rows in 1,024 buckets of ~0.5M.
    expect(plan(fold("base", 500_000_000, 6), 19_000_000, 2_000_000)).toEqual({
      mode: "major",
      bucketBits: 10,
    });
  });

  it("throttles only a split dataset that folded within the interval", () => {
    const now = new Date(Date.parse(at) + 60_000);
    const later = new Date(Date.parse(at) + 121_000);
    expect(
      throttled({ base: null, delta: fold("delta", 10) }, settings, now),
    ).toBe(false);
    expect(
      throttled({ base: fold("base", 1_000_000), delta: null }, settings, now),
    ).toBe(false);
    expect(
      throttled(
        { base: fold("base", 5_000_000, 6), delta: null },
        settings,
        now,
      ),
    ).toBe(true);
    expect(
      throttled(
        { base: fold("base", 5_000_000, 6), delta: null },
        settings,
        later,
      ),
    ).toBe(false);
  });
});

describe("filter read plans", () => {
  const file = (key: string, min: string | null, max: string | null) => ({
    bucket: 0,
    ordinal: 0,
    key,
    rows: 10,
    records: 10,
    bytes: 100,
    min_ts: min,
    max_ts: max,
  });
  const version = {
    dataset_id: "ds_1",
    version: 3,
    state: "ready" as const,
    record_count: 30,
    base: {
      id: "f1",
      kind: "base" as const,
      version: 2,
      bucket_bits: 0,
      rows: 30,
      records: 30,
      bytes: 300,
      created_at: "2025-03-01T00:00:00.000Z",
      files: [
        file("jan", "2025-01-01T00:00:00.000Z", "2025-01-31T00:00:00.000Z"),
        file("feb", "2025-02-01T00:00:00.000Z", "2025-02-28T00:00:00.000Z"),
        file("none", null, null),
      ],
    },
    delta: null,
  };
  const storage = {
    presignDownload: async (key: string) => key,
  } as unknown as Parameters<typeof workerPlan>[0];
  const keys = async (range: { after?: number; before?: number }) =>
    (await workerPlan(storage, version, range)).base.map((f) => f.url);

  it("leaves out base files with no record in a time-bounded filter's range", async () => {
    expect(await keys({})).toEqual(["jan", "feb", "none"]);
    expect(await keys({ after: Date.parse("2025-02-01") })).toEqual(["feb"]);
    expect(await keys({ before: Date.parse("2025-02-01") })).toEqual(["jan"]);
    expect(
      await keys({
        after: Date.parse("2025-01-15"),
        before: Date.parse("2025-02-02"),
      }),
    ).toEqual(["jan", "feb"]);
  });
});

describe("fold throttle", () => {
  const at = "2026-12-03T00:00:00.000Z";
  const fold = (kind: "base" | "delta", created_at = at) => ({
    id: kind,
    kind,
    version: 1,
    bucket_bits: 6,
    rows: 5_000_000,
    records: 5_000_000,
    bytes: 1,
    files: [],
    created_at,
  });
  const settings = {
    majorRatio: 0.1,
    majorRows: 20_000_000,
    baseMinRows: 100_000,
    intervalSeconds: 120,
    maxRows: 16_000_000,
    maxParts: 10_000,
    maxChunkRows: 128_000_000,
  };

  it("defers a commit's fold of a dataset with a base that folded within the interval", () => {
    const soon = new Date(Date.parse(at) + 60_000);
    const later = new Date(Date.parse(at) + 121_000);
    expect(
      throttled({ base: null, delta: fold("delta") }, settings, soon),
    ).toBe(false);
    expect(throttled({ base: fold("base"), delta: null }, settings, soon)).toBe(
      true,
    );
    expect(
      throttled({ base: fold("base"), delta: null }, settings, later),
    ).toBe(false);
    // The delta's fold counts too.
    const recent = fold(
      "delta",
      new Date(Date.parse(at) + 100_000).toISOString(),
    );
    expect(
      throttled({ base: fold("base"), delta: recent }, settings, later),
    ).toBe(true);
  });
});
