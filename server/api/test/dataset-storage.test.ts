import { gzipSync } from "node:zlib";

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { encodeSegment, recordToRow } from "../src/segments/format.js";
import { convertLegacyParts } from "../src/services/dataset-convert.js";
import { throttled } from "../src/services/dataset-jobs.js";
import { ServerUnavailable, createWorkerClient } from "../src/worker/client.js";
import { makeTestApp, WORKSPACE_A, type TestApp } from "./fixtures/app.js";
import { sql } from "./fixtures/postgres.js";
import { FakeWorker, sftRecords, sha256Hex } from "./fixtures/worker.js";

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
    intervalSeconds: 120,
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
