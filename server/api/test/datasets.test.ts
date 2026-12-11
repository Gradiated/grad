import { gzipSync } from "node:zlib";

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { createModelCatalog } from "../src/catalog.js";
import {
  makeTestApp,
  TRAINER_KEY,
  WORKSPACE_A,
  type TestApp,
} from "./fixtures/app.js";
import {
  createSftRun,
  FakeWorker,
  sftRecords,
  sha256Hex,
} from "./fixtures/worker.js";

const trajectoryPair = (group: string) => [
  {
    schema: "grad.trajectory/1",
    group_id: group,
    role: "chosen",
    input: {
      messages: [{ role: "user", content: "Merge this diff." }],
      features: { tier: "pro" },
    },
    output: {
      turns: [{ role: "assistant", content: "clean merged code" }],
      token_ids: [1, 2],
    },
    scores: { tests_passed: 1 },
    metadata: { inference_id: "inf_1" },
  },
  {
    schema: "grad.trajectory/1",
    group_id: group,
    role: "rejected",
    input: { messages: [{ role: "user", content: "Merge this diff." }] },
    output: { turns: [{ role: "assistant", content: "truncated" }] },
  },
];

describe("datasets, uploads and imports", () => {
  let t: TestApp;
  let worker: FakeWorker;

  beforeEach(async () => {
    t = await makeTestApp();
    worker = new FakeWorker(t);
  });

  afterEach(async () => {
    await t.close();
  });

  it("creates datasets explicitly and refuses duplicates", async () => {
    const created = await t.json("/v1/datasets", {
      body: { name: "support-prod", metadata: { team: "a" } },
    });
    expect(created.status).toBe(201);
    expect(created.body).toMatchObject({
      name: "support-prod",
      version: 0,
      record_count: 0,
      metadata: { team: "a" },
    });
    expect(created.body).not.toHaveProperty("storage_key");
    const dup = await t.json("/v1/datasets", {
      body: { name: "support-prod" },
    });
    expect(dup.status).toBe(409);
    expect(dup.body).toMatchObject({ code: "dataset_exists" });
    const missing = await t.json("/v1/datasets/nope");
    expect(missing.status).toBe(404);
  });

  it("versions every append and pins runs to the version at creation", async () => {
    const v1 = await t.json("/v1/datasets/support/records", {
      body: { records: sftRecords(10) },
    });
    expect(v1.body).toMatchObject({ version: 1, record_count: 10 });
    const run = await createSftRun(t, { records: 5 });
    expect(run.dataset_version).toBe(2);

    await t.json("/v1/datasets/support/records", {
      body: { records: sftRecords(7, "late"), metadata: { source: "late" } },
    });
    const ds = await t.json("/v1/datasets/support");
    expect(ds.body).toMatchObject({
      version: 3,
      record_count: 22,
      metadata: { source: "late" },
    });

    const job = await worker.claim();
    expect(job?.dataset).toMatchObject({ version: 2, record_count: 15 });
    expect(await worker.downloadDataset(job!)).toHaveLength(15);

    const pinned = await t.json<{ total: number; version: number }>(
      "/v1/datasets/support/records?version=1",
    );
    expect(pinned.body).toMatchObject({ total: 10, version: 1 });
    const bad = await t.json("/v1/datasets/support/records?version=9");
    expect(bad.status).toBe(422);
    expect(bad.body).toMatchObject({ code: "dataset_version_not_found" });
  });

  it("lists version provenance and inspects a pinned record with raw data opt-in", async () => {
    const root = "/v1/datasets/versions-test";
    const id = "trace-123";
    const raw = {
      version: 1,
      objects: [{ id, payload: { vendor_field: "preserved" } }],
    };
    await t.json(`${root}/records`, {
      body: { records: [{ id, prompt: "first", raw }] },
    });
    await t.json(`${root}/records`, {
      body: { records: [{ id, prompt: "second" }] },
    });

    const head = await t.json<{ next_cursor: string }>(
      `${root}/versions?limit=1`,
    );
    expect(head.status).toBe(200);
    expect(head.body).toMatchObject({
      data: [
        {
          version: 2,
          state: "ready",
          record_count: 1,
          kind: "push",
          counts: { written_rows: 1 },
        },
      ],
      next_cursor: "2",
    });
    const older = await t.json(
      `${root}/versions?cursor=${head.body.next_cursor}`,
    );
    expect(older.body).toMatchObject({
      data: [
        { version: 1, kind: "push" },
        { version: 0, kind: "created", record_count: 0 },
      ],
      next_cursor: null,
    });
    expect((await t.json(`${root}/versions?cursor=abc`)).status).toBe(422);

    const pinned = await t.json(
      `${root}/records?version=1&id=${id}&include_raw=true`,
    );
    expect(pinned.body).toMatchObject({
      total: 1,
      version: 1,
      data: [{ id, prompt: "first", raw }],
      next_cursor: null,
    });
    const implicit = await t.json<{ data: unknown[] }>(
      `${root}/records?version=1`,
    );
    expect(implicit.body.data[0]).not.toHaveProperty("raw");
    const missing = await t.json(`${root}/records?version=1&id=missing`);
    expect(missing.body).toMatchObject({
      total: 0,
      data: [],
      next_cursor: null,
    });
  });

  it("stores parts as Parquet segments, addressed by their records", async () => {
    const records = sftRecords(50).map((r, i) => ({ ...r, id: `r${i}` }));
    await t.json("/v1/datasets/packed/records", { body: { records } });
    // Pushing the same records again is a no-op: no new version.
    const again = await t.json("/v1/datasets/packed/records", {
      body: { records },
    });
    expect(again.body).toMatchObject({ version: 1, record_count: 50 });
    const more = sftRecords(3, "more").map((r, i) => ({ ...r, id: `m${i}` }));
    await t.json("/v1/datasets/packed/records", { body: { records: more } });
    const dataset = await t.deps.store.datasets.get("ws_a", "packed");
    const [part, second] = await t.deps.store.datasets.partsOf(dataset!.id, 2);
    expect(part!.key).toBe(
      `ws/ws_a/datasets/${dataset!.id}/${part!.sha256}.parquet`,
    );
    expect(part!.sha256).toMatch(/^[0-9a-f]{64}$/);
    expect(part).toMatchObject({ format: "parquet", rows: 50, count: 50 });
    const stored = await t.deps.storage.get(part!.key);
    expect(part!.bytes).toBe(stored.byteLength);
    expect(Buffer.from(stored.subarray(-4)).toString("latin1")).toBe("PAR1");
    expect(second).toMatchObject({ rows: 3, count: 3 });

    // The listing pages through the merged version; a job gets a read plan
    // of presigned segment URLs and merges them itself.
    const listed = await t.json<{ total: number }>(
      "/v1/datasets/packed/records?limit=1",
    );
    expect(listed.body.total).toBe(53);
    const run = await t.json("/v1/runs", {
      body: {
        dataset: "packed",
        name: "packed-sft",
        recipe: { kind: "sft", model: "test/tiny-qwen3", batch_size: 4 },
      },
    });
    expect(run.status).toBe(202);
    const job = await worker.claim();
    const res = await t.request(job!.dataset!.download_url, {
      token: TRAINER_KEY,
    });
    expect(res.headers.get("content-type")).toMatch(/application\/json/);
    const plan = (await res.clone().json()) as {
      format: string;
      deltas: Array<{ rows: number }>;
    };
    expect(plan.format).toBe("grad.dataset/2");
    // One merged delta: the fold of both pushes.
    expect(plan.deltas.map((d) => d.rows)).toEqual([53]);
    const read = await worker.downloadDataset(job!);
    expect(read.map((r) => r.id)).toEqual([
      ...records.map((r) => r.id),
      ...more.map((r) => r.id),
    ]);
  });

  it("fails on a part whose stored bytes are not Parquet, and 410s on a missing one", async () => {
    await t.json("/v1/datasets/broken/records", {
      body: { records: sftRecords(2) },
    });
    const dataset = await t.deps.store.datasets.get("ws_a", "broken");
    const version = await t.deps.store.datasets.getVersion(dataset!.id, 1);
    // Readers read the version's fold, not its ingest parts.
    const key = version!.delta!.files[0]!.key;
    const swap = async (bytes: Uint8Array) => {
      await t.deps.storage.delete(key);
      await t.deps.storage.put(key, bytes);
    };

    await swap(Buffer.from('{"messages":[]}\n'));
    let res = await t.json("/v1/datasets/broken/records");
    expect(res.status).toBe(500);
    await swap(gzipSync(Buffer.from('{"id":"other"}\n')));
    res = await t.json("/v1/datasets/broken/records");
    expect(res.status).toBe(500);

    // A part gone from the bucket (restored without it) is a 410, not a bug.
    await t.deps.storage.delete(key);
    res = await t.json("/v1/datasets/broken/records");
    expect([res.status, res.body.code]).toEqual([410, "dataset_part_missing"]);
  });

  it("gives records without ids batch-derived ids, so a re-push changes nothing", async () => {
    const first = await t.json("/v1/datasets/repush/records", {
      body: { records: sftRecords(4) },
    });
    expect(first.body).toMatchObject({ version: 1, record_count: 4 });
    const again = await t.json("/v1/datasets/repush/records", {
      body: { records: sftRecords(4) },
    });
    expect(again.body).toMatchObject({ version: 1, record_count: 4 });
    const listed = await t.json<{ data: Array<{ id: string }> }>(
      "/v1/datasets/repush/records",
    );
    const ids = listed.body.data.map((r) => r.id);
    expect(ids).toHaveLength(4);
    expect(ids.every((id) => /^rec_[0-9a-f]{16}$/.test(id))).toBe(true);
    // Identical records within one push stay distinct records; the same push
    // sent again is still a no-op.
    const twin = sftRecords(1)[0]!;
    const triple = { records: [twin, twin, twin] };
    const three = await t.json("/v1/datasets/triples/records", {
      body: triple,
    });
    expect(three.body).toMatchObject({ version: 1, record_count: 3 });
    const repeat = await t.json("/v1/datasets/triples/records", {
      body: triple,
    });
    expect(repeat.body).toMatchObject({ version: 1, record_count: 3 });
    const tripled = await t.json<{ data: Array<{ id: string }> }>(
      "/v1/datasets/triples/records",
    );
    expect(new Set(tripled.body.data.map((r) => r.id)).size).toBe(3);
    // A client batching one push (2 + 1 records) keeps all three, too.
    await t.json("/v1/datasets/batched/records", {
      body: { records: [twin, twin] },
    });
    const last = await t.json("/v1/datasets/batched/records", {
      body: { records: [twin] },
    });
    expect(last.body).toMatchObject({ version: 2, record_count: 3 });
  });

  it("counts merged records when a push repeats ids (r8 E1)", async () => {
    const withIds = (n: number, tag: string) =>
      sftRecords(n, tag).map((r, i) => ({ ...r, id: `id${i}` }));
    await t.json("/v1/datasets/merged/records", {
      body: { records: withIds(3, "a") },
    });
    const changed = await t.json("/v1/datasets/merged/records", {
      body: { records: withIds(2, "b") },
    });
    expect(changed.body).toMatchObject({ version: 2, record_count: 3 });
    expect((await t.json("/v1/datasets/merged")).body).toMatchObject({
      record_count: 3,
    });
    const listed = await t.json<{ total: number }>(
      "/v1/datasets/merged/records",
    );
    expect(listed.body.total).toBe(3);
  });

  it("makes concurrent identical pushes one version (r8 E3)", async () => {
    const records = sftRecords(5, "same");
    const results = await Promise.all(
      Array.from({ length: 6 }, () =>
        t.json("/v1/datasets/racing/records", { body: { records } }),
      ),
    );
    expect(results.map((r) => r.status).every((s) => s < 300)).toBe(true);
    expect((await t.json("/v1/datasets/racing")).body).toMatchObject({
      version: 1,
      record_count: 5,
    });
  });

  it("keeps every concurrent append (no in-process locks)", async () => {
    await Promise.all(
      Array.from({ length: 10 }, (_, i) =>
        t.json("/v1/datasets/many/records", {
          body: { records: sftRecords(3, `p${i}`) },
        }),
      ),
    );
    const ds = await t.json("/v1/datasets/many");
    expect(ds.body).toMatchObject({ version: 10, record_count: 30 });
    const all = await t.json<{ data: unknown[]; total: number }>(
      "/v1/datasets/many/records?limit=1000",
    );
    expect(all.body.data).toHaveLength(30);
  });

  it("paginates records with a cursor", async () => {
    await t.json("/v1/datasets/pages/records", {
      body: { records: sftRecords(5) },
    });
    await t.json("/v1/datasets/pages/records", {
      body: { records: sftRecords(5, "b") },
    });
    const seen: unknown[] = [];
    let cursor: string | null = null;
    do {
      const query: string = cursor ? `&cursor=${cursor}` : "";
      const page: { body: { data: unknown[]; next_cursor: string | null } } =
        await t.json(`/v1/datasets/pages/records?limit=3${query}`);
      seen.push(...page.body.data);
      cursor = page.body.next_cursor;
    } while (cursor);
    expect(seen).toHaveLength(10);
    const bad = await t.json("/v1/datasets/pages/records?cursor=WyJ4Il0");
    expect(bad.status).toBe(422);
  });

  it("reads a version a page at a time (score updates merged) and samples a big one", async () => {
    const records = Array.from({ length: 12_000 }, (_, i) => ({
      id: `r${i}`,
      messages: [
        { role: "user", content: `q${i}` },
        { role: "assistant", content: `a${i}` },
      ],
    }));
    await t.json("/v1/datasets/big/records", { body: { records } });
    // A later score for a record on the second page.
    await t.json("/v1/datasets/big/records", {
      body: {
        records: [
          { id: "r7001", scores: { ok: 1 }, metadata: { score_update: true } },
        ],
      },
    });
    const { version } = await t.services.datasets.resolve(WORKSPACE_A, "big");

    let n = 0;
    let scored: unknown = null;
    for await (const record of t.services.datasets.records(version)) {
      expect(record.id).toBe(`r${n}`);
      if (record.id === "r7001") scored = record.scores;
      n += 1;
    }
    expect(n).toBe(12_000);
    expect(scored).toEqual({ ok: 1 });

    const all = await t.services.datasets.sample(version, 20_000);
    expect(all).toMatchObject({ total: 12_000 });
    expect(all.records).toHaveLength(12_000);
    const some = await t.services.datasets.sample(version, 7_000);
    expect(some.total).toBe(12_000);
    expect(some.records).toHaveLength(7_000);
    expect(some.records[0]?.id).toBe("r0");
    expect(some.records.at(-1)?.id).toBe("r6999");
  });

  it("preserves grad.trajectory/1 fields and rejects unknown keys instead of dropping them", async () => {
    await t.json("/v1/datasets/prefs/records", {
      body: { records: trajectoryPair("pair_1") },
    });
    const page = await t.json<{ data: Array<Record<string, unknown>> }>(
      "/v1/datasets/prefs/records",
    );
    expect(page.body.data[0]).toMatchObject({
      schema: "grad.trajectory/1",
      group_id: "pair_1",
      role: "chosen",
      input: { features: { tier: "pro" } },
      output: { token_ids: [1, 2] },
    });

    const unknown = await t.json("/v1/datasets/prefs/records", {
      body: { records: [{ foo: "bar" }] },
    });
    expect(unknown.status).toBe(422);
    expect(unknown.body).toMatchObject({ code: "unknown_field" });
    expect(String((unknown.body as { detail: string }).detail)).toMatch(
      /^records\.0\.foo: unknown field \(fields here: schema, id, /,
    );
  });

  it("stores boolean scores as 1 and 0", async () => {
    const pushed = await t.json("/v1/datasets/flags/records", {
      body: {
        records: [
          {
            id: "f1",
            messages: [{ role: "user", content: "hi" }],
            scores: { "cheap/m": true, "strong/m": false, q: 0.5 },
          },
        ],
      },
    });
    expect(pushed.status).toBeLessThan(300);
    const page = await t.json<{ data: Array<Record<string, unknown>> }>(
      "/v1/datasets/flags/records",
    );
    expect(page.body.data[0]?.scores).toEqual({
      "cheap/m": 1,
      "strong/m": 0,
      q: 0.5,
    });
  });

  it("plans the documented DPO trajectory-group format and rejects shapes a recipe cannot train", async () => {
    await t.json("/v1/datasets/prefs/records", {
      body: {
        records: [
          ...trajectoryPair("g1"),
          ...trajectoryPair("g2"),
          trajectoryPair("g3")[0],
        ],
      },
    });
    const plan = await t.json<{ usable_records: number; warnings: string[] }>(
      "/v1/runs/plan",
      {
        body: {
          dataset: "prefs",
          name: "dpo",
          recipe: { kind: "dpo", model: "test/tiny-qwen3" },
        },
      },
    );
    expect(plan.status).toBe(200);
    expect(plan.body.usable_records).toBe(2);
    expect(plan.body.warnings.join(" ")).toMatch(
      /only a chosen or only a rejected/,
    );

    await t.json("/v1/datasets/queries/records", {
      body: { records: [{ query: "q", positive: "p" }] },
    });
    const sft = await t.json("/v1/runs/plan", {
      body: {
        dataset: "queries",
        name: "x",
        recipe: { kind: "sft", model: "test/tiny-qwen3" },
      },
    });
    expect(sft.status).toBe(422);
    expect(sft.body).toMatchObject({ code: "no_usable_records" });
    const created = await t.json("/v1/runs", {
      body: {
        dataset: "queries",
        name: "x",
        recipe: { kind: "sft", model: "test/tiny-qwen3" },
      },
    });
    expect(created.status).toBe(422);
  });

  it("renders chat templates for chat models only", async () => {
    await t.json("/v1/datasets/support/records", {
      body: { records: sftRecords(4) },
    });
    const res = await t.json<{ examples: unknown[]; token_counts: string }>(
      "/v1/datasets/support/render",
      { body: { model: "qwen/qwen3.5-9b", limit: 2 } },
    );
    expect(res.status).toBe(200);
    expect(res.body.examples).toHaveLength(2);
    expect(res.body.token_counts).toBe("estimated");
    const conflict = await t.json("/v1/datasets/support/render", {
      body: { model: "qwen/qwen3.5-9b", thinking: "on" },
    });
    expect(conflict.status).toBe(422);
    expect(conflict.body).toMatchObject({ code: "render_conflict" });
    const encApp = await makeTestApp({
      catalog: createModelCatalog(
        JSON.stringify([
          {
            id: "test/tiny-bert",
            hf_repo: null,
            family: "encoder",
            adapters: ["encoder_full"],
            price_per_million_tokens_usd: 0.1,
            max_context_tokens: 512,
            template_revision: "bge@1",
            calibrated_lrs: { embedding: 2e-5 },
          },
        ]),
      ),
    });
    try {
      await encApp.json("/v1/datasets/support/records", {
        body: { records: sftRecords(2) },
      });
      const encoder = await encApp.json("/v1/datasets/support/render", {
        body: { model: "test/tiny-bert" },
      });
      expect(encoder.status).toBe(422);
    } finally {
      await encApp.close();
    }
  });

  it("estimates render tokens with the base's chars_per_token, like the plan", async () => {
    const long = "word ".repeat(400);
    await t.json("/v1/datasets/dense/records", {
      body: {
        records: [
          {
            messages: [
              { role: "user", content: long },
              { role: "assistant", content: long },
            ],
          },
        ],
      },
    });
    const tokens = async (model: string) =>
      (
        await t.json<{ examples: Array<{ total_tokens: number }> }>(
          "/v1/datasets/dense/render",
          { body: { model } },
        )
      ).body.examples[0]?.total_tokens ?? 0;

    // Qwen3.5 has 4.5 characters a token in the catalog, test/tiny-qwen3 the default 4.
    expect(t.deps.catalog.charsPerToken("qwen/qwen3.5-4b")).toBe(4.5);
    const qwen35 = await tokens("qwen/qwen3.5-4b");
    const qwen3 = await tokens("test/tiny-qwen3");
    expect(qwen35).toBeLessThan(qwen3 * 0.95);
    expect(qwen35).toBeGreaterThan(qwen3 * 0.85);
  });

  it("renders the first conversations even when they sit past the first page of records", async () => {
    // 150 records with no prompt to render (more than one read page), then chats.
    const answersOnly = Array.from({ length: 150 }, (_, i) => ({
      id: `bare-${i}`,
      messages: [{ role: "assistant", content: `answer ${i}` }],
    }));
    await t.json("/v1/datasets/mixed/records", {
      body: { records: [...answersOnly, ...sftRecords(3)] },
    });
    const res = await t.json<{ examples: Array<{ record_id: string }> }>(
      "/v1/datasets/mixed/render",
      { body: { model: "qwen/qwen3.5-9b", limit: 2 } },
    );
    expect(res.status).toBe(200);
    expect(res.body.examples).toHaveLength(2);
    expect(
      res.body.examples.every((e) => !e.record_id.startsWith("bare-")),
    ).toBe(true);
  });

  it("a transient error while building a claimed import requeues it (spending the attempt) and fails the claim", async () => {
    const file = Buffer.from('{"messages":[]}\n');
    const ticket = await t.json<{
      upload_id: string;
      url: string;
      headers: Record<string, string>;
    }>("/v1/uploads", {
      body: {
        purpose: "dataset_import",
        filename: "traces.jsonl",
        size_bytes: file.byteLength,
        sha256: sha256Hex(file),
      },
    });
    await t.request(ticket.body.url, {
      method: "PUT",
      headers: ticket.body.headers,
      body: file,
    });
    const imp = await t.json<{ id: string }>("/v1/datasets/traces/imports", {
      body: { source: { kind: "upload", upload_id: ticket.body.upload_id } },
    });
    const presign = vi
      .spyOn(t.deps.storage, "presignDownload")
      .mockRejectedValueOnce(new Error("The security token has expired"));
    const claim = () =>
      worker.call<{ job: { id: string; attempt: number } | null }>(
        "/v1/trainer-jobs/claim",
        { worker_id: worker.workerId, lease_seconds: 60, kinds: ["import"] },
      );
    expect((await claim()).status).toBe(500);
    expect(
      (await t.json<Record<string, unknown>>(`/v1/imports/${imp.body.id}`))
        .body,
    ).toMatchObject({
      status: "queued",
      error:
        "Attempt 1 couldn't start (The security token has expired); requeued.",
    });
    expect((await claim()).body.job).toMatchObject({
      id: imp.body.id,
      attempt: 2,
    });
    presign.mockRestore();
  });

  it("imports an uploaded file through an import job", async () => {
    const file = Buffer.from('{"messages":[]}\n');
    const ticket = await t.json<{
      upload_id: string;
      url: string;
      headers: Record<string, string>;
    }>("/v1/uploads", {
      body: {
        purpose: "dataset_import",
        filename: "traces.jsonl",
        size_bytes: file.byteLength,
        sha256: sha256Hex(file),
      },
    });
    expect(ticket.status).toBe(201);
    expect(ticket.body.url).toMatch(/^http:\/\/127\.0\.0\.1:\d+\//);
    // Uploads are content-addressed: the ticket's id is the file's sha256.
    expect(ticket.body.upload_id).toBe(sha256Hex(file));

    const early = await t.json("/v1/datasets/traces/imports", {
      body: { source: { kind: "upload", upload_id: ticket.body.upload_id } },
    });
    expect(early.status).toBe(409);
    expect(early.body).toMatchObject({ code: "upload_incomplete" });

    expect(
      (
        await t.request(ticket.body.url, {
          method: "PUT",
          headers: ticket.body.headers,
          body: file,
        })
      ).status,
    ).toBe(200);
    const imp = await t.json<{ id: string; status: string }>(
      "/v1/datasets/traces/imports",
      {
        body: {
          source: {
            kind: "upload",
            upload_id: ticket.body.upload_id,
            format: "jsonl",
          },
          connector: "otel",
        },
      },
    );
    expect(imp.status).toBe(202);
    expect(imp.body).toMatchObject({
      status: "queued",
      dataset: "traces",
      connector: "otel",
    });
    // An unkeyed retry into the same dataset must not queue a second
    // import: (dataset, file) is the import's natural key.
    const sameDataset = await t.json<{ id: string }>(
      "/v1/datasets/traces/imports",
      {
        body: { source: { kind: "upload", upload_id: ticket.body.upload_id } },
      },
    );
    expect(sameDataset.status).toBe(202);
    expect(sameDataset.body.id).toBe(imp.body.id);

    const job = await worker.claim();
    expect(job?.kind).toBe("import");
    const source = job!.import!.source as {
      kind: string;
      download_url: string;
    };
    expect(source.kind).toBe("upload");
    const downloaded = await t.request(source.download_url);
    expect(Buffer.from(await downloaded.arrayBuffer()).equals(file)).toBe(true);
    expect((await worker.heartbeat(job!)).body).toMatchObject({
      should_stop: false,
    });

    // The worker validates records and uploads parts itself (grad-server
    // never reads them); it reports what it dropped at completion.
    const records = [
      ...sftRecords(3),
      { ...sftRecords(1)[0], id: "r-scored", scores: { csat: 1 } },
    ];
    const batch = await worker.records(job!, 0, records);
    expect(batch.body).toEqual({ staged: true });
    // A retry whose first response was lost is stored once.
    const retry = await worker.records(job!, 0, records);
    expect(retry.status).toBe(200);
    expect(retry.body).toEqual({ staged: false });
    const progress = await t.json(`/v1/imports/${imp.body.id}`);
    expect(progress.body).toMatchObject({
      imported_count: 4,
      dropped_count: 0,
      detected_scores: ["csat"],
    });
    // A part must be the object the worker uploaded.
    const missing = await worker.call(`/v1/trainer-jobs/${job!.id}/parts`, {
      ...worker.ref(job!),
      seq: 1,
      upload_id: "b".repeat(64),
      sha256: "b".repeat(64),
      count: 1,
      records: 1,
    });
    expect(missing.body).toMatchObject({
      status: 409,
      code: "upload_incomplete",
    });

    const before = await t.json("/v1/datasets/traces");
    expect(before.body).toMatchObject({ version: 0 });
    const done = await worker.complete(job!, {
      status: "completed",
      import_summary: { dropped_count: 3, detected_scores: ["latency"] },
    });
    expect(done.body.import).toMatchObject({
      status: "completed",
      imported_count: 4,
      dropped_count: 3,
      detected_scores: ["csat", "latency"],
      dataset_version: 1,
    });
    const again = await worker.complete(job!, { status: "completed" });
    expect(again.status).toBe(200);

    const got = await t.json(`/v1/imports/${imp.body.id}`);
    expect(got.body).toMatchObject({ status: "completed", imported_count: 4 });
    const listed = await t.json<{ data: unknown[] }>("/v1/imports");
    expect(listed.body.data).toHaveLength(1);
    expect((await t.json("/v1/datasets/traces")).body).toMatchObject({
      version: 1,
      record_count: 4,
    });
  });

  it("queues Hugging Face imports with a column mapping and handles failure and lease expiry", async () => {
    const imp = await t.json<{ id: string; source: Record<string, unknown> }>(
      "/v1/datasets/prefs/imports",
      {
        body: {
          source: {
            kind: "hf",
            repo: "trl-lib/ultrafeedback_binarized",
            split: "train",
            columns: { chosen: "chosen", rejected: "rejected" },
            limit: 2000,
          },
        },
      },
    );
    expect(imp.status).toBe(202);
    expect(imp.body.source).toMatchObject({
      kind: "hf",
      repo: "trl-lib/ultrafeedback_binarized",
      limit: 2000,
    });
    // r8 P2-19: dot segments and paths are not Hub ids (the worker would load a local dir).
    for (const repo of [
      "../etc",
      "workerstate/..",
      "a/.",
      ".hidden",
      "a..b/c",
      "a/b/c",
    ]) {
      const badRepo = await t.json("/v1/datasets/prefs/imports", {
        body: { source: { kind: "hf", repo } },
      });
      expect(badRepo.status, repo).toBe(422);
    }

    for (let attempt = 1; attempt <= 3; attempt += 1) {
      const job = await worker.claim();
      expect(job?.attempt).toBe(attempt);
      await worker.records(job!, 0, sftRecords(2));
      t.clock.advanceSeconds(81);
      await t.services.maintenance.tick();
    }
    const failed = await t.json(`/v1/imports/${imp.body.id}`);
    expect(failed.body).toMatchObject({ status: "failed" });
    // Failed initial import cleans up the empty v0 dataset rather than leaving a zombie.
    expect((await t.json("/v1/datasets/prefs")).status).toBe(404);

    const second = await t.json<{ id: string }>("/v1/datasets/prefs/imports", {
      body: { source: { kind: "hf", repo: "org/name" } },
    });
    const job = await worker.claim();
    // A claim retried after a lost response returns the same job.
    expect(await worker.claim()).toMatchObject({ id: job!.id, attempt: 1 });
    const aborted = await worker.complete(job!, { status: "abandoned" });
    expect(aborted.body.import).toMatchObject({ status: "queued" });
    const job2 = await worker.claim();
    // Abandons count toward max_attempts like lease expiries.
    expect(
      (await t.deps.store.imports.getById(job2!.id))?.failed_attempts,
    ).toBe(1);
    const stale = await worker.call(`/v1/trainer-jobs/${job2!.id}/uploads`, {
      worker_id: worker.workerId,
      attempt: 1,
      kind: "records",
      sha256: "a".repeat(64),
      size_bytes: 10,
    });
    expect(stale.status).toBe(409);
    const res = await worker.complete(job2!, {
      status: "failed",
      error: "repo not found",
    });
    expect(res.body.import).toMatchObject({
      status: "failed",
      error: "repo not found",
    });
    expect((await t.json(`/v1/imports/${second.body.id}`)).body).toMatchObject({
      status: "failed",
    });
  });

  it("imports a file again once its earlier import of it failed", async () => {
    const file = Buffer.from('{"messages":[]}\n');
    const ticket = await t.json<{
      upload_id: string;
      url: string;
      headers: Record<string, string>;
    }>("/v1/uploads", {
      body: {
        purpose: "dataset_import",
        filename: "traces.jsonl",
        size_bytes: file.byteLength,
        sha256: sha256Hex(file),
      },
    });
    await t.request(ticket.body.url, {
      method: "PUT",
      headers: ticket.body.headers,
      body: file,
    });
    const importIt = () =>
      t.json<{ id: string; status: string }>("/v1/datasets/traces/imports", {
        body: { source: { kind: "upload", upload_id: ticket.body.upload_id } },
      });
    const first = await importIt();
    const job = (await worker.claim())!;
    expect(job.id).toBe(first.body.id);
    await worker.complete(job, { status: "failed", error: "worker bug" });

    const again = await importIt();
    expect(again.status).toBe(202);
    expect(again.body.id).not.toBe(first.body.id);
    expect(again.body.status).toBe("queued");
    // While that one lives, the file maps to it.
    expect((await importIt()).body.id).toBe(again.body.id);
  });

  it("scopes imports and uploads to the caller's workspace", async () => {
    const other = await t.mintKey("ws_b", ["admin"]);
    const imp = await t.json<{ id: string }>("/v1/datasets/x/imports", {
      body: { source: { kind: "hf", repo: "org/name" } },
    });
    expect(
      (await t.json(`/v1/imports/${imp.body.id}`, { token: other })).status,
    ).toBe(404);

    const file = Buffer.from("x");
    const ticket = await t.json<{
      upload_id: string;
      url: string;
      headers: Record<string, string>;
    }>("/v1/uploads", {
      body: {
        purpose: "dataset_import",
        filename: "f",
        size_bytes: 1,
        sha256: sha256Hex(file),
      },
    });
    await t.request(ticket.body.url, {
      method: "PUT",
      headers: ticket.body.headers,
      body: file,
    });
    const stolen = await t.json("/v1/datasets/x/imports", {
      token: other,
      body: { source: { kind: "upload", upload_id: ticket.body.upload_id } },
    });
    // Upload ids resolve inside the caller's workspace only.
    expect(stolen.status).toBe(409);
    expect(stolen.body).toMatchObject({ code: "upload_incomplete" });
    const malformed = await t.json("/v1/datasets/x/imports", {
      body: { source: { kind: "upload", upload_id: "../../etc" } },
    });
    expect(malformed.body).toMatchObject({ code: "unknown_upload" });
  });
});
