import { afterEach, beforeEach, describe, expect, it } from "vitest";

import {
  artifactKey,
  jobBlobKey,
  stagingKey,
} from "../src/services/uploads.js";
import { makeTestApp, WORKSPACE_A, type TestApp } from "./fixtures/app.js";
import { sql } from "./fixtures/postgres.js";
import {
  createSftRun,
  FakeWorker,
  sftRecords,
  sha256Hex,
} from "./fixtures/worker.js";

describe("data model: one queue, artifacts, staged parts, sweeps", () => {
  let t: TestApp;
  let worker: FakeWorker;

  beforeEach(async () => {
    t = await makeTestApp();
    worker = new FakeWorker(t);
  });

  afterEach(async () => {
    await t.close();
  });

  it("serves no deploy, route, embeddings or feedback paths: those are Gradiated Cloud's inference API", async () => {
    for (const [method, path] of [
      ["POST", "/v1/deployments"],
      ["GET", "/v1/deployments"],
      ["GET", "/v1/deployments/router"],
      ["POST", "/v1/deployments/router/rollback"],
      ["POST", "/v1/route"],
      ["POST", "/v1/embeddings"],
      ["POST", "/v1/feedback"],
    ] as const) {
      const res = await t.json<{ code: string }>(path, {
        method,
        ...(method === "POST" ? { body: {} } : {}),
      });
      expect(res.status, path).toBe(404);
      expect(res.body.code, path).toBe("route_not_found");
    }
  });

  it("promotes a checkpoint into the artifacts/ prefix, once per name, and keeps it past checkpoint expiry", async () => {
    const run = await createSftRun(t);
    const job = (await worker.claim())!;
    await worker.checkpoint(job, 5, "ckpt-five", { format: "peft_lora" });
    await worker.checkpoint(job, 6, "ckpt-six");
    const [ckpt] = (
      await t.json<{ data: Array<{ id: string; sha256: string }> }>(
        `/v1/runs/${run.id}/checkpoints`,
      )
    ).body.data;

    const promoted = await t.json<{
      id: string;
      sha256: string;
      checkpoint_id: string;
    }>(`/v1/checkpoints/${ckpt!.id}/promote`, { body: { name: "best" } });
    expect(promoted.status).toBe(201);
    expect(promoted.body).toMatchObject({
      sha256: sha256Hex("ckpt-five"),
      checkpoint_id: ckpt!.id,
    });
    const again = await t.json<{ id: string }>(
      `/v1/checkpoints/${ckpt!.id}/promote`,
      { body: { name: "best" } },
    );
    expect(again.body.id).toBe(promoted.body.id);
    // Checkpoints are never servable: the release gets its own copy under
    // the content-addressed artifacts/ prefix.
    const blob = jobBlobKey(run as never, 1, sha256Hex("ckpt-five"));
    const release = await t.deps.store.artifacts.get(
      WORKSPACE_A,
      promoted.body.id,
    );
    expect(release?.storage_key).toBe(
      artifactKey(WORKSPACE_A, sha256Hex("ckpt-five")),
    );
    // The copy keeps a full-object SHA-256 checksum equal to the recorded one.
    expect((await t.deps.storage.head(release!.storage_key))?.sha256).toBe(
      release?.sha256,
    );
    expect(release?.provenance).toEqual({
      source: "run",
      run_id: run.id,
      trainer_id: null,
      uploader: null,
      uri: null,
    });

    // Past the TTL both checkpoints and their job blobs go; the release stays.
    t.clock.advanceDays(31);
    await worker.heartbeat(job).catch(() => undefined);
    const report = await t.services.maintenance.tick();
    expect(report.deletedCheckpoints).toBe(2);
    expect(await t.deps.storage.head(blob)).toBeNull();
    expect(
      await t.deps.storage.head(
        jobBlobKey(run as never, 1, sha256Hex("ckpt-six")),
      ),
    ).toBeNull();
    const download = await t.request(
      `/v1/artifacts/${promoted.body.id}/download`,
    );
    expect(await download.text()).toBe("ckpt-five");
  });

  it("an import commits only its final attempt's staged parts and deletes the rest", async () => {
    const imp = await t.json<{ id: string }>("/v1/datasets/staged/imports", {
      body: { source: { kind: "hf", repo: "o/n" } },
    });
    const post = (
      job: { id: string; attempt: number },
      w: FakeWorker,
      seq: number,
      n: number,
    ) => w.records(job, seq, sftRecords(n));

    const first = (await worker.claim())!;
    expect((await post(first, worker, 0, 4)).status).toBe(200);
    const [stalePart] = (await t.deps.store.datasets.listStaged(first.id, 1))
      .parts;
    const staleKey = stalePart!.key;
    expect(staleKey).toMatch(
      `${jobBlobKey({ workspace_id: WORKSPACE_A, id: imp.body.id }, 1, "")}`,
    );
    expect(await t.deps.storage.head(staleKey)).not.toBeNull();
    t.clock.advanceSeconds(90);
    await t.services.maintenance.tick();

    const second = new FakeWorker(t, "worker-2");
    const job = (await second.claim())!;
    expect(job.attempt).toBe(2);
    await post(job, second, 0, 2);
    await post(job, second, 1, 3);
    const done = await second.call<{
      import: { imported_count: number; dataset_version: number };
    }>(`/v1/trainer-jobs/${job.id}/complete`, {
      ...second.ref(job),
      status: "completed",
    });
    expect(done.body.import).toMatchObject({
      imported_count: 5,
      dataset_version: 1,
    });
    expect(
      (await t.json<{ record_count: number }>("/v1/datasets/staged")).body
        .record_count,
    ).toBe(5);
    expect(await t.deps.storage.head(staleKey)).toBeNull();
  });

  it("a failed initial import drops its staged parts and cleans up the empty v0 dataset", async () => {
    const created = await t.json<{ id: string }>(
      "/v1/datasets/dropped/imports",
      {
        body: { source: { kind: "hf", repo: "o/n" } },
      },
    );
    const job = (await worker.claim())!;
    await worker.records(job, 0, sftRecords(2));
    const failed = await worker.call<{ import: { status: string } }>(
      `/v1/trainer-jobs/${job.id}/complete`,
      { ...worker.ref(job), status: "failed", error: "bad file" },
    );
    expect(failed.body.import.status).toBe("failed");
    expect(await t.deps.store.datasets.listStaged(job.id, 1)).toEqual({
      parts: [],
      dropped: 0,
      count: 0,
    });
    expect((await t.json("/v1/datasets/dropped")).status).toBe(404);
    expect(
      (await t.json<{ status: string }>(`/v1/imports/${created.body.id}`)).body
        .status,
    ).toBe("failed");
  });

  it("failed import keeps existing v1+ datasets and active concurrent imports, and invalid create leaves no v0 dataset", async () => {
    // 1. Synchronous validation failure (missing upload) leaves no zombie dataset.
    const badUpload = await t.json("/v1/datasets/ghost-upload/imports", {
      body: {
        source: { kind: "upload", upload_id: "a".repeat(64) },
      },
    });
    expect(badUpload.status).toBe(409);
    expect((await t.json("/v1/datasets/ghost-upload")).status).toBe(404);

    // 2. Existing v1 dataset is preserved when a subsequent import fails.
    const pushed = await t.json<{ version: number }>(
      "/v1/datasets/existing-ds/records",
      { body: { records: sftRecords(2) } },
    );
    expect(pushed.status).toBe(200);
    expect(pushed.body.version).toBe(1);
    await t.json("/v1/datasets/existing-ds/imports", {
      body: { source: { kind: "hf", repo: "bad/repo" } },
    });
    const impExisting = (await worker.claim())!;
    await worker.call(`/v1/trainer-jobs/${impExisting.id}/complete`, {
      ...worker.ref(impExisting),
      status: "failed",
      error: "repo not found",
    });
    const afterExisting = await t.json<{
      version: number;
      record_count: number;
    }>("/v1/datasets/existing-ds");
    expect(afterExisting.status).toBe(200);
    expect(afterExisting.body).toMatchObject({ version: 1, record_count: 2 });

    // 3. When two imports target a brand-new dataset and the first fails while
    //    the second is still queued, the dataset stays alive for the second.
    await t.json("/v1/datasets/concurrent-ds/imports", {
      body: { source: { kind: "hf", repo: "bad/first" } },
    });
    await t.json("/v1/datasets/concurrent-ds/imports", {
      body: { source: { kind: "hf", repo: "good/second" } },
    });
    const imp1 = (await worker.claim())!;
    await worker.call(`/v1/trainer-jobs/${imp1.id}/complete`, {
      ...worker.ref(imp1),
      status: "failed",
      error: "first failed",
    });
    expect((await t.json("/v1/datasets/concurrent-ds")).status).toBe(200);
    const imp2 = (await worker.claim())!;
    await worker.records(imp2, 0, sftRecords(3));
    await worker.call(`/v1/trainer-jobs/${imp2.id}/complete`, {
      ...worker.ref(imp2),
      status: "completed",
    });
    const afterConcurrent = await t.json<{
      version: number;
      record_count: number;
    }>("/v1/datasets/concurrent-ds");
    expect(afterConcurrent.status).toBe(200);
    expect(afterConcurrent.body).toMatchObject({ version: 1, record_count: 3 });
  });

  it("DELETE /v1/datasets/{name} deletes unreferenced datasets and rejects referenced ones with 409", async () => {
    // 404 on unknown dataset.
    expect(
      (await t.json("/v1/datasets/no-such-ds", { method: "DELETE" })).status,
    ).toBe(404);

    // Create + push a dataset, verify its part blob is removed on delete.
    const pushed = await t.json<{ id: string }>(
      "/v1/datasets/ephemeral/records",
      { body: { records: sftRecords(2) } },
    );
    expect(pushed.status).toBe(200);
    const parts = await t.deps.store.datasets.partsOf(pushed.body.id, 1);
    const partKey = parts[0]!.key;
    expect(await t.deps.storage.head(partKey)).not.toBeNull();

    const deleted = await t.request("/v1/datasets/ephemeral", {
      method: "DELETE",
    });
    expect(deleted.status).toBe(204);
    expect((await t.json("/v1/datasets/ephemeral")).status).toBe(404);
    expect(await t.deps.storage.head(partKey)).toBeNull();

    // Active queued import blocks deletion with 409 dataset_in_use.
    await t.json("/v1/datasets/importing-ds/imports", {
      body: { source: { kind: "hf", repo: "o/n" } },
    });
    const busyImport = await t.json<{ code: string }>(
      "/v1/datasets/importing-ds",
      { method: "DELETE" },
    );
    expect(busyImport.status).toBe(409);
    expect(busyImport.body.code).toBe("dataset_in_use");

    // Once the import finishes, the dataset can be deleted cleanly.
    const impJob = (await worker.claim())!;
    await worker.records(impJob, 0, sftRecords(2));
    await worker.call(`/v1/trainer-jobs/${impJob.id}/complete`, {
      ...worker.ref(impJob),
      status: "completed",
    });
    expect(
      (await t.request("/v1/datasets/importing-ds", { method: "DELETE" }))
        .status,
    ).toBe(204);

    // Dataset referenced by a run cannot be deleted (409 dataset_in_use).
    const run = await createSftRun(t);
    const inUseByRun = await t.json<{ code: string }>(
      `/v1/datasets/${run.dataset_name}`,
      { method: "DELETE" },
    );
    expect(inUseByRun.status).toBe(409);
    expect(inUseByRun.body.code).toBe("dataset_in_use");

    // Read-only key cannot delete a dataset (403 insufficient_scope).
    const readOnly = await t.json<{ secret: string }>("/v1/keys", {
      body: { name: "reader", scopes: ["datasets:read"] },
    });
    const denied = await t.json<{ code: string }>(
      `/v1/datasets/${run.dataset_name}`,
      { method: "DELETE", token: readOnly.body.secret },
    );
    expect(denied.status).toBe(403);
    expect(denied.body.code).toBe("forbidden");
  });

  it("sweeps job blobs nothing references once ORPHAN_BLOB_DAYS pass (r8 B3)", async () => {
    const run = await createSftRun(t);
    const job = (await worker.claim())!;
    await worker.checkpoint(job, 5, "kept");
    // A worker killed between upload and register leaves its blob behind.
    const orphan = jobBlobKey(run as never, 1, sha256Hex("never registered"));
    await t.deps.storage.put(orphan, Buffer.from("never registered"));
    const part = `ws/${WORKSPACE_A}/datasets/ds_x/${sha256Hex("p")}.jsonl.gz`;
    await t.deps.storage.put(part, Buffer.from("p"));
    const kept = jobBlobKey(run as never, 1, sha256Hex("kept"));

    expect((await t.services.maintenance.tick()).deletedOrphanBlobs).toBe(0);
    expect(await t.deps.storage.head(orphan)).not.toBeNull();
    // Object ages come from the filesystem, so age them by moving "now".
    t.clock.set(new Date(Date.now() + 8 * 86_400_000));
    await worker.heartbeat(job).catch(() => undefined);
    expect((await t.services.maintenance.tick()).deletedOrphanBlobs).toBe(1);
    expect(await t.deps.storage.head(orphan)).toBeNull();
    expect(await t.deps.storage.head(kept)).not.toBeNull();
    // Dataset parts are content-addressed and reused: never swept.
    expect(await t.deps.storage.head(part)).not.toBeNull();
  });

  it("sweeps staged uploads after 7 days and job events after the retention", async () => {
    const file = Buffer.from("old upload");
    const key = stagingKey(WORKSPACE_A, sha256Hex(file));
    await t.deps.storage.put(key, file);
    const run = await createSftRun(t);
    const job = (await worker.claim())!;
    await worker.progress(job, 1, 10);

    // Object ages come from the filesystem, so age them by moving "now".
    const real = t.clock.now();
    t.clock.set(new Date(Date.now() + 8 * 86_400_000));
    const swept = await t.services.uploads.sweepStaging(t.clock.now());
    expect(swept).toBe(1);
    expect(await t.deps.storage.head(key)).toBeNull();

    // The metric and the lifecycle events (queued, started, starting).
    const stored = (
      await t.json<{ data: unknown[] }>(`/v1/runs/${run.id}/events`)
    ).body.data.length;
    expect(stored).toBeGreaterThanOrEqual(4);
    t.clock.set(new Date(real.getTime() + 91 * 86_400_000));
    const report = await t.services.maintenance.tick();
    expect(report.deletedEvents).toBe(stored);
    expect(
      (await t.json<{ data: unknown[] }>(`/v1/runs/${run.id}/metrics`)).body
        .data,
    ).toEqual([]);
  });

  it("one tick deletes a backlog of expired job events far past one batch", async () => {
    const run = await createSftRun(t);
    // 12k metrics past retention (a fleet writes thousands a minute).
    await sql(
      `INSERT INTO grad_job_events (job_id, attempt, type, step, key, payload, created_at)
       SELECT $1, 1, 'metric', s, s::text, '{}'::jsonb, $2::timestamptz - interval '100 days'
       FROM generate_series(1, 12000) s`,
      [run.id, t.clock.now()],
    );

    const report = await t.services.maintenance.tick();
    expect(report.deletedEvents).toBe(12_000);
  });
});
