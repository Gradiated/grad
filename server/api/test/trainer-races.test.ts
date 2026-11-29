import { afterEach, describe, expect, it } from "vitest";

import { createNoopBillingAdapter } from "../src/adapters.js";
import { makeTestApp, WORKSPACE_A, type TestApp } from "./fixtures/app.js";
import { datum, tensor, trainerClient } from "./fixtures/trainer.js";
import { FakeWorker } from "./fixtures/worker.js";

/**
 * The trainer's server-side state machine under the races a real deployment
 * has: concurrent posts, stale and out-of-order worker results, close(abort)
 * during an op, a workspace out of balance, expiring payloads.
 */
describe("trainer races", () => {
  let t: TestApp;
  let balance = true;

  const setup = async () => {
    balance = true;
    t = await makeTestApp({
      settings: { maxAttempts: 3 },
      billing: {
        ...createNoopBillingAdapter(),
        canContinue: async () => balance,
      },
    });
    const worker = new FakeWorker(t);

    return { worker, ...trainerClient(t, worker) };
  };

  afterEach(async () => {
    await t.close();
  });

  it("close(abort) fails the ops the worker has not taken, finishes the ones it has, then tells it to close", async () => {
    const c = await setup();
    const trainer = await c.create();
    for (const seq of [1, 2, 3]) {
      await c.submit(trainer.id, "optim_step", { seq, lr: 1e-4 });
    }
    const job = await c.claim();
    expect((await c.next(job, 0)).body.op?.seq).toBe(1);
    expect((await c.next(job, 1)).body.op?.seq).toBe(2); // prefetched

    const closed = await t.json(`/v1/trainers/${trainer.id}/close`, {
      body: { abort: true },
    });
    expect(closed.status).toBe(200);
    // Op 3 never reached the worker: it fails at once.
    expect((await c.ops(trainer.id))[0]).toMatchObject({
      seq: 3,
      status: "failed",
      error: { code: "trainer_closed" },
    });
    // The worker applies the ops it took, so they report as done (the final
    // state has their steps), and the trainer's step matches that state.
    expect(
      (await c.result(job, 1, { step: 1, ...c.skipped })).body.accepted,
    ).toBe(true);
    expect((await c.next(job, 1)).body.op?.seq).toBe(2);
    expect(
      (await c.result(job, 2, { step: 2, ...c.skipped })).body.accepted,
    ).toBe(true);
    expect((await c.getTrainer(trainer.id)).step).toBe(2);
    // ...and the next poll says close, instead of idling out the GPU.
    const answer = await c.next(job, 2);
    expect(answer.body).toMatchObject({ op: null, close: true });
    const done = await c.worker.call(`/v1/trainer-jobs/${job.id}/complete`, {
      ...c.worker.ref(job),
      status: "completed",
      tokens_processed: 0,
    });
    expect(done.status, JSON.stringify(done.body)).toBe(200);
    expect((await c.getTrainer(trainer.id)).status).toBe("closed");
  });

  it("refuses results out of seq order, for ops the attempt never took, and from a drained attempt", async () => {
    const c = await setup();
    const trainer = await c.create();
    for (const seq of [1, 2, 3]) {
      await c.submit(trainer.id, "optim_step", { seq, lr: 1e-4 });
    }
    const job = await c.claim();
    await c.next(job, 0);
    await c.next(job, 1);

    // Op 3 was never taken: not this attempt's to finish.
    const untaken = await c.result(job, 3, c.skipped);
    expect(untaken.body.accepted).toBe(false);
    expect((await c.ops(trainer.id))[0]).toMatchObject({
      seq: 3,
      status: "queued",
    });
    // Op 2 before op 1: refused, the trainer's applied seq never goes back.
    const early = await c.result(job, 2, { step: 5, ...c.skipped });
    expect(early.status).toBe(409);
    expect((early.body as { code?: string }).code).toBe("op_out_of_order");
    expect((await c.result(job, 1, { step: 1, ...c.skipped })).status).toBe(
      200,
    );
    expect((await c.result(job, 2, { step: 2, ...c.skipped })).status).toBe(
      200,
    );
    expect((await c.getTrainer(trainer.id)).step).toBe(2);

    // A drain hands op 3 on; a late result from the drained attempt is refused.
    await c.next(job, 2);
    const state = await c.saveState(job, 2);
    expect((await c.park(job, state, true)).body.parked).toBe(true);
    const second = new FakeWorker(t, "worker-2");
    const job2 = await c.claim(second);
    expect((await c.next(job2, 2, 0, second)).body.op?.seq).toBe(3);
    const late = await c.result(job, 3, c.skipped);
    expect(late.status).toBe(409);
    expect((late.body as { code?: string }).code).toBe("lease_lost");
    expect((await c.ops(trainer.id))[0]).toMatchObject({
      seq: 3,
      status: "running",
    });
    expect((await c.result(job2, 3, c.skipped, second)).body.accepted).toBe(
      true,
    );
  });

  it("creates one release when an export's result is posted twice at once", async () => {
    const c = await setup();
    const trainer = await c.create();
    await c.submit(trainer.id, "export", { seq: 1, name: "twice" });
    const job = await c.claim();
    await c.next(job, 0);
    const uploadId = await c.worker.upload(job, "artifact", "lora-bundle");
    const body = {
      upload_id: uploadId,
      manifest: { adapter: { rank: 32, alpha: 32 } },
      result: {},
    };
    const posts = await Promise.all([
      c.result(job, 1, body),
      c.result(job, 1, body),
      c.result(job, 1, body),
    ]);
    expect(posts.map((p) => p.status)).toEqual([200, 200, 200]);
    expect(posts.filter((p) => p.body.accepted)).toHaveLength(1);
    const releases = await t.json<{ data: Array<{ name: string }> }>(
      "/v1/artifacts?limit=50",
    );
    expect(releases.body.data.filter((a) => a.name === "twice")).toHaveLength(
      1,
    );
  });

  it("never loads a trainer the workspace can't pay for: its ops fail billing_denied and it parks", async () => {
    const c = await setup();
    const trainer = await c.create();
    await c.submit(trainer.id, "forward_backward", {
      seq: 1,
      data: [datum(5)],
      loss: { type: "cross_entropy" },
    });
    await c.submit(trainer.id, "optim_step", { seq: 2, lr: 1e-4 });
    balance = false;

    // No worker loads it (a drained worker's requeue would otherwise loop).
    expect(await c.worker.claim({ kinds: ["trainer"] })).toBeNull();
    const parked = await c.getTrainer(trainer.id);
    expect(parked).toMatchObject({ status: "parked", pending_ops: 0 });
    expect(parked.reserved_cost_usd).toBe(0);
    const ops = await c.ops(trainer.id);
    expect(ops.map((o) => [o.seq, o.status, o.error?.code])).toEqual([
      [2, "failed", "billing_denied"],
      [1, "failed", "billing_denied"],
    ]);

    // Topped up: the next op resumes it.
    balance = true;
    expect(
      (await c.submit(trainer.id, "optim_step", { seq: 3, lr: 1e-4 })).status,
    ).toBe(202);
    await c.claim();
    expect((await c.getTrainer(trainer.id)).status).toBe("ready");
  });

  it("resumes a from_artifact trainer from its own state after its starting artifact is deleted", async () => {
    const c = await setup();
    // An artifact to start from: a trainer's export.
    const first = await c.create();
    await c.submit(first.id, "export", { seq: 1, name: "start" });
    const exporter = await c.claim();
    await c.next(exporter, 0);
    const uploadId = await c.worker.upload(exporter, "artifact", "start-lora");
    await c.result(exporter, 1, {
      upload_id: uploadId,
      manifest: { adapter: { rank: 8, alpha: 16 } },
      result: {},
    });
    const exported = (await c.ops(first.id))[0]!.result as {
      artifact: { id: string };
    };
    await t.json(`/v1/trainers/${first.id}/close`, { body: {} });
    expect((await c.next(exporter, 1)).body.close).toBe(true);
    await c.worker.call(`/v1/trainer-jobs/${exporter.id}/complete`, {
      ...c.worker.ref(exporter),
      status: "completed",
      tokens_processed: 0,
    });

    const trainer = await c.create({
      model: undefined,
      from_artifact: exported.artifact.id,
    });
    await c.submit(trainer.id, "optim_step", { seq: 1, lr: 1e-4 });
    const job = await c.claim();
    expect(job.base?.artifact_id).toBe(exported.artifact.id);
    await c.next(job, 0);
    await c.result(job, 1, c.skipped);
    const state = await c.saveState(job, 1);
    expect((await c.park(job, state)).body.parked).toBe(true);

    const deleted = await t.request(`/v1/artifacts/${exported.artifact.id}`, {
      method: "DELETE",
    });
    expect(deleted.status).toBe(204);
    await c.submit(trainer.id, "optim_step", { seq: 2, lr: 1e-4 });
    const resumed = await c.claim();
    expect(resumed.resume?.checkpoint_id).toBe(state);
    expect(resumed.base).toBeNull(); // the state carries the initial adapter
    expect((await c.getTrainer(trainer.id)).status).toBe("ready");
  });

  it("deletes per-token results after 24 hours, inline ones too, and keeps the small ones", async () => {
    const c = await setup();
    const trainer = await c.create();
    await c.submit(trainer.id, "forward", { seq: 1, data: [datum(4)] });
    await c.submit(trainer.id, "forward_backward", {
      seq: 2,
      data: [datum(4)],
      loss: { type: "cross_entropy" },
    });
    const job = await c.claim();
    await c.next(job, 0);
    await c.result(job, 1, {
      tokens: 4,
      result: {
        logprobs: [tensor([0, -1, -1, -1], "float32")],
        loss: null,
        loss_sum: null,
        weight_sum: null,
        metrics: null,
      },
    });
    await c.next(job, 1);
    await c.result(job, 2, {
      tokens: 4,
      result: {
        loss: 1,
        loss_sum: 3,
        weight_sum: 3,
        metrics: { tokens: 4, trained_tokens: 3, token_accuracy: 0 },
      },
    });

    t.clock.advanceDays(1.1);
    expect(await t.services.trainers.expireResults(t.clock.now())).toBe(1);
    const [fb, fwd] = await c.ops(trainer.id);
    expect([fwd!.status, fwd!.result, fwd!.error?.code]).toEqual([
      "done",
      undefined,
      "result_expired",
    ]);
    expect(fb!.result).toMatchObject({ loss: 1 });
    expect(await t.services.trainers.expireResults(t.clock.now())).toBe(0);
  });

  it("refuses a sample whose results could not be posted back (too many generated tokens)", async () => {
    const c = await setup();
    const trainer = await c.create({ max_cost_usd: 1000 });
    const res = await c.submit(trainer.id, "sample", {
      seq: 1,
      prompts: Array.from({ length: 1024 }, () => ({
        tokens: tensor([1, 2, 3], "int32"),
      })),
      num_samples: 64,
      max_tokens: 1024,
    });
    expect(res.status).toBe(422);
    expect((res.body as { code?: string }).code).toBe("sample_too_large");
    // A seq past Postgres's integer is refused like any bad body, not a 500.
    const huge = await c.submit(trainer.id, "optim_step", {
      seq: 3_000_000_000,
      lr: 1e-4,
    });
    expect(huge.status).toBe(422);
    expect((await c.getTrainer(trainer.id)).next_seq).toBe(1);
  });

  it("stores a large request once and leaves no object behind a refused one", async () => {
    const c = await setup();
    const trainer = await c.create({ max_cost_usd: 0.0002 });
    const big = Array.from({ length: 64 }, () => datum(2000)); // 128k tokens: over the cap
    const refused = await c.submit(trainer.id, "forward", {
      seq: 1,
      data: big,
    });
    expect((refused.body as { code?: string }).code).toBe("budget_exceeded");
    const prefix = `ws/${encodeURIComponent(WORKSPACE_A)}/trainers/${trainer.id}`;
    expect(
      await t.deps.storage.listOlder(prefix, new Date(Date.now() + 60_000), 10),
    ).toEqual([]);
  });
  it("writes a large request before taking the trainer's lock: a stalled storage blocks nothing else", async () => {
    const c = await setup();
    const trainer = await c.create();
    // Storage stalls (an S3 brownout) on the big request's write.
    const storage = t.deps.storage;
    const put = storage.put.bind(storage);
    let release: () => void = () => undefined;
    const stalled = new Promise<void>((resolve) => {
      release = resolve;
    });
    let stalls = 0;
    storage.put = async (...args: Parameters<typeof storage.put>) => {
      if (args[0].endsWith("-in.json")) {
        stalls += 1;
        await stalled;
      }
      return put(...args);
    };
    const big = Array.from({ length: 64 }, () => datum(512));
    const pending = c.submit(trainer.id, "forward", { seq: 1, data: big });
    await expect.poll(() => stalls).toBe(1);
    // The trainer's row lock is free: a close (which takes it) answers now.
    const closed = await Promise.race([
      t.json(`/v1/trainers/${trainer.id}/close`, { body: {} }),
      new Promise<null>((resolve) => setTimeout(() => resolve(null), 3000)),
    ]).finally(release);
    expect(closed?.status).toBe(200);
    // The closed trainer refuses the op, and its request object is deleted.
    expect(((await pending).body as { code?: string }).code).toBe(
      "trainer_closed",
    );
    storage.put = put;
    const prefix = `ws/${encodeURIComponent(WORKSPACE_A)}/trainers/${trainer.id}`;
    expect(
      await storage.listOlder(prefix, new Date(Date.now() + 60_000), 10),
    ).toEqual([]);
  });

  it("closes a deleted workspace's trainers: parked, queued and running, their ops failed", async () => {
    const c = await setup();
    const running = await c.create();
    await c.submit(running.id, "optim_step", { seq: 1, lr: 1e-4 });
    await c.submit(running.id, "optim_step", { seq: 2, lr: 1e-4 });
    const job = await c.claim();
    await c.next(job, 0);
    const queued = await c.create();
    await c.submit(queued.id, "optim_step", { seq: 1, lr: 1e-4 });

    await t.services.workspaces.set(WORKSPACE_A, "deleted");
    expect((await c.getTrainer(queued.id)).status).toBe("closed");
    // The op its worker had taken finishes; the one it had not fails.
    expect((await c.ops(running.id)).map((o) => o.error?.code)).toEqual([
      "trainer_closed",
      undefined,
    ]);
    expect((await c.result(job, 1, c.skipped)).body.accepted).toBe(true);
    // Its worker is told to close at once.
    expect((await c.next(job, 1)).body.close).toBe(true);
  });

  it("refuses adapter with from_artifact and reports trainer_lost details on load or resume failure", async () => {
    const c = await setup();
    const bad = await t.json<{ code: string }>("/v1/trainers", {
      body: {
        from_artifact: "any@2026-11-29-1",
        adapter: { kind: "lora", rank: 8, alpha: 8 },
        max_cost_usd: 5,
      },
    });
    expect(bad.status).toBe(422);
    expect(bad.body.code).toBe("validation_error");

    // Load failure completing `failed` marks pending ops trainer_lost with checkpoint fields.
    const loading = await c.create();
    await c.submit(loading.id, "optim_step", { seq: 1, lr: 1e-4 });
    const job = await c.claim();
    await c.worker.call(`/v1/trainer-jobs/${job.id}/complete`, {
      ...c.worker.ref(job),
      status: "failed",
      error: "bad adapter weights",
    });
    expect((await c.ops(loading.id))[0]?.error).toMatchObject({
      code: "trainer_lost",
      message: "bad adapter weights",
      checkpoint_id: null,
      step: 0,
      last_applied_seq: 0,
    });

    // Missing starting artifact at claim also reports trainer_lost with checkpoint fields.
    const first = await c.create();
    await c.submit(first.id, "export", { seq: 1, name: "ephemeral" });
    const exporter = await c.claim();
    await c.next(exporter, 0);
    const uploadId = await c.worker.upload(exporter, "artifact", "lora-bytes");
    await c.result(exporter, 1, {
      upload_id: uploadId,
      manifest: { adapter: { rank: 8, alpha: 16 } },
      result: {},
    });
    const exported = (await c.ops(first.id))[0]!.result as {
      artifact: { id: string };
    };
    await t.json(`/v1/trainers/${first.id}/close`, { body: {} });
    await c.next(exporter, 1);
    await c.worker.call(`/v1/trainer-jobs/${exporter.id}/complete`, {
      ...c.worker.ref(exporter),
      status: "completed",
      tokens_processed: 0,
    });
    const staged = await c.create({
      model: undefined,
      from_artifact: exported.artifact.id,
    });
    await c.submit(staged.id, "optim_step", { seq: 1, lr: 1e-4 });
    expect(
      (
        await t.request(`/v1/artifacts/${exported.artifact.id}`, {
          method: "DELETE",
        })
      ).status,
    ).toBe(204);
    const claimRes = await c.worker.call<{ job: unknown }>(
      "/v1/trainer-jobs/claim",
      { worker_id: "w-1", kinds: ["trainer"] },
    );
    expect(claimRes.body.job).toBeNull();
    expect((await c.getTrainer(staged.id)).status).toBe("failed");
    expect((await c.ops(staged.id))[0]?.error).toMatchObject({
      code: "trainer_lost",
      checkpoint_id: null,
      step: 0,
      last_applied_seq: 0,
    });
  });
});
