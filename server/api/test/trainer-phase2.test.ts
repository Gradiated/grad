import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { createNoopBillingAdapter } from "../src/adapters.js";
import { makeTestApp, type TestApp } from "./fixtures/app.js";
import { tensor, trainerClient } from "./fixtures/trainer.js";
import { FakeWorker } from "./fixtures/worker.js";

/** Trainer phase 2 on grad-server (design p7 §3): RL datums, continue prompts. */
describe("trainer phase 2", () => {
  let t: TestApp;
  let c: ReturnType<typeof trainerClient> & { worker: FakeWorker };

  beforeEach(async () => {
    t = await makeTestApp({ settings: { maxAttempts: 3 } });
    const worker = new FakeWorker(t);
    c = { worker, ...trainerClient(t, worker) };
  });

  afterEach(async () => {
    await t.close();
  });

  const ramp = (n: number) => Array.from({ length: n }, (_, i) => i + 1);
  const masked = (n: number) =>
    Array.from({ length: n }, (_, i) => (i === 0 ? 0 : 1));
  const rl = (n: number) => ({
    tokens: tensor(ramp(n), "int32"),
    weights: tensor(masked(n), "float32"),
    sampling_logprobs: tensor(
      masked(n).map((w) => -w),
      "float32",
    ),
    advantages: tensor(masked(n), "float32"),
  });
  const code = (res: { body: unknown }) => (res.body as { code: string }).code;

  it("takes the RL losses and refuses a datum without a field they read", async () => {
    const trainer = await c.create();
    for (const loss of [
      { type: "importance_sampling" },
      { type: "ppo", clip_low: 0.2, clip_high: 0.28 },
      { type: "cispo", clip_low: 0.15, clip_high: 0.25 },
      { type: "dro", beta: 0.1 },
    ]) {
      for (const field of ["weights", "sampling_logprobs", "advantages"]) {
        const { [field as keyof ReturnType<typeof rl>]: _, ...rest } = rl(4);
        const res = await c.submit(trainer.id, "forward_backward", {
          seq: 1,
          data: [rest],
          loss,
        });
        expect(res.status).toBe(422);
        expect(code(res)).toBe("invalid_datum");
        expect(JSON.stringify(res.body)).toContain(field);
      }
    }
    const chat = await c.submit(trainer.id, "forward_backward", {
      seq: 1,
      data: [{ messages: [{ role: "user", content: "hi" }] }],
      loss: { type: "ppo" },
    });
    expect(code(chat)).toBe("invalid_datum");
    const length = await c.submit(trainer.id, "forward_backward", {
      seq: 1,
      data: [{ ...rl(4), advantages: tensor([0, 1, 1], "float32") }],
      loss: { type: "ppo" },
    });
    expect(length.status).toBe(422);
    for (const badLoss of [
      { type: "ppo", clip_high: 1.5 },
      { type: "cispo", clip_low: -0.1 },
      { type: "dro", beta: 0 },
      { type: "dro", beta: 11 },
    ]) {
      const bad = await c.submit(trainer.id, "forward_backward", {
        seq: 1,
        data: [rl(4)],
        loss: badLoss,
      });
      expect(bad.status).toBe(422);
    }

    const ok = await c.submit(trainer.id, "forward_backward", {
      seq: 1,
      data: [rl(4)],
      loss: { type: "ppo", clip_high: 0.28 },
      temperature: 0.7,
    });
    expect(ok.status, JSON.stringify(ok.body)).toBe(202);
    const okCispo = await c.submit(trainer.id, "forward_backward", {
      seq: 2,
      data: [rl(4)],
      loss: { type: "cispo", clip_low: 0.1, clip_high: 0.25 },
      temperature: 0.7,
    });
    expect(okCispo.status, JSON.stringify(okCispo.body)).toBe(202);
    const okDro = await c.submit(trainer.id, "forward_backward", {
      seq: 3,
      data: [rl(4)],
      loss: { type: "dro", beta: 0.05 },
      temperature: 0.7,
    });
    expect(okDro.status, JSON.stringify(okDro.body)).toBe(202);
    const forward = await c.submit(trainer.id, "forward", {
      seq: 4,
      data: [rl(4)],
      weights: "initial",
      temperature: 0.7,
    });
    expect(forward.status, JSON.stringify(forward.body)).toBe(202);
    for (const bad of [{ temperature: 0 }, { weights: "snapshot:0" }]) {
      const res = await c.submit(trainer.id, "forward", {
        seq: 5,
        data: [rl(4)],
        ...bad,
      });
      expect(res.status).toBe(422);
    }

    // The worker gets the fields as sent.
    const job = await c.claim();
    const op = (await c.next(job, 0)).body.op;
    expect(op?.request).toMatchObject({
      loss: { type: "ppo", clip_low: 0.2, clip_high: 0.28 },
      temperature: 0.7,
    });
    expect(Object.keys((op?.request?.data as object[])[0] ?? {})).toEqual([
      "tokens",
      "weights",
      "sampling_logprobs",
      "advantages",
    ]);
  });

  it("reserves a continue prompt's trajectory plus its conversation, and clamps instead of refusing", async () => {
    // $1 per million tokens; a 1-token tensor is 4 bytes of base64 padding aside.
    const trainer = await c.create({ max_cost_usd: 1 });
    const messages = [
      { role: "user", content: "Hi." },
      { role: "assistant", content: "Hello" },
      { role: "tool", content: "42" },
    ];
    const res = await c.submit(trainer.id, "sample", {
      seq: 1,
      prompts: [
        { continue: { tokens: tensor(ramp(2000), "int32"), messages } },
      ],
      num_samples: 2,
      max_tokens: 1000, // 2000 + 1000 is over max_seq_len 2048: a continue clamps
    });
    expect(res.status, JSON.stringify(res.body)).toBe(202);
    const bound =
      Buffer.byteLength(JSON.stringify(messages)) + 64 * messages.length + 1024;
    const reserved = (await c.getTrainer(trainer.id)).reserved_cost_usd;
    expect(reserved).toBeCloseTo((2 * (2000 + bound + 1000)) / 1e6, 9);

    for (const bad of [
      { messages: messages.slice(0, 2) }, // ends with the assistant: nothing new
      { messages: messages.slice(0, 1) },
    ]) {
      const refused = await c.submit(trainer.id, "sample", {
        seq: 2,
        prompts: [{ continue: { tokens: tensor([1, 2], "int32"), ...bad } }],
        max_tokens: 8,
      });
      expect(refused.status).toBe(422);
    }
    const empty = await c.submit(trainer.id, "sample", {
      seq: 2,
      prompts: [{ continue: { tokens: tensor([], "int32"), messages } }],
      max_tokens: 8,
    });
    expect(empty.status).toBe(422);
  });

  // -- snapshots and the sample lane ----------------------------------------

  interface LaneOp {
    id: string;
    seq: number | null;
    lane: string;
    status: string;
    type: string;
    snapshot_seq: number | null;
    request_key: string | null;
    compute_ms: number | null;
    error: { code: string } | null;
    usage: { tokens: number; cost_usd: number };
    result?: Record<string, unknown>;
  }
  interface Snap {
    seq: number;
    status: string;
    step: number | null;
    last_sample_at: string | null;
  }
  interface Next {
    op: { seq: number; type: string } | null;
    close: boolean;
    samples: number;
    snapshots: number[];
  }

  const prompt = {
    prompts: [{ tokens: tensor([5, 6, 7], "int32") }],
    max_tokens: 4,
  };
  const sample = (
    id: string,
    seq: number,
    key: string,
    extra: Record<string, unknown> = {},
  ) =>
    t.json<LaneOp>(`/v1/trainers/${id}/snapshots/${seq}/sample`, {
      method: "POST",
      body: { ...prompt, request_key: key, ...extra },
    });
  const snapshots = async (id: string) =>
    (await t.json<{ data: Snap[] }>(`/v1/trainers/${id}/snapshots`)).body.data;
  const next = (
    job: { id: string; attempt: number },
    after: number,
    wait = 0,
  ) =>
    c.worker.call<Next>(`/v1/trainer-jobs/${job.id}/ops/next`, {
      ...c.worker.ref(job),
      after_seq: after,
      wait_s: wait,
    });
  const claimSamples = (
    job: { id: string; attempt: number },
    maxTokens = 1_000_000,
  ) =>
    c.worker.call<{
      ops: {
        id: string;
        snapshot_seq: number;
        request: Record<string, unknown>;
      }[];
    }>(`/v1/trainer-jobs/${job.id}/samples/claim`, {
      ...c.worker.ref(job),
      max_tokens: maxTokens,
      gather_ms: 0,
    });
  const sampleResult = (
    job: { id: string; attempt: number },
    opId: string,
    body: Record<string, unknown> = {},
  ) =>
    c.worker.call<{ accepted: boolean }>(
      `/v1/trainer-jobs/${job.id}/samples/${opId}/result`,
      {
        ...c.worker.ref(job),
        status: "done",
        result: { results: [] },
        tokens: 7,
        compute_ms: 40,
        ...body,
      },
    );
  const getOp = async (id: string, opId: string) =>
    (await t.json<LaneOp>(`/v1/trainers/${id}/ops/${opId}`)).body;
  /** A trainer whose snapshot 1 is live on a claimed worker. */
  const live = async (body: Record<string, unknown> = {}) => {
    const trainer = await c.create(body);
    expect((await c.submit(trainer.id, "snapshot", { seq: 1 })).status).toBe(
      202,
    );
    const job = await c.claim();
    const first = (await next(job, 0)).body;
    expect(first.op?.type).toBe("snapshot");
    await c.result(job, 1, {
      result: { snapshot: { seq: 1, step: 0 } },
      compute_ms: 3,
    });

    return { trainer, job };
  };

  it("runs a snapshot's samples on the sample lane: pending, live, claimed, billed, waited on", async () => {
    const trainer = await c.create();
    const snap = await c.submit(trainer.id, "snapshot", { seq: 1 });
    expect(snap.status).toBe(202);
    expect(snap.body).toMatchObject({
      seq: 1,
      lane: "train",
      type: "snapshot",
    });
    expect(await snapshots(trainer.id)).toMatchObject([
      { seq: 1, status: "pending", step: null },
    ]);
    // Sampling a pending snapshot is accepted at once; it runs once the snapshot op has.
    const queued = await sample(trainer.id, 1, "rollout-1/turn-0");
    expect(queued.status, JSON.stringify(queued.body)).toBe(202);
    expect(queued.body).toMatchObject({
      seq: null,
      lane: "sample",
      snapshot_seq: 1,
      request_key: "rollout-1/turn-0",
      status: "queued",
    });
    const job = await c.claim();
    const first = (await next(job, 0)).body;
    expect(first).toMatchObject({
      op: { seq: 1, type: "snapshot" },
      samples: 0,
      snapshots: [1],
    });
    expect((await claimSamples(job)).body.ops).toEqual([]); // not live yet
    await c.result(job, 1, {
      result: { snapshot: { seq: 1, step: 0 } },
      compute_ms: 3,
    });
    expect(await snapshots(trainer.id)).toMatchObject([
      { seq: 1, status: "live", step: 0 },
    ]);
    expect((await next(job, 1)).body).toMatchObject({
      op: null,
      samples: 1,
      snapshots: [1],
    });
    const claimed = (await claimSamples(job)).body.ops;
    expect(claimed.map((o) => o.id)).toEqual([queued.body.id]);
    expect(claimed[0]?.request).toEqual({
      ...prompt,
      num_samples: 1,
      temperature: 1,
      top_p: 1,
    });
    expect((await c.getTrainer(trainer.id)) as unknown).toMatchObject({
      sample_queue: { queued: 0, running: 1 },
    });

    // ops/wait blocks until the running op finishes, then returns every finished id requested.
    const waiting = t.json<{ data: LaneOp[] }>(
      `/v1/trainers/${trainer.id}/ops/wait`,
      {
        method: "POST",
        body: { ids: [queued.body.id], wait_s: 5 },
      },
    );
    expect((await sampleResult(job, queued.body.id)).body.accepted).toBe(true);
    expect((await waiting).body.data.map((o) => o.id)).toEqual([
      queued.body.id,
    ]);
    const both = await t.json<{ data: LaneOp[] }>(
      `/v1/trainers/${trainer.id}/ops/wait`,
      {
        method: "POST",
        body: { ids: [queued.body.id, snap.body.id], wait_s: 5 },
      },
    );
    expect(both.body.data.map((o) => o.id).sort()).toEqual(
      [queued.body.id, snap.body.id].sort(),
    );
    const done = await getOp(trainer.id, queued.body.id);
    expect(done).toMatchObject({
      status: "done",
      compute_ms: 40,
      usage: { tokens: 7 },
    });
    expect(done.result).toEqual({ type: "sample", results: [] });
    expect((await sampleResult(job, queued.body.id)).body.accepted).toBe(false); // stored once
    const after = (await c.getTrainer(trainer.id)) as unknown as {
      usage: { tokens: number };
      step: number;
      next_seq: number;
      reserved_cost_usd: number;
      utilization: { train_s: number; sample_s: number; ready_s: number };
    };
    expect(after).toMatchObject({
      usage: { tokens: 7 },
      step: 0,
      next_seq: 2,
      reserved_cost_usd: 0,
    });
    expect(after.utilization).toMatchObject({ train_s: 0.003, sample_s: 0.04 });
    expect((await snapshots(trainer.id))[0]?.last_sample_at).not.toBeNull();
  });

  it("refuses a snapshot past max_snapshots instead of evicting one, and samples of a released or unknown snapshot", async () => {
    const trainer = await c.create({ max_snapshots: 2 });
    expect((await c.submit(trainer.id, "snapshot", { seq: 1 })).status).toBe(
      202,
    );
    expect((await c.submit(trainer.id, "snapshot", { seq: 2 })).status).toBe(
      202,
    );
    const third = await c.submit(trainer.id, "snapshot", { seq: 3 });
    expect(third.status).toBe(409);
    expect(code(third)).toBe("too_many_snapshots");
    const queued = await sample(trainer.id, 1, "k1");
    const released = await t.json<Snap>(
      `/v1/trainers/${trainer.id}/snapshots/1`,
      { method: "DELETE" },
    );
    expect(released.body).toMatchObject({ seq: 1, status: "released" });
    expect(
      (
        await t.json<Snap>(`/v1/trainers/${trainer.id}/snapshots/1`, {
          method: "DELETE",
        })
      ).status,
    ).toBe(200); // idempotent
    expect((await getOp(trainer.id, queued.body.id)).error?.code).toBe(
      "snapshot_released",
    );
    expect(code(await sample(trainer.id, 1, "k2"))).toBe("snapshot_released");
    expect((await sample(trainer.id, 9, "k3")).status).toBe(404);
    expect(code(await sample(trainer.id, 9, "k3"))).toBe("snapshot_not_found");
    const forward = await c.submit(trainer.id, "forward", {
      seq: 3,
      data: [{ tokens: tensor([1, 2], "int32") }],
      weights: "snapshot:1",
    });
    expect(code(forward)).toBe("snapshot_released");
    expect((await c.submit(trainer.id, "snapshot", { seq: 3 })).status).toBe(
      202,
    ); // a slot is free again
    expect((await snapshots(trainer.id)).map((x) => x.seq)).toEqual([2, 3]);
  });

  it("makes a sample POST idempotent on request_key", async () => {
    const { trainer } = await live();
    const a = await sample(trainer.id, 1, "same");
    const b = await sample(trainer.id, 1, "same");
    expect([a.status, b.status]).toEqual([202, 200]);
    expect(b.body.id).toBe(a.body.id);
    const other = await sample(trainer.id, 1, "same", { max_tokens: 5 });
    expect(other.status).toBe(409);
    expect(code(other)).toBe("request_key_conflict");
  });

  it("batches queued samples by snapshot and generation config, oldest first, within the budget (including seeded ops)", async () => {
    const { trainer, job } = await live({ max_snapshots: 3 });
    await c.submit(trainer.id, "snapshot", { seq: 2 });
    await next(job, 1);
    await c.result(job, 2, { result: { snapshot: { seq: 2, step: 0 } } });
    const a = await sample(trainer.id, 1, "a");
    const b = await sample(trainer.id, 1, "b", { temperature: 0.7 });
    const c1 = await sample(trainer.id, 1, "c");
    const d = await sample(trainer.id, 2, "d");
    const e = await sample(trainer.id, 1, "e", { seed: 4 });
    const e2 = await sample(trainer.id, 1, "e2", { seed: 9 });
    const f = await sample(trainer.id, 1, "f");
    const ids = async (budget?: number) =>
      (await claimSamples(job, budget)).body.ops.map((o) => o.id);
    // 3 prompt + 4 tokens = 7 worst-case each: a budget of 14 takes two.
    expect(await ids(14)).toEqual([a.body.id, c1.body.id]);
    expect(await ids()).toEqual([b.body.id]);
    expect(await ids()).toEqual([d.body.id]);
    // Seeded ops share sample_key with same-config ops and coalesce into one GPU batch.
    expect(await ids()).toEqual([e.body.id, e2.body.id, f.body.id]);
    expect(await ids()).toEqual([]);
    // A requeued op (a drain mid-batch) runs again; a stale attempt's result is refused.
    expect(
      (await sampleResult(job, a.body.id, { status: "requeue" })).body.accepted,
    ).toBe(true);
    expect(await ids()).toEqual([a.body.id]);
    expect(
      (
        await c.worker.call<{ accepted: boolean }>(
          `/v1/trainer-jobs/${job.id}/samples/${a.body.id}/result`,
          {
            worker_id: c.worker.workerId,
            attempt: job.attempt + 1,
            status: "done",
            tokens: 1,
            compute_ms: 1,
          },
        )
      ).status,
    ).toBe(409);
  });

  it("fails a sample still queued at its deadline unrun and unbilled, and an expired sample never unparks a trainer", async () => {
    const { trainer, job } = await live();
    const late = await sample(trainer.id, 1, "late", { deadline_s: 1 });
    t.clock.advanceSeconds(2);
    expect((await next(job, 1)).body.samples).toBe(0);
    const failed = await getOp(trainer.id, late.body.id);
    expect(failed).toMatchObject({
      status: "failed",
      error: { code: "deadline_exceeded" },
      usage: { tokens: 0 },
    });
    expect((await c.getTrainer(trainer.id)).reserved_cost_usd).toBe(0);

    // Parked, then woken only by a sample that expires before any worker takes it.
    const ckpt = await c.saveState(job, 1);
    expect((await c.park(job, ckpt)).body.parked).toBe(true);
    expect((await c.getTrainer(trainer.id)).status).toBe("parked");
    await sample(trainer.id, 1, "wakes", { deadline_s: 1 });
    expect((await c.getTrainer(trainer.id)).status).toBe("queued");
    t.clock.advanceSeconds(2);
    expect(
      await t.services.trainers.expireSamples(t.clock.now()),
    ).toBeGreaterThan(0);
    expect((await c.getTrainer(trainer.id)).status).toBe("parked");
    expect(await c.worker.claim({ kinds: ["trainer"] })).toBeNull();
  });

  it("parks only with both lanes empty; a drain requeues a running sample; close waits for the sample lane", async () => {
    const { trainer, job } = await live();
    const s1 = await sample(trainer.id, 1, "s1");
    const ckpt = await c.saveState(job, 1);
    expect((await c.park(job, ckpt)).body.parked).toBe(false); // a sample is queued
    await claimSamples(job);
    expect((await c.park(job, ckpt)).body.parked).toBe(false); // ...and running
    expect((await c.park(job, ckpt, true)).body.parked).toBe(true); // draining: released anyway
    expect((await getOp(trainer.id, s1.body.id)).status).toBe("queued");
    expect((await c.getTrainer(trainer.id)).status).toBe("queued");
    expect((await snapshots(trainer.id))[0]?.status).toBe("live"); // carried by the park bundle

    const job2 = await c.claim();
    expect((await next(job2, 1)).body).toMatchObject({
      samples: 1,
      snapshots: [1],
    });
    await t.json(`/v1/trainers/${trainer.id}/close`, {
      method: "POST",
      body: {},
    });
    expect((await next(job2, 1)).body.close).toBe(false); // its sample still runs
    const [op] = (await claimSamples(job2)).body.ops;
    await sampleResult(job2, op!.id);
    expect((await next(job2, 1)).body.close).toBe(true);
    const done = await c.worker.call(`/v1/trainer-jobs/${job2.id}/complete`, {
      ...c.worker.ref(job2),
      status: "completed",
    });
    expect(done.status, JSON.stringify(done.body)).toBe(200);
    expect(await snapshots(trainer.id)).toEqual([]); // released with the worker
  });

  it("close(abort) and a lost worker fail both lanes and release the snapshots", async () => {
    const first = await live();
    const s1 = await sample(first.trainer.id, 1, "x");
    await t.json(`/v1/trainers/${first.trainer.id}/close`, {
      method: "POST",
      body: { abort: true },
    });
    expect((await getOp(first.trainer.id, s1.body.id)).error?.code).toBe(
      "trainer_closed",
    );

    const second = await (async () => {
      const trainer = await c.create();
      await c.submit(trainer.id, "snapshot", { seq: 1 });
      const w = new FakeWorker(t, "worker-2");
      const client = trainerClient(t, w);
      const job = await client.claim(w);
      await w.call(`/v1/trainer-jobs/${job.id}/ops/next`, {
        ...w.ref(job),
        after_seq: 0,
        wait_s: 0,
      });
      await client.result(
        job,
        1,
        { result: { snapshot: { seq: 1, step: 0 } } },
        w,
      );
      return { trainer, job };
    })();
    const s2 = await sample(second.trainer.id, 1, "y");
    t.clock.advance(10 * 60 * 1000);
    expect(await t.services.queue.expireLeases(t.clock.now())).toBeGreaterThan(
      0,
    );
    expect((await getOp(second.trainer.id, s2.body.id)).error?.code).toBe(
      "trainer_lost",
    );
    expect(await snapshots(second.trainer.id)).toEqual([]);
  });

  it("releases a live snapshot snapshot_ttl_s after its last sample, never one with samples pending", async () => {
    const { trainer, job } = await live({ snapshot_ttl_s: 60 });
    await sample(trainer.id, 1, "busy");
    t.clock.advanceSeconds(120);
    expect(await t.services.trainers.releaseIdleSnapshots(t.clock.now())).toBe(
      0,
    ); // queued
    const [op] = (await claimSamples(job)).body.ops;
    await sampleResult(job, op!.id);
    t.clock.advanceSeconds(30);
    expect(await t.services.trainers.releaseIdleSnapshots(t.clock.now())).toBe(
      0,
    );
    t.clock.advanceSeconds(31);
    expect(await t.services.trainers.releaseIdleSnapshots(t.clock.now())).toBe(
      1,
    );
    expect(await snapshots(trainer.id)).toEqual([]);
    expect((await next(job, 1)).body.snapshots).toEqual([]); // the worker drops it
  });

  it("caps the sample queue at 1024 with a 429 and Retry-After", async () => {
    const { trainer } = await live({ max_cost_usd: 1000 });
    for (let i = 0; i < 1024; i += 1) {
      const res = await sample(trainer.id, 1, `q${i}`);
      if (res.status !== 202)
        throw new Error(`${i}: ${JSON.stringify(res.body)}`);
    }
    const full = await sample(trainer.id, 1, "one-more");
    expect(full.status).toBe(429);
    expect(full.headers.get("retry-after")).toBe("1");
    expect(code(full)).toBe("sample_queue_full");
  }, 60_000);

  it("counts snapshot idle TTL from when the snapshot becomes live, not when it was enqueued", async () => {
    const trainer = await c.create({ snapshot_ttl_s: 60 });
    expect((await c.submit(trainer.id, "snapshot", { seq: 1 })).status).toBe(
      202,
    );
    // Trainer waits queued for 120 s (longer than snapshot_ttl_s) before a worker runs the snapshot op.
    t.clock.advanceSeconds(120);
    const job = await c.claim();
    expect((await next(job, 0)).body.op?.type).toBe("snapshot");
    await c.result(job, 1, { result: { snapshot: { seq: 1, step: 0 } } });

    // 1 second after becoming live, it must NOT be released yet.
    t.clock.advanceSeconds(1);
    expect(await t.services.trainers.releaseIdleSnapshots(t.clock.now())).toBe(
      0,
    );
    expect((await snapshots(trainer.id)).map((x) => x.seq)).toEqual([1]);

    // After a full snapshot_ttl_s (60 s) past becoming live, it is released.
    t.clock.advanceSeconds(60);
    expect(await t.services.trainers.releaseIdleSnapshots(t.clock.now())).toBe(
      1,
    );
    expect(await snapshots(trainer.id)).toEqual([]);
  });

  it("returns exact expired sample count, closes a closing trainer when its last sample expires, and re-parks on snapshot release", async () => {
    const { trainer, job } = await live({ max_snapshots: 2 });
    // 3 inline samples expire on 1 trainer -> exact count is 3 (not keys.length + trainerIds.length = 1).
    await sample(trainer.id, 1, "exp-1", { deadline_s: 1 });
    await sample(trainer.id, 1, "exp-2", { deadline_s: 1 });
    await sample(trainer.id, 1, "exp-3", { deadline_s: 1 });
    t.clock.advanceSeconds(2);
    expect(await t.services.trainers.expireSamples(t.clock.now())).toBe(3);

    // Park trainer, wake it with a sample, then release that snapshot -> trainer returns to parked.
    const ckpt = await c.saveState(job, 1);
    expect((await c.park(job, ckpt)).body.parked).toBe(true);
    expect((await c.getTrainer(trainer.id)).status).toBe("parked");
    await sample(trainer.id, 1, "wake-and-release");
    expect((await c.getTrainer(trainer.id)).status).toBe("queued");
    expect(
      (
        await t.json(`/v1/trainers/${trainer.id}/snapshots/1`, {
          method: "DELETE",
        })
      ).status,
    ).toBe(200);
    expect((await c.getTrainer(trainer.id)).status).toBe("parked");

    // Take a fresh snapshot 2, park, wake with a sample, call close(), then let sample expire -> closed (not stuck parked!).
    expect((await c.submit(trainer.id, "snapshot", { seq: 2 })).status).toBe(
      202,
    );
    const job2 = await c.claim();
    expect((await next(job2, 1)).body.op?.seq).toBe(2);
    await c.result(job2, 2, { result: { snapshot: { seq: 2, step: 0 } } });
    const ckpt2 = await c.saveState(job2, 2);
    expect((await c.park(job2, ckpt2)).body.parked).toBe(true);
    await sample(trainer.id, 2, "wake-then-close", { deadline_s: 1 });
    expect((await c.getTrainer(trainer.id)).status).toBe("queued");
    await t.json(`/v1/trainers/${trainer.id}/close`, {
      method: "POST",
      body: {},
    });
    expect((await c.getTrainer(trainer.id)).closing).toBe(true);
    t.clock.advanceSeconds(2);
    expect(await t.services.trainers.expireSamples(t.clock.now())).toBe(1);
    expect((await c.getTrainer(trainer.id)).status).toBe("closed");
    expect(await snapshots(trainer.id)).toEqual([]);
  });

  it("releases snapshots when closeIdle closes a parked trainer", async () => {
    const { trainer, job } = await live({ snapshot_ttl_s: 86_400 });
    const ckpt = await c.saveState(job, 1);
    expect((await c.park(job, ckpt)).body.parked).toBe(true);
    t.clock.advanceSeconds(8 * 86_400);
    expect(await t.services.trainers.closeIdle(t.clock.now())).toBe(1);
    expect((await c.getTrainer(trainer.id)).status).toBe("closed");
    expect(await snapshots(trainer.id)).toEqual([]);
  });

  it("writes large sample-lane payloads to S3 before acquiring the trainer row lock and cleans up on rejection", async () => {
    const { trainer } = await live({ max_cost_usd: 100 });
    const bigTokens = tensor(ramp(70_000), "int32"); // > 256 KiB base64 JSON
    const putKeys: string[] = [];
    const origPut = t.deps.storage.put.bind(t.deps.storage);
    let concurrentReadDoneDuringPut = false;
    t.deps.storage.put = async (key, data, options) => {
      putKeys.push(key);
      // While S3 put is in flight, a write lock on the trainer must NOT be held yet.
      await t.deps.store.transaction(async () => {
        const locked = await t.deps.store.trainers.lock(trainer.id);
        concurrentReadDoneDuringPut = locked !== null;
      });
      return origPut(key, data, options);
    };
    try {
      // Rejected by datum_too_long? No, continue prompt clamps; use a released snapshot so DB rejects after S3 put.
      await t.json(`/v1/trainers/${trainer.id}/snapshots/1`, {
        method: "DELETE",
      });
      const res = await t.json(
        `/v1/trainers/${trainer.id}/snapshots/1/sample`,
        {
          method: "POST",
          body: {
            prompts: [
              {
                continue: {
                  tokens: bigTokens,
                  messages: [
                    { role: "user", content: "hi" },
                    { role: "assistant", content: "ok" },
                    { role: "tool", content: "1" },
                  ],
                },
              },
            ],
            max_tokens: 4,
            request_key: "big-sample-released",
          },
        },
      );
      expect(res.status).toBe(409);
      expect(code(res)).toBe("snapshot_released");
      expect(concurrentReadDoneDuringPut).toBe(true);
      // Orphaned S3 payload must be cleaned up.
      expect(putKeys.length).toBe(1);
      expect(await t.deps.storage.head(putKeys[0]!)).toBeNull();
    } finally {
      t.deps.storage.put = origPut;
    }
  });

  it("never leaves a queued sample on a released snapshot when submitSample races releaseIdleSnapshots", async () => {
    const { trainer } = await live({ snapshot_ttl_s: 60 });
    t.clock.advanceSeconds(61);
    const [sub, rel] = await Promise.all([
      sample(trainer.id, 1, "race-key"),
      t.services.trainers.releaseIdleSnapshots(t.clock.now()),
    ]);
    const snap = await t.deps.store.trainers.getSnapshot(trainer.id, 1);
    if (sub.status === 202) {
      // If sample won, snapshot MUST still be live (not released!).
      expect(snap?.status).toBe("live");
      expect(rel).toBe(0);
    } else {
      // If sweep won, sample MUST have been rejected with snapshot_released.
      expect(sub.status).toBe(409);
      expect(code(sub)).toBe("snapshot_released");
      expect(snap?.status).toBe("released");
      expect(rel).toBe(1);
    }
  });

  it("skips gather_ms wait when the oldest runnable sample is streaming (runs alone)", async () => {
    const { trainer, job } = await live();
    const streaming = await sample(trainer.id, 1, "streaming-head", {
      stream: true,
    });
    expect(streaming.status).toBe(202);
    const started = Date.now();
    const claimed = await c.worker.call<{ ops: { id: string }[] }>(
      `/v1/trainer-jobs/${job.id}/samples/claim`,
      { ...c.worker.ref(job), max_tokens: 1_000_000, gather_ms: 500 },
    );
    const elapsed = Date.now() - started;
    expect(claimed.body.ops.map((o) => o.id)).toEqual([streaming.body.id]);
    expect(elapsed).toBeLessThan(350);
  });

  it("enforces exact max_snapshots under concurrent snapshot submissions", async () => {
    const trainer = await c.create({ max_snapshots: 1 });
    const results = await Promise.all([
      c.submit(trainer.id, "snapshot", { seq: 1 }),
      c.submit(trainer.id, "snapshot", { seq: 2 }),
    ]);
    const statuses = results.map((r) => r.status).sort();
    expect(statuses).toEqual([202, 409]);
    expect(await snapshots(trainer.id)).toHaveLength(1);
  });

  it("handles concurrent request_key retries and conflicts without 500s", async () => {
    const { trainer } = await live();
    const [a, b] = await Promise.all([
      sample(trainer.id, 1, "dup-key"),
      sample(trainer.id, 1, "dup-key"),
    ]);
    expect([a.status, b.status].sort()).toEqual([200, 202]);
    expect(a.body.id).toBe(b.body.id);

    const [c1, c2] = await Promise.all([
      sample(trainer.id, 1, "conflict-key", { max_tokens: 4 }),
      sample(trainer.id, 1, "conflict-key", { max_tokens: 5 }),
    ]);
    expect([c1.status, c2.status].sort()).toEqual([202, 409]);
  });

  it("never zombifies a deadline-expired sample op back to running when claimSamples races expireSamples", async () => {
    const { trainer, job } = await live();
    const op = await sample(trainer.id, 1, "expiry-race", { deadline_s: 1 });
    expect(op.status).toBe(202);
    // Exact boundary: claimSamples sees deadline_at > now - 1ms while expireSamples sees deadline_at <= now + 1ms.
    const almostExpired = new Date(t.clock.now().getTime() + 999);
    const justExpired = new Date(t.clock.now().getTime() + 1001);
    const [claimed, expired] = await Promise.all([
      t.deps.store.transaction(async () => {
        await t.deps.store.trainers.lock(trainer.id);
        return t.deps.store.trainers.claimSamples(
          trainer.id,
          job.attempt,
          1_000_000,
          almostExpired,
        );
      }),
      t.deps.store.trainers.expireSamples(justExpired, 50),
    ]);
    const row = await t.deps.store.trainers.getOp(trainer.id, op.body.id);
    if (claimed.length === 1) {
      expect(row?.status).toBe("running");
      expect(row?.request).not.toBeNull();
      expect(expired.expired).toBe(0);
    } else {
      expect(row?.status).toBe("failed");
      expect(row?.error?.code).toBe("deadline_exceeded");
      expect(expired.expired).toBe(1);
    }
  });

  it("aborts ops/wait promptly when the caller's AbortSignal fires", async () => {
    const { trainer } = await live();
    const pending = await sample(trainer.id, 1, "never-finishes");
    const ac = new AbortController();
    const started = Date.now();
    const timer = setTimeout(() => ac.abort(), 50);
    try {
      const done = await t.services.trainers.waitOps(
        "ws_a",
        trainer.id,
        [pending.body.id],
        10,
        ac.signal,
      );
      expect(done).toEqual([]);
      expect(Date.now() - started).toBeLessThan(1_000);
    } finally {
      clearTimeout(timer);
    }
  });

  it("clamps oversized compute_ms and guards against negative ready_s clock skew", async () => {
    const { trainer, job } = await live();
    // Move clock backwards before ready_at: ready_s must never go negative.
    t.clock.advanceSeconds(-60);
    const tr = (await c.getTrainer(trainer.id)) as unknown as {
      utilization: { train_s: number; sample_s: number; ready_s: number };
    };
    expect(tr.utilization.ready_s).toBeGreaterThanOrEqual(0);
    t.clock.advanceSeconds(60);

    // Oversized compute_ms (> int4 max) must not 500 Postgres.
    const s = await sample(trainer.id, 1, "big-ms");
    const [claimed] = (await claimSamples(job)).body.ops;
    expect(claimed?.id).toBe(s.body.id);
    const res = await sampleResult(job, s.body.id, {
      compute_ms: 9_999_999_999,
    });
    expect(res.status).toBe(200);
    expect(res.body.accepted).toBe(true);
  });

  it("lists both train-lane and sample-lane ops newest-first with cursor pagination while after_seq stays train-lane", async () => {
    const { trainer, job } = await live();
    // Submit interleaved sample-lane and train-lane ops after seq 1 (snapshot).
    const s1 = await sample(trainer.id, 1, "list-s1");
    expect(s1.status).toBe(202);
    const fb = await c.submit(trainer.id, "forward_backward", {
      seq: 2,
      data: [rl(4)],
      loss: { type: "ppo", clip_low: 0.2, clip_high: 0.28 },
    });
    expect(fb.status).toBe(202);
    const s2 = await sample(trainer.id, 1, "list-s2");
    expect(s2.status).toBe(202);

    // Complete the sample ops and train op so after_seq sees finished train ops too.
    const claimed = (await claimSamples(job)).body.ops;
    for (const op of claimed) await sampleResult(job, op.id);
    const pulled = await next(job, 1);
    expect(pulled.body.op?.seq).toBe(2);
    const done2 = await c.result(job, 2, {
      tokens: 4,
      compute_ms: 5,
      result: {
        loss: 0.1,
        loss_sum: 0.1,
        weight_sum: 1,
        metrics: { tokens: 4, trained_tokens: 3 },
      },
    });
    expect(done2.status).toBe(200);

    // Page through GET /ops without after_seq with limit=2: must return all 4 ops newest-first.
    const seen: LaneOp[] = [];
    let cursor: string | null = null;
    for (let i = 0; i < 5; i++) {
      const url: string = cursor
        ? `/v1/trainers/${trainer.id}/ops?limit=2&cursor=${encodeURIComponent(cursor)}`
        : `/v1/trainers/${trainer.id}/ops?limit=2`;
      const page = await t.json<{ data: LaneOp[]; next_cursor: string | null }>(
        url,
      );
      expect(page.status).toBe(200);
      seen.push(...page.body.data);
      cursor = page.body.next_cursor;
      if (!cursor) break;
    }
    expect(cursor).toBeNull();
    expect(
      seen.map((o) => ({
        lane: o.lane,
        type: o.type,
        seq: o.seq,
        snapshot_seq: o.snapshot_seq,
      })),
    ).toEqual([
      { lane: "sample", type: "sample", seq: null, snapshot_seq: 1 },
      { lane: "train", type: "forward_backward", seq: 2, snapshot_seq: null },
      { lane: "sample", type: "sample", seq: null, snapshot_seq: 1 },
      { lane: "train", type: "snapshot", seq: 1, snapshot_seq: null },
    ]);

    // after_seq=0 still returns only finished train-lane ops ordered by seq ASC.
    const after = await t.json<{ data: LaneOp[] }>(
      `/v1/trainers/${trainer.id}/ops?after_seq=0`,
    );
    expect(after.status).toBe(200);
    expect(after.body.data.map((o) => [o.lane, o.seq])).toEqual([
      ["train", 1],
      ["train", 2],
    ]);
  });

  it("releases pending snapshots when failPending fails their snapshot op on billing_denied", async () => {
    let balance = true;
    const app = await makeTestApp({
      settings: { maxAttempts: 3 },
      billing: {
        ...createNoopBillingAdapter(),
        canContinue: async () => balance,
      },
    });
    try {
      const w = new FakeWorker(app);
      const tc = trainerClient(app, w);
      const trainer = await tc.create({ max_snapshots: 1 });
      const job = await tc.claim();
      // Park the trainer cleanly so the next op wakes it and triggers onClaim canContinue().
      const ckpt = await tc.saveState(job, 0);
      expect((await tc.park(job, ckpt)).body.parked).toBe(true);

      // Enqueue a snapshot op while parked (creates pending snapshot seq 1, wakes trainer to queued).
      const snapOp = await tc.submit(trainer.id, "snapshot", { seq: 1 });
      expect(snapOp.status).toBe(202);

      // Balance runs out before worker claims the woken trainer -> onClaim fails pending ops & parks.
      balance = false;
      const claimAttempt = await w.claim({ kinds: ["trainer"] });
      expect(claimAttempt).toBeNull();

      // The failed snapshot op must have released its pending snapshot so max_snapshots isn't leaked!
      const snaps = await app.json<{
        data: Array<{ seq: number; status: string }>;
      }>(`/v1/trainers/${trainer.id}/snapshots`);
      expect(snaps.status).toBe(200);
      expect(snaps.body.data).toEqual([]);

      // Once balance is topped up, sampling the released pending snapshot fails 409 snapshot_released,
      // and taking a fresh snapshot succeeds (the max_snapshots=1 slot was not leaked).
      balance = true;
      const smp = await app.json<{ code: string }>(
        `/v1/trainers/${trainer.id}/snapshots/1/sample`,
        {
          body: {
            prompts: [{ tokens: tensor([1, 2], "int32") }],
            max_tokens: 4,
            request_key: "after-billing-denied",
          },
        },
      );
      expect(smp.status).toBe(409);
      expect(smp.body.code).toBe("snapshot_released");
      const freshSnap = await tc.submit(trainer.id, "snapshot", { seq: 2 });
      expect(freshSnap.status).toBe(202);
    } finally {
      await app.close();
    }
  });

  it("resolves calibrated lr='auto' on optim_step, returns lr on result, and refuses uncalibrated models with 422", async () => {
    const tr = await c.create({ model: "qwen/qwen3.5-2b" });
    expect(
      (tr as unknown as { calibrated_lrs: Record<string, number> })
        .calibrated_lrs,
    ).toMatchObject({
      sft: 7e-4,
      rl: 4e-5,
      dpo: 3e-5,
    });

    // Default objective is "sft"
    const op1 = await c.submit(tr.id, "optim_step", { seq: 1, lr: "auto" });
    expect(op1.status).toBe(202);
    // Explicit objective "rl" + idempotent resend
    const op2 = await c.submit(tr.id, "optim_step", {
      seq: 2,
      lr: "auto",
      objective: "rl",
    });
    expect(op2.status).toBe(202);
    const resend = await c.submit(tr.id, "optim_step", {
      seq: 2,
      lr: "auto",
      objective: "rl",
    });
    expect(resend.status).toBe(200);
    expect(resend.body.id).toBe(op2.body.id);

    // Worker receives concrete resolved float lr
    const job = await c.claim();
    const next1 = await c.next(job, 0);
    expect(next1.body.op?.request?.lr).toBe(7e-4);
    await c.result(job, 1, {
      step: 1,
      result: { step: 1, grad_norm: 0.4, skipped: false },
    });
    const next2 = await c.next(job, 1);
    expect(next2.body.op?.request?.lr).toBe(4e-5);
    await c.result(job, 2, {
      step: 2,
      result: { step: 2, grad_norm: 0.2, skipped: false, lr: 4e-5 },
    });

    // OptimStepResult carries numeric lr (both backfilled and worker-echoed)
    const got1 = await t.json<{ result: { lr: number } }>(
      `/v1/trainers/${tr.id}/ops/${op1.body.id}`,
    );
    expect(got1.body.result.lr).toBe(7e-4);
    const got2 = await t.json<{ result: { lr: number } }>(
      `/v1/trainers/${tr.id}/ops/${op2.body.id}`,
    );
    expect(got2.body.result.lr).toBe(4e-5);

    // Model without calibrated "rl" LR refuses with 422 uncalibrated_model
    const trUncal = await c.create({ model: "test/tiny-qwen3-teacher" });
    const refused = await c.submit(trUncal.id, "optim_step", {
      seq: 1,
      lr: "auto",
      objective: "rl",
    });
    expect(refused.status).toBe(422);
    expect(code(refused)).toBe("uncalibrated_model");
    expect(JSON.stringify(refused.body)).toContain("test/tiny-qwen3-teacher");
    expect(JSON.stringify(refused.body)).toContain("rl");
  });

  it("validates top_k, top_logprobs, and prompt_logprobs on sample, separates sample_key batches, and round-trips outputs", async () => {
    const { trainer, job } = await live();

    // Validation bounds rejected with 422
    expect(
      (await sample(trainer.id, 1, "bad-topk-0", { top_k: 0 })).status,
    ).toBe(422);
    expect(
      (await sample(trainer.id, 1, "bad-topk-hi", { top_k: 1001 })).status,
    ).toBe(422);
    expect(
      (await sample(trainer.id, 1, "bad-toplp", { top_logprobs: 21 })).status,
    ).toBe(422);

    // Different top_k / top_logprobs / prompt_logprobs produce distinct sample_keys so claimSamples batches cleanly
    const a1 = await sample(trainer.id, 1, "tk-a1", {
      top_k: 40,
      top_logprobs: 3,
      prompt_logprobs: true,
    });
    const a2 = await sample(trainer.id, 1, "tk-a2", {
      top_k: 40,
      top_logprobs: 3,
      prompt_logprobs: true,
    });
    const b1 = await sample(trainer.id, 1, "tk-b1", {
      top_k: 20,
      top_logprobs: 3,
      prompt_logprobs: true,
    });
    const c1 = await sample(trainer.id, 1, "tk-c1", {
      top_k: 40,
      top_logprobs: 0,
      prompt_logprobs: false,
    });
    expect([a1.status, a2.status, b1.status, c1.status]).toEqual([
      202, 202, 202, 202,
    ]);

    const batch1 = (await claimSamples(job)).body.ops;
    expect(batch1.map((o) => o.id)).toEqual([a1.body.id, a2.body.id]);
    expect(batch1[0]?.request).toMatchObject({
      top_k: 40,
      top_logprobs: 3,
      prompt_logprobs: true,
    });

    // Post result carrying top_logprobs and prompt_logprobs and read back
    const done = await sampleResult(job, a1.body.id, {
      result: {
        results: [
          {
            prompt_tokens: tensor([1, 2, 3], "int32"),
            prompt_logprobs: tensor([0.0, -0.4, -0.8], "float32"),
            reset: false,
            samples: [
              {
                tokens: tensor([4], "int32"),
                logprobs: tensor([-0.2], "float32"),
                top_logprobs: [
                  [
                    { token_id: 4, logprob: -0.2 },
                    { token_id: 5, logprob: -1.1 },
                  ],
                ],
                text: "x",
                finish_reason: "stop",
                message: { role: "assistant", content: "x" },
                parsed: true,
              },
            ],
          },
        ],
      },
    });
    expect(done.status).toBe(200);
    const got = await t.json<{
      result: {
        results: Array<{
          prompt_logprobs?: { dtype: string; b64: string };
          samples: Array<{
            top_logprobs?: Array<Array<{ token_id: number; logprob: number }>>;
          }>;
        }>;
      };
    }>(`/v1/trainers/${trainer.id}/ops/${a1.body.id}`);
    expect(got.body.result.results[0]?.prompt_logprobs?.dtype).toBe("float32");
    expect(got.body.result.results[0]?.samples[0]?.top_logprobs).toEqual([
      [
        { token_id: 4, logprob: -0.2 },
        { token_id: 5, logprob: -1.1 },
      ],
    ]);

    // Second claim takes only b1 (different top_k), third takes c1 (different top_logprobs/prompt_logprobs)
    const batch2 = (await claimSamples(job)).body.ops;
    expect(batch2.map((o) => o.id)).toEqual([b1.body.id]);
    const batch3 = (await claimSamples(job)).body.ops;
    expect(batch3.map((o) => o.id)).toEqual([c1.body.id]);
  });

  it("supports checkpoint_ttl_s, save_state(ttl_s, metadata), S3 expiry sweep, permanent close checkpoints, and 410 checkpoint_expired", async () => {
    // Out-of-range checkpoint_ttl_s rejected with 422
    const badCreate = await t.json("/v1/trainers", {
      body: {
        model: "qwen/qwen3.5-2b",
        max_cost_usd: 5,
        checkpoint_ttl_s: 60,
      },
    });
    expect(badCreate.status).toBe(422);

    const tr = await c.create({
      model: "qwen/qwen3.5-2b",
      checkpoint_ttl_s: 600,
    });
    expect(
      (tr as unknown as { checkpoint_ttl_s: number | null }).checkpoint_ttl_s,
    ).toBe(600);

    // Oversized metadata (> 16 KiB) rejected with 422
    const huge = await c.submit(tr.id, "save_state", {
      seq: 1,
      metadata: { blob: "x".repeat(17 * 1024) },
    });
    expect(huge.status).toBe(422);

    // 1) Explicit save_state with ttl_s=300 and user metadata (including a key named "model" to prove isolation)
    const opTtl = await c.submit(tr.id, "save_state", {
      seq: 1,
      name: "ephemeral",
      ttl_s: 300,
      metadata: { eval_score: 0.91, model: "user_override_ignored" },
    });
    expect(opTtl.status).toBe(202);
    // 2) Explicit save_state without ttl_s -> permanent (expires_at = null)
    const opPerm = await c.submit(tr.id, "save_state", {
      seq: 2,
      name: "permanent",
      metadata: { stage: "final_eval" },
    });
    expect(opPerm.status).toBe(202);

    const job = await c.claim();
    const pulled1 = await c.next(job, 0);
    expect(pulled1.body.op?.seq).toBe(1);
    const up1 = await c.worker.upload(job, "checkpoint", "state-ttl-1");
    const st1 = await c.worker.call<{
      checkpoint_id: string;
      step: number;
      expires_at: string | null;
      metadata: Record<string, unknown>;
    }>(`/v1/trainer-jobs/${job.id}/states`, {
      ...c.worker.ref(job),
      seq: 1,
      step: 1,
      upload_id: up1,
      reason: "save_state",
      name: "ephemeral",
      ttl_s: 300,
      metadata: { eval_score: 0.91, model: "user_override_ignored" },
    });
    expect(st1.status).toBe(200);
    expect(st1.body.expires_at).not.toBeNull();
    expect(st1.body.metadata).toEqual({
      eval_score: 0.91,
      model: "user_override_ignored",
    });
    await c.result(job, 1, { step: 1, checkpoint_id: st1.body.checkpoint_id });

    // SaveStateResult exposes name, expires_at and user metadata
    const got1 = await t.json<{
      result: {
        checkpoint: {
          id: string;
          step: number;
          name: string | null;
          expires_at: string | null;
          metadata: Record<string, unknown>;
        };
      };
    }>(`/v1/trainers/${tr.id}/ops/${opTtl.body.id}`);
    expect(got1.body.result.checkpoint).toEqual({
      id: st1.body.checkpoint_id,
      step: 1,
      name: "ephemeral",
      expires_at: st1.body.expires_at,
      metadata: { eval_score: 0.91, model: "user_override_ignored" },
    });

    // Resume BEFORE expiry works AND preserves real base model (not user metadata's "model")
    const resumedBefore = await t.json<{ id: string; model: string }>(
      "/v1/trainers",
      {
        body: { from_checkpoint: st1.body.checkpoint_id, max_cost_usd: 5 },
      },
    );
    expect(resumedBefore.status).toBe(202);
    expect(resumedBefore.body.model).toBe("qwen/qwen3.5-2b");

    // Permanent save_state (no ttl_s)
    const pulled2 = await c.next(job, 1);
    expect(pulled2.body.op?.seq).toBe(2);
    const ckptPerm = await c.saveState(job, 2, "save_state", 2);
    await c.result(job, 2, { step: 2, checkpoint_id: ckptPerm });
    const rowPerm = await t.deps.store.artifacts.getCheckpoint(
      "ws_a",
      ckptPerm,
    );
    expect(rowPerm?.expires_at).toBeNull();

    // Autosave inherits trainer's checkpoint_ttl_s (600s); close checkpoint is always permanent
    const ckptAuto = await c.saveState(job, 3, "autosave", 3);
    const rowAuto = await t.deps.store.artifacts.getCheckpoint(
      "ws_a",
      ckptAuto,
    );
    expect(rowAuto?.expires_at).not.toBeNull();
    const ckptClose = await c.saveState(job, 4, "close", 4);
    const rowClose = await t.deps.store.artifacts.getCheckpoint(
      "ws_a",
      ckptClose,
    );
    expect(rowClose?.expires_at).toBeNull();

    // Verify S3 blob exists for ephemeral checkpoint before expiry
    const rowTtlBefore = await t.deps.store.artifacts.getCheckpoint(
      "ws_a",
      st1.body.checkpoint_id,
    );
    expect(rowTtlBefore).not.toBeNull();
    expect(await t.deps.storage.head(rowTtlBefore!.storage_key)).not.toBeNull();

    // Advance past 300s (past ephemeral save_state, before 600s autosave) and run maintenance sweep
    t.clock.advanceSeconds(350);
    const report = await t.services.maintenance.tick();
    expect(report.deletedCheckpoints).toBeGreaterThanOrEqual(1);

    // Ephemeral checkpoint S3 blob is gone, tombstone row remains with expired_at set
    expect(await t.deps.storage.head(rowTtlBefore!.storage_key)).toBeNull();
    const rowTtlAfter = await t.deps.store.artifacts.getCheckpoint(
      "ws_a",
      st1.body.checkpoint_id,
    );
    expect(rowTtlAfter?.expired_at).not.toBeNull();

    // Resuming expired checkpoint returns 410 checkpoint_expired (not 404!)
    const resumedExpired = await t.json<{ code: string }>("/v1/trainers", {
      body: { from_checkpoint: st1.body.checkpoint_id, max_cost_usd: 5 },
    });
    expect(resumedExpired.status).toBe(410);
    expect(resumedExpired.body.code).toBe("checkpoint_expired");

    // Permanent save_state and close checkpoints survive even after 100 days
    t.clock.advanceSeconds(100 * 86_400);
    await t.services.maintenance.tick();
    const rowPermAfter = await t.deps.store.artifacts.getCheckpoint(
      "ws_a",
      ckptPerm,
    );
    const rowCloseAfter = await t.deps.store.artifacts.getCheckpoint(
      "ws_a",
      ckptClose,
    );
    expect(rowPermAfter?.expired_at).toBeNull();
    expect(rowCloseAfter?.expired_at).toBeNull();
    expect(await t.deps.storage.head(rowPermAfter!.storage_key)).not.toBeNull();
    expect(
      await t.deps.storage.head(rowCloseAfter!.storage_key),
    ).not.toBeNull();
    // Autosave (600s TTL) is now expired and returns 410
    const resumedAutoExpired = await t.json<{ code: string }>("/v1/trainers", {
      body: { from_checkpoint: ckptAuto, max_cost_usd: 5 },
    });
    expect(resumedAutoExpired.status).toBe(410);
    expect(resumedAutoExpired.body.code).toBe("checkpoint_expired");
  });

  it("handles S3 delete failures during checkpoint expiry sweep without losing track, deletes outside DB locks, and upgrades same-seq close checkpoints to permanent", async () => {
    const tr = await c.create({
      model: "qwen/qwen3.5-2b",
      checkpoint_ttl_s: 300,
    });
    const op1 = await c.submit(tr.id, "save_state", {
      seq: 1,
      ttl_s: 300,
      metadata: { idx: 1 },
    });
    const op2 = await c.submit(tr.id, "save_state", {
      seq: 2,
      ttl_s: 300,
      metadata: { idx: 2 },
    });
    expect([op1.status, op2.status]).toEqual([202, 202]);

    const job = await c.claim();
    await c.next(job, 0);
    // Worker passes only metadata (omits ttl_s): server must still pick up ttl_s from op.request.
    const up1 = await c.worker.upload(job, "checkpoint", "s3-fail-1");
    const st1 = await c.worker.call<{
      checkpoint_id: string;
      expires_at: string | null;
    }>(`/v1/trainer-jobs/${job.id}/states`, {
      ...c.worker.ref(job),
      seq: 1,
      step: 1,
      upload_id: up1,
      reason: "save_state",
      metadata: { idx: 1 },
    });
    expect(st1.status).toBe(200);
    expect(st1.body.expires_at).not.toBeNull();
    await c.result(job, 1, { step: 1, checkpoint_id: st1.body.checkpoint_id });

    await c.next(job, 1);
    const ckpt2 = await c.saveState(job, 2, "save_state", 2);
    await c.result(job, 2, { step: 2, checkpoint_id: ckpt2 });

    // Autosave at seq 3 (300s TTL) followed by close at the SAME seq 3 must become permanent!
    const ckptAuto3 = await c.saveState(job, 3, "autosave", 3);
    const rowAuto3 = await t.deps.store.artifacts.getCheckpoint(
      "ws_a",
      ckptAuto3,
    );
    expect(rowAuto3?.expires_at).not.toBeNull();
    const ckptClose3 = await c.saveState(job, 3, "close", 3);
    expect(ckptClose3).toBe(ckptAuto3);
    const rowClose3 = await t.deps.store.artifacts.getCheckpoint(
      "ws_a",
      ckptClose3,
    );
    expect(rowClose3?.expires_at).toBeNull();

    const row1 = await t.deps.store.artifacts.getCheckpoint(
      "ws_a",
      st1.body.checkpoint_id,
    );
    const row2 = await t.deps.store.artifacts.getCheckpoint("ws_a", ckpt2);
    expect(row1).not.toBeNull();
    expect(row2).not.toBeNull();

    // Advance past 300s and inject a transient S3 delete failure on row1's blob only.
    t.clock.advanceSeconds(350);
    const origDelete = t.deps.storage.delete.bind(t.deps.storage);
    let failFirst = true;
    let dbLockCheckedDuringDelete = false;
    t.deps.storage.delete = async (key: string) => {
      // Prove S3 delete runs outside any trainer DB lock.
      await t.deps.store.transaction(async () => {
        const locked = await t.deps.store.trainers.lock(tr.id);
        if (locked !== null) dbLockCheckedDuringDelete = true;
      });
      if (failFirst && key === row1!.storage_key) {
        throw new Error("simulated S3 503");
      }
      return origDelete(key);
    };
    try {
      await t.services.maintenance.tick();
      expect(dbLockCheckedDuringDelete).toBe(true);

      // row2 succeeded (blob gone, tombstone expired_at set) even though row1 failed!
      expect(await t.deps.storage.head(row2!.storage_key)).toBeNull();
      const r2After = await t.deps.store.artifacts.getCheckpoint("ws_a", ckpt2);
      expect(r2After?.expired_at).not.toBeNull();

      // row1 failed S3 delete -> NOT tombstoned yet (will be retried!), blob still there,
      // AND from_checkpoint STILL rejects with 410 checkpoint_expired!
      expect(await t.deps.storage.head(row1!.storage_key)).not.toBeNull();
      const r1Mid = await t.deps.store.artifacts.getCheckpoint(
        "ws_a",
        st1.body.checkpoint_id,
      );
      expect(r1Mid?.expired_at).toBeNull();
      const resMid = await t.json<{ code: string }>("/v1/trainers", {
        body: { from_checkpoint: st1.body.checkpoint_id, max_cost_usd: 5 },
      });
      expect(resMid.status).toBe(410);
      expect(resMid.body.code).toBe("checkpoint_expired");

      // Next sweep after S3 recovers retries row1, deletes its blob, and sets expired_at.
      failFirst = false;
      const report2 = await t.services.maintenance.tick();
      expect(report2.deletedCheckpoints).toBeGreaterThanOrEqual(1);
      expect(await t.deps.storage.head(row1!.storage_key)).toBeNull();
      const r1Done = await t.deps.store.artifacts.getCheckpoint(
        "ws_a",
        st1.body.checkpoint_id,
      );
      expect(r1Done?.expired_at).not.toBeNull();
    } finally {
      t.deps.storage.delete = origDelete;
    }

    // Same-seq close checkpoint survives 100 days and remains resumable.
    t.clock.advanceSeconds(100 * 86_400);
    await t.services.maintenance.tick();
    const r3Final = await t.deps.store.artifacts.getCheckpoint(
      "ws_a",
      ckptClose3,
    );
    expect(r3Final?.expired_at).toBeNull();
    expect(await t.deps.storage.head(r3Final!.storage_key)).not.toBeNull();
    const res3 = await t.json("/v1/trainers", {
      body: { from_checkpoint: ckptClose3, max_cost_usd: 5 },
    });
    expect(res3.status).toBe(202);
  });

  it("replaces storage_key when re-saving a clock-expired same-seq checkpoint before tombstone", async () => {
    await c.create({
      model: "test/tiny-qwen3",
      checkpoint_ttl_s: 300,
    });
    const job = await c.claim();

    const ckptAuto = await c.saveState(job, 1, "autosave", 1);
    const rowAuto = await t.deps.store.artifacts.getCheckpoint(
      "ws_a",
      ckptAuto,
    );
    expect(rowAuto?.expires_at).not.toBeNull();

    // Advance past the 300s TTL while keeping the worker's lease alive via heartbeats.
    for (let i = 0; i < 3; i++) {
      t.clock.advanceSeconds(120);
      const hb = await c.worker.call(`/v1/trainer-jobs/${job.id}/heartbeat`, {
        ...c.worker.ref(job),
        step: 1,
        tokens_processed: 0,
      });
      expect(hb.status).toBe(200);
    }

    // Simulate a crash right after S3 delete before finalizeExpiredCheckpoints sets expired_at.
    await t.deps.storage.delete(rowAuto!.storage_key);
    expect(await t.deps.storage.head(rowAuto!.storage_key)).toBeNull();

    const ckptClose = await c.saveState(job, 1, "close", 1);
    const rowClose = await t.deps.store.artifacts.getCheckpoint(
      "ws_a",
      ckptClose,
    );
    expect(rowClose?.expires_at).toBeNull();
    expect(rowClose?.expired_at).toBeNull();
    expect(rowClose?.storage_key).not.toBe(rowAuto!.storage_key);
    expect(await t.deps.storage.head(rowClose!.storage_key)).not.toBeNull();
  });

  it("calibrates sft/rl/dpo for every builtin trainable causal LM without leaking rl into TrainableModel.recipes", async () => {
    const models = t.deps.catalog.list();
    const builtin = models.filter((m) => !m.id.startsWith("test/"));
    expect(builtin.map((m) => m.id)).toEqual([
      "qwen/qwen3.5-0.8b",
      "qwen/qwen3.5-2b",
      "qwen/qwen3.5-4b",
      "qwen/qwen3.5-9b",
      "qwen/qwen3.8-27b",
      "thinkingmachines/inkling-2-mini",
      "gradiated/linden-1",
    ]);
    for (const m of models) {
      expect(m.recipes as string[]).not.toContain("rl");
      if (
        m.family === "llm" &&
        m.recipes.includes("sft") &&
        !m.id.startsWith("test/")
      ) {
        expect(m.calibrated_lrs.sft).toBeGreaterThan(0);
        expect(m.calibrated_lrs.rl).toBeGreaterThan(0);
        expect(m.calibrated_lrs.dpo).toBeGreaterThan(0);
      }
    }
  });

  it("batches mode=sample hot-swap ops with identical weights together and separates different weights", async () => {
    // 1. Produce two checkpoints and one artifact on test/tiny-qwen3.
    const trainTr = await c.create({ model: "test/tiny-qwen3" });
    const trainJob = await c.claim();
    await c.submit(trainTr.id, "save_state", { seq: 1 });
    await next(trainJob, 0);
    const ckptA = await c.saveState(trainJob, 1, "save_state", 1);
    await c.result(trainJob, 1, { step: 1, checkpoint_id: ckptA });

    await c.submit(trainTr.id, "save_state", { seq: 2 });
    await next(trainJob, 1);
    const ckptB = await c.saveState(trainJob, 2, "save_state", 2);
    await c.result(trainJob, 2, { step: 2, checkpoint_id: ckptB });

    const expSub = await c.submit(trainTr.id, "export", { seq: 3 });
    await next(trainJob, 2);
    const artUpload = await c.worker.upload(trainJob, "artifact", "art-bytes");
    await c.result(trainJob, 3, {
      step: 2,
      upload_id: artUpload,
      manifest: {
        kind: "final",
        format: "peft_lora",
        base_model: "test/tiny-qwen3",
      },
    });
    const artId = (
      (await getOp(trainTr.id, expSub.body.id)).result as {
        artifact: { id: string };
      }
    ).artifact.id;

    // 2. Open a mode=sample trainer and enqueue mixed-weights sample ops (with seeds!).
    const sampler = await c.create({
      model: "test/tiny-qwen3",
      mode: "sample",
    });
    const w2 = new FakeWorker(t, "worker-sample");
    const c2 = trainerClient(t, w2);
    const sJob = await c2.claim(w2);
    expect(sJob.id).toBe(sampler.id);

    const op1 = await c.submit(sampler.id, "sample", {
      seq: 1,
      ...prompt,
      weights: `checkpoint:${ckptA}`,
      seed: 10,
    });
    const op2 = await c.submit(sampler.id, "sample", {
      seq: 2,
      ...prompt,
      weights: `checkpoint:${ckptB}`,
      seed: 20,
    });
    const op3 = await c.submit(sampler.id, "sample", {
      seq: 3,
      ...prompt,
      weights: `checkpoint:${ckptA}`,
      seed: 30,
    });
    const op4 = await c.submit(sampler.id, "sample", {
      seq: 4,
      ...prompt,
      weights: "base",
    });
    const op5 = await c.submit(sampler.id, "sample", {
      seq: 5,
      ...prompt,
      weights: `artifact:${artId}`,
    });
    const op6 = await c.submit(sampler.id, "sample", {
      seq: 6,
      ...prompt,
      weights: `artifact:${artId}`,
    });
    expect([op1, op2, op3, op4, op5, op6].map((r) => r.status)).toEqual([
      202, 202, 202, 202, 202, 202,
    ]);

    // ops/next defers to the batched sample lane instead of taking seq 1 alone.
    const nextPoll = await w2.call<Next>(
      `/v1/trainer-jobs/${sJob.id}/ops/next`,
      {
        ...w2.ref(sJob),
        after_seq: 0,
        wait_s: 0,
      },
    );
    expect(nextPoll.body.op).toBeNull();
    expect(nextPoll.body.samples).toBe(6);

    const claim = () =>
      w2.call<{
        ops: Array<{
          id: string;
          snapshot_seq: number;
          adapter_key?: string | null;
          adapter_url?: string | null;
          adapter_format?: string | null;
        }>;
      }>(`/v1/trainer-jobs/${sJob.id}/samples/claim`, {
        ...w2.ref(sJob),
        max_tokens: 1_000_000,
        gather_ms: 0,
      });

    // Batch 1: op1 + op3 coalesce (identical weights checkpoint:ckptA, different seeds)
    const b1 = (await claim()).body.ops;
    expect(b1.map((o) => o.id)).toEqual([op1.body.id, op3.body.id]);
    expect(b1[0]?.adapter_key).toBe(`checkpoint:${ckptA}`);
    expect(b1[0]?.adapter_url).toBeTruthy();
    expect(b1[1]?.adapter_key).toBe(`checkpoint:${ckptA}`);

    // Batch 2: op2 stays separate (checkpoint:ckptB)
    const b2 = (await claim()).body.ops;
    expect(b2.map((o) => o.id)).toEqual([op2.body.id]);
    expect(b2[0]?.adapter_key).toBe(`checkpoint:${ckptB}`);

    // Batch 3: op4 stays separate (base)
    const b3 = (await claim()).body.ops;
    expect(b3.map((o) => o.id)).toEqual([op4.body.id]);

    // Batch 4: op5 + op6 coalesce (artifact:artId)
    const b4 = (await claim()).body.ops;
    expect(b4.map((o) => o.id)).toEqual([op5.body.id, op6.body.id]);
    expect(b4[0]?.adapter_key).toBe(`artifact:${artId}`);

    // Batch 5: empty
    expect((await claim()).body.ops).toEqual([]);

    // All 6 ops complete via /samples/{op_id}/result and record usage cleanly.
    for (const op of [...b1, ...b2, ...b3, ...b4]) {
      const done = await w2.call<{ accepted: boolean }>(
        `/v1/trainer-jobs/${sJob.id}/samples/${op.id}/result`,
        {
          ...w2.ref(sJob),
          status: "done",
          result: { results: [] },
          tokens: 5,
          compute_ms: 10,
        },
      );
      expect(done.status).toBe(200);
      expect(done.body.accepted).toBe(true);
    }
    const trAfter = await c.getTrainer(sampler.id);
    expect(trAfter.pending_ops).toBe(0);
    expect(trAfter.usage.tokens).toBe(30);
  });

  it("sets Content-Type: application/json on S3 spilled >256 KiB op results, formats sub-cent budget_exceeded USD dynamically, and preserves from_artifact provenance on resumed trainers", async () => {
    const { trainer, job } = await live({ max_cost_usd: 10 });
    const s = await sample(trainer.id, 1, "spilled-res");
    const [claimed] = (await claimSamples(job)).body.ops;
    expect(claimed?.id).toBe(s.body.id);

    // Spill a >256 KiB JSON result to real SeaweedFS and verify Content-Type header on result_url.
    const bigText = "x".repeat(300 * 1024);
    const posted = await sampleResult(job, s.body.id, {
      result: { results: [{ text: bigText }] },
      tokens: 7,
      compute_ms: 12,
    });
    expect(posted.status).toBe(200);
    const op = (
      await t.json<{ result_url: string | null; result?: unknown }>(
        `/v1/trainers/${trainer.id}/ops/${s.body.id}`,
      )
    ).body;
    expect(op.result).toBeUndefined();
    expect(op.result_url).toBeTruthy();
    const fetched = await fetch(op.result_url!);
    expect(fetched.status).toBe(200);
    expect(fetched.headers.get("content-type")).toContain("application/json");
    const parsed = (await fetched.json()) as {
      type: string;
      results: Array<{ text: string }>;
    };
    expect(parsed.type).toBe("sample");
    expect(parsed.results[0]?.text.length).toBe(300 * 1024);

    // Dynamic USD formatting on budget_exceeded never rounds sub-cent costs to $0.00.
    const tinyCap = await c.create({ max_cost_usd: 0.0001 });
    const over = await c.submit(tinyCap.id, "sample", {
      seq: 1,
      prompts: [{ tokens: tensor(ramp(200), "int32") }],
      max_tokens: 220, // 420 tokens @ $1/M = $0.00042
    });
    expect(over.status).toBe(409);
    const detail = (over.body as { detail?: string }).detail ?? "";
    expect(detail).toContain("$0.00042");
    expect(detail).toContain("$0.0001");
    expect(detail).not.toContain("$0.0000");
    await t.json(`/v1/trainers/${tinyCap.id}/close`, {
      body: { abort: true },
    });

    // Provenance: resuming via from_checkpoint preserves from_artifact across hops.
    const exp = await c.submit(trainer.id, "export", { seq: 2 });
    await next(job, 1);
    const upArt = await c.worker.upload(job, "artifact", "stage1-art");
    await c.result(job, 2, {
      step: 1,
      upload_id: upArt,
      manifest: {
        kind: "final",
        format: "peft_lora",
        base_model: "test/tiny-qwen3",
      },
    });
    const artId = (
      (await getOp(trainer.id, exp.body.id)).result as {
        artifact: { id: string };
      }
    ).artifact.id;

    const stage2 = await t.json<{
      id: string;
      from_artifact: string | null;
      from_checkpoint: string | null;
    }>("/v1/trainers", {
      body: { from_artifact: artId, max_cost_usd: 5 },
    });
    expect(stage2.status).toBe(202);
    expect(stage2.body.from_artifact).toBe(artId);

    const wStage2 = new FakeWorker(t, "worker-stage2");
    const cStage2 = trainerClient(t, wStage2);
    const j2 = await cStage2.claim(wStage2);
    expect(j2.id).toBe(stage2.body.id);
    const ckptStage2 = await cStage2.saveState(j2, 1, "save_state", 1, wStage2);

    const resumed = await t.json<{
      id: string;
      from_artifact: string | null;
      from_checkpoint: string | null;
    }>("/v1/trainers", {
      body: { from_checkpoint: ckptStage2, max_cost_usd: 5 },
    });
    expect(resumed.status).toBe(202);
    expect(resumed.body.from_checkpoint).toBe(ckptStage2);
    expect(resumed.body.from_artifact).toBe(artId);
  });

  it("preserves save_state name and ttl_s across trainer.close(), labels format trainer_state, stamps export recipe_kind, and filters usage by trn_ id", async () => {
    const tr = await c.create({ max_cost_usd: 5 });
    const tid = tr.id;
    const job = await c.claim();

    // 1. Run a billed forward_backward op so trainer usage is recorded.
    const fbOp = await c.submit(tid, "forward_backward", {
      seq: 1,
      data: [
        {
          tokens: tensor([1, 2, 3], "int32"),
          weights: tensor([0, 1, 1], "float32"),
        },
      ],
      loss: { type: "cross_entropy" },
    });
    expect(fbOp.status).toBe(202);
    await c.next(job, 0);
    await c.result(job, 1, {
      step: 0,
      tokens: 1000,
      result: {
        type: "forward_backward",
        loss: 1.0,
        loss_sum: 2.0,
        weight_sum: 2.0,
        metrics: { tokens: 3, trained_tokens: 2, token_accuracy: 0.5 },
      },
    });

    // Usage list supports filtering by trainer id (`run_id=trn_...`).
    const usage = await t.json<{
      data: Array<{ kind: string; ref_id: string; tokens: number }>;
    }>(`/v1/usage?run_id=${tid}`);
    expect(usage.status).toBe(200);
    expect(usage.body.data).toHaveLength(1);
    expect(usage.body.data[0]).toMatchObject({
      kind: "trainer",
      ref_id: tid,
      tokens: 3,
    });

    // 2. Export with RL manifest stamps "rl" in top-level and manifest; omitted defaults to "trainer".
    const expRl = await c.submit(tid, "export", { seq: 2, name: "rl-export" });
    expect(expRl.status).toBe(202);
    await c.next(job, 1);
    const upRl = await c.worker.upload(job, "artifact", "rl-bundle");
    await c.result(job, 2, {
      step: 1,
      upload_id: upRl,
      manifest: {
        kind: "final",
        format: "peft_lora",
        recipe_kind: "rl",
        base_model: "test/tiny-qwen3",
      },
    });
    const expRlOp = await t.json<{
      result: {
        artifact: {
          recipe_kind: string;
          manifest: { recipe_kind?: string };
        };
      };
    }>(`/v1/trainers/${tid}/ops/${expRl.body.id}`);
    expect(expRlOp.body.result.artifact.recipe_kind).toBe("rl");
    expect(expRlOp.body.result.artifact.manifest.recipe_kind).toBe("rl");

    const expDefault = await c.submit(tid, "export", {
      seq: 3,
      name: "default-export",
    });
    expect(expDefault.status).toBe(202);
    await c.next(job, 2);
    const upDef = await c.worker.upload(job, "artifact", "def-bundle");
    await c.result(job, 3, {
      step: 1,
      upload_id: upDef,
      manifest: {
        kind: "final",
        format: "peft_lora",
        base_model: "test/tiny-qwen3",
      },
    });
    const expDefOp = await t.json<{
      result: {
        artifact: {
          recipe_kind: string;
          manifest: { recipe_kind?: string };
        };
      };
    }>(`/v1/trainers/${tid}/ops/${expDefault.body.id}`);
    expect(expDefOp.body.result.artifact.recipe_kind).toBe("trainer");
    expect(expDefOp.body.result.artifact.manifest.recipe_kind).toBe("trainer");

    // 3. save_state(name=..., ttl_s=...) followed immediately by close at the same seq.
    const saveOp = await c.submit(tid, "save_state", {
      seq: 4,
      name: "rl-step-1",
      ttl_s: 3600,
    });
    expect(saveOp.status).toBe(202);
    await c.next(job, 3);
    const expectedExpiry = new Date(
      t.clock.now().getTime() + 3600_000,
    ).toISOString();
    const upSave = await c.worker.upload(job, "checkpoint", "state-seq4");
    const saved = await c.worker.call<{
      checkpoint_id: string;
      name: string | null;
      expires_at: string | null;
    }>(`/v1/trainer-jobs/${job.id}/states`, {
      ...c.worker.ref(job),
      seq: 4,
      step: 1,
      upload_id: upSave,
      reason: "save_state",
      name: "rl-step-1",
      ttl_s: 3600,
    });
    expect(saved.status).toBe(200);
    expect(saved.body.name).toBe("rl-step-1");
    expect(saved.body.expires_at).toBe(expectedExpiry);
    await c.result(job, 4, {
      step: 1,
      checkpoint_id: saved.body.checkpoint_id,
    });

    // Worker closes at the SAME applied seq (4) with reason="close" (expiresAt=null).
    const upClose = await c.worker.upload(
      job,
      "checkpoint",
      "state-close-seq4",
    );
    const closeSaved = await c.worker.call<{
      checkpoint_id: string;
      name: string | null;
      expires_at: string | null;
    }>(`/v1/trainer-jobs/${job.id}/states`, {
      ...c.worker.ref(job),
      seq: 4,
      step: 1,
      upload_id: upClose,
      reason: "close",
    });
    expect(closeSaved.status).toBe(200);
    expect(closeSaved.body.checkpoint_id).toBe(saved.body.checkpoint_id);
    // Explicit save_state TTL and name must survive trainer.close()!
    expect(closeSaved.body.expires_at).toBe(expectedExpiry);
    expect(closeSaved.body.name).toBe("rl-step-1");

    await t.json(`/v1/trainers/${tid}/close`, { body: { abort: false } });
    await c.worker.complete(job, {
      status: "completed",
      tokens_processed: 0,
    });

    const ckpt = await t.json<{
      id: string;
      name: string | null;
      format: string | null;
      expires_at: string | null;
    }>(`/v1/checkpoints/${saved.body.checkpoint_id}`);
    expect(ckpt.status).toBe(200);
    expect(ckpt.body.name).toBe("rl-step-1");
    expect(ckpt.body.format).toBe("trainer_state");
    expect(ckpt.body.expires_at).toBe(expectedExpiry);

    const promoted = await t.json(
      `/v1/checkpoints/${saved.body.checkpoint_id}/promote`,
      {
        method: "POST",
        body: {},
      },
    );
    expect(promoted.status).toBe(409);
    expect((promoted.body as { code?: string }).code).toBe(
      "checkpoint_not_exportable",
    );
  });
});
