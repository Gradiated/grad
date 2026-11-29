import { afterEach, beforeEach, describe, expect, it } from "vitest";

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
    const clip = await c.submit(trainer.id, "forward_backward", {
      seq: 1,
      data: [rl(4)],
      loss: { type: "ppo", clip_high: 1.5 },
    });
    expect(clip.status).toBe(422);

    const ok = await c.submit(trainer.id, "forward_backward", {
      seq: 1,
      data: [rl(4)],
      loss: { type: "ppo", clip_high: 0.28 },
      temperature: 0.7,
    });
    expect(ok.status, JSON.stringify(ok.body)).toBe(202);
    const forward = await c.submit(trainer.id, "forward", {
      seq: 2,
      data: [rl(4)],
      weights: "initial",
      temperature: 0.7,
    });
    expect(forward.status, JSON.stringify(forward.body)).toBe(202);
    for (const bad of [{ temperature: 0 }, { weights: "snapshot:0" }]) {
      const res = await c.submit(trainer.id, "forward", {
        seq: 3,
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

    // ops/wait answers as soon as one of the ids finishes.
    const waiting = t.json<{ data: LaneOp[] }>(
      `/v1/trainers/${trainer.id}/ops/wait`,
      {
        method: "POST",
        body: { ids: [queued.body.id, snap.body.id], wait_s: 5 },
      },
    );
    expect((await sampleResult(job, queued.body.id)).body.accepted).toBe(true);
    const waited = (await waiting).body.data;
    expect(waited.map((o) => o.id).sort()).toEqual(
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

  it("batches queued samples by snapshot and generation config, oldest first, within the budget; a seeded op runs alone", async () => {
    const { trainer, job } = await live({ max_snapshots: 3 });
    await c.submit(trainer.id, "snapshot", { seq: 2 });
    await next(job, 1);
    await c.result(job, 2, { result: { snapshot: { seq: 2, step: 0 } } });
    const a = await sample(trainer.id, 1, "a");
    const b = await sample(trainer.id, 1, "b", { temperature: 0.7 });
    const c1 = await sample(trainer.id, 1, "c");
    const d = await sample(trainer.id, 2, "d");
    const e = await sample(trainer.id, 1, "e", { seed: 4 });
    const f = await sample(trainer.id, 1, "f");
    const ids = async (budget?: number) =>
      (await claimSamples(job, budget)).body.ops.map((o) => o.id);
    // 3 prompt + 4 tokens = 7 worst-case each: a budget of 14 takes two.
    expect(await ids(14)).toEqual([a.body.id, c1.body.id]);
    expect(await ids()).toEqual([b.body.id]);
    expect(await ids()).toEqual([d.body.id]);
    expect(await ids()).toEqual([e.body.id]); // seeded: alone
    expect(await ids()).toEqual([f.body.id]);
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
});
