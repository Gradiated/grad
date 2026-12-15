import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { createModelCatalog } from "../src/catalog.js";
import {
  ADMIN_KEY,
  makeTestApp,
  TRAINER_KEY,
  WORKSPACE_A,
  type TestApp,
} from "./fixtures/app.js";
import { FakeWorker, type ClaimedJob } from "./fixtures/worker.js";

/** A little-endian tensor, as the SDKs send it. */
const tensor = (values: number[], dtype: "int32" | "float32") => ({
  dtype,
  b64: Buffer.from(
    (dtype === "int32" ? new Int32Array(values) : new Float32Array(values))
      .buffer,
  ).toString("base64"),
});

const datum = (n: number) => ({
  tokens: tensor(
    Array.from({ length: n }, (_, i) => i + 1),
    "int32",
  ),
  weights: tensor(
    Array.from({ length: n }, (_, i) => (i === 0 ? 0 : 1)),
    "float32",
  ),
});

interface Op {
  id: string;
  seq: number;
  status: string;
  type: string;
  result?: Record<string, unknown>;
  result_url: string | null;
  error: Record<string, unknown> | null;
  usage: { tokens: number; cost_usd: number };
}

interface Trainer {
  id: string;
  status: string;
  step: number;
  total_steps?: number | null;
  next_seq: number;
  pending_ops: number;
  usage: { tokens: number; cost_usd: number };
  reserved_cost_usd: number;
  last_checkpoint: string | null;
  error: string | null;
  stop_token_ids: number[] | null;
  logged_metrics?: Array<{
    step: number;
    metrics: Record<string, number>;
    timestamp: string;
  }>;
}

type TrainerJob = ClaimedJob & {
  trainer: { id: string; applied_seq: number; idle_timeout_s: number };
  base: unknown;
};

describe("trainers", () => {
  let t: TestApp;
  let worker: FakeWorker;

  beforeEach(async () => {
    t = await makeTestApp({ settings: { maxAttempts: 3 } });
    worker = new FakeWorker(t);
  });

  afterEach(async () => {
    await t.close();
  });

  const create = async (body: Record<string, unknown> = {}) => {
    const res = await t.json<Trainer>("/v1/trainers", {
      method: "POST",
      body: { model: "test/tiny-qwen3", max_cost_usd: 1, ...body },
    });
    expect(res.status, JSON.stringify(res.body)).toBe(202);

    return res.body;
  };

  it("allows local CPU fallback while the interactive GPU is leased", async () => {
    const gpu = {
      kinds: ["trainer"],
      device: "gpu",
      gpu: { name: "CUDA", memory_gb: 80 },
    };
    const cpu = new FakeWorker(t, "cpu");
    const fallback = {
      kinds: ["trainer"],
      device: "cpu",
      capabilities: ["local_cpu_fallback"],
    };
    expect(await worker.claim(gpu)).toBeNull();
    await create();
    expect(await cpu.claim(fallback)).toBeNull();
    expect(await worker.claim(gpu)).not.toBeNull();
    await create({ model: "qwen/qwen3.5-9b" });
    expect(await cpu.claim(fallback)).toBeNull();
    await create(); // No memory estimate in the test catalog.
    expect(await cpu.claim(fallback)).toBeNull();
    await create({ model: "test/tiny-qwen3-teacher" });
    expect(await cpu.claim(fallback)).not.toBeNull();
  });

  const submit = (id: string, type: string, body: Record<string, unknown>) =>
    t.json<Op>(`/v1/trainers/${id}/${type}`, { method: "POST", body });

  const claim = async () => {
    const job = (await worker.claim({
      kinds: ["trainer"],
    })) as TrainerJob | null;
    expect(job?.kind).toBe("trainer");
    await worker.call(`/v1/trainer-jobs/${job!.id}/ready`, {
      ...worker.ref(job!),
      tokenizer_repo: null,
      tokenizer_revision: null,
      template_revision: "qwen3@3",
      stop_token_ids: [151645],
    });

    return job!;
  };

  const next = (job: ClaimedJob, afterSeq: number, wait = 0) =>
    worker.call<{
      op: {
        seq: number;
        type: string;
        request: Record<string, unknown> | null;
        request_url: string | null;
      } | null;
      close: boolean;
    }>(`/v1/trainer-jobs/${job.id}/ops/next`, {
      ...worker.ref(job),
      after_seq: afterSeq,
      wait_s: wait,
    });

  const result = (
    job: ClaimedJob,
    seq: number,
    body: Record<string, unknown>,
  ) =>
    worker.call<{ accepted: boolean }>(
      `/v1/trainer-jobs/${job.id}/ops/${seq}/result`,
      { ...worker.ref(job), status: "done", tokens: 0, step: 0, ...body },
    );

  const getTrainer = async (id: string) =>
    (await t.json<Trainer>(`/v1/trainers/${id}`)).body;

  /** Saves a fake state bundle for the trainer at `seq`. */
  const saveState = async (
    job: ClaimedJob,
    seq: number,
    reason = "park",
    step = 0,
  ) => {
    const uploadId = await worker.upload(
      job,
      "checkpoint",
      `state-${seq}-${reason}`,
    );
    const res = await worker.call<{ checkpoint_id: string }>(
      `/v1/trainer-jobs/${job.id}/states`,
      { ...worker.ref(job), seq, step, upload_id: uploadId, reason },
    );
    expect(res.status, JSON.stringify(res.body)).toBe(200);

    return res.body.checkpoint_id;
  };

  it("runs ops in seq order, bills each op's tokens and reports results", async () => {
    const trainer = await create();
    expect(trainer).toMatchObject({ status: "queued", next_seq: 1, step: 0 });

    const fb = await submit(trainer.id, "forward_backward", {
      seq: 1,
      data: [datum(5), datum(7)],
      loss: { type: "cross_entropy" },
    });
    expect(fb.status, JSON.stringify(fb.body)).toBe(202);
    expect(fb.body).toMatchObject({ seq: 1, status: "queued" });
    const step = await submit(trainer.id, "optim_step", { seq: 2, lr: 1e-4 });
    expect(step.status).toBe(202);
    expect((await getTrainer(trainer.id)).reserved_cost_usd).toBeCloseTo(
      12e-6,
      9,
    );

    const job = await claim();
    expect((await getTrainer(trainer.id)).status).toBe("ready");
    const first = await next(job, 0);
    expect(first.body.op).toMatchObject({ seq: 1, type: "forward_backward" });
    // Prefetch: op 2 is handed out while op 1 runs.
    expect((await next(job, 1)).body.op).toMatchObject({
      seq: 2,
      type: "optim_step",
    });

    const done = await result(job, 1, {
      tokens: 12,
      result: {
        loss: 2.5,
        loss_sum: 25,
        weight_sum: 10,
        metrics: { tokens: 12, trained_tokens: 10, token_accuracy: 0 },
      },
    });
    expect(done.body.accepted).toBe(true);
    expect((await result(job, 1, { tokens: 12 })).body.accepted).toBe(false); // a resend
    await result(job, 2, {
      step: 1,
      result: { step: 1, grad_norm: 0.5, skipped: false },
    });

    const op1 = (
      await t.json<Op>(`/v1/trainers/${trainer.id}/ops/${fb.body.id}`)
    ).body;
    expect(op1).toMatchObject({
      status: "done",
      usage: { tokens: 12, cost_usd: 12e-6 },
      result: { type: "forward_backward", loss: 2.5 },
    });
    const after = await getTrainer(trainer.id);
    expect(after).toMatchObject({
      step: 1,
      next_seq: 3,
      pending_ops: 0,
      stop_token_ids: [151645],
    });
    expect(after.usage).toEqual({ tokens: 12, cost_usd: 12e-6 });

    const usage = await t.deps.store.usage.list(WORKSPACE_A, {}, { limit: 10 });
    expect(usage.data.map((r) => [r.kind, r.tokens])).toEqual([
      ["trainer", 12],
    ]);

    // One long-poll resolves every finished future after a seq.
    const finished = await t.json<{ data: Op[] }>(
      `/v1/trainers/${trainer.id}/ops?after_seq=0`,
    );
    expect(finished.body.data.map((o) => o.seq)).toEqual([1, 2]);
  });

  it("makes a resent seq idempotent and refuses any other seq (concurrent submitters)", async () => {
    const trainer = await create();
    const body = { seq: 1, lr: 1e-4 };
    const [a, b] = await Promise.all([
      submit(trainer.id, "optim_step", body),
      submit(trainer.id, "optim_step", body),
    ]);
    expect([a.status, b.status].sort()).toEqual([200, 202]);
    expect(a.body.id).toBe(b.body.id);

    // Two clients racing for seq 2 with different ops: one wins, one is refused.
    const race = await Promise.all([
      submit(trainer.id, "optim_step", { seq: 2, lr: 1e-4 }),
      submit(trainer.id, "save_state", { seq: 2 }),
    ]);
    expect(race.map((r) => r.status).sort()).toEqual([202, 409]);
    const loser = race.find((r) => r.status === 409)!.body as unknown as {
      code: string;
      detail: string;
    };
    expect(loser.code).toBe("seq_conflict");
    expect(loser.detail).toContain("seq 3");

    const gap = await submit(trainer.id, "optim_step", { seq: 9, lr: 1e-4 });
    expect(gap.status).toBe(409);
    // Many submitters, each with its own seq: the order is the seqs'.
    const many = await Promise.all(
      Array.from({ length: 8 }, (_, i) =>
        (async () => {
          for (;;) {
            const r = await submit(trainer.id, "optim_step", {
              seq: 3 + i,
              lr: 1e-4,
            });
            if (r.status !== 409) return r;
            await new Promise((resolve) => setTimeout(resolve, 5));
          }
        })(),
      ),
    );
    expect(many.map((r) => r.body.seq)).toEqual([3, 4, 5, 6, 7, 8, 9, 10]);
    expect((await getTrainer(trainer.id)).next_seq).toBe(11);
  });

  it("validates per-token arrays by length and dtype, and datums by max_seq_len", async () => {
    const trainer = await create();
    const short = await submit(trainer.id, "forward_backward", {
      seq: 1,
      data: [
        {
          tokens: tensor([1, 2, 3], "int32"),
          weights: tensor([0, 1], "float32"),
        },
      ],
      loss: { type: "cross_entropy" },
    });
    expect(short.status).toBe(422);
    const dtype = await submit(trainer.id, "forward_backward", {
      seq: 1,
      data: [
        {
          tokens: tensor([1, 2], "float32"),
          weights: tensor([0, 1], "float32"),
        },
      ],
      loss: { type: "cross_entropy" },
    });
    expect(dtype.status).toBe(422);
    const long = await submit(trainer.id, "forward_backward", {
      seq: 1,
      data: [datum(2049)],
      loss: { type: "cross_entropy" },
    });
    expect(long.status).toBe(422);
    expect((long.body as unknown as { code: string }).code).toBe(
      "datum_too_long",
    );
    const noCoef = await submit(trainer.id, "forward_backward", {
      seq: 1,
      data: [datum(3)],
      loss: { type: "linear" },
    });
    expect((noCoef.body as unknown as { code: string }).code).toBe(
      "invalid_datum",
    );
    const sample = await submit(trainer.id, "sample", {
      seq: 1,
      prompts: [{ tokens: tensor([1, 2, 3], "int32") }],
      max_tokens: 2047,
    });
    expect((sample.body as unknown as { code: string }).code).toBe(
      "datum_too_long",
    );
    expect((await getTrainer(trainer.id)).next_seq).toBe(1);
  });

  it("refuses a token op that could pass the cap, and keeps save_state, export and close working", async () => {
    // $1 per million tokens: a $0.00002 cap is 20 tokens.
    const trainer = await create({ max_cost_usd: 0.00002 });
    expect(
      (
        await submit(trainer.id, "forward_backward", {
          seq: 1,
          data: [datum(12)],
          loss: { type: "cross_entropy" },
        })
      ).status,
    ).toBe(202);
    // 12 reserved + 12 more would pass 20: refused before anything runs.
    const over = await submit(trainer.id, "forward_backward", {
      seq: 2,
      data: [datum(12)],
      loss: { type: "cross_entropy" },
    });
    expect(over.status).toBe(409);
    expect(
      (over.body as unknown as { code: string; detail: string }).code,
    ).toBe("budget_exceeded");
    expect((await submit(trainer.id, "save_state", { seq: 2 })).status).toBe(
      202,
    );
    expect(
      (await submit(trainer.id, "export", { seq: 3, name: "capped" })).status,
    ).toBe(202);
    const closing = await t.json<Trainer>(`/v1/trainers/${trainer.id}/close`, {
      method: "POST",
    });
    expect(closing.status).toBe(200);
  });

  it("parks when idle with nothing queued, resumes from the parked state, and never parks over a new op", async () => {
    const trainer = await create();
    await submit(trainer.id, "optim_step", { seq: 1, lr: 1e-4 });
    const job = await claim();
    await next(job, 0);
    await result(job, 1, {
      result: { step: 0, grad_norm: null, skipped: true },
    });

    // An op lands while the state uploads: park answers false, the GPU stays.
    const state = await saveState(job, 1);
    await submit(trainer.id, "optim_step", { seq: 2, lr: 1e-4 });
    const refused = await worker.call<{ parked: boolean }>(
      `/v1/trainer-jobs/${job.id}/park`,
      {
        ...worker.ref(job),
        checkpoint_id: state,
      },
    );
    expect(refused.body.parked).toBe(false);
    expect((await getTrainer(trainer.id)).status).toBe("ready");
    await next(job, 1);
    await result(job, 2, {
      result: { step: 0, grad_norm: null, skipped: true },
    });

    const parkedState = await saveState(job, 2);
    const parked = await worker.call<{ parked: boolean }>(
      `/v1/trainer-jobs/${job.id}/park`,
      {
        ...worker.ref(job),
        checkpoint_id: parkedState,
      },
    );
    expect(parked.body.parked).toBe(true);
    expect(await getTrainer(trainer.id)).toMatchObject({
      status: "parked",
      last_checkpoint: parkedState,
    });
    // A parked trainer is not claimable, and holds nothing.
    expect(await worker.claim({ kinds: ["trainer"] })).toBeNull();

    // The next op queues it; the claim resumes the parked state.
    await submit(trainer.id, "optim_step", { seq: 3, lr: 1e-4 });
    expect((await getTrainer(trainer.id)).status).toBe("queued");
    const resumed = (await worker.claim({ kinds: ["trainer"] })) as TrainerJob;
    expect(resumed.attempt).toBe(2);
    expect(resumed.resume?.checkpoint_id).toBe(parkedState);
    expect(resumed.trainer.applied_seq).toBe(2);
    expect((await getTrainer(trainer.id)).status).toBe("loading");
  });

  it("fails loudly when the worker is lost: the running and queued ops fail trainer_lost with the state to resume", async () => {
    const trainer = await create();
    await submit(trainer.id, "optim_step", { seq: 1, lr: 1e-4 });
    await submit(trainer.id, "optim_step", { seq: 2, lr: 1e-4 });
    await submit(trainer.id, "optim_step", { seq: 3, lr: 1e-4 });
    const job = await claim();
    await next(job, 0);
    await result(job, 1, {
      step: 1,
      result: { step: 1, grad_norm: 1, skipped: false },
    });
    const state = await saveState(job, 1, "autosave", 1);
    await next(job, 1); // op 2 running when the worker dies

    t.clock.advance(10 * 60 * 1000);
    expect(await t.services.queue.expireLeases(t.clock.now())).toBe(1);
    const lost = await getTrainer(trainer.id);
    expect(lost.status).toBe("failed");
    expect(lost.error).toContain(state);
    const ops = (await t.json<{ data: Op[] }>(`/v1/trainers/${trainer.id}/ops`))
      .body.data;
    expect(ops.map((o) => [o.seq, o.status, o.error?.code])).toEqual([
      [3, "failed", "trainer_lost"],
      [2, "failed", "trainer_lost"],
      [1, "done", undefined],
    ]);
    expect(ops[0]!.error).toMatchObject({
      checkpoint_id: state,
      step: 1,
      last_applied_seq: 1,
    });
    // Not requeued as another attempt: nothing replays.
    expect(await worker.claim({ kinds: ["trainer"] })).toBeNull();
    // It resumes from the state it names.
    const again = await create({ model: undefined, from_checkpoint: state });
    expect(again).toMatchObject({ step: 1, last_checkpoint: state });
  });

  it("requeues an op a draining worker stopped, so a spot drain loses nothing", async () => {
    const trainer = await create();
    await submit(trainer.id, "optim_step", { seq: 1, lr: 1e-4 });
    const job = await claim();
    await next(job, 0);
    const back = await worker.call<{ accepted: boolean }>(
      `/v1/trainer-jobs/${job.id}/ops/1/result`,
      {
        ...worker.ref(job),
        status: "requeue",
        step: 0,
      },
    );
    expect(back.body.accepted).toBe(true);
    const state = await saveState(job, 0);
    const parked = await worker.call<{ parked: boolean }>(
      `/v1/trainer-jobs/${job.id}/park`,
      {
        ...worker.ref(job),
        checkpoint_id: state,
      },
    );
    // The requeued op is pending: the worker keeps serving (or, draining, hands it on).
    expect(parked.body.parked).toBe(false);
    expect((await next(job, 0)).body.op?.seq).toBe(1);
  });

  it("closes: runs what was submitted, then completes; abort fails the queued ops", async () => {
    const trainer = await create();
    await submit(trainer.id, "optim_step", { seq: 1, lr: 1e-4 });
    const job = await claim();
    await t.json(`/v1/trainers/${trainer.id}/close`, { method: "POST" });
    expect(
      (await submit(trainer.id, "optim_step", { seq: 2, lr: 1e-4 })).status,
    ).toBe(409);
    await next(job, 0);
    expect((await next(job, 0)).body.close).toBe(false);
    await result(job, 1, {
      result: { step: 0, grad_norm: null, skipped: true },
    });
    expect((await next(job, 1)).body.close).toBe(true);
    const done = await worker.call<{ status: string }>(
      `/v1/trainer-jobs/${job.id}/complete`,
      {
        ...worker.ref(job),
        status: "completed",
        tokens_processed: 0,
      },
    );
    expect(done.status, JSON.stringify(done.body)).toBe(200);
    expect((await getTrainer(trainer.id)).status).toBe("closed");

    const other = await create();
    await submit(other.id, "optim_step", { seq: 1, lr: 1e-4 });
    const aborted = await t.json<Trainer>(`/v1/trainers/${other.id}/close`, {
      method: "POST",
      body: { abort: true },
    });
    expect(aborted.body.status).toBe("closed");
    const ops = (await t.json<{ data: Op[] }>(`/v1/trainers/${other.id}/ops`))
      .body.data;
    expect(ops[0]!.error?.code).toBe("trainer_closed");
  });

  it("keeps large requests and results in storage, never in the row", async () => {
    const trainer = await create({ max_cost_usd: 10 });
    const big = Array.from({ length: 64 }, () => datum(2000)); // ~1 MiB of base64
    const res = await submit(trainer.id, "forward", { seq: 1, data: big });
    expect(res.status, JSON.stringify(res.body).slice(0, 300)).toBe(202);
    // A resend of a large op (its request already in storage) is the same op.
    const again = await submit(trainer.id, "forward", { seq: 1, data: big });
    expect(again.status, JSON.stringify(again.body).slice(0, 300)).toBe(200);
    expect(again.body.id).toBe(res.body.id);
    const row = await t.deps.store.trainers.getOpBySeq(trainer.id, 1);
    expect(row?.request).toBeNull();
    expect(row?.request_key).toMatch(
      /^ws\/.+\/trainers\/trn_[0-9a-f]+\/ops\/1-[0-9a-f]+-in\.json$/,
    );

    const job = await claim();
    const op = (await next(job, 0)).body.op!;
    expect(op.request).toBeNull();
    const fetched = (await (await fetch(op.request_url!)).json()) as {
      data: unknown[];
    };
    expect(fetched.data).toHaveLength(64);

    const logprobs = big.map(() => tensor(new Array(2000).fill(-1), "float32"));
    await result(job, 1, {
      tokens: 128_000,
      result: {
        logprobs,
        loss: null,
        loss_sum: null,
        weight_sum: null,
        metrics: null,
      },
    });
    const done = (
      await t.json<Op>(`/v1/trainers/${trainer.id}/ops/${res.body.id}`)
    ).body;
    expect(done.result).toBeUndefined();
    const body = (await (await fetch(done.result_url!)).json()) as {
      type: string;
      logprobs: unknown[];
    };
    expect(body.type).toBe("forward");
    expect(body.logprobs).toHaveLength(64);
    const stored = await t.deps.store.trainers.getOpBySeq(trainer.id, 1);
    expect(stored?.request_key).toBeNull(); // deleted once the op finished
    expect(stored?.result).toBeNull();
  });

  it("closes a parked trainer 7 days after its last op, and deletes large results after 24 hours", async () => {
    const trainer = await create();
    await submit(trainer.id, "forward", {
      seq: 1,
      data: Array.from({ length: 64 }, () => datum(2000)),
    });
    const job = await claim();
    await next(job, 0);
    await result(job, 1, {
      tokens: 128_000,
      result: {
        logprobs: Array.from({ length: 64 }, () =>
          tensor(new Array(2000).fill(-1), "float32"),
        ),
        loss: null,
        loss_sum: null,
        weight_sum: null,
        metrics: null,
      },
    });
    const state = await saveState(job, 1);
    await worker.call(`/v1/trainer-jobs/${job.id}/park`, {
      ...worker.ref(job),
      checkpoint_id: state,
    });
    const key = (await t.deps.store.trainers.getOpBySeq(trainer.id, 1))!
      .result_key!;

    t.clock.advanceDays(1.1);
    expect(await t.services.trainers.expireResults(t.clock.now())).toBe(1);
    expect(await t.deps.storage.head(key)).toBeNull();
    const op = (await t.json<{ data: Op[] }>(`/v1/trainers/${trainer.id}/ops`))
      .body.data[0]!;
    expect([op.status, op.error?.code, op.result_url]).toEqual([
      "done",
      "result_expired",
      null,
    ]);
    expect(await t.services.trainers.closeIdle(t.clock.now())).toBe(0);

    t.clock.advanceDays(6);
    expect(await t.services.trainers.closeIdle(t.clock.now())).toBe(1);
    const closed = await getTrainer(trainer.id);
    expect(closed.status).toBe("closed");
    expect(closed.error).toContain(state);
  });

  it("wakes a long-poll when the op finishes", async () => {
    const trainer = await create();
    const op = await submit(trainer.id, "optim_step", { seq: 1, lr: 1e-4 });
    const job = await claim();
    await next(job, 0);
    const started = Date.now();
    const waiting = t.json<Op>(
      `/v1/trainers/${trainer.id}/ops/${op.body.id}?wait=10`,
    );
    await new Promise((resolve) => setTimeout(resolve, 100));
    await result(job, 1, {
      result: { step: 0, grad_norm: null, skipped: true },
    });
    const res = await waiting;
    expect(res.body.status).toBe("done");
    expect(Date.now() - started).toBeLessThan(2_000);
  });

  it("gives trainer jobs to keys that may claim train jobs, and only to them", async () => {
    await create();
    const workspaceKey = await t.mintKey(WORKSPACE_A, ["runs:write"]);
    const tenant = await t.json("/v1/trainer-jobs/claim", {
      method: "POST",
      token: workspaceKey,
      body: { worker_id: "w", kinds: ["trainer"] },
    });
    expect(tenant.status).toBe(403);
    expect(ADMIN_KEY).not.toBe(TRAINER_KEY);
    const job = await worker.claim({ kinds: ["train", "trainer"] });
    expect(job?.kind).toBe("trainer");
  });

  it("returns 422 trainer_unsupported_model when opening a Trainer on an encoder model", async () => {
    const encApp = await makeTestApp({
      catalog: createModelCatalog(
        JSON.stringify([
          {
            id: "test/tiny-bert",
            hf_repo: null,
            family: "encoder",
            adapters: ["encoder_full"],
            price_per_million_tokens_usd: 0.08,
            max_context_tokens: 512,
            template_revision: "bge@1",
            calibrated_lrs: { embedding: 2e-5 },
          },
        ]),
      ),
    });
    try {
      const res = await encApp.json<{ code: string; detail: string }>(
        "/v1/trainers",
        {
          method: "POST",
          body: { model: "test/tiny-bert", max_cost_usd: 1 },
        },
      );
      expect(res.status).toBe(422);
      expect(res.body.code).toBe("trainer_unsupported_model");
      expect(res.body.detail).toContain("EmbeddingRecipe");
    } finally {
      await encApp.close();
    }
  });

  it("logs client-side trainer metrics and exposes total_steps + logged_metrics on GET", async () => {
    const created = await t.json<Trainer>("/v1/trainers", {
      method: "POST",
      body: { model: "test/tiny-qwen3", max_cost_usd: 2, total_steps: 100 },
    });
    expect(created.status).toBe(202);
    expect(created.body.total_steps).toBe(100);

    const m1 = await t.json<{
      step: number;
      metrics: Record<string, number>;
      timestamp: string;
    }>(`/v1/trainers/${created.body.id}/metrics`, {
      method: "POST",
      body: { step: 1, metrics: { mean_reward: 0.42, mean_turns: 2.5 } },
    });
    expect(m1.status).toBe(201);
    expect(m1.body.step).toBe(1);
    expect(m1.body.metrics).toEqual({ mean_reward: 0.42, mean_turns: 2.5 });

    const m2 = await t.json<{ step: number; metrics: Record<string, number> }>(
      `/v1/trainers/${created.body.id}/metrics`,
      {
        method: "POST",
        body: {
          step: 2,
          metrics: { mean_reward: 0.78, mean_turns: 1.8 },
          timestamp: "2026-04-01T12:00:00.000Z",
        },
      },
    );
    expect(m2.status).toBe(201);

    const fetched = await getTrainer(created.body.id);
    expect(fetched.total_steps).toBe(100);
    expect(fetched.logged_metrics).toHaveLength(2);
    expect(fetched.logged_metrics?.[0]?.step).toBe(1);
    expect(fetched.logged_metrics?.[1]?.metrics).toEqual({
      mean_reward: 0.78,
      mean_turns: 1.8,
    });

    // Validation: empty metrics and >64 keys fail with 422.
    const empty = await t.json(`/v1/trainers/${created.body.id}/metrics`, {
      method: "POST",
      body: { step: 3, metrics: {} },
    });
    expect(empty.status).toBe(422);

    const tooMany = await t.json(`/v1/trainers/${created.body.id}/metrics`, {
      method: "POST",
      body: {
        step: 3,
        metrics: Object.fromEntries(
          Array.from({ length: 65 }, (_, i) => [`k${i}`, i]),
        ),
      },
    });
    expect(tooMany.status).toBe(422);

    // Workspace isolation: another workspace gets 404.
    const otherKey = await t.mintKey("ws_other", ["runs:write"]);
    const denied = await t.json(`/v1/trainers/${created.body.id}/metrics`, {
      method: "POST",
      token: otherKey,
      body: { step: 3, metrics: { mean_reward: 1 } },
    });
    expect(denied.status).toBe(404);
  });
});
