import { describe, expect, it, vi } from "vitest";

import {
  Artifact,
  Checkpoint,
  ConflictError,
  Datum,
  decodeTensor,
  float32Tensor,
  Grad,
  int32Tensor,
  losses,
  optim,
  TrainerOpError,
  ValidationError,
  WaitTimeoutError,
  type ChatMessage,
} from "../src/index.js";
import type { SampledAssistantMessage } from "../src/generated/models.js";
import { TemporaryLoginError } from "../src/polling.js";
import { ApiClient, CODEC } from "../src/generated/client.js";
import { convertKeys } from "../src/transport.js";
import { FakeServer, json, makeGrad, wire, type Call } from "./helpers.js";

interface Fixture {
  trainer: Record<string, unknown> & { id: string };
  ops: Record<string, Record<string, unknown> & { seq: number; type: string }>;
}
const fx = wire<Fixture>("trainer-parity.json");
const T = `/v1/trainers/${fx.trainer.id}`;

const problem = (status: number, code: string, detail = code) =>
  json({ type: "about:blank", title: code, status, detail, code, request_id: "req_x" }, status);

/**
 * A trainer on the fake server: op POSTs check seq like grad-server (same seq and body: 200 with
 * the op; any other: 409 seq_conflict), ops finish when `finish` says so (default: at once), and
 * the after_seq listing returns the finished ones. Tracks POSTs in flight.
 */
class FakeTrainer {
  nextSeq = 1;
  readonly ops: Array<Record<string, unknown> & { id: string; seq: number; type: string; status: string; body: string }> = [];
  inFlight = 0;
  maxInFlight = 0;
  /** Replies to inject for the next op POSTs (before the seq check). */
  readonly inject: Response[] = [];
  finish: (op: { seq: number; type: string }) => boolean = () => true;

  readonly server: FakeServer;

  constructor(server: FakeServer) {
    this.server = server;
    server.on("POST", "/v1/trainers", () => json(fx.trainer, 202));
    server.on("GET", T, () => json({ ...fx.trainer, next_seq: this.nextSeq }));
    server.on("POST", `${T}/close`, () => json({ ...fx.trainer, status: "closed" }));
    server.on("GET", `${T}/ops`, (call) => {
      const after = Number(call.url.searchParams.get("after_seq"));
      return json({ data: this.ops.filter((o) => o.seq > after && this.settle(o)).map(this.wireOp), next_cursor: null });
    });
    for (const type of ["forward_backward", "forward", "optim_step", "sample", "save_state", "export", "render"]) {
      server.on("POST", `${T}/${type}`, (call) => this.post(type, call));
    }
  }

  private settle(o: FakeTrainer["ops"][number]): boolean {
    if (o.status === "queued" && this.finish(o)) o.status = o.failed ? "failed" : "done";
    return o.status === "done" || o.status === "failed";
  }

  private readonly wireOp = (o: FakeTrainer["ops"][number]) => {
    const { body: _body, failed: _failed, ...rest } = o;
    if (o.status === "done") return rest;
    const { result: _result, ...pending } = rest;
    return pending;
  };

  private async post(type: string, call: Call): Promise<Response> {
    this.inFlight += 1;
    this.maxInFlight = Math.max(this.maxInFlight, this.inFlight);
    await new Promise((r) => setTimeout(r, 1));
    this.inFlight -= 1;
    const injected = this.inject.shift();
    if (injected) return injected;
    const body = call.body ?? "";
    const seq = (JSON.parse(body) as { seq: number }).seq;
    const kept = this.ops.find((o) => o.seq === seq);
    if (kept && kept.body === body) return json(this.wireOp(kept), 200);
    if (seq !== this.nextSeq || kept) return problem(409, "seq_conflict", `expected seq ${this.nextSeq}`);
    this.nextSeq += 1;
    const template = Object.values(fx.ops).find((o) => o.type === type && o.status === "done") ?? {};
    const op = { ...template, id: `op_${String(seq).padStart(24, "0")}`, seq, type, status: "queued", result_url: null, body };
    this.ops.push(op);
    this.server.on("GET", `${T}/ops/${op.id}`, () => {
      this.settle(op);
      return json(this.wireOp(op));
    });
    return json(this.wireOp(op), 202);
  }

  posts(): number[] {
    return this.server.calls.filter((c) => c.method === "POST" && c.url.pathname.startsWith(`${T}/`) && !c.url.pathname.endsWith("/close")).map((c) => (JSON.parse(c.body ?? "{}") as { seq: number }).seq);
  }
}

const setup = () => {
  const server = new FakeServer();
  const fake = new FakeTrainer(server);
  // Real (1 ms) sleeps: the fake server answers long-polls at once, and fake-clock sleeps would
  // starve its timers.
  const { grad } = makeGrad(server, { sleep: () => new Promise((r) => setTimeout(r, 1)) });
  return { server, fake, grad };
};

describe("tensors", () => {
  it("round-trips int32 and float32 little-endian", () => {
    const tokens = int32Tensor([0, 1, -1, 151645, 2147483647, -2147483648]);
    expect(tokens.dtype).toBe("int32");
    expect([...decodeTensor(tokens)]).toEqual([0, 1, -1, 151645, 2147483647, -2147483648]);
    const weights = float32Tensor(new Float32Array([0, 1, 0.5, -2.25]));
    expect([...decodeTensor(weights)]).toEqual([0, 1, 0.5, -2.25]);
    // Little-endian on the wire: 1 is 01 00 00 00.
    expect(int32Tensor([1]).b64).toBe("AQAAAA==");
    expect(float32Tensor([1]).b64).toBe("AACAPw==");
    expect(decodeTensor({ dtype: "int32", b64: "" })).toEqual(new Int32Array());
  });

  it("refuses token ids that are not int32 integers", () => {
    expect(() => int32Tensor([1, 2.5])).toThrow(/tokens\[1\] is 2.5/);
    expect(() => int32Tensor([2 ** 31])).toThrow(/not an int32/);
  });

  it("Datum.fromSample weights the sample, not the prompt", () => {
    const d = Datum.fromSample({ promptTokens: new Int32Array([5, 6]) }, { tokens: new Int32Array([7, 8, 9]) });
    expect([...d.tokens]).toEqual([5, 6, 7, 8, 9]);
    expect([...(d.weights ?? [])]).toEqual([0, 0, 1, 1, 1]);
    expect([...Datum.fromSample([1], { tokens: [2] }).tokens]).toEqual([1, 2]);
  });
});

describe("Trainer", () => {
  it("assigns seqs from next_seq, sends one POST at a time in order and resolves every future", async () => {
    const { fake, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const futures = [
      trainer.forwardBackward([{ tokens: [5, 6, 7], weights: [0, 1, 1] }]),
      trainer.optimStep(optim.adamW({ lr: 1e-4 })),
      trainer.forward([{ tokens: [5, 6, 7] }], { weights: "initial" }),
      trainer.sample([[5, 6]], { maxTokens: 4 }),
      trainer.saveState(),
      trainer.export({ name: "x" }),
      trainer.render([{ messages: [{ role: "user", content: "hi" }] }]),
    ];
    expect(futures.every((f) => !f.done)).toBe(true);
    const fb = await futures[0]?.result();
    expect(fb).toMatchObject({ loss: 1.25, lossSum: 1.875, weightSum: 1.5, metrics: { trainedTokens: 3 } });
    await Promise.all(futures.map((f) => f.result()));
    expect(futures.every((f) => f.done)).toBe(true);
    expect(fake.posts()).toEqual([1, 2, 3, 4, 5, 6, 7]);
    expect(fake.maxInFlight).toBe(1);
    const [forward, sample, render] = await Promise.all([futures[2]?.result(), futures[3]?.result(), futures[6]?.result()]);
    expect(forward).toMatchObject({ loss: null });
    expect((forward as { logprobs: Float32Array[] }).logprobs[0]).toEqual(new Float32Array([0, -1.5, -0.25]));
    const s = (sample as { results: { promptTokens: Int32Array; samples: { tokens: Int32Array; finishReason: string }[] }[] }).results[0];
    expect(s?.promptTokens).toEqual(new Int32Array([5, 6]));
    expect(s?.samples[0]?.tokens).toEqual(new Int32Array([7, 8, 9]));
    expect(s?.samples[0]?.finishReason).toBe("length");
    expect((render as { data: { weights: Float32Array }[] }).data[0]?.weights).toEqual(new Float32Array([0, 0, 1, 1]));
    expect(((await futures[5]?.result()) as { artifact: { name: string } }).artifact.name).toBe("my-lora");
  });

  it("an OpFuture is awaitable: await, Promise.all and a rejected await", async () => {
    const { grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const fb = trainer.forwardBackward([{ tokens: [5, 6, 7], weights: [0, 1, 1] }]);
    const step = trainer.optimStep(optim.adamW({ lr: 1e-4 }));
    expect(await fb).toMatchObject({ loss: 1.25 });
    const [a, b] = await Promise.all([fb, step]);
    expect(a).toBe(await fb.result());
    expect(b).toMatchObject({ step: 1 });
    const refused = trainer.forwardBackward([{ tokens: [1.5] }]);
    await expect(refused).rejects.toThrow(/not an int32/);
    expect(await refused.then(() => "ok", () => "failed")).toBe("failed");
  });

  it("resolves the futures with the after_seq listing, not one request per op", async () => {
    const { server, fake, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const futures = Array.from({ length: 5 }, () => trainer.forwardBackward([{ tokens: [1, 2] }]));
    await trainer.close();
    await Promise.all(futures.map((f) => f.result()));
    expect(fake.posts()).toEqual([1, 2, 3, 4, 5]);
    const polls = server.callsTo("GET", `${T}/ops`);
    expect(polls.length).toBeGreaterThan(0);
    for (const poll of polls) {
      expect(poll.url.searchParams.get("wait")).toBe("30");
      expect(poll.url.searchParams.get("limit")).toBe("200");
    }
    expect(polls[0]?.url.searchParams.get("after_seq")).toBe("0");
    expect(server.calls.filter((c) => c.url.pathname.startsWith(`${T}/ops/`))).toHaveLength(0);
  });

  it("retries a POST with the same seq and body; the server answers with the op it kept", async () => {
    const { server, fake, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    fake.inject.push(json({ code: "unavailable" }, 503));
    const fb = trainer.forwardBackward([{ tokens: [1, 2] }]);
    const step = trainer.optimStep(optim.adamW({ lr: 1e-4 }));
    await Promise.all([fb.result(), step.result()]);
    const calls = server.callsTo("POST", `${T}/forward_backward`);
    expect(calls).toHaveLength(2);
    expect(calls[0]?.body).toBe(calls[1]?.body);
    expect(calls[0]?.headers.get("idempotency-key")).toBe(calls[1]?.headers.get("idempotency-key"));
    expect(fake.posts()).toEqual([1, 1, 2]);
  });

  it("a refused POST fails its future at result() and frees its seq", async () => {
    const { fake, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    fake.inject.push(problem(422, "datum_too_long"));
    const bad = trainer.forwardBackward([{ tokens: [1, 2] }]);
    const good = trainer.optimStep(optim.adamW({ lr: 1e-4 }));
    await expect(bad.result()).rejects.toBeInstanceOf(ValidationError);
    expect(bad.done).toBe(true);
    await good.result();
    expect(fake.posts()).toEqual([1, 1]);
  });

  it("after a POST with no answer, next_seq says whether the op was created", async () => {
    const { server, fake, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    // The first POST is created on the server but every answer is lost (retries included).
    let lost = 0;
    server.on("POST", `${T}/forward_backward`, async (call) => {
      const reply = await (fake as unknown as { post(t: string, c: Call): Promise<Response> }).post("forward_backward", call);
      if (lost++ < 3) return json({}, 502);
      return reply;
    });
    const created = trainer.forwardBackward([{ tokens: [1, 2] }]);
    const next = trainer.optimStep(optim.adamW({ lr: 1e-4 }));
    expect(await created.result()).toMatchObject({ loss: 1.25 });
    await next.result();
    expect(fake.ops.map((o) => o.seq)).toEqual([1, 2]);
  });

  it("reconciles a login failure on retry after the first POST landed", async () => {
    const { fake, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const send = ApiClient.prototype.trainerForwardBackward;
    const spy = vi.spyOn(ApiClient.prototype, "trainerForwardBackward").mockImplementationOnce(async function (this: ApiClient, ...args) {
      await send.apply(this, args);
      throw new TemporaryLoginError();
    });

    try {
      await expect(trainer.forwardBackward([{ tokens: [1, 2] }]).result()).resolves.toMatchObject({ loss: 1.25 });
      await trainer.optimStep(optim.adamW({ lr: 1e-4 })).result();
      expect(fake.ops.map((o) => o.seq)).toEqual([1, 2]);
    } finally {
      spy.mockRestore();
    }
  });

  it("a 409 seq_conflict (a second client) is that future's error", async () => {
    const { fake, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    fake.nextSeq = 4;
    const fb = trainer.forwardBackward([{ tokens: [1, 2] }]);
    const error = await fb.result().catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ConflictError);
    expect((error as ConflictError).code).toBe("seq_conflict");
  });

  it("after a seq_conflict the next op re-reads next_seq instead of conflicting forever", async () => {
    const { fake, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    fake.nextSeq = 4; // another sender (or a cancelled POST that reached the server) took 1..3
    await expect(trainer.forwardBackward([{ tokens: [1, 2] }]).result()).rejects.toMatchObject({ code: "seq_conflict" });
    await trainer.optimStep(optim.adamW({ lr: 1e-4 })).result();
    expect(fake.posts()).toEqual([1, 4]);
  });

  it("a POST with no answer whose seq another sender took fails, and the next op resyncs", async () => {
    const { server, fake, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    let first = true;
    server.on("POST", `${T}/forward_backward`, async (call) => {
      if (!first) return (fake as unknown as { post(t: string, c: Call): Promise<Response> }).post("forward_backward", call);
      first = false;
      // Another sender's op lands at seq 1 and this POST's answer is lost (every retry too).
      const other = { ...call, body: JSON.stringify({ seq: 1, data: [], loss: { type: "linear" } }) } as Call;
      await (fake as unknown as { post(t: string, c: Call): Promise<Response> }).post("forward_backward", other);
      throw new TypeError("fetch failed");
    });
    const mine = trainer.forwardBackward([{ tokens: [1, 2] }]);
    const next = trainer.forwardBackward([{ tokens: [1, 2] }]);
    await expect(mine.result()).rejects.toBeDefined();
    expect((await next.result()).loss).toBe(1.25);
    expect(fake.ops.map((o) => o.seq)).toEqual([1, 2]);
  });

  it("awaiting the last of many pipelined ops long-polls that op, not one listing per op", async () => {
    const { server, fake, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const n = 10;
    // Ops finish one per long-poll (a listing answers when the next op is done), or all the way
    // to the op a by-id long-poll waits on; nothing finishes until all n are queued.
    let gate = -1;
    const waited = () => server.calls.slice(gate).filter((c) => c.method === "GET" && c.url.pathname.startsWith(`${T}/ops`) && c.url.searchParams.get("wait"));
    fake.finish = (op) => {
      if (gate < 0 && fake.ops.length === n) gate = server.calls.length;
      if (gate < 0) return false;
      const calls = waited();
      const byId = calls.filter((c) => c.url.pathname !== `${T}/ops`).map((c) => Number(c.url.pathname.split("_").at(-1)));
      return op.seq <= Math.max(calls.length - byId.length, ...byId);
    };
    const futures = Array.from({ length: n }, () => trainer.forwardBackward([{ tokens: [1, 2] }]));
    await futures[n - 1]?.result();
    expect(futures.every((f) => f.done)).toBe(true);
    const gets = server.calls.slice(gate).filter((c) => c.method === "GET" && c.url.pathname.startsWith(`${T}/ops`));
    expect(gets.length).toBeLessThanOrEqual(3);
  });

  it("takes one prompt as flat token ids and refuses weights that are not numbers", async () => {
    const { server, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    await trainer.sample(new Int32Array([5, 6]), { maxTokens: 4 }).result();
    await trainer.sample([5, 6], { maxTokens: 4 }).result();
    const bodies = server.callsTo("POST", `${T}/sample`).map((c) => JSON.parse(c.body ?? "{}") as { prompts: unknown[] });
    expect(bodies.map((b) => b.prompts)).toEqual([[{ tokens: int32Tensor([5, 6]) }], [{ tokens: int32Tensor([5, 6]) }]]);
    await expect(trainer.forwardBackward([{ tokens: [1, 2], weights: [0, "1" as unknown as number] }]).result()).rejects.toThrow(/data\[0\]\.weights\[1\] is 1, not a number/);
    await expect(trainer.sample([7 as unknown as number[], [1]], { maxTokens: 1 }).result()).rejects.toThrow(/prompts\[0\]/);
  });

  it("a dataset record trains as its chat (its envelope dropped, typos still refused); step follows optimStep", async () => {
    const { server, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const record = { id: "r1", sessionId: "s1", metadata: { a: 1 }, scores: {}, messages: [{ role: "user" as const, content: "hi" }] };
    await trainer.forwardBackward([record]).result();
    expect(server.lastBody("POST", `${T}/forward_backward`)).toMatchObject({ data: [{ messages: record.messages }] });
    expect(Object.keys((server.lastBody("POST", `${T}/forward_backward`) as { data: object[] }).data[0] ?? {})).toEqual(["messages"]);
    await expect(trainer.forwardBackward([{ ...record, trainOnn: "last" } as never]).result()).rejects.toThrow(/trainOnn/);
    const before = trainer.step;
    const { step } = await trainer.optimStep(optim.adamW({ lr: 1e-4 })).result();
    expect(trainer.step).toBe(Math.max(before, step));
    expect(step).toBeGreaterThan(0);
  });

  it("resumes from a saveState() result and starts a stage from an export() result", async () => {
    const { server, grad } = setup();
    await grad.trainers.resume({ checkpoint: { id: "ckpt_1", step: 3 } }, { maxCostUsd: 1 });
    expect(server.lastBody("POST", "/v1/trainers")).toMatchObject({ from_checkpoint: "ckpt_1" });
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const exported = await trainer.export().result();
    await grad.trainers.create({ model: exported, maxCostUsd: 1 });
    expect(server.lastBody("POST", "/v1/trainers")).toMatchObject({ from_artifact: `${exported.artifact.name}@${exported.artifact.version}` });
  });

  it("close waits until the trainer is closed (its final checkpoint saved); abort returns at once", async () => {
    const { server, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    server.on("POST", `${T}/close`, () => json({ ...fx.trainer, status: "ready" }));
    let reads = 0;
    server.on("GET", T, () => json({ ...fx.trainer, status: ++reads < 3 ? "ready" : "closed", last_checkpoint: "ckpt_final" }));
    await trainer.close();
    expect([trainer.status, trainer.lastCheckpoint, reads]).toEqual(["closed", "ckpt_final", 3]);
    const other = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    await other.close({ abort: true });
    expect(other.status).toBe("ready");
  });

  it("a failed op raises TrainerOpError with the op error's code and fields", async () => {
    const { server, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const failed = { ...fx.ops.failed, seq: 1 };
    server.on("POST", `${T}/forward_backward`, () => json({ ...failed, status: "queued", error: null }, 202));
    server.on("GET", `${T}/ops`, () => json({ data: [failed], next_cursor: null }));
    const error = await trainer.forwardBackward([{ tokens: [1, 2] }]).result().catch((e: unknown) => e);
    expect(error).toBeInstanceOf(TrainerOpError);
    expect((error as TrainerOpError).code).toBe("trainer_lost");
    expect((error as TrainerOpError).details).toMatchObject({ checkpoint_id: "ckpt_0123456789abcdef01234567", last_applied_seq: 9 });
    expect((error as TrainerOpError).op.seq).toBe(1);
  });

  it("waits on the lowest op itself when later ops finished first", async () => {
    const { server, fake, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    // Op 1 finishes only once the client waits on it by id (the listing returns op 2 first).
    fake.finish = (op) => op.seq !== 1 || server.callsTo("GET", `${T}/ops/op_${"1".padStart(24, "0")}`).length > 0;
    const a = trainer.forwardBackward([{ tokens: [1, 2] }]);
    const b = trainer.optimStep(optim.adamW({ lr: 1e-4 }));
    await b.result();
    await a.result();
    expect(server.callsTo("GET", `${T}/ops/op_${"1".padStart(24, "0")}`)[0]?.url.searchParams.get("wait")).toBe("30");
  });

  it("reads a large result from result_url without the API key", async () => {
    const { server, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const { result, ...op } = fx.ops.forward as Record<string, unknown> & { seq: number };
    const large = { ...op, seq: 1, result_url: "http://bucket.test/ws/trainers/ops/1.json?X-Amz-Signature=abc" };
    server.on("POST", `${T}/forward`, () => json({ ...large, status: "queued", result_url: null }, 202));
    server.on("GET", `${T}/ops`, () => json({ data: [large], next_cursor: null }));
    server.on("GET", "/ws/trainers/ops/1.json", () => json(result));
    const out = await trainer.forward([{ tokens: [1, 2, 3] }]).result();
    expect(out.logprobs[0]).toEqual(new Float32Array([0, -1.5, -0.25]));
    const fetched = server.callsTo("GET", "/ws/trainers/ops/1.json")[0];
    expect(fetched?.url.host).toBe("bucket.test");
    expect(fetched?.headers.get("authorization")).toBeNull();
  });

  it("an expired result_url is result_expired", async () => {
    const { server, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const { result: _r, ...op } = fx.ops.forward as Record<string, unknown>;
    const large = { ...op, seq: 1, result_url: "http://bucket.test/gone.json" };
    server.on("POST", `${T}/forward`, () => json(large, 202));
    server.on("GET", "/gone.json", () => new Response("<Error/>", { status: 404 }));
    const error = await trainer.forward([{ tokens: [1, 2, 3] }]).result().catch((e: unknown) => e);
    expect((error as { code: string }).code).toBe("result_expired");
  });

  it("a polling error that won't pass fails every outstanding future", async () => {
    const { server, fake, grad } = setup();
    fake.finish = () => false;
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    server.on("GET", `${T}/ops`, problem(404, "not_found"));
    const futures = [trainer.forwardBackward([{ tokens: [1, 2] }]), trainer.forwardBackward([{ tokens: [1, 2] }])];
    for (const f of futures) await expect(f.result()).rejects.toMatchObject({ code: "not_found" });
  });

  it("refuses recipe-only loss and optimizer settings", async () => {
    const { grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    await expect(trainer.forwardBackward([{ tokens: [1] }], losses.crossEntropy({ reduction: "per_example" })).result()).rejects.toThrow(/scale/);
    await expect(trainer.optimStep(optim.adamW()).result()).rejects.toThrow(/number lr/);
    await expect(trainer.forwardBackward([{ tokens: [1.5] }]).result()).rejects.toThrow(/int32/);
    await expect(grad.trainers.create({ model: "m", maxCostUsd: 1, adapter: { kind: "lora", mergeOnExport: true } })).rejects.toThrow(/adapters.lora/);
  });

  it("recipes refuse the trainer-only scale and eps", async () => {
    const { recipes } = await import("../src/index.js");
    expect(() => recipes.sft({ loss: losses.crossEntropy({ scale: 0.5 }) })).toThrow(/trainer setting/);
    expect(() => recipes.sft({ optimizer: optim.adamW({ eps: 1e-6 }) })).toThrow(/trainer setting/);
  });

  it("close waits for the ops already called to be sent", async () => {
    const { server, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    trainer.forwardBackward([{ tokens: [1, 2] }]);
    trainer.optimStep(optim.adamW({ lr: 1e-4 }));
    await trainer.close({ abort: true });
    const paths = server.calls.filter((c) => c.method === "POST").map((c) => c.url.pathname.split("/").at(-1));
    expect(paths).toEqual(["trainers", "forward_backward", "optim_step", "close"]);
    expect(server.lastBody("POST", `${T}/close`)).toEqual({ abort: true });
    expect(trainer.status).toBe("closed");
  });
});

describe("Trainer phase 2", () => {
  const b64 = (dtype: "int32" | "float32", values: number[]) => (dtype === "int32" ? int32Tensor(values) : float32Tensor(values));

  /** A snapshot (seq 1) and its sample lane on the fake trainer: samples finish when ops/wait sees them. */
  const lane = (server: FakeServer, fake: FakeTrainer) => {
    const samples: Array<{ id: string; body: Record<string, unknown>; status: string }> = [];
    const waits: string[][] = [];
    server.on("POST", `${T}/snapshot`, (call) => {
      const seq = (JSON.parse(call.body ?? "{}") as { seq: number }).seq;
      fake.nextSeq = seq + 1;
      const op = { id: `op_${String(seq).padStart(24, "0")}`, trainer_id: fx.trainer.id, seq, type: "snapshot", status: "done", result: { type: "snapshot", snapshot: { seq, step: 2 } }, result_url: null, error: null };
      return json(op, 202);
    });
    server.on("POST", `${T}/snapshots/1/sample`, (call) => {
      const body = JSON.parse(call.body ?? "{}") as Record<string, unknown>;
      const kept = samples.find((s) => s.body.request_key === body.request_key);
      const op = kept ?? { id: `op_lane${samples.length}`, body, status: "queued" };
      if (!kept) samples.push(op);
      return json({ id: op.id, trainer_id: fx.trainer.id, seq: null, lane: "sample", snapshot_seq: 1, request_key: body.request_key, type: "sample", status: "queued", result_url: null, error: null }, kept ? 200 : 202);
    });
    server.on("POST", `${T}/ops/wait`, (call) => {
      const ids = (JSON.parse(call.body ?? "{}") as { ids: string[] }).ids;
      waits.push(ids);
      const done = samples.filter((s) => ids.includes(s.id)).map((s) => {
        const message = { role: "assistant", content: "", tool_calls: [{ id: "c1", type: "function", function: { name: "calc", arguments: "{}" } }] };
        return {
          id: s.id, trainer_id: fx.trainer.id, seq: null, lane: "sample", snapshot_seq: 1, type: "sample", status: "done", result_url: null, error: null,
          result: { type: "sample", results: [{ prompt_tokens: b64("int32", [5, 6]), reset: true, samples: [{ tokens: b64("int32", [7]), logprobs: b64("float32", [-0.5]), text: "", finish_reason: "stop", message, parsed: true }] }] },
        };
      });
      return json({ data: done });
    });
    server.on("DELETE", `${T}/snapshots/1`, () => json({ trainer_id: fx.trainer.id, seq: 1, step: 2, status: "released", created_at: "t", last_sample_at: null, released_at: "t" }));
    server.on("GET", `${T}/snapshots`, () => json({ data: [{ trainer_id: fx.trainer.id, seq: 1, step: 2, status: "live", created_at: "t", last_sample_at: null, released_at: null }] }));
    return { samples, waits };
  };

  it("sends the RL losses, datum fields and temperature", async () => {
    const { server, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const d = { tokens: [5, 6, 7], weights: [0, 1, 1], samplingLogprobs: [0, -0.5, -0.25], advantages: [0, 1, 1] };
    const futures = [
      trainer.forwardBackward([d], losses.ppo({ clipLow: 0.2, clipHigh: 0.28 })),
      trainer.forwardBackward([d], losses.importanceSampling({ scale: 0.5 }), { temperature: 0.7 }),
      trainer.forward([d], { weights: "snapshot:3", temperature: 0.7 }),
      trainer.forwardBackward([d]),
      trainer.forwardBackward([d], losses.cispo({ clipLow: 0.15, clipHigh: 0.25 })),
      trainer.forwardBackward([d], losses.dro({ beta: 0.1 }), { temperature: 0.8 }),
    ];
    await Promise.all(futures);
    const bodies = server.calls.filter((c) => c.method === "POST" && /\/(forward|forward_backward)$/.test(c.url.pathname)).map((c) => JSON.parse(c.body ?? "{}") as Record<string, unknown>);
    expect(bodies[0]).toMatchObject({ loss: { type: "ppo", clip_low: 0.2, clip_high: 0.28 }, temperature: 1 });
    expect((bodies[0]?.data as Record<string, unknown>[])[0]).toEqual({ tokens: int32Tensor([5, 6, 7]), weights: float32Tensor([0, 1, 1]), sampling_logprobs: float32Tensor([0, -0.5, -0.25]), advantages: float32Tensor([0, 1, 1]) });
    expect(bodies[1]).toMatchObject({ loss: { type: "importance_sampling", scale: 0.5 }, temperature: 0.7 });
    expect(bodies[2]).toMatchObject({ weights: "snapshot:3", temperature: 0.7 });
    expect(bodies[3]).not.toHaveProperty("temperature");
    expect(bodies[4]).toMatchObject({ loss: { type: "cispo", clip_low: 0.15, clip_high: 0.25 }, temperature: 1 });
    expect(bodies[5]).toMatchObject({ loss: { type: "dro", beta: 0.1 }, temperature: 0.8 });
    await expect(trainer.forwardBackward([d], { kind: "linear", clipLow: 0.1 } as never)).rejects.toThrow(/clipLow and clipHigh are ppo\/cispo\/stable_reinforce's/);
    await expect(trainer.forwardBackward([d], { kind: "ppo", beta: 0.1 } as never)).rejects.toThrow(/beta is dro\/simpo\/orpo\/kto\/npo\/kl_anchor's/);

    // Calibrated lr: "auto" + objective on optimStep
    await trainer.optimStep(optim.adamW({ lr: "auto", objective: "rl" })).result();
    const optBody = server.lastBody("POST", `${T}/optim_step`);
    expect(optBody).toMatchObject({ lr: "auto", objective: "rl" });
  });

  it("snapshot samples go to the sample lane and resolve through ops/wait", async () => {
    const { server, fake, grad } = setup();
    const { samples, waits } = lane(server, fake);
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const snap = trainer.snapshot();
    expect(snap.seq).toBeUndefined();
    const first = snap.sample([{ messages: [{ role: "user", content: "q" }] }], { maxTokens: 4, requestKey: "k1", deadlineS: 60 });
    const second = snap.sample([{ continue: { tokens: [5, 6, 7], messages: [{ role: "user", content: "q" }, { role: "assistant", content: "" }, { role: "tool", content: "4", toolCallId: "c1" }] } }], { maxTokens: 4, temperature: 0.7 });
    const [a, b] = await Promise.all([first, second]);
    expect(await snap.ready()).toBe(1);
    expect(snap.seq).toBe(1);
    expect(await snap.step()).toBe(2);
    expect(a.results[0]?.promptTokens).toEqual(new Int32Array([5, 6]));
    expect(a.results[0]?.reset).toBe(true);
    expect(a.results[0]?.samples[0]).toMatchObject({ finishReason: "stop", parsed: true, message: { toolCalls: [{ function: { name: "calc" } }] } });
    expect(b.results[0]?.samples[0]?.logprobs).toEqual(new Float32Array([-0.5]));
    expect(samples[0]?.body).toEqual({ prompts: [{ messages: [{ role: "user", content: "q" }] }], num_samples: 1, max_tokens: 4, temperature: 1, top_p: 1, request_key: "k1", deadline_s: 60 });
    const cont = (samples[1]?.body.prompts as { continue: Record<string, unknown> }[])[0]?.continue;
    expect(cont?.tokens).toEqual(int32Tensor([5, 6, 7]));
    expect((cont?.messages as Record<string, unknown>[])[2]).toEqual({ role: "tool", content: "4", tool_call_id: "c1" });
    expect(samples[1]?.body.deadline_s).toBe(900);
    expect(String(samples[1]?.body.request_key)).toMatch(/^[0-9a-f]{32}$/);
    expect(waits.length).toBeGreaterThan(0);
    expect(waits.flat().every((id) => id.startsWith("op_lane"))).toBe(true);
    expect((await trainer.snapshots())[0]?.status).toBe("live");
    expect((await snap.release())?.status).toBe("released");
    expect(await snap.release()).toBeUndefined();
    await expect(snap.sample([[1]], { maxTokens: 1 })).rejects.toThrow(/released/);
    expect(server.callsTo("DELETE", `${T}/snapshots/1`).length).toBe(1);
  });

  it("a refused snapshot fails its samples and release is a no-op", async () => {
    const { server, grad } = setup();
    server.on("POST", `${T}/snapshot`, () => problem(409, "too_many_snapshots", "full"));
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const snap = trainer.snapshot();
    const fwd = trainer.forward([{ tokens: [5, 6, 7], weights: [0, 1, 1] }], { weights: snap });
    await expect(snap.ready()).rejects.toBeInstanceOf(ConflictError);
    await expect(snap.sample([[1]], { maxTokens: 1 })).rejects.toBeInstanceOf(ConflictError);
    await expect(fwd).rejects.toBeInstanceOf(ConflictError);
    expect(await snap.release()).toBeUndefined();
  });

  it("pipelines forward({ weights: snap }) without awaiting snap.ready() first", async () => {
    const { server, fake, grad } = setup();
    lane(server, fake);
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const snap = trainer.snapshot();
    expect(snap.seq).toBeUndefined();
    const fwd = trainer.forward([{ tokens: [5, 6, 7], weights: [0, 1, 1] }], { weights: snap, temperature: 0.7 });
    const out = await fwd;
    expect(out.logprobs).toHaveLength(1);
    const body = server.lastBody<{ weights: string; temperature: number }>("POST", `${T}/forward`);
    expect(body.weights).toBe("snapshot:1");
    expect(body.temperature).toBe(0.7);
  });

  it("formats sample-lane TrainerOpError without 'seq null'", () => {
    const err = new TrainerOpError({
      id: "op_sample_1",
      trainerId: "trn_1",
      lane: "sample",
      seq: null,
      snapshotSeq: 2,
      requestKey: "rk_1",
      type: "sample",
      status: "failed",
      resultUrl: null,
      error: { code: "invalid_continuation", message: "bad suffix" },
      usage: { tokens: 0, costUsd: 0 },
      computeMs: null,
      createdAt: "2026-11-29T00:00:00Z",
      startedAt: null,
      finishedAt: "2026-11-29T00:00:01Z",
    });
    expect(err.message).toContain("sample lane");
    expect(err.message).not.toContain("seq null");
  });

  it("sends topK/topLogprobs/promptLogprobs on sample and decodes topLogprobs + promptLogprobs", async () => {
    const { server, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    server.on("POST", `${T}/sample`, () =>
      json(
        {
          id: "op_000000000000000000000001",
          trainer_id: fx.trainer.id,
          lane: "train",
          seq: 1,
          type: "sample",
          status: "done",
          result_url: null,
          error: null,
          result: {
            type: "sample",
            results: [
              {
                prompt_tokens: int32Tensor([1, 2, 3]),
                prompt_logprobs: float32Tensor([0, -0.5, -1]),
                reset: false,
                samples: [
                  {
                    tokens: int32Tensor([9]),
                    logprobs: float32Tensor([-0.2]),
                    top_logprobs: [[{ token_id: 9, logprob: -0.2 }, { token_id: 4, logprob: -1.5 }]],
                    text: "ok",
                    finish_reason: "stop",
                    message: { role: "assistant", content: "ok" },
                    parsed: true,
                  },
                ],
              },
            ],
          },
        },
        202,
      ),
    );
    const out = await trainer.sample([[1, 2, 3]], { maxTokens: 4, topK: 40, topLogprobs: 2, promptLogprobs: true });
    const body = server.lastBody<{ top_k: number; top_logprobs: number; prompt_logprobs: boolean }>("POST", `${T}/sample`);
    expect(body).toMatchObject({ top_k: 40, top_logprobs: 2, prompt_logprobs: true });
    expect(out.results[0]?.promptLogprobs).toEqual(new Float32Array([0, -0.5, -1]));
    expect(out.results[0]?.samples[0]?.topLogprobs).toEqual([
      [
        { tokenId: 9, logprob: -0.2 },
        { tokenId: 4, logprob: -1.5 },
      ],
    ]);
    // topLogprobs: 0 is omitted, while negative values are forwarded (not silently dropped).
    await trainer.sample([[1, 2, 3]], { maxTokens: 4, topLogprobs: 0 });
    expect(server.lastBody<Record<string, unknown>>("POST", `${T}/sample`)).not.toHaveProperty("top_logprobs");
    await trainer.sample([[1, 2, 3]], { maxTokens: 4, topLogprobs: -1 });
    expect(server.lastBody<Record<string, unknown>>("POST", `${T}/sample`)).toMatchObject({ top_logprobs: -1 });
  });

  it("sends checkpointTtlS on create and ttlS + metadata on saveState", async () => {
    const { server, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5, checkpointTtlS: 3600 });
    expect(server.lastBody<{ checkpoint_ttl_s: number }>("POST", "/v1/trainers").checkpoint_ttl_s).toBe(3600);
    server.on("POST", `${T}/save_state`, () =>
      json(
        {
          id: "op_000000000000000000000001",
          trainer_id: fx.trainer.id,
          lane: "train",
          seq: 1,
          type: "save_state",
          status: "done",
          result_url: null,
          error: null,
          result: {
            type: "save_state",
            checkpoint: { id: "ckpt_meta", step: 2, expires_at: "2026-11-30T00:00:00Z", metadata: { score: 0.95 } },
          },
        },
        202,
      ),
    );
    const out = await trainer.saveState({ name: "best", ttlS: 600, metadata: { score: 0.95 } });
    expect(server.lastBody<Record<string, unknown>>("POST", `${T}/save_state`)).toEqual({
      seq: 1,
      name: "best",
      ttl_s: 600,
      metadata: { score: 0.95 },
    });
    expect(out.checkpoint).toMatchObject({ id: "ckpt_meta", step: 2, expiresAt: "2026-11-30T00:00:00Z", metadata: { score: 0.95 } });
    expect(out.checkpoint).toBeInstanceOf(Checkpoint);
  });

  it("preserves the resolved API root for relative presigned results", async () => {
    const op = fx.ops.forward!;
    const server = new FakeServer()
      .on("POST", "/team//v1/trainers", json(fx.trainer, 202))
      .on("POST", `/team/${T}/forward`, json({ ...op, seq: 1, status: "done", result: null, result_url: "result?sig=x" }, 202))
      .on("GET", "/team//result", json(op.result));
    const { grad } = makeGrad(server, { baseURL: "https://example.test/team//v1" });
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const out = await trainer.forward([{ tokens: [5, 6, 7] }]).result();
    expect(out.logprobs[0]).toEqual(new Float32Array([0, -1.5, -0.25]));
    const get = server.callsTo("GET", "/team//result")[0]!;
    expect(get.url.search).toBe("?sig=x");
    expect(get.headers.has("authorization")).toBe(false);
  });

  it("decodes presigned result_url JSON even with Content-Type: application/octet-stream or missing Content-Type", async () => {
    for (const headers of [{ "content-type": "application/octet-stream" }, {} as Record<string, string>]) {
      const { server, grad } = setup();
      const op = fx.ops.forward!;
      const large = { ...op, seq: 1, result_url: "http://bucket.test/ws/trainers/ops/1.json?X-Amz-Signature=abc" };
      server.on("POST", `${T}/forward`, () => json({ ...large, status: "queued", result: null, result_url: null }, 202));
      server.on("GET", `${T}/ops`, () => json({ data: [{ ...large, status: "done", result: null }], next_cursor: null }));
      server.on("GET", "/ws/trainers/ops/1.json", (call) => {
        expect(call.headers.get("authorization")).toBeNull();
        return new Response(JSON.stringify(op.result), { status: 200, headers });
      });
      const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
      const out = await trainer.forward([{ tokens: [5, 6, 7] }]).result();
      expect(out.logprobs[0]).toEqual(new Float32Array([0, -1.5, -0.25]));
    }
  });

  it("sampleStream throws TrainerOpError on SSE error, settles future on done, and reconnects with Last-Event-ID", async () => {
    const i32 = (vals: number[]) => ({
      dtype: "int32",
      b64: Buffer.from(new Int32Array(vals).buffer).toString("base64"),
    });
    const f32 = (vals: number[]) => ({
      dtype: "float32",
      b64: Buffer.from(new Float32Array(vals).buffer).toString("base64"),
    });

    // 1. SSE error event throws TrainerOpError and rejects stream.result()
    {
      const opId = "op_err_stream";
      const client = new Grad({
        apiKey: "test",
        baseURL: "http://127.0.0.1:9999",
        sleep: async () => undefined,
        fetch: async (input, init) => {
          const url = new URL(String(input));
          if (init?.method === "POST" && url.pathname === "/v1/trainers") return json(fx.trainer, 202);
          if (init?.method === "POST" && url.pathname === `${T}/sample`) {
            return json({ id: opId, trainer_id: fx.trainer.id, seq: 1, type: "sample", status: "queued", result_url: null, error: null }, 202);
          }
          if (url.pathname === `${T}/ops/${opId}/stream`) {
            const sse = [
              "id: 1",
              "event: delta",
              `data: ${JSON.stringify({ index: 0, delta_tokens: [10], delta_text: "Hi", delta_logprobs: [-0.1] })}`,
              "",
              "event: error",
              `data: ${JSON.stringify({ code: "oom", message: "out of GPU memory" })}`,
              "",
              "",
            ].join("\n");
            return new Response(sse, { status: 200, headers: { "content-type": "text/event-stream" } });
          }
          if (url.pathname === `${T}/ops`) return json({ data: [], next_cursor: null });
          throw new Error(`Unexpected ${init?.method} ${url.pathname}`);
        },
      });
      const trainer = await client.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
      const stream = trainer.sampleStream([1, 2], { maxTokens: 8 });
      const got: string[] = [];
      let caught: unknown;
      try {
        for await (const d of stream) got.push(d.text);
      } catch (err) {
        caught = err;
      }
      expect(got).toEqual(["Hi"]);
      expect(caught).toBeInstanceOf(TrainerOpError);
      expect((caught as TrainerOpError).code).toBe("oom");
      await expect(stream.result()).rejects.toBeInstanceOf(TrainerOpError);
    }

    // 2. Reconnects with Last-Event-ID on drop and settles future on done without needing /ops poll
    {
      const opId = "op_reconnect_stream";
      const seenLastIds: (string | null)[] = [];
      let streamHits = 0;
      const finalOp = {
        id: opId,
        trainer_id: fx.trainer.id,
        seq: 1,
        type: "sample",
        status: "done",
        result: {
          type: "sample",
          results: [
            {
              prompt_tokens: i32([1, 2]),
              reset: false,
              samples: [
                {
                  tokens: i32([10, 11]),
                  logprobs: f32([-0.1, -0.2]),
                  text: "Hello",
                  finish_reason: "stop",
                  message: { role: "assistant", content: "Hello" },
                  parsed: true,
                },
              ],
            },
          ],
        },
        result_url: null,
        error: null,
      };
      const client = new Grad({
        apiKey: "test",
        baseURL: "http://127.0.0.1:9999",
        sleep: async () => undefined,
        fetch: async (input, init) => {
          const url = new URL(String(input));
          const headers = new Headers(init?.headers);
          if (init?.method === "POST" && url.pathname === "/v1/trainers") return json(fx.trainer, 202);
          if (init?.method === "POST" && url.pathname === `${T}/sample`) {
            return json({ id: opId, trainer_id: fx.trainer.id, seq: 1, type: "sample", status: "queued", result_url: null, error: null }, 202);
          }
          if (url.pathname === `${T}/ops/${opId}/stream`) {
            seenLastIds.push(headers.get("last-event-id"));
            streamHits += 1;
            if (streamHits === 1) {
              // Drops after first delta without sending done
              const sse = [
                "id: 1",
                "event: delta",
                `data: ${JSON.stringify({ index: 0, delta_tokens: [10], delta_text: "Hel", delta_logprobs: [-0.1] })}`,
                "",
                "",
              ].join("\n");
              return new Response(sse, { status: 200, headers: { "content-type": "text/event-stream" } });
            }
            // Reconnect replays id: 1 (deduped) + id: 2 + done
            const sse = [
              "id: 1",
              "event: delta",
              `data: ${JSON.stringify({ index: 0, delta_tokens: [10], delta_text: "Hel", delta_logprobs: [-0.1] })}`,
              "",
              "id: 2",
              "event: delta",
              `data: ${JSON.stringify({ index: 0, delta_tokens: [11], delta_text: "lo", delta_logprobs: [-0.2], done: true })}`,
              "",
              "event: done",
              `data: ${JSON.stringify(finalOp)}`,
              "",
              "",
            ].join("\n");
            return new Response(sse, { status: 200, headers: { "content-type": "text/event-stream" } });
          }
          if (url.pathname === `${T}/ops`) {
            // Never resolves ops via polling; stream done event must settle future!
            return json({ data: [], next_cursor: null });
          }
          throw new Error(`Unexpected ${init?.method} ${url.pathname}`);
        },
      });
      const trainer = await client.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
      const stream = trainer.sampleStream([1, 2], { maxTokens: 8 });
      const parts: string[] = [];
      for await (const d of stream) parts.push(d.text);
      expect(parts).toEqual(["Hel", "lo"]);
      expect(seenLastIds).toEqual([null, "1"]);
      expect(stream.future.done).toBe(true);
      const out = await stream.result();
      expect(out.samples.map((s) => s.text)).toEqual(["Hello"]);
    }
  });

  it("enforces total deadline on Trainer.close({ timeoutMs }) and supports Symbol.asyncDispose", async () => {
    let clockMs = 1_000;
    const server = new FakeServer()
      .on("POST", "/v1/trainers", () => json(fx.trainer, 202))
      .on("POST", `${T}/close`, () => json({ ...fx.trainer, status: "closing" }))
      .on("GET", T, () => json({ ...fx.trainer, status: "closing" }));
    const grad = new Grad({
      apiKey: "test",
      baseURL: "http://127.0.0.1:9999",
      fetch: server.fetch,
      now: () => clockMs,
      sleep: async (ms) => {
        clockMs += ms;
      },
    });
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    await expect(trainer.close({ timeoutMs: 2_500 })).rejects.toBeInstanceOf(WaitTimeoutError);

    // await using trainer = ... invokes [Symbol.asyncDispose]() and closes trainer
    let closedCalled = false;
    const server2 = new FakeServer()
      .on("POST", "/v1/trainers", () => json(fx.trainer, 202))
      .on("POST", `${T}/close`, () => {
        closedCalled = true;
        return json({ ...fx.trainer, status: "closed" });
      });
    const grad2 = new Grad({ apiKey: "test", baseURL: "http://127.0.0.1:9999", fetch: server2.fetch });
    {
      await using disposable = await grad2.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
      expect(disposable.id).toBe(fx.trainer.id);
    }
    expect(closedCalled).toBe(true);
  });

  it("returns bound Checkpoint from saveState, accepts Checkpoint/Artifact in SampleOptions.weights, and exposes SampleOutput.samples", async () => {
    const { fake, server, grad } = setup();
    server.on("PATCH", "/v1/checkpoints/ckpt_bound", () =>
      json({
        id: "ckpt_bound",
        workspace_id: "ws_1",
        run_id: null,
        trainer_id: fx.trainer.id,
        attempt: 0,
        step: 2,
        eval_score: null,
        format: "peft_lora",
        sha256: "0".repeat(64),
        size_bytes: 10,
        metadata: { best: true },
        best: false,
        final: false,
        expires_at: null,
        created_at: "2026-11-30T00:00:00Z",
      }),
    );
    server.on("POST", "/v1/checkpoints/ckpt_bound/promote", () => json(wire("artifact.json"), 201));
    server.on("POST", `${T}/save_state`, () => {
      fake.nextSeq = 2;
      return json(
        {
          id: "op_000000000000000000000001",
          trainer_id: fx.trainer.id,
          lane: "train",
          seq: 1,
          type: "save_state",
          status: "done",
          result_url: null,
          error: null,
          result: { type: "save_state", checkpoint: { id: "ckpt_bound", step: 2 } },
        },
        202,
      );
    });

    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const saved = await trainer.saveState();
    expect(saved.checkpoint).toBeInstanceOf(Checkpoint);
    await saved.checkpoint.update({ ttlS: null, metadata: { best: true } });
    expect(saved.checkpoint.metadata).toEqual({ best: true });
    const promoted = await saved.checkpoint.promote({ name: "promoted-lora" });
    expect(promoted).toBeInstanceOf(Artifact);

    const sampleOut1 = await trainer.sample([[5, 6]], { maxTokens: 4, weights: saved.checkpoint }).result();
    expect(server.lastBody<{ weights?: string }>("POST", `${T}/sample`).weights).toBe("checkpoint:ckpt_bound");
    expect(sampleOut1.samples).toHaveLength(1);
    expect(sampleOut1.samples[0]?.tokens).toEqual(new Int32Array([7, 8, 9]));

    await trainer.sample([[5, 6]], { maxTokens: 4, weights: promoted }).result();
    expect(server.lastBody<{ weights?: string }>("POST", `${T}/sample`).weights).toBe(`artifact:${promoted.id}`);

    await trainer.sample([[5, 6]], { maxTokens: 4, weights: saved }).result();
    expect(server.lastBody<{ weights?: string }>("POST", `${T}/sample`).weights).toBe("checkpoint:ckpt_bound");
  });

  it("assigns SampledAssistantMessage to ChatMessage, encodes reasoningContent, and aligns SamplingClient.forward weights", async () => {
    // 1. SampledAssistantMessage is assignable to ChatMessage under strict TS with zero cast.
    const messages: ChatMessage[] = [{ role: "user", content: "hi" }];
    const sampled: SampledAssistantMessage = {
      role: "assistant",
      content: "hello",
      reasoningContent: "step by step",
      toolCalls: [{ id: "tc_1", type: "function", function: { name: "lookup", arguments: "{}" } }],
    };
    messages.push(sampled);
    expect(messages).toHaveLength(2);

    // 2. CODEC["ChatMessage"] round-trips reasoningContent <-> reasoning_content.
    const encoded = convertKeys(CODEC, "ChatMessage", sampled, "encode") as Record<string, unknown>;
    expect(encoded.reasoning_content).toBe("step by step");
    expect(encoded.reasoningContent).toBeUndefined();
    const decoded = convertKeys(CODEC, "ChatMessage", encoded, "decode") as ChatMessage;
    expect(decoded.reasoningContent).toBe("step by step");

    // 3. SamplingClient.forward accepts SampleWeights (Artifact / Checkpoint / string).
    const server = new FakeServer();
    new FakeTrainer(server);
    const { grad } = makeGrad(server);
    const sampler = await grad.trainers.openSampler({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    await sampler.forward([{ tokens: [1, 2, 3], weights: [0, 1, 1] }], { weights: "checkpoint:ckpt_fwd" }).result();
    expect(server.lastBody<{ weights?: string }>("POST", `${T}/forward`).weights).toBe("checkpoint:ckpt_fwd");
    await sampler.forward([{ tokens: [1, 2, 3], weights: [0, 1, 1] }], { weights: { artifact: { id: "my-rl@1" } } as unknown as import("../src/resources/trainers.js").ExportOutput }).result();
    expect(server.lastBody<{ weights?: string }>("POST", `${T}/forward`).weights).toBe("artifact:my-rl@1");
  });
});
