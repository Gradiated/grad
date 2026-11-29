import { describe, expect, it } from "vitest";

import { ConflictError, Datum, decodeTensor, float32Tensor, int32Tensor, losses, optim, TrainerOpError, ValidationError } from "../src/index.js";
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

  constructor(readonly server: FakeServer) {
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

  it("a 409 seq_conflict (a second client) is that future's error", async () => {
    const { fake, grad } = setup();
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    fake.nextSeq = 4;
    const fb = trainer.forwardBackward([{ tokens: [1, 2] }]);
    const error = await fb.result().catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ConflictError);
    expect((error as ConflictError).code).toBe("seq_conflict");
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
