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
});
