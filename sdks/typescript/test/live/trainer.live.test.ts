// Live: a Trainer driven through a real grad-server and the torch trainer worker on the tiny
// CPU Qwen3 (tests/harness/stack.ts --worker torch; needs GRAD_TRAINER_PYTHON).
import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { Datum, Grad, losses, optim, TrainerOpError } from "../../src/index.js";
import { liveSkipReason, Stack } from "./stack.js";

const skip = liveSkipReason("torch");
if (skip) console.warn(`skipping trainer live tests: ${skip}`);

const chats = [0, 1, 2, 3].map((i) => ({
  messages: [
    { role: "user" as const, content: `What is ${i} plus ${i}?` },
    { role: "assistant" as const, content: `It is ${2 * i}.` },
  ],
}));

describe.skipIf(skip !== undefined)("live: trainer on the torch worker", () => {
  let stack: Stack;
  let grad: Grad;

  beforeAll(async () => {
    stack = await Stack.start({ worker: "torch", timeoutMs: 600_000 });
    grad = new Grad({ apiKey: stack.apiKey, baseURL: stack.baseURL });
  });

  afterAll(async () => {
    await stack?.stop();
  });

  it("forward_backward -> optim_step -> sample -> train the sample -> save_state -> export -> close", async () => {
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 1, adapter: { kind: "lora", rank: 8, alpha: 16 } });
    try {
      expect(trainer.nextSeq).toBe(1);
      // Everything below is queued before the worker has even loaded the model.
      const rendered = trainer.render(chats.slice(0, 1));
      const fb = trainer.forwardBackward(chats);
      const step = trainer.optimStep(optim.adamW({ lr: 1e-3 }));
      const sampled = trainer.sample([{ messages: chats[0]?.messages.slice(0, 1) ?? [] }], { maxTokens: 4, numSamples: 2, seed: 1 });

      const r = (await rendered.result()).data[0];
      expect(r?.tokens.length).toBe(r?.weights.length);
      expect(r?.weights[0]).toBe(0);
      expect([...(r?.weights ?? [])].some((w) => w === 1)).toBe(true);

      const loss = await fb.result();
      expect(Number.isFinite(loss.loss)).toBe(true);
      expect(loss.loss).toBeGreaterThan(0);
      expect(loss.metrics.trainedTokens).toBeGreaterThan(0);
      const stepped = await step.result();
      expect(stepped.step).toBe(1);
      expect(stepped.skipped).toBe(false);

      const result = (await sampled.result()).results[0];
      expect(result?.samples).toHaveLength(2);
      const sample = result?.samples[0];
      expect(sample?.tokens.length).toBeGreaterThan(0);
      expect(sample?.tokens.length).toBeLessThanOrEqual(4);
      expect(sample?.logprobs.length).toBe(sample?.tokens.length);

      // The sample trains exactly as generated, and the forward pass scores it like the sampler did.
      const datum = Datum.fromSample(result ?? { promptTokens: [] }, sample ?? { tokens: [] });
      const scored = trainer.forward([datum]);
      const trained = trainer.forwardBackward([datum], losses.crossEntropy());
      const logprobs = (await scored.result()).logprobs[0] ?? new Float32Array();
      expect(logprobs.length).toBe(datum.tokens.length);
      expect(logprobs[0]).toBe(0);
      expect((await trained.result()).weightSum).toBe(sample?.tokens.length);

      // Phase 2: snapshot + sample lane + PPO loss at temperature=0.7.
      const snap = trainer.snapshot();
      try {
        const laneOut = await snap.sample([{ messages: chats[0]?.messages.slice(0, 1) ?? [] }], { maxTokens: 4, temperature: 0.7, seed: 2 });
        const row = laneOut.results[0];
        const sp = row?.samples[0];
        expect(sp?.tokens.length).toBeGreaterThan(0);
        const pLen = row?.promptTokens.length ?? 0;
        const tLen = pLen + (sp?.tokens.length ?? 0);
        const w = new Float32Array(tLen);
        const slp = new Float32Array(tLen);
        const adv = new Float32Array(tLen);
        for (let i = 0; i < (sp?.tokens.length ?? 0); i++) {
          w[pLen + i] = 1;
          slp[pLen + i] = sp?.logprobs[i] ?? 0;
          adv[pLen + i] = 1;
        }
        const ppo = await trainer.forwardBackward(
          [{ tokens: [...(row?.promptTokens ?? []), ...(sp?.tokens ?? [])], weights: w, samplingLogprobs: slp, advantages: adv }],
          losses.ppo({ clipLow: 0.2, clipHigh: 0.28 }),
          { temperature: 0.7 },
        );
        expect(Math.abs(ppo.metrics.klSampleTrain ?? 1)).toBeLessThan(1e-4);
      } finally {
        await snap.release();
      }

      // A bad datum fails its own future; the trainer keeps going.
      const bad = trainer.forwardBackward([{ tokens: [1, 2], weights: [1, 1] }]);
      await expect(bad.result()).rejects.toMatchObject({ code: "invalid_datum" });

      const saved = await trainer.saveState({ name: "ts-live" }).result();
      expect(saved.checkpoint.id).toBeTruthy();
      expect(saved.checkpoint.step).toBe(1);
      const exported = await trainer.export({ name: "ts-live-lora" }).result();
      expect(exported.artifact.format).toBe("peft_lora");
      expect(exported.artifact.name).toBe("ts-live-lora");
      await trainer.refresh();
      expect(trainer.step).toBe(1);
      expect(trainer.usage.tokens).toBeGreaterThan(0);
    } finally {
      await trainer.close();
    }
    expect(["closed", "ready", "loading", "queued", "parked"]).toContain(trainer.status);
    // A closed trainer refuses new ops.
    const late = await trainer.optimStep(optim.adamW({ lr: 1e-3 })).result().catch((e: unknown) => e);
    expect((late as { code?: string }).code).toBe("trainer_closed");
    expect(late).not.toBeInstanceOf(TrainerOpError);
  });
});
