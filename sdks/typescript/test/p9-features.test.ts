import { describe, expect, it } from "vitest";

import {
  GradUsageError,
  SamplingClient,
  Scorer,
  float32Tensor,
  int32Tensor,
  losses,
  validators,
} from "../src/index.js";
import { FakeServer, json, makeGrad } from "./helpers.js";

describe("Phase 9 Wave 1B TypeScript SDK features", () => {
  it("supports mathEquivalence and ifeval validators", () => {
    const mathItem = new Scorer("math", { fn: validators.mathEquivalence(), weight: 2 }).toWire();
    expect(mathItem).toEqual({
      name: "math",
      kind: "validator",
      validator: "math_equivalence",
      weight: 2,
    });
    expect(new Scorer("fenced", { fn: validators.jsonFenced() }).toWire()).toEqual({
      name: "fenced",
      kind: "validator",
      validator: "json_fenced",
    });
    const ifItem = new Scorer("follow", { fn: validators.ifeval() }).toWire();
    expect(ifItem).toEqual({
      name: "follow",
      kind: "validator",
      validator: "ifeval",
    });
  });

  it("supports losses.stableReinforce and entropy/clipFraction diagnostics", async () => {
    const server = new FakeServer();
    const trBody = {
      id: "trn_sr",
      name: "sr",
      model: "qwen/qwen3-8b",
      mode: "train",
      adapter: { kind: "lora", rank: 32, alpha: 32 },
      status: "ready",
      step: 0,
      next_seq: 1,
      pending_ops: 0,
      closing: false,
      max_cost_usd: 1,
      reserved_cost_usd: 0,
      price_per_million_tokens: 1,
      idle_timeout_s: 300,
      max_seq_len: 4096,
      console_url: "https://console.test/trainers/trn_sr",
    };
    server.on("POST", "/v1/trainers", () => json(trBody, 202));
    server.on("POST", "/v1/trainers/trn_sr/forward_backward", () =>
      json(
        {
          id: "op_1",
          seq: 1,
          type: "forward_backward",
          status: "done",
          result: {
            type: "forward_backward",
            loss: -0.25,
            loss_sum: -0.75,
            weight_sum: 3,
            metrics: {
              tokens: 4,
              trained_tokens: 3,
              token_accuracy: 0.8,
              entropy: 1.12,
              clip_fraction: 0.15,
            },
          },
        },
        202,
      ),
    );
    const { grad } = makeGrad(server);
    const trainer = await grad.trainers.create({ model: "qwen/qwen3-8b", maxCostUsd: 1 });
    expect(trainer.mode).toBe("train");
    expect(trainer.consoleUrl).toBe("https://console.test/trainers/trn_sr");

    const out = await trainer.forwardBackward(
      [
        {
          tokens: [1, 2, 3, 4],
          weights: [0, 1, 1, 1],
          samplingLogprobs: [0, -1, -1, -1],
          advantages: [0, 0.5, 0.5, 0.5],
        },
      ],
      losses.stableReinforce({ clipLow: 0.15, clipHigh: 0.3, klCoef: 0.04, scale: 0.5 }),
    );
    expect(out.metrics.entropy).toBe(1.12);
    expect(out.metrics.clipFraction).toBe(0.15);

    const fbBody = JSON.parse(
      server.calls.find((c) => c.url.pathname.endsWith("/forward_backward"))?.body ?? "{}",
    ) as Record<string, unknown>;
    expect(fbBody.loss).toEqual({
      type: "stable_reinforce",
      clip_low: 0.15,
      clip_high: 0.3,
      kl_coef: 0.04,
      scale: 0.5,
    });
    expect(fbBody.temperature).toBe(1);

    // Invalid klCoef on non-stable_reinforce loss fails cleanly
    await expect(
      trainer.forwardBackward(
        [{ tokens: [1, 2], weights: [0, 1] }],
        { kind: "ppo", klCoef: 0.1 } as unknown as Parameters<typeof trainer.forwardBackward>[1],
      ),
    ).rejects.toBeInstanceOf(GradUsageError);
  });

  it("supports openSampler, SamplingClient, mode=sample, and asyncDispose", async () => {
    const server = new FakeServer();
    const trBody = {
      id: "trn_smp",
      name: "qwen3-32b-sampler",
      model: "qwen/qwen3-32b",
      mode: "sample",
      adapter: { kind: "lora", rank: 32, alpha: 32 },
      status: "ready",
      step: 0,
      next_seq: 1,
      pending_ops: 0,
      closing: false,
      max_cost_usd: 2,
      reserved_cost_usd: 0,
      price_per_million_tokens: 1,
      idle_timeout_s: 300,
      max_seq_len: 4096,
      usage: { tokens: 10, prompt_tokens: 4, sampled_tokens: 6, cost_usd: 1e-5 },
      console_url: "https://console.test/trainers/trn_smp",
    };
    const tok = int32Tensor([1, 2, 3]);
    const lp = float32Tensor([0, -0.5, -0.4]);
    server.on("POST", "/v1/trainers", () => json(trBody, 202));
    server.on("GET", "/v1/trainers/trn_smp", () => json(trBody, 200));
    server.on("POST", "/v1/trainers/trn_smp/sample", () =>
      json(
        {
          id: "op_1",
          seq: 1,
          type: "sample",
          status: "done",
          result: {
            type: "sample",
            results: [
              {
                prompt_tokens: tok,
                reset: false,
                samples: [{ tokens: tok, logprobs: lp, text: "hi", finish_reason: "stop" }],
              },
            ],
          },
        },
        202,
      ),
    );
    server.on("POST", "/v1/trainers/trn_smp/forward", () =>
      json({ id: "op_2", seq: 2, type: "forward", status: "done", result: { type: "forward", logprobs: [lp] } }, 202),
    );
    server.on("POST", "/v1/trainers/trn_smp/render", () =>
      json(
        {
          id: "op_3",
          seq: 3,
          type: "render",
          status: "done",
          result: { type: "render", data: [{ tokens: tok, weights: lp, truncated: false }] },
        },
        202,
      ),
    );
    server.on("POST", "/v1/trainers/trn_smp/snapshot", () =>
      json(
        {
          id: "op_4",
          seq: 4,
          type: "snapshot",
          status: "done",
          result: { type: "snapshot", snapshot: { seq: 4, step: 0, status: "live" } },
        },
        202,
      ),
    );
    server.on("GET", "/v1/trainers/trn_smp/snapshots", () =>
      json({ data: [{ seq: 4, step: 0, status: "live" }] }, 200),
    );
    server.on("POST", "/v1/trainers/trn_smp/close", () => json({ ...trBody, status: "closed" }, 200));

    const { grad } = makeGrad(server);
    await expect(
      grad.trainers.create({ model: "qwen/qwen3-8b", maxCostUsd: 1, mode: "bad" as "train" }),
    ).rejects.toBeInstanceOf(GradUsageError);

    const sampler = await grad.openSampler({ model: "qwen/qwen3-32b", maxCostUsd: 2 });
    expect(sampler).toBeInstanceOf(SamplingClient);
    expect(sampler.id).toBe("trn_smp");
    expect(sampler.model).toBe("qwen/qwen3-32b");
    expect(sampler.mode).toBe("sample");
    expect(sampler.status).toBe("ready");
    expect(sampler.consoleUrl).toBe("https://console.test/trainers/trn_smp");
    expect(sampler.usage).toEqual({ tokens: 10, promptTokens: 4, sampledTokens: 6, costUsd: 1e-5 });

    await sampler.refresh();
    const s = await sampler.sample([1, 2, 3], { maxTokens: 4 });
    expect(s.results[0]?.samples[0]?.text).toBe("hi");
    const f = await sampler.forward([{ tokens: [1, 2, 3] }]);
    expect(f.logprobs).toHaveLength(1);
    const r = await sampler.render([{ messages: [{ role: "user", content: "hi" }] }]);
    expect(r.data).toHaveLength(1);
    const snap = sampler.snapshot();
    expect(await snap.step()).toBe(0);
    expect(await sampler.snapshots()).toHaveLength(1);
    await sampler[Symbol.asyncDispose]();

    // Open sampler from checkpoint
    const fromCkpt = await grad.openSampler({ checkpoint: "ckpt_1", maxCostUsd: 1 });
    expect(fromCkpt.mode).toBe("sample");
    const lastCreate = JSON.parse(
      server.calls.filter((c) => c.url.pathname === "/v1/trainers").at(-1)?.body ?? "{}",
    ) as Record<string, unknown>;
    expect(lastCreate.from_checkpoint).toBe("ckpt_1");
    expect(lastCreate.mode).toBe("sample");
  });

  it("supports checkpoints.update, consoleUrl, and usage sampledTokens", async () => {
    const server = new FakeServer();
    server.on("PATCH", "/v1/checkpoints/ckpt_1", () =>
      json({
        id: "ckpt_1",
        run_id: "run_1",
        step: 10,
        expires_at: null,
        metadata: { stage: "kept" },
        console_url: "https://console.test/artifacts?checkpoint=ckpt_1",
      }),
    );
    server.on("GET", "/v1/usage/summary", () =>
      json({
        from: "2026-11-01T00:00:00Z",
        to: "2026-12-01T00:00:00Z",
        cost_usd: 0.001,
        tokens: 18,
        sampled_tokens: 10,
        records: 1,
        by_kind: [],
        top_runs: [],
        top_evals: [],
      }),
    );

    const { grad } = makeGrad(server);
    await expect(grad.checkpoints.update("ckpt_1", {})).rejects.toBeInstanceOf(GradUsageError);

    const updated = await grad.checkpoints.update("ckpt_1", { ttlS: null, metadata: { stage: "kept" } });
    expect(updated.expiresAt).toBeNull();
    expect(updated.metadata).toEqual({ stage: "kept" });
    expect(updated.consoleUrl).toBe("https://console.test/artifacts?checkpoint=ckpt_1");
    expect(JSON.parse(server.calls[0]?.body ?? "{}")).toEqual({ ttl_s: null, metadata: { stage: "kept" } });

    const sum = await grad.usage.summary();
    expect(sum.sampledTokens).toBe(10);
  });
});
