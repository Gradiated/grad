import { describe, expect, it } from "vitest";

import {
  GradUsageError,
  decodeTensor,
  losses,
  optim,
  type StepResult,
} from "../src/index.js";
import { FakeServer, json, makeGrad } from "./helpers.js";

const makeTrainerBody = (id = "trn_new") => ({
  id,
  name: id,
  model: "qwen/qwen3-8b",
  mode: "train",
  adapter: { kind: "lora", rank: 32, alpha: 32 },
  status: "ready",
  step: 0,
  next_seq: 1,
  pending_ops: 0,
  closing: false,
  max_cost_usd: 5,
  reserved_cost_usd: 0,
  price_per_million_tokens: 1,
  idle_timeout_s: 300,
  max_seq_len: 4096,
});

describe("HF column mapping expansion, promoted losses, and trainer.trainStep", () => {
  it("sends expanded HF column mappings and dotted nested paths in datasets.fromHf", async () => {
    const server = new FakeServer();
    server.on("POST", "/v1/datasets", () =>
      json(
        {
          id: "ds_1",
          workspace_id: "ws_1",
          name: "hf-nested",
          version: 0,
          record_count: 0,
          metadata: {},
          created_at: "2026-12-01T00:00:00Z",
          updated_at: "2026-12-01T00:00:00Z",
        },
        201,
      ),
    );
    server.on("POST", "/v1/datasets/hf-nested/imports", () =>
      json(
        {
          id: "imp_1",
          workspace_id: "ws_1",
          dataset: "hf-nested",
          status: "completed",
          source: { kind: "hf", repo: "org/nested" },
          connector: "auto",
          attempt: 1,
          imported_count: 5,
          dropped_count: 0,
          detected_scores: ["label"],
          drop_reasons: [],
          dataset_version: 1,
          error: null,
          created_at: "2026-12-01T00:00:00Z",
          updated_at: "2026-12-01T00:00:00Z",
        },
        202,
      ),
    );
    server.on("GET", "/v1/imports/imp_1", () =>
      json({
        id: "imp_1",
        workspace_id: "ws_1",
        dataset: "hf-nested",
        status: "completed",
        source: { kind: "hf", repo: "org/nested" },
        connector: "auto",
        attempt: 1,
        imported_count: 5,
        dropped_count: 0,
        detected_scores: ["label"],
        drop_reasons: [],
        dataset_version: 1,
        error: null,
        created_at: "2026-12-01T00:00:00Z",
        updated_at: "2026-12-01T00:00:00Z",
      }),
    );
    server.on("GET", "/v1/datasets/hf-nested", () =>
      json({
        id: "ds_1",
        workspace_id: "ws_1",
        name: "hf-nested",
        version: 1,
        record_count: 5,
        metadata: {},
        created_at: "2026-12-01T00:00:00Z",
        updated_at: "2026-12-01T00:00:00Z",
      }),
    );

    const { grad } = makeGrad(server);
    await grad.datasets.fromHf("org/nested", {
      name: "hf-nested",
      prompt: "data.question",
      columns: {
        system: "data.system",
        input: "data.input",
        output: "data.output",
        expectedOutput: "data.gold",
        tools: "meta.tools",
        negatives: "ret.negs",
        scores: "rm.scores",
        label: "rm.label",
        id: "meta.id",
        groupId: "meta.group_id",
        sessionId: "meta.session_id",
      },
    });

    const importCall = server.calls.find((c) => c.url.pathname.endsWith("/imports"));
    const payload = JSON.parse(importCall?.body ?? "{}") as { source: { columns: Record<string, string> } };
    expect(payload.source.columns).toEqual({
      system: "data.system",
      prompt: "data.question",
      input: "data.input",
      output: "data.output",
      expected_output: "data.gold",
      tools: "meta.tools",
      negatives: "ret.negs",
      scores: "rm.scores",
      label: "rm.label",
      id: "meta.id",
      group_id: "meta.group_id",
      session_id: "meta.session_id",
    });
  });

  it("supports simpo, orpo, kto, npo, klAnchor losses and refLogprobs tensor encoding", async () => {
    const server = new FakeServer();
    server.on("POST", "/v1/trainers", () => json(makeTrainerBody("trn_losses"), 202));
    let seq = 0;
    server.on("POST", "/v1/trainers/trn_losses/forward_backward", () => {
      seq += 1;
      return json(
        {
          id: `op_${seq}`,
          seq,
          type: "forward_backward",
          status: "done",
          result: {
            type: "forward_backward",
            loss: 0.4,
            loss_sum: 0.8,
            weight_sum: 2,
            metrics: {
              tokens: 6,
              trained_tokens: 4,
              token_accuracy: 0.75,
              preference_accuracy: 1.0,
              kl_ref: 0.05,
            },
          },
        },
        202,
      );
    });

    const { grad } = makeGrad(server);
    const trainer = await grad.trainers.create({ model: "qwen/qwen3-8b", maxCostUsd: 5 });
    const d = {
      tokens: [1, 2, 3],
      weights: [0, 1, 1],
      refLogprobs: [0, -0.5, -1.0],
      advantages: [0, 1, 1],
    };

    const simpoOut = await trainer.forwardBackward([d, d], losses.simpo({ beta: 2.5, gamma: 0.4, scale: 0.5 }));
    expect(simpoOut.metrics.preferenceAccuracy).toBe(1.0);
    await trainer.forwardBackward([d, d], losses.orpo({ beta: 0.2 }));
    await trainer.forwardBackward([d], losses.kto({ beta: 0.1, desirableWeight: 1.2, undesirableWeight: 0.8 }));
    await trainer.forwardBackward([d], losses.npo({ beta: 0.15 }));
    await trainer.forwardBackward([d], losses.klAnchor({ beta: 0.25, mode: "mse" }));

    const fbBodies = server.calls
      .filter((c) => c.url.pathname.endsWith("/forward_backward"))
      .map((c) => JSON.parse(c.body ?? "{}") as Record<string, unknown>);

    expect(fbBodies[0]?.loss).toEqual({ type: "simpo", beta: 2.5, gamma: 0.4, scale: 0.5 });
    expect(fbBodies[1]?.loss).toEqual({ type: "orpo", beta: 0.2 });
    expect(fbBodies[2]?.loss).toEqual({ type: "kto", beta: 0.1, desirable_weight: 1.2, undesirable_weight: 0.8 });
    expect(fbBodies[3]?.loss).toEqual({ type: "npo", beta: 0.15 });
    expect(fbBodies[4]?.loss).toEqual({ type: "kl_anchor", beta: 0.25, mode: "mse" });

    const firstDatum = (fbBodies[2]?.data as Array<{ ref_logprobs: { dtype: "float32"; b64: string } }>)[0];
    expect(Array.from(decodeTensor(firstDatum!.ref_logprobs))).toEqual([0, -0.5, -1.0]);

    // Invalid option combinations are rejected cleanly
    await expect(
      trainer.forwardBackward([d], { kind: "orpo", gamma: 0.5 } as unknown as Parameters<typeof trainer.forwardBackward>[1]),
    ).rejects.toBeInstanceOf(GradUsageError);
    await expect(
      trainer.forwardBackward([d], { kind: "npo", desirableWeight: 1.0 } as unknown as Parameters<typeof trainer.forwardBackward>[1]),
    ).rejects.toBeInstanceOf(GradUsageError);
    await expect(
      trainer.forwardBackward([d], { kind: "npo", mode: "mse" } as unknown as Parameters<typeof trainer.forwardBackward>[1]),
    ).rejects.toBeInstanceOf(GradUsageError);
  });

  it("pipelines forwardBackward + optimStep and logs metrics in trainer.trainStep", async () => {
    const server = new FakeServer();
    server.on("POST", "/v1/trainers", () => json(makeTrainerBody("trn_step"), 202));
    let stepNum = 0;
    server.on("POST", "/v1/trainers/trn_step/forward_backward", (req) => {
      const body = JSON.parse(req.body ?? "{}") as { seq: number };
      return json(
        {
          id: `op_fb_${body.seq}`,
          seq: body.seq,
          type: "forward_backward",
          status: "done",
          result: {
            type: "forward_backward",
            loss: 1.25,
            loss_sum: 2.5,
            weight_sum: 2,
            metrics: { tokens: 3, trained_tokens: 2, token_accuracy: 0.5 },
          },
        },
        202,
      );
    });
    server.on("POST", "/v1/trainers/trn_step/optim_step", (req) => {
      const body = JSON.parse(req.body ?? "{}") as { seq: number };
      stepNum += 1;
      return json(
        {
          id: `op_opt_${body.seq}`,
          seq: body.seq,
          type: "optim_step",
          status: "done",
          result: {
            type: "optim_step",
            step: stepNum,
            grad_norm: 0.35,
            skipped: false,
            lr: 1e-4,
          },
        },
        202,
      );
    });
    const logged: Array<Record<string, unknown>> = [];
    server.on("POST", "/v1/trainers/trn_step/metrics", (req) => {
      const body = JSON.parse(req.body ?? "{}") as Record<string, unknown>;
      logged.push(body);
      return json({ ...body, timestamp: "2026-12-01T00:00:00Z" }, 201);
    });

    const { grad } = makeGrad(server);
    const trainer = await grad.trainers.create({ model: "qwen/qwen3-8b", maxCostUsd: 5 });
    const data = [{ tokens: [1, 2, 3], weights: [0, 1, 1] }];

    const res: StepResult = await trainer.trainStep(data, {
      loss: losses.crossEntropy(),
      optim: optim.adamW({ lr: 1e-4 }),
      metrics: { reward: 0.8 },
    });
    expect(res.step).toBe(1);
    expect(trainer.step).toBe(1);
    expect(res.loss).toBe(1.25);
    expect(res.gradNorm).toBe(0.35);
    expect(res.metrics.trainedTokens).toBe(2);
    expect(res.forwardBackward.loss).toBe(1.25);
    expect(res.optimStep.step).toBe(1);
    expect(logged).toEqual([{ step: 1, metrics: { loss: 1.25, reward: 0.8 } }]);

    const res2 = await trainer.trainStep(data, {
      optim: optim.adamW({ lr: 1e-4 }),
      log: false,
    });
    expect(res2.step).toBe(2);
    expect(logged).toHaveLength(1);

    // Direct metrics-first logMetrics defaults step to trainer.step and accepts explicit step override.
    await trainer.logMetrics({ eval_acc: 0.9 });
    await trainer.logMetrics({ eval_acc: 0.95 }, { step: 5 });
    expect(logged).toEqual([
      { step: 1, metrics: { loss: 1.25, reward: 0.8 } },
      { step: 2, metrics: { eval_acc: 0.9 } },
      { step: 5, metrics: { eval_acc: 0.95 } },
    ]);

    // Best-effort telemetry: a failing /metrics POST never fails a completed step
    server.on("POST", "/v1/trainers/trn_step/metrics", () => json({ detail: "down" }, 503));
    const res3 = await trainer.trainStep(data, {
      optim: optim.adamW({ lr: 1e-4 }),
    });
    expect(res3.step).toBe(3);
  });
});
