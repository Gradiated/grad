import { afterEach, describe, expect, it } from "vitest";

import { makeTestApp, type TestApp } from "./fixtures/app.js";
import { FakeWorker, type ClaimedJob } from "./fixtures/worker.js";

const tensor = (values: number[], dtype: "int32" | "float32") => ({
  dtype,
  b64: Buffer.from(
    (dtype === "int32" ? new Int32Array(values) : new Float32Array(values))
      .buffer,
  ).toString("base64"),
});

const weightedDatum = (n: number, extra: Record<string, unknown> = {}) => ({
  tokens: tensor(
    Array.from({ length: n }, (_, i) => i + 1),
    "int32",
  ),
  weights: tensor(
    Array.from({ length: n }, (_, i) => (i === 0 ? 0 : 1)),
    "float32",
  ),
  ...extra,
});

const refDatum = (n: number, extra: Record<string, unknown> = {}) =>
  weightedDatum(n, {
    ref_logprobs: tensor(
      Array.from({ length: n }, (_, i) => (i === 0 ? 0 : -1.1)),
      "float32",
    ),
    ...extra,
  });

describe("HF column mapping expansion and promoted server-side losses", () => {
  let t: TestApp | null = null;

  afterEach(async () => {
    if (t) {
      await t.close();
      t = null;
    }
  });

  it("accepts all expanded HF column mappings and dotted nested paths, and rejects unsafe paths", async () => {
    t = await makeTestApp({ settings: { maxAttempts: 3 } });

    const createDs = await t.json("/v1/datasets", {
      method: "POST",
      body: { name: "hf-expanded-cols" },
    });
    expect(createDs.status).toBe(201);

    const ok = await t.json<{ id: string; source: Record<string, unknown> }>(
      "/v1/datasets/hf-expanded-cols/imports",
      {
        method: "POST",
        body: {
          source: {
            kind: "hf",
            repo: "org/custom-dataset",
            split: "train",
            columns: {
              messages: "data.messages",
              system: "data.system",
              prompt: "data.question",
              completion: "data.completion",
              input: "data.input",
              output: "data.output",
              chosen: "prefs.chosen",
              rejected: "prefs.rejected",
              answer: "eval.answer",
              expected_output: "eval.expected",
              tools: "meta.tools",
              query: "ret.query",
              positive: "ret.pos",
              negatives: "ret.negs",
              scores: "rm.scores",
              label: "rm.label",
              id: "meta.id",
              group_id: "meta.group_id",
              session_id: "meta.session_id",
            },
            metadata_columns: {
              src: "meta.source",
            },
          },
        },
      },
    );
    expect(ok.status).toBe(202);
    expect((ok.body.source.columns as Record<string, string>).prompt).toBe(
      "data.question",
    );
    expect(
      (ok.body.source.metadata_columns as Record<string, string>).src,
    ).toBe("meta.source");

    const badPaths = [
      "a..b",
      ".leading",
      "trailing.",
      "a. .b",
      "bad\x00col",
      "line\nbreak",
    ];
    for (const bad of badPaths) {
      const res = await t.json("/v1/datasets/hf-expanded-cols/imports", {
        method: "POST",
        body: {
          source: {
            kind: "hf",
            repo: "org/custom-dataset",
            columns: { prompt: bad },
          },
        },
      });
      expect(res.status, `expected 422 for ${JSON.stringify(bad)}`).toBe(422);
    }
  });

  it("validates and executes simpo, orpo, kto, npo, and kl_anchor losses with ref_logprobs and diagnostics", async () => {
    t = await makeTestApp({ settings: { maxAttempts: 3 } });
    const worker = new FakeWorker(t);

    const created = await t.json<{ id: string }>("/v1/trainers", {
      method: "POST",
      body: { model: "test/tiny-qwen3", max_cost_usd: 5 },
    });
    expect(created.status).toBe(202);
    const tid = created.body.id;

    // SimPO & ORPO reject odd/empty datum lists
    const oddSimpo = await t.json<{ code: string }>(
      `/v1/trainers/${tid}/forward_backward`,
      {
        method: "POST",
        body: {
          seq: 1,
          data: [weightedDatum(4)],
          loss: { type: "simpo", beta: 2.0, gamma: 0.5 },
        },
      },
    );
    expect([oddSimpo.status, oddSimpo.body.code]).toEqual([
      422,
      "invalid_datum",
    ]);

    const oddOrpo = await t.json<{ code: string }>(
      `/v1/trainers/${tid}/forward_backward`,
      {
        method: "POST",
        body: {
          seq: 1,
          data: [weightedDatum(4)],
          loss: { type: "orpo", beta: 0.1 },
        },
      },
    );
    expect([oddOrpo.status, oddOrpo.body.code]).toEqual([422, "invalid_datum"]);

    // KTO, NPO, KLAnchor require ref_logprobs (and KTO requires advantages)
    const missingRef = await t.json<{ code: string }>(
      `/v1/trainers/${tid}/forward_backward`,
      {
        method: "POST",
        body: {
          seq: 1,
          data: [weightedDatum(4)],
          loss: { type: "npo", beta: 0.1 },
        },
      },
    );
    expect([missingRef.status, missingRef.body.code]).toEqual([
      422,
      "invalid_datum",
    ]);

    const missingKtoAdv = await t.json<{ code: string }>(
      `/v1/trainers/${tid}/forward_backward`,
      {
        method: "POST",
        body: {
          seq: 1,
          data: [refDatum(4)],
          loss: { type: "kto", beta: 0.1 },
        },
      },
    );
    expect([missingKtoAdv.status, missingKtoAdv.body.code]).toEqual([
      422,
      "invalid_datum",
    ]);

    // SimPO accepts paired chat datums too
    const simpoChat = await t.json<{ id: string }>(
      `/v1/trainers/${tid}/forward_backward`,
      {
        method: "POST",
        body: {
          seq: 1,
          data: [
            {
              messages: [
                { role: "user", content: "hi" },
                { role: "assistant", content: "good" },
              ],
            },
            {
              messages: [
                { role: "user", content: "hi" },
                { role: "assistant", content: "bad" },
              ],
            },
          ],
          loss: { type: "simpo", beta: 2.0, gamma: 0.5 },
        },
      },
    );
    expect(simpoChat.status).toBe(202);

    // ORPO paired token datums
    const orpoOp = await t.json<{ id: string }>(
      `/v1/trainers/${tid}/forward_backward`,
      {
        method: "POST",
        body: {
          seq: 2,
          data: [weightedDatum(4), weightedDatum(4)],
          loss: { type: "orpo", beta: 0.1 },
        },
      },
    );
    expect(orpoOp.status).toBe(202);

    // KTO with ref_logprobs + advantages
    const ktoOp = await t.json<{ id: string }>(
      `/v1/trainers/${tid}/forward_backward`,
      {
        method: "POST",
        body: {
          seq: 3,
          data: [
            refDatum(4, { advantages: tensor([0, 1, 1, 1], "float32") }),
            refDatum(4, { advantages: tensor([0, -1, -1, -1], "float32") }),
          ],
          loss: {
            type: "kto",
            beta: 0.1,
            desirable_weight: 1.2,
            undesirable_weight: 0.8,
          },
        },
      },
    );
    expect(ktoOp.status).toBe(202);

    // NPO with ref_logprobs
    const npoOp = await t.json<{ id: string }>(
      `/v1/trainers/${tid}/forward_backward`,
      {
        method: "POST",
        body: {
          seq: 4,
          data: [refDatum(4)],
          loss: { type: "npo", beta: 0.2 },
        },
      },
    );
    expect(npoOp.status).toBe(202);

    // KLAnchor k3 & mse
    const klK3 = await t.json<{ id: string }>(
      `/v1/trainers/${tid}/forward_backward`,
      {
        method: "POST",
        body: {
          seq: 5,
          data: [refDatum(4)],
          loss: { type: "kl_anchor", beta: 0.1, mode: "k3" },
        },
      },
    );
    expect(klK3.status).toBe(202);

    const klMse = await t.json<{ id: string }>(
      `/v1/trainers/${tid}/forward_backward`,
      {
        method: "POST",
        body: {
          seq: 6,
          data: [refDatum(4)],
          loss: { type: "kl_anchor", beta: 0.25, mode: "mse" },
        },
      },
    );
    expect(klMse.status).toBe(202);

    // Worker reports diagnostics on seq 1 and API surfaces them
    const job = (await worker.claim({ kinds: ["trainer"] })) as ClaimedJob;
    await worker.call(`/v1/trainer-jobs/${job.id}/ready`, {
      ...worker.ref(job),
      tokenizer_repo: null,
      tokenizer_revision: null,
      template_revision: "qwen3@3",
      stop_token_ids: [151645],
    });
    await worker.call(`/v1/trainer-jobs/${job.id}/ops/next`, {
      ...worker.ref(job),
      after_seq: 0,
      wait_s: 0,
    });
    await worker.call(`/v1/trainer-jobs/${job.id}/ops/1/result`, {
      ...worker.ref(job),
      status: "done",
      tokens: 8,
      step: 0,
      result: {
        loss: 0.42,
        loss_sum: 0.42,
        weight_sum: 1,
        metrics: {
          tokens: 8,
          trained_tokens: 4,
          token_accuracy: 0.75,
          preference_accuracy: 1.0,
          margin_mean: 0.8,
          chosen_reward_mean: -0.4,
          rejected_reward_mean: -1.2,
        },
      },
    });

    const fetched = await t.json<{
      result: {
        metrics: {
          preference_accuracy: number;
          margin_mean: number;
          chosen_reward_mean: number;
          rejected_reward_mean: number;
        };
      };
    }>(`/v1/trainers/${tid}/ops/${simpoChat.body.id}`);
    expect(fetched.body.result.metrics.preference_accuracy).toBe(1.0);
    expect(fetched.body.result.metrics.margin_mean).toBe(0.8);
    expect(fetched.body.result.metrics.chosen_reward_mean).toBe(-0.4);
    expect(fetched.body.result.metrics.rejected_reward_mean).toBe(-1.2);
  });
});
