import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { filterExamples } from "../src/services/run-examples.js";
import type { RunExample } from "../src/contracts.js";
import { makeTestApp, type TestApp } from "./fixtures/app.js";
import { evalReport } from "./fixtures/eval-report.js";
import { createSftRun, FakeWorker } from "./fixtures/worker.js";

const routed = (
  i: number,
  pick: string,
  oracle: string | null,
  kept: boolean | null,
): RunExample => ({
  id: `e${i}`,
  record_id: `rec_${i}`,
  session_id: null,
  fold: "report",
  messages: [
    { role: "user", content: i === 2 ? "Refund my INVOICE" : `prompt ${i}` },
  ],
  truncated: false,
  router: {
    scores: { small: 1, big: 1 },
    probabilities: { small: 0.8, big: 0.9 },
    pick,
    oracle,
    quality_kept: kept,
    cheaper: pick === "small",
  },
  decision: null,
});

const decided = (
  i: number,
  gold: string,
  predicted: string,
  confidence: number,
): RunExample => ({
  id: `d${i}`,
  record_id: `rec_${i}`,
  session_id: null,
  fold: "report",
  messages: [{ role: "user", content: `ticket ${i}` }],
  truncated: false,
  router: null,
  decision: {
    answers: {
      category: {
        gold,
        predicted,
        probabilities: { [predicted]: confidence },
        confidence,
        correct: gold === predicted,
      },
    },
  },
});

describe("run examples", () => {
  let t: TestApp;
  let worker: FakeWorker;

  beforeEach(async () => {
    t = await makeTestApp();
    worker = new FakeWorker(t);
  });

  afterEach(async () => {
    await t.close();
  });

  it("stores a completed run's examples apart from the run and pages, searches and filters them", async () => {
    const run = await createSftRun(t);
    const before = await t.json(`/v1/runs/${run.id}/examples`);
    expect(before.body).toMatchObject({ available: false, total: 0, data: [] });

    const job = await worker.claim();
    const examples = [
      { ...routed(0, "small", "small", true), fold: "selection" as const },
      routed(1, "big", "small", true),
      routed(2, "small", "big", false),
    ];
    const done = await worker.complete(
      job!,
      {
        status: "completed",
        eval_report: evalReport({ fallback_model: "big" }),
        examples,
      },
      "artifact-bytes",
    );
    expect(done.status, JSON.stringify(done.body)).toBe(200);

    const got = await t.json(`/v1/runs/${run.id}`);
    expect(JSON.stringify(got.body)).not.toContain("prompt 1");

    const first = await t.json<{
      data: RunExample[];
      next_cursor: string | null;
      total: number;
    }>(`/v1/runs/${run.id}/examples?limit=2`);
    expect(first.body.total).toBe(3);
    expect(first.body.data.map((e) => e.id)).toEqual(["e0", "e1"]);
    const rest = await t.json<{
      data: RunExample[];
      next_cursor: string | null;
    }>(`/v1/runs/${run.id}/examples?limit=2&cursor=${first.body.next_cursor}`);
    expect(rest.body.data.map((e) => e.id)).toEqual(["e2"]);
    expect(rest.body.next_cursor).toBeNull();

    const ids = async (query: string) =>
      (
        await t.json<{ data: RunExample[] }>(
          `/v1/runs/${run.id}/examples?${query}`,
        )
      ).body.data.map((e) => e.id);
    expect(await ids("filter=disagree")).toEqual(["e1", "e2"]);
    expect(await ids("filter=cheap")).toEqual(["e0", "e2"]);
    expect(await ids("filter=strong")).toEqual(["e1"]);
    expect(await ids("filter=quality_lost")).toEqual(["e2"]);
    expect(await ids("pick=small")).toEqual(["e0", "e2"]);
    expect(await ids("pick=big")).toEqual(["e1"]);
    expect(await ids("pick=small&filter=disagree")).toEqual(["e2"]);
    expect(await ids("pick=other")).toEqual([]);
    expect(await ids("q=invoice")).toEqual(["e2"]);
    expect(await ids("fold=selection")).toEqual(["e0"]);
    expect(await ids("fold=report&filter=disagree")).toEqual(["e1", "e2"]);
    expect(await ids("fold=report&example_id=e2")).toEqual(["e2"]);
    expect(await ids("fold=selection&example_id=e2")).toEqual([]);

    const report = await t.json<{ total: number; next_cursor: string | null }>(
      `/v1/runs/${run.id}/examples?fold=report&limit=1`,
    );
    expect(report.body.total).toBe(2);
    expect(
      await ids(`fold=report&limit=1&cursor=${report.body.next_cursor}`),
    ).toEqual(["e2"]);
  });

  it.each([null, undefined])(
    "keeps held-out calibration when a worker submits router training as %s",
    async (training) => {
      const run = await createSftRun(t);
      const job = await worker.claim();
      const bin = {
        lo: 0.8,
        hi: 0.9,
        count: 2,
        mean_predicted: 0.85,
        mean_observed: 1,
      };
      const calibration = { all: [bin], candidates: { small: [bin] } };
      const router = {
        version: 1,
        backbone: { model: "qwen/qwen3.5-2b", frozen: true },
        head: { kind: "mlp" },
        data: {
          records: 4,
          prompts: { train: 1, selection: 1, report: 2 },
          skipped: {},
          masked_pairs: 0,
          complete_report_prompts: 2,
        },
        training,
        calibration,
      };
      const done = await worker.complete(
        job!,
        { status: "completed", eval_report: evalReport({ router }) },
        "artifact-bytes",
      );
      expect(done.status, JSON.stringify(done.body)).toBe(200);

      const got = await t.json(`/v1/runs/${run.id}`);
      expect(got.body).toMatchObject({
        status: "completed",
        eval_report: {
          router: {
            training: { curves: [], best_epoch: null, lr: null },
            calibration,
          },
          warnings: [
            "The router report contains no saved head-training curves.",
          ],
        },
      });
    },
  );

  it("drops examples and report sections that don't fit with a warning, never failing the run", async () => {
    const run = await createSftRun(t);
    const job = await worker.claim();
    const huge = routed(0, "small", "small", true);
    huge.messages = Array.from({ length: 12 }, () => ({
      role: "user",
      content: "x".repeat(4000),
    }));
    const bigRouter = {
      version: 1,
      backbone: { model: "qwen/qwen3.5-2b", frozen: true },
      head: { kind: "mlp" },
      data: {
        records: 1,
        prompts: { train: 1, selection: 0, report: 0 },
        skipped: {},
        masked_pairs: 0,
        complete_report_prompts: 0,
      },
      training: {
        lr_grid: [0.001],
        lr: 0.001,
        best_epoch: 1,
        epochs_run: 1,
        early_stopped: false,
        curves: [
          {
            lr: 0.001,
            epochs: Array.from({ length: 2000 }, (_, i) => ({
              epoch: i + 1,
              train_loss: 0.5,
              selection_loss: 0.5,
            })),
          },
        ],
      },
      calibration: null,
    };
    const done = await worker.complete(
      job!,
      {
        status: "completed",
        eval_report: evalReport({
          router: bigRouter,
          decision: { version: 2 },
          pareto_curve: "nope",
          candidate_breakdown: {
            a: {
              routed_share: 0.5,
              routed_count: 1,
              mean_quality: 1,
              routed_quality: 1,
              mean_cost_usd: null,
              mean_predicted_prob: 0.9,
              temperature: 1,
              ece: null,
            },
          },
        }),
        examples: [huge, { id: "bad" }, routed(1, "big", "big", true)],
      },
      "artifact-bytes",
    );
    expect(done.status, JSON.stringify(done.body)).toBe(200);
    expect(done.body.run).toMatchObject({ status: "completed" });

    const got = await t.json<{
      eval_report: Record<string, unknown> & { warnings: string[] };
    }>(`/v1/runs/${run.id}`);
    const report = got.body.eval_report;
    expect(report.router).toBeUndefined();
    expect(report.decision).toBeUndefined();
    expect(report.pareto_curve).toBeUndefined();
    expect(report.candidate_breakdown).toMatchObject({
      a: { routed_share: 0.5 },
    });
    expect(report.warnings).toEqual(
      expect.arrayContaining([
        "The run report's router section was dropped: it is over 64 KiB.",
        expect.stringMatching(
          /^The run report's decision section was dropped: /,
        ),
        expect.stringMatching(
          /^The run report's pareto_curve section was dropped: /,
        ),
        "1 held-out examples were dropped: they don't match the run report contract.",
        "1 held-out examples were dropped: each is limited to 32 KiB.",
      ]),
    );
    const kept = await t.json<{ data: RunExample[] }>(
      `/v1/runs/${run.id}/examples`,
    );
    expect(kept.body.data.map((e) => e.id)).toEqual(["e1"]);
  });

  it("keeps no examples from a cancelled completion and hides them from other workspaces", async () => {
    const run = await createSftRun(t);
    const job = await worker.claim();
    await t.json(`/v1/runs/${run.id}/cancel`, { method: "POST" });
    await worker.complete(job!, {
      status: "cancelled",
      examples: [routed(1, "big", "big", true)],
    });
    const after = await t.json(`/v1/runs/${run.id}/examples`);
    expect(after.body).toMatchObject({ available: false });

    const other = await t.mintKey("ws_b", ["admin"]);
    const foreign = await t.json(`/v1/runs/${run.id}/examples`, {
      token: other,
    });
    expect(foreign.status).toBe(404);
  });

  it("filters decision examples by question, class, wrong and low confidence", () => {
    const all = [
      decided(0, "billing", "billing", 0.9),
      decided(1, "billing", "account", 0.55),
      decided(2, "account", "account", 0.5),
    ];
    const ids = (q: Record<string, string>) =>
      filterExamples(all, { limit: 50, ...q }, null).map((e) => e.id);
    expect(ids({ filter: "wrong" })).toEqual(["d1"]);
    expect(ids({ filter: "low_confidence" })).toEqual(["d1", "d2"]);
    expect(ids({ question: "category", class: "billing" })).toEqual([
      "d0",
      "d1",
    ]);
    expect(ids({ question: "other" })).toEqual([]);
  });
});
