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
  messages: [{ role: "user", content: i === 2 ? "Refund my INVOICE" : `prompt ${i}` }],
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

const decided = (i: number, gold: string, predicted: string, confidence: number): RunExample => ({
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
      routed(0, "small", "small", true),
      routed(1, "big", "small", true),
      routed(2, "small", "big", false),
    ];
    const done = await worker.complete(job!, {
      status: "completed",
      eval_report: evalReport({ fallback_model: "big" }),
      examples,
    }, "artifact-bytes");
    expect(done.status, JSON.stringify(done.body)).toBe(200);

    const got = await t.json(`/v1/runs/${run.id}`);
    expect(JSON.stringify(got.body)).not.toContain("prompt 1");

    const first = await t.json<{ data: RunExample[]; next_cursor: string | null; total: number }>(
      `/v1/runs/${run.id}/examples?limit=2`,
    );
    expect(first.body.total).toBe(3);
    expect(first.body.data.map((e) => e.id)).toEqual(["e0", "e1"]);
    const rest = await t.json<{ data: RunExample[]; next_cursor: string | null }>(
      `/v1/runs/${run.id}/examples?limit=2&cursor=${first.body.next_cursor}`,
    );
    expect(rest.body.data.map((e) => e.id)).toEqual(["e2"]);
    expect(rest.body.next_cursor).toBeNull();

    const ids = async (query: string) =>
      (await t.json<{ data: RunExample[] }>(`/v1/runs/${run.id}/examples?${query}`)).body.data.map((e) => e.id);
    expect(await ids("filter=disagree")).toEqual(["e1", "e2"]);
    expect(await ids("filter=cheap")).toEqual(["e0", "e2"]);
    expect(await ids("filter=strong")).toEqual(["e1"]);
    expect(await ids("filter=quality_lost")).toEqual(["e2"]);
    expect(await ids("q=invoice")).toEqual(["e2"]);
  });

  it("refuses oversized examples and keeps none from a cancelled completion", async () => {
    const run = await createSftRun(t);
    const job = await worker.claim();
    const huge = routed(0, "small", "small", true);
    huge.messages = Array.from({ length: 12 }, () => ({ role: "user", content: "x".repeat(4000) }));
    const refused = await worker.complete(job!, {
      status: "completed",
      eval_report: evalReport(),
      examples: [huge],
    });
    expect(refused.status).toBe(422);
    expect(JSON.stringify(refused.body)).toContain("example_too_large");

    await t.json(`/v1/runs/${run.id}/cancel`, { method: "POST" });
    await worker.complete(job!, { status: "cancelled", examples: [routed(1, "big", "big", true)] });
    const after = await t.json(`/v1/runs/${run.id}/examples`);
    expect(after.body).toMatchObject({ available: false });
  });

  it("filters decision examples by question, class, wrong and low confidence", () => {
    const all = [decided(0, "billing", "billing", 0.9), decided(1, "billing", "account", 0.55), decided(2, "account", "account", 0.5)];
    const ids = (q: Record<string, string>) => filterExamples(all, { limit: 50, ...q }, null).map((e) => e.id);
    expect(ids({ filter: "wrong" })).toEqual(["d1"]);
    expect(ids({ filter: "low_confidence" })).toEqual(["d1", "d2"]);
    expect(ids({ question: "category", class: "billing" })).toEqual(["d0", "d1"]);
    expect(ids({ question: "other" })).toEqual([]);
  });
});
