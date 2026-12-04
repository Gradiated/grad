import type { Meta, StoryObj } from "@storybook/react-vite";

import { Console } from "./console.js";
import { json, liveSse, run, runEvents, workspace, type Handler, type Routes } from "./fake.js";
import tinyDecision from "./decision-run-tiny.json";
import { decisionEvalReport, decisionExamples, examplesPage, ROUTER_CANDIDATES, ROUTER_FALLBACK, routerEvalReport, routerExamples } from "./run-report-fixtures.js";

type Wire = Record<string, unknown>;

const ROUTER_PARAMS = { candidates: [...ROUTER_CANDIDATES], fallback: ROUTER_FALLBACK, pricing: { "claude-sonnet-5-5": 0.012, "claude-opus-5-5": 0.06 }, max_quality_drop: 0.02, rubric: "resolved" };

const routerRun = (id: string, status: "running" | "completed" | "failed" | "queued", extra: Wire = {}) =>
  run({ id, name: "chat-router", status, recipe: "router", model: "qwen/qwen3.5-2b", steps: status === "completed" ? 1 : 0, totalSteps: 1, ageMin: 40, configExtra: { recipe_params: ROUTER_PARAMS, lr: 1e-3, batch_size: 256 }, extra: { eval_report: null, ...extra } });

const decisionRun = (id: string, status: "running" | "completed" | "failed" | "queued", extra: Wire = {}) =>
  run({ id, name: "support-triage", status, recipe: "decision", model: "gradiated/linden-1", steps: status === "completed" ? 1 : 0, totalSteps: 1, ageMin: 25, configExtra: { recipe_params: {}, lr: 1e-3, batch_size: 64 }, extra: { eval_report: null, ...extra } });

/** The routes a model run's page reads: the run, its stream, metrics, checkpoints and examples. */
const routesFor = (r: Wire, examples: Wire[] | null, opts: { live?: boolean; phase?: string } = {}): Routes => {
  const id = String(r.id);
  const terminal = !["queued", "running"].includes(String(r.status));
  const stream = runEvents(r, { steps: terminal && r.status === "completed" ? 1 : 0, final: terminal ? (r.status === "completed" ? "completed" : "training") : "training", seed: 3 });
  return workspace({
    [`GET /v1/runs/${id}`]: r,
    [`GET /v1/runs/${id}/events`]: (() => (opts.live ? liveSse(stream) : new Response(stream, { headers: { "content-type": "text/event-stream" } }))) as Handler,
    [`GET /v1/runs/${id}/metrics`]: { run_id: id, status: r.status, data: [], next_cursor: null, tail_cursor: "c" },
    [`GET /v1/runs/${id}/checkpoints`]: { data: [], next_cursor: null },
    [`GET /v1/runs/${id}/examples`]: ((url: URL) => json(examplesPage(id, examples, url, ROUTER_FALLBACK))) as Handler,
  });
};

const ROUTER_DONE = routerRun("run_r0u7e1a2b3c4d5e6f7a8b9c0", "completed", { eval_report: routerEvalReport() });
const DECISION_DONE = decisionRun("run_d3c1s10a2b3c4d5e6f7a8b9c", "completed", { eval_report: decisionEvalReport() });

const meta = {
  title: "Pages/Run Detail/Router and Decision",
  component: Console,
  args: { path: `/runs/${String(ROUTER_DONE.id)}`, routes: routesFor(ROUTER_DONE, routerExamples(120)) },
} satisfies Meta<typeof Console>;

export default meta;
type Story = StoryObj<typeof meta>;

export const RouterFinished: Story = { name: "Router · Finished" };

export const RouterManyExamples: Story = {
  name: "Router · 500 Examples",
  args: { routes: routesFor(ROUTER_DONE, routerExamples(500)) },
};

const FEW = routerRun("run_r0u7e1a2b3c4d5e6f7a8b9c1", "completed", {
  eval_report: { ...routerEvalReport({ reportPrompts: 6 }), warnings: ["Small report fold (6 complete prompts < 30): held-out quality_drop and its 95% bootstrap CI have high variance and may look degenerate."] },
});
export const RouterFewExamples: Story = {
  name: "Router · Few Examples",
  args: { path: `/runs/${String(FEW.id)}`, routes: routesFor(FEW, routerExamples(6)) },
};

const OLD = routerRun("run_r0u7e1a2b3c4d5e6f7a8b9c2", "completed", {
  eval_report: (({ router: _r, pareto_curve: _p, candidate_breakdown: _c, baselines: _b, ...rest }) => rest)(routerEvalReport() as Wire & { router: unknown; pareto_curve: unknown; candidate_breakdown: unknown; baselines: unknown }),
});
export const RouterEmpty: Story = {
  name: "Router · No Report Data (older trainer)",
  args: { path: `/runs/${String(OLD.id)}`, routes: routesFor(OLD, null) },
};

const TRAINING = routerRun("run_r0u7e1a2b3c4d5e6f7a8b9c3", "running", { phase: "training", phase_since: new Date(Date.now() - 4 * 60_000).toISOString() });
export const RouterTraining: Story = {
  name: "Router · Training",
  args: { path: `/runs/${String(TRAINING.id)}`, routes: routesFor(TRAINING, null, { live: true }) },
};

const FAILED = routerRun("run_r0u7e1a2b3c4d5e6f7a8b9c4", "failed", { error: "RouterRecipe needs scores for at least two candidate models; found ['claude-opus-5-5']." });
export const RouterFailed: Story = {
  name: "Router · Failed",
  args: { path: `/runs/${String(FAILED.id)}`, routes: routesFor(FAILED, null) },
};

export const RouterExampleOpen: Story = {
  name: "Router · Example Open",
  args: { openButton: "Write a SQL query for monthly revenue by plan, excluding refunded invoices." },
};

export const DecisionFinished: Story = {
  name: "Decision · Finished",
  args: { path: `/runs/${String(DECISION_DONE.id)}`, routes: routesFor(DECISION_DONE, decisionExamples(90)) },
};

export const DecisionManyExamples: Story = {
  name: "Decision · 500 Examples",
  args: { path: `/runs/${String(DECISION_DONE.id)}`, routes: routesFor(DECISION_DONE, decisionExamples(500)) },
};

const D_FEW = decisionRun("run_d3c1s10a2b3c4d5e6f7a8b9d", "completed", { eval_report: decisionEvalReport({ seed: 4 }) });
export const DecisionFewExamples: Story = {
  name: "Decision · Few Examples",
  args: { path: `/runs/${String(D_FEW.id)}`, routes: routesFor(D_FEW, decisionExamples(4)) },
};

const D_TRAINING = decisionRun("run_d3c1s10a2b3c4d5e6f7a8b9e", "running", { phase: "training", phase_since: new Date(Date.now() - 6 * 60_000).toISOString() });
export const DecisionTraining: Story = {
  name: "Decision · Training",
  args: { path: `/runs/${String(D_TRAINING.id)}`, routes: routesFor(D_TRAINING, null, { live: true }) },
};

const D_FAILED = decisionRun("run_d3c1s10a2b3c4d5e6f7a8b9f", "failed", { error: "DecisionModelRecipe needs training records with expected_output answers." });
export const DecisionFailed: Story = {
  name: "Decision · Failed",
  args: { path: `/runs/${String(D_FAILED.id)}`, routes: routesFor(D_FAILED, null) },
};

export const DecisionExampleOpen: Story = {
  name: "Decision · Example Open",
  args: { path: `/runs/${String(DECISION_DONE.id)}`, routes: routesFor(DECISION_DONE, decisionExamples(90)), openButton: "I was charged twice for the November invoice. Please refund the duplicate." },
};

// The report and examples of a real decision run on the tiny CI model (server/trainer
// tests/test_torch_decision.py records), as the recipe writes them.
const D_TINY = decisionRun("run_d3c1s10a2b3c4d5e6f7a8ba0", "completed", { eval_report: tinyDecision.report as Wire });
export const DecisionTinyRealRun: Story = {
  name: "Decision · Tiny Real Run",
  args: { path: `/runs/${String(D_TINY.id)}`, routes: routesFor(D_TINY, tinyDecision.examples as Wire[]) },
};
