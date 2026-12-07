import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { Run } from "@sdk/generated/models.js";

import { App } from "../src/app.js";
import { CODEC, convertKeys } from "../src/lib/api.js";
import { decisionPydantic, decisionPython, decisionTypeScript, decisionZod, scoreScale, deployCommand, formatPoints, labelSourceOf, modelShapeOf, pyField, pyFields, routerCurves, routerHeadline, routerPython, routerReportOf, routerTypeScript } from "../src/lib/run-report.js";
import { decisionEvalReport, decisionExamples, examplesPage, ROUTER_FALLBACK, routerEvalReport, routerExamples } from "../stories/run-report-fixtures.js";

vi.mock("uplot", () => ({
  default: class {
    setData() {}
    setSize() {}
    destroy() {}
  },
}));

import { byText, click, fakeServer, fixture, json, mount, sse, type, waitFor, type Mounted } from "./helpers.js";

const BASE = fixture<Record<string, unknown>>("run.json");
const ROUTER = {
  ...BASE,
  id: "run_router1",
  name: "chat-router",
  recipe_kind: "router",
  status: "completed",
  current_step: 1,
  total_steps: 1,
  resolved_config: { ...(BASE.resolved_config as object), model: "qwen/qwen3.5-2b", recipe_params: { candidates: ["claude-sonnet-5-5", "claude-opus-5-5"], fallback: ROUTER_FALLBACK, rubric: "resolved" } },
  eval_report: routerEvalReport(),
};
const DECISION = { ...ROUTER, id: "run_decision1", name: "support-triage", recipe_kind: "decision", resolved_config: { ...(BASE.resolved_config as object), model: "gradiated/linden-1", recipe_params: {} }, eval_report: decisionEvalReport() };
const RUNNING = { ...ROUTER, id: "run_router2", status: "running", current_step: 0, eval_report: null, artifact_id: null, finished_at: null };

const toRun = (wire: Record<string, unknown>): Run => convertKeys(CODEC, "Run", wire, "decode") as Run;

let app: Mounted | undefined;

beforeEach(() => {
  sessionStorage.clear();
  vi.stubGlobal("fetch", async () => json({ status: "ready" }));
});
afterEach(() => {
  app?.unmount();
  app = undefined;
  vi.unstubAllGlobals();
});

const routes = (examples: Record<string, Record<string, unknown>[] | null>) => {
  const r: Record<string, unknown> = {
    "GET /v1/runs": { data: [], next_cursor: null },
    "GET /v1/runs/counts": { total: 0, by_status: {} },
    "GET /v1/artifacts/:id": fixture("artifact.json"),
  };
  for (const run of [ROUTER, DECISION, RUNNING]) {
    r[`GET /v1/runs/${run.id}`] = run;
    r[`GET /v1/runs/${run.id}/events`] = () => sse("");
    r[`GET /v1/runs/${run.id}/metrics`] = { run_id: run.id, status: run.status, data: [], next_cursor: null, tail_cursor: "c" };
    r[`GET /v1/runs/${run.id}/checkpoints`] = { data: [], next_cursor: null };
    r[`GET /v1/runs/${run.id}/examples`] = ({ url }: { url: URL }) => json(examplesPage(run.id, examples[run.id] ?? null, url, ROUTER_FALLBACK));
  }
  return r;
};

const boot = async (path: string, examples: Record<string, Record<string, unknown>[] | null>) => {
  const server = fakeServer(routes(examples));
  history.replaceState(null, "", path);
  app = await mount(<App fetch={server.fetch} />);
  return { server, container: app.container };
};

describe("run-report model", () => {
  it("detects router and decision runs and nothing else", () => {
    expect(modelShapeOf({ recipeKind: "router" })).toBe("router");
    expect(modelShapeOf({ recipeKind: "decision" })).toBe("decision");
    expect(modelShapeOf({ recipeKind: "sft" })).toBeNull();
  });

  it("words a router's result and puts the kept LR's curves first with the best epoch", () => {
    const run = toRun(ROUTER);
    expect(routerHeadline(run)).toBe("Sends 62% of traffic to claude-sonnet-5-5, saving ~41% of cost for ≤2 points of quality.");
    const curves = routerCurves(routerReportOf(run.evalReport)!);
    expect(curves.bestEpoch).toBe(14);
    expect(curves.series[0]).toMatchObject({ label: "lr 1e-3 train", kept: true });
    expect(curves.epochs).toHaveLength(31);
    expect(routerHeadline(toRun({ ...ROUTER, eval_report: { ...routerEvalReport(), routes_any_traffic: false } }))).toMatch(/^Keeps every request on claude-opus-5-5/);
    expect(labelSourceOf(run)).toEqual({ kind: "score", score: "resolved" });
    expect(labelSourceOf(toRun({ ...ROUTER, resolved_config: { ...ROUTER.resolved_config, recipe_params: { rubric: [{}, {}] }, label_eval_id: "eval_9" } }))).toEqual({ kind: "judge", items: 2, evalId: "eval_9" });
  });

  it("says when routing couldn't be measured and states quality in points", () => {
    const base = routerEvalReport() as Record<string, unknown> & { pareto_summary: Record<string, unknown> };
    const unmeasured = toRun({ ...ROUTER, eval_report: { ...base, pareto_summary: { ...base.pareto_summary, offload_rate: null, cost_savings_pct: null, quality_drop: null } } });
    expect(routerHeadline(unmeasured)).toBe("Not enough fully scored held-out prompts to measure routing.");
    const never = toRun({ ...ROUTER, eval_report: { ...base, pareto_summary: { ...base.pareto_summary, offload_rate: 0 } } });
    expect(routerHeadline(never)).toMatch(/^Keeps every request on claude-opus-5-5/);
    expect(formatPoints(0.0135)).toBe("1.4 pts");
    expect(formatPoints(0.0198)).toBe("2 pts");
    expect(formatPoints(-0.028)).toBe("−2.8 pts");
    expect(formatPoints(null)).toBe("—");
  });

  it("aliases question names that aren't Python identifiers", () => {
    expect(pyField("escalate")).toEqual({ attr: "escalate", alias: null });
    expect(pyField("needs-escalation")).toEqual({ attr: "needs_escalation", alias: "needs-escalation" });
    expect(pyField("class")).toEqual({ attr: "class_", alias: "class" });
    expect(pyField("2fa")).toEqual({ attr: "q_2fa", alias: "2fa" });
    expect(pyField("_hidden")).toEqual({ attr: "hidden", alias: "_hidden" }); // Pydantic keeps _names private
    const q = { type: "noul" as const, text: "Escalate?", options: ["true", "false"], examples: { train: 1, selection: 0, report: 0 }, labels: { train: {}, report: {} }, training: null, calibration: null };
    const py = decisionPython("triage", { "needs-escalation": q });
    expect(py).toContain('needs_escalation: bool = Field(alias="needs-escalation", description="Escalate?")');
    expect(py).toContain('r.answers["needs-escalation"].confidence');
    expect(decisionZod("triage", { "needs-escalation": q })).toContain('"needs-escalation": z.boolean()');
    expect(decisionTypeScript("triage", { "needs-escalation": q })).toContain('r["needs-escalation"]; // and r.answers["needs-escalation"]?.confidence');
    expect(decisionPython("triage", { escalate: { ...q, text: null } })).toContain('escalate: bool = Field(description="escalate")'); // a field needs a description
  });

  it("keeps Python attributes unique and class names valid", () => {
    expect([...pyFields(["needs-escalation", "needs_escalation", "class"])]).toEqual([
      ["needs-escalation", { attr: "needs_escalation", alias: "needs-escalation" }],
      ["needs_escalation", { attr: "needs_escalation_2", alias: "needs_escalation" }],
      ["class", { attr: "class_", alias: "class" }],
    ]);
    const q = { type: "noul" as const, text: "Escalate?", options: ["true", "false"], examples: { train: 1, selection: 0, report: 0 }, labels: { train: {}, report: {} }, training: null, calibration: null };
    const py = decisionPydantic("123-triage", { "needs-escalation": q, needs_escalation: q } as never);
    expect(py).toContain("class Model123Triage(BaseModel):");
    expect(py).toContain('needs_escalation_2: bool = Field(alias="needs_escalation", description="Escalate?")');
    expect(decisionTypeScript("123-triage", { escalate: q } as never)).toContain("const Model123Triage = z.object({");
    expect(decisionPydantic("none", { escalate: q } as never)).toContain("class ModelNone(BaseModel):");
    expect(decisionPydantic("grad", { escalate: q } as never)).toContain("class ModelGrad(BaseModel):");
    expect(decisionTypeScript("grad", { escalate: q } as never)).toContain("const ModelGrad = z.object({");
    expect(pyField("_class")).toEqual({ attr: "class_", alias: "_class" });
    expect(pyField("model_config")).toEqual({ attr: "q_model_config", alias: "model_config" });
    expect(pyField("json")).toEqual({ attr: "q_json", alias: "json" });
    expect(decisionZod("t", JSON.parse(`{"__proto__": ${JSON.stringify(q)}}`))).toContain('["__proto__"]: z.boolean()');
    const sparse = { type: "score" as const, text: "Rate", options: ["1", "3", "5"], examples: { train: 1, selection: 0, report: 0 }, labels: { train: {}, report: {} }, training: null, calibration: null };
    expect(scoreScale(sparse as never)).toEqual({ kind: "ints", values: [1, 3, 5] });
  });

  it("gives score fields the trained scale", () => {
    const q = (options: string[], extra: Record<string, unknown> = {}) => ({ type: "score" as const, text: "How urgent?", options, examples: { train: 1, selection: 0, report: 0 }, labels: { train: {}, report: {} }, training: null, calibration: null, ...extra });
    expect(scoreScale(q(["1", "2", "3"], { levels: [1, 2, 3] }) as never)).toEqual({ kind: "range", lo: 1, hi: 3 });
    expect(scoreScale(q(["1", "2", "3"], { levels: [1, 3, 5] }) as never)).toEqual({ kind: "ints", values: [1, 3, 5] });
    expect(scoreScale(q(["low", "mid", "high"], { levels: ["low", "mid", "high"] }) as never)).toEqual({ kind: "ordinal", names: ["low", "mid", "high"] });
    expect(scoreScale(q(["low", "mid", "high"]) as never)).toEqual({ kind: "ordinal", names: ["low", "mid", "high"] });
    expect(scoreScale(q(["0", "1", "2"]) as never)).toEqual({ kind: "range", lo: 0, hi: 2 });
    expect(scoreScale(q(["1", "2"], { optionText: { "1": "1 - calm, nothing is on fire", "2": "2 - urgent, a customer is blocked right now" } }) as never)).toEqual({ kind: "range", lo: 1, hi: 2 });
    expect(scoreScale(q(["1", "2"], { optionText: { "1": "Nothing is on fire at all right now", "2": "A customer is blocked and waiting on us" } }) as never)).toEqual({ kind: "range", lo: 0, hi: 1 });
    const ordinal = { level: q(["low", "mid", "high"], { levels: ["low", "mid", "high"] }) } as never;
    expect(decisionPydantic("t", ordinal)).toContain('level: Annotated[Literal["low", "mid", "high"], grad.ordinal] = Field(description="How urgent?")');
    expect(decisionPython("t", ordinal).match(/^import grad$/gm)).toHaveLength(1);
    expect(decisionTypeScript("t", ordinal)).toContain('import { Grad, grad } from "@gradiated/grad";');
    expect(decisionZod("t", ordinal)).toContain('level: grad.ordinal(z.enum(["low", "mid", "high"])).describe("How urgent?")');
    expect(decisionZod("t", { level: q(["1", "2", "3"], { levels: [1, 3, 5] }) } as never)).toContain("level: z.literal([1, 3, 5])");
  });

  it("renders typed snippets from the run's candidates and trained questions", () => {
    expect(routerPython("chat-router", ["a", "b"])).toContain('Models = Literal["a", "b"]');
    expect(routerTypeScript("chat-router", ["a", "b"])).toContain('candidates: z.enum(["a", "b"])');
    const questions = toRun(DECISION).evalReport!.decision!.questions;
    const py = decisionPydantic("support-triage", questions as never);
    expect(py).toContain("class SupportTriage(BaseModel):");
    expect(py).toContain('escalate: bool = Field(description="Does this ticket need a human right now?")');
    expect(py).toContain('category: Literal["billing", "technical", "account"]');
    expect(py).toContain('urgency: int = Field(ge=1, le=5, description="How urgent is it?")'); // levels named 1..5
    expect(decisionZod("support-triage", questions as never)).toContain('urgency: z.number().int().min(1).max(5).describe("How urgent is it?")');
    expect(decisionTypeScript("support-triage", questions as never)).toContain("const decision = client.decision(\"support-triage\", { schema: SupportTriage });");
    expect(deployCommand({ id: "run_1", name: "chat router!" })).toBe("grad deploy run_1 --model chat-router");
  });
});

describe("router and decision run pages", () => {
  it("shows what a router trained, its result, and filters and opens its held-out examples", async () => {
    const { server, container } = await boot(`/runs/${ROUTER.id}`, { [ROUTER.id]: routerExamples(60) });
    await waitFor(() => expect(container.textContent).toContain("Sends 62% of traffic to claude-sonnet-5-5"));
    expect(container.textContent).toContain("qwen/qwen3.5-2b[:12]");
    expect(container.textContent).toContain("MLP, 256 hidden");
    expect(container.textContent).toContain("skipped 18 no usable score, 4 other models only");
    expect(container.textContent).toContain("141 unscored pairs masked");
    expect(container.querySelector('svg[aria-label="Routed quality against cost saving on held-out prompts"]')).not.toBeNull();
    expect(container.textContent).toContain("Checkpoints");
    await waitFor(() => expect(container.querySelectorAll(".examples-table tbody tr").length).toBe(50));

    expect(container.textContent).toContain("1.4 pts");
    expect(container.textContent).toContain("95% CI 0.4 pts to 2 pts");
    await click(byText(container, ".segmented button", "Lost quality"));
    await waitFor(() => expect(server.calls.some((c) => c.path.includes("filter=quality_lost"))).toBe(true));
    await click(byText(container, ".segmented button", "Disagreed with labels"));
    await waitFor(() => expect(server.calls.some((c) => c.path.includes("/examples?") && c.path.includes("filter=disagree"))).toBe(true));
    await type(container.querySelector('input[aria-label="Search examples"]'), "lisbon");
    await waitFor(() => expect(server.calls.some((c) => c.path.includes("q=lisbon"))).toBe(true));
    await click(byText(container, ".segmented button", "All"));
    await waitFor(() => expect(container.querySelectorAll(".examples-table tbody tr").length).toBeGreaterThan(0));

    await click(container.querySelector(".examples-table .link-button"));
    await waitFor(() => expect(container.querySelector(".example-dialog")).not.toBeNull());
    expect(container.querySelector(".example-dialog")!.textContent).toContain("Predicted success");
    expect(container.textContent).toContain(`grad deploy ${ROUTER.id} --model chat-router`);
  });

  it("shows a decision run's schema, per-question results and its examples by question", async () => {
    const { server, container } = await boot(`/runs/${DECISION.id}`, { [DECISION.id]: decisionExamples(30) });
    await waitFor(() => expect(container.textContent).toContain("Does this ticket need a human right now?"));
    expect(container.textContent).toContain("gradiated/linden-1");
    const legend = container.querySelector(".label-legend")!;
    expect(legend.textContent).toContain("yes 202 (28%)");
    expect(container.textContent).toContain("Results · escalate");
    expect(container.textContent).toContain("zero-shot 81.0%");
    await click(byText(container, ".segmented button", "category"));
    await waitFor(() => expect(container.textContent).toContain("Results · category"));
    expect(container.querySelector(".confusion")).not.toBeNull();

    const select = container.querySelector<HTMLSelectElement>('select[aria-label="Question"]')!;
    await waitFor(() => expect(select).not.toBeNull());
    select.value = "category";
    select.dispatchEvent(new Event("change", { bubbles: true }));
    await waitFor(() => expect(server.calls.some((c) => c.path.includes("question=category"))).toBe(true));
    expect(container.textContent).toContain("class SupportTriage(BaseModel)");
    expect(container.textContent).toContain(`grad deploy ${DECISION.id} --model support-triage`);
  });

  it("shows calibration with an unavailable training curve on a resumed router run", async () => {
    const report = routerEvalReport();
    const router = report.router as Record<string, unknown>;
    const training = { lr_grid: [], lr: null, best_epoch: null, epochs_run: 0, early_stopped: false, curves: [] };
    const server = fakeServer({
      ...routes({}),
      [`GET /v1/runs/${ROUTER.id}`]: { ...ROUTER, eval_report: { ...report, router: { ...router, training } } },
    });
    history.replaceState(null, "", `/runs/${ROUTER.id}`);
    app = await mount(<App fetch={server.fetch} />);

    const { container } = app;
    await waitFor(() => expect(container.textContent).toContain("This run recorded no loss curves."));
    expect(container.querySelector('svg[aria-label="Predicted vs observed success"]')).not.toBeNull();
  });

  it("says examples and curves come later while a router trains", async () => {
    const { container } = await boot(`/runs/${RUNNING.id}`, {});
    await waitFor(() => expect(container.textContent).toContain("No examples yet"));
    expect(container.textContent).toContain("No loss curves yet");
    expect(container.textContent).toContain("Deploy becomes available when the run completes.");
    expect(container.textContent).toContain("claude-sonnet-5-5");
  });

  it("falls back to an empty examples state for a run that recorded none", async () => {
    const { container } = await boot(`/runs/${ROUTER.id}`, {});
    await waitFor(() => expect(container.textContent).toContain("This run recorded no examples."));
  });
});


