import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { Run } from "@sdk/generated/models.js";

import { App } from "../src/app.js";
import { CODEC, convertKeys } from "../src/lib/api.js";
import {
  decisionGo,
  decisionPydantic,
  decisionPython,
  decisionRust,
  decisionTypeScript,
  decisionZod,
  deployCommand,
  formatPoints,
  isRunStopping,
  labelSourceOf,
  modelShapeOf,
  niceAxis,
  perTaskUsd,
  pyField,
  pyFields,
  ROUTER_MODEL_ID,
  routerCurves,
  routerGo,
  routerHeadline,
  routerPython,
  routerReportOf,
  routerRust,
  routerTypeScript,
  runModelId,
  scoreScale,
  sig,
  yesNoAsConfidence,
} from "../src/lib/run-report.js";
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
const RUNNING = { ...ROUTER, id: "run_router2", status: "running", current_step: 0, eval_report: null, artifact_id: null, finished_at: null, latest_metric: null };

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
    expect(decisionTypeScript("support-triage", questions as never)).toContain('const decision = client.decision("support-triage", { schema: SupportTriage });');
    expect(deployCommand({ id: "run_1", name: "chat router!" })).toBe("grad deploy run_1 --model chat-router");

    // Go and Rust snippets (router + decision, including reserved words & special chars)
    const rGo = routerGo("chat-router", ["claude-sonnet-5-5", "claude-opus-5-5"], "claude-opus-5-5");
    expect(rGo).toContain('grad.Router[Model](client, "chat-router", grad.RouterOptions{Fallback: "claude-opus-5-5"})');
    expect(rGo).toContain('"claude-sonnet-5-5", "claude-opus-5-5"');
    const rRust = routerRust("chat-router", ["claude-sonnet-5-5", "claude-opus-5-5"], "claude-opus-5-5");
    expect(rRust).toContain('#[serde(rename = "claude-sonnet-5-5")] ClaudeSonnet55');
    expect(rRust).toContain('client.router::<Model>("chat-router", grad::RouterOptions::new("claude-opus-5-5"))');

    const dGo = decisionGo("support-triage", questions as never);
    expect(dGo).toContain("type SupportTriage struct {");
    expect(dGo).toContain('Escalate bool `json:"escalate"');
    expect(dGo).toContain('jsonschema:"minimum=1,maximum=5"');
    const dRust = decisionRust("support-triage", questions as never);
    expect(dRust).toContain("struct SupportTriage {");
    expect(dRust).toContain("#[schemars(range(min = 1, max = 5))]");
    expect(dRust).toContain('client.decision::<SupportTriage>("support-triage")');

    // Edge cases in Go & Rust: Rust keywords, ordinal/ints scales, backtick tags, duplicate enum names
    const tricky = {
      type: { type: "noul" as const, text: "Has `backtick`\r\nline?", options: ["true", "false"], examples: { train: 1, selection: 0, report: 0 }, labels: { train: {}, report: {} }, training: null, calibration: null },
      tier: { type: "score" as const, text: "Tier", options: ["low", "high"], levels: ["low", "high"], examples: { train: 1, selection: 0, report: 0 }, labels: { train: {}, report: {} }, training: null, calibration: null },
      sparse: { type: "score" as const, text: "Sparse", options: ["1", "3", "5"], levels: [1, 3, 5], examples: { train: 1, selection: 0, report: 0 }, labels: { train: {}, report: {} }, training: null, calibration: null },
      reason: { type: "choice" as const, text: "Reason", options: ["billing, refunds", "technical"], examples: { train: 1, selection: 0, report: 0 }, labels: { train: {}, report: {} }, training: null, calibration: null },
    };
    const trickyGo = decisionGo("tricky", tricky as never);
    expect(trickyGo).toContain('grad:"ordinal"');
    expect(trickyGo).toContain("enum=1,enum=3,enum=5");
    expect(trickyGo).toContain('func (Reason) Values() []Reason { return []Reason{"billing, refunds", "technical"} }');
    expect(trickyGo).toContain("if err != nil {");
    expect(trickyGo).toContain("_ = r.Data.Type");
    expect(rGo).toContain("_ = pick.Model");
    expect(decisionRust("tricky", tricky as never)).toContain("type_: bool");
    expect(decisionRust("tricky", tricky as never)).toContain('x-grad-ordinal');
    expect(decisionRust("tricky", tricky as never)).toContain('"enum" = [1, 3, 5]');
    expect(decisionRust("tricky", tricky as never)).toContain("/// Has `backtick` line?");
  });

  it("folds yes/no calibration into confidence, maps router model id, and formats axes/costs", () => {
    const folded = yesNoAsConfidence([
      { lo: 0.0, hi: 0.1, count: 10, meanPredicted: 0.05, meanObserved: 0.1 },
      { lo: 0.9, hi: 1.0, count: 10, meanPredicted: 0.95, meanObserved: 0.9 },
      { lo: 0.4, hi: 0.5, count: 4, meanPredicted: 0.5, meanObserved: 0.0 },
    ]);
    expect(folded).toHaveLength(2);
    expect(folded[0]).toMatchObject({ lo: 0.5, count: 4, meanPredicted: 0.5, meanObserved: 1 });
    expect(folded[1]).toMatchObject({ lo: 0.9, count: 20 });
    expect(folded[1]!.meanPredicted).toBeCloseTo(0.95);
    expect(folded[1]!.meanObserved).toBeCloseTo(0.9);

    expect(runModelId(toRun(ROUTER))).toBe(ROUTER_MODEL_ID);
    expect(runModelId(toRun({ ...ROUTER, resolved_config: { ...ROUTER.resolved_config, model: "test/tiny-router" } }))).toBe("test/tiny-router");
    expect(runModelId(toRun(DECISION))).toBe("gradiated/linden-1");
    expect(isRunStopping(toRun({ ...ROUTER, status: "cancelled", phase: null, finished_at: null }))).toBe(true);
    expect(isRunStopping(toRun({ ...ROUTER, status: "cancelled", phase: null, finished_at: "2026-11-28T10:00:00Z" }))).toBe(false);
    expect(sig(0.8842)).toBe("0.884");
    expect(sig(1250)).toBe("1,250");
    expect(sig(4e-13)).toBe("4e-13");
    expect(sig(null)).toBe("—");
    expect(perTaskUsd(0.012)).toBe("$0.012");
    expect(perTaskUsd(4e-13)).toBe("$4e-13");
    expect(perTaskUsd(1.5)).toBe("$1.50");
    expect(perTaskUsd(null)).toBe("—");
    const axis = niceAxis([0.7, 0.95], 0.1);
    expect(axis.domain[0]).toBeLessThanOrEqual(0.7);
    expect(axis.domain[1]).toBeGreaterThanOrEqual(0.95);
    const tinyAxis = niceAxis([0.8, 0.8000000000000002], 0.2);
    expect(tinyAxis.ticks.length).toBeGreaterThan(1);
    expect(tinyAxis.ticks.length).toBeLessThanOrEqual(21);
    const subCentAxis = niceAxis([1e-12, 2e-12], 0.1);
    expect(subCentAxis.domain[1]).toBeGreaterThan(subCentAxis.domain[0]);
    expect(subCentAxis.label(1e-12)).toBe("1e-12");
    const closeSmall = niceAxis([1.2e-7, 1.200002e-7], 0.1);
    expect(new Set(closeSmall.ticks).size).toBe(closeSmall.ticks.length);
    expect(closeSmall.domain[1]).toBeGreaterThan(closeSmall.domain[0]);
  });
});

describe("router and decision run pages", () => {
  it("shows cost vs score, by-model table, training charts, filters examples, and opens download/deploy dialogs", async () => {
    const { server, container } = await boot(`/runs/${ROUTER.id}`, { [ROUTER.id]: routerExamples(60) });
    await waitFor(() => expect(container.textContent).toContain("Sends 62% of traffic to claude-sonnet-5-5"));
    expect(container.textContent).toContain(ROUTER_MODEL_ID);
    expect(container.textContent).toContain("Cost vs score");
    expect(container.textContent).toContain("By model");
    expect(container.textContent).toContain("Training");
    expect(container.querySelector('svg[aria-label="Cost vs score on held-out prompts"]')).not.toBeNull();
    // Initial 10 rows shown with Load more
    await waitFor(() => expect(container.querySelectorAll(".examples-table tbody tr").length).toBe(10));
    await click(byText(container, ".table-foot button", "Load more"));
    await waitFor(() => expect(container.querySelectorAll(".examples-table tbody tr").length).toBe(50));

    // Simplified cloud-aligned filters: Wrong prediction + Routed to <model>
    await click(byText(container, ".segmented button", "Wrong prediction"));
    await waitFor(() => expect(server.calls.some((c) => c.path.includes("/examples?") && c.path.includes("filter=disagree"))).toBe(true));
    await click(byText(container, ".segmented button", "Routed to claude-sonnet-5-5"));
    await waitFor(() => expect(server.calls.some((c) => c.path.includes("filter=cheap"))).toBe(true));
    await type(container.querySelector('input[aria-label="Search examples"]'), "lisbon");
    await waitFor(() => expect(server.calls.some((c) => c.path.includes("q=lisbon"))).toBe(true));
    await click(byText(container, ".segmented button", "All"));
    await waitFor(() => expect(container.querySelectorAll(".examples-table tbody tr").length).toBeGreaterThan(0));

    // Open example dialog
    await click(container.querySelector(".examples-table .link-button"));
    await waitFor(() => expect(container.querySelector(".example-dialog")).not.toBeNull());
    expect(container.querySelector(".example-dialog")!.textContent).toContain("Predicted score");
    expect(container.querySelector(".example-dialog")!.textContent).toContain("Actual score");
    await click(container.querySelector('.example-dialog button[aria-label="Close"]'));

    // Open Download dialog (with link to Artifacts page + CLI command)
    await waitFor(() => expect(byText(container, ".page-header button", "Download")).not.toBeNull());
    await click(byText(container, ".page-header button", "Download"));
    await waitFor(() => expect(container.textContent).toContain("Download weights"));
    expect(container.textContent).toContain("grad artifacts download");
    await click(container.querySelector('.model-dialog button[aria-label="Close"]'));

    // Open Deploy dialog and switch languages (Python, TypeScript, Go, Rust)
    await click(byText(container, ".page-header button", "Deploy"));
    await waitFor(() => expect(container.textContent).toContain(`grad deploy ${ROUTER.id} --model chat-router`));
    expect(container.textContent).toContain("pip install grad-sdk");
    await click(byText(container, ".model-dialog .segmented button", "Go"));
    expect(container.textContent).toContain("go get github.com/Gradiated/grad/sdks/go@latest");
    await click(byText(container, ".model-dialog .segmented button", "Rust"));
    expect(container.textContent).toContain("cargo add grad-sdk --rename grad");
    await click(container.querySelector('.model-dialog button[aria-label="Close"]'));
  });

  it("shows a decision run's by-question table, folded confidence calibration, per-question example columns, and deploy dialog", async () => {
    const { server, container } = await boot(`/runs/${DECISION.id}`, { [DECISION.id]: decisionExamples(30) });
    await waitFor(() => expect(container.textContent).toContain("Does this ticket need a human right now?"));
    expect(container.textContent).toContain("By question");
    expect(container.textContent).toContain("gradiated/linden-1");
    expect(container.textContent).toContain("zero-shot 81.0%");
    expect(container.textContent).toContain("1–5 scale");
    expect(container.querySelector('svg[aria-label="Confidence vs Share correct"]')).not.toBeNull();

    // Switch training question tab
    await click(byText(container, ".segmented button", "category"));
    await waitFor(() => expect(container.querySelector('svg[aria-label="Confidence vs Share correct"]')).not.toBeNull());

    // Examples table has one column per question and Wrong prediction filter
    await waitFor(() => expect(container.querySelectorAll(".examples-table tbody tr").length).toBe(10));
    expect(container.querySelector(".examples-table thead")!.textContent).toContain("escalate");
    expect(container.querySelector(".examples-table thead")!.textContent).toContain("category");
    await click(byText(container, ".examples-toolbar .segmented button", "Wrong prediction"));
    await waitFor(() => expect(server.calls.some((c) => c.path.includes("filter=wrong"))).toBe(true));

    // Open example dialog
    await click(byText(container, ".examples-toolbar .segmented button", "All"));
    await waitFor(() => expect(container.querySelectorAll(".examples-table tbody tr").length).toBeGreaterThan(0));
    await click(container.querySelector(".examples-table .link-button"));
    await waitFor(() => expect(container.querySelector(".example-dialog")).not.toBeNull());
    expect(container.querySelector(".example-dialog")!.textContent).toContain("Actual answer");
    expect(container.querySelector(".example-dialog")!.textContent).toContain("Predicted answer");
    await click(container.querySelector('.example-dialog button[aria-label="Close"]'));

    // Open Deploy dialog for decision schema
    await click(byText(container, ".page-header button", "Deploy"));
    await waitFor(() => expect(container.textContent).toContain("class SupportTriage(BaseModel)"));
    expect(container.textContent).toContain(`grad deploy ${DECISION.id} --model support-triage`);
  });

  it("shows calibration with an unavailable training curve on a resumed router run, and falls back to recorded step loss when present", async () => {
    const report = routerEvalReport();
    const router = report.router as Record<string, unknown>;
    const training = { lr_grid: [], lr: null, best_epoch: null, epochs_run: 0, early_stopped: false, curves: [] };
    const server = fakeServer({
      ...routes({}),
      [`GET /v1/runs/${ROUTER.id}`]: { ...ROUTER, latest_metric: null, eval_report: { ...report, router: { ...router, training } } },
    });
    history.replaceState(null, "", `/runs/${ROUTER.id}`);
    app = await mount(<App fetch={server.fetch} />);

    const { container } = app;
    await waitFor(() => expect(container.textContent).toContain("No training loss was recorded for this run."));
    expect(container.querySelector('svg[aria-label="Predicted score vs Actual score"]')).not.toBeNull();
    app.unmount();

    // Cancelled router run with a recorded latest_metric shows recorded training steps
    const cancelled = { ...ROUTER, status: "cancelled", eval_report: null, artifact_id: null, latest_metric: { step: 1, loss: 0.57, lr: 1e-3, tokens_per_sec: 100, cost_usd: 0.01 } };
    const server2 = fakeServer({
      ...routes({}),
      [`GET /v1/runs/${ROUTER.id}`]: cancelled,
    });
    history.replaceState(null, "", `/runs/${ROUTER.id}`);
    app = await mount(<App fetch={server2.fetch} />);
    await waitFor(() => expect(app!.container.textContent).toContain("Recorded training steps"));
  });

  it("shows empty chart frames while a router trains", async () => {
    const { container } = await boot(`/runs/${RUNNING.id}`, {});
    await waitFor(() => expect(container.textContent).toContain("Waiting for training loss"));
    expect(container.textContent).toContain("Appears when training finishes");
    expect(container.textContent).toContain(ROUTER_MODEL_ID);
    expect(container.querySelector(".examples-table")).toBeNull();
  });

  it("falls back to an empty examples state for a run that recorded none", async () => {
    const { container } = await boot(`/runs/${ROUTER.id}`, {});
    await waitFor(() => expect(container.textContent).toContain("This run recorded no examples."));
  });
});


