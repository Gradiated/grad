import type { DecisionQuestionReport, DecisionReport, EvalReport, RouterReport, Run } from "@sdk/generated/models.js";

/**
 * The recipe-aware run views (router and decision runs): what they read from a run, worked
 * out once and free of React so the console's port stays a copy (docs/RUN_REPORTS.md).
 */

export type ModelShape = "router" | "decision";

/** Router and decision runs get their own run view; every other recipe keeps the general page. */
export const modelShapeOf = (run: Pick<Run, "recipeKind">): ModelShape | null => (run.recipeKind === "router" || run.recipeKind === "decision" ? run.recipeKind : null);

export const routerReportOf = (report: EvalReport | null | undefined): RouterReport | null => (report?.router as RouterReport | undefined) ?? null;
export const decisionReportOf = (report: EvalReport | null | undefined): DecisionReport | null => (report?.decision as DecisionReport | undefined) ?? null;

const params = (run: Run): Record<string, unknown> => (run.resolvedConfig.recipeParams ?? {}) as Record<string, unknown>;

const strings = (v: unknown): string[] => (Array.isArray(v) ? v.filter((x): x is string => typeof x === "string") : []);

/** The router's candidates: the report's once it finished, else what the run asked for. */
export const routerCandidates = (run: Run): string[] => {
  const reported = strings(run.evalReport?.candidates);
  if (reported.length) return reported;
  const p = params(run);
  return strings(p.candidates).length ? strings(p.candidates) : strings(p.models);
};

export const routerFallback = (run: Run): string | null => {
  const reported = run.evalReport?.fallbackModel;
  if (typeof reported === "string") return reported;
  const asked = params(run).fallback;
  return typeof asked === "string" ? asked : null;
};

export type LabelSource =
  | { kind: "score"; score: string }
  | { kind: "judge"; items: number; evalId: string | null }
  | { kind: "only_score" };

/** Where a router's labels come from: a score on the records, or a judge's labeling eval. */
export const labelSourceOf = (run: Run): LabelSource => {
  const rubric = params(run).rubric;
  if (typeof rubric === "string") return { kind: "score", score: rubric };
  if (Array.isArray(rubric)) return { kind: "judge", items: rubric.length, evalId: run.resolvedConfig.labelEvalId ?? null };
  return { kind: "only_score" };
};

const pctText = (v: number): string => `${Math.round(v * 100)}%`;
const points = (v: number): string => `${Math.round(Math.abs(v) * 1000) / 10}`;

/** A quality difference on the 0–1 score scale in points (0.0135 → "1.4 pts"), as the headline says it. */
export const formatPoints = (v: number | null | undefined): string => (v === null || v === undefined ? "—" : `${v < 0 ? "−" : ""}${points(v)} pts`);

/**
 * One sentence on what a finished router does, e.g. "Sends 62% of traffic to claude-sonnet-5-5,
 * saving ~41% of cost for ≤2 points of quality."
 */
export const routerHeadline = (run: Run): string | null => {
  const report = run.evalReport;
  const ps = report?.paretoSummary;
  const fallback = routerFallback(run);
  if (!report || !ps || !fallback) return null;
  if (ps.offloadRate === null) return "Not enough fully scored held-out prompts to measure routing.";
  if (report.routesAnyTraffic === false || ps.offloadRate === 0) return `Keeps every request on ${fallback}: no cheaper candidate held quality on the held-out prompts.`;
  const shares = Object.entries(report.candidateBreakdown ?? {})
    .filter(([m, b]) => m !== fallback && (b.routedShare ?? 0) > 0)
    .sort((a, b) => (b[1].routedShare ?? 0) - (a[1].routedShare ?? 0));
  const target = shares.length === 1 ? shares[0]?.[0] : null;
  const where = target ? `to ${target}` : `away from ${fallback}`;
  const saving = ps.costSavingsPct !== null && ps.costSavingsPct > 0 ? `, saving ~${pctText(ps.costSavingsPct)} of cost` : "";
  const ci = ps.qualityDropCi95;
  const drop = ps.qualityDrop === null ? "" : ci && ci.length === 2 && ci[1] !== undefined ? ` for ≤${points(Math.max(ci[1], 0))} points of quality` : ` for ${points(ps.qualityDrop)} points of quality`;
  return `Sends ${pctText(ps.offloadRate)} of traffic ${where}${saving}${drop}.`;
};

export interface CurveSeries {
  label: string;
  /** train or selection (held-out) loss. */
  split: "train" | "selection";
  values: (number | null)[];
  /** The kept run (its best epoch's weights are the model's). */
  kept: boolean;
}

export interface Curves {
  epochs: number[];
  series: CurveSeries[];
  bestEpoch: number | null;
}

type CurveInput = { label: string; kept: boolean; epochs: { epoch: number; trainLoss: number | null; selectionLoss: number | null }[] };

/** Loss curves on one epoch axis (every run of the LR or init sweep), kept run first. */
export const buildCurves = (runs: CurveInput[], bestEpoch: number | null): Curves => {
  const epochs = [...new Set(runs.flatMap((r) => r.epochs.map((e) => e.epoch)))].sort((a, b) => a - b);
  const index = new Map(epochs.map((e, i) => [e, i]));
  const ordered = [...runs].sort((a, b) => Number(b.kept) - Number(a.kept));
  const series = ordered.flatMap((r) => {
    const column = (pick: (e: CurveInput["epochs"][number]) => number | null) => {
      const values: (number | null)[] = epochs.map(() => null);
      for (const e of r.epochs) values[index.get(e.epoch) ?? 0] = pick(e);
      return values;
    };
    const selection = column((e) => e.selectionLoss);
    return [
      { label: `${r.label} train`, split: "train" as const, values: column((e) => e.trainLoss), kept: r.kept },
      ...(selection.some((v) => v !== null) ? [{ label: `${r.label} held-out`, split: "selection" as const, values: selection, kept: r.kept }] : []),
    ];
  });
  return { epochs, series, bestEpoch };
};

export const lrLabel = (lr: number): string => `lr ${lr.toExponential(0).replace("e-", "e-")}`;

export const routerCurves = (report: RouterReport): Curves =>
  buildCurves(
    report.training.curves.map((c) => ({ label: report.training.curves.length > 1 ? lrLabel(c.lr) : "", kept: c.lr === report.training.lr, epochs: c.epochs })),
    report.training.bestEpoch,
  );

export const questionCurves = (q: DecisionQuestionReport): Curves | null => {
  const t = q.training;
  if (!t) return null;
  return buildCurves(
    t.curves.map((c) => ({ label: `${c.init} ${lrLabel(c.lr)}`, kept: c.init === t.init && c.lr === t.lr, epochs: c.epochs })),
    t.bestEpoch,
  );
};

export const QUESTION_TYPE_LABEL: Record<DecisionQuestionReport["type"], string> = { noul: "yes / no", choice: "choice", score: "score" };

// ------------------------------------------------------------ SDK snippets

/**
 * The typed `router()` / `decision()` snippets call the deployed-model handles
 * (`client.router(..., candidates=)`, `client.decision(..., schema=)`), which aren't in a
 * release yet: the run page shows only `grad deploy` until they are.
 */
export const SHOW_SDK_SNIPPETS = false;

const pyString = (s: string): string => JSON.stringify(s);
const PY_KEYWORDS = new Set(
  "False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield".split(" "),
);

/**
 * A question's Pydantic field: its name when that is a Python identifier, else a cleaned
 * attribute with `alias=` carrying the trained name, so the schema (and the deployed
 * version's check) still sees `needs-escalation`.
 */
export const pyField = (name: string): { attr: string; alias: string | null } => {
  if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(name) && !PY_KEYWORDS.has(name)) return { attr: name, alias: null };
  const cleaned = (name.replace(/[^A-Za-z0-9_]/g, "_").replace(/^(\d)/, "_$1") || "field") + (PY_KEYWORDS.has(name) ? "_" : "");
  return { attr: cleaned, alias: name };
};
const pascal = (name: string): string =>
  name
    .split(/[^A-Za-z0-9]+/)
    .filter(Boolean)
    .map((w) => w[0]!.toUpperCase() + w.slice(1))
    .join("") || "Decision";

/** `router.select()` in Python, typed with this run's candidates. */
export const routerPython = (model: string, candidates: string[]): string =>
  [
    "from typing import Literal",
    "import grad",
    "",
    `Models = Literal[${candidates.map(pyString).join(", ")}]`,
    "",
    "client = grad.Grad()",
    `router = client.router(${pyString(model)}, candidates=Models)`,
    "",
    'pick = router.select([{"role": "user", "content": prompt}])',
    "pick.model        # one of Models; the fallback if the router is unavailable",
    "pick.probabilities",
  ].join("\n");

/** `router.select()` in TypeScript, typed with this run's candidates. */
export const routerTypeScript = (model: string, candidates: string[]): string =>
  [
    'import { Grad } from "@gradiated/grad";',
    'import { z } from "zod";',
    "",
    "const grad = new Grad();",
    `const router = grad.router(${JSON.stringify(model)}, {`,
    `  candidates: z.enum([${candidates.map((c) => JSON.stringify(c)).join(", ")}]),`,
    "});",
    "",
    'const pick = await router.select([{ role: "user", content: prompt }]);',
    "pick.model; // typed as the candidates",
  ].join("\n");

const options = (q: DecisionQuestionReport): string[] => q.options;

/** The trained questions as a Pydantic model: bool for yes/no, Literal for choice, bounded int for score. */
export const decisionPydantic = (name: string, questions: Record<string, DecisionQuestionReport>): string => {
  const cls = pascal(name);
  const lines = ["from typing import Literal", "from pydantic import BaseModel, Field", "", `class ${cls}(BaseModel):`];
  for (const [field, q] of Object.entries(questions)) {
    const { attr, alias } = pyField(field);
    const args = (...extra: string[]) => [...(alias ? [`alias=${pyString(alias)}`] : []), ...extra, ...(q.text ? [`description=${pyString(q.text)}`] : [])].join(", ");
    if (q.type === "noul") lines.push(`    ${attr}: bool = Field(${args()})`);
    else if (q.type === "choice") lines.push(`    ${attr}: Literal[${options(q).map(pyString).join(", ")}] = Field(${args()})`);
    else lines.push(`    ${attr}: int = Field(${args("ge=0", `le=${Math.max(0, options(q).length - 1)}`)})`);
  }
  if (Object.keys(questions).length === 0) lines.push("    pass");
  return lines.join("\n");
};

/** The trained questions as a Zod object. */
export const decisionZod = (name: string, questions: Record<string, DecisionQuestionReport>): string => {
  const lines = [`const ${pascal(name)} = z.object({`];
  for (const [field, q] of Object.entries(questions)) {
    const key = /^[A-Za-z_$][A-Za-z0-9_$]*$/.test(field) ? field : JSON.stringify(field);
    const describe = q.text ? `.describe(${JSON.stringify(q.text)})` : "";
    if (q.type === "noul") lines.push(`  ${key}: z.boolean()${describe},`);
    else if (q.type === "choice") lines.push(`  ${key}: z.enum([${options(q).map((o) => JSON.stringify(o)).join(", ")}])${describe},`);
    else lines.push(`  ${key}: z.number().int().min(0).max(${Math.max(0, options(q).length - 1)})${describe},`);
  }
  lines.push("});");
  return lines.join("\n");
};

export const decisionPython = (model: string, questions: Record<string, DecisionQuestionReport>): string => {
  const cls = pascal(model);
  const first = Object.keys(questions)[0];
  return [
    decisionPydantic(model, questions),
    "",
    "import grad",
    "",
    "client = grad.Grad()",
    `decision = client.decision(${pyString(model)}, schema=${cls})`,
    "r = decision.decide(state)   # a string, a dict or chat messages",
    ...(first ? [`r.${pyField(first).attr}`, pyField(first).alias ? `r.answers[${pyString(first)}].confidence` : `r.answers.${first}.confidence`] : []),
  ].join("\n");
};

export const decisionTypeScript = (model: string, questions: Record<string, DecisionQuestionReport>): string => {
  const cls = pascal(model);
  const first = Object.keys(questions)[0];
  return [
    'import { Grad } from "@gradiated/grad";',
    'import { z } from "zod";',
    "",
    decisionZod(model, questions),
    "",
    "const grad = new Grad();",
    `const decision = grad.decision(${JSON.stringify(model)}, { schema: ${cls} });`,
    "const r = await decision.decide(state);",
    ...(first ? [`r.${/^[A-Za-z_$][A-Za-z0-9_$]*$/.test(first) ? first : `[${JSON.stringify(first)}]`};`] : []),
  ].join("\n");
};

/** The model name a deploy would use by default: the run's name. */
export const deployName = (run: Pick<Run, "name">): string => run.name.replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^-+|-+$/g, "") || "model";

export const deployCommand = (run: Pick<Run, "id" | "name">): string => `grad deploy ${run.id} --model ${deployName(run)}`;

/** A decision answer as text (yes/no for booleans). */
export const answerText = (v: string | number | boolean): string => (v === true ? "yes" : v === false ? "no" : String(v));
