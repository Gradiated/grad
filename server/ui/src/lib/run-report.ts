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
 * The run page's typed `router()` / `decision()` snippets: they call the deployed-model handles
 * (`client.router(..., candidates=)`, `client.decision(..., schema=)`) released with `grad deploy`
 * in 0.2.0-alpha.20.
 */
export const SHOW_SDK_SNIPPETS = true;

const pyString = (s: string): string => JSON.stringify(s);
const PY_KEYWORDS = new Set(
  "False None True and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield".split(" "),
);

/**
 * Every question's Pydantic field, with attributes kept unique: names that clean to the same
 * attribute (`needs-escalation`, `needs_escalation`) get `_2`, `_3` ... and the trained name as alias.
 */
export const pyFields = (names: string[]): Map<string, { attr: string; alias: string | null }> => {
  const used = new Set<string>();
  const out = new Map<string, { attr: string; alias: string | null }>();
  for (const name of names) {
    const field = pyField(name);
    let attr = field.attr;
    for (let i = 2; used.has(attr); i++) attr = `${field.attr}_${i}`;
    used.add(attr);
    out.set(name, { attr, alias: attr === name ? null : name });
  }
  return out;
};

/**
 * BaseModel members a field can't shadow (Pydantic v2: `model_*` is its
 * namespace; the rest are its v1-compatible methods).
 */
const PYDANTIC_RESERVED = new Set(["copy", "dict", "json", "schema", "schema_json", "validate", "construct", "parse_obj", "parse_raw", "parse_file", "from_orm", "update_forward_refs"]);

const pyUsable = (attr: string) => /^[A-Za-z][A-Za-z0-9_]*$/.test(attr) && !PY_KEYWORDS.has(attr) && !PYDANTIC_RESERVED.has(attr) && !attr.startsWith("model_");

/**
 * A question's Pydantic field: its name when that is a usable attribute (an
 * identifier that is not a keyword, private-looking, or a BaseModel member),
 * else a cleaned attribute with `alias=` carrying the trained name, so the
 * schema (and the deployed version's check) still sees it.
 */
export const pyField = (name: string): { attr: string; alias: string | null } => {
  if (pyUsable(name)) return { attr: name, alias: null };
  // Pydantic keeps leading-underscore names private: an attribute never starts with one.
  let attr = name.replace(/[^A-Za-z0-9_]/g, "_").replace(/^_+/, "");
  if (!attr || /^[0-9]/.test(attr) || attr.startsWith("model_") || PYDANTIC_RESERVED.has(attr)) attr = `q_${attr}`;
  if (PY_KEYWORDS.has(attr)) attr = `${attr}_`;
  return { attr, alias: name };
};

/** Names the snippets import or declare: a schema class or const can't take one. */
const SNIPPET_NAMES = new Set(["Grad", "BaseModel", "Field", "Literal", "Annotated", "Models"]);

/** The schema's class name: a run name in PascalCase, prefixed when it would start with a digit, be a keyword or shadow a snippet name. */
const pascal = (name: string): string => {
  const joined =
    name
      .split(/[^A-Za-z0-9]+/)
      .filter(Boolean)
      .map((w) => w[0]!.toUpperCase() + w.slice(1))
      .join("") || "Decision";
  return /^[0-9]/.test(joined) || PY_KEYWORDS.has(joined) || SNIPPET_NAMES.has(joined) ? `Model${joined}` : joined;
};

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
    "const client = new Grad();",
    `const router = client.router(${JSON.stringify(model)}, {`,
    `  candidates: z.enum([${candidates.map((c) => JSON.stringify(c)).join(", ")}]),`,
    "});",
    "",
    'const pick = await router.select([{ role: "user", content: prompt }]);',
    "pick.model; // typed as the candidates",
  ].join("\n");

const options = (q: DecisionQuestionReport): string[] => q.options;

/** How a score question's scale is typed so the SDK's contract check accepts it. */
export type ScoreScale = { kind: "range"; lo: number; hi: number } | { kind: "ints"; values: number[] } | { kind: "ordinal"; names: string[] };

/** A level named by a number ("4", "1 - calm"): the number, as the SDKs read it. */
const NUMBERED = /^(-?[0-9]+(?:\.[0-9]+)?)\s*(?:[-\u2013\u2014:.)]\s+\S[\s\S]*|\s+\S[\s\S]*)?$/;
const leadingNumber = (text: string): number | null => {
  const m = NUMBERED.exec(text.trim());
  return m ? Number(m[1]) : null;
};

const consecutive = (nums: number[]): ScoreScale | null =>
  nums.length > 1 && nums.every((n, i) => Number.isInteger(n) && (i === 0 || n === nums[i - 1]! + 1)) ? { kind: "range", lo: nums[0]!, hi: nums[nums.length - 1]! } : null;

/**
 * The scale a score field needs. A schema-trained model's `levels` are its native values; without
 * them the SDK compares level names: numbered levels must number the field's values, and named
 * levels are an ordinal of those names. Unnumbered, unnamed levels take 0..K-1.
 */
export const scoreScale = (q: DecisionQuestionReport): ScoreScale => {
  const levels = (q as { levels?: (string | number)[] | null }).levels;
  if (levels?.length) {
    if (levels.every((v) => typeof v === "number")) return consecutive(levels as number[]) ?? { kind: "ints", values: levels as number[] };
    return { kind: "ordinal", names: levels.map(String) };
  }
  const text = q.optionText ?? {};
  const numbers = q.options.map((o) => leadingNumber(text[o] ?? o));
  if (numbers.every((n): n is number => n !== null)) {
    const range = consecutive(numbers);
    if (range) return range;
    // Sparse numbers ("1", "3", "5") are those ints, ascending as the SDKs read an int enum.
    if (numbers.every((n, i) => Number.isInteger(n) && (i === 0 || n > numbers[i - 1]!))) return { kind: "ints", values: numbers };
  }
  if (Object.keys(text).length === 0) return { kind: "ordinal", names: q.options };
  return { kind: "range", lo: 0, hi: q.options.length - 1 };
};

const describe = (field: string, q: DecisionQuestionReport): string => q.text ?? field;

/** The trained questions as a Pydantic model: bool for yes/no, Literal for choice, the trained scale for score. */
export const decisionPydantic = (name: string, questions: Record<string, DecisionQuestionReport>): string => {
  const cls = pascal(name);
  const body: string[] = [];
  let ordinal = false;
  const fields = pyFields(Object.keys(questions));
  for (const [field, q] of Object.entries(questions)) {
    const { attr, alias } = fields.get(field)!;
    const args = (...extra: string[]) => [...(alias ? [`alias=${pyString(alias)}`] : []), ...extra, `description=${pyString(describe(field, q))}`].join(", ");
    if (q.type === "noul") body.push(`    ${attr}: bool = Field(${args()})`);
    else if (q.type === "choice") body.push(`    ${attr}: Literal[${options(q).map(pyString).join(", ")}] = Field(${args()})`);
    else {
      const scale = scoreScale(q);
      if (scale.kind === "range") body.push(`    ${attr}: int = Field(${args(`ge=${scale.lo}`, `le=${scale.hi}`)})`);
      else if (scale.kind === "ints") body.push(`    ${attr}: Literal[${scale.values.join(", ")}] = Field(${args()})`);
      else {
        ordinal = true;
        body.push(`    ${attr}: Annotated[Literal[${scale.names.map(pyString).join(", ")}], grad.ordinal] = Field(${args()})`);
      }
    }
  }
  if (body.length === 0) body.push("    pass");
  return [ordinal ? "from typing import Annotated, Literal" : "from typing import Literal", "from pydantic import BaseModel, Field", ...(ordinal ? ["", "import grad"] : []), "", `class ${cls}(BaseModel):`, ...body].join("\n");
};

const tsIdentifier = /^[A-Za-z_$][A-Za-z0-9_$]*$/;
const tsAccess = (field: string): string => (tsIdentifier.test(field) ? `.${field}` : `[${JSON.stringify(field)}]`);

/** The trained questions as a Zod object (`grad.ordinal` marks ordered string levels). */
export const decisionZod = (name: string, questions: Record<string, DecisionQuestionReport>): string => {
  const lines = [`const ${pascal(name)} = z.object({`];
  for (const [field, q] of Object.entries(questions)) {
    // `__proto__:` (quoted or not) would set the prototype, not a field: compute it.
    const key = field === "__proto__" ? `[${JSON.stringify(field)}]` : tsIdentifier.test(field) ? field : JSON.stringify(field);
    const desc = `.describe(${JSON.stringify(describe(field, q))})`;
    if (q.type === "noul") lines.push(`  ${key}: z.boolean()${desc},`);
    else if (q.type === "choice") lines.push(`  ${key}: z.enum([${options(q).map((o) => JSON.stringify(o)).join(", ")}])${desc},`);
    else {
      const scale = scoreScale(q);
      if (scale.kind === "range") lines.push(`  ${key}: z.number().int().min(${scale.lo}).max(${scale.hi})${desc},`);
      else if (scale.kind === "ints") lines.push(`  ${key}: z.literal([${scale.values.join(", ")}])${desc},`);
      else lines.push(`  ${key}: grad.ordinal(z.enum([${scale.names.map((o) => JSON.stringify(o)).join(", ")}]))${desc},`);
    }
  }
  lines.push("});");
  return lines.join("\n");
};

export const decisionPython = (model: string, questions: Record<string, DecisionQuestionReport>): string => {
  const cls = pascal(model);
  const first = Object.keys(questions)[0];
  const schema = decisionPydantic(model, questions);
  return [
    schema,
    "",
    ...(schema.includes("\nimport grad\n") ? [] : ["import grad", ""]),
    "client = grad.Grad()",
    `decision = client.decision(${pyString(model)}, schema=${cls})`,
    "r = decision.decide(state)   # a string, a dict or chat messages",
    ...(first ? [`r.${pyFields(Object.keys(questions)).get(first)!.attr}`, pyFields(Object.keys(questions)).get(first)!.alias ? `r.answers[${pyString(first)}].confidence` : `r.answers.${first}.confidence`] : []),
  ].join("\n");
};

export const decisionTypeScript = (model: string, questions: Record<string, DecisionQuestionReport>): string => {
  const cls = pascal(model);
  const first = Object.keys(questions)[0];
  const schema = decisionZod(model, questions);
  return [
    schema.includes("grad.ordinal(") ? 'import { Grad, grad } from "@gradiated/grad";' : 'import { Grad } from "@gradiated/grad";',
    'import { z } from "zod";',
    "",
    schema,
    "",
    "const client = new Grad();",
    `const decision = client.decision(${JSON.stringify(model)}, { schema: ${cls} });`,
    "const r = await decision.decide(state);",
    ...(first ? [`r${tsAccess(first)}; // and r.answers${tsAccess(first)}?.confidence`] : []),
  ].join("\n");
};

/** The model name a deploy would use by default: the run's name. */
export const deployName = (run: Pick<Run, "name">): string => run.name.replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^-+|-+$/g, "") || "model";

export const deployCommand = (run: Pick<Run, "id" | "name">): string => `grad deploy ${run.id} --model ${deployName(run)}`;

/** A decision answer as text (yes/no for booleans). */
export const answerText = (v: string | number | boolean): string => (v === true ? "yes" : v === false ? "no" : String(v));
