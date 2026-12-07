import { useEffect, useMemo, useRef, useState } from "react";

import type { DecisionAnswer, DecisionQuestionReport, DecisionReport, Run, RunExample } from "@sdk/generated/models.js";

import { ChartCard, LineChart, type ChartColor, type ChartSeries } from "./chart.js";
import { IconClose } from "./icons.js";
import { Message } from "./record.js";
import { Badge, Banner, Card, Command, CopyButton, Empty, ErrorBanner, Kv, LoadMore, SearchBox, Segmented, Stat } from "./ui.js";
import { XYChart, type XYPoint } from "./xy-chart.js";
import { isTerminalRun, useApi } from "../lib/api.js";
import { int, num, pct, usd } from "../lib/format.js";
import { useDebounced, usePagedList } from "../lib/hooks.js";
import {
  answerText,
  decisionPython,
  decisionReportOf,
  decisionTypeScript,
  deployCommand,
  deployName,
  formatPoints,
  labelSourceOf,
  questionCurves,
  QUESTION_TYPE_LABEL,
  routerCandidates,
  routerCurves,
  routerFallback,
  routerHeadline,
  routerPython,
  routerReportOf,
  routerTypeScript,
  SHOW_SDK_SNIPPETS,
  type Curves,
  type ModelShape,
} from "../lib/run-report.js";
import { Link } from "../lib/router.js";

const COLORS: ChartColor[] = ["--chart-1", "--chart-2", "--chart-3", "--chart-4", "--chart-5"];

/** The recipe-aware part of a router or decision run's page (docs/RUN_REPORTS.md). */
export const ModelRunView = ({ run, shape }: { run: Run; shape: ModelShape }) => (
  <>
    {(run.evalReport?.warnings ?? []).map((w) => (
      <Banner key={w} tone="warn">
        {w}
      </Banner>
    ))}
    {shape === "router" ? <RouterView run={run} /> : <DecisionView run={run} />}
  </>
);

const waitingText = (run: Run, what: string): string =>
  !isTerminalRun(run) ? `${what} appear when the run finishes: the backbone encodes every prompt once, then the head trains in seconds.` : run.status === "completed" ? `This run recorded no ${what.toLowerCase()}.` : `The run ended before it recorded ${what.toLowerCase()}.`;

// ------------------------------------------------------------ router

const RouterView = ({ run }: { run: Run }) => {
  const report = run.evalReport;
  const r = routerReportOf(report);
  const candidates = routerCandidates(run);
  const fallback = routerFallback(run);
  const headline = routerHeadline(run);
  const ps = report?.paretoSummary;
  const done = run.status === "completed" && !!report;
  const training = r && r.training.curves.length > 0 ? r : null;
  return (
    <>
      {done && (
        <section className="card headline-card" aria-label="Result">
          <div className="card-body">
            {headline && <p className="headline">{headline}</p>}
            <div className="stats flat">
              <Stat label="Offload rate" value={pct(ps?.offloadRate, 0)} hint={fallback ? `away from ${fallback}` : undefined} />
              <Stat label="Cost saving" value={pct(ps?.costSavingsPct, 0)} hint={ps?.costSavingsPct === null ? "no prices" : undefined} />
              <Stat label="Quality drop" value={formatPoints(ps?.qualityDrop)} hint={ps?.qualityDropCi95?.length === 2 ? `95% CI ${formatPoints(ps.qualityDropCi95[0])} to ${formatPoints(ps.qualityDropCi95[1])}` : `target ≤ ${formatPoints(ps?.targetMaxDrop)}`} />
              <Stat label="Calibration error" value={num(ps?.ece, 3)} hint="ECE, held-out" />
              <Stat label="Held-out prompts" value={int(report?.evalExamples)} hint={report?.selectionExamples ? `+ ${int(report.selectionExamples)} to tune` : undefined} />
            </div>
          </div>
        </section>
      )}

      <div className="grid-2 report-grid">
        <Card title="What's being trained">
          <dl className="kv">
            <Kv label="Routes between" value={candidates.length ? <Chips items={candidates} highlight={fallback} /> : "—"} />
            <Kv label="Fallback" value={fallback ? <span className="mono">{fallback}</span> : "the best-scoring candidate"} />
            <Kv label="Backbone" value={<Backbone model={r?.backbone.model ?? run.resolvedConfig.model} layer={r?.backbone.layer ?? null} />} />
            <Kv label="Head" value={r ? headText(r.head) : "MLP"} />
            <Kv label="Labels" value={<LabelSource run={run} />} />
            {r && <Kv label="Records" value={<Records used={r.data.prompts.train + r.data.prompts.selection + r.data.prompts.report} unit="prompts" records={r.data.records} skipped={r.data.skipped} masked={r.data.maskedPairs} />} />}
            {r && <Kv label="Split" value={`${int(r.data.prompts.train)} train · ${int(r.data.prompts.selection)} tune · ${int(r.data.prompts.report)} held-out`} />}
          </dl>
        </Card>
        <CurvesCard curves={training ? routerCurves(training) : null} title="Training loss" note={training ? trainingNote(training.training) : waitingText(run, "Loss curves")} />
      </div>

      {done && (
        <div className="grid-2 report-grid">
          <ParetoCard run={run} />
          <Card title="Calibration">
            {r?.calibration ? (
              <XYChart
                title="Predicted vs observed success"
                diagonal
                xDomain={[0, 1]}
                yDomain={[0, 1]}
                xLabel="predicted success"
                yLabel="observed"
                formatX={(v) => v.toFixed(1)}
                formatY={(v) => v.toFixed(1)}
                series={[{ label: "all candidates", color: "var(--chart-1)", line: true, points: binPoints(r.calibration.all) }]}
              />
            ) : (
              <Empty title="No calibration data">{waitingText(run, "Calibration bins")}</Empty>
            )}
            <p className="small muted">Held-out prompts binned by predicted success; a calibrated router sits on the diagonal.</p>
          </Card>
        </div>
      )}

      {done && <CandidatesCard run={run} />}
      <ExamplesCard run={run} shape="router" />
      <DeployCard run={run} shape="router" />
    </>
  );
};

const headText = (head: { kind: string; [k: string]: unknown }): string => {
  const hidden = typeof head.hidden === "number" ? `, ${head.hidden} hidden` : "";
  return head.kind === "mlp" ? `MLP${hidden}` : head.kind === "residual_mlp" ? `Residual MLP per question${hidden}` : head.kind;
};

const trainingNote = (t: { bestEpoch: number | null; epochsRun: number; earlyStopped: boolean; lr: number | null; lrGrid: number[] }): string =>
  [
    t.bestEpoch !== null ? `Best epoch ${t.bestEpoch} kept` : null,
    t.earlyStopped ? `stopped early at ${t.epochsRun}` : `${t.epochsRun} epochs`,
    t.lrGrid.length > 1 && t.lr !== null ? `lr ${t.lr} picked from ${t.lrGrid.join(", ")}` : null,
  ]
    .filter(Boolean)
    .join(" · ");

const Chips = ({ items, highlight }: { items: string[]; highlight?: string | null }) => (
  <span className="chips">
    {items.map((m) => (
      <span key={m} className="chip mono" title={m === highlight ? "fallback" : undefined}>
        {m}
        {m === highlight && <span className="faint"> · fallback</span>}
      </span>
    ))}
  </span>
);

const Backbone = ({ model, layer }: { model: string; layer: number | null }) => (
  <span>
    <span className="mono">
      {model}
      {layer !== null ? `[:${layer}]` : ""}
    </span>
    <span className="faint"> · frozen</span>
  </span>
);

const LabelSource = ({ run }: { run: Run }) => {
  const source = labelSourceOf(run);
  if (source.kind === "score")
    return (
      <span>
        score <span className="mono">{source.score}</span> on the records
      </span>
    );
  if (source.kind === "judge")
    return (
      <span>
        a judge scoring {source.items} rubric item{source.items === 1 ? "" : "s"}
        {source.evalId && (
          <>
            {" "}
            (
            <Link className="link" href={`/evals/${encodeURIComponent(source.evalId)}`}>
              labeling eval
            </Link>
            )
          </>
        )}
      </span>
    );
  return <span>each record's only score</span>;
};

const SKIP_LABEL: Record<string, string> = {
  no_prompt: "no prompt",
  unscored: "no usable score",
  not_a_candidate: "other models only",
  unanswered: "no answers",
  too_long: "over max_seq_len",
};

const Records = ({ used, unit, records, skipped, masked }: { used: number; unit: string; records: number; skipped: Record<string, number>; masked?: number }) => {
  const dropped = Object.entries(skipped).filter(([, n]) => n > 0);
  return (
    <span>
      {int(used)} {unit} from {int(records)} records
      {dropped.length > 0 && <span className="faint"> · skipped {dropped.map(([k, n]) => `${int(n)} ${SKIP_LABEL[k] ?? k.replace(/_/g, " ")}`).join(", ")}</span>}
      {masked ? <span className="faint" title="Candidates without a score on a prompt are left out of its loss, not failures."> · {int(masked)} unscored pairs masked</span> : null}
    </span>
  );
};

const binPoints = (bins: { lo: number; hi: number; count: number; meanPredicted: number | null; meanObserved: number | null }[]): XYPoint[] =>
  bins.filter((b) => b.count > 0 && b.meanPredicted !== null && b.meanObserved !== null).map((b) => ({ x: b.meanPredicted!, y: b.meanObserved!, weight: b.count, label: `${int(b.count)} examples · predicted ${pct(b.meanPredicted)} · observed ${pct(b.meanObserved)}` }));

const ParetoCard = ({ run }: { run: Run }) => {
  const report = run.evalReport!;
  const ps = report.paretoSummary;
  const curve = report.paretoCurve ?? [];
  const priced = ps?.costSavingsPct !== null && ps?.costSavingsPct !== undefined;
  const xOf = (p: { costSavingsPct: number | null; offloadRate: number | null }) => (priced ? p.costSavingsPct : p.offloadRate);
  const pts = curve.flatMap((p) => (xOf(p) !== null && p.routedQuality !== null ? [{ x: xOf(p)!, y: p.routedQuality, label: `${priced ? "saves" : "offloads"} ${pct(xOf(p))} · quality ${num(p.routedQuality, 3)}` }] : [])).sort((a, b) => a.x - b.x);
  const oracle = report.baselines?.oracle as { quality?: number | null; costSavingsPct?: number | null; offloadRate?: number | null; cost_savings_pct?: number | null } | undefined;
  const fq = report.fallbackQuality ?? null;
  const ys = [...pts.map((p) => p.y), fq ?? 0, ps?.routedQuality ?? 0, (oracle?.quality as number | undefined) ?? 0];
  const lo = Math.max(0, Math.floor((Math.min(...ys) - 0.05) * 10) / 10);
  const hi = Math.min(1, Math.ceil((Math.max(...ys) + 0.02) * 10) / 10);
  const chosen = ps && xOf(ps) !== null && ps.routedQuality !== null ? [{ x: xOf(ps)!, y: ps.routedQuality, label: `chosen ${ps.threshold !== null ? `threshold ${num(ps.threshold, 3)}` : ps.lambda !== null && ps.lambda !== undefined ? `λ ${num(ps.lambda as number, 3)}` : "point"}`, color: "var(--green)" }] : [];
  const oracleX = oracle ? (priced ? (oracle.costSavingsPct ?? null) : (oracle.offloadRate ?? null)) : null;
  const oracleMark = oracle && oracleX !== null && typeof oracle.quality === "number" ? [{ x: oracleX, y: oracle.quality, label: "oracle (labels known)", color: "var(--chart-2)" }] : [];
  return (
    <Card title="Quality vs cost">
      <XYChart
        title="Routed quality against cost saving on held-out prompts"
        xDomain={[0, 1]}
        yDomain={[lo, hi > lo ? hi : lo + 0.1]}
        xLabel={priced ? "cost saving" : "offload rate"}
        yLabel="routed quality"
        formatX={(v) => `${Math.round(v * 100)}%`}
        formatY={(v) => v.toFixed(2)}
        series={[{ label: "router frontier", color: "var(--chart-1)", line: true, points: pts }]}
        marks={[...chosen, ...oracleMark]}
        hlines={fq !== null ? [{ y: fq, label: `${routerFallback(run) ?? "fallback"} alone`, color: "var(--faint)" }, ...(ps ? [{ y: fq - ps.targetMaxDrop, label: `max drop ${formatPoints(ps.targetMaxDrop)}`, color: "var(--red)" }] : [])] : []}
        empty="No held-out prompt was scored for every candidate."
      />
    </Card>
  );
};

const CandidatesCard = ({ run }: { run: Run }) => {
  const breakdown = run.evalReport?.candidateBreakdown ?? {};
  const fallback = routerFallback(run);
  const rows = Object.entries(breakdown);
  if (!rows.length) return null;
  return (
    <Card title="Per candidate" tight>
      <div className="table-wrap" tabIndex={0}>
        <table className="table">
          <thead>
            <tr>
              <th>Model</th>
              <th className="right">Success rate</th>
              <th className="right">Predicted</th>
              <th className="right">Routed share</th>
              <th className="right">Quality when routed</th>
              <th className="right">Cost / request</th>
              <th className="right">ECE</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([m, b]) => (
              <tr key={m}>
                <td className="mono">
                  {m} {m === fallback && <Badge>fallback</Badge>}
                </td>
                <td className="right num">{pct(b.meanQuality)}</td>
                <td className="right num muted">{pct(b.meanPredictedProb)}</td>
                <td className="right num">
                  {pct(b.routedShare)} <span className="faint">({int(b.routedCount)})</span>
                </td>
                <td className="right num">{num(b.routedQuality, 3)}</td>
                <td className="right num muted">{b.meanCostUsd === null ? "—" : usd(b.meanCostUsd)}</td>
                <td className="right num muted">{num(b.ece, 3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
};

// ------------------------------------------------------------ curves

const CurvesCard = ({ curves, title, note }: { curves: Curves | null; title: string; note: string }) => {
  const series: ChartSeries[] = useMemo(() => {
    if (!curves) return [];
    const runs = [...new Set(curves.series.map((s) => s.label.replace(/ (train|held-out)$/, "")))];
    const out: ChartSeries[] = curves.series.map((s) => {
      const color = COLORS[runs.indexOf(s.label.replace(/ (train|held-out)$/, "")) % COLORS.length]!;
      return { label: s.label.trim() || s.split, values: s.values, color, dashed: s.split === "selection", faint: !s.kept };
    });
    if (curves.bestEpoch !== null) {
      const kept = curves.series.find((s) => s.kept && s.split === "selection") ?? curves.series.find((s) => s.kept);
      const at = curves.epochs.indexOf(curves.bestEpoch);
      if (kept && at >= 0) out.push({ label: "best epoch", values: curves.epochs.map((_, i) => (i === at ? kept.values[i] ?? null : null)), color: "--red", sparse: true });
    }
    return out;
  }, [curves]);
  const legend = curves
    ? [
        { label: "train", color: "--chart-1" as ChartColor },
        ...(curves.series.some((s) => s.split === "selection") ? [{ label: "held-out (tune fold)", color: "--chart-1" as ChartColor, dashed: true }] : []),
        ...(curves.bestEpoch !== null ? [{ label: `best epoch ${curves.bestEpoch}`, color: "--red" as ChartColor }] : []),
      ]
    : undefined;
  return (
    <ChartCard title={title} legend={legend}>
      {curves && curves.epochs.length > 0 ? <LineChart x={curves.epochs} xLabel="epoch" series={series} format={(v) => num(v, 3)} /> : <Empty title="No loss curves yet">{note}</Empty>}
      {curves && curves.epochs.length > 0 && <p className="small muted chart-note">{note}</p>}
    </ChartCard>
  );
};

// ------------------------------------------------------------ decision

const DecisionView = ({ run }: { run: Run }) => {
  const report = run.evalReport;
  const d = decisionReportOf(report);
  const names = d ? Object.keys(d.questions) : [];
  const [picked, setPicked] = useState<string | null>(null);
  const question = picked && d?.questions[picked] ? picked : (names[0] ?? null);
  const heads = report?.heads ?? {};
  const accuracies = Object.values(heads).flatMap((h) => (typeof h?.accuracy === "number" ? [h.accuracy] : []));
  const done = run.status === "completed" && !!report;
  return (
    <>
      {done && (
        <div className="stats">
          <Stat label="Questions" value={int(names.length || Object.keys(heads).length)} />
          <Stat label="Mean accuracy" value={pct(accuracies.length ? accuracies.reduce((a, b) => a + b, 0) / accuracies.length : null)} hint="held-out" />
          <Stat label="Calibration error" value={num(report?.ece, 3)} hint="ECE, mean over questions" />
          <Stat label="Held-out records" value={int(report?.evalExamples)} hint={report?.selectionExamples ? `+ ${int(report.selectionExamples)} to tune` : undefined} />
        </div>
      )}

      <Card title="What's being trained">
        <dl className="kv">
          <Kv label="Backbone" value={<Backbone model={d?.backbone.model ?? run.resolvedConfig.model} layer={null} />} />
          <Kv label="Heads" value={d ? headText(d.head) : "Residual MLP per question"} />
          {d && <Kv label="Records" value={<Records used={d.data.records - Object.values(d.data.skipped).reduce((a, b) => a + b, 0)} unit="used" records={d.data.records} skipped={d.data.skipped} />} />}
        </dl>
        {d ? <SchemaTable report={d} /> : <Empty title="Questions appear when the run finishes">{waitingText(run, "The trained questions")}</Empty>}
      </Card>

      {d && question && (
        <section className="stack" aria-label="Per question">
          {names.length > 1 && <Segmented label="Question" value={question} onChange={setPicked} options={names.map((n) => ({ value: n, label: n }))} />}
          <QuestionDetail name={question} q={d.questions[question]!} head={heads[question] ?? null} />
        </section>
      )}

      <ExamplesCard run={run} shape="decision" questions={d?.questions ?? null} />
      <DeployCard run={run} shape="decision" />
    </>
  );
};

const SchemaTable = ({ report }: { report: DecisionReport }) => (
  <div className="table-wrap" tabIndex={0}>
    <table className="table">
      <thead>
        <tr>
          <th>Question</th>
          <th>Type</th>
          <th>Options</th>
          <th className="right">Train / held-out</th>
          <th>Labels (train)</th>
        </tr>
      </thead>
      <tbody>
        {Object.entries(report.questions).map(([name, q]) => (
          <tr key={name}>
            <td>
              <div className="mono">{name}</div>
              {q.text && <div className="small muted clamp-2">{q.text}</div>}
            </td>
            <td>
              <span className="chip">{QUESTION_TYPE_LABEL[q.type]}</span>
            </td>
            <td className="small">{q.type === "noul" ? "yes · no" : q.options.join(" · ")}</td>
            <td className="right num">
              {int(q.examples.train)} / {int(q.examples.report)}
            </td>
            <td>
              <LabelBars counts={q.labels.train} options={q.type === "noul" ? ["true", "false"] : q.options} />
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  </div>
);

const LabelBars = ({ counts, options }: { counts: Record<string, number>; options: string[] }) => {
  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  if (total === 0) return <span className="faint small">no labels</span>;
  const label = (o: string) => (o === "true" ? "yes" : o === "false" ? "no" : o);
  return (
    <div className="label-dist">
      <div className="label-bars" aria-hidden="true">
        {options.map((o, i) => (
          <span key={o} className="label-bar" style={{ flexGrow: counts[o] ?? 0, background: `var(${COLORS[i % COLORS.length]})` }} />
        ))}
      </div>
      <ul className="label-legend">
        {options.map((o, i) => (
          <li key={o}>
            <span className="dot" style={{ background: `var(${COLORS[i % COLORS.length]})` }} />
            <span className="mono">{label(o)}</span> <span className="num">{int(counts[o] ?? 0)}</span> <span className="faint">({pct(total ? (counts[o] ?? 0) / total : null, 0)})</span>
          </li>
        ))}
      </ul>
    </div>
  );
};

type HeadReport = NonNullable<NonNullable<Run["evalReport"]>["heads"]>[string];

const QuestionDetail = ({ name, q, head }: { name: string; q: DecisionQuestionReport; head: HeadReport | null }) => {
  const curves = questionCurves(q);
  const t = q.training;
  const zero = (head?.zero_shot ?? head?.zeroShot) as { accuracy?: number | null; auroc?: number | null; macroF1?: number | null; macro_f1?: number | null } | undefined;
  const confusion = head?.confusionMatrix;
  const perOption = Object.entries(head?.perOption ?? {});
  return (
    <>
      <div className="grid-2 report-grid">
        <CurvesCard
          curves={curves}
          title={`Training loss · ${name}`}
          note={
            t
              ? [`${t.init === "residual" ? "Residual init (starts at zero-shot linden-1)" : "Cold start"} kept`, t.bestEpoch === 0 ? "the zero-shot state was best" : t.bestEpoch !== null ? `best epoch ${t.bestEpoch}` : null, t.earlyStopped ? `stopped early at ${t.epochsRun}` : null].filter(Boolean).join(" · ")
              : "No training answers: this question answers zero-shot."
          }
        />
        <Card title={`Results · ${name}`}>
          {head ? (
            <div className="stack">
              <div className="stats flat">
                <Stat label="Accuracy" value={pct(head.accuracy)} hint={zero?.accuracy !== undefined && zero.accuracy !== null ? `zero-shot ${pct(zero.accuracy)}` : undefined} />
                {q.type === "noul" ? <Stat label="AUC" value={num(head.auroc as number | null | undefined, 3)} hint={zero?.auroc != null ? `zero-shot ${num(zero.auroc, 3)}` : undefined} /> : <Stat label="Macro F1" value={num(head.macroF1, 3)} hint={(zero?.macroF1 ?? zero?.macro_f1) != null ? `zero-shot ${num((zero?.macroF1 ?? zero?.macro_f1) as number, 3)}` : undefined} />}
                {q.type === "score" ? <Stat label="MAE" value={num(head.mae, 3)} hint="levels" /> : q.type === "noul" ? <Stat label="Brier" value={num(head.brier, 3)} /> : null}
                <Stat label="ECE" value={num(head.ece, 3)} hint={`T = ${num(head.temperature, 3)}`} />
              </div>
              {confusion && <Confusion labels={confusion.labels} matrix={confusion.matrix} />}
              {perOption.length > 0 && (
                <table className="table flat">
                  <thead>
                    <tr>
                      <th>Option</th>
                      <th className="right">Precision</th>
                      <th className="right">Recall</th>
                      <th className="right">F1</th>
                      <th className="right">Support</th>
                    </tr>
                  </thead>
                  <tbody>
                    {perOption.map(([o, m]) => (
                      <tr key={o}>
                        <td className="mono">{o}</td>
                        <td className="right num">{num(m.precision, 3)}</td>
                        <td className="right num">{num(m.recall, 3)}</td>
                        <td className="right num">{num(m.f1, 3)}</td>
                        <td className="right num muted">{int(m.support)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          ) : (
            <Empty title="No held-out answers">This question had no answers in the held-out report fold.</Empty>
          )}
        </Card>
      </div>
      {q.calibration && (
        <Card title={`Calibration · ${name}`}>
          <XYChart
            title={`Calibration of ${name}`}
            diagonal
            xDomain={[0, 1]}
            yDomain={[0, 1]}
            xLabel={q.type === "noul" ? "predicted P(yes)" : "confidence"}
            yLabel={q.type === "noul" ? "observed yes" : "observed accuracy"}
            formatX={(v) => v.toFixed(1)}
            formatY={(v) => v.toFixed(1)}
            series={[{ label: name, color: "var(--chart-1)", line: true, points: binPoints(q.calibration) }]}
          />
        </Card>
      )}
    </>
  );
};

const Confusion = ({ labels, matrix }: { labels: string[]; matrix: number[][] }) => {
  const max = Math.max(1, ...matrix.flat());
  return (
    <div className="table-wrap confusion" tabIndex={0}>
      <table className="table flat">
        <caption className="small muted">Rows: label · columns: predicted</caption>
        <thead>
          <tr>
            <th />
            {labels.map((l) => (
              <th key={l} className="right mono">
                {l}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => (
            <tr key={labels[i] ?? i}>
              <th className="mono">{labels[i]}</th>
              {row.map((n, j) => (
                <td key={j} className={`right num${i === j ? " diag" : ""}`} style={{ background: n ? `color-mix(in srgb, var(${i === j ? "--green" : "--red"}) ${Math.round(8 + (n / max) * 40)}%, transparent)` : undefined }}>
                  {int(n)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
};

// ------------------------------------------------------------ examples

type Filter = "all" | "disagree" | "cheap" | "strong" | "quality_lost" | "wrong" | "low_confidence";

const ROUTER_FILTERS: { value: Filter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "disagree", label: "Disagreed with labels" },
  { value: "cheap", label: "Sent to cheaper" },
  { value: "strong", label: "Sent to fallback" },
  { value: "quality_lost", label: "Lost quality" },
];

const DECISION_FILTERS: { value: Filter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "wrong", label: "Wrong" },
  { value: "low_confidence", label: "Low confidence" },
];

const PAGE = 50;

const ExamplesCard = ({ run, shape, questions }: { run: Run; shape: ModelShape; questions?: Record<string, DecisionQuestionReport> | null }) => {
  const { client } = useApi();
  const [filter, setFilter] = useState<Filter>("all");
  const [q, setQ] = useState("");
  const [question, setQuestion] = useState("");
  const [cls, setCls] = useState("");
  const [open, setOpen] = useState<RunExample | null>(null);
  const search = useDebounced(q.trim());
  const total = useRef<number | null>(null);
  const [available, setAvailable] = useState<boolean | null>(null);
  const finished = run.status === "completed";
  const list = usePagedList(
    async (cursor, signal) => {
      if (!finished) return { data: [] as RunExample[], nextCursor: null };
      const page = await client.listRunExamples(
        run.id,
        { limit: PAGE, ...(cursor ? { cursor } : {}), ...(search ? { q: search } : {}), ...(filter !== "all" ? { filter } : {}), ...(question ? { question } : {}), ...(question && cls ? { class: cls } : {}) },
        { signal },
      );
      if (!cursor) {
        total.current = page.total;
        setAvailable(page.available);
      }
      return page;
    },
    [run.id, finished, search, filter, question, cls],
  );
  const fallback = routerFallback(run);
  const candidates = routerCandidates(run);
  const qNames = Object.keys(questions ?? {});
  const options = question && questions?.[question] ? (questions[question]!.type === "noul" ? ["true", "false"] : questions[question]!.options) : [];
  const filters = shape === "router" ? ROUTER_FILTERS : DECISION_FILTERS;
  const narrowed = filter !== "all" || !!search || !!question;

  return (
    <Card title={shape === "router" ? "What it learned · held-out prompts" : "Decisions it makes · held-out states"} count={list.items.length && total.current !== null ? int(total.current) : undefined} tight>
      {!finished || available === false ? (
        <Empty title="No examples yet">{waitingText(run, "Examples")}</Empty>
      ) : (
        <>
          <div className="toolbar examples-toolbar">
            <Segmented label="Filter examples" value={filter} onChange={setFilter} options={filters} />
            {shape === "decision" && qNames.length > 0 && (
              <>
                <select className="input select-sm" aria-label="Question" value={question} onChange={(e) => (setQuestion(e.target.value), setCls(""))}>
                  <option value="">Every question</option>
                  {qNames.map((n) => (
                    <option key={n} value={n}>
                      {n}
                    </option>
                  ))}
                </select>
                {question && (
                  <select className="input select-sm" aria-label="Label" value={cls} onChange={(e) => setCls(e.target.value)}>
                    <option value="">Every label</option>
                    {options.map((o) => (
                      <option key={o} value={o}>
                        {o}
                      </option>
                    ))}
                  </select>
                )}
              </>
            )}
            <SearchBox value={q} onChange={setQ} placeholder="Search prompts" label="Search examples" />
          </div>
          <ErrorBanner error={list.error} onRetry={list.reload} />
          <div className="table-wrap" tabIndex={0}>
            <table className="table examples-table">
              <thead>
                {shape === "router" ? (
                  <tr>
                    <th>Prompt</th>
                    {candidates.map((m) => (
                      <th key={m} className="right" title={m}>
                        <span className="mono truncate cand-head">{m}</span>
                        <span className="faint small">label · predicted</span>
                      </th>
                    ))}
                    <th>Router picks</th>
                    <th>Verdict</th>
                  </tr>
                ) : (
                  <tr>
                    <th>State</th>
                    <th>Answers (label → predicted)</th>
                    <th className="right">Lowest confidence</th>
                  </tr>
                )}
              </thead>
              <tbody>
                {list.loading && !list.items.length && (
                  <tr>
                    <td colSpan={candidates.length + 3}>
                      <div className="skeleton" />
                    </td>
                  </tr>
                )}
                {list.items.map((e) => (
                  <tr key={e.id} className="clickable" onClick={(ev) => !(ev.target as HTMLElement).closest("button, a") && setOpen(e)}>
                    <td className="example-text">
                      <button type="button" className="link-button clamp-2" onClick={() => setOpen(e)}>
                        {preview(e)}
                      </button>
                    </td>
                    {shape === "router" ? <RouterCells e={e} candidates={candidates} fallback={fallback} /> : <DecisionCells e={e} question={question} />}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {!list.loading && !list.error && list.items.length === 0 && <Empty title={narrowed ? "No matching examples" : "No examples"}>{narrowed ? "Try another filter or search." : "This run recorded no held-out examples."}</Empty>}
          <LoadMore list={list} label="More examples" />
        </>
      )}
      {open && <ExampleDialog example={open} shape={shape} candidates={candidates} fallback={fallback} onClose={() => setOpen(null)} />}
    </Card>
  );
};

const preview = (e: RunExample): string => {
  const user = [...e.messages].reverse().find((m) => m.role === "user") ?? e.messages[e.messages.length - 1];
  return user?.content.slice(0, 400) || e.recordId || e.id;
};

const RouterCells = ({ e, candidates, fallback }: { e: RunExample; candidates: string[]; fallback: string | null }) => {
  const r = e.router;
  if (!r) return <td colSpan={candidates.length + 2} />;
  return (
    <>
      {candidates.map((m) => (
        <td key={m} className="right num">
          {m in r.scores ? <span>{num(r.scores[m], 2)}</span> : <span className="faint" title="Not scored: masked in training">—</span>}
          <span className="faint"> · {pct(r.probabilities[m], 0)}</span>
        </td>
      ))}
      <td>
        <span className="mono">{r.pick}</span>
        {r.pick === fallback ? <span className="faint small"> fallback</span> : null}
      </td>
      <td>
        <Verdict r={r} />
      </td>
    </>
  );
};

const Verdict = ({ r }: { r: NonNullable<RunExample["router"]> }) => (
  <span className="actions-nowrap">
    {r.qualityKept === false ? <Badge tone="red">quality lost</Badge> : r.qualityKept ? <Badge tone="green">quality kept</Badge> : <Badge>unscored</Badge>}
    {r.cheaper ? <Badge tone="blue">cheaper</Badge> : null}
    {r.oracle !== null && r.oracle !== r.pick ? <Badge tone="amber" title={`The labels favour ${r.oracle}`}>disagrees</Badge> : null}
  </span>
);

const DecisionCells = ({ e, question }: { e: RunExample; question: string }) => {
  const answers = Object.entries(e.decision?.answers ?? {}).filter(([n]) => !question || n === question);
  const lowest = Math.min(...answers.map(([, a]) => a.confidence));
  return (
    <>
      <td>
        <span className="answers">
          {answers.map(([n, a]) => (
            <span key={n} className={`answer ${a.correct ? "ok" : "bad"}`} title={n}>
              <span className="faint">{n}</span> {answerText(a.gold)}
              {!a.correct && <> → {answerText(a.predicted)}</>}
            </span>
          ))}
        </span>
      </td>
      <td className="right num">{answers.length ? pct(lowest, 0) : "—"}</td>
    </>
  );
};

const ExampleDialog = ({ example, shape, candidates, fallback, onClose }: { example: RunExample; shape: ModelShape; candidates: string[]; fallback: string | null; onClose: () => void }) => {
  const close = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    close.current?.focus();
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, [onClose]);
  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="dialog dialog-wide example-dialog" role="dialog" aria-modal="true" aria-labelledby="example-title">
        <div className="dialog-head">
          <h2 id="example-title">
            Example <span className="mono faint">{example.recordId ?? example.id}</span>
          </h2>
          <button ref={close} type="button" className="btn ghost sm" onClick={onClose} aria-label="Close">
            <IconClose />
          </button>
        </div>
        {example.truncated && <Banner tone="info">Long messages are shortened in run reports; the full record is in the dataset.</Banner>}
        {shape === "router" && example.router ? <RouterPrediction r={example.router} candidates={candidates} fallback={fallback} /> : <DecisionPrediction answers={example.decision?.answers ?? {}} />}
        <div className="section-label">{shape === "router" ? "Prompt" : "State"}</div>
        <div className="record example-messages">
          {example.messages.map((m, i) => (
            <Message key={i} role={m.role} text={m.content} />
          ))}
          {example.messages.length === 0 && <span className="faint">No text recorded.</span>}
        </div>
      </div>
    </div>
  );
};

const RouterPrediction = ({ r, candidates, fallback }: { r: NonNullable<RunExample["router"]>; candidates: string[]; fallback: string | null }) => (
  <div className="stack">
    <Verdict r={r} />
    <table className="table flat">
      <thead>
        <tr>
          <th>Model</th>
          <th className="right">Label (score)</th>
          <th className="right">Predicted success</th>
          <th />
        </tr>
      </thead>
      <tbody>
        {candidates.map((m) => (
          <tr key={m}>
            <td className="mono">{m}</td>
            <td className="right num">{m in r.scores ? num(r.scores[m], 3) : <span className="faint">unscored</span>}</td>
            <td className="right num">{pct(r.probabilities[m])}</td>
            <td className="actions-nowrap">
              {m === r.pick && <Badge tone="accent">router pick</Badge>}
              {m === r.oracle && <Badge tone="green">best by labels</Badge>}
              {m === fallback && <Badge>fallback</Badge>}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  </div>
);

const DecisionPrediction = ({ answers }: { answers: Record<string, DecisionAnswer> }) => (
  <table className="table flat">
    <thead>
      <tr>
        <th>Question</th>
        <th>Label</th>
        <th>Predicted</th>
        <th>Probabilities</th>
      </tr>
    </thead>
    <tbody>
      {Object.entries(answers).map(([n, a]) => (
        <tr key={n}>
          <td className="mono">{n}</td>
          <td>{answerText(a.gold)}</td>
          <td>
            {answerText(a.predicted)} {a.correct ? <Badge tone="green">right</Badge> : <Badge tone="red">wrong</Badge>}
          </td>
          <td>
            <ProbBars probs={a.probabilities} />
          </td>
        </tr>
      ))}
    </tbody>
  </table>
);

const ProbBars = ({ probs }: { probs: Record<string, number> }) => (
  <span className="prob-bars">
    {Object.entries(probs)
      .sort((a, b) => b[1] - a[1])
      .map(([o, p]) => (
        <span key={o} className="prob-bar">
          <span className="mono small">{answerText(o === "true" ? true : o === "false" ? false : o)}</span>
          <span className="track">
            <span style={{ width: `${Math.round(p * 100)}%` }} />
          </span>
          <span className="num small">{pct(p, 0)}</span>
        </span>
      ))}
  </span>
);

// ------------------------------------------------------------ deploy

const DeployCard = ({ run, shape }: { run: Run; shape: ModelShape }) => {
  const [lang, setLang] = useState<"python" | "typescript">("python");
  const name = deployName(run);
  const d = decisionReportOf(run.evalReport);
  const code = !SHOW_SDK_SNIPPETS ? null : shape === "router" ? (lang === "python" ? routerPython(name, routerCandidates(run)) : routerTypeScript(name, routerCandidates(run))) : d ? (lang === "python" ? decisionPython(name, d.questions) : decisionTypeScript(name, d.questions)) : null;
  const ready = run.status === "completed" && !!run.artifactId;
  return (
    <Card title="Deploy" actions={SHOW_SDK_SNIPPETS ? <Segmented label="Language" value={lang} onChange={setLang} options={[{ value: "python", label: "Python" }, { value: "typescript", label: "TypeScript" }]} /> : undefined}>
      <div className="stack">
        {ready ? (
          <>
            <p className="small muted">Deploy publishes this run's artifact on Gradiated Cloud as a version of a model and makes it live.</p>
            <Command cmd={deployCommand(run)} />
          </>
        ) : (
          <p className="small muted">{isTerminalRun(run) ? "This run has no artifact to deploy." : "Deploy becomes available when the run completes."}</p>
        )}
        {code && (
          <div className="code-wrap">
            <pre className="code" tabIndex={0}>
              {code}
            </pre>
            <CopyButton text={code} label="Copy code" />
          </div>
        )}
      </div>
    </Card>
  );
};

