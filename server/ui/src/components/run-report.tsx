import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";

import type { DecisionAnswer, DecisionQuestionReport, DecisionReport, Run, RunExample } from "@sdk/generated/models.js";

import { LineChart, type ChartColor, type ChartSeries } from "./chart.js";
import { IconClose, IconInfo } from "./icons.js";
import { Message } from "./record.js";
import { Badge, Banner, Card, CopyButton, Empty, ErrorBanner, SearchBox, Segmented } from "./ui.js";
import { EmptyChart, XYChart, type XYMark, type XYPoint } from "./xy-chart.js";
import { errorMessage, isTerminalRun, useApi } from "../lib/api.js";
import { int, num, pct } from "../lib/format.js";
import { useDebounced, usePagedList } from "../lib/hooks.js";
import {
  answerText,
  decisionReportOf,
  niceAxis,
  perTaskUsd,
  questionCurves,
  routerCandidates,
  routerCurves,
  routerFallback,
  routerHeadline,
  routerReportOf,
  sig,
  yesNoAsConfidence,
  type CalibrationBin,
  type Curves,
  type ModelShape,
} from "../lib/run-report.js";

const COLORS: ChartColor[] = ["--chart-1", "--chart-2", "--chart-3", "--chart-4", "--chart-5"];

export interface RecordedLossPoint {
  step: number;
  loss: number;
  evalLoss: number | null;
}

/** The recipe-aware part of a router or decision run's page (docs/RUN_REPORTS.md). */
export const ModelRunView = ({
  run,
  shape,
  recordedLoss = [],
}: {
  run: Run;
  shape: ModelShape;
  recordedLoss?: RecordedLossPoint[];
}) => (
  <>
    {(run.evalReport?.warnings ?? []).map((w) => (
      <Banner key={w} tone="warn">
        {w}
      </Banner>
    ))}
    {shape === "router" ? <RouterView run={run} recordedLoss={recordedLoss} /> : <DecisionView run={run} />}
    {run.status === "completed" && <ExamplesCard run={run} shape={shape} questions={decisionReportOf(run.evalReport)?.questions ?? null} />}
  </>
);

const emptyChartLabel = (run: Run): string => (!isTerminalRun(run) ? "Appears when training finishes" : "No data");

const waitingExamplesText = (run: Run): string =>
  !isTerminalRun(run)
    ? "Examples appear when the run finishes: the backbone encodes every prompt once, then the head trains in seconds."
    : run.status === "completed"
      ? "This run recorded no examples."
      : "The run ended before it recorded examples.";

// ------------------------------------------------------------ info tooltips & training blocks

const InfoTip = ({ children }: { children: ReactNode }) => (
  <span className="info-tip">
    <button type="button" className="info-tip-btn" aria-label="What this shows">
      <IconInfo />
    </button>
    <span className="info-tip-pop" role="tooltip">
      {children}
    </span>
  </span>
);

const TipKey = ({ mark, children }: { mark: "solid" | "dashed" | "dot" | "faint" | "diagonal"; children: ReactNode }) => (
  <span className="info-tip-key">
    <span className="info-tip-mark" aria-hidden="true">
      {mark === "dot" ? <span className="info-tip-dot" /> : <span className={`info-tip-line ${mark}`} />}
    </span>
    <span>{children}</span>
  </span>
);

const LossInfo = ({ who, best, discarded }: { who: string; best: boolean; discarded: string | null }) => (
  <>
    <strong className="info-tip-title">Did the {who} learn, or just memorise?</strong>
    <span className="info-tip-keys">
      <TipKey mark="solid">Train loss: error on examples it learned from</TipKey>
      <TipKey mark="dashed">Validation loss: error on the epoch-selection split</TipKey>
      {best && <TipKey mark="dot">Best epoch: the version we kept</TipKey>}
      {discarded && <TipKey mark="faint">Discarded runs: {discarded}</TipKey>}
    </span>
    <span className="info-tip-note">Both lines should fall. If validation loss starts rising while train loss keeps falling, it's memorising, so we keep the epoch where validation loss was lowest.</span>
  </>
);

const CalibrationInfo = ({ title, line }: { title: string; line: string }) => (
  <>
    <strong className="info-tip-title">{title}</strong>
    <span className="info-tip-keys">
      <TipKey mark="solid">{line}</TipKey>
      <TipKey mark="diagonal">Perfect: actual equals predicted</TipKey>
    </span>
    <span className="info-tip-note">The closer the two lines, the better.</span>
  </>
);

const HeadTip = ({ children, tip }: { children: ReactNode; tip: ReactNode }) => (
  <span className="head-tip">
    {children}
    <InfoTip>{tip}</InfoTip>
  </span>
);

const TrainingBlock = ({ title, note, info, children }: { title: ReactNode; note?: ReactNode; info?: ReactNode; children: ReactNode }) => (
  <div className="training-block">
    <h3 className="training-block-title">
      {title}
      {info && <InfoTip>{info}</InfoTip>}
    </h3>
    {note && <p className="small muted training-block-note">{note}</p>}
    <div className="training-block-body">{children}</div>
  </div>
);

// ------------------------------------------------------------ router

const RouterView = ({ run, recordedLoss }: { run: Run; recordedLoss: RecordedLossPoint[] }) => {
  const report = run.evalReport;
  const done = run.status === "completed" && !!report;
  const hasDiagnostics = done && !!(report.paretoCurve?.length || report.paretoSummary || Object.keys(report.candidateBreakdown ?? {}).length);
  return (
    <>
      {hasDiagnostics && <ParetoCard run={run} />}
      {done && <ByModelCard run={run} />}
      <RouterTrainingCard run={run} recordedLoss={recordedLoss} />
    </>
  );
};

const RouterTrainingCard = ({ run, recordedLoss }: { run: Run; recordedLoss: RecordedLossPoint[] }) => {
  const r = routerReportOf(run.evalReport);
  const training = r?.training;
  const curves = r && training && training.curves.length > 0 ? routerCurves(r) : null;
  const showEpochCurves = !!(curves && curves.epochs.length > 0);
  const showStepFallback = !showEpochCurves && recordedLoss.length > 0;

  return (
    <Card title="Training">
      <div className="training-grid">
        {showStepFallback ? (
          <RecordedLossBlock points={recordedLoss} />
        ) : (
          <CurvesBlock
            title="Loss"
            curves={showEpochCurves ? curves : null}
            emptyLabel={isTerminalRun(run) ? "No training loss was recorded for this run." : "Waiting for training loss"}
            info={
              training && showEpochCurves ? (
                <LossInfo who="router" best={training.bestEpoch !== null} discarded={training.lrGrid.length > 1 ? "other learning rates tried" : null} />
              ) : undefined
            }
          />
        )}
        <TrainingBlock
          title="Calibration"
          info={r?.calibration ? <CalibrationInfo title="Can you trust the predicted scores?" line="Actual score, for prompts grouped by predicted score" /> : undefined}
        >
          {r?.calibration ? (
            <Reliability bins={r.calibration.all} xLabel="Predicted score" yLabel="Actual score" />
          ) : (
            <EmptyChart label={emptyChartLabel(run)} xLabel="Predicted score" yLabel="Actual score" />
          )}
        </TrainingBlock>
      </div>
    </Card>
  );
};

const RecordedLossBlock = ({ points }: { points: RecordedLossPoint[] }) => {
  const x = useMemo(() => points.map((p) => p.step), [points]);
  const hasEval = useMemo(() => points.some((p) => p.evalLoss !== null), [points]);
  const single = points.length === 1;
  const series: ChartSeries[] = useMemo(
    () => [
      { label: "train loss", values: points.map((p) => p.loss), color: "--chart-1", sparse: single },
      ...(hasEval ? [{ label: "eval loss", values: points.map((p) => p.evalLoss), color: "--chart-2" as const, dashed: true, sparse: true }] : []),
    ],
    [points, hasEval, single],
  );
  return (
    <TrainingBlock title="Loss" note="Recorded training steps">
      <LineChart x={x} xLabel="step" series={series} format={(v) => num(v, 3)} height={210} />
      <div className="chart-legend">
        <span className="key">
          <span className="swatch" style={{ borderColor: "var(--chart-1)" }} />
          Train loss
        </span>
        {hasEval && (
          <span className="key">
            <span className="swatch dashed" style={{ borderColor: "var(--chart-2)" }} />
            Eval loss
          </span>
        )}
      </div>
    </TrainingBlock>
  );
};

const ParetoCard = ({ run }: { run: Run }) => {
  const report = run.evalReport!;
  const ps = report.paretoSummary;
  const curve = report.paretoCurve ?? [];
  const fallback = routerFallback(run);
  const breakdown = Object.entries(report.candidateBreakdown ?? {});
  const headline = routerHeadline(run);
  const fallbackCost = breakdown.find(([m]) => m === fallback)?.[1]?.meanCostUsd ?? null;

  // Priced runs plot avg task cost; unpriced ones plot traffic moved off the fallback.
  const priced = fallbackCost !== null && ps?.costSavingsPct !== null && ps?.costSavingsPct !== undefined;
  const xOf = (p: { costSavingsPct: number | null; offloadRate: number | null }) =>
    priced ? (p.costSavingsPct === null ? null : fallbackCost! * (1 - p.costSavingsPct)) : p.offloadRate;

  const pointTitle = (p: { offloadRate: number | null; routedShares?: Record<string, number> | null | undefined }, chosen = false): string | undefined => {
    if (chosen) return "Chosen point: where the router runs";
    const only = Object.entries(p.routedShares ?? {}).find(([, s]) => s >= 0.999)?.[0];
    const single =
      only ??
      (p.offloadRate === 0 ? fallback : p.offloadRate === 1 && breakdown.length === 2 ? breakdown.find(([m]) => m !== fallback)?.[0] : null);
    return single ? `All tasks routed to ${single}` : undefined;
  };

  const tooltipRowsFor = (x: number, y: number, p: { costSavingsPct: number | null; offloadRate: number | null }): [string, string][] => [
    ...(priced
      ? ([
          ["Avg task cost", perTaskUsd(x)],
          ["Cost saved", pct(p.costSavingsPct, 0)],
        ] as [string, string][])
      : []),
    ["Traffic moved", pct(p.offloadRate, 0)],
    ["Avg score", sig(y)],
  ];

  const pts: XYPoint[] = curve
    .flatMap((p) => {
      const x = xOf(p);
      if (x === null || !Number.isFinite(x) || p.routedQuality === null || !Number.isFinite(p.routedQuality)) return [];
      const shareMap = (p as unknown as { routedShares?: Record<string, number> | null }).routedShares;
      return [
        {
          x,
          y: p.routedQuality,
          label: `${priced ? perTaskUsd(x) : pct(x, 0)} · score ${sig(p.routedQuality)}`,
          tooltipTitle: pointTitle({ offloadRate: p.offloadRate, routedShares: shareMap }),
          tooltipRows: tooltipRowsFor(x, p.routedQuality, p),
        },
      ];
    })
    .sort((a, b) => a.x - b.x);

  const modelMarks: XYMark[] = breakdown.flatMap(([model, b]) => {
    if (b.meanQuality === null || !Number.isFinite(b.meanQuality)) return [];
    // When unpriced with >2 candidates, all non-fallback models share x = 1 and would overlap; keep only the fallback mark.
    if (!priced && breakdown.length > 2 && model !== fallback) return [];
    const x = priced ? b.meanCostUsd : model === fallback ? 0 : 1;
    if (x === null || !Number.isFinite(x)) return [];
    return [
      {
        x,
        y: b.meanQuality,
        label: model,
        textLabel: model,
        color: "var(--muted)",
        radius: 4,
        inLegend: false,
        tooltipTitle: model === fallback ? `${model} (fallback)` : model,
        tooltipRows: [
          ...(priced ? ([["Avg task cost", perTaskUsd(x)]] as [string, string][]) : []),
          ["Avg score", sig(b.meanQuality)],
          ["Share of traffic", pct(b.routedShare, 0)],
        ],
      },
    ];
  });

  const chosenX = ps ? xOf(ps) : null;
  const chosenMark: XYMark[] =
    ps && chosenX !== null && Number.isFinite(chosenX) && ps.routedQuality !== null && Number.isFinite(ps.routedQuality)
      ? [
          {
            x: chosenX,
            y: ps.routedQuality,
            label: "Chosen point",
            color: "var(--green)",
            radius: 6,
            inLegend: true,
            tooltipTitle: "Chosen point: where the router runs",
            tooltipRows: tooltipRowsFor(chosenX, ps.routedQuality, ps),
          },
        ]
      : [];

  const xs = [...pts.map((p) => p.x), ...modelMarks.map((m) => m.x), ...chosenMark.map((m) => m.x)];
  const ys = [...pts.map((p) => p.y), ...modelMarks.map((m) => m.y), ...chosenMark.map((m) => m.y)];

  const hasPoints = pts.length > 0;
  const logCost = hasPoints && priced && Math.min(...xs) > 0 && Math.max(...xs) / Math.min(...xs) > 30;
  const xAxis = hasPoints && priced && !logCost ? niceAxis(xs, 0.08) : null;
  const logTicks =
    logCost
      ? Array.from(
          { length: Math.ceil(Math.log10(Math.max(...xs))) - Math.floor(Math.log10(Math.min(...xs))) + 1 },
          (_, i) => 10 ** (Math.floor(Math.log10(Math.min(...xs))) + i),
        )
      : null;
  const yAxis = hasPoints ? niceAxis(ys, 0.2) : { domain: [0, 1] as [number, number], ticks: [0, 0.25, 0.5, 0.75, 1], label: (v: number) => v.toFixed(2) };

  return (
    <Card title="Cost vs score">
      {headline && <p className="pareto-headline">{headline}</p>}
      {hasPoints ? (
        <XYChart
          wide
          title="Cost vs score on held-out prompts"
          xScale={logTicks ? "log" : "linear"}
          xDomain={logTicks ? [logTicks[0]!, logTicks[logTicks.length - 1]!] : xAxis ? xAxis.domain : [-0.05, 1.05]}
          xTicks={logTicks ?? xAxis?.ticks ?? [0, 0.25, 0.5, 0.75, 1]}
          yDomain={yAxis.domain}
          yTicks={yAxis.ticks}
          xLabel={priced ? `Avg task cost${logCost ? " (log scale)" : ""}` : "Traffic moved off the fallback"}
          yLabel="Avg score"
          formatX={(v) => (logTicks ? perTaskUsd(v) : xAxis ? `$${xAxis.label(v, 2)}` : `${Math.round(v * 100)}%`)}
          formatY={(v) => yAxis.label(v)}
          series={[{ label: "Router", color: "var(--chart-1)", line: true, markers: false, points: pts }]}
          marks={[...modelMarks, ...chosenMark]}
        />
      ) : (
        <Empty title="No cost vs score curve">No held-out prompt was scored for every candidate.</Empty>
      )}
    </Card>
  );
};

const ByModelCard = ({ run }: { run: Run }) => {
  const breakdown = run.evalReport?.candidateBreakdown ?? {};
  const fallback = routerFallback(run);
  const rows = Object.entries(breakdown);
  if (!rows.length) return null;
  return (
    <Card title="By model" tight>
      <div className="table-wrap" tabIndex={0}>
        <table className="table">
          <thead>
            <tr>
              <th>Model</th>
              <th className="right">Share of traffic</th>
              <th className="right">Avg score</th>
              <th className="right">Avg task cost</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([m, b]) => (
              <tr key={m}>
                <td className="mono">
                  {m} {m === fallback && <Badge>fallback</Badge>}
                </td>
                <td className="right num">
                  {pct(b.routedShare)} <span className="faint">({int(b.routedCount)})</span>
                </td>
                <td className="right num">{sig(b.meanQuality)}</td>
                <td className="right num muted">{perTaskUsd(b.meanCostUsd)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
};

const Reliability = ({ bins, xLabel, yLabel, from = 0 }: { bins: CalibrationBin[]; xLabel: string; yLabel: string; from?: number }) => {
  const pts: XYPoint[] = bins
    .filter((b) => b.count > 0 && b.meanPredicted !== null && b.meanObserved !== null)
    .map((b) => ({
      x: b.meanPredicted!,
      y: b.meanObserved!,
      weight: b.count,
      label: `${int(b.count)} prompts · ${xLabel.toLowerCase()} ${sig(b.meanPredicted)} · ${yLabel.toLowerCase()} ${sig(b.meanObserved)}`,
      tooltipTitle: `${xLabel} ${sig(b.meanPredicted)} · ${int(b.count)} prompts`,
      tooltipRows: [[yLabel, sig(b.meanObserved)]],
    }));

  if (!pts.length) return <EmptyChart label="No calibration data" xLabel={xLabel} yLabel={yLabel} />;

  return (
    <XYChart
      title={`${xLabel} vs ${yLabel}`}
      diagonal
      xDomain={[from, 1]}
      xTicks={from ? [0.5, 0.6, 0.7, 0.8, 0.9, 1] : [0, 0.2, 0.4, 0.6, 0.8, 1]}
      yDomain={[0, 1]}
      yTicks={[0, 0.2, 0.4, 0.6, 0.8, 1]}
      xLabel={xLabel}
      yLabel={yLabel}
      formatX={(v) => v.toFixed(1)}
      formatY={(v) => v.toFixed(1)}
      series={[{ label: yLabel, color: "var(--chart-2)", line: true, points: pts }]}
    />
  );
};

// ------------------------------------------------------------ curves

const CurvesBlock = ({
  title,
  curves,
  emptyLabel,
  info,
}: {
  title: string;
  curves: Curves | null;
  emptyLabel: string;
  info?: ReactNode;
}) => {
  const runs = useMemo(
    () => (curves ? [...new Set(curves.series.map((s) => s.label.replace(/ (train|held-out)$/, "")))] : []),
    [curves],
  );
  const series: ChartSeries[] = useMemo(() => {
    if (!curves) return [];
    const out: ChartSeries[] = curves.series.map((s) => {
      const color = COLORS[runs.indexOf(s.label.replace(/ (train|held-out)$/, "")) % COLORS.length]!;
      return {
        label: s.label.replace(/held-out$/, "validation").trim() || s.split,
        values: s.values,
        color,
        dashed: s.split === "selection",
        faint: !s.kept,
      };
    });
    if (curves.bestEpoch !== null) {
      const kept = curves.series.find((s) => s.kept && s.split === "selection") ?? curves.series.find((s) => s.kept);
      const at = curves.epochs.indexOf(curves.bestEpoch);
      if (kept && at >= 0) out.push({ label: "best epoch", values: curves.epochs.map((_, i) => (i === at ? kept.values[i] ?? null : null)), color: "--red", sparse: true });
    }
    return out;
  }, [curves, runs]);

  const hasData = !!(curves && curves.epochs.length > 0);
  const hasTest = !!curves?.series.some((s) => s.split === "selection");

  return (
    <TrainingBlock title={title} info={hasData ? info : undefined}>
      {hasData ? (
        <>
          <LineChart x={curves.epochs} xLabel="epoch" series={series} format={(v) => num(v, 3)} height={210} />
          <div className="chart-legend">
            <span className="key">
              <span className="swatch" style={{ borderColor: "var(--chart-1)" }} />
              Train loss
            </span>
            {hasTest && (
              <span className="key">
                <span className="swatch dashed" style={{ borderColor: "var(--chart-1)" }} />
                Validation loss
              </span>
            )}
            {curves.bestEpoch !== null && (
              <span className="key">
                <span className="dot" style={{ background: "var(--red)" }} />
                Best epoch ({curves.bestEpoch})
              </span>
            )}
            {runs.length > 1 && (
              <span className="key">
                <span className="swatch" style={{ borderColor: "var(--border-strong)" }} />
                Discarded runs
              </span>
            )}
          </div>
        </>
      ) : (
        <EmptyChart label={emptyLabel} xLabel="Epoch" />
      )}
    </TrainingBlock>
  );
};

// ------------------------------------------------------------ decision

const DecisionView = ({ run }: { run: Run }) => {
  const report = run.evalReport;
  const d = decisionReportOf(report);
  const heads = report?.heads ?? {};
  const done = run.status === "completed" && !!d;

  return (
    <>
      {done && d && <QuestionsTable report={d} heads={heads} />}
      <DecisionTrainingCard run={run} />
    </>
  );
};

const AnswerOptions = ({ q }: { q: DecisionQuestionReport }) => (
  <span className="chips">
    {q.type === "noul" ? (
      <>
        <span className="chip">yes</span>
        <span className="chip">no</span>
      </>
    ) : q.type === "score" && q.options.length > 2 ? (
      <span className="chip">
        {q.options[0]}–{q.options[q.options.length - 1]} scale
      </span>
    ) : (
      q.options.map((o) => (
        <span key={o} className="chip">
          {o}
        </span>
      ))
    )}
  </span>
);

type HeadReport = NonNullable<NonNullable<Run["evalReport"]>["heads"]>[string];

const QuestionsTable = ({ report, heads }: { report: DecisionReport; heads: Record<string, HeadReport | null | undefined> }) => (
  <Card title="By question" tight>
    <div className="table-wrap" tabIndex={0}>
      <table className="table">
        <thead>
          <tr>
            <th>Question</th>
            <th>Answers</th>
            <th className="right">
              <HeadTip
                tip={
                  <>
                    <strong className="info-tip-title">How often is it right?</strong>
                    <span>The share of held-out examples where its answer matched the actual answer in your data.</span>
                  </>
                }
              >
                Accuracy
              </HeadTip>
            </th>
          </tr>
        </thead>
        <tbody>
          {Object.entries(report.questions).map(([name, q]) => {
            const head = heads[name];
            const zero = (head?.zero_shot ?? head?.zeroShot) as { accuracy?: number | null } | undefined;
            return (
              <tr key={name}>
                <td className="question-cell">
                  <div className="mono">{name}</div>
                  {q.text && <div className="small muted">{q.text}</div>}
                </td>
                <td>
                  <AnswerOptions q={q} />
                </td>
                <td className="right num">
                  <div>{pct(head?.accuracy)}</div>
                  {zero?.accuracy !== undefined && zero.accuracy !== null && <div className="small faint">zero-shot {pct(zero.accuracy)}</div>}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  </Card>
);

const DecisionTrainingCard = ({ run }: { run: Run }) => {
  const d = decisionReportOf(run.evalReport);
  const names = d ? Object.keys(d.questions) : [];
  const [picked, setPicked] = useState<string | null>(null);
  const name = picked && d?.questions[picked] ? picked : (names[0] ?? null);
  const q = name ? d?.questions[name] : undefined;
  const curves = q ? questionCurves(q) : null;

  return (
    <Card
      title="Training"
      actions={names.length > 1 && name ? <Segmented label="Question" value={name} onChange={setPicked} options={names.map((n) => ({ value: n, label: n }))} /> : undefined}
    >
      <div className="training-grid">
        <CurvesBlock
          title="Loss"
          curves={curves}
          emptyLabel={q && !q.training ? "No training data: answers zero-shot" : emptyChartLabel(run)}
          info={
            q?.training ? (
              <LossInfo who="model" best={q.training.bestEpoch !== null} discarded={(curves?.series.length ?? 0) > 2 ? "other settings tried" : null} />
            ) : undefined
          }
        />
        <TrainingBlock
          title="Calibration"
          info={q?.calibration ? <CalibrationInfo title="Can you trust its confidence?" line="How often it was right, grouped by confidence" /> : undefined}
        >
          {q?.calibration ? (
            <Reliability
              bins={q.type === "noul" ? yesNoAsConfidence(q.calibration) : q.calibration}
              xLabel="Confidence"
              yLabel="Share correct"
              from={q.type === "noul" ? 0.5 : 0}
            />
          ) : (
            <EmptyChart label={emptyChartLabel(run)} xLabel="Confidence" yLabel="Share correct" />
          )}
        </TrainingBlock>
      </div>
    </Card>
  );
};

// ------------------------------------------------------------ examples

type Filter = "all" | "disagree" | "cheap" | "strong" | "wrong";

const BASE_FILTERS: Record<ModelShape, { value: Filter; label: string }[]> = {
  router: [
    { value: "all", label: "All" },
    { value: "disagree", label: "Wrong prediction" },
  ],
  decision: [
    { value: "all", label: "All" },
    { value: "wrong", label: "Wrong prediction" },
  ],
};

/** "Routed to <model>" per candidate when there are two candidates including the fallback. */
const routedToFilters = (candidates: string[], fallback: string | null): { value: Filter; label: string }[] =>
  candidates.length === 2 && fallback && candidates.includes(fallback)
    ? candidates.map((m) => ({
        value: m === fallback ? ("strong" as const) : ("cheap" as const),
        label: `Routed to ${m}`,
      }))
    : [];

const PAGE = 50;
const INITIAL_SHOWN = 10;
const MORE_STEP = 40;

const ExamplesCard = ({
  run,
  shape,
  questions,
}: {
  run: Run;
  shape: ModelShape;
  questions?: Record<string, DecisionQuestionReport> | null;
}) => {
  const { client } = useApi();
  const [filter, setFilter] = useState<Filter>("all");
  const [q, setQ] = useState("");
  const [open, setOpen] = useState<RunExample | null>(null);
  const [shown, setShown] = useState(INITIAL_SHOWN);
  const search = useDebounced(q.trim());
  useEffect(() => {
    setShown(INITIAL_SHOWN);
  }, [search]);
  const [allTotal, setAllTotal] = useState<number | null>(null);
  const [available, setAvailable] = useState<boolean | null>(null);
  const finished = run.status === "completed";
  const narrowed = filter !== "all" || !!search;

  const list = usePagedList(
    async (cursor, signal) => {
      if (!finished) return { data: [] as RunExample[], nextCursor: null };
      const page = await client.listRunExamples(
        run.id,
        { limit: PAGE, ...(cursor ? { cursor } : {}), ...(search ? { q: search } : {}), ...(filter !== "all" ? { filter } : {}) },
        { signal },
      );
      if (!cursor) {
        setAvailable(page.available);
        if (!narrowed && page.available) setAllTotal(page.total);
      }
      return page;
    },
    [run.id, finished, search, filter],
    { cacheKey: `examples:${run.id}` },
  );

  const fallback = routerFallback(run);
  const candidates = routerCandidates(run);
  const qNames = Object.keys(questions ?? {});
  const filters = shape === "router" ? [...BASE_FILTERS.router, ...routedToFilters(candidates, fallback)] : BASE_FILTERS.decision;
  const rows = list.items.slice(0, shown);
  const hasMoreRows = list.items.length > shown || list.hasMore;

  const loadMore = () => {
    const next = shown + MORE_STEP;
    setShown(next);
    if (list.items.length < next && list.hasMore) list.loadMore();
  };

  return (
    <Card
      title="Examples"
      count={allTotal !== null ? `${int(allTotal)} held-out ${shape === "router" ? "prompts" : "examples"}` : undefined}
      tight
    >
      {!finished || available === false ? (
        <Empty title="No examples">{waitingExamplesText(run)}</Empty>
      ) : (
        <>
          <div className="toolbar examples-toolbar">
            <Segmented
              label="Filter examples"
              value={filter}
              onChange={(v) => {
                setFilter(v);
                setShown(INITIAL_SHOWN);
              }}
              options={filters}
            />
            <SearchBox value={q} onChange={setQ} placeholder={shape === "router" ? "Search prompts" : "Search examples"} label="Search examples" />
          </div>
          <ErrorBanner error={list.error} onRetry={list.reload} />
          <div className="table-wrap" tabIndex={0}>
            <table className="table examples-table">
              <thead>
                {shape === "router" ? (
                  <tr>
                    <th>Prompt</th>
                    <th>Routed to</th>
                  </tr>
                ) : (
                  <tr>
                    <th>Example</th>
                    {qNames.map((n) => (
                      <th key={n} className="mono">
                        {n}
                      </th>
                    ))}
                  </tr>
                )}
              </thead>
              <tbody>
                {list.loading && !list.items.length && (
                  <tr>
                    <td colSpan={shape === "router" ? 2 : Math.max(2, qNames.length + 1)}>
                      <div className="skeleton" />
                    </td>
                  </tr>
                )}
                {rows.map((e) => (
                  <tr key={e.id} className="clickable" onClick={(ev) => !(ev.target as HTMLElement).closest("button, a") && setOpen(e)}>
                    <td className="example-text">
                      <button type="button" className="link-button" onClick={() => setOpen(e)}>
                        <span className="clamp-1">{preview(e)}</span>
                      </button>
                    </td>
                    {shape === "router" ? <RouterCells e={e} fallback={fallback} /> : <DecisionCells e={e} questions={qNames} />}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {!list.loading && !list.stale && !list.error && list.items.length === 0 && (
            <Empty title={narrowed ? "No matching examples" : "No examples"}>{narrowed ? "Try another filter or search." : "This run recorded no held-out examples."}</Empty>
          )}
          {hasMoreRows && (
            <div className="table-foot">
              <button type="button" className="btn sm" onClick={loadMore} disabled={list.loadingMore}>
                {list.loadingMore && <span className="spinner" />}
                Load more
              </button>
              {list.moreError ? <span role="alert">{errorMessage(list.moreError)}</span> : null}
            </div>
          )}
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

const RouterCells = ({ e, fallback }: { e: RunExample; fallback: string | null }) => {
  const r = e.router;
  if (!r) return <td />;
  return (
    <td className="routed-to-cell">
      <span className="mono">{r.pick}</span>
      {r.pick === fallback && <span className="faint small"> fallback</span>}
    </td>
  );
};

const DecisionCells = ({ e, questions }: { e: RunExample; questions: string[] }) => {
  const answers = e.decision?.answers ?? {};
  return (
    <>
      {questions.map((n) => {
        const a = answers[n];
        return (
          <td key={n} className="decision-answer-cell">
            {a ? (
              <span className={`chip${a.correct ? "" : " chip-bad"}`} title={a.correct ? `Correct (${pct(a.confidence, 0)})` : `Actual: ${answerText(a.gold)} (${pct(a.confidence, 0)})`}>
                {answerText(a.predicted)}
              </span>
            ) : null}
          </td>
        );
      })}
    </>
  );
};

const ExampleDialog = ({
  example,
  shape,
  candidates,
  fallback,
  onClose,
}: {
  example: RunExample;
  shape: ModelShape;
  candidates: string[];
  fallback: string | null;
  onClose: () => void;
}) => {
  const close = useRef<HTMLButtonElement>(null);
  const cb = useRef(onClose);
  cb.current = onClose;
  useEffect(() => {
    close.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") cb.current();
    };
    addEventListener("keydown", onKey);
    return () => removeEventListener("keydown", onKey);
  }, []);
  const recordLabel = example.recordId ?? example.id;
  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="dialog dialog-wide example-dialog" role="dialog" aria-modal="true" aria-labelledby="example-title">
        <div className="dialog-head">
          <h2 id="example-title" className="group">
            <span>Example</span>
            <span className="mono faint">{recordLabel}</span>
            <CopyButton text={recordLabel} label="Copy example id" />
          </h2>
          <button ref={close} type="button" className="btn ghost sm icon" onClick={onClose} aria-label="Close">
            <IconClose />
          </button>
        </div>
        {example.truncated && <Banner tone="info">Long messages are shortened in run reports; the full record is in the dataset.</Banner>}
        {shape === "router" && example.router ? (
          <RouterPrediction r={example.router} candidates={candidates} fallback={fallback} />
        ) : (
          <DecisionPrediction answers={example.decision?.answers ?? {}} />
        )}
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
  <table className="table flat">
    <thead>
      <tr>
        <th>Model</th>
        <th className="right">
          <HeadTip
            tip={
              <>
                <strong className="info-tip-title">What did this model really score?</strong>
                <span>The score from your records for this model's answer to this prompt. It's what the router learned from.</span>
              </>
            }
          >
            Actual score
          </HeadTip>
        </th>
        <th className="right">
          <HeadTip
            tip={
              <>
                <strong className="info-tip-title">What did the router expect it to score?</strong>
                <span>Before calling any model, the router predicts each one's score from the prompt alone, then picks by weighing it against each model's cost.</span>
              </>
            }
          >
            Predicted score
          </HeadTip>
        </th>
        <th />
      </tr>
    </thead>
    <tbody>
      {candidates.map((m) => (
        <tr key={m}>
          <td className="mono">{m}</td>
          <td className="right num">{m in r.scores ? sig(r.scores[m]) : <span className="faint">Unscored</span>}</td>
          <td className="right num">{r.probabilities[m] === undefined ? "—" : sig(r.probabilities[m])}</td>
          <td className="actions-nowrap">
            {m === r.pick && <Badge tone="accent">Router pick</Badge>}
            {m === r.oracle && <Badge tone="green">Best by labels</Badge>}
            {m === fallback && <Badge>Fallback</Badge>}
          </td>
        </tr>
      ))}
    </tbody>
  </table>
);

const DecisionPrediction = ({ answers }: { answers: Record<string, DecisionAnswer> }) => (
  <table className="table flat">
    <thead>
      <tr>
        <th>Question</th>
        <th>
          <HeadTip
            tip={
              <>
                <strong className="info-tip-title">What was the right answer?</strong>
                <span>The answer in your data for this example. It's what the model learned from.</span>
              </>
            }
          >
            Actual answer
          </HeadTip>
        </th>
        <th>
          <HeadTip
            tip={
              <>
                <strong className="info-tip-title">What did the model answer?</strong>
                <span>The model's answer from this example alone. Red means it differs from the actual answer.</span>
              </>
            }
          >
            Predicted answer
          </HeadTip>
        </th>
        <th className="right">
          <HeadTip
            tip={
              <>
                <strong className="info-tip-title">How sure was it?</strong>
                <span>The chance the model gave its answer. Use it to act only on answers it's sure of.</span>
              </>
            }
          >
            Confidence
          </HeadTip>
        </th>
      </tr>
    </thead>
    <tbody>
      {Object.entries(answers).map(([n, a]) => (
        <tr key={n}>
          <td className="mono">{n}</td>
          <td>{answerText(a.gold)}</td>
          <td className={a.correct ? "" : "pred-wrong"}>{answerText(a.predicted)}</td>
          <td className="right num">{pct(a.confidence)}</td>
        </tr>
      ))}
    </tbody>
  </table>
);
