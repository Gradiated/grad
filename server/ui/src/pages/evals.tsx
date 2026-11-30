import { useState } from "react";

import type { EvalGateResult, EvalModelSummary, EvalOutput, EvalRun } from "@sdk/generated/models.js";

import { IconChevron, IconEvals, IconSearch } from "../components/icons.js";
import { Message, Turns } from "../components/record.js";
import { TrajectoryViewer } from "../components/trajectory.js";
import { Badge, Banner, Card, CopyButton, CopyLinkButton, DetailSkeleton, Empty, ErrorBanner, LoadMore, RowTitle, rowLink, SearchBox, SkeletonRows, Stat, StatusBadge } from "../components/ui.js";
import { useApi } from "../lib/api.js";
import { ago, benchmarkLabel, compact, dateTime, int, num, usd, validatorLabel } from "../lib/format.js";
import { useDebounced, useNow, usePagedList, useResource, useTitle } from "../lib/hooks.js";
import { Link, setQuery, useLocation } from "../lib/router.js";

const TERMINAL_EVAL = new Set(["completed", "failed", "cancelled"]);

export const EvalsPage = () => {
  const { client } = useApi();
  const now = useNow();
  const { query } = useLocation();
  const q = query.get("q") ?? "";
  const search = useDebounced(q.trim());
  const list = usePagedList((cursor, signal) => client.listEvals({ limit: 50, cursor, q: search || undefined }, { signal }), [search], {
    pollMs: (page) => (page?.data.some((e) => !TERMINAL_EVAL.has(e.status)) ? 4000 : 15_000),
  });
  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Evals</h1>
          <div className="page-sub">Model comparisons, agent environment runs and dataset scoring jobs.</div>
        </div>
      </div>
      <div className="toolbar">
        <div className="grow" />
        <SearchBox value={q} onChange={(v) => setQuery({ q: v }, { replace: true })} placeholder="Filter by name" label="Filter evals" />
      </div>
      <ErrorBanner error={list.error} onRetry={list.reload} stale={list.items.length > 0} />
      <div className="card">
        <div className="table-wrap" tabIndex={0}>
          <table className="table">
            <thead>
              <tr>
                <th>Eval</th>
                <th>Status</th>
                <th>Models and data</th>
                <th>Progress</th>
                <th className="right">Cost</th>
                <th className="right">Created</th>
              </tr>
            </thead>
            <tbody aria-busy={list.loading}>
              {list.loading && <SkeletonRows cols={6} />}
              {list.items.map((e) => {
                const href = `/evals/${encodeURIComponent(e.id)}`;
                const frac = e.progress.totalOutputs > 0 ? e.progress.generated / e.progress.totalOutputs : 0;
                const modeLabel = e.mode === "score" ? "scoring" : e.mode === "env" ? (e.env ? `env · ${e.env.name}` : "env") : "eval";
                const bench = benchmarkLabel(e.taskSource.dataset);
                return (
                  <tr key={e.id} {...rowLink(href)}>
                    <td>
                      <div className="cell-main">
                        <RowTitle href={href}>{e.name}</RowTitle>
                        <span className="sub">{e.id}</span>
                      </div>
                    </td>
                    <td className="cell-status">
                      <div className="cell-stack">
                        <StatusBadge status={e.status} />
                        {e.gate && e.gate.passed !== null && (
                          <Badge tone={e.gate.passed ? "green" : "red"}>{e.gate.passed ? "gate pass" : "gate fail"}</Badge>
                        )}
                      </div>
                    </td>
                    <td className="clip" title={e.models.join(", ")}>
                      <div className="cell-main">
                        <span className="title mono">
                          {e.models[0] ?? "—"}
                          {e.models.length > 1 && <span className="faint"> +{e.models.length - 1}</span>}
                        </span>
                        <span className="sub">
                          {modeLabel} · {bench ?? e.taskSource.dataset} v{e.taskSource.version}
                        </span>
                      </div>
                    </td>
                    <td className="cell-progress">
                      <div className="cell-stack">
                        <span className="small muted num">
                          {int(e.progress.generated)} / {int(e.progress.totalOutputs)}
                        </span>
                        <div className={`progress slim${e.status === "completed" ? " green" : e.status === "failed" ? " red" : ""}`}>
                          <span style={{ width: `${(frac * 100).toFixed(1)}%` }} />
                        </div>
                      </div>
                    </td>
                    <td className="right num">{usd(e.totalCostUsd)}</td>
                    <td className="right muted">{ago(e.createdAt, now)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {!list.loading &&
          !list.error &&
          list.items.length === 0 &&
          (search ? (
            <Empty title="No evals match" icon={<IconSearch />} />
          ) : (
            <Empty title="No evals yet" icon={<IconEvals />}>
              Compare models with <code>grad eval</code> or <code>client.evals.create(...)</code>.
            </Empty>
          ))}
        <LoadMore list={list} />
      </div>
    </div>
  );
};

export const EvalDetailPage = ({ id }: { id: string }) => {
  const { client } = useApi();
  const now = useNow();
  const res = useResource((signal) => client.getEval(id, { signal }), [id], { pollMs: (e) => (e && TERMINAL_EVAL.has(e.status) ? undefined : 3000) });
  const e = res.data;
  useTitle(e?.name);
  return (
    <div className="page">
      <div className="crumbs">
        <Link href="/evals">Evals</Link>
        <IconChevron width={12} height={12} />
        <span>{e?.name ?? id}</span>
      </div>
      <ErrorBanner error={res.error} onRetry={res.reload} />
      {!e && !res.error && <DetailSkeleton label="Loading eval" />}
      {e && (
        <>
          <div className="page-header">
            <div>
              <h1 className="page-title">
                {e.name}
                <StatusBadge status={e.status} />
                {benchmarkLabel(e.taskSource.dataset) && <Badge tone="accent">{benchmarkLabel(e.taskSource.dataset)}</Badge>}
              </h1>
              <div className="page-sub">
                <span className="mono">{e.id}</span>
                <span className="sep" />
                <Link className="link" href={`/datasets/${encodeURIComponent(e.taskSource.dataset)}`}>
                  {e.taskSource.dataset}
                </Link>
                <span className="faint">v{e.taskSource.version}</span>
                {e.env && (
                  <>
                    <span className="sep" />
                    <span className="group">
                      <span className="chip mono">env</span>
                      <span className="mono">{e.env.name}</span>
                      <span className="faint">·</span>
                      <span>
                        max {int(e.env.maxTurns)} turn{e.env.maxTurns === 1 ? "" : "s"}
                      </span>
                    </span>
                    {e.env.fingerprint && (
                      <span className="group">
                        <span className="chip mono fp-chip" title={`fingerprint: ${e.env.fingerprint}`}>
                          {e.env.fingerprint}
                        </span>
                        <CopyButton text={e.env.fingerprint} label="Copy environment fingerprint" />
                      </span>
                    )}
                  </>
                )}
                {e.baselineEval && (
                  <>
                    <span className="sep" />
                    <span className="group">
                      <span>baseline</span>
                      <Link className="link mono" href={`/evals/${encodeURIComponent(e.baselineEval.id)}`}>
                        {e.baselineEval.id}
                      </Link>
                      <span className="mono faint">({e.baselineEval.model})</span>
                    </span>
                  </>
                )}
                <span className="sep" />
                <span title={dateTime(e.createdAt)}>created {ago(e.createdAt, now)}</span>
                {e.lastOutputAt && (
                  <>
                    <span className="sep" />
                    <span title={dateTime(e.lastOutputAt)}>last output {ago(e.lastOutputAt, now)}</span>
                  </>
                )}
              </div>
            </div>
            <div className="actions">
              <CopyLinkButton url={e.consoleUrl} label="Copy link" />
            </div>
          </div>
          {e.error && <Banner>{e.error}</Banner>}
          {e.status === "awaiting_outputs" && (
            <Banner tone="info">
              Waiting for rollout outputs from the client ({int(e.progress.generated)} / {int(e.progress.totalOutputs)} received)
              {e.lastOutputAt ? ` · last output ${ago(e.lastOutputAt, now)}` : ""}.
            </Banner>
          )}
          {e.status === "awaiting_scores" && <Banner tone="info">Waiting for {int(e.progress.pendingLocalScores)} local scores from the SDK ({e.localScorers.join(", ")}).</Banner>}
          {e.gate && <GateBanner gate={e.gate} status={e.status} />}
          <div className="stats">
            <Stat label="Outputs" value={`${int(e.progress.generated)} / ${int(e.progress.totalOutputs)}`} hint={`${e.samples} sample${e.samples === 1 ? "" : "s"} per task`} />
            <Stat label="Cost" value={usd(e.totalCostUsd)} />
            <Stat label="Pass threshold" value={num(e.passThreshold)} />
            <Stat label="Judges" value={e.judgeModels.length ? e.judgeModels.join(", ") : "none"} hint={e.localScorers.length ? `local: ${e.localScorers.join(", ")}` : undefined} small={e.judgeModels.length > 0} />
            {(() => {
              const validators = e.rubric.filter((r) => r.kind === "validator" && r.validator).map((r) => validatorLabel(r.validator as string));
              return validators.length > 0 ? (
                <Stat
                  label="Validators"
                  value={
                    <span className="chips">
                      {validators.map((v, i) => (
                        <Badge key={`${v}-${i}`} tone="accent">
                          {v}
                        </Badge>
                      ))}
                    </span>
                  }
                />
              ) : null;
            })()}
            {e.scoredDatasetVersion !== null && <Stat label="Scored version" value={`v${e.scoredDatasetVersion}`} />}
          </div>
          <Summary run={e} />
          {(e.mode === "env" || e.progress.generated > 0) && <Outputs run={e} />}
          {e.status === "completed" && <Failures run={e} />}
        </>
      )}
    </div>
  );
};

const GateBanner = ({ gate, status }: { gate: EvalGateResult; status: EvalRun["status"] }) => {
  const terminal = TERMINAL_EVAL.has(status);
  const tone = gate.passed === true ? "success" : gate.passed === false ? "error" : terminal ? "warn" : "info";
  const headline =
    gate.passed === true
      ? "Regression gate passed"
      : gate.passed === false
        ? "Regression gate failed"
        : terminal
          ? "Regression gate inconclusive"
          : "Regression gate pending";
  return (
    <Banner tone={tone}>
      <div className="gate-banner">
        <div className="gate-head">
          <strong>{headline}</strong>
          {gate.passed === false && gate.regressed.length > 0 && (
            <span className="gate-regressed">
              Regressed:{" "}
              {gate.regressed.map((m) => (
                <span key={m} className="chip mono">
                  {m}
                </span>
              ))}
            </span>
          )}
          {gate.passed === null && terminal && <span className="muted small">Requires at least 30 paired tasks to evaluate.</span>}
        </div>
        <div className="chips">
          <span className="chip">
            rule <b>{gate.rule}</b>
          </span>
          <span className="chip">
            max drop <b>{num(gate.maxDrop, 4)}</b>
          </span>
          <span className="chip">
            paired tasks <b>{gate.pairedTasks !== null ? int(gate.pairedTasks) : "—"}</b>
          </span>
          <span className="chip">
            min detectable drop <b>{gate.minDetectableDrop !== null ? num(gate.minDetectableDrop, 4) : "—"}</b>
          </span>
        </div>
      </div>
    </Banner>
  );
};

const CiBar = ({ low, mid, high, lo = 0, hi = 1 }: { low: number; mid: number; high: number; lo?: number; hi?: number }) => {
  const span = hi - lo || 1;
  const x = (v: number) => `${(((Math.min(hi, Math.max(lo, v)) - lo) / span) * 100).toFixed(2)}%`;
  return (
    <div className="ci" title={`${num(mid)} [${num(low)}, ${num(high)}]`}>
      <div className="track" />
      <div className="range" style={{ left: x(low), width: `calc(${x(high)} - ${x(low)})` }} />
      <div className="point" style={{ left: `calc(${x(mid)} - 1px)` }} />
    </div>
  );
};

/** pass@k keys arrive as "1" or "pass@1". */
const kOf = (key: string): number => Number(key.replace(/^pass@/, ""));
export const passLabel = (key: string): string => `pass@${kOf(key)}`;

const Summary = ({ run }: { run: EvalRun }) => {
  const rows = [...run.summary].sort((a, b) => b.overall - a.overall);
  const lo = Math.min(0, ...rows.map((r) => r.ciLow));
  const hi = Math.max(1, ...rows.map((r) => r.ciHigh));
  const ks = [...new Set(rows.flatMap((r) => Object.keys(r.passAtK)))].sort((a, b) => kOf(a) - kOf(b));
  const baselineLabel = run.baseline ?? run.baselineEval?.model ?? null;
  const regressed = new Set(run.gate?.regressed ?? []);
  return (
    <Card title="Summary" tight>
      <div className="table-wrap" tabIndex={0}>
        <table className="table">
          <thead>
            <tr>
              <th>Model</th>
              <th className="right">Score</th>
              <th>95% CI</th>
              {ks.map((k) => (
                <th key={k} className="right">
                  {passLabel(k)}
                </th>
              ))}
              {baselineLabel && (
                <th className="right" title={run.baselineEval ? `${run.baselineEval.id} (${run.baselineEval.model})` : undefined}>
                  vs {baselineLabel}
                </th>
              )}
              <th className="right">Tasks</th>
              <th className="right">Errors</th>
              <th className="right">Tokens/task</th>
              <th className="right">$/1k tasks</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <SummaryRow
                key={r.model}
                row={r}
                ks={ks}
                lo={lo}
                hi={hi}
                baseline={run.baseline}
                showVsBaseline={baselineLabel !== null}
                regressed={regressed.has(r.model)}
              />
            ))}
          </tbody>
        </table>
      </div>
      {rows.length === 0 && <Empty title={TERMINAL_EVAL.has(run.status) ? "No results" : "Results appear when scoring finishes"} icon={<IconEvals />} />}
    </Card>
  );
};

const SummaryRow = ({
  row,
  ks,
  lo,
  hi,
  baseline,
  showVsBaseline,
  regressed,
}: {
  row: EvalModelSummary;
  ks: string[];
  lo: number;
  hi: number;
  baseline: string | null;
  showVsBaseline: boolean;
  regressed: boolean;
}) => {
  const d = row.vsBaseline;
  const sig = d && (d.ciLow > 0 ? "up" : d.ciHigh < 0 ? "down" : "");
  return (
    <tr>
      <td>
        <span className="actions actions-nowrap">
          <span className="mono">{row.model}</span>
          {row.model === baseline && <Badge>baseline</Badge>}
          {regressed && <Badge tone="red">regressed</Badge>}
        </span>
      </td>
      <td className="right num">
        <b>{num(row.overall, 3)}</b>
      </td>
      <td>
        <div className="ci-cell">
          <CiBar low={row.ciLow} mid={row.overall} high={row.ciHigh} lo={lo} hi={hi} />
          <span className="faint num small">
            {num(row.ciLow, 3)}–{num(row.ciHigh, 3)}
          </span>
        </div>
      </td>
      {ks.map((k) => (
        <td key={k} className="right num">
          {num(row.passAtK[k], 3)}
        </td>
      ))}
      {showVsBaseline && (
        <td className={`right num delta ${sig ?? ""}`}>
          {d ? (
            <span title={`95% CI ${num(d.ciLow, 3)} to ${num(d.ciHigh, 3)}`}>
              {d.delta >= 0 ? "+" : ""}
              {num(d.delta, 3)}
            </span>
          ) : (
            <span className="faint">—</span>
          )}
        </td>
      )}
      <td className="right num">{int(row.tasks)}</td>
      <td className={`right num${row.errors > 0 ? " delta down" : " muted"}`}>{int(row.errors)}</td>
      <td className="right num muted">{compact(row.tokensPerTask)}</td>
      <td className="right num">{usd(row.costPer1kTasksUsd)}</td>
    </tr>
  );
};

const Outputs = ({ run }: { run: EvalRun }) => {
  const { client } = useApi();
  const [model, setModel] = useState("");
  const list = usePagedList((cursor, signal) => client.listEvalOutputs(run.id, { limit: 20, cursor, model: model || undefined }, { signal }), [run.id, model], {
    pollMs: () => (TERMINAL_EVAL.has(run.status) ? undefined : 4000),
  });
  return (
    <Card
      title="Outputs"
      count={list.items.length ? `${list.items.length}${list.hasMore ? "+" : ""}` : undefined}
      actions={
        run.models.length > 1 ? (
          <select className="input" aria-label="Filter outputs by model" value={model} onChange={(ev) => setModel(ev.target.value)}>
            <option value="">All models</option>
            {run.models.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
        ) : undefined
      }
      tight
    >
      <ErrorBanner error={list.error} onRetry={list.reload} stale={list.items.length > 0} />
      {list.loading && (
        <div className="skeleton-block" aria-label="Loading outputs">
          <div className="skeleton" />
          <div className="skeleton" />
        </div>
      )}
      {!list.loading && !list.error && list.items.length === 0 && (
        <Empty title={run.status === "awaiting_outputs" ? "Waiting for outputs" : "No outputs"}>
          {run.status === "awaiting_outputs" ? "Rollout outputs appear here as the client posts them." : "No outputs were recorded for this filter."}
        </Empty>
      )}
      {list.items.map((o) => (
        <OutputRow key={o.id} output={o} showSample={run.samples > 1} />
      ))}
      <LoadMore list={list} label="Load more outputs" />
    </Card>
  );
};

const OutputRow = ({ output: o, showSample }: { output: EvalOutput; showSample: boolean }) => {
  const scoreEntries = Object.entries(o.scores);
  const totalTokens = o.usage.promptTokens + o.usage.completionTokens;
  const hasTrajectory = Boolean(o.trajectory || o.trajectoryUrl);
  return (
    <div className="output-row">
      <div className="record-head">
        <span>
          <span className="mono">{o.taskId}</span>
          {showSample && <span className="faint mono"> #{o.sampleIndex + 1}</span>} <span className="faint">·</span> <span className="mono muted">{o.model}</span>
        </span>
        <div className="chips">
          {scoreEntries.map(([name, value]) => (
            <span key={name} className="chip">
              {name} <b>{num(value, 3)}</b>
            </span>
          ))}
          {totalTokens > 0 && <span className="chip">{compact(totalTokens)} tok</span>}
        </div>
      </div>
      {o.error && <div className="output-error">{o.error}</div>}
      {hasTrajectory ? (
        <TrajectoryViewer trajectory={o.trajectory} trajectoryUrl={o.trajectoryUrl} />
      ) : (
        o.output && <Message role="assistant" text={o.output} />
      )}
    </div>
  );
};

const Failures = ({ run }: { run: EvalRun }) => {
  const { client } = useApi();
  const res = useResource((signal) => client.listEvalFailures(run.id, { limit: 25 }, { signal }), [run.id]);
  const items = res.data?.data ?? [];
  return (
    <Card title="Failures" count={items.length ? `${items.length}${res.data?.nextCursor ? "+" : ""}` : undefined} tight>
      <ErrorBanner error={res.error} />
      {res.data && items.length === 0 && <Empty title="No failures">Every task scored at or above the pass threshold.</Empty>}
      {items.map((f) => (
        <div key={`${f.model}:${f.taskId}`} className="record">
          <div className="record-head">
            <span>
              <span className="mono">{f.taskId}</span> <span className="faint">·</span> <span className="mono muted">{f.model}</span>
            </span>
            <div className="chips">
              <span className="chip">
                score <b>{num(f.score, 3)}</b>
              </span>
              {f.judgeModel && <span className="chip">{f.judgeModel}</span>}
            </div>
          </div>
          <Turns record={f.record} count={-3} />
        </div>
      ))}
    </Card>
  );
};
