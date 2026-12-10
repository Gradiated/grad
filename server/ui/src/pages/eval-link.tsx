import type { EvalGateResult, EvalRun, EvalStatus } from "@sdk/generated/models.js";

import { Badge, Banner, Card, Command, CopyButton, CopyLinkButton, DetailSkeleton, ErrorBanner, Kv, StatusBadge } from "../components/ui.js";
import { useApi } from "../lib/api.js";
import { ago, dateTime, int, num, usd } from "../lib/format.js";
import { useNow, useResource, useTitle } from "../lib/hooks.js";

const TERMINAL_EVAL = new Set<EvalStatus>(["completed", "failed", "cancelled"]);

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

/** Deep-link target for `/evals/:id` (used by `grad evals view` and eval `console_url` links). */
export const EvalDetailPage = ({ id }: { id: string }) => {
  const { client } = useApi();
  const now = useNow();
  const res = useResource((signal) => client.getEval(id, { signal }), [id], {
    pollMs: (e) => (e && TERMINAL_EVAL.has(e.status) ? undefined : 3000),
    cacheKey: `eval:${id}`,
  });
  const e = res.data;
  useTitle(e?.name);

  if (!e) {
    return (
      <div className="page">
        {res.error ? <ErrorBanner error={res.error} onRetry={res.reload} /> : <DetailSkeleton label="Loading eval" />}
      </div>
    );
  }

  const regressed = new Set(e.gate?.regressed ?? []);

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1 className="page-title">
            {e.name}
            <StatusBadge status={e.status} />
          </h1>
          <div className="page-sub">
            <span className="group">
              <span className="mono">{e.id}</span>
              <CopyButton text={e.id} label="Copy eval id" />
            </span>
            <span className="sep" />
            <span title={dateTime(e.createdAt)}>created {ago(e.createdAt, now)}</span>
          </div>
        </div>
        <div className="actions">
          <CopyLinkButton url={e.consoleUrl} label="Copy link" />
        </div>
      </div>

      <ErrorBanner error={res.error} onRetry={res.reload} stale />
      {e.error && <Banner>{e.error}</Banner>}
      {e.status === "awaiting_outputs" && (
        <Banner tone="info">
          Waiting for rollout outputs from the client ({int(e.progress.generated)} / {int(e.progress.totalOutputs)} received)
          {e.lastOutputAt ? ` · last output ${ago(e.lastOutputAt, now)}` : ""}.
        </Banner>
      )}
      {e.status === "awaiting_scores" && (
        <Banner tone="info">
          Waiting for {int(e.progress.pendingLocalScores)} local scores from the SDK ({e.localScorers.join(", ")}).
        </Banner>
      )}
      {e.gate && <GateBanner gate={e.gate} status={e.status} />}

      <Card title="Details">
        <div className="stack">
          <dl className="kv">
            <Kv label="Mode" value={<span className="chip">{e.mode}</span>} />
            <Kv label="Models" value={<span className="mono">{e.models.join(", ")}</span>} />
            <Kv label="Progress" value={`${int(e.progress.generated)} / ${int(e.progress.totalOutputs)} outputs`} />
            <Kv label="Cost" value={usd(e.totalCostUsd)} />
          </dl>
          <Command cmd={`grad evals get ${e.id}`} />
        </div>
      </Card>

      {e.summary.length > 0 && (
        <Card title="Summary" tight>
          <div className="table-wrap" tabIndex={0}>
            <table className="table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th className="right">Mean score</th>
                  <th className="right">95% CI</th>
                  <th className="right">Tasks</th>
                  <th className="right">Errors</th>
                </tr>
              </thead>
              <tbody>
                {e.summary.map((row) => (
                  <tr key={row.model}>
                    <td className="mono">
                      {row.model} {regressed.has(row.model) && <Badge tone="red">regressed</Badge>}
                    </td>
                    <td className="right num">{num(row.overall, 3)}</td>
                    <td className="right num muted">
                      [{num(row.ciLow, 3)}, {num(row.ciHigh, 3)}]
                    </td>
                    <td className="right num muted">{int(row.tasks)}</td>
                    <td className="right num muted">{int(row.errors)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
};
