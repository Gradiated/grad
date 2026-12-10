import type { EvalStatus } from "@sdk/generated/models.js";

import { Banner, Card, Command, CopyButton, CopyLinkButton, DetailSkeleton, ErrorBanner, Kv, StatusBadge } from "../components/ui.js";
import { useApi } from "../lib/api.js";
import { ago, dateTime, int, num, usd } from "../lib/format.js";
import { useNow, useResource, useTitle } from "../lib/hooks.js";

const TERMINAL_EVAL = new Set<EvalStatus>(["completed", "failed", "cancelled"]);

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
                  <th className="right">Tasks</th>
                </tr>
              </thead>
              <tbody>
                {e.summary.map((row) => (
                  <tr key={row.model}>
                    <td className="mono">{row.model}</td>
                    <td className="right num">{num(row.overall, 3)}</td>
                    <td className="right num muted">{int(row.tasks)}</td>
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
