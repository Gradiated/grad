import type { UsageGroupBy, UsageKind, UsageRefTotal } from "@sdk/generated/models.js";

import { IconUsage } from "../components/icons.js";
import { Card, Empty, ErrorBanner, LoadMore, Segmented, SkeletonRows, Stat } from "../components/ui.js";
import { useApi } from "../lib/api.js";
import { compact, dateTime, int, usd } from "../lib/format.js";
import { usePagedList, useResource } from "../lib/hooks.js";
import { Link, setQuery, useLocation } from "../lib/router.js";

export const KIND_LABEL: Record<UsageKind, string> = {
  training: "Training",
  trainer: "Trainers",
  eval: "Evals",
  scoring: "Dataset scoring",
  labeling: "Labeling",
  teacher: "Teacher answers",
};

const DAY_MS = 86_400_000;
const isoDay = (ms: number): string => new Date(ms).toISOString().slice(0, 10);

/** The current UTC month as inclusive dates, the summary endpoint's default period. */
export const defaultPeriod = (now = Date.now()): { from: string; to: string } => {
  const d = new Date(now);
  const start = Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), 1);
  const next = Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + 1, 1);
  return { from: isoDay(start), to: isoDay(next - DAY_MS) };
};

/** Quick ranges as inclusive UTC dates. */
export const presets = (now = Date.now()): Record<"month" | "last-month" | "7d" | "30d", { from: string; to: string }> => {
  const d = new Date(now);
  const today = Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate());
  const lastStart = Date.UTC(d.getUTCFullYear(), d.getUTCMonth() - 1, 1);
  const thisStart = Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), 1);
  return {
    month: defaultPeriod(now),
    "last-month": { from: isoDay(lastStart), to: isoDay(thisStart - DAY_MS) },
    "7d": { from: isoDay(today - 6 * DAY_MS), to: isoDay(today) },
    "30d": { from: isoDay(today - 29 * DAY_MS), to: isoDay(today) },
  };
};

const GROUPS: { value: UsageGroupBy; label: string }[] = [
  { value: "day", label: "Day" },
  { value: "week", label: "Week" },
  { value: "month", label: "Month" },
  { value: "model", label: "Model" },
  { value: "recipe", label: "Recipe" },
  { value: "kind", label: "Kind" },
];

const isGroup = (v: string | null): v is UsageGroupBy => GROUPS.some((g) => g.value === v);

const refHref = (kind: UsageKind, id: string): string | null =>
  kind === "training" ? `/runs/${encodeURIComponent(id)}` : kind === "trainer" ? `/trainers/${encodeURIComponent(id)}` : null;

const RefLink = ({ kind, id, name }: { kind: UsageKind; id: string; name: string | null }) => {
  const href = refHref(kind, id);
  const label = name ?? <span className="mono">{id}</span>;
  return href ? (
    <Link className="link" href={href}>
      {label}
    </Link>
  ) : (
    <span>{label}</span>
  );
};

const TopTable = ({ title, refs }: { title: string; refs: UsageRefTotal[] }) => (
  <Card title={title} tight>
    {refs.length === 0 ? (
      <Empty title="None in this period" />
    ) : (
      <div className="table-wrap" tabIndex={0}>
        <table className="table">
          <thead>
            <tr>
              <th>Name</th>
              <th>Kind</th>
              <th className="right">Tokens</th>
              <th className="right">Cost</th>
            </tr>
          </thead>
          <tbody>
            {refs.map((r) => (
              <tr key={r.id}>
                <td>
                  <div className="cell-main">
                    <RefLink kind={r.kind} id={r.id} name={r.name} />
                    <span className="sub">{r.id}</span>
                  </div>
                </td>
                <td>
                  <span className="chip">{r.kind}</span>
                </td>
                <td className="right num">{compact(r.tokens)}</td>
                <td className="right num">{usd(r.costUsd)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    )}
  </Card>
);

const ROWS = 25;

export const UsagePage = () => {
  const { client } = useApi();
  const { query } = useLocation();
  const fallback = defaultPeriod();
  const from = query.get("from") ?? fallback.from;
  const to = query.get("to") ?? fallback.to;
  const rawBy = query.get("by");
  const by: UsageGroupBy = isGroup(rawBy) ? rawBy : "day";
  const summary = useResource((signal) => client.getUsageSummary({ from, to, groupBy: by }, { signal }), [from, to, by], { pollMs: 30_000 });
  const rows = usePagedList((cursor, signal) => client.listUsage({ from, to, limit: ROWS, cursor }, { signal }), [from, to], { pollMs: 30_000 });
  const s = summary.data;
  const ranges = presets();
  const active = (Object.keys(ranges) as (keyof typeof ranges)[]).find((k) => ranges[k].from === from && ranges[k].to === to) ?? "custom";
  const maxGroupCost = Math.max(0, ...(s?.groups ?? []).map((g) => g.costUsd));
  const maxGroupTokens = Math.max(0, ...(s?.groups ?? []).map((g) => g.tokens));
  const unpriced = Boolean(s && s.records > 0 && s.costUsd === 0);
  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Usage</h1>
          <div className="page-sub">Token and cost usage in this workspace (UTC).</div>
        </div>
      </div>

      <div className="toolbar">
        <Segmented
          label="Period"
          value={active}
          onChange={(v) => v !== "custom" && setQuery(ranges[v])}
          options={[
            { value: "month", label: "This month" },
            { value: "last-month", label: "Last month" },
            { value: "7d", label: "7 days" },
            { value: "30d", label: "30 days" },
            ...(active === "custom" ? [{ value: "custom" as const, label: "Custom" }] : []),
          ]}
        />
        <div className="grow" />
        <div className="field-inline">
          <label htmlFor="usage-from">From</label>
          <input id="usage-from" className="input" type="date" value={from} max={to} onChange={(e) => setQuery({ from: e.target.value })} />
          <label htmlFor="usage-to">to</label>
          <input id="usage-to" className="input" type="date" value={to} min={from} onChange={(e) => setQuery({ to: e.target.value })} />
        </div>
      </div>

      <ErrorBanner error={summary.error} onRetry={summary.reload} />
      <div className="stats">
        <Stat
          label="Total cost"
          value={s ? usd(s.costUsd) : "—"}
          hint={s ? `${unpriced ? "unpriced · " : ""}${int(s.records)} ${s.records === 1 ? "row" : "rows"}` : undefined}
        />
        <Stat
          label="Tokens"
          value={s ? compact(s.tokens) : "—"}
          hint={
            s && (s.sampledTokens ?? 0) > 0
              ? `${compact(Math.max(0, s.tokens - (s.sampledTokens ?? 0)))} training/other · ${compact(s.sampledTokens)} sampled`
              : undefined
          }
        />
        <Stat label="Sampled tokens" value={s ? compact(s.sampledTokens ?? 0) : "—"} hint="trainer completions" />
        {(s?.byKind ?? []).map((k) => (
          <Stat key={k.kind} label={KIND_LABEL[k.kind] ?? k.kind} value={usd(k.costUsd)} hint={`${compact(k.tokens)} tokens`} />
        ))}
      </div>

      <Card
        title="Breakdown"
        actions={<Segmented label="Group by" value={by} onChange={(v) => setQuery({ by: v === "day" ? undefined : v })} options={GROUPS} />}
        tight
      >
        <div className="table-wrap" tabIndex={0}>
          <table className="table">
            <thead>
              <tr>
                <th>{GROUPS.find((g) => g.value === by)?.label}</th>
                <th>{unpriced ? "Share (tokens)" : "Share"}</th>
                <th className="right">Rows</th>
                <th className="right">Tokens</th>
                <th className="right">Cost</th>
              </tr>
            </thead>
            <tbody>
              {summary.loading && !s && <SkeletonRows cols={5} />}
              {(s?.groups ?? []).map((g) => {
                const pctWidth = maxGroupCost > 0 ? (g.costUsd / maxGroupCost) * 100 : maxGroupTokens > 0 ? (g.tokens / maxGroupTokens) * 100 : 0;
                return (
                  <tr key={g.key ?? "none"}>
                    <td className={g.key ? "mono" : "faint"}>{g.key ?? "(none)"}</td>
                    <td className="share">
                      <div className="progress slim">
                        <span style={{ width: `${pctWidth.toFixed(1)}%` }} />
                      </div>
                    </td>
                    <td className="right num muted">{int(g.records)}</td>
                    <td className="right num">{compact(g.tokens)}</td>
                    <td className="right num">{usd(g.costUsd)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        {s && s.records === 0 && (
          <Empty title="No usage in this period" icon={<IconUsage />}>
            Pick another range, or start a run or an eval.
          </Empty>
        )}
      </Card>

      <div className="grid-2">
        <TopTable title="Top runs" refs={s?.topRuns ?? []} />
        <TopTable title="Top evals" refs={s?.topEvals ?? []} />
      </div>

      <Card title="Usage ledger" count={rows.loading ? undefined : `${int(rows.items.length)}${rows.hasMore ? "+" : ""}`} tight>
        <ErrorBanner error={rows.error} onRetry={rows.reload} />
        <div className="table-wrap" tabIndex={0}>
          <table className="table">
            <thead>
              <tr>
                <th>Time</th>
                <th>Kind</th>
                <th>Run / eval</th>
                <th className="right">Attempt</th>
                <th className="right">Tokens</th>
                <th className="right">Sampled</th>
                <th className="right">Cost</th>
              </tr>
            </thead>
            <tbody>
              {rows.loading && <SkeletonRows cols={7} />}
              {rows.items.map((r) => (
                <tr key={r.id}>
                  <td className="muted">{dateTime(r.createdAt, { utc: true })}</td>
                  <td>
                    <span className="chip">{r.kind}</span>
                  </td>
                  <td>
                    <RefLink kind={r.kind} id={r.refId} name={r.refName} />
                  </td>
                  <td className="right num muted">{r.attempt}</td>
                  <td className="right num">{int(r.tokens)}</td>
                  <td
                    className="right num muted"
                    title={r.promptTokens ? `${int(r.promptTokens)} prompt · ${int(r.sampledTokens ?? 0)} sampled` : undefined}
                  >
                    {r.sampledTokens ? int(r.sampledTokens) : "—"}
                  </td>
                  <td className="right num">{usd(r.costUsd)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {!rows.loading && !rows.error && rows.items.length === 0 && (
          <Empty title="No usage rows in this period" icon={<IconUsage />}>
            Recorded token and cost entries appear here as runs, trainers and evals flush usage.
          </Empty>
        )}
        <LoadMore list={rows} label="Show older rows" note="The totals above cover the whole period." />
      </Card>
    </div>
  );
};
