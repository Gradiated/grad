import { useEffect, useMemo, useRef, useState } from "react";

import type { SampleResult, Snapshot, Trainer, TrainerOp } from "@sdk/generated/models.js";

import { ChartCard, LineChart, smooth, type ChartColor } from "../components/chart.js";
import { CheckpointEditor } from "../components/checkpoint-editor.js";
import { IconChevron, IconEdit, IconPlayground, IconSearch, IconStop, IconTrainers } from "../components/icons.js";
import { Badge, Banner, Card, Confirm, CopyButton, CopyLinkButton, DetailSkeleton, Empty, ErrorBanner, LoadMore, Meter, RowTitle, rowLink, SearchBox, Segmented, SkeletonRows, Stat, StatusBadge, useToast, type Tone } from "../components/ui.js";
import { useApi } from "../lib/api.js";
import { ago, compact, dateTime, duration, int, num, pct, time, usd } from "../lib/format.js";
import { useDebounced, useNow, usePagedList, useResource, useTitle } from "../lib/hooks.js";
import { Link, setQuery, useLocation } from "../lib/router.js";

/** A closed or failed trainer never changes again. */
export const isEndedTrainer = (t: Pick<Trainer, "status">): boolean => t.status === "closed" || t.status === "failed";

const sampleQueueDepth = (t: Pick<Trainer, "sampleQueue">): number => (t.sampleQueue?.queued ?? 0) + (t.sampleQueue?.running ?? 0);

/** Queued, loading, closing or ready with work: a GPU is (about to be) busy with it. Parked holds no GPU. */
const isBusy = (t: Pick<Trainer, "status" | "pendingOps" | "sampleQueue" | "closing">): boolean =>
  t.status === "queued" || t.status === "loading" || Boolean(t.closing) || (t.status === "ready" && (t.pendingOps > 0 || sampleQueueDepth(t) > 0));

export interface TrainerActivity {
  label: string;
  short: string;
  detail: string;
  tone: Tone;
  live: boolean;
}

/** Live activity phase derived from trainer state, sample_queue, and active ops. */
export const trainerActivitySummary = (
  t: Pick<Trainer, "status" | "step" | "totalSteps" | "pendingOps" | "sampleQueue" | "closing" | "queueMessage" | "error" | "model" | "idleTimeoutS">,
  ops: readonly TrainerOp[] = [],
): TrainerActivity => {
  const sq = t.sampleQueue ?? { queued: 0, running: 0 };
  const stepLabel = t.totalSteps ? `step ${int(t.step)} / ${int(t.totalSteps)}` : `step ${int(t.step)}`;

  if (t.status === "closed") {
    return { label: "Closed", short: `Closed · ${stepLabel}`, detail: "Final state saved · GPU released", tone: "", live: false };
  }
  if (t.status === "failed") {
    return { label: "Failed", short: `Failed · ${stepLabel}`, detail: t.error ?? "Trainer failed", tone: "red", live: false };
  }
  if (t.status === "parked") {
    return { label: "Parked ($0/hr)", short: `Parked ($0/hr) · ${stepLabel}`, detail: "State saved · no GPU held · resumes on next op", tone: "amber", live: false };
  }
  if (t.status === "queued") {
    return { label: "Queued", short: "Queued for GPU", detail: t.queueMessage ?? "Waiting for a GPU worker", tone: "amber", live: true };
  }
  if (t.status === "loading") {
    return { label: "Loading model", short: "Loading model", detail: `Loading ${t.model} and LoRA weights`, tone: "blue", live: true };
  }
  if (t.closing) {
    return { label: "Closing", short: "Closing", detail: "Draining submitted ops and saving final state", tone: "amber", live: true };
  }

  const runningSampleOps = ops.filter((o) => o.type === "sample" && o.status === "running").length;
  const queuedSampleOps = ops.filter((o) => o.type === "sample" && o.status === "queued").length;
  const runningSamples = Math.max(sq.running, runningSampleOps);
  const queuedSamples = Math.max(sq.queued, queuedSampleOps);

  if (runningSamples > 0 || queuedSamples > 0) {
    const label = `Sampling · ${int(runningSamples)} running, ${int(queuedSamples)} queued`;
    return {
      label,
      short: `Sampling · ${int(runningSamples)}r / ${int(queuedSamples)}q`,
      detail: `${stepLabel}${t.pendingOps > 0 ? ` · ${int(t.pendingOps)} train op${t.pendingOps === 1 ? "" : "s"} pending` : ""}`,
      tone: "accent",
      live: true,
    };
  }

  const activeTrainOp = ops.find((o) => o.status === "running" && (o.type === "forward_backward" || o.type === "optim_step" || o.type === "forward"));
  if (activeTrainOp || t.pendingOps > 0 || t.step > 0 || (t.totalSteps ?? 0) > 0) {
    const label = `Training (${stepLabel})`;
    return {
      label,
      short: label,
      detail: activeTrainOp
        ? `Running ${activeTrainOp.type}${t.pendingOps > 1 ? ` · ${int(t.pendingOps - 1)} queued` : ""}`
        : t.pendingOps > 0
          ? `${int(t.pendingOps)} train op${t.pendingOps === 1 ? "" : "s"} queued`
          : "On GPU · ready for next op",
      tone: "blue",
      live: true,
    };
  }

  return { label: "Ready · Idle on GPU", short: "Ready", detail: "Waiting for first op", tone: "green", live: true };
};

export interface TrainerChartSpec {
  id: string;
  title: string;
  x: number[];
  values: (number | null)[];
  color: ChartColor;
  format: (v: number) => string;
  latest: string;
  source: "op" | "logged";
}

const LOGGED_KEY_ORDER = ["mean_reward", "mean_turns", "kl_policy_ref", "kl_policy_ref_v2", "groups_used", "groups_skipped"];
const LOGGED_PALETTE: ChartColor[] = ["--chart-2", "--chart-3", "--chart-4", "--chart-5", "--chart-1"];

const formatMetricTitle = (key: string): string =>
  key
    .replace(/[._/]+/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());

const formatLr = (v: number): string => (Math.abs(v) > 0 && Math.abs(v) < 0.001 ? v.toExponential(2) : num(v, 5));

const lastFinite = (values: (number | null)[]): number | null => {
  for (let i = values.length - 1; i >= 0; i--) {
    const v = values[i];
    if (v !== null && v !== undefined && Number.isFinite(v)) return v;
  }
  return null;
};

/** Builds chart specs for built-in op metrics and client-logged RL metrics. */
export const buildTrainerMetricCharts = (
  trainer: Pick<Trainer, "loggedMetrics">,
  ops: readonly TrainerOp[],
): { builtIn: TrainerChartSpec[]; logged: TrainerChartSpec[] } => {
  const orderedOps = [...ops]
    .filter((o) => o.status === "done")
    .sort((a, b) => (a.seq ?? Number.MAX_SAFE_INTEGER) - (b.seq ?? Number.MAX_SAFE_INTEGER) || Date.parse(a.createdAt) - Date.parse(b.createdAt));

  const seriesMap = {
    loss: { x: [] as number[], y: [] as (number | null)[] },
    grad_norm: { x: [] as number[], y: [] as (number | null)[] },
    lr: { x: [] as number[], y: [] as (number | null)[] },
    entropy: { x: [] as number[], y: [] as (number | null)[] },
    clip_fraction: { x: [] as number[], y: [] as (number | null)[] },
    kl_sample_train: { x: [] as number[], y: [] as (number | null)[] },
    cost: { x: [] as number[], y: [] as (number | null)[] },
  };

  let curStep = 0;
  let cumCost = 0;
  let opIndex = 0;
  const pushPoint = (target: { x: number[]; y: (number | null)[] }, xVal: number, yVal: number | null | undefined) => {
    if (yVal === null || yVal === undefined || !Number.isFinite(yVal)) return;
    const prevX = target.x.at(-1);
    const nextX = prevX !== undefined && xVal <= prevX ? prevX + 1 : xVal;
    target.x.push(nextX);
    target.y.push(yVal);
  };

  for (const op of orderedOps) {
    opIndex += 1;
    const r = op.result;
    if (r?.type === "optim_step") {
      curStep = r.step;
      if (!r.skipped) {
        pushPoint(seriesMap.grad_norm, curStep, r.gradNorm);
        pushPoint(seriesMap.lr, curStep, r.lr);
      }
    } else if (r?.type === "forward_backward") {
      const x = curStep > 0 ? curStep : opIndex;
      pushPoint(seriesMap.loss, x, r.loss);
      pushPoint(seriesMap.entropy, x, r.metrics?.entropy);
      pushPoint(seriesMap.clip_fraction, x, r.metrics?.clipFraction);
      pushPoint(seriesMap.kl_sample_train, x, r.metrics?.klSampleTrain);
    }
    if (Number.isFinite(op.usage.costUsd) && op.usage.costUsd > 0) {
      cumCost += op.usage.costUsd;
      pushPoint(seriesMap.cost, curStep > 0 ? curStep : opIndex, cumCost);
    }
  }

  const builtInDefs: Array<{
    id: keyof typeof seriesMap;
    title: string;
    color: ChartColor;
    format: (v: number) => string;
  }> = [
    { id: "loss", title: "Loss", color: "--chart-1", format: (v) => num(v, 4) },
    { id: "grad_norm", title: "Grad norm", color: "--chart-3", format: (v) => num(v, 3) },
    { id: "lr", title: "Learning rate", color: "--chart-4", format: formatLr },
    { id: "entropy", title: "Entropy", color: "--chart-2", format: (v) => num(v, 3) },
    { id: "clip_fraction", title: "Clip fraction", color: "--chart-5", format: (v) => pct(v) },
    { id: "kl_sample_train", title: "KL (sample → train)", color: "--chart-4", format: (v) => num(v, 4) },
    { id: "cost", title: "Cumulative cost", color: "--chart-1", format: (v) => usd(v) },
  ];

  const builtIn: TrainerChartSpec[] = [];
  for (const def of builtInDefs) {
    const s = seriesMap[def.id];
    const latest = lastFinite(s.y);
    if (s.x.length === 0 || latest === null) continue;
    builtIn.push({
      id: def.id,
      title: def.title,
      x: s.x,
      values: s.y,
      color: def.color,
      format: def.format,
      latest: def.format(latest),
      source: "op",
    });
  }

  const points = trainer.loggedMetrics ?? [];
  const keySet = new Set<string>();
  for (const pt of points) {
    for (const [k, v] of Object.entries(pt.metrics ?? {})) {
      if (typeof v === "number" && Number.isFinite(v)) keySet.add(k);
    }
  }
  const orderedKeys = [...keySet].sort((a, b) => {
    const ia = LOGGED_KEY_ORDER.indexOf(a);
    const ib = LOGGED_KEY_ORDER.indexOf(b);
    if (ia !== -1 || ib !== -1) return (ia === -1 ? 999 : ia) - (ib === -1 ? 999 : ib);
    return a.localeCompare(b);
  });

  const logged: TrainerChartSpec[] = [];
  orderedKeys.forEach((key, idx) => {
    const x: number[] = [];
    const y: (number | null)[] = [];
    for (const pt of points) {
      const val = pt.metrics?.[key];
      if (typeof val !== "number" || !Number.isFinite(val)) continue;
      const prevX = x.at(-1);
      x.push(prevX !== undefined && pt.step <= prevX ? prevX + 1 : pt.step);
      y.push(val);
    }
    const latest = lastFinite(y);
    if (x.length === 0 || latest === null) return;
    const fmt = (v: number) => num(v, 4);
    logged.push({
      id: `logged:${key}`,
      title: formatMetricTitle(key),
      x,
      values: y,
      color: LOGGED_PALETTE[idx % LOGGED_PALETTE.length] ?? "--chart-2",
      format: fmt,
      latest: fmt(latest),
      source: "logged",
    });
  });

  return { builtIn, logged };
};

/** Exact int32 element count from a wire tensor's base64 length without decoding. */
const tensorTokenCount = (b64: string | undefined): number => {
  if (!b64) return 0;
  const pad = b64.endsWith("==") ? 2 : b64.endsWith("=") ? 1 : 0;
  return Math.max(0, Math.floor(((b64.length / 4) * 3 - pad) / 4));
};

/** Busy fraction `(train_s + sample_s) / ready_s`, or null when `ready_s <= 0`. */
export const busyFraction = (u: Trainer["utilization"] | null | undefined): number | null => {
  if (!u || !Number.isFinite(u.readyS) || u.readyS <= 0) return null;
  const train = Number.isFinite(u.trainS) ? Math.max(0, u.trainS) : 0;
  const sample = Number.isFinite(u.sampleS) ? Math.max(0, u.sampleS) : 0;
  return Math.min(1, (train + sample) / u.readyS);
};

/** Compact seconds formatter for utilization counters and TTLs. */
export const formatSecs = (s: number | null | undefined): string => {
  if (s === null || s === undefined || !Number.isFinite(s) || s < 0) return "—";
  if (s === 0) return "0s";
  if (s < 10) return `${s.toFixed(1)}s`;
  return duration(s * 1000);
};

const formatTtl = (s: number): string => (s % 60 === 0 && s >= 60 ? `${s / 60} min` : `${int(s)} s`);

const STATUS_NOTE: Record<string, string> = {
  queued: "waiting for a GPU",
  loading: "loading the base",
  ready: "on a GPU",
  parked: "idle, no GPU held",
};

const adapterOf = (t: Trainer): string => `LoRA r${t.adapter.rank} α${t.adapter.alpha}`;

export const TrainersPage = () => {
  const { client } = useApi();
  const now = useNow();
  const { query } = useLocation();
  const q = query.get("q") ?? "";
  const search = useDebounced(q.trim());
  const list = usePagedList((cursor, signal) => client.listTrainers({ limit: 50, cursor, q: search || undefined }, { signal }), [search], {
    pollMs: (page) => (page?.data.some(isBusy) ? 3000 : 15_000),
  });
  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Trainers</h1>
          <div className="page-sub">LoRAs a client drives op by op (custom training loops), newest first.</div>
        </div>
      </div>
      <div className="toolbar">
        <div className="grow" />
        <SearchBox value={q} onChange={(v) => setQuery({ q: v }, { replace: true })} placeholder="Filter by name or id" label="Filter trainers" />
      </div>
      <ErrorBanner error={list.error} onRetry={list.reload} stale={list.items.length > 0} />
      <div className="card">
        <div className="table-wrap" tabIndex={0}>
          <table className="table">
            <thead>
              <tr>
                <th>Trainer</th>
                <th>Status</th>
                <th>Model</th>
                <th className="right">Step</th>
                <th className="right">Cost</th>
                <th className="right">Created</th>
              </tr>
            </thead>
            <tbody aria-busy={list.loading}>
              {list.loading && <SkeletonRows cols={6} />}
              {list.items.map((t) => {
                const href = `/trainers/${encodeURIComponent(t.id)}`;
                const samples = sampleQueueDepth(t);
                const note =
                  t.closing && !isEndedTrainer(t)
                    ? "closing"
                    : t.pendingOps > 0 && samples > 0
                      ? `${int(t.pendingOps)} pending · ${int(samples)} sample`
                      : t.pendingOps > 0
                        ? `${int(t.pendingOps)} pending`
                        : samples > 0
                          ? `${int(samples)} sample queued`
                          : (STATUS_NOTE[t.status] ?? (t.closedAt ? `closed ${ago(t.closedAt, now)}` : "—"));
                return (
                  <tr key={t.id} {...rowLink(href)}>
                    <td>
                      <div className="cell-main">
                        <RowTitle href={href}>{t.name}</RowTitle>
                        <span className="sub">{t.id}</span>
                      </div>
                    </td>
                    <td className="cell-status">
                      <div className="cell-stack">
                        <span className="actions">
                          <StatusBadge status={t.status} />
                          <Badge tone={(t.mode ?? "train") === "sample" ? "accent" : ""}>{t.mode ?? "train"}</Badge>
                          {t.closing && !isEndedTrainer(t) && <Badge tone="amber">closing</Badge>}
                        </span>
                        <span className="small muted">{note}</span>
                      </div>
                    </td>
                    <td className="clip" title={t.model}>
                      <div className="cell-main">
                        <span className="title mono">{t.model}</span>
                        <span className="sub">{adapterOf(t)}</span>
                      </div>
                    </td>
                    <td className="right num">{int(t.step)}</td>
                    <td className="right num">
                      <div className="cell-main">
                        <span>{usd(t.usage.costUsd)}</span>
                        <span className="faint small">of {usd(t.maxCostUsd)}</span>
                      </div>
                    </td>
                    <td className="right muted" title={t.createdAt}>
                      {ago(t.createdAt, now)}
                    </td>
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
            <Empty title="No trainers match" icon={<IconSearch />} />
          ) : (
            <Empty title="No trainers yet" icon={<IconTrainers />}>
              Start one with <code>client.trainers.create(...)</code> to write your own training loop.
            </Empty>
          ))}
        <LoadMore list={list} label="Load older trainers" />
      </div>
    </div>
  );
};

/** An op's run time: most take well under a second, so "0.18s" below 10 s. */
const took = (ms: number): string => (ms >= 0 && ms < 10_000 ? `${(ms / 1000).toFixed(2)}s` : duration(ms));

/** Worker compute time: milliseconds below 1 s, seconds above. */
export const formatComputeMs = (ms: number | null | undefined): string => {
  if (ms === null || ms === undefined || !Number.isFinite(ms) || ms < 0) return "—";
  return ms < 1000 ? `${int(ms)}ms` : took(ms);
};

/** One line for an op's outcome: its error, or the result's headline number. */
export const opOutcome = (op: TrainerOp): string => {
  if (op.error) return `${op.error.code}: ${op.error.message}`;
  const r = op.result;
  if (!r) return op.status === "done" && op.resultUrl ? "large result (fetch it with the SDK)" : "—";
  switch (r.type) {
    case "forward_backward": {
      const parts = [`loss ${num(r.loss)}`, `${compact(r.metrics.trainedTokens)} trained tokens`];
      if (r.metrics.klSampleTrain !== undefined) parts.push(`kl ${num(r.metrics.klSampleTrain, 3)}`);
      if (r.metrics.entropy !== undefined) parts.push(`entropy ${num(r.metrics.entropy, 3)}`);
      if (r.metrics.clipFraction !== undefined) parts.push(`clip ${pct(r.metrics.clipFraction)}`);
      return parts.join(" · ");
    }
    case "forward":
      return r.loss === null ? `${int(r.logprobs.length)} log-prob rows` : `loss ${num(r.loss)}`;
    case "optim_step": {
      if (r.skipped) return `step ${int(r.step)} · skipped (no gradients)`;
      const parts = [`step ${int(r.step)}`, `grad_norm ${num(r.gradNorm)}`];
      if (r.lr !== undefined) parts.push(`lr ${num(r.lr)}`);
      return parts.join(" · ");
    }
    case "sample":
      return `${int(r.results.reduce((n, p) => n + p.samples.length, 0))} samples`;
    case "save_state": {
      const parts = [`checkpoint ${r.checkpoint.id}`];
      if (r.checkpoint.expiresAt) parts.push(`expires ${dateTime(r.checkpoint.expiresAt)}`);
      const metaCount = r.checkpoint.metadata ? Object.keys(r.checkpoint.metadata).length : 0;
      if (metaCount > 0) parts.push(`${int(metaCount)} metadata key${metaCount === 1 ? "" : "s"}`);
      return parts.join(" · ");
    }
    case "export":
      return `artifact ${r.artifact.name}@${r.artifact.version}`;
    case "render":
      return `${int(r.data.length)} rendered`;
    case "snapshot":
      return `snapshot @${int(r.snapshot.seq)} · step ${int(r.snapshot.step)}`;
    default:
      return "—";
  }
};

export const TrainerDetailPage = ({ id }: { id: string }) => {
  const { client } = useApi();
  const { query } = useLocation();
  const now = useNow(5000);
  const res = useResource((signal) => client.getTrainer(id, { signal }), [id], {
    pollMs: (t) => (t && isEndedTrainer(t) ? undefined : t && isBusy(t) ? 2000 : 10_000),
  });
  const t = res.data;
  const ended = t ? isEndedTrainer(t) : false;
  const busyNow = t ? isBusy(t) : false;
  const opsList = usePagedList((cursor, signal) => client.listTrainerOps(id, { limit: 50, cursor }, { signal }), [id], {
    pollMs: (page) => (ended && !page?.data.some((o) => o.status === "queued" || o.status === "running") ? undefined : busyNow ? 2000 : 10_000),
  });
  const [closingDialog, setClosingDialog] = useState(false);
  const [editingLastCkpt, setEditingLastCkpt] = useState(false);
  const activeTab: "ops" | "samples" = query.get("tab") === "samples" ? "samples" : "ops";
  useTitle(t?.name);

  // An op finishing changes the trainer's step, usage and pending count.
  const finishedOps = opsList.items.filter((o) => o.status === "done" || o.status === "failed").length;
  const seenFinished = useRef(finishedOps);
  useEffect(() => {
    if (seenFinished.current === finishedOps) return;
    seenFinished.current = finishedOps;
    res.reload();
  }, [finishedOps, res.reload]);

  if (!t) {
    return (
      <div className="page">
        <Crumbs name={id} />
        {res.error ? <ErrorBanner error={res.error} onRetry={res.reload} /> : <DetailSkeleton label="Loading trainer" />}
      </div>
    );
  }

  const mode = t.mode ?? "train";
  const committed = t.usage.costUsd + t.reservedCostUsd;
  const util = t.utilization ?? { trainS: 0, sampleS: 0, readyS: 0 };
  const busy = busyFraction(util);
  const sq = t.sampleQueue ?? { queued: 0, running: 0 };
  const sqTotal = sq.queued + sq.running;
  const utilTitle = `train ${formatSecs(util.trainS)} · sample ${formatSecs(util.sampleS)} · ready ${formatSecs(util.readyS)}`;
  const showSampled = mode === "sample" || (t.usage.sampledTokens !== undefined && t.usage.sampledTokens > 0);
  const totalSteps = t.totalSteps ?? null;
  const sampleOpsCount = opsList.items.filter((o) => o.type === "sample" && o.status === "done").length;

  return (
    <div className="page">
      <Crumbs name={t.name} />
      <div className="page-header">
        <div>
          <h1 className="page-title">
            {t.name}
            <StatusBadge status={t.status} />
            <Badge tone={mode === "sample" ? "accent" : ""}>{mode}</Badge>
            {t.closing && !ended && <Badge tone="amber">closing</Badge>}
          </h1>
          <div className="page-sub">
            <span className="group">
              <span className="mono">{t.id}</span>
              <CopyButton text={t.id} label="Copy trainer id" />
            </span>
            <span className="sep" />
            <span className="group">
              <span className="chip">{adapterOf(t)}</span>
              <span className="mono">{t.model}</span>
            </span>
            {t.fromArtifact && (
              <>
                <span className="sep" />
                <span>
                  from{" "}
                  <Link className="link mono" href={`/artifacts/${encodeURIComponent(t.fromArtifact)}`}>
                    {t.fromArtifact}
                  </Link>
                </span>
              </>
            )}
            {t.fromCheckpoint && (
              <>
                <span className="sep" />
                <span>
                  resumed from <span className="mono">{t.fromCheckpoint}</span>
                </span>
              </>
            )}
            <span className="sep" />
            <span title={dateTime(t.createdAt)}>created {ago(t.createdAt, now)}</span>
            {t.closedAt && (
              <>
                <span className="sep" />
                <span title={dateTime(t.closedAt)}>closed {ago(t.closedAt, now)}</span>
              </>
            )}
          </div>
        </div>
        <div className="actions">
          <CopyLinkButton url={t.consoleUrl} label="Copy link" />
          {!ended && (
            <button type="button" className="btn danger" onClick={() => setClosingDialog(true)}>
              <IconStop /> Close
            </button>
          )}
        </div>
      </div>

      <TrainerPhaseBar trainer={t} ops={opsList.items} />

      {t.status === "failed" && t.error && (
        <Banner>
          {t.error}
          {t.lastCheckpoint && (
            <>
              {" "}
              Resume with <code>from_checkpoint="{t.lastCheckpoint}"</code>.
            </>
          )}
        </Banner>
      )}
      {t.closing && !ended && <Banner tone="info">Closing: finishing submitted ops, saving the final checkpoint and releasing the GPU. New ops are refused.</Banner>}
      {t.status === "queued" && t.queueMessage && <Banner tone="info">{t.queueMessage}</Banner>}
      {t.status === "parked" && <Banner tone="info">Parked after {t.idleTimeoutS % 60 === 0 ? `${t.idleTimeoutS / 60} min` : `${t.idleTimeoutS} s`} without an op: its state is saved and it holds no GPU or cost. The next op resumes it.</Banner>}
      {!ended && t.maxCostUsd > 0 && committed >= t.maxCostUsd * 0.85 && (
        <Banner tone="warn">
          {usd(committed)} of the {usd(t.maxCostUsd)} cap is spent or reserved. At the cap, ops that process tokens are refused; optim_step, save_state, export, render and close still work.
        </Banner>
      )}

      <div className="stats">
        <Stat
          label="Step"
          value={totalSteps ? `${int(t.step)} / ${int(totalSteps)}` : int(t.step)}
          hint={totalSteps ? `${Math.min(100, Math.round((t.step / totalSteps) * 100))}% of target` : "optimizer steps"}
        />
        <Stat label="Pending ops" value={int(t.pendingOps)} hint={`next seq ${int(t.nextSeq)}`} />
        <Stat label="Sample queue" value={int(sqTotal)} hint={`${int(sq.running)} running · ${int(sq.queued)} queued`} />
        <div className="stat">
          <div className="stat-label">GPU busy</div>
          <div className="stat-value" title={utilTitle}>
            {busy !== null ? pct(busy) : "—"}
          </div>
          <div className="stat-hint" title={utilTitle}>
            train {formatSecs(util.trainS)} · sample {formatSecs(util.sampleS)} · ready {formatSecs(util.readyS)}
          </div>
        </div>
        <Stat label="Tokens" value={compact(t.usage.tokens)} hint={`${usd(t.pricePerMillionTokens)} / M`} />
        {showSampled && (
          <Stat
            label="Sampled tokens"
            value={compact(t.usage.sampledTokens ?? 0)}
            hint={t.usage.promptTokens !== undefined ? `${compact(t.usage.promptTokens)} prompt` : "completions"}
          />
        )}
        <div className="stat">
          <div className="stat-label">Cost</div>
          <div className="stat-value">{usd(t.usage.costUsd)}</div>
          <div className="stat-hint">
            of {usd(t.maxCostUsd)} cap{t.reservedCostUsd > 0 ? ` · ${usd(t.reservedCostUsd)} reserved` : ""}
          </div>
          <Meter label="Cost and reservations against the cap" value={committed} max={t.maxCostUsd} />
        </div>
        <div className="stat">
          <div className="stat-label">Last checkpoint</div>
          <div className={`stat-value${t.lastCheckpoint ? " stat-value-sm mono" : ""}`} title={t.lastCheckpoint ?? undefined}>
            {t.lastCheckpoint ?? "—"}
          </div>
          {t.lastCheckpoint ? (
            <div className="stat-actions">
              <span className="truncate" title={t.checkpointTtlS ? `resume with from_checkpoint · auto TTL ${formatTtl(t.checkpointTtlS)}` : "resume with from_checkpoint"}>
                resume with from_checkpoint{t.checkpointTtlS ? ` · auto TTL ${formatTtl(t.checkpointTtlS)}` : ""}
              </span>
              <CopyButton text={t.lastCheckpoint} label="Copy checkpoint id" />
              <button type="button" className="btn ghost sm icon" title="Edit TTL / Metadata" aria-label="Edit last checkpoint TTL / Metadata" onClick={() => setEditingLastCkpt(true)}>
                <IconEdit />
              </button>
              <Link className="btn ghost sm icon" href={`/playground?checkpoint=${encodeURIComponent(t.lastCheckpoint)}`} title="Chat in Playground" aria-label="Chat with last checkpoint in Playground">
                <IconPlayground />
              </Link>
            </div>
          ) : (
            <div className="stat-hint">{t.checkpointTtlS ? `auto TTL ${formatTtl(t.checkpointTtlS)}` : "none saved yet"}</div>
          )}
        </div>
      </div>

      <TrainerMetricsSection trainer={t} ops={opsList.items} />
      <Snapshots trainer={t} now={now} onChange={res.reload} />

      <div className="toolbar">
        <Segmented
          label="Trainer activity view"
          value={activeTab}
          onChange={(v) => setQuery({ tab: v === "ops" ? undefined : v }, { replace: true })}
          options={[
            { value: "ops", label: "Ops", count: opsList.items.length || undefined },
            { value: "samples", label: "Recent Samples", count: sampleOpsCount || undefined },
          ]}
        />
      </div>

      {activeTab === "samples" ? (
        <RecentSamples list={opsList} />
      ) : (
        <Ops list={opsList} onChange={res.reload} />
      )}

      {closingDialog && <CloseDialog trainer={t} onDone={res.reload} onClose={() => setClosingDialog(false)} />}
      {editingLastCkpt && t.lastCheckpoint && (
        <CheckpointEditor checkpointId={t.lastCheckpoint} onSaved={() => res.reload()} onClose={() => setEditingLastCkpt(false)} />
      )}
    </div>
  );
};

const TrainerPhaseBar = ({ trainer, ops }: { trainer: Trainer; ops: readonly TrainerOp[] }) => {
  const activity = trainerActivitySummary(trainer, ops);
  const totalSteps = trainer.totalSteps ?? null;
  const pctDone = totalSteps && totalSteps > 0 ? Math.min(100, (trainer.step / totalSteps) * 100) : null;
  return (
    <div className={`trainer-phase-bar${activity.tone ? ` ${activity.tone}` : ""}`} role="status" aria-label="Trainer activity phase">
      <div className="trainer-phase-main">
        <Badge tone={activity.tone} live={activity.live}>
          {activity.label}
        </Badge>
        <span className="small muted">{activity.detail}</span>
      </div>
      {pctDone !== null && (
        <div className="trainer-phase-progress small muted num" title={`${int(trainer.step)} / ${int(totalSteps!)} optimizer steps`}>
          <span className="progress slim">
            <span style={{ width: `${pctDone.toFixed(1)}%` }} />
          </span>
          <span>{Math.round(pctDone)}%</span>
        </div>
      )}
    </div>
  );
};

const TrainerMetricsSection = ({ trainer, ops }: { trainer: Trainer; ops: readonly TrainerOp[] }) => {
  const { builtIn, logged } = useMemo(() => buildTrainerMetricCharts(trainer, ops), [trainer, ops]);
  const all = [...logged, ...builtIn];
  if (all.length === 0) return null;

  return (
    <div className="chart-grid" aria-label="Trainer metrics charts">
      {all.map((chart) => {
        const useSmooth = chart.values.length >= 6;
        const series = useSmooth
          ? [
              { label: "raw", values: chart.values, color: chart.color, faint: true },
              { label: chart.title.toLowerCase(), values: smooth(chart.values, 0.7), color: chart.color },
            ]
          : [{ label: chart.title.toLowerCase(), values: chart.values, color: chart.color, sparse: chart.values.length <= 2 }];
        return (
          <ChartCard
            key={chart.id}
            title={chart.title}
            value={chart.latest}
            legend={[{ label: chart.source === "logged" ? "logged" : "op", color: chart.color }]}
          >
            <LineChart x={chart.x} series={series} format={chart.format} height={180} />
          </ChartCard>
        );
      })}
    </div>
  );
};

const RecentSamples = ({ list }: { list: ReturnType<typeof usePagedList<TrainerOp>> }) => {
  const sampleOps = useMemo(() => list.items.filter((o) => o.type === "sample"), [list.items]);
  const flattened = useMemo(() => {
    const out: Array<{
      op: TrainerOp;
      promptIndex: number;
      promptTokens: number;
      sampleIndex: number;
      text: string;
      reasoning?: string | null;
      finishReason: string;
      generatedTokens: number;
    }> = [];
    for (const op of sampleOps) {
      if (op.result?.type !== "sample") continue;
      const sr: SampleResult = op.result;
      sr.results.forEach((promptRes, pIdx) => {
        const promptToks = tensorTokenCount(promptRes.promptTokens?.b64);
        promptRes.samples.forEach((s, sIdx) => {
          const text = s.text || (typeof s.message?.content === "string" ? s.message.content : "");
          out.push({
            op,
            promptIndex: pIdx,
            promptTokens: promptToks,
            sampleIndex: sIdx,
            text,
            reasoning: s.message?.reasoningContent ?? null,
            finishReason: s.finishReason,
            generatedTokens: tensorTokenCount(s.tokens?.b64),
          });
        });
      });
    }
    return out;
  }, [sampleOps]);

  return (
    <Card title="Recent Samples" count={flattened.length ? int(flattened.length) : undefined} tight>
      <ErrorBanner error={list.error} onRetry={list.reload} stale={list.items.length > 0} />
      {list.loading && list.items.length === 0 ? (
        <div className="skeleton-block" aria-label="Loading recent samples">
          <div className="skeleton" />
        </div>
      ) : flattened.length === 0 ? (
        <Empty title="No inline sample generations yet">
          {sampleOps.some((o) => o.resultUrl) ? (
            <>Recent sample ops stored large outputs in object storage; inspect them with the SDK via <code>op.result()</code>.</>
          ) : (
            <>Run <code>trainer.sample(...)</code> or <code>snapshot.sample(...)</code> to inspect live RL generations here.</>
          )}
        </Empty>
      ) : (
        <div className="sample-list">
          {flattened.slice(0, 30).map((item) => (
            <article className="sample-card" key={`${item.op.id}:${item.promptIndex}:${item.sampleIndex}`}>
              <header className="sample-card-head">
                <span className="actions">
                  <span className="mono small">
                    {item.op.seq !== null && item.op.seq !== undefined ? `seq #${int(item.op.seq)}` : item.op.id}
                  </span>
                  {item.op.snapshotSeq !== null && item.op.snapshotSeq !== undefined && (
                    <span className="chip mono">@{int(item.op.snapshotSeq)}</span>
                  )}
                  <Badge tone={item.finishReason === "stop" ? "green" : item.finishReason === "length" ? "amber" : "red"}>
                    {item.finishReason}
                  </Badge>
                </span>
                <span className="small muted num">
                  {item.promptTokens > 0 ? `${int(item.promptTokens)} prompt · ` : ""}
                  {int(item.generatedTokens)} gen tokens
                  {item.op.computeMs !== null && item.op.computeMs !== undefined ? ` · ${formatComputeMs(item.op.computeMs)}` : ""}
                </span>
              </header>
              <div className="sample-card-body">
                {item.reasoning && <pre className="sample-reasoning">{item.reasoning}</pre>}
                <pre className="sample-completion">{item.text || "(empty completion)"}</pre>
              </div>
            </article>
          ))}
        </div>
      )}
      <LoadMore list={list} label="Load older ops" />
    </Card>
  );
};

const Crumbs = ({ name }: { name: string }) => (
  <div className="crumbs">
    <Link href="/trainers">Trainers</Link>
    <IconChevron width={12} height={12} />
    <span>{name}</span>
  </div>
);

const Snapshots = ({ trainer, now, onChange }: { trainer: Trainer; now: number; onChange: () => void }) => {
  const { client } = useApi();
  const toast = useToast();
  const ended = isEndedTrainer(trainer);
  const res = useResource((signal) => client.listTrainerSnapshots(trainer.id, { signal }), [trainer.id], {
    pollMs: () => (ended ? undefined : isBusy(trainer) ? 2000 : 10_000),
  });
  const [releasing, setReleasing] = useState<Snapshot | null>(null);
  const items = res.data?.data ?? [];
  const activeCount = items.filter((s) => s.status !== "released").length;
  const maxSnapshots = trainer.maxSnapshots ?? 4;
  const ttlS = trainer.snapshotTtlS ?? 600;

  return (
    <Card
      title="Snapshots"
      count={`${int(activeCount)} / ${int(maxSnapshots)}`}
      actions={
        <span className="small muted num" title={`max_snapshots=${maxSnapshots}, snapshot_ttl_s=${ttlS}`}>
          max {int(maxSnapshots)} · TTL {formatTtl(ttlS)}
        </span>
      }
      tight
    >
      <ErrorBanner error={res.error} onRetry={res.reload} stale={items.length > 0} />
      {res.loading && !res.data ? (
        <div className="skeleton-block" aria-label="Loading snapshots">
          <div className="skeleton" />
        </div>
      ) : items.length === 0 && !res.error ? (
        <Empty title="No active snapshots">
          Call <code>trainer.snapshot()</code> to freeze weights for sample-lane rollouts.
        </Empty>
      ) : items.length > 0 ? (
        <div className="table-wrap" tabIndex={0}>
          <table className="table">
            <thead>
              <tr>
                <th>Seq</th>
                <th className="right">Step</th>
                <th>Status</th>
                <th>Created</th>
                <th>Last sampled</th>
                <th className="right">Action</th>
              </tr>
            </thead>
            <tbody>
              {items.map((s) => (
                <tr key={s.seq}>
                  <td className="num mono">@{int(s.seq)}</td>
                  <td className="right num">{s.step !== null ? int(s.step) : "—"}</td>
                  <td>
                    <StatusBadge status={s.status} />
                  </td>
                  <td className="muted" title={dateTime(s.createdAt)}>
                    {ago(s.createdAt, now)}
                  </td>
                  <td className="muted" title={s.lastSampleAt ? dateTime(s.lastSampleAt) : "Not sampled yet"}>
                    {s.lastSampleAt ? ago(s.lastSampleAt, now) : "never"}
                  </td>
                  <td className="right">
                    {!ended && s.status !== "released" ? (
                      <button type="button" className="btn danger sm" onClick={() => setReleasing(s)}>
                        Release
                      </button>
                    ) : (
                      <span className="faint">—</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
      {releasing && (
        <Confirm
          title={`Release snapshot @${int(releasing.seq)}?`}
          danger
          confirm="Release snapshot"
          body={
            <p>
              Frees the frozen adapter weights for snapshot <span className="mono">@{int(releasing.seq)}</span> on the worker and fails any queued sample ops targeting it with <code>snapshot_released</code>.
            </p>
          }
          onConfirm={async () => {
            const seq = releasing.seq;
            await client.releaseTrainerSnapshot(trainer.id, seq);
            res.reload();
            onChange();
            toast(`Released snapshot @${int(seq)}`);
          }}
          onClose={() => setReleasing(null)}
        />
      )}
    </Card>
  );
};

const Ops = ({ list, onChange }: { list: ReturnType<typeof usePagedList<TrainerOp>>; onChange: () => void }) => {
  const [editingCkpt, setEditingCkpt] = useState<{ id: string; expiresAt?: string | null | undefined; metadata?: Record<string, unknown> | undefined } | null>(null);
  return (
    <Card title="Ops" count={list.items.length ? `${list.items.length}${list.hasMore ? "+" : ""}` : undefined} tight>
      <ErrorBanner error={list.error} onRetry={list.reload} stale={list.items.length > 0} />
      <div className="table-wrap" tabIndex={0}>
        <table className="table">
          <thead>
            <tr>
              <th className="right">Seq</th>
              <th>Lane</th>
              <th>Type</th>
              <th>Status</th>
              <th>Result</th>
              <th className="right">Tokens</th>
              <th className="right">Compute</th>
              <th>Started → finished</th>
            </tr>
          </thead>
          <tbody aria-busy={list.loading}>
            {list.loading && <SkeletonRows rows={3} cols={8} />}
            {list.items.map((op) => {
              const lane = op.lane ?? "train";
              const savedCkpt = op.result?.type === "save_state" ? op.result.checkpoint : null;
              return (
                <tr key={op.id}>
                  <td className="right num muted">{op.seq !== null && op.seq !== undefined ? int(op.seq) : "-"}</td>
                  <td>
                    <span className="actions">
                      <Badge tone={lane === "sample" ? "accent" : ""}>{lane}</Badge>
                      {op.snapshotSeq !== null && op.snapshotSeq !== undefined && <span className="chip mono">@{int(op.snapshotSeq)}</span>}
                    </span>
                  </td>
                  <td className="mono">{op.type}</td>
                  <td>
                    <StatusBadge status={op.status} />
                  </td>
                  <td className={savedCkpt ? "wrap" : `clip${op.error ? " error-text" : ""}`} title={opOutcome(op)}>
                    <span className="actions">
                      <span className={savedCkpt ? "mono small" : undefined}>{opOutcome(op)}</span>
                      {savedCkpt && (
                        <>
                          <button
                            type="button"
                            className="btn sm"
                            onClick={() => setEditingCkpt({ id: savedCkpt.id, expiresAt: savedCkpt.expiresAt, metadata: savedCkpt.metadata })}
                          >
                            <IconEdit /> Edit TTL / Metadata
                          </button>
                          <Link className="btn sm" href={`/playground?checkpoint=${encodeURIComponent(savedCkpt.id)}`}>
                            <IconPlayground /> Chat in Playground
                          </Link>
                        </>
                      )}
                    </span>
                  </td>
                  <td className="right num">
                    <div className="cell-main">
                      <span>{op.usage.tokens > 0 ? compact(op.usage.tokens) : "—"}</span>
                      {op.usage.sampledTokens !== undefined && op.usage.sampledTokens > 0 && (
                        <span className="faint small">{compact(op.usage.sampledTokens)} sampled</span>
                      )}
                    </div>
                  </td>
                  <td className="right num muted" title={op.computeMs !== null && op.computeMs !== undefined ? `${int(op.computeMs)} ms` : undefined}>
                    {formatComputeMs(op.computeMs)}
                  </td>
                  <td className="muted num" title={op.startedAt ? `${dateTime(op.startedAt)} → ${dateTime(op.finishedAt)}` : `submitted ${dateTime(op.createdAt)}`}>
                    {op.startedAt ? `${time(op.startedAt)} → ${op.finishedAt ? `${time(op.finishedAt)} (${took(Date.parse(op.finishedAt) - Date.parse(op.startedAt))})` : "running"}` : "waiting"}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {!list.loading && !list.error && list.items.length === 0 && (
        <Empty title="No ops yet">
          Send <code>forward_backward</code>, <code>optim_step</code> or <code>sample</code> from the SDK.
        </Empty>
      )}
      <LoadMore list={list} label="Load older ops" />
      {editingCkpt && (
        <CheckpointEditor
          checkpointId={editingCkpt.id}
          expiresAt={editingCkpt.expiresAt}
          metadata={editingCkpt.metadata}
          onSaved={() => {
            list.reload();
            onChange();
          }}
          onClose={() => setEditingCkpt(null)}
        />
      )}
    </Card>
  );
};

const CloseDialog = ({ trainer, onDone, onClose }: { trainer: Trainer; onDone: () => void; onClose: () => void }) => {
  const { client } = useApi();
  const [abort, setAbort] = useState(false);
  const totalQueued = trainer.pendingOps + (trainer.sampleQueue?.queued ?? 0);
  return (
    <Confirm
      title="Close this trainer?"
      danger
      confirm={abort ? "Abort and close" : "Close trainer"}
      body={
        <div className="form">
          <p>{abort ? "Fails the ops the worker has not started (trainer_closed); the one it is running finishes. Saves the final state as a checkpoint and releases the GPU." : "Runs the ops already submitted, saves the final state as a checkpoint and releases the GPU."} A closed trainer takes no more ops.</p>
          {totalQueued > 0 && (
            <label className="field-inline">
              <input type="checkbox" checked={abort} onChange={(e) => setAbort(e.target.checked)} />
              Abort the {int(totalQueued)} pending op{totalQueued === 1 ? "" : "s"} instead of running them
            </label>
          )}
        </div>
      }
      onConfirm={async () => {
        await client.closeTrainer(trainer.id, abort ? { abort: true } : {});
        onDone();
      }}
      onClose={onClose}
    />
  );
};
