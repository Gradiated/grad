import { useEffect, useRef, useState } from "react";

import type { Snapshot, Trainer, TrainerOp } from "@sdk/generated/models.js";

import { CheckpointEditor } from "../components/checkpoint-editor.js";
import { IconChevron, IconEdit, IconPlayground, IconSearch, IconStop, IconTrainers } from "../components/icons.js";
import { Badge, Banner, Card, Confirm, CopyButton, CopyLinkButton, DetailSkeleton, Empty, ErrorBanner, LoadMore, Meter, RowTitle, rowLink, SearchBox, SkeletonRows, Stat, StatusBadge, useToast } from "../components/ui.js";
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
  const now = useNow(5000);
  const res = useResource((signal) => client.getTrainer(id, { signal }), [id], {
    pollMs: (t) => (t && isEndedTrainer(t) ? undefined : t && isBusy(t) ? 2000 : 10_000),
  });
  const t = res.data;
  const [closingDialog, setClosingDialog] = useState(false);
  const [editingLastCkpt, setEditingLastCkpt] = useState(false);
  useTitle(t?.name);

  if (!t) {
    return (
      <div className="page">
        <Crumbs name={id} />
        {res.error ? <ErrorBanner error={res.error} onRetry={res.reload} /> : <DetailSkeleton label="Loading trainer" />}
      </div>
    );
  }

  const ended = isEndedTrainer(t);
  const mode = t.mode ?? "train";
  const committed = t.usage.costUsd + t.reservedCostUsd;
  const util = t.utilization ?? { trainS: 0, sampleS: 0, readyS: 0 };
  const busy = busyFraction(util);
  const sq = t.sampleQueue ?? { queued: 0, running: 0 };
  const sqTotal = sq.queued + sq.running;
  const utilTitle = `train ${formatSecs(util.trainS)} · sample ${formatSecs(util.sampleS)} · ready ${formatSecs(util.readyS)}`;
  const showSampled = mode === "sample" || (t.usage.sampledTokens !== undefined && t.usage.sampledTokens > 0);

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
        <Stat label="Step" value={int(t.step)} hint="optimizer steps" />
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

      <Snapshots trainer={t} now={now} onChange={res.reload} />
      <Ops trainer={t} onChange={res.reload} />

      {closingDialog && <CloseDialog trainer={t} onDone={res.reload} onClose={() => setClosingDialog(false)} />}
      {editingLastCkpt && t.lastCheckpoint && (
        <CheckpointEditor checkpointId={t.lastCheckpoint} onSaved={() => res.reload()} onClose={() => setEditingLastCkpt(false)} />
      )}
    </div>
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

const Ops = ({ trainer, onChange }: { trainer: Trainer; onChange: () => void }) => {
  const { client } = useApi();
  const ended = isEndedTrainer(trainer);
  const list = usePagedList((cursor, signal) => client.listTrainerOps(trainer.id, { limit: 20, cursor }, { signal }), [trainer.id], {
    pollMs: (page) => (ended && !page?.data.some((o) => o.status === "queued" || o.status === "running") ? undefined : isBusy(trainer) ? 2000 : 10_000),
  });
  const [editingCkpt, setEditingCkpt] = useState<{ id: string; expiresAt?: string | null | undefined; metadata?: Record<string, unknown> | undefined } | null>(null);
  // An op finishing changes the trainer's step, usage and pending count.
  const finished = list.items.filter((o) => o.status === "done" || o.status === "failed").length;
  const seen = useRef(finished);
  useEffect(() => {
    if (seen.current === finished) return;
    seen.current = finished;
    onChange();
  }, [finished, onChange]);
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
