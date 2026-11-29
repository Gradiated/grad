import { useEffect, useRef, useState } from "react";

import type { Trainer, TrainerOp } from "@sdk/generated/models.js";

import { IconChevron, IconSearch, IconStop, IconTrainers } from "../components/icons.js";
import { Banner, Card, Confirm, CopyButton, Empty, ErrorBanner, LoadMore, Meter, RowTitle, rowLink, SearchBox, SkeletonRows, Stat, StatusBadge } from "../components/ui.js";
import { useApi } from "../lib/api.js";
import { ago, compact, dateTime, duration, int, num, time, usd } from "../lib/format.js";
import { useDebounced, useNow, usePagedList, useResource, useTitle } from "../lib/hooks.js";
import { Link, setQuery, useLocation } from "../lib/router.js";

/** A closed or failed trainer never changes again. */
export const isEndedTrainer = (t: Pick<Trainer, "status">): boolean => t.status === "closed" || t.status === "failed";
/** Queued, loading or ready: a GPU is (about to be) busy with it. Parked holds no GPU. */
const isBusy = (t: Pick<Trainer, "status" | "pendingOps">): boolean => t.status === "queued" || t.status === "loading" || (t.status === "ready" && t.pendingOps > 0);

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
                        <StatusBadge status={t.status} />
                        <span className="small muted">{t.pendingOps > 0 ? `${int(t.pendingOps)} pending` : (STATUS_NOTE[t.status] ?? (t.closedAt ? `closed ${ago(t.closedAt, now)}` : "—"))}</span>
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

/** One line for an op's outcome: its error, or the result's headline number. */
export const opOutcome = (op: TrainerOp): string => {
  if (op.error) return `${op.error.code}: ${op.error.message}`;
  const r = op.result;
  if (!r) return op.status === "done" && op.resultUrl ? "large result (fetch it with the SDK)" : "—";
  switch (r.type) {
    case "forward_backward":
      return `loss ${num(r.loss)} · ${compact(r.metrics.trainedTokens)} trained tokens`;
    case "forward":
      return r.loss === null ? `${int(r.logprobs.length)} log-prob rows` : `loss ${num(r.loss)}`;
    case "optim_step":
      return r.skipped ? `step ${int(r.step)} · skipped (no gradients)` : `step ${int(r.step)} · grad_norm ${num(r.gradNorm)}`;
    case "sample":
      return `${int(r.results.reduce((n, p) => n + p.samples.length, 0))} samples`;
    case "save_state":
      return `checkpoint ${r.checkpoint.id}`;
    case "export":
      return `artifact ${r.artifact.name}@${r.artifact.version}`;
    case "render":
      return `${int(r.data.length)} rendered`;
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
  const [closing, setClosing] = useState(false);
  useTitle(t?.name);

  if (!t) {
    return (
      <div className="page">
        <Crumbs name={id} />
        {res.error ? <ErrorBanner error={res.error} onRetry={res.reload} /> : <div className="skeleton title" aria-label="Loading trainer" />}
      </div>
    );
  }

  const ended = isEndedTrainer(t);
  const committed = t.usage.costUsd + t.reservedCostUsd;
  return (
    <div className="page">
      <Crumbs name={t.name} />
      <div className="page-header">
        <div>
          <h1 className="page-title">
            {t.name}
            <StatusBadge status={t.status} />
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
          {!ended && (
            <button type="button" className="btn danger" onClick={() => setClosing(true)}>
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
        <Stat label="Tokens" value={compact(t.usage.tokens)} hint={`${usd(t.pricePerMillionTokens)} / M`} />
        <div className="stat">
          <div className="stat-label">Cost</div>
          <div className="stat-value">{usd(t.usage.costUsd)}</div>
          <div className="stat-hint">
            of {usd(t.maxCostUsd)} cap{t.reservedCostUsd > 0 ? ` · ${usd(t.reservedCostUsd)} reserved` : ""}
          </div>
          <Meter label="Cost and reservations against the cap" value={committed} max={t.maxCostUsd} />
        </div>
        <Stat
          label="Last checkpoint"
          value={t.lastCheckpoint ? <span className="mono small" title={t.lastCheckpoint}>{t.lastCheckpoint}</span> : "—"}
          hint={
            t.lastCheckpoint ? (
              <span className="group">
                resume with from_checkpoint
                <CopyButton text={t.lastCheckpoint} label="Copy checkpoint id" />
              </span>
            ) : (
              "none saved yet"
            )
          }
        />
      </div>

      <Ops trainer={t} onChange={res.reload} />

      {closing && <CloseDialog trainer={t} onDone={res.reload} onClose={() => setClosing(false)} />}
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

const Ops = ({ trainer, onChange }: { trainer: Trainer; onChange: () => void }) => {
  const { client } = useApi();
  const ended = isEndedTrainer(trainer);
  const list = usePagedList((cursor, signal) => client.listTrainerOps(trainer.id, { limit: 20, cursor }, { signal }), [trainer.id], {
    pollMs: (page) => (ended && !page?.data.some((o) => o.status === "queued" || o.status === "running") ? undefined : isBusy(trainer) ? 2000 : 10_000),
  });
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
              <th>Type</th>
              <th>Status</th>
              <th>Result</th>
              <th className="right">Tokens</th>
              <th>Started → finished</th>
            </tr>
          </thead>
          <tbody aria-busy={list.loading}>
            {list.loading && <SkeletonRows rows={3} cols={6} />}
            {list.items.map((op) => (
              <tr key={op.id}>
                <td className="right num muted">{op.seq}</td>
                <td className="mono">{op.type}</td>
                <td>
                  <StatusBadge status={op.status} />
                </td>
                <td className={`clip${op.error ? " error-text" : ""}`} title={opOutcome(op)}>
                  {opOutcome(op)}
                </td>
                <td className="right num">{op.usage.tokens > 0 ? compact(op.usage.tokens) : "—"}</td>
                <td className="muted num" title={op.startedAt ? `${dateTime(op.startedAt)} → ${dateTime(op.finishedAt)}` : `submitted ${dateTime(op.createdAt)}`}>
                  {op.startedAt ? `${time(op.startedAt)} → ${op.finishedAt ? `${time(op.finishedAt)} (${took(Date.parse(op.finishedAt) - Date.parse(op.startedAt))})` : "running"}` : "waiting"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!list.loading && !list.error && list.items.length === 0 && (
        <Empty title="No ops yet">
          Send <code>forward_backward</code>, <code>optim_step</code> or <code>sample</code> from the SDK.
        </Empty>
      )}
      <LoadMore list={list} label="Load older ops" />
    </Card>
  );
};

const CloseDialog = ({ trainer, onDone, onClose }: { trainer: Trainer; onDone: () => void; onClose: () => void }) => {
  const { client } = useApi();
  const [abort, setAbort] = useState(false);
  return (
    <Confirm
      title="Close this trainer?"
      danger
      confirm={abort ? "Abort and close" : "Close trainer"}
      body={
        <div className="form">
          <p>{abort ? "Fails the ops the worker has not started (trainer_closed); the one it is running finishes. Saves the final state as a checkpoint and releases the GPU." : "Runs the ops already submitted, saves the final state as a checkpoint and releases the GPU."} A closed trainer takes no more ops.</p>
          {trainer.pendingOps > 0 && (
            <label className="field-inline">
              <input type="checkbox" checked={abort} onChange={(e) => setAbort(e.target.checked)} />
              Abort the {int(trainer.pendingOps)} pending op{trainer.pendingOps === 1 ? "" : "s"} instead of running them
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
