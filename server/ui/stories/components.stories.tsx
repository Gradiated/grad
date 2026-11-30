import type { Meta, StoryObj } from "@storybook/react-vite";
import { useState, type ReactNode } from "react";

import type { DatasetRecord, EvalTrajectory } from "@sdk/generated/models.js";

import { ChartCard, LineChart, smooth } from "../src/components/chart.js";
import { CheckpointEditor } from "../src/components/checkpoint-editor.js";
import { IconDownload, IconEdit, IconPlay, IconPlayground, IconRefresh, IconStop, Wordmark } from "../src/components/icons.js";
import { Turns } from "../src/components/record.js";
import { normalizeTrajectory, TrajectoryViewer } from "../src/components/trajectory.js";
import {
  Badge,
  Banner,
  Card,
  Command,
  Confirm,
  CopyButton,
  DetailSkeleton,
  Empty,
  ErrorBanner,
  Kv,
  LoadMore,
  Meter,
  SearchBox,
  Segmented,
  SkeletonRows,
  Stat,
  StatusBadge,
  ToastProvider,
} from "../src/components/ui.js";
import { ApiContext, APIError, createApi } from "../src/lib/api.js";
import { fakeFetch, json, problem, SAMPLE_TRAJECTORY } from "./fake.js";

const Frame = ({ children }: { children: ReactNode }) => (
  <ToastProvider>
    <div className="main">
      <div className="page">{children}</div>
    </div>
  </ToastProvider>
);

const meta = { title: "Components", parameters: { layout: "fullscreen" } } satisfies Meta;
export default meta;
type Story = StoryObj<typeof meta>;

// ------------------------------------------------------------ tokens & typography

const COLOR_TOKENS = [
  { name: "--bg", label: "Canvas" },
  { name: "--panel", label: "Panel" },
  { name: "--panel-2", label: "Panel 2" },
  { name: "--sidebar", label: "Sidebar" },
  { name: "--border", label: "Border" },
  { name: "--accent", label: "Accent" },
  { name: "--green", label: "Success" },
  { name: "--amber", label: "Warning" },
  { name: "--red", label: "Danger" },
  { name: "--blue", label: "Info / Live" },
  { name: "--chart-1", label: "Chart 1" },
  { name: "--chart-2", label: "Chart 2" },
  { name: "--chart-3", label: "Chart 3" },
  { name: "--chart-4", label: "Chart 4" },
  { name: "--chart-5", label: "Chart 5" },
];

export const TokensAndTypography: Story = {
  name: "Tokens & Typography",
  render: () => (
    <Frame>
      <div className="page-header">
        <div>
          <Wordmark />
          <h1 className="page-title" style={{ marginTop: 12 }}>
            Design tokens &amp; typography
          </h1>
          <div className="page-sub">Zinc neutral scale, Cloud interaction accent, functional status colors, Instrument Sans display, Inter UI, and JetBrains Mono.</div>
        </div>
      </div>
      <Card title="Color tokens">
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(140px, 1fr))", gap: 12 }}>
          {COLOR_TOKENS.map((t) => (
            <div key={t.name} style={{ display: "grid", gap: 6 }}>
              <div style={{ height: 40, borderRadius: "var(--radius)", background: `var(${t.name})`, border: "1px solid var(--border-strong)" }} />
              <div style={{ fontWeight: 500 }}>{t.label}</div>
              <div className="mono faint small">{t.name}</div>
            </div>
          ))}
        </div>
      </Card>
      <Card title="Type scale">
        <div className="stack">
          <div className="page-title">Display title · Instrument Sans 22px</div>
          <div style={{ fontSize: "var(--text-lg)", fontWeight: 600 }}>Section heading · 16px SemiBold</div>
          <div style={{ fontSize: "var(--text-base)" }}>Body copy · Inter 13px regular for dense operational views.</div>
          <div className="small muted">Secondary / muted metadata · 12px</div>
          <div className="caps faint">Eyebrow / Table header · 11px uppercase tracking</div>
          <div className="mono num">qwen/qwen3-8b · step 400 / 400 · loss 0.4449 · $1.97</div>
        </div>
      </Card>
    </Frame>
  ),
};

// ------------------------------------------------------------ badges & status

const STATUSES = ["queued", "running", "ready", "parked", "awaiting_outputs", "awaiting_scores", "completed", "failed", "cancelled", "stopped_budget", "stopped_balance", "live", "done", "released"];

export const Badges: Story = {
  name: "Badges & Status",
  render: () => (
    <Frame>
      <Card title="Resource statuses">
        <div className="actions">
          {STATUSES.map((s) => (
            <StatusBadge key={s} status={s} />
          ))}
        </div>
      </Card>
      <Card title="Tones, chips & live LEDs">
        <div className="stack">
          <div className="actions">
            <Badge tone="green">ready</Badge>
            <Badge tone="blue" live>
              busy
            </Badge>
            <Badge tone="accent">scaling up</Badge>
            <Badge tone="amber">backlog</Badge>
            <Badge tone="red">no workers</Badge>
            <Badge>final</Badge>
          </div>
          <div className="actions">
            <span className="chip">sft</span>
            <span className="chip mono">qwen/qwen3-8b</span>
            <span className="chip">
              resolved <b>1.00</b>
            </span>
            <span className="led">live</span>
            <span className="led connecting">connecting</span>
            <span className="led offline">offline</span>
          </div>
        </div>
      </Card>
    </Frame>
  ),
};

// ------------------------------------------------------------ buttons & controls

const ControlsDemo = () => {
  const [tab, setTab] = useState<"all" | "active" | "failed">("all");
  const [search, setSearch] = useState("");
  const [smoothVal, setSmoothVal] = useState(0.6);
  return (
    <Frame>
      <Card title="Buttons">
        <div className="stack">
          <div className="actions">
            <button type="button" className="btn primary">
              Save artifact
            </button>
            <button type="button" className="btn">
              <IconPlay /> Resume
            </button>
            <button type="button" className="btn danger">
              <IconStop /> Cancel
            </button>
            <button type="button" className="btn danger solid">
              Cancel run
            </button>
            <button type="button" className="btn ghost">
              Ghost
            </button>
            <button type="button" className="btn" disabled>
              Disabled
            </button>
            <button type="button" className="btn" disabled>
              <span className="spinner" /> Working
            </button>
          </div>
          <div className="actions">
            <button type="button" className="btn sm primary">
              <IconPlayground /> Chat in Playground
            </button>
            <button type="button" className="btn sm">
              <IconEdit /> Edit TTL / Metadata
            </button>
            <button type="button" className="btn sm">
              <IconDownload /> Download 84 MB
            </button>
            <button type="button" className="btn sm" disabled title="Training-state-only checkpoint">
              Save as artifact
            </button>
            <CopyButton text="run_7f3a9c21d04e5b8a6c1e2f90" label="Copy run id" />
          </div>
        </div>
      </Card>
      <Card title="Segmented, search & form inputs">
        <div className="stack">
          <div className="toolbar">
            <Segmented
              label="Status"
              value={tab}
              onChange={setTab}
              options={[
                { value: "all", label: "All", count: 7 },
                { value: "active", label: "Active", count: 2 },
                { value: "failed", label: "Failed", count: 1 },
              ]}
            />
            <div className="grow" />
            <SearchBox value={search} onChange={setSearch} placeholder="Filter by name or id" label="Filter items" />
          </div>
          <div className="toolbar">
            <input className="input" placeholder="Artifact name" aria-label="Artifact name" />
            <select className="input" aria-label="Version">
              <option>v4 (latest)</option>
              <option>v3</option>
            </select>
            <input className="input" type="date" aria-label="From" defaultValue="2026-11-01" />
            <div className="field-inline">
              <label htmlFor="demo-smooth">Smoothing</label>
              <input id="demo-smooth" type="range" min={0} max={0.99} step={0.01} value={smoothVal} onChange={(e) => setSmoothVal(Number(e.target.value))} />
              <output htmlFor="demo-smooth" className="mono">
                {smoothVal.toFixed(2)}
              </output>
            </div>
          </div>
        </div>
      </Card>
    </Frame>
  );
};

export const Buttons: Story = {
  name: "Buttons & Controls",
  render: () => <ControlsDemo />,
};

// ------------------------------------------------------------ cards, stats & tables

export const CardsStatsTables: Story = {
  name: "Cards, Stats & Tables",
  render: () => (
    <Frame>
      <div className="stats">
        <Stat label="Train loss" value="0.4384" />
        <Stat label="Learning rate" value="6.4e-5" hint="cosine" />
        <Stat label="Tokens" value="1.6M" hint="$1.20 / M" />
        <Stat label="Judges" value="anthropic/claude-sonnet-5-5" small />
        <div className="stat">
          <div className="stat-label">Cost</div>
          <div className="stat-value">$8.80</div>
          <div className="stat-hint">of $10.00 cap</div>
          <Meter label="Cost against the cap" value={8.8} max={10} />
        </div>
      </div>
      <div className="grid-2">
        <Card title="Key / value metadata" actions={<span className="chip">peft_lora</span>}>
          <dl className="kv">
            <Kv label="Base model" value={<span className="mono">qwen/qwen3-8b</span>} />
            <Kv label="Adapter" value="LoRA r32 α32" />
            <Kv label="Size" value="84.0 MB" />
            <Kv label="SHA-256" value={<span className="mono faint">1437f4adf3540ff72ce03f1d8f50ba675e2b</span>} />
          </dl>
        </Card>
        <Card title="Table with pagination" count="2+" tight>
          <div className="table-wrap" tabIndex={0}>
            <table className="table">
              <thead>
                <tr>
                  <th>Run</th>
                  <th>Status</th>
                  <th className="right">Cost</th>
                </tr>
              </thead>
              <tbody>
                <tr className="clickable">
                  <td>
                    <div className="cell-main">
                      <span className="title">support-sft</span>
                      <span className="sub">run_7f3a9c21d04e5b8a6c1e2f90</span>
                    </div>
                  </td>
                  <td>
                    <StatusBadge status="completed" />
                  </td>
                  <td className="right num">$1.97</td>
                </tr>
                <tr className="clickable picked">
                  <td>
                    <div className="cell-main">
                      <span className="title">router-distill</span>
                      <span className="sub">run_4e6a2c8b1d9f7035b2e4c6a8</span>
                    </div>
                  </td>
                  <td>
                    <StatusBadge status="running" />
                  </td>
                  <td className="right num">$1.42</td>
                </tr>
              </tbody>
            </table>
          </div>
          <LoadMore list={{ hasMore: true, loadingMore: false, moreError: null, loadMore: () => undefined }} label="Load older runs" />
        </Card>
      </div>
    </Frame>
  ),
};

// ------------------------------------------------------------ feedback & states

export const Feedback: Story = {
  name: "Feedback & States",
  render: () => (
    <Frame>
      <Banner tone="success">Regression gate passed across 120 paired tasks with +0.172 delta over baseline.</Banner>
      <Banner tone="info">Waiting for a GPU with ≥46 GB; online workers have 24 GB.</Banner>
      <Banner tone="warn">
        <b>Attempt 1 interrupted</b> (compute reclaimed) at step 212; resumed from step 200
      </Banner>
      <ErrorBanner error={new Error("Cannot reach grad-server: Failed to fetch")} onRetry={() => undefined} />
      <ErrorBanner
        error={
          new APIError("This endpoint requires the 'runs:read' scope.", {
            status: 403,
            code: "forbidden",
            requestId: "req_story",
            title: "forbidden",
            detail: "This endpoint requires the 'runs:read' scope.",
            type: "https://gradiated.com/problems/forbidden",
            method: "GET",
            url: "/v1/runs",
            headers: new Headers(),
            body: null,
            fieldErrors: [],
            retryAfterMs: undefined,
          })
        }
        onRetry={() => undefined}
      />
      <Command cmd="grad artifacts download support-sft@2026-11-27-1 --output ./support-sft" />
      <div className="grid-2">
        <Card title="Empty state">
          <Empty title="No runs yet">
            Start one with <code>grad train</code> or <code>client.runs.create(...)</code>.
          </Empty>
        </Card>
        <Card title="Table loading" tight>
          <table className="table">
            <tbody>
              <SkeletonRows rows={3} cols={4} />
            </tbody>
          </table>
        </Card>
      </div>
      <DetailSkeleton label="Loading detail preview" />
    </Frame>
  ),
};

// ------------------------------------------------------------ dialogs

export const DialogConfirm: Story = {
  name: "Dialogs / Confirm (Save Artifact)",
  render: () => (
    <Frame>
      <Confirm
        title="Save step 350 as artifact?"
        confirm="Save artifact"
        body={
          <div className="form">
            <p>Saves an immutable, versioned artifact copy from this checkpoint in this workspace. Artifacts do not expire and can be downloaded or evaluated anytime.</p>
            <label className="field">
              Artifact name
              <input className="input" defaultValue="support-sft" />
            </label>
          </div>
        }
        onConfirm={() => undefined}
        onClose={() => undefined}
      />
    </Frame>
  ),
};

export const DialogDanger: Story = {
  name: "Dialogs / Confirm (Destructive)",
  render: () => (
    <Frame>
      <Confirm
        title="Cancel this run?"
        danger
        confirm="Cancel run"
        body={<p>The worker stops at its next heartbeat. Checkpoints already saved are kept, and you can resume later.</p>}
        onConfirm={() => undefined}
        onClose={() => undefined}
      />
    </Frame>
  ),
};

export const DialogCheckpointEditor: Story = {
  name: "Dialogs / Checkpoint Editor",
  render: () => {
    const api = createApi(
      "http://grad.local",
      "grad_demo",
      fakeFetch({
        "PATCH /v1/checkpoints/:id": () =>
          json({
            id: "ckpt_350",
            workspace_id: "ws_demo",
            run_id: "run_1",
            attempt: 1,
            step: 350,
            eval_score: 0.5213,
            format: "peft_lora",
            sha256: "abc",
            size_bytes: 84_000_000,
            metadata: { tag: "release-candidate", owner: "ml-team" },
            best: false,
            final: false,
            expires_at: null,
            created_at: new Date().toISOString(),
          }),
      }),
    );
    return (
      <ApiContext.Provider value={api}>
        <Frame>
          <CheckpointEditor
            checkpointId="ckpt_350"
            expiresAt={new Date(Date.now() + 14 * 86_400_000).toISOString()}
            metadata={{ tag: "release-candidate", owner: "ml-team" }}
            onSaved={() => undefined}
            onClose={() => undefined}
          />
        </Frame>
      </ApiContext.Provider>
    );
  },
};

// ------------------------------------------------------------ charts

const steps = Array.from({ length: 300 }, (_, i) => i + 1);
const rawA = steps.map((s) => 0.42 + 1.9 * Math.exp(-s / 90) + Math.sin(s * 1.7) * 0.04);
const rawB = steps.map((s) => 0.36 + 1.8 * Math.exp(-s / 70) + Math.cos(s * 1.3) * 0.035);

export const Charts: Story = {
  name: "Charts",
  render: () => (
    <Frame>
      <div className="chart-grid">
        <ChartCard
          title="Loss"
          value="0.4421"
          legend={[
            { label: "train", color: "--chart-1" },
            { label: "eval", color: "--chart-2", dashed: true },
          ]}
        >
          <LineChart
            x={steps}
            format={(v) => v.toFixed(3)}
            series={[
              { label: "raw", values: rawA, color: "--chart-1", faint: true },
              { label: "train", values: smooth(rawA), color: "--chart-1" },
              { label: "eval", values: steps.map((s) => (s % 25 === 0 ? 0.47 + 1.7 * Math.exp(-s / 100) : null)), color: "--chart-2", dashed: true, sparse: true },
            ]}
          />
        </ChartCard>
        <ChartCard
          title="Multi-run overlay"
          legend={[
            { label: "lr=2e-4", color: "--chart-1" },
            { label: "lr=1e-4", color: "--chart-3" },
          ]}
        >
          <LineChart
            x={steps}
            format={(v) => v.toFixed(3)}
            series={[
              { label: "lr=2e-4", values: smooth(rawA), color: "--chart-1" },
              { label: "lr=1e-4", values: smooth(rawB), color: "--chart-3" },
            ]}
          />
        </ChartCard>
      </div>
      <ChartCard title="Empty chart">
        <LineChart x={[]} format={String} series={[{ label: "lr", values: [], color: "--chart-4" }]} empty="Waiting for the first step" />
      </ChartCard>
    </Frame>
  ),
};

// ------------------------------------------------------------ records & trajectories

const SAMPLE_RECORD: DatasetRecord = {
  id: "rec_0001",
  source: "langfuse",
  scores: { helpful: 0.92, accuracy: 1.0 },
  messages: [
    { role: "system", content: "You are a concise support agent." },
    { role: "user", content: "How do I update the VAT number on an already paid invoice?" },
    { role: "assistant", content: "Open Settings → Billing → Tax ID to save the corrected VAT number, then click Reissue on the invoice under Billing History. A corrected credit note and invoice PDF are generated immediately." },
  ],
};

const PARSED_TRAJ: EvalTrajectory = normalizeTrajectory(SAMPLE_TRAJECTORY);

export const RecordsAndTrajectories: Story = {
  name: "Records & Trajectories",
  render: () => (
    <Frame>
      <Card title="Dataset record" tight>
        <div className="record">
          <div className="record-head">
            <span className="mono faint">{SAMPLE_RECORD.id}</span>
            <div className="chips">
              <span className="chip">{SAMPLE_RECORD.source}</span>
              <span className="chip">
                helpful <b>0.92</b>
              </span>
              <span className="chip">
                accuracy <b>1</b>
              </span>
            </div>
          </div>
          <Turns record={SAMPLE_RECORD} count={6} />
        </div>
      </Card>
      <Card title="Eval trajectories" tight>
        <div className="output-row">
          <div className="record-head">
            <span>
              <span className="mono">inv_0042</span> <span className="faint">·</span> <span className="mono muted">support-sft@2026-11-27-1</span>
            </span>
            <div className="chips">
              <span className="chip">
                invoice_check <b>1</b>
              </span>
              <span className="chip">458 tok</span>
            </div>
          </div>
          <TrajectoryViewer trajectory={PARSED_TRAJ} />
        </div>
        <div className="output-row">
          <div className="record-head">
            <span>
              <span className="mono">inv_0089</span> <span className="faint">·</span> <span className="mono muted">qwen/qwen3-8b</span>
            </span>
            <div className="chips">
              <span className="chip">
                invoice_check <b>0</b>
              </span>
            </div>
          </div>
          <TrajectoryViewer trajectoryUrl="https://bucket.example/expired.json" fetchImpl={async () => problem(403, "expired", "Presigned URL expired.")} />
        </div>
      </Card>
      <div className="actions">
        <button type="button" className="btn sm">
          <IconRefresh /> Refresh
        </button>
      </div>
    </Frame>
  ),
};
