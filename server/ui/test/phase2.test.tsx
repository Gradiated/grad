import { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { EvalTrajectory, TrainerOp } from "@sdk/generated/models.js";

import { App } from "../src/app.js";
import { finishReasonTone, normalizeTrajectory, parseTrajectoryMessage, TrajectoryViewer } from "../src/components/trajectory.js";
import { busyFraction, formatComputeMs, formatSecs, opOutcome } from "../src/pages/trainers.js";
import { byText, click, fakeServer, json, mount, problem, waitFor, type Mounted } from "./helpers.js";

vi.mock("uplot", () => ({ default: class { setData() {} setSize() {} destroy() {} } }));

const ENV_EVAL_BASE = {
  id: "eval_env_01",
  workspace_id: "ws_p2",
  name: "calc-agent-ci",
  status: "completed",
  mode: "env",
  models: ["calc-agent@v2", "qwen/qwen3-8b"],
  baseline: null,
  baseline_eval: { id: "eval_base_00", model: "calc-agent@v1" },
  env: { name: "agent.calc:env", max_turns: 6, fingerprint: "fp_abcdef0123456789" },
  gate: {
    max_drop: 0.02,
    rule: "significant",
    passed: true,
    regressed: [],
    paired_tasks: 100,
    min_detectable_drop: 0.018,
  },
  task_source: { kind: "dataset", dataset: "gsm8k-calc", version: 3 },
  rubric: [{ name: "correct", kind: "code", runtime: "local" }],
  samples: 2,
  temperature: 0.7,
  max_tokens: 512,
  pass_threshold: 0.5,
  judge_models: [],
  local_scorers: ["correct"],
  progress: { total_outputs: 200, generated: 200, pending_local_scores: 0 },
  summary: [
    {
      model: "calc-agent@v2",
      overall: 0.84,
      ci_low: 0.78,
      ci_high: 0.9,
      pass_at_k: { "1": 0.8, "2": 0.91 },
      vs_baseline: { delta: 0.05, ci_low: 0.01, ci_high: 0.09 },
      tasks: 100,
      errors: 0,
      tokens_per_task: 640,
      cost_per_1k_tasks_usd: null,
    },
    {
      model: "qwen/qwen3-8b",
      overall: 0.65,
      ci_low: 0.58,
      ci_high: 0.72,
      pass_at_k: { "1": 0.6, "2": 0.74 },
      vs_baseline: { delta: -0.14, ci_low: -0.2, ci_high: -0.08 },
      tasks: 100,
      errors: 1,
      tokens_per_task: 520,
      cost_per_1k_tasks_usd: null,
    },
  ],
  total_cost_usd: 0,
  scored_dataset_version: null,
  error: null,
  waiting_reason: null,
  last_output_at: "2026-11-29T10:00:00Z",
  created_at: "2026-11-29T09:50:00Z",
  updated_at: "2026-11-29T10:00:00Z",
  completed_at: "2026-11-29T10:00:00Z",
};

const INLINE_TRAJECTORY_WIRE = {
  turns: 2,
  finish_reason: "stop",
  policy: { label: "calc-agent@v2", step: 30 },
  error: null,
  messages: [
    { role: "system", content: "You have a calculator tool." },
    { role: "user", content: "What is 17 * 23?" },
    {
      role: "assistant",
      reasoning_content: "Let me multiply 17 and 23 using the calculator.",
      content: "",
      tool_calls: [{ id: "call_1", type: "function", function: { name: "calc", arguments: '{"expr":"17*23"}' } }],
    },
    { role: "tool", name: "calc", tool_call_id: "call_1", content: '{"result":391}' },
    { role: "assistant", content: "The answer is 391." },
  ],
};

const REMOTE_TRAJECTORY_WIRE = {
  turns: 3,
  finish_reason: "context_full",
  error: "Reached max_seq_len before final tool response",
  messages: [
    { role: "user", content: "Solve <img src=x onerror=alert(1)> safely" },
    { role: "assistant", content: "Working on it", tool_calls: [{ id: "call_2", function: { name: "lookup", arguments: "not-json-args" } }] },
    { role: "tool", tool_call_id: "call_2", content: "<script>window.__xss=1</script>" },
  ],
};

const TRAINER_P2 = {
  id: "trn_p20000000000000000000001",
  workspace_id: "ws_p2",
  name: "grpo-calc",
  model: "qwen/qwen3-1.7b",
  adapter: { kind: "lora", rank: 32, alpha: 32 },
  status: "ready",
  step: 24,
  next_seq: 10,
  pending_ops: 2,
  closing: false,
  max_snapshots: 4,
  snapshot_ttl_s: 600,
  sample_queue: { queued: 14, running: 6 },
  utilization: { train_s: 30, sample_s: 15, ready_s: 60 },
  usage: { tokens: 120_000, cost_usd: 1.08 },
  max_cost_usd: 25,
  reserved_cost_usd: 0.12,
  price_per_million_tokens: 9,
  idle_timeout_s: 300,
  max_seq_len: 8192,
  tokenizer: { repo: "Qwen/Qwen3-1.7B", revision: "main" },
  template_revision: "r1",
  stop_token_ids: [151645],
  queue_message: null,
  from_artifact: null,
  from_checkpoint: null,
  last_checkpoint: "ckpt_p20000000000000000000001",
  error: null,
  created_at: "2026-11-29T09:00:00Z",
  closed_at: null,
};

let mounted: Mounted | undefined;

beforeEach(() => {
  sessionStorage.clear();
  history.replaceState(null, "", "/");
  vi.stubGlobal("fetch", async (input: RequestInfo | URL) => (String(input).endsWith("/health/ready") ? json({ status: "ready" }) : problem(404, "route_not_found")));
});

afterEach(() => {
  mounted?.unmount();
  mounted = undefined;
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const boot = async (routes: Record<string, unknown>, path: string) => {
  const server = fakeServer({ "GET /v1/runs": { data: [], next_cursor: null }, ...routes });
  history.replaceState(null, "", path);
  mounted = await mount(<App fetch={server.fetch} />);
  return { server, container: mounted.container };
};

describe("trajectory helpers and viewer", () => {
  it("normalizes camelCase and snake_case trajectories, parses messages, and maps finish reason tones", () => {
    const norm = normalizeTrajectory(INLINE_TRAJECTORY_WIRE);
    expect(norm.finishReason).toBe("stop");
    expect(norm.turns).toBe(2);
    expect(norm.messages).toHaveLength(5);

    const camel = normalizeTrajectory({ messages: [{ role: "user", content: [{ type: "text", text: "hi" }] }], turns: 1, finishReason: "length" });
    expect(camel.finishReason).toBe("length");
    expect(parseTrajectoryMessage(camel.messages[0]!).content).toBe("hi");

    expect(() => normalizeTrajectory(null)).toThrow("Invalid trajectory payload.");
    expect(() => normalizeTrajectory({ messages: "nope" })).toThrow("Invalid trajectory payload.");

    expect(finishReasonTone("stop")).toBe("green");
    expect(finishReasonTone("done")).toBe("green");
    expect(finishReasonTone("length")).toBe("amber");
    expect(finishReasonTone("context_full")).toBe("amber");
    expect(finishReasonTone("error")).toBe("red");
    expect(finishReasonTone("timeout")).toBe("red");
    expect(finishReasonTone("other")).toBe("");
  });

  it("renders an inline trajectory with roles, reasoning toggle, formatted tool calls/responses, and safe text", async () => {
    const traj: EvalTrajectory = normalizeTrajectory(INLINE_TRAJECTORY_WIRE);
    mounted = await mount(<TrajectoryViewer trajectory={traj} />);
    const { container } = mounted;

    expect(container.textContent).toContain("2 turns");
    expect(container.textContent).toContain("stop");
    expect(container.textContent).toContain("calc-agent@v2 @step 30");
    // Collapsed initially.
    expect(container.querySelector(".traj-panel")).toBeNull();

    await click(byText(container, "button", "Show trajectory"));
    expect(container.querySelector(".traj-toggle")?.getAttribute("aria-expanded")).toBe("true");
    const text = container.textContent ?? "";
    for (const want of ["system", "user", "assistant", "tool", "You have a calculator tool.", "What is 17 * 23?", "calc", "call_1", '"expr": "17*23"', '"result": 391', "The answer is 391."]) {
      expect(text).toContain(want);
    }
    // Reasoning starts collapsed and expands on demand.
    expect(text).not.toContain("Let me multiply 17 and 23");
    await click(byText(container, "button", "Reasoning"));
    expect(container.textContent).toContain("Let me multiply 17 and 23");
  });

  it("fetches a remote trajectory_url lazily on expand, caches it, handles errors with retry, and renders text safely without XSS", async () => {
    let calls = 0;
    let fail = true;
    const seenInit: RequestInit[] = [];
    const fetchImpl = (async (_url: RequestInfo | URL, init?: RequestInit) => {
      calls += 1;
      seenInit.push(init ?? {});
      if (fail) return new Response("expired", { status: 403 });
      return json(REMOTE_TRAJECTORY_WIRE);
    }) as typeof fetch;

    mounted = await mount(<TrajectoryViewer trajectoryUrl="https://bucket.s3.example/traj/abc.json?X-Amz-Signature=sig" fetchImpl={fetchImpl} />);
    const { container } = mounted;

    // Not fetched until expanded.
    expect(calls).toBe(0);
    expect(container.textContent).toContain("remote trajectory");

    await click(byText(container, "button", "Show trajectory"));
    await waitFor(() => expect(container.textContent).toContain("HTTP 403 loading trajectory"));
    expect(calls).toBe(1);
    expect(seenInit[0]?.credentials).toBe("omit");

    // Retry succeeds and renders error banner + messages safely.
    fail = false;
    await click(byText(container, "button", "Retry"));
    await waitFor(() => expect(container.textContent).toContain("context_full"));
    expect(calls).toBe(2);
    expect(container.textContent).toContain("3 turns");
    expect(container.textContent).toContain("Reached max_seq_len before final tool response");
    expect(container.textContent).toContain("not-json-args");
    // HTML / script payloads stay literal text, never injected as DOM nodes.
    expect(container.querySelector("img")).toBeNull();
    expect(container.querySelector("script")).toBeNull();
    expect(container.textContent).toContain("<img src=x onerror=alert(1)>");
    expect(container.textContent).toContain("<script>window.__xss=1</script>");

    // Collapse & re-expand reuses cached trajectory without re-fetching.
    await click(byText(container, "button", "Hide trajectory"));
    await click(byText(container, "button", "Show trajectory"));
    expect(calls).toBe(2);
  });

  it("refuses unsafe trajectory URL schemes", async () => {
    const spy = vi.fn();
    mounted = await mount(<TrajectoryViewer trajectoryUrl="javascript:alert(1)" fetchImpl={spy as unknown as typeof fetch} />);
    await click(byText(mounted.container, "button", "Show trajectory"));
    await waitFor(() => expect(mounted?.container.textContent).toContain("unsupported URL"));
    expect(spy).not.toHaveBeenCalled();
  });
});

describe("eval phase 2 UI: awaiting_outputs, env metadata, baseline_eval, gates and outputs", () => {
  it("renders awaiting_outputs badge in list and detail views along with env metadata and waiting banner", async () => {
    const awaitingEval = {
      ...ENV_EVAL_BASE,
      id: "eval_wait_1",
      name: "calc-in-progress",
      status: "awaiting_outputs",
      gate: { max_drop: 0.02, rule: "significant", passed: null, regressed: [], paired_tasks: null, min_detectable_drop: null },
      progress: { total_outputs: 200, generated: 42, pending_local_scores: 0 },
      summary: [],
      completed_at: null,
    };
    const { container } = await boot(
      {
        "GET /v1/evals": { data: [awaitingEval, ENV_EVAL_BASE], next_cursor: null },
        "GET /v1/evals/eval_wait_1": awaitingEval,
        "GET /v1/evals/eval_wait_1/outputs": { data: [], next_cursor: null },
      },
      "/evals",
    );

    await waitFor(() => expect(container.querySelectorAll("tbody tr").length).toBe(2));
    const waitRow = byText(container, "tbody tr", "calc-in-progress")?.textContent ?? "";
    expect(waitRow).toContain("awaiting outputs");
    expect(waitRow).toContain("env · agent.calc:env");
    const passRow = byText(container, "tbody tr", "calc-agent-ci")?.textContent ?? "";
    expect(passRow).toContain("gate pass");

    await click(byText(container, "tbody tr a", "calc-in-progress"));
    await waitFor(() => expect(container.querySelector("h1 [data-status]")?.getAttribute("data-status")).toBe("awaiting_outputs"));
    const text = container.textContent ?? "";
    expect(text).toContain("awaiting outputs");
    expect(text).toContain("Waiting for rollout outputs from the client (42 / 200 received)");
    expect(text).toContain("agent.calc:env");
    expect(text).toContain("max 6 turns");
    expect(text).toContain("fp_abcdef0123456789");
    expect(text).toContain("Regression gate pending");
    expect(text).toContain("Waiting for outputs");
  });

  it("renders passed gate banner, baseline_eval link, summary vs baseline_eval deltas, and expandable inline + remote trajectories", async () => {
    vi.stubGlobal("fetch", async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/health/ready")) return json({ status: "ready" });
      if (url.startsWith("https://bucket.s3.example/")) return json(REMOTE_TRAJECTORY_WIRE);
      return problem(404, "route_not_found");
    });

    const outputs = [
      {
        id: "out_1",
        eval_id: ENV_EVAL_BASE.id,
        task_index: 0,
        task_id: "gsm_001",
        model: "calc-agent@v2",
        sample_index: 0,
        input: [],
        output: "391",
        record: { id: "gsm_001" },
        scores: { correct: 1 },
        error: null,
        usage: { prompt_tokens: 180, completion_tokens: 45 },
        trajectory: INLINE_TRAJECTORY_WIRE,
      },
      {
        id: "out_2",
        eval_id: ENV_EVAL_BASE.id,
        task_index: 1,
        task_id: "gsm_002",
        model: "qwen/qwen3-8b",
        sample_index: 1,
        input: [],
        output: null,
        record: { id: "gsm_002" },
        scores: { correct: 0 },
        error: "context_full",
        usage: { prompt_tokens: 8000, completion_tokens: 192 },
        trajectory_url: "https://bucket.s3.example/eval/out_2.json?sig=1",
      },
    ];

    const { container, server } = await boot(
      {
        [`GET /v1/evals/${ENV_EVAL_BASE.id}`]: ENV_EVAL_BASE,
        [`GET /v1/evals/${ENV_EVAL_BASE.id}/outputs`]: ({ url }: { url: URL }) => {
          const model = url.searchParams.get("model");
          const data = model ? outputs.filter((o) => o.model === model) : outputs;
          return json({ data, next_cursor: null });
        },
        [`GET /v1/evals/${ENV_EVAL_BASE.id}/failures`]: { data: [], next_cursor: null },
      },
      `/evals/${ENV_EVAL_BASE.id}`,
    );

    await waitFor(() => expect(container.textContent).toContain("Regression gate passed"));
    const text = container.textContent ?? "";
    expect(container.querySelector(".banner.success")).toBeTruthy();
    for (const want of ["rule significant", "max drop 0.02", "paired tasks 100", "min detectable drop 0.018", "vs calc-agent@v1", "+0.05", "-0.14"]) {
      expect(text).toContain(want);
    }
    const baseLink = byText(container, "a.link", "eval_base_00");
    expect(baseLink?.getAttribute("href")).toBe("/evals/eval_base_00");

    // Expand inline trajectory on first output.
    await waitFor(() => expect(container.querySelectorAll(".output-row").length).toBe(2));
    const firstRow = container.querySelectorAll(".output-row")[0]!;
    await click(byText(firstRow, "button", "Show trajectory"));
    expect(firstRow.textContent).toContain("The answer is 391.");

    // Expand remote trajectory on second output.
    const secondRow = container.querySelectorAll(".output-row")[1]!;
    await click(byText(secondRow, "button", "Show trajectory"));
    await waitFor(() => expect(secondRow.textContent).toContain("Reached max_seq_len before final tool response"));

    // Filter outputs by model.
    const select = container.querySelector<HTMLSelectElement>('select[aria-label="Filter outputs by model"]');
    await act(async () => {
      if (!select) return;
      select.value = "calc-agent@v2";
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await waitFor(() => expect(container.querySelectorAll(".output-row").length).toBe(1));
    expect(server.calls.some((c) => c.path.includes("model=calc-agent%40v2"))).toBe(true);
  });

  it("renders failed regression gate banner with regressed models and regressed badge in summary", async () => {
    const failedGateEval = {
      ...ENV_EVAL_BASE,
      id: "eval_fail_gate",
      gate: {
        max_drop: 0.02,
        rule: "delta",
        passed: false,
        regressed: ["qwen/qwen3-8b"],
        paired_tasks: 100,
        min_detectable_drop: 0.025,
      },
    };
    const { container } = await boot(
      {
        "GET /v1/evals/eval_fail_gate": failedGateEval,
        "GET /v1/evals/eval_fail_gate/outputs": { data: [], next_cursor: null },
        "GET /v1/evals/eval_fail_gate/failures": { data: [], next_cursor: null },
      },
      "/evals/eval_fail_gate",
    );

    await waitFor(() => expect(container.textContent).toContain("Regression gate failed"));
    const banner = container.querySelector(".banner.error");
    expect(banner?.textContent).toContain("Regressed:");
    expect(banner?.textContent).toContain("qwen/qwen3-8b");
    expect(banner?.textContent).toContain("rule delta");
    expect(banner?.textContent).toContain("max drop 0.02");
    expect(banner?.textContent).toContain("paired tasks 100");
    expect(banner?.textContent).toContain("min detectable drop 0.025");

    const regressedRow = byText(container, "tbody tr", "qwen/qwen3-8b");
    expect(regressedRow?.textContent).toContain("regressed");
  });

  it("renders inconclusive gate banner when completed with fewer than 30 paired tasks", async () => {
    const inconclusive = {
      ...ENV_EVAL_BASE,
      id: "eval_inc",
      gate: {
        max_drop: 0,
        rule: "significant",
        passed: null,
        regressed: [],
        paired_tasks: 12,
        min_detectable_drop: null,
      },
    };
    const { container } = await boot(
      {
        "GET /v1/evals/eval_inc": inconclusive,
        "GET /v1/evals/eval_inc/outputs": { data: [], next_cursor: null },
        "GET /v1/evals/eval_inc/failures": { data: [], next_cursor: null },
      },
      "/evals/eval_inc",
    );

    await waitFor(() => expect(container.textContent).toContain("Regression gate inconclusive"));
    expect(container.querySelector(".banner.warn")).toBeTruthy();
    expect(container.textContent).toContain("Requires at least 30 paired tasks");
    expect(container.textContent).toContain("paired tasks 12");
  });
});

describe("trainer phase 2 UI: utilization, snapshots, release, closing and op lanes", () => {
  it("computes busyFraction safely including ready_s === 0 and formats compute_ms / seconds / RL outcomes", () => {
    expect(busyFraction({ trainS: 30, sampleS: 15, readyS: 60 })).toBeCloseTo(0.75);
    expect(busyFraction({ trainS: 10, sampleS: 5, readyS: 0 })).toBeNull();
    expect(busyFraction({ trainS: 10, sampleS: 5, readyS: -1 })).toBeNull();
    expect(busyFraction({ trainS: 50, sampleS: 50, readyS: 60 })).toBe(1);
    expect(busyFraction(null)).toBeNull();

    expect(formatSecs(0)).toBe("0s");
    expect(formatSecs(4.25)).toBe("4.3s");
    expect(formatSecs(125)).toBe("2m 5s");
    expect(formatSecs(null)).toBe("—");

    expect(formatComputeMs(null)).toBe("—");
    expect(formatComputeMs(240)).toBe("240ms");
    expect(formatComputeMs(1850)).toBe("1.85s");

    const snapOp = {
      id: "op_s",
      trainerId: "trn_1",
      seq: 5,
      lane: "train",
      snapshotSeq: null,
      requestKey: null,
      type: "snapshot",
      status: "done",
      result: { type: "snapshot", snapshot: { seq: 5, step: 12 } },
      resultUrl: null,
      error: null,
      usage: { tokens: 0, costUsd: 0 },
      computeMs: 42,
      createdAt: "t",
      startedAt: "t",
      finishedAt: "t",
    } as TrainerOp;
    expect(opOutcome(snapOp)).toBe("snapshot @5 · step 12");

    const rlOp = {
      ...snapOp,
      type: "forward_backward",
      result: {
        type: "forward_backward",
        loss: -0.123,
        lossSum: -10,
        weightSum: 80,
        metrics: { tokens: 512, trainedTokens: 256, tokenAccuracy: 0.7, klSampleTrain: 0.0012, clipFraction: 0.05 },
      },
    } as TrainerOp;
    expect(opOutcome(rlOp)).toContain("kl 0.0012");
    expect(opOutcome(rlOp)).toContain("clip 5.0%");
  });

  it("displays utilization, sample_queue depth, closing banner, snapshots with release + refresh, and op lane/snapshot/compute_ms", async () => {
    let snapshots = [
      { trainer_id: TRAINER_P2.id, seq: 8, step: 24, status: "live", created_at: "2026-11-29T09:55:00Z", last_sample_at: "2026-11-29T09:59:00Z", released_at: null },
      { trainer_id: TRAINER_P2.id, seq: 9, step: null, status: "pending", created_at: "2026-11-29T09:59:30Z", last_sample_at: null, released_at: null },
    ];
    const deleted: string[] = [];
    const ops = [
      {
        id: "op_sample_1",
        trainer_id: TRAINER_P2.id,
        seq: null,
        lane: "sample",
        snapshot_seq: 8,
        request_key: "rk_1",
        type: "sample",
        status: "done",
        result: { type: "sample", results: [{ prompt_tokens: { dtype: "int32", b64: "" }, samples: [{}, {}] }] },
        result_url: null,
        error: null,
        usage: { tokens: 1024, cost_usd: 0.01 },
        compute_ms: 420,
        created_at: "2026-11-29T09:59:00Z",
        started_at: "2026-11-29T09:59:01Z",
        finished_at: "2026-11-29T09:59:02Z",
      },
      {
        id: "op_snap_8",
        trainer_id: TRAINER_P2.id,
        seq: 8,
        lane: "train",
        snapshot_seq: null,
        request_key: null,
        type: "snapshot",
        status: "done",
        result: { type: "snapshot", snapshot: { seq: 8, step: 24 } },
        result_url: null,
        error: null,
        usage: { tokens: 0, cost_usd: 0 },
        compute_ms: 12,
        created_at: "2026-11-29T09:55:00Z",
        started_at: "2026-11-29T09:55:00Z",
        finished_at: "2026-11-29T09:55:01Z",
      },
    ];

    const closingTrainer = { ...TRAINER_P2, closing: true };
    const { container } = await boot(
      {
        [`GET /v1/trainers/${TRAINER_P2.id}`]: closingTrainer,
        [`GET /v1/trainers/${TRAINER_P2.id}/snapshots`]: () => json({ data: snapshots }),
        [`DELETE /v1/trainers/${TRAINER_P2.id}/snapshots/:seq`]: ({ url }: { url: URL }) => {
          deleted.push(url.pathname);
          snapshots = snapshots.filter((s) => s.seq !== 8);
          return json({ trainer_id: TRAINER_P2.id, seq: 8, step: 24, status: "released", created_at: "2026-11-29T09:55:00Z", last_sample_at: "2026-11-29T09:59:00Z", released_at: "2026-11-29T10:00:00Z" });
        },
        [`GET /v1/trainers/${TRAINER_P2.id}/ops`]: { data: ops, next_cursor: null },
      },
      `/trainers/${TRAINER_P2.id}`,
    );

    await waitFor(() => expect(container.textContent).toContain("Snapshots"));
    await waitFor(() => expect(container.textContent).toContain("@8"));
    const text = container.textContent ?? "";

    // Utilization & sample queue & closing indicator.
    expect(text).toContain("75.0%");
    expect(text).toContain("train 30s · sample 15s · ready 1m 0s");
    expect(text).toContain("20");
    expect(text).toContain("6 running · 14 queued");
    expect(text).toContain("closing");
    expect(text).toContain("Closing: finishing submitted ops");

    // Snapshots panel details.
    const snapCard = byText(container, ".card", "Snapshots")!;
    expect(snapCard.textContent).toContain("2 / 4");
    expect(snapCard.textContent).toContain("max 4 · TTL 10 min");
    expect(snapCard.textContent).toContain("live");
    expect(snapCard.textContent).toContain("pending");
    expect(snapCard.textContent).toContain("never");

    // Op table lane info: `-` for null seq, sample badge, @8 snapshot_seq, compute_ms.
    const opsCard = byText(container, ".card", "Ops")!;
    const opRows = [...opsCard.querySelectorAll("tbody tr")];
    expect(opRows).toHaveLength(2);
    expect(opRows[0]!.querySelector("td")?.textContent).toBe("-");
    expect(opRows[0]!.textContent).toContain("sample");
    expect(opRows[0]!.textContent).toContain("@8");
    expect(opRows[0]!.textContent).toContain("420ms");
    expect(opRows[1]!.querySelector("td")?.textContent).toBe("8");
    expect(opRows[1]!.textContent).toContain("train");
    expect(opRows[1]!.textContent).toContain("snapshot @8 · step 24");
    expect(opRows[1]!.textContent).toContain("12ms");

    // Release snapshot @8 with confirmation and refresh.
    const liveRow = byText(snapCard, "tbody tr", "@8")!;
    await click(byText(liveRow, "button", "Release"));
    expect(container.querySelector(".dialog")?.textContent).toContain("Release snapshot @8?");
    await click(byText(container, ".dialog button", "Release snapshot"));
    await waitFor(() => expect(deleted).toEqual([`/v1/trainers/${TRAINER_P2.id}/snapshots/8`]));
    await waitFor(() => expect(snapCard.textContent).toContain("1 / 4"));
    expect(container.textContent).toContain("Released snapshot @8");
  });

  it("guards GPU busy utilization cleanly when ready_s === 0", async () => {
    const zeroReady = {
      ...TRAINER_P2,
      id: "trn_zero_ready",
      utilization: { train_s: 0, sample_s: 0, ready_s: 0 },
      sample_queue: { queued: 0, running: 0 },
    };
    const { container } = await boot(
      {
        "GET /v1/trainers/trn_zero_ready": zeroReady,
        "GET /v1/trainers/trn_zero_ready/snapshots": { data: [] },
        "GET /v1/trainers/trn_zero_ready/ops": { data: [], next_cursor: null },
      },
      "/trainers/trn_zero_ready",
    );

    await waitFor(() => expect(container.textContent).toContain("GPU busy"));
    const busyStat = byText(container, ".stat", "GPU busy")!;
    expect(busyStat.querySelector(".stat-value")?.textContent).toBe("—");
    expect(busyStat.textContent).not.toContain("NaN");
    expect(busyStat.textContent).not.toContain("Infinity");
    expect(busyStat.textContent).toContain("train 0s · sample 0s · ready 0s");
  });

  it("displays checkpoint_ttl_s and save_state expiry/metadata summary on trainer detail", async () => {
    const withTtl = {
      ...TRAINER_P2,
      id: "trn_ttl_1",
      checkpoint_ttl_s: 3600,
    };
    const saveOp = {
      id: "op_save_1",
      trainer_id: "trn_ttl_1",
      lane: "train",
      seq: 9,
      snapshot_seq: null,
      type: "save_state",
      status: "done",
      result: {
        type: "save_state",
        checkpoint: {
          id: "ckpt_9",
          step: 24,
          expires_at: "2026-11-30T00:00:00Z",
          metadata: { score: 0.92, split: "val" },
        },
      },
      result_url: null,
      error: null,
      usage: { tokens: 0, cost_usd: 0 },
      compute_ms: 80,
      created_at: "2026-11-29T10:00:00Z",
      started_at: "2026-11-29T10:00:00Z",
      finished_at: "2026-11-29T10:00:01Z",
    };
    const { container } = await boot(
      {
        "GET /v1/trainers/trn_ttl_1": withTtl,
        "GET /v1/trainers/trn_ttl_1/snapshots": { data: [] },
        "GET /v1/trainers/trn_ttl_1/ops": { data: [saveOp], next_cursor: null },
      },
      "/trainers/trn_ttl_1",
    );

    await waitFor(() => expect(container.textContent).toContain("ckpt_9"));
    expect(container.textContent).toContain("auto TTL 60 min");
    expect(container.textContent).toContain("2 metadata keys");
    expect(
      opOutcome({
        id: "op_opt_1",
        trainerId: "trn_ttl_1",
        lane: "train",
        seq: 10,
        snapshotSeq: null,
        type: "optim_step",
        status: "done",
        result: { type: "optim_step", step: 25, gradNorm: 0.4, skipped: false, lr: 4e-5 },
        resultUrl: null,
        error: null,
        usage: { tokens: 0, costUsd: 0 },
        computeMs: 12,
        createdAt: "2026-11-29T10:00:00Z",
        startedAt: "2026-11-29T10:00:00Z",
        finishedAt: "2026-11-29T10:00:01Z",
      } as TrainerOp),
    ).toBe("step 25 · grad_norm 0.4 · lr 4.00e-5");
  });
});
