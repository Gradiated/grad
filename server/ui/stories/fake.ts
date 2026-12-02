// A browser-side grad-server stand-in for stories: routes `METHOD /path` to
// wire JSON built from the component tests' fixtures (test/fixtures, captured
// from the harness), so stories render the same shapes the server sends.
import artifact from "../test/fixtures/artifact.json";
import checkpoints from "../test/fixtures/checkpoints.json";
import dataset from "../test/fixtures/dataset.json";
import records from "../test/fixtures/records.json";
import runFixture from "../test/fixtures/run.json";
import usage from "../test/fixtures/usage.json";
import usageSummary from "../test/fixtures/usage-summary.json";

type Wire = Record<string, unknown>;
export type Handler = (url: URL, init?: RequestInit) => Response | Promise<Response>;
export type Routes = Record<string, Wire | Handler>;

export const json = (body: unknown, status = 200): Response =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": status >= 400 ? "application/problem+json" : "application/json" },
  });

export const problem = (status: number, code: string, detail: string): Response =>
  json({ type: `https://gradiated.com/problems/${code}`, title: code, status, detail, code, request_id: "req_story" }, status);

/** An event stream that sends `text` and stays open, like a live run. */
export const liveSse = (text: string): Response =>
  new Response(
    new ReadableStream({
      start: (c) => c.enqueue(new TextEncoder().encode(text)),
    }),
    { headers: { "content-type": "text/event-stream" } },
  );

export const never = (): Promise<Response> => new Promise(() => undefined);

export const fakeFetch = (routes: Routes): typeof fetch =>
  (async (input: RequestInfo | URL, init?: RequestInit) => {
    const req = input instanceof Request ? input : new Request(String(input), init);
    const url = new URL(req.url);
    for (const [pattern, handler] of Object.entries(routes)) {
      const [method, path] = pattern.split(" ") as [string, string];
      if (method !== req.method || !new RegExp(`^${path.replace(/:[a-z_]+/g, "[^/]+")}$`).test(url.pathname)) continue;
      return typeof handler === "function" ? handler(url, init) : json(handler);
    }
    return problem(404, "route_not_found", `No route for ${req.method} ${url.pathname}`);
  }) as typeof fetch;

// ------------------------------------------------------------ synthetic runs

// Relative to now, so "5m ago" and phase clocks read the same whenever a story opens.
const NOW = Math.floor(Date.now() / 60_000) * 60_000;
const iso = (ms: number) => new Date(ms).toISOString();

const rng = (seed: number) => () => {
  seed = (seed * 1664525 + 1013904223) % 4294967296;
  return seed / 4294967296;
};

export interface RunSpec {
  id: string;
  name: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled" | "stopped_budget" | "stopped_balance";
  steps?: number;
  totalSteps?: number;
  recipe?: string;
  model?: string;
  dataset?: string;
  maxCost?: number | null;
  ageMin?: number;
  configExtra?: Wire;
  extra?: Wire;
}

const PRICE = 1.2;
const TOKENS_PER_STEP = 4096;

const SFT_EVAL_REPORT: Wire = {
  eval_loss: 0.5011,
  eval_token_accuracy: 0.842,
  trained_token_fraction: 0.685,
  metric_name: "eval_loss",
  selected_step: 400,
  best_step: 400,
  final_step: 400,
  train_records: 18_420,
  eval_records: 512,
  dropped_records: 12,
  truncated: 1204,
  warnings: [],
};

export const run = (spec: RunSpec): Wire => {
  const steps = spec.steps ?? 0;
  const created = NOW - (spec.ageMin ?? 30) * 60_000;
  const cost = (steps * TOKENS_PER_STEP * PRICE) / 1e6;
  const base = runFixture as Wire;
  return {
    ...base,
    id: spec.id,
    name: spec.name,
    status: spec.status,
    recipe_kind: spec.recipe ?? "sft",
    dataset_name: spec.dataset ?? "support-prod",
    dataset_version: 4,
    current_step: steps,
    total_steps: spec.totalSteps ?? 400,
    attempt: spec.status === "queued" ? 0 : 1,
    tokens_processed: steps * TOKENS_PER_STEP,
    cost_usd: Number(cost.toFixed(4)),
    max_cost_usd: spec.maxCost === undefined ? 10 : spec.maxCost,
    price_per_million_tokens: PRICE,
    created_at: iso(created),
    updated_at: iso(NOW - 20_000),
    finished_at: ["queued", "running"].includes(spec.status) ? null : iso(created + Math.max(steps, 1) * 2_500 + 60_000),
    error: null,
    artifact_id: spec.status === "completed" ? (base.artifact_id as string) : null,
    eval_report: spec.status === "completed" ? SFT_EVAL_REPORT : null,
    latest_metric: null,
    resolved_config: {
      ...(base.resolved_config as Wire),
      model: spec.model ?? "qwen/qwen3-8b",
      name: spec.name,
      lr: 2e-4,
      batch_size: 16,
      schedule: "cosine",
      checkpoint_every_steps: 50,
      ...spec.configExtra,
    },
    ...spec.extra,
  };
};

const sse = (event: string, data: unknown, id: number) => `event: ${event}\ndata: ${JSON.stringify(data)}\nid: ${id}\n\n`;

/** The `/events` stream of a run: phases, attempts, metrics every step, checkpoints every 50. */
export const runEvents = (
  r: Wire,
  opts: {
    steps: number;
    interruptAt?: number;
    resumeFrom?: number;
    final?: "completed" | "waiting" | "training" | "queued";
    warning?: string;
    seed?: number;
    lossFloor?: number;
    decay?: number;
    lrPeak?: number;
  },
): string => {
  const random = rng(opts.seed ?? 7);
  const floor = opts.lossFloor ?? 0.42;
  const decay = opts.decay ?? 90;
  const lrPeak = opts.lrPeak ?? 2e-4;
  const out: string[] = [];
  let seq = 0;
  let t = Date.parse(String(r.created_at));
  const tick = (ms: number) => (t += ms);
  const emit = (event: string, data: Wire, attempt: number) => out.push(sse(event, { seq: ++seq, attempt, timestamp: iso(tick(1500)), ...data }, seq));
  const phase = (p: string, attempt: number, step: number, more: Wire = {}) => emit("phase", { phase: p, step, ...more }, attempt);
  const gpu = { name: "NVIDIA H100 80GB HBM3", memory_gb: 80 };

  phase("queued", 0, 0);
  if (opts.final === "queued") return out.join("");
  if (opts.final === "waiting") {
    phase("waiting_for_compute", 0, 0, { workers_online: 1, autoscaling: false, message: "Waiting for a GPU with ≥46 GB; online workers have 24 GB" });
    return out.join("");
  }
  const train = (attempt: number, from: number, to: number) => {
    emit("attempt", { event: "started", step: from, max_attempts: 10, message: `attempt ${attempt} started` }, attempt);
    phase("starting", attempt, from, { gpu });
    phase("loading_model", attempt, from, { gpu });
    phase("training", attempt, from, { gpu });
    if (opts.warning && attempt === 1) emit("warning", { step: from, message: opts.warning }, attempt);
    for (let step = from + 1; step <= to; step++) {
      const loss = floor + 1.9 * Math.exp(-step / decay) + (random() - 0.5) * 0.08;
      const evalLoss = step % 25 === 0 ? floor + 0.05 + 1.7 * Math.exp(-step / (decay + 10)) : undefined;
      const metric = {
        step,
        epoch: Math.floor(step / 200),
        loss,
        lr: lrPeak * (step < 20 ? step / 20 : 0.5 * (1 + Math.cos((Math.PI * (step - 20)) / 380))),
        tokens: step * TOKENS_PER_STEP,
        cost_usd: (step * TOKENS_PER_STEP * PRICE) / 1e6,
        tokens_per_sec: 21_000 + (random() - 0.5) * 6_000,
        grad_norm: 0.6,
        timestamp: iso(t),
        ...(evalLoss ? { eval_metrics: { eval_loss: evalLoss } } : {}),
      };
      emit("metric", { step, metric }, attempt);
      if (step % 50 === 0) emit("checkpoint", { step, checkpoint_id: `ckpt_${step}`, eval_score: evalLoss ?? null, format: "peft_lora" }, attempt);
    }
  };
  const end = opts.interruptAt ?? opts.steps;
  train(1, 0, end);
  if (opts.interruptAt !== undefined) {
    const resume = opts.resumeFrom ?? 0;
    emit(
      "attempt",
      {
        event: "interrupted",
        reason: "preempted",
        step: opts.interruptAt,
        resume_step: resume,
        max_attempts: 10,
        message: `attempt 1 interrupted at step ${opts.interruptAt}: the GPU was reclaimed; resuming from step ${resume}`,
      },
      1,
    );
    phase("queued", 2, resume);
    train(2, resume, opts.steps);
  }
  if (opts.final === "completed") {
    phase("uploading", 1, opts.steps);
    phase("completing", 1, opts.steps);
    emit("completed", { run: r }, 1);
  } else if (!["queued", "running"].includes(String(r.status))) {
    emit("completed", { run: r }, 1);
  }
  return out.join("");
};

export const checkpointsFor = (r: Wire, steps: number, opts: { mixedStateOnly?: boolean } = {}): Wire => {
  const template = (checkpoints as { data: Wire[] }).data[0] as Wire;
  const data = Array.from({ length: Math.floor(steps / 50) }, (_, i) => {
    const step = (i + 1) * 50;
    const stateOnly = opts.mixedStateOnly ? i % 2 === 0 : false;
    return {
      ...template,
      id: `ckpt_${step}`,
      run_id: r.id,
      step,
      eval_score: 0.47 + 1.7 * Math.exp(-step / 100),
      format: stateOnly ? null : "peft_lora",
      size_bytes: stateOnly ? 412_000_000 : 84_000_000,
      best: false,
      final: false,
      expires_at: iso(NOW + 29 * 86_400_000),
    };
  });
  const last = data[data.length - 1];
  if (last && r.status === "completed") Object.assign(last, { best: true, final: true, format: "peft_lora", expires_at: null });
  return { data, next_cursor: null };
};

// ------------------------------------------------------------ workspace

export const RUNS = {
  finished: run({
    id: "run_7f3a9c21d04e5b8a6c1e2f90",
    name: "support-sft",
    status: "completed",
    steps: 400,
    ageMin: 95,
    configExtra: { lr: 2e-4, batch_size: 16 },
  }),
  training: run({
    id: "run_2b8e4d10a9c7f3e65d1b0a42",
    name: "support-sft-v2",
    status: "running",
    steps: 236,
    ageMin: 14,
    configExtra: { lr: 1.5e-4, batch_size: 16 },
    extra: { phase: "training", phase_since: iso(NOW - 9 * 60_000) },
  }),
  waiting: run({
    id: "run_9d1c7e3b5a2f8046e1c9b7d3",
    name: "support-sft-32b",
    status: "queued",
    model: "qwen/qwen3-32b",
    ageMin: 6,
    extra: {
      phase: "waiting_for_compute",
      phase_since: iso(NOW - 5 * 60_000),
      workers_online: 1,
      autoscaling: false,
      queue_position: 0,
      queue_message: "Waiting for a GPU with ≥46 GB; online workers have 24 GB",
    },
  }),
  interrupted: run({
    id: "run_4e6a2c8b1d9f7035b2e4c6a8",
    name: "router-distill",
    status: "running",
    recipe: "distill",
    steps: 288,
    ageMin: 41,
    configExtra: { lr: 1e-4, batch_size: 32, lora_rank: 64 },
    extra: {
      attempt: 2,
      phase: "training",
      phase_since: iso(NOW - 6 * 60_000),
      last_interruption: {
        attempt: 1,
        reason: "preempted",
        step: 212,
        resume_step: 200,
        at: iso(NOW - 8 * 60_000),
        message: "the GPU was reclaimed",
      },
    },
  }),
  failed: run({
    id: "run_c3f5a7e9b1d2046886a4c2e0",
    name: "support-dpo",
    status: "failed",
    recipe: "dpo",
    steps: 12,
    ageMin: 180,
    extra: { error: "Out of GPU memory at step 12 (batch 16, 8,192 tokens): lower batch_size or max_tokens, or train qwen/qwen3-8b on an 80 GB GPU." },
  }),
  capped: run({
    id: "run_e1b3d5f7a9c2486004e6a8c1",
    name: "support-sft-long",
    status: "stopped_budget",
    steps: 340,
    maxCost: 1.5,
    ageMin: 260,
    configExtra: { lr: 3e-4, batch_size: 8, lora_rank: 16 },
  }),
  cancelled: run({
    id: "run_a2c4e6f8b0d1357997b5d3f1",
    name: "support-sft-lr-sweep",
    status: "cancelled",
    steps: 64,
    ageMin: 300,
  }),
  outOfBalance: run({
    id: "run_f4d2b0a8c6e41234567890ab",
    name: "support-grpo-v1",
    status: "stopped_balance",
    recipe: "grpo",
    steps: 120,
    ageMin: 420,
    extra: { error: "Stopped: the workspace ran out of balance at step 120." },
  }),
};

export const RUN_STREAMS: Record<string, string> = {
  [RUNS.finished.id as string]: runEvents(RUNS.finished, { steps: 400, final: "completed", warning: "1,204 records exceed max_tokens (8,192) and were truncated.", seed: 7, lossFloor: 0.42, decay: 90, lrPeak: 2e-4 }),
  [RUNS.training.id as string]: runEvents(RUNS.training, { steps: 236, final: "training", seed: 11, lossFloor: 0.44, decay: 85, lrPeak: 1.5e-4 }),
  [RUNS.waiting.id as string]: runEvents(RUNS.waiting, { steps: 0, final: "waiting" }),
  [RUNS.interrupted.id as string]: runEvents(RUNS.interrupted, { steps: 288, interruptAt: 212, resumeFrom: 200, final: "training", seed: 19, lossFloor: 0.34, decay: 72, lrPeak: 1e-4 }),
  [RUNS.failed.id as string]: runEvents(RUNS.failed, { steps: 12, final: "training", seed: 23 }),
  [RUNS.capped.id as string]: runEvents(RUNS.capped, { steps: 340, final: "training", seed: 31, lossFloor: 0.56, decay: 115, lrPeak: 3e-4 }),
  [RUNS.cancelled.id as string]: runEvents(RUNS.cancelled, { steps: 64, final: "training", seed: 37 }),
  [RUNS.outOfBalance.id as string]: runEvents(RUNS.outOfBalance, { steps: 120, final: "training", seed: 41 }),
};

// ------------------------------------------------------------ evals

export const SAMPLE_TRAJECTORY: Wire = {
  turns: 2,
  finish_reason: "stop",
  policy: { label: "support-sft@2026-11-27-1", step: 400 },
  error: null,
  messages: [
    { role: "system", content: "You are a support agent with access to billing lookup tools." },
    { role: "user", content: "My invoice #INV-4821 shows the wrong VAT number. Can you reissue it?" },
    {
      role: "assistant",
      reasoning_content: "Let me look up invoice INV-4821 first to verify status and whether it can be amended.",
      content: "",
      tool_calls: [{ id: "call_inv_1", type: "function", function: { name: "lookup_invoice", arguments: '{"invoice_id":"INV-4821"}' } }],
    },
    { role: "tool", name: "lookup_invoice", tool_call_id: "call_inv_1", content: '{"id":"INV-4821","status":"paid","reissuable":true,"vat":"DE123456789"}' },
    { role: "assistant", content: "I checked invoice INV-4821 — it is eligible for reissue. Please confirm the updated VAT number and I will issue a corrected credit note and invoice." },
  ],
};

export const EVAL: Wire = {
  id: "eval_5a7c9e1b3d2f40688a6c4e20",
  workspace_id: "ws_demo",
  name: "support-compare",
  status: "completed",
  mode: "eval",
  models: ["qwen/qwen3-8b", "support-sft@2026-11-27-1"],
  baseline: "qwen/qwen3-8b",
  baseline_eval: null,
  env: null,
  gate: null,
  task_source: { kind: "dataset", dataset: "support-holdout", version: 2 },
  rubric: [{ name: "correctness", kind: "validator", validator: "json" }],
  samples: 4,
  temperature: 0.7,
  max_tokens: 512,
  pass_threshold: 0.7,
  judge_models: ["anthropic/claude-sonnet-5-5"],
  local_scorers: [],
  progress: { total_outputs: 800, generated: 800, pending_local_scores: 0 },
  summary: [
    { model: "qwen/qwen3-8b", overall: 0.612, ci_low: 0.571, ci_high: 0.652, pass_at_k: { "pass@1": 0.58, "pass@4": 0.74 }, vs_baseline: null, tasks: 200, errors: 0, tokens_per_task: 412, cost_per_1k_tasks_usd: 0.49 },
    {
      model: "support-sft@2026-11-27-1",
      overall: 0.784,
      ci_low: 0.749,
      ci_high: 0.816,
      pass_at_k: { "pass@1": 0.76, "pass@4": 0.88 },
      vs_baseline: { delta: 0.172, ci_low: 0.121, ci_high: 0.224 },
      tasks: 200,
      errors: 2,
      tokens_per_task: 287,
      cost_per_1k_tasks_usd: 0.34,
    },
  ],
  total_cost_usd: 0.83,
  scored_dataset_version: null,
  error: null,
  waiting_reason: null,
  last_output_at: null,
  created_at: iso(NOW - 50 * 60_000),
  updated_at: iso(NOW - 44 * 60_000),
  completed_at: iso(NOW - 44 * 60_000),
};

export const ENV_EVAL_PASS: Wire = {
  ...EVAL,
  id: "eval_env_pass_001",
  name: "billing-agent-ci",
  mode: "env",
  models: ["support-sft@2026-11-27-1", "qwen/qwen3-8b"],
  baseline: null,
  baseline_eval: { id: "eval_5a7c9e1b3d2f40688a6c4e20", model: "support-sft@2026-11-20-1" },
  env: { name: "support.billing:env", max_turns: 6, fingerprint: "fp_7c9a3e21b80f4d12" },
  gate: {
    max_drop: 0.02,
    rule: "significant",
    passed: true,
    regressed: [],
    paired_tasks: 120,
    min_detectable_drop: 0.019,
  },
  task_source: { kind: "dataset", dataset: "math500", version: 1 },
  rubric: [{ name: "answer", kind: "validator", validator: "math_equivalence" }],
  judge_models: [],
  local_scorers: ["invoice_check"],
  progress: { total_outputs: 240, generated: 240, pending_local_scores: 0 },
  total_cost_usd: 0,
  last_output_at: iso(NOW - 12 * 60_000),
};

export const ENV_EVAL_FAIL: Wire = {
  ...ENV_EVAL_PASS,
  id: "eval_env_fail_002",
  name: "billing-agent-nightly",
  gate: {
    max_drop: 0.02,
    rule: "significant",
    passed: false,
    regressed: ["qwen/qwen3-8b"],
    paired_tasks: 120,
    min_detectable_drop: 0.019,
  },
  summary: [
    { model: "support-sft@2026-11-27-1", overall: 0.812, ci_low: 0.768, ci_high: 0.854, pass_at_k: { "pass@1": 0.79 }, vs_baseline: { delta: 0.028, ci_low: -0.004, ci_high: 0.06 }, tasks: 120, errors: 0, tokens_per_task: 340, cost_per_1k_tasks_usd: 0 },
    { model: "qwen/qwen3-8b", overall: 0.618, ci_low: 0.562, ci_high: 0.674, pass_at_k: { "pass@1": 0.59 }, vs_baseline: { delta: -0.166, ci_low: -0.214, ci_high: -0.118 }, tasks: 120, errors: 3, tokens_per_task: 490, cost_per_1k_tasks_usd: 0 },
  ],
};

export const RUNNING_EVAL: Wire = {
  ...EVAL,
  id: "eval_8c0e2a4b6d1f39577e9b1d3f",
  name: "router-vs-frontier",
  status: "running",
  models: ["router-distill@3", "openai/gpt-6.1", "anthropic/claude-sonnet-5-5"],
  summary: [],
  progress: { total_outputs: 1200, generated: 516, pending_local_scores: 0 },
  total_cost_usd: 1.42,
  created_at: iso(NOW - 4 * 60_000),
};

export const AWAITING_EVAL: Wire = {
  ...ENV_EVAL_PASS,
  id: "eval_await_003",
  name: "agent-rollout-batch",
  status: "awaiting_outputs",
  summary: [],
  gate: { max_drop: 0.02, rule: "significant", passed: null, regressed: [], paired_tasks: null, min_detectable_drop: null },
  progress: { total_outputs: 240, generated: 94, pending_local_scores: 0 },
  completed_at: null,
  last_output_at: iso(NOW - 45_000),
};

export const EVAL_OUTPUTS: Wire[] = [
  {
    id: "out_01",
    eval_id: EVAL.id,
    task_index: 0,
    task_id: "rec_0008",
    model: "support-sft@2026-11-27-1",
    sample_index: 0,
    input: [],
    output: "Go to Settings → Billing → Tax ID to update your VAT number, then download the reissued invoice from Billing History.",
    record: { id: "rec_0008" },
    scores: { quality: 0.95 },
    error: null,
    usage: { prompt_tokens: 128, completion_tokens: 46 },
    trajectory: null,
  },
  {
    id: "out_02",
    eval_id: EVAL.id,
    task_index: 1,
    task_id: "rec_0019",
    model: "qwen/qwen3-8b",
    sample_index: 0,
    input: [],
    output: "You can open your account settings to change your plan or request a refund from support.",
    record: { id: "rec_0019" },
    scores: { quality: 0.62 },
    error: null,
    usage: { prompt_tokens: 140, completion_tokens: 34 },
    trajectory: null,
  },
];

export const ENV_EVAL_OUTPUTS: Wire[] = [
  {
    id: "out_env_01",
    eval_id: ENV_EVAL_PASS.id,
    task_index: 0,
    task_id: "inv_0042",
    model: "support-sft@2026-11-27-1",
    sample_index: 0,
    input: [],
    output: "Reissued credit note and corrected invoice.",
    record: { id: "inv_0042" },
    scores: { invoice_check: 1.0 },
    error: null,
    usage: { prompt_tokens: 310, completion_tokens: 148 },
    trajectory: SAMPLE_TRAJECTORY,
  },
  {
    id: "out_env_02",
    eval_id: ENV_EVAL_PASS.id,
    task_index: 1,
    task_id: "inv_0089",
    model: "qwen/qwen3-8b",
    sample_index: 0,
    input: [],
    output: null,
    record: { id: "inv_0089" },
    scores: { invoice_check: 0.0 },
    error: "max_turns exceeded before calling reissue_invoice",
    usage: { prompt_tokens: 1420, completion_tokens: 612 },
    trajectory: null,
  },
];

// ------------------------------------------------------------ sources, imports, artifacts, datasets

const SOURCE: Wire = {
  id: "src_1d3f5b7a9c2e48600a2c4e6b",
  workspace_id: "ws_demo",
  dataset: "support-prod",
  provider: { kind: "langfuse", integration: "langfuse", project: "support-bot", filters: { tags: ["prod"] } },
  schedule: "*/30 * * * *",
  next_sync_at: iso(NOW + 21 * 60_000),
  last_synced_at: iso(NOW - 9 * 60_000),
  last_sync: { import_id: "imp_1", status: "completed", full: false, dataset_version: 4, error: null, created_at: iso(NOW - 9 * 60_000), finished_at: iso(NOW - 8 * 60_000) },
  created_at: iso(NOW - 3 * 86_400_000),
  updated_at: iso(NOW - 9 * 60_000),
};

const FAILING_SOURCE: Wire = {
  ...SOURCE,
  id: "src_6b8d0f2a4c1e37599d1f3b5a",
  provider: { kind: "posthog", integration: "posthog", project: "support-staging", filters: {} },
  schedule: null,
  next_sync_at: null,
  last_sync: {
    import_id: "imp_2",
    status: "failed",
    full: false,
    dataset_version: null,
    error: "401 from PostHog: the personal API key was revoked. Rotate it with grad integrations update posthog.",
    created_at: iso(NOW - 3_600_000),
    finished_at: iso(NOW - 3_590_000),
  },
};

const IMPORT: Wire = {
  id: "imp_3e5a7c9b1d0f24688c2a4e6d",
  workspace_id: "ws_demo",
  dataset: "support-prod",
  status: "completed",
  source: {},
  connector: "langfuse",
  attempt: 1,
  imported_count: 1_840,
  dropped_count: 12,
  detected_scores: ["resolved"],
  drop_reasons: ["no assistant turn (12)"],
  dataset_version: 4,
  error: null,
  created_at: iso(NOW - 9 * 60_000),
  updated_at: iso(NOW - 8 * 60_000),
};

const TRAINED_ARTIFACT: Wire = {
  ...(artifact as Wire),
  run_id: RUNS.finished.id,
  checkpoint_id: "ckpt_400",
  format: "peft_lora",
  base_model: "qwen/qwen3-8b",
  size_bytes: 88_080_384,
  provenance: { source: "run", run_id: RUNS.finished.id, uploader: null, uri: null },
  manifest: {
    schema: "grad.artifact/1",
    format: "peft_lora",
    recipe_kind: "sft",
    base_model: "qwen/qwen3-8b",
    run_id: RUNS.finished.id,
    step: 400,
    adapter: { kind: "lora", rank: 32, alpha: 32 },
  },
  created_at: iso(NOW - 80 * 60_000),
};

export const ARTIFACTS: Wire[] = [
  {
    ...TRAINED_ARTIFACT,
    id: "sql-lora@2026-11-27-2",
    name: "sql-lora",
    version: "2026-11-27-2",
    run_id: null,
    checkpoint_id: null,
    format: "peft_lora",
    base_model: "qwen/qwen3-8b",
    size_bytes: 84_000_000,
    provenance: { source: "upload", run_id: null, uploader: "key_7f3a9c21", uri: null },
    created_at: iso(NOW - 26 * 60 * 60_000),
  },
  TRAINED_ARTIFACT,
  {
    ...TRAINED_ARTIFACT,
    id: "support-embedder@2026-11-26-1",
    name: "support-embedder",
    version: "2026-11-26-1",
    run_id: null,
    checkpoint_id: null,
    format: "encoder_safetensors",
    recipe_kind: "embedding",
    base_model: "BAAI/bge-small-en-v1.5",
    size_bytes: 133_500_000,
    provenance: { source: "import", run_id: null, uploader: null, uri: "hf://acme/support-embedder@4f0c1b2a9d8e7f6a5b4c3d2e1f0a9b8c7d6e5f4a" },
    created_at: iso(NOW - 2 * 86_400_000),
  },
];

const DATASETS = [
  { name: "support-prod", version: 4, record_count: 18_420, metadata: {} },
  { name: "support-holdout", version: 2, record_count: 200, metadata: {} },
  { name: "math500", version: 1, record_count: 500, metadata: { benchmark: { name: "math500" }, rubric: [{ kind: "validator", validator: "math_equivalence" }] } },
  { name: "router-labels", version: 3, record_count: 5_312, metadata: {} },
  { name: "sql-quickstart", version: 1, record_count: 300, metadata: {} },
].map((spec, i) => ({
  ...(dataset as Wire),
  id: `ds_${i}a8c2e4f6b1d3057`,
  name: spec.name,
  version: spec.version,
  record_count: spec.record_count,
  metadata: spec.metadata,
  updated_at: iso(NOW - (i + 1) * 3_600_000),
}));

// ------------------------------------------------------------ unpriced self-hosted usage

export const UNPRICED_USAGE_SUMMARY: Wire = {
  from: "2026-11-01T00:00:00Z",
  to: "2026-12-01T00:00:00Z",
  cost_usd: 0,
  tokens: 4_820_000,
  sampled_tokens: 640_000,
  records: 18,
  by_kind: [
    { kind: "training", cost_usd: 0, tokens: 3_420_000, records: 11 },
    { kind: "trainer", cost_usd: 0, tokens: 960_000, records: 5 },
    { kind: "eval", cost_usd: 0, tokens: 440_000, records: 2 },
  ],
  groups: [
    { key: "2026-11-24", cost_usd: 0, tokens: 720_000, records: 3 },
    { key: "2026-11-25", cost_usd: 0, tokens: 1_940_000, records: 6 },
    { key: "2026-11-26", cost_usd: 0, tokens: 1_280_000, records: 5 },
    { key: "2026-11-27", cost_usd: 0, tokens: 880_000, records: 4 },
  ],
  top_runs: [
    { id: RUNS.finished.id, name: "support-sft", kind: "training", cost_usd: 0, tokens: 2_140_000 },
    { id: RUNS.interrupted.id, name: "router-distill", kind: "training", cost_usd: 0, tokens: 1_280_000 },
  ],
  top_evals: [
    { id: ENV_EVAL_PASS.id, name: "billing-agent-ci", kind: "eval", cost_usd: 0, tokens: 440_000 },
  ],
  group_by: "day",
};

export const UNPRICED_USAGE_ROWS: Wire = {
  data: [
    { id: "use_sh_1", workspace_id: "ws_demo", kind: "training", ref_id: RUNS.finished.id, ref_name: "support-sft", attempt: 1, tokens: 820_000, prompt_tokens: 0, sampled_tokens: 0, cost_usd: 0, created_at: iso(NOW - 30 * 60_000) },
    { id: "use_sh_2", workspace_id: "ws_demo", kind: "trainer", ref_id: "trn_7c2e4a91b03d5f6e8a1c2b3d", ref_name: "grpo-math-qwen3-8b", attempt: 1, tokens: 320_000, prompt_tokens: 120_000, sampled_tokens: 200_000, cost_usd: 0, created_at: iso(NOW - 55 * 60_000) },
    { id: "use_sh_3", workspace_id: "ws_demo", kind: "eval", ref_id: ENV_EVAL_PASS.id, ref_name: "billing-agent-ci", attempt: 1, tokens: 220_000, prompt_tokens: 180_000, sampled_tokens: 40_000, cost_usd: 0, created_at: iso(NOW - 90 * 60_000) },
  ],
  next_cursor: null,
};

/** A list answered like grad-server: `status`, `q` (name substring or id) and `dataset` filter it. */
const listed = (items: Wire[]) => (url: URL) => {
  const status = url.searchParams.get("status")?.split(",");
  const q = url.searchParams.get("q")?.toLowerCase();
  const ds = url.searchParams.get("dataset");
  const limit = Number(url.searchParams.get("limit") ?? 50);
  const data = items.filter((i) => (!status || status.includes(String(i.status))) && (!q || String(i.name).toLowerCase().includes(q) || i.id === q) && (!ds || i.dataset === ds));
  return json({ data: data.slice(0, limit), next_cursor: null });
};

/** A run's metric points from its event stream, as `GET /v1/runs/{id}/metrics?max_points=` answers (replayed steps dropped). */
const curveOf = (stream: string): Wire[] => {
  const points: Wire[] = [];
  for (const block of stream.split("\n\n")) {
    if (!block.startsWith("event: metric")) continue;
    const ev = JSON.parse(block.split("\n")[1]?.slice(6) ?? "{}") as { seq: number; attempt: number; step: number; metric: Wire };
    while (points.length > 0 && Number(points[points.length - 1]?.step) >= ev.step) points.pop();
    points.push({ ...ev.metric, seq: ev.seq, attempt: ev.attempt });
  }
  return points;
};

// ------------------------------------------------------------ trainers

const trainer = (over: Wire): Wire => ({
  workspace_id: "ws_demo",
  model: "qwen/qwen3-8b",
  mode: "train",
  adapter: { kind: "lora", rank: 32, alpha: 32 },
  step: 0,
  next_seq: 1,
  pending_ops: 0,
  closing: false,
  max_snapshots: 4,
  snapshot_ttl_s: 600,
  sample_queue: { queued: 0, running: 0 },
  utilization: { train_s: 0, sample_s: 0, ready_s: 0 },
  usage: { tokens: 0, cost_usd: 0 },
  max_cost_usd: 20,
  reserved_cost_usd: 0,
  price_per_million_tokens: 1.2,
  idle_timeout_s: 300,
  max_seq_len: 8192,
  tokenizer: { repo: "Qwen/Qwen3-8B", revision: "b968826d9c46dd6066d109eabc6255188de91218" },
  template_revision: "qwen3-2026-11",
  stop_token_ids: [151645, 151643],
  queue_message: null,
  from_artifact: null,
  from_checkpoint: null,
  last_checkpoint: null,
  error: null,
  closed_at: null,
  ...over,
});

/** A GRPO-style hand loop: sample, forward_backward, optim_step, a save every 10 steps; the newest op still running. */
const loopOps = (trainerId: string, steps: number, start: number): Wire[] => {
  const ops: Wire[] = [];
  const r = rng(7);
  let seq = 0;
  let t = start;
  const push = (type: string, result: Wire | null, tokens: number, ms: number) => {
    seq += 1;
    ops.push({
      id: `op_${trainerId.slice(4, 12)}${String(seq).padStart(16, "0")}`,
      trainer_id: trainerId,
      seq,
      lane: "train",
      snapshot_seq: null,
      request_key: null,
      type,
      status: "done",
      result,
      result_url: null,
      error: null,
      usage: { tokens, cost_usd: (tokens / 1e6) * 1.2 },
      compute_ms: Math.round(ms * 0.85),
      created_at: iso(t),
      started_at: iso(t + 40),
      finished_at: iso(t + ms),
    });
    t += ms + 60;
  };
  for (let step = 1; step <= steps; step++) {
    const sampleText =
      step % 2 === 0
        ? `Let x = ${step + 3}. Solving 2x + 7 = ${2 * (step + 3) + 7} yields x = ${step + 3}.\n\\boxed{${step + 3}}`
        : `Factor the quadratic cleanly: (n - ${step})(n + 2) = 0, so the positive root is ${step}.\n\\boxed{${step}}`;
    const sampleReasoning = `Check arithmetic step-by-step for step ${step}: verify substitution gives exact equality.`;
    // 48-byte base64 -> 12 int32 tokens; 96-byte base64 -> 24 int32 tokens.
    const promptB64 = "AQAAAA==".repeat(12);
    const genB64 = "AgAAAA==".repeat(24);
    push(
      "sample",
      {
        type: "sample",
        results: [
          {
            prompt_tokens: { dtype: "int32", b64: promptB64 },
            samples: [
              {
                tokens: { dtype: "int32", b64: genB64 },
                logprobs: { dtype: "float32", b64: genB64 },
                text: sampleText,
                finish_reason: "stop",
                message: { role: "assistant", content: sampleText, reasoning_content: sampleReasoning },
                parsed: true,
              },
            ],
          },
        ],
      },
      8 * 4 * 900,
      9_000 + r() * 3000,
    );
    const loss = 1.9 * Math.exp(-step / 30) + 0.35 + r() * 0.08;
    push(
      "forward_backward",
      {
        type: "forward_backward",
        loss,
        loss_sum: loss * 26_000,
        weight_sum: 26_000,
        metrics: {
          tokens: 32_768,
          trained_tokens: 26_000,
          token_accuracy: 0.42 + step / 200,
          entropy: Math.max(0.25, 1.35 - step * 0.018 + r() * 0.05),
          clip_fraction: 0.04 + r() * 0.06,
          kl_sample_train: 0.008 + step * 0.0004 + r() * 0.003,
        },
      },
      32_768,
      2_400 + r() * 400,
    );
    push(
      "optim_step",
      {
        type: "optim_step",
        step,
        grad_norm: 0.4 + r() * 0.6,
        lr: 3e-5 * Math.cos(((step / 100) * Math.PI) / 2),
        skipped: false,
      },
      0,
      180,
    );
    if (step % 10 === 0) push("save_state", { type: "save_state", checkpoint: { id: `ckpt_${trainerId.slice(4, 12)}${String(step).padStart(16, "0")}`, step } }, 0, 4_200);
  }
  const last = ops[ops.length - 1] as Wire;
  ops.push({ ...last, id: `op_${trainerId.slice(4, 12)}${String(seq + 1).padStart(16, "0")}`, seq: seq + 1, type: "sample", status: "running", result: null, usage: { tokens: 0, cost_usd: 0 }, finished_at: null });
  ops.push({ ...last, id: `op_${trainerId.slice(4, 12)}${String(seq + 2).padStart(16, "0")}`, seq: seq + 2, type: "forward_backward", status: "queued", result: null, usage: { tokens: 0, cost_usd: 0 }, started_at: null, finished_at: null });
  return ops.reverse();
};

const LIVE_TRAINER_ID = "trn_7c2e4a91b03d5f6e8a1c2b3d";
const LIVE_OPS = loopOps(LIVE_TRAINER_ID, 42, NOW - 45 * 60_000);
const LIVE_LOGGED_METRICS = (() => {
  const r = rng(19);
  return Array.from({ length: 21 }, (_, idx) => {
    const step = (idx + 1) * 2;
    return {
      step,
      metrics: {
        mean_reward: Number((0.28 + (step / 42) * 0.54 + (r() - 0.5) * 0.07).toFixed(4)),
        mean_turns: Number((3.6 - (step / 42) * 1.4 + (r() - 0.5) * 0.25).toFixed(3)),
        kl_policy_ref: Number((0.012 + (step / 42) * 0.03 + r() * 0.005).toFixed(4)),
      },
      timestamp: iso(NOW - (42 - step) * 60_000),
    };
  });
})();
const tokensOf = (ops: Wire[]) => ops.reduce((n, o) => n + Number((o.usage as { tokens: number }).tokens), 0);

export const ENVIRONMENTS: Wire[] = [
  {
    id: "env_0123456789abcdef01234567",
    workspace_id: "ws_demo",
    name: "terminal-bench-lite",
    version: "v2",
    format: "harbor",
    bundle_sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    bundle_bytes: 184_320,
    task_count: 3,
    tasks_meta: [
      {
        name: "fix-sqlite-lock",
        instruction_summary: "Fix the race condition causing SQLITE_BUSY under concurrent worker writes.",
        timeout_s: 600,
        cpus: 2,
        memory_mb: 2048,
        requires_compose: false,
      },
      {
        name: "patch-nginx-proxy",
        instruction_summary: "Update the reverse proxy config so WebSocket upgrades pass cleanly to upstream.",
        timeout_s: 900,
        cpus: 4,
        memory_mb: 4096,
        requires_compose: true,
      },
      {
        name: "rust-parser-escape",
        instruction_summary: "Handle escaped quotes inside multiline strings in the TOML parser.",
        timeout_s: 600,
        cpus: 2,
        memory_mb: 2048,
        requires_compose: false,
      },
    ],
    default_spec: { network: "none", cpus: 2, memory_mb: 2048 },
    requires_compose: true,
    created_at: iso(NOW - 35 * 60_000),
  },
  {
    id: "env_abcdef0123456789abcdef01",
    workspace_id: "ws_demo",
    name: "python-sandbox",
    version: "v1",
    format: "sandbox",
    bundle_sha256: "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    bundle_bytes: 4_096,
    task_count: 1,
    tasks_meta: [
      {
        name: "default",
        instruction_summary: "Interactive Python 3.12 container with pytest and uv preinstalled.",
        timeout_s: 300,
        cpus: 1,
        memory_mb: 1024,
        requires_compose: false,
      },
    ],
    default_spec: {},
    requires_compose: false,
    created_at: iso(NOW - 3 * 3_600_000),
  },
];

const UNUSED: Wire = { count: 0, sources: [], imports: [], runs: [] };

export const INTEGRATIONS: Wire[] = [
  {
    id: "int_0a1b2c3d4e5f60718293a4b5",
    workspace_id: "ws_demo",
    name: "langfuse",
    provider: "langfuse",
    host: "https://cloud.langfuse.com",
    status: "active",
    last_error: null,
    last_checked_at: iso(NOW - 6 * 3_600_000),
    used_by: { count: 1, sources: [{ id: "src_1d3f5b7a9c2e48600a2c4e6b", dataset: "support-prod" }], imports: [], runs: [] },
    created_at: iso(NOW - 14 * 86_400_000),
    updated_at: iso(NOW - 6 * 3_600_000),
  },
  {
    id: "int_1b2c3d4e5f60718293a4b5c6",
    workspace_id: "ws_demo",
    name: "posthog",
    provider: "posthog",
    host: "https://eu.posthog.com",
    status: "failing",
    last_error: "401 from PostHog: the personal API key was revoked.",
    last_checked_at: iso(NOW - 3_600_000),
    used_by: { count: 1, sources: [{ id: "src_6b8d0f2a4c1e37599d1f3b5a", dataset: "support-prod" }], imports: [], runs: [] },
    created_at: iso(NOW - 7 * 86_400_000),
    updated_at: iso(NOW - 2 * 86_400_000),
  },
  {
    id: "int_2c3d4e5f60718293a4b5c6d7",
    workspace_id: "ws_demo",
    name: "hf",
    provider: "huggingface",
    host: "https://huggingface.co",
    status: "pending",
    last_error: null,
    last_checked_at: null,
    used_by: UNUSED,
    created_at: iso(NOW - 3 * 86_400_000),
    updated_at: iso(NOW - 3 * 86_400_000),
  },
];

export const WHOAMI: Wire = {
  workspace_id: "ws_demo",
  workspace_name: "Demo Workspace",
  deployment_mode: "self-hosted",
  auth_kind: "api_key",
  capabilities: ["runs", "trainers", "evals", "environments", "integrations"],
};

export const TRAINERS = {
  ready: trainer({
    id: LIVE_TRAINER_ID,
    name: "grpo-math-qwen3-8b",
    status: "ready",
    step: 42,
    total_steps: 100,
    next_seq: Number(LIVE_OPS[0]?.seq) + 1,
    pending_ops: 2,
    sample_queue: { queued: 8, running: 4 },
    utilization: { train_s: 312.4, sample_s: 684.2, ready_s: 1200 },
    usage: { tokens: tokensOf(LIVE_OPS), cost_usd: (tokensOf(LIVE_OPS) / 1e6) * 1.2 },
    reserved_cost_usd: 0.08,
    last_checkpoint: "ckpt_7c2e4a910000000000000040",
    from_artifact: "math-sft@2026-11-28-1",
    logged_metrics: LIVE_LOGGED_METRICS,
    created_at: iso(NOW - 46 * 60_000),
  }),
  parked: trainer({ id: "trn_1a9f3c5e7b2d4068a1c3e5f7", name: "dpo-support-custom-loss", model: "qwen/qwen3-4b", adapter: { kind: "lora", rank: 16, alpha: 32 }, status: "parked", step: 180, total_steps: 250, next_seq: 541, usage: { tokens: 7_100_000, cost_usd: 8.52 }, max_cost_usd: 10, last_checkpoint: "ckpt_1a9f3c5e0000000000000180", created_at: iso(NOW - 5 * 3_600_000) }),
  queued: trainer({ id: "trn_4d6b8f0a2c4e6a8c0e2a4c6e", name: "sft-sweep-lr-3e-4", status: "queued", pending_ops: 3, next_seq: 4, queue_message: "Waiting for a GPU with 24 GB: 2 trainers and 1 run ahead.", created_at: iso(NOW - 2 * 60_000) }),
  failed: trainer({ id: "trn_9e1c3a5b7d9f1b3d5f7a9c1e", name: "rl-agent-tools", status: "failed", step: 61, next_seq: 190, usage: { tokens: 3_100_000, cost_usd: 3.72 }, last_checkpoint: "ckpt_9e1c3a5b0000000000000060", error: "The worker was lost (lease expired at seq 187); ops after the last saved state (step 60, seq 181) are gone.", created_at: iso(NOW - 26 * 3_600_000) }),
  closed: trainer({ id: "trn_2b4d6f8a0c2e4f6a8b0d2f4a", name: "custom-loop-demo", model: "test/tiny-qwen3", status: "closed", step: 20, total_steps: 20, next_seq: 63, usage: { tokens: 410_000, cost_usd: 0.04 }, max_cost_usd: 1, last_checkpoint: "ckpt_2b4d6f8a0000000000000020", created_at: iso(NOW - 3 * 86_400_000), closed_at: iso(NOW - 3 * 86_400_000 + 900_000) }),
  playground: trainer({ id: "trn_5e7f9a1b3c5d7e9f1a3b5c7d", name: "playground-qwen3-8b", mode: "sample", status: "ready", step: 0, next_seq: 5, usage: { tokens: 18_400, prompt_tokens: 12_100, sampled_tokens: 6_300, cost_usd: 0.02 }, max_cost_usd: 2, created_at: iso(NOW - 12 * 60_000) }),
};

export const workspace = (over: Routes = {}): Routes => {
  const allRuns = Object.values(RUNS);
  const byStatus = Object.fromEntries(["queued", "running", "completed", "failed", "cancelled", "stopped_budget", "stopped_balance"].map((st) => [st, allRuns.filter((r) => r.status === st).length]));
  return {
    "GET /v1/runs": listed(allRuns as Wire[]),
    "GET /v1/runs/counts": { total: allRuns.length, by_status: byStatus },
    ...Object.fromEntries(allRuns.map((r) => [`GET /v1/runs/${r.id}/metrics`, { run_id: r.id, status: r.status, data: curveOf(RUN_STREAMS[r.id as string] ?? ""), next_cursor: null, tail_cursor: "c" }])),
    ...Object.fromEntries(allRuns.map((r) => [`GET /v1/runs/${r.id}`, r])),
    ...Object.fromEntries(
      allRuns.map((r) => [
        `GET /v1/runs/${r.id}/events`,
        (() =>
          ["completed", "failed", "cancelled", "stopped_budget", "stopped_balance"].includes(String(r.status))
            ? new Response(RUN_STREAMS[r.id as string], { headers: { "content-type": "text/event-stream" } })
            : liveSse(RUN_STREAMS[r.id as string] ?? "")) as Handler,
      ]),
    ),
    ...Object.fromEntries(allRuns.map((r) => [`GET /v1/runs/${r.id}/checkpoints`, checkpointsFor(r, Number(r.current_step))])),
    "POST /v1/runs/:id/cancel": (url) => {
      const id = url.pathname.split("/")[3];
      const found = allRuns.find((r) => r.id === id) ?? RUNS.training;
      return json({ ...found, status: "cancelled" });
    },
    "POST /v1/runs/:id/resume": (url) => {
      const id = url.pathname.split("/")[3];
      const found = allRuns.find((r) => r.id === id) ?? RUNS.failed;
      return json({ ...found, status: "queued" });
    },
    "POST /v1/checkpoints/:id/promote": () => json({ ...TRAINED_ARTIFACT, version: "2026-11-30-1" }, 201),
    "GET /v1/artifacts": listed(ARTIFACTS as Wire[]),
    "GET /v1/artifacts/:id": (url) => json(ARTIFACTS.find((a) => url.pathname.endsWith(`/${encodeURIComponent(String(a.id))}`)) ?? TRAINED_ARTIFACT),
    "GET /v1/artifacts/:id/download-url": (url) => json({ url: `${location.origin}/story-download${url.pathname}`, expires_at: iso(NOW + 15 * 60_000), sha256: TRAINED_ARTIFACT.sha256, size_bytes: 84_000_000, filename: "artifact.grad.tar.gz" }),
    "GET /v1/environments": listed(ENVIRONMENTS),
    "GET /v1/environments/:id": (url) => {
      const seg = decodeURIComponent(url.pathname.split("/").pop() ?? "");
      const found = ENVIRONMENTS.find((e) => e.id === seg || `${e.name}@${e.version}` === seg) ?? ENVIRONMENTS[0];
      const include = url.searchParams.get("include_bundle_url") === "true";
      return json(include ? { ...found, bundle_url: `${location.origin}/story-download/environments/${found?.id}/bundle.tar.gz` } : found);
    },
    "GET /v1/trainers": listed(Object.values(TRAINERS)),
    ...Object.fromEntries(Object.values(TRAINERS).map((t) => [`GET /v1/trainers/${t.id}`, t])),
    [`GET /v1/trainers/${LIVE_TRAINER_ID}/ops`]: (url) => {
      const limit = Number(url.searchParams.get("limit") ?? 50);
      const from = Number(url.searchParams.get("cursor") ?? 0);
      return json({ data: LIVE_OPS.slice(from, from + limit), next_cursor: from + limit < LIVE_OPS.length ? String(from + limit) : null });
    },
    "GET /v1/trainers/:id/ops": { data: [], next_cursor: null },
    [`GET /v1/trainers/${LIVE_TRAINER_ID}/snapshots`]: {
      data: [{ trainer_id: LIVE_TRAINER_ID, seq: 128, step: 42, status: "live", created_at: iso(NOW - 3 * 60_000), last_sample_at: iso(NOW - 15_000), released_at: null }],
    },
    "GET /v1/trainers/:id/snapshots": { data: [] },
    "DELETE /v1/trainers/:id/snapshots/:seq": (url) => {
      const parts = url.pathname.split("/");
      const seq = Number(parts[parts.length - 1] ?? 1);
      return json({ trainer_id: LIVE_TRAINER_ID, seq, step: 42, status: "released", created_at: iso(NOW - 3 * 60_000), last_sample_at: iso(NOW - 15_000), released_at: iso(Date.now()) });
    },
    "POST /v1/trainers/:id/close": (url) => json({ ...(Object.values(TRAINERS).find((t) => url.pathname.includes(String(t.id))) ?? TRAINERS.ready), status: "closed", pending_ops: 0, closed_at: iso(Date.now()) }),
    "GET /v1/datasets": listed(DATASETS as Wire[]),
    "GET /v1/datasets/:name": (url) => json(DATASETS.find((d) => url.pathname.endsWith(`/${d.name}`)) ?? DATASETS[0]),
    "GET /v1/datasets/:name/records": records as Wire,
    "GET /v1/sources": { data: [SOURCE, FAILING_SOURCE], next_cursor: null },
    "GET /v1/imports": listed([IMPORT] as Wire[]),
    "GET /v1/evals": listed([RUNNING_EVAL, ENV_EVAL_PASS, ENV_EVAL_FAIL, AWAITING_EVAL, EVAL] as Wire[]),
    [`GET /v1/evals/${EVAL.id}`]: EVAL,
    [`GET /v1/evals/${RUNNING_EVAL.id}`]: RUNNING_EVAL,
    [`GET /v1/evals/${ENV_EVAL_PASS.id}`]: ENV_EVAL_PASS,
    [`GET /v1/evals/${ENV_EVAL_FAIL.id}`]: ENV_EVAL_FAIL,
    [`GET /v1/evals/${AWAITING_EVAL.id}`]: AWAITING_EVAL,
    [`GET /v1/evals/${EVAL.id}/outputs`]: { data: EVAL_OUTPUTS, next_cursor: null },
    [`GET /v1/evals/${ENV_EVAL_PASS.id}/outputs`]: { data: ENV_EVAL_OUTPUTS, next_cursor: null },
    [`GET /v1/evals/${ENV_EVAL_FAIL.id}/outputs`]: { data: ENV_EVAL_OUTPUTS, next_cursor: null },
    "GET /v1/evals/:id/outputs": { data: [], next_cursor: null },
    [`GET /v1/evals/${EVAL.id}/failures`]: {
      data: [
        {
          task_id: "rec_0042",
          model: "support-sft@2026-11-27-1",
          score: 0.25,
          passed: false,
          sample_scores: [0.25, 0.5, 0, 0.25],
          judge_model: "anthropic/claude-sonnet-5-5",
          record: {
            id: "rec_0042",
            messages: [
              { role: "user", content: "My invoice shows the wrong VAT number. Can you reissue it?" },
              { role: "assistant", content: "I can't change invoices. Please contact billing." },
            ],
          },
        },
      ],
      next_cursor: null,
    },
    "GET /v1/evals/:id/failures": { data: [], next_cursor: null },
    "GET /v1/usage": usage as Wire,
    "GET /v1/usage/summary": { ...(usageSummary as Wire), sampled_tokens: 1_240 },
    "GET /v1/base-models": {
      data: [
        { id: "qwen/qwen3-8b", hf_repo: "Qwen/Qwen3-8B", family: "llm", adapters: ["lora"], recipes: ["sft", "dpo", "grpo"], default_for: ["sft"], price_per_million_tokens_usd: 1.2, max_context_tokens: 32768, template_revision: "qwen3-2026-11", calibrated_lrs: { sft: 2e-4 }, min_gpu_memory_gb: 24 },
        { id: "qwen/qwen3-32b", hf_repo: "Qwen/Qwen3-32B", family: "llm", adapters: [], recipes: [], default_for: [], price_per_million_tokens_usd: 3.6, max_context_tokens: 32768, template_revision: "qwen3-2026-11", calibrated_lrs: {}, min_gpu_memory_gb: 80 },
      ],
    },
    "PATCH /v1/checkpoints/:id": (url) => json({ ...(checkpoints as { data: Wire[] }).data[0], id: url.pathname.split("/").pop(), expires_at: null, metadata: { updated: true } }),
    "POST /v1/trainers": () => json(trainer({ id: "trn_playground_demo", name: "playground-a", mode: "sample", status: "ready", created_at: iso(Date.now()) })),
    "GET /v1/integrations": { data: INTEGRATIONS, next_cursor: null },
    "POST /v1/integrations": () => json({ ...INTEGRATIONS[2], id: "int_3d4e5f60718293a4b5c6d7e8", name: "wandb", provider: "wandb", host: "https://api.wandb.ai", created_at: iso(Date.now()), updated_at: iso(Date.now()) }, 201),
    "PATCH /v1/integrations/:name": (url) => json({ ...(INTEGRATIONS.find((i) => i.name === url.pathname.split("/").pop()) ?? INTEGRATIONS[0]), status: "pending", updated_at: iso(Date.now()) }),
    "POST /v1/integrations/:name/test": (url) => json({ ...(INTEGRATIONS.find((i) => i.name === url.pathname.split("/")[3]) ?? INTEGRATIONS[0]), status: "active", last_error: null, last_checked_at: iso(Date.now()) }),
    "DELETE /v1/integrations/:name": () => new Response(null, { status: 204 }),
    "GET /v1/whoami": WHOAMI,
    "GET /health/ready": { status: "ready" },
    ...over,
  };
};

export const STORY_NOW = NOW;
