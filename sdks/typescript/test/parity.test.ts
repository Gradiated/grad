import { describe, expect, it } from "vitest";

import { adapters, Context, Datum, Judge, loggers, losses, optim, pooling, recipes, rollouts, Scorer, sources, splits, TrainerOpError, validators, type Grad } from "../src/index.js";
import type {
  Artifact as ArtifactData,
  ArtifactImport as ArtifactImportData,
  EvalRun,
  PlanEvalResponse, PlanRunResponse, Run, RunEventsPage, Integration, Source, UsageRecord, UsageSummary } from "../src/generated/models.js";
import { CODEC } from "../src/generated/client.js";
import { convertKeys } from "../src/transport.js";
import { FakeServer, json, makeGrad, wire } from "./helpers.js";

/** tests/fixtures/wire/sdk-parity.json: every SDK and the CLI send these requests for the same calls. */
interface Parity {
  requests: { case: string; method: string; path: string; idempotency_key: string | null; body: unknown; query?: Record<string, string> }[];
  responses: { run: unknown; eval: unknown; eval_plan: unknown; scoring: unknown; run_plan: unknown; source: unknown; integration: unknown; usage_page: { data: unknown[] }; usage_summary: unknown; run_events: { run_id: string }; artifact: unknown; artifact_import: unknown };
  expect: Record<string, unknown>;
}
const parity = wire<Parity>("sdk-parity.json");

const judge = new Judge({ name: "quality", model: "judge/m", prompt: "Is the answer correct?", weight: 1 });
const artifact = { name: "support-sft", version: "2026-11-27-1" };

const calls = (grad: Grad): Record<string, () => Promise<unknown>> => ({
  plan_sft_every_param: () =>
    grad.runs.plan({
      dataset: "support",
      name: "sft-params",
      maxCostUsd: 5,
      split: splits.bySession({ evalFraction: 0.2, seed: 7 }),
      recipe: recipes.sft({
        model: "test/tiny-qwen3",
        adapter: adapters.lora({ rank: 16, alpha: 16 }),
        mergeOnExport: true,
        lr: 0.0002,
        lrScale: 0.5,
        optimizer: optim.adamW({ betas: [0.8, 0.9], weightDecay: 0.1, gradClip: 0.5 }),
        batchSize: 4,
        epochs: 2,
        schedule: "cosine",
        warmup: 0.05,
        trainOn: "all_assistant",
        thinking: "off",
        preserveThinking: true,
        reduction: "per_token",
        select: "last",
        checkpointTtlDays: 7,
        evalEvery: 2,
      }),
    }),
  create_dpo_from_artifact: async () =>
    grad.runs.create({ dataset: "prefs", name: "dpo-continued", recipe: recipes.dpo({ model: artifact, loss: losses.dpo({ beta: 0.3 }) }) }, { idempotencyKey: "parity-run-key" }),
  plan_router_judge_rubric: () =>
    grad.runs.plan({
      dataset: "support-logs",
      name: "router-params",
      recipe: recipes.router({
        model: "test/tiny-qwen3",
        models: ["cheap/m", "strong/m"],
        rubric: judge,
        maxQualityDrop: 0.05,
        pricing: { "cheap/m": 0.001, "strong/m": 0.01 },
        fallback: "strong/m",
      }),
    }),
  plan_cartridge: () =>
    grad.runs.plan({
      dataset: "docs",
      name: "cartridge-params",
      recipe: recipes.cartridge({
        model: "test/tiny-qwen3",
        context: Context.fromText("The capital of Testland is Tinytown."),
        numTokens: 16,
        teacher: "test/tiny-qwen3-teacher",
        loss: losses.topKKLDistill({ topK: 7 }),
        maxNewTokens: 5,
      }),
    }),
  plan_embedding: () => grad.runs.plan({ dataset: "pairs", name: "embedding-params", recipe: recipes.embedding({ model: "test/tiny-bert", pool: pooling.cls(), temp: 0.1 }) }),
  plan_decision: () => grad.runs.plan({ dataset: "decisions", name: "decision", recipe: recipes.decisionModel() }),
  plan_distill: () =>
    grad.runs.plan({
      dataset: "support-prompts",
      name: "distill-params",
      recipe: recipes.distill({
        model: "test/tiny-qwen3",
        teacher: "test/tiny-qwen3-teacher",
        rollout: rollouts.onPolicy({ maxNewTokens: 64 }),
        loss: losses.topKKLDistill({ topK: 16 }),
        context: Context.fromText("Refunds take 30 days."),
      }),
    }),
  plan_distill_off_policy: () =>
    grad.runs.plan({
      dataset: "support-prompts",
      name: "distill-off",
      recipe: recipes.distill({ teacher: artifact, rollout: rollouts.offPolicy({ maxNewTokens: 128 }), loss: losses.crossEntropy() }),
    }),
  plan_reward: () =>
    grad.runs.plan({
      dataset: "sql-preferences",
      name: "sql-verifier",
      recipe: recipes.rewardModel({ model: "test/tiny-qwen3", adapter: adapters.frozenHead(), rubric: "resolved" }),
    }),
  create_eval: async () =>
    grad.evals.create(
      {
        name: "parity-eval",
        models: ["test/tiny-qwen3", artifact],
        dataset: "support",
        rubric: [judge, new Scorer("non_empty", { fn: validators.nonEmpty(), weight: 1 })],
        baseline: "test/tiny-qwen3",
        samples: 3,
        temperature: 0.7,
        maxTokens: 256,
        limit: 10,
        passThreshold: 0.5,
        datasetVersion: 1,
      },
      { idempotencyKey: "parity-eval-key" },
    ),
  score_dataset: async () =>
    grad.datasets.score("support-logs", judge, { version: 1, name: "support-logs-quality", limit: 100, idempotencyKey: "parity-score-key" }),
  filter_dataset_fields: () =>
    grad.datasets.filter("support-logs", { scores: { quality: ">=0.8" }, metadata: { env: "prod" }, createdAfter: "2026-11-01", version: 2, name: "support-good" }),
  plan_sft_checkpoint_evals_loggers: () =>
    grad.runs.plan({
      dataset: "support",
      name: "sft-tracked",
      recipe: recipes.sft({
        model: "test/tiny-qwen3",
        evals: ["gsm8k-200", { dataset: "support-holdout", rubric: new Scorer("starts_select", { fn: validators.regex("^SELECT"), weight: 1 }), limit: 50, name: "sql" }],
        loggers: [loggers.wandb({ project: "support", integration: "wandb" }), loggers.mlflow({ experiment: "sft" })],
      }),
    }),
  import_benchmark: () => grad.datasets.fromBenchmark("gsm8k", { limit: 200, name: "gsm8k-test-200", wait: false }),
  filter_dataset_ids: () => grad.datasets.filter("support-logs", { ids: ["rec_a", "rec_c"] }),
  import_artifact_hf: async () =>
    await grad.artifacts.fromHf("hf://acme/support-lora@v2", {
      base: "test/tiny-qwen3",
      name: "support-lora",
      integration: "hf",
      idempotencyKey: "parity-artifact-import-key",
    }),
  artifact_download_url: () => grad.artifacts.downloadUrl("support-sft@2026-11-27-1"),
  create_integration: () =>
    grad.integrations.create({ provider: "langfuse", name: "langfuse-prod", credentials: { publicKey: "pk-lf-1", secretKey: "sk-lf-2" } }),
  create_integration_host: () => grad.integrations.create({ provider: "mlflow", name: "mlflow-internal", host: "https://mlflow.internal" }),
  update_integration: () => grad.integrations.update("langfuse-prod", { credentials: { secretKey: "sk-lf-3" } }),
  test_integration: () => grad.integrations.test("langfuse-prod"),
  delete_integration: () => grad.integrations.delete("langfuse-old"),
  add_source: () =>
    grad.sources.create("support-prod", {
      integration: "langfuse-prod",
      schedule: "*/15 * * * *",
      idempotencyKey: "parity-source-key",
    }),
  add_source_gradiated: () =>
    grad.sources.create("support-prod", { provider: sources.gradiated({ models: ["acme/support"] }), schedule: "0 * * * *" }),
  add_source_filtered: () =>
    grad.sources.create("support-prod", {
      provider: sources.langfuse({ filters: { environment: ["production"], min_score: { helpfulness: 0.8 } } }),
      sampleRate: 0.1,
      maxRecordsPerDay: 100000,
      versionInterval: 600,
    }),
  update_source: () => grad.sources.update("src_01J9X", { filters: { tags: ["prod"] }, sampleRate: 0.5, maxRecordsPerSync: null }),
  sync_source_full: async () => grad.sources.sync("src_01J9X", { full: true }),
  list_usage: () => grad.usage.list({ limit: 10 }).pages().next(),
  list_usage_filtered: () =>
    grad.usage
      .list({ from: "2026-11-01", to: "2026-11-30", runId: { id: "run_015437ae0c01e09a573e4811" }, kind: "labeling", limit: 10 })
      .pages()
      .next(),
  usage_summary: () => grad.usage.summary({ from: "2026-11-01", to: "2026-11-30", groupBy: "model" }),
  list_run_events: () => grad.runs.events(parity.responses.run_events.run_id, { limit: 100 }).next(),
  list_runs_filtered: () => grad.runs.list({ status: ["failed", "cancelled"], search: "sft" }).pages().next(),
  list_evals_filtered: () => grad.evals.list({ status: "running", search: "nightly" }).pages().next(),
  list_imports_filtered: () => grad.imports.list({ status: "failed", dataset: "support" }).pages().next(),
  list_datasets_search: () => grad.datasets.list({ search: "support" }).pages().next(),
  list_artifacts_search: () => grad.artifacts.list({ search: "sft" }).pages().next(),
  count_runs: () => grad.runs.counts({ search: "sft" }),
});

describe("shared parity fixture (tests/fixtures/wire/sdk-parity.json)", () => {
  it("sends the fixture's request for every case", async () => {
    const server = new FakeServer();
    for (const c of parity.requests) server.on(c.method, encodeURI(c.path).replace(/@/g, "%40"), () => json({ id: "x", status: "queued" }));
    for (const list of ["/v1/usage", "/v1/runs", "/v1/evals", "/v1/imports", "/v1/datasets", "/v1/artifacts"]) {
      server.on("GET", list, () => json({ data: [], next_cursor: null }));
    }
    server.on("GET", `/v1/runs/${parity.responses.run_events.run_id}/events`, () => json({ data: [], next_cursor: null }));
    // fromBenchmark reads the dataset back.
    server.on("GET", "/v1/datasets/gsm8k-test-200", () => json({ id: "x", name: "gsm8k-test-200" }));
    const { grad } = makeGrad(server);
    const table = calls(grad);
    expect(Object.keys(table).sort()).toEqual(parity.requests.map((c) => c.case).sort());
    for (const c of parity.requests) {
      await table[c.case]?.();
      // The last request to the case's endpoint (a helper may read the result back).
      const sent = server.calls.filter((call) => call.method === c.method && decodeURIComponent(call.url.pathname) === c.path).at(-1);
      expect([sent?.method, decodeURIComponent(sent?.url.pathname ?? "")], c.case).toEqual([c.method, c.path]);
      expect(JSON.parse(sent?.body ?? "null"), c.case).toEqual(c.body);
      const key = sent?.headers.get("idempotency-key");
      if (c.method === "GET") {
        expect(Object.fromEntries(sent?.url.searchParams ?? []), c.case).toEqual(c.query);
        expect(key, c.case).toBeNull();
      } else if (c.method === "PATCH" || c.method === "DELETE") expect(key, c.case).toBeNull();
      else if (c.idempotency_key === null) expect(key, c.case).toMatch(/^[0-9a-f-]{36}$/);
      else expect(key, c.case).toBe(c.idempotency_key);
    }
  });

  it("reads typed eval reports, eval metrics and eval billing", () => {
    const decode = <T>(schema: string, body: unknown): T => convertKeys(CODEC, schema, body, "decode") as T;
    const run = decode<Run>("Run", parity.responses.run);
    const ev = decode<EvalRun>("EvalRun", parity.responses.eval);
    const plan = decode<PlanEvalResponse>("PlanEvalResponse", parity.responses.eval_plan);
    const scoring = decode<EvalRun>("EvalRun", parity.responses.scoring);
    const runPlan = decode<PlanRunResponse>("PlanRunResponse", parity.responses.run_plan);
    const source = decode<Source>("Source", parity.responses.source);
    const integration = decode<Integration>("Integration", parity.responses.integration);
    const usage = decode<UsageRecord>("UsageRecord", parity.responses.usage_page.data[0]);
    const totals = decode<UsageSummary>("UsageSummary", parity.responses.usage_summary);
    const events = decode<RunEventsPage>("RunEventsPage", parity.responses.run_events).data;
    const artifact = decode<ArtifactData>("Artifact", parity.responses.artifact);
    const artifactImport = decode<ArtifactImportData>("ArtifactImport", parity.responses.artifact_import);
    const at = <T extends RunEventsPage["data"][number]["type"]>(i: number, type: T) => {
      const event = events[i];
      if (event?.type !== type) throw new Error(`event ${i} is ${event?.type}, not ${type}`);
      return event as Extract<RunEventsPage["data"][number], { type: T }>;
    };
    expect({
      "run.eval_report.metric_name": run.evalReport?.metricName,
      "run.eval_report.selected_step": run.evalReport?.selectedStep,
      "run.eval_report.eval_loss": run.evalReport?.evalLoss,
      "run.eval_report.fallback_model": run.evalReport?.fallbackModel,
      "run.eval_report.pareto_summary.quality_drop": run.evalReport?.paretoSummary?.qualityDrop,
      "run.eval_report.pareto_summary.quality_drop_ci95": run.evalReport?.paretoSummary?.qualityDropCi95,
      "run.latest_metric.eval_metrics.routed_quality": run.latestMetric?.evalMetrics?.routed_quality,
      "eval.total_cost_usd": ev.totalCostUsd,
      "eval.summary[0].cost_per_1k_tasks_usd": ev.summary[0]?.costPer1kTasksUsd,
      "eval_plan.estimated_cost_usd": plan.estimatedCostUsd,
      "scoring.mode": scoring.mode,
      "scoring.scored_dataset_version": scoring.scoredDatasetVersion,
      "run_plan.estimated_duration_s": runPlan.estimatedDurationS,
      "run_plan.min_gpu_memory_gb": runPlan.minGpuMemoryGb,
      "run_plan.cost_breakdown.train_usd": runPlan.costBreakdown.trainUsd,
      "source.id": source.id,
      "source.provider.kind": source.provider.kind,
      "source.provider.integration": source.provider.integration,
      "source.schedule": source.schedule,
      "source.sample_rate": source.sampleRate,
      "source.max_records_per_day": source.maxRecordsPerDay,
      "source.records_today": source.recordsToday,
      "source.pending_records": source.pendingRecords,
      "source.last_sync.status": source.lastSync?.status,
      "source.last_sync.dataset_version": source.lastSync?.datasetVersion,
      "source.status": source.status,
      "source.consecutive_failures": source.consecutiveFailures,
      "source.last_error": source.lastError,
      "integration.name": integration.name,
      "integration.provider": integration.provider,
      "integration.host": integration.host,
      "integration.status": integration.status,
      "integration.used_by.count": integration.usedBy.count,
      "integration.used_by.sources[0].dataset": integration.usedBy.sources[0]?.dataset,
      "usage[0].kind": usage.kind,
      "usage[0].tokens_through": usage.tokensThrough,
      "usage[0].ref_name": usage.refName,
      "usage[0].run_id": usage.runId,
      "usage[0].cost_usd": usage.costUsd,
      "usage_summary.from": totals.from,
      "usage_summary.cost_usd": totals.costUsd,
      "usage_summary.tokens": totals.tokens,
      "usage_summary.by_kind[0].kind": totals.byKind[0]?.kind,
      "usage_summary.top_runs[0].name": totals.topRuns[0]?.name,
      "usage_summary.top_evals[0].kind": totals.topEvals[0]?.kind,
      "usage_summary.groups[1].key": totals.groups[1]?.key,
      "usage_summary.groups[1].tokens": totals.groups[1]?.tokens,
      "artifact.provenance.source": artifact.provenance.source,
      "artifact.provenance.uploader": artifact.provenance.uploader,
      "artifact_import.status": artifactImport.status,
      "artifact_import.error_code": artifactImport.errorCode,
      "run.phase": run.phase,
      "run.last_interruption.reason": run.lastInterruption?.reason,
      "run.last_interruption.resume_step": run.lastInterruption?.resumeStep,
      "run_events.data[2].phase": at(2, "phase").phase,
      "run_events.data[2].workers_online": at(2, "phase").workersOnline,
      "run_events.data[0].queue_position": at(0, "phase").queuePosition,
      "run_events.data[2].message": at(2, "phase").message,
      "run.min_gpu_memory_gb": run.minGpuMemoryGb,
      "run_events.data[4].gpu.name": at(4, "phase").gpu?.name,
      "run_events.data[7].metric.step": at(7, "metric").metric?.step,
      "run_events.data[11].checkpoint_id": at(11, "checkpoint").checkpointId,
      "run_events.data[12].event": at(12, "attempt").event,
      "run_events.data[12].reason": at(12, "attempt").reason,
      "run_events.data[14].resume_step": at(14, "attempt").resumeStep,
      "run_events.data[24].status": at(24, "completed").status,
      "run_events.data[24].run.last_interruption.reason": at(24, "completed").run.lastInterruption?.reason,
    }).toEqual(parity.expect);
  });
});

/** tests/fixtures/wire/trainer-parity.json: every SDK sends these trainer requests and decodes these results alike. */
interface TrainerParity {
  trainer: { id: string };
  requests: { case: string; method: string; path: string; idempotency_key: string | null; body: unknown; query?: Record<string, string> }[];
  session: { case: string; path: string; body: unknown }[];
  ops: Record<string, Record<string, unknown>>;
  expect: Record<string, unknown>;
}
const trainerParity = wire<TrainerParity>("trainer-parity.json");
const chat = [
  { role: "user" as const, content: "What is 2 plus 2?" },
  { role: "assistant" as const, content: "It is 4." },
];

describe("shared trainer parity fixture (tests/fixtures/wire/trainer-parity.json)", () => {
  const T = `/v1/trainers/${trainerParity.trainer.id}`;

  it("sends the fixture's create, resume, list and close requests", async () => {
    const server = new FakeServer();
    server.on("POST", "/v1/trainers", () => json(trainerParity.trainer, 202));
    server.on("GET", "/v1/trainers", () => json({ data: [], next_cursor: null }));
    server.on("POST", `${T}/close`, () => json(trainerParity.trainer));
    const { grad } = makeGrad(server);
    const table: Record<string, () => Promise<unknown>> = {
      create: () =>
        grad.trainers.create(
          { model: "test/tiny-qwen3", maxCostUsd: 5, adapter: adapters.lora({ rank: 8, alpha: 16 }), idleTimeoutS: 120, autosaveEvery: 10, name: "parity-trainer" },
          { idempotencyKey: "parity-trainer-key" },
        ),
      create_from_artifact: () => grad.trainers.create({ model: { name: "support-sft", version: "2026-11-27-1" }, maxCostUsd: 2 }),
      resume: () => grad.trainers.resume("ckpt_0123456789abcdef01234567", { maxCostUsd: 3, name: "resumed" }),
      list: () => grad.trainers.list({ search: "parity", limit: 10 }).pages().next(),
      close_abort: () => grad.trainers.close(trainerParity.trainer.id, { abort: true }),
    };
    expect(Object.keys(table).sort()).toEqual(trainerParity.requests.map((c) => c.case).sort());
    for (const c of trainerParity.requests) {
      const before = server.calls.length;
      await table[c.case]?.();
      const sent = server.calls.slice(before).find((call) => call.method === c.method && call.url.pathname === c.path);
      expect(sent, c.case).toBeDefined();
      expect(sent?.body === undefined ? null : JSON.parse(sent.body), c.case).toEqual(c.body);
      const key = sent?.headers.get("idempotency-key");
      if (c.method === "GET") {
        expect(Object.fromEntries(sent?.url.searchParams ?? []), c.case).toEqual(c.query);
      } else if (c.idempotency_key !== null) expect(key, c.case).toBe(c.idempotency_key);
    }
  });

  it("sends the fixture's session, in seq order", async () => {
    const server = new FakeServer();
    server.on("POST", "/v1/trainers", () => json(trainerParity.trainer, 202));
    server.on("POST", `${T}/close`, () => json({ ...trainerParity.trainer, status: "closed" }));
    server.on("GET", `${T}/ops`, () => json({ data: [], next_cursor: null }));
    for (const type of ["forward_backward", "forward", "optim_step", "sample", "save_state", "export", "render"]) {
      server.on("POST", `${T}/${type}`, (call) => json({ ...trainerParity.ops.forward_backward, status: "queued", seq: (JSON.parse(call.body ?? "{}") as { seq: number }).seq }, 202));
    }
    const { grad } = makeGrad(server, { sleep: () => new Promise((r) => setTimeout(r, 1)) });
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const sample = { tokens: new Int32Array([7, 8, 9]) };
    const session: Record<string, () => unknown> = {
      forward_backward_tokens: () => trainer.forwardBackward([{ tokens: [5, 6, 7], weights: [0, 1, 0.5] }], losses.crossEntropy({ scale: 0.5 })),
      forward_backward_linear: () => trainer.forwardBackward([{ tokens: new Int32Array([5, 6, 7]), coefficients: new Float32Array([0, -0.5, 2.25]) }], losses.linear()),
      forward_backward_messages: () => trainer.forwardBackward([{ messages: chat, trainOn: "all_assistant", thinking: "off" }]),
      forward_base: () => trainer.forward([{ tokens: [5, 6, 7] }], { weights: "base" }),
      optim_step: () => trainer.optimStep(optim.adamW({ lr: 0.0001, betas: [0.9, 0.99], weightDecay: 0.01, gradClip: 0.5 })),
      optim_step_defaults: () => trainer.optimStep(optim.adamW({ lr: 0.0005 })),
      sample: () =>
        trainer.sample([[5, 6], { messages: chat.slice(0, 1) }], { numSamples: 2, maxTokens: 8, temperature: 0.7, topP: 0.9, stop: ["\n", 151645], seed: 3 }),
      sample_defaults: () => trainer.sample([{ tokens: [5, 6] }], { maxTokens: 4 }),
      save_state: () => trainer.saveState({ name: "step-1" }),
      export: () => trainer.export(),
      render: () => trainer.render([{ messages: chat, trainOn: "last" }]),
      forward_backward_from_sample: () => trainer.forwardBackward([Datum.fromSample([5, 6], sample)]),
      optim_step_no_clip: () => trainer.optimStep(optim.adamW({ lr: 0.0005, gradClip: 0 })),
      sample_no_stop: () => trainer.sample([{ tokens: [5, 6] }], { maxTokens: 4, stop: [] }),
      close: () => trainer.close(),
    };
    expect(Object.keys(session)).toEqual(trainerParity.session.map((c) => c.case));
    for (const c of trainerParity.session) {
      const out = session[c.case]?.();
      if (out instanceof Promise) await out; // close(); an OpFuture is awaitable, but awaiting one waits for its result
    }
    const sent = server.calls.filter((call) => call.method === "POST" && call.url.pathname.startsWith(`${T}/`));
    expect(sent.map((call) => [call.url.pathname, JSON.parse(call.body ?? "null")])).toEqual(trainerParity.session.map((c) => [c.path, c.body]));
  });

  it("decodes the fixture's op results", async () => {
    const server = new FakeServer();
    server.on("POST", "/v1/trainers", () => json(trainerParity.trainer, 202));
    const ops = trainerParity.ops;
    const posts: Record<string, Record<string, unknown> | undefined> = {
      forward_backward: ops.forward_backward, forward: ops.forward, optim_step: ops.optim_step, sample: ops.sample,
      save_state: ops.save_state, export: ops.export, render: ops.render,
    };
    for (const [type, op] of Object.entries(posts)) server.on("POST", `${T}/${type}`, () => json(op, 202));
    const { grad } = makeGrad(server);
    const trainer = await grad.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const fb = await trainer.forwardBackward([{ tokens: [1] }]).result();
    const fwd = await trainer.forward([{ tokens: [1] }]).result();
    const step = await trainer.optimStep(optim.adamW({ lr: 1e-4 })).result();
    const smp = await trainer.sample([[1]], { maxTokens: 1 }).result();
    const save = await trainer.saveState().result();
    const exp = await trainer.export().result();
    const ren = await trainer.render([{ messages: chat }]).result();
    server.on("POST", `${T}/forward_backward`, () => json(ops.failed, 202));
    const failed = (await trainer.forwardBackward([{ tokens: [1] }]).result().catch((e: unknown) => e)) as TrainerOpError;
    server.on("POST", `${T}/forward`, () => json(ops.expired, 202));
    const expired = (await trainer.forward([{ tokens: [1] }]).result().catch((e: unknown) => e)) as TrainerOpError;
    const s0 = smp.results[0];
    expect({
      "forward_backward.loss": fb.loss,
      "forward_backward.loss_sum": fb.lossSum,
      "forward_backward.weight_sum": fb.weightSum,
      "forward_backward.metrics.trained_tokens": fb.metrics.trainedTokens,
      "forward_backward.metrics.token_accuracy": fb.metrics.tokenAccuracy,
      "forward.logprobs[0]": [...(fwd.logprobs[0] ?? [])],
      "forward.loss": fwd.loss,
      "optim_step.step": step.step,
      "optim_step.grad_norm": step.gradNorm,
      "optim_step.skipped": step.skipped,
      "sample.results[0].prompt_tokens": [...(s0?.promptTokens ?? [])],
      "sample.results[0].samples[0].tokens": [...(s0?.samples[0]?.tokens ?? [])],
      "sample.results[0].samples[0].logprobs": [...(s0?.samples[0]?.logprobs ?? [])],
      "sample.results[0].samples[0].text": s0?.samples[0]?.text,
      "sample.results[0].samples[0].finish_reason": s0?.samples[0]?.finishReason,
      "save_state.checkpoint.id": save.checkpoint.id,
      "save_state.checkpoint.step": save.checkpoint.step,
      "export.artifact.name": exp.artifact.name,
      "export.artifact.version": exp.artifact.version,
      "render.data[0].tokens": [...(ren.data[0]?.tokens ?? [])],
      "render.data[0].weights": [...(ren.data[0]?.weights ?? [])],
      "render.data[0].truncated": ren.data[0]?.truncated,
      "failed.code": failed.code,
      "failed.checkpoint_id": failed.details.checkpoint_id,
      "expired.code": expired.code,
    }).toEqual(trainerParity.expect);
  });
});
