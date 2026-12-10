import { afterEach, describe, expect, it } from "vitest";

import { createModelCatalog } from "../src/catalog.js";
import { parseServerEnvironment } from "../src/environment.js";
import {
  makeTestApp,
  TINY_MODELS_JSON,
  WORKSPACE_A,
  type TestApp,
} from "./fixtures/app.js";
import { qaRecords, seedArtifact, seedDataset } from "./fixtures/evals.js";
import {
  createSftRun,
  FakeWorker,
  type ClaimedJob,
} from "./fixtures/worker.js";

const tensor = (values: number[], dtype: "int32" | "float32") => ({
  dtype,
  b64: Buffer.from(
    (dtype === "int32" ? new Int32Array(values) : new Float32Array(values))
      .buffer,
  ).toString("base64"),
});

const rlDatum = (n: number) => ({
  tokens: tensor(
    Array.from({ length: n }, (_, i) => i + 1),
    "int32",
  ),
  weights: tensor(
    Array.from({ length: n }, (_, i) => (i === 0 ? 0 : 1)),
    "float32",
  ),
  sampling_logprobs: tensor(
    Array.from({ length: n }, (_, i) => (i === 0 ? 0 : -1.2)),
    "float32",
  ),
  advantages: tensor(
    Array.from({ length: n }, (_, i) => (i === 0 ? 0 : 0.5)),
    "float32",
  ),
});

describe("Phase 9 Wave 1B wire features", () => {
  let t: TestApp | null = null;

  afterEach(async () => {
    if (t) {
      await t.close();
      t = null;
    }
  });

  it("accepts stable_reinforce loss and surfaces entropy + clip_fraction metrics", async () => {
    t = await makeTestApp({ settings: { maxAttempts: 3 } });
    const worker = new FakeWorker(t);

    const created = await t.json<{ id: string; mode: string }>("/v1/trainers", {
      method: "POST",
      body: { model: "test/tiny-qwen3", max_cost_usd: 1 },
    });
    expect(created.status).toBe(202);
    expect(created.body.mode).toBe("train");

    const op = await t.json<{ id: string; seq: number }>(
      `/v1/trainers/${created.body.id}/forward_backward`,
      {
        method: "POST",
        body: {
          seq: 1,
          data: [rlDatum(4)],
          loss: {
            type: "stable_reinforce",
            clip_low: 0.2,
            clip_high: 0.28,
            kl_coef: 0.05,
          },
          temperature: 1.0,
        },
      },
    );
    expect(op.status).toBe(202);

    const job = (await worker.claim({ kinds: ["trainer"] })) as ClaimedJob;
    await worker.call(`/v1/trainer-jobs/${job.id}/ready`, {
      ...worker.ref(job),
      tokenizer_repo: null,
      tokenizer_revision: null,
      template_revision: "qwen3@3",
      stop_token_ids: [151645],
    });
    await worker.call(`/v1/trainer-jobs/${job.id}/ops/next`, {
      ...worker.ref(job),
      after_seq: 0,
      wait_s: 0,
    });
    await worker.call(`/v1/trainer-jobs/${job.id}/ops/1/result`, {
      ...worker.ref(job),
      status: "done",
      tokens: 4,
      step: 0,
      result: {
        loss: -0.5,
        loss_sum: -1.5,
        weight_sum: 3,
        metrics: {
          tokens: 4,
          trained_tokens: 3,
          token_accuracy: 0.75,
          kl_sample_train: 0.01,
          kl_sample_train_v2: 0.001,
          sample_train_max_diff: 0.02,
          entropy: 1.2,
          ratio_mean: 1.01,
          ratio_max: 1.05,
          clip_fraction: 0.1,
        },
      },
    });

    const fetched = await t.json<{
      result: { metrics: { entropy: number; clip_fraction: number } };
    }>(`/v1/trainers/${created.body.id}/ops/${op.body.id}`);
    expect(fetched.body.result.metrics.entropy).toBe(1.2);
    expect(fetched.body.result.metrics.clip_fraction).toBe(0.1);
  });

  it("supports mode=sample trainers including eval-only models, rejects training ops with 422 sample_only_trainer, and parks without a checkpoint", async () => {
    t = await makeTestApp({
      settings: { maxAttempts: 3 },
      catalog: createModelCatalog(
        JSON.stringify([
          ...JSON.parse(TINY_MODELS_JSON),
          {
            id: "test/eval-only-32b",
            hf_repo: null,
            family: "llm",
            adapters: ["lora"],
            price_per_million_tokens_usd: 1.2,
            max_context_tokens: 32_768,
            template_revision: "qwen3@3",
            calibrated_lrs: {},
            min_gpu_memory_gb: 96,
          },
        ]),
      ),
    });
    const worker = new FakeWorker(t);

    // Eval-only model fails in train mode, succeeds in sample mode
    const trainEvalOnly = await t.json<{ code: string }>("/v1/trainers", {
      method: "POST",
      body: { model: "test/eval-only-32b", max_cost_usd: 1, mode: "train" },
    });
    expect([trainEvalOnly.status, trainEvalOnly.body.code]).toEqual([
      422,
      "unknown_model",
    ]);

    const sampler32b = await t.json<{ id: string; mode: string; name: string }>(
      "/v1/trainers",
      {
        method: "POST",
        body: { model: "test/eval-only-32b", max_cost_usd: 1, mode: "sample" },
      },
    );
    expect(sampler32b.status).toBe(202);
    expect(sampler32b.body.mode).toBe("sample");
    expect(sampler32b.body.name).toBe("eval-only-32b-sampler");
    await t.json(`/v1/trainers/${sampler32b.body.id}/close`, {
      method: "POST",
      body: { abort: true },
    });

    // Sample-only trainer on tiny model
    const created = await t.json<{ id: string; mode: string }>("/v1/trainers", {
      method: "POST",
      body: { model: "test/tiny-qwen3", max_cost_usd: 5, mode: "sample" },
    });
    expect(created.status).toBe(202);
    const tid = created.body.id;

    // Training/mutation ops rejected with 422 sample_only_trainer
    const rejectedCases: Array<[string, Record<string, unknown>]> = [
      [
        "forward_backward",
        {
          seq: 1,
          data: [rlDatum(4)],
          loss: { type: "cross_entropy" },
        },
      ],
      ["optim_step", { seq: 1, lr: 1e-4 }],
      ["save_state", { seq: 1 }],
      ["export", { seq: 1 }],
    ];
    for (const [opType, body] of rejectedCases) {
      const res = await t.json<{ code: string }>(
        `/v1/trainers/${tid}/${opType}`,
        {
          method: "POST",
          body,
        },
      );
      expect([res.status, res.body.code], opType).toEqual([
        422,
        "sample_only_trainer",
      ]);
    }

    // Allowed ops: snapshot, sample, forward, render + sample-lane snapshot sample
    const snap = await t.json<{ id: string }>(`/v1/trainers/${tid}/snapshot`, {
      method: "POST",
      body: { seq: 1 },
    });
    expect(snap.status).toBe(202);

    const sampleOp = await t.json<{ id: string }>(
      `/v1/trainers/${tid}/sample`,
      {
        method: "POST",
        body: {
          seq: 2,
          prompts: [{ tokens: tensor([1, 2, 3], "int32") }],
          max_tokens: 4,
        },
      },
    );
    expect(sampleOp.status).toBe(202);

    const job = (await worker.claim({
      kinds: ["trainer"],
      gpu_memory_gb: 24,
    })) as ClaimedJob & { trainer: { mode: string } };
    expect(job.id).toBe(tid);
    expect(job.trainer.mode).toBe("sample");

    // Run snapshot and sample ops, reporting prompt_tokens & sampled_tokens
    await worker.call(`/v1/trainer-jobs/${tid}/ready`, {
      ...worker.ref(job),
      tokenizer_repo: null,
      tokenizer_revision: null,
      template_revision: "qwen3@3",
      stop_token_ids: [151645],
    });
    await worker.call(`/v1/trainer-jobs/${tid}/ops/next`, {
      ...worker.ref(job),
      after_seq: 0,
      wait_s: 0,
    });
    await worker.call(`/v1/trainer-jobs/${tid}/ops/1/result`, {
      ...worker.ref(job),
      status: "done",
      tokens: 0,
      step: 0,
      result: { snapshot: { seq: 1, step: 0 } },
    });
    await worker.call(`/v1/trainer-jobs/${tid}/ops/next`, {
      ...worker.ref(job),
      after_seq: 1,
      wait_s: 0,
    });
    await worker.call(`/v1/trainer-jobs/${tid}/ops/2/result`, {
      ...worker.ref(job),
      status: "done",
      tokens: 7,
      prompt_tokens: 3,
      sampled_tokens: 4,
      step: 0,
      result: {
        results: [
          {
            prompt_tokens: tensor([1, 2, 3], "int32"),
            reset: false,
            samples: [],
          },
        ],
      },
    });

    // Sample-lane op also records prompt_tokens and sampled_tokens
    const laneSample = await t.json<{ id: string }>(
      `/v1/trainers/${tid}/snapshots/1/sample`,
      {
        method: "POST",
        body: {
          request_key: "rk-1",
          prompts: [{ tokens: tensor([1, 2, 3, 4, 5], "int32") }],
          max_tokens: 6,
        },
      },
    );
    expect(laneSample.status).toBe(202);
    await worker.call(`/v1/trainer-jobs/${tid}/samples/claim`, {
      ...worker.ref(job),
      max_tokens: 1000,
      gather_ms: 0,
    });
    await worker.call(
      `/v1/trainer-jobs/${tid}/samples/${laneSample.body.id}/result`,
      {
        ...worker.ref(job),
        status: "done",
        tokens: 11,
        prompt_tokens: 5,
        sampled_tokens: 6,
        result: { results: [] },
      },
    );

    // Verify usage accounting on op, trainer, GET /v1/usage, and GET /v1/usage/summary
    const opDetail = await t.json<{
      usage: {
        tokens: number;
        prompt_tokens?: number;
        sampled_tokens?: number;
      };
    }>(`/v1/trainers/${tid}/ops/${sampleOp.body.id}`);
    expect(opDetail.body.usage).toMatchObject({
      tokens: 7,
      prompt_tokens: 3,
      sampled_tokens: 4,
    });

    const trainerDetail = await t.json<{
      usage: {
        tokens: number;
        prompt_tokens?: number;
        sampled_tokens?: number;
      };
    }>(`/v1/trainers/${tid}`);
    expect(trainerDetail.body.usage).toMatchObject({
      tokens: 18,
      prompt_tokens: 8,
      sampled_tokens: 10,
    });

    const usageList = await t.json<{
      data: Array<{
        tokens: number;
        prompt_tokens?: number;
        sampled_tokens?: number;
      }>;
    }>("/v1/usage?kind=trainer");
    expect(usageList.body.data).toHaveLength(2);
    expect(usageList.body.data[0]).toMatchObject({
      tokens: 11,
      prompt_tokens: 5,
      sampled_tokens: 6,
    });
    expect(usageList.body.data[1]).toMatchObject({
      tokens: 7,
      prompt_tokens: 3,
      sampled_tokens: 4,
    });

    const usageSummary = await t.json<{
      tokens: number;
      sampled_tokens: number;
    }>("/v1/usage/summary");
    expect(usageSummary.body.tokens).toBe(18);
    expect(usageSummary.body.sampled_tokens).toBe(10);

    // Sample-only trainer parks cleanly with checkpoint_id: null
    const park = await worker.call(`/v1/trainer-jobs/${tid}/park`, {
      ...worker.ref(job),
      checkpoint_id: null,
      draining: false,
    });
    expect(park.status).toBe(200);
    expect(park.body).toEqual({ parked: true });
    const parked = await t.json<{ status: string }>(`/v1/trainers/${tid}`);
    expect(parked.body.status).toBe("parked");

    // Resuming a parked sample-only trainer preserves applied_seq so seq=3 runs instead of deadlocking at seq=1
    const sampleOp3 = await t.json<{ id: string }>(
      `/v1/trainers/${tid}/sample`,
      {
        method: "POST",
        body: {
          seq: 3,
          prompts: [{ tokens: tensor([1, 2], "int32") }],
          max_tokens: 2,
        },
      },
    );
    expect(sampleOp3.status).toBe(202);

    const resumedJob = (await worker.claim({
      kinds: ["trainer"],
      gpu_memory_gb: 24,
    })) as ClaimedJob & { trainer: { mode: string; applied_seq: number } };
    expect(resumedJob.id).toBe(tid);
    expect(resumedJob.trainer.mode).toBe("sample");
    expect(resumedJob.trainer.applied_seq).toBe(2);

    await worker.call(`/v1/trainer-jobs/${tid}/ready`, {
      ...worker.ref(resumedJob),
      tokenizer_repo: null,
      tokenizer_revision: null,
      template_revision: "qwen3@3",
      stop_token_ids: [151645],
    });
    const nextAfterResume = await worker.call(
      `/v1/trainer-jobs/${tid}/ops/next`,
      {
        ...worker.ref(resumedJob),
        after_seq: resumedJob.trainer.applied_seq,
        wait_s: 0,
      },
    );
    expect(
      (nextAfterResume.body as { op: { seq: number } | null }).op?.seq,
    ).toBe(3);
  });

  it("updates checkpoint TTL and metadata via PATCH /v1/checkpoints/{id} and returns 404/410 appropriately", async () => {
    t = await makeTestApp({
      settings: {
        maxAttempts: 3,
        consoleUrl: "https://console.example.com/",
      },
    });
    const worker = new FakeWorker(t);

    // Missing checkpoint -> 404
    const missing = await t.json<{ code: string }>(
      "/v1/checkpoints/ckpt_missing",
      {
        method: "PATCH",
        body: { ttl_s: 3600 },
      },
    );
    expect(missing.status).toBe(404);

    // Empty body -> 422
    const emptyBody = await t.json<{ code: string }>(
      "/v1/checkpoints/ckpt_missing",
      {
        method: "PATCH",
        body: {},
      },
    );
    expect(emptyBody.status).toBe(422);

    // Create a trainer and register a state checkpoint with short TTL
    const tr = await t.json<{ id: string; console_url?: string | null }>(
      "/v1/trainers",
      {
        method: "POST",
        body: { model: "test/tiny-qwen3", max_cost_usd: 1 },
      },
    );
    expect(tr.body.console_url).toBe(
      `https://console.example.com/trainers/${tr.body.id}`,
    );

    const job = (await worker.claim({ kinds: ["trainer"] })) as ClaimedJob;
    const uploadId = await worker.upload(job, "checkpoint", "state-blob");
    const saved = await worker.call(`/v1/trainer-jobs/${job.id}/states`, {
      ...worker.ref(job),
      seq: 0,
      step: 5,
      upload_id: uploadId,
      reason: "save_state",
      ttl_s: 600,
      metadata: { stage: "initial" },
    });
    expect(saved.status).toBe(200);
    const ckptId = (saved.body as { checkpoint_id: string }).checkpoint_id;

    // PATCH metadata + make permanent (ttl_s: null)
    const patched = await t.json<{
      id: string;
      expires_at: string | null;
      metadata: Record<string, unknown>;
      console_url?: string | null;
    }>(`/v1/checkpoints/${ckptId}`, {
      method: "PATCH",
      body: {
        ttl_s: null,
        metadata: { stage: "promoted", model: "attempted-clobber" },
      },
    });
    expect(patched.status).toBe(200);
    expect(patched.body.expires_at).toBeNull();
    expect(patched.body.metadata).toEqual({
      stage: "promoted",
      model: "attempted-clobber",
    });
    expect(patched.body.console_url).toBe(
      `https://console.example.com/artifacts?checkpoint=${ckptId}`,
    );

    // Internal model/adapter preserved so from_checkpoint still resumes on test/tiny-qwen3!
    const resumed = await t.json<{ id: string; model: string }>(
      "/v1/trainers",
      {
        method: "POST",
        body: { from_checkpoint: ckptId, max_cost_usd: 1 },
      },
    );
    expect(resumed.status).toBe(202);
    expect(resumed.body.model).toBe("test/tiny-qwen3");

    // PATCH to a 600s TTL, then advance clock past expiry -> 410 checkpoint_expired
    const shortened = await t.json<{ expires_at: string | null }>(
      `/v1/checkpoints/${ckptId}`,
      {
        method: "PATCH",
        body: { ttl_s: 600 },
      },
    );
    expect(shortened.status).toBe(200);
    expect(shortened.body.expires_at).not.toBeNull();

    t.clock.advance(700_000);
    const expiredPatch = await t.json<{ code: string }>(
      `/v1/checkpoints/${ckptId}`,
      {
        method: "PATCH",
        body: { ttl_s: null },
      },
    );
    expect([expiredPatch.status, expiredPatch.body.code]).toEqual([
      410,
      "checkpoint_expired",
    ]);

    // Oversized metadata (>16 KiB) -> 422
    const oversized = await t.json<{ code: string }>(
      `/v1/checkpoints/${ckptId}`,
      {
        method: "PATCH",
        body: { metadata: { big: "x".repeat(17 * 1024) } },
      },
    );
    expect(oversized.status).toBe(422);

    // Cross-workspace isolation -> 404 (not leaked)
    const keyB = await t.mintKey("ws_b", ["artifacts:write", "runs:read"]);
    const otherWs = await t.json<{ code: string }>(
      `/v1/checkpoints/${ckptId}`,
      {
        method: "PATCH",
        token: keyB,
        body: { ttl_s: 3600 },
      },
    );
    expect(otherWs.status).toBe(404);
    expect(
      (await t.json(`/v1/checkpoints/${ckptId}`, { token: keyB })).status,
    ).toBe(404);

    // GET /v1/checkpoints/{id} returns 410 on an expired checkpoint and 404 for unknown
    const expiredGet = await t.json<{ code: string }>(
      `/v1/checkpoints/${ckptId}`,
    );
    expect([expiredGet.status, expiredGet.body.code]).toEqual([
      410,
      "checkpoint_expired",
    ]);
    expect((await t.json("/v1/checkpoints/ckpt_missing")).status).toBe(404);

    // Run checkpoint PATCH preserves internal metric_name / metric_mode against user clobber
    await seedDataset(t, "ds-run-ckpt", qaRecords(2));
    await createSftRun(t, { name: "run-ckpt-patch" });
    const runJob = (await worker.claim({ kinds: ["train"] })) as ClaimedJob;
    const runCkptUpload = await worker.upload(
      runJob,
      "checkpoint",
      "run-ckpt-blob",
    );
    const reg = await worker.call(`/v1/trainer-jobs/${runJob.id}/checkpoints`, {
      ...worker.ref(runJob),
      step: 10,
      eval_score: 0.42,
      format: "peft_lora",
      upload_id: runCkptUpload,
      metadata: { metric_name: "eval_loss", metric_mode: "min" },
    });
    expect(reg.status).toBe(201);
    const runCkptId = (reg.body as { id: string }).id;

    const fetchedRunCkpt = await t.json<{ id: string; step: number }>(
      `/v1/checkpoints/${runCkptId}`,
    );
    expect(fetchedRunCkpt.status).toBe(200);
    expect(fetchedRunCkpt.body).toMatchObject({ id: runCkptId, step: 10 });

    const patchedRunCkpt = await t.json<{
      metadata: Record<string, unknown>;
    }>(`/v1/checkpoints/${runCkptId}`, {
      method: "PATCH",
      body: {
        metadata: {
          metric_name: "hacked",
          metric_mode: "max",
          note: "reviewed",
        },
      },
    });
    expect(patchedRunCkpt.status).toBe(200);
    expect(patchedRunCkpt.body.metadata).toEqual({
      metric_name: "eval_loss",
      metric_mode: "min",
      note: "reviewed",
    });
  });

  it("populates console_url on runs, evals, datasets, artifacts and whoami when configured and validates GRAD_CONSOLE_URL", async () => {
    t = await makeTestApp({
      inferenceConfigured: true,
      settings: {
        maxAttempts: 3,
        consoleUrl: "https://console.gradiated.com///",
      },
    });
    const app = t;
    await seedDataset(app, "ds-console", qaRecords(2));
    const run = await createSftRun(app, { name: "console-run" });
    const fetchedRun = await app.json<{ console_url?: string | null }>(
      `/v1/runs/${run.id}`,
    );
    expect(fetchedRun.body.console_url).toBe(
      `https://console.gradiated.com/runs/${run.id}`,
    );

    const ev = await app.json<{ id: string; console_url?: string | null }>(
      "/v1/evals",
      {
        body: {
          name: "console-eval",
          models: ["qwen/qwen3.5-9b"],
          dataset: "ds-console",
        },
      },
    );
    expect(ev.status).toBe(202);
    expect(ev.body.console_url).toBe(
      `https://console.gradiated.com/evals/${ev.body.id}`,
    );

    const dataset = await app.json<{ console_url?: string | null }>(
      "/v1/datasets/ds-console",
    );
    expect(dataset.body.console_url).toBe(
      "https://console.gradiated.com/datasets/ds-console",
    );
    const datasets = await app.json<{
      data: { name: string; console_url?: string | null }[];
    }>("/v1/datasets");
    expect(
      datasets.body.data.find((d) => d.name === "ds-console")?.console_url,
    ).toBe("https://console.gradiated.com/datasets/ds-console");

    const released = await seedArtifact(app, "console-art");
    const artifact = await app.json<{
      id: string;
      console_url?: string | null;
    }>("/v1/artifacts/console-art%40latest");
    expect(artifact.body.id).toBe(released.id);
    expect(artifact.body.console_url).toBe(
      `https://console.gradiated.com/artifacts/${encodeURIComponent(released.id)}`,
    );
    const artifacts = await app.json<{
      data: { id: string; console_url?: string | null }[];
    }>("/v1/artifacts");
    expect(
      artifacts.body.data.find((a) => a.id === released.id)?.console_url,
    ).toBe(artifact.body.console_url);

    const whoami = await app.json<{ console_url?: string | null }>(
      "/v1/whoami",
    );
    expect(whoami.body.console_url).toBe("https://console.gradiated.com/runs");

    // Env parser trims trailing slashes and rejects non-http(s) URLs
    const parsed = parseServerEnvironment({
      DATABASE_URL: "postgres://localhost/grad",
      S3_BUCKET: "grad-test",
      AUTH_MODE: "none",
      GRAD_CONSOLE_URL: "https://console.gradiated.com///",
    });
    expect(parsed.consoleUrl).toBe("https://console.gradiated.com");

    for (const badUrl of [
      "ftp://bad.example.com",
      "https://console.example.com?foo=bar",
      "https://console.example.com#section",
      "https://user:pass@console.example.com",
    ]) {
      expect(
        () =>
          parseServerEnvironment({
            DATABASE_URL: "postgres://localhost/grad",
            S3_BUCKET: "grad-test",
            AUTH_MODE: "none",
            GRAD_CONSOLE_URL: badUrl,
          }),
        badUrl,
      ).toThrow(/GRAD_CONSOLE_URL/);
    }

    // Verify usage query works for WORKSPACE_A without breaking anything
    const sum = await app.json<{ sampled_tokens: number }>("/v1/usage/summary");
    expect(sum.body.sampled_tokens).toBe(0);
    expect(WORKSPACE_A).toBeTruthy();
  });
});
