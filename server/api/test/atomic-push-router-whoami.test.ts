import { gzipSync } from "node:zlib";

import { afterEach, describe, expect, it } from "vitest";

import { createLocalNoneAuth } from "../src/adapters.js";
import { stagingKey } from "../src/services/uploads.js";
import {
  makeTestApp,
  TRAINER_KEY,
  WORKSPACE_A,
  type TestApp,
} from "./fixtures/app.js";
import { sftRecords, sha256Hex } from "./fixtures/worker.js";

const stageUpload = async (
  t: TestApp,
  payload: Buffer,
  filename = "records.jsonl.gz",
): Promise<{ uploadId: string; key: string }> => {
  const sha = sha256Hex(payload);
  const ticketRes = await t.json<{
    upload_id: string;
    url: string;
    headers: Record<string, string>;
  }>("/v1/uploads", {
    body: {
      purpose: "dataset_import",
      filename,
      size_bytes: payload.byteLength,
      sha256: sha,
    },
  });
  expect(ticketRes.status).toBe(201);
  const key = stagingKey(WORKSPACE_A, sha);
  await t.deps.storage.put(key, payload);

  return { uploadId: ticketRes.body.upload_id, key };
};

describe("atomic staged dataset push via upload_id", () => {
  let t: TestApp | undefined;

  afterEach(async () => {
    await t?.close();
    t = undefined;
  });

  it("validates mutual exclusivity of records and upload_id", async () => {
    t = await makeTestApp();
    const sha = sha256Hex("x");

    const neither = await t.json("/v1/datasets/ds-val/records", {
      body: { metadata: { a: 1 } },
    });
    expect(neither.status).toBe(422);

    const both = await t.json("/v1/datasets/ds-val/records", {
      body: { records: sftRecords(1), upload_id: sha },
    });
    expect(both.status).toBe(422);

    const formatWithInline = await t.json("/v1/datasets/ds-val/records", {
      body: { records: sftRecords(1), format: "jsonl" },
    });
    expect(formatWithInline.status).toBe(422);
  });

  it("commits gzipped JSONL atomically as v1, cleans up staging, and supports idempotent replay", async () => {
    t = await makeTestApp();
    const rows = sftRecords(12, "atomic");
    const jsonl = `${rows.map((r) => JSON.stringify(r)).join("\n")}\n`;
    const gz = gzipSync(Buffer.from(jsonl, "utf8"));
    const { uploadId, key } = await stageUpload(t, gz, "atomic.jsonl.gz");

    const res = await t.json("/v1/datasets/atomic-ds/records", {
      body: {
        upload_id: uploadId,
        format: "jsonl.gz",
        metadata: { source: "staged" },
      },
      headers: { "Idempotency-Key": "atomic-key-1" },
    });
    expect(res.status).toBe(200);
    expect(res.body).toMatchObject({
      name: "atomic-ds",
      version: 1,
      record_count: 12,
      metadata: { source: "staged" },
    });

    // Staged object cleaned up on success.
    expect(await t.deps.storage.head(key)).toBeNull();

    // Records readable from v1.
    const page = await t.json<{
      version: number;
      total: number;
      data: unknown[];
    }>("/v1/datasets/atomic-ds/records?limit=100");
    expect(page.status).toBe(200);
    expect(page.body.version).toBe(1);
    expect(page.body.total).toBe(12);
    expect(page.body.data).toHaveLength(12);

    // Idempotent replay succeeds even after staged object was deleted.
    const replay = await t.request("/v1/datasets/atomic-ds/records", {
      method: "POST",
      body: {
        upload_id: uploadId,
        format: "jsonl.gz",
        metadata: { source: "staged" },
      },
      headers: { "Idempotency-Key": "atomic-key-1" },
    });
    expect(replay.status).toBe(200);
    expect(replay.headers.get("Idempotent-Replayed")).toBe("true");
    expect(await replay.json()).toMatchObject({
      name: "atomic-ds",
      version: 1,
      record_count: 12,
    });
  });

  it("auto-detects gzip magic bytes and supports plain jsonl", async () => {
    t = await makeTestApp();
    const plainBytes = Buffer.from(
      `${sftRecords(3, "plain")
        .map((r) => JSON.stringify(r))
        .join("\n")}\n\n`,
      "utf8",
    );
    const plain = await stageUpload(t, plainBytes, "plain.jsonl");
    const v1 = await t.json("/v1/datasets/mixed-ds/records", {
      body: { upload_id: plain.uploadId },
    });
    expect(v1.status).toBe(200);
    expect(v1.body).toMatchObject({ version: 1, record_count: 3 });

    const gzBytes = gzipSync(
      Buffer.from(
        `${sftRecords(4, "gz")
          .map((r) => JSON.stringify(r))
          .join("\n")}\n`,
        "utf8",
      ),
    );
    const gz = await stageUpload(t, gzBytes, "auto.jsonl.gz");
    // Omit format: gzip magic bytes (0x1f 0x8b) are detected transparently.
    const v2 = await t.json("/v1/datasets/mixed-ds/records", {
      body: { upload_id: gz.uploadId },
    });
    expect(v2.status).toBe(200);
    expect(v2.body).toMatchObject({ version: 2, record_count: 7 });
  });

  it("rejects malformed JSONL, invalid records, corrupt gzip, empty uploads, and missing uploads before writing", async () => {
    t = await makeTestApp();

    // Missing upload -> 409 upload_incomplete
    const missing = await t.json("/v1/datasets/bad-ds/records", {
      body: { upload_id: sha256Hex("never-put") },
    });
    expect(missing.status).toBe(409);
    expect(missing.body).toMatchObject({ code: "upload_incomplete" });

    // Malformed JSONL -> 422
    const badJson = await stageUpload(
      t,
      Buffer.from('{"prompt":"ok","completion":"y"}\n{broken\n', "utf8"),
      "bad.jsonl",
    );
    const badJsonRes = await t.json("/v1/datasets/bad-ds/records", {
      body: { upload_id: badJson.uploadId },
    });
    expect(badJsonRes.status).toBe(422);
    expect(badJsonRes.body).toMatchObject({ code: "validation_error" });

    // Invalid record schema (unknown top-level key) -> 422
    const badSchema = await stageUpload(
      t,
      Buffer.from('{"unknown_top_level_key":123}\n', "utf8"),
      "bad-schema.jsonl",
    );
    const badSchemaRes = await t.json("/v1/datasets/bad-ds/records", {
      body: { upload_id: badSchema.uploadId },
    });
    expect(badSchemaRes.status).toBe(422);
    expect(badSchemaRes.body).toMatchObject({ code: "validation_error" });

    // Corrupt gzip when format="jsonl.gz" -> 422
    const badGz = await stageUpload(
      t,
      Buffer.from("not actually gzip bytes", "utf8"),
      "corrupt.jsonl.gz",
    );
    const badGzRes = await t.json("/v1/datasets/bad-ds/records", {
      body: { upload_id: badGz.uploadId, format: "jsonl.gz" },
    });
    expect(badGzRes.status).toBe(422);
    expect(badGzRes.body).toMatchObject({ code: "invalid_upload_format" });

    // Empty file -> 422
    const empty = await stageUpload(
      t,
      Buffer.from("   \n\n", "utf8"),
      "e.jsonl",
    );
    const emptyRes = await t.json("/v1/datasets/bad-ds/records", {
      body: { upload_id: empty.uploadId },
    });
    expect(emptyRes.status).toBe(422);

    // Dataset was never created by any failed staged push.
    const ds = await t.json("/v1/datasets/bad-ds");
    expect(ds.status).toBe(404);
  });
});

describe("router pre-flight health checks in runs.plan", () => {
  let t: TestApp | undefined;

  afterEach(async () => {
    await t?.close();
    t = undefined;
  });

  it("omits/nulls router_summary for non-router recipes", async () => {
    t = await makeTestApp();
    await t.json("/v1/datasets/sft-ds/records", {
      body: { records: sftRecords(10) },
    });
    const plan = await t.json<Record<string, unknown>>("/v1/runs/plan", {
      body: {
        dataset: "sft-ds",
        name: "sft-plan",
        recipe: { kind: "sft", model: "test/tiny-qwen3" },
      },
    });
    expect(plan.status).toBe(200);
    expect(plan.body.router_summary).toBeNull();
  });

  it("computes healthy router_summary with zero health warnings on complete priced dataset", async () => {
    t = await makeTestApp();
    const records: Record<string, unknown>[] = [];
    // 500 prompt groups with 2 candidates each across 250 balanced sessions, cost_usd logged.
    for (let i = 0; i < 500; i += 1) {
      const gid = `g_${i}`;
      const sid = `sess_${i % 250}`;
      records.push(
        {
          id: `r_${i}_cheap`,
          group_id: gid,
          session_id: sid,
          messages: [
            { role: "user", content: `Question ${i}` },
            { role: "assistant", content: "Cheap answer" },
          ],
          metadata: { model: "qwen/qwen3-1.7b" },
          scores: { resolved: i % 2 === 0 ? 1.0 : 0.0 },
          metrics: { cost_usd: 0.001 },
        },
        {
          id: `r_${i}_strong`,
          group_id: gid,
          session_id: sid,
          messages: [
            { role: "user", content: `Question ${i}` },
            { role: "assistant", content: "Strong answer" },
          ],
          metadata: { model: "qwen/qwen3-8b" },
          scores: { resolved: 0.9 },
          metrics: { cost_usd: 0.01 },
        },
      );
    }
    await t.json("/v1/datasets/router-healthy/records", {
      body: { records },
    });

    const plan = await t.json<{
      router_summary: {
        sampled: boolean;
        total_groups: number;
        complete_groups: number;
        partial_groups: number;
        fallback_model: string;
        missing_fallback_groups: number;
        missing_cost_records: number;
        all_candidates_priced: boolean;
        per_model: Record<
          string,
          {
            records: number;
            groups: number;
            mean_score: number | null;
            missing_cost_records: number;
          }
        >;
        split_counts: {
          train_groups: number;
          selection_groups: number;
          heldout_groups: number;
        };
        session_skew: {
          unique_sessions: number;
          top_session_share: number;
          max_session_records: number;
        } | null;
        estimated_prompt_tokens: {
          p50: number;
          p95: number;
          max: number;
          estimated_truncated_groups: number;
          max_seq_len: number;
          truncation_side: string;
          estimation_method: string;
        };
      };
      warnings: string[];
    }>("/v1/runs/plan", {
      body: {
        dataset: "router-healthy",
        name: "healthy-router",
        recipe: {
          kind: "router",
          model: "test/tiny-qwen3",
          rubric: "resolved",
        },
      },
    });
    expect(plan.status).toBe(200);
    const rs = plan.body.router_summary;
    expect(rs.sampled).toBe(false);
    expect(rs.total_groups).toBe(500);
    expect(rs.complete_groups).toBe(500);
    expect(rs.partial_groups).toBe(0);
    expect(rs.fallback_model).toBe("qwen/qwen3-8b");
    expect(rs.missing_fallback_groups).toBe(0);
    expect(rs.missing_cost_records).toBe(0);
    expect(rs.all_candidates_priced).toBe(true);
    expect(rs.per_model["qwen/qwen3-8b"]).toMatchObject({
      records: 500,
      groups: 500,
      mean_score: 0.9,
      missing_cost_records: 0,
    });
    expect(rs.per_model["qwen/qwen3-1.7b"]).toMatchObject({
      records: 500,
      groups: 500,
      mean_score: 0.5,
      missing_cost_records: 0,
    });
    expect(
      rs.split_counts.train_groups +
        rs.split_counts.selection_groups +
        rs.split_counts.heldout_groups,
    ).toBe(500);
    expect(rs.split_counts.selection_groups).toBeGreaterThanOrEqual(30);
    expect(rs.split_counts.heldout_groups).toBeGreaterThanOrEqual(30);
    expect(rs.session_skew).toEqual({
      unique_sessions: 250,
      top_session_share: 0.004,
      max_session_records: 4,
    });
    expect(rs.estimated_prompt_tokens).toMatchObject({
      estimated_truncated_groups: 0,
      truncation_side: "left",
      estimation_method: "chars_div_4",
    });
    expect(rs.estimated_prompt_tokens.p50).toBeGreaterThan(0);

    const joined = plan.body.warnings.join("\n");
    expect(joined).not.toMatch(/missing a score for fallback/i);
    expect(joined).not.toMatch(/incomplete candidate coverage/i);
    expect(joined).not.toMatch(/serving price/i);
    expect(joined).not.toMatch(/folds are small/i);
    expect(joined).not.toMatch(/session skew/i);
    expect(joined).not.toMatch(/prompt truncation/i);
  });

  it("emits all 6 router pre-flight warnings when data health issues exist", async () => {
    t = await makeTestApp();
    // test/tiny-qwen3 has max_context_tokens = 2048; > 10_000 chars exceeds 2048 tokens under chars/4.
    const hugePrompt = "x ".repeat(6000);
    const records: Record<string, unknown>[] = [];
    for (let i = 0; i < 20; i += 1) {
      const gid = `g_${i}`;
      const sid = i < 15 ? "dominant_session" : "other_session";
      const text = i < 5 ? hugePrompt : `Short prompt ${i}`;
      records.push({
        id: `r_${i}_a`,
        group_id: gid,
        session_id: sid,
        messages: [
          { role: "user", content: text },
          { role: "assistant", content: "a" },
        ],
        metadata: { model: "qwen/qwen3-1.7b" },
        scores: { resolved: 0.4 },
      });
      // Omit fallback model (qwen/qwen3-8b) on 4 groups to trigger both missing_fallback and partial_groups.
      if (i >= 4) {
        records.push({
          id: `r_${i}_b`,
          group_id: gid,
          session_id: sid,
          messages: [
            { role: "user", content: text },
            { role: "assistant", content: "b" },
          ],
          metadata: { model: "qwen/qwen3-8b" },
          scores: { resolved: 0.9 },
        });
      }
    }
    await t.json("/v1/datasets/router-unhealthy/records", {
      body: { records },
    });

    const plan = await t.json<{
      router_summary: {
        total_groups: number;
        complete_groups: number;
        partial_groups: number;
        fallback_model: string;
        missing_fallback_groups: number;
        missing_cost_records: number;
        all_candidates_priced: boolean;
        split_counts: {
          train_groups: number;
          selection_groups: number;
          heldout_groups: number;
        };
        session_skew: {
          unique_sessions: number;
          top_session_share: number;
          max_session_records: number;
        } | null;
        estimated_prompt_tokens: {
          estimated_truncated_groups: number;
          truncation_side: string;
          estimation_method: string;
        };
      };
      warnings: string[];
    }>("/v1/runs/plan", {
      body: {
        dataset: "router-unhealthy",
        name: "unhealthy-router",
        recipe: {
          kind: "router",
          model: "test/tiny-qwen3",
          rubric: "resolved",
        },
      },
    });

    expect(plan.status).toBe(200);
    const rs = plan.body.router_summary;
    expect(rs.total_groups).toBe(20);
    expect(rs.complete_groups).toBe(16);
    expect(rs.partial_groups).toBe(4);
    expect(rs.fallback_model).toBe("qwen/qwen3-8b");
    expect(rs.missing_fallback_groups).toBe(4);
    expect(rs.missing_cost_records).toBe(36);
    expect(rs.all_candidates_priced).toBe(false);
    expect(rs.session_skew?.unique_sessions).toBe(2);
    expect(rs.session_skew?.top_session_share).toBeGreaterThan(0.25);
    expect(rs.estimated_prompt_tokens.estimated_truncated_groups).toBe(5);
    expect(rs.estimated_prompt_tokens.truncation_side).toBe("left");
    expect(rs.estimated_prompt_tokens.estimation_method).toBe("chars_div_4");

    const joined = plan.body.warnings.join("\n");
    expect(joined).toMatch(
      /4 of 20 prompt groups .* missing a score for fallback model 'qwen\/qwen3-8b'/,
    );
    expect(joined).toMatch(
      /4 of 20 prompt groups .* incomplete candidate coverage/,
    );
    expect(joined).toMatch(/No per-request serving price .* offload-only/);
    expect(joined).toMatch(/calibration\/evaluation folds are small/);
    expect(joined).toMatch(/Severe session skew/);
    expect(joined).toMatch(
      /Estimated prompt truncation affects 5 of 20 .* left-truncated/,
    );
  });
});

describe("GET /v1/whoami and Cloud-safe 501 inference_unavailable errors", () => {
  let t: TestApp | undefined;

  afterEach(async () => {
    await t?.close();
    t = undefined;
  });

  it("returns authenticated identity, deployment mode, and capabilities", async () => {
    t = await makeTestApp({ inferenceConfigured: false });

    const unauth = await t.json("/v1/whoami", { token: null });
    expect(unauth.status).toBe(401);

    const apiKey = await t.json("/v1/whoami");
    expect(apiKey.status).toBe(200);
    expect(apiKey.body).toEqual({
      workspace_id: WORKSPACE_A,
      workspace_name: null,
      auth_kind: "api_key",
      deployment_mode: "self-hosted",
      capabilities: { inference_evals: false },
      console_url: null,
    });

    const worker = await t.json("/v1/whoami", { token: TRAINER_KEY });
    expect(worker.status).toBe(200);
    expect(worker.body).toEqual({
      workspace_id: "_platform",
      workspace_name: null,
      auth_kind: "worker",
      deployment_mode: "self-hosted",
      capabilities: { inference_evals: false },
      console_url: null,
    });
  });

  it("reports dev auth_kind and inference_evals=true when configured", async () => {
    t = await makeTestApp({
      auth: createLocalNoneAuth("local-ws"),
      inferenceConfigured: true,
    });
    const res = await t.json("/v1/whoami", { token: null });
    expect(res.status).toBe(200);
    expect(res.body).toEqual({
      workspace_id: "local-ws",
      workspace_name: null,
      auth_kind: "dev",
      deployment_mode: "self-hosted",
      capabilities: { inference_evals: true },
      console_url: null,
    });
  });

  it("reports cloud mode and returns Cloud-safe 501 inference_unavailable without self-hosted env hints", async () => {
    t = await makeTestApp({
      inferenceConfigured: false,
      settings: {
        keysManagedByCloud: true,
        consoleUrl: "https://console.example.com/training/",
      },
    });

    const whoami = await t.json("/v1/whoami");
    expect(whoami.status).toBe(200);
    expect(whoami.body).toEqual({
      workspace_id: WORKSPACE_A,
      workspace_name: null,
      auth_kind: "api_key",
      deployment_mode: "cloud",
      capabilities: { inference_evals: false },
      console_url: "https://console.example.com/training/runs",
    });

    await t.json("/v1/datasets/cloud-prompts/records", {
      body: { records: sftRecords(5) },
    });

    const judgeItem = {
      name: "resolved",
      kind: "judge",
      model: "qwen/qwen3-32b",
      prompt: "Was the answer helpful?",
    };

    // 1) Router with Judge rubric on Cloud
    const routerRes = await t.json<{ code: string; detail: string }>(
      "/v1/runs/plan",
      {
        body: {
          dataset: "cloud-prompts",
          name: "cloud-router",
          recipe: {
            kind: "router",
            model: "test/tiny-qwen3",
            models: ["qwen/qwen3-8b", "qwen/qwen3-1.7b"],
            rubric: [judgeItem],
          },
        },
      },
    );
    expect(routerRes.status).toBe(501);
    expect(routerRes.body.code).toBe("inference_unavailable");
    expect(routerRes.body.detail).not.toMatch(
      /GRAD_INFERENCE_BASE_URL|GRAD_JUDGE_BASE_URL|grad local up/,
    );
    expect(routerRes.body.detail).toMatch(/Gradiated Cloud/);
    expect(routerRes.body.detail).toMatch(/rubric=/);

    // 2) Off-policy distill on Cloud
    const distillRes = await t.json<{ code: string; detail: string }>(
      "/v1/runs/plan",
      {
        body: {
          dataset: "cloud-prompts",
          name: "cloud-distill",
          recipe: {
            kind: "distill",
            model: "test/tiny-qwen3",
            teacher: "test/tiny-qwen3-teacher",
            rollout: { kind: "off_policy" },
          },
        },
      },
    );
    expect(distillRes.status).toBe(501);
    expect(distillRes.body.code).toBe("inference_unavailable");
    expect(distillRes.body.detail).not.toMatch(
      /GRAD_INFERENCE_BASE_URL|GRAD_JUDGE_BASE_URL|grad local up/,
    );
    expect(distillRes.body.detail).toMatch(/OnPolicy/);

    // 3) evals.plan on Cloud
    const evalPlanRes = await t.json<{ code: string; detail: string }>(
      "/v1/evals/plan",
      {
        body: {
          models: ["test/tiny-qwen3"],
          dataset: "cloud-prompts",
          rubric: [{ name: "a", kind: "regex", pattern: "ok" }],
        },
      },
    );
    expect(evalPlanRes.status).toBe(501);
    expect(evalPlanRes.body.code).toBe("inference_unavailable");
    expect(evalPlanRes.body.detail).not.toMatch(
      /GRAD_INFERENCE_BASE_URL|GRAD_JUDGE_BASE_URL|grad local up/,
    );
    expect(evalPlanRes.body.detail).toMatch(/Gradiated Cloud/);

    // 4) dataset.score with Judge on Cloud (scoring mode bypasses first check, hits judge check!)
    const scoreJudgeRes = await t.json<{ code: string; detail: string }>(
      "/v1/datasets/cloud-prompts/score",
      {
        body: { rubric: [judgeItem] },
      },
    );
    expect(scoreJudgeRes.status).toBe(501);
    expect(scoreJudgeRes.body.code).toBe("inference_unavailable");
    expect(scoreJudgeRes.body.detail).not.toMatch(
      /GRAD_INFERENCE_BASE_URL|GRAD_JUDGE_BASE_URL|grad local up/,
    );
    expect(scoreJudgeRes.body.detail).toMatch(/Gradiated Cloud/);
  });
});
