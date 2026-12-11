import { readFileSync } from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import type {
  EvalOutput,
  EvalRubricItem,
  EvalRun,
  EvalTrajectory,
} from "../src/contracts.js";
import {
  combineScores,
  renderTrajectoryTranscript,
} from "../src/services/evals/scoring.js";
import { AWAITING_SCORES_TIMEOUT_SECONDS } from "../src/services/evals/service.js";
import { makeTestApp, TRAINER_KEY, type TestApp } from "./fixtures/app.js";
import {
  makeEvalHarness,
  qaRecords,
  seedDataset,
  type EvalHarness,
} from "./fixtures/evals.js";
import { ledgerOf } from "./fixtures/postgres.js";

const WIRE_FIXTURE = path.resolve(
  import.meta.dirname,
  "../../../tests/fixtures/wire/combine-scores.json",
);

describe("eval phase 2: env mode, judges over trajectories, gates, golden reward", () => {
  let t: TestApp | undefined;
  let h: EvalHarness | undefined;

  afterEach(async () => {
    await h?.close();
    h = undefined;
    await t?.close();
    t = undefined;
  });

  const codeOf = (res: { body: unknown }) =>
    (res.body as { code?: string }).code;

  it("matches every vector in tests/fixtures/wire/combine-scores.json (golden reward parity)", () => {
    const fixture = JSON.parse(readFileSync(WIRE_FIXTURE, "utf8")) as {
      cases: Array<{
        name: string;
        rubric: EvalRubricItem[];
        scores: Record<string, number>;
        combined: number;
      }>;
    };
    expect(fixture.cases.length).toBeGreaterThanOrEqual(10);
    for (const c of fixture.cases) {
      expect(combineScores(c.rubric, c.scores), c.name).toBe(c.combined);
    }
  });

  it("renders a canonical capped trajectory transcript keeping the final assistant turn", () => {
    const traj: EvalTrajectory = {
      messages: [
        { role: "user", content: "Compute 123 * 456" },
        {
          role: "assistant",
          content: "",
          tool_calls: [
            {
              id: "call_0",
              type: "function",
              function: { name: "calc", arguments: '{"expr":"123*456"}' },
            },
          ],
        },
        { role: "tool", name: "calc", content: "56088" },
        { role: "assistant", content: "The answer is 56088." },
      ],
      turns: 2,
      finish_reason: "done",
    };
    const full = renderTrajectoryTranscript(traj, null);
    expect(full).toContain('[tool_call calc({"expr":"123*456"})]');
    expect(full).toContain("tool(calc): 56088");
    expect(full).toContain("assistant: The answer is 56088.");

    const longTraj: EvalTrajectory = {
      messages: [
        { role: "user", content: "Start" },
        { role: "tool", name: "search", content: "x".repeat(5000) },
        { role: "assistant", content: "FINAL_TURN_ANSWER_42" },
      ],
      turns: 2,
      finish_reason: "done",
    };
    const capped = renderTrajectoryTranscript(longTraj, null, 200);
    expect(capped.length).toBeLessThanOrEqual(200);
    expect(capped).toContain("FINAL_TURN_ANSWER_42");
    expect(capped).toContain("... [truncated] ...");
  });

  it("runs an env-mode eval without an inference endpoint: awaiting_outputs, S3 trajectories, fields=key resume, no billing, idempotent complete", async () => {
    // inferenceConfigured = false: env evals without judges need no inference endpoint.
    t = await makeTestApp({ inferenceConfigured: false });
    // Records without any prompt (env builds prompts from metadata): env mode takes every record.
    await seedDataset(t, "env-tasks", [
      { id: "t1", metadata: { seed: 1 }, expected_output: "4" },
      { id: "t2", metadata: { seed: 2 }, expected_output: "6" },
    ]);

    const created = await t.json<EvalRun>("/v1/evals", {
      method: "POST",
      body: {
        name: "calc-env",
        models: ["base-policy", "cand-policy"],
        baseline: "base-policy",
        dataset: "env-tasks",
        rubric: [
          { name: "correct", kind: "code", runtime: "local", weight: 1 },
        ],
        samples: 1,
        temperature: 0,
        env: { name: "calc:env", max_turns: 4, fingerprint: "fp_1" },
      },
    });
    expect(created.status, JSON.stringify(created.body)).toBe(202);
    const ev = created.body;
    expect(ev.mode).toBe("env");
    expect(ev.status).toBe("awaiting_outputs");
    expect(ev.progress.total_outputs).toBe(4);
    expect(ev.env).toEqual({
      name: "calc:env",
      max_turns: 4,
      fingerprint: "fp_1",
    });

    // Not claimable by eval workers while awaiting_outputs.
    const claimed = await t.json<{ job: unknown }>("/v1/trainer-jobs/claim", {
      method: "POST",
      token: TRAINER_KEY,
      body: { worker_id: "w-eval", lease_seconds: 60, kinds: ["eval"] },
    });
    expect(claimed.status).toBe(200);
    expect(claimed.body.job).toBeNull();

    // Large trajectory (> 16 KiB) goes to S3; small stays inline.
    const smallTraj: EvalTrajectory = {
      messages: [
        { role: "user", content: "2+2?" },
        { role: "assistant", content: "4" },
      ],
      turns: 1,
      finish_reason: "done",
    };
    const bigTraj: EvalTrajectory = {
      messages: [
        { role: "user", content: "3+3?" },
        { role: "tool", content: "a".repeat(20_000) },
        { role: "assistant", content: "6" },
      ],
      turns: 2,
      finish_reason: "done",
    };

    const batch1 = await t.json<{ accepted: number; generated: number }>(
      `/v1/evals/${ev.id}/outputs`,
      {
        method: "POST",
        body: {
          outputs: [
            {
              model: "base-policy",
              task_index: 0,
              task_id: "t1",
              sample_index: 0,
              record: { id: "t1" },
              input: [{ role: "user", content: "2+2?" }],
              output: "4",
              expected_output: "4",
              scores: { correct: 1 },
              error: null,
              trajectory: smallTraj,
              usage: { prompt_tokens: 10, completion_tokens: 5, cost_usd: 99 },
            },
            {
              model: "base-policy",
              task_index: 1,
              task_id: "t2",
              sample_index: 0,
              record: { id: "t2" },
              input: [{ role: "user", content: "3+3?" }],
              output: "5",
              expected_output: "6",
              scores: { correct: 0 },
              error: null,
              trajectory: bigTraj,
              usage: { prompt_tokens: 12, completion_tokens: 6, cost_usd: 99 },
            },
          ],
        },
      },
    );
    expect(batch1.status, JSON.stringify(batch1.body)).toBe(200);
    expect(batch1.body).toEqual({ accepted: 2, generated: 2 });

    // Idempotent replay of the same cells accepts 0.
    const replay = await t.json<{ accepted: number; generated: number }>(
      `/v1/evals/${ev.id}/outputs`,
      {
        method: "POST",
        body: {
          outputs: [
            {
              model: "base-policy",
              task_index: 0,
              task_id: "t1",
              sample_index: 0,
              record: { id: "t1" },
              input: [{ role: "user", content: "2+2?" }],
              output: "4",
              scores: { correct: 1 },
              error: null,
            },
          ],
        },
      },
    );
    expect(replay.body).toEqual({ accepted: 0, generated: 2 });

    // Complete refuses while outputs are missing (409 eval_incomplete).
    const premature = await t.json(`/v1/evals/${ev.id}/complete`, {
      method: "POST",
      body: {},
    });
    expect(premature.status).toBe(409);
    expect(codeOf(premature)).toBe("eval_incomplete");

    // Resume projection (?fields=key) returns lightweight keys only.
    const keys = await t.json<{
      data: Array<Record<string, unknown>>;
      next_cursor: string | null;
    }>(`/v1/evals/${ev.id}/outputs?fields=key`);
    expect(keys.status).toBe(200);
    expect(keys.body.data).toHaveLength(2);
    expect(keys.body.data[0]).toMatchObject({
      model: "base-policy",
      task_index: 0,
      sample_index: 0,
    });
    expect(keys.body.data[0]).not.toHaveProperty("trajectory");
    expect(keys.body.data[0]).not.toHaveProperty("record");

    // Post remaining 2 outputs.
    const batch2 = await t.json<{ accepted: number; generated: number }>(
      `/v1/evals/${ev.id}/outputs`,
      {
        method: "POST",
        body: {
          outputs: [
            {
              model: "cand-policy",
              task_index: 0,
              task_id: "t1",
              sample_index: 0,
              record: { id: "t1" },
              input: [{ role: "user", content: "2+2?" }],
              output: "4",
              scores: { correct: 1 },
              error: null,
              trajectory: smallTraj,
              usage: { prompt_tokens: 10, completion_tokens: 5 },
            },
            {
              model: "cand-policy",
              task_index: 1,
              task_id: "t2",
              sample_index: 0,
              record: { id: "t2" },
              input: [{ role: "user", content: "3+3?" }],
              output: "6",
              scores: { correct: 1 },
              error: null,
              trajectory: smallTraj,
              usage: { prompt_tokens: 10, completion_tokens: 5 },
            },
          ],
        },
      },
    );
    expect(batch2.body).toEqual({ accepted: 2, generated: 4 });

    // Complete finalizes directly (no judges) and is idempotent.
    const done = await t.json<EvalRun>(`/v1/evals/${ev.id}/complete`, {
      method: "POST",
      body: {},
    });
    expect(done.status, JSON.stringify(done.body)).toBe(200);
    expect(done.body.status).toBe("completed");
    expect(done.body.total_cost_usd).toBe(0);
    expect(done.body.last_output_at).not.toBeNull();
    expect(done.body.summary).toMatchObject([
      { model: "base-policy", overall: 0.5, tasks: 2, errors: 0 },
      {
        model: "cand-policy",
        overall: 1,
        tasks: 2,
        errors: 0,
        vs_baseline: { delta: 0.5 },
      },
    ]);
    const doneAgain = await t.json<EvalRun>(`/v1/evals/${ev.id}/complete`, {
      method: "POST",
      body: {},
    });
    expect(doneAgain.status).toBe(200);
    expect(doneAgain.body.status).toBe("completed");

    // Zero server usage rows billed for client-driven outputs (even though client sent cost_usd: 99).
    expect(await ledgerOf(ev.id)).toEqual([]);

    // Full outputs expose inline trajectory for small and presigned trajectory_url for >16 KiB,
    // plus populated combined score and per-scorer breakdown.
    const fullOutputs = await t.json<{ data: EvalOutput[] }>(
      `/v1/evals/${ev.id}/outputs?model=base-policy`,
    );
    expect(fullOutputs.body.data[0]?.score).toBe(1);
    expect(fullOutputs.body.data[0]?.scores).toEqual({ correct: 1 });
    expect(fullOutputs.body.data[1]?.score).toBe(0);
    expect(fullOutputs.body.data[1]?.scores).toEqual({ correct: 0 });
    expect(fullOutputs.body.data[0]?.trajectory).toEqual(smallTraj);
    expect(fullOutputs.body.data[0]?.trajectory_url).toBeUndefined();
    expect(fullOutputs.body.data[1]?.trajectory).toBeUndefined();
    expect(fullOutputs.body.data[1]?.trajectory_url).toBeTruthy();
    const fetched = await fetch(fullOutputs.body.data[1]!.trajectory_url!);
    expect(fetched.ok).toBe(true);
    expect(await fetched.json()).toEqual(bigTraj);
  });

  it("produces an identical EvalModelSummary for identical scores through mode=eval and mode=env", async () => {
    h = await makeEvalHarness();
    const { t: app, fake } = h;
    const records = qaRecords(4);
    await seedDataset(app, "parity-ds", records);
    fake.setModel("qwen/qwen3.5-9b", (req) => ({
      content: req.messages.some((m) => String(m.content).includes("0"))
        ? "answer 0"
        : "wrong",
      usage: { prompt_tokens: 10, completion_tokens: 5 },
    }));
    fake.setModel("qwen/qwen3.8-27b", (req) => ({
      content: req.messages.some(
        (m) =>
          String(m.content).includes("0") || String(m.content).includes("1"),
      )
        ? `answer ${String(req.messages.at(-1)?.content).match(/\d+/)?.[0]}`
        : "wrong",
      usage: { prompt_tokens: 10, completion_tokens: 5 },
    }));

    const rubric: EvalRubricItem[] = [
      {
        name: "exact",
        kind: "validator",
        validator: "exact_match",
        weight: 1,
      },
    ];
    const single = await app.json<EvalRun>("/v1/evals", {
      method: "POST",
      body: {
        name: "single-parity",
        models: ["qwen/qwen3.5-9b", "qwen/qwen3.8-27b"],
        baseline: "qwen/qwen3.5-9b",
        dataset: "parity-ds",
        rubric,
        samples: 1,
        temperature: 0,
      },
    });
    expect(single.status).toBe(202);
    await h.worker.drain();
    const singleDone = (await app.json<EvalRun>(`/v1/evals/${single.body.id}`))
      .body;
    expect(singleDone.status).toBe("completed");

    // Non-env eval refuses /outputs and /complete with 409 eval_not_client_driven.
    const wrongMode = await app.json(`/v1/evals/${single.body.id}/complete`, {
      method: "POST",
      body: {},
    });
    expect(wrongMode.status).toBe(409);
    expect(codeOf(wrongMode)).toBe("eval_not_client_driven");

    // Replay the exact same per-output scores through mode=env.
    const singleOutputs = (
      await app.json<{ data: EvalOutput[] }>(
        `/v1/evals/${single.body.id}/outputs?limit=100`,
      )
    ).body.data;
    const envCreated = await app.json<EvalRun>("/v1/evals", {
      method: "POST",
      body: {
        name: "env-parity",
        models: ["qwen/qwen3.5-9b", "qwen/qwen3.8-27b"],
        baseline: "qwen/qwen3.5-9b",
        dataset: "parity-ds",
        rubric,
        samples: 1,
        temperature: 0,
        env: { name: "parity:env", max_turns: 2 },
      },
    });
    expect(envCreated.status).toBe(202);
    await app.json(`/v1/evals/${envCreated.body.id}/outputs`, {
      method: "POST",
      body: {
        outputs: singleOutputs.map((o) => ({
          model: o.model,
          task_index: o.task_index,
          task_id: o.task_id,
          sample_index: o.sample_index,
          record: o.record,
          input: o.input,
          output: o.output,
          expected_output: o.expected_output,
          scores: o.scores,
          error: o.error,
          usage: o.usage,
        })),
      },
    });
    const envDone = (
      await app.json<EvalRun>(`/v1/evals/${envCreated.body.id}/complete`, {
        method: "POST",
        body: {},
      })
    ).body;
    expect(envDone.status).toBe("completed");
    // Strip cost_per_1k_tasks_usd (mode=env does not price policy tokens); all statistics must match identically.
    const stripCost = (rows: EvalRun["summary"]) =>
      rows.map(({ cost_per_1k_tasks_usd: _, ...rest }) => rest);
    expect(stripCost(envDone.summary)).toEqual(stripCost(singleDone.summary));
  });

  it("runs judges over stored trajectories (inline and S3) in the eval worker and bills judge tokens through billAttempt", async () => {
    h = await makeEvalHarness();
    const { t: app, fake } = h;
    await seedDataset(app, "judge-env", qaRecords(3));
    const judgeInputs: string[] = [];
    fake.setModel("qwen/qwen3.8-27b", (req) => {
      const text = String(req.messages.at(-1)?.content ?? "");
      judgeInputs.push(text);
      return {
        content: text.includes("TOOL_RESULT_OK")
          ? '{"score": 1.0}'
          : '{"score": 0.5}',
        usage: { prompt_tokens: 100, completion_tokens: 20 },
      };
    });

    const created = await app.json<EvalRun>("/v1/evals", {
      method: "POST",
      body: {
        name: "env-with-judge",
        models: ["agent-v1"],
        dataset: "judge-env",
        rubric: [
          { name: "local_ok", kind: "code", runtime: "local", weight: 1 },
          {
            name: "quality",
            kind: "judge",
            model: "qwen/qwen3.8-27b",
            prompt: "Score trajectory quality.",
            weight: 1,
          },
        ],
        samples: 1,
        temperature: 0,
        env: { name: "tools:env", max_turns: 4 },
      },
    });
    expect(created.status, JSON.stringify(created.body)).toBe(202);
    const id = created.body.id;

    // 3 outputs: #0 inline traj, #1 >16 KiB S3 traj with TOOL_RESULT_OK, #2 error rollout (skipped by judge).
    const bigTraj: EvalTrajectory = {
      messages: [
        { role: "user", content: "Solve task 1" },
        { role: "tool", name: "calc", content: "pad ".repeat(5000) },
        { role: "assistant", content: "TOOL_RESULT_OK final answer" },
      ],
      turns: 2,
      finish_reason: "done",
    };
    await app.json(`/v1/evals/${id}/outputs`, {
      method: "POST",
      body: {
        outputs: [
          {
            model: "agent-v1",
            task_index: 0,
            task_id: "q0",
            sample_index: 0,
            record: { id: "q0" },
            input: [{ role: "user", content: "q0" }],
            output: "plain answer",
            expected_output: "answer 0",
            scores: { local_ok: 1 },
            error: null,
            trajectory: {
              messages: [
                { role: "user", content: "q0" },
                { role: "assistant", content: "plain answer" },
              ],
              turns: 1,
              finish_reason: "done",
            },
            usage: { prompt_tokens: 500, completion_tokens: 500 },
          },
          {
            model: "agent-v1",
            task_index: 1,
            task_id: "q1",
            sample_index: 0,
            record: { id: "q1" },
            input: [{ role: "user", content: "q1" }],
            output: "TOOL_RESULT_OK final answer",
            expected_output: "answer 1",
            scores: { local_ok: 1 },
            error: null,
            trajectory: bigTraj,
            usage: { prompt_tokens: 500, completion_tokens: 500 },
          },
          {
            model: "agent-v1",
            task_index: 2,
            task_id: "q2",
            sample_index: 0,
            record: { id: "q2" },
            input: [{ role: "user", content: "q2" }],
            output: null,
            expected_output: "answer 2",
            scores: {},
            error: "env timeout",
            trajectory: {
              messages: [{ role: "user", content: "q2" }],
              turns: 0,
              finish_reason: "timeout",
              error: "env timeout",
            },
            usage: { prompt_tokens: 50, completion_tokens: 0 },
          },
        ],
      },
    });

    // Complete queues it for the eval worker (because rubric has a judge).
    const queued = await app.json<EvalRun>(`/v1/evals/${id}/complete`, {
      method: "POST",
      body: {},
    });
    expect(queued.status).toBe(200);
    expect(queued.body.status).toBe("queued");

    // Eval worker claims and judges the 2 non-error trajectories.
    expect(await h.worker.drain()).toBe(1);
    const done = (await app.json<EvalRun>(`/v1/evals/${id}`)).body;
    expect(done.status).toBe("completed");
    expect(judgeInputs).toHaveLength(2);
    // S3 trajectory was capped keeping its final assistant turn intact.
    expect(judgeInputs[1]).toContain("TOOL_RESULT_OK final answer");
    expect(judgeInputs[1]).toContain("... [truncated] ...");

    // Combined scores: task 0 = (1 + 0.5)/2 = 0.75, task 1 = (1 + 1)/2 = 1.0, task 2 (error) = 0 -> mean = 0.5833.
    expect(done.summary[0]?.overall).toBeCloseTo(0.5833, 4);
    expect(done.summary[0]?.errors).toBe(1);

    // Billing: ONLY the 2 judge calls (2 × 120 = 240 tokens), NOT the 2050 policy tokens!
    const ledger = await ledgerOf(id);
    expect(ledger.reduce((a, u) => a + u.tokens, 0)).toBe(240);
    expect(done.total_cost_usd).toBeGreaterThan(0);
    expect(
      Number(ledger.reduce((a, u) => a + u.cost_usd, 0).toFixed(6)),
    ).toBeCloseTo(done.total_cost_usd, 6);
  });

  it("enforces baseline_eval pairing checks (422 baseline_mismatch), 30-pair minimum, and significant vs delta gates", async () => {
    t = await makeTestApp({ inferenceConfigured: false });
    const N = 32;
    await seedDataset(
      t,
      "gate-ds",
      Array.from({ length: N }, (_, i) => ({
        id: `t${i}`,
        metadata: { i },
      })),
    );
    const rubric: EvalRubricItem[] = [
      { name: "ok", kind: "code", runtime: "local", weight: 1 },
    ];
    const env = { name: "g:env", max_turns: 4, fingerprint: "fp_a" };

    const runEnv = async (
      name: string,
      scores: number[],
      extra: Record<string, unknown> = {},
    ) => {
      const res = await t!.json<EvalRun>("/v1/evals", {
        method: "POST",
        body: {
          name,
          models: ["agent"],
          dataset: "gate-ds",
          rubric,
          samples: 1,
          temperature: 0.7,
          env,
          ...extra,
        },
      });
      if (res.status !== 202) return res;
      await t!.json(`/v1/evals/${res.body.id}/outputs`, {
        method: "POST",
        body: {
          outputs: scores.map((score, i) => ({
            model: "agent",
            task_index: i,
            task_id: `t${i}`,
            sample_index: 0,
            record: { id: `t${i}` },
            input: [{ role: "user", content: `task ${i}` }],
            output: "ok",
            scores: { ok: score },
            error: null,
          })),
        },
      });
      return t!.json<EvalRun>(`/v1/evals/${res.body.id}/complete`, {
        method: "POST",
        body: {},
      });
    };

    // 1. Create completed baseline (24/32 = 0.75).
    const baseScores = Array.from({ length: N }, (_, i) => (i < 24 ? 1 : 0));
    const base = (await runEnv("base-run", baseScores)).body;
    expect(base.status).toBe("completed");

    // 2. Pairing mismatch checks -> 422 baseline_mismatch.
    const mismatchCases: Array<[string, Record<string, unknown>]> = [
      [
        "different rubric",
        {
          rubric: [
            { name: "other", kind: "code", runtime: "local", weight: 1 },
          ],
        },
      ],
      [
        "different fingerprint",
        { env: { name: "g:env", max_turns: 4, fingerprint: "fp_b" } },
      ],
      ["different samples", { samples: 2 }],
      [
        "different max_turns",
        { env: { name: "g:env", max_turns: 6, fingerprint: "fp_a" } },
      ],
      ["different temperature", { temperature: 0.2 }],
      [
        "unknown baseline model",
        { baseline_eval: { id: base.id, model: "missing" } },
      ],
    ];
    for (const [label, override] of mismatchCases) {
      const res = await t.json("/v1/evals", {
        method: "POST",
        body: {
          name: "bad-pair",
          models: ["agent"],
          dataset: "gate-ds",
          rubric,
          samples: 1,
          temperature: 0.7,
          env,
          baseline_eval: { id: base.id, model: "agent" },
          gate: { max_drop: 0, rule: "significant" },
          ...override,
        },
      });
      expect(res.status, label).toBe(422);
      expect(codeOf(res), label).toBe("baseline_mismatch");
    }

    // 3. Fewer than 30 paired tasks -> 422 insufficient_paired_tasks.
    const tooSmall = await t.json("/v1/evals", {
      method: "POST",
      body: {
        name: "small-gate",
        models: ["agent"],
        dataset: "gate-ds",
        rubric,
        samples: 1,
        temperature: 0.7,
        env,
        limit: 29,
        baseline_eval: { id: base.id, model: "agent" },
        gate: { max_drop: 0, rule: "significant" },
      },
    });
    expect(tooSmall.status).toBe(422);
    expect(codeOf(tooSmall)).toBe("insufficient_paired_tasks");

    // 4. Significant regression (10/32 vs 24/32, delta = -0.4375, ci_high < 0): fails significant gate.
    const regressedScores = Array.from({ length: N }, (_, i) =>
      i < 10 ? 1 : 0,
    );
    const failedSig = (
      await runEnv("regressed-sig", regressedScores, {
        baseline_eval: { id: base.id, model: "agent" },
        gate: { max_drop: 0, rule: "significant" },
      })
    ).body;
    expect(failedSig.status).toBe("completed");
    expect(failedSig.gate).toMatchObject({
      max_drop: 0,
      rule: "significant",
      passed: false,
      regressed: ["agent"],
      paired_tasks: N,
    });
    expect(failedSig.gate?.min_detectable_drop).toBeGreaterThan(0);

    // 5. Tiny noisy drop (23/32 vs 24/32, 1 task flipped: delta = -0.0313, 95% CI includes 0):
    //    passes `significant` (ci_high >= 0), fails `delta` (delta < 0).
    const noisyScores = [...baseScores];
    noisyScores[0] = 0; // -1 on task 0
    const passSig = (
      await runEnv("noisy-sig", noisyScores, {
        baseline_eval: { id: base.id, model: "agent" },
        gate: { max_drop: 0, rule: "significant" },
      })
    ).body;
    expect(passSig.gate?.passed).toBe(true);
    expect(passSig.gate?.regressed).toEqual([]);
    expect(passSig.gate?.paired_tasks).toBe(N);

    const failDelta = (
      await runEnv("noisy-delta", noisyScores, {
        baseline_eval: { id: base.id, model: "agent" },
        gate: { max_drop: 0, rule: "delta" },
      })
    ).body;
    expect(failDelta.gate?.passed).toBe(false);
    expect(failDelta.gate?.regressed).toEqual(["agent"]);
  });

  it("sweeps awaiting_outputs env evals after 24 hours with a resume message", async () => {
    t = await makeTestApp({ inferenceConfigured: false });
    await seedDataset(t, "sweep-ds", [{ id: "t1" }]);
    const created = (
      await t.json<EvalRun>("/v1/evals", {
        method: "POST",
        body: {
          name: "abandoned-env",
          models: ["agent"],
          dataset: "sweep-ds",
          rubric: [{ name: "ok", kind: "code", runtime: "local", weight: 1 }],
          samples: 1,
          env: { name: "s:env", max_turns: 2 },
        },
      })
    ).body;
    expect(created.status).toBe("awaiting_outputs");

    t.clock.advanceSeconds(AWAITING_SCORES_TIMEOUT_SECONDS - 60);
    expect(await t.services.evals.settleAwaitingScores(t.clock.now())).toBe(0);
    expect((await t.json<EvalRun>(`/v1/evals/${created.id}`)).body.status).toBe(
      "awaiting_outputs",
    );

    t.clock.advanceSeconds(120);
    expect(await t.services.evals.settleAwaitingScores(t.clock.now())).toBe(1);
    const failed = (await t.json<EvalRun>(`/v1/evals/${created.id}`)).body;
    expect(failed.status).toBe("failed");
    expect(failed.error).toContain(`--resume ${created.id}`);
  });

  it("preserves the final assistant turn in renderTrajectoryTranscript even when followed by a huge tool output", () => {
    const traj: EvalTrajectory = {
      messages: [
        { role: "user", content: "Find the answer" },
        { role: "assistant", content: "FINAL_ASSISTANT_DECISION" },
        { role: "tool", name: "dump", content: "z".repeat(20_000) },
      ],
      turns: 1,
      finish_reason: "max_turns",
    };
    const capped = renderTrajectoryTranscript(traj, null, 200);
    expect(capped.length).toBeLessThanOrEqual(200);
    expect(capped).toContain("FINAL_ASSISTANT_DECISION");
  });

  it("rejects duplicate models in an eval request with 422 duplicate_model", async () => {
    t = await makeTestApp({ inferenceConfigured: false });
    await seedDataset(t, "dup-ds", [{ id: "t1" }]);
    const res = await t.json("/v1/evals", {
      method: "POST",
      body: {
        name: "dup-models",
        models: ["agent-a", "agent-a"],
        dataset: "dup-ds",
        rubric: [{ name: "ok", kind: "code", runtime: "local", weight: 1 }],
        env: { name: "d:env", max_turns: 2 },
      },
    });
    expect(res.status).toBe(422);
    expect(codeOf(res)).toBe("duplicate_model");
  });

  it("does not report false baseline_mismatch for reordered rubric items, empty/reordered regex flags, or omitted code runtime", async () => {
    t = await makeTestApp({ inferenceConfigured: false });
    const N = 30;
    await seedDataset(
      t,
      "canon-ds",
      Array.from({ length: N }, (_, i) => ({ id: `t${i}` })),
    );
    const created = await t.json<EvalRun>("/v1/evals", {
      method: "POST",
      body: {
        name: "base-canon",
        models: ["agent"],
        dataset: "canon-ds",
        rubric: [
          { name: "b_code", kind: "code", runtime: "local", weight: 1 },
          {
            name: "a_re",
            kind: "regex",
            pattern: "ok",
            flags: "im",
            weight: 1,
          },
          { name: "c_re", kind: "regex", pattern: "yes", flags: "", weight: 1 },
        ],
        samples: 1,
        temperature: 0,
        env: { name: "c:env", max_turns: 3, fingerprint: "fp_canon" },
      },
    });
    expect(created.status).toBe(202);
    await t.json(`/v1/evals/${created.body.id}/outputs`, {
      method: "POST",
      body: {
        outputs: Array.from({ length: N }, (_, i) => ({
          model: "agent",
          task_index: i,
          task_id: `t${i}`,
          sample_index: 0,
          record: { id: `t${i}` },
          input: [{ role: "user", content: `q${i}` }],
          output: "ok yes",
          scores: { b_code: 1, a_re: 1, c_re: 1 },
          error: null,
        })),
      },
    });
    const base = (
      await t.json<EvalRun>(`/v1/evals/${created.body.id}/complete`, {
        method: "POST",
        body: {},
      })
    ).body;
    expect(base.status).toBe("completed");

    // Same rubric semantically: different order, omitted runtime on code, reordered flags "mi", omitted empty flags.
    const cand = await t.json<EvalRun>("/v1/evals", {
      method: "POST",
      body: {
        name: "cand-canon",
        models: ["agent"],
        dataset: "canon-ds",
        rubric: [
          { name: "c_re", kind: "regex", pattern: "yes", weight: 1 },
          {
            name: "a_re",
            kind: "regex",
            pattern: "ok",
            flags: "mi",
            weight: 1,
          },
          { name: "b_code", kind: "code", weight: 1 },
        ],
        samples: 1,
        temperature: 0,
        env: { name: "c:env", max_turns: 3, fingerprint: "fp_canon" },
        baseline_eval: { id: base.id, model: "agent" },
        gate: { max_drop: 0, rule: "significant" },
      },
    });
    expect(cand.status, JSON.stringify(cand.body)).toBe(202);
  });

  it("handles missing or corrupt S3 trajectories gracefully during env-eval judging by falling back to output text", async () => {
    h = await makeEvalHarness();
    const { t: app, fake } = h;
    await seedDataset(app, "corrupt-traj-ds", qaRecords(2));
    const seen: string[] = [];
    fake.setModel("qwen/qwen3.8-27b", (req) => {
      const text = String(req.messages.at(-1)?.content ?? "");
      seen.push(text);
      return {
        content: '{"score": 1.0}',
        usage: { prompt_tokens: 50, completion_tokens: 10 },
      };
    });

    const created = (
      await app.json<EvalRun>("/v1/evals", {
        method: "POST",
        body: {
          name: "env-missing-traj",
          models: ["agent-v1"],
          dataset: "corrupt-traj-ds",
          rubric: [
            {
              name: "quality",
              kind: "judge",
              model: "qwen/qwen3.8-27b",
              weight: 1,
            },
          ],
          samples: 1,
          temperature: 0,
          env: { name: "tools:env", max_turns: 2 },
        },
      })
    ).body;

    const bigTrajA: EvalTrajectory = {
      messages: [
        { role: "user", content: "q0" },
        { role: "tool", content: "x".repeat(20_000) },
        { role: "assistant", content: "fallback-0" },
      ],
      turns: 2,
      finish_reason: "done",
    };
    const bigTrajB: EvalTrajectory = {
      messages: [
        { role: "user", content: "q1" },
        { role: "tool", content: "y".repeat(20_000) },
        { role: "assistant", content: "fallback-1" },
      ],
      turns: 2,
      finish_reason: "done",
    };
    await app.json(`/v1/evals/${created.id}/outputs`, {
      method: "POST",
      body: {
        outputs: [
          {
            model: "agent-v1",
            task_index: 0,
            task_id: "q0",
            sample_index: 0,
            record: { id: "q0" },
            input: [{ role: "user", content: "q0" }],
            output: "FALLBACK_OUTPUT_ZERO",
            scores: {},
            error: null,
            trajectory: bigTrajA,
          },
          {
            model: "agent-v1",
            task_index: 1,
            task_id: "q1",
            sample_index: 0,
            record: { id: "q1" },
            input: [{ role: "user", content: "q1" }],
            output: "FALLBACK_OUTPUT_ONE",
            scores: {},
            error: null,
            trajectory: bigTrajB,
          },
        ],
      },
    });

    // Delete #0's S3 trajectory and corrupt #1's S3 trajectory.
    const stored = await app.deps.store.evals.listOutputs(
      created.id,
      {},
      { limit: 10 },
    );
    const key0 = stored.data[0]!.trajectory_key!;
    const key1 = stored.data[1]!.trajectory_key!;
    await app.deps.storage.delete(key0);
    await app.deps.storage.delete(key1);
    await app.deps.storage.put(key1, Buffer.from("{not-valid-json", "utf8"));

    await app.json(`/v1/evals/${created.id}/complete`, {
      method: "POST",
      body: {},
    });
    expect(await h.worker.drain()).toBe(1);

    const done = (await app.json<EvalRun>(`/v1/evals/${created.id}`)).body;
    expect(done.status).toBe("completed");
    expect(done.summary[0]?.overall).toBe(1);
    expect(seen.join("\n")).toContain("FALLBACK_OUTPUT_ZERO");
    expect(seen.join("\n")).toContain("FALLBACK_OUTPUT_ONE");
  });

  it("enforces workspace isolation, body limits, unreferencedKeys protection, multi-page fields=key pagination, and complete vs cancel races", async () => {
    t = await makeTestApp({ inferenceConfigured: false });
    const N = 65;
    await seedDataset(
      t,
      "iso-ds",
      Array.from({ length: N }, (_, i) => ({ id: `t${i}` })),
    );
    const created = (
      await t.json<EvalRun>("/v1/evals", {
        method: "POST",
        body: {
          name: "iso-env",
          models: ["agent"],
          dataset: "iso-ds",
          rubric: [{ name: "ok", kind: "code", runtime: "local", weight: 1 }],
          samples: 1,
          temperature: 0,
          env: { name: "iso:env", max_turns: 2 },
        },
      })
    ).body;
    expect(created.status).toBe("awaiting_outputs");

    // Another workspace cannot post outputs, complete, or list keys.
    const otherKey = await t.mintKey("ws_other", ["runs:read", "runs:write"]);
    const badPost = await t.json(`/v1/evals/${created.id}/outputs`, {
      method: "POST",
      token: otherKey,
      body: {
        outputs: [
          {
            model: "agent",
            task_index: 0,
            task_id: "t0",
            sample_index: 0,
            record: { id: "t0" },
            input: [],
            output: "x",
            scores: { ok: 1 },
            error: null,
          },
        ],
      },
    });
    expect(badPost.status).toBe(404);
    expect(
      (
        await t.json(`/v1/evals/${created.id}/complete`, {
          method: "POST",
          token: otherKey,
          body: {},
        })
      ).status,
    ).toBe(404);
    expect(
      (
        await t.json(`/v1/evals/${created.id}/outputs?fields=key`, {
          token: otherKey,
        })
      ).status,
    ).toBe(404);

    // >256 outputs refused with 422.
    const tooMany = await t.json(`/v1/evals/${created.id}/outputs`, {
      method: "POST",
      body: {
        outputs: Array.from({ length: 257 }, (_, i) => ({
          model: "agent",
          task_index: i % N,
          task_id: `t${i % N}`,
          sample_index: 0,
          record: { id: `t${i % N}` },
          input: [],
          output: "x",
          scores: { ok: 1 },
          error: null,
        })),
      },
    });
    expect(tooMany.status).toBe(422);

    // >16 MiB body refused with 413 payload_too_large.
    const huge = await t.json(`/v1/evals/${created.id}/outputs`, {
      method: "POST",
      body: `{"outputs":[{"model":"agent","task_index":0,"task_id":"t0","sample_index":0,"record":{},"input":[],"output":"${"a".repeat(16 * 1024 * 1024 + 100)}","scores":{},"error":null}]}`,
      headers: { "Content-Type": "application/json" },
    });
    expect(huge.status).toBe(413);
    expect(codeOf(huge)).toBe("payload_too_large");

    // Post all 65 outputs (first one with >16 KiB trajectory in S3) and verify unreferencedKeys protects it.
    const bigTraj: EvalTrajectory = {
      messages: [
        { role: "user", content: "q0" },
        { role: "tool", content: "b".repeat(20_000) },
        { role: "assistant", content: "done" },
      ],
      turns: 2,
      finish_reason: "done",
    };
    const posted = await t.json<{ accepted: number; generated: number }>(
      `/v1/evals/${created.id}/outputs`,
      {
        method: "POST",
        body: {
          outputs: Array.from({ length: N }, (_, i) => ({
            model: "agent",
            task_index: i,
            task_id: `t${i}`,
            sample_index: 0,
            record: { id: `t${i}` },
            input: [{ role: "user", content: `q${i}` }],
            output: "done",
            scores: { ok: 1 },
            error: null,
            ...(i === 0 ? { trajectory: bigTraj } : {}),
          })),
        },
      },
    );
    expect(posted.body).toEqual({ accepted: N, generated: N });

    const firstRow = (
      await t.deps.store.evals.listOutputs(created.id, {}, { limit: 1 })
    ).data[0]!;
    expect(firstRow.trajectory_key).toBeTruthy();
    expect(
      await t.deps.store.unreferencedKeys([
        firstRow.trajectory_key!,
        "ws/ws_a/evals/fake/trajectories/orphan.json",
      ]),
    ).toEqual(["ws/ws_a/evals/fake/trajectories/orphan.json"]);

    // Multi-page ?fields=key resume returns all 65 distinct cells in order.
    const seenIndices: number[] = [];
    let cursor: string | null = null;
    for (let pages = 0; pages < 10; pages += 1) {
      const url: string = `/v1/evals/${created.id}/outputs?fields=key&limit=20${
        cursor ? `&cursor=${encodeURIComponent(cursor)}` : ""
      }`;
      const page: {
        status: number;
        body: {
          data: Array<{ task_index: number }>;
          next_cursor: string | null;
        };
      } = await t.json<{
        data: Array<{ task_index: number }>;
        next_cursor: string | null;
      }>(url);
      expect(page.status).toBe(200);
      for (const row of page.body.data) seenIndices.push(row.task_index);
      cursor = page.body.next_cursor;
      if (!cursor) break;
    }
    expect(seenIndices).toEqual(Array.from({ length: N }, (_, i) => i));

    // Concurrent complete vs cancel: one wins; if cancel won, complete returns 409 (never 200 cancelled).
    const [comp, canc] = await Promise.all([
      t.json<EvalRun>(`/v1/evals/${created.id}/complete`, {
        method: "POST",
        body: {},
      }),
      t.json<EvalRun>(`/v1/evals/${created.id}/cancel`, { method: "POST" }),
    ]);
    const final = (await t.json<EvalRun>(`/v1/evals/${created.id}`)).body;
    if (final.status === "cancelled") {
      expect(canc.status).toBe(200);
      expect(comp.status).toBe(409);
      expect(codeOf(comp)).toBe("eval_not_awaiting_outputs");
    } else {
      expect(final.status).toBe("completed");
      expect(comp.status).toBe(200);
      expect(canc.status).toBe(409);
    }
  });

  it("handles judge score retries idempotently, ignores errored outputs, and stops cleanly on mid-judging cancel", async () => {
    h = await makeEvalHarness();
    const { t: app, fake } = h;
    await seedDataset(app, "retry-judge-ds", qaRecords(4));
    let judgeCalls = 0;
    fake.setModel("qwen/qwen3.8-27b", () => {
      judgeCalls += 1;
      return {
        content: '{"score": 0.8}',
        usage: { prompt_tokens: 40, completion_tokens: 10 },
      };
    });

    const created = (
      await app.json<EvalRun>("/v1/evals", {
        method: "POST",
        body: {
          name: "env-judge-idemp",
          models: ["agent"],
          dataset: "retry-judge-ds",
          rubric: [
            {
              name: "quality",
              kind: "judge",
              model: "qwen/qwen3.8-27b",
              weight: 1,
            },
          ],
          samples: 1,
          temperature: 0,
          env: { name: "j:env", max_turns: 2 },
        },
      })
    ).body;
    await app.json(`/v1/evals/${created.id}/outputs`, {
      method: "POST",
      body: {
        outputs: [0, 1, 2, 3].map((i) => ({
          model: "agent",
          task_index: i,
          task_id: `q${i}`,
          sample_index: 0,
          record: { id: `q${i}` },
          input: [{ role: "user", content: `q${i}` }],
          output: i === 3 ? null : `ans ${i}`,
          scores: {},
          error: i === 3 ? "rollout_error" : null,
        })),
      },
    });
    await app.json(`/v1/evals/${created.id}/complete`, {
      method: "POST",
      body: {},
    });

    // Claim manually to verify /eval-scores retry idempotency and error guard.
    const claimed = (
      await app.json<{ job: { id: string; attempt: number } }>(
        "/v1/trainer-jobs/claim",
        {
          method: "POST",
          token: TRAINER_KEY,
          body: {
            worker_id: "w-judge",
            lease_seconds: 60,
            kinds: ["eval"],
            capabilities: ["dataset_provider_snapshots"],
          },
        },
      )
    ).body.job;
    const outs = (
      await app.deps.store.evals.listOutputs(created.id, {}, { limit: 10 })
    ).data;
    const okRow = outs[0]!;
    const errRow = outs[3]!;
    const postScores = () =>
      app.json<{ accepted: number; should_stop: boolean }>(
        `/v1/trainer-jobs/${claimed.id}/eval-scores`,
        {
          method: "POST",
          token: TRAINER_KEY,
          body: {
            worker_id: "w-judge",
            attempt: claimed.attempt,
            scores: [
              {
                output_id: okRow.id,
                scores: { quality: 0.8 },
                judge_tokens: { "qwen/qwen3.8-27b": 50 },
              },
              {
                output_id: errRow.id,
                scores: { quality: 1.0 },
                judge_tokens: { "qwen/qwen3.8-27b": 50 },
              },
            ],
          },
        },
      );
    // First post accepts only the non-error row; errored row is ignored.
    const r1 = await postScores();
    expect(r1.status).toBe(200);
    expect(r1.body).toEqual({ accepted: 1, should_stop: false });
    // Retry of the exact same batch accepts 0 and never double-bills.
    const r2 = await postScores();
    expect(r2.status).toBe(200);
    expect(r2.body).toEqual({ accepted: 0, should_stop: false });

    // Cancel mid-judging: next score post returns should_stop=true and bills only the 50 judge tokens.
    await app.json(`/v1/evals/${created.id}/cancel`, { method: "POST" });
    const r3 = await postScores();
    expect(r3.status).toBe(200);
    expect(r3.body.should_stop).toBe(true);
    const ledger = await ledgerOf(created.id);
    expect(ledger.reduce((a, u) => a + u.tokens, 0)).toBe(50);
    expect(judgeCalls).toBe(0);
  });

  it("handles zero-variance and all-error gate edge cases without NaN", async () => {
    t = await makeTestApp({ inferenceConfigured: false });
    const N = 30;
    await seedDataset(
      t,
      "edge-gate-ds",
      Array.from({ length: N }, (_, i) => ({ id: `e${i}` })),
    );
    const created = (
      await t.json<EvalRun>("/v1/evals", {
        method: "POST",
        body: {
          name: "edge-gate",
          models: ["base", "same", "all-err"],
          baseline: "base",
          dataset: "edge-gate-ds",
          rubric: [{ name: "ok", kind: "code", runtime: "local", weight: 1 }],
          samples: 1,
          temperature: 0,
          env: { name: "edge:env", max_turns: 2 },
          gate: { max_drop: 0, rule: "significant" },
        },
      })
    ).body;
    await t.json(`/v1/evals/${created.id}/outputs`, {
      method: "POST",
      body: {
        outputs: [
          ...Array.from({ length: N }, (_, i) => ({
            model: "base",
            task_index: i,
            task_id: `e${i}`,
            sample_index: 0,
            record: { id: `e${i}` },
            input: [],
            output: "ok",
            scores: { ok: 1 },
            error: null,
          })),
          ...Array.from({ length: N }, (_, i) => ({
            model: "same",
            task_index: i,
            task_id: `e${i}`,
            sample_index: 0,
            record: { id: `e${i}` },
            input: [],
            output: "ok",
            scores: { ok: 1 },
            error: null,
          })),
          ...Array.from({ length: N }, (_, i) => ({
            model: "all-err",
            task_index: i,
            task_id: `e${i}`,
            sample_index: 0,
            record: { id: `e${i}` },
            input: [],
            output: null,
            scores: {},
            error: "boom",
          })),
        ],
      },
    });
    const done = (
      await t.json<EvalRun>(`/v1/evals/${created.id}/complete`, {
        method: "POST",
        body: {},
      })
    ).body;
    expect(done.status).toBe("completed");
    expect(done.gate).toEqual({
      max_drop: 0,
      rule: "significant",
      passed: false,
      regressed: ["all-err"],
      paired_tasks: 30,
      min_detectable_drop: 0,
    });
    const sameSummary = done.summary.find((s) => s.model === "same");
    expect(sameSummary?.vs_baseline).toEqual({
      delta: 0,
      ci_low: 0,
      ci_high: 0,
    });
  });

  it("allows rule='delta' gate on < 30 paired tasks and reports by_scorer and mean_turns in env summary", async () => {
    t = await makeTestApp();
    const N = 5;
    await seedDataset(t, "small-env-ds", qaRecords(N));
    const rubric = [
      { name: "accuracy", kind: "code", weight: 0.7, runtime: "local" },
      { name: "format", kind: "code", weight: 0.3, runtime: "local" },
    ];
    const env = { name: "small:Env", max_turns: 6 };

    const created = await t.json<EvalRun>("/v1/evals", {
      method: "POST",
      body: {
        name: "small-delta-gate",
        models: ["base", "cand"],
        baseline: "base",
        dataset: "small-env-ds",
        rubric,
        samples: 1,
        temperature: 0.0,
        env,
        gate: { max_drop: 0.05, rule: "delta" },
      },
    });
    expect(created.status).toBe(202);

    const outputs = [
      ...Array.from({ length: N }, (_, i) => ({
        model: "base",
        task_index: i,
        task_id: `t${i + 1}`,
        sample_index: 0,
        record: { id: `t${i + 1}` },
        input: [{ role: "user", content: `q${i}` }],
        output: "a",
        scores: { accuracy: 1, format: 0.5 },
        error: null,
        trajectory: {
          messages: [{ role: "user", content: `q${i}` }],
          turns: 2 + (i % 2), // turns: 2,3,2,3,2 -> mean 2.4
          finish_reason: "done",
        },
      })),
      ...Array.from({ length: N }, (_, i) => ({
        model: "cand",
        task_index: i,
        task_id: `t${i + 1}`,
        sample_index: 0,
        record: { id: `t${i + 1}` },
        input: [{ role: "user", content: `q${i}` }],
        output: "a",
        scores: { accuracy: 0.5, format: 1.0 },
        error: null,
        trajectory: {
          messages: [{ role: "user", content: `q${i}` }],
          turns: 4,
          finish_reason: "done",
        },
      })),
    ];
    const posted = await t.json(`/v1/evals/${created.body.id}/outputs`, {
      method: "POST",
      body: { outputs },
    });
    expect(posted.status).toBe(200);

    const done = (
      await t.json<EvalRun>(`/v1/evals/${created.body.id}/complete`, {
        method: "POST",
        body: {},
      })
    ).body;
    expect(done.status).toBe("completed");
    // base = 0.7*1 + 0.3*0.5 = 0.85, cand = 0.7*0.5 + 0.3*1.0 = 0.65 -> delta = -0.2 < -0.05
    expect(done.gate).toMatchObject({
      max_drop: 0.05,
      rule: "delta",
      passed: false,
      regressed: ["cand"],
      paired_tasks: 5,
    });
    const baseSummary = done.summary.find((s) => s.model === "base");
    const candSummary = done.summary.find((s) => s.model === "cand");
    expect(baseSummary?.by_scorer).toEqual({ accuracy: 1, format: 0.5 });
    expect(baseSummary?.mean_turns).toBe(2.4);
    expect(candSummary?.by_scorer).toEqual({ accuracy: 0.5, format: 1 });
    expect(candSummary?.mean_turns).toBe(4);
  });
});
