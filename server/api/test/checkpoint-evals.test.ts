import { randomBytes } from "node:crypto";

import { afterEach, describe, expect, it } from "vitest";

import { createSecretsCipher } from "../src/secrets.js";

import { makeTestApp, type TestApp } from "./fixtures/app.js";
import {
  makeEvalHarness,
  qaRecords,
  seedDataset,
  type EvalHarness,
} from "./fixtures/evals.js";
import { evalReport } from "./fixtures/eval-report.js";
import { FakeWorker, sftRecords } from "./fixtures/worker.js";

type Json = Record<string, unknown> & { id?: string; code?: string };

const RUBRIC = [{ name: "says_answer", kind: "regex", pattern: "answer" }];

describe("recipe evals= on checkpoints", () => {
  let h: EvalHarness;

  afterEach(async () => {
    await h.close();
  });

  const startRun = async (evals: unknown[], loggers?: unknown[]) => {
    await seedDataset(h.t, "support", sftRecords(20) as never);
    await seedDataset(h.t, "holdout", qaRecords(3));

    return h.t.json<Json & { resolved_config: Record<string, unknown> }>(
      "/v1/runs",
      {
        body: {
          dataset: "support",
          name: "support-sft",
          recipe: {
            kind: "sft",
            model: "test/tiny-qwen3",
            evals,
            ...(loggers ? { loggers } : {}),
          },
        },
      },
    );
  };

  it("pins the evals, scores each servable checkpoint and reports the results", async () => {
    h = await makeEvalHarness();
    const plan = await h.t.json<{ warnings: string[] }>("/v1/runs/plan", {
      body: {
        dataset: "support",
        name: "x",
        recipe: {
          kind: "sft",
          model: "test/tiny-qwen3",
          evals: [{ dataset: "holdout", rubric: RUBRIC }],
        },
      },
    });
    expect(plan.status).toBe(404); // the datasets don't exist yet

    await h.t.json("/v1/integrations", {
      body: { provider: "mlflow", host: "http://mlflow.internal:5000" },
    });
    const run = await startRun(
      [{ dataset: "holdout", rubric: RUBRIC, limit: 2 }],
      [{ kind: "mlflow" }],
    );
    expect(run.status).toBe(202);
    expect(run.body.resolved_config.checkpoint_evals).toEqual([
      {
        name: "holdout",
        dataset: "holdout",
        dataset_version: 1,
        rubric: [{ ...RUBRIC[0], weight: 1 }],
        limit: 2,
      },
    ]);
    expect(run.body.resolved_config.loggers).toEqual([
      { kind: "mlflow", integration: "mlflow" },
    ]);
    expect(run.body.checkpoint_evals).toEqual([]);

    const worker = new FakeWorker(h.t);
    const job = (await worker.claim())!;
    const served = await worker.checkpoint(job, 2, "ckpt-2", {
      format: "peft_lora",
    });
    expect(served.status).toBe(201);
    // A retried registration queues nothing new.
    await worker.checkpoint(job, 2, "ckpt-2", { format: "peft_lora" });
    await worker.checkpoint(job, 4, "ckpt-4", { format: "reference" });

    await h.worker.drain();
    // The eval asked the inference endpoint for the checkpoint by id.
    const ckptId = String(served.body.id);
    expect(h.fake.requests.filter((r) => r.model === ckptId)).toHaveLength(2);

    const got = await h.t.json<{
      checkpoint_evals: Array<Record<string, unknown>>;
    }>(`/v1/runs/${run.body.id}`);
    const results = got.body.checkpoint_evals;
    expect(results).toHaveLength(2);
    expect(results.find((r) => r.step === 2)).toMatchObject({
      name: "holdout",
      checkpoint_id: ckptId,
      status: "completed",
      score: 1,
      dataset_version: 1,
      error: null,
    });
    expect(results.find((r) => r.step === 4)).toMatchObject({
      status: "failed",
      eval_id: null,
      score: null,
    });
    expect(String(results.find((r) => r.step === 4)?.error)).toContain(
      "can't serve",
    );

    const evalId = String(results.find((r) => r.step === 2)?.eval_id);
    const ev = await h.t.json<Json>(`/v1/evals/${evalId}`);
    expect(ev.body).toMatchObject({ models: [ckptId], temperature: 0 });

    const events = await h.t.deps.store.jobs.listEvents(
      String(run.body.id),
      "checkpoint_eval:holdout",
      0,
      10,
    );
    expect(events.map((e) => e.step).sort()).toEqual([2, 4]);

    // The final eval report carries them too.
    await worker.complete(
      job,
      {
        status: "completed",
        tokens_processed: 100,
        manifest: {},
        eval_report: evalReport({}),
      },
      "artifact",
    );
    const done = await h.t.json<{
      eval_report: { checkpoint_evals?: unknown[] };
    }>(`/v1/runs/${run.body.id}`);
    expect(done.body.eval_report.checkpoint_evals).toHaveLength(2);
  });

  it("rejects code scorers, duplicate names and unservable setups", async () => {
    h = await makeEvalHarness();
    const code = await startRun([
      { dataset: "holdout", rubric: [{ name: "mine", kind: "code" }] },
    ]);
    expect(code.status).toBe(422);
    expect(code.body.code).toBe("checkpoint_eval_code_scorer");

    const dup = await h.t.json<Json>("/v1/runs/plan", {
      body: {
        dataset: "support",
        name: "x",
        recipe: {
          kind: "sft",
          model: "test/tiny-qwen3",
          evals: [{ dataset: "holdout" }, { dataset: "holdout" }],
        },
      },
    });
    expect(dup.body.code).toBe("duplicate_checkpoint_eval");

    const ok = await h.t.json<{ warnings: string[] }>("/v1/runs/plan", {
      body: {
        dataset: "support",
        name: "x",
        recipe: {
          kind: "sft",
          model: "test/tiny-qwen3",
          evals: [
            { dataset: "holdout" },
            { dataset: "holdout", name: "again" },
          ],
        },
      },
    });
    expect(ok.status).toBe(200);
    expect(ok.body.warnings.join(" ")).toContain("recipe.evals run 2 eval(s)");

    const t = await makeTestApp();
    try {
      await seedDataset(t, "support", sftRecords(20) as never);
      await seedDataset(t, "holdout", qaRecords(3));
      const none = await t.json<Json>("/v1/runs/plan", {
        body: {
          dataset: "support",
          name: "x",
          recipe: {
            kind: "sft",
            model: "test/tiny-qwen3",
            evals: [{ dataset: "holdout" }],
          },
        },
      });
      expect(none.status).toBe(501);
      expect(none.body.code).toBe("inference_unavailable");
    } finally {
      await t.close();
    }
  });
});

describe("recipe loggers=", () => {
  const recipe = {
    kind: "sft",
    model: "test/tiny-qwen3",
    loggers: [
      { kind: "wandb", project: "support", integration: "wandb-key" },
      { kind: "mlflow" },
    ],
  };

  const connect = async (t: TestApp, body: Record<string, unknown>) => {
    const res = await t.json("/v1/integrations", { body });
    expect(res.status).toBe(201);
    return String(res.body.id);
  };

  it("hands the worker each logger with its integration's host and key", async () => {
    const t = await makeTestApp({
      secrets: createSecretsCipher({ key: randomBytes(32).toString("base64") }),
    });
    try {
      await seedDataset(t, "support", sftRecords(20) as never);
      await connect(t, {
        provider: "wandb",
        name: "wandb-key",
        credentials: { api_key: "wandb-secret-value" },
      });
      await connect(t, {
        provider: "mlflow",
        host: "http://mlflow.internal:5000",
      });
      const missing = await t.json("/v1/runs/plan", {
        body: {
          dataset: "support",
          name: "x",
          recipe: {
            ...recipe,
            loggers: [
              { kind: "wandb", project: "x", integration: "missing-key" },
            ],
          },
        },
      });
      expect([missing.status, missing.body.code]).toEqual([
        422,
        "integration_not_found",
      ]);
      const run = await t.json<{
        id: string;
        resolved_config: { loggers: unknown[] };
      }>("/v1/runs", { body: { dataset: "support", name: "x", recipe } });
      expect(run.status).toBe(202);
      // Neither the key nor the integration's id appears on the public run.
      expect(JSON.stringify(run.body)).not.toContain("wandb-secret-value");
      expect(JSON.stringify(run.body)).not.toContain("integration_id");
      expect(run.body.resolved_config.loggers).toEqual([
        { kind: "wandb", project: "support", integration: "wandb-key" },
        { kind: "mlflow", integration: "mlflow" },
      ]);
      const job = (await new FakeWorker(t).claim()) as unknown as {
        loggers: unknown[];
      };
      expect(job.loggers).toEqual([
        {
          kind: "wandb",
          project: "support",
          host: "https://api.wandb.ai",
          api_key: "wandb-secret-value",
        },
        { kind: "mlflow", tracking_uri: "http://mlflow.internal:5000" },
      ]);
    } finally {
      await t.close();
    }
  });

  it("resolves a logger's integration by default, holds it while the run is unfinished, and drops a deleted one (r8 P1-2)", async () => {
    const t = await makeTestApp({
      secrets: createSecretsCipher({ key: randomBytes(32).toString("base64") }),
    });
    try {
      await seedDataset(t, "support", sftRecords(20) as never);
      const plan = (loggers: unknown[]) =>
        t.json<{ code?: string; integrations?: string[] }>("/v1/runs/plan", {
          body: {
            dataset: "support",
            name: "x",
            recipe: { kind: "sft", model: "test/tiny-qwen3", loggers },
          },
        });
      const wandb = [{ kind: "wandb", project: "support" }];

      // None, then one (the default), then several (422 listing them).
      const none = await plan(wandb);
      expect([none.status, none.body.code]).toEqual([
        422,
        "integration_required",
      ]);
      await connect(t, {
        provider: "huggingface",
        name: "hf-token",
        credentials: { token: "hf_FAKE_TOKEN" },
      });
      const wrong = await plan([{ ...wandb[0], integration: "hf-token" }]);
      expect([wrong.status, wrong.body.code]).toEqual([
        422,
        "integration_provider_mismatch",
      ]);
      await connect(t, {
        provider: "wandb",
        name: "wandb-a",
        credentials: { api_key: "wandb-a-key" },
      });
      expect((await plan(wandb)).status).toBe(200);
      await connect(t, {
        provider: "wandb",
        name: "wandb-b",
        credentials: { api_key: "wandb-b-key" },
      });
      const several = await plan(wandb);
      expect([several.status, several.body.code]).toEqual([
        422,
        "integration_ambiguous",
      ]);
      expect(several.body.integrations?.sort()).toEqual(["wandb-a", "wandb-b"]);

      // A queued run holds its integration...
      const mlflowId = await connect(t, {
        provider: "mlflow",
        host: "http://mlflow.internal:5000",
        credentials: { token: "mlflow-secret" },
      });
      const run = await t.json<{ id: string }>("/v1/runs", {
        body: {
          dataset: "support",
          name: "x",
          recipe: {
            kind: "sft",
            model: "test/tiny-qwen3",
            loggers: [{ kind: "mlflow" }],
          },
        },
      });
      expect(run.status).toBe(202);
      const del = await t.json<{
        code: string;
        used_by: { count: number; runs: Array<{ id: string; name: string }> };
      }>("/v1/integrations/mlflow", { method: "DELETE" });
      expect([del.status, del.body.code]).toEqual([409, "integration_in_use"]);
      expect(del.body.used_by.runs).toEqual([{ id: run.body.id, name: "x" }]);

      // ...and if it goes anyway (on Cloud, from the console), the worker
      // gets the run without that logger and never its key.
      await t.deps.store.integrations.delete("ws_a", mlflowId);
      const job = (await new FakeWorker(t).claim()) as unknown as {
        loggers: unknown[];
      };
      expect(job.loggers).toEqual([]);
      expect(JSON.stringify(job)).not.toContain("mlflow-secret");
    } finally {
      await t.close();
    }
  });

  it("works without a secrets key for integrations that hold no credentials", async () => {
    const t = await makeTestApp();
    try {
      await seedDataset(t, "support", sftRecords(20) as never);
      const keyed = await t.json("/v1/integrations", {
        body: { provider: "wandb", credentials: { api_key: "k" } },
      });
      expect([keyed.status, keyed.body.code]).toEqual([
        501,
        "secrets_unavailable",
      ]);
      await connect(t, {
        provider: "mlflow",
        host: "http://mlflow.internal:5000",
      });
      const loggers = [{ kind: "mlflow" }];
      expect(
        (
          await t.json("/v1/runs", {
            body: {
              dataset: "support",
              name: "x",
              recipe: { kind: "sft", model: "test/tiny-qwen3", loggers },
            },
          })
        ).status,
      ).toBe(202);
      const job = (await new FakeWorker(t).claim()) as unknown as {
        loggers: unknown[];
      };
      expect(job.loggers).toEqual([
        { kind: "mlflow", tracking_uri: "http://mlflow.internal:5000" },
      ]);
    } finally {
      await t.close();
    }
  });
});
