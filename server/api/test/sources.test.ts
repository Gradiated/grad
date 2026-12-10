import { settleFolds } from "./fixtures/fold-worker.js";
import { randomBytes } from "node:crypto";
import { readFileSync } from "node:fs";

import pg from "pg";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import type { TracesAdapter } from "../src/adapters.js";
import { SOURCE_FILTER_KEYS } from "../src/contracts.js";
import { createSecretsCipher } from "../src/secrets.js";
import {
  MAX_BACKOFF_SECONDS,
  nextScheduledSync,
  PAUSE_AFTER_FAILURES,
} from "../src/services/sources.js";
import {
  ADMIN_KEY,
  makeTestApp,
  WORKSPACE_A,
  type TestApp,
} from "./fixtures/app.js";
import { fileSchemaName, postgresUrl, sql } from "./fixtures/postgres.js";
import {
  createSftRun,
  FakeWorker,
  type ClaimedJob,
} from "./fixtures/worker.js";

describe("source filter keys", () => {
  it("match the trainer's providers (tests/fixtures/wire/source-filter-keys.json)", () => {
    const wire = JSON.parse(
      readFileSync(
        new URL(
          "../../../tests/fixtures/wire/source-filter-keys.json",
          import.meta.url,
        ),
        "utf8",
      ),
    ) as { providers: Record<string, string[]> };
    expect(SOURCE_FILTER_KEYS).toEqual(wire.providers);
  });
});

describe("nextScheduledSync", () => {
  const at = new Date("2026-11-27T10:07:00Z");
  const after = (schedule: string, failures: number) =>
    nextScheduledSync(schedule, at, failures);

  it("doubles the interval per consecutive failure, capped at an hour", () => {
    expect(after("*/15 * * * *", 0)).toBe("2026-11-27T10:15:00.000Z");
    expect(after("*/15 * * * *", 1)).toBe("2026-11-27T10:37:00.000Z");
    expect(after("*/15 * * * *", 2)).toBe("2026-11-27T11:07:00.000Z");
    expect(after("*/15 * * * *", 9)).toBe("2026-11-27T11:07:00.000Z");
    expect(after("* * * * *", 1)).toBe("2026-11-27T10:09:00.000Z");
    expect(after("* * * * *", 3)).toBe("2026-11-27T10:15:00.000Z");
    expect(MAX_BACKOFF_SECONDS).toBe(3600);
  });

  it("never fires sooner than the schedule itself, and not without one", () => {
    expect(after("0 9 * * *", 5)).toBe("2026-11-28T09:00:00.000Z");
    expect(nextScheduledSync(null, at, 3)).toBeNull();
    expect(nextScheduledSync("not a cron", at, 0)).toBeNull();
  });
});

const KEY = "pk-lf-test:sk-lf-very-secret";
const LANGFUSE = { kind: "langfuse", integration: "langfuse-prod" };

/** The Langfuse integration the sources read through (KEY as typed fields). */
const connectLangfuse = async (t: TestApp) => {
  const res = await t.json("/v1/integrations", {
    body: {
      provider: "langfuse",
      name: "langfuse-prod",
      credentials: {
        public_key: "pk-lf-test",
        secret_key: "sk-lf-very-secret",
      },
    },
  });
  expect(res.status).toBe(201);

  return res;
};

const record = (id: string) => ({
  id,
  messages: [
    { role: "user", content: `q ${id}` },
    { role: "assistant", content: `a ${id}` },
  ],
  metadata: { model: "acme/support" },
});

describe("integration credentials", () => {
  let t: TestApp;

  afterEach(async () => t.close());

  it("answers 501 secrets_unavailable without GRAD_SECRETS_KEY", async () => {
    t = await makeTestApp();
    const res = await t.json("/v1/integrations", {
      body: { provider: "huggingface", credentials: { token: "hf_x" } },
    });
    expect(res.status).toBe(501);
    expect(res.body.code).toBe("secrets_unavailable");
    expect((await t.json("/v1/integrations")).body).toEqual({
      data: [],
      next_cursor: null,
    });
  });

  it("stores credentials sealed, never returns them, and scopes them to a workspace", async () => {
    t = await makeTestApp({
      secrets: createSecretsCipher({ key: randomBytes(32).toString("base64") }),
    });

    const set = await connectLangfuse(t);
    expect(set.body).toMatchObject({
      name: "langfuse-prod",
      workspace_id: "ws_a",
      provider: "langfuse",
      host: "https://cloud.langfuse.com",
    });
    expect(JSON.stringify(set.body)).not.toContain("sk-lf");
    expect(JSON.stringify(set.body)).not.toContain("allowed_hosts");

    const rotated = await t.json("/v1/integrations/langfuse-prod", {
      method: "PATCH",
      body: { credentials: { secret_key: "sk-lf-other" } },
    });
    expect(rotated.status).toBe(200);
    const id = String(set.body.id);
    expect(
      await t.services.integrations.credentials("ws_a", id, { use: "test" }),
    ).toMatchObject({ value: "pk-lf-test:sk-lf-other" });

    const listed = await t.json<{ data: Array<Record<string, unknown>> }>(
      "/v1/integrations",
    );
    expect(listed.body.data.map((s) => s.name)).toEqual(["langfuse-prod"]);
    expect(JSON.stringify(listed.body)).not.toContain("sk-lf-other");
    expect((await t.json("/v1/integrations/langfuse-prod")).body.name).toBe(
      "langfuse-prod",
    );

    const other = await t.mintKey("ws_b", ["admin"]);
    expect(
      (await t.json("/v1/integrations/langfuse-prod", { token: other })).status,
    ).toBe(404);
    const reader = await t.mintKey("ws_a", ["datasets:write"]);
    expect((await t.json("/v1/integrations", { token: reader })).status).toBe(
      403,
    );
    expect(
      (
        await t.json("/v1/integrations", {
          token: reader,
          body: { provider: "huggingface", credentials: { token: "b" } },
        })
      ).status,
    ).toBe(403);

    expect(
      (
        await t.json("/v1/integrations", {
          body: {
            provider: "huggingface",
            name: "Bad Name",
            credentials: { token: "v" },
          },
        })
      ).status,
    ).toBe(422);
    expect(
      (await t.json("/v1/integrations/langfuse-prod", { method: "DELETE" }))
        .status,
    ).toBe(204);
    expect(
      (await t.json("/v1/integrations/langfuse-prod", { method: "DELETE" }))
        .status,
    ).toBe(404);
  });
});

describe("sources", () => {
  let t: TestApp;
  let worker: FakeWorker;
  let pulls: Array<Parameters<TracesAdapter["pull"]>[0]>;

  const setup = async (traces: TracesAdapter | null = null) => {
    pulls = [];
    t = await makeTestApp({
      secrets: createSecretsCipher({ key: randomBytes(32).toString("base64") }),
      traces,
    });
    worker = new FakeWorker(t);
    await connectLangfuse(t);
  };

  beforeEach(async () => setup());
  afterEach(async () => t.close());

  const addSource = async (
    body: Record<string, unknown> = { provider: LANGFUSE },
  ) =>
    t.json<Record<string, unknown> & { id: string }>(
      "/v1/datasets/support-prod/sources",
      { body },
    );

  const claimImport = async (): Promise<ClaimedJob> => {
    // A sync waits in the queue while its dataset's last version folds.
    await settleFolds(t.deps.store);
    const job = await worker.claim({ kinds: ["import"] });
    if (!job) throw new Error("expected an import job");
    return job;
  };

  const finish = async (
    job: ClaimedJob,
    ids: string[],
    watermark: Record<string, unknown> | null,
    seq = 0,
  ) => {
    if (ids.length > 0) {
      const posted = await worker.records(job, seq, ids.map(record));
      expect(posted.status).toBe(200);
    }
    return worker.complete(job, {
      status: "completed",
      import_summary: { watermark },
    });
  };

  it("validates providers, integrations, projects and schedules with typed errors", async () => {
    const codes = async (body: Record<string, unknown>) => {
      const res = await addSource(body);
      return [res.status, res.body.code];
    };

    expect(
      await codes({
        provider: { kind: "helicone", integration: "langfuse-prod" },
      }),
    ).toEqual([422, "source_provider_unsupported"]);
    expect(await codes({ provider: { kind: "gradiated" } })).toEqual([
      501,
      "source_unavailable",
    ]);
    expect(await codes({ provider: {} })).toEqual([
      422,
      "source_provider_required",
    ]);
    expect(
      await codes({ provider: { kind: "langfuse", integration: "missing" } }),
    ).toEqual([422, "integration_not_found"]);
    expect(await codes({ provider: { integration: "missing" } })).toEqual([
      422,
      "integration_not_found",
    ]);
    expect(await codes({ provider: { kind: "langsmith" } })).toEqual([
      422,
      "integration_required",
    ]);
    expect(
      await codes({
        provider: { kind: "langsmith", integration: "langfuse-prod" },
      }),
    ).toEqual([422, "integration_provider_mismatch"]);
    expect(
      await codes({
        provider: { kind: "braintrust", integration: "langfuse-prod" },
      }),
    ).toEqual([422, "source_project_required"]);
    expect(
      await codes({
        provider: { kind: "posthog", integration: "langfuse-prod" },
      }),
    ).toEqual([422, "source_project_required"]);
    expect(
      await codes({
        provider: {
          kind: "posthog",
          integration: "langfuse-prod",
          project: "not-a-number",
        },
      }),
    ).toEqual([422, "source_project_invalid"]);
    expect(
      (
        await addSource({
          provider: { ...LANGFUSE, host: "https://x.example" },
        })
      ).status,
    ).toBe(422);
    expect(await codes({ provider: LANGFUSE, schedule: "every hour" })).toEqual(
      [422, "invalid_schedule"],
    );

    // Arize Phoenix was dropped; an integration that isn't a trace source
    // (MLflow) can't feed one either.
    expect(await codes({ provider: { kind: "phoenix" } })).toEqual([
      422,
      "source_provider_removed",
    ]);
    expect(
      (
        await t.json("/v1/integrations", {
          body: { provider: "mlflow", host: "http://mlflow.internal:5000/" },
        })
      ).status,
    ).toBe(201);
    expect(await codes({ provider: { integration: "mlflow" } })).toEqual([
      422,
      "source_provider_unsupported",
    ]);

    // The only Langfuse integration is the default.
    const byDefault = await addSource({ provider: { kind: "langfuse" } });
    expect(byDefault.status).toBe(201);
    expect(byDefault.body.provider).toMatchObject({
      kind: "langfuse",
      integration: "langfuse-prod",
    });
  });

  it("sends credentials only to their integration's host: no exfiltration through a source, import or host change (r8 P1-2)", async () => {
    // The admin connects Hugging Face for imports.
    const hf = await t.json("/v1/integrations", {
      body: {
        provider: "huggingface",
        name: "hf",
        credentials: { token: "hf_FAKE_TOKEN_VALUE" },
      },
    });
    expect(hf.status).toBe(201);
    expect(hf.body.host).toBe("https://huggingface.co");

    // A key that may only write sources can use an integration, but never
    // read it, and a source can't point its credentials anywhere else.
    const member = await t.mintKey("ws_a", ["sources:write"]);
    const created = await t.json<{ id: string }>(
      "/v1/datasets/member/sources",
      { token: member, body: { provider: LANGFUSE } },
    );
    expect(created.status).toBe(201);
    expect(JSON.stringify(created.body)).not.toContain("sk-lf");
    expect((await t.json("/v1/integrations", { token: member })).status).toBe(
      403,
    );
    expect(
      (await t.json("/v1/integrations/hf", { token: member })).status,
    ).toBe(403);
    const exfil = await t.json("/v1/datasets/exfil/sources", {
      token: member,
      body: { provider: { ...LANGFUSE, host: "https://attacker.example" } },
    });
    expect(exfil.status).toBe(422);
    expect(
      (
        await t.json("/v1/integrations/langfuse-prod", {
          token: member,
          method: "PATCH",
          body: { host: "https://attacker.example" },
        })
      ).status,
    ).toBe(403);

    // HF imports take only a huggingface integration.
    const hfWithLf = await t.json("/v1/datasets/d/imports", {
      body: {
        source: { kind: "hf", repo: "org/data", integration: "langfuse-prod" },
      },
    });
    expect([hfWithLf.status, hfWithLf.body.code]).toEqual([
      422,
      "integration_provider_mismatch",
    ]);

    // Moving an integration to another host needs its credentials again.
    const moved = await t.json("/v1/integrations/langfuse-prod", {
      method: "PATCH",
      body: { host: "https://attacker.example" },
    });
    expect([moved.status, moved.body.code]).toEqual([
      422,
      "integration_credentials_required",
    ]);
    const partial = await t.json("/v1/integrations/langfuse-prod", {
      method: "PATCH",
      body: {
        host: "https://langfuse.internal:3000",
        credentials: { secret_key: "sk-lf-only" },
      },
    });
    expect([partial.status, partial.body.code]).toEqual([
      422,
      "integration_credentials_invalid",
    ]);

    // The claim hands the worker the integration's host and key, and the
    // service refuses any other destination.
    await t.json(`/v1/sources/${created.body.id}/sync`, { body: {} });
    const job = await claimImport();
    expect(job.import?.source).toMatchObject({
      host: "https://cloud.langfuse.com",
      secret: KEY,
    });
    const id = String((await t.json("/v1/integrations/langfuse-prod")).body.id);
    await expect(
      t.services.integrations.credentials("ws_a", id, {
        use: "test",
        url: "https://attacker.example",
      }),
    ).rejects.toMatchObject({ code: "integration_host_not_allowed" });
  });

  it("creates once per Idempotency-Key and lists by dataset", async () => {
    const headers = { "Idempotency-Key": "src-key" };
    const body = { provider: LANGFUSE, schedule: "*/15 * * * *" };
    const a = await t.json<{ id: string; next_sync_at: string }>(
      "/v1/datasets/support-prod/sources",
      { body, headers },
    );
    const b = await t.json<{ id: string }>(
      "/v1/datasets/support-prod/sources",
      { body, headers },
    );
    expect(a.status).toBe(201);
    expect(b.headers.get("Idempotent-Replayed")).toBe("true");
    expect(b.body.id).toBe(a.body.id);
    expect(Date.parse(a.body.next_sync_at)).toBeGreaterThan(
      t.clock.now().getTime(),
    );

    await t.json("/v1/datasets/other/sources", {
      body: { provider: LANGFUSE },
    });
    const mine = await t.json<{ data: Array<{ id: string }> }>(
      "/v1/sources?dataset=support-prod",
    );
    expect(mine.body.data.map((s) => s.id)).toEqual([a.body.id]);
    expect(
      (await t.json<{ data: unknown[] }>("/v1/sources")).body.data,
    ).toHaveLength(2);
    expect(
      (await t.json<{ data: unknown[] }>("/v1/sources?dataset=nope")).body.data,
    ).toHaveLength(0);

    // The integration can't go while a source reads through it.
    const del = await t.json<{
      code: string;
      used_by: { count: number; sources: Array<{ id: string }> };
    }>("/v1/integrations/langfuse-prod", { method: "DELETE" });
    expect([del.status, del.body.code]).toEqual([409, "integration_in_use"]);
    expect(del.body.used_by.count).toBe(2);
    expect(del.body.used_by.sources.map((s) => s.id)).toContain(a.body.id);
  });

  it("syncs as an import job: credentials at claim only, one sync at a time, watermark on completion", async () => {
    const source = (await addSource()).body;

    const sync = await t.json<{
      id: string;
      status: string;
      source: Record<string, unknown>;
    }>(`/v1/sources/${source.id}/sync`, { body: {} });
    expect(sync.status).toBe(202);
    expect(sync.body.source).toEqual({
      kind: "provider",
      source_id: source.id,
      provider: "langfuse",
      full: false,
    });
    const again = await t.json<{ id: string }>(
      `/v1/sources/${source.id}/sync`,
      { method: "POST" },
    );
    expect(again.body.id).toBe(sync.body.id);

    // A train-only claim never sees it; an import claim gets the plaintext key.
    expect(await worker.claim({ kinds: ["train"] })).toBeNull();
    const job = await claimImport();
    expect(job.import?.source).toMatchObject({
      kind: "provider",
      source_id: source.id,
      provider: "langfuse",
      host: "https://cloud.langfuse.com",
      secret: KEY,
      project: null,
      filters: {},
      sample_rate: 1,
      max_records: null,
      watermark: null,
      full: false,
    });

    const done = await finish(job, ["t1", "t2"], {
      traces: "2026-11-27T10:00:00Z",
      scores: "2026-11-27T10:00:00Z",
    });
    expect(done.status).toBe(200);
    const after = await t.json<Record<string, any>>(`/v1/sources/${source.id}`);
    expect(after.body.last_sync).toMatchObject({
      import_id: job.id,
      status: "completed",
      full: false,
      dataset_version: 1,
    });
    expect(after.body.last_synced_at).not.toBeNull();
    expect(JSON.stringify(after.body)).not.toContain("sk-lf");

    // Within a minute of the last start: that sync again, with Retry-After.
    t.clock.advanceSeconds(20);
    const soon = await t.json<{ id: string }>(`/v1/sources/${source.id}/sync`, {
      body: {},
    });
    expect(soon.status).toBe(202);
    expect(soon.body.id).toBe(job.id);
    expect(Number(soon.headers.get("retry-after"))).toBeGreaterThan(0);
    expect(Number(soon.headers.get("retry-after"))).toBeLessThanOrEqual(40);
    expect(sync.headers.get("retry-after")).toBeNull();

    // The next sync starts from the stored watermark.
    t.clock.advanceSeconds(61);
    await t.json(`/v1/sources/${source.id}/sync`, { body: {} });
    const second = await claimImport();
    expect(second.import?.source.watermark).toEqual({
      traces: "2026-11-27T10:00:00Z",
      scores: "2026-11-27T10:00:00Z",
    });

    // Score updates fold into their records on read; the old version is unchanged.
    const scored = await worker.records(second, 0, [
      {
        id: "t1",
        source: "langfuse",
        scores: { resolved: 1 },
        metadata: { score_update: true },
      },
    ]);
    expect(scored.status).toBe(200);
    const done2 = await worker.complete(second, {
      status: "completed",
      import_summary: { watermark: null },
    });
    // The sync committed version 2 (a failed completion would read as version 1).
    expect([done2.status, done2.body.import?.dataset_version]).toEqual([
      200, 2,
    ]);
    const page = await t.json<{
      total: number;
      data: Array<Record<string, unknown>>;
    }>("/v1/datasets/support-prod/records?limit=1");
    if (page.body.data[0]?.scores === undefined) {
      // A flake seen only on CI: fail with the dataset's fold state, to find its cause.
      const state = {
        dataset: await sql(
          `SELECT version, ready_version FROM grad_datasets WHERE name = 'support-prod'`,
        ),
        versions: await sql(
          `SELECT version, state, created_at FROM grad_dataset_versions ORDER BY version`,
        ),
        parts: await sql(
          `SELECT version, count, rows, key IS NOT NULL AS stored, settled_at FROM grad_dataset_parts ORDER BY id`,
        ),
        jobs: await sql(
          `SELECT id, kind, status, attempt, payload->>'op' AS op, payload->>'dataset_id' AS dataset_id, last_error
           FROM grad_jobs WHERE kind IN ('dataset', 'import') ORDER BY id`,
        ),
      };
      throw new Error(
        `stale read after the second sync: ${JSON.stringify(state)}`,
      );
    }
    expect(page.body.total).toBe(2);
    expect(page.body.data).toEqual([
      { ...record("t1"), scores: { resolved: 1 } },
    ]);
    const v1 = await t.json<{ data: Array<Record<string, unknown>> }>(
      "/v1/datasets/support-prod/records?version=1",
    );
    expect(v1.body.data.map((r) => r.scores)).toEqual([undefined, undefined]);
    // A null watermark keeps the stored one.
    t.clock.advanceSeconds(61);
    await t.json(`/v1/sources/${source.id}/sync`, { body: {} });
    const third = await claimImport();
    expect(third.import?.source.watermark).toEqual({
      traces: "2026-11-27T10:00:00Z",
      scores: "2026-11-27T10:00:00Z",
    });

    // A failed sync keeps it, so the retry replays the same window.
    await worker.complete(third, { status: "failed", error: "boom" });
    expect(
      (await t.json<Record<string, any>>(`/v1/sources/${source.id}`)).body
        .last_sync.status,
    ).toBe("failed");
    t.clock.advanceSeconds(61);
    await t.json(`/v1/sources/${source.id}/sync`, { body: { full: true } });
    const full = await claimImport();
    expect(full.import?.source).toMatchObject({ full: true, watermark: null });
    await finish(full, ["t1"], {
      traces: "2026-11-27T11:00:00Z",
      scores: "2026-11-27T11:00:00Z",
    });
    t.clock.advanceSeconds(61);
    await t.json(`/v1/sources/${source.id}/sync`, { body: {} });
    const quiet = await claimImport();
    expect(quiet.import?.source.watermark).toEqual({
      traces: "2026-11-27T11:00:00Z",
      scores: "2026-11-27T11:00:00Z",
    });
    // A sync that finds nothing new adds no empty version.
    const before = (
      await t.json<{ version: number }>("/v1/datasets/support-prod")
    ).body.version;
    const nothing = await finish(quiet, [], null);
    expect(nothing.body.import).toMatchObject({
      imported_count: 0,
      dataset_version: before,
    });
    expect(
      (await t.json<{ version: number }>("/v1/datasets/support-prod")).body
        .version,
    ).toBe(before);
  });

  it("continues a sync whose batch stopped early and refuses repairs it can't queue", async () => {
    const source = (await addSource()).body;
    const path = `/v1/sources/${source.id}/sync`;
    await t.json(path, { body: {} });
    const job = await claimImport();
    const repair = {
      from: "2026-12-01T09:00:00Z",
      to: "2026-12-01T10:00:00Z",
    };
    // A repair asked for while a sync runs is refused, not answered with that job.
    const busy = await t.json<{ code: string }>(path, { body: repair });
    expect(busy.status).toBe(409);
    expect(busy.body.code).toBe("source_sync_active");

    expect((await worker.records(job, 0, [record("early")])).status).toBe(200);
    const sync = {
      fetched_traces: 1,
      fetched_scores: 0,
      new_rows: 1,
      updated_rows: 0,
      deferred_rows: 0,
      filtered_rows: 0,
      sampled_out_rows: 0,
      capped_rows: 0,
      error_count: 0,
      from: null,
      to: "2026-12-01T10:00:00Z",
      reconciled_from: null,
      checkpoint: { forward_batch: { trace_cursor: "2" } },
      has_more: true,
    };
    const done = await worker.complete(job, {
      status: "completed",
      import_summary: {
        watermark: sync.checkpoint,
        dataset_version: job.import?.source.dataset_version,
        sync,
      },
    });
    expect(done.status).toBe(200);
    // The rest of the batch is queued at once, inside the cooldown.
    const next = await claimImport();
    expect(next.id).not.toBe(job.id);
    expect(next.import?.source).toMatchObject({
      full: false,
      watermark: sync.checkpoint,
    });
    expect(next.import?.source.from ?? null).toBeNull();

    const last = await worker.complete(next, {
      status: "completed",
      import_summary: {
        watermark: { traces: "2026-12-01T10:00:00Z" },
        dataset_version: next.import?.source.dataset_version,
        sync: { ...sync, new_rows: 0, has_more: false },
      },
    });
    expect(last.status).toBe(200);
    expect(await worker.claim({ kinds: ["import"] })).toBeNull();
    const cooling = await t.json<{ code: string }>(path, { body: repair });
    expect(cooling.status).toBe(409);
    expect(cooling.body.code).toBe("source_sync_cooldown");
    t.clock.advanceSeconds(61);
    expect((await t.json(path, { body: repair })).status).toBe(202);
  });

  it("fences sparse source publication to its snapshot and keeps no-op versions unchanged", async () => {
    const source = (await addSource()).body;
    const path = `/v1/sources/${source.id}/sync`;
    const queued = await t.json(path, { body: {} });
    expect(queued.body.sync_request).toEqual({
      disposition: "queued",
      retry_after_seconds: null,
    });
    const job = await claimImport();
    expect(job.import?.source.dataset_version).toBe(0);
    expect(
      (await worker.records(job, 0, [record("provider-first")])).status,
    ).toBe(200);
    // A push writes the same record meanwhile: the sync's merge is stale.
    const pushed = await t.json("/v1/datasets/support-prod/records", {
      body: {
        records: [{ ...record("provider-first"), metadata: { by: "push" } }],
      },
    });
    expect(pushed.status).toBe(200);

    const sync = {
      fetched_traces: 1,
      fetched_scores: 0,
      new_rows: 1,
      updated_rows: 0,
      deferred_rows: 0,
      filtered_rows: 0,
      sampled_out_rows: 0,
      capped_rows: 0,
      error_count: 0,
      from: null,
      to: "2026-12-01T10:00:00Z",
      reconciled_from: null,
      checkpoint: { traces: "2026-12-01T10:00:00Z" },
      has_more: false,
    };
    const stale = await worker.complete(job, {
      status: "completed",
      import_summary: { watermark: sync.checkpoint, dataset_version: 0, sync },
    });
    expect(stale.status).toBe(409);
    expect(
      (
        await sql("SELECT watermark FROM grad_sources WHERE id = $1", [
          source.id,
        ])
      )[0]?.watermark,
    ).toBeNull();
    expect(
      (
        await sql(
          "SELECT version FROM grad_datasets WHERE name = 'support-prod'",
        )
      )[0]?.version,
    ).toBe(1);

    await worker.complete(job, { status: "abandoned", reason: "worker_error" });
    t.clock.advanceSeconds(61);
    const retried = await claimImport();
    expect(retried.id).toBe(job.id);
    expect(retried.import?.source.dataset_version).toBe(1);
    expect(
      (await worker.records(retried, 0, [record("provider-first")])).status,
    ).toBe(200);
    const applied = await worker.complete(retried, {
      status: "completed",
      import_summary: { watermark: sync.checkpoint, dataset_version: 1, sync },
    });
    expect(applied.status).toBe(200);
    // Its counts, without the checkpoint (cursors and capped ids stay internal).
    const { checkpoint: _checkpoint, ...counts } = sync;
    expect(applied.body.import).toMatchObject({
      imported_count: 1,
      dataset_version: 2,
      sync: counts,
    });
    expect(applied.body.import?.sync).not.toHaveProperty("checkpoint");
    expect(
      (
        await sql("SELECT watermark FROM grad_sources WHERE id = $1", [
          source.id,
        ])
      )[0]?.watermark,
    ).toEqual(sync.checkpoint);

    t.clock.advanceSeconds(61);
    await t.json(path, { body: {} });
    const identical = await claimImport();
    const noop = await worker.complete(identical, {
      status: "completed",
      import_summary: { dataset_version: 2, sync: { ...sync, new_rows: 0 } },
    });
    expect(noop.status).toBe(200);
    expect(noop.body.import).toMatchObject({
      imported_count: 0,
      dataset_version: null,
    });
    expect(
      (
        await sql(
          "SELECT version FROM grad_datasets WHERE name = 'support-prod'",
        )
      )[0]?.version,
    ).toBe(2);
  });

  it("commits a sync that staged nothing over writes since its pin, unless one was a reset", async () => {
    const source = (await addSource()).body;
    const dataset = await t.deps.store.datasets.get(
      WORKSPACE_A,
      "support-prod",
    );
    // Writes no rebase can read ids from: legacy JSONL parts.
    const legacy = (name: string, resets: boolean) =>
      t.deps.store.datasets.appendVersion({
        datasetId: dataset!.id,
        parts: [
          {
            key: `ws/${WORKSPACE_A}/datasets/${name}.jsonl.gz`,
            count: 1,
            resets,
            sha256: "0".repeat(64),
            bytes: 1,
            format: "jsonl",
            rows: 1,
            updates: 0,
            min_ts: null,
            max_ts: null,
            score_names: [],
          },
        ],
      });
    const emptySync = (job: ClaimedJob) =>
      worker.complete(job, {
        status: "completed",
        import_summary: {
          dataset_version: 0,
          sync: { ...SYNC_STATS, new_rows: 0 },
        },
      });

    await t.json(`/v1/sources/${source.id}/sync`, { body: {} });
    const first = await claimImport();
    await legacy("appended", false);
    const done = await emptySync(first);
    expect([done.status, done.body.import?.status]).toEqual([200, "completed"]);

    // A reset since the pin dropped what the sync read: the rebase can't be
    // decided, so the sync fails without counting against the source.
    t.clock.advanceSeconds(61);
    await t.json(`/v1/sources/${source.id}/sync`, { body: {} });
    t.clock.advanceSeconds(601);
    const second = (await worker.claim({ kinds: ["import"] }))!;
    expect(second.import?.source.dataset_version).toBe(0);
    await legacy("reset", true);
    const busy = await emptySync(second);
    expect([busy.status, busy.body.import?.status]).toEqual([200, "failed"]);
    expect(busy.body.import?.error).toContain("changed too much");
    expect(await getSource(source.id)).toMatchObject({
      consecutive_failures: 0,
      status: "active",
    });
  });

  it("fails a sync whose dataset kept changing uncounted, and says what reruns it", async () => {
    const source = (await addSource()).body;
    const path = `/v1/sources/${source.id}/sync`;
    // Every attempt is handed back because the dataset changed meanwhile.
    const exhaust = async () => {
      let job = await claimImport();
      for (;;) {
        const done = await worker.complete(job, {
          status: "abandoned",
          reason: "worker_error",
          error: "the dataset changed during the sync",
          error_code: "source_dataset_busy",
        });
        if (done.body.import?.status === "failed") return done;
        job = await claimImport();
      }
    };

    t.clock.advanceSeconds(61);
    await t.json(path, { body: { full: true } });
    const full = await exhaust();
    expect(full.body.import?.error).toContain(
      "A full sync is the source's next sync",
    );
    expect(await getSource(source.id)).toMatchObject({
      consecutive_failures: 0,
      status: "active",
      pending_full: true,
      last_sync: { status: "failed" },
    });
    // The next sync is the full one again.
    t.clock.advanceSeconds(61);
    const next = await t.json<{ source: Record<string, unknown> }>(path, {
      body: {},
    });
    expect(next.body.source).toMatchObject({ full: true });
    await worker.complete(await claimImport(), {
      status: "completed",
      import_summary: { dataset_version: 0, sync: SYNC_STATS },
    });

    // A repair is rerun by hand.
    t.clock.advanceSeconds(61);
    await t.json(path, {
      body: { from: "2026-12-01T09:00:00Z", to: "2026-12-01T10:00:00Z" },
    });
    await exhaust();
    expect(await getSource(source.id)).toMatchObject({
      consecutive_failures: 0,
      last_error: expect.stringContaining("Run the same sync again."),
    });
  });

  it("fails a sync uncounted when too much was written since its pin to rebase it", async () => {
    const source = (await addSource()).body;
    await t.json(`/v1/sources/${source.id}/sync`, { body: {} });
    const job = await claimImport();
    await worker.records(job, 0, [record("synced")]);
    const dataset = await t.deps.store.datasets.get(
      WORKSPACE_A,
      "support-prod",
    );
    // More rows written since the pin than a rebase reads in a request.
    await t.deps.store.datasets.appendVersion({
      datasetId: dataset!.id,
      parts: [
        {
          key: `ws/${WORKSPACE_A}/datasets/big.parquet`,
          count: 200_001,
          resets: false,
          sha256: "1".repeat(64),
          bytes: 1,
          format: "parquet",
          rows: 200_001,
          updates: 0,
          min_ts: null,
          max_ts: null,
          score_names: [],
        },
      ],
    });
    const done = await worker.complete(job, {
      status: "completed",
      import_summary: {
        watermark: SYNC_STATS.checkpoint,
        dataset_version: 0,
        sync: SYNC_STATS,
      },
    });
    expect([done.status, done.body.import?.status]).toEqual([200, "failed"]);
    expect(await getSource(source.id)).toMatchObject({
      consecutive_failures: 0,
      status: "active",
      last_error:
        "The dataset changed too much during this sync to merge it safely. The source's next scheduled sync resumes it (run 'grad sources sync' again if it has no schedule).",
    });
    // The watermark stays, so the next sync fetches the same objects again.
    expect(
      (
        await sql("SELECT watermark FROM grad_sources WHERE id = $1", [
          source.id,
        ])
      )[0]?.watermark,
    ).toBeNull();
  });

  it("rebases again when a write lands between the rebase check and the commit", async () => {
    const source = (await addSource()).body;
    await t.json(`/v1/sources/${source.id}/sync`, { body: {} });
    const job = await claimImport();
    expect((await worker.records(job, 0, [record("synced")])).status).toBe(200);
    const dataset = await t.deps.store.datasets.get(
      WORKSPACE_A,
      "support-prod",
    );
    // The check finds the dataset unmoved; then another writer commits.
    const sources = t.services.sources;
    const check = sources.commitVersion;
    const checks: Array<{
      version: number;
      overlap: boolean;
      busy: boolean;
    }> = [];
    sources.commitVersion = async (...args) => {
      const result = await check(...args);
      checks.push(result);
      if (checks.length === 1) {
        await t.deps.store.datasets.appendVersion({
          datasetId: dataset!.id,
          parts: [],
        });
      }
      return result;
    };
    try {
      const done = await worker.complete(job, {
        status: "completed",
        import_summary: { dataset_version: 0, sync: SYNC_STATS },
      });
      expect(done.status).toBe(200);
      expect(done.body.import).toMatchObject({ dataset_version: 2 });
    } finally {
      sources.commitVersion = check;
    }
    expect(checks).toEqual([
      { version: 0, overlap: false, busy: false },
      { version: 1, overlap: false, busy: false },
    ]);
  });

  it("rebases a sync over writes to other records since its pinned version", async () => {
    const source = (await addSource()).body;
    await t.json(`/v1/sources/${source.id}/sync`, { body: {} });
    const job = await claimImport();
    expect(job.import?.source.dataset_version).toBe(0);
    // Another writer (a push here; another source or a score eval alike)
    // commits version 1 while the sync runs.
    const pushed = await t.json("/v1/datasets/support-prod/records", {
      body: { records: [record("pushed")] },
    });
    expect(pushed.status).toBe(200);
    await settleFolds(t.deps.store);
    // Lookups still read the pinned version.
    const lookup = await worker.call<{ records: Array<{ id: string }> }>(
      `/v1/trainer-jobs/${job.id}/source-records`,
      { ...worker.ref(job), version: 0, ids: ["pushed", "synced"] },
    );
    expect([lookup.status, lookup.body.records]).toEqual([200, []]);

    expect((await worker.records(job, 0, [record("synced")])).status).toBe(200);
    const done = await worker.complete(job, {
      status: "completed",
      import_summary: {
        dataset_version: 0,
        sync: {
          fetched_traces: 1,
          fetched_scores: 0,
          new_rows: 1,
          updated_rows: 0,
          deferred_rows: 0,
          filtered_rows: 0,
          sampled_out_rows: 0,
          capped_rows: 0,
          error_count: 0,
          from: null,
          to: "2026-12-01T10:00:00Z",
          reconciled_from: null,
          checkpoint: { traces: "2026-12-01T10:00:00Z" },
          has_more: false,
        },
      },
    });
    expect(done.status).toBe(200);
    expect(done.body.import).toMatchObject({
      status: "completed",
      dataset_version: 2,
    });
    await settleFolds(t.deps.store);
    const page = await t.json<{ data: Array<{ id: string }> }>(
      "/v1/datasets/support-prod/records",
    );
    expect(page.body.data.map((r) => r.id).sort()).toEqual([
      "pushed",
      "synced",
    ]);
  });

  it("counts merged records: score updates add none, a full sync restarts the count", async () => {
    const source = (await addSource()).body;
    const syncWith = async (
      records: Array<Record<string, unknown>>,
      full = false,
    ) => {
      t.clock.advanceSeconds(61);
      await t.json(`/v1/sources/${source.id}/sync`, { body: { full } });
      const job = await claimImport();
      await worker.records(job, 0, records);
      const done = await worker.complete(job, {
        status: "completed",
        import_summary: { watermark: null },
      });
      return done.body.import as unknown as { imported_count: number };
    };
    const dataset = async () =>
      (await t.json<{ record_count: number }>("/v1/datasets/support-prod")).body
        .record_count;
    const total = async () =>
      (
        await t.json<{ total: number }>(
          "/v1/datasets/support-prod/records?limit=1",
        )
      ).body.total;
    const update = (id: string) => ({
      id,
      scores: { thumbs: 1 },
      metadata: { score_update: true },
    });

    await syncWith(["t1", "t2", "t3"].map(record));
    expect(await dataset()).toBe(3);
    // Late scores for old traces plus one new trace: one more record.
    const late = await syncWith([update("t1"), update("t2"), record("t4")]);
    expect(late.imported_count).toBe(1);
    expect(await dataset()).toBe(4);
    expect(await total()).toBe(4);
    // A trace updated after the watermark comes back whole: no new record.
    await syncWith([record("t3"), record("t6")]);
    expect(await dataset()).toBe(5);
    expect(await total()).toBe(5);
    // A legacy full resync (a worker from before merge syncs) starts with a
    // reset marker, which would drop what the dataset holds beyond the
    // provider's records: its completion is refused and the job requeued.
    t.clock.advanceSeconds(61);
    await t.json(`/v1/sources/${source.id}/sync`, { body: { full: true } });
    const legacy = await claimImport();
    await worker.records(legacy, 0, [
      { id: "grad:reset", metadata: { dataset_reset: true } },
      record("t2"),
    ]);
    const refused = await worker.complete(legacy, {
      status: "completed",
      import_summary: { watermark: null },
    });
    expect(refused.status).toBe(200);
    expect(refused.body.import).toMatchObject({
      status: "queued",
      dataset_version: null,
    });
    expect(await dataset()).toBe(5);
    expect(await total()).toBe(5);
  });

  it("validates filters per provider and stores the effective ones (r8-sources)", async () => {
    const bad = async (provider: Record<string, unknown>) =>
      (await addSource({ provider })).body;
    expect(
      await bad({ ...LANGFUSE, filters: { tag: ["prod"] } }),
    ).toMatchObject({
      status: 422,
      code: "source_filter_unsupported",
    });
    // LangSmith's own filter expression is not a Langfuse filter.
    expect(
      (await bad({ ...LANGFUSE, filters: { filter: 'has(tags, "x")' } }))
        .detail,
    ).toContain("Its filters: tags, environment");
    expect(
      await bad({ ...LANGFUSE, filters: { min_score: "high" } }),
    ).toMatchObject({ code: "source_filter_invalid" });
    expect(
      await bad({
        ...LANGFUSE,
        filters: { from: "2026-11-27T00:00:00Z", to: "2026-11-26T00:00:00Z" },
      }),
    ).toMatchObject({ code: "source_filter_invalid" });
    expect(
      (await addSource({ provider: LANGFUSE, sample_rate: 0 })).body.code,
    ).toBe("validation_error");
    // Langfuse can't be asked for a metadata key with a comma: refused, on
    // create and update, rather than a filter that never matches.
    const comma = { metadata: { "team,region": "eu" } };
    const refused = await bad({ ...LANGFUSE, filters: comma });
    expect(refused).toMatchObject({
      status: 422,
      code: "source_filter_invalid",
    });
    expect(refused.detail).toContain("'team,region'");
    const plain = (await addSource({ provider: LANGFUSE })).body;
    const patched = await t.json<{ code: string }>(`/v1/sources/${plain.id}`, {
      method: "PATCH",
      body: { filters: comma },
    });
    expect([patched.status, patched.body.code]).toEqual([
      422,
      "source_filter_invalid",
    ]);

    const created = await addSource({
      provider: {
        ...LANGFUSE,
        filters: {
          tags: "prod",
          environment: ["production"],
          version: 3,
          metadata: { tier: "gold" },
          min_score: { resolved: 0.5 },
        },
      },
      sample_rate: 0.25,
      max_records_per_day: 1000,
    });
    expect(created.status).toBe(201);
    expect(created.body).toMatchObject({
      provider: {
        filters: {
          tags: ["prod"],
          environment: ["production"],
          version: ["3"],
          metadata: { tier: "gold" },
          min_score: { resolved: 0.5 },
        },
      },
      sample_rate: 0.25,
      max_records_per_sync: null,
      max_records_per_day: 1000,
      records_today: 0,
    });
  });

  it("updates filters, sampling, caps and the schedule from the next sync (r8-sources)", async () => {
    const source = (await addSource()).body;
    const patch = (body: Record<string, unknown>, id = source.id) =>
      t.json<Record<string, any>>(`/v1/sources/${id}`, {
        method: "PATCH",
        body,
      });
    expect((await patch({ filters: { nope: 1 } })).body.code).toBe(
      "source_filter_unsupported",
    );
    expect((await patch({}, "src_missing")).status).toBe(404);
    const updated = await patch({
      filters: { model: "acme/support" },
      sample_rate: 0.5,
      max_records_per_sync: 10,
      schedule: "*/5 * * * *",
    });
    expect(updated.status).toBe(200);
    expect(updated.body).toMatchObject({
      provider: { filters: { model: ["acme/support"] } },
      sample_rate: 0.5,
      max_records_per_sync: 10,
      schedule: "*/5 * * * *",
    });
    expect(updated.body.next_sync_at).not.toBeNull();
    // Left-out fields keep their value; null clears a cap or the schedule.
    const cleared = await patch({ max_records_per_sync: null, schedule: null });
    expect(cleared.body).toMatchObject({
      provider: { filters: { model: ["acme/support"] } },
      sample_rate: 0.5,
      max_records_per_sync: null,
      schedule: null,
      next_sync_at: null,
    });
    expect((await patch({ filters: {} })).body.provider.filters).toEqual({});
  });

  it("hands the worker its filters, sample rate and record budget; the day's count caps it (r8-sources)", async () => {
    const source = (
      await addSource({
        provider: { ...LANGFUSE, filters: { tags: ["prod"] } },
        sample_rate: 0.5,
        max_records_per_sync: 100,
        max_records_per_day: 150,
      })
    ).body;
    const syncOnce = async (traces: number) => {
      t.clock.advanceSeconds(61);
      await t.json(`/v1/sources/${source.id}/sync`, { body: {} });
      const job = await claimImport();
      await worker.complete(job, {
        status: "completed",
        import_summary: { watermark: null, traces },
      });
      return job.import?.source as Record<string, unknown>;
    };
    expect(await syncOnce(100)).toMatchObject({
      filters: { tags: ["prod"] },
      sample_rate: 0.5,
      max_records: 100,
    });
    expect((await syncOnce(30)).max_records).toBe(50);
    expect((await syncOnce(0)).max_records).toBe(20);
    expect(
      (await t.json<Record<string, any>>(`/v1/sources/${source.id}`)).body
        .records_today,
    ).toBe(130);
    // A new UTC day starts the count again.
    t.clock.advanceSeconds(24 * 3600);
    expect(
      (await t.json<Record<string, any>>(`/v1/sources/${source.id}`)).body
        .records_today,
    ).toBe(0);
    expect((await syncOnce(5)).max_records).toBe(100);
  });

  it("keeps a score-filtered trace only once its merged scores pass (r8-sources)", async () => {
    const source = (await addSource()).body;
    const rule = { min_score: { resolved: 0.5 } };
    const ruled = (id: string) => {
      const r = record(id);
      return { ...r, metadata: { ...r.metadata, score_filter: rule } };
    };
    const syncWith = async (records: Array<Record<string, unknown>>) => {
      t.clock.advanceSeconds(61);
      await t.json(`/v1/sources/${source.id}/sync`, { body: {} });
      const job = await claimImport();
      await worker.records(job, 0, records);
      await worker.complete(job, {
        status: "completed",
        import_summary: { watermark: null },
      });
    };
    const page = async () =>
      (
        await t.json<{ total: number; data: Array<Record<string, any>> }>(
          "/v1/datasets/support-prod/records?limit=10",
        )
      ).body;
    const update = (id: string, resolved: number) => ({
      id,
      scores: { resolved },
      metadata: { score_update: true },
    });

    await syncWith([ruled("t1"), ruled("t2"), record("t3")]);
    expect((await page()).data.map((r) => r.id)).toEqual(["t3"]);
    await syncWith([update("t1", 1), update("t2", 0.2)]);
    const after = await page();
    expect(after.total).toBe(2);
    expect(after.data.map((r) => r.id)).toEqual(["t1", "t3"]);
    expect(after.data[0]?.metadata).toEqual({ model: "acme/support" });
  });

  /** A raw connection to this file's schema (to hold row locks). */
  const connect = async () => {
    const schema = await fileSchemaName();
    const client = new pg.Client({ connectionString: postgresUrl() });
    await client.connect();
    await client.query(`SET search_path TO "${schema}"`);
    return client;
  };
  const syncNow = async (id: string, full = false) => {
    t.clock.advanceSeconds(61);
    return t.json<{ id: string; source: Record<string, unknown> }>(
      `/v1/sources/${id}/sync`,
      { body: { full } },
    );
  };
  const getSource = async (id: string) =>
    (await t.json<Record<string, any>>(`/v1/sources/${id}`)).body;
  const failNext = async (error = "langfuse: 401 auth failed for ***") => {
    const job = await claimImport();
    expect(
      (await worker.complete(job, { status: "failed", error })).status,
    ).toBe(200);
    return job;
  };

  it("queues a full sync asked for during an incremental one when that one ends", async () => {
    const source = (await addSource()).body;
    const incremental = await syncNow(source.id);
    const asked = await t.json<{ id: string }>(
      `/v1/sources/${source.id}/sync`,
      { body: { full: true } },
    );
    // The running sync comes back; the full one is remembered, not lost.
    expect(asked.body.id).toBe(incremental.body.id);
    expect(asked.headers.get("retry-after")).toBeNull();
    expect((await getSource(source.id)).pending_full).toBe(true);

    const job = await claimImport();
    expect(job.import?.source.full).toBe(false);
    await finish(job, ["t1"], { traces: "2026-11-27T10:00:00Z" });
    // Queued at once (no minute wait): full, from no watermark.
    const after = await getSource(source.id);
    expect(after.pending_full).toBe(false);
    expect(after.last_sync).toMatchObject({ status: "queued", full: true });
    const full = await claimImport();
    expect(full.import?.source).toMatchObject({ full: true, watermark: null });

    // The same when the incremental one fails.
    await finish(full, ["t1"], { traces: "2026-11-27T11:00:00Z" });
    await syncNow(source.id);
    await t.json(`/v1/sources/${source.id}/sync`, { body: { full: true } });
    await failNext();
    expect((await claimImport()).import?.source.full).toBe(true);
  });

  const SYNC_STATS = {
    fetched_traces: 1,
    fetched_scores: 0,
    new_rows: 1,
    updated_rows: 0,
    deferred_rows: 0,
    filtered_rows: 0,
    sampled_out_rows: 0,
    capped_rows: 0,
    error_count: 0,
    from: null,
    to: "2026-12-01T10:00:00Z",
    reconciled_from: null,
    checkpoint: { traces: "2026-12-01T10:00:00Z" },
    has_more: false,
  };

  it("queues one successor when a batch stops early with a full sync pending", async () => {
    const source = (await addSource()).body;
    const path = `/v1/sources/${source.id}/sync`;
    const repair = { from: "2026-12-01T09:00:00Z", to: "2026-12-01T10:00:00Z" };
    t.clock.advanceSeconds(61);
    expect((await t.json(path, { body: repair })).status).toBe(202);
    const job = await claimImport();
    // A full sync asked for meanwhile waits for the repair's whole chain.
    await t.json(path, { body: { full: true } });
    expect((await getSource(source.id)).pending_full).toBe(true);
    await worker.records(job, 0, [record("r1")]);
    const done = await worker.complete(job, {
      status: "completed",
      import_summary: {
        dataset_version: job.import?.source.dataset_version,
        sync: { ...SYNC_STATS, has_more: true },
      },
    });
    expect(done.status).toBe(200);
    const queued = async () =>
      sql(
        `SELECT id FROM grad_jobs WHERE kind = 'import' AND status = 'queued'
           AND payload->'source'->>'source_id' = $1`,
        [source.id],
      );
    // Only the repair's continuation: a second job would take the source's
    // ownership and fail the continuation with source_removed.
    expect(await queued()).toHaveLength(1);
    const next = await claimImport();
    expect(next.import?.source).toMatchObject(repair);
    expect(await getSource(source.id)).toMatchObject({
      pending_full: true,
      last_sync: { import_id: next.id },
    });
    // The chain ends: the full sync goes next.
    await worker.complete(next, {
      status: "completed",
      import_summary: {
        dataset_version: next.import?.source.dataset_version,
        sync: { ...SYNC_STATS, new_rows: 0 },
      },
    });
    expect(await queued()).toHaveLength(1);
    expect((await claimImport()).import?.source).toMatchObject({ full: true });
  });

  it("hands provider syncs only to merge-sync workers, and only once their dataset is folded", async () => {
    await t.close();
    t = await makeTestApp({
      secrets: createSecretsCipher({ key: randomBytes(32).toString("base64") }),
      foldWorker: false,
    });
    worker = new FakeWorker(t);
    await connectLangfuse(t);
    const source = (await addSource()).body;
    await t.json(`/v1/sources/${source.id}/sync`, { body: {} });
    // A worker from before merge syncs (no capabilities) would ignore the
    // pinned version: it gets no provider sync.
    expect(
      await worker.claim({ kinds: ["import"], capabilities: [] }),
    ).toBeNull();
    // A first sync has no version to fold.
    const job = await worker.claim({ kinds: ["import"] });
    expect(job?.import?.source.dataset_version).toBe(0);
    await worker.records(job!, 0, [record("t1")]);
    const done = await worker.complete(job!, {
      status: "completed",
      import_summary: {
        watermark: SYNC_STATS.checkpoint,
        dataset_version: 0,
        sync: { ...SYNC_STATS, has_more: true },
      },
    });
    expect(done.body.import).toMatchObject({ dataset_version: 1 });
    // The continuation was queued before the fold, but a single worker
    // taking both kinds gets the fold: the sync waits in the queue, not on a lease.
    const first = (await worker.claim({ kinds: ["import", "dataset"] })) as {
      kind: string;
      dataset_job: { op: string };
    } | null;
    expect([first?.kind, first?.dataset_job.op]).toEqual(["dataset", "fold"]);
    const other = new FakeWorker(t, "worker-2");
    expect(await other.claim({ kinds: ["import"] })).toBeNull();
    // A fold that never comes (failing, say) holds it only so long: then it
    // runs, pinned to the latest readable version.
    t.clock.advanceSeconds(599);
    expect(await other.claim({ kinds: ["import"] })).toBeNull();
    t.clock.advanceSeconds(2);
    const handedBack = await other.claim({ kinds: ["import"] });
    expect(handedBack?.import?.source).toMatchObject({
      dataset_version: 0,
      watermark: SYNC_STATS.checkpoint,
    });
    // Handed back 10 minutes after it was queued: it waits for the fold again.
    await other.complete(handedBack!, {
      status: "abandoned",
      reason: "worker_error",
    });
    t.clock.advanceSeconds(599);
    expect(await other.claim({ kinds: ["import"] })).toBeNull();
    t.clock.advanceSeconds(2);
    const late = await other.claim({ kinds: ["import"] });
    expect(late?.id).toBe(handedBack?.id);
    const closed = await other.complete(late!, {
      status: "completed",
      import_summary: { dataset_version: 0, sync: SYNC_STATS },
    });
    expect(closed.status).toBe(200);

    // A mapping replay too: past the bound it replays the readable version.
    t.clock.advanceSeconds(61);
    const replay = await t.json(`/v1/sources/${source.id}/sync`, {
      body: { replay: true },
    });
    expect(replay.status).toBe(202);
    t.clock.advanceSeconds(599);
    expect(await other.claim({ kinds: ["import"] })).toBeNull();
    t.clock.advanceSeconds(2);
    const replaying = await other.claim({ kinds: ["import"] });
    expect(replaying?.import?.source).toMatchObject({
      replay: true,
      dataset_version: 0,
    });
  });

  it("completes or fails a sync whose pending full sync can't be queued (workspace suspended meanwhile)", async () => {
    const source = (await addSource()).body;
    const askFullThenSuspend = async () => {
      await syncNow(source.id);
      await t.json(`/v1/sources/${source.id}/sync`, { body: { full: true } });
      const job = await claimImport();
      expect((await getSource(source.id)).pending_full).toBe(true);
      await t.services.workspaces.set(WORKSPACE_A, "suspended");
      return job;
    };

    // The sync's records and watermark still land; the full one waits.
    const job = await askFullThenSuspend();
    const done = await finish(job, ["t1"], { traces: "2026-11-27T10:00:00Z" });
    expect([done.status, done.body.status]).toEqual([200, "completed"]);
    expect(await getSource(source.id)).toMatchObject({
      status: "paused",
      pending_full: true,
      last_sync: { import_id: job.id, status: "completed" },
    });

    // Reinstated: the next sync is the full one, once maintenance has queued
    // the fold the suspension refused (a sync waits for its dataset's fold).
    await t.services.workspaces.set(WORKSPACE_A, "active");
    await t.services.datasetJobs.tick(t.clock.now());
    await syncNow(source.id);
    const full = await claimImport();
    expect(full.import?.source).toMatchObject({ full: true, watermark: null });
    await finish(full, [], null);

    // A failed sync closes the same way.
    const failing = await askFullThenSuspend();
    const failed = await worker.complete(failing, {
      status: "failed",
      error: "provider down",
    });
    expect([failed.status, failed.body.status]).toEqual([200, "failed"]);
    expect(await getSource(source.id)).toMatchObject({ pending_full: true });
  });

  it("closes a sync under its source's lock before its job's: a completion and the reaper can't deadlock", async () => {
    await t.close();
    t = await makeTestApp({
      secrets: createSecretsCipher({ key: randomBytes(32).toString("base64") }),
      settings: { maxAttempts: 1 },
    });
    worker = new FakeWorker(t);
    await connectLangfuse(t);
    const holder = await connect();
    const probe = await connect();
    const jobLocked = async (id: string) => {
      await probe.query("BEGIN");
      try {
        await probe.query(
          "SELECT 1 FROM grad_jobs WHERE id = $1 FOR UPDATE NOWAIT",
          [id],
        );
        return false;
      } catch (error) {
        if ((error as { code?: string }).code === "55P03") return true;
        throw error;
      } finally {
        await probe.query("ROLLBACK");
      }
    };
    // Another transaction holds the source: the closing sync waits for it
    // before it locks its job (the reaper's close took them the other way).
    const whileSourceHeld = async <T>(
      sourceId: string,
      jobId: string,
      closing: () => Promise<T>,
    ) => {
      await holder.query("BEGIN");
      await holder.query(
        "SELECT 1 FROM grad_sources WHERE id = $1 FOR UPDATE",
        [sourceId],
      );
      const result = closing();
      await new Promise((r) => setTimeout(r, 300));
      const locked = await jobLocked(jobId);
      await holder.query("COMMIT");
      return { locked, result: await result };
    };

    try {
      const source = (await addSource()).body;
      await syncNow(source.id);
      const job = await claimImport();
      await worker.records(job, 0, [record("t1")]);
      const completed = await whileSourceHeld(source.id, job.id, () =>
        worker.complete(job, {
          status: "completed",
          import_summary: { watermark: null },
        }),
      );
      expect([completed.locked, completed.result.status]).toEqual([false, 200]);

      // The reaper failing a sync's last attempt.
      await syncNow(source.id);
      const lost = await claimImport();
      await settleFolds(t.deps.store);
      t.clock.advanceSeconds(600);
      const reaped = await whileSourceHeld(source.id, lost.id, () =>
        t.services.queue.expireLeases(t.clock.now()),
      );
      expect(reaped).toEqual({ locked: false, result: 1 });
      expect(await getSource(source.id)).toMatchObject({
        consecutive_failures: 1,
        last_sync: { import_id: lost.id, status: "failed" },
      });
    } finally {
      await holder.end();
      await probe.end();
    }
  });

  it("records a failed sync, backs the schedule off, and clears it all on success", async () => {
    const source = (
      await addSource({ provider: LANGFUSE, schedule: "*/15 * * * *" })
    ).body;
    expect(await getSource(source.id)).toMatchObject({
      status: "active",
      last_error: null,
      last_error_at: null,
      consecutive_failures: 0,
      paused_reason: null,
    });

    await syncNow(source.id);
    await failNext();
    let s = await getSource(source.id);
    expect(s).toMatchObject({
      status: "active",
      consecutive_failures: 1,
      last_error: "langfuse: 401 auth failed for ***",
      last_error_at: t.clock.now().toISOString(),
    });
    expect(s.next_sync_at).toBe(
      nextScheduledSync("*/15 * * * *", t.clock.now(), 1),
    );
    expect(Date.parse(s.next_sync_at) - t.clock.now().getTime()).toBe(
      30 * 60_000,
    );

    await syncNow(source.id);
    await failNext();
    s = await getSource(source.id);
    expect(s.consecutive_failures).toBe(2);
    expect(Date.parse(s.next_sync_at) - t.clock.now().getTime()).toBe(
      60 * 60_000,
    );

    await syncNow(source.id);
    await finish(await claimImport(), ["t1"], { traces: "x" });
    s = await getSource(source.id);
    expect(s).toMatchObject({
      status: "active",
      consecutive_failures: 0,
      last_error: null,
      last_error_at: null,
    });
    expect(s.next_sync_at).toBe(
      nextScheduledSync("*/15 * * * *", t.clock.now(), 0),
    );
  });

  it("pauses after 10 failures in a row; a manual sync or rotating the integration's credentials resumes it", async () => {
    const source = (
      await addSource({ provider: LANGFUSE, schedule: "* * * * *" })
    ).body;
    for (let i = 0; i < PAUSE_AFTER_FAILURES; i += 1) {
      await syncNow(source.id);
      await failNext(`langfuse: 401 (try ${i + 1})`);
    }
    let s = await getSource(source.id);
    expect(s).toMatchObject({
      status: "paused",
      consecutive_failures: 10,
      last_error: "langfuse: 401 (try 10)",
      next_sync_at: null,
    });
    expect(s.paused_reason).toContain("10 syncs in a row failed");
    // Paused: the schedule no longer fires.
    t.clock.advanceSeconds(7200);
    expect(await t.services.sources.tick(t.clock.now())).toBe(0);

    // A manual sync resumes it (and runs).
    const resumed = await syncNow(source.id);
    expect(resumed.status).toBe(202);
    s = await getSource(source.id);
    expect(s).toMatchObject({ status: "active", consecutive_failures: 0 });
    expect(s.last_error).toBe("langfuse: 401 (try 10)");
    expect(s.next_sync_at).not.toBeNull();
    for (let i = 0; i < PAUSE_AFTER_FAILURES; i += 1) {
      if (i > 0) await syncNow(source.id);
      await failNext();
    }
    expect((await getSource(source.id)).status).toBe("paused");

    // So does rotating its integration's credentials (the usual fix).
    expect(
      (
        await t.json("/v1/integrations/langfuse-prod", {
          method: "PATCH",
          body: { credentials: { secret_key: "sk-lf-new" } },
        })
      ).status,
    ).toBe(200);
    s = await getSource(source.id);
    expect(s).toMatchObject({
      status: "active",
      consecutive_failures: 0,
      paused_reason: null,
    });
    t.clock.advanceSeconds(120);
    expect(await t.services.sources.tick(t.clock.now())).toBe(1);
    expect((await getSource(source.id)).last_sync.status).toBe("queued");
  });

  it("pauses a stored Phoenix source and fails its integration clearly (provider removed)", async () => {
    // A self-hosted server from before Phoenix was dropped: an integration,
    // a scheduled source through it, and a sync already queued.
    const legacy = await t.json("/v1/integrations", {
      body: {
        provider: "langfuse",
        name: "phoenix",
        credentials: { public_key: "pk-lf-x", secret_key: "sk-lf-x" },
      },
    });
    expect(legacy.status).toBe(201);
    const source = (
      await addSource({
        provider: { integration: "phoenix" },
        schedule: "* * * * *",
      })
    ).body;
    const queued = await syncNow(source.id);
    expect(queued.status).toBe(202);
    const client = await connect();
    try {
      await client.query(
        `UPDATE grad_integrations SET provider = 'phoenix', host = 'https://app.phoenix.arize.com/s/acme' WHERE name = 'phoenix'`,
      );
      await client.query(
        `UPDATE grad_sources SET provider = 'phoenix' WHERE id = $1`,
        [source.id],
      );
    } finally {
      await client.end();
    }
    const removed = "Arize Phoenix support was removed from grad.";

    // The integration reads back failing, and can't be used or changed.
    const integration = await t.json<Record<string, any>>(
      "/v1/integrations/phoenix",
    );
    expect(integration.status).toBe(200);
    expect(integration.body).toMatchObject({
      provider: "phoenix",
      status: "failing",
    });
    expect(integration.body.last_error).toContain(removed);
    const listed = await t.json<{ data: Array<Record<string, unknown>> }>(
      "/v1/integrations",
    );
    expect(listed.body.data.map((i) => i.name)).toContain("phoenix");
    for (const [path, init] of [
      ["/v1/integrations/phoenix/test", { method: "POST" }],
      [
        "/v1/integrations/phoenix",
        { method: "PATCH", body: { credentials: { api_key: "px" } } },
      ],
    ] as const) {
      const res = await t.json(path, init);
      expect([res.status, res.body.code], path).toEqual([
        422,
        "integration_provider_removed",
      ]);
      expect(res.body.detail).toContain(removed);
    }

    // The source reads back paused, with why.
    let s = await getSource(source.id);
    expect(s).toMatchObject({ status: "paused", next_sync_at: null });
    expect(s.paused_reason).toContain(removed);
    expect(s.provider.kind).toBe("phoenix");

    // The sync queued before fails at claim, and pauses it for good.
    expect(await worker.claim({ kinds: ["import"] })).toBeNull();
    const failed = await t.json<{ status: string; error: string }>(
      `/v1/imports/${queued.body.id}`,
    );
    expect(failed.body.status).toBe("failed");
    expect(failed.body.error).toContain(removed);
    s = await getSource(source.id);
    expect(s.last_error).toContain(removed);
    expect(s.consecutive_failures).toBe(0);

    // The schedule no longer fires, and a manual sync or an update is refused.
    t.clock.advanceSeconds(3600);
    await t.services.sources.tick(t.clock.now());
    expect(
      (await t.json<{ data: unknown[] }>("/v1/imports")).body.data,
    ).toHaveLength(1);
    const sync = await syncNow(source.id);
    expect([sync.status, (sync.body as any).code]).toEqual([
      422,
      "source_provider_removed",
    ]);
    const patch = await t.json(`/v1/sources/${source.id}`, {
      method: "PATCH",
      body: { filters: { tags: ["prod"] } },
    });
    expect([patch.status, patch.body.code]).toEqual([
      422,
      "source_provider_removed",
    ]);
    expect((await getSource(source.id)).status).toBe("paused");

    // Both can be removed.
    expect(
      (await t.json(`/v1/sources/${source.id}`, { method: "DELETE" })).status,
    ).toBe(204);
    expect(
      (await t.json("/v1/integrations/phoenix", { method: "DELETE" })).status,
    ).toBe(204);
  });

  it("pauses a stored Phoenix source when its schedule comes due", async () => {
    const source = (
      await addSource({ provider: LANGFUSE, schedule: "* * * * *" })
    ).body;
    const client = await connect();
    try {
      await client.query(
        `UPDATE grad_sources SET provider = 'phoenix' WHERE id = $1`,
        [source.id],
      );
      t.clock.advanceSeconds(120);
      expect(await t.services.sources.tick(t.clock.now())).toBe(1);
      const { rows } = await client.query(
        `SELECT status, paused_reason, next_sync_at FROM grad_sources WHERE id = $1`,
        [source.id],
      );
      expect(rows[0]).toMatchObject({ status: "paused", next_sync_at: null });
      expect(rows[0].paused_reason).toContain(
        "Arize Phoenix support was removed from grad.",
      );
    } finally {
      await client.end();
    }
    expect(
      (await t.json<{ data: unknown[] }>("/v1/imports")).body.data,
    ).toHaveLength(0);
    t.clock.advanceSeconds(120);
    expect(await t.services.sources.tick(t.clock.now())).toBe(0);
  });

  it("a failing source never delays another source's sync or a training job", async () => {
    const failing = (
      await addSource({ provider: LANGFUSE, schedule: "* * * * *" })
    ).body;
    const healthy = (
      await t.json<{ id: string }>("/v1/datasets/other/sources", {
        body: { provider: LANGFUSE, schedule: "* * * * *" },
      })
    ).body;
    await createSftRun(t);

    for (let i = 0; i < 3; i += 1) {
      t.clock.advanceSeconds(3600);
      expect(await t.services.sources.tick(t.clock.now())).toBe(2);
      // The failing source's sync is queued and fails; the run and the other
      // source's sync are claimed regardless.
      if (i === 0) {
        const trainer = new FakeWorker(t, "trainer-1");
        expect((await trainer.claim({ kinds: ["train"] }))?.kind).toBe("train");
      }
      // A sync waits for its dataset's last version to fold.
      await settleFolds(t.deps.store);
      for (const n of [1, 2]) {
        const w = new FakeWorker(t, `importer-${i}-${n}`);
        const job = await w.claim({ kinds: ["import"] });
        if (!job) throw new Error("expected an import job");
        if (job.import?.source.source_id === failing.id) {
          await w.complete(job, { status: "failed", error: "401" });
          continue;
        }
        await w.records(job, 0, [record(`h${i}`)]);
        await w.complete(job, {
          status: "completed",
          import_summary: { watermark: { traces: `w${i}` } },
        });
      }
    }
    expect(await getSource(failing.id)).toMatchObject({
      consecutive_failures: 3,
      status: "active",
    });
    expect(await getSource(healthy.id)).toMatchObject({
      consecutive_failures: 0,
      last_error: null,
      last_sync: { status: "completed", dataset_version: 3 },
    });
  });

  it("lets operators lower the interval (live tests sync back to back)", async () => {
    await t.close();
    t = await makeTestApp({
      secrets: createSecretsCipher({ key: randomBytes(32).toString("base64") }),
      settings: {
        maxAttempts: 3,
        sourceSyncIntervalSeconds: 0,
      },
    });
    worker = new FakeWorker(t);
    await connectLangfuse(t);
    const source = (await addSource()).body;
    const first = await t.json<{ id: string }>(
      `/v1/sources/${source.id}/sync`,
      { body: {} },
    );
    await finish(await claimImport(), [], null);
    const second = await t.json<{ id: string }>(
      `/v1/sources/${source.id}/sync`,
      { body: {} },
    );
    expect(second.body.id).not.toBe(first.body.id);
    expect(second.headers.get("retry-after")).toBeNull();
  });

  it("fails a queued sync whose source was removed", async () => {
    const source = (await addSource()).body;
    const sync = await t.json<{ id: string }>(`/v1/sources/${source.id}/sync`, {
      body: {},
    });
    expect(
      (await t.json(`/v1/sources/${source.id}`, { method: "DELETE" })).status,
    ).toBe(204);
    expect((await t.json(`/v1/sources/${source.id}`)).status).toBe(404);

    expect(await worker.claim({ kinds: ["import"] })).toBeNull();
    const failed = await t.json<{ status: string; error: string }>(
      `/v1/imports/${sync.body.id}`,
    );
    expect(failed.body.status).toBe("failed");
    expect(failed.body.error).toContain("was removed");
  });

  it("repins a merge sync after publishing a score-only part a legacy scheduled sync left waiting", async () => {
    const source = (
      await addSource({
        provider: LANGFUSE,
        schedule: "* * * * *",
        version_interval: 600,
      })
    ).body as { id: string };
    const scheduled = async (records: Array<Record<string, unknown>>) => {
      t.clock.advanceSeconds(61);
      expect(await t.services.sources.tick(t.clock.now())).toBe(1);
      const job = await claimImport();
      await worker.records(job, 0, records);
      await worker.complete(job, {
        status: "completed",
        import_summary: { watermark: null },
      });
    };
    await scheduled([record("t1")]);
    // Late feedback only: it waits, but adds no pending record.
    await scheduled([
      { id: "t1", scores: { thumbs: 1 }, metadata: { score_update: true } },
    ]);
    expect(await getSource(source.id)).toMatchObject({ pending_records: 0 });

    t.clock.advanceSeconds(61);
    await t.json(`/v1/sources/${source.id}/sync`, { body: {} });
    const job = await claimImport();
    expect(job.import?.source.dataset_version).toBe(1);
    const stale = await worker.call<{ code: string }>(
      `/v1/trainer-jobs/${job.id}/source-records`,
      { ...worker.ref(job), version: 1, ids: ["t1"] },
    );
    // Published before this sync's snapshot could land ahead of it.
    expect([stale.status, stale.body.code]).toEqual([
      409,
      "source_dataset_version_changed",
    ]);
    expect(
      (await t.json<{ version: number }>("/v1/datasets/support-prod")).body
        .version,
    ).toBe(2);
  });

  it("pins the latest readable version when a write lands as the sync is claimed", async () => {
    const source = (await addSource()).body;
    await t.json(`/v1/sources/${source.id}/sync`, { body: {} });
    await settleFolds(t.deps.store);
    const dataset = await t.deps.store.datasets.get(
      WORKSPACE_A,
      "support-prod",
    );
    // A push commits after the queue leased the sync, before its payload is built.
    const sources = t.services.sources;
    const build = sources.claimPayload;
    sources.claimPayload = async (...args) => {
      await t.deps.store.datasets.appendVersion({
        datasetId: dataset!.id,
        parts: [],
      });
      return build(...args);
    };
    let job: ClaimedJob;
    try {
      job = (await worker.claim({ kinds: ["import"] }))!;
    } finally {
      sources.claimPayload = build;
    }
    // Pinned to the folded version 0, not the pending version 1: lookups
    // answer at once instead of holding the worker for a fold.
    expect(job.import?.source.dataset_version).toBe(0);
    const lookup = await worker.call(
      `/v1/trainer-jobs/${job.id}/source-records`,
      { ...worker.ref(job), version: 0, ids: ["synced"] },
    );
    expect(lookup.status).toBe(200);
    await worker.records(job, 0, [record("synced")]);
    const done = await worker.complete(job, {
      status: "completed",
      import_summary: { dataset_version: 0, sync: SYNC_STATS },
    });
    expect([done.status, done.body.import?.dataset_version]).toEqual([200, 2]);
  });

  it("repins a merge sync after publishing what a legacy scheduled sync left waiting", async () => {
    const source = (
      await addSource({
        provider: LANGFUSE,
        schedule: "* * * * *",
        version_interval: 600,
      })
    ).body as { id: string };
    // Legacy scheduled syncs (no merge summary): the second one's record waits.
    for (const id of ["t1", "legacy-1"]) {
      t.clock.advanceSeconds(61);
      expect(await t.services.sources.tick(t.clock.now())).toBe(1);
      const job = await claimImport();
      await worker.records(job, 0, [record(id)]);
      await worker.complete(job, {
        status: "completed",
        import_summary: { watermark: null },
      });
    }
    expect(await getSource(source.id)).toMatchObject({ pending_records: 1 });

    // An upgraded worker's sync pins version 1, which lacks legacy-1: its
    // first lookup publishes the waiting record and sends it back to repin.
    t.clock.advanceSeconds(61);
    await t.json(`/v1/sources/${source.id}/sync`, { body: { full: true } });
    const job = await claimImport();
    expect(job.import?.source.dataset_version).toBe(1);
    const lookup = (version: number, j = job) =>
      worker.call<{ code: string; records: Array<{ id: string }> }>(
        `/v1/trainer-jobs/${j.id}/source-records`,
        { ...worker.ref(j), version, ids: ["legacy-1"] },
      );
    const stale = await lookup(1);
    expect([stale.status, stale.body.code]).toEqual([
      409,
      "source_dataset_version_changed",
    ]);
    expect(await getSource(source.id)).toMatchObject({ pending_records: 0 });
    await worker.complete(job, { status: "abandoned", reason: "worker_error" });

    const repinned = await claimImport();
    expect(repinned.id).toBe(job.id);
    expect(repinned.import?.source.dataset_version).toBe(2);
    const found = await lookup(2, repinned);
    expect(found.status).toBe(200);
    expect(found.body.records.map((r) => r.id)).toEqual(["legacy-1"]);
  });

  it("commits a scheduled sync's version at most every version_interval; manual syncs and removal commit (r8-sources)", async () => {
    const source = (
      await addSource({
        provider: LANGFUSE,
        schedule: "* * * * *",
        version_interval: 600,
      })
    ).body as { id: string; version_interval: number };
    expect(source.version_interval).toBe(600);
    const scheduledSync = async (ids: string[]) => {
      t.clock.advanceSeconds(61);
      expect(await t.services.sources.tick(t.clock.now())).toBe(1);
      const job = await claimImport();
      if (ids.length > 0) await worker.records(job, 0, ids.map(record));
      const done = await worker.complete(job, {
        status: "completed",
        import_summary: { watermark: null },
      });
      return (done.body.import as { dataset_version: number | null })
        .dataset_version;
    };
    const ids = async () =>
      (
        await t.json<{ data: Array<{ id: string }> }>(
          "/v1/datasets/support-prod/records?limit=100",
        )
      ).body.data.map((r) => r.id);
    const state = async () =>
      (await t.json<Record<string, any>>(`/v1/sources/${source.id}`)).body;

    // The first sync commits; the next ones wait while the interval runs.
    expect(await scheduledSync(["t1"])).toBe(1);
    expect(await scheduledSync(["t2", "t3"])).toBeNull();
    expect(await scheduledSync(["t4"])).toBeNull();
    expect(await scheduledSync([])).toBeNull();
    expect(await ids()).toEqual(["t1"]);
    expect(await state()).toMatchObject({ pending_records: 3 });
    // Past the interval, a sync commits everything waiting, in order.
    t.clock.advanceSeconds(600);
    expect(await scheduledSync(["t5"])).toBe(2);
    expect(await ids()).toEqual(["t1", "t2", "t3", "t4", "t5"]);
    expect(await state()).toMatchObject({ pending_records: 0 });

    // A manual sync commits at once, with what waits.
    expect(await scheduledSync(["t6"])).toBeNull();
    t.clock.advanceSeconds(61);
    await t.json(`/v1/sources/${source.id}/sync`, { body: {} });
    const manual = await claimImport();
    await worker.records(manual, 0, [record("t7")]);
    await worker.complete(manual, { status: "completed" });
    expect(await ids()).toEqual(["t1", "t2", "t3", "t4", "t5", "t6", "t7"]);

    // Removing a source commits what its scheduled syncs fetched.
    expect(await scheduledSync(["t8"])).toBeNull();
    expect(
      (await t.json(`/v1/sources/${source.id}`, { method: "DELETE" })).status,
    ).toBe(204);
    expect((await ids()).at(-1)).toBe("t8");

    // version_interval 0: every scheduled sync commits.
    const every = (
      await addSource({
        provider: LANGFUSE,
        schedule: "* * * * *",
        version_interval: 0,
      })
    ).body as { id: string };
    const before = (
      await t.json<{ version: number }>("/v1/datasets/support-prod")
    ).body.version;
    expect(await scheduledSync(["u1"])).toBe(before + 1);
    expect(await scheduledSync(["u2"])).toBe(before + 2);
    const patched = await t.json<{ version_interval: number }>(
      `/v1/sources/${every.id}`,
      { method: "PATCH", body: { version_interval: 3600 } },
    );
    expect(patched.body.version_interval).toBe(3600);
  });

  it("commits what scheduled syncs fetched when the source loses its schedule or pauses", async () => {
    const source = (
      await addSource({
        provider: LANGFUSE,
        schedule: "* * * * *",
        version_interval: 600,
      })
    ).body;
    const scheduledSync = async (ids: string[]) => {
      t.clock.advanceSeconds(61);
      expect(await t.services.sources.tick(t.clock.now())).toBe(1);
      await finish(await claimImport(), ids, null);
    };
    const ids = async () =>
      (
        await t.json<{ data: Array<{ id: string }> }>(
          "/v1/datasets/support-prod/records?limit=100",
        )
      ).body.data.map((r) => r.id);
    const schedule = (value: string | null) =>
      t.json(`/v1/sources/${source.id}`, {
        method: "PATCH",
        body: { schedule: value },
      });

    await scheduledSync(["t1"]);
    await scheduledSync(["t2"]);
    expect(await ids()).toEqual(["t1"]);
    expect((await schedule(null)).status).toBe(200);
    expect(await ids()).toEqual(["t1", "t2"]);
    expect(await getSource(source.id)).toMatchObject({ pending_records: 0 });

    await schedule("* * * * *");
    await scheduledSync(["t3"]);
    expect(await ids()).toEqual(["t1", "t2"]);
    for (let i = 0; i < PAUSE_AFTER_FAILURES; i += 1) {
      await syncNow(source.id);
      await failNext();
    }
    expect(await getSource(source.id)).toMatchObject({
      status: "paused",
      pending_records: 0,
    });
    expect(await ids()).toEqual(["t1", "t2", "t3"]);
  });

  it("counts a source's waiting records once when it's removed while a manual sync commits them", async () => {
    const source = (
      await addSource({
        provider: LANGFUSE,
        schedule: "* * * * *",
        version_interval: 600,
      })
    ).body;
    for (const ids of [["t1"], ["t2", "t3"]]) {
      t.clock.advanceSeconds(61);
      await t.services.sources.tick(t.clock.now());
      await finish(await claimImport(), ids, null);
    }
    expect(await getSource(source.id)).toMatchObject({ pending_records: 2 });
    await syncNow(source.id);
    const manual = await claimImport();
    await worker.records(manual, 0, [record("t4")]);

    // Both commit the waiting records; the dataset's row lock lines them up.
    const holder = await connect();
    try {
      await holder.query("BEGIN");
      await holder.query(
        "SELECT 1 FROM grad_datasets WHERE name = 'support-prod' FOR UPDATE",
      );
      const completed = worker.complete(manual, { status: "completed" });
      await new Promise((r) => setTimeout(r, 200));
      const removed = t.json(`/v1/sources/${source.id}`, { method: "DELETE" });
      await new Promise((r) => setTimeout(r, 200));
      await holder.query("COMMIT");
      expect([(await completed).status, (await removed).status]).toEqual([
        200, 204,
      ]);
    } finally {
      await holder.end();
    }

    const dataset = await t.json<{ record_count: number }>(
      "/v1/datasets/support-prod",
    );
    expect(dataset.body.record_count).toBe(4);
  });

  it("commits waiting records at once past SOURCE_VERSION_MAX_RECORDS (r8-sources)", async () => {
    await t.close();
    t = await makeTestApp({
      secrets: createSecretsCipher({ key: randomBytes(32).toString("base64") }),
      settings: {
        maxAttempts: 3,
        sourceVersionMaxRecords: 3,
      },
    });
    worker = new FakeWorker(t);
    await connectLangfuse(t);
    await addSource({ provider: LANGFUSE, schedule: "* * * * *" });
    const versions: Array<number | null> = [];
    for (const batch of [["a"], ["b"], ["c"], ["d"]]) {
      t.clock.advanceSeconds(61);
      await t.services.sources.tick(t.clock.now());
      const job = await claimImport();
      await worker.records(job, 0, batch.map(record));
      const done = await worker.complete(job, { status: "completed" });
      versions.push(
        (done.body.import as { dataset_version: number | null })
          .dataset_version,
      );
    }
    // b and c wait; d brings the waiting records to 3 and commits all three.
    expect(versions).toEqual([1, null, null, 2]);
  });

  it("ticks due schedules on every replica with SKIP LOCKED, at most one sync per source", async () => {
    const source = (
      await addSource({ provider: LANGFUSE, schedule: "*/15 * * * *" })
    ).body as { id: string; next_sync_at: string };
    expect(await t.services.sources.tick(t.clock.now())).toBe(0);

    t.clock.set(new Date(Date.parse(source.next_sync_at) + 1000));
    const ticks = await Promise.all([
      t.services.sources.tick(t.clock.now()),
      t.services.sources.tick(t.clock.now()),
    ]);
    expect(ticks.sort()).toEqual([0, 1]);
    const imports = await t.json<{ data: Array<{ id: string }> }>(
      "/v1/imports",
    );
    expect(imports.body.data).toHaveLength(1);

    // Due again while that sync is queued: no second job, the schedule moves on.
    const moved = (
      await t.json<{ next_sync_at: string }>(`/v1/sources/${source.id}`)
    ).body.next_sync_at;
    expect(Date.parse(moved)).toBeGreaterThan(Date.parse(source.next_sync_at));
    t.clock.set(new Date(Date.parse(moved) + 1000));
    expect(await t.services.sources.tick(t.clock.now())).toBe(1);
    expect(
      (await t.json<{ data: unknown[] }>("/v1/imports")).body.data,
    ).toHaveLength(1);
  });

  it("serves gradiated pages for the job's own workspace through source-page", async () => {
    await t.close();
    await setup({
      pull: async (input) => {
        pulls.push(input);
        return {
          records: [{ type: "trace", trace_id: "gw-1" }],
          cursor: "c1",
          has_more: false,
        };
      },
    });
    const source = (
      await addSource({
        provider: { kind: "gradiated", filters: { models: ["acme/support"] } },
      })
    ).body;
    await t.json(`/v1/sources/${source.id}/sync`, { body: {} });
    const job = await claimImport();
    expect(job.import?.source).toMatchObject({
      provider: "gradiated",
      secret: null,
      host: null,
    });

    const page = await worker.call(`/v1/trainer-jobs/${job.id}/source-page`, {
      ...worker.ref(job),
      cursor: null,
      workspace_id: "ws_b",
    });
    expect(page.body).toEqual({
      records: [{ type: "trace", trace_id: "gw-1" }],
      cursor: "c1",
      has_more: false,
    });
    expect(pulls).toEqual([
      {
        workspaceId: "ws_a",
        filter: { models: ["acme/support"] },
        cursor: null,
        limit: 500,
      },
    ]);

    const stale = await worker.call(`/v1/trainer-jobs/${job.id}/source-page`, {
      ...worker.ref(job),
      attempt: job.attempt + 1,
      cursor: "c1",
    });
    expect(stale.status).toBe(409);
    expect(
      (
        await t.json(`/v1/trainer-jobs/${job.id}/source-page`, {
          token: ADMIN_KEY,
          body: { ...worker.ref(job) },
        })
      ).status,
    ).toBe(403);
  });

  it("answers source-page with 501 on self-hosted servers", async () => {
    const res = await t.json("/v1/trainer-jobs/imp_x/source-page", {
      body: { worker_id: "w", attempt: 1 },
    });
    expect(res.status).toBe(403);
    const direct = await worker.call("/v1/trainer-jobs/imp_x/source-page", {
      worker_id: "worker-1",
      attempt: 1,
    });
    expect([direct.status, direct.body.code]).toEqual([
      501,
      "source_unavailable",
    ]);
  });
});
