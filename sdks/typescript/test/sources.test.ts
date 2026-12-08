import { describe, expect, it } from "vitest";

import { ConflictError, GradUsageError, ImportJob, Integration, Source, sources, ValidationError } from "../src/index.js";
import { FakeServer, json, makeGrad, wire } from "./helpers.js";

const parity = wire<{ responses: { source: Record<string, unknown>; integration: Record<string, unknown> } }>("sdk-parity.json");
const SOURCE = parity.responses.source;
const INTEGRATION = parity.responses.integration;
const USED_BY = INTEGRATION.used_by;
const DATASET = { id: "ds_1", workspace_id: "ws", name: "support-prod", version: 2, record_count: 10, metadata: {}, created_at: "x", updated_at: "x" };
const JOB = { id: "imp_7c1d", workspace_id: "ws", dataset: "support-prod", status: "completed", source: { kind: "provider" }, connector: "auto", attempt: 1, imported_count: 3, dropped_count: 0, detected_scores: [], drop_reasons: [], dataset_version: 3, error: null, created_at: "x", updated_at: "x" };
const problem = (status: number, code: string, extra: Record<string, unknown> = {}) =>
  json({ type: "about:blank", title: "t", status, detail: "d", code, request_id: "req_1", ...extra }, status);

describe("integrations", () => {
  it("creates, tests, rotates, lists and deletes without ever reading credentials back", async () => {
    const pending = { ...INTEGRATION, status: "pending", last_error: null, last_checked_at: null };
    const server = new FakeServer()
      .on("POST", "/v1/integrations", json(pending, 201))
      .on("POST", "/v1/integrations/langfuse-prod/test", json({ ...INTEGRATION, status: "active", last_error: null }))
      .on("PATCH", "/v1/integrations/langfuse-prod", json(pending))
      .on("GET", "/v1/integrations/langfuse-prod", json(INTEGRATION))
      .on("GET", "/v1/integrations", json({ data: [INTEGRATION], next_cursor: null }))
      .on("DELETE", "/v1/integrations/langfuse-prod", new Response(null, { status: 204 }));
    const { grad } = makeGrad(server);

    const lf = await grad.integrations.create({
      provider: "langfuse",
      name: "langfuse-prod",
      host: "https://cloud.langfuse.com",
      credentials: { publicKey: "pk-lf-fake", secretKey: "sk-lf-fake" },
    });
    expect(lf).toBeInstanceOf(Integration);
    expect([String(lf), lf.provider, lf.status]).toEqual(["langfuse-prod", "langfuse", "pending"]);
    expect(server.lastBody("POST", "/v1/integrations")).toEqual({
      provider: "langfuse",
      name: "langfuse-prod",
      host: "https://cloud.langfuse.com",
      credentials: { public_key: "pk-lf-fake", secret_key: "sk-lf-fake" },
    });
    expect(JSON.stringify(lf)).not.toContain("sk-lf-fake");

    expect(await lf.test()).toBe(lf);
    expect(lf.status).toBe("active");

    // Rotation sends only the fields given; the rest keep their value server-side.
    await grad.integrations.update("langfuse-prod", { credentials: { secretKey: "sk-lf-new" } });
    expect(server.lastBody("PATCH", "/v1/integrations/langfuse-prod")).toEqual({ credentials: { secret_key: "sk-lf-new" } });
    await lf.update({ host: null });
    expect(server.lastBody("PATCH", "/v1/integrations/langfuse-prod")).toEqual({ host: null });
    expect(lf.status).toBe("pending");

    const got = await grad.integrations.get(lf);
    expect([got.usedBy.count, got.usedBy.sources[0]?.dataset, got.lastError]).toEqual([2, "support-prod", "langfuse: 401 Unauthorized"]);
    expect(await (await grad.integrations.test("langfuse-prod")).status).toBe("active");
    await lf.refresh();
    expect((await grad.integrations.list({ provider: "langfuse" }).all()).map((i) => i.name)).toEqual(["langfuse-prod"]);
    expect(server.calls.at(-1)?.url.searchParams.get("provider")).toBe("langfuse");

    await lf.delete();
    await grad.integrations.delete({ name: "langfuse-prod" });
    expect(server.calls.at(-1)?.method).toBe("DELETE");
    await expect(grad.integrations.delete("")).rejects.toBeInstanceOf(GradUsageError);
    await expect(grad.integrations.get({ name: "" })).rejects.toBeInstanceOf(GradUsageError);
  });

  it("surfaces 409 integration_in_use with what uses it", async () => {
    const server = new FakeServer().on("DELETE", "/v1/integrations/used", problem(409, "integration_in_use", { used_by: USED_BY }));
    const { grad } = makeGrad(server, { maxRetries: 0 });
    const error = await grad.integrations.delete("used").catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ConflictError);
    expect((error as ConflictError).code).toBe("integration_in_use");
    expect((error as ConflictError).usedBy?.sources.map((s) => s.id)).toEqual(["src_01J9X"]);
    expect((error as ConflictError).usedBy?.count).toBe(2);
    expect((error as ConflictError).integrations).toBeUndefined();
  });

  it("leaves the default to the server: omits integration, and surfaces ambiguous and missing defaults", async () => {
    const server = new FakeServer()
      .on("POST", "/v1/datasets/one/sources", json(SOURCE, 201))
      .on("POST", "/v1/datasets/several/sources", problem(422, "integration_ambiguous", { integrations: ["langfuse", "langfuse-2"] }))
      .on("POST", "/v1/datasets/none/sources", problem(422, "integration_required"));
    const { grad } = makeGrad(server, { maxRetries: 0 });

    await grad.sources.create("one", { provider: sources.langfuse() });
    expect(server.lastBody("POST", "/v1/datasets/one/sources")).toEqual({ provider: { kind: "langfuse" } });

    const ambiguous = await grad.sources.create("several", { provider: sources.langfuse() }).catch((e: unknown) => e);
    expect(ambiguous).toBeInstanceOf(ValidationError);
    expect((ambiguous as ValidationError).integrations).toEqual(["langfuse", "langfuse-2"]);
    expect((ambiguous as ValidationError).usedBy).toBeUndefined();

    await expect(grad.sources.create("none", { provider: sources.langfuse() })).rejects.toMatchObject({ status: 422, code: "integration_required" });
  });
});

describe("sources", () => {
  it("repairs a range, preserves its submission, and inspects a pinned feedback version", async () => {
    const done = { ...JOB, imported_count: 0, sync: { new_rows: 0, updated_rows: 1 } };
    const server = new FakeServer()
      .on("GET", "/v1/integrations/langfuse-prod", json(INTEGRATION))
      .on("POST", "/v1/datasets/support-prod/sources", json(SOURCE, 201))
      .on("POST", "/v1/sources/src_01J9X/sync", json({ ...JOB, sync_request: { disposition: "queued", retry_after_seconds: null } }, 202))
      .on("GET", "/v1/imports/imp_7c1d", json(done))
      .on("GET", "/v1/datasets/support-prod", json({ ...DATASET, ready_version: 3 }))
      .on("GET", "/v1/datasets/support-prod/versions", json({ data: [{ version: 3, state: "ready", kind: "sync", counts: { new_rows: 0, updated_rows: 1 } }], next_cursor: null }))
      .on("GET", "/v1/datasets/support-prod/records", json({ data: [{ id: "trace-1", raw: { mapper_version: 1 } }] }));
    const { grad } = makeGrad(server);
    const source = await grad.sources.create("support-prod", { integration: await grad.integrations.get("langfuse-prod") });
    const from = new Date("2026-12-01T10:00:00Z");
    const to = "2026-12-01T11:00:00Z";
    const job = await source.sync({ from, to }).wait();
    expect(server.lastBody("POST", "/v1/sources/src_01J9X/sync")).toEqual({ full: false, from: from.toISOString(), to });
    expect(job.syncRequest?.disposition).toBe("queued");
    expect(job.sync?.updatedRows).toBe(1);
    const dataset = await grad.datasets.get(source.dataset);
    expect((await dataset.versions().all())[0]?.counts?.updatedRows).toBe(1);
    expect((await dataset.record("trace-1", { version: 3, includeRaw: true }))?.raw).toEqual({ mapper_version: 1 });
    expect(Object.fromEntries(server.calls.at(-1)!.url.searchParams)).toEqual({ id: "trace-1", version: "3", include_raw: "true", limit: "1" });
    await source.sync({ replay: true });
    expect(server.lastBody("POST", "/v1/sources/src_01J9X/sync")).toEqual({ full: false, replay: true });
  });

  it("builds every provider body", () => {
    const bt = new Integration(undefined as never, { name: "bt" } as never);
    expect(sources.braintrust({ integration: bt, project: "support-bot" })).toEqual({ kind: "braintrust", integration: "bt", project: "support-bot" });
    expect(sources.langsmith({ integration: "ls" })).toEqual({ kind: "langsmith", integration: "ls" });
    expect(sources.posthog({ project: "123", filters: { event: "$ai_generation" } }).filters).toEqual({ event: "$ai_generation" });
    expect(sources.langfuse()).toEqual({ kind: "langfuse" });
    expect(sources.gradiated({ models: ["a/m"], tasks: ["t"], versions: ["v1"], filters: { trainable_only: true } })).toEqual({
      kind: "gradiated",
      filters: { trainable_only: true, models: ["a/m"], tasks: ["t"], versions: ["v1"] },
    });
    expect(sources.gradiated()).toEqual({ kind: "gradiated" });
    expect(() => sources.langfuse({ integration: { name: "" } })).toThrow(GradUsageError);
  });

  it("adds a source from an integration through the dataset, syncs, waits, lists and removes it", async () => {
    const server = new FakeServer()
      .on("GET", "/v1/datasets/support-prod", json(DATASET))
      .on("GET", "/v1/integrations/langfuse-prod", json(INTEGRATION))
      .on("POST", "/v1/datasets/support-prod/sources", json(SOURCE, 201))
      .on("POST", "/v1/sources/src_01J9X/sync", json({ ...JOB, status: "queued" }, 202))
      .on("GET", "/v1/imports/imp_7c1d", json(JOB))
      .on("GET", "/v1/sources/src_01J9X", json(SOURCE))
      .on("GET", "/v1/sources", json({ data: [SOURCE], next_cursor: null }))
      .on("DELETE", "/v1/sources/src_01J9X", new Response(null, { status: 204 }));
    const { grad } = makeGrad(server);

    const dataset = await grad.datasets.get("support-prod");
    const source = await dataset.addSource({
      integration: "langfuse-prod",
      filters: { tags: ["prod"], has_feedback: true },
      schedule: "*/15 * * * *",
    });
    expect(source).toBeInstanceOf(Source);
    expect([source.provider.kind, source.provider.integration]).toEqual(["langfuse", "langfuse-prod"]);
    expect(source.lastSync?.datasetVersion).toBe(3);
    expect(JSON.parse(server.calls.at(-1)?.body ?? "{}")).toEqual({
      provider: { integration: "langfuse-prod", filters: { tags: ["prod"], has_feedback: true } },
      schedule: "*/15 * * * *",
    });

    // An Integration object works too.
    await dataset.addSource({ integration: await grad.integrations.get("langfuse-prod"), project: "p" });
    expect(server.lastBody("POST", "/v1/datasets/support-prod/sources")).toEqual({ provider: { integration: "langfuse-prod", project: "p" } });

    const job = await source.sync();
    expect(job).toBeInstanceOf(ImportJob);
    expect(JSON.parse(server.calls.at(-1)?.body ?? "{}")).toEqual({ full: false });
    const done = await source.sync({ full: true }).wait();
    expect(done.status).toBe("completed");

    await source.refresh();
    expect((await grad.sources.get("src_01J9X")).id).toBe("src_01J9X");
    expect((await grad.sources.list({ dataset: dataset }).all()).length).toBe(1);
    expect(server.calls.at(-1)?.url.searchParams.get("dataset")).toBe("support-prod");
    expect(JSON.stringify(source)).toContain("src_01J9X");
    await source.delete();
    await grad.sources.delete("src_01J9X");
    await grad.sources.remove("src_01J9X"); // deprecated alias
    expect(server.calls.at(-1)?.method).toBe("DELETE");
  });

  it("needs an integration or a provider", async () => {
    const { grad } = makeGrad(new FakeServer());
    await expect(grad.sources.create("d", {})).rejects.toBeInstanceOf(GradUsageError);
  });

  it("sends sampling and caps, merges filters, shows the effective filters, and updates a source", async () => {
    const server = new FakeServer()
      .on("POST", "/v1/datasets/support-prod/sources", json(SOURCE, 201))
      .on("PATCH", "/v1/sources/src_01J9X", json({ ...SOURCE, sample_rate: 0.5, schedule: null }))
      .on("PATCH", "/v1/sources/bad", problem(422, "source_filter_unsupported"));
    const { grad } = makeGrad(server, { maxRetries: 0 });
    const source = await grad.sources.create("support-prod", {
      provider: sources.langfuse({ integration: "lf", filters: { tags: ["prod"] } }),
      filters: { min_score: 0.5 },
      sampleRate: 0.1,
      maxRecordsPerSync: 500,
    });
    expect(JSON.parse(server.calls.at(-1)?.body ?? "{}")).toEqual({
      provider: { kind: "langfuse", integration: "lf", filters: { tags: ["prod"], min_score: 0.5 } },
      sample_rate: 0.1,
      max_records_per_sync: 500,
    });
    expect([source.filters, source.sampleRate, source.maxRecordsPerDay, source.recordsToday]).toEqual([{ environment: ["production"] }, 0.1, 100000, 4200]);
    expect(await source.update({ schedule: null, maxRecordsPerDay: null })).toBe(source);
    expect(JSON.parse(server.calls.at(-1)?.body ?? "{}")).toEqual({ schedule: null, max_records_per_day: null });
    expect([source.sampleRate, source.schedule]).toEqual([0.5, null]);
    expect(server.calls.at(-1)?.headers.get("idempotency-key")).toBeNull();
    await expect(grad.sources.update("bad", { filters: { tag: ["prod"] } })).rejects.toMatchObject({ code: "source_filter_unsupported" });
  });

  it("maps unsupported and Cloud-only providers to typed errors", async () => {
    const server = new FakeServer()
      .on("POST", "/v1/datasets/d/sources", problem(422, "source_provider_unsupported"))
      .on("POST", "/v1/datasets/c/sources", problem(501, "source_unavailable"));
    const { grad } = makeGrad(server, { maxRetries: 0 });
    await expect(grad.sources.create("d", { provider: { kind: "helicone" } })).rejects.toBeInstanceOf(ValidationError);
    await expect(grad.sources.create("c", { provider: sources.gradiated() })).rejects.toMatchObject({ status: 501, code: "source_unavailable" });
  });

  it("sends the integration's name for a gated Hugging Face import, and nothing by default", async () => {
    const server = new FakeServer()
      .on("POST", "/v1/datasets", json(DATASET, 201))
      .on("POST", "/v1/datasets/gated/imports", json({ ...JOB, dataset: "gated" }, 202))
      .on("GET", "/v1/imports/imp_7c1d", json({ ...JOB, dataset: "gated" }))
      .on("GET", "/v1/datasets/gated", json({ ...DATASET, name: "gated" }));
    const { grad } = makeGrad(server);
    const hf = new Integration(undefined as never, { name: "hf" } as never);
    await grad.datasets.fromHf("org/gated", { name: "gated", prompt: "q", integration: hf });
    expect(server.lastBody("POST", "/v1/datasets/gated/imports")).toMatchObject({ source: { integration: "hf" } });
    await grad.datasets.fromHf("org/gated", { name: "gated", prompt: "q" });
    expect(server.lastBody("POST", "/v1/datasets/gated/imports")).not.toHaveProperty("source.integration");
  });
});

describe("usage", () => {
  it("pages billed usage records", async () => {
    const page = wire<{ responses: { usage_page: { data: unknown[] } } }>("sdk-parity.json").responses.usage_page;
    const server = new FakeServer().on("GET", "/v1/usage", json({ ...page, next_cursor: "c1" }), json({ data: [], next_cursor: null }));
    const { grad } = makeGrad(server);
    const records = await grad.usage.list({ limit: 5 }).all();
    expect(records.map((r) => [r.kind, r.tokensThrough, r.costUsd, r.refName])).toEqual([["training", 84, 0.000084, "support-sft"]]);
    expect(server.calls.at(-1)?.url.searchParams.get("cursor")).toBe("c1");
  });

  it("filters every page and takes Date bounds", async () => {
    const page = wire<{ responses: { usage_page: { data: unknown[] } } }>("sdk-parity.json").responses.usage_page;
    const server = new FakeServer().on("GET", "/v1/usage", json({ ...page, next_cursor: "c1" }), json({ data: [], next_cursor: null }));
    const { grad } = makeGrad(server);
    await grad.usage.list({ from: new Date(Date.UTC(2026, 10, 2, 12, 30)), evalId: "eval_1", kind: "eval" }).all();
    const queries = server.calls.map((c) => Object.fromEntries(c.url.searchParams));
    const want = { from: "2026-11-02T12:30:00.000Z", eval_id: "eval_1", kind: "eval" };
    expect(queries).toEqual([want, { ...want, cursor: "c1" }]);
  });

  it("returns a typed summary", async () => {
    const body = wire<{ responses: { usage_summary: unknown } }>("sdk-parity.json").responses.usage_summary;
    const server = new FakeServer().on("GET", "/v1/usage/summary", json(body));
    const { grad } = makeGrad(server);
    const summary = await grad.usage.summary({ to: new Date(Date.UTC(2026, 11, 1)), groupBy: "recipe" });
    expect(Object.fromEntries(server.calls[0]!.url.searchParams)).toEqual({ to: "2026-12-01T00:00:00.000Z", group_by: "recipe" });
    expect([summary.costUsd, summary.byKind[0]?.kind, summary.topRuns[0]?.name, summary.groupBy]).toEqual([0.0046, "teacher", "support-sft", "model"]);
  });
});
