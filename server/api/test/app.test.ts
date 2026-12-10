import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  createLocalApiKeyAuth,
  createLocalNoneAuth,
  hashApiKey,
  hasScope,
  type AuthAdapter,
  type AuthPrincipal,
} from "../src/adapters.js";
import { buildOpenApiDocument } from "../src/app.js";
import { ApiError } from "../src/errors.js";
import { isDatabaseUnavailable } from "../src/store/postgres/db.js";
import { metrics } from "../src/telemetry/metrics.js";
import {
  ADMIN_KEY,
  makeTestApp,
  TRAINER_KEY,
  type TestApp,
} from "./fixtures/app.js";
import { createSftRun, FakeWorker } from "./fixtures/worker.js";

const principal = (scopes: AuthPrincipal["scopes"]): AuthPrincipal => ({
  kind: "workspace",
  workspaceId: "ws",
  actor: "t",
  scopes,
});

describe("scopes", () => {
  it("admin implies workspace scopes but never trainer:worker; write implies read", () => {
    expect(hasScope(principal(["admin"]), "runs:write")).toBe(true);
    expect(hasScope(principal(["admin"]), "trainer:worker")).toBe(false);
    expect(hasScope(principal(["datasets:write"]), "datasets:read")).toBe(true);
    expect(hasScope(principal(["datasets:read"]), "datasets:write")).toBe(
      false,
    );
    expect(hasScope(principal(["runs:read"]), "artifacts:read")).toBe(false);
    expect(hasScope(principal(["trainer:worker"]), "trainer:worker")).toBe(
      true,
    );
  });

  it("local api-key auth validates digests and recognises admin, trainer and workspace keys", async () => {
    expect(() =>
      createLocalApiKeyAuth({
        adminKeyHash: "zz",
        lookup: { findActiveByHash: async () => null },
      }),
    ).toThrow(/SHA-256/);
    const auth = createLocalApiKeyAuth({
      adminKeyHash: hashApiKey("a"),
      trainerKeyHash: hashApiKey("t"),
      lookup: {
        findActiveByHash: async (h) =>
          h === hashApiKey("k")
            ? {
                id: "key_1",
                workspace_id: "ws_k",
                name: "k",
                scopes: ["runs:read"],
              }
            : null,
      },
    });
    expect(await auth.authenticate(undefined)).toBeNull();
    expect(await auth.authenticate("  ")).toBeNull();
    expect(await auth.authenticate("nope")).toBeNull();
    expect(await auth.authenticate("a")).toMatchObject({
      scopes: ["admin"],
      workspaceId: "default",
    });
    expect(await auth.authenticate("t")).toMatchObject({
      kind: "worker",
      scopes: ["trainer:worker"],
    });
    expect(await auth.authenticate("k")).toMatchObject({
      workspaceId: "ws_k",
    });
    expect(await createLocalNoneAuth().authenticate(undefined)).toMatchObject({
      kind: "dev",
      workspaceId: "local",
    });
  });
});

describe("grad-server HTTP API", () => {
  let t: TestApp;

  beforeEach(async () => {
    t = await makeTestApp();
  });

  afterEach(async () => {
    await t.close();
  });

  it("AUTH_MODE=cloud: every /v1/keys route answers 501 keys_managed_by_cloud", async () => {
    const cloud = await makeTestApp({ settings: { keysManagedByCloud: true } });
    try {
      for (const [path, method] of [
        ["/v1/keys", "GET"],
        ["/v1/keys", "POST"],
        ["/v1/keys/key_1", "GET"],
        ["/v1/keys/key_1", "DELETE"],
      ] as const) {
        const res = await cloud.json(path, {
          method,
          ...(method === "POST"
            ? { body: { name: "k", scopes: ["admin"] } }
            : {}),
        });
        expect([path, method, res.status, res.body.code]).toEqual([
          path,
          method,
          501,
          "keys_managed_by_cloud",
        ]);
      }
      expect((await cloud.json("/v1/base-models")).status).toBe(200);
    } finally {
      await cloud.close();
    }
  });

  it("logs and counts a deliberate 501 apart from server faults", async () => {
    const cloud = await makeTestApp({ settings: { keysManagedByCloud: true } });
    const lines = vi.spyOn(console, "log").mockImplementation(() => {});
    const keys5xx = async (statusClass: string) =>
      (await metrics.httpRequests.get()).values
        .filter((v) => {
          const labels: Record<string, unknown> = v.labels;

          return (
            labels.route === "/v1/keys" && labels.status_class === statusClass
          );
        })
        .reduce((sum, v) => sum + v.value, 0);
    try {
      const before = await keys5xx("5xx");
      expect((await cloud.json("/v1/keys")).status).toBe(501);

      expect(await keys5xx("5xx")).toBe(before);
      expect(await keys5xx("501")).toBeGreaterThanOrEqual(1);
      const logged = lines.mock.calls
        .map(([line]) => JSON.parse(String(line)) as Record<string, unknown>)
        .filter((l) => l.msg === "request" && l.status === 501);
      expect(logged.map((l) => l.level)).toEqual(["info"]);
    } finally {
      lines.mockRestore();
      await cloud.close();
    }
  });

  it("exposes health probes and an OpenAPI 3.1 document", async () => {
    expect((await t.request("/health/live", { token: null })).status).toBe(200);
    expect((await t.request("/health/ready", { token: null })).status).toBe(
      200,
    );
    const doc = buildOpenApiDocument(t.app);
    expect(doc.openapi).toBe("3.1.0");
    for (const path of [
      "/v1/trainer-jobs/claim",
      "/v1/trainer-jobs/{id}/heartbeat",
      "/v1/datasets/{name}/imports",
      "/v1/runs/{id}/metrics",
      "/v1/evals/{id}/scores",
    ]) {
      expect(doc.paths).toHaveProperty(path);
    }
    expect((await t.request("/openapi.json")).status).toBe(200);
  });

  it("answers 503 with Retry-After when the database is unreachable", async () => {
    const broken = await makeTestApp();
    broken.deps.store.runs.list = async () => {
      throw Object.assign(new Error("connect ECONNREFUSED 127.0.0.1:5432"), {
        code: "ECONNREFUSED",
      });
    };
    const res = await broken.request("/v1/runs");
    expect(res.status).toBe(503);
    expect(res.headers.get("retry-after")).toBe("1");
    expect(await res.json()).toMatchObject({ code: "database_unavailable" });
    await broken.close();
  });

  it("tells database outages from bugs", () => {
    const err = (message: string, code?: string) =>
      Object.assign(new Error(message), code ? { code } : {});
    for (const e of [
      err("x", "ECONNRESET"),
      err("getaddrinfo EAI_AGAIN postgres", "EAI_AGAIN"),
      err("x", "08006"),
      err("x", "57P01"),
      err("x", "53300"),
      err("canceling statement due to statement timeout", "57014"),
      err("timeout exceeded when trying to connect"),
      err("Connection terminated unexpectedly"),
      err("Client has encountered a connection error and is not queryable"),
    ]) {
      expect(isDatabaseUnavailable(e), e.message).toBe(true);
    }
    expect(isDatabaseUnavailable(err("dup", "23505"))).toBe(false);
    expect(isDatabaseUnavailable(new TypeError("bug"))).toBe(false);
    expect(isDatabaseUnavailable("nope")).toBe(false);
  });

  it("reports readiness failure as problem+json", async () => {
    const broken = await makeTestApp();
    broken.deps.store.ping = async () => false;
    const res = await broken.request("/health/ready", { token: null });
    expect(res.status).toBe(503);
    expect(res.headers.get("content-type")).toContain(
      "application/problem+json",
    );
    await broken.close();
  });

  it("fails readiness while draining and keeps serving everything else", async () => {
    const draining = await makeTestApp();
    draining.startDraining();
    const ready = await draining.json("/health/ready", { token: null });
    expect(ready.status).toBe(503);
    expect(ready.body).toMatchObject({ code: "shutting_down" });
    expect(
      (await draining.request("/health/live", { token: null })).status,
    ).toBe(200);
    const res = await draining.request("/v1/runs");
    expect(res.status).toBe(200);
    expect(res.headers.get("connection")).toBe("close");
    await draining.close();
  });

  it("renders every error as application/problem+json with a request id", async () => {
    const cases: Array<[Promise<Response>, number, string]> = [
      [t.request("/v1/nope"), 404, "route_not_found"],
      [t.request("/nope", { token: null }), 404, "route_not_found"],
      [
        t.request("/v1/runs", {
          method: "POST",
          body: "{not json",
          headers: { "Content-Type": "application/json" },
        }),
        400,
        "malformed_request",
      ],
      [
        t.request("/v1/runs", { body: { dataset: "UPPER" } }),
        422,
        "validation_error",
      ],
      [t.request("/v1/base-models", { token: null }), 401, "unauthorized"],
      [t.request("/v1/runs/run_missing"), 404, "run_not_found"],
    ];
    for (const [pending, status, code] of cases) {
      const res = await pending;
      expect(res.status, code).toBe(status);
      expect(res.headers.get("content-type"), code).toContain(
        "application/problem+json",
      );
      const body = (await res.json()) as {
        code: string;
        request_id: string;
        type: string;
      };
      expect(body.code).toBe(code);
      expect(body.request_id).toMatch(/^req_/);
      expect(body.type).toBe(`https://gradiated.com/problems/${code}`);
    }

    const custom = await t.request("/v1/base-models", {
      headers: { "x-request-id": "trace-123" },
    });
    expect(custom.headers.get("x-request-id")).toBe("trace-123");
    const ignored = await t.request("/v1/base-models", {
      headers: { "x-request-id": "bad id!" },
    });
    expect(ignored.headers.get("x-request-id")).toMatch(/^req_/);
  });

  it("hides internal error messages behind internal_error", async () => {
    t.deps.store.runs.list = async () => {
      throw new Error("password=hunter2 connection refused");
    };
    const res = await t.request("/v1/runs");
    expect(res.status).toBe(500);
    const body = await res.text();
    expect(body).toContain("internal_error");
    expect(body).not.toContain("hunter2");
  });

  it("maps auth adapter outages to 503 problem+json", async () => {
    const down: AuthAdapter = {
      authenticate: async () => {
        throw new ApiError(
          503,
          "auth_unavailable",
          "Auth unavailable",
          "Cloud auth is down.",
        );
      },
    };
    const outage = await makeTestApp({ auth: down });
    const res = await outage.json("/v1/base-models");
    expect(res.status).toBe(503);
    expect(res.body).toMatchObject({ code: "auth_unavailable" });
    await outage.close();
  });

  it("returns 413 problem+json for oversized bodies", async () => {
    const res = await t.request("/v1/datasets/x/records", {
      method: "POST",
      body: "x".repeat(33 * 1024 * 1024),
      headers: { "Content-Type": "application/json" },
    });
    expect(res.status).toBe(413);
    expect(res.headers.get("content-type")).toContain(
      "application/problem+json",
    );
  });

  it("creates, lists, scopes and revokes keys; trainer:worker cannot be minted", async () => {
    const created = await t.json<{
      key: { id: string; scopes: string[] };
      secret: string;
    }>("/v1/keys", {
      body: { name: "reader", scopes: ["datasets:read", "datasets:read"] },
    });
    expect(created.status).toBe(201);
    expect(created.body.key.scopes).toEqual(["datasets:read"]);
    const { secret } = created.body;

    expect((await t.json("/v1/datasets", { token: secret })).status).toBe(200);
    const denied = await t.json("/v1/datasets/x/records", {
      token: secret,
      body: { records: [{ messages: [] }] },
    });
    expect(denied.status).toBe(403);
    expect(denied.body).toMatchObject({ code: "forbidden" });
    expect((await t.json("/v1/keys", { token: secret })).status).toBe(403);

    const worker = await t.json("/v1/keys", {
      body: { name: "w", scopes: ["trainer:worker"] },
    });
    expect(worker.status).toBe(422);

    const listed = await t.json<{
      data: unknown[];
      next_cursor: string | null;
    }>("/v1/keys?limit=1");
    expect(listed.body.data).toHaveLength(1);
    const clamped = await t.json<{ data: unknown[]; next_cursor: null }>(
      "/v1/keys?limit=100000",
    );
    expect(clamped.status).toBe(200);
    expect(clamped.body).toMatchObject({ next_cursor: null });
    expect((await t.json("/v1/keys?limit=0")).status).toBe(422);
    const fetched = await t.json<{
      id: string;
      name: string;
      scopes: string[];
    }>(`/v1/keys/${created.body.key.id}`);
    expect(fetched.status).toBe(200);
    expect(fetched.body).toMatchObject({
      id: created.body.key.id,
      name: "reader",
      scopes: ["datasets:read"],
    });
    expect(fetched.body).not.toHaveProperty("secret");
    expect((await t.json("/v1/keys/key_missing")).status).toBe(404);

    expect(
      (await t.json(`/v1/keys/${created.body.key.id}`, { method: "DELETE" }))
        .status,
    ).toBe(200);
    expect((await t.json("/v1/datasets", { token: secret })).status).toBe(401);
    expect(
      (await t.json("/v1/keys/key_missing", { method: "DELETE" })).status,
    ).toBe(404);
  });

  it("serves the catalog including extra models", async () => {
    const res = await t.json<{
      data: Array<{ id: string; recipes: string[] }>;
    }>("/v1/base-models");
    expect(res.body.data.map((m) => m.id)).toContain("test/tiny-qwen3");
    expect(
      res.body.data.find((m) => m.id === "gradiated/linden-1")?.recipes,
    ).toEqual(["decision"]);
    expect(
      res.body.data.find((m) => m.id === "qwen/qwen3.5-2b")?.recipes,
    ).toEqual(["distill", "dpo", "grpo", "reward", "router", "sft"]);
  });

  it("gates run creation on billing and rejects wave 2 recipes", async () => {
    const denied = await makeTestApp({
      billing: {
        checkCanStartRun: async () => ({
          allowed: false,
          reason: "No balance",
        }),
      },
    });
    await denied.json("/v1/datasets/d/records", {
      body: {
        records: [
          {
            messages: [
              { role: "user", content: "q" },
              { role: "assistant", content: "a" },
            ],
          },
        ],
      },
    });
    const res = await denied.json("/v1/runs", {
      body: { dataset: "d", name: "r", recipe: { kind: "sft" } },
    });
    expect(res.status).toBe(403);
    expect(res.body).toMatchObject({
      code: "billing_denied",
      detail: "No balance",
    });
    const grpoPlan = await denied.json("/v1/runs/plan", {
      body: { dataset: "d", name: "r", recipe: { kind: "grpo" } },
    });
    expect(grpoPlan.status).toBe(200);
    expect(grpoPlan.body).toMatchObject({
      resolved_config: {
        recipe_kind: "grpo",
        recipe_params: { validator: "exact_match", group_size: 8 },
      },
    });
    await denied.close();
  });

  it("caps the run-create billing pre-check at max_cost_usd when set below the plan estimate", async () => {
    const checked: number[] = [];
    const balanceUsd = 5;
    const metered = await makeTestApp({
      billing: {
        checkCanStartRun: async (_ws, estimatedCostUsd) => {
          checked.push(estimatedCostUsd);
          return estimatedCostUsd <= balanceUsd
            ? { allowed: true }
            : { allowed: false, reason: "insufficient_balance" };
        },
      },
    });
    const longText = "token ".repeat(4000);
    await metered.json("/v1/datasets/big/records", {
      body: {
        records: Array.from({ length: 400 }, () => ({
          messages: [
            { role: "user", content: longText },
            { role: "assistant", content: longText },
          ],
        })),
      },
    });

    const plan = await metered.json<{ estimated_cost_usd: number }>(
      "/v1/runs/plan",
      {
        body: {
          dataset: "big",
          name: "big-sft",
          recipe: { kind: "sft", model: "test/tiny-qwen3", epochs: 10 },
        },
      },
    );
    expect(plan.status).toBe(200);
    expect(plan.body.estimated_cost_usd).toBeGreaterThan(balanceUsd);

    const uncapped = await metered.json("/v1/runs", {
      body: {
        dataset: "big",
        name: "big-uncapped",
        recipe: { kind: "sft", model: "test/tiny-qwen3", epochs: 10 },
      },
    });
    expect(uncapped.status).toBe(403);
    expect(uncapped.body).toMatchObject({ code: "billing_denied" });
    expect(checked.at(-1)).toBe(plan.body.estimated_cost_usd);

    const capped = await metered.json("/v1/runs", {
      body: {
        dataset: "big",
        name: "big-capped",
        recipe: { kind: "sft", model: "test/tiny-qwen3", epochs: 10 },
        max_cost_usd: 3,
      },
    });
    expect(capped.status).toBe(202);
    expect(checked.at(-1)).toBe(3);

    const highCap = await metered.json("/v1/runs", {
      body: {
        dataset: "big",
        name: "small-high-cap",
        recipe: { kind: "sft", model: "test/tiny-qwen3", epochs: 1 },
        max_cost_usd: 100,
      },
    });
    expect(highCap.status).toBe(202);
    expect(checked.at(-1)).toBeLessThan(balanceUsd);

    await metered.close();
  });

  it("resume replays on an active run and refuses one still finalizing", async () => {
    const run = await createSftRun(t);
    // A replayed resume (r8 A5) gets the current state, not 409.
    const queued = await t.json(`/v1/runs/${run.id}/resume`, {
      method: "POST",
    });
    expect(queued.status).toBe(200);
    expect(queued.body).toMatchObject({ id: run.id, status: "queued" });
    const worker = new FakeWorker(t);
    await worker.claim();
    await t.json(`/v1/runs/${run.id}/cancel`, { method: "POST" });
    const finalizing = await t.json(`/v1/runs/${run.id}/resume`, {
      method: "POST",
    });
    expect(finalizing.status).toBe(409);
    expect(finalizing.body).toMatchObject({
      code: "run_not_resumable",
      detail: expect.stringContaining("resume it again in a few seconds"),
    });
  });

  it("isolates every workspace route between two workspaces", async () => {
    const run = await createSftRun(t);
    const worker = new FakeWorker(t);
    const job = await worker.claim();
    await worker.checkpoint(job!, 1, "c", { format: "peft_lora" });
    const done = await worker.complete(
      job!,
      { status: "completed", tokens_processed: 1 },
      "a",
    );
    const artifactId = (done.body.artifact as { id: string }).id;
    const ckpts = await t.json<{ data: Array<{ id: string }> }>(
      `/v1/runs/${run.id}/checkpoints`,
    );
    const imp = await t.json<{ id: string }>("/v1/datasets/support/imports", {
      body: { source: { kind: "hf", repo: "o/n" } },
    });
    const key = await t.json<{ key: { id: string } }>("/v1/keys", {
      body: { name: "k", scopes: ["runs:read"] },
    });
    const artifactImport = await t.json<{ id: string }>(
      "/v1/artifact-imports",
      {
        body: {
          source: { kind: "hf", repo: "acme/lora" },
          base_model: "test/tiny-qwen3",
        },
      },
    );
    expect(artifactImport.status).toBe(202);

    const other = await t.mintKey("ws_b", ["admin"]);
    const notFound: Array<[string, string, unknown?]> = [
      ["GET", "/v1/datasets/support"],
      ["GET", "/v1/datasets/support/records"],
      ["POST", "/v1/datasets/support/render", {}],
      ["GET", `/v1/runs/${run.id}`],
      ["GET", `/v1/runs/${run.id}/metrics`],
      ["GET", `/v1/runs/${run.id}/checkpoints`],
      ["POST", `/v1/runs/${run.id}/cancel`],
      ["POST", `/v1/runs/${run.id}/resume`, {}],
      ["POST", `/v1/checkpoints/${ckpts.body.data[0]!.id}/promote`, {}],
      ["GET", `/v1/artifacts/${artifactId}`],
      ["GET", `/v1/artifacts/${artifactId}/download`],
      ["GET", `/v1/artifacts/${artifactId}/download-url`],
      ["GET", `/v1/artifact-imports/${artifactImport.body.id}`],
      ["GET", `/v1/runs/${run.id}/events`],
      ["GET", "/v1/artifacts/support-sft@latest"],
      ["GET", `/v1/imports/${imp.body.id}`],
      ["DELETE", `/v1/keys/${key.body.key.id}`],
      [
        "POST",
        "/v1/runs/plan",
        { dataset: "support", name: "x", recipe: { kind: "sft" } },
      ],
      [
        "POST",
        "/v1/runs",
        { dataset: "support", name: "x", recipe: { kind: "sft" } },
      ],
    ];
    for (const [method, path, body] of notFound) {
      const res = await t.json(path, {
        method,
        token: other,
        ...(body !== undefined ? { body } : {}),
      });
      expect(res.status, `${method} ${path}`).toBe(404);
    }

    const ownKeys = await t.json<{ data: Array<{ workspace_id: string }> }>(
      "/v1/keys",
      { token: other },
    );
    expect(ownKeys.body.data.every((k) => k.workspace_id === "ws_b")).toBe(
      true,
    );
    const lists = [
      "/v1/datasets",
      "/v1/runs",
      "/v1/artifacts",
      "/v1/imports",
      "/v1/evals",
      "/v1/usage",
    ];
    for (const path of lists) {
      const res = await t.json<{ data: unknown[] }>(path, { token: other });
      expect(res.status, path).toBe(200);
      expect(res.body.data, path).toEqual([]);
    }
  });

  it("never lets a worker id stand in for the key: no claim theft by reusing a worker id (r8 P1-1)", async () => {
    const worker = (actor: string, workspaceId: string): AuthPrincipal => ({
      kind: "worker",
      workspaceId,
      actor,
      scopes: ["trainer:worker"],
    });
    const auth: AuthAdapter = {
      authenticate: async (token) =>
        token === TRAINER_KEY
          ? worker("platform", "_platform")
          : token === "scoped-b"
            ? worker("cloud-b", "ws_b")
            : token === "scoped-a"
              ? worker("cloud-a", "ws_a")
              : token === ADMIN_KEY
                ? {
                    kind: "workspace",
                    workspaceId: "ws_a",
                    actor: "a",
                    scopes: ["admin"],
                  }
                : null,
    };
    const app = await makeTestApp({ auth });
    await createSftRun(app);
    // Worker ids are pod names: public, and the same id in every pool.
    const victim = new FakeWorker(app, "trainer-gpu-01");
    const job = await victim.claim();
    expect(job?.run).toBeTruthy();

    // Another workspace's key, and even another key of the same workspace,
    // reusing the id get no claim retry: not the run config, not the URLs.
    for (const token of ["scoped-b", "scoped-a"]) {
      const thief = new FakeWorker(app, "trainer-gpu-01", token);
      expect(await thief.claim()).toBeNull();
      const beat = await thief.heartbeat(job!);
      expect([404, 409]).toContain(beat.status);
      const done = await thief.call(`/v1/trainer-jobs/${job!.id}/complete`, {
        ...thief.ref(job!),
        status: "failed",
        error: "stolen",
      });
      expect([404, 409]).toContain(done.status);
    }
    // The holder's own lost-response retry still gets its job back.
    expect((await victim.claim())?.id).toBe(job!.id);
    expect((await victim.heartbeat(job!)).status).toBe(200);
    await app.close();
  });
});
