import { randomBytes, randomUUID } from "node:crypto";

import { afterEach, describe, expect, it, vi } from "vitest";

import {
  createCloudIntegrations,
  createUnconfiguredCloudIntegrations,
  integrationsUnavailable,
} from "../src/cloud/integrations.js";
import { AuthError, type Verifier } from "@gradiated/auth";

import type {
  LegacyServiceClaims,
  LegacyServiceVerifier,
} from "../src/cloud/jwt.js";
import { reportIgnoredLocalIntegrations } from "../src/integrations/adapter.js";
import { checkCredentials } from "../src/integrations/providers.js";
import { createInternalApp } from "../src/routes/internal.js";
import { createSecretsCipher } from "../src/secrets.js";
import { makeTestApp, WORKSPACE_A, type TestApp } from "./fixtures/app.js";

type Json = Record<string, any>;

const BASE = "http://main-api.svc";
/** Cloud integration ids are UUIDs, opaque to grad. */
const SEEDED = "6f1c2d3e-4a5b-4c6d-8e7f-9a0b1c2d3e4f";
const MISSING = "00000000-0000-4000-8000-000000000000";

interface Stored extends Json {
  id: string;
  name: string;
  credentials: Json;
}

/**
 * The main API's internal integrations routes, in memory, with its contract
 * (gradiated#145): every record has a `version` that changes with its host or
 * credentials, and PATCH must send the version it is based on (409
 * integration_changed when stale, 422 without one). Creates and credential
 * changes need a complete credential set and an https host; a host change
 * needs credentials; an ok/failing status needs last_checked_at, and an older
 * result than the stored one is ignored. Ids are UUIDs; there is no allowed_hosts.
 */
const fakeMainApi = () => {
  const rows = new Map<string, Stored>();
  let versions = 0;
  const nextVersion = () => `v${(versions += 1)}`;
  /** Runs before each PATCH is applied: a concurrent change by the console. */
  const hooks: { beforePatch?: (row: Stored) => void } = {};
  /** 422 problem for credentials or a host the main API refuses, else null. */
  const refused = (provider: string, host: unknown, credentials: unknown) => {
    if (typeof host !== "string" || !host.startsWith("https://")) {
      return { code: "integration_host_invalid" };
    }
    try {
      checkCredentials(provider as "langfuse", (credentials ?? {}) as Json);
    } catch {
      return { code: "integration_credentials_invalid" };
    }
    return null;
  };
  const calls: Array<{ method: string; path: string; body: Json | null }> = [];
  let mode: "up" | "down" | "5xx" | "badbody" | "418" | "401" = "up";
  const now = "2026-12-02T10:00:00.000Z";
  const publicOf = ({ credentials: _c, workspace: _w, ...r }: Stored) => r;
  const json = (status: number, body: unknown) =>
    new Response(body === null ? null : JSON.stringify(body), {
      status,
      headers: { "Content-Type": "application/json" },
    });

  const fetchImpl = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(String(input));
    const method = init?.method ?? "GET";
    const body = init?.body ? (JSON.parse(String(init.body)) as Json) : null;
    calls.push({ method, path: url.pathname + url.search, body });
    if (mode === "down") throw new Error("connect ECONNREFUSED");
    if (mode === "5xx") return json(503, { detail: "maintenance" });
    if (mode === "418") return json(418, { detail: "teapot" });
    if (mode === "401") return json(401, { detail: "token expired" });
    if (mode === "badbody") return json(200, { nope: true });
    expect(new Headers(init?.headers).get("authorization")).toBe(
      "Bearer svc-token",
    );

    const m = url.pathname.match(
      /^\/api\/internal\/v1\/training\/workspaces\/([^/]+)\/integrations(?:\/([^/]+))?(\/resolve)?$/,
    );
    if (!m) return json(404, { detail: "no route" });
    const [, ws, id, resolve] = m;
    const inWs = [...rows.values()].filter((r) => r.workspace === ws);
    const row = id ? inWs.find((r) => r.id === id) : undefined;

    if (!id && method === "GET") {
      const provider = url.searchParams.get("provider");
      const name = url.searchParams.get("name");
      const data = inWs
        .filter((r) => !provider || r.provider === provider)
        .filter((r) => !name || r.name === name)
        .map(publicOf);
      return json(200, { data, next_cursor: null });
    }
    if (!id && method === "POST") {
      if (inWs.some((r) => r.name === body?.name || r.id === body?.id)) {
        return json(409, { code: "integration_exists" });
      }
      const problem = refused(
        String(body?.provider),
        body?.host,
        body?.credentials,
      );
      if (problem) return json(422, problem);
      const created: Stored = {
        id: randomUUID(),
        workspace: ws,
        name: String(body?.name),
        provider: body?.provider,
        host: body?.host,
        credentials: body?.credentials ?? {},
        status: "pending",
        last_error: null,
        last_checked_at: null,
        created_at: now,
        updated_at: now,
        version: nextVersion(),
      };
      rows.set(created.id, created);
      return json(201, publicOf(created));
    }
    if (!row) return json(404, { detail: "not found" });
    if (resolve && method === "POST") {
      return json(200, { ...publicOf(row), credentials: row.credentials });
    }
    if (method === "GET") return json(200, publicOf(row));
    if (method === "PATCH") {
      hooks.beforePatch?.(row);
      if (typeof body?.version !== "string") {
        return json(422, { code: "validation_error", detail: "version" });
      }
      if (body.version !== row.version) {
        return json(409, { code: "integration_changed" });
      }
      const {
        version: _v,
        status,
        last_error,
        last_checked_at,
        ...change
      } = body;
      const hostChanged = change.host !== undefined && change.host !== row.host;
      if (hostChanged && change.credentials === undefined) {
        return json(422, { code: "integration_credentials_required" });
      }
      if (hostChanged || change.credentials !== undefined) {
        const problem = refused(
          row.provider,
          change.host ?? row.host,
          change.credentials ?? row.credentials,
        );
        if (problem) return json(422, problem);
      }
      if ((status === "active" || status === "failing") && !last_checked_at) {
        return json(422, {
          code: "validation_error",
          detail: "last_checked_at",
        });
      }
      const stale =
        typeof last_checked_at === "string" &&
        row.last_checked_at !== null &&
        last_checked_at < row.last_checked_at;
      if (!stale) {
        Object.assign(
          row,
          status !== undefined ? { status } : {},
          last_error !== undefined ? { last_error } : {},
          last_checked_at !== undefined ? { last_checked_at } : {},
        );
      }
      if (hostChanged || change.credentials !== undefined) {
        Object.assign(row, change, {
          version: nextVersion(),
        });
      }
      return json(200, publicOf(row));
    }
    if (method === "DELETE") {
      rows.delete(row.id);
      return json(204, null);
    }
    return json(405, {});
  }) as typeof fetch;

  return {
    rows,
    calls,
    hooks,
    fetchImpl,
    /** Another writer changed the row's credentials (a console rotation). */
    bump: (id: string) => {
      const row = rows.get(id);
      if (row) row.version = nextVersion();
    },
    setMode: (next: typeof mode) => {
      mode = next;
    },
    seed: (row: Partial<Stored> & { id: string; name: string }) =>
      rows.set(row.id, {
        workspace: WORKSPACE_A,
        provider: "langfuse",
        host: "https://cloud.langfuse.com",
        credentials: {},
        status: "pending",
        last_error: null,
        last_checked_at: null,
        created_at: now,
        updated_at: now,
        version: nextVersion(),
        ...row,
      }),
  };
};

const adapterFor = (api: ReturnType<typeof fakeMainApi>) =>
  createCloudIntegrations({
    internalApiBaseUrl: `${BASE}/`,
    serviceToken: "svc-token",
    fetchImpl: api.fetchImpl,
  });

const cipher = () =>
  createSecretsCipher({ key: randomBytes(32).toString("base64") });

describe("cloud integrations adapter", () => {
  it("lists, gets, creates, updates, deletes and resolves through the main API", async () => {
    const api = fakeMainApi();
    const cloud = adapterFor(api);
    const ws = WORKSPACE_A;

    const created = await cloud.create(ws, {
      name: "lf",
      provider: "langfuse",
      host: "https://cloud.langfuse.com",
      credentials: { public_key: "pk-lf-fake", secret_key: "sk-lf-fake" },
    });
    expect(created).toMatchObject({
      name: "lf",
      workspace_id: ws,
      status: "pending",
    });
    expect(api.calls.at(-1)).toMatchObject({
      method: "POST",
      path: `/api/internal/v1/training/workspaces/${ws}/integrations`,
    });
    await expect(
      cloud.create(ws, {
        name: "lf",
        provider: "langfuse",
        host: "https://cloud.langfuse.com",
        credentials: {},
      }),
    ).rejects.toMatchObject({ status: 409, code: "integration_exists" });

    expect((await cloud.get(ws, created.id))?.name).toBe("lf");
    expect(await cloud.get(ws, MISSING)).toBeNull();
    expect((await cloud.getByName(ws, "lf"))?.id).toBe(created.id);
    expect(await cloud.getByName(ws, "nope")).toBeNull();
    const page = await cloud.list(ws, { provider: "langfuse" }, { limit: 10 });
    expect(page.data.map((r) => r.id)).toEqual([created.id]);
    expect(api.calls.at(-1)?.path).toContain("provider=langfuse");
    await cloud.list(ws, {}, { limit: 5, cursor: "c1" });
    expect(api.calls.at(-1)?.path).toContain("cursor=c1");

    expect(created.version).toBe("v1");
    const updated = await cloud.update(ws, created.id, {
      version: created.version,
      host: "https://langfuse.example.com",
      credentials: { public_key: "pk-2", secret_key: "sk-2" },
      status: "active",
      lastError: null,
      lastCheckedAt: "2026-12-02T11:00:00.000Z",
    });
    expect(updated).toMatchObject({
      host: "https://langfuse.example.com",
      status: "active",
      version: "v2",
    });
    expect(api.calls.at(-1)?.body).toEqual({
      version: "v1",
      host: "https://langfuse.example.com",
      credentials: { public_key: "pk-2", secret_key: "sk-2" },
      status: "active",
      last_error: null,
      last_checked_at: "2026-12-02T11:00:00.000Z",
    });
    expect(
      await cloud.update(ws, MISSING, {
        version: "v1",
        status: "pending",
      }),
    ).toBeNull();
    // The version it was based on is stale: a conflict, nothing written.
    await expect(
      cloud.update(ws, created.id, {
        version: "v1",
        credentials: { public_key: "pk-3", secret_key: "sk-3" },
      }),
    ).rejects.toMatchObject({ status: 409, code: "integration_changed" });
    expect(api.rows.get(created.id)?.credentials).toEqual({
      public_key: "pk-2",
      secret_key: "sk-2",
    });
    // Every Cloud read carries a version, so a patch without one is a bug.
    await expect(
      cloud.update(ws, created.id, { status: "pending" }),
    ).rejects.toThrow(/version/);

    const resolved = await cloud.resolve(ws, created.id, "langfuse source");
    expect(resolved).toEqual({
      record: expect.objectContaining({
        id: created.id,
        host: "https://langfuse.example.com",
        workspace_id: ws,
      }),
      credentials: { public_key: "pk-2", secret_key: "sk-2" },
    });
    expect(api.calls.at(-1)?.body).toEqual({ use: "langfuse source" });
    expect(await cloud.resolve(ws, MISSING, "x")).toBeNull();

    expect(await cloud.delete(ws, created.id)).toBe(true);
    expect(await cloud.delete(ws, created.id)).toBe(false);
  });

  it("treats an unreachable, failing or misbehaving main API as transient", async () => {
    const api = fakeMainApi();
    const cloud = adapterFor(api);
    api.seed({ id: SEEDED, name: "x" });

    api.setMode("down");
    await expect(cloud.resolve(WORKSPACE_A, SEEDED, "x")).rejects.toMatchObject(
      {
        status: 503,
        code: "integrations_unavailable",
      },
    );
    api.setMode("5xx");
    await expect(cloud.resolve(WORKSPACE_A, SEEDED, "x")).rejects.toMatchObject(
      {
        status: 503,
        code: "integrations_unavailable",
      },
    );
    await expect(cloud.get(WORKSPACE_A, SEEDED)).rejects.toMatchObject({
      status: 503,
    });
    await expect(cloud.delete(WORKSPACE_A, SEEDED)).rejects.toMatchObject({
      status: 503,
    });
    await expect(
      cloud.list(WORKSPACE_A, {}, { limit: 1 }),
    ).rejects.toMatchObject({ status: 503 });
    // Anything else the main API answers (a 401/403 from a bad service token,
    // a 418, a body that doesn't parse) is its fault: transient for grad, so
    // it never counts toward a source's failure pause.
    for (const mode of ["401", "418", "badbody"] as const) {
      api.setMode(mode);
      for (const call of [
        () =>
          cloud.create(WORKSPACE_A, {
            name: "y",
            provider: "wandb",
            host: "https://api.wandb.ai",
            credentials: {},
          }),
        () => cloud.resolve(WORKSPACE_A, SEEDED, "x"),
        () => cloud.get(WORKSPACE_A, SEEDED),
        () => cloud.list(WORKSPACE_A, {}, { limit: 1 }),
      ]) {
        await expect(call()).rejects.toMatchObject({
          status: 503,
          code: "integrations_unavailable",
        });
      }
    }
    expect(integrationsUnavailable("why").detail).toContain("why");
  });

  it("serves the public API from the main API in Cloud mode", async () => {
    const api = fakeMainApi();
    const t = await makeTestApp({ integrations: adapterFor(api) });
    try {
      // No secrets key: grad stores nothing; the main API holds credentials.
      const res = await t.json<Json>("/v1/integrations", {
        body: {
          provider: "huggingface",
          credentials: { token: "hf_fake" },
        },
      });
      expect(res.status).toBe(201);
      expect(JSON.stringify(res.body)).not.toContain("hf_fake");
      const [row] = [...api.rows.values()];
      expect(row?.credentials).toEqual({ token: "hf_fake" });
      // A UUID from the main API: grad never parses integration ids.
      expect(res.body.id).toBe(row?.id);
      expect(res.body.id).toMatch(/^[0-9a-f-]{36}$/);
      expect(api.calls.at(-1)?.body).toEqual({
        name: "huggingface",
        provider: "huggingface",
        host: "https://huggingface.co",
        credentials: { token: "hf_fake" },
      });
      expect(
        await t.deps.store.integrations.list(WORKSPACE_A, {}, { limit: 10 }),
      ).toMatchObject({ data: [] });

      const rotated = await t.json<Json>("/v1/integrations/huggingface", {
        method: "PATCH",
        body: { credentials: { token: "hf_new" } },
      });
      expect(rotated.status).toBe(200);
      expect(row?.credentials).toEqual({ token: "hf_new" });
      expect(
        (await t.json("/v1/integrations/huggingface", { method: "DELETE" }))
          .status,
      ).toBe(204);
      expect(api.rows.size).toBe(0);
    } finally {
      await t.close();
    }
  });

  it("sends credentials only to the record's host, under grad's own URL policy", async () => {
    const api = fakeMainApi();
    const t = await makeTestApp({
      integrations: adapterFor(api),
      settings: { blockPrivateUrls: true },
    });
    try {
      const made = await t.json<Json>("/v1/integrations", {
        body: { provider: "wandb", credentials: { api_key: "wb_fake" } },
      });
      expect(made.status).toBe(201);
      const [row] = [...api.rows.values()];
      if (!row) throw new Error("no row");
      const id = String(made.body.id);

      // Only the record's host may receive its credentials.
      await expect(
        t.services.integrations.credentials(WORKSPACE_A, id, {
          use: "wandb logger",
          url: "https://evil.example.com",
        }),
      ).rejects.toMatchObject({ code: "integration_host_not_allowed" });
      expect(
        await t.services.integrations.credentials(WORKSPACE_A, id, {
          use: "wandb logger",
        }),
      ).toMatchObject({ value: "wb_fake" });

      // A host the main API returns on a private address is refused on Cloud.
      row.host = "https://10.0.0.5:8080";
      await expect(
        t.services.integrations.credentials(WORKSPACE_A, id, {
          use: "wandb logger",
        }),
      ).rejects.toMatchObject({ code: "integration_host_not_allowed" });
    } finally {
      await t.close();
    }
  });
});

describe("cloud integrations: the main API's contract", () => {
  let t: TestApp;

  afterEach(async () => t.close());

  /** A Cloud-mode app (no secrets key) over the fake main API. */
  const cloudApp = async (
    api: ReturnType<typeof fakeMainApi>,
    blockPrivateUrls = false,
  ) =>
    makeTestApp({
      integrations: adapterFor(api),
      settings: { blockPrivateUrls },
    });

  it("bases a rotation on the version it merged from; a change meanwhile is 409 integration_changed", async () => {
    const api = fakeMainApi();
    t = await cloudApp(api);
    const made = await t.json<Json>("/v1/integrations", {
      body: {
        provider: "langfuse",
        credentials: { public_key: "pk-lf-fake", secret_key: "sk-lf-fake" },
      },
    });
    expect(made.status).toBe(201);
    const id = String(made.body.id);

    // Rotating one field: merged with what resolve returned, at its version.
    const rotated = await t.json<Json>("/v1/integrations/langfuse", {
      method: "PATCH",
      body: { credentials: { secret_key: "sk-lf-new" } },
    });
    expect(rotated.status).toBe(200);
    const patch = api.calls.filter((c) => c.method === "PATCH").at(-1);
    expect(patch?.body).toMatchObject({
      version: "v1",
      credentials: { public_key: "pk-lf-fake", secret_key: "sk-lf-new" },
      status: "pending",
    });
    expect(api.rows.get(id)?.version).toBe("v2");

    // The console rotates it between grad's read and write: nothing is
    // written, and the caller gets a conflict to retry, not a 503.
    api.hooks.beforePatch = (row) => {
      api.bump(row.id);
      delete api.hooks.beforePatch;
    };
    const raced = await t.json<Json>("/v1/integrations/langfuse", {
      method: "PATCH",
      body: { credentials: { secret_key: "sk-lf-lost" } },
    });
    expect([raced.status, raced.body.code]).toEqual([
      409,
      "integration_changed",
    ]);
    expect(api.rows.get(id)?.credentials.secret_key).toBe("sk-lf-new");
  });

  it("sends credentials with every host change, even an empty set", async () => {
    const api = fakeMainApi();
    t = await cloudApp(api);
    expect(
      (
        await t.json("/v1/integrations", {
          body: { provider: "mlflow", host: "https://mlflow.example.com" },
        })
      ).status,
    ).toBe(201);
    const moved = await t.json<Json>("/v1/integrations/mlflow", {
      method: "PATCH",
      body: { host: "https://mlflow2.example.com" },
    });
    expect(moved.status).toBe(200);
    expect(api.calls.filter((c) => c.method === "PATCH").at(-1)?.body).toEqual({
      version: "v1",
      host: "https://mlflow2.example.com",
      credentials: {},
      status: "pending",
      last_error: null,
    });
  });

  it("writes a test result with last_checked_at against the probed version, re-probing when it changed", async () => {
    const api = fakeMainApi();
    t = await cloudApp(api);
    // Nothing listens there: the probe fails fast, which is all this needs.
    await t.json("/v1/integrations", {
      body: { provider: "mlflow", host: "https://127.0.0.1:1" },
    });
    const id = [...api.rows.keys()][0] ?? "";
    const resolves = () =>
      api.calls.filter((c) => c.path.endsWith("/resolve")).length;

    // Rotated once while the probe ran: probed again, then written.
    api.hooks.beforePatch = (row) => {
      api.bump(row.id);
      delete api.hooks.beforePatch;
    };
    const tested = await t.json<Json>("/v1/integrations/mlflow/test", {
      method: "POST",
    });
    expect(tested.status).toBe(200);
    expect(resolves()).toBe(2);
    expect(tested.body).toMatchObject({ status: "failing" });
    expect(api.rows.get(id)?.status).toBe("failing");
    const written = api.calls.filter((c) => c.method === "PATCH").at(-1);
    expect(written?.body).toMatchObject({
      version: api.rows.get(id)?.version,
      status: "failing",
      last_checked_at: expect.any(String),
    });

    // A newer result is already stored: the main API keeps it, and grad
    // answers with what it kept.
    const row = api.rows.get(id);
    if (!row) throw new Error("no row");
    Object.assign(row, {
      status: "active",
      last_error: null,
      last_checked_at: "2099-01-01T00:00:00.000Z",
    });
    const older = await t.json<Json>("/v1/integrations/mlflow/test", {
      method: "POST",
    });
    expect(older.body).toMatchObject({
      status: "active",
      last_checked_at: "2099-01-01T00:00:00.000Z",
    });

    // It keeps changing: after three probes, a conflict to retry.
    api.hooks.beforePatch = (changing) => api.bump(changing.id);
    const before = resolves();
    const gaveUp = await t.json<Json>("/v1/integrations/mlflow/test", {
      method: "POST",
    });
    expect([gaveUp.status, gaveUp.body.code]).toEqual([
      409,
      "integration_changed",
    ]);
    expect(resolves() - before).toBe(3);
  });

  it("requires https hosts on Cloud, both on input and at send time", async () => {
    const api = fakeMainApi();
    t = await cloudApp(api, true);
    const plain = await t.json<Json>("/v1/integrations", {
      body: { provider: "mlflow", host: "http://mlflow.example.com" },
    });
    expect([plain.status, plain.body.code]).toEqual([
      422,
      "integration_host_invalid",
    ]);
    expect(api.calls.some((c) => c.method === "POST")).toBe(false);

    const made = await t.json<Json>("/v1/integrations", {
      body: { provider: "wandb", credentials: { api_key: "wb_fake" } },
    });
    expect(made.status).toBe(201);
    const switched = await t.json<Json>("/v1/integrations/wandb", {
      method: "PATCH",
      body: {
        host: "http://wandb.example.com",
        credentials: { api_key: "wb_fake" },
      },
    });
    expect(switched.body.code).toBe("integration_host_invalid");

    // A record the main API hands back with a plain-http host gets no key.
    const row = api.rows.get(String(made.body.id));
    if (!row) throw new Error("no row");
    row.host = "http://api.wandb.ai";
    await expect(
      t.services.integrations.credentials(WORKSPACE_A, row.id, {
        use: "wandb logger",
      }),
    ).rejects.toMatchObject({ code: "integration_host_not_allowed" });
    const test = await t.json<Json>("/v1/integrations/wandb/test", {
      method: "POST",
    });
    expect(test.body.code).toBe("integration_host_not_allowed");
  });
});

describe("internal integration routes for the main API", () => {
  let t: TestApp;

  afterEach(async () => t.close());

  const claims = (
    overrides: Partial<LegacyServiceClaims>,
  ): LegacyServiceClaims => ({
    sub: "service:api",
    ws: WORKSPACE_A,
    scopes: ["integrations:usage", "integrations:rotated"],
    ...overrides,
  });
  // Today's service JWTs, as the legacy verifier answers them (it refuses a
  // user's subject itself).
  const tokens: Record<string, LegacyServiceClaims | null> = {
    good: claims({}),
    usage: claims({ scopes: ["integrations:usage"] }),
    artifacts: claims({ scopes: ["artifacts:read"] }),
    other: claims({ ws: "ws_b" }),
    user: null,
  };
  const legacyJwt: LegacyServiceVerifier = {
    verify: async (token) => tokens[token] ?? null,
  };
  const jwt: Verifier = {
    verify: async () => {
      throw new AuthError("invalid_token", "signature", "invalid");
    },
  };

  it("reports usage and resumes paused sources on rotation, for service tokens only", async () => {
    t = await makeTestApp({ secrets: cipher() });
    const internal = createInternalApp({
      tokens: t.deps.store.workerTokens,
      clock: t.clock,
      orchestratorKeys: [],
      cloud: { jwt, legacyJwt, deps: t.deps, services: t.services },
    });
    const call = (path: string, token: string | null, method = "GET") =>
      internal.request(path, {
        method,
        headers: token ? { authorization: `Bearer ${token}` } : {},
      });

    const lf = (
      await t.json<Json>("/v1/integrations", {
        body: {
          provider: "langfuse",
          credentials: { public_key: "pk-lf-fake", secret_key: "sk-lf-fake" },
        },
      })
    ).body;
    const source = (
      await t.json<Json>("/v1/datasets/support-prod/sources", {
        body: { provider: { integration: "langfuse" } },
      })
    ).body;
    const base = `/internal/v1/workspaces/${WORKSPACE_A}/integrations/${lf.id}`;

    const usage = await call(`${base}/usage`, "usage");
    expect(usage.status).toBe(200);
    expect(await usage.json()).toEqual({
      used_by: {
        count: 1,
        sources: [{ id: source.id, dataset: "support-prod" }],
        imports: [],
        runs: [],
      },
    });
    expect((await call(`${base}/usage`, null)).status).toBe(401);
    expect((await call(`${base}/usage`, "user")).status).toBe(401);
    expect((await call(`${base}/usage`, "nope")).status).toBe(401);
    expect((await call(`${base}/usage`, "artifacts")).status).toBe(403);
    expect((await call(`${base}/usage`, "other")).status).toBe(403);
    expect(
      (
        await call(
          `/internal/v1/workspaces/${WORKSPACE_A}/integrations/bad.id/usage`,
          "good",
        )
      ).status,
    ).toBe(422);
    // Cloud ids are UUIDs: accepted as they are (an unknown one is unused).
    const uuidUsage = await call(
      `/internal/v1/workspaces/${WORKSPACE_A}/integrations/${SEEDED}/usage`,
      "good",
    );
    expect(uuidUsage.status).toBe(200);
    expect((await uuidUsage.json()).used_by.count).toBe(0);

    await t.deps.store.sources.update(source.id, {
      status: "paused",
      paused_reason: "10 syncs in a row failed.",
      consecutive_failures: 10,
      next_sync_at: null,
    });
    expect((await call(`${base}/rotated`, "usage", "POST")).status).toBe(403);
    const rotated = await call(`${base}/rotated`, "good", "POST");
    expect(rotated.status).toBe(200);
    expect(await rotated.json()).toEqual({ resumed: [source.id] });
    expect((await t.json<Json>(`/v1/sources/${source.id}`)).body.status).toBe(
      "active",
    );
    expect(
      await (await call(`${base}/rotated`, "good", "POST")).json(),
    ).toEqual({
      resumed: [],
    });
  });
});

describe("Cloud never uses grad's own integrations table", () => {
  let t: TestApp;

  afterEach(async () => {
    vi.restoreAllMocks();
    await t.close();
  });

  it("logs once at boot how many local integrations it ignores (a count only)", async () => {
    t = await makeTestApp({ secrets: cipher() });
    const lines: string[] = [];
    vi.spyOn(console, "log").mockImplementation((line: unknown) => {
      lines.push(String(line));
    });
    expect(await reportIgnoredLocalIntegrations(t.deps.store)).toBe(0);
    expect(lines.join("\n")).not.toContain("ignored in Cloud mode");

    for (const name of ["lf-old", "hf-old"]) {
      await t.deps.store.integrations.create({
        id: `int_${name.replace("-", "")}`,
        workspaceId: WORKSPACE_A,
        name,
        provider: "huggingface",
        host: "https://huggingface.co",
        secretName: null,
      });
    }
    expect(await reportIgnoredLocalIntegrations(t.deps.store)).toBe(2);
    const said = lines.filter((l) => l.includes("ignored in Cloud mode"));
    expect(said).toHaveLength(1);
    expect(JSON.parse(said[0] ?? "{}")).toMatchObject({
      level: "warn",
      msg: "2 local integrations are ignored in Cloud mode",
      count: 2,
    });
    expect(said[0]).not.toContain("lf-old");

    // Cloud mode reads the main API, never those rows.
    const api = fakeMainApi();
    const cloud = await makeTestApp({ integrations: adapterFor(api) });
    try {
      expect((await cloud.json<Json>("/v1/integrations")).body.data).toEqual(
        [],
      );
    } finally {
      await cloud.close();
    }
  });

  it("answers 503 integrations_unavailable without the main API's address", async () => {
    t = await makeTestApp({
      integrations: createUnconfiguredCloudIntegrations(),
    });
    const adapter = createUnconfiguredCloudIntegrations();
    for (const call of [
      () => adapter.list(WORKSPACE_A, {}, { limit: 1 }),
      () => adapter.get(WORKSPACE_A, SEEDED),
      () => adapter.getByName(WORKSPACE_A, "x"),
      () =>
        adapter.create(WORKSPACE_A, {
          name: "x",
          provider: "wandb",
          host: "https://api.wandb.ai",
          credentials: {},
        }),
      () => adapter.update(WORKSPACE_A, SEEDED, { version: "v1" }),
      () => adapter.delete(WORKSPACE_A, SEEDED),
      () => adapter.resolve(WORKSPACE_A, SEEDED, "x"),
    ]) {
      await expect(call()).rejects.toMatchObject({
        status: 503,
        code: "integrations_unavailable",
      });
    }
    const res = await t.json<Json>("/v1/integrations");
    expect([res.status, res.body.code]).toEqual([
      503,
      "integrations_unavailable",
    ]);
  });
});
