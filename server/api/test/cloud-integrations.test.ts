import { randomBytes } from "node:crypto";

import { afterEach, describe, expect, it } from "vitest";

import {
  createCloudIntegrations,
  integrationsUnavailable,
} from "../src/cloud/integrations.js";
import type { JwtClaims, JwtVerifier } from "../src/cloud/jwt.js";
import { moveIntegrationsToCloud } from "../src/integrations/cloud-move.js";
import { createInternalApp } from "../src/routes/internal.js";
import { createSecretsCipher } from "../src/secrets.js";
import { makeTestApp, WORKSPACE_A, type TestApp } from "./fixtures/app.js";

type Json = Record<string, any>;

const BASE = "http://main-api.svc";

interface Stored extends Json {
  id: string;
  name: string;
  credentials: Json;
}

/** The main API's internal integrations routes, in memory. */
const fakeMainApi = () => {
  const rows = new Map<string, Stored>();
  const calls: Array<{ method: string; path: string; body: Json | null }> = [];
  let mode: "up" | "down" | "5xx" | "badbody" | "418" | "401" = "up";
  let n = 0;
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
      n += 1;
      const created: Stored = {
        id: (body?.id as string | undefined) ?? `int_cloud${n}`,
        workspace: ws,
        name: String(body?.name),
        provider: body?.provider,
        host: body?.host,
        allowed_hosts: body?.allowed_hosts,
        credentials: body?.credentials ?? {},
        status: "untested",
        last_error: null,
        last_checked_at: null,
        created_at: now,
        updated_at: now,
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
      Object.assign(row, body);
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
    fetchImpl,
    setMode: (next: typeof mode) => {
      mode = next;
    },
    seed: (row: Partial<Stored> & { id: string; name: string }) =>
      rows.set(row.id, {
        workspace: WORKSPACE_A,
        provider: "langfuse",
        host: "https://cloud.langfuse.com",
        allowed_hosts: ["cloud.langfuse.com"],
        credentials: {},
        status: "untested",
        last_error: null,
        last_checked_at: null,
        created_at: now,
        updated_at: now,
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
      allowedHosts: ["cloud.langfuse.com"],
      credentials: { public_key: "pk-lf-fake", secret_key: "sk-lf-fake" },
    });
    expect(created).toMatchObject({
      name: "lf",
      workspace_id: ws,
      status: "untested",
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
        allowedHosts: [],
        credentials: {},
      }),
    ).rejects.toMatchObject({ status: 409, code: "integration_exists" });

    expect((await cloud.get(ws, created.id))?.name).toBe("lf");
    expect(await cloud.get(ws, "int_missing")).toBeNull();
    expect((await cloud.getByName(ws, "lf"))?.id).toBe(created.id);
    expect(await cloud.getByName(ws, "nope")).toBeNull();
    const page = await cloud.list(ws, { provider: "langfuse" }, { limit: 10 });
    expect(page.data.map((r) => r.id)).toEqual([created.id]);
    expect(api.calls.at(-1)?.path).toContain("provider=langfuse");
    await cloud.list(ws, {}, { limit: 5, cursor: "c1" });
    expect(api.calls.at(-1)?.path).toContain("cursor=c1");

    const updated = await cloud.update(ws, created.id, {
      host: "https://langfuse.example.com",
      allowedHosts: ["langfuse.example.com"],
      credentials: { public_key: "pk-2", secret_key: "sk-2" },
      status: "ok",
      lastError: null,
      lastCheckedAt: "2026-12-02T11:00:00.000Z",
    });
    expect(updated).toMatchObject({
      host: "https://langfuse.example.com",
      status: "ok",
    });
    expect(api.calls.at(-1)?.body).toEqual({
      host: "https://langfuse.example.com",
      allowed_hosts: ["langfuse.example.com"],
      credentials: { public_key: "pk-2", secret_key: "sk-2" },
      status: "ok",
      last_error: null,
      last_checked_at: "2026-12-02T11:00:00.000Z",
    });
    expect(await cloud.update(ws, "int_missing", { status: "ok" })).toBeNull();

    const resolved = await cloud.resolve(ws, created.id, "langfuse source");
    expect(resolved).toEqual({
      record: expect.objectContaining({
        id: created.id,
        host: "https://langfuse.example.com",
        allowed_hosts: ["langfuse.example.com"],
        workspace_id: ws,
      }),
      credentials: { public_key: "pk-2", secret_key: "sk-2" },
    });
    expect(api.calls.at(-1)?.body).toEqual({ use: "langfuse source" });
    expect(await cloud.resolve(ws, "int_missing", "x")).toBeNull();

    expect(await cloud.delete(ws, created.id)).toBe(true);
    expect(await cloud.delete(ws, created.id)).toBe(false);
  });

  it("treats an unreachable, failing or misbehaving main API as transient", async () => {
    const api = fakeMainApi();
    const cloud = adapterFor(api);
    api.seed({ id: "int_x", name: "x" });

    api.setMode("down");
    await expect(
      cloud.resolve(WORKSPACE_A, "int_x", "x"),
    ).rejects.toMatchObject({
      status: 503,
      code: "integrations_unavailable",
    });
    api.setMode("5xx");
    await expect(
      cloud.resolve(WORKSPACE_A, "int_x", "x"),
    ).rejects.toMatchObject({
      status: 503,
      code: "integrations_unavailable",
    });
    await expect(cloud.get(WORKSPACE_A, "int_x")).rejects.toMatchObject({
      status: 503,
    });
    await expect(cloud.delete(WORKSPACE_A, "int_x")).rejects.toMatchObject({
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
            allowedHosts: [],
            credentials: {},
          }),
        () => cloud.resolve(WORKSPACE_A, "int_x", "x"),
        () => cloud.get(WORKSPACE_A, "int_x"),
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
      expect(row?.allowed_hosts).toEqual(["huggingface.co"]);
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

      // The main API's allow-list is not trusted beyond the record's host.
      row.allowed_hosts = ["api.wandb.ai", "evil.example.com"];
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
      row.host = "http://10.0.0.5:8080";
      row.allowed_hosts = ["10.0.0.5:8080"];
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

describe("moving integrations to Cloud", () => {
  let t: TestApp;

  afterEach(async () => t.close());

  it("moves each integration under its id with typed credentials, then forgets them", async () => {
    t = await makeTestApp({ secrets: cipher() });
    const lf = (
      await t.json<Json>("/v1/integrations", {
        body: {
          provider: "langfuse",
          name: "lf",
          credentials: { public_key: "pk-lf-fake", secret_key: "sk:lf-fake" },
        },
      })
    ).body;
    const ml = (
      await t.json<Json>("/v1/integrations", {
        body: { provider: "mlflow", host: "https://mlflow.example.com" },
      })
    ).body;
    await t.deps.store.integrations.update(WORKSPACE_A, ml.id, {
      status: "failing",
      last_error: "HTTP 500",
      last_checked_at: "2026-12-01T00:00:00.000Z",
    });
    // A migrated secret two integrations share, and a name already taken on Cloud.
    await t.services.secrets.put(WORKSPACE_A, "shared", "hf_fake", []);
    for (const [id, name] of [
      ["int_aaaa", "hf"],
      ["int_bbbb", "hf-b"],
    ] as const) {
      await t.deps.store.integrations.create({
        id,
        workspaceId: WORKSPACE_A,
        name,
        provider: "huggingface",
        host: "https://huggingface.co",
        secretName: "shared",
      });
    }
    const api = fakeMainApi();
    api.seed({ id: "int_console", name: "hf", provider: "huggingface" });
    // Already moved by an earlier boot.
    api.seed({
      id: lf.id,
      name: "lf",
      credentials: { public_key: "pk-lf-fake", secret_key: "sk:lf-fake" },
    });

    const moved = await moveIntegrationsToCloud({
      store: t.deps.store,
      secrets: t.services.secrets,
      cloud: adapterFor(api),
    });
    expect(moved).toBe(4);
    expect(api.rows.get(lf.id)?.credentials).toEqual({
      public_key: "pk-lf-fake",
      secret_key: "sk:lf-fake",
    });
    expect(api.rows.get(ml.id)).toMatchObject({
      name: "mlflow",
      host: "https://mlflow.example.com",
      credentials: {},
      status: "failing",
      last_error: "HTTP 500",
    });
    expect(api.rows.get("int_aaaa")).toMatchObject({
      name: "hf-2",
      credentials: { token: "hf_fake" },
    });
    expect(api.rows.get("int_bbbb")).toMatchObject({
      name: "hf-b",
      credentials: { token: "hf_fake" },
    });
    expect((await t.deps.store.integrations.listAll("", 100)).length).toBe(0);
    for (const name of [`integration:${lf.id}`, "shared"]) {
      expect(
        await t.deps.store.secrets.getSealed(WORKSPACE_A, name),
      ).toBeNull();
    }

    // Nothing left: a second boot moves nothing.
    expect(
      await moveIntegrationsToCloud({
        store: t.deps.store,
        secrets: t.services.secrets,
        cloud: adapterFor(api),
      }),
    ).toBe(0);
  });

  it("stops when every name is taken, and on a main API outage", async () => {
    t = await makeTestApp({ secrets: cipher() });
    await t.json("/v1/integrations", {
      body: {
        provider: "mlflow",
        name: "ml",
        host: "https://mlflow.example.com",
      },
    });
    const api = fakeMainApi();
    api.seed({ id: "int_c1", name: "ml" });
    for (let n = 2; n <= 20; n += 1)
      api.seed({ id: `int_c${n}`, name: `ml-${n}` });
    await expect(
      moveIntegrationsToCloud({
        store: t.deps.store,
        secrets: t.services.secrets,
        cloud: adapterFor(api),
      }),
    ).rejects.toThrow(/every name is taken/);

    const down = fakeMainApi();
    down.setMode("down");
    await expect(
      moveIntegrationsToCloud({
        store: t.deps.store,
        secrets: t.services.secrets,
        cloud: adapterFor(down),
      }),
    ).rejects.toMatchObject({ code: "integrations_unavailable" });
    expect((await t.deps.store.integrations.listAll("", 10)).length).toBe(1);
  });
});

describe("internal integration routes for the main API", () => {
  let t: TestApp;

  afterEach(async () => t.close());

  const claims = (overrides: Partial<JwtClaims>): JwtClaims => ({
    iss: "https://cloud.example.com",
    aud: "training",
    exp: 4_102_444_800,
    sub: "service:api",
    ws: WORKSPACE_A,
    scopes: ["integrations:usage", "integrations:rotated"],
    ...overrides,
  });
  const tokens: Record<string, JwtClaims> = {
    good: claims({}),
    usage: claims({ scopes: ["integrations:usage"] }),
    artifacts: claims({ scopes: ["artifacts:read"] }),
    other: claims({ ws: "ws_b" }),
    user: claims({ sub: "user:u1" }),
  };
  const jwt: JwtVerifier = {
    verify: async (token) => tokens[token] ?? null,
    issuedHere: () => true,
  };

  it("reports usage and resumes paused sources on rotation, for service tokens only", async () => {
    t = await makeTestApp({ secrets: cipher() });
    const internal = createInternalApp({
      tokens: t.deps.store.workerTokens,
      clock: t.clock,
      orchestratorKeys: [],
      cloud: { jwt, deps: t.deps, services: t.services },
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
