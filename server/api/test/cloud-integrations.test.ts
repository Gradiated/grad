import { randomBytes } from "node:crypto";

import { afterEach, describe, expect, it } from "vitest";

import {
  createCloudIntegrations,
  integrationsUnavailable,
} from "../src/cloud/integrations.js";
import type { JwtClaims, JwtVerifier } from "../src/cloud/jwt.js";
import { moveIntegrationsToCloud } from "../src/integrations/cloud-move.js";
import {
  allowedHostsOf,
  checkCredentials,
} from "../src/integrations/providers.js";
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

/**
 * The main API's internal integrations routes, in memory, with its contract
 * (gradiated#145): every record has a `version` that changes with its host or
 * credentials, and PATCH must send the version it is based on (409
 * integration_changed when stale, 422 without one). Creates and credential
 * changes need a complete credential set and an https host; a host change
 * needs credentials; an ok/failing status needs last_checked_at, and an older
 * result than the stored one is ignored. allowed_hosts is derived from host.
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
      const problem = refused(
        String(body?.provider),
        body?.host,
        body?.credentials,
      );
      if (problem) return json(422, problem);
      n += 1;
      const created: Stored = {
        id: (body?.id as string | undefined) ?? `int_cloud${n}`,
        workspace: ws,
        name: String(body?.name),
        provider: body?.provider,
        host: body?.host,
        allowed_hosts: allowedHostsOf(String(body?.host)),
        credentials: body?.credentials ?? {},
        status: "untested",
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
        allowed_hosts: _a,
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
      if ((status === "ok" || status === "failing") && !last_checked_at) {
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
          allowed_hosts: allowedHostsOf(String(change.host ?? row.host)),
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
        allowed_hosts: ["cloud.langfuse.com"],
        credentials: {},
        status: "untested",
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

    expect(created.version).toBe("v1");
    const updated = await cloud.update(ws, created.id, {
      version: created.version,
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
      version: "v2",
    });
    expect(api.calls.at(-1)?.body).toEqual({
      version: "v1",
      host: "https://langfuse.example.com",
      allowed_hosts: ["langfuse.example.com"],
      credentials: { public_key: "pk-2", secret_key: "sk-2" },
      status: "ok",
      last_error: null,
      last_checked_at: "2026-12-02T11:00:00.000Z",
    });
    expect(
      await cloud.update(ws, "int_missing", {
        version: "v1",
        status: "untested",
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
      cloud.update(ws, created.id, { status: "untested" }),
    ).rejects.toThrow(/version/);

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
      status: "untested",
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
          body: { provider: "phoenix", host: "https://phoenix.example.com" },
        })
      ).status,
    ).toBe(201);
    const moved = await t.json<Json>("/v1/integrations/phoenix", {
      method: "PATCH",
      body: { host: "https://phoenix2.example.com" },
    });
    expect(moved.status).toBe(200);
    expect(api.calls.filter((c) => c.method === "PATCH").at(-1)?.body).toEqual({
      version: "v1",
      host: "https://phoenix2.example.com",
      allowed_hosts: ["phoenix2.example.com"],
      credentials: {},
      status: "untested",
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
      status: "ok",
      last_error: null,
      last_checked_at: "2099-01-01T00:00:00.000Z",
    });
    const older = await t.json<Json>("/v1/integrations/mlflow/test", {
      method: "POST",
    });
    expect(older.body).toMatchObject({
      status: "ok",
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
    // Unmovable: a migrated Langfuse secret holding only a secret key, a
    // secret that went missing, and a plain-http self-hosted tool. The main
    // API takes complete credential sets and https hosts only.
    await t.services.secrets.put(WORKSPACE_A, "half", "sk-lf-only", []);
    for (const [id, name, provider, host, secretName] of [
      ["int_half", "lf-half", "langfuse", "https://cloud.langfuse.com", "half"],
      [
        "int_gone",
        "ls-gone",
        "langsmith",
        "https://api.smith.langchain.com",
        null,
      ],
      [
        "int_http",
        "ml-http",
        "mlflow",
        "http://mlflow.internal.example.com",
        null,
      ],
    ] as const) {
      await t.deps.store.integrations.create({
        id,
        workspaceId: WORKSPACE_A,
        name,
        provider,
        host,
        secretName,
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
    // The unmovable ones are reported and stay; nothing was sent for them.
    expect(
      (await t.deps.store.integrations.listAll("", 100)).map((r) => r.id),
    ).toEqual(["int_gone", "int_half", "int_http"]);
    for (const id of ["int_gone", "int_half", "int_http"]) {
      expect(api.rows.has(id)).toBe(false);
    }
    expect(
      await t.deps.store.secrets.getSealed(WORKSPACE_A, "half"),
    ).not.toBeNull();
    // The copied test result was written against the moved record's version.
    expect(
      api.calls.filter((c) => c.method === "PATCH").map((c) => c.body),
    ).toEqual([
      expect.objectContaining({
        version: expect.any(String),
        status: "failing",
        last_checked_at: "2026-12-01T00:00:00.000Z",
      }),
    ]);
    for (const name of [`integration:${lf.id}`, "shared"]) {
      expect(
        await t.deps.store.secrets.getSealed(WORKSPACE_A, name),
      ).toBeNull();
    }

    // Nothing movable left: a second boot moves nothing (and reports again).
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
