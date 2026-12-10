import { randomBytes } from "node:crypto";
import { createServer, type IncomingHttpHeaders, type Server } from "node:http";
import type { AddressInfo } from "node:net";

import { afterAll, afterEach, beforeAll, describe, expect, it } from "vitest";

import { integrationsUnavailable } from "../src/cloud/integrations.js";
import {
  createLocalIntegrations,
  type IntegrationsAdapter,
} from "../src/integrations/adapter.js";
import { probeIntegration } from "../src/integrations/probe.js";
import { createSecretsCipher } from "../src/secrets.js";
import { makeTestApp, WORKSPACE_A, type TestApp } from "./fixtures/app.js";
import { FakeWorker, sftRecords, type ClaimedJob } from "./fixtures/worker.js";

type Json = Record<string, any>;

const PK = "pk-lf-fake";
const SK = "sk-lf-fake-secret";

/** A provider stand-in: records each request and answers `status`. */
interface FakeProvider {
  url: string;
  status: number;
  requests: Array<{
    method: string;
    path: string;
    headers: IncomingHttpHeaders;
    body: string;
  }>;
}

let provider: FakeProvider;
let server: Server;

beforeAll(async () => {
  provider = { url: "", status: 200, requests: [] };
  server = createServer((req, res) => {
    let body = "";
    req.on("data", (chunk: Buffer) => (body += chunk.toString()));
    req.on("end", () => {
      provider.requests.push({
        method: req.method ?? "",
        path: req.url ?? "",
        headers: req.headers,
        body,
      });
      res.writeHead(provider.status, { "Content-Type": "application/json" });
      res.end("{}");
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  provider.url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

afterAll(() => new Promise<void>((resolve) => server.close(() => resolve())));

const cipher = () =>
  createSecretsCipher({ key: randomBytes(32).toString("base64") });

const appWithSecrets = () => makeTestApp({ secrets: cipher() });

const create = (t: TestApp, body: Json, token?: string) =>
  t.json<Json>("/v1/integrations", {
    body,
    ...(token ? { token } : {}),
  });

const langfuse = (t: TestApp, name?: string, host?: string) =>
  create(t, {
    provider: "langfuse",
    ...(name ? { name } : {}),
    ...(host ? { host } : {}),
    credentials: { public_key: PK, secret_key: SK },
  });

const noLeaks = (body: unknown) => {
  const text = JSON.stringify(body);
  expect(text).not.toContain(SK);
  expect(text).not.toContain("allowed_hosts");
  expect(text).not.toContain("integration:");
  expect(text).not.toContain("integration_id");
};

describe("integrations API", () => {
  let t: TestApp;

  afterEach(async () => t.close());

  it("creates with generated names, never returning credentials or hosts it allows", async () => {
    t = await appWithSecrets();
    const first = await langfuse(t);
    expect(first.status).toBe(201);
    expect(first.body).toMatchObject({
      name: "langfuse",
      provider: "langfuse",
      host: "https://cloud.langfuse.com",
      status: "pending",
      last_error: null,
      last_checked_at: null,
      workspace_id: WORKSPACE_A,
      used_by: { count: 0, sources: [], imports: [], runs: [] },
    });
    expect(first.body.id).toMatch(/^int_[0-9a-f]{24}$/);
    noLeaks(first.body);

    const second = await langfuse(t);
    expect(second.body.name).toBe("langfuse-2");

    const taken = await langfuse(t, "langfuse");
    expect([taken.status, taken.body.code]).toEqual([
      409,
      "integration_exists",
    ]);

    const list = await t.json<Json>("/v1/integrations");
    expect(list.body.data.map((i: Json) => i.name).sort()).toEqual([
      "langfuse",
      "langfuse-2",
    ]);
    noLeaks(list.body);
    await create(t, {
      provider: "huggingface",
      credentials: { token: "hf_fake" },
    });
    const hf = await t.json<Json>("/v1/integrations?provider=huggingface");
    expect(hf.body.data.map((i: Json) => i.name)).toEqual(["huggingface"]);
    const page = await t.json<Json>("/v1/integrations?limit=1");
    expect(page.body.data).toHaveLength(1);
    expect(page.body.next_cursor).not.toBeNull();

    const got = await t.json<Json>("/v1/integrations/langfuse-2");
    expect(got.body.id).toBe(second.body.id);
    noLeaks(got.body);
    expect((await t.json("/v1/integrations/nope")).status).toBe(404);
  });

  it("validates credentials and hosts per provider", async () => {
    t = await appWithSecrets();
    const codes = async (body: Json) => {
      const res = await create(t, body);
      return [res.status, res.body.code];
    };

    expect(
      await codes({ provider: "langfuse", credentials: { public_key: PK } }),
    ).toEqual([422, "integration_credentials_invalid"]);
    expect(
      await codes({ provider: "langsmith", credentials: { token: "x" } }),
    ).toEqual([422, "integration_credentials_invalid"]);
    expect(await codes({ provider: "wandb" })).toEqual([
      422,
      "integration_credentials_invalid",
    ]);
    // Arize Phoenix was dropped: an unknown provider like any other.
    expect(
      await codes({ provider: "phoenix", host: "https://phoenix.example.com" }),
    ).toEqual([422, "validation_error"]);
    expect(await codes({ provider: "mlflow" })).toEqual([
      422,
      "integration_host_required",
    ]);
    expect(
      await codes({
        provider: "huggingface",
        host: "https://hf-mirror.example.com",
        credentials: { token: "hf_fake" },
      }),
    ).toEqual([422, "integration_host_invalid"]);
    expect(
      await codes({
        provider: "langfuse",
        host: "ftp://langfuse.example.com",
        credentials: { public_key: PK, secret_key: SK },
      }),
    ).toEqual([422, "integration_host_invalid"]);
    expect(
      await codes({
        provider: "langfuse",
        host: "http://169.254.169.254",
        credentials: { public_key: PK, secret_key: SK },
      }),
    ).toEqual([422, "integration_host_invalid"]);
    expect(
      await codes({
        provider: "langfuse",
        credentials: { public_key: PK, secret_key: SK, extra: "x" },
      }),
    ).toEqual([422, "unknown_field"]);

    // Optional credentials: an MLflow server without auth.
    const mlflow = await create(t, {
      provider: "mlflow",
      host: `${provider.url}/`,
    });
    expect(mlflow.status).toBe(201);
    expect(mlflow.body.host).toBe(provider.url);
    const hf = await create(t, {
      provider: "huggingface",
      host: "https://huggingface.co",
      credentials: { token: "hf_fake" },
    });
    expect(hf.body.host).toBe("https://huggingface.co");
  });

  it("needs the integrations scopes, and a secrets key to store credentials", async () => {
    t = await makeTestApp();
    const nokey = await langfuse(t);
    expect([nokey.status, nokey.body.code]).toEqual([
      501,
      "secrets_unavailable",
    ]);
    // Nothing to seal: fine without a key.
    expect(
      (await create(t, { provider: "mlflow", host: provider.url })).status,
    ).toBe(201);

    const reader = await t.mintKey(WORKSPACE_A, ["integrations:read"]);
    const other = await t.mintKey(WORKSPACE_A, ["datasets:write"]);
    expect((await t.json("/v1/integrations", { token: other })).status).toBe(
      403,
    );
    expect((await t.json("/v1/integrations", { token: reader })).status).toBe(
      200,
    );
    expect(
      (await create(t, { provider: "mlflow", host: provider.url }, reader))
        .status,
    ).toBe(403);
    expect(
      (
        await t.json("/v1/integrations/mlflow", {
          method: "DELETE",
          token: reader,
        })
      ).status,
    ).toBe(403);
    const otherWs = await t.mintKey("ws_b", ["admin"]);
    expect(
      (await t.json("/v1/integrations/mlflow", { token: otherWs })).status,
    ).toBe(404);
  });

  it("tests the connection with each provider's auth and records the status", async () => {
    t = await appWithSecrets();
    const cases: Array<{
      body: Json;
      path: string;
      header: (h: IncomingHttpHeaders) => void;
    }> = [
      {
        body: {
          provider: "langfuse",
          credentials: { public_key: PK, secret_key: SK },
        },
        path: "/api/public/projects",
        header: (h) =>
          expect(h.authorization).toBe(
            `Basic ${Buffer.from(`${PK}:${SK}`).toString("base64")}`,
          ),
      },
      {
        body: { provider: "langsmith", credentials: { api_key: "ls-fake" } },
        path: "/api/v1/sessions?limit=1",
        header: (h) => expect(h["x-api-key"]).toBe("ls-fake"),
      },
      {
        body: { provider: "braintrust", credentials: { api_key: "bt-fake" } },
        path: "/v1/project?limit=1",
        header: (h) => expect(h.authorization).toBe("Bearer bt-fake"),
      },
      {
        body: {
          provider: "posthog",
          credentials: { personal_api_key: "phx_fake" },
        },
        path: "/api/users/@me/",
        header: (h) => expect(h.authorization).toBe("Bearer phx_fake"),
      },
      {
        body: { provider: "wandb", credentials: { api_key: "wb-fake" } },
        path: "/graphql",
        header: (h) =>
          expect(h.authorization).toBe(
            `Basic ${Buffer.from("api:wb-fake").toString("base64")}`,
          ),
      },
      {
        body: { provider: "mlflow", credentials: { token: "ml-fake" } },
        path: "/api/2.0/mlflow/experiments/search?max_results=1",
        header: (h) => expect(h.authorization).toBe("Bearer ml-fake"),
      },
      {
        body: { provider: "mlflow", name: "mlflow-open" },
        path: "/api/2.0/mlflow/experiments/search?max_results=1",
        header: (h) => expect(h.authorization).toBeUndefined(),
      },
    ];

    for (const c of cases) {
      provider.requests = [];
      provider.status = 200;
      const made = await create(t, { ...c.body, host: provider.url });
      expect(made.status).toBe(201);
      t.clock.advanceSeconds(5);
      const tested = await t.json<Json>(
        `/v1/integrations/${made.body.name}/test`,
        { method: "POST" },
      );
      expect(tested.status).toBe(200);
      expect(tested.body).toMatchObject({
        status: "active",
        last_error: null,
        last_checked_at: t.clock.now().toISOString(),
      });
      expect(provider.requests).toHaveLength(1);
      expect(provider.requests[0]?.path).toBe(c.path);
      c.header(provider.requests[0]!.headers);
      noLeaks(tested.body);
    }

    provider.status = 401;
    const failing = await t.json<Json>("/v1/integrations/langfuse/test", {
      method: "POST",
    });
    expect(failing.body.status).toBe("failing");
    expect(failing.body.last_error).toBe(
      "langfuse rejected the credentials (HTTP 401).",
    );
    provider.status = 500;
    const broken = await t.json<Json>("/v1/integrations/langfuse/test", {
      method: "POST",
    });
    expect(broken.body.last_error).toBe(`${provider.url} answered HTTP 500.`);
    provider.status = 302;
    const moved = await t.json<Json>("/v1/integrations/langfuse/test", {
      method: "POST",
    });
    expect(moved.body.last_error).toContain("a redirect");
    provider.status = 200;

    const dead = await create(t, {
      provider: "mlflow",
      name: "dead",
      host: "http://127.0.0.1:1",
    });
    const unreachable = await t.json<Json>(
      `/v1/integrations/${dead.body.name}/test`,
      {
        method: "POST",
      },
    );
    expect(unreachable.body.status).toBe("failing");
    expect(unreachable.body.last_error).toContain("Could not reach");
    const nowhere = await create(t, {
      provider: "mlflow",
      name: "nowhere",
      host: "http://grad-test-no-such-host.invalid",
    });
    const unresolved = await t.json<Json>(
      `/v1/integrations/${nowhere.body.name}/test`,
      {
        method: "POST",
      },
    );
    expect(unresolved.body.last_error).toContain("Could not resolve");
    expect(
      (await t.json("/v1/integrations/nope/test", { method: "POST" })).status,
    ).toBe(404);
  });

  it("refuses to probe a host that resolves to a blocked address", async () => {
    t = await makeTestApp({
      secrets: cipher(),
      settings: { blockPrivateUrls: true },
    });
    const made = await create(t, {
      provider: "mlflow",
      host: "https://localhost.example.invalid",
    });
    expect(made.status).toBe(201);
    // A record pointing at loopback gets no request at all on Cloud...
    await t.deps.store.integrations.update(WORKSPACE_A, made.body.id, {
      host: "https://localhost:9",
    });
    const tested = await t.json<Json>("/v1/integrations/mlflow/test", {
      method: "POST",
    });
    expect([tested.status, tested.body.code]).toEqual([
      422,
      "integration_host_not_allowed",
    ]);
    // ...and the probe itself re-checks what a name resolves to (localhost
    // is loopback), so a public-looking name can't reach a private address.
    const probed = await probeIntegration(
      "mlflow",
      "https://localhost:9",
      {},
      { blockPrivate: true },
    );
    expect(probed.ok).toBe(false);
    expect(probed.error).toContain("may not connect to");

    // Actionable 401/403 hints tell users which key type or permission to fix.
    const fake401: typeof fetch = async () => new Response("", { status: 401 });
    const fake403: typeof fetch = async () => new Response("", { status: 403 });
    const phcProbe = await probeIntegration(
      "posthog",
      "https://us.posthog.com",
      { personal_api_key: "phc_project_capture_token" },
      { blockPrivate: false, fetchImpl: fake401 },
    );
    expect(phcProbe.ok).toBe(false);
    expect(phcProbe.error).toContain("phc_");
    expect(phcProbe.error).toContain("query:read");

    const lsProbe = await probeIntegration(
      "langsmith",
      "https://api.smith.langchain.com",
      { api_key: "lsv2_tr_tracing_only" },
      { blockPrivate: false, fetchImpl: fake403 },
    );
    expect(lsProbe.ok).toBe(false);
    expect(lsProbe.error).toContain("tracing-only");

    const btProbe = await probeIntegration(
      "braintrust",
      "https://api.braintrust.dev",
      { api_key: "sk-bad" },
      { blockPrivate: false, fetchImpl: fake401 },
    );
    expect(btProbe.ok).toBe(false);
    expect(btProbe.error).toContain("BRAINTRUST_API_KEY");
  });

  it("rotates credentials field by field, and needs them all again for a new host", async () => {
    t = await appWithSecrets();
    const made = (await langfuse(t, "lf", provider.url)).body;
    await t.deps.store.integrations.update(WORKSPACE_A, made.id, {
      status: "failing",
      last_error: "old",
    });

    const rotated = await t.json<Json>("/v1/integrations/lf", {
      method: "PATCH",
      body: { credentials: { secret_key: "sk-lf-new" } },
    });
    expect(rotated.status).toBe(200);
    expect(rotated.body).toMatchObject({
      status: "pending",
      last_error: null,
    });
    const resolved = await t.services.integrations.credentials(
      WORKSPACE_A,
      made.id,
      { use: "test" },
    );
    expect(resolved?.value).toBe(`${PK}:sk-lf-new`);

    const foreign = await t.json<Json>("/v1/integrations/lf", {
      method: "PATCH",
      body: { credentials: { token: "x" } },
    });
    expect(foreign.body.code).toBe("integration_credentials_invalid");

    const moveBare = await t.json<Json>("/v1/integrations/lf", {
      method: "PATCH",
      body: { host: "https://langfuse.example.com" },
    });
    expect([moveBare.status, moveBare.body.code]).toEqual([
      422,
      "integration_credentials_required",
    ]);
    const movePartial = await t.json<Json>("/v1/integrations/lf", {
      method: "PATCH",
      body: {
        host: "https://langfuse.example.com",
        credentials: { secret_key: "sk-lf-other" },
      },
    });
    expect(movePartial.body.code).toBe("integration_credentials_invalid");
    const moved = await t.json<Json>("/v1/integrations/lf", {
      method: "PATCH",
      body: {
        host: "https://langfuse.example.com",
        credentials: { public_key: "pk-lf-2", secret_key: "sk-lf-2" },
      },
    });
    expect(moved.status).toBe(200);
    expect(moved.body.host).toBe("https://langfuse.example.com");
    expect(
      (
        await t.services.integrations.credentials(WORKSPACE_A, made.id, {
          use: "test",
        })
      )?.value,
    ).toBe("pk-lf-2:sk-lf-2");
    // Back to the public host (null), with credentials again.
    const reset = await t.json<Json>("/v1/integrations/lf", {
      method: "PATCH",
      body: {
        host: null,
        credentials: { public_key: "pk-lf-3", secret_key: "sk-lf-3" },
      },
    });
    expect(reset.body.host).toBe("https://cloud.langfuse.com");

    // A credential-less integration moves freely; clearing optional ones works.
    await create(t, { provider: "mlflow", name: "ml", host: provider.url });
    const mlMoved = await t.json<Json>("/v1/integrations/ml", {
      method: "PATCH",
      body: { host: "https://mlflow.example.com" },
    });
    expect(mlMoved.status).toBe(200);
    await t.json("/v1/integrations/ml", {
      method: "PATCH",
      body: { credentials: { token: "ml-fake" } },
    });
    const ml = await t.deps.store.integrations.getByName(WORKSPACE_A, "ml");
    expect(ml?.secret_name).toBe(`integration:${ml?.id}`);
    expect(
      (await t.json("/v1/integrations/nope", { method: "PATCH", body: {} }))
        .status,
    ).toBe(404);

    // The credentials can't be sent anywhere but the integration's host.
    await expect(
      t.services.integrations.credentials(WORKSPACE_A, made.id, {
        use: "test",
        url: "https://evil.example.com",
      }),
    ).rejects.toMatchObject({ code: "integration_host_not_allowed" });
    await expect(
      t.services.integrations.credentials(WORKSPACE_A, made.id, {
        use: "test",
        url: "not a url",
      }),
    ).rejects.toMatchObject({ code: "integration_host_not_allowed" });
    expect(
      await t.services.integrations.credentials(WORKSPACE_A, "int_gone", {
        use: "test",
      }),
    ).toBeNull();
  });

  it("keeps a secret two migrated integrations share until neither uses it", async () => {
    t = await appWithSecrets();
    await t.services.secrets.put(WORKSPACE_A, "shared", "hf_fake");
    for (const id of ["int_a", "int_b"]) {
      await t.deps.store.integrations.create({
        id,
        workspaceId: WORKSPACE_A,
        name: id.replace("_", "-"),
        provider: "huggingface",
        host: "https://huggingface.co",
        secretName: "shared",
      });
    }
    expect(
      (
        await t.services.integrations.credentials(WORKSPACE_A, "int_a", {
          use: "test",
          url: "https://huggingface.co",
        })
      )?.value,
    ).toBe("hf_fake");
    // Rotating one moves it to its own secret; the other keeps the shared one.
    await t.json("/v1/integrations/int-a", {
      method: "PATCH",
      body: { credentials: { token: "hf_new" } },
    });
    expect(
      await t.deps.store.secrets.getSealed(WORKSPACE_A, "shared"),
    ).not.toBeNull();
    expect(
      (await t.json("/v1/integrations/int-a", { method: "DELETE" })).status,
    ).toBe(204);
    expect(
      await t.deps.store.secrets.getSealed(WORKSPACE_A, "integration:int_a"),
    ).toBeNull();
    expect(
      (await t.json("/v1/integrations/int-b", { method: "DELETE" })).status,
    ).toBe(204);
    expect(
      await t.deps.store.secrets.getSealed(WORKSPACE_A, "shared"),
    ).toBeNull();
  });
});

describe("integrations in sources, imports and loggers", () => {
  let t: TestApp;
  let worker: FakeWorker;

  afterEach(async () => t.close());

  const setup = async (overrides: Parameters<typeof makeTestApp>[0] = {}) => {
    t = await makeTestApp({ secrets: cipher(), ...overrides });
    worker = new FakeWorker(t);
  };

  const addSource = (provider: Json, dataset = "support-prod") =>
    t.json<Json>(`/v1/datasets/${dataset}/sources`, { body: { provider } });

  const claimImport = async (): Promise<ClaimedJob | null> =>
    worker.claim({ kinds: ["import"] });

  const syncNow = (id: string) => {
    t.clock.advanceSeconds(61);
    return t.json<Json>(`/v1/sources/${id}/sync`, { body: {} });
  };

  const getSource = async (id: string) =>
    (await t.json<Json>(`/v1/sources/${id}`)).body;

  it("resolves a source's integration: by name, the only one, none or several", async () => {
    await setup();
    const none = await addSource({ kind: "langfuse" });
    expect([none.status, none.body.code]).toEqual([
      422,
      "integration_required",
    ]);
    expect(none.body.detail).toContain("grad integrations add langfuse");
    const neither = await addSource({ filters: {} });
    expect(neither.body.code).toBe("source_provider_required");

    await langfuse(t, "lf-prod");
    const only = await addSource({ kind: "langfuse" });
    expect(only.status).toBe(201);
    expect(only.body.provider).toEqual({
      kind: "langfuse",
      integration: "lf-prod",
      project: null,
      filters: {},
    });
    noLeaks(only.body);

    // By name alone: the kind is the integration's provider.
    const byName = await addSource({ integration: "lf-prod" }, "other");
    expect(byName.body.provider.kind).toBe("langfuse");

    await langfuse(t, "lf-dev");
    const several = await addSource({ kind: "langfuse" });
    expect([several.status, several.body.code]).toEqual([
      422,
      "integration_ambiguous",
    ]);
    expect(several.body.integrations.sort()).toEqual(["lf-dev", "lf-prod"]);
    expect(
      (await addSource({ kind: "langfuse", integration: "lf-dev" })).status,
    ).toBe(201);

    const missing = await addSource({ integration: "nope" });
    expect(missing.body.code).toBe("integration_not_found");
    const missingKind = await addSource({
      kind: "langfuse",
      integration: "nope",
    });
    expect(missingKind.body.code).toBe("integration_not_found");
    await create(t, {
      provider: "huggingface",
      credentials: { token: "hf_fake" },
    });
    const mismatch = await addSource({
      kind: "langfuse",
      integration: "huggingface",
    });
    expect(mismatch.body.code).toBe("integration_provider_mismatch");
    const hfSource = await addSource({ integration: "huggingface" });
    expect(hfSource.body.code).toBe("source_provider_unsupported");
  });

  it("refuses an integration on the gradiated source", async () => {
    await setup({
      traces: {
        pull: async () => ({ records: [], cursor: null, has_more: false }),
      },
    });
    await langfuse(t, "lf");
    const res = await addSource({ kind: "gradiated", integration: "lf" });
    expect([res.status, res.body.code]).toEqual([
      422,
      "source_integration_unsupported",
    ]);
    expect(
      (await addSource({ kind: "gradiated" })).body.provider.integration,
    ).toBeNull();
  });

  it("hands a sync the integration's host and credentials at claim time only", async () => {
    await setup();
    await langfuse(t, "lf", "https://langfuse.example.com");
    const source = (await addSource({ integration: "lf" })).body;
    await syncNow(source.id);
    const job = await claimImport();
    expect(job?.import?.source).toMatchObject({
      host: "https://langfuse.example.com",
      secret: `${PK}:${SK}`,
    });
  });

  it("rotating credentials resumes the paused sources that use the integration", async () => {
    await setup();
    await langfuse(t, "lf");
    await langfuse(t, "lf-other");
    const paused = (await addSource({ integration: "lf" }, "a")).body;
    const active = (await addSource({ integration: "lf" }, "b")).body;
    const elsewhere = (await addSource({ integration: "lf-other" }, "c")).body;
    for (const id of [paused.id, elsewhere.id]) {
      await t.deps.store.sources.update(id, {
        status: "paused",
        paused_reason: "10 syncs in a row failed.",
        consecutive_failures: 10,
        next_sync_at: null,
      });
    }

    // A host-only change doesn't resume anything.
    await t.json("/v1/integrations/lf", {
      method: "PATCH",
      body: {},
    });
    expect((await getSource(paused.id)).status).toBe("paused");

    const res = await t.json<Json>("/v1/integrations/lf", {
      method: "PATCH",
      body: { credentials: { secret_key: "sk-lf-rotated" } },
    });
    expect(res.status).toBe(200);
    expect(await getSource(paused.id)).toMatchObject({
      status: "active",
      paused_reason: null,
      consecutive_failures: 0,
    });
    expect((await getSource(active.id)).status).toBe("active");
    expect((await getSource(elsewhere.id)).status).toBe("paused");
    expect(
      await t.services.integrations.rotated(WORKSPACE_A, "int_unused"),
    ).toEqual([]);
  });

  it("refuses to delete an integration in use and says what uses it", async () => {
    await setup();
    await langfuse(t, "lf");
    await create(t, {
      provider: "huggingface",
      credentials: { token: "hf_fake" },
    });
    await create(t, { provider: "wandb", credentials: { api_key: "wb-fake" } });
    const source = (await addSource({ integration: "lf" })).body;

    const del = await t.json<Json>("/v1/integrations/lf", { method: "DELETE" });
    expect([del.status, del.body.code]).toEqual([409, "integration_in_use"]);
    expect(del.body.used_by).toEqual({
      count: 1,
      sources: [{ id: source.id, dataset: "support-prod" }],
      imports: [],
      runs: [],
    });
    expect(del.body.detail).toContain("support-prod");

    const imp = await t.json<Json>("/v1/datasets/hf-data/imports", {
      body: { source: { kind: "hf", repo: "org/private" } },
    });
    expect(imp.status).toBe(202);
    const hfDel = await t.json<Json>("/v1/integrations/huggingface", {
      method: "DELETE",
    });
    expect(hfDel.body.used_by).toMatchObject({
      count: 1,
      imports: [{ id: imp.body.id }],
    });

    await t.json("/v1/datasets/support/records", {
      body: { records: sftRecords(20) },
    });
    const run = await t.json<Json>("/v1/runs", {
      body: {
        dataset: "support",
        name: "logged",
        recipe: {
          kind: "sft",
          model: "test/tiny-qwen3",
          batch_size: 4,
          loggers: [{ kind: "wandb", project: "rl" }],
        },
      },
    });
    expect(run.status).toBe(202);
    const wbDel = await t.json<Json>("/v1/integrations/wandb", {
      method: "DELETE",
    });
    expect(wbDel.body.used_by).toMatchObject({
      count: 1,
      runs: [{ id: run.body.id, name: "logged" }],
    });
    expect(wbDel.body.detail).toContain("runs logged");
    const usage = await t.json<Json>("/v1/integrations/wandb");
    expect(usage.body.used_by.count).toBe(1);

    expect(
      (await t.json(`/v1/sources/${source.id}`, { method: "DELETE" })).status,
    ).toBe(204);
    expect(
      (await t.json("/v1/integrations/lf", { method: "DELETE" })).status,
    ).toBe(204);
    expect(
      (await t.json("/v1/integrations/lf", { method: "DELETE" })).status,
    ).toBe(404);
  });

  it("pauses a source whose integration was deleted underneath it", async () => {
    await setup();
    const lf = (await langfuse(t, "lf")).body;
    const source = (await addSource({ integration: "lf" })).body;
    await t.deps.store.integrations.delete(WORKSPACE_A, lf.id);

    await syncNow(source.id);
    expect(await claimImport()).toBeNull();
    const s = await getSource(source.id);
    expect(s).toMatchObject({
      status: "paused",
      last_error: "Integration 'lf' was deleted.",
      next_sync_at: null,
    });
    expect(s.paused_reason).toContain("Integration deleted");
  });

  it("doesn't count a sync against its source while integrations are unavailable", async () => {
    let inner: IntegrationsAdapter | null = null;
    let down = false;
    const use = () => inner as IntegrationsAdapter;
    const proxy: IntegrationsAdapter = {
      list: (...a) => use().list(...a),
      get: (...a) => use().get(...a),
      getByName: (...a) => use().getByName(...a),
      create: (...a) => use().create(...a),
      update: (...a) => use().update(...a),
      delete: (...a) => use().delete(...a),
      resolve: (...a) =>
        down
          ? Promise.reject(integrationsUnavailable("test outage"))
          : use().resolve(...a),
    };
    await setup({ integrations: proxy });
    inner = createLocalIntegrations({
      integrations: t.deps.store.integrations,
      secrets: t.services.secrets,
      transaction: (fn) => t.deps.store.transaction(fn),
    });
    await langfuse(t, "lf");
    const source = (
      await t.json<Json>("/v1/datasets/support-prod/sources", {
        body: { provider: { integration: "lf" }, schedule: "*/15 * * * *" },
      })
    ).body;

    down = true;
    for (let i = 0; i < 3; i += 1) {
      await syncNow(source.id);
      expect(await claimImport()).toBeNull();
    }
    const s = await getSource(source.id);
    expect(s).toMatchObject({ status: "active", consecutive_failures: 0 });
    expect(s.last_error).toContain("unavailable");
    expect(s.last_sync.status).toBe("failed");

    down = false;
    await syncNow(source.id);
    expect((await claimImport())?.import?.source.secret).toBe(`${PK}:${SK}`);
  });

  it("uses the only huggingface integration for HF imports, else public access", async () => {
    await setup();
    const publicImport = await t.json<Json>("/v1/datasets/pub/imports", {
      body: { source: { kind: "hf", repo: "org/public" } },
    });
    expect(publicImport.status).toBe(202);
    expect(publicImport.body.source.integration).toBeUndefined();
    const pub = await claimImport();
    expect(pub?.import?.source.token).toBeUndefined();
    await worker.complete(pub!, { status: "failed", error: "done" });

    await create(t, {
      provider: "huggingface",
      name: "hf",
      credentials: { token: "hf_fake" },
    });
    const one = await t.json<Json>("/v1/datasets/priv/imports", {
      body: { source: { kind: "hf", repo: "org/private" } },
    });
    expect(one.body.source.integration).toBe("hf");
    noLeaks(one.body);
    const listed = await t.json<Json>(`/v1/imports/${one.body.id}`);
    noLeaks(listed.body);
    const claimed = await claimImport();
    expect(claimed?.import?.source).toMatchObject({
      integration: "hf",
      token: "hf_fake",
    });
    expect(claimed?.import?.source.integration_id).toBeUndefined();
    await worker.complete(claimed!, { status: "failed", error: "done" });

    await create(t, {
      provider: "huggingface",
      name: "hf-2",
      credentials: { token: "hf_two" },
    });
    const several = await t.json<Json>("/v1/datasets/priv/imports", {
      body: { source: { kind: "hf", repo: "org/private" } },
    });
    expect([several.status, several.body.code]).toEqual([
      422,
      "integration_ambiguous",
    ]);
    expect(several.body.integrations.sort()).toEqual(["hf", "hf-2"]);
    const named = await t.json<Json>("/v1/datasets/priv/imports", {
      body: {
        source: { kind: "hf", repo: "org/private", integration: "hf-2" },
      },
    });
    expect(named.status).toBe(202);

    // Deleted before the claim: the import fails instead of going public.
    const hf2 = await t.deps.store.integrations.getByName(WORKSPACE_A, "hf-2");
    await t.deps.store.integrations.delete(WORKSPACE_A, hf2!.id);
    expect(await claimImport()).toBeNull();
    const failed = await t.json<Json>(`/v1/imports/${named.body.id}`);
    expect(failed.body.status).toBe("failed");
    expect(failed.body.error).toContain("was deleted");
  });

  it("uses huggingface integrations for HF artifact imports", async () => {
    await setup();
    const body = (integration?: string) => ({
      source: {
        kind: "hf",
        repo: "org/adapter",
        ...(integration ? { integration } : {}),
      },
      base_model: "test/tiny-qwen3",
    });
    const pub = await t.json<Json>("/v1/artifact-imports", { body: body() });
    expect(pub.status).toBe(202);
    expect(pub.body.source.integration).toBeNull();
    const pubJob = (await claimImport()) as ClaimedJob & {
      artifact_import: Json;
    };
    expect(pubJob.artifact_import.source.token).toBeUndefined();
    await worker.complete(pubJob, { status: "failed", error: "done" });

    await create(t, {
      provider: "huggingface",
      name: "hf",
      credentials: { token: "hf_fake" },
    });
    const priv = await t.json<Json>("/v1/artifact-imports", { body: body() });
    expect(priv.body.source.integration).toBe("hf");
    noLeaks(priv.body);
    const job = (await claimImport()) as ClaimedJob & { artifact_import: Json };
    expect(job.artifact_import.source).toMatchObject({
      kind: "hf",
      token: "hf_fake",
    });
    await worker.complete(job, { status: "failed", error: "done" });

    const missing = await t.json<Json>("/v1/artifact-imports", {
      body: body("nope"),
    });
    expect(missing.body.code).toBe("integration_not_found");

    const again = await t.json<Json>("/v1/artifact-imports", {
      body: body("hf"),
    });
    const hf = await t.deps.store.integrations.getByName(WORKSPACE_A, "hf");
    await t.deps.store.integrations.delete(WORKSPACE_A, hf!.id);
    expect(await claimImport()).toBeNull();
    const failed = await t.json<Json>(`/v1/artifact-imports/${again.body.id}`);
    expect(failed.body.status).toBe("failed");
  });

  it("resolves logger integrations at plan time and their keys at claim", async () => {
    await setup();
    await t.json("/v1/datasets/support/records", {
      body: { records: sftRecords(20) },
    });
    const runBody = (loggers: Json[]) => ({
      dataset: "support",
      name: "logged",
      recipe: { kind: "sft", model: "test/tiny-qwen3", batch_size: 4, loggers },
    });

    const none = await t.json<Json>("/v1/runs/plan", {
      body: runBody([{ kind: "wandb", project: "rl" }]),
    });
    expect([none.status, none.body.code]).toEqual([
      422,
      "integration_required",
    ]);

    await create(t, {
      provider: "wandb",
      host: "https://wandb.example.com",
      credentials: { api_key: "wb-fake" },
    });
    await create(t, { provider: "mlflow", host: "https://mlflow.example.com" });
    const loggers = [
      { kind: "wandb", project: "rl" },
      { kind: "mlflow", experiment: "exp" },
    ];
    const plan = await t.json<Json>("/v1/runs/plan", {
      body: runBody(loggers),
    });
    expect(plan.status).toBe(200);
    expect(plan.body.resolved_config.loggers).toEqual([
      { kind: "wandb", project: "rl", integration: "wandb" },
      { kind: "mlflow", experiment: "exp", integration: "mlflow" },
    ]);

    const run = await t.json<Json>("/v1/runs", { body: runBody(loggers) });
    expect(run.status).toBe(202);
    noLeaks(run.body);
    noLeaks((await t.json(`/v1/runs/${run.body.id}`)).body);

    const job = (await worker.claim({ kinds: ["train"] })) as ClaimedJob & {
      loggers: Json[];
    };
    expect(job.loggers).toEqual([
      {
        kind: "wandb",
        project: "rl",
        host: "https://wandb.example.com",
        api_key: "wb-fake",
      },
      {
        kind: "mlflow",
        experiment: "exp",
        tracking_uri: "https://mlflow.example.com",
      },
    ]);

    await create(t, {
      provider: "wandb",
      name: "wandb-2",
      credentials: { api_key: "wb-2" },
    });
    const several = await t.json<Json>("/v1/runs/plan", {
      body: runBody([{ kind: "wandb", project: "rl" }]),
    });
    expect(several.body.code).toBe("integration_ambiguous");
  });

  it("leaves out a logger whose integration was deleted before the claim", async () => {
    await setup();
    await t.json("/v1/datasets/support/records", {
      body: { records: sftRecords(20) },
    });
    const wb = (
      await create(t, {
        provider: "wandb",
        credentials: { api_key: "wb-fake" },
      })
    ).body;
    await t.json("/v1/runs", {
      body: {
        dataset: "support",
        name: "logged",
        recipe: {
          kind: "sft",
          model: "test/tiny-qwen3",
          batch_size: 4,
          loggers: [{ kind: "wandb", project: "rl", integration: "wandb" }],
        },
      },
    });
    await t.deps.store.integrations.delete(WORKSPACE_A, wb.id);
    const job = (await worker.claim({ kinds: ["train"] })) as ClaimedJob & {
      loggers: Json[];
    };
    expect(job.loggers).toEqual([]);
  });
});
