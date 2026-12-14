/**
 * Deploy through grad-server with a login (docs/AUTH_TOKENS.md step 2),
 * end to end: a user's grada_ token at grad → token exchange at the fake
 * product's token endpoint → the fake product's internal deploy routes on
 * the delegated token. grad_ keys are refused (they deploy directly).
 */
import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { createStaticWorkerAuth } from "../src/adapters.js";
import { createCloudAuth } from "../src/cloud/auth.js";
import { createAuthView, type AuthView } from "../src/cloud/auth-view.js";
import { createDeployBridge } from "../src/cloud/deployments.js";
import { b64json } from "../src/cloud/jwt.js";
import { createTokenClient } from "../src/cloud/token-client.js";
import { makeTestApp, type TestApp } from "./fixtures/app.js";
import { ManualClock } from "./fixtures/clock.js";
import { accessVerifier } from "./fixtures/cloud-verifier.js";
import {
  FAKE_ORG_ID,
  FAKE_ORG_SLUG,
  startFakeCloudApi,
  type FakeCloudApi,
} from "./fixtures/fake-cloud-api.js";
import { postgresUrl } from "./fixtures/postgres.js";

type Json = Record<string, unknown>;

const WS = "0198ae5a-2529-7c1a-801b-dc9d5f876a94";
const OTHER_WS = "0198ae5a-2529-7c1a-801b-dc9d5f876a77";
const KEY = "grad_test_deploy_key_0123456789";

describe("deploy through grad-server on delegated tokens", () => {
  let cloud: FakeCloudApi;
  let clock: ManualClock;
  let view: AuthView;
  let t: TestApp;

  beforeAll(async () => {
    clock = new ManualClock(new Date());
    cloud = await startFakeCloudApi({ databaseUrl: postgresUrl(), clock });
    view = createAuthView(cloud.authDatabaseUrl as string);
    await cloud.addKey(KEY, { workspace_id: WS, role: "admin" });
    t = await makeTestApp({
      clock,
      settings: { keysManagedByCloud: true },
      auth: createCloudAuth({
        view,
        verifier: accessVerifier({
          jwksUrl: cloud.jwksUrl,
          issuer: cloud.issuer,
          clock,
        }),
        issuer: cloud.issuer,
        workers: createStaticWorkerAuth([]),
        clock,
      }),
      deployBridge: createDeployBridge({
        internalApiBaseUrl: cloud.url,
        resource: `${cloud.url}/internal`,
        tokens: createTokenClient({
          tokenUrl: cloud.tokenUrl,
          clientId: "service:grad",
          assertionFile: "/unused",
          readAssertion: async () => cloud.serviceAccountToken,
          clock,
        }),
      }),
    });
  });
  afterAll(async () => {
    await t.close();
    await view.close();
    await cloud.close();
  });
  beforeEach(() => {
    cloud.clearFaults();
    cloud.tokenRequests.length = 0;
    cloud.deployCalls.length = 0;
    cloud.setQualification("passed");
  });

  /** A new member of `ws` with `role`, and their access token for grad. */
  const login = async (role: "admin" | "member" = "admin", ws = WS) => {
    const userId = await cloud.addMember({ workspace_id: ws, role });
    cloud.deployRoles.set(userId, role);

    return {
      userId,
      token: cloud.accessToken({ sub: userId, ws, org: FAKE_ORG_ID }),
    };
  };

  it("identifies the signed-in user's workspace and organization", async () => {
    const { userId, token } = await login("member");
    const res = await t.json<Json>("/v1/deployments/identity", { token });
    expect(res.status).toBe(200);
    expect(res.body).toMatchObject({
      user_id: userId,
      role: "member",
      workspace_id: WS,
      organization_id: FAKE_ORG_ID,
      organization_slug: FAKE_ORG_SLUG,
    });
    // A read asks for models:read on the internal audience, as service:grad.
    expect(cloud.tokenRequests).toHaveLength(1);
    expect(cloud.tokenRequests[0]).toMatchObject({
      grant_type: "urn:ietf:params:oauth:grant-type:token-exchange",
      resource: `${cloud.url}/internal`,
      scope: "models:read",
      client_id: "service:grad",
      subject_token: token.slice("grada_".length),
    });
    expect(cloud.deployCalls[0]?.claims).toMatchObject({
      sub: userId,
      ws: WS,
      act: { sub: "service:grad" },
    });
  });

  it("mints a no-store playground credential for a signed-in member", async () => {
    const { token } = await login("member");
    const res = await t.request("/v1/deployments/playground-credential", {
      method: "POST",
      token,
    });
    expect(res.status).toBe(201);
    expect(res.headers.get("cache-control")).toBe("no-store");
    const body = (await res.json()) as Json;
    expect(String(body.secret)).toMatch(/^grad_playground_/);
    expect(typeof body.expires_at).toBe("string");
    expect(cloud.tokenRequests[0]).toMatchObject({
      scope: "models:read",
      resource: `${cloud.url}/internal`,
    });
  });

  it("publishes, publishes again idempotently, promotes and reads back: the deploy flow end to end", async () => {
    const { token } = await login("admin");
    const published = await t.json<Json>(
      "/v1/deployments/models/support-triage/versions",
      { token, body: { artifact: "support-triage@3" } },
    );
    expect(published.status).toBe(201);
    expect(published.body).toMatchObject({
      name: "3",
      qualification: { outcome: "passed" },
    });
    const again = await t.json<Json>(
      "/v1/deployments/models/support-triage/versions",
      { token, body: { artifact: "support-triage@3" } },
    );
    expect(again.status).toBe(200);
    expect(again.body.id).toBe(published.body.id);

    const promoted = await t.json<Json>(
      "/v1/deployments/models/support-triage/production",
      { token, method: "PUT", body: { version_id: published.body.id } },
    );
    expect(promoted.status).toBe(200);
    expect(promoted.body).toMatchObject({
      name: "support-triage",
      production_version_id: published.body.id,
    });

    const model = await t.json<Json>("/v1/deployments/models/support-triage", {
      token,
    });
    expect(model.body.production_version_id).toBe(published.body.id);
    const version = await t.json<Json>(
      `/v1/deployments/models/support-triage/versions/${String(published.body.id)}`,
      { token },
    );
    expect(version.status).toBe(200);
    expect(version.body).toMatchObject({ adapter: { format: "lora" } });

    // Writes ask for models:deploy, reads for models:read; each exchange
    // is reused while it is valid (one per scope here).
    expect(cloud.tokenRequests.map((r) => r.scope).sort()).toEqual([
      "models:deploy",
      "models:read",
    ]);
  });

  it("passes the product's answers through: a member is refused writes (403), an unknown model is 404, a rejection 409, no capacity 503 with Retry-After", async () => {
    const member = await login("member");
    const denied = await t.json<Json>("/v1/deployments/models/m/versions", {
      token: member.token,
      body: { artifact: "m@1" },
    });
    expect(denied.status).toBe(403);

    const { token } = await login("admin");
    const missing = await t.json<Json>("/v1/deployments/models/nope", {
      token,
    });
    expect(missing.status).toBe(404);
    expect(missing.body).toMatchObject({ code: "not_found" });

    await t.json("/v1/deployments/models/m2/versions", {
      token,
      body: { artifact: "m2@1" },
    });
    const path = `/api/internal/v1/training/workspaces/${WS}/tasks/m2/production`;
    cloud.respondOnce(path, 409, {
      code: "adapter_rejected",
      title: "Rejected",
      detail: "serving rejected the adapter",
    });
    const rejected = await t.json<Json>(
      "/v1/deployments/models/m2/production",
      {
        token,
        method: "PUT",
        body: { version_id: "1" },
      },
    );
    expect(rejected.status).toBe(409);
    expect(rejected.body).toMatchObject({
      code: "adapter_rejected",
      detail: "serving rejected the adapter",
    });

    cloud.failNext(1, 503, path);
    const busy = await t.request("/v1/deployments/models/m2/production", {
      token,
      method: "PUT",
      body: { version_id: "1" },
    });
    expect(busy.status).toBe(503);
    expect(busy.headers.get("retry-after")).toBe("7");
  });

  it("keeps a user to their own workspace: another workspace's model is not reachable", async () => {
    const other = await login("admin", OTHER_WS);
    await t.json("/v1/deployments/models/private/versions", {
      token: other.token,
      body: { artifact: "private@1" },
    });
    const { token } = await login("admin");
    const res = await t.json<Json>("/v1/deployments/models/private", { token });
    expect(res.status).toBe(404);
    // The delegated token named the caller's workspace, never the other.
    expect(cloud.deployCalls.at(-1)?.claims.ws).toBe(WS);
  });

  it("refuses grad_ keys (they deploy through the Cloud API directly) and anything but a login", async () => {
    const res = await t.json<Json>("/v1/deployments/identity", { token: KEY });
    expect(res.status).toBe(403);
    expect(res.body).toMatchObject({ code: "api_key_deploys_direct" });

    const { token } = await login();
    const now = Math.floor(clock.now().getTime() / 1000);
    const claims = b64json(token.slice(6).split(".")[1] ?? "") ?? {};
    const refused = {
      expired: cloud.accessToken({ ...claims, iat: now - 700, exp: now - 100 }),
      tampered: `${token.slice(0, -4)}AAAA`,
      bare: token.slice("grada_".length),
      refresh: "gradr_q7Vf2Lk9XwP3sYbT8mNc1RjH5gZu0AeD4oIy6WtK",
      service: cloud.serviceAccessToken(["models:deploy"]),
      none: null,
    };
    for (const [name, bearer] of Object.entries(refused)) {
      const r = await t.json<Json>("/v1/deployments/models/x/versions", {
        token: bearer,
        body: { artifact: "x@1" },
      });
      expect(r.status, name).toBe(401);
    }
    expect(cloud.tokenRequests).toHaveLength(0);
    expect(cloud.deployCalls).toHaveLength(0);
  });

  it("answers 503 when the token endpoint is down, and recovers on the next call", async () => {
    const { token } = await login();
    cloud.failNext(1, 503, "/api/auth/oauth2/token");
    const down = await t.json<Json>("/v1/deployments/identity", { token });
    expect(down.status).toBe(503);
    expect(down.body).toMatchObject({ code: "cloud_auth_unavailable" });
    expect(
      (await t.json<Json>("/v1/deployments/identity", { token })).status,
    ).toBe(200);
  });

  it("validates the request before any exchange", async () => {
    const { token } = await login();
    const bad = await t.json<Json>("/v1/deployments/models/m/versions", {
      token,
      body: { artifact: "m@1", unexpected: true },
    });
    expect(bad.status).toBe(422);
    const dots = await t.json<Json>("/v1/deployments/models/..", { token });
    expect([404, 422]).toContain(dots.status);
    for (const version of ["..", "%2E%2E", "."]) {
      const res = await t.json<Json>(
        `/v1/deployments/models/m/versions/${version}`,
        { token },
      );
      expect([404, 422], version).toContain(res.status);
    }
    expect(cloud.tokenRequests).toHaveLength(0);
  });
});

describe("deploy routes elsewhere", () => {
  it("a self-hosted server answers 404 deploy_unavailable", async () => {
    const t = await makeTestApp();
    try {
      const res = await t.json<Json>("/v1/deployments/identity");
      expect(res.status).toBe(404);
      expect(res.body).toMatchObject({ code: "deploy_unavailable" });
    } finally {
      await t.close();
    }
  });

  it("a Cloud server without the token client answers 503 deploy_unavailable", async () => {
    const t = await makeTestApp({ settings: { keysManagedByCloud: true } });
    try {
      const res = await t.json<Json>("/v1/deployments/identity");
      expect(res.status).toBe(503);
      expect(res.body).toMatchObject({ code: "deploy_unavailable" });
    } finally {
      await t.close();
    }
  });
});
