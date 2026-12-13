import { randomUUID } from "node:crypto";

import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { createStaticWorkerAuth, hashApiKey } from "../src/adapters.js";
import { createCloudAuth } from "../src/cloud/auth.js";
import { createAuthView, type AuthView } from "../src/cloud/auth-view.js";
import { createJwksCache } from "@gradiated/auth";

import { createLegacyVerifier, looksLikeJwt } from "../src/cloud/jwt.js";
import { accessVerifier } from "./fixtures/cloud-verifier.js";
import { scopesFor } from "../src/cloud/roles.js";
import { ApiError } from "../src/errors.js";
import { makeTestApp } from "./fixtures/app.js";
import { ManualClock } from "./fixtures/clock.js";
import {
  FAKE_ORG_ID,
  startFakeCloudApi,
  type FakeCloudApi,
} from "./fixtures/fake-cloud-api.js";
import { postgresUrl } from "./fixtures/postgres.js";

const WS = "8f0e7c52-2d7e-4c39-9a51-0a5b3c1d2e3f";
const WORKER_KEY = "grad_worker_secret";

const expectApiError = async (
  promise: Promise<unknown>,
  status: number,
  code: string,
) => {
  const error = await promise.then(
    () => null,
    (e: unknown) => e,
  );
  expect(error).toBeInstanceOf(ApiError);
  expect(error).toMatchObject({ status, code });
};

describe("Cloud roles", () => {
  it("admins get every scope; members train; per-key scopes only narrow", () => {
    expect(scopesFor("admin", null)).toEqual(["admin"]);
    expect(scopesFor("member", [])).toEqual([
      "datasets:read",
      "datasets:write",
      "runs:read",
      "runs:write",
      "artifacts:read",
      "artifacts:write",
      "sources:read",
    ]);
    expect(
      scopesFor("member", [
        "runs:read",
        "integrations:write",
        "admin",
        "bogus",
      ]),
    ).toEqual(["runs:read"]);
    expect(scopesFor("admin", ["integrations:write", "runs:read"])).toEqual([
      "integrations:write",
      "runs:read",
    ]);
  });
});

it("drops a fake product schema with a lookup pool still connected", async () => {
  const first = await startFakeCloudApi({ databaseUrl: postgresUrl() });
  const second = await startFakeCloudApi({ databaseUrl: postgresUrl() });
  const one = createAuthView(first.authDatabaseUrl as string);
  const two = createAuthView(second.authDatabaseUrl as string);
  const user = randomUUID();
  try {
    try {
      await first.addMember({ user_id: user, workspace_id: WS, role: "admin" });
      await second.addMember({
        user_id: user,
        workspace_id: WS,
        role: "member",
      });
      expect(await one.member(user, WS)).toMatchObject({ role: "admin" });
    } finally {
      await first.close();
    }
    expect(await two.member(user, WS)).toMatchObject({ role: "member" });
  } finally {
    await Promise.all([one.close(), two.close(), second.close()]);
  }
});

describe("Cloud auth: key and member lookups, console JWTs, worker keys", () => {
  let cloud: FakeCloudApi;
  let clock: ManualClock;
  let view: AuthView;
  let lookups: number;
  let memberLookups: number;

  beforeAll(async () => {
    clock = new ManualClock(new Date());
    cloud = await startFakeCloudApi({ databaseUrl: postgresUrl(), clock });
    const real = createAuthView(cloud.authDatabaseUrl as string);
    view = {
      find: async (digest) => {
        lookups += 1;
        return real.find(digest);
      },
      member: async (userId, workspaceId) => {
        memberLookups += 1;
        return real.member(userId, workspaceId);
      },
      close: () => real.close(),
    };
  });
  afterAll(async () => {
    await view.close();
    await cloud.close();
  });
  beforeEach(() => {
    lookups = 0;
    memberLookups = 0;
  });

  it("looks up only the requested digest and user/workspace pair", async () => {
    const key = "grad_" + randomUUID();
    await cloud.addKey(key, { workspace_id: WS, role: "member" });
    const user = await cloud.addMember({ workspace_id: WS, role: "admin" });
    expect(await view.find(Buffer.from(hashApiKey(key), "hex"))).toMatchObject({
      workspace_id: WS,
      role: "member",
    });
    expect(await view.find(Buffer.alloc(32))).toBeNull();
    expect(await view.member(user, WS)).toMatchObject({
      user_id: user,
      workspace_id: WS,
      role: "admin",
    });
    expect(await view.member(user, randomUUID())).toBeNull();
    expect(await view.member(randomUUID(), WS)).toBeNull();
  });

  const auth = (options: { maxEntries?: number } = {}) =>
    createCloudAuth({
      view,
      verifier: accessVerifier({
        jwksUrl: cloud.jwksUrl,
        issuer: cloud.issuer,
        audience: cloud.issuer,
        clock,
      }),
      issuer: cloud.issuer,
      workers: createStaticWorkerAuth([
        { label: "cpu", sha256: hashApiKey(WORKER_KEY), kinds: ["import"] },
      ]),
      clock,
      cache: options,
    });

  it("maps an admin key and a member key to their scopes; actor key:<id>", async () => {
    await cloud.addKey("grad_admin_1", { workspace_id: WS, role: "admin" });
    await cloud.addKey("grad_member_1", {
      workspace_id: WS,
      role: "member",
      scopes: ["runs:write", "integrations:write"],
    });
    const a = auth();

    expect(await a.authenticate("grad_admin_1")).toMatchObject({
      kind: "workspace",
      workspaceId: WS,
      scopes: ["admin"],
      actor: expect.stringMatching(/^key:[0-9a-f-]{36}$/),
    });
    expect(await a.authenticate("grad_member_1")).toMatchObject({
      scopes: ["runs:write"],
    });
    expect(await a.authenticate("grad_unknown")).toBeNull();
    expect(await a.authenticate(undefined)).toBeNull();
  });

  it("refuses a suspended principal with 403, cached like any answer", async () => {
    await cloud.addKey("grad_suspended", {
      workspace_id: WS,
      status: "suspended",
    });
    const a = auth();
    await expectApiError(
      a.authenticate("grad_suspended"),
      403,
      "workspace_suspended",
    );
    await expectApiError(
      a.authenticate("grad_suspended"),
      403,
      "workspace_suspended",
    );
    expect(lookups).toBe(1);
  });

  it("refuses expired keys", async () => {
    await cloud.addKey("grad_expired", {
      workspace_id: WS,
      expires_at: new Date(clock.now().getTime() - 1000),
    });
    expect(await auth().authenticate("grad_expired")).toBeNull();
  });

  it("never serves a cached key past its own expiry", async () => {
    await cloud.addKey("grad_expiring", {
      workspace_id: WS,
      expires_at: new Date(clock.now().getTime() + 2000),
    });
    const a = auth();
    expect(await a.authenticate("grad_expiring")).not.toBeNull();
    clock.advanceSeconds(3);
    expect(await a.authenticate("grad_expiring")).toBeNull();
  });

  it("caches answers for 5 s either way; concurrent requests share one lookup", async () => {
    await cloud.addKey("grad_cached", { workspace_id: WS });
    const a = auth();
    const all = await Promise.all(
      Array.from({ length: 5 }, () => a.authenticate("grad_cached")),
    );
    expect(all.every((p) => p?.workspaceId === WS)).toBe(true);
    expect(lookups).toBe(1);

    // Revoked: still valid until the positive TTL passes.
    await cloud.removeKey("grad_cached");
    clock.advanceSeconds(4);
    expect(await a.authenticate("grad_cached")).not.toBeNull();
    clock.advanceSeconds(2);
    expect(await a.authenticate("grad_cached")).toBeNull();

    // Created after a miss: found once the negative TTL passes.
    await cloud.addKey("grad_cached", { workspace_id: WS });
    expect(await a.authenticate("grad_cached")).toBeNull();
    clock.advanceSeconds(6);
    expect(await a.authenticate("grad_cached")).not.toBeNull();
    expect(lookups).toBe(3);
  });

  it("keeps the cache bounded (least recently used goes first)", async () => {
    const a = auth({ maxEntries: 2 });
    await cloud.addKey("grad_lru_1", { workspace_id: WS });
    await a.authenticate("grad_lru_1");
    await a.authenticate("grad_lru_2");
    await a.authenticate("grad_lru_1");
    await a.authenticate("grad_lru_3");
    expect(lookups).toBe(3);
    await a.authenticate("grad_lru_1");
    expect(lookups).toBe(3);
    await a.authenticate("grad_lru_2");
    expect(lookups).toBe(4);
  });

  it("fails closed: 503 auth_unavailable when the view is unreachable and nothing is cached", async () => {
    const dead = createAuthView("postgres://grad:x@127.0.0.1:9/product");
    const a = createCloudAuth({
      view: dead,
      verifier: accessVerifier({
        jwksUrl: cloud.jwksUrl,
        issuer: cloud.issuer,
        audience: cloud.issuer,
        clock,
      }),
      issuer: cloud.issuer,
      workers: createStaticWorkerAuth([
        { label: "cpu", sha256: hashApiKey(WORKER_KEY), kinds: ["import"] },
      ]),
      clock,
    });
    await expectApiError(a.authenticate("grad_any"), 503, "auth_unavailable");
    // Worker keys never touch the view.
    expect(await a.authenticate(WORKER_KEY)).toMatchObject({
      kind: "worker",
      workerKinds: ["import"],
    });
    // An access token's membership is read from the view on every request.
    await expectApiError(
      a.authenticate(await cloud.consoleToken(WS)),
      503,
      "auth_unavailable",
    );
    await dead.close();
  });

  it("maps an access token to its member's role, read from grad_lookup_member_v1", async () => {
    const a = auth();
    const member = await cloud.consoleToken(WS, "member");
    expect(member.startsWith("grada_")).toBe(true);
    expect(await a.authenticate(member)).toMatchObject({
      kind: "workspace",
      workspaceId: WS,
      authKind: "session",
      actor: expect.stringMatching(/^user:[0-9a-f-]{36}$/),
      scopes: expect.arrayContaining(["runs:write", "datasets:write"]),
    });
    expect(await a.authenticate(await cloud.consoleToken(WS))).toMatchObject({
      scopes: ["admin"],
    });
    // A role claim is ignored: the view says member.
    expect(
      await a.authenticate(
        await cloud.consoleToken(WS, "member", { role: "admin" }),
      ),
    ).toMatchObject({ scopes: expect.not.arrayContaining(["admin"]) });
    // The prefix is required: the same JWT bare is refused, and never goes
    // to the worker authenticators.
    expect(await a.authenticate(member.slice("grada_".length))).toBeNull();
    expect(looksLikeJwt(member.slice("grada_".length))).toBe(true);
  });

  it("limits a delegated MCP token to member training, including for admins", async () => {
    const a = auth();
    const delegation = {
      client_id: "service:mcp",
      azp: "service:mcp",
      act: { sub: "service:mcp" },
      scope: "training:mcp",
    };
    for (const role of ["member", "admin"] as const) {
      expect(
        await a.authenticate(await cloud.consoleToken(WS, role, delegation)),
      ).toMatchObject({
        workspaceId: WS,
        authKind: "session",
        actor: expect.stringMatching(/^user:/),
        scopes: [
          "datasets:read",
          "datasets:write",
          "runs:read",
          "runs:write",
          "artifacts:read",
        ],
      });
    }

    for (const override of [
      { act: undefined },
      { act: { sub: "service:grad" } },
      { client_id: "mcp-client", azp: "mcp-client" },
      { scope: "training" },
      { scope: "training:mcp training" },
      { aud: "https://mcp.test/mcp" },
      { org: randomUUID() },
    ]) {
      const wrong = await cloud.consoleToken(WS, "admin", {
        ...delegation,
        ...override,
      });
      expect(await a.authenticate(wrong)).toBeNull();
    }
  });

  it("refuses a gradr_ refresh token as a bearer before any lookup", async () => {
    const a = auth();
    await expectApiError(
      a.authenticate("gradr_q7Vf2Lk9XwP3sYbT8mNc1RjH5gZu0AeD4oIy6WtK"),
      401,
      "invalid_token",
    );
    expect(lookups + memberLookups).toBe(0);
  });

  it("takes today's training JWTs during the cut-over, by their own role, and refuses them once retired", async () => {
    const userId = await cloud.addMember({ workspace_id: WS });
    const claims = { sub: `user:${userId}`, ws: WS, org: FAKE_ORG_ID };
    const legacy = cloud.signJwt({ ...claims, role: "member" });
    const cutOver = createCloudAuth({
      view,
      verifier: accessVerifier({
        jwksUrl: cloud.jwksUrl,
        issuer: cloud.issuer,
        clock,
      }),
      issuer: cloud.issuer,
      legacyUserJwt: createLegacyVerifier({
        keys: createJwksCache({
          url: cloud.jwksUrl,
          now: () => clock.now().getTime(),
        }),
        issuer: cloud.issuer,
        clock,
      }),
      workers: createStaticWorkerAuth([]),
      clock,
    });
    expect(await cutOver.authenticate(legacy)).toMatchObject({
      workspaceId: WS,
      actor: `user:${userId}`,
      scopes: expect.not.arrayContaining(["admin"]),
    });
    // The legacy rules: aud training, ES256, at most 10 minutes, user:<id>, a role.
    const now = Math.floor(clock.now().getTime() / 1000);
    for (const bad of [
      cloud.signJwt({ ...claims, role: "owner" }),
      cloud.signJwt({ ...claims, role: "admin", aud: cloud.issuer }),
      cloud.signJwt({ ...claims, role: "admin", iat: now, exp: now + 3600 }),
      cloud.signJwt({ ...claims, role: "admin", sub: "service:inference" }),
      cloud.signJwt({ ...claims, role: "admin" }, undefined, { alg: "EdDSA" }),
    ]) {
      expect(await cutOver.authenticate(bad)).toBeNull();
    }
    // Step 1b: retired.
    expect(await auth().authenticate(legacy)).toBeNull();
    expect(await auth().authenticate(`grada_${legacy}`)).toBeNull();
    expect(memberLookups).toBe(0);
  });

  it("refetches the JWKS on an unknown kid, at most once per 30 s", async () => {
    const a = auth();
    expect(await a.authenticate(await cloud.consoleToken(WS))).not.toBeNull();
    const fetches = () => cloud.callsTo("/api/auth/jwks").length;
    const before = fetches();

    cloud.rotateSigningKey();
    clock.advanceSeconds(31);
    expect(await a.authenticate(await cloud.consoleToken(WS))).not.toBeNull();
    expect(fetches()).toBe(before + 1);

    // A burst of unknown kids does not hammer the endpoint.
    const unknown = cloud.accessToken(
      { sub: randomUUID(), ws: WS, org: FAKE_ORG_ID },
      { kid: "nope" },
    );
    expect(await a.authenticate(unknown)).toBeNull();
    expect(await a.authenticate(unknown)).toBeNull();
    expect(fetches()).toBe(before + 1);
  });

  it("answers 503 auth_unavailable when the JWKS cannot be fetched and none is cached", async () => {
    const a = createCloudAuth({
      view,
      verifier: accessVerifier({
        jwksUrl: "http://127.0.0.1:9/jwks.json",
        issuer: cloud.issuer,
        clock,
      }),
      issuer: cloud.issuer,
      workers: createStaticWorkerAuth([]),
      clock,
    });
    await expectApiError(
      a.authenticate(await cloud.consoleToken(WS)),
      503,
      "auth_unavailable",
    );
  });

  it("authenticates the public API in AUTH_MODE=cloud, by scope", async () => {
    await cloud.addKey("grad_member_http", {
      workspace_id: WS,
      role: "member",
    });
    const t = await makeTestApp({ auth: auth(), clock });
    try {
      expect(
        (await t.json("/v1/runs", { token: "grad_member_http" })).status,
      ).toBe(200);
      expect(
        (
          await t.json("/v1/runs", {
            token: await cloud.consoleToken(WS, "member"),
          })
        ).status,
      ).toBe(200);
      const mcpToken = await cloud.consoleToken(WS, "admin", {
        client_id: "service:mcp",
        azp: "service:mcp",
        act: { sub: "service:mcp" },
        scope: "training:mcp",
      });
      expect((await t.json("/v1/runs", { token: mcpToken })).status).toBe(200);
      expect(
        (await t.json("/v1/integrations", { token: mcpToken })).status,
      ).toBe(403);
      expect((await t.json("/v1/keys", { token: mcpToken })).status).toBe(403);

      const integrations = await t.json("/v1/integrations", {
        token: "grad_member_http",
      });
      expect(integrations.status).toBe(403);
      expect((await t.json("/v1/runs", { token: "grad_nope" })).status).toBe(
        401,
      );
    } finally {
      await t.close();
    }
  });
});
