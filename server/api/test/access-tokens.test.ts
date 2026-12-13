/**
 * docs/AUTH_TOKENS.md §4 at grad-server: the shared vectors
 * (spec/fixtures/auth, run through @gradiated/auth) against a real JWKS at
 * grad's user routes and service routes, membership re-checked within its
 * 15 s bound, and `grad_` keys pinned on every route.
 */
import { readFileSync } from "node:fs";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";

import { createJwksCache, type JwksCache } from "@gradiated/auth";
import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { createStaticWorkerAuth } from "../src/adapters.js";
import { createCloudAuth, MEMBERSHIP_CACHE_MAX_MS } from "../src/cloud/auth.js";
import {
  createAuthView,
  type AuthMemberRow,
  type AuthView,
} from "../src/cloud/auth-view.js";
import { ApiError } from "../src/errors.js";
import { createInternalApp } from "../src/routes/internal.js";
import { redactSecrets } from "../src/telemetry/log.js";
import { makeTestApp, type TestApp } from "./fixtures/app.js";
import { ManualClock } from "./fixtures/clock.js";
import { accessVerifier } from "./fixtures/cloud-verifier.js";
import {
  FAKE_ORG_ID,
  startFakeCloudApi,
  type FakeCloudApi,
} from "./fixtures/fake-cloud-api.js";
import { postgresUrl } from "./fixtures/postgres.js";

interface Principal {
  kind: "user" | "service";
  sub: string;
  ws: string | null;
  org: string | null;
  scopes: string[];
  act: { sub: string } | null;
}

interface TokenCase {
  name: string;
  description: string;
  now: number;
  audience: string;
  token: string;
  expect:
    | { valid: true; principal: Principal }
    | { valid: false; reason: string };
}

const vectors = <T>(file: string): T =>
  JSON.parse(
    readFileSync(
      new URL(`../../../spec/fixtures/auth/${file}`, import.meta.url),
      "utf8",
    ),
  ) as T;

const jwks = vectors<{ trusted: object }>("jwks.json");
const tokens = vectors<{
  issuer: string;
  audiences: Record<string, string>;
  cases: TokenCase[];
}>("tokens.json");
const trainingCases = tokens.cases.filter((c) => c.audience === "training");

/** Whether grad's user routes take the case: a valid user token for grad, for themselves, with the training scope. */
const userRouteTakes = (c: TokenCase): boolean =>
  c.expect.valid &&
  c.expect.principal.kind === "user" &&
  c.expect.principal.act === null &&
  c.expect.principal.scopes.includes("training");

/** Whether grad's internal listener takes the case: a valid service token for grad, not delegated. */
const serviceRouteTakes = (c: TokenCase): boolean =>
  c.expect.valid &&
  c.expect.principal.kind === "service" &&
  c.expect.principal.act === null;

const settle = async <T>(p: Promise<T>): Promise<T | ApiError> =>
  p.catch((error: unknown) => {
    if (error instanceof ApiError) return error;
    throw error;
  });

describe("the shared vectors (spec/fixtures/auth) at grad's routes, against a real JWKS", () => {
  let server: Server;
  let jwksUrl: string;
  let jwksFetches = 0;

  beforeAll(async () => {
    server = createServer((_req, res) => {
      jwksFetches += 1;
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify(jwks.trusted));
    });
    await new Promise<void>((resolve) =>
      server.listen(0, "127.0.0.1", resolve),
    );
    jwksUrl = `http://127.0.0.1:${(server.address() as AddressInfo).port}/api/auth/jwks`;
  });
  afterAll(() => new Promise<void>((resolve) => server.close(() => resolve())));

  /** Every vector's user is an admin member of its workspace: only the token decides. */
  const members: AuthView = {
    find: async () => null,
    member: async (userId, workspaceId): Promise<AuthMemberRow> => ({
      user_id: userId,
      workspace_id: workspaceId,
      organization_id: "0198ae5a-2529-7c1a-801b-dc9d5f876a93",
      organization_slug: "acme",
      workspace_name: "vectors",
      role: "admin",
      status: "active",
    }),
    close: async () => undefined,
  };

  const at = (c: TokenCase) => {
    const clock = new ManualClock(new Date(c.now * 1000));
    const keys = createJwksCache({
      url: jwksUrl,
      now: () => clock.now().getTime(),
    });
    const verifier = accessVerifier({
      jwksUrl,
      issuer: tokens.issuer,
      clock,
      keys,
    });

    return { clock, verifier };
  };

  it("has the cases §4 and the rollout's security tests name", () => {
    const names = new Set(tokens.cases.map((c) => c.name));
    for (const name of [
      "user_training",
      "expired",
      "wrong_aud",
      "wrong_iss",
      "tampered_payload",
      "tampered_signature",
      "other_key",
      "unknown_kid",
      "refresh_as_bearer",
      "lifetime_601",
      "lifetime_long_in_last_minutes",
      "ws_missing",
      "sub_missing",
      "sub_malformed",
      "alg_none",
      "alg_rs256",
      "alg_eddsa",
      "typ_missing",
      "bare_jwt",
    ]) {
      expect(names, name).toContain(name);
    }
  });

  it.each(trainingCases.map((c) => [c.name, c] as const))(
    "grad's user routes: %s",
    async (_name, c) => {
      const { clock, verifier } = at(c);
      const principal = await settle(
        createCloudAuth({
          view: members,
          verifier,
          issuer: tokens.issuer,
          workers: createStaticWorkerAuth([]),
          clock,
        }).authenticate(c.token),
      );
      const accepted = principal !== null && !(principal instanceof ApiError);
      expect(accepted, c.description).toBe(userRouteTakes(c));
      if (accepted && c.expect.valid) {
        expect(principal).toMatchObject({
          workspaceId: c.expect.principal.ws,
          actor: `user:${c.expect.principal.sub}`,
          scopes: ["admin"],
        });
      }
      if (c.name === "refresh_as_bearer") {
        expect(principal).toMatchObject({ status: 401, code: "invalid_token" });
      }
    },
  );

  it.each(trainingCases.map((c) => [c.name, c] as const))(
    "grad's internal (service) routes: %s",
    async (_name, c) => {
      const { clock, verifier } = at(c);
      const internal = createInternalApp({
        tokens: {} as never,
        clock,
        orchestratorKeys: [],
        cloud: {
          jwt: verifier,
          legacyJwt: null,
          deps: { storage: {} as never, clock },
          services: {
            artifacts: {
              get: async () => {
                throw new ApiError(404, "not_found", "Not found", "stub");
              },
            } as never,
            integrations: {} as never,
          },
        },
      });
      const res = await internal.request(
        "/internal/v1/workspaces/0198ae5a-2529-7c1a-801b-dc9d5f876a94/artifacts/a%401",
        { headers: { Authorization: `Bearer ${c.token}` } },
      );
      const takes =
        serviceRouteTakes(c) &&
        c.expect.valid &&
        c.expect.principal.scopes.includes("artifacts:read");
      // An authorized call reaches the stubbed handler (404).
      expect(res.status === 404, c.description).toBe(takes);
      if (!takes) expect([401, 403]).toContain(res.status);
    },
  );

  it("shares one key cache between grad's verifiers: one JWKS fetch for both audiences", async () => {
    const clock = new ManualClock(new Date(tokens.cases[0]!.now * 1000));
    const keys: JwksCache = createJwksCache({
      url: jwksUrl,
      now: () => clock.now().getTime(),
    });
    const before = jwksFetches;
    const training = tokens.cases.find((c) => c.name === "user_training");
    const inference = tokens.cases.find((c) => c.name === "user_inference");
    await accessVerifier({
      jwksUrl,
      issuer: tokens.issuer,
      clock,
      keys,
    }).verify(training?.token ?? "");
    await accessVerifier({
      jwksUrl,
      issuer: tokens.issuer,
      clock,
      keys,
      audience: tokens.audiences.inference as string,
    }).verify(inference?.token ?? "");
    expect(jwksFetches - before).toBe(1);
  });

  it("redacts every token form in a log line, and the vectors' redaction cases", () => {
    for (const c of vectors<{ cases: Array<{ text: string; expect: string }> }>(
      "redaction.json",
    ).cases) {
      expect(redactSecrets(c.text)).toBe(c.expect);
    }
    const line = tokens.cases.map((c) => `${c.name}=${c.token}`).join(" ");
    const safe = redactSecrets(line);
    for (const c of tokens.cases.filter((c) => c.token.length > 40)) {
      expect(safe, c.name).not.toContain(c.token.slice(10, 40));
    }
  });
});

describe("membership: re-checked through grad_lookup_member_v1, trusted at most 15 s", () => {
  const WS = "0198ae5a-2529-7c1a-801b-dc9d5f876a94";
  let cloud: FakeCloudApi;
  let clock: ManualClock;
  let view: AuthView;
  let memberLookups = 0;

  beforeAll(async () => {
    clock = new ManualClock(new Date());
    cloud = await startFakeCloudApi({ databaseUrl: postgresUrl(), clock });
    const real = createAuthView(cloud.authDatabaseUrl as string);
    view = {
      find: (digest) => real.find(digest),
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
    memberLookups = 0;
  });

  const auth = (membershipTtlMs?: number) =>
    createCloudAuth({
      view,
      verifier: accessVerifier({
        jwksUrl: cloud.jwksUrl,
        issuer: cloud.issuer,
        audience: cloud.issuer,
        clock,
      }),
      issuer: cloud.issuer,
      workers: createStaticWorkerAuth([]),
      clock,
      cache: membershipTtlMs === undefined ? {} : { membershipTtlMs },
    });

  const tokenFor = (userId: string, extra: Record<string, unknown> = {}) =>
    cloud.accessToken({ sub: userId, ws: WS, org: FAKE_ORG_ID, ...extra });

  it("a removed member's unexpired token stops working within 15 s", async () => {
    const userId = await cloud.addMember({ workspace_id: WS });
    const token = tokenFor(userId);
    const a = auth();
    expect(await a.authenticate(token)).toMatchObject({ workspaceId: WS });

    await cloud.removeMember(userId, WS);
    clock.advanceSeconds(14);
    // Still inside the bound: the cached answer.
    expect(await a.authenticate(token)).not.toBeNull();
    clock.advanceSeconds(1);
    expect(await a.authenticate(token)).toBeNull();
    expect(memberLookups).toBe(2);
  });

  it("a demoted admin loses admin rights within 15 s; a promoted member gains them", async () => {
    const userId = await cloud.addMember({ workspace_id: WS, role: "admin" });
    const token = tokenFor(userId);
    const a = auth();
    expect(await a.authenticate(token)).toMatchObject({ scopes: ["admin"] });

    await cloud.addMember({
      user_id: userId,
      workspace_id: WS,
      role: "member",
    });
    clock.advanceSeconds(MEMBERSHIP_CACHE_MAX_MS / 1000);
    const demoted = await a.authenticate(token);
    expect(demoted?.scopes).not.toContain("admin");
    expect(demoted?.scopes).toContain("runs:write");

    await cloud.addMember({ user_id: userId, workspace_id: WS, role: "admin" });
    clock.advanceSeconds(15);
    expect(await a.authenticate(token)).toMatchObject({ scopes: ["admin"] });
  });

  it("an archived workspace or suspended organization answers 403 within 15 s", async () => {
    const userId = await cloud.addMember({ workspace_id: WS });
    const token = tokenFor(userId);
    const a = auth();
    expect(await a.authenticate(token)).not.toBeNull();

    await cloud.addMember({
      user_id: userId,
      workspace_id: WS,
      status: "suspended",
    });
    clock.advanceSeconds(15);
    expect(await settle(a.authenticate(token))).toMatchObject({
      status: 403,
      code: "workspace_suspended",
    });
  });

  it("a membership granted after a miss applies within 15 s", async () => {
    const userId = crypto.randomUUID();
    const token = tokenFor(userId);
    const a = auth();
    expect(await a.authenticate(token)).toBeNull();
    await cloud.addMember({ user_id: userId, workspace_id: WS });
    expect(await a.authenticate(token)).toBeNull();
    clock.advanceSeconds(15);
    expect(await a.authenticate(token)).not.toBeNull();
  });

  it("never trusts an answer longer than 15 s, whatever the setting", async () => {
    const userId = await cloud.addMember({ workspace_id: WS });
    const token = tokenFor(userId);
    const a = auth(10 * 60_000);
    expect(await a.authenticate(token)).not.toBeNull();
    await cloud.removeMember(userId, WS);
    clock.advanceSeconds(15);
    expect(await a.authenticate(token)).toBeNull();
  });

  it("refuses a token whose org is not the workspace's organization", async () => {
    const userId = await cloud.addMember({ workspace_id: WS });
    expect(
      await auth().authenticate(
        tokenFor(userId, { org: "0198ae5a-2529-7c1a-801b-dc9d5f876a00" }),
      ),
    ).toBeNull();
  });

  it("refuses a member of another workspace (a token's ws is checked against the view)", async () => {
    const userId = await cloud.addMember({
      workspace_id: "0198ae5a-2529-7c1a-801b-dc9d5f876a77",
    });
    expect(await auth().authenticate(tokenFor(userId))).toBeNull();
  });

  it("does not serve a stale membership while the view is down: 503", async () => {
    const userId = await cloud.addMember({ workspace_id: WS });
    const token = tokenFor(userId);
    let down = false;
    const flaky: AuthView = {
      ...view,
      member: async (u, w) => {
        if (down) throw new Error("Connection terminated unexpectedly");
        return view.member(u, w);
      },
    };
    const a = createCloudAuth({
      view: flaky,
      verifier: accessVerifier({
        jwksUrl: cloud.jwksUrl,
        issuer: cloud.issuer,
        audience: cloud.issuer,
        clock,
      }),
      issuer: cloud.issuer,
      workers: createStaticWorkerAuth([]),
      clock,
    });
    expect(await a.authenticate(token)).not.toBeNull();
    down = true;
    clock.advanceSeconds(15);
    expect(await settle(a.authenticate(token))).toMatchObject({
      status: 503,
      code: "auth_unavailable",
    });
  });

  it("caches one lookup for concurrent requests of a member", async () => {
    const userId = await cloud.addMember({ workspace_id: WS });
    const token = tokenFor(userId);
    const a = auth();
    await Promise.all(Array.from({ length: 5 }, () => a.authenticate(token)));
    expect(memberLookups).toBe(1);
  });
});

describe("the public API in AUTH_MODE=cloud: grada_ tokens, and grad_ keys on every route", () => {
  const WS = "0198ae5a-2529-7c1a-801b-dc9d5f876a94";
  const ADMIN = "grad_Zx9vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw";
  const MEMBER = "grad_Mb4vQ2mL8kP4nR7tW1yB6cF3hJ5dG0sA_-eUoIiYqXw";
  let cloud: FakeCloudApi;
  let clock: ManualClock;
  let view: AuthView;
  let t: TestApp;

  beforeAll(async () => {
    clock = new ManualClock(new Date());
    cloud = await startFakeCloudApi({ databaseUrl: postgresUrl(), clock });
    view = createAuthView(cloud.authDatabaseUrl as string);
    await cloud.addKey(ADMIN, { workspace_id: WS, role: "admin" });
    await cloud.addKey(MEMBER, { workspace_id: WS, role: "member" });
    t = await makeTestApp({
      clock,
      auth: createCloudAuth({
        view,
        verifier: accessVerifier({
          jwksUrl: cloud.jwksUrl,
          issuer: cloud.issuer,
          audience: cloud.issuer,
          clock,
        }),
        issuer: cloud.issuer,
        workers: createStaticWorkerAuth([]),
        clock,
      }),
      settings: { keysManagedByCloud: true },
    });
  });
  afterAll(async () => {
    await t.close();
    await view.close();
    await cloud.close();
  });

  it("serves a member's grada_ token and refuses the rest with 401", async () => {
    const userId = await cloud.addMember({ workspace_id: WS, role: "member" });
    const token = cloud.accessToken({ sub: userId, ws: WS, org: FAKE_ORG_ID });
    expect((await t.json("/v1/runs", { token })).status).toBe(200);
    expect((await t.json("/v1/whoami", { token })).body).toMatchObject({
      workspace_id: WS,
    });

    const refused = {
      bare: token.slice("grada_".length),
      refresh: "gradr_q7Vf2Lk9XwP3sYbT8mNc1RjH5gZu0AeD4oIy6WtK",
      expired: (() => {
        const now = Math.floor(clock.now().getTime() / 1000);
        return cloud.accessToken({
          sub: userId,
          ws: WS,
          org: FAKE_ORG_ID,
          iat: now - 700,
          exp: now - 100,
        });
      })(),
      inference: cloud.accessToken({
        sub: userId,
        ws: WS,
        org: FAKE_ORG_ID,
        aud: `${cloud.issuer}/inference`,
        scope: "inference",
      }),
      service: cloud.serviceAccessToken(["training"]),
      delegated: cloud.accessToken({
        sub: userId,
        ws: WS,
        org: FAKE_ORG_ID,
        act: { sub: "service:grad" },
      }),
      grado: "grado_2YqXbH3nVt0Lw9QeKs8mRfA1cZ7uJp4D",
      // A third-party app's token, even with the training scope: the CLI
      // and the console are the only user token clients.
      thirdParty: cloud.accessToken({
        sub: userId,
        ws: WS,
        org: FAKE_ORG_ID,
        client_id: "third-party-app",
      }),
    };
    for (const [name, bearer] of Object.entries(refused)) {
      const res = await t.json("/v1/runs", { token: bearer });
      expect(res.status, name).toBe(401);
    }
    expect(
      (await t.json("/v1/runs", { token: refused.refresh })).body,
    ).toMatchObject({ code: "invalid_token" });
    // The console's tokens, shaped as the product signs them (gradiated
    // #208 routes/training-tokens.ts): client_id and azp gradiated-console,
    // scope training only.
    const consoleToken = cloud.accessToken({
      sub: userId,
      ws: WS,
      org: FAKE_ORG_ID,
      client_id: "gradiated-console",
      azp: "gradiated-console",
      scope: "training",
    });
    expect((await t.json("/v1/runs", { token: consoleToken })).status).toBe(
      200,
    );
  });

  it("accepts the user token clients GRAD_CLOUD_USER_CLIENTS names, and only those", async () => {
    const custom = await makeTestApp({
      clock,
      auth: createCloudAuth({
        view,
        verifier: accessVerifier({
          jwksUrl: cloud.jwksUrl,
          issuer: cloud.issuer,
          audience: cloud.issuer,
          clock,
        }),
        issuer: cloud.issuer,
        userClients: new Set(["staging-cli"]),
        workers: createStaticWorkerAuth([]),
        clock,
      }),
      settings: { keysManagedByCloud: true },
    });
    try {
      const userId = await cloud.addMember({
        workspace_id: WS,
        role: "member",
      });
      const tokenOf = (client_id: string) =>
        cloud.accessToken({ sub: userId, ws: WS, org: FAKE_ORG_ID, client_id });
      expect(
        (await custom.json("/v1/runs", { token: tokenOf("staging-cli") }))
          .status,
      ).toBe(200);
      expect(
        (await custom.json("/v1/runs", { token: tokenOf("grad-cli") })).status,
      ).toBe(401);
    } finally {
      await custom.close();
    }
  });

  it("prefers Authorization over x-api-key", async () => {
    const res = await t.json("/v1/runs", {
      token: null,
      headers: {
        Authorization: "Bearer grad_not_a_key_at_all_but_long_enough",
        "x-api-key": ADMIN,
      },
    });
    expect(res.status).toBe(401);
  });

  /** Every /v1 route a workspace credential may call, its parameters filled in. */
  const workspaceRoutes = () =>
    t.app.routes
      .filter(
        (r) =>
          r.path.startsWith("/v1/") &&
          r.method !== "ALL" &&
          !r.path.includes("*") &&
          !r.path.startsWith("/v1/trainer-jobs/") &&
          !/\/(?:openai|anthropic)\//.test(r.path),
      )
      .map((r) => ({
        method: r.method,
        path: r.path.replace(/:[A-Za-z_]+(\{[^}]*\})?/g, "pinned-x"),
      }))
      .filter(
        (r, i, all) =>
          all.findIndex((o) => o.method === r.method && o.path === r.path) ===
          i,
      );

  const call = async (
    route: { method: string; path: string },
    token: string | null,
  ) => {
    const res = await t.request(route.path, {
      method: route.method,
      token,
      ...(["POST", "PUT", "PATCH"].includes(route.method) ? { body: {} } : {}),
    });
    await res.body?.cancel();

    return res.status;
  };

  it("pins grad_ key behaviour on every route: an admin key always authenticates, a member key is refused only by scope", async () => {
    const routes = workspaceRoutes();
    expect(routes.length).toBeGreaterThan(50);
    const results: Record<
      string,
      { none: number; admin: number; member: number }
    > = {};
    for (const route of routes) {
      const key = `${route.method} ${route.path}`;
      results[key] = {
        none: await call(route, null),
        admin: await call(route, ADMIN),
        member: await call(route, MEMBER),
      };
    }
    const authenticated = Object.entries(results).filter(
      ([, r]) => r.none === 401,
    );
    expect(authenticated.length).toBeGreaterThan(50);
    for (const [key, r] of authenticated) {
      expect(r.admin, `${key} with an admin grad_ key`).not.toBe(401);
      expect(r.admin, `${key} with an admin grad_ key`).not.toBe(403);
      expect(r.member, `${key} with a member grad_ key`).not.toBe(401);
    }
    // Which routes a member key may not call: a change here changes what keys can do.
    expect(
      authenticated
        .filter(([, r]) => r.member === 403)
        .map(([key]) => key)
        .sort(),
    ).toMatchSnapshot();
  });
});
