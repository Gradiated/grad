/**
 * grad-server's client at the product's token endpoint (docs/AUTH_TOKENS.md
 * §5): client credentials and token exchange, authenticated by the projected
 * service-account token, cached until a minute before expiry.
 */
import { randomUUID } from "node:crypto";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

import {
  afterAll,
  afterEach,
  beforeAll,
  beforeEach,
  describe,
  expect,
  it,
  vi,
} from "vitest";

import { b64json } from "../src/cloud/jwt.js";
import {
  KUBERNETES_ASSERTION_TYPE as CLIENT_ASSERTION_TYPE,
  TOKEN_EXCHANGE_GRANT,
} from "@gradiated/auth";

import { createTokenClient } from "../src/cloud/token-client.js";
import { ApiError } from "../src/errors.js";
import { ManualClock } from "./fixtures/clock.js";
import {
  FAKE_ORG_ID,
  startFakeCloudApi,
  type FakeCloudApi,
} from "./fixtures/fake-cloud-api.js";

const WS = "0198ae5a-2529-7c1a-801b-dc9d5f876a94";

const claimsOf = (token: string) =>
  b64json(token.slice("grada_".length).split(".")[1] ?? "") ?? {};

const settle = async <T>(p: Promise<T>): Promise<T | ApiError> =>
  p.catch((error: unknown) => {
    if (error instanceof ApiError) return error;
    throw error;
  });

describe("the token client", () => {
  let cloud: FakeCloudApi;
  let clock: ManualClock;
  let dir: string;
  let assertionFile: string;

  beforeAll(async () => {
    clock = new ManualClock(new Date());
    cloud = await startFakeCloudApi({ clock });
    dir = await mkdtemp(path.join(process.env.TMPDIR ?? tmpdir(), "sa-"));
    assertionFile = path.join(dir, "token");
  });
  afterAll(async () => {
    await cloud.close();
    await rm(dir, { recursive: true, force: true });
  });
  beforeEach(async () => {
    cloud.tokenRequests.length = 0;
    cloud.clearFaults();
    await writeFile(assertionFile, `${cloud.serviceAccountToken}\n`);
  });
  afterEach(() => vi.restoreAllMocks());

  const client = () =>
    createTokenClient({
      tokenUrl: cloud.tokenUrl,
      clientId: "service:grad",
      assertionFile,
      clock,
    });
  const internal = () => `${cloud.url}/internal`;
  const inference = () => `${cloud.url}/inference`;
  const userToken = (extra: Record<string, unknown> = {}) =>
    cloud.accessToken({
      sub: randomUUID(),
      ws: WS,
      org: FAKE_ORG_ID,
      ...extra,
    });

  it("asks for a client-credentials token with the service-account token as the client assertion", async () => {
    const token = await client().serviceToken(internal(), "billing:prices");
    expect(token.startsWith("grada_")).toBe(true);
    expect(claimsOf(token)).toMatchObject({
      sub: "service:grad",
      aud: internal(),
      scope: "billing:prices",
    });
    expect(claimsOf(token)).not.toHaveProperty("ws");
    expect(cloud.tokenRequests).toEqual([
      {
        grant_type: "client_credentials",
        resource: internal(),
        scope: "billing:prices",
        client_id: "service:grad",
        client_assertion_type: CLIENT_ASSERTION_TYPE,
        client_assertion: cloud.serviceAccountToken,
      },
    ]);
  });

  it("asks for one scope per request; models come only by exchange, traces not yet", async () => {
    const c = client();
    for (const scope of [
      "billing:check billing:usage",
      "traces:pull",
      "models:read",
    ]) {
      expect(
        await settle(c.serviceToken(internal(), scope)),
        scope,
      ).toMatchObject({
        status: 503,
        code: "cloud_auth_unavailable",
      });
    }
    expect(cloud.tokenRequests.map((r) => r.scope)).toEqual([
      "billing:check billing:usage",
      "traces:pull",
      "models:read",
    ]);
  });

  it("caches a token until a minute before it expires; one request for concurrent callers", async () => {
    const c = client();
    const first = await Promise.all(
      Array.from({ length: 5 }, () =>
        c.serviceToken(internal(), "billing:check"),
      ),
    );
    expect(new Set(first).size).toBe(1);
    expect(cloud.tokenRequests).toHaveLength(1);

    // Another scope or resource is another token.
    await c.serviceToken(internal(), "billing:usage");
    expect(cloud.tokenRequests).toHaveLength(2);

    clock.advanceSeconds(539);
    expect(await c.serviceToken(internal(), "billing:check")).toBe(first[0]);
    expect(cloud.tokenRequests).toHaveLength(2);
    clock.advanceSeconds(1);
    const renewed = await c.serviceToken(internal(), "billing:check");
    expect(renewed).not.toBe(first[0]);
    expect(cloud.tokenRequests).toHaveLength(3);
  });

  it("re-reads the rotated service-account token on every request", async () => {
    const c = client();
    await c.serviceToken(internal(), "billing:check");
    await writeFile(assertionFile, "rotated-by-the-kubelet");
    const error = await settle(c.serviceToken(internal(), "billing:usage"));
    expect(cloud.tokenRequests.at(-1)?.client_assertion).toBe(
      "rotated-by-the-kubelet",
    );
    // The fake knows only the first: invalid_client is grad's problem, 503.
    expect(error).toMatchObject({
      status: 503,
      code: "cloud_auth_unavailable",
    });
  });

  it("answers 503 without a service-account token, without calling the endpoint", async () => {
    await rm(assertionFile);
    expect(
      await settle(client().serviceToken(internal(), "billing:check")),
    ).toMatchObject({ status: 503, code: "cloud_auth_unavailable" });
    await writeFile(assertionFile, "\n");
    expect(
      await settle(client().serviceToken(internal(), "billing:check")),
    ).toMatchObject({ status: 503, code: "cloud_auth_unavailable" });
    expect(cloud.tokenRequests).toHaveLength(0);
  });

  it("answers 503 when the endpoint fails, refuses, or answers without a grada_ token; nothing is cached", async () => {
    const c = client();
    cloud.failNext(1, 502, "/api/auth/oauth2/token");
    expect(
      await settle(c.serviceToken(internal(), "billing:check")),
    ).toMatchObject({ status: 503 });
    expect(
      await settle(c.serviceToken(internal(), "models:deploy")),
    ).toMatchObject({ status: 503, code: "cloud_auth_unavailable" });

    const bare = createTokenClient({
      tokenUrl: cloud.tokenUrl,
      clientId: "service:grad",
      assertionFile,
      clock,
      fetchImpl: async () =>
        Response.json({ access_token: "eyJ.bare.jwt", expires_in: 600 }),
    });
    expect(
      await settle(bare.serviceToken(internal(), "billing:check")),
    ).toMatchObject({ status: 503 });

    const unreachable = createTokenClient({
      tokenUrl: "http://127.0.0.1:9/token",
      clientId: "service:grad",
      assertionFile,
      clock,
      timeoutMs: 500,
    });
    expect(
      await settle(unreachable.serviceToken(internal(), "billing:check")),
    ).toMatchObject({ status: 503 });

    // Recovery is the next call.
    expect(await c.serviceToken(internal(), "billing:check")).toMatch(
      /^grada_/,
    );
  });

  it("exchanges a user's token for a delegated one: the user's sub, org and ws, act service:grad", async () => {
    const subject = userToken();
    const user = claimsOf(subject);
    const token = await client().exchange(subject, internal(), "models:deploy");
    expect(claimsOf(token)).toMatchObject({
      sub: user.sub,
      org: FAKE_ORG_ID,
      ws: WS,
      act: { sub: "service:grad" },
      aud: internal(),
      scope: "models:deploy",
    });
    // The subject goes without its prefix (§5).
    expect(cloud.tokenRequests.at(-1)).toMatchObject({
      grant_type: TOKEN_EXCHANGE_GRANT,
      subject_token: subject.slice("grada_".length),
      subject_token_type: "urn:ietf:params:oauth:token-type:access_token",
      resource: internal(),
      scope: "models:deploy",
      client_assertion: cloud.serviceAccountToken,
    });
  });

  it("caches a delegated token per user token, never past the subject's life", async () => {
    const c = client();
    const now = Math.floor(clock.now().getTime() / 1000);
    const a = userToken({ iat: now, exp: now + 120 });
    const b = userToken();
    const first = await c.exchange(a, internal(), "models:deploy");
    expect(await c.exchange(a, internal(), "models:deploy")).toBe(first);
    expect(cloud.tokenRequests).toHaveLength(1);
    // Another user, another scope: other tokens.
    expect(await c.exchange(b, internal(), "models:deploy")).not.toBe(first);
    await c.exchange(a, internal(), "models:read");
    expect(cloud.tokenRequests).toHaveLength(3);

    // The delegated token ends with the subject (exp - now = 120 s): reused
    // until a minute before, then asked again.
    expect(claimsOf(first).exp).toBe(now + 120);
    clock.advanceSeconds(59);
    expect(await c.exchange(a, internal(), "models:deploy")).toBe(first);
    clock.advanceSeconds(1);
    await c.exchange(a, internal(), "models:deploy");
    expect(cloud.tokenRequests).toHaveLength(4);
  });

  it("maps refusals of the exchange: an invalid subject is 401, a scope not allowed is 403", async () => {
    const c = client();
    const now = Math.floor(clock.now().getTime() / 1000);
    const expired = userToken({ iat: now - 700, exp: now - 100 });
    expect(
      await settle(c.exchange(expired, internal(), "models:deploy")),
    ).toMatchObject({ status: 401, code: "invalid_token" });
    const otherAudience = userToken({ aud: inference() });
    expect(
      await settle(c.exchange(otherAudience, internal(), "models:deploy")),
    ).toMatchObject({ status: 401 });
    expect(
      await settle(c.exchange(userToken(), internal(), "billing:check")),
    ).toMatchObject({ status: 403 });
    cloud.failNext(1, 503, "/api/auth/oauth2/token");
    expect(
      await settle(c.exchange(userToken(), internal(), "models:deploy")),
    ).toMatchObject({ status: 503 });
  });

  it("exchanges only a first-party client's user token (grad-cli, the console)", async () => {
    const c = client();
    expect(
      await c.exchange(
        userToken({ client_id: "gradiated-console" }),
        internal(),
        "models:read",
      ),
    ).toMatch(/^grada_/);
    expect(
      await settle(
        c.exchange(
          userToken({ client_id: "third-party-app" }),
          internal(),
          "models:read",
        ),
      ),
    ).toMatchObject({ status: 401, code: "invalid_token" });
  });

  it("an exchange refused as unauthorized_client is grad's misconfiguration: 503, logged as an error", async () => {
    const lines: string[] = [];
    const spy = vi.spyOn(console, "log").mockImplementation((line: unknown) => {
      lines.push(String(line));
    });
    const c = createTokenClient({
      tokenUrl: cloud.tokenUrl,
      clientId: "service:grad",
      assertionFile,
      clock,
      fetchImpl: async () =>
        Response.json({ error: "unauthorized_client" }, { status: 400 }),
    });
    const error = await settle(
      c.exchange(userToken(), internal(), "models:deploy"),
    );
    spy.mockRestore();
    expect(error).toMatchObject({
      status: 503,
      code: "cloud_auth_unavailable",
    });
    expect(lines.join("")).toMatch(/"level":"error".*unauthorized_client/);
  });

  it("never logs a token or the service-account token", async () => {
    const lines: string[] = [];
    vi.spyOn(console, "log").mockImplementation((line: unknown) => {
      lines.push(String(line));
    });
    const c = client();
    const subject = userToken();
    await settle(c.exchange(subject, internal(), "billing:check"));
    await settle(c.serviceToken(internal(), "models:deploy"));
    expect(lines.length).toBeGreaterThan(0);
    const written = lines.join("\n");
    expect(written).not.toContain(subject.slice(10, 60));
    expect(written).not.toContain(cloud.serviceAccountToken);
  });
});
