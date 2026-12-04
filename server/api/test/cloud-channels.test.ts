/**
 * Step 4 of docs/AUTH_TOKENS.md: each channel from grad-server to the product
 * (prices, billing check, usage ingest, integrations; traces keep the
 * static token until the product grants traces:pull) moves from the
 * static CLOUD_SERVICE_TOKEN to a client-credentials `grada_` token for the
 * internal resource with the channel's scope, one channel at a time
 * (GRAD_CLOUD_SERVICE_TOKEN_CHANNELS); removing a channel switches it back.
 */
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

import { afterAll, beforeAll, beforeEach, describe, expect, it } from "vitest";

import { createCloudBilling } from "../src/cloud/billing.js";
import type { CloudBearer } from "../src/cloud/http.js";
import { createCloudPrices } from "../src/cloud/prices.js";
import { createTokenClient } from "../src/cloud/token-client.js";
import {
  CLOUD_CHANNEL_SCOPES,
  parseServerEnvironment,
} from "../src/environment.js";
import { ManualClock } from "./fixtures/clock.js";
import {
  startFakeCloudApi,
  type FakeCloudApi,
} from "./fixtures/fake-cloud-api.js";

const WS = "0198ae5a-2529-7c1a-801b-dc9d5f876a94";
const PRICES = "/api/internal/v1/billing/prices";
const CHECK = "/api/internal/v1/billing/check";
const USAGE = "/api/internal/v1/billing/usage-events";
const TOKEN = "/api/auth/oauth2/token";

describe("cloud channels on service access tokens", () => {
  let cloud: FakeCloudApi;
  let clock: ManualClock;
  let dir: string;
  let assertionFile: string;

  beforeAll(async () => {
    clock = new ManualClock(new Date());
    cloud = await startFakeCloudApi({ clock });
    dir = await mkdtemp(path.join(process.env.TMPDIR ?? tmpdir(), "sa-"));
    assertionFile = path.join(dir, "token");
    await writeFile(assertionFile, `${cloud.serviceAccountToken}\n`);
  });
  afterAll(async () => {
    await cloud.close();
    await rm(dir, { recursive: true, force: true });
  });
  beforeEach(() => {
    cloud.clearFaults();
    cloud.tokenRequests.length = 0;
    cloud.channelCredentials.length = 0;
    cloud.balances.set(WS, 10_000_000_000);
  });

  /** The bearer bootstrap builds for a channel listed in GRAD_CLOUD_SERVICE_TOKEN_CHANNELS. */
  const tokens = () => {
    const client = createTokenClient({
      tokenUrl: cloud.tokenUrl,
      clientId: "service:grad",
      assertionFile,
      clock,
    });
    return (scope: string): CloudBearer => ({
      token: () => client.serviceToken(`${cloud.url}/internal`, scope),
      refused: (token) => client.refused(token),
    });
  };
  const prices = (token: CloudBearer) =>
    createCloudPrices({ url: cloud.pricesUrl, token, clock });
  const billing = (
    token: CloudBearer,
    usageToken?: CloudBearer,
    priceToken: CloudBearer = token,
  ) => {
    const p = prices(priceToken);
    return {
      prices: p,
      billing: createCloudBilling({
        baseUrl: cloud.billingUrl,
        token,
        ...(usageToken ? { usageToken } : {}),
        prices: p,
        clock,
      }),
    };
  };
  const kinds = (p: string) =>
    cloud.channelCredentials.filter((c) => c.path === p).map((c) => c.kind);

  it("sends the static token by default", async () => {
    expect(await prices(cloud.serviceToken).refresh(true)).toBe(true);
    expect(kinds(PRICES)).toEqual(["static"]);
    expect(cloud.tokenRequests).toHaveLength(0);
  });

  it("sends each channel a token for the internal resource with its own scope", async () => {
    const token = tokens();
    const { prices: p, billing: b } = billing(
      token(CLOUD_CHANNEL_SCOPES.billing_check),
      token(CLOUD_CHANNEL_SCOPES.billing_usage),
      token(CLOUD_CHANNEL_SCOPES.prices),
    );
    expect(await p.refresh(true)).toBe(true);
    expect(await b.checkCanStartRun(WS, 1)).toEqual({ allowed: true });
    // An empty batch is refused (422) after the credential was accepted.
    await expect(b.pushUsage?.([])).rejects.toMatchObject({
      code: "invalid_batch",
    });

    expect(kinds(CHECK)).toEqual(["token"]);
    expect(kinds(USAGE)).toEqual(["token"]);
    expect(kinds(PRICES)).toEqual(["token"]);
    const requested = cloud.tokenRequests.map((r) => ({
      grant: r.grant_type,
      resource: r.resource,
      scope: r.scope,
    }));
    for (const scope of ["billing:prices", "billing:check", "billing:usage"]) {
      expect(requested).toContainEqual({
        grant: "client_credentials",
        resource: `${cloud.url}/internal`,
        scope,
      });
    }
    // Never a user, never a refresh token, never the static token.
    expect(
      cloud.tokenRequests.every((r) => r.client_id === "service:grad"),
    ).toBe(true);
  });

  it("caches a channel's token until shortly before it expires", async () => {
    const p = prices(tokens()(CLOUD_CHANNEL_SCOPES.prices));
    for (let i = 0; i < 3; i += 1) expect(await p.refresh(true)).toBe(true);
    expect(cloud.tokenRequests).toHaveLength(1);
    clock.advanceSeconds(600);
    expect(await p.refresh(true)).toBe(true);
    expect(cloud.tokenRequests).toHaveLength(2);
  });

  it("a token the channel refuses (401) is dropped and the call retried once with a new one", async () => {
    const p = prices(tokens()(CLOUD_CHANNEL_SCOPES.prices));
    expect(await p.refresh(true)).toBe(true);
    expect(cloud.tokenRequests).toHaveLength(1);
    clock.advanceSeconds(1);
    cloud.refuseNextChannelToken();
    expect(await p.refresh(true)).toBe(true);
    // The refused token was dropped: a second token, and the retry used it.
    expect(cloud.tokenRequests).toHaveLength(2);
    expect(kinds(PRICES)).toEqual(["token", "token"]);
    // Only once: a channel that keeps refusing is not retried again.
    cloud.refuseNextChannelToken();
    cloud.refuseNextChannelToken();
    expect(await p.refresh(true)).toBe(false);
    expect(cloud.tokenRequests).toHaveLength(3);
  });

  it("a token for another channel's scope is refused (the scope travels with the channel)", async () => {
    const wrong = prices(tokens()(CLOUD_CHANNEL_SCOPES.billing_check));
    expect(await wrong.refresh(true)).toBe(false);
    expect(kinds(PRICES)).toEqual([]);
  });

  it("treats a token endpoint outage as the product being unreachable", async () => {
    cloud.failNext(100, 503, TOKEN);
    const { prices: p, billing: b } = billing(
      tokens()(CLOUD_CHANNEL_SCOPES.billing_check),
    );
    expect(await p.refresh(true)).toBe(false);
    await expect(b.checkCanStartRun(WS, 1)).rejects.toMatchObject({
      status: 503,
      code: "billing_unavailable",
    });
    // A billing outage never stops running work.
    expect(await b.canContinue?.(WS)).toBe(true);
    expect(cloud.channelCredentials).toEqual([]);
  });
});

describe("GRAD_CLOUD_SERVICE_TOKEN_CHANNELS", () => {
  const base = {
    DATABASE_URL: "postgres://x",
    S3_BUCKET: "grad",
    AUTH_MODE: "cloud",
    GRAD_CLOUD_AUTH_DATABASE_URL: "postgres://127.0.0.1:9/product",
    GRAD_CLOUD_JWKS_URL: "http://127.0.0.1:9/jwks.json",
    GRAD_CLOUD_JWT_ISSUER: "https://api.example.com",
  };
  const token = {
    GRAD_CLOUD_TOKEN_URL: "http://127.0.0.1:9/api/auth/oauth2/token",
    GRAD_CLOUD_CLIENT_ASSERTION_FILE: "/var/run/secrets/token",
  };

  it("is empty by default: every channel keeps CLOUD_SERVICE_TOKEN", () => {
    expect(parseServerEnvironment(base).serviceTokenChannels.size).toBe(0);
  });

  it("parses a comma-separated list of channels", () => {
    const env = parseServerEnvironment({
      ...base,
      ...token,
      GRAD_CLOUD_SERVICE_TOKEN_CHANNELS:
        " prices, billing_check ,,integrations",
    });
    expect([...env.serviceTokenChannels].sort()).toEqual([
      "billing_check",
      "integrations",
      "prices",
    ]);
  });

  it("refuses an unknown channel and a channel with no token endpoint", () => {
    expect(() =>
      parseServerEnvironment({
        ...base,
        ...token,
        GRAD_CLOUD_SERVICE_TOKEN_CHANNELS: "prices,traces",
      }),
    ).toThrow(/unknown channel 'traces'/);
    expect(() =>
      parseServerEnvironment({
        ...base,
        GRAD_CLOUD_SERVICE_TOKEN_CHANNELS: "prices",
      }),
    ).toThrow(/needs GRAD_CLOUD_TOKEN_URL/);
  });
});
