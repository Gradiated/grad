import { randomBytes } from "node:crypto";

import { HTTPException } from "hono/http-exception";
import { afterEach, describe, expect, it, vi } from "vitest";

import { createStaticWorkerAuth, hashApiKey } from "../src/adapters.js";
import { createMetricsApp } from "../src/app.js";
import { createCloudAuth } from "../src/cloud/auth.js";
import { createCloudBilling } from "../src/cloud/billing.js";
import { createJwtVerifier } from "../src/cloud/jwt.js";
import type { CloudPrices } from "../src/cloud/prices.js";
import { createCloudTracesAdapter } from "../src/cloud/traces.js";
import { ApiError } from "../src/errors.js";
import { errorResponse } from "../src/routes/helpers.js";
import { createInternalApp } from "../src/routes/internal.js";
import {
  assertSafeExternalUrl,
  assertSecretHost,
  normaliseAllowedHosts,
} from "../src/secret-hosts.js";
import { createSecretsCipher } from "../src/secrets.js";
import { decodeCursor, encodeCursor } from "../src/store/cursor.js";
import { redactSecrets } from "../src/telemetry/log.js";
import { makeTestApp, type TestApp } from "./fixtures/app.js";
import { ManualClock } from "./fixtures/clock.js";
import { sftRecords } from "./fixtures/worker.js";

describe("URL & SSRF validation (secret-hosts)", () => {
  it("always blocks non-http(s) schemes, embedded credentials, unspecified, link-local, and cloud metadata", () => {
    const alwaysBlocked = [
      "file:///etc/passwd",
      "sqlite:///tmp/mlflow.db",
      "postgresql://user:pass@db.internal/app",
      "gopher://127.0.0.1:6379/_INFO",
      "ftp://cloud.langfuse.com",
      "https://user:pass@cloud.langfuse.com",
      "https://user@cloud.langfuse.com",
      "http://0.0.0.0:8080",
      "http://169.254.169.254/latest/meta-data/",
      "http://0xA9FEA9FE/latest/meta-data/",
      "http://100.100.100.200/latest/meta-data/",
      "http://[::]:5000",
      "http://[fe80::1]/",
      "http://[fd00:ec2::254]/latest/meta-data/",
      "http://[::ffff:169.254.169.254]/latest/meta-data/",
      "http://[::ffff:0:169.254.169.254]/latest/meta-data/",
      "http://[64:ff9b::169.254.169.254]/",
      "http://[64:ff9b:1::169.254.169.254]/",
      "http://[2002:a9fe:a9fe::1]/",
      "http://metadata.google.internal/computeMetadata/v1/",
      "http://metadata.google.internal./computeMetadata/v1/",
      "http://METADATA.GOOGLE.INTERNAL./",
      "http://metadata.goog/",
      "http://instance-data/",
      "https://example.com ",
      " https://example.com",
      "https://ex\tample.com",
      "https://example.com\r\n",
      "not a url",
    ];
    for (const url of alwaysBlocked) {
      expect(
        () => assertSafeExternalUrl(url, "url_invalid", "Target URL"),
        url,
      ).toThrow(ApiError);
    }

    // Local/self-hosted deployments may target localhost or self-hosted hosts.
    for (const url of [
      "http://127.0.0.1:41637",
      "http://localhost:5000",
      "http://phoenix.internal:6006",
      "http://mlflow.internal:5000",
      "https://cloud.langfuse.com",
      "https://api.wandb.ai",
      "https://203.0.113.10:8443/api",
      "https://[2001:db8::1]:8443/api",
    ]) {
      expect(
        () => assertSafeExternalUrl(url, "url_invalid", "Target URL"),
        url,
      ).not.toThrow();
    }

    // Cloud mode (blockPrivate: true) also blocks loopback, RFC1918, CGNAT, and IPv6 ULA.
    const cloudBlocked = [
      "http://localhost:5000",
      "http://app.localhost:5000",
      "http://127.0.0.1:8788",
      "http://127.255.255.254",
      "http://0x7f000001",
      "http://2130706433",
      "http://0177.0.0.1",
      "http://10.0.0.1:5000",
      "http://172.16.0.1:5000",
      "http://172.31.255.255",
      "http://192.168.1.10:5000",
      "http://100.64.0.1:5000",
      "http://[::1]:5000",
      "http://[fc00::1]/",
      "http://[::ffff:127.0.0.1]:8788",
      "http://[::ffff:10.0.0.1]/",
      "http://[2002:7f00:0001::1]/",
      "http://[64:ff9b:1::10.0.0.1]/",
    ];
    for (const url of cloudBlocked) {
      expect(
        () =>
          assertSafeExternalUrl(url, "url_invalid", "Target URL", {
            blockPrivate: true,
          }),
        url,
      ).toThrow(ApiError);
    }
  });

  it("hardens secret allowed_hosts and assertSecretHost against scheme, credential, and IP tricks", () => {
    for (const bad of [
      "ftp://cloud.langfuse.com",
      "https://user:pass@cloud.langfuse.com",
      "cloud.langfuse.com#fragment",
      "169.254.169.254",
      "metadata.google.internal",
      "[::ffff:169.254.169.254]",
    ]) {
      expect(() => normaliseAllowedHosts([bad]), bad).toThrow(ApiError);
    }
    // Self-hosted/local mode allows loopback allowed_hosts (live tests, local Langfuse);
    // Cloud mode (blockPrivate: true) rejects them.
    expect(normaliseAllowedHosts(["http://127.0.0.1:41637"])).toEqual([
      "127.0.0.1:41637",
    ]);
    for (const cloudBad of ["127.0.0.1:8788", "localhost", "10.0.0.5"]) {
      expect(
        () => normaliseAllowedHosts([cloudBad], { blockPrivate: true }),
        cloudBad,
      ).toThrow(ApiError);
    }

    const secret = { name: "lf", allowed_hosts: ["cloud.langfuse.com"] };
    expect(() =>
      assertSecretHost(secret, "ftp://cloud.langfuse.com", "source"),
    ).toThrow(ApiError);
    expect(() =>
      assertSecretHost(secret, "https://evil:pw@cloud.langfuse.com", "source"),
    ).toThrow(ApiError);
    expect(() =>
      assertSecretHost(secret, "https://cloud.langfuse.com", "source"),
    ).not.toThrow();
  });
});

describe("pagination cursor hardening", () => {
  it("rejects non-ISO times, NUL bytes, PG int32 overflows, and oversized cursors", () => {
    const cases: Array<[string, Parameters<typeof decodeCursor>[1]]> = [
      [encodeCursor(["1", "id"]), ["time", "text"]],
      [encodeCursor(["foo 2020", "id"]), ["time", "text"]],
      [encodeCursor(["2026-02-31T00:00:00Z", "id"]), ["time", "text"]],
      [encodeCursor(["2026-04-31T12:00:00Z", "id"]), ["time", "text"]],
      [encodeCursor(["0000-01-01T00:00:00Z", "id"]), ["time", "text"]],
      [encodeCursor(["2026-01-01T00:00:00Z\u0000", "id"]), ["time", "text"]],
      [encodeCursor(["2026-01-01T00:00:00Z", "bad\u0000id"]), ["time", "text"]],
      [encodeCursor([Number.MAX_SAFE_INTEGER, 0, "a"]), ["int", "int", "text"]],
      [encodeCursor([2_147_483_648, 0, "a"]), ["int", "int", "text"]],
      [encodeCursor([-2_147_483_649, 0, "a"]), ["int", "int", "text"]],
      ["a".repeat(4097), ["text"]],
    ];
    for (const [cursor, fields] of cases) {
      expect(() => decodeCursor(cursor, fields), cursor.slice(0, 40)).toThrow(
        /malformed/,
      );
    }

    expect(
      decodeCursor(encodeCursor([Number.MAX_SAFE_INTEGER]), ["bigint"]),
    ).toEqual([Number.MAX_SAFE_INTEGER]);
    expect(
      decodeCursor(encodeCursor(["2026-11-29T12:34:56.789Z", "run_1"]), [
        "time",
        "text",
      ]),
    ).toEqual(["2026-11-29T12:34:56.789Z", "run_1"]);
  });
});

describe("HTTP security hardening, SSRF routes, headers, IDOR & NUL-byte safety", () => {
  let t: TestApp | undefined;
  afterEach(async () => {
    await t?.close();
    t = undefined;
  });

  it("sets baseline security headers and Cache-Control: no-store across API and error responses", async () => {
    t = await makeTestApp();

    const ok = await t.request("/v1/runs");
    expect(ok.status).toBe(200);
    expect(ok.headers.get("x-content-type-options")).toBe("nosniff");
    expect(ok.headers.get("x-frame-options")).toBe("DENY");
    expect(ok.headers.get("referrer-policy")).toBe("no-referrer");
    expect(ok.headers.get("cache-control")).toBe("no-store");

    // Plaintext API key creation must never be cached.
    const minted = await t.request("/v1/keys", {
      method: "POST",
      body: { name: "ci", scopes: ["runs:read"] },
    });
    expect(minted.status).toBe(201);
    expect(minted.headers.get("cache-control")).toBe("no-store");
    expect(minted.headers.get("x-content-type-options")).toBe("nosniff");

    // 401, 404, 422 error responses carry security headers too.
    for (const res of [
      await t.request("/v1/runs", { token: null }),
      await t.request("/v1/nope"),
      await t.request("/v1/keys", { method: "POST", body: {} }),
    ]) {
      expect(res.headers.get("x-content-type-options")).toBe("nosniff");
      expect(res.headers.get("x-frame-options")).toBe("DENY");
      expect(res.headers.get("referrer-policy")).toBe("no-referrer");
      expect(res.headers.get("cache-control")).toBe("no-store");
    }

    // Health and metrics listeners carry baseline headers too.
    const live = await t.request("/health/live", { token: null });
    expect(live.headers.get("x-content-type-options")).toBe("nosniff");
    expect(live.headers.get("x-frame-options")).toBe("DENY");
    expect(live.headers.get("referrer-policy")).toBe("no-referrer");

    const metricsApp = createMetricsApp(t.deps, t.services);
    const metricsRes = await metricsApp.request("/metrics");
    expect(metricsRes.headers.get("x-content-type-options")).toBe("nosniff");
    expect(metricsRes.headers.get("x-frame-options")).toBe("DENY");

    const internalApp = createInternalApp({
      tokens: t.deps.store.workerTokens,
      clock: t.clock,
      orchestratorKeys: [
        { label: "orch", sha256: hashApiKey("orch_secret"), kinds: ["train"] },
      ],
    });
    const internalRes = await internalApp.request(
      "/internal/v1/worker-tokens",
      {
        method: "POST",
        headers: { Authorization: "Bearer wrong" },
      },
    );
    expect(internalRes.status).toBe(401);
    expect(internalRes.headers.get("x-content-type-options")).toBe("nosniff");
    expect(internalRes.headers.get("cache-control")).toBe("no-store");
  });

  it("blocks SSRF URLs on sources and run loggers, and closes the /v1/runs/plan secret oracle", async () => {
    t = await makeTestApp({
      secrets: createSecretsCipher({ key: randomBytes(32).toString("base64") }),
      settings: { blockPrivateUrls: true },
    });
    await t.json("/v1/datasets/s/records", {
      body: { records: sftRecords(20) },
    });
    await t.json("/v1/secrets", {
      body: {
        name: "internal-mlflow",
        value: "secret-val",
        allowed_hosts: ["mlflow.internal:5000"],
      },
    });

    // Sources: metadata / loopback / private IP / embedded creds refused.
    for (const host of [
      "http://169.254.169.254/latest/meta-data/",
      "http://[::ffff:169.254.169.254]/",
      "http://127.0.0.1:8788",
      "http://metadata.google.internal/",
      "https://user:pass@phoenix.internal:6006",
    ]) {
      const res = await t.json("/v1/datasets/s/sources", {
        body: { provider: { kind: "phoenix", host } },
      });
      expect([res.status, res.body.code], host).toEqual([
        422,
        "source_host_invalid",
      ]);
    }

    // Run loggers: arbitrary schemes (file://, sqlite://) and SSRF targets refused.
    for (const trackingUri of [
      "file:///etc/passwd",
      "sqlite:///tmp/mlflow.db",
      "http://169.254.169.254/latest/meta-data/",
      "http://[::ffff:169.254.169.254]",
      "http://127.0.0.1:5000",
    ]) {
      const res = await t.json("/v1/runs/plan", {
        body: {
          dataset: "s",
          name: "ssrf",
          recipe: {
            kind: "sft",
            model: "test/tiny-qwen3",
            loggers: [{ kind: "mlflow", tracking_uri: trackingUri }],
          },
        },
      });
      expect([res.status, res.body.code], trackingUri).toEqual([
        422,
        "logger_url_invalid",
      ]);
    }

    // A runs:read caller without secrets:read cannot use /v1/runs/plan to probe secrets or allowed_hosts.
    const reader = await t.mintKey("ws_a", ["runs:read"]);
    const probe = await t.json("/v1/runs/plan", {
      token: reader,
      body: {
        dataset: "s",
        name: "probe",
        recipe: {
          kind: "sft",
          model: "test/tiny-qwen3",
          loggers: [
            {
              kind: "mlflow",
              tracking_uri: "https://attacker.example",
              secret: "internal-mlflow",
            },
          ],
        },
      },
    });
    expect([probe.status, probe.body.code]).toEqual([403, "forbidden"]);
    expect(JSON.stringify(probe.body)).not.toContain("mlflow.internal");
  });

  it("turns tampered cursors and NUL bytes into clean 422 Problem responses, never 500", async () => {
    t = await makeTestApp();

    const badCursor = encodeCursor(["1", "run_1"]);
    const runsPage = await t.json(`/v1/runs?cursor=${badCursor}`);
    expect([runsPage.status, runsPage.body.code]).toEqual([
      422,
      "invalid_cursor",
    ]);

    const nulQuery = await t.json("/v1/runs?q=%00");
    expect([nulQuery.status, nulQuery.body.code]).toEqual([
      422,
      "validation_error",
    ]);

    const nulJsonb = await t.json("/v1/datasets", {
      body: { name: "nul-meta", metadata: { bad: "a\u0000b" } },
    });
    expect([nulJsonb.status, nulJsonb.body.code]).toEqual([
      422,
      "validation_error",
    ]);
  });

  it("enforces workspace isolation and prevents scope escalation", async () => {
    t = await makeTestApp({
      secrets: createSecretsCipher({ key: randomBytes(32).toString("base64") }),
    });
    await t.json("/v1/datasets/priv/records", {
      body: { records: sftRecords(20) },
    });
    const run = await t.json<{ id: string }>("/v1/runs", {
      headers: { "Idempotency-Key": "shared-idem-key" },
      body: {
        dataset: "priv",
        name: "priv-run",
        recipe: { kind: "sft", model: "test/tiny-qwen3" },
      },
    });
    expect(run.status).toBe(202);

    const wsB = await t.mintKey("ws_b", ["admin"]);
    expect((await t.json("/v1/datasets/priv", { token: wsB })).status).toBe(
      404,
    );
    expect(
      (await t.json(`/v1/runs/${run.body.id}`, { token: wsB })).status,
    ).toBe(404);
    expect(
      (
        await t.json(`/v1/runs/${run.body.id}/cancel`, {
          method: "POST",
          token: wsB,
        })
      ).status,
    ).toBe(404);
    // Idempotency keys are isolated per workspace.
    const wsBReplay = await t.json("/v1/runs", {
      token: wsB,
      headers: { "Idempotency-Key": "shared-idem-key" },
      body: {
        dataset: "priv",
        name: "priv-run",
        recipe: { kind: "sft", model: "test/tiny-qwen3" },
      },
    });
    expect(wsBReplay.status).toBe(404);
    expect(wsBReplay.headers.get("idempotent-replayed")).toBeNull();

    // Non-admin cannot mint keys; admin cannot mint trainer:worker or call worker routes.
    const member = await t.mintKey("ws_a", ["runs:write", "datasets:write"]);
    expect(
      (
        await t.json("/v1/keys", {
          token: member,
          body: { name: "esc", scopes: ["admin"] },
        })
      ).status,
    ).toBe(403);
    expect(
      (
        await t.json("/v1/keys", {
          body: { name: "worker-esc", scopes: ["trainer:worker"] },
        })
      ).status,
    ).toBe(422);
    expect(
      (
        await t.json("/v1/trainer-jobs/claim", {
          body: { worker_id: "w1", kinds: ["train"], lease_seconds: 60 },
        })
      ).status,
    ).toBe(403);
  });
});

describe("error detail hygiene & secret redaction", () => {
  afterEach(() => vi.restoreAllMocks());

  it("never leaks internal driver/network details in 503 auth/billing/traces or 500 HTTPException responses", async () => {
    vi.spyOn(console, "log").mockImplementation(() => {});
    const clock = new ManualClock();

    const auth = createCloudAuth({
      view: {
        find: async () => {
          throw new Error(
            "connect ECONNREFUSED 10.42.0.19:5432 secret-internal-rds.local",
          );
        },
        close: async () => undefined,
      },
      jwt: createJwtVerifier({
        jwksUrl: "https://internal-auth.svc/jwks",
        issuer: "https://cloud.example",
        audience: "training",
        clock,
        fetchImpl: async () => {
          throw new Error("ENOTFOUND internal-auth.svc");
        },
      }),
      workers: createStaticWorkerAuth([]),
      clock,
    });

    const caught = async (p: Promise<unknown>): Promise<ApiError> => {
      const err = await p.then(
        () => null,
        (e: unknown) => e,
      );
      expect(err).toBeInstanceOf(ApiError);
      return err as ApiError;
    };

    const authErr = await caught(auth.authenticate("grad_any"));
    expect(authErr).toMatchObject({ status: 503, code: "auth_unavailable" });
    expect(authErr.detail).not.toContain("10.42.0.19");
    expect(authErr.detail).not.toContain("secret-internal-rds");

    const jwks = createJwtVerifier({
      jwksUrl: "https://internal-auth.svc/jwks",
      issuer: "https://cloud.example",
      audience: "training",
      clock,
      fetchImpl: async () => {
        throw new Error("ENOTFOUND internal-auth.svc");
      },
    });
    const fakeJwt = `${Buffer.from(JSON.stringify({ alg: "EdDSA", kid: "k" })).toString("base64url")}.${Buffer.from(JSON.stringify({ iss: "https://cloud.example", aud: "training", sub: "u", exp: 9999999999 })).toString("base64url")}.sig`;
    const jwtErr = await caught(jwks.verify(fakeJwt));
    expect(jwtErr).toMatchObject({ status: 503, code: "auth_unavailable" });
    expect(jwtErr.detail).not.toContain("internal-auth.svc");

    const prices: CloudPrices = {
      current: () => ({ version: "v1", skus: new Map() }),
      fresh: () => true,
      refresh: async () => true,
    };
    const billing = createCloudBilling({
      baseUrl: "https://internal-billing.svc",
      token: "tok",
      prices,
      clock,
      fetchImpl: async () => {
        throw new Error("ECONNREFUSED 10.99.0.5:8080");
      },
    });
    const billErr = await caught(billing.checkCanStartRun("ws_1", 1));
    expect(billErr).toMatchObject({ status: 503, code: "billing_unavailable" });
    expect(billErr.detail).not.toContain("10.99.0.5");

    const traces = createCloudTracesAdapter({
      internalApiBaseUrl: "https://internal-traces.svc",
      serviceToken: "tok",
      fetchImpl: async () => {
        throw new Error("ECONNREFUSED 10.88.0.7:8080");
      },
    });
    const traceErr = await caught(
      traces.pull({ workspaceId: "ws_1", filter: {}, cursor: null, limit: 10 }),
    );
    expect(traceErr).toMatchObject({
      status: 503,
      code: "source_upstream_unavailable",
    });
    expect(traceErr.detail).not.toContain("10.88.0.7");

    const http500 = errorResponse(
      new HTTPException(502, { message: "secret internal upstream host" }),
      "req_1",
      "/v1/runs",
    );
    expect(http500.status).toBe(502);
    const body = (await http500.json()) as { detail: string };
    expect(body.detail).not.toContain("secret internal upstream host");
  });

  it("redacts Basic auth, hf_ tokens, JWTs, Cookie/Authorization JSON fields, and URL credentials", () => {
    const b64 = (obj: object) =>
      Buffer.from(JSON.stringify(obj)).toString("base64url");
    const jwt = `${b64({ alg: "EdDSA" })}.${b64({ sub: "user_123" })}.${"sig_".repeat(6)}`;
    const hf = `hf_${"Ab12".repeat(6)}`;
    const line = JSON.stringify({
      msg: `Basic dXNlcjpzZWNyZXQ= ${hf} ${jwt} postgres://grad:supersecret@db.internal:5432/grad https://pk:sk@cloud.langfuse.com`,
      headers: {
        cookie: "session=topsecretcookie",
        "set-cookie": "session=topsecretcookie; HttpOnly",
        authorization: "Bearer rawtokensecretvalue",
        "x-api-key": "rawapikeyvalue123",
      },
    });
    const safe = redactSecrets(line);
    for (const secret of [
      "dXNlcjpzZWNyZXQ=",
      hf,
      "sig_sig_sig_",
      "supersecret",
      "pk:sk",
      "topsecretcookie",
      "rawtokensecretvalue",
      "rawapikeyvalue123",
    ]) {
      expect(safe, secret).not.toContain(secret);
    }
  });
});
