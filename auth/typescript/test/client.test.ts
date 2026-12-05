import { inspect } from "node:util";

import { describe, expect, it } from "vitest";

import {
  createServiceTokens,
  createTokenEndpoint,
  expiresAt,
  KUBERNETES_ASSERTION_TYPE,
  kubernetesServiceAccount,
  OAuthError,
  TOKEN_EXCHANGE_GRANT,
  tokenExp,
} from "../src/index.js";

const INFERENCE = "https://api.gradiated.com/inference";
const INTERNAL = "https://api.gradiated.com/internal";

const b64 = (v: unknown) =>
  Buffer.from(JSON.stringify(v)).toString("base64url");
/** An unsigned access token: clients never verify, they read `exp` only. */
const accessToken = (claims: Record<string, unknown>) =>
  `grada_${b64({ alg: "ES256", typ: "at+jwt", kid: "k" })}.${b64(claims)}.c2ln`;

/** The product's token endpoint for the tests: client credentials and exchange. */
const fakeEndpoint = (clock: { now: () => number }) => {
  const requests: Array<Record<string, string>> = [];
  const state = { down: 0 };

  const fetch: typeof globalThis.fetch = (async (
    _url: string | URL | Request,
    init?: RequestInit,
  ) => {
    const form = Object.fromEntries(new URLSearchParams(String(init?.body)));
    requests.push(form);
    if (state.down > 0) {
      state.down -= 1;
      return new Response("busy", { status: 503 });
    }
    const error = (code: string, status = 400) =>
      Response.json(
        { error: code, error_description: `fake ${code}` },
        { status },
      );
    if (form.grant_type === "client_credentials") {
      if (form.client_assertion !== "sa-token")
        return error("invalid_client", 401);
      const iat = Math.floor(clock.now() / 1000);
      return Response.json({
        access_token: accessToken({
          aud: form.resource,
          scope: form.scope,
          iat,
          exp: iat + 600,
        }),
        expires_in: 600,
      });
    }
    if (form.grant_type === TOKEN_EXCHANGE_GRANT) {
      if (form.subject_token === "expired") return error("invalid_grant");
      const iat = Math.floor(clock.now() / 1000);
      return Response.json({
        access_token: accessToken({
          aud: form.resource,
          act: { sub: "service:grad" },
          iat,
          exp: iat + 300,
        }),
        expires_in: 300,
      });
    }
    return error("unsupported_grant_type");
  }) as typeof globalThis.fetch;

  return { fetch, requests, state };
};

/** A client identified by client_id alone (the tests' stand-in for a service's authentication). */
const clientIdOnly =
  (clientId: string) =>
  async (form: URLSearchParams): Promise<void> => {
    form.set("client_id", clientId);
  };

const clockAt = () => {
  let ms = 1_764_849_060_000;
  return { now: () => ms, advance: (s: number) => (ms += s * 1000) };
};

describe("the token endpoint", () => {
  it("sends client credentials with the Kubernetes service-account token, re-read on every request", async () => {
    const clock = clockAt();
    const fake = fakeEndpoint(clock);
    let assertion = "sa-token";
    const endpoint = createTokenEndpoint({
      url: "https://api.gradiated.com/api/auth/oauth2/token",
      auth: kubernetesServiceAccount(
        "service:grad",
        "/sa/token",
        async () => `${assertion}\n`,
      ),
      fetch: fake.fetch,
    });
    const response = await endpoint.clientCredentials(
      INTERNAL,
      "billing:check",
    );
    expect(response.accessToken).toMatch(/^grada_/);
    expect(response.expiresIn).toBe(600);
    expect(fake.requests[0]).toEqual({
      grant_type: "client_credentials",
      resource: INTERNAL,
      scope: "billing:check",
      client_id: "service:grad",
      client_assertion_type: KUBERNETES_ASSERTION_TYPE,
      client_assertion: "sa-token",
    });
    assertion = "rotated";
    const error = await endpoint
      .clientCredentials(INTERNAL, "billing:check")
      .catch((e: unknown) => e);
    expect(fake.requests[1]?.client_assertion).toBe("rotated");
    expect(error).toBeInstanceOf(OAuthError);
    expect(error).toMatchObject({
      error: "invalid_client",
      status: 401,
      transient: false,
    });

    assertion = "  ";
    await expect(
      endpoint.clientCredentials(INTERNAL, "x"),
    ).rejects.toMatchObject({
      error: "invalid_client",
    });
    expect(fake.requests).toHaveLength(2);
  });

  it("exchanges a subject token without its prefix", async () => {
    const fake = fakeEndpoint(clockAt());
    const endpoint = createTokenEndpoint({
      url: "https://t",
      auth: clientIdOnly("service:grad"),
      fetch: fake.fetch,
    });
    await endpoint.exchange("grada_subject.jwt.sig", INTERNAL, "models:deploy");
    expect(fake.requests[0]).toEqual({
      grant_type: TOKEN_EXCHANGE_GRANT,
      subject_token: "subject.jwt.sig",
      subject_token_type: "urn:ietf:params:oauth:token-type:access_token",
      resource: INTERNAL,
      scope: "models:deploy",
      client_id: "service:grad",
    });
  });

  it("maps failures: unreachable and 5xx are transient, refusals are not, a bare token is a server error", async () => {
    const unreachable = createTokenEndpoint({
      url: "https://t",
      auth: clientIdOnly("c"),
      fetch: async () => {
        throw new TypeError("fetch failed");
      },
    });
    await expect(
      unreachable.clientCredentials(INTERNAL, "s"),
    ).rejects.toMatchObject({
      status: 0,
      transient: true,
    });
    const busy = createTokenEndpoint({
      url: "https://t",
      auth: clientIdOnly("c"),
      fetch: async () => new Response("<html>", { status: 502 }),
    });
    await expect(busy.clientCredentials(INTERNAL, "s")).rejects.toMatchObject({
      error: "server_error",
      transient: true,
    });
    const bare = createTokenEndpoint({
      url: "https://t",
      auth: clientIdOnly("c"),
      fetch: async () =>
        Response.json({ access_token: "eyJ.a.b", expires_in: 60 }),
    });
    const error = await bare
      .clientCredentials(INTERNAL, "s")
      .catch((e: unknown) => e);
    expect(error).toMatchObject({ error: "server_error" });
    expect((error as Error).message).not.toContain("eyJ.a.b");
  });

  it("reads exp to renew early, bounded by expires_in", () => {
    const now = 1_764_849_060_000;
    const token = accessToken({ exp: 1_764_849_360 });
    expect(tokenExp(token)).toBe(1_764_849_360);
    expect(tokenExp("grada_garbage")).toBeNull();
    expect(
      expiresAt({ accessToken: token, expiresIn: 600, scope: null }, now),
    ).toBe(1_764_849_360);
    expect(
      expiresAt({ accessToken: token, expiresIn: 60, scope: null }, now),
    ).toBe(1_764_849_120);
    expect(
      expiresAt(
        {
          accessToken: "grada_x",
          expiresIn: null,
          scope: null,
        },
        now,
      ),
    ).toBe(1_764_849_060);
  });
});

describe("service tokens", () => {
  it("caches per resource and scope until a minute before exp; concurrent callers share one request; failures are not cached", async () => {
    const clock = clockAt();
    const fake = fakeEndpoint(clock);
    const tokens = createServiceTokens({
      endpoint: createTokenEndpoint({
        url: "https://t",
        auth: kubernetesServiceAccount(
          "service:grad",
          "/f",
          async () => "sa-token",
        ),
        fetch: fake.fetch,
      }),
      now: clock.now,
    });
    const first = await Promise.all([
      tokens.token(INTERNAL, "billing:check"),
      tokens.token(INTERNAL, "billing:check"),
    ]);
    expect(first[0]).toBe(first[1]);
    expect(fake.requests).toHaveLength(1);
    await tokens.token(INFERENCE, "inference:eval");
    expect(fake.requests).toHaveLength(2);
    clock.advance(539);
    expect(await tokens.token(INTERNAL, "billing:check")).toBe(first[0]);
    clock.advance(1);
    fake.state.down = 1;
    await expect(
      tokens.token(INTERNAL, "billing:check"),
    ).rejects.toBeInstanceOf(OAuthError);
    expect(await tokens.token(INTERNAL, "billing:check")).not.toBe(first[0]);
    expect(fake.requests).toHaveLength(4);
  });

  it("drops a refused token, so the next call gets a new one; other tokens stay", async () => {
    const clock = clockAt();
    const fake = fakeEndpoint(clock);
    const tokens = createServiceTokens({
      endpoint: createTokenEndpoint({
        url: "https://t",
        auth: kubernetesServiceAccount(
          "service:grad",
          "/f",
          async () => "sa-token",
        ),
        fetch: fake.fetch,
      }),
      now: clock.now,
    });
    const check = await tokens.token(INTERNAL, "billing:check");
    const usage = await tokens.token(INTERNAL, "billing:usage");
    clock.advance(1);
    tokens.refused(check);
    tokens.refused("grada_unknown");
    const renewed = await tokens.token(INTERNAL, "billing:check");
    expect(renewed).not.toBe(check);
    expect(await tokens.token(INTERNAL, "billing:usage")).toBe(usage);
    expect(fake.requests).toHaveLength(3);
  });

  it("caches a delegated token per subject, never past its own exp", async () => {
    const clock = clockAt();
    const fake = fakeEndpoint(clock);
    const tokens = createServiceTokens({
      endpoint: createTokenEndpoint({
        url: "https://t",
        auth: clientIdOnly("service:grad"),
        fetch: fake.fetch,
      }),
      now: clock.now,
    });
    const a = await tokens.exchange("grada_a.b.c", INTERNAL, "models:deploy");
    expect(await tokens.exchange("a.b.c", INTERNAL, "models:deploy")).toBe(a);
    await tokens.exchange("grada_d.e.f", INTERNAL, "models:deploy");
    expect(fake.requests).toHaveLength(2);
    clock.advance(240);
    await tokens.exchange("grada_a.b.c", INTERNAL, "models:deploy");
    expect(fake.requests).toHaveLength(3);
    await expect(
      tokens.exchange("expired", INTERNAL, "models:deploy"),
    ).rejects.toMatchObject({
      error: "invalid_grant",
    });
  });
});

describe("redaction of client objects", () => {
  it("never prints tokens with util.inspect, and still serializes", async () => {
    const fake = fakeEndpoint(clockAt());
    const endpoint = createTokenEndpoint({
      url: "https://t",
      auth: kubernetesServiceAccount(
        "service:grad",
        "/sa",
        async () => "sa-token",
      ),
      fetch: fake.fetch,
    });
    const response = await endpoint.clientCredentials(
      INTERNAL,
      "billing:check",
    );
    expect(inspect(response)).not.toContain("grada_");
    expect(JSON.stringify(response)).toContain("grada_");
  });
});
