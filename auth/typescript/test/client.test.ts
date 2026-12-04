import { execFileSync, spawn } from "node:child_process";
import {
  mkdir,
  mkdtemp,
  readdir,
  readFile,
  rename,
  rm,
  stat,
  writeFile,
} from "node:fs/promises";
import { hostname, tmpdir } from "node:os";
import path from "node:path";
import { inspect } from "node:util";

import { afterEach, beforeEach, describe, expect, it } from "vitest";

import {
  createLoginSession,
  createServiceTokens,
  createTokenEndpoint,
  expiresAt,
  KUBERNETES_ASSERTION_TYPE,
  kubernetesServiceAccount,
  LoginRequired,
  OAuthError,
  publicClient,
  TOKEN_EXCHANGE_GRANT,
  tokenExp,
  withLockDir,
  configLockDir,
  lockHost,
  type LoginStore,
  type StoredLogin,
} from "../src/index.js";

const TRAINING = "https://api.gradiated.com";
const INFERENCE = "https://api.gradiated.com/inference";
const INTERNAL = "https://api.gradiated.com/internal";

const b64 = (v: unknown) =>
  Buffer.from(JSON.stringify(v)).toString("base64url");
/** An unsigned access token: clients never verify, they read `exp` only. */
const accessToken = (claims: Record<string, unknown>) =>
  `grada_${b64({ alg: "ES256", typ: "at+jwt", kid: "k" })}.${b64(claims)}.c2ln`;

/**
 * The product's token endpoint for the tests: rotating refresh tokens with
 * a 30 s reuse window (a replay inside it gets the same answer; outside it
 * revokes the login's every refresh token), client credentials and exchange.
 */
const fakeEndpoint = (clock: { now: () => number }) => {
  let counter = 0;
  const refresh = new Map<
    string,
    {
      family: string;
      usedAt: number | null;
      response: Record<string, unknown> | null;
    }
  >();
  const revoked = new Set<string>();
  const requests: Array<Record<string, string>> = [];
  const state = { down: 0, ttl: 600 };

  const issue = (family: string, resource: string) => {
    counter += 1;
    const next = `gradr_rt${counter}_${"x".repeat(24)}`;
    refresh.set(next, { family, usedAt: null, response: null });
    const iat = Math.floor(clock.now() / 1000);
    return {
      access_token: accessToken({
        aud: resource,
        iat,
        exp: iat + state.ttl,
        n: counter,
      }),
      token_type: "Bearer",
      expires_in: state.ttl,
      refresh_token: next,
      scope: "training inference",
    };
  };

  const login = () => {
    const family = `f${counter}`;
    return issue(family, TRAINING);
  };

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
    if (form.grant_type === "refresh_token") {
      const entry = refresh.get(form.refresh_token ?? "");
      if (!entry || revoked.has(entry.family)) return error("invalid_grant");
      const nowMs = clock.now();
      if (entry.usedAt !== null) {
        if (nowMs - entry.usedAt <= 30_000 && entry.response) {
          return Response.json(entry.response);
        }
        revoked.add(entry.family);
        return error("invalid_grant");
      }
      const response = issue(entry.family, form.resource ?? "");
      entry.usedAt = nowMs;
      entry.response = response;
      return Response.json(response);
    }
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

  return { fetch, requests, state, login, revoked };
};

const clockAt = () => {
  let ms = 1_764_849_060_000;
  return { now: () => ms, advance: (s: number) => (ms += s * 1000) };
};

/** A login kept in a JSON file, locked with the config's lock directory. */
const fileStore = (file: string): LoginStore => ({
  load: async () => {
    try {
      return JSON.parse(await readFile(file, "utf8")) as StoredLogin;
    } catch {
      return null;
    }
  },
  save: async (login) => {
    await writeFile(`${file}.tmp`, JSON.stringify(login));
    await rename(`${file}.tmp`, file);
  },
  lock: (fn) => withLockDir(configLockDir(file), fn),
});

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
      auth: publicClient("service:grad"),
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
      auth: publicClient("c"),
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
      auth: publicClient("c"),
      fetch: async () => new Response("<html>", { status: 502 }),
    });
    await expect(busy.clientCredentials(INTERNAL, "s")).rejects.toMatchObject({
      error: "server_error",
      transient: true,
    });
    const bare = createTokenEndpoint({
      url: "https://t",
      auth: publicClient("c"),
      fetch: async () =>
        Response.json({ access_token: "eyJ.a.b", expires_in: 60 }),
    });
    const error = await bare
      .clientCredentials(INTERNAL, "s")
      .catch((e: unknown) => e);
    expect(error).toMatchObject({ error: "server_error" });
    expect((error as Error).message).not.toContain("eyJ.a.b");
  });

  it("reads exp to refresh early, bounded by expires_in", () => {
    const now = 1_764_849_060_000;
    const token = accessToken({ exp: 1_764_849_360 });
    expect(tokenExp(token)).toBe(1_764_849_360);
    expect(tokenExp("grada_garbage")).toBeNull();
    expect(
      expiresAt(
        { accessToken: token, refreshToken: null, expiresIn: 600, scope: null },
        now,
      ),
    ).toBe(1_764_849_360);
    expect(
      expiresAt(
        { accessToken: token, refreshToken: null, expiresIn: 60, scope: null },
        now,
      ),
    ).toBe(1_764_849_120);
    expect(
      expiresAt(
        {
          accessToken: "grada_x",
          refreshToken: null,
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

  it("caches a delegated token per subject, never past its own exp", async () => {
    const clock = clockAt();
    const fake = fakeEndpoint(clock);
    const tokens = createServiceTokens({
      endpoint: createTokenEndpoint({
        url: "https://t",
        auth: publicClient("service:grad"),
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

describe("the login session", () => {
  let dir: string;
  let file: string;

  beforeEach(async () => {
    dir = await mkdtemp(
      path.join(process.env.TMPDIR ?? tmpdir(), "auth-login-"),
    );
    file = path.join(dir, "config.json");
  });
  afterEach(async () => {
    await rm(dir, { recursive: true, force: true });
  });

  const setup = async () => {
    const clock = clockAt();
    const fake = fakeEndpoint(clock);
    const first = fake.login();
    await writeFile(
      file,
      JSON.stringify({ refreshToken: first.refresh_token, access: {} }),
    );
    const endpoint = createTokenEndpoint({
      url: "https://t",
      auth: publicClient("grad-cli"),
      fetch: fake.fetch,
    });
    const session = () =>
      createLoginSession({ store: fileStore(file), endpoint, now: clock.now });
    return { clock, fake, endpoint, session, first };
  };

  it("refreshes per resource, saves the rotated refresh token, and reuses tokens until a minute before exp", async () => {
    const { clock, fake, session, first } = await setup();
    const s = session();
    const training = await s.accessToken(TRAINING);
    const stored = JSON.parse(await readFile(file, "utf8")) as StoredLogin;
    expect(stored.refreshToken).not.toBe(first.refresh_token);
    expect(stored.access[TRAINING]?.token).toBe(training);
    expect(fake.requests[0]).toMatchObject({
      grant_type: "refresh_token",
      refresh_token: first.refresh_token,
      resource: TRAINING,
      client_id: "grad-cli",
    });

    const inference = await s.accessToken(INFERENCE);
    expect(inference).not.toBe(training);
    expect(fake.requests).toHaveLength(2);
    expect(fake.requests[1]?.refresh_token).toBe(stored.refreshToken);

    clock.advance(539);
    expect(await s.accessToken(TRAINING)).toBe(training);
    clock.advance(1);
    expect(await s.accessToken(TRAINING)).not.toBe(training);
    expect(fake.requests).toHaveLength(3);
  });

  it("serves another process's fresh token from the store without refreshing", async () => {
    const { fake, session } = await setup();
    const token = await session().accessToken(TRAINING);
    expect(await session().accessToken(TRAINING)).toBe(token);
    expect(fake.requests).toHaveLength(1);
  });

  it("lock contention: ten sessions sharing the file refresh exactly once", async () => {
    const { fake, session } = await setup();
    const tokens = await Promise.all(
      Array.from({ length: 10 }, () => session().accessToken(TRAINING)),
    );
    expect(new Set(tokens).size).toBe(1);
    expect(fake.requests).toHaveLength(1);
    expect(fake.revoked.size).toBe(0);
  });

  it("a refresh token another process spent within the reuse window gets the same answer", async () => {
    const { fake, endpoint, first } = await setup();
    const a = await endpoint.refresh(first.refresh_token as string, TRAINING);
    const b = await endpoint.refresh(first.refresh_token as string, TRAINING);
    expect(b).toEqual(a);
    expect(fake.revoked.size).toBe(0);
  });

  it("a token another process spent outside the reuse window revokes the login: LoginRequired, even after the retry", async () => {
    const { clock, fake, endpoint, first } = await setup();
    // Another process (no shared lock) spent the token 31 s ago and saved its rotation.
    const theirs = await endpoint.refresh(
      first.refresh_token as string,
      INFERENCE,
    );
    clock.advance(31);
    // The session read the old token before the other process saved.
    const store = fileStore(file);
    let loads = 0;
    const racing: LoginStore = {
      ...store,
      load: async () => {
        loads += 1;
        if (loads <= 2) {
          return { refreshToken: first.refresh_token as string, access: {} };
        }
        return { refreshToken: theirs.refreshToken as string, access: {} };
      },
    };
    const raced = createLoginSession({
      store: racing,
      endpoint,
      now: clock.now,
    });
    // The replay of the spent token is outside the window: the fake revokes
    // the family, as better-auth does; the retry with the stored token fails too.
    await expect(raced.accessToken(TRAINING)).rejects.toBeInstanceOf(
      LoginRequired,
    );
    expect(fake.revoked.size).toBe(1);
  });

  it("retries with a rotated token when the replay is refused but the family survives", async () => {
    const { clock, endpoint, first } = await setup();
    const theirs = await endpoint.refresh(
      first.refresh_token as string,
      INFERENCE,
    );
    let loads = 0;
    const store: LoginStore = {
      load: async () => {
        loads += 1;
        return loads <= 2
          ? { refreshToken: "gradr_unknown_xxxxxxxxxxxxxxxxxxxxxx", access: {} }
          : { refreshToken: theirs.refreshToken as string, access: {} };
      },
      save: async () => undefined,
      lock: (fn) => fn(),
    };
    const session = createLoginSession({ store, endpoint, now: clock.now });
    expect(await session.accessToken(TRAINING)).toMatch(/^grada_/);
  });

  it("a revoked or missing login is LoginRequired; endpoint outages are not", async () => {
    const { fake, session } = await setup();
    fake.state.down = 1;
    await expect(session().accessToken(TRAINING)).rejects.toMatchObject({
      transient: true,
    });
    expect(await session().accessToken(TRAINING)).toMatch(/^grada_/);

    await writeFile(
      file,
      JSON.stringify({
        refreshToken: "gradr_revoked_xxxxxxxxxxxxxxxxxxxx",
        access: {},
      }),
    );
    await expect(session().accessToken(INFERENCE)).rejects.toBeInstanceOf(
      LoginRequired,
    );
    await rm(file);
    await expect(session().accessToken(TRAINING)).rejects.toMatchObject({
      code: "login_required",
    });
  });

  it("keeps a rotated login in memory when the store fails to save it, and saves it with the next refresh", async () => {
    const { clock, fake, endpoint } = await setup();
    const store = fileStore(file);
    let failing = true;
    const flaky: LoginStore = {
      ...store,
      save: async (login) => {
        if (failing) throw new Error("disk full");
        await store.save(login);
      },
    };
    const s = createLoginSession({ store: flaky, endpoint, now: clock.now });
    expect(await s.accessToken(TRAINING)).toMatch(/^grada_/);
    failing = false;
    // The next refresh spends the rotated token kept in memory, not the spent one.
    await s.accessToken(INFERENCE);
    expect(fake.revoked.size).toBe(0);
    const saved = (await store.load()) as StoredLogin;
    expect(saved.access[INFERENCE]).toBeDefined();
    expect(fake.requests[1]?.refresh_token).not.toBe(
      fake.requests[0]?.refresh_token,
    );
  });

  it("forget marks the token refused: the next call refreshes instead of reusing it from the store", async () => {
    const { fake, session } = await setup();
    const s = session();
    const token = await s.accessToken(TRAINING);
    s.forget(TRAINING);
    const next = await s.accessToken(TRAINING);
    expect(next).not.toBe(token);
    expect(fake.requests).toHaveLength(2);
    s.forget("never-used");
  });
});

describe("the lock directory", () => {
  let dir: string;
  beforeEach(async () => {
    dir = await mkdtemp(
      path.join(process.env.TMPDIR ?? tmpdir(), "auth-lock-"),
    );
  });
  afterEach(async () => {
    await rm(dir, { recursive: true, force: true });
  });

  it("excludes concurrent holders and times out", async () => {
    const lock = configLockDir(path.join(dir, "config.json"));
    let inside = 0;
    let most = 0;
    await Promise.all(
      Array.from({ length: 12 }, () =>
        withLockDir(lock, async () => {
          inside += 1;
          most = Math.max(most, inside);
          await new Promise((r) => setTimeout(r, 3));
          inside -= 1;
        }),
      ),
    );
    expect(most).toBe(1);

    await withLockDir(lock, async () => {
      await expect(
        withLockDir(lock, async () => "never", { timeoutMs: 100 }),
      ).rejects.toThrow(/timed out/);
    });
  });

  it("takes over a stale lock, and a holder whose lock was taken never removes its successor's", async () => {
    const lock = configLockDir(path.join(dir, "config.json"));
    let releaseFirst!: () => void;
    const first = withLockDir(
      lock,
      () => new Promise<void>((resolve) => (releaseFirst = resolve)),
      { staleMs: 50 },
    );
    await new Promise((r) => setTimeout(r, 120));
    // The first holder is past staleMs: a second takes the lock over.
    let secondHolds!: () => void;
    const secondHolding = new Promise<void>((r) => (secondHolds = r));
    let releaseSecond!: () => void;
    const second = withLockDir(
      lock,
      () =>
        new Promise<void>((resolve) => {
          secondHolds();
          releaseSecond = resolve;
        }),
      { staleMs: 50 },
    );
    await secondHolding;
    releaseFirst();
    await first;
    // The first holder's release left the second's lock in place.
    await expect(stat(lock)).resolves.toBeDefined();
    releaseSecond();
    await second;
    await expect(stat(lock)).rejects.toThrow();
  });

  it("N waiters on a stale lock, released together: one holder at a time, every one gets it", async () => {
    const lock = configLockDir(path.join(dir, "config.json"));
    for (let round = 0; round < 10; round += 1) {
      // A lock left by a crashed holder of this host (its pid is gone).
      await mkdir(lock, { mode: 0o700 });
      await writeFile(`${lock}/owner`, `dead\n999999999\n${lockHost()}\n0\n`);
      let inside = 0;
      let most = 0;
      let done = 0;
      await Promise.all(
        Array.from({ length: 16 }, () =>
          withLockDir(lock, async () => {
            inside += 1;
            most = Math.max(most, inside);
            await new Promise((r) => setTimeout(r, 1));
            inside -= 1;
            done += 1;
          }),
        ),
      );
      expect(most).toBe(1);
      expect(done).toBe(16);
      await expect(stat(lock)).rejects.toThrow();
    }
  });

  it("takes a crashed holder's lock at once, and waits for a live one", async () => {
    const lock = configLockDir(path.join(dir, "config.json"));
    await mkdir(lock, { mode: 0o700 });
    await writeFile(`${lock}/owner`, `dead\n999999999\n${lockHost()}\n0\n`);
    const started = Date.now();
    await withLockDir(lock, async () => undefined);
    expect(Date.now() - started).toBeLessThan(1_000);

    // A live holder of another host: only age makes it stale.
    await mkdir(lock, { mode: 0o700 });
    await writeFile(`${lock}/owner`, `live\n1\nother-host\n0\n`);
    await expect(
      withLockDir(lock, async () => "never", { timeoutMs: 150 }),
    ).rejects.toThrow(/timed out/);
    expect(await withLockDir(lock, async () => "aged", { staleMs: 0 })).toBe(
      "aged",
    );
  });

  it("a paused taker never removes the lock another waiter took meanwhile", async () => {
    const lock = configLockDir(path.join(dir, "config.json"));
    // A crashed holder's lock: both A and B judge it stale.
    await mkdir(lock, { mode: 0o700 });
    await writeFile(`${lock}/owner`, `dead\n999999999\n${lockHost()}\n0\n`);
    let inside = 0;
    let most = 0;
    const enter = async (hold: Promise<void>) => {
      inside += 1;
      most = Math.max(most, inside);
      await hold;
      inside -= 1;
    };
    let resumeA!: () => void;
    let aPaused!: () => void;
    const aIsPaused = new Promise<void>((r) => (aPaused = r));
    let aEntered = false;
    // A pauses between its re-check and its move, holding `.break`.
    const a = withLockDir(
      lock,
      async () => {
        aEntered = true;
        await enter(Promise.resolve());
      },
      {
        beforeTakeoverMove: () =>
          new Promise<void>((resolve) => {
            aPaused();
            resumeA = resolve;
          }),
      },
    );
    await aIsPaused;
    // B ages A's `.break` out, takes the crashed lock over and holds it.
    let bHolds!: () => void;
    const bHolding = new Promise<void>((r) => (bHolds = r));
    let releaseB!: () => void;
    const b = withLockDir(
      lock,
      () =>
        enter(
          new Promise<void>((resolve) => {
            bHolds();
            releaseB = resolve;
          }),
        ),
      { staleMs: 100 },
    );
    await bHolding;
    const bOwner = await readFile(`${lock}/owner`, "utf8");
    // A wakes and moves "the stale lock": it is B's, so it goes back.
    resumeA();
    await new Promise((r) => setTimeout(r, 200));
    expect(aEntered).toBe(false);
    expect(await readFile(`${lock}/owner`, "utf8")).toBe(bOwner);
    releaseB();
    await Promise.all([a, b]);
    expect(aEntered).toBe(true);
    expect(most).toBe(1);
    await expect(stat(lock)).rejects.toThrow();
    expect(
      (await readdir(dir)).filter((f) => f.startsWith("config.json.lock")),
    ).toEqual([]);
  });

  it("leaves a live taker's .break alone and removes a crashed taker's at once", async () => {
    const lock = configLockDir(path.join(dir, "config.json"));
    await mkdir(lock, { mode: 0o700 });
    await writeFile(`${lock}/owner`, `dead\n999999999\n${lockHost()}\n0\n`);
    // A live taker (this process) holds .break: no takeover meanwhile.
    await mkdir(`${lock}.break`, { mode: 0o700 });
    await writeFile(
      `${lock}.break/owner`,
      `taker\n${process.pid}\n${lockHost()}\n0\n`,
    );
    await expect(
      withLockDir(lock, async () => "never", { timeoutMs: 300 }),
    ).rejects.toThrow(/timed out/);
    expect(await readFile(`${lock}.break/owner`, "utf8")).toContain("taker");
    // A crashed taker's .break: removed, then the lock is taken over.
    await writeFile(
      `${lock}.break/owner`,
      `taker\n999999999\n${lockHost()}\n0\n`,
    );
    const started = Date.now();
    expect(await withLockDir(lock, async () => "ok")).toBe("ok");
    expect(Date.now() - started).toBeLessThan(1_000);
    await expect(stat(`${lock}.break`)).rejects.toThrow();
  });

  it.runIf(process.platform === "linux")(
    "trusts a pid only in its own PID namespace (same host name, another namespace: age only)",
    async () => {
      expect(lockHost()).toMatch(/#pidns=\d+$/);
      const lock = configLockDir(path.join(dir, "config.json"));
      await mkdir(lock, { mode: 0o700 });
      await writeFile(
        `${lock}/owner`,
        `other-ns\n999999999\n${hostname()}#pidns=1\n0\n`,
      );
      await expect(
        withLockDir(lock, async () => "never", { timeoutMs: 200 }),
      ).rejects.toThrow(/timed out/);
      expect(await withLockDir(lock, async () => "aged", { staleMs: 0 })).toBe(
        "aged",
      );
    },
  );

  it("a holder's owner file is never overwritten by a writer whose directory was replaced", async () => {
    const lock = configLockDir(path.join(dir, "config.json"));
    await withLockDir(lock, async () => {
      const owner = await readFile(`${lock}/owner`, "utf8");
      await expect(
        writeFile(`${lock}/owner`, "late\n1\nh\n0\n", { flag: "wx" }),
      ).rejects.toThrow();
      expect(await readFile(`${lock}/owner`, "utf8")).toBe(owner);
    });
  });

  it("excludes separate processes", async () => {
    const out = path.join(dir, "dist");
    execFileSync(
      process.execPath,
      [
        path.resolve("node_modules/typescript/bin/tsc"),
        "-p",
        "tsconfig.build.json",
        "--outDir",
        out,
      ],
      { cwd: path.resolve(".") },
    );
    const lock = configLockDir(path.join(dir, "config.json"));
    const log = path.join(dir, "log");
    // They all start on a lock its crashed holder left.
    await mkdir(lock, { mode: 0o700 });
    await writeFile(`${lock}/owner`, `dead\n999999999\n${lockHost()}\n0\n`);
    const script = `
      import { appendFileSync } from "node:fs";
      import { withLockDir } from ${JSON.stringify(path.join(out, "index.js"))};
      for (let i = 0; i < 25; i += 1) {
        await withLockDir(${JSON.stringify(lock)}, async () => {
          appendFileSync(${JSON.stringify(log)}, "in\\n");
          await new Promise((r) => setTimeout(r, 1));
          appendFileSync(${JSON.stringify(log)}, "out\\n");
        });
      }
    `;
    await Promise.all(
      Array.from(
        { length: 6 },
        () =>
          new Promise<void>((resolve, reject) => {
            const child = spawn(
              process.execPath,
              ["--input-type=module", "-e", script],
              {
                stdio: "inherit",
              },
            );
            child.on("exit", (code) =>
              code === 0 ? resolve() : reject(new Error(`exit ${code}`)),
            );
          }),
      ),
    );
    const lines = (await readFile(log, "utf8")).trim().split("\n");
    expect(lines).toHaveLength(6 * 25 * 2);
    for (let i = 0; i < lines.length; i += 2) {
      expect([lines[i], lines[i + 1]]).toEqual(["in", "out"]);
    }
  }, 60_000);
});

describe("redaction of client objects", () => {
  it("never prints tokens with util.inspect, and still serializes for a store", async () => {
    const fake = fakeEndpoint(clockAt());
    const endpoint = createTokenEndpoint({
      url: "https://t",
      auth: publicClient("c"),
      fetch: fake.fetch,
    });
    const response = await endpoint.refresh(
      fake.login().refresh_token,
      TRAINING,
    );
    expect(inspect(response)).not.toContain("grada_");
    expect(inspect(response)).not.toContain("gradr_");
    expect(JSON.stringify(response)).toContain("grada_");
  });
});
