import { generateKeyPairSync, sign, type KeyObject } from "node:crypto";

import { describe, expect, it } from "vitest";

import {
  AuthError,
  createJwksCache,
  createVerifier,
  parseJwks,
  staticJwks,
  type Jwks,
} from "../src/index.js";

const ISSUER = "https://api.gradiated.com";
const AUD = "https://api.gradiated.com";
const USER = "0198ae5a-2529-7c1a-801b-dc9d5f876a95";
const WS = "0198ae5a-2529-7c1a-801b-dc9d5f876a94";

const key = (kid: string) => {
  const pair = generateKeyPairSync("ec", { namedCurve: "P-256" });
  return {
    kid,
    privateKey: pair.privateKey,
    jwk: {
      ...pair.publicKey.export({ format: "jwk" }),
      kid,
      alg: "ES256",
      use: "sig",
    },
  };
};

const b64 = (v: unknown) =>
  Buffer.from(JSON.stringify(v)).toString("base64url");

const token = (k: { kid: string; privateKey: KeyObject }, nowS: number) => {
  const input = `${b64({ alg: "ES256", typ: "at+jwt", kid: k.kid })}.${b64({
    iss: ISSUER,
    aud: AUD,
    sub: USER,
    ws: WS,
    org: WS,
    client_id: "grad-cli",
    iat: nowS,
    exp: nowS + 600,
  })}`;
  const sig = sign("sha256", Buffer.from(input), {
    key: k.privateKey,
    dsaEncoding: "ieee-p1363",
  });
  return `grada_${input}.${sig.toString("base64url")}`;
};

/** A key set served by a function: count fetches, fail on demand, hold a fetch open. */
const served = () => {
  const state = {
    keys: [] as object[],
    fetches: 0,
    failing: false,
    hold: null as Promise<void> | null,
  };
  const source = async (): Promise<Jwks> => {
    state.fetches += 1;
    if (state.hold) await state.hold;
    if (state.failing) throw new Error("down");
    return { keys: state.keys as Jwks["keys"] };
  };
  return { state, source };
};

const clock = () => {
  let ms = 1_764_849_060_000;
  return { now: () => ms, advance: (s: number) => (ms += s * 1000) };
};

describe("the JWKS cache", () => {
  it("fetches once on first use and keeps only P-256 public signing keys", async () => {
    const a = key("a");
    const rsa = generateKeyPairSync("rsa", { modulusLength: 2048 });
    const ed = generateKeyPairSync("ed25519");
    const parsed = parseJwks({
      keys: [
        a.jwk,
        { ...rsa.publicKey.export({ format: "jwk" }), kid: "rsa" },
        { ...ed.publicKey.export({ format: "jwk" }), kid: "ed" },
        { ...a.jwk, kid: "enc", use: "enc" },
        { ...a.jwk, kid: "es384", alg: "ES384" },
        { ...a.privateKey.export({ format: "jwk" }), kid: "private" },
        { ...a.jwk, kid: 7 },
        null as never,
      ],
    });
    expect([...parsed.keys()]).toEqual(["a"]);

    const { state, source } = served();
    state.keys = [a.jwk];
    const c = clock();
    const cache = createJwksCache({ source, now: c.now });
    expect(await cache.keyFor("a")).not.toBeNull();
    expect(await cache.keyFor("a")).not.toBeNull();
    expect(state.fetches).toBe(1);
  });

  it("answers keys_unavailable while no set was ever fetched, fetching at most every 30 s, then recovers", async () => {
    const { state, source } = served();
    state.failing = true;
    const c = clock();
    const cache = createJwksCache({ source, now: c.now });
    for (let i = 0; i < 20; i += 1) {
      await expect(cache.keyFor("a")).rejects.toMatchObject({
        code: "keys_unavailable",
      });
    }
    expect(state.fetches).toBe(1);
    state.failing = false;
    state.keys = [key("a").jwk];
    await expect(cache.keyFor("a")).rejects.toMatchObject({
      code: "keys_unavailable",
    });
    c.advance(30);
    expect(await cache.keyFor("a")).not.toBeNull();
    expect(state.fetches).toBe(2);
    expect(await cache.prefetch()).toBe(true);
  });

  it("keeps the last good set when a fetch answers an empty set, no usable key or a duplicate kid", async () => {
    const a = key("a");
    const { state, source } = served();
    state.keys = [a.jwk];
    const c = clock();
    const cache = createJwksCache({ source, now: c.now });
    await cache.prefetch();
    for (const bad of [
      [],
      [{ kty: "RSA", kid: "r" }],
      [a.jwk, { ...key("b").jwk, kid: "a" }],
    ]) {
      state.keys = bad;
      expect(await cache.prefetch()).toBe(false);
      expect(await cache.keyFor("a")).not.toBeNull();
    }
  });

  it("refuses a JWKS response over 256 KiB, declared or streamed", async () => {
    const a = key("a");
    const big = JSON.stringify({ keys: [a.jwk], pad: "x".repeat(300_000) });
    const declared = createJwksCache({
      url: "https://api.gradiated.com/api/auth/jwks",
      fetch: async () =>
        new Response(big, {
          headers: { "Content-Length": String(big.length) },
        }),
    });
    await expect(declared.keyFor("a")).rejects.toMatchObject({
      code: "keys_unavailable",
    });
    const streamed = createJwksCache({
      url: "https://api.gradiated.com/api/auth/jwks",
      fetch: async () =>
        new Response(
          new ReadableStream({
            start(controller) {
              controller.enqueue(new TextEncoder().encode(big));
              controller.close();
            },
          }),
        ),
    });
    await expect(streamed.keyFor("a")).rejects.toMatchObject({
      code: "keys_unavailable",
    });
    const garbage = createJwksCache({
      url: "https://api.gradiated.com/api/auth/jwks",
      fetch: async () => new Response("not json"),
    });
    await expect(garbage.keyFor("a")).rejects.toMatchObject({
      code: "keys_unavailable",
    });
  });

  it("refreshes every 10 minutes in the background, every 30 s after a failure, keeping the last good set", async () => {
    const a = key("a");
    const { state, source } = served();
    state.keys = [a.jwk];
    const c = clock();
    const cache = createJwksCache({ source, now: c.now });
    await cache.prefetch();
    expect(state.fetches).toBe(1);

    c.advance(599);
    await cache.keyFor("a");
    expect(state.fetches).toBe(1);
    c.advance(1);
    // Due: answered from the cached set while the refresh is held open.
    let release!: () => void;
    state.hold = new Promise((r) => (release = r));
    state.failing = true;
    expect(await cache.keyFor("a")).not.toBeNull();
    expect(state.fetches).toBe(2);
    release();
    state.hold = null;
    await new Promise((r) => setTimeout(r, 0));

    // The failure keeps the set, and the next try is 30 s later.
    expect(await cache.keyFor("a")).not.toBeNull();
    expect(state.fetches).toBe(2);
    c.advance(30);
    await cache.keyFor("a");
    await new Promise((r) => setTimeout(r, 0));
    expect(state.fetches).toBe(3);
  });

  it("refetches for an unknown kid at most every 30 s, one fetch for concurrent callers; a rotated-in key verifies", async () => {
    const a = key("a");
    const b = key("b");
    const { state, source } = served();
    state.keys = [a.jwk];
    const c = clock();
    const cache = createJwksCache({ source, now: c.now });
    await cache.prefetch();

    state.keys = [a.jwk, b.jwk];
    const found = await Promise.all([
      cache.keyFor("b"),
      cache.keyFor("b"),
      cache.keyFor("b"),
    ]);
    expect(found.every((k) => k !== null)).toBe(true);
    expect(state.fetches).toBe(2);

    // A burst of unknown kids: one refetch per 30 s.
    expect(await cache.keyFor("nope")).toBeNull();
    expect(state.fetches).toBe(2);
    c.advance(30);
    expect(await cache.keyFor("nope")).toBeNull();
    expect(state.fetches).toBe(3);
    expect(await cache.keyFor("nope")).toBeNull();
    expect(state.fetches).toBe(3);

    const verifier = createVerifier({
      issuer: ISSUER,
      audience: AUD,
      jwks: cache,
      now: c.now,
    });
    expect(await verifier.verify(token(b, c.now() / 1000))).toMatchObject({
      sub: USER,
    });
  });

  it("answers keys_unavailable when the refetch for an unknown kid fails", async () => {
    const a = key("a");
    const { state, source } = served();
    state.keys = [a.jwk];
    const c = clock();
    const cache = createJwksCache({ source, now: c.now });
    await cache.prefetch();
    state.failing = true;
    const verifier = createVerifier({
      issuer: ISSUER,
      audience: AUD,
      jwks: cache,
      now: c.now,
    });
    const error = await verifier
      .verify(token(key("b"), c.now() / 1000))
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(AuthError);
    expect(error).toMatchObject({ code: "keys_unavailable" });
    // Known keys still verify from the last good set.
    expect(await verifier.verify(token(a, c.now() / 1000))).toMatchObject({
      kind: "user",
    });
  });

  it("fetches a URL with fetch, without following redirects", async () => {
    const a = key("a");
    const calls: Array<{ url: string; init: RequestInit | undefined }> = [];
    const cache = createJwksCache({
      url: "https://api.gradiated.com/api/auth/jwks",
      fetch: async (url, init) => {
        calls.push({ url: String(url), init });
        return Response.json({ keys: [a.jwk] });
      },
    });
    expect(await cache.keyFor("a")).not.toBeNull();
    expect(calls[0]?.url).toBe("https://api.gradiated.com/api/auth/jwks");
    expect(calls[0]?.init?.redirect).toBe("error");

    const down = createJwksCache({
      url: "https://api.gradiated.com/api/auth/jwks",
      fetch: async () => new Response("no", { status: 502 }),
    });
    await expect(down.keyFor("a")).rejects.toMatchObject({
      code: "keys_unavailable",
    });
    await expect(createJwksCache({}).keyFor("a")).rejects.toMatchObject({
      code: "keys_unavailable",
    });
  });

  it("builds its own cache from a JWKS URL", async () => {
    const a = key("a");
    const c = clock();
    const original = globalThis.fetch;
    globalThis.fetch = (async () =>
      Response.json({ keys: [a.jwk] })) as typeof fetch;
    try {
      const verifier = createVerifier({
        issuer: ISSUER,
        audience: AUD,
        jwks: "https://api.gradiated.com/api/auth/jwks",
        now: c.now,
      });
      expect(await verifier.verify(token(a, c.now() / 1000))).toMatchObject({
        ws: WS,
      });
    } finally {
      globalThis.fetch = original;
    }
  });
});

describe("the default clock", () => {
  it("is read late: a clock faked after the verifier was built applies", async () => {
    const { readFileSync } = await import("node:fs");
    const { vi } = await import("vitest");
    const read = (file: string) =>
      JSON.parse(
        readFileSync(
          new URL(`../vectors/auth/${file}`, import.meta.url),
          "utf8",
        ),
      );
    const tokens = read("tokens.json");
    const valid = tokens.cases.find(
      (c: { expect: { valid: boolean } }) => c.expect.valid,
    );
    const verifier = createVerifier({
      issuer: tokens.issuer,
      audience: tokens.audiences[valid.audience],
      jwks: staticJwks(read("jwks.json").trusted),
    });
    vi.useFakeTimers({ now: valid.now * 1000 });
    try {
      await expect(verifier.verify(valid.token)).resolves.toMatchObject({
        exp: valid.expect.principal.exp,
      });
    } finally {
      vi.useRealTimers();
    }
  });
});
