import { afterEach, describe, expect, it, vi } from "vitest";

import { RouterError } from "../src/index.js";
import { FakeServer, json, makeGrad, type Call } from "./helpers.js";

const MESSAGES = [
  { role: "system", content: "Be brief." },
  { role: "user", content: "I was charged twice." },
];
const WS = "0193a1b2-0000-7000-8000-000000000001";
const VERSION = "0193a1b2-0000-7000-8000-0000000000aa";
const GENERATION = "0193a1b2-0000-7000-8000-0000000000ff";
const CANDIDATES = ["openai/gpt-5-mini", "openai/gpt-5.5"];

const answer = (choice = "openai/gpt-5-mini", probs: Record<string, number> = { "openai/gpt-5-mini": 0.91, "openai/gpt-5.5": 0.97 }) =>
  json(
    {
      model: "acme/support-router/2026-12-03-1",
      answers: { model: { type: "choice", choice, confidence: probs[choice], probabilities: probs } },
      usage: { input_tokens: 31, cached_input_tokens: 0, output_tokens: 0 },
    },
    200,
    { "x-gradiated-generation-id": GENERATION, "x-request-id": "router-request", "server-timing": "systemone;dur=12.5" },
  );

const cloud = (server: FakeServer): FakeServer =>
  server
    .on("GET", "/v1/whoami", json({ workspace_id: WS, auth_kind: "api_key", deployment_mode: "cloud" }))
    .on("GET", "/api/v1/credentials/current", json({ workspace_id: WS, organization_slug: "acme" }))
    .on("GET", `/api/v1/workspaces/${WS}/models/support-router`, json({ id: "t", name: "support-router", production_version_id: VERSION }))
    .on(
      "GET",
      `/api/v1/workspaces/${WS}/models/support-router/versions/${VERSION}`,
      json({ id: VERSION, name: "2026-12-03-1", adapter: { format: "router_bundle", candidates: CANDIDATES, fallback_model: "openai/gpt-5.5" } }),
    )
    .on("POST", "/v1/systemone", () => answer());

const FALLBACK = { model: "openai/gpt-5.5", confidence: null, probabilities: {}, id: null, version: null, decisionId: null, routerVersion: null, fallback: true, fallbackReason: expect.any(String), usage: null, serverLatencyMs: null };

/** The router calls alone: a handle with candidates also reads the contract in the background to check them. */
const routerCalls = (server: FakeServer): Call[] => server.calls.filter((c) => c.url.pathname === "/v1/systemone");

afterEach(() => vi.restoreAllMocks());

describe("grad.router().select", () => {
  it("sends a SystemOne choice question and returns the decision", async () => {
    const server = cloud(new FakeServer());
    const { grad } = makeGrad(server);
    const pick = await grad.router("acme/support-router", { fallback: "openai/gpt-5.5", candidates: CANDIDATES }).select(MESSAGES);

    expect(pick).toEqual({
      model: "openai/gpt-5-mini",
      confidence: 0.91,
      probabilities: { "openai/gpt-5-mini": 0.91, "openai/gpt-5.5": 0.97 },
      id: GENERATION,
      version: "2026-12-03-1",
      decisionId: GENERATION,
      routerVersion: "acme/support-router/2026-12-03-1",
      fallback: false,
      fallbackReason: null, requestId: "router-request", usage: { inputTokens: 31, cachedInputTokens: 0, outputTokens: 0 }, serverLatencyMs: 12.5,
    });
    expect(routerCalls(server)).toHaveLength(1);
    const call = routerCalls(server)[0] as Call;
    expect(call.method).toBe("POST");
    expect(call.url.pathname).toBe("/v1/systemone");
    expect(call.headers.get("authorization")).toBe("Bearer grad_test_key");
    expect(JSON.parse(call.body!)).toEqual({
      model: "acme/support-router",
      state: MESSAGES,
      questions: { model: { type: "choice", criteria: CANDIDATES } },
    });
  });

  it("sends messages unmodified and restricts candidates per call", async () => {
    const server = cloud(new FakeServer()).on("POST", "/v1/systemone", () => answer("openai/gpt-5.5", { "openai/gpt-5.5": 0.97 }));
    const { grad } = makeGrad(server);
    const messages = [{ role: "user", content: [{ type: "text", text: "hi" }], name: "ann" }];
    const pick = await grad.router("acme/support-router", { fallback: "openai/gpt-5.5", candidates: CANDIDATES }).select(messages, { candidates: ["openai/gpt-5.5"] });
    expect(pick.model).toBe("openai/gpt-5.5");
    const body = JSON.parse(routerCalls(server)[0]!.body!);
    expect(body.state).toEqual(messages);
    expect(body.questions.model.criteria).toEqual(["openai/gpt-5.5"]);
  });

  it("reads the default candidates once from the production version", async () => {
    const server = cloud(new FakeServer());
    const { grad } = makeGrad(server);
    const router = grad.router("acme/support-router", { fallback: "openai/gpt-5.5" });
    await router.select(MESSAGES);
    await router.select(MESSAGES);
    const paths = server.calls.map((c) => c.url.pathname);
    expect(paths.filter((p) => p === "/v1/whoami")).toHaveLength(1);
    expect(paths.filter((p) => p === "/v1/systemone")).toHaveLength(2);
    expect(JSON.parse(server.calls.at(-1)!.body!).questions.model.criteria).toEqual(CANDIDATES);
    expect(await router.info()).toEqual({ name: "acme/support-router", versionId: VERSION, versionName: "2026-12-03-1", candidates: CANDIDATES, fallbackModel: "openai/gpt-5.5", fingerprint: expect.stringMatching(/^[0-9a-f]{64}$/) });
  });

  it("warns when the trained fallback differs", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const { grad } = makeGrad(cloud(new FakeServer()));
    await grad.router("acme/support-router", { fallback: "openai/gpt-5-mini" }).info();
    expect(warn.mock.calls[0]?.[0]).toContain("trained with fallback openai/gpt-5.5");
  });
});

describe("fail open", () => {
  const check = async (server: FakeServer, why: RegExp, candidates: string[] | null = CANDIDATES, timeoutMs?: number) => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    warn.mockClear();
    const { grad } = makeGrad(server);
    const router = grad.router("acme/support-router", { fallback: "openai/gpt-5.5", candidates: candidates ?? undefined, timeoutMs });
    const fallback = await router.select(MESSAGES);
    expect(fallback).toMatchObject(FALLBACK);
    expect(fallback.fallbackReason).toMatch(why);
    expect(warn.mock.calls[0]?.[0]).toMatch(why);
    await expect(router.select(MESSAGES, { strict: true })).rejects.toThrow(RouterError);
    await expect(router.select(MESSAGES, { strict: true })).rejects.toThrow(why);
  };

  it("falls back on gateway errors, busy runtimes and unknown candidates without retrying", async () => {
    const busy = new FakeServer().on("POST", "/v1/systemone", json({ error: { message: "busy" } }, 429));
    await check(busy, /HTTP 429: busy/);
    expect(routerCalls(busy)).toHaveLength(3);
    await check(new FakeServer().on("POST", "/v1/systemone", json({ error: { message: "no capacity" } }, 503)), /HTTP 503: no capacity/);
    await check(new FakeServer().on("POST", "/v1/systemone", json({ error: { message: "unknown candidate x" } }, 400)), /unknown candidate x/);
  });

  it("keeps gateway api_key_required responses eligible for fallback and metadata backoff", async () => {
    const denied = () => json({ code: "api_key_required", detail: "key rejected" }, 403);
    await check(new FakeServer().on("POST", "/v1/systemone", denied), /HTTP 403/);
    const metadata = new FakeServer().on("GET", "/v1/whoami", denied);
    await check(metadata, /HTTP 403/, null);
    expect(metadata.calls).toHaveLength(1);
  });

  it("retains normal fallback handling for an unrelated profile error", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const { grad } = makeGrad(new FakeServer(), { profile: "missing", configPath: "missing/config.json" });
    const router = grad.router("support-router", { fallback: "openai/gpt-5.5" });
    expect(await router.select(MESSAGES)).toMatchObject(FALLBACK);
    await expect(router.select(MESSAGES, { strict: true })).rejects.toThrow(RouterError);
  });

  it("applies fallback and strict mode when local credential resolution times out", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    vi.useFakeTimers();
    try {
      for (const strict of [false, true]) {
        const server = new FakeServer();
        const { grad } = makeGrad(server);
        const router = grad.router("support-router", { fallback: "openai/gpt-5.5" });
        const selection = router.select(MESSAGES, { strict });
        // Fire the preflight timer before the async profile lookup can complete.
        vi.advanceTimersByTime(5_000);
        if (strict) await expect(selection).rejects.toThrow(RouterError);
        else expect(await selection).toMatchObject({ ...FALLBACK, fallbackReason: "timed out" });
        expect(server.calls).toHaveLength(0);
      }
    } finally {
      vi.useRealTimers();
    }
  });

  it("falls back on timeouts and connection errors", async () => {
    const hang = new FakeServer().on("POST", "/v1/systemone", () => new Promise<Response>(() => undefined));
    await check(hang, /timed out/, CANDIDATES, 20);
    const down = new FakeServer().on("POST", "/v1/systemone", () => {
      throw new TypeError("fetch failed");
    });
    await check(down, /fetch failed/);
  });

  it("falls back on invalid answers", async () => {
    await check(new FakeServer().on("POST", "/v1/systemone", () => answer("openai/gpt-9", { "openai/gpt-9": 0.5 })), /not offered/);
    await check(new FakeServer().on("POST", "/v1/systemone", json({ answers: {} })), /missing/);
  });

  it("falls back off Cloud and when the router metadata cannot be read", async () => {
    await check(new FakeServer().on("GET", "/v1/whoami", json({ workspace_id: WS, deployment_mode: "self-hosted" })), /Gradiated Cloud only/, null);
    await check(new FakeServer(), /Gradiated Cloud only/);
    await check(new FakeServer().on("GET", "/v1/whoami", json({ error: { message: "boom" } }, 500)), /HTTP 500/, null);
  });

  it("throws on invalid arguments", async () => {
    const { grad } = makeGrad(cloud(new FakeServer()));
    expect(() => grad.router("acme/support-router", { fallback: "" })).toThrow(/fallback must be a model name/);
    const router = grad.router("acme/support-router", { fallback: "m" });
    await expect(router.select([])).rejects.toThrow(/non-empty/);
    await expect(router.select(MESSAGES, { candidates: ["a", "a"] })).rejects.toThrow(/distinct/);
  });
});

describe("router metadata refresh", () => {
  it("drops the cached candidates when the router rejects a request, and re-reads them", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const versions = [CANDIDATES, ["openai/gpt-5.5", "anthropic/claude-sonnet-5-5"]];
    let current = versions[0]!;
    let reads = 0;
    const server = cloud(new FakeServer())
      .on("GET", `/api/v1/workspaces/${WS}/models/support-router/versions/${VERSION}`, () => {
        const candidates = versions[Math.min(reads++, versions.length - 1)]!;
        return json({ id: VERSION, name: "v", adapter: { format: "router_bundle", candidates, fallback_model: "openai/gpt-5.5" } });
      })
      .on("POST", "/v1/systemone", (call) => {
        const sent = JSON.parse(call.body!).questions.model.criteria;
        return JSON.stringify(sent) === JSON.stringify(current)
          ? answer("openai/gpt-5.5", Object.fromEntries(sent.map((m: string) => [m, 0.9])))
          : json({ error: { message: "unknown candidate" } }, 400);
      });
    const { grad } = makeGrad(server);
    const router = grad.router("acme/support-router", { fallback: "openai/gpt-5.5" });
    expect((await router.select(MESSAGES)).fallback).toBe(false);
    current = versions[1]!;
    expect((await router.select(MESSAGES)).fallback).toBe(true);
    expect(warn).toHaveBeenCalled();
    expect((await router.select(MESSAGES)).fallback).toBe(false);
    expect(reads).toBe(2);
  });
});

describe("metadata under its own budget", () => {
  const delayed = (ms: number, reply: () => Response) => async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
    return reply();
  };
  const slowCloud = (ms: number) =>
    new FakeServer()
      .on("GET", "/v1/whoami", delayed(ms, () => json({ workspace_id: WS, deployment_mode: "cloud" })))
      .on("GET", "/api/v1/credentials/current", () => json({ workspace_id: WS, organization_slug: "acme" }))
      .on("GET", `/api/v1/workspaces/${WS}/models/support-router`, delayed(ms, () => json({ production_version_id: VERSION })))
      .on(
        "GET",
        `/api/v1/workspaces/${WS}/models/support-router/versions/${VERSION}`,
        delayed(ms, () => json({ id: VERSION, name: "2026-12-03-1", adapter: { format: "router_bundle", candidates: CANDIDATES, fallback_model: "openai/gpt-5.5" } })),
      )
      .on("POST", "/v1/systemone", () => answer());

  it("lets slow metadata finish in the background instead of failing every call", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const { grad } = makeGrad(slowCloud(110));
    const router = grad.router("acme/support-router", { fallback: "openai/gpt-5.5", timeoutMs: 300 });
    const picks = [];
    for (let i = 0; i < 4; i += 1) picks.push((await router.select(MESSAGES)).fallback);
    expect(picks[0]).toBe(true);
    expect(picks.at(-1)).toBe(false);
  });

  it("loads once for concurrent callers, each bounded by its own deadline", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const server = slowCloud(2_000);
    const { grad } = makeGrad(server);
    const router = grad.router("acme/support-router", { fallback: "openai/gpt-5.5", timeoutMs: 300 });
    const started = Date.now();
    const picks = await Promise.all([1, 2, 3, 4].map(() => router.select(MESSAGES)));
    expect(Date.now() - started).toBeLessThan(450);
    expect(picks.every((p) => p.fallback)).toBe(true);
    expect(server.calls.filter((c) => c.url.pathname === "/v1/whoami")).toHaveLength(1);
  });

  it("pins the version whose candidates are offered, and skips metadata when candidates are given", async () => {
    const server = cloud(new FakeServer());
    const { grad } = makeGrad(server);
    const pick = await grad.router("acme/support-router", { fallback: "openai/gpt-5.5" }).select(MESSAGES);
    expect(JSON.parse(server.calls.at(-1)!.body!).model).toBe("acme/support-router/2026-12-03-1");
    expect(pick.routerVersion).toBe("acme/support-router/2026-12-03-1");

    const direct = cloud(new FakeServer());
    await makeGrad(direct).grad.router("acme/support-router", { fallback: "openai/gpt-5.5", candidates: CANDIDATES }).select(MESSAGES);
    expect(routerCalls(direct)).toHaveLength(1);
    expect(JSON.parse(routerCalls(direct)[0]!.body!).model).toBe("acme/support-router");
  });
});

describe("call fallback", () => {
  it("falls back to a model the call allows", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const { grad } = makeGrad(new FakeServer().on("POST", "/v1/systemone", json({ error: { message: "down" } }, 503)));
    const router = grad.router("acme/support-router", { fallback: "openai/gpt-5.5", candidates: [...CANDIDATES, "anthropic/claude"] });
    expect((await router.select(MESSAGES, { candidates: ["anthropic/claude"] })).model).toBe("anthropic/claude");
    expect((await router.select(MESSAGES, { candidates: ["openai/gpt-5.5", "anthropic/claude"] })).model).toBe("openai/gpt-5.5");
    expect((await router.select(MESSAGES, { fallback: "anthropic/claude" })).model).toBe("anthropic/claude");
    await expect(router.select(MESSAGES, { candidates: ["anthropic/claude"], fallback: "openai/gpt-5.5" })).rejects.toThrow(/candidates/);
  });
});
