// A call past its deadline must not cost the next call a new connection. Prod 2026-12-04: from
// ~93 ms away, one router call past the 300 ms deadline made every later one time out, because
// aborting it closed the connection and a new TLS handshake doesn't fit in 300 ms.
import http from "node:http";
import type { AddressInfo, Socket } from "node:net";

import { afterEach, describe, expect, it, vi } from "vitest";

import { Grad, RouterError } from "../src/index.js";
import { Drains, MAX_DRAINING, DRAIN_GRACE_MS } from "../src/deployed.js";

const WS = "0193a1b2-0000-7000-8000-000000000001";
const VERSION = "0193a1b2-0000-7000-8000-0000000000aa";
const CANDIDATES = ["openai/gpt-5-mini", "openai/gpt-5.5"];
const MESSAGES = [{ role: "user", content: "I was charged twice." }];
const ANSWER = {
  model: "acme/support-router/2026-12-03-1",
  answers: { model: { type: "choice", choice: "openai/gpt-5-mini", confidence: 0.91, probabilities: { "openai/gpt-5-mini": 0.91, "openai/gpt-5.5": 0.97 } } },
};
const METADATA: Record<string, unknown> = {
  "/v1/whoami": { workspace_id: WS, auth_kind: "api_key", deployment_mode: "cloud", capabilities: {} },
  "/api/v1/credentials/current": { workspace_id: WS, organization_slug: "acme" },
  [`/api/v1/workspaces/${WS}/tasks/support-router`]: { id: "t", name: "support-router", production_version_id: VERSION },
  [`/api/v1/workspaces/${WS}/tasks/support-router/versions/${VERSION}`]: {
    id: VERSION,
    name: "2026-12-03-1",
    adapter: { format: "router_bundle", candidates: CANDIDATES, fallback_model: "openai/gpt-5.5" },
  },
};

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const servers: http.Server[] = [];

afterEach(() => {
  vi.restoreAllMocks();
  for (const s of servers.splice(0)) {
    s.closeAllConnections();
    s.close();
  }
});

/**
 * A keep-alive server for POSTs: the first answer on a new connection takes 400 ms (a far-away
 * TCP + TLS handshake), as does the `slow`-th POST overall; the rest answer at once. Metadata GETs
 * close their connection, so only POST connections stay pooled. `opened` counts POST connections.
 */
const serve = async (slow: number): Promise<{ url: string; opened: () => number }> => {
  const used = new WeakSet<Socket>();
  let opened = 0;
  let posts = 0;
  const server = http.createServer((req, res) => {
    req.resume();
    req.on("end", () => {
      const path = new URL(req.url ?? "/", "http://x").pathname;
      if (req.method === "GET") {
        const body = JSON.stringify(METADATA[path] ?? {});
        res.writeHead(METADATA[path] ? 200 : 404, { "content-type": "application/json", "content-length": Buffer.byteLength(body), connection: "close" });
        res.end(body);
        return;
      }
      const fresh = !used.has(req.socket);
      if (fresh) {
        used.add(req.socket);
        opened++;
      }
      posts++;
      const delay = fresh || posts === slow ? 400 : 0;
      setTimeout(() => {
        if (res.destroyed) return;
        const body = JSON.stringify(ANSWER);
        res.writeHead(200, { "content-type": "application/json", "content-length": Buffer.byteLength(body) });
        res.end(body);
      }, delay);
    });
  });
  server.keepAliveTimeout = 10_000;
  servers.push(server);
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  return { url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`, opened: () => opened };
};

const outcomes = async (call: () => Promise<unknown>): Promise<string[]> => {
  const out: string[] = [];
  for (let i = 0; i < 5; i++) {
    out.push(await call().then(() => "ok", () => "timeout"));
    await sleep(300); // Long enough for a call past its deadline to finish in the background.
  }
  return out;
};

describe("a call past its deadline keeps the connection warm", () => {
  it("router.select: a cold call warms the pool and a slow call doesn't cost the next one a handshake", async () => {
    const { url, opened } = await serve(3);
    const grad = new Grad({ baseURL: url, apiKey: "grad_test" });
    const router = grad.router("acme/support-router", { fallback: "openai/gpt-5.5", candidates: CANDIDATES });
    await router.info();
    // 1: cold (400 ms handshake) past 300 ms; 3: slow on the warm connection; the rest reuse it.
    expect(await outcomes(() => router.select(MESSAGES, { strict: true, timeoutMs: 300 }))).toEqual(["timeout", "ok", "timeout", "ok", "ok"]);
    expect(opened()).toBe(1);
  });

  it("router.select fails open without a new connection after a slow call", async () => {
    const { url, opened } = await serve(3);
    const grad = new Grad({ baseURL: url, apiKey: "grad_test" });
    vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const router = grad.router("acme/support-router", { fallback: "openai/gpt-5.5", candidates: CANDIDATES });
    await router.info();
    const picks: boolean[] = [];
    for (let i = 0; i < 5; i++) {
      picks.push((await router.select(MESSAGES, { timeoutMs: 300 })).fallback);
      await sleep(300);
    }
    expect(picks).toEqual([true, false, true, false, false]);
    expect(opened()).toBe(1);
  });

  it("deployed-model posts (decide) share the fix", async () => {
    const { url, opened } = await serve(3);
    const grad = new Grad({ baseURL: url, apiKey: "grad_test" });
    const model = grad.model("acme/support-router") as unknown as { post(path: string, body: unknown, deadline: number): Promise<unknown> };
    expect(await outcomes(() => model.post("/v1/systemone", {}, Date.now() + 300))).toEqual(["timeout", "ok", "timeout", "ok", "ok"]);
    expect(opened()).toBe(1);
  });

  it("only a few requests per handle run past their deadline", async () => {
    const drains = new Drains();
    const timeouts: number[] = [];
    const never = (timeoutMs: number) => {
      timeouts.push(timeoutMs);
      return new Promise<never>(() => undefined);
    };
    vi.useFakeTimers({ toFake: ["Date"] });
    const deadline = Date.now() + 100;
    for (let i = 0; i < MAX_DRAINING + 2; i++) void drains.run(deadline, never);
    vi.useRealTimers();
    expect(timeouts).toEqual([...Array(MAX_DRAINING).fill(100 + DRAIN_GRACE_MS), 100, 100]);
    expect(drains.draining).toBe(MAX_DRAINING);
    // A settled request frees its place, rejected or not.
    const drained = new Drains();
    await drained.run(Date.now() + 100, () => Promise.reject(new RouterError("x"))).catch(() => undefined);
    await drained.run(Date.now() + 100, () => Promise.resolve(1));
    expect(drained.draining).toBe(0);
  });
});

/**
 * A keep-alive server whose `dies`-th POST on its first connection gets no answer: the socket is
 * destroyed, as when a server closes an idle connection just as the client reuses it.
 * `opened` counts POST connections.
 */
const serveDying = async (dies: number): Promise<{ url: string; opened: () => number }> => {
  const counts = new Map<Socket, { id: number; n: number }>();
  let opened = 0;
  const server = http.createServer((req, res) => {
    req.resume();
    req.on("end", () => {
      const path = new URL(req.url ?? "/", "http://x").pathname;
      if (req.method === "GET") {
        const body = JSON.stringify(METADATA[path] ?? {});
        res.writeHead(METADATA[path] ? 200 : 404, { "content-type": "application/json", "content-length": Buffer.byteLength(body), connection: "close" });
        res.end(body);
        return;
      }
      if (!counts.has(req.socket)) counts.set(req.socket, { id: opened++, n: 0 });
      const conn = counts.get(req.socket)!;
      if (conn.id === 0 && ++conn.n === dies) {
        req.socket.destroy();
        return;
      }
      const body = JSON.stringify(ANSWER);
      res.writeHead(200, { "content-type": "application/json", "content-length": Buffer.byteLength(body) });
      res.end(body);
    });
  });
  server.keepAliveTimeout = 10_000;
  servers.push(server);
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  return { url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`, opened: () => opened };
};

describe("a request on a connection that died is sent again", () => {
  it("router.select succeeds on a second connection instead of falling back", async () => {
    const { url, opened } = await serveDying(2);
    const grad = new Grad({ baseURL: url, apiKey: "grad_test" });
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const router = grad.router("acme/support-router", { fallback: "openai/gpt-5.5", candidates: CANDIDATES });
    await router.info();
    const picks: boolean[] = [];
    for (let i = 0; i < 3; i++) {
      picks.push((await router.select(MESSAGES)).fallback);
      await sleep(50);
    }
    expect(picks).toEqual([false, false, false]);
    expect(opened()).toBe(2);
    expect(warn).not.toHaveBeenCalled();
  });

  it("deployed-model posts (decide) share the retry", async () => {
    const { url, opened } = await serveDying(2);
    const grad = new Grad({ baseURL: url, apiKey: "grad_test" });
    const model = grad.model("acme/support-router") as unknown as { post(path: string, body: unknown, deadline: number): Promise<unknown> };
    const ok: boolean[] = [];
    for (let i = 0; i < 3; i++) {
      ok.push(await model.post("/v1/systemone", {}, Date.now() + 3_000).then(() => true, () => false));
      await sleep(50);
    }
    expect(ok).toEqual([true, true, true]);
    expect(opened()).toBe(2);
  });

  it("isn't sent again when the server refuses the connection", async () => {
    const server = http.createServer();
    await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
    const port = (server.address() as AddressInfo).port;
    await new Promise<void>((r) => server.close(() => r()));
    let posts = 0;
    const counting: typeof fetch = (input, init) => {
      if (init?.method === "POST") posts++;
      return fetch(input, init);
    };
    const grad = new Grad({ baseURL: `http://127.0.0.1:${port}`, apiKey: "grad_test", fetch: counting });
    const router = grad.router("acme/support-router", { fallback: "openai/gpt-5.5", candidates: CANDIDATES });
    await expect(router.select(MESSAGES, { strict: true, timeoutMs: 1_000 })).rejects.toThrow(RouterError);
    expect(posts).toBe(1);
  });
});
