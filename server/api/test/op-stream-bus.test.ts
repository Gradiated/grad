import { execFile } from "node:child_process";
import { randomBytes } from "node:crypto";
import { promisify } from "node:util";

import { Redis } from "ioredis";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { parseServerEnvironment } from "../src/environment.js";
import {
  createMemoryOpStreamBus,
  createOpStreamBus,
  createRedisOpStreamBus,
  isValidRedisStreamId,
  validateRedisUrl,
  type OpStreamBus,
  type StreamChunk,
} from "../src/services/op-stream-bus.js";
import { redactSecrets } from "../src/telemetry/log.js";
import { makeTestApp, type TestApp } from "./fixtures/app.js";
import { FakeWorker, type ClaimedJob } from "./fixtures/worker.js";

const exec = promisify(execFile);

const VALKEY_IMAGE =
  "valkey/valkey:8-alpine@sha256:9971099af41c36e887aabdfe22b80c0fe45df949163dfc9cb434febc57cfc3fc";

const chunk = (text: string, token: number, done?: boolean): StreamChunk => ({
  index: 0,
  delta_tokens: [token],
  delta_text: text,
  ...(done !== undefined ? { done } : {}),
});

const tensor = (values: number[], dtype: "int32" | "float32") => ({
  dtype,
  b64: Buffer.from(
    (dtype === "int32" ? new Int32Array(values) : new Float32Array(values))
      .buffer,
  ).toString("base64"),
});

const parseSse = (
  raw: string,
): Array<{ id?: string; event?: string; data: unknown }> => {
  const frames: Array<{ id?: string; event?: string; data: unknown }> = [];
  for (const block of raw.split("\n\n")) {
    const lines = block.split("\n").filter((l) => l && !l.startsWith(":"));
    if (lines.length === 0) continue;
    let id: string | undefined;
    let event: string | undefined;
    const dataLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith("id:")) id = line.slice(3).trim();
      else if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
    }
    if (dataLines.length > 0) {
      frames.push({
        ...(id !== undefined ? { id } : {}),
        ...(event !== undefined ? { event } : {}),
        data: JSON.parse(dataLines.join("\n")),
      });
    }
  }

  return frames;
};

const startThrowawayValkey = async (): Promise<{
  url: string;
  stop: () => Promise<void>;
}> => {
  const external = process.env.GRAD_TEST_REDIS_URL?.trim();
  if (external) {
    return { url: external, stop: async () => undefined };
  }
  const name = `grad-test-valkey-${process.pid}-${randomBytes(4).toString("hex")}`;
  await exec("docker", [
    "run",
    "-d",
    "--rm",
    "--name",
    name,
    "--memory=128m",
    "-p",
    "127.0.0.1:0:6379",
    VALKEY_IMAGE,
    "valkey-server",
    "--save",
    "",
    "--appendonly",
    "no",
    "--maxmemory",
    "64mb",
    "--maxmemory-policy",
    "allkeys-lru",
  ]);
  const stop = async () => {
    await exec("docker", ["rm", "-f", name]).catch(() => undefined);
  };
  try {
    const { stdout } = await exec("docker", ["port", name, "6379/tcp"]);
    const hostPort = stdout.trim().split("\n")[0]?.trim();
    if (!hostPort) throw new Error(`No port published for ${name}`);
    const url = `redis://${hostPort}`;
    const probe = new Redis(url, { maxRetriesPerRequest: 1 });
    probe.on("error", () => undefined);
    try {
      const deadline = Date.now() + 15_000;
      while (Date.now() < deadline) {
        try {
          if ((await probe.ping()) === "PONG") {
            return { url, stop };
          }
        } catch {
          await new Promise((r) => setTimeout(r, 150));
        }
      }
      throw new Error(`Valkey ${name} at ${url} did not answer PING`);
    } finally {
      probe.disconnect(false);
    }
  } catch (error) {
    await stop();
    throw error;
  }
};

describe("Redis URL validation & secret redaction", () => {
  it("validates redis:// and rediss:// URLs without leaking credentials", () => {
    expect(validateRedisUrl("redis://valkey:6379").hostname).toBe("valkey");
    expect(
      validateRedisUrl("rediss://default:s3cr3t@valkey.internal:6380/1")
        .protocol,
    ).toBe("rediss:");

    for (const bad of [
      "http://user:supersecret@valkey:6379",
      "not-a-url-supersecret",
      "redis://",
    ]) {
      expect(() => validateRedisUrl(bad)).toThrow(
        "REDIS_URL must be a valid redis:// or rediss:// URL.",
      );
      try {
        validateRedisUrl(bad);
      } catch (err) {
        expect(String(err)).not.toContain("supersecret");
      }
    }
  });

  it("scrubs redis:// and rediss:// credentials in redactSecrets", () => {
    expect(
      redactSecrets("connect ECONNREFUSED redis://user:topsecret@valkey:6379"),
    ).toBe("connect ECONNREFUSED redis://***@valkey:6379");
    expect(
      redactSecrets("failed rediss://:onlypass@cache.example.com:6379/0"),
    ).toBe("failed rediss://***@cache.example.com:6379/0");
  });

  it("accepts optional REDIS_URL and REDIS_CA_FILE in parseServerEnvironment", () => {
    const base = {
      DATABASE_URL: "postgres://grad:pw@127.0.0.1:5432/grad",
      S3_BUCKET: "grad",
      AUTH_MODE: "none",
    };
    const withoutRedis = parseServerEnvironment(base);
    expect(withoutRedis.REDIS_URL).toBeUndefined();
    expect(withoutRedis.REDIS_CA_FILE).toBeUndefined();

    const withRedis = parseServerEnvironment({
      ...base,
      REDIS_URL: "rediss://default:secret@valkey.internal:6379",
      REDIS_CA_FILE: "/etc/ssl/valkey-ca.pem",
    });
    expect(withRedis.REDIS_URL).toBe(
      "rediss://default:secret@valkey.internal:6379",
    );
    expect(withRedis.REDIS_CA_FILE).toBe("/etc/ssl/valkey-ca.pem");

    expect(() =>
      parseServerEnvironment({
        ...base,
        REDIS_URL: "http://secret@bad:6379",
      }),
    ).toThrow("REDIS_URL must be a valid redis:// or rediss:// URL.");
  });
});

describe("MemoryOpStreamBus", () => {
  it("supports ordered append, replay from 0-0 / Last-Event-ID, and async blocking wake-up", async () => {
    const bus = createMemoryOpStreamBus();
    try {
      const waitRead = bus.read("op_1", "0-0", 5_000);
      await new Promise((r) => setTimeout(r, 20));
      const ids = await bus.append("op_1", [chunk("Hel", 1), chunk("lo", 2)]);
      expect(ids).toEqual(["1", "2"]);

      const first = await waitRead;
      expect(first.map((e) => [e.id, e.chunk.delta_text])).toEqual([
        ["1", "Hel"],
        ["2", "lo"],
      ]);

      // Mid-stream replay with both raw seq and 0-<seq> cursors.
      const after1 = await bus.read("op_1", "1", 0);
      expect(after1.map((e) => e.id)).toEqual(["2"]);
      const after01 = await bus.read("op_1", "0-1", 0);
      expect(after01.map((e) => e.id)).toEqual(["2"]);

      // Timeout returns empty cleanly.
      const timedOut = await bus.read("op_1", "2", 30);
      expect(timedOut).toEqual([]);
    } finally {
      await bus.close();
    }
  });

  it("aborts blocked reads cleanly on AbortSignal and close()", async () => {
    const bus = createMemoryOpStreamBus();
    const ac = new AbortController();
    const p = bus.read("op_abort", "0-0", 10_000, ac.signal);
    setTimeout(() => ac.abort(), 20);
    const t0 = Date.now();
    expect(await p).toEqual([]);
    expect(Date.now() - t0).toBeLessThan(1_000);

    const p2 = bus.read("op_close", "0-0", 10_000);
    setTimeout(() => void bus.close(), 20);
    expect(await p2).toEqual([]);
    expect(await bus.append("op_close", [chunk("x", 1)])).toEqual([]);
  });

  it("enforces maxLen, maxOps, and TTL expiration", async () => {
    let clockMs = 1_000_000;
    const bus = createMemoryOpStreamBus({
      ttlSeconds: 5,
      maxLen: 3,
      maxOps: 2,
      now: () => clockMs,
    });
    try {
      await bus.append("op_a", [
        chunk("1", 1),
        chunk("2", 2),
        chunk("3", 3),
        chunk("4", 4),
        chunk("5", 5),
      ]);
      const bounded = await bus.read("op_a", "0-0", 0);
      expect(bounded.map((e) => e.chunk.delta_text)).toEqual(["3", "4", "5"]);

      // Evict oldest op when maxOps (2) is exceeded.
      await bus.append("op_b", [chunk("b", 10)]);
      await bus.append("op_c", [chunk("c", 11)]);
      expect(await bus.read("op_a", "0-0", 0)).toEqual([]);
      expect((await bus.read("op_b", "0-0", 0)).length).toBe(1);
      expect((await bus.read("op_c", "0-0", 0)).length).toBe(1);

      // Advance past TTL -> entries expire.
      clockMs += 6_000;
      expect(await bus.read("op_b", "0-0", 0)).toEqual([]);
      expect(await bus.read("op_c", "0-0", 0)).toEqual([]);
    } finally {
      await bus.close();
    }
  });
});

describe("RedisOpStreamBus (live Valkey 8)", () => {
  let valkeyUrl = "";
  let stopValkey: (() => Promise<void>) | null = null;
  let adminRedis: Redis;

  beforeAll(async () => {
    const started = await startThrowawayValkey();
    valkeyUrl = started.url;
    stopValkey = started.stop;
    adminRedis = new Redis(valkeyUrl, { maxRetriesPerRequest: 3 });
    adminRedis.on("error", () => undefined);
  });

  afterAll(async () => {
    if (adminRedis) adminRedis.disconnect(false);
    if (stopValkey) await stopValkey();
  });

  const clientCount = async (): Promise<number> => {
    const list = (await adminRedis.call("CLIENT", "LIST")) as string;

    return list
      .split("\n")
      .map((l) => l.trim())
      .filter(Boolean).length;
  };

  it("performs ordered XADD + XREAD BLOCK and Last-Event-ID mid-stream replay", async () => {
    const bus = createRedisOpStreamBus({ url: valkeyUrl });
    try {
      const opId = `op_live_${randomBytes(4).toString("hex")}`;
      const started = Date.now();
      const blocked = bus.read(opId, "0-0", 5_000);
      await new Promise((r) => setTimeout(r, 40));

      const ids1 = await bus.append(opId, [chunk("Hel", 10), chunk("lo", 11)]);
      expect(ids1.length).toBe(2);
      expect(ids1[0]).toMatch(/^\d+-\d+$/);
      expect(ids1[1]).toMatch(/^\d+-\d+$/);

      const firstBatch = await blocked;
      expect(Date.now() - started).toBeLessThan(2_000);
      // XREAD BLOCK wakes immediately on the first pipelined XADD; drain remaining entries.
      const collected = [...firstBatch];
      while (collected.length < 2) {
        const lastId = collected[collected.length - 1]?.id ?? "0-0";
        const more = await bus.read(opId, lastId, 1_000);
        collected.push(...more);
      }
      expect(collected.map((e) => [e.id, e.chunk.delta_text])).toEqual([
        [ids1[0], "Hel"],
        [ids1[1], "lo"],
      ]);

      // Append a third chunk and resume strictly after ids1[0].
      const ids2 = await bus.append(opId, [chunk("!", 12, true)]);
      const replayed = await bus.read(opId, ids1[0] as string, 0);
      expect(replayed.map((e) => [e.id, e.chunk.delta_text])).toEqual([
        [ids1[1], "lo"],
        [ids2[0], "!"],
      ]);

      // Blocking read with no new entries respects blockMs timeout cleanly.
      const empty = await bus.read(opId, ids2[0] as string, 60);
      expect(empty).toEqual([]);
    } finally {
      await bus.close();
    }
  });

  it("enforces TTL expiration and MAXLEN ~ bounding in Valkey", async () => {
    const bus = createRedisOpStreamBus({
      url: valkeyUrl,
      ttlSeconds: 1,
      maxLen: 20,
    });
    try {
      const ttlOp = `op_ttl_${randomBytes(4).toString("hex")}`;
      await bus.append(ttlOp, [chunk("ephemeral", 1)]);
      const ttl = await adminRedis.ttl(`grad:op-stream:${ttlOp}`);
      expect(ttl).toBeGreaterThanOrEqual(0);
      expect(ttl).toBeLessThanOrEqual(1);

      await new Promise((r) => setTimeout(r, 1_300));
      expect(await bus.read(ttlOp, "0-0", 0)).toEqual([]);

      // Append 300 chunks across batches; MAXLEN ~ 20 bounds stream well below 300.
      const capOp = `op_cap_${randomBytes(4).toString("hex")}`;
      const batch = Array.from({ length: 50 }, (_, i) => chunk(`t${i}`, i));
      for (let b = 0; b < 6; b += 1) {
        await bus.append(capOp, batch);
      }
      const xlen = await adminRedis.xlen(`grad:op-stream:${capOp}`);
      expect(xlen).toBeGreaterThan(0);
      expect(xlen).toBeLessThan(200);
    } finally {
      await bus.close();
    }
  });

  it("cleans up blocking connections on AbortSignal and close() with zero leaked connections", async () => {
    const baseline = await clientCount();
    const bus = createRedisOpStreamBus({ url: valkeyUrl });

    const controllers = Array.from({ length: 6 }, () => new AbortController());
    const reads = controllers.map((ac, i) =>
      bus.read(`op_abort_${i}`, "0-0", 10_000, ac.signal),
    );
    // Let blocking connections establish and enter XREAD BLOCK.
    await new Promise((r) => setTimeout(r, 100));

    const t0 = Date.now();
    for (const ac of controllers) ac.abort();
    const results = await Promise.all(reads);
    expect(Date.now() - t0).toBeLessThan(1_000);
    expect(results).toEqual([[], [], [], [], [], []]);

    // Close bus and verify Valkey client count returns to baseline (zero leaks!).
    await bus.close();
    let afterClose = await clientCount();
    for (let i = 0; i < 20 && afterClose > baseline; i += 1) {
      await new Promise((r) => setTimeout(r, 50));
      afterClose = await clientCount();
    }
    expect(afterClose).toBeLessThanOrEqual(baseline);
  });

  it("streams end-to-end POST /chunks -> GET /stream SSE with live Valkey and Last-Event-ID replay", async () => {
    const bus = createOpStreamBus({ redisUrl: valkeyUrl });
    const t: TestApp = await makeTestApp({ opStreamBus: bus });
    const worker = new FakeWorker(t);
    try {
      const tr = await t.json<{ id: string }>("/v1/trainers", {
        method: "POST",
        body: { model: "test/tiny-qwen3", max_cost_usd: 5 },
      });
      expect(tr.status).toBe(202);
      const claimed = await worker.claim({ kinds: ["trainer"] });
      expect(claimed?.kind).toBe("trainer");
      const job = claimed as ClaimedJob;
      const ready = await worker.call(`/v1/trainer-jobs/${job.id}/ready`, {
        ...worker.ref(job),
        tokenizer_repo: "test/tiny-qwen3",
        tokenizer_revision: "rev1",
        template_revision: "qwen3@3",
        stop_token_ids: [2],
      });
      expect(ready.status).toBe(204);

      // Submit streaming sample op and claim it on the worker.
      const sub = await t.json<{ id: string; seq: number }>(
        `/v1/trainers/${tr.body.id}/sample`,
        {
          method: "POST",
          body: {
            seq: 1,
            prompts: [{ tokens: tensor([1, 2], "int32") }],
            max_tokens: 8,
            stream: true,
          },
        },
      );
      expect(sub.status).toBe(202);
      const opId = sub.body.id;

      const next = await worker.call<{ op: { id: string } | null }>(
        `/v1/trainer-jobs/${job.id}/ops/next`,
        { ...worker.ref(job), after_seq: 0, wait_s: 0 },
      );
      expect(next.body.op?.id).toBe(opId);

      // Open SSE stream BEFORE posting chunks to verify live blocking delivery!
      const liveSsePromise = t
        .request(`/v1/trainers/${tr.body.id}/ops/${opId}/stream`)
        .then((res) => res.text());

      await new Promise((r) => setTimeout(r, 60));

      // Post chunks + duplicate start_seq (ignored) + second batch + completion.
      const p1 = await worker.call<{ accepted: number }>(
        `/v1/trainer-jobs/${job.id}/ops/${opId}/chunks`,
        {
          ...worker.ref(job),
          start_seq: 1,
          chunks: [
            { index: 0, delta_tokens: [10], delta_text: "Val" },
            { index: 0, delta_tokens: [11], delta_text: "key" },
          ],
        },
      );
      expect(p1.status).toBe(200);
      expect(p1.body.accepted).toBe(2);

      const pDup = await worker.call<{ accepted: number }>(
        `/v1/trainer-jobs/${job.id}/ops/${opId}/chunks`,
        {
          ...worker.ref(job),
          start_seq: 1,
          chunks: [{ index: 0, delta_tokens: [10], delta_text: "Val" }],
        },
      );
      expect(pDup.status).toBe(200);
      expect(pDup.body.accepted).toBe(0);

      const p2 = await worker.call<{ accepted: number }>(
        `/v1/trainer-jobs/${job.id}/ops/${opId}/chunks`,
        {
          ...worker.ref(job),
          start_seq: 3,
          chunks: [
            { index: 0, delta_tokens: [12], delta_text: "!", done: true },
          ],
        },
      );
      expect(p2.status).toBe(200);
      expect(p2.body.accepted).toBe(1);

      const doneRes = await worker.call(
        `/v1/trainer-jobs/${job.id}/ops/1/result`,
        {
          ...worker.ref(job),
          status: "done",
          step: 0,
          tokens: 5,
          compute_ms: 10,
          result: {
            results: [
              {
                prompt_tokens: tensor([1, 2], "int32"),
                reset: false,
                samples: [
                  {
                    tokens: tensor([10, 11, 12], "int32"),
                    logprobs: tensor([-0.1, -0.2, -0.05], "float32"),
                    text: "Valkey!",
                    finish_reason: "stop",
                    message: { role: "assistant", content: "Valkey!" },
                    parsed: true,
                  },
                ],
              },
            ],
          },
        },
      );
      expect(doneRes.status).toBe(200);

      const liveRaw = await liveSsePromise;
      const liveFrames = parseSse(liveRaw);
      expect(liveFrames.map((f) => f.event)).toEqual([
        "delta",
        "delta",
        "delta",
        "done",
      ]);
      expect(
        liveFrames
          .slice(0, 3)
          .map((f) => (f.data as { delta_text: string }).delta_text),
      ).toEqual(["Val", "key", "!"]);
      const firstRedisId = liveFrames[0]!.id!;
      expect(firstRedisId).toMatch(/^\d+-\d+$/);
      expect((liveFrames[3]!.data as { status: string }).status).toBe("done");

      // Reconnect using native Redis Stream ID in Last-Event-ID -> skips first delta.
      const replayByStreamId = parseSse(
        await (
          await t.request(`/v1/trainers/${tr.body.id}/ops/${opId}/stream`, {
            headers: { "last-event-id": firstRedisId },
          })
        ).text(),
      );
      expect(replayByStreamId.map((f) => f.event)).toEqual([
        "delta",
        "delta",
        "done",
      ]);
      expect(
        replayByStreamId
          .slice(0, 2)
          .map((f) => (f.data as { delta_text: string }).delta_text),
      ).toEqual(["key", "!"]);

      // Reconnect using integer Last-Event-ID ("2") -> skips first 2 deltas.
      const replayByInt = parseSse(
        await (
          await t.request(`/v1/trainers/${tr.body.id}/ops/${opId}/stream`, {
            headers: { "last-event-id": "2" },
          })
        ).text(),
      );
      expect(replayByInt.map((f) => f.event)).toEqual(["delta", "done"]);
      expect((replayByInt[0]!.data as { delta_text: string }).delta_text).toBe(
        "!",
      );

      // Tampered/overflowing uint64 Last-Event-ID safely resets to "0-0" instead of causing a Redis syntax error.
      const replayOverflow = parseSse(
        await (
          await t.request(`/v1/trainers/${tr.body.id}/ops/${opId}/stream`, {
            headers: { "last-event-id": "999999999999999999999999-0" },
          })
        ).text(),
      );
      expect(replayOverflow.map((f) => f.event)).toEqual([
        "delta",
        "delta",
        "delta",
        "done",
      ]);
    } finally {
      await t.close();
    }
  });
});

describe("OpStreamBus resilience & stream ID bounds", () => {
  it("validates Redis stream IDs within uint64 bounds", () => {
    expect(isValidRedisStreamId("0-0")).toBe(true);
    expect(isValidRedisStreamId("1732968000000-42")).toBe(true);
    expect(
      isValidRedisStreamId("18446744073709551615-18446744073709551615"),
    ).toBe(true);
    expect(isValidRedisStreamId("18446744073709551616-0")).toBe(false);
    expect(isValidRedisStreamId("0-18446744073709551616")).toBe(false);
    expect(isValidRedisStreamId("999999999999999999999999-0")).toBe(false);
    expect(isValidRedisStreamId("-1-0")).toBe(false);
    expect(isValidRedisStreamId("$")).toBe(false);
    expect(isValidRedisStreamId("1-2-3")).toBe(false);
    expect(isValidRedisStreamId("0-0\r\nFLUSHALL")).toBe(false);
  });

  it("survives transient stream bus read/append failures without losing done frames or chunk retries", async () => {
    const inner = createMemoryOpStreamBus();
    let failReads = 1;
    let failAppends = 1;
    const flakyBus: OpStreamBus = {
      append: async (opId, chunks) => {
        if (failAppends > 0) {
          failAppends -= 1;
          throw new Error("transient redis write disconnect");
        }

        return inner.append(opId, chunks);
      },
      read: async (opId, afterId, blockMs, signal) => {
        if (failReads > 0) {
          failReads -= 1;
          throw new Error("transient redis read disconnect");
        }

        return inner.read(opId, afterId, blockMs, signal);
      },
      close: () => inner.close(),
    };

    const t = await makeTestApp({ opStreamBus: flakyBus });
    const worker = new FakeWorker(t);
    try {
      const tr = await t.json<{ id: string }>("/v1/trainers", {
        method: "POST",
        body: { model: "test/tiny-qwen3", max_cost_usd: 5 },
      });
      const job = (await worker.claim({ kinds: ["trainer"] })) as ClaimedJob;
      await worker.call(`/v1/trainer-jobs/${job.id}/ready`, {
        ...worker.ref(job),
        tokenizer_repo: "test/tiny-qwen3",
        tokenizer_revision: "rev1",
        template_revision: "qwen3@3",
        stop_token_ids: [2],
      });
      const sub = await t.json<{ id: string }>(
        `/v1/trainers/${tr.body.id}/sample`,
        {
          method: "POST",
          body: {
            seq: 1,
            prompts: [{ tokens: tensor([1, 2], "int32") }],
            max_tokens: 4,
            stream: true,
          },
        },
      );
      const opId = sub.body.id;
      await worker.call(`/v1/trainer-jobs/${job.id}/ops/next`, {
        ...worker.ref(job),
        after_seq: 0,
        wait_s: 0,
      });

      // First chunk POST hits transient append error; retry with same start_seq must succeed (not be deduped).
      const failedPost = await worker.call(
        `/v1/trainer-jobs/${job.id}/ops/${opId}/chunks`,
        {
          ...worker.ref(job),
          start_seq: 1,
          chunks: [{ index: 0, delta_tokens: [10], delta_text: "ok" }],
        },
      );
      expect(failedPost.status).toBe(500);

      const retriedPost = await worker.call<{ accepted: number }>(
        `/v1/trainer-jobs/${job.id}/ops/${opId}/chunks`,
        {
          ...worker.ref(job),
          start_seq: 1,
          chunks: [
            { index: 0, delta_tokens: [10], delta_text: "ok", done: true },
          ],
        },
      );
      expect(retriedPost.status).toBe(200);
      expect(retriedPost.body.accepted).toBe(1);

      // Start SSE while op is running (first read fails transiently, then recovers).
      const ssePromise = t
        .request(`/v1/trainers/${tr.body.id}/ops/${opId}/stream`)
        .then((res) => res.text());

      await new Promise((r) => setTimeout(r, 80));
      await worker.call(`/v1/trainer-jobs/${job.id}/ops/1/result`, {
        ...worker.ref(job),
        status: "done",
        step: 0,
        tokens: 3,
        compute_ms: 5,
        result: {
          results: [
            {
              prompt_tokens: tensor([1, 2], "int32"),
              reset: false,
              samples: [
                {
                  tokens: tensor([10], "int32"),
                  logprobs: tensor([-0.1], "float32"),
                  text: "ok",
                  finish_reason: "stop",
                  message: { role: "assistant", content: "ok" },
                  parsed: true,
                },
              ],
            },
          ],
        },
      });

      const liveFrames = parseSse(await ssePromise);
      expect(liveFrames.map((f) => f.event)).toEqual(["delta", "done"]);
      expect((liveFrames[0]!.data as { delta_text: string }).delta_text).toBe(
        "ok",
      );

      // Even if Redis is completely down for an already-terminal op, SSE still emits done from Postgres.
      failReads = 1;
      const terminalFrames = parseSse(
        await (
          await t.request(`/v1/trainers/${tr.body.id}/ops/${opId}/stream`)
        ).text(),
      );
      expect(terminalFrames.map((f) => f.event)).toEqual(["done"]);
    } finally {
      await t.close();
    }
  });
});
