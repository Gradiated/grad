import { describe, expect, it } from "vitest";
import { adapters, extractMedia, Grad, imagePart, type SampleDelta } from "../src/index.js";

const TINY_PNG_B64 = Buffer.from(
  "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de" +
    "0000000c4944415408d763f8cfc000000301010018dd8db00000000049454e44ae426082",
  "hex",
).toString("base64");

const i32 = (vals: number[]) => ({
  dtype: "int32",
  b64: Buffer.from(new Int32Array(vals).buffer).toString("base64"),
});
const f32 = (vals: number[]) => ({
  dtype: "float32",
  b64: Buffer.from(new Float32Array(vals).buffer).toString("base64"),
});

describe("p11 Wave 1B TypeScript SDK: media, streaming, hot-swap weights", () => {
  it("uploads & gets media and extracts grad://media/ & input_audio.media_id", async () => {
    const mediaId = "med_" + "a".repeat(24);
    const wavId = "med_" + "b".repeat(24);
    const client = new Grad({
      apiKey: "test",
      baseURL: "http://127.0.0.1:9999",
      fetch: async (input, init) => {
        const url = new URL(typeof input === "string" ? input : input.toString());
        if (init?.method === "POST" && url.pathname === "/v1/media") {
          return new Response(
            JSON.stringify({
              id: mediaId,
              kind: "image",
              mime: "image/png",
              size_bytes: 67,
              sha256: "0".repeat(64),
              created_at: "2026-01-01T00:00:00Z",
            }),
            { status: 201, headers: { "content-type": "application/json" } },
          );
        }
        if (url.pathname === `/v1/media/${mediaId}`) {
          return new Response(
            JSON.stringify({
              id: mediaId,
              kind: "image",
              mime: "image/png",
              size_bytes: 67,
              sha256: "0".repeat(64),
              created_at: "2026-01-01T00:00:00Z",
            }),
            { status: 200, headers: { "content-type": "application/json" } },
          );
        }
        throw new Error(`Unexpected ${init?.method} ${url.pathname}`);
      },
    });

    const uploaded = await client.media.upload({ kind: "image", mime: "image/png", data: TINY_PNG_B64 });
    expect(uploaded.id).toBe(mediaId);
    const fetched = await client.media.get(mediaId);
    expect(fetched.id).toBe(mediaId);

    const extracted = extractMedia([
      {
        role: "user",
        content: [
          { type: "image_url", image_url: { url: `grad://media/${mediaId}` } },
          { type: "input_audio", input_audio: { media_id: wavId, format: "wav" } },
        ],
      },
    ]);
    expect(extracted).toEqual([
      { kind: "image", mime: "image/png", mediaId },
      { kind: "audio", mime: "audio/wav", mediaId: wavId },
    ]);
  });

  it("streams sample deltas via sampleStream and forwards hot-swap weights", async () => {
    const tid = "trn_streamtest";
    const opId = "op_streamtest";
    const bodies: Record<string, unknown>[] = [];
    const finalOp = {
      id: opId,
      seq: 1,
      type: "sample",
      status: "done",
      result: {
        type: "sample",
        results: [
          {
            prompt_tokens: i32([1, 2]),
            reset: false,
            samples: [
              {
                tokens: i32([10, 11]),
                logprobs: f32([-0.1, -0.2]),
                text: "Hello",
                finish_reason: "stop",
                message: { role: "assistant", content: "Hello" },
                parsed: true,
              },
            ],
          },
        ],
      },
      result_url: null,
      error: null,
      usage: { tokens: 4, cost_usd: 0.001 },
    };

    const client = new Grad({
      apiKey: "test",
      baseURL: "http://127.0.0.1:9999",
      fetch: async (input, init) => {
        const url = new URL(typeof input === "string" ? input : input.toString());
        if (init?.method === "POST" && url.pathname === "/v1/trainers") {
          return new Response(
            JSON.stringify({
              id: tid,
              name: "sampler",
              model: "test/tiny-qwen3",
              modalities: ["text"],
              mode: "sample",
              adapter: { kind: "lora", rank: 32, alpha: 32 },
              status: "ready",
              step: 0,
              next_seq: 1,
              pending_ops: 0,
              closing: false,
              max_snapshots: 4,
              snapshot_ttl_s: 600,
              sample_queue: { queued: 0, running: 0 },
              utilization: { train_s: 0, sample_s: 0, ready_s: 0 },
              usage: { tokens: 0, cost_usd: 0 },
              max_cost_usd: 5,
              reserved_cost_usd: 0,
              price_per_million_tokens: 1,
              calibrated_lrs: {},
              idle_timeout_s: 300,
              max_seq_len: 32768,
              tokenizer: null,
              template_revision: null,
              stop_token_ids: null,
              last_checkpoint: null,
              error: null,
              created_at: "2026-01-01T00:00:00Z",
              closed_at: null,
            }),
            { status: 202, headers: { "content-type": "application/json" } },
          );
        }
        if (init?.method === "POST" && url.pathname === `/v1/trainers/${tid}/sample`) {
          const body = JSON.parse(String(init.body)) as Record<string, unknown>;
          bodies.push(body);
          return new Response(
            JSON.stringify({ id: opId, seq: body.seq, type: "sample", status: "queued", result_url: null, error: null, usage: { tokens: 0, cost_usd: 0 } }),
            { status: 202, headers: { "content-type": "application/json" } },
          );
        }
        if (url.pathname === `/v1/trainers/${tid}/ops/${opId}/stream`) {
          const sse = [
            "id: 1",
            "event: delta",
            `data: ${JSON.stringify({ index: 0, delta_tokens: [10], delta_text: "Hel", delta_logprobs: [-0.1] })}`,
            "",
            "id: 2",
            "event: delta",
            `data: ${JSON.stringify({ index: 0, delta_tokens: [11], delta_text: "lo", delta_logprobs: [-0.2], done: true })}`,
            "",
            "event: done",
            `data: ${JSON.stringify(finalOp)}`,
            "",
            "",
          ].join("\n");
          return new Response(sse, { status: 200, headers: { "content-type": "text/event-stream" } });
        }
        if (url.pathname === `/v1/trainers/${tid}/ops`) {
          return new Response(JSON.stringify({ data: [finalOp] }), { status: 200, headers: { "content-type": "application/json" } });
        }
        throw new Error(`Unexpected ${init?.method} ${url.pathname}`);
      },
    });

    const sampler = await client.openSampler({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const stream = sampler.sampleStream([1, 2], { maxTokens: 8, weights: "checkpoint:ckpt_1" });
    const deltas: SampleDelta[] = [];
    for await (const d of stream) deltas.push(d);
    const out = await stream.result();
    expect(deltas.map((d) => d.text).join("")).toBe("Hello");
    expect(out.results[0]!.samples[0]!.text).toBe("Hello");
    expect(bodies[0]!.weights).toBe("checkpoint:ckpt_1");
    expect(bodies[0]!.stream).toBe(true);
  });

  it("forwards train_multimodal_projector on trainer create", async () => {
    let createdBody: Record<string, unknown> | undefined;
    const client = new Grad({
      apiKey: "test",
      baseURL: "http://127.0.0.1:9999",
      fetch: async (input, init) => {
        const url = new URL(typeof input === "string" ? input : input.toString());
        if (init?.method === "POST" && url.pathname === "/v1/trainers") {
          createdBody = JSON.parse(String(init.body)) as Record<string, unknown>;
          return new Response(
            JSON.stringify({
              id: "trn_proj1",
              name: "mm-proj",
              model: "qwen/qwen3.5-4b",
              modalities: ["text", "image"],
              mode: "train",
              adapter: { kind: "lora", rank: 16, alpha: 32, train_multimodal_projector: true },
              status: "ready",
              step: 0,
              next_seq: 1,
              pending_ops: 0,
              closing: false,
              max_snapshots: 4,
              snapshot_ttl_s: 600,
              sample_queue: { queued: 0, running: 0 },
              utilization: { train_s: 0, sample_s: 0, ready_s: 0 },
              usage: { tokens: 0, cost_usd: 0 },
              max_cost_usd: 5,
              reserved_cost_usd: 0,
              price_per_million_tokens: 1,
              calibrated_lrs: {},
              idle_timeout_s: 300,
              max_seq_len: 32768,
              tokenizer: null,
              template_revision: null,
              stop_token_ids: null,
              last_checkpoint: null,
              error: null,
              created_at: "2026-01-01T00:00:00Z",
              closed_at: null,
            }),
            { status: 202, headers: { "content-type": "application/json" } },
          );
        }
        throw new Error(`Unexpected ${init?.method} ${url.pathname}`);
      },
    });

    const trainer = await client.trainers.create({
      model: "qwen/qwen3.5-4b",
      maxCostUsd: 5,
      adapter: adapters.lora({ rank: 16, alpha: 32, trainMultimodalProjector: true }),
    });
    expect(createdBody?.adapter).toEqual({ kind: "lora", rank: 16, alpha: 32, train_multimodal_projector: true });
    expect(trainer.adapter.trainMultimodalProjector).toBe(true);
  });

  it("deduplicates Valkey stream IDs in sampleStream and supports grad://media/ in imagePart", async () => {
    const mediaId = "med_" + "c".repeat(24);
    expect(imagePart(`grad://media/${mediaId}`, undefined, "high")).toEqual({
      type: "image_url",
      image_url: { url: `grad://media/${mediaId}`, detail: "high" },
    });

    const tid = "trn_valkey_ts";
    const opId = "op_valkey_ts";
    const finalOp = {
      id: opId,
      seq: 1,
      type: "sample",
      status: "done",
      result: {
        type: "sample",
        results: [
          {
            prompt_tokens: i32([1]),
            reset: false,
            samples: [
              {
                tokens: i32([10, 11]),
                logprobs: f32([-0.1, -0.2]),
                text: "Hello",
                finish_reason: "stop",
                message: { role: "assistant", content: "Hello" },
                parsed: true,
              },
            ],
          },
        ],
      },
      result_url: null,
      error: null,
      usage: { tokens: 3, cost_usd: 0.001 },
    };

    const client = new Grad({
      apiKey: "test",
      baseURL: "http://127.0.0.1:9999",
      fetch: async (input, init) => {
        const url = new URL(typeof input === "string" ? input : input.toString());
        if (init?.method === "POST" && url.pathname === "/v1/trainers") {
          return new Response(
            JSON.stringify({
              id: tid,
              name: "sampler",
              model: "test/tiny-qwen3",
              modalities: ["text"],
              mode: "sample",
              adapter: { kind: "lora", rank: 32, alpha: 32 },
              status: "ready",
              step: 0,
              next_seq: 1,
              pending_ops: 0,
              closing: false,
              max_snapshots: 4,
              snapshot_ttl_s: 600,
              sample_queue: { queued: 0, running: 0 },
              utilization: { train_s: 0, sample_s: 0, ready_s: 0 },
              usage: { tokens: 0, cost_usd: 0 },
              max_cost_usd: 5,
              reserved_cost_usd: 0,
              price_per_million_tokens: 1,
              calibrated_lrs: {},
              idle_timeout_s: 300,
              max_seq_len: 32768,
              tokenizer: null,
              template_revision: null,
              stop_token_ids: null,
              last_checkpoint: null,
              error: null,
              created_at: "2026-01-01T00:00:00Z",
              closed_at: null,
            }),
            { status: 202, headers: { "content-type": "application/json" } },
          );
        }
        if (init?.method === "POST" && url.pathname === `/v1/trainers/${tid}/sample`) {
          return new Response(
            JSON.stringify({ id: opId, seq: 1, type: "sample", status: "queued", result_url: null, error: null, usage: { tokens: 0, cost_usd: 0 } }),
            { status: 202, headers: { "content-type": "application/json" } },
          );
        }
        if (url.pathname === `/v1/trainers/${tid}/ops/${opId}/stream`) {
          const sse = [
            "id: 1732971234567-0",
            "event: delta",
            `data: ${JSON.stringify({ index: 0, delta_tokens: [10], delta_text: "Hel", delta_logprobs: [-0.1] })}`,
            "",
            "id: 1732971234567-0",
            "event: delta",
            `data: ${JSON.stringify({ index: 0, delta_tokens: [10], delta_text: "Hel", delta_logprobs: [-0.1] })}`,
            "",
            "id: 1732971234567-1",
            "event: delta",
            `data: ${JSON.stringify({ index: 0, delta_tokens: [11], delta_text: "lo", delta_logprobs: [-0.2], done: true })}`,
            "",
            "event: done",
            `data: ${JSON.stringify(finalOp)}`,
            "",
            "",
          ].join("\n");
          return new Response(sse, { status: 200, headers: { "content-type": "text/event-stream" } });
        }
        if (url.pathname === `/v1/trainers/${tid}/ops`) {
          return new Response(JSON.stringify({ data: [finalOp] }), { status: 200, headers: { "content-type": "application/json" } });
        }
        throw new Error(`Unexpected ${init?.method} ${url.pathname}`);
      },
    });

    const sampler = await client.openSampler({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const stream = sampler.sampleStream([1], { maxTokens: 8 });
    const deltas: SampleDelta[] = [];
    for await (const d of stream) deltas.push(d);
    expect(deltas.map((d) => d.text)).toEqual(["Hel", "lo"]);
    expect((await stream.result()).results[0]!.samples[0]!.text).toBe("Hello");
  });

  it("mints scoped trainer/snapshot endpoints and decodes session trajectories", async () => {
    const tid = "trn_ep_ts";
    let tokenBody: Record<string, unknown> | undefined;
    const trajectories = [
      {
        rollout_id: "ep-1",
        session_id: "ep-1",
        messages: [
          { role: "user", content: "hi" },
          { role: "assistant", content: "hello" },
        ],
        segments: [
          {
            tokens: i32([1, 2, 10, 11]),
            weights: f32([0, 0, 1, 1]),
            sampling_logprobs: f32([0, 0, -0.25, -0.5]),
            turn_ids: i32([-1, -1, 0, 0]),
          },
        ],
        turns: 1,
        finish_reason: "done",
        policy: { trainer_id: tid, snapshot_seq: 1 },
        sampling: { temperature: 0.7 },
        usage: { prompt_tokens: 2, completion_tokens: 2, cost_usd: 0.001 },
        metrics: { resets: 0, compaction_resets: 0, template_resets: 0 },
      },
    ];

    const client = new Grad({
      apiKey: "test",
      baseURL: "http://127.0.0.1:9999",
      fetch: async (input, init) => {
        const url = new URL(typeof input === "string" ? input : input.toString());
        if (init?.method === "POST" && url.pathname === "/v1/trainers") {
          return new Response(
            JSON.stringify({
              id: tid,
              name: "ep",
              model: "test/tiny-qwen3",
              modalities: ["text"],
              mode: "train",
              adapter: { kind: "lora", rank: 32, alpha: 32 },
              status: "ready",
              step: 0,
              next_seq: 1,
              pending_ops: 0,
              closing: false,
              max_snapshots: 4,
              snapshot_ttl_s: 600,
              max_cost_usd: 5,
              reserved_cost_usd: 0,
              price_per_million_tokens: 1,
              idle_timeout_s: 300,
              max_seq_len: 32768,
            }),
            { status: 202, headers: { "content-type": "application/json" } },
          );
        }
        if (init?.method === "POST" && url.pathname === `/v1/trainers/${tid}/endpoint-tokens`) {
          tokenBody = JSON.parse(String(init.body)) as Record<string, unknown>;
          return new Response(
            JSON.stringify({
              token: "grad_ep_ts_token",
              expires_at: "2026-12-02T00:00:00Z",
              trainer_id: tid,
              snapshot_seq: (tokenBody.snapshot_seq as number | undefined) ?? null,
              openai_base_url: `/v1/trainers/${tid}/openai/v1`,
              anthropic_base_url: `/v1/trainers/${tid}/anthropic`,
            }),
            { status: 201, headers: { "content-type": "application/json" } },
          );
        }
        if (init?.method === "GET" && url.pathname === `/v1/trainers/${tid}/sessions/ep-1/trajectories`) {
          return new Response(JSON.stringify({ data: trajectories }), { status: 200, headers: { "content-type": "application/json" } });
        }
        if (init?.method === "DELETE" && url.pathname === `/v1/trainers/${tid}/sessions/ep-1`) {
          return new Response(JSON.stringify({ cleared: 1 }), { status: 200, headers: { "content-type": "application/json" } });
        }
        throw new Error(`Unexpected ${init?.method} ${url.pathname}`);
      },
    });

    const trainer = await client.trainers.create({ model: "test/tiny-qwen3", maxCostUsd: 5 });
    const ep = await trainer.endpoint({ ttlS: 900, thinking: "on", preserveThinking: true });
    expect(tokenBody).toEqual({ ttl_s: 900, thinking: "on", preserve_thinking: true });
    expect(ep.apiKey).toBe("grad_ep_ts_token");
    expect(ep.openaiBaseUrl).toBe(`http://127.0.0.1:9999/v1/trainers/${tid}/openai/v1`);
    expect(ep.anthropicBaseUrl).toBe(`http://127.0.0.1:9999/v1/trainers/${tid}/anthropic`);

    const decoded = await ep.trajectories("ep-1");
    expect(decoded).toHaveLength(1);
    expect(Array.from(decoded[0]!.segments[0]!.tokens)).toEqual([1, 2, 10, 11]);
    expect(Array.from(decoded[0]!.segments[0]!.weights)).toEqual([0, 0, 1, 1]);
    expect(Array.from(decoded[0]!.segments[0]!.turnIds)).toEqual([-1, -1, 0, 0]);
    expect(await ep.clearSessions("ep-1")).toBe(1);
  });
});
