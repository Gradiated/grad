import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { createModelCatalog } from "../src/catalog.js";
import {
  decodeFloat32Tensor,
  decodeInt32Tensor,
  encodeFloat32Tensor,
  encodeInt32Tensor,
  sanitizeEndpointError,
} from "../src/services/trainer-endpoint.js";
import {
  parseCompletionText,
  StreamTagParser,
} from "../src/services/trainer-endpoint-parser.js";
import { makeTestApp, TINY_MODELS_JSON, type TestApp } from "./fixtures/app.js";
import { FakeWorker, type ClaimedJob } from "./fixtures/worker.js";

type TrainerJob = ClaimedJob & { trainer: { id: string } };

const parseSseData = (raw: string): Array<{ event?: string; data: string }> => {
  const out: Array<{ event?: string; data: string }> = [];
  for (const block of raw.split("\n\n")) {
    const lines = block.split("\n").filter((l) => l && !l.startsWith(":"));
    if (lines.length === 0) continue;
    let event: string | undefined;
    const dataLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
    }
    if (dataLines.length > 0) {
      out.push({
        ...(event !== undefined ? { event } : {}),
        data: dataLines.join("\n"),
      });
    }
  }

  return out;
};

const CATALOG_EXTRA = JSON.stringify([
  ...JSON.parse(TINY_MODELS_JSON),
  {
    id: "test/qwen35",
    hf_repo: null,
    family: "llm",
    adapters: ["lora"],
    default_for: [],
    price_per_million_tokens_usd: 1,
    max_context_tokens: 32768,
    template_revision: "qwen3.5@1",
    modalities: ["text", "image"],
    calibrated_lrs: { sft: 1e-3 },
  },
]);

describe("Server-side OpenAI + Anthropic trainer endpoint", () => {
  let t: TestApp;
  let worker: FakeWorker;

  beforeEach(async () => {
    t = await makeTestApp({
      catalog: createModelCatalog(CATALOG_EXTRA),
      settings: { maxAttempts: 3, trainerEndpointMaxConcurrency: 2 },
    });
    worker = new FakeWorker(t);
  });

  afterEach(async () => {
    await t.close();
  });

  const startTrainer = async (model = "test/tiny-qwen3") => {
    const res = await t.json<{ id: string; template_revision: string | null }>(
      "/v1/trainers",
      {
        method: "POST",
        body: { model, max_cost_usd: 5 },
      },
    );
    expect(res.status, JSON.stringify(res.body)).toBe(202);
    const job = (await worker.claim({ kinds: ["trainer"] })) as TrainerJob;
    await worker.call(`/v1/trainer-jobs/${job.id}/ready`, {
      ...worker.ref(job),
      tokenizer_repo: null,
      tokenizer_revision: null,
      template_revision: res.body.template_revision ?? "qwen3@3",
      stop_token_ids: [151645],
    });

    return { trainerId: res.body.id, job };
  };

  const createLiveSnapshot = async (
    trainerId: string,
    job: TrainerJob,
    seq = 1,
  ) => {
    const snap = await t.json<{ seq: number }>(
      `/v1/trainers/${trainerId}/snapshot`,
      { method: "POST", body: { seq } },
    );
    expect(snap.status).toBe(202);
    await worker.call(`/v1/trainer-jobs/${job.id}/ops/next`, {
      ...worker.ref(job),
      after_seq: seq - 1,
      wait_s: 0,
    });
    await worker.call(`/v1/trainer-jobs/${job.id}/ops/${seq}/result`, {
      ...worker.ref(job),
      status: "done",
      step: 0,
      tokens: 0,
      compute_ms: 1,
      result: { snapshot: { seq, step: 0 } },
    });

    return seq;
  };

  const waitClaimSamples = async (job: TrainerJob, want = 1) => {
    const out: Array<{ id: string; request: Record<string, unknown> }> = [];
    for (let i = 0; i < 40 && out.length < want; i += 1) {
      const claimed = await worker.call<{
        ops: Array<{ id: string; request: Record<string, unknown> }>;
      }>(`/v1/trainer-jobs/${job.id}/samples/claim`, {
        ...worker.ref(job),
        max_tokens: 100000,
        gather_ms: 0,
      });
      out.push(...claimed.body.ops);
      if (out.length < want) await new Promise((r) => setTimeout(r, 10));
    }
    if (out.length < want) {
      throw new Error(
        `Timed out waiting for ${want} sample ops (got ${out.length})`,
      );
    }

    return out;
  };

  const waitClaimSample = async (job: TrainerJob) =>
    (await waitClaimSamples(job, 1))[0]!;

  it("parses <think> and <tool_call> identically in streaming and non-streaming without leaking raw markup on max_tokens truncation", () => {
    const midThink = "<think>\nWorking out step 1 and then cut off";
    const nsThink = parseCompletionText(midThink, {
      startInThink: false,
      idPrefix: "call_",
    });
    expect(nsThink.reasoning).toBe("Working out step 1 and then cut off");
    expect(nsThink.content).toBe("");

    const stParser = new StreamTagParser({
      startInThink: false,
      idPrefix: "call_",
    });
    let stReasoning = "";
    let stContent = "";
    for (const ch of midThink) {
      for (const ev of stParser.feed(ch)) {
        if (ev.kind === "reasoning") stReasoning += ev.text;
        else if (ev.kind === "content") stContent += ev.text;
      }
    }
    for (const ev of stParser.finish()) {
      if (ev.kind === "reasoning") stReasoning += ev.text;
      else if (ev.kind === "content") stContent += ev.text;
    }
    expect(stReasoning).toBe(nsThink.reasoning);
    expect(stContent).toBe("");

    const midTool =
      '<think>\nPlan\n</think>\n\nChecking.\n<tool_call>\n{"name": "calc", "arguments": {"x":';
    const nsTool = parseCompletionText(midTool, { idPrefix: "call_" });
    expect(nsTool.reasoning).toBe("Plan");
    expect(nsTool.content).toBe("Checking.");
    expect(nsTool.content).not.toContain("<tool_call>");
    expect(nsTool.toolCalls).toEqual([]);
    expect(nsTool.malformedToolCall).toBe(true);

    expect(
      sanitizeEndpointError(
        "Bearer grad_secret123456 failed talking to http://10.0.0.5:8080/internal",
      ),
    ).toBe("Bearer [REDACTED] failed talking to [upstream]");
  });

  it("handles OpenAI multi-turn prefix reuse, developer->system normalization, unique call IDs, compaction staying 1 trajectory, and template_resets", async () => {
    const { trainerId, job } = await startTrainer();
    const snapSeq = await createLiveSnapshot(trainerId, job, 1);

    // Mint scoped endpoint token bound to this snapshot.
    const tokRes = await t.json<{
      token: string;
      trainer_id: string;
      snapshot_seq: number | null;
      openai_base_url: string;
      anthropic_base_url: string;
    }>(`/v1/trainers/${trainerId}/endpoint-tokens`, {
      method: "POST",
      body: { snapshot_seq: snapSeq, ttl_s: 600 },
    });
    expect(tokRes.status).toBe(201);
    expect(tokRes.body.token).toMatch(/^grad_ep_/);
    expect(tokRes.body.openai_base_url).toContain(
      `/v1/trainers/${trainerId}/snapshots/${snapSeq}/openai/v1`,
    );

    const epToken = tokRes.body.token;

    // Scoped token CANNOT access datasets, secrets, sessions, or other routes (403).
    const deniedDatasets = await t.request("/v1/datasets", {
      token: epToken,
    });
    expect(deniedDatasets.status).toBe(403);
    const deniedSessions = await t.request(
      `/v1/trainers/${trainerId}/sessions`,
      { token: epToken },
    );
    expect(deniedSessions.status).toBe(403);
    const deniedOtherSnap = await t.request(
      `/v1/trainers/${trainerId}/openai/v1/models`,
      { token: epToken },
    );
    expect(deniedOtherSnap.status).toBe(403);

    // Models endpoint works with scoped token.
    const modelsRes = await t.request(
      `/v1/trainers/${trainerId}/snapshots/${snapSeq}/openai/v1/models`,
      { token: epToken },
    );
    expect(modelsRes.status).toBe(200);
    const modelsJson = (await modelsRes.json()) as {
      data: Array<{ id: string }>;
    };
    expect(modelsJson.data.map((m) => m.id)).toContain("test/tiny-qwen3");

    // Turn 1: developer role -> system, returns tool call with unique call_<12hex>.
    const turn1Promise = t.request(
      `/v1/trainers/${trainerId}/snapshots/${snapSeq}/openai/v1/chat/completions`,
      {
        method: "POST",
        token: epToken,
        headers: {
          "content-type": "application/json",
          "x-grad-session-id": "ep-1",
        },
        body: JSON.stringify({
          model: "test/tiny-qwen3",
          messages: [
            { role: "developer", content: "Be concise." },
            { role: "user", content: "2+2?" },
          ],
          tools: [
            {
              type: "function",
              function: { name: "calc", parameters: { type: "object" } },
            },
          ],
        }),
      },
    );

    const op1 = await waitClaimSample(job);
    const prompt1 = (op1.request.prompts as Array<Record<string, unknown>>)[0]!;
    expect((prompt1.messages as Array<{ role: string }>)[0]?.role).toBe(
      "system",
    );

    await worker.call(`/v1/trainer-jobs/${job.id}/samples/${op1.id}/result`, {
      ...worker.ref(job),
      status: "done",
      tokens: 10,
      compute_ms: 5,
      result: {
        results: [
          {
            prompt_tokens: encodeInt32Tensor([1, 2, 3]),
            reset: false,
            samples: [
              {
                tokens: encodeInt32Tensor([4, 5]),
                logprobs: encodeFloat32Tensor([-0.1, -0.2]),
                text: '<tool_call>\n{"name": "calc", "arguments": {"x": 2}}\n</tool_call>',
                finish_reason: "stop",
                message: {
                  role: "assistant",
                  content: "",
                  tool_calls: [
                    {
                      id: "call_0",
                      type: "function",
                      function: { name: "calc", arguments: '{"x": 2}' },
                    },
                  ],
                },
                parsed: true,
              },
            ],
          },
        ],
      },
    });

    const turn1Res = await turn1Promise;
    expect(turn1Res.status).toBe(200);
    const turn1Body = (await turn1Res.json()) as {
      choices: Array<{
        finish_reason: string;
        message: { tool_calls: Array<{ id: string }> };
      }>;
    };
    const callId1 = turn1Body.choices[0]!.message.tool_calls[0]!.id;
    expect(callId1).toMatch(/^call_[0-9a-f]{12}$/);
    expect(turn1Body.choices[0]!.finish_reason).toBe("tool_calls");

    // Turn 2: extends Turn 1 -> MUST send continue prompt, reset=False!
    const turn2Promise = t.request(
      `/v1/trainers/${trainerId}/snapshots/${snapSeq}/openai/v1/chat/completions`,
      {
        method: "POST",
        token: epToken,
        headers: {
          "content-type": "application/json",
          "x-grad-session": "ep-1",
        },
        body: JSON.stringify({
          model: "test/tiny-qwen3",
          messages: [
            { role: "developer", content: "Be concise." },
            { role: "user", content: "2+2?" },
            turn1Body.choices[0]!.message,
            { role: "tool", tool_call_id: callId1, content: "4" },
          ],
          tools: [
            {
              type: "function",
              function: { name: "calc", parameters: { type: "object" } },
            },
          ],
        }),
      },
    );

    const op2 = await waitClaimSample(job);
    const prompt2 = (op2.request.prompts as Array<Record<string, unknown>>)[0]!;
    expect(prompt2).toHaveProperty("continue");
    expect(
      decodeInt32Tensor(
        (prompt2.continue as { tokens: { dtype: "int32"; b64: string } })
          .tokens,
      ),
    ).toEqual([1, 2, 3, 4, 5]);

    await worker.call(`/v1/trainer-jobs/${job.id}/samples/${op2.id}/result`, {
      ...worker.ref(job),
      status: "done",
      tokens: 12,
      compute_ms: 5,
      result: {
        results: [
          {
            prompt_tokens: encodeInt32Tensor([1, 2, 3, 4, 5, 6]),
            reset: false,
            samples: [
              {
                tokens: encodeInt32Tensor([7, 8]),
                logprobs: encodeFloat32Tensor([-0.05, -0.05]),
                text: "4",
                finish_reason: "stop",
                message: { role: "assistant", content: "4" },
                parsed: true,
              },
            ],
          },
        ],
      },
    });
    expect((await turn2Promise).status).toBe(200);

    // Turn 3: mid-episode compaction (client rewrites earlier messages on same explicit session ep-1!)
    // MUST stay 1 Trajectory with compaction_resets=1, resets=1, segments.length=2!
    const turn3Promise = t.request(
      `/v1/trainers/${trainerId}/snapshots/${snapSeq}/openai/v1/chat/completions`,
      {
        method: "POST",
        token: epToken,
        headers: {
          "content-type": "application/json",
          "x-grad-session": "ep-1",
        },
        body: JSON.stringify({
          model: "test/tiny-qwen3",
          messages: [
            { role: "system", content: "Summary: 2+2=4." },
            { role: "user", content: "Now double it." },
          ],
        }),
      },
    );
    const op3 = await waitClaimSample(job);
    const prompt3 = (op3.request.prompts as Array<Record<string, unknown>>)[0]!;
    expect(prompt3).not.toHaveProperty("continue");

    await worker.call(`/v1/trainer-jobs/${job.id}/samples/${op3.id}/result`, {
      ...worker.ref(job),
      status: "done",
      tokens: 8,
      compute_ms: 4,
      result: {
        results: [
          {
            prompt_tokens: encodeInt32Tensor([20, 21]),
            reset: false,
            samples: [
              {
                tokens: encodeInt32Tensor([22]),
                logprobs: encodeFloat32Tensor([-0.01]),
                text: "8",
                finish_reason: "stop",
                message: { role: "assistant", content: "8" },
                parsed: true,
              },
            ],
          },
        ],
      },
    });
    expect((await turn3Promise).status).toBe(200);

    // Inspect recorded trajectories via GET /sessions/{session_id}/trajectories
    const trajsRes = await t.json<{
      data: Array<{
        session_id: string;
        turns: number;
        segments: Array<{
          tokens: { dtype: "int32"; b64: string };
          weights: { dtype: "float32"; b64: string };
        }>;
        metrics: Record<string, number>;
      }>;
    }>(`/v1/trainers/${trainerId}/sessions/ep-1/trajectories`);
    expect(trajsRes.status).toBe(200);
    expect(trajsRes.body.data).toHaveLength(1);
    const traj = trajsRes.body.data[0]!;
    expect(traj.session_id).toBe("ep-1");
    expect(traj.turns).toBe(3);
    expect(traj.segments).toHaveLength(2);
    expect(decodeInt32Tensor(traj.segments[0]!.tokens)).toEqual([
      1, 2, 3, 4, 5, 6, 7, 8,
    ]);
    expect(decodeFloat32Tensor(traj.segments[0]!.weights)).toEqual([
      0, 0, 0, 1, 1, 0, 1, 1,
    ]);
    expect(decodeInt32Tensor(traj.segments[1]!.tokens)).toEqual([20, 21, 22]);
    expect(traj.metrics.resets).toBe(1);
    expect(traj.metrics.compaction_resets).toBe(1);

    // Clear session
    const cleared = await t.json<{ cleared: number }>(
      `/v1/trainers/${trainerId}/sessions/ep-1`,
      { method: "DELETE" },
    );
    expect(cleared.status).toBe(200);
    expect(cleared.body.cleared).toBe(1);

    const afterClear = await t.json<{ data: unknown[] }>(
      `/v1/trainers/${trainerId}/sessions`,
    );
    expect(afterClear.body.data).toEqual([]);
  });

  it("supports Anthropic x-api-key auth, stop_sequences stripping, live SSE suffix backfill, and 529 overloaded_error on concurrency exhaustion", async () => {
    const { trainerId, job } = await startTrainer("test/qwen35");
    const snapSeq = await createLiveSnapshot(trainerId, job, 1);

    const tokRes = await t.json<{ token: string }>(
      `/v1/trainers/${trainerId}/endpoint-tokens`,
      { method: "POST", body: { snapshot_seq: snapSeq } },
    );
    const epToken = tokRes.body.token;

    // Non-streaming Anthropic with stop_sequences stripping & unique toolu_<16hex>
    const nsPromise = t.request(
      `/v1/trainers/${trainerId}/snapshots/${snapSeq}/anthropic/v1/messages`,
      {
        method: "POST",
        token: null,
        headers: {
          "x-api-key": epToken,
          "content-type": "application/json",
          "x-grad-session": "anth-1",
        },
        body: JSON.stringify({
          model: "test/qwen35",
          max_tokens: 32,
          stop_sequences: ["END_HERE"],
          messages: [{ role: "user", content: "Say hi" }],
        }),
      },
    );
    const op1 = await waitClaimSample(job);
    await worker.call(`/v1/trainer-jobs/${job.id}/samples/${op1.id}/result`, {
      ...worker.ref(job),
      status: "done",
      tokens: 8,
      compute_ms: 4,
      result: {
        results: [
          {
            prompt_tokens: encodeInt32Tensor([1, 2]),
            reset: false,
            samples: [
              {
                tokens: encodeInt32Tensor([3, 4, 5]),
                logprobs: encodeFloat32Tensor([-0.1, -0.1, -0.1]),
                text: "Hello worldEND_HERE",
                finish_reason: "stop",
                message: { role: "assistant", content: "Hello worldEND_HERE" },
                parsed: true,
              },
            ],
          },
        ],
      },
    });
    const nsRes = await nsPromise;
    expect(nsRes.status).toBe(200);
    const nsBody = (await nsRes.json()) as {
      content: Array<{ type: string; text: string }>;
      stop_reason: string;
      stop_sequence: string | null;
    };
    expect(nsBody.content).toEqual([{ type: "text", text: "Hello world" }]);
    expect(nsBody.stop_reason).toBe("stop_sequence");
    expect(nsBody.stop_sequence).toBe("END_HERE");

    // Streaming Anthropic with partial delta + suffix backfill from final Sample
    const streamPromise = t.request(
      `/v1/trainers/${trainerId}/snapshots/${snapSeq}/anthropic/v1/messages`,
      {
        method: "POST",
        token: null,
        headers: {
          "x-api-key": epToken,
          "content-type": "application/json",
          "x-grad-session": "anth-stream",
        },
        body: JSON.stringify({
          model: "test/qwen35",
          max_tokens: 32,
          stream: true,
          messages: [{ role: "user", content: "Stream please" }],
        }),
      },
    );
    const op2 = await waitClaimSample(job);
    // Worker sends ONLY first delta ("Hel") before completing with full "Hello world!"
    await worker.call(`/v1/trainer-jobs/${job.id}/ops/${op2.id}/chunks`, {
      ...worker.ref(job),
      start_seq: 1,
      chunks: [
        { index: 0, delta_tokens: [10], delta_text: "plan</think>\n\nHel" },
      ],
    });
    await worker.call(`/v1/trainer-jobs/${job.id}/samples/${op2.id}/result`, {
      ...worker.ref(job),
      status: "done",
      tokens: 10,
      compute_ms: 4,
      result: {
        results: [
          {
            prompt_tokens: encodeInt32Tensor([1, 2]),
            reset: false,
            samples: [
              {
                tokens: encodeInt32Tensor([10, 11, 12]),
                logprobs: encodeFloat32Tensor([-0.1, -0.1, -0.1]),
                text: "plan</think>\n\nHello world!",
                finish_reason: "stop",
                message: {
                  role: "assistant",
                  reasoning_content: "plan",
                  content: "Hello world!",
                },
                parsed: true,
              },
            ],
          },
        ],
      },
    });
    const sseRes = await streamPromise;
    expect(sseRes.status).toBe(200);
    const frames = parseSseData(await sseRes.text());
    const textDeltas = frames
      .filter((f) => f.event === "content_block_delta")
      .map(
        (f) =>
          JSON.parse(f.data) as {
            delta: { type: string; text?: string; thinking?: string };
          },
      )
      .filter((p) => p.delta.type === "text_delta")
      .map((p) => p.delta.text ?? "")
      .join("");
    expect(textDeltas).toBe("Hello world!");

    // Concurrency exhaustion (limit=2): hold 2 in-flight, 3rd Anthropic -> 529 overloaded_error, 4th OpenAI -> 503
    const hold1 = t.request(
      `/v1/trainers/${trainerId}/snapshots/${snapSeq}/openai/v1/chat/completions`,
      {
        method: "POST",
        token: epToken,
        headers: {
          "content-type": "application/json",
          "x-grad-session": "c1",
        },
        body: JSON.stringify({
          model: "test/qwen35",
          messages: [{ role: "user", content: "h1" }],
        }),
      },
    );
    const hold2 = t.request(
      `/v1/trainers/${trainerId}/snapshots/${snapSeq}/openai/v1/chat/completions`,
      {
        method: "POST",
        token: epToken,
        headers: {
          "content-type": "application/json",
          "x-grad-session": "c2",
        },
        body: JSON.stringify({
          model: "test/qwen35",
          messages: [{ role: "user", content: "h2" }],
        }),
      },
    );
    const heldOps = await waitClaimSamples(job, 2);

    const anthOverload = await t.request(
      `/v1/trainers/${trainerId}/snapshots/${snapSeq}/anthropic/v1/messages`,
      {
        method: "POST",
        token: null,
        headers: {
          "x-api-key": epToken,
          "content-type": "application/json",
        },
        body: JSON.stringify({
          model: "test/qwen35",
          max_tokens: 16,
          messages: [{ role: "user", content: "overflow" }],
        }),
      },
    );
    expect(anthOverload.status).toBe(529);
    const anthErr = (await anthOverload.json()) as {
      type: string;
      error: { type: string };
    };
    expect(anthErr.type).toBe("error");
    expect(anthErr.error.type).toBe("overloaded_error");

    const oaiOverload = await t.request(
      `/v1/trainers/${trainerId}/snapshots/${snapSeq}/openai/v1/chat/completions`,
      {
        method: "POST",
        token: epToken,
        headers: {
          "content-type": "application/json",
        },
        body: JSON.stringify({
          model: "test/qwen35",
          messages: [{ role: "user", content: "overflow" }],
        }),
      },
    );
    expect(oaiOverload.status).toBe(503);

    // Finish the two held ops so the trainer closes cleanly.
    for (const op of heldOps) {
      await worker.call(`/v1/trainer-jobs/${job.id}/samples/${op.id}/result`, {
        ...worker.ref(job),
        status: "done",
        tokens: 4,
        compute_ms: 2,
        result: {
          results: [
            {
              prompt_tokens: encodeInt32Tensor([1]),
              reset: false,
              samples: [
                {
                  tokens: encodeInt32Tensor([2]),
                  logprobs: encodeFloat32Tensor([-0.1]),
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
    }
    await Promise.all([hold1, hold2]);

    // Closing the trainer automatically invalidates the scoped endpoint token (401).
    await t.json(`/v1/trainers/${trainerId}/close`, {
      method: "POST",
      body: { abort: true },
    });
    await worker.call(`/v1/trainer-jobs/${job.id}/complete`, {
      ...worker.ref(job),
      status: "completed",
    });
    const afterClose = await t.request(
      `/v1/trainers/${trainerId}/snapshots/${snapSeq}/openai/v1/models`,
      { token: epToken },
    );
    expect(afterClose.status).toBe(401);
  });

  it("handles mid-think max_tokens truncation without leaking tags, backfills partial SSE suffixes, and tracks template_resets", async () => {
    const { trainerId, job } = await startTrainer();
    const snapSeq = await createLiveSnapshot(trainerId, job);

    const tokRes = await t.json<{ token: string }>(
      `/v1/trainers/${trainerId}/endpoint-tokens`,
      {
        method: "POST",
        body: { snapshot_seq: snapSeq },
      },
    );
    expect(tokRes.status).toBe(201);
    const epToken = tokRes.body.token;

    // 1. OpenAI live SSE with partial delta + mid-<think> max_tokens truncation
    const ssePromise = t.request(
      `/v1/trainers/${trainerId}/snapshots/${snapSeq}/openai/v1/chat/completions`,
      {
        method: "POST",
        token: epToken,
        headers: {
          "content-type": "application/json",
          "x-grad-session": "trunc-sess",
        },
        body: JSON.stringify({
          model: "test/tiny-qwen3",
          stream: true,
          max_tokens: 12,
          messages: [{ role: "user", content: "think hard" }],
        }),
      },
    );
    const op1 = await waitClaimSample(job);

    await worker.call(`/v1/trainer-jobs/${job.id}/ops/${op1.id}/deltas`, {
      ...worker.ref(job),
      deltas: [
        {
          index: 0,
          delta_tokens: [10],
          delta_text: "<think>step one",
          delta_logprobs: [-0.1],
        },
      ],
    });
    await worker.call(`/v1/trainer-jobs/${job.id}/samples/${op1.id}/result`, {
      ...worker.ref(job),
      status: "done",
      tokens: 15,
      compute_ms: 6,
      result: {
        results: [
          {
            prompt_tokens: encodeInt32Tensor([1, 2]),
            reset: false,
            samples: [
              {
                tokens: encodeInt32Tensor([10, 11]),
                logprobs: encodeFloat32Tensor([-0.1, -0.2]),
                text: "<think>step one and step two",
                finish_reason: "length",
                message: {
                  role: "assistant",
                  content: "",
                  reasoning_content: "step one and step two",
                },
                parsed: false,
              },
            ],
          },
        ],
      },
    });

    const sseRes = await ssePromise;
    expect(sseRes.status).toBe(200);
    const sseText = await sseRes.text();
    const chunks = sseText
      .split("\n")
      .filter((line) => line.startsWith("data: ") && line !== "data: [DONE]")
      .map(
        (line) =>
          JSON.parse(line.slice(6)) as {
            choices: Array<{
              delta: { content?: string; reasoning_content?: string };
              finish_reason: string | null;
            }>;
          },
      );
    const reasoning = chunks
      .map((c) => c.choices[0]?.delta.reasoning_content ?? "")
      .join("");
    const content = chunks
      .map((c) => c.choices[0]?.delta.content ?? "")
      .join("");
    expect(reasoning).toBe("step one and step two");
    expect(content).toBe("");
    expect(sseText).not.toContain("<think>");
    expect(chunks.at(-1)?.choices[0]?.finish_reason).toBe("length");

    // 2. Turn 2 on same session: worker reports template reset=true -> template_resets increments on same trajectory
    const t2Promise = t.request(
      `/v1/trainers/${trainerId}/snapshots/${snapSeq}/openai/v1/chat/completions`,
      {
        method: "POST",
        token: epToken,
        headers: {
          "content-type": "application/json",
          "x-grad-session": "trunc-sess",
        },
        body: JSON.stringify({
          model: "test/tiny-qwen3",
          max_tokens: 12,
          messages: [
            { role: "user", content: "think hard" },
            { role: "assistant", content: "" },
            { role: "user", content: "continue" },
          ],
        }),
      },
    );
    const op2 = await waitClaimSample(job);
    await worker.call(`/v1/trainer-jobs/${job.id}/samples/${op2.id}/result`, {
      ...worker.ref(job),
      status: "done",
      tokens: 10,
      compute_ms: 4,
      result: {
        results: [
          {
            prompt_tokens: encodeInt32Tensor([30, 31]),
            reset: true,
            samples: [
              {
                tokens: encodeInt32Tensor([32]),
                logprobs: encodeFloat32Tensor([-0.05]),
                text: "<think>still thinking",
                finish_reason: "length",
                message: null,
                parsed: false,
              },
            ],
          },
        ],
      },
    });
    const t2Res = await t2Promise;
    expect(t2Res.status).toBe(200);
    const t2Body = (await t2Res.json()) as {
      choices: Array<{
        message: { content: string | null; reasoning_content?: string };
      }>;
    };
    expect(t2Body.choices[0]!.message.content ?? "").toBe("");
    expect(t2Body.choices[0]!.message.reasoning_content).toBe("still thinking");

    const trajsRes = await t.json<{
      data: Array<{
        turns: number;
        segments: unknown[];
        metrics: Record<string, number>;
      }>;
    }>(`/v1/trainers/${trainerId}/sessions/trunc-sess/trajectories`);
    expect(trajsRes.status).toBe(200);
    expect(trajsRes.body.data).toHaveLength(1);
    expect(trajsRes.body.data[0]!.turns).toBe(2);
    expect(trajsRes.body.data[0]!.segments).toHaveLength(2);
    expect(trajsRes.body.data[0]!.metrics.template_resets).toBe(1);
    expect(trajsRes.body.data[0]!.metrics.resets).toBe(1);
  });

  it("respects x-forwarded-proto and x-forwarded-host when minting endpoint URLs behind TLS ingress", async () => {
    const { trainerId } = await startTrainer();

    const res = await t.json<{
      openai_base_url: string;
      anthropic_base_url: string;
    }>(`/v1/trainers/${trainerId}/endpoint-tokens`, {
      method: "POST",
      headers: {
        "x-forwarded-proto": "https, http",
        "x-forwarded-host": "api.example.com",
      },
      body: { ttl_s: 300 },
    });
    expect(res.status).toBe(201);
    expect(res.body.openai_base_url).toBe(
      `https://api.example.com/v1/trainers/${trainerId}/openai/v1`,
    );
    expect(res.body.anthropic_base_url).toBe(
      `https://api.example.com/v1/trainers/${trainerId}/anthropic`,
    );

    // Rejects malformed forwarded headers and falls back safely to request URL.
    const bad = await t.json<{ openai_base_url: string }>(
      `/v1/trainers/${trainerId}/endpoint-tokens`,
      {
        method: "POST",
        headers: {
          "x-forwarded-proto": "javascript",
          "x-forwarded-host": "evil.com/path",
        },
        body: { ttl_s: 300 },
      },
    );
    expect(bad.status).toBe(201);
    expect(bad.body.openai_base_url).toMatch(
      new RegExp(`^https?://[^/]+/v1/trainers/${trainerId}/openai/v1$`),
    );
    expect(bad.body.openai_base_url).not.toContain("evil.com");
    expect(bad.body.openai_base_url).not.toContain("javascript");
  });

  it("forwards reasoning_effort from endpoint token default and per-request override, rejecting invalid values", async () => {
    const { trainerId, job } = await startTrainer();
    const snapSeq = await createLiveSnapshot(trainerId, job, 1);

    const tokRes = await t.json<{ token: string }>(
      `/v1/trainers/${trainerId}/endpoint-tokens`,
      {
        method: "POST",
        body: {
          snapshot_seq: snapSeq,
          ttl_s: 300,
          thinking: "on",
          reasoning_effort: "low",
        },
      },
    );
    expect(tokRes.status).toBe(201);
    const token = tokRes.body.token;
    const url = `/v1/trainers/${trainerId}/snapshots/${snapSeq}/openai/v1/chat/completions`;

    // Invalid reasoning_effort returns 400 before submitting a sample op.
    const invalidRes = await t.request(url, {
      method: "POST",
      token,
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        messages: [{ role: "user", content: "hi" }],
        reasoning_effort: "high",
      }),
    });
    expect(invalidRes.status).toBe(400);

    // Token default ('low') flows into the worker sample prompt.
    const p1 = t.request(url, {
      method: "POST",
      token,
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        messages: [{ role: "user", content: "hi" }],
        max_tokens: 16,
      }),
    });
    const op1 = await waitClaimSample(job);
    const prompts1 = op1.request.prompts as Array<Record<string, unknown>>;
    expect(prompts1[0]!.reasoning_effort).toBe("low");
    await worker.call(`/v1/trainer-jobs/${job.id}/samples/${op1.id}/result`, {
      ...worker.ref(job),
      status: "done",
      tokens: 8,
      compute_ms: 2,
      result: {
        results: [
          {
            prompt_tokens: encodeInt32Tensor([10, 11]),
            samples: [
              {
                tokens: encodeInt32Tensor([12]),
                logprobs: encodeFloat32Tensor([-0.1]),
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
    expect((await p1).status).toBe(200);

    // Per-request override ('medium') overrides the token default.
    const p2 = t.request(url, {
      method: "POST",
      token,
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        messages: [{ role: "user", content: "hi again" }],
        max_tokens: 16,
        reasoning_effort: "medium",
      }),
    });
    const op2 = await waitClaimSample(job);
    const prompts2 = op2.request.prompts as Array<Record<string, unknown>>;
    expect(prompts2[0]!.reasoning_effort).toBe("medium");
    await worker.call(`/v1/trainer-jobs/${job.id}/samples/${op2.id}/result`, {
      ...worker.ref(job),
      status: "done",
      tokens: 8,
      compute_ms: 2,
      result: {
        results: [
          {
            prompt_tokens: encodeInt32Tensor([10, 11]),
            samples: [
              {
                tokens: encodeInt32Tensor([12]),
                logprobs: encodeFloat32Tensor([-0.1]),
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
    expect((await p2).status).toBe(200);
  });
});
