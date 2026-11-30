import { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { Artifact, Trainer } from "@sdk/generated/models.js";
import { float32Tensor, int32Tensor } from "@sdk/resources/trainers.js";

import { App } from "../src/app.js";
import { createApi, streamSampleOp, uploadMedia } from "../src/lib/api.js";
import {
  buildPythonSnippet,
  canShareWarmSession,
  isHotSwappedTarget,
  resolveTargetBaseModel,
  targetWeights,
  uploadAttachment,
  type CheckpointOption,
} from "../src/pages/playground.js";
import { byText, click, fakeServer, fixture, json, mount, problem, sse, waitFor, type Mounted } from "./helpers.js";

vi.mock("uplot", () => ({ default: class { setData() {} setSize() {} destroy() {} } }));

const typeField = async (el: Element | null | undefined, value: string): Promise<void> => {
  if (!el) throw new Error("typeField: no element");
  const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  await act(async () => {
    const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
    setter?.call(el, value);
    el.dispatchEvent(new Event("input", { bubbles: true }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
  });
};

const selectVal = async (el: HTMLSelectElement | null | undefined, value: string): Promise<void> => {
  if (!el) throw new Error("selectVal: no element");
  await act(async () => {
    el.value = value;
    el.dispatchEvent(new Event("change", { bubbles: true }));
  });
};

/** Controlled ReadableStream SSE response so tests can push frames step-by-step and assert live UI updates. */
const controlledSse = () => {
  const enc = new TextEncoder();
  let ctrl!: ReadableStreamDefaultController<Uint8Array>;
  const stream = new ReadableStream<Uint8Array>({
    start(c) {
      ctrl = c;
    },
  });
  return {
    response: new Response(stream, { status: 200, headers: { "content-type": "text/event-stream" } }),
    send(event: string, data: unknown, id?: string) {
      const lines = [
        ...(id !== undefined ? [`id: ${id}`] : []),
        `event: ${event}`,
        `data: ${typeof data === "string" ? data : JSON.stringify(data)}`,
        "",
        "",
      ];
      ctrl.enqueue(enc.encode(lines.join("\n")));
    },
    close() {
      ctrl.close();
    },
    error(err: unknown) {
      ctrl.error(err);
    },
  };
};

const BASE_MODELS = [
  {
    id: "qwen/qwen3-8b",
    hf_repo: "Qwen/Qwen3-8B",
    family: "llm",
    adapters: ["lora"],
    recipes: ["sft", "dpo", "grpo"],
    default_for: ["sft"],
    price_per_million_tokens_usd: 1.2,
    max_context_tokens: 32768,
    template_revision: "qwen3-2026-11",
    calibrated_lrs: { sft: 2e-4 },
    min_gpu_memory_gb: 24,
  },
  {
    id: "qwen/qwen3-32b-eval",
    hf_repo: "Qwen/Qwen3-32B",
    family: "llm",
    adapters: [],
    recipes: [],
    default_for: [],
    price_per_million_tokens_usd: 3.6,
    max_context_tokens: 32768,
    template_revision: "qwen3-2026-11",
    calibrated_lrs: {},
    min_gpu_memory_gb: 80,
  },
];

const LORA_ARTIFACT = {
  ...fixture<Record<string, unknown>>("artifact.json"),
  id: "math-lora@2026-11-30-1",
  name: "math-lora",
  version: "2026-11-30-1",
  format: "peft_lora",
  base_model: "qwen/qwen3-8b",
  checkpoint_id: "ckpt_alpha_001",
};

const SAMPLE_TRAINER = (id: string, over: Record<string, unknown> = {}) => ({
  id,
  workspace_id: "ws_p11",
  name: `playground-${id}`,
  model: "qwen/qwen3-8b",
  mode: "sample",
  adapter: { kind: "lora", rank: 32, alpha: 32 },
  status: "ready",
  step: 0,
  next_seq: 1,
  pending_ops: 0,
  closing: false,
  max_snapshots: 4,
  snapshot_ttl_s: 600,
  checkpoint_ttl_s: null,
  sample_queue: { queued: 0, running: 0 },
  utilization: { train_s: 0, sample_s: 1.5, ready_s: 10 },
  usage: { tokens: 120, cost_usd: 0.0012, prompt_tokens: 40, sampled_tokens: 80 },
  max_cost_usd: 1.0,
  reserved_cost_usd: 0,
  price_per_million_tokens: 1.2,
  calibrated_lrs: {},
  idle_timeout_s: 300,
  max_seq_len: 32768,
  tokenizer: { repo: "Qwen/Qwen3-8B", revision: "main" },
  template_revision: "qwen3-2026-11",
  stop_token_ids: [151645],
  queue_message: null,
  from_artifact: null,
  from_checkpoint: null,
  last_checkpoint: "ckpt_alpha_001",
  error: null,
  created_at: "2026-11-30T00:00:00Z",
  closed_at: null,
  console_url: `https://console.gradiated.com/trainers/${id}`,
  ...over,
});

const makeRunningOp = (trainerId: string, opId: string, seq: number) => ({
  id: opId,
  trainer_id: trainerId,
  seq,
  lane: "train",
  snapshot_seq: null,
  request_key: null,
  type: "sample",
  status: "running",
  result: null,
  result_url: null,
  error: null,
  usage: { tokens: 0, cost_usd: 0, prompt_tokens: 0, sampled_tokens: 0 },
  compute_ms: null,
  created_at: "2026-11-30T00:01:00Z",
  started_at: "2026-11-30T00:01:00Z",
  finished_at: null,
});

const makeDoneOp = (trainerId: string, opId: string, seq: number, text: string, opts: { reasoning?: string; top?: boolean } = {}) => {
  const words = text.split(/\s+/).filter(Boolean);
  const count = Math.max(1, words.length);
  const tokenIds = Array.from({ length: count }, (_, i) => 2000 + i);
  const lps = Array.from({ length: count }, (_, i) => (i === 0 ? -0.04 : -0.6));
  const topLogprobs = opts.top
    ? tokenIds.map((tid, idx) => [
        { token_id: tid, logprob: lps[idx] ?? -0.1 },
        { token_id: tid + 10, logprob: (lps[idx] ?? -0.1) - 1.2 },
      ])
    : undefined;
  return {
    id: opId,
    trainer_id: trainerId,
    seq,
    lane: "train",
    snapshot_seq: null,
    request_key: null,
    type: "sample",
    status: "done",
    result: {
      type: "sample",
      results: [
        {
          prompt_tokens: int32Tensor([1, 2, 3]),
          reset: false,
          samples: [
            {
              tokens: int32Tensor(tokenIds),
              logprobs: float32Tensor(lps),
              ...(topLogprobs ? { top_logprobs: topLogprobs } : {}),
              text,
              finish_reason: "stop",
              message: {
                role: "assistant",
                content: text,
                ...(opts.reasoning ? { reasoning_content: opts.reasoning } : {}),
              },
              parsed: true,
            },
          ],
        },
      ],
    },
    result_url: null,
    error: null,
    usage: { tokens: 20 + count, cost_usd: 0.0005, prompt_tokens: 20, sampled_tokens: count },
    compute_ms: 95,
    created_at: "2026-11-30T00:01:00Z",
    started_at: "2026-11-30T00:01:00Z",
    finished_at: "2026-11-30T00:01:01Z",
  };
};

let mounted: Mounted | undefined;

beforeEach(() => {
  sessionStorage.clear();
  history.replaceState(null, "", "/");
  vi.stubGlobal("fetch", async (input: RequestInfo | URL) =>
    String(input).endsWith("/health/ready") ? json({ status: "ready" }) : problem(404, "route_not_found"),
  );
});

afterEach(() => {
  mounted?.unmount();
  mounted = undefined;
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const boot = async (routes: Record<string, unknown>, path: string, apiKey?: string) => {
  const server = fakeServer(
    {
      "GET /v1/runs": { data: [], next_cursor: null },
      "GET /v1/base-models": { data: BASE_MODELS },
      "GET /v1/artifacts": { data: [LORA_ARTIFACT], next_cursor: null },
      "GET /v1/trainers": {
        data: [
          SAMPLE_TRAINER("trn_seed_a", { mode: "train", name: "grpo-a", model: "qwen/qwen3-8b", last_checkpoint: "ckpt_alpha_001" }),
          SAMPLE_TRAINER("trn_seed_b", { mode: "train", name: "grpo-b", model: "qwen/qwen3-8b", last_checkpoint: "ckpt_beta_002" }),
        ],
        next_cursor: null,
      },
      ...routes,
    },
    apiKey ? { key: apiKey } : {},
  );
  history.replaceState(null, "", path);
  const store = apiKey ? { get: () => apiKey, set: () => {}, clear: () => {} } : undefined;
  mounted = await mount(<App baseURL="http://grad.test" fetch={server.fetch} {...(store ? { store } : {})} />);
  return { server, container: mounted.container };
};

describe("Phase 11 pure helpers: streamSampleOp, uploadMedia, hot-swap, and Python snippet", () => {
  it("streams delta/done/error SSE frames, deduplicates seq, ignores bad JSON, and returns incomplete on drop", async () => {
    const deltas: string[] = [];
    const doneOp = makeDoneOp("trn_1", "op_1", 1, "Hi there");
    const srv = fakeServer(
      {
        "GET /v1/trainers/trn_1/ops/op_1/stream": () =>
          sse(
            [
              ": keepalive",
              "event: delta\nid: 1\ndata: not-json",
              'event: delta\nid: 1\ndata: [1,2,3]',
              'event: delta\nid: 1\ndata: {"index":0,"delta_tokens":[10],"delta_text":"Hi"}',
              'event: delta\nid: 1\ndata: {"index":0,"delta_tokens":[10],"delta_text":"DUP"}',
              'event: delta\nid: 2\ndata: {"index":0,"delta_tokens":[11],"delta_text":" there","done":true}',
              `event: done\ndata: ${JSON.stringify(doneOp)}`,
              "",
            ].join("\n\n"),
          ),
        "GET /v1/trainers/trn_1/ops/op_err/stream": () =>
          sse('event: error\ndata: {"code":"oom","message":"Out of GPU memory"}\n\n'),
        "GET /v1/trainers/trn_1/ops/op_drop/stream": () =>
          sse('event: delta\nid: 1\ndata: {"index":0,"delta_tokens":[10],"delta_text":"Partial"}\n\n'),
        "GET /v1/trainers/trn_1/ops/op_404/stream": () => problem(404, "not_found"),
      },
      { key: "sk_stream_secret" },
    );
    const api = createApi("http://grad.test", "sk_stream_secret", srv.fetch);

    const ok = await streamSampleOp(api, "trn_1", "op_1", (d) => deltas.push(d.deltaText));
    expect(deltas).toEqual(["Hi", " there"]);
    expect(ok.kind).toBe("done");
    if (ok.kind === "done") expect(ok.op.id).toBe("op_1");
    // Auth MUST travel in Authorization header, NEVER in URL query string.
    const streamCall = srv.calls.find((c) => c.path.includes("/op_1/stream"));
    expect(streamCall?.auth).toBe("Bearer sk_stream_secret");
    expect(streamCall?.path).not.toContain("sk_stream_secret");

    const err = await streamSampleOp(api, "trn_1", "op_err", () => {});
    expect(err).toEqual({ kind: "error", error: { code: "oom", message: "Out of GPU memory" } });

    const dropped = await streamSampleOp(api, "trn_1", "op_drop", () => {});
    expect(dropped).toEqual({ kind: "incomplete" });

    const missing = await streamSampleOp(api, "trn_1", "op_404", () => {});
    expect(missing).toEqual({ kind: "incomplete" });
  });

  it("uploads media via POST /v1/media and falls back or surfaces 422 cleanly in uploadAttachment", async () => {
    const uploads: Record<string, unknown>[] = [];
    const srv = fakeServer({
      "POST /v1/media": ({ body }: { body?: string }) => {
        const parsed = JSON.parse(body ?? "{}") as { kind: string; mime: string; data: string };
        uploads.push(parsed);
        return json(
          {
            id: parsed.kind === "audio" ? "med_bbbbbbbbbbbbbbbbbbbbbbbb" : "med_aaaaaaaaaaaaaaaaaaaaaaaa",
            kind: parsed.kind,
            mime: parsed.mime,
            size_bytes: 16,
            sha256: "abc",
            created_at: "2026-11-30T00:00:00Z",
          },
          201,
        );
      },
    });
    const api = createApi("http://grad.test", undefined, srv.fetch);

    const direct = await uploadMedia(api, "image", "image/png", "iVBORw0=");
    expect(direct.id).toBe("med_aaaaaaaaaaaaaaaaaaaaaaaa");
    expect(direct.sizeBytes).toBe(16);

    const png = new File([new Uint8Array([137, 80, 78, 71])], "plot.png", { type: "image/png" });
    const imgAtt = await uploadAttachment(api, png);
    expect(imgAtt.mediaId).toBe("med_aaaaaaaaaaaaaaaaaaaaaaaa");
    expect(imgAtt.part).toEqual({ type: "image_url", image_url: { url: "grad://media/med_aaaaaaaaaaaaaaaaaaaaaaaa" } });
    expect(imgAtt.previewUrl).toMatch(/^data:image\/png;base64,/);

    const wav = new File([new Uint8Array([82, 73, 70, 70])], "voice.wav", { type: "audio/wav" });
    const wavAtt = await uploadAttachment(api, wav);
    expect(wavAtt.mediaId).toBe("med_bbbbbbbbbbbbbbbbbbbbbbbb");
    expect(wavAtt.part).toEqual({ type: "input_audio", input_audio: { media_id: "med_bbbbbbbbbbbbbbbbbbbbbbbb", format: "wav" } });

    // 422 invalid media surfaces error instead of silently falling back.
    const api422 = createApi(
      "http://grad.test",
      undefined,
      fakeServer({ "POST /v1/media": () => problem(422, "invalid_media", "Corrupt WAV header") }).fetch,
    );
    await expect(uploadAttachment(api422, wav)).rejects.toThrow(/Corrupt WAV header/);

    // 501 unavailable falls back gracefully to inline base64.
    const api501 = createApi(
      "http://grad.test",
      undefined,
      fakeServer({ "POST /v1/media": () => problem(501, "not_implemented") }).fetch,
    );
    const fallbackAtt = await uploadAttachment(api501, png);
    expect(fallbackAtt.mediaId).toBeUndefined();
    expect(fallbackAtt.part).toMatchObject({ type: "image_url", image_url: { url: expect.stringMatching(/^data:image\/png;base64,/) } });
  });

  it("resolves target base models, hot-swap weights, and shared warm session eligibility accurately", () => {
    const artifacts = [{ id: "math-lora@1", baseModel: "qwen/qwen3-8b" } as Artifact];
    const checkpoints: CheckpointOption[] = [{ id: "ckpt_1", label: "step 100", source: "trainer", model: "qwen/qwen3-8b" }];
    const trainer = { id: "trn_1", status: "ready", model: "qwen/qwen3-8b", fromCheckpoint: "ckpt_1", fromArtifact: null } as unknown as Trainer;

    expect(resolveTargetBaseModel({ kind: "model", id: "qwen/qwen3-8b" }, artifacts, checkpoints)).toBe("qwen/qwen3-8b");
    expect(resolveTargetBaseModel({ kind: "artifact", id: "math-lora@1" }, artifacts, checkpoints)).toBe("qwen/qwen3-8b");
    expect(resolveTargetBaseModel({ kind: "checkpoint", id: "ckpt_1" }, artifacts, checkpoints)).toBe("qwen/qwen3-8b");
    expect(resolveTargetBaseModel({ kind: "checkpoint", id: "ckpt_unknown" }, artifacts, checkpoints)).toBeNull();
    expect(resolveTargetBaseModel({ kind: "model", id: "" }, artifacts, checkpoints)).toBeNull();

    expect(targetWeights({ kind: "checkpoint", id: "ckpt_1" })).toBe("checkpoint:ckpt_1");
    expect(targetWeights({ kind: "artifact", id: "math-lora@1" })).toBe("artifact:math-lora@1");
    expect(targetWeights({ kind: "model", id: "qwen/qwen3-8b" })).toBe("base");

    expect(isHotSwappedTarget({ kind: "checkpoint", id: "ckpt_1" }, trainer)).toBe(false);
    expect(isHotSwappedTarget({ kind: "checkpoint", id: "ckpt_2" }, trainer)).toBe(true);
    expect(isHotSwappedTarget({ kind: "artifact", id: "math-lora@1" }, trainer)).toBe(true);
    expect(isHotSwappedTarget({ kind: "model", id: "qwen/qwen3-8b" }, trainer)).toBe(true);
    expect(isHotSwappedTarget({ kind: "model", id: "qwen/qwen3-8b" }, null)).toBe(false);

    expect(canShareWarmSession(false, { kind: "checkpoint", id: "ckpt_1" }, { kind: "model", id: "qwen/qwen3-8b" }, artifacts, checkpoints, trainer)).toBe(false);
    expect(canShareWarmSession(true, { kind: "checkpoint", id: "ckpt_1" }, { kind: "artifact", id: "math-lora@1" }, artifacts, checkpoints, trainer)).toBe(true);
    expect(canShareWarmSession(true, { kind: "checkpoint", id: "ckpt_1" }, { kind: "model", id: "qwen/qwen3-32b-eval" }, artifacts, checkpoints, trainer)).toBe(false);
  });

  it("emits idiomatic Phase 11 Python snippet with sample_stream, hot-swap weights, and Image/Audio.upload without leaking secrets", () => {
    const snippet = buildPythonSnippet({
      target: { kind: "checkpoint", id: "ckpt_beta_002" },
      baseModel: "qwen/qwen3-8b",
      hotSwapWeights: "checkpoint:ckpt_beta_002",
      attachments: [
        { id: "a1", kind: "image", mime: "image/png", name: "chart.png", size: 1200, mediaId: "med_1", part: {} },
        { id: "a2", kind: "audio", mime: "audio/wav", name: "clip.wav", size: 2400, mediaId: "med_2", part: {} },
      ],
      systemPrompt: "Be exact.",
      turns: [],
      draft: "Describe both files.",
      temperature: 0.4,
      topP: 0.9,
      topK: "",
      maxTokens: 256,
      topLogprobs: 5,
      maxCostUsd: 1.5,
      idleTimeoutS: 300,
    });
    expect(snippet).toContain('img_1 = grad.Image.upload(client, "chart.png")');
    expect(snippet).toContain('aud_2 = grad.Audio.upload(client, "clip.wav")');
    expect(snippet).toContain("img_1.to_content_part()");
    expect(snippet).toContain("aud_2.to_content_part()");
    expect(snippet).toContain('client.open_sampler("qwen/qwen3-8b"');
    expect(snippet).toContain("sampler.sample_stream(");
    expect(snippet).toContain('weights="checkpoint:ckpt_beta_002"');
    expect(snippet).toContain("for delta in stream:");
    expect(snippet).toContain("out = stream.result()");
    expect(snippet).not.toContain("sk_");
  });
});

describe("Phase 11 Playground E2E flows: live SSE streaming, warm hot-swap, single-GPU Compare A/B, media upload", () => {
  it("streams tokens live with <think> folding, hydrates done logprobs, supports Stop abort, and falls back to polling on SSE drop", async () => {
    const stream1 = controlledSse();
    const stream2 = controlledSse();
    let sampleSeq = 0;
    const sampleBodies: Record<string, unknown>[] = [];
    const liveKey = "grad_live_p11_secret_token";

    const { server, container } = await boot(
      {
        "POST /v1/trainers": () => json(SAMPLE_TRAINER("trn_stream_1", { status: "ready" }), 202),
        "GET /v1/trainers/trn_stream_1": () => json(SAMPLE_TRAINER("trn_stream_1", { status: "ready", next_seq: sampleSeq + 1 })),
        "POST /v1/trainers/trn_stream_1/sample": ({ body }: { body?: string }) => {
          const parsed = JSON.parse(body ?? "{}") as Record<string, unknown>;
          sampleBodies.push(parsed);
          sampleSeq += 1;
          return json(makeRunningOp("trn_stream_1", `op_s_${sampleSeq}`, Number(parsed.seq ?? sampleSeq)), 202);
        },
        "GET /v1/trainers/trn_stream_1/ops/op_s_1/stream": () => stream1.response,
        "GET /v1/trainers/trn_stream_1/ops/op_s_2/stream": () => stream2.response,
        // Third op drops SSE mid-stream and falls back to polling.
        "GET /v1/trainers/trn_stream_1/ops/op_s_3/stream": () =>
          sse('event: delta\nid: 1\ndata: {"index":0,"delta_tokens":[1],"delta_text":"Half"}\n\n'),
        "GET /v1/trainers/trn_stream_1/ops/op_s_3": () =>
          json(makeDoneOp("trn_stream_1", "op_s_3", 3, "Halfway recovered via polling", { top: true })),
        "POST /v1/trainers/trn_stream_1/close": () => json(SAMPLE_TRAINER("trn_stream_1", { status: "closed" })),
      },
      "/playground",
      liveKey,
    );

    await waitFor(() => expect(container.querySelector<HTMLSelectElement>('select[aria-label="Target model"]')?.value).toBe("qwen/qwen3-8b"));

    // Turn 1: live SSE streaming with <think>...</think> folding + terminal done logprob hydration.
    await typeField(container.querySelector("#pg-prompt"), "Compute 6*7");
    await click(byText(container, "button", /^Send$/));
    await waitFor(() => expect(sampleBodies).toHaveLength(1));
    expect(sampleBodies[0]).toMatchObject({ stream: true, seq: 1 });

    // Stream thinking tokens first -> renders live Thinking… toggle without leaking raw <think> tags.
    await act(async () => {
      stream1.send("delta", { index: 0, delta_tokens: [10], delta_text: "<think>6 times 7" }, "1");
    });
    await waitFor(() => expect(container.textContent).toContain("Streaming"));
    expect(container.textContent).toContain("Thinking…");
    expect(container.textContent).not.toContain("<think>");

    // Stream closing </think> + answer tokens -> renders live incremental answer!
    await act(async () => {
      stream1.send("delta", { index: 0, delta_tokens: [11, 12], delta_text: " is 42</think>\nThe answer" }, "2");
    });
    await waitFor(() => expect(container.textContent).toContain("The answer"));

    // Emit terminal done event -> hydrates full answer, thinking, finish_reason, and Logprobs inspector!
    await act(async () => {
      stream1.send("done", makeDoneOp("trn_stream_1", "op_s_1", 1, "<think>6 times 7 is 42</think>\nThe answer is 42", { top: true }));
      stream1.close();
    });
    await waitFor(() => expect(container.textContent).toContain("The answer is 42"));
    expect(byText(container, "button", "Logprobs")).toBeTruthy();

    // Verify SSE request sent Authorization header and NEVER leaked liveKey in query string.
    const sseCall = server.calls.find((c) => c.path.includes("/op_s_1/stream"));
    expect(sseCall?.auth).toBe(`Bearer ${liveKey}`);
    expect(sseCall?.path).not.toContain(liveKey);

    // Turn 2: Stop/Cancel mid-stream preserves partial streamed text & keeps GPU session open.
    await typeField(container.querySelector("#pg-prompt"), "Write a long poem");
    await click(byText(container, "button", /^Send$/));
    await waitFor(() => expect(sampleBodies).toHaveLength(2));
    await act(async () => {
      stream2.send("delta", { index: 0, delta_tokens: [21, 22], delta_text: "Roses are red" }, "1");
    });
    await waitFor(() => expect(container.textContent).toContain("Roses are red"));
    await click(byText(container, "button", /^Stop$/));
    await waitFor(() => expect(container.textContent).toContain("stopped"));
    expect(container.textContent).toContain("Roses are red");
    expect(server.calls.filter((c) => c.path.includes("/close"))).toHaveLength(0);

    // Turn 3: SSE disconnects before `done` -> graceful fallback to op polling hydrates final reply.
    await typeField(container.querySelector("#pg-prompt"), "Fallback test");
    await click(byText(container, "button", /^Send$/));
    await waitFor(() => expect(container.textContent).toContain("Halfway recovered via polling"), 4000);
    expect(server.calls.some((c) => c.path.startsWith("/v1/trainers/trn_stream_1/ops/op_s_3?wait=20"))).toBe(true);
  });

  it("hot-swaps checkpoint A -> checkpoint B -> artifact -> base on ONE warm GPU session without close/recreate", async () => {
    const createCalls: Record<string, unknown>[] = [];
    const closeCalls: string[] = [];
    const sampleCalls: Record<string, unknown>[] = [];

    const { container } = await boot(
      {
        "POST /v1/trainers": ({ body }: { body?: string }) => {
          createCalls.push(JSON.parse(body ?? "{}") as Record<string, unknown>);
          return json(SAMPLE_TRAINER("trn_hot_1", { status: "ready", from_checkpoint: "ckpt_alpha_001", model: "qwen/qwen3-8b" }), 202);
        },
        "GET /v1/trainers/trn_hot_1": () =>
          json(SAMPLE_TRAINER("trn_hot_1", { status: "ready", from_checkpoint: "ckpt_alpha_001", model: "qwen/qwen3-8b", next_seq: sampleCalls.length + 1 })),
        "POST /v1/trainers/trn_hot_1/sample": ({ body }: { body?: string }) => {
          const parsed = JSON.parse(body ?? "{}") as Record<string, unknown>;
          sampleCalls.push(parsed);
          return json(makeDoneOp("trn_hot_1", `op_h_${sampleCalls.length}`, Number(parsed.seq ?? 1), `Reply #${sampleCalls.length} (${String(parsed.weights ?? "current")})`), 202);
        },
        "POST /v1/trainers/trn_hot_1/close": () => {
          closeCalls.push("trn_hot_1");
          return json(SAMPLE_TRAINER("trn_hot_1", { status: "closed" }));
        },
      },
      "/playground?checkpoint=ckpt_alpha_001",
    );

    await waitFor(() => expect(container.querySelector<HTMLSelectElement>('select[aria-label="Target checkpoint list"]')).toBeTruthy());

    // Start warm session on ckpt_alpha_001.
    await click(byText(container, "button", "Start Session"));
    await waitFor(() => expect(container.querySelector("[data-status='ready']")).toBeTruthy());
    expect(createCalls).toHaveLength(1);

    // Switch to ckpt_beta_002 (same base_model qwen/qwen3-8b) -> instant warm hot-swap, NO close, NO confirmation banner!
    await selectVal(container.querySelector<HTMLSelectElement>('select[aria-label="Target checkpoint list"]'), "ckpt_beta_002");
    await waitFor(() => expect(container.textContent).toContain("Warm hot-swap"));
    expect(container.textContent).not.toContain("Close it before switching");
    expect(closeCalls).toEqual([]);

    await typeField(container.querySelector("#pg-prompt"), "Test ckpt B");
    await click(byText(container, "button", /^Send$/));
    await waitFor(() => expect(container.textContent).toContain("Reply #1 (checkpoint:ckpt_beta_002)"));

    // Switch to artifact math-lora@2026-11-30-1 (same base_model) -> warm hot-swap!
    await click(byText(container, ".segmented button", "Artifact"));
    await typeField(container.querySelector("#pg-prompt"), "Test artifact");
    await click(byText(container, "button", /^Send$/));
    await waitFor(() => expect(container.textContent).toContain("Reply #2 (artifact:math-lora@2026-11-30-1)"));

    // Switch to base model qwen/qwen3-8b -> warm hot-swap with weights: "base"!
    await click(byText(container, ".segmented button", "Model"));
    await typeField(container.querySelector("#pg-prompt"), "Test base");
    await click(byText(container, "button", /^Send$/));
    await waitFor(() => expect(container.textContent).toContain("Reply #3 (base)"));

    expect(createCalls).toHaveLength(1);
    expect(closeCalls).toEqual([]);
    expect(sampleCalls.map((c) => c.weights)).toEqual([
      "checkpoint:ckpt_beta_002",
      "artifact:math-lora@2026-11-30-1",
      "base",
    ]);

    // Switching to DIFFERENT base model qwen/qwen3-32b-eval triggers safe close confirmation.
    await selectVal(container.querySelector<HTMLSelectElement>('select[aria-label="Target model"]'), "qwen/qwen3-32b-eval");
    await waitFor(() => expect(container.textContent).toContain("Close it before switching"));
    await click(byText(container, "button", "Close & switch"));
    await waitFor(() => expect(closeCalls).toEqual(["trn_hot_1"]));
  });

  it("shares a single warm GPU session in Compare A/B when targets share base_model, streams A & B concurrently, and preserves session on toggle-off", async () => {
    const createCalls: Record<string, unknown>[] = [];
    const closeCalls: string[] = [];
    const sampleCalls: Record<string, unknown>[] = [];
    const streamA = controlledSse();
    const streamB = controlledSse();

    const { container } = await boot(
      {
        "POST /v1/trainers": ({ body }: { body?: string }) => {
          createCalls.push(JSON.parse(body ?? "{}") as Record<string, unknown>);
          return json(SAMPLE_TRAINER("trn_shared_1", { status: "ready", from_checkpoint: "ckpt_alpha_001", model: "qwen/qwen3-8b" }), 202);
        },
        "GET /v1/trainers/trn_shared_1": () =>
          json(SAMPLE_TRAINER("trn_shared_1", { status: "ready", from_checkpoint: "ckpt_alpha_001", model: "qwen/qwen3-8b", next_seq: sampleCalls.length + 1 })),
        "POST /v1/trainers/trn_shared_1/sample": ({ body }: { body?: string }) => {
          const parsed = JSON.parse(body ?? "{}") as Record<string, unknown>;
          sampleCalls.push(parsed);
          const idx = sampleCalls.length;
          return json(makeRunningOp("trn_shared_1", `op_ab_${idx}`, Number(parsed.seq ?? idx)), 202);
        },
        "GET /v1/trainers/trn_shared_1/ops/op_ab_1/stream": () => streamA.response,
        "GET /v1/trainers/trn_shared_1/ops/op_ab_2/stream": () => streamB.response,
        "POST /v1/trainers/trn_shared_1/close": () => {
          closeCalls.push("trn_shared_1");
          return json(SAMPLE_TRAINER("trn_shared_1", { status: "closed" }));
        },
      },
      "/playground?checkpoint=ckpt_alpha_001&compare=1",
    );

    await waitFor(() => expect(container.querySelector<HTMLSelectElement>('select[aria-label="Target B model"]')).toBeTruthy());

    // Switch Target B to base model qwen/qwen3-8b (same base_model as Target A's ckpt_alpha_001!).
    await selectVal(container.querySelector<HTMLSelectElement>('select[aria-label="Target B model"]'), "qwen/qwen3-8b");
    await waitFor(() => expect(container.textContent).toContain("1 GPU · shared warm session"));

    // Send prompt -> only ONE trainer created, sequential seq 1 & 2, exact weightsA & weightsB, concurrent SSE!
    await typeField(container.querySelector("#pg-prompt"), "Compare checkpoint vs base");
    await click(byText(container, "button", "Send to A & B"));

    await waitFor(() => expect(sampleCalls).toHaveLength(2));
    expect(createCalls).toHaveLength(1);
    expect(sampleCalls[0]).toMatchObject({ seq: 1, stream: true, weights: "checkpoint:ckpt_alpha_001" });
    expect(sampleCalls[1]).toMatchObject({ seq: 2, stream: true, weights: "base" });

    // Push live deltas on BOTH streams concurrently!
    await act(async () => {
      streamA.send("delta", { index: 0, delta_tokens: [1], delta_text: "Tuned A live" }, "1");
      streamB.send("delta", { index: 0, delta_tokens: [2], delta_text: "Base B live" }, "1");
    });
    await waitFor(() => {
      expect(container.textContent).toContain("Tuned A live");
      expect(container.textContent).toContain("Base B live");
    });

    await act(async () => {
      streamA.send("done", makeDoneOp("trn_shared_1", "op_ab_1", 1, "Tuned A final"));
      streamB.send("done", makeDoneOp("trn_shared_1", "op_ab_2", 2, "Base B final"));
      streamA.close();
      streamB.close();
    });
    await waitFor(() => {
      expect(container.textContent).toContain("Tuned A final");
      expect(container.textContent).toContain("Base B final");
    });

    // Toggling Compare A/B OFF must NEVER close Slot A's shared warm session!
    await click(byText(container, "button", "Compare A/B: On"));
    await waitFor(() => expect(byText(container, "button", /^Compare A\/B$/)).toBeTruthy());
    expect(closeCalls).toEqual([]);
    expect(container.querySelector("[data-status='ready']")).toBeTruthy();
  });

  it("uploads image & WAV once via POST /v1/media, reuses med_... refs across turns, and exports Phase 11 Copy as Python without leaking token", async () => {
    const mediaUploads: Record<string, unknown>[] = [];
    const sampleCalls: Record<string, unknown>[] = [];
    const liveSecret = "grad_live_secret_do_not_leak_999";

    const { container } = await boot(
      {
        "POST /v1/media": ({ body }: { body?: string }) => {
          const parsed = JSON.parse(body ?? "{}") as { kind: string; mime: string; data: string };
          mediaUploads.push(parsed);
          return json(
            {
              id: parsed.kind === "audio" ? "med_222222222222222222222222" : "med_111111111111111111111111",
              kind: parsed.kind,
              mime: parsed.mime,
              size_bytes: 8,
              sha256: "deadbeef",
              created_at: "2026-11-30T00:00:00Z",
            },
            201,
          );
        },
        "POST /v1/trainers": () => json(SAMPLE_TRAINER("trn_media_1", { status: "ready" }), 202),
        "GET /v1/trainers/trn_media_1": () => json(SAMPLE_TRAINER("trn_media_1", { status: "ready", next_seq: sampleCalls.length + 1 })),
        "POST /v1/trainers/trn_media_1/sample": ({ body }: { body?: string }) => {
          const parsed = JSON.parse(body ?? "{}") as Record<string, unknown>;
          sampleCalls.push(parsed);
          return json(makeDoneOp("trn_media_1", `op_m_${sampleCalls.length}`, Number(parsed.seq ?? 1), `Turn ${sampleCalls.length} ack`), 202);
        },
        "POST /v1/trainers/trn_media_1/close": () => json(SAMPLE_TRAINER("trn_media_1", { status: "closed" })),
      },
      "/playground",
      liveSecret,
    );

    await waitFor(() => expect(container.querySelector<HTMLSelectElement>('select[aria-label="Target model"]')?.value).toBe("qwen/qwen3-8b"));

    // Attach PNG image + WAV audio -> each uploaded once via POST /v1/media.
    const fileInput = container.querySelector<HTMLInputElement>('input[type="file"]')!;
    const png = new File([new Uint8Array([137, 80, 78, 71])], "diagram.png", { type: "image/png" });
    const wav = new File([new Uint8Array([82, 73, 70, 70])], "prompt.wav", { type: "audio/wav" });
    Object.defineProperty(fileInput, "files", { value: [png, wav], configurable: true });
    await act(async () => {
      fileInput.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await waitFor(() => {
      expect(container.textContent).toContain("med_111111111111111111111111");
      expect(container.textContent).toContain("med_222222222222222222222222");
    });
    expect(mediaUploads).toHaveLength(2);
    expect(mediaUploads[0]).toMatchObject({ kind: "image", mime: "image/png" });
    expect(mediaUploads[1]).toMatchObject({ kind: "audio", mime: "audio/wav" });

    // Turn 1 sends compact grad://media/... and media_id refs (NO inline base64!).
    await typeField(container.querySelector("#pg-prompt"), "Analyze both");
    await click(byText(container, "button", /^Send$/));
    await waitFor(() => expect(container.textContent).toContain("Turn 1 ack"));

    const turn1Messages = (sampleCalls[0]!.prompts as { messages: { role: string; content: unknown }[] }[])[0]!.messages;
    expect(turn1Messages[0]?.content).toEqual([
      { type: "text", text: "Analyze both" },
      { type: "image_url", image_url: { url: "grad://media/med_111111111111111111111111" } },
      { type: "input_audio", input_audio: { media_id: "med_222222222222222222222222", format: "wav" } },
    ]);

    // Turn 2 follow-up reuses med_... references in history without calling POST /v1/media again!
    await typeField(container.querySelector("#pg-prompt"), "Tell me more");
    await click(byText(container, "button", /^Send$/));
    await waitFor(() => expect(container.textContent).toContain("Turn 2 ack"));

    expect(mediaUploads).toHaveLength(2);
    const turn2Raw = JSON.stringify(sampleCalls[1]);
    expect(turn2Raw).toContain("grad://media/med_111111111111111111111111");
    expect(turn2Raw).toContain("med_222222222222222222222222");
    expect(turn2Raw).not.toContain("data:image/png;base64,");

    // Hot-swap to artifact then click "Copy as Python" -> verifies sample_stream + weights + Image/Audio.upload + zero secret leak!
    await click(byText(container, ".segmented button", "Artifact"));
    const copied: string[] = [];
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText: async (s: string) => { copied.push(s); } } });
    await click(byText(container, ".page-header button", "Copy as Python"));
    await waitFor(() => expect(copied).toHaveLength(1));
    expect(copied[0]).toContain("sampler.sample_stream(");
    expect(copied[0]).toContain('weights="artifact:math-lora@2026-11-30-1"');
    expect(copied[0]).toContain('grad.Image.upload(client, "diagram.png")');
    expect(copied[0]).toContain('grad.Audio.upload(client, "prompt.wav")');
    expect(copied[0]).not.toContain(liveSecret);
  });

  it("deduplicates Valkey stream IDs and unwraps nested TrainerOp error frames in streamSampleOp", async () => {
    const body = [
      "id: 1732971234567-0",
      "event: delta",
      `data: ${JSON.stringify({ index: 0, delta_text: "A", delta_tokens: [1], delta_logprobs: [-0.1] })}`,
      "",
      "id: 1732971234567-0",
      "event: delta",
      `data: ${JSON.stringify({ index: 0, delta_text: "A", delta_tokens: [1], delta_logprobs: [-0.1] })}`,
      "",
      "id: 1732971234567-1",
      "event: delta",
      `data: ${JSON.stringify({ index: 0, delta_text: "B", delta_tokens: [2], delta_logprobs: [-0.2], done: true })}`,
      "",
      "event: error",
      `data: ${JSON.stringify({ id: "op_vk_1", status: "failed", error: { code: "datum_too_long", message: "exceeds limit" } })}`,
      "",
      "",
    ].join("\n");
    const server = fakeServer({
      "GET /v1/trainers/trn_vk/ops/op_vk_1/stream": () => sse(body),
    });
    const api = createApi("https://grad.test", "grad_test", server.fetch);
    const seen: string[] = [];
    const outcome = await streamSampleOp(api, "trn_vk", "op_vk_1", (d) => seen.push(d.deltaText));
    expect(seen).toEqual(["A", "B"]);
    expect(outcome).toEqual({ kind: "error", error: { code: "datum_too_long", message: "exceeds limit" } });
  });

  it("aborts in-flight stream on Close Session and recovers from 409 seq_conflict in shared Compare A/B", async () => {
    const stream1 = controlledSse();
    let sampleAttempts = 0;
    let nextSeq = 1;
    let closedCount = 0;
    const submittedSeqs: Array<{ weights?: string | undefined; seq: number }> = [];

    const { container } = await boot(
      {
        "POST /v1/trainers": () => json(SAMPLE_TRAINER("trn_r1_1", { status: "ready", next_seq: 1 }), 202),
        "GET /v1/trainers/trn_r1_1": () => json(SAMPLE_TRAINER("trn_r1_1", { status: "ready", next_seq: nextSeq })),
        "POST /v1/trainers/trn_r1_1/sample": ({ body }: { body?: string }) => {
          const parsed = JSON.parse(body ?? "{}") as { seq: number; weights?: string };
          sampleAttempts += 1;
          submittedSeqs.push({ weights: parsed.weights, seq: parsed.seq });
          if (sampleAttempts === 1) {
            nextSeq = 2;
            return json(makeRunningOp("trn_r1_1", "op_close_mid", parsed.seq), 202);
          }
          // Simulate stale seq 409 conflict on first Compare A attempt -> must resync via GET trainer and retry cleanly!
          if (sampleAttempts === 2 && parsed.seq === 1) {
            nextSeq = 5;
            return problem(409, "seq_conflict", "expected seq 5");
          }
          nextSeq = parsed.seq + 1;
          return json(makeDoneOp("trn_r1_1", `op_ok_${sampleAttempts}`, parsed.seq, `Reply ${parsed.weights ?? "cur"}`), 202);
        },
        "GET /v1/trainers/trn_r1_1/ops/op_close_mid/stream": () => stream1.response,
        "POST /v1/trainers/trn_r1_1/close": () => {
          closedCount += 1;
          nextSeq = 1;
          return json(SAMPLE_TRAINER("trn_r1_1", { status: "closed", next_seq: 1 }));
        },
      },
      "/playground",
    );

    await waitFor(() => expect(container.querySelector<HTMLSelectElement>('select[aria-label="Target model"]')?.value).toBe("qwen/qwen3-8b"));

    // 1. Start streaming, then click Close Session mid-stream -> must abort stream, clear Streaming badge, and allow sending again!
    await typeField(container.querySelector("#pg-prompt"), "Stream then close");
    await click(byText(container, "button", /^Send$/));
    await waitFor(() => expect(container.querySelector("[data-status='ready']")).toBeTruthy());
    await act(async () => {
      stream1.send("delta", { index: 0, delta_text: "Partial", delta_tokens: [1], delta_logprobs: [-0.1] }, "1732971234567-0");
    });
    await waitFor(() => expect(container.textContent).toContain("Streaming"));

    await click(byText(container, "button", "Close Session"));
    await waitFor(() => expect(closedCount).toBe(1));
    await waitFor(() => expect(container.textContent).not.toContain("Streaming"));
    expect(container.textContent).toContain("stopped");

    // 2. Enable shared Compare A/B (both same base model), send -> first POST gets 409 seq_conflict, auto-resyncs to seq 5 & succeeds for both A & B!
    await click(byText(container, "button", /^Compare A\/B$/));
    await selectVal(container.querySelector<HTMLSelectElement>('select[aria-label="Target B model"]'), "qwen/qwen3-8b");
    await waitFor(() => expect(container.textContent).toContain("1 GPU · shared warm session"));

    await typeField(container.querySelector("#pg-prompt"), "Compare after resync");
    await click(byText(container, "button", /^Send to A & B$/));
    await waitFor(() => {
      const bubbles = [...container.querySelectorAll(".pg-assistant")];
      expect(bubbles.some((b) => b.textContent?.includes("Reply base"))).toBe(true);
      expect(bubbles.filter((b) => b.textContent?.includes("Reply base")).length).toBeGreaterThanOrEqual(2);
    });
    // Seq 1 conflicted -> resynced to 5 for A, then 6 for B!
    expect(submittedSeqs.slice(1).map((s) => s.seq)).toEqual([1, 5, 6]);
  });

  it("clamps default max_tokens below trainer.maxSeqLen for small-context models (e.g. 512)", async () => {
    const sentMaxTokens: number[] = [];
    const { container } = await boot(
      {
        "POST /v1/trainers": () => json(SAMPLE_TRAINER("trn_tiny_512", { status: "ready", max_seq_len: 512, from_artifact: LORA_ARTIFACT.id }), 202),
        "GET /v1/trainers/trn_tiny_512": () => json(SAMPLE_TRAINER("trn_tiny_512", { status: "ready", max_seq_len: 512, from_artifact: LORA_ARTIFACT.id })),
        "POST /v1/trainers/trn_tiny_512/sample": ({ body }: { body?: string }) => {
          const parsed = JSON.parse(body ?? "{}") as { seq: number; max_tokens: number };
          sentMaxTokens.push(parsed.max_tokens);
          return json(makeDoneOp("trn_tiny_512", "op_tiny_1", parsed.seq, "Hello from tiny!"), 202);
        },
        "POST /v1/trainers/trn_tiny_512/close": () => json(SAMPLE_TRAINER("trn_tiny_512", { status: "closed", max_seq_len: 512 })),
      },
      `/playground?artifact=${encodeURIComponent(LORA_ARTIFACT.id)}`,
    );

    await waitFor(() => expect(container.querySelector<HTMLInputElement>("#pg-max-tokens")?.value).toBe("512"));
    await typeField(container.querySelector("#pg-prompt"), "hi there");
    await click(byText(container, "button", /^Send$/));

    await waitFor(() => expect(container.textContent).toContain("Hello from tiny!"));
    expect(sentMaxTokens).toEqual([256]);
    await waitFor(() => expect(container.querySelector<HTMLInputElement>("#pg-max-tokens")?.value).toBe("256"));
    expect(container.querySelector<HTMLInputElement>("#pg-max-tokens")?.max).toBe("511");
  });
});
