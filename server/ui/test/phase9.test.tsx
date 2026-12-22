import { act } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { TrainerOp, TrainerSample } from "@sdk/generated/models.js";
import { float32Tensor, int32Tensor } from "@sdk/resources/trainers.js";

import { App } from "../src/app.js";
import { parseCustomTtl, validateMetadataJson } from "../src/components/checkpoint-editor.js";
import {
  buildMessages,
  buildPythonSnippet,
  decodeSampleTokens,
  MAX_AUDIO_BYTES,
  MAX_IMAGE_BYTES,
  PLAYGROUND_EXAMPLES,
  probTone,
  readAttachment,
  splitThinking,
  validateAttachment,
} from "../src/pages/playground.js";
import { opOutcome } from "../src/pages/trainers.js";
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
  {
    id: "BAAI/bge-small-en-v1.5",
    hf_repo: "BAAI/bge-small-en-v1.5",
    family: "encoder",
    adapters: ["encoder_full"],
    recipes: ["embedding"],
    default_for: ["embedding"],
    price_per_million_tokens_usd: 0.2,
    max_context_tokens: 512,
    template_revision: "none",
    calibrated_lrs: {},
    min_gpu_memory_gb: 8,
  },
];

const LORA_ARTIFACT = {
  ...fixture<Record<string, unknown>>("artifact.json"),
  id: "math-lora@2026-11-30-1",
  name: "math-lora",
  version: "2026-11-30-1",
  format: "peft_lora",
  base_model: "qwen/qwen3-8b",
  checkpoint_id: "ckpt_focus_001",
};

const SAMPLE_TRAINER = (id: string, over: Record<string, unknown> = {}) => ({
  id,
  workspace_id: "ws_p9",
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
  max_seq_len: 8192,
  tokenizer: { repo: "Qwen/Qwen3-8B", revision: "main" },
  template_revision: "qwen3-2026-11",
  stop_token_ids: [151645],
  queue_message: null,
  from_artifact: null,
  from_checkpoint: null,
  last_checkpoint: "ckpt_trn_live_001",
  error: null,
  created_at: "2026-11-30T00:00:00Z",
  closed_at: null,
  console_url: `https://console.gradiated.com/trainers/${id}`,
  ...over,
});

const makeSampleOp = (trainerId: string, seq: number, text: string, opts: { reasoning?: string; logprobs?: number[]; top?: boolean } = {}) => {
  const words = text.split(/\s+/).filter(Boolean);
  const count = Math.max(1, words.length);
  const tokenIds = Array.from({ length: count }, (_, i) => 1000 + i);
  const lps = opts.logprobs ?? Array.from({ length: count }, (_, i) => (i === 0 ? -0.1 : i === 1 ? -0.7 : -1.8));
  const topLogprobs = opts.top
    ? tokenIds.map((tid, idx) => [
        { token_id: tid, logprob: lps[idx] ?? -0.1 },
        { token_id: tid + 50, logprob: (lps[idx] ?? -0.1) - 1.1 },
        { token_id: tid + 99, logprob: (lps[idx] ?? -0.1) - 2.3 },
      ])
    : undefined;
  return {
    id: `op_sample_${trainerId}_${seq}`,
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
    usage: { tokens: 24 + count, cost_usd: 0.0004, prompt_tokens: 24, sampled_tokens: count },
    compute_ms: 140,
    created_at: "2026-11-30T00:01:00Z",
    started_at: "2026-11-30T00:01:00Z",
    finished_at: "2026-11-30T00:01:01Z",
  };
};

let mounted: Mounted | undefined;

beforeEach(() => {
  sessionStorage.clear();
  history.replaceState(null, "", "/");
  vi.stubGlobal("fetch", async (input: RequestInfo | URL) => (String(input).endsWith("/health/ready") ? json({ status: "ready" }) : problem(404, "route_not_found")));
});

afterEach(() => {
  mounted?.unmount();
  mounted = undefined;
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const boot = async (routes: Record<string, unknown>, path: string) => {
  const server = fakeServer({
    "GET /v1/runs": { data: [], next_cursor: null },
    "GET /v1/base-models": { data: BASE_MODELS },
    "GET /v1/artifacts": { data: [LORA_ARTIFACT], next_cursor: null },
    "GET /v1/trainers": { data: [SAMPLE_TRAINER("trn_seed_01", { mode: "train", name: "grpo-seed", last_checkpoint: "ckpt_trn_live_001" })], next_cursor: null },
    ...routes,
  });
  history.replaceState(null, "", path);
  mounted = await mount(<App fetch={server.fetch} />);
  return { server, container: mounted.container };
};

describe("playground & checkpoint editor pure helpers", () => {
  it("splits <think> reasoning tags and explicit reasoningContent cleanly", () => {
    expect(splitThinking("<think>step 1\nstep 2</think>\nFinal answer: 42")).toEqual({
      thinking: "step 1\nstep 2",
      answer: "Final answer: 42",
    });
    expect(splitThinking("Plain answer", "explicit thought")).toEqual({
      thinking: "explicit thought",
      answer: "Plain answer",
    });
    expect(splitThinking("Just text")).toEqual({ thinking: null, answer: "Just text" });
  });

  it("decodes sample tokens, logprobs, probability tones, and top-5 alternatives", () => {
    expect(probTone(0.85)).toBe("high");
    expect(probTone(0.5)).toBe("mid");
    expect(probTone(0.1)).toBe("low");

    const sample: TrainerSample = {
      tokens: int32Tensor([11, 22, 33]),
      logprobs: float32Tensor([-0.05, -0.8, -2.5]),
      topLogprobs: [
        [{ tokenId: 11, logprob: -0.05 }, { tokenId: 99, logprob: -3.2 }],
        [{ tokenId: 22, logprob: -0.8 }],
        [{ tokenId: 33, logprob: -2.5 }],
      ],
      text: "Hello brave world",
      finishReason: "stop",
      message: { role: "assistant", content: "Hello brave world" },
      parsed: true,
    };
    const decoded = decodeSampleTokens(sample);
    expect(decoded).toHaveLength(3);
    expect(decoded.map((t) => t.tokenId)).toEqual([11, 22, 33]);
    expect(decoded.map((t) => probTone(t.prob))).toEqual(["high", "mid", "low"]);
    expect(decoded[0]?.topLogprobs).toHaveLength(2);
    expect(decoded[0]?.topLogprobs[0]?.tokenId).toBe(11);

    // Invalid / empty tensor returns empty cleanly.
    expect(decodeSampleTokens({ ...sample, tokens: { dtype: "int32", b64: "AA==" } })).toEqual([]);

    // Non-finite logprobs yield prob 0 instead of NaN.
    const nonFinite = decodeSampleTokens({
      ...sample,
      tokens: int32Tensor([11]),
      logprobs: float32Tensor([Number.NaN]),
      topLogprobs: [[{ tokenId: 11, logprob: Number.NaN }]],
      text: "x",
    });
    expect(nonFinite[0]?.prob).toBe(0);
    expect(nonFinite[0]?.topLogprobs[0]?.prob).toBe(0);
  });

  it("validates and encodes image (<=5MiB) and WAV audio (<=10MiB) attachments", async () => {
    expect(validateAttachment({ name: "pic.png", type: "image/png", size: 1024 })).toEqual({ ok: true, kind: "image", mime: "image/png" });
    expect(validateAttachment({ name: "empty.png", type: "image/png", size: 0 }).ok).toBe(false);
    expect(validateAttachment({ name: "evil.png", type: "image/svg+xml", size: 64 }).ok).toBe(false);
    expect(validateAttachment({ name: "big.jpg", type: "image/jpeg", size: MAX_IMAGE_BYTES + 1 }).ok).toBe(false);
    expect(validateAttachment({ name: "clip.wav", type: "audio/wav", size: 2048 })).toEqual({ ok: true, kind: "audio", mime: "audio/wav" });
    expect(validateAttachment({ name: "huge.wav", type: "audio/wav", size: MAX_AUDIO_BYTES + 1 }).ok).toBe(false);
    expect(validateAttachment({ name: "doc.pdf", type: "application/pdf", size: 512 }).ok).toBe(false);

    const png = new File([new Uint8Array([137, 80, 78, 71])], "diagram.png", { type: "image/png" });
    const imgAtt = await readAttachment(png);
    expect(imgAtt.kind).toBe("image");
    expect(imgAtt.part).toMatchObject({ type: "image_url", image_url: { url: expect.stringMatching(/^data:image\/png;base64,/) } });

    // Opaque / empty browser MIME on .webp still produces a valid data:image/webp;base64,... URI.
    const webp = new File([new Uint8Array([82, 73, 70, 70])], "photo.webp", { type: "application/octet-stream" });
    const webpAtt = await readAttachment(webp);
    expect(webpAtt.part).toMatchObject({ type: "image_url", image_url: { url: expect.stringMatching(/^data:image\/webp;base64,/) } });

    const wav = new File([new Uint8Array([82, 73, 70, 70])], "voice.wav", { type: "audio/wav" });
    const audAtt = await readAttachment(wav);
    expect(audAtt.kind).toBe("audio");
    expect(audAtt.part).toMatchObject({ type: "input_audio", input_audio: { format: "wav", data: expect.any(String) } });
  });

  it("builds multi-turn messages per slot skipping loading/errored turns", () => {
    const msgs = buildMessages(
      "Be concise.",
      [
        {
          id: "t1",
          userText: "Hi",
          attachments: [],
          userContent: "Hi",
          replies: { A: { loading: false, content: "Hello!", thinking: null, tokens: [] }, B: { loading: false, content: "", thinking: null, tokens: [], error: "oops" } },
        },
      ],
      "A",
      "Next?",
    );
    expect(msgs).toEqual([
      { role: "system", content: "Be concise." },
      { role: "user", content: "Hi" },
      { role: "assistant", content: "Hello!" },
      { role: "user", content: "Next?" },
    ]);
    const msgsB = buildMessages("", [{ id: "t1", userText: "Hi", attachments: [], userContent: "Hi", replies: { B: { loading: true, content: "", thinking: null, tokens: [] } } }], "B", "Next?");
    expect(msgsB).toEqual([{ role: "user", content: "Next?" }]);
  });

  it("validates checkpoint metadata JSON size/shape and custom TTL bounds", () => {
    expect(validateMetadataJson('{"tag":"best"}')).toMatchObject({ ok: true, value: { tag: "best" } });
    expect(validateMetadataJson("[1,2,3]").ok).toBe(false);
    expect(validateMetadataJson("{bad").ok).toBe(false);
    expect(validateMetadataJson(JSON.stringify({ blob: "x".repeat(17_000) })).ok).toBe(false);

    expect(parseCustomTtl("3600")).toEqual({ ok: true, seconds: 3600 });
    expect(parseCustomTtl("10").ok).toBe(false);
    expect(parseCustomTtl("99999999").ok).toBe(false);
    expect(parseCustomTtl("12.5").ok).toBe(false);
  });
});

describe("interactive checkpoint chat playground", () => {
  it("leaves manual project normalization to the server when listing fails", async () => {
    const { container, server } = await boot({
      "GET /v1/projects": () => problem(403, "forbidden"),
      "POST /v1/trainers": () => json(SAMPLE_TRAINER("trn_manual", { status: "ready" }), 201),
    }, "/playground?model=qwen/qwen3-8b");

    await waitFor(() => expect(container.querySelector("input#pg-project")).toBeTruthy());
    await typeField(container.querySelector("#pg-project"), "  Research  ");
    await click(byText(container, "button", "Start Session"));
    await waitFor(() => expect(container.querySelector("[data-status='ready']")).toBeTruthy());
    const request = server.calls.find((c) => c.path === "/v1/trainers" && c.method === "POST");
    expect(JSON.parse(request!.body!)).toMatchObject({ project: "  Research  " });
  });

  it("refreshes a stale sole project, preserves the selected name and waits for closure", async () => {
    const first = { id: "p1", name: "Research" };
    const second = { id: "p2", name: "Research\uFEFF" };
    let listed = false;
    let attempts = 0;
    const { container, server } = await boot({
      "GET /v1/projects": () => {
        const projects = listed ? [first, second] : [first];
        listed = true;
        return json({ projects });
      },
      "POST /v1/trainers": () => ++attempts === 1
        ? problem(422, "validation_error")
        : json(SAMPLE_TRAINER("trn_project", { status: "ready" }), 201),
      "POST /v1/trainers/trn_project/close": () => json(SAMPLE_TRAINER("trn_project", { status: "ready", closing: true })),
      "GET /v1/trainers/trn_project": () => json(SAMPLE_TRAINER("trn_project", { status: "closed" })),
    }, "/playground?model=qwen/qwen3-8b");

    await click(byText(container, "button", "Start Session"));
    await waitFor(() => expect(container.querySelector("#pg-project")).toBeTruthy());
    const picker = container.querySelector<HTMLSelectElement>("#pg-project")!;
    await selectVal(picker, second.name);
    await click(byText(container, "button", "Start Session"));
    await waitFor(() => expect(container.querySelector("[data-status='ready']")).toBeTruthy());
    const requests = server.calls.filter((c) => c.path === "/v1/trainers" && c.method === "POST");
    expect(JSON.parse(requests[0]!.body!)).not.toHaveProperty("project");
    expect(JSON.parse(requests[1]!.body!).project).toBe(second.name);

    await click(byText(container, "button", "Close Session"));
    expect(picker.disabled).toBe(true);
    await waitFor(() => expect(picker.disabled).toBe(false));
    expect(container.querySelector("[data-status='closed']")).toBeTruthy();
  });

  it("unlocks project selection when changing targets cancels startup", async () => {
    let finish!: (value: Response) => void;
    const pending = new Promise<Response>((resolve) => { finish = resolve; });
    const { container, server } = await boot({
      "GET /v1/projects": { projects: [{ id: "p1", name: "First" }, { id: "p2", name: "Second" }] },
      "POST /v1/trainers": () => pending,
      "POST /v1/trainers/trn_stale/close": () => json(SAMPLE_TRAINER("trn_stale", { status: "closed" })),
    }, "/playground?model=qwen/qwen3-8b");

    const picker = container.querySelector<HTMLSelectElement>("#pg-project")!;
    await selectVal(picker, "First");
    await click(byText(container, "button", "Start Session"));
    expect(picker.disabled).toBe(true);
    await selectVal(container.querySelector<HTMLSelectElement>('select[aria-label="Target model"]'), "qwen/qwen3-32b-eval");
    expect(picker.disabled).toBe(false);
    await selectVal(picker, "Second");
    await act(async () => finish(json(SAMPLE_TRAINER("trn_stale", { status: "ready" }), 201)));
    await waitFor(() => expect(server.calls.some((c) => c.path === "/v1/trainers/trn_stale/close")).toBe(true));
    expect(picker.value).toBe("Second");
    expect(picker.disabled).toBe(false);
  });

  it("starts a mode:sample session from ?checkpoint=, polls until ready, chats with logprob inspector, attaches image/WAV, and closes session", async () => {
    const createdBodies: Record<string, unknown>[] = [];
    const sampleBodies: Record<string, unknown>[] = [];
    const closedIds: string[] = [];
    let pollCount = 0;

    const { container } = await boot(
      {
        "GET /v1/projects": { projects: [{ id: "p1", name: "Only project" }] },
        "POST /v1/trainers": ({ body }: { body?: string }) => {
          createdBodies.push(JSON.parse(body ?? "{}") as Record<string, unknown>);
          return json(SAMPLE_TRAINER("trn_pg_a", { status: "queued", from_checkpoint: "ckpt_trn_live_001", usage: { tokens: 0, cost_usd: 0, sampled_tokens: 0 } }), 201);
        },
        "GET /v1/trainers/trn_pg_a": () => {
          pollCount += 1;
          const status = pollCount === 1 ? "loading" : "ready";
          return json(
            SAMPLE_TRAINER("trn_pg_a", {
              status,
              next_seq: sampleBodies.length + 1,
              usage: { tokens: sampleBodies.length * 30, cost_usd: sampleBodies.length * 0.0015, sampled_tokens: sampleBodies.length * 12 },
            }),
          );
        },
        "POST /v1/trainers/trn_pg_a/sample": ({ body }: { body?: string }) => {
          const parsed = JSON.parse(body ?? "{}") as Record<string, unknown>;
          sampleBodies.push(parsed);
          return json(
            makeSampleOp("trn_pg_a", Number(parsed.seq ?? 1), "<think>Check 2+2</think>\nFour is right", {
              logprobs: [-0.05, -0.75, -2.1],
              top: true,
            }),
            201,
          );
        },
        "POST /v1/trainers/trn_pg_a/close": () => {
          closedIds.push("trn_pg_a");
          return json(SAMPLE_TRAINER("trn_pg_a", { status: "closed" }));
        },
      },
      "/playground?checkpoint=ckpt_trn_live_001",
    );

    await waitFor(() => expect(container.querySelector("h1")?.textContent).toContain("Playground"));
    const ckptInput = container.querySelector<HTMLInputElement>("#pg-ckpt-id-A");
    expect(ckptInput?.value).toBe("ckpt_trn_live_001");

    // Start Session opens a mode: "sample" trainer and polls queued -> loading -> ready.
    await click(byText(container, "button", "Start Session"));
    await waitFor(() => expect(container.querySelector("[data-status='ready']")).toBeTruthy(), 4000);
    expect(createdBodies[0]).not.toHaveProperty("project");
    expect(createdBodies[0]).toMatchObject({ mode: "sample", from_checkpoint: "ckpt_trn_live_001", max_cost_usd: 1, idle_timeout_s: 300 });

    // Attach a valid image and reject an unsupported file.
    const fileInput = container.querySelector<HTMLInputElement>('input[type="file"]')!;
    const badFile = new File(["pdf"], "notes.pdf", { type: "application/pdf" });
    Object.defineProperty(fileInput, "files", { value: [badFile], configurable: true });
    await act(async () => {
      fileInput.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await waitFor(() => expect(container.textContent).toContain("unsupported file type"));

    const goodImg = new File([new Uint8Array([137, 80, 78, 71])], "chart.png", { type: "image/png" });
    Object.defineProperty(fileInput, "files", { value: [goodImg], configurable: true });
    await act(async () => {
      fileInput.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await waitFor(() => expect(container.querySelector(".pg-att-thumb")).toBeTruthy());

    // Set system prompt, top_k, and send message.
    await typeField(container.querySelector("#pg-system-prompt"), "Show reasoning.");
    await typeField(container.querySelector("#pg-top-k"), "40");
    await typeField(container.querySelector("#pg-prompt"), "What is 2+2?");
    await click(byText(container, "button", /^Send$/));

    await waitFor(() => expect(container.textContent).toContain("Four is right"), 4000);
    expect(sampleBodies[0]).toMatchObject({ seq: 1, top_k: 40, top_logprobs: 5 });
    const sentPrompt = (sampleBodies[0]!.prompts as { messages: { role: string; content: unknown }[] }[])[0]!;
    expect(sentPrompt.messages[0]).toEqual({ role: "system", content: "Show reasoning." });
    expect(Array.isArray(sentPrompt.messages[1]?.content)).toBe(true);
    expect(sentPrompt.messages[1]?.content).toEqual(
      expect.arrayContaining([
        { type: "text", text: "What is 2+2?" },
        { type: "image_url", image_url: { url: expect.stringMatching(/^data:image\/png;base64,/) } },
      ]),
    );

    // Collapsible <think> block expands on click.
    expect(container.textContent).not.toContain("Check 2+2");
    await click(byText(container, "button", "Thinking"));
    expect(container.textContent).toContain("Check 2+2");

    // Toggle Logprobs view: shaded pills (high/mid/low) + click opens top-5 inspector popover.
    await click(byText(container, "button", "Logprobs"));
    const pills = [...container.querySelectorAll<HTMLButtonElement>(".lp-tok")];
    expect(pills.length).toBeGreaterThanOrEqual(3);
    expect(pills[0]?.className).toContain("high");
    expect(pills[1]?.className).toContain("mid");
    expect(pills[2]?.className).toContain("low");

    await click(pills[0]);
    const inspector = container.querySelector(".lp-inspector");
    expect(inspector).toBeTruthy();
    expect(inspector?.textContent).toContain("id #1000");
    expect(inspector?.textContent).toContain("logprob -0.0500");
    expect(inspector?.querySelectorAll(".lp-alt")).toHaveLength(3);

    await click(container.querySelector('[aria-label="Close token inspector"]'));
    expect(container.querySelector(".lp-inspector")).toBeNull();

    // Switching to same base model hot-swaps in place without closing; switching to a different base model offers cleanup.
    await click(byText(container, ".segmented button", "Model"));
    await waitFor(() => expect(container.textContent).toContain("Warm hot-swap"));
    expect(closedIds).toEqual([]);
    await selectVal(container.querySelector<HTMLSelectElement>('select[aria-label="Target model"]'), "qwen/qwen3-32b-eval");
    await waitFor(() => expect(container.textContent).toContain("Close it before switching"));
    await click(byText(container, "button", "Close & switch"));
    await waitFor(() => expect(closedIds).toEqual(["trn_pg_a"]));
  });

  it("supports side-by-side Compare A/B mode sending to both Target A and Target B in parallel", async () => {
    const projects: string[] = [];
    const { container } = await boot(
      {
        "GET /v1/projects": { projects: [{ id: "p1", name: "First" }, { id: "p2", name: "Research" }] },
        "POST /v1/trainers": ({ body }: { body?: string }) => {
          const b = JSON.parse(body ?? "{}") as { name?: string; model?: string; project: string };
          projects.push(b.project);
          const id = b.name === "playground-b" ? "trn_ab_b" : "trn_ab_a";
          return json(SAMPLE_TRAINER(id, { status: "ready", model: b.model ?? "qwen/qwen3-8b", name: b.name ?? id }), 201);
        },
        "GET /v1/trainers/trn_ab_a": SAMPLE_TRAINER("trn_ab_a", { status: "ready", next_seq: 2 }),
        "GET /v1/trainers/trn_ab_b": SAMPLE_TRAINER("trn_ab_b", { status: "ready", model: "qwen/qwen3-32b-eval", next_seq: 2 }),
        "POST /v1/trainers/trn_ab_a/sample": () => json(makeSampleOp("trn_ab_a", 1, "Reply from model A"), 201),
        "POST /v1/trainers/trn_ab_b/sample": () => json(makeSampleOp("trn_ab_b", 1, "Reply from eval-only model B"), 201),
        "POST /v1/trainers/trn_ab_a/close": () => json(SAMPLE_TRAINER("trn_ab_a", { status: "closed" })),
      },
      "/playground",
    );

    await waitFor(() => expect(container.querySelector<HTMLSelectElement>('select[aria-label="Target model"]')?.value).toBe("qwen/qwen3-8b"));
    // Eval-only catalog model is listed and tagged.
    expect(container.textContent).toContain("qwen/qwen3-32b-eval (eval-only)");

    const picker = container.querySelector<HTMLSelectElement>("#pg-project")!;
    expect(picker.value).toBe("");
    expect(byText(container, "button", "Start Session")?.hasAttribute("disabled")).toBe(true);
    await typeField(container.querySelector("#pg-prompt"), "Hello");
    expect(byText(container, "button", /^Send$/)?.hasAttribute("disabled")).toBe(true);
    await selectVal(picker, "Research");

    // Enable Compare A/B mode.
    await click(byText(container, "button", "Compare A/B"));
    await waitFor(() => expect(container.querySelector('select[aria-label="Target B model"]')).toBeTruthy());
    await selectVal(container.querySelector<HTMLSelectElement>('select[aria-label="Target B model"]'), "qwen/qwen3-32b-eval");

    await typeField(container.querySelector("#pg-prompt"), "Compare yourselves");
    await click(byText(container, "button", "Send to A & B"));

    await waitFor(() => {
      expect(container.textContent).toContain("Reply from model A");
      expect(container.textContent).toContain("Reply from eval-only model B");
    }, 4000);
    expect(projects).toEqual(["Research", "Research"]);
    expect(picker.disabled).toBe(true);

    // Explicit Close Session button closes Target A.
    await click(byText(container, "button", "Close Session"));
    await waitFor(() => expect(container.textContent).toContain("Closed session trn_ab_a"));
  });

  it("handles artifact selection, WAV attachment removal, custom sampling controls, failed ops, result_url, and Clear chat", async () => {
    const writes: string[] = [];
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText: async (s: string) => { writes.push(s); } } });

    let sampleCall = 0;
    const remoteResult = {
      type: "sample",
      results: [
        {
          prompt_tokens: int32Tensor([1, 2]),
          reset: false,
          samples: [
            {
              tokens: int32Tensor([500]),
              logprobs: float32Tensor([-0.2]),
              text: "Remote reply",
              finish_reason: "stop",
              message: { role: "assistant", content: "Remote reply" },
              parsed: true,
            },
          ],
        },
      ],
    };

    const { container } = await boot(
      {
        "POST /v1/trainers": () => json(SAMPLE_TRAINER("trn_art_1", { status: "ready", from_artifact: LORA_ARTIFACT.id }), 201),
        "GET /v1/trainers/trn_art_1": () => json(SAMPLE_TRAINER("trn_art_1", { status: "ready", next_seq: sampleCall + 1 })),
        "POST /v1/trainers/trn_art_1/sample": () => {
          sampleCall += 1;
          if (sampleCall === 1) {
            return json({
              id: "op_fail_1",
              trainer_id: "trn_art_1",
              seq: 1,
              lane: "train",
              snapshot_seq: null,
              request_key: null,
              type: "sample",
              status: "failed",
              result_url: null,
              error: { code: "budget_exceeded", message: "Cap reached" },
              usage: { tokens: 0, cost_usd: 0 },
              compute_ms: 10,
              created_at: "t",
              started_at: "t",
              finished_at: "t",
            });
          }
          return json({
            id: "op_remote_2",
            trainer_id: "trn_art_1",
            seq: 2,
            lane: "train",
            snapshot_seq: null,
            request_key: null,
            type: "sample",
            status: "queued",
            result_url: null,
            error: null,
            usage: { tokens: 0, cost_usd: 0 },
            compute_ms: null,
            created_at: "t",
            started_at: null,
            finished_at: null,
          });
        },
        "GET /v1/trainers/trn_art_1/ops/op_remote_2": () =>
          json({
            id: "op_remote_2",
            trainer_id: "trn_art_1",
            seq: 2,
            lane: "train",
            snapshot_seq: null,
            request_key: null,
            type: "sample",
            status: "done",
            result_url: "https://s3.example/op_remote_2.json",
            error: null,
            usage: { tokens: 20, cost_usd: 0.001, sampled_tokens: 1 },
            compute_ms: 50,
            created_at: "t",
            started_at: "t",
            finished_at: "t",
          }),
      },
      "/playground?artifact=math-lora%402026-11-30-1",
    );

    vi.stubGlobal("fetch", async (input: RequestInfo | URL) => {
      if (String(input) === "https://s3.example/op_remote_2.json") return json(remoteResult);
      return problem(404, "not_found");
    });

    await waitFor(() => expect(container.querySelector<HTMLSelectElement>('select[aria-label="Target artifact"]')?.value).toBe("math-lora@2026-11-30-1"));

    // Attach WAV then remove it.
    const fileInput = container.querySelector<HTMLInputElement>('input[type="file"]')!;
    const wav = new File([new Uint8Array([82, 73, 70, 70])], "clip.wav", { type: "audio/wav" });
    Object.defineProperty(fileInput, "files", { value: [wav], configurable: true });
    await act(async () => {
      fileInput.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await waitFor(() => expect(container.textContent).toContain("clip.wav"));
    await click(container.querySelector('[aria-label="Remove clip.wav"]'));
    expect(container.textContent).not.toContain("clip.wav");

    // Adjust temperature, top_p, max_tokens, top_logprobs off, max_cost, idle_timeout.
    await typeField(container.querySelector("#pg-temp"), "0.2");
    await typeField(container.querySelector("#pg-top-p"), "0.9");
    await typeField(container.querySelector("#pg-max-tokens"), "128");
    await click(byText(container, ".segmented button", "Off (0)"));
    await typeField(container.querySelector("#pg-max-cost"), "2.5");
    await typeField(container.querySelector("#pg-idle-timeout"), "600");

    // First send returns failed op.
    await typeField(container.querySelector("#pg-prompt"), "First try");
    await click(byText(container, "button", /^Send$/));
    await waitFor(() => expect(container.textContent).toContain("budget_exceeded: Cap reached"), 4000);

    // Second send polls op -> loads result_url -> displays "Remote reply".
    await typeField(container.querySelector("#pg-prompt"), "Second try");
    await act(async () => {
      container.querySelector("#pg-prompt")?.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", ctrlKey: true, bubbles: true }));
    });
    await waitFor(() => expect(container.textContent).toContain("Remote reply"), 4000);

    // Toggle Logprobs without topLogprobs shows the hint message when token clicked.
    await click(byText(container, "button", "Logprobs"));
    await click(container.querySelector(".lp-tok"));
    expect(container.textContent).toContain("Enable Top 5 logprobs before sending");

    // Clear chat clears turns.
    await click(byText(container, "button", "Clear chat"));
    await waitFor(() => expect(container.textContent).toContain("Start a conversation"));
    expect(writes).toEqual([]);
  });

  it("closes active sessions on unmount and compare toggle-off, and keeps seq synced after 422 sample rejection", async () => {
    const closedIds: string[] = [];
    const seenSeqs: number[] = [];
    let rejectFirst = true;

    const { container } = await boot(
      {
        "POST /v1/trainers": ({ body }: { body?: string }) => {
          const b = JSON.parse(body ?? "{}") as { name?: string };
          const id = b.name === "playground-b" ? "trn_clean_b" : "trn_clean_a";
          return json(SAMPLE_TRAINER(id, { status: "ready", name: b.name ?? id }), 201);
        },
        "GET /v1/trainers/trn_clean_a": () => json(SAMPLE_TRAINER("trn_clean_a", { status: "ready", next_seq: 2 })),
        "GET /v1/trainers/trn_clean_b": () => json(SAMPLE_TRAINER("trn_clean_b", { status: "ready", next_seq: 2 })),
        "POST /v1/trainers/trn_clean_a/sample": ({ body }: { body?: string }) => {
          const parsed = JSON.parse(body ?? "{}") as { seq?: number };
          seenSeqs.push(Number(parsed.seq ?? 0));
          if (rejectFirst) {
            rejectFirst = false;
            return problem(422, "unsupported_modality", "Model does not support image input.");
          }
          return json(makeSampleOp("trn_clean_a", Number(parsed.seq ?? 1), "Recovered cleanly"), 201);
        },
        "POST /v1/trainers/trn_clean_b/sample": () => json(makeSampleOp("trn_clean_b", 1, "Reply B"), 201),
        "POST /v1/trainers/trn_clean_a/close": () => {
          closedIds.push("trn_clean_a");
          return json(SAMPLE_TRAINER("trn_clean_a", { status: "closed" }));
        },
        "POST /v1/trainers/trn_clean_b/close": () => {
          closedIds.push("trn_clean_b");
          return json(SAMPLE_TRAINER("trn_clean_b", { status: "closed" }));
        },
      },
      "/playground?compare=1",
    );

    await waitFor(() => expect(container.querySelector<HTMLSelectElement>('select[aria-label="Target A model"]')?.value).toBe("qwen/qwen3-8b"));

    // First send: Slot A gets 422 (op not created), Slot B succeeds.
    await typeField(container.querySelector("#pg-prompt"), "First prompt");
    await click(byText(container, "button", "Send to A & B"));
    await waitFor(() => expect(container.textContent).toContain("Model does not support image input"), 4000);
    await waitFor(() => expect(container.textContent).toContain("Reply B"), 4000);
    expect(seenSeqs).toEqual([1]);

    // Toggling Compare A/B off must automatically close Slot B's active GPU session!
    await click(byText(container, "button", "Compare A/B: On"));
    await waitFor(() => expect(closedIds).toContain("trn_clean_b"));

    // Second send on Slot A must reuse seq=1 (not desynced to seq=2!).
    await typeField(container.querySelector("#pg-prompt"), "Retry text only");
    await click(byText(container, "button", /^Send$/));
    await waitFor(() => expect(container.textContent).toContain("Recovered cleanly"), 4000);
    expect(seenSeqs).toEqual([1, 1]);

    // Unmounting /playground closes Slot A's active GPU session automatically!
    mounted?.unmount();
    mounted = undefined;
    await waitFor(() => expect(closedIds).toContain("trn_clean_a"));
  });
});

describe("checkpoint TTL & metadata editor and deep-links", () => {
  const RUN: Record<string, unknown> = { ...fixture<Record<string, unknown>>("run.json"), console_url: "https://console.gradiated.com/runs/run_3b51ee12637789acb6f2c75d" };
  const RUN_ID = RUN.id as string;
  const CKPTS = fixture<{ data: Record<string, unknown>[] }>("checkpoints.json");

  it("edits checkpoint TTL to permanent (ttl_s: null) and metadata via PATCH, and handles 410 checkpoint_expired", async () => {
    const patches: { path: string; body: Record<string, unknown> }[] = [];
    let expireNext = false;

    const { container } = await boot(
      {
        [`GET /v1/runs/${RUN_ID}`]: RUN,
        [`GET /v1/runs/${RUN_ID}/events`]: () => sse(""),
        [`GET /v1/runs/${RUN_ID}/checkpoints`]: CKPTS,
        "PATCH /v1/checkpoints/:id": ({ url, body }: { url: URL; body?: string }) => {
          const parsed = JSON.parse(body ?? "{}") as Record<string, unknown>;
          patches.push({ path: url.pathname, body: parsed });
          if (expireNext) {
            return problem(410, "checkpoint_expired", "Checkpoint expired and can no longer be updated.");
          }
          return json({ ...CKPTS.data[1], expires_at: parsed.ttl_s === null ? null : "2026-12-01T00:00:00Z", metadata: parsed.metadata ?? {} });
        },
      },
      `/runs/${RUN_ID}`,
    );

    await waitFor(() => expect(byText(container, "button", "Edit TTL / Metadata")).toBeTruthy());
    // Copy link button for run console_url and Chat in Playground deep-link exist.
    expect(byText(container, ".page-header button", "Copy link")).toBeTruthy();
    const pgLink = byText(container, "a", "Chat in Playground");
    expect(pgLink?.getAttribute("href")).toMatch(/^\/playground\?checkpoint=ckpt_/);

    // Open editor, choose Make Permanent + edit metadata JSON.
    await click(byText(container, "button", "Edit TTL / Metadata"));
    expect(container.querySelector("#ckpt-editor-title")?.textContent).toContain("Edit checkpoint TTL");
    await click(byText(container, ".dialog button", "Make Permanent"));
    await typeField(container.querySelector("#ckpt-metadata-json"), '{"release":"v2"}');
    await click(byText(container, ".dialog button", "Save changes"));

    await waitFor(() => expect(patches).toHaveLength(1));
    expect(patches[0]!.body).toEqual({ ttl_s: null, metadata: { release: "v2" } });
    await waitFor(() => expect(container.querySelector(".dialog")).toBeNull());

    // 410 checkpoint_expired surfaces gracefully and disables Save.
    expireNext = true;
    await click(byText(container, "button", "Edit TTL / Metadata"));
    await click(byText(container, ".dialog button", "Custom"));
    await typeField(container.querySelector("#ckpt-ttl-custom"), "7200");
    await click(byText(container, ".dialog button", "Save changes"));
    await waitFor(() => expect(container.querySelector(".dialog")?.textContent).toContain("has expired (410)"));
    expect(byText(container, ".dialog button", "Save changes")?.hasAttribute("disabled")).toBe(true);
    await act(async () => {
      dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    });
    expect(container.querySelector(".dialog")).toBeNull();
  });

  it("highlights ?checkpoint= on /artifacts and links peft_lora artifacts to Playground", async () => {
    const { container } = await boot(
      {
        "GET /v1/artifacts": { data: [LORA_ARTIFACT], next_cursor: null },
        "GET /v1/artifacts/:id": LORA_ARTIFACT,
        "PATCH /v1/checkpoints/ckpt_focus_001": () =>
          json({
            ...CKPTS.data[0],
            id: "ckpt_focus_001",
            expires_at: null,
            metadata: { note: "pinned" },
            console_url: "https://console.gradiated.com/artifacts?checkpoint=ckpt_focus_001",
          }),
      },
      "/artifacts?checkpoint=ckpt_focus_001",
    );

    await waitFor(() => expect(container.querySelector(".ckpt-highlight")).toBeTruthy());
    expect(container.querySelector(".ckpt-highlight")?.textContent).toContain("ckpt_focus_001");
    expect(container.querySelector("tbody tr.picked")).toBeTruthy();

    // Edit directly from highlighted card.
    await click(byText(container, ".ckpt-highlight button", "Edit TTL / Metadata"));
    await click(byText(container, ".dialog button", "Make Permanent"));
    await click(byText(container, ".dialog button", "Save changes"));
    await waitFor(() => expect(container.querySelector(".ckpt-highlight")?.textContent).toContain("never (permanent)"));
    expect(byText(container, ".ckpt-highlight button", "Copy link")).toBeTruthy();

    // Artifact detail has Chat in Playground button for peft_lora.
    await click(byText(container, "tbody tr a", "math-lora@2026-11-30-1"));
    await waitFor(() => expect(container.querySelector("h1")?.textContent).toBe("math-lora@2026-11-30-1"));
    const artPg = byText(container, ".page-header a", "Chat in Playground");
    expect(artPg?.getAttribute("href")).toBe("/playground?artifact=math-lora%402026-11-30-1");
  });
});

describe("Phase 9 surfaces: trainers mode/entropy/sampled_tokens, usage sampled_tokens, math500/ifeval benchmarks", () => {
  it("renders trainer mode badge, entropy + clip_fraction on RL ops, sampled_tokens usage, and console_url copy button", async () => {
    const rlOp = {
      id: "op_rl_9",
      trainer_id: "trn_mode_sample",
      seq: 2,
      lane: "train",
      snapshot_seq: null,
      request_key: null,
      type: "forward_backward",
      status: "done",
      result: {
        type: "forward_backward",
        loss: -0.25,
        loss_sum: -50,
        weight_sum: 200,
        metrics: { tokens: 512, trained_tokens: 200, token_accuracy: 0.72, kl_sample_train: 0.004, entropy: 0.842, clip_fraction: 0.08 },
      },
      result_url: null,
      error: null,
      usage: { tokens: 512, cost_usd: 0.001, sampled_tokens: 180 },
      compute_ms: 95,
      created_at: "2026-11-30T00:00:00Z",
      started_at: "2026-11-30T00:00:00Z",
      finished_at: "2026-11-30T00:00:01Z",
    };

    expect(
      opOutcome({
        ...rlOp,
        trainerId: rlOp.trainer_id,
        snapshotSeq: null,
        requestKey: null,
        resultUrl: null,
        computeMs: 95,
        createdAt: "t",
        startedAt: "t",
        finishedAt: "t",
        usage: { tokens: 512, costUsd: 0.001, sampledTokens: 180 },
        result: {
          type: "forward_backward",
          loss: -0.25,
          lossSum: -50,
          weightSum: 200,
          metrics: { tokens: 512, trainedTokens: 200, tokenAccuracy: 0.72, klSampleTrain: 0.004, entropy: 0.842, clipFraction: 0.08 },
        },
      } as TrainerOp),
    ).toContain("entropy 0.842 · clip 8.0%");

    const sampleTrainer = SAMPLE_TRAINER("trn_mode_sample", {
      name: "qwen3-sampler",
      mode: "sample",
      usage: { tokens: 12_400, cost_usd: 0.02, prompt_tokens: 4_000, sampled_tokens: 8_400 },
    });

    const { container } = await boot(
      {
        "GET /v1/trainers": { data: [sampleTrainer], next_cursor: null },
        "GET /v1/trainers/trn_mode_sample": sampleTrainer,
        "GET /v1/trainers/trn_mode_sample/snapshots": { data: [] },
        "GET /v1/trainers/trn_mode_sample/ops": { data: [rlOp], next_cursor: null },
      },
      "/trainers/trn_mode_sample",
    );

    await waitFor(() => expect(container.querySelector("h1")?.textContent).toContain("qwen3-sampler"));
    const text = container.textContent ?? "";
    expect(text).toContain("sample");
    expect(text).toContain("Sampled tokens");
    expect(text).toContain("8.4K");
    expect(text).toContain("4K prompt");
    expect(text).toContain("entropy 0.842");
    expect(text).toContain("clip 8.0%");
    expect(text).toContain("180 sampled");
    expect(byText(container, ".page-header button", "Copy link")).toBeTruthy();
  });

  it("renders sampled_tokens in usage summary cards and billed rows table", async () => {
    const summary = {
      ...fixture<Record<string, unknown>>("usage-summary.json"),
      tokens: 20_000,
      sampled_tokens: 6_500,
    };
    const usageRows = {
      data: [
        {
          id: "use_sample_1",
          kind: "trainer",
          ref_id: "trn_mode_sample",
          ref_name: "qwen3-sampler",
          run_id: null,
          attempt: 1,
          tokens_from: 0,
          tokens_through: 6500,
          tokens: 6500,
          prompt_tokens: 1500,
          sampled_tokens: 5000,
          cost_usd: 0.01,
          price_version: "p1",
          billed_by: "grad",
          idempotency_key: "k1",
          created_at: "2026-11-30T00:10:00Z",
        },
      ],
      next_cursor: null,
    };

    const { container } = await boot(
      {
        "GET /v1/usage/summary": summary,
        "GET /v1/usage": usageRows,
      },
      "/usage",
    );

    await waitFor(() => expect(container.textContent).toContain("Sampled tokens"));
    const text = container.textContent ?? "";
    expect(text).toContain("6.5K");
    expect(text).toContain("13.5K training/other · 6.5K sampled");
    expect(text).toContain("5,000");
  });

  it("renders MATH-500 benchmark badge on datasets and copies safe console_url on runs", async () => {
    const mathDs = {
      id: "ds_math500",
      workspace_id: "ws_p9",
      name: "math500",
      version: 1,
      record_count: 500,
      metadata: {
        benchmark: { name: "math500", repo: "HuggingFaceH4/MATH-500", config: "default", split: "test", revision: "rev1" },
        rubric: [{ name: "math500_answer", kind: "validator", weight: 1, validator: "math_equivalence" }],
      },
      created_at: "2026-11-30T00:00:00Z",
      updated_at: "2026-11-30T00:00:00Z",
    };
    const linkedRun = {
      ...fixture<Record<string, unknown>>("run.json"),
      id: "run_link_1",
      name: "qwen3-linked",
      console_url: "https://console.gradiated.com/runs/run_link_1",
    };

    const { container } = await boot(
      {
        "GET /v1/datasets": { data: [mathDs], next_cursor: null },
        "GET /v1/datasets/math500": mathDs,
        "GET /v1/datasets/math500/records": { data: [], next_cursor: null },
        "GET /v1/sources": { data: [], next_cursor: null },
        "GET /v1/imports": { data: [], next_cursor: null },
        "GET /v1/runs/run_link_1": linkedRun,
        "GET /v1/runs/run_link_1/events": () => sse(""),
        "GET /v1/runs/run_link_1/metrics": { run_id: "run_link_1", status: "completed", data: [], next_cursor: null, tail_cursor: "c" },
        "GET /v1/runs/run_link_1/checkpoints": { data: [], next_cursor: null },
      },
      "/datasets/math500",
    );

    await waitFor(() => expect(container.textContent).toContain("MATH-500"));
    expect(container.textContent).toContain("validator: Math equivalence");

    const { container: runContainer } = await boot(
      {
        "GET /v1/runs/run_link_1": linkedRun,
        "GET /v1/runs/run_link_1/events": () => sse(""),
        "GET /v1/runs/run_link_1/metrics": { run_id: "run_link_1", status: "completed", data: [], next_cursor: null, tail_cursor: "c" },
        "GET /v1/runs/run_link_1/checkpoints": { data: [], next_cursor: null },
      },
      "/runs/run_link_1",
    );
    await waitFor(() => expect(runContainer.textContent).toContain("qwen3-linked"));
    const copyLinkBtn = byText(runContainer, ".page-header button", "Copy link");
    expect(copyLinkBtn).toBeTruthy();
    const copied: string[] = [];
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText: async (s: string) => { copied.push(s); } } });
    await click(copyLinkBtn);
    await waitFor(() => expect(copied).toEqual(["https://console.gradiated.com/runs/run_link_1"]));
  });

  it("hides CopyLinkButton when console_url has an unsafe scheme like javascript:", async () => {
    const badRun = {
      ...fixture<Record<string, unknown>>("run.json"),
      id: "run_xss_1",
      name: "xss-check",
      console_url: "javascript:alert(1)",
    };
    const { container } = await boot(
      {
        "GET /v1/runs/run_xss_1": badRun,
        "GET /v1/runs/run_xss_1/events": () => sse(""),
        "GET /v1/runs/run_xss_1/metrics": { run_id: "run_xss_1", status: "completed", data: [], next_cursor: null, tail_cursor: "c" },
        "GET /v1/runs/run_xss_1/checkpoints": { data: [], next_cursor: null },
      },
      "/runs/run_xss_1",
    );
    await waitFor(() => expect(container.textContent).toContain("xss-check"));
    expect(byText(container, ".page-header button", "Copy link")).toBeUndefined();
  });

  it("Playground Copy as Python exports clean runnable snippet without leaking live session key, quick-start chips work, and Esc dismisses", async () => {
    const snippetCkpt = buildPythonSnippet({
      target: { kind: "checkpoint", id: "ckpt_abc" },
      systemPrompt: "Be concise.",
      turns: [],
      draft: "Explain LoRA.",
      temperature: 0.5,
      topP: 0.9,
      topK: "40",
      maxTokens: 256,
      topLogprobs: 5,
      maxCostUsd: 2,
      idleTimeoutS: 180,
    });
    expect(snippetCkpt).toContain('checkpoint="ckpt_abc"');
    expect(snippetCkpt).toContain("top_k=40");
    expect(snippetCkpt).toContain("top_logprobs=5");
    expect(snippetCkpt).toContain("Be concise.");
    expect(snippetCkpt).toContain("Explain LoRA.");
    expect(snippetCkpt).toContain("GRADIATED_API_KEY");

    const liveSecret = "grad_live_session_secret_999";
    const store = { get: () => liveSecret, set: () => {}, clear: () => {} };
    history.replaceState(null, "", "/playground");
    const srv = fakeServer({
      "GET /v1/projects": { projects: [{ id: "p1", name: 'Team "A"' }, { id: "p2", name: "Other" }] },
      "GET /v1/runs": { data: [], next_cursor: null },
      "GET /v1/base-models": { data: BASE_MODELS },
      "GET /v1/artifacts": { data: [LORA_ARTIFACT], next_cursor: null },
      "GET /v1/trainers": { data: [], next_cursor: null },
    });
    const m = await mount(<App baseURL="http://grad.test" store={store} fetch={srv.fetch} />);
    mounted = m;
    await waitFor(() => expect(m.container.textContent).toContain("Start a conversation"));

    await selectVal(m.container.querySelector<HTMLSelectElement>("#pg-project"), 'Team "A"');

    // Click quick-start chip "Reasoning / Math"
    await click(byText(m.container, ".pg-starters button", "Reasoning / Math"));
    const promptEl = m.container.querySelector<HTMLTextAreaElement>("#pg-prompt");
    expect(promptEl?.value).toBe(PLAYGROUND_EXAMPLES[0]?.prompt);

    // Click "Compare A vs B" quick-start chip -> enables compare mode
    await click(byText(m.container, ".pg-starters button", "Compare A vs B"));
    expect(byText(m.container, ".page-header button", "Compare A/B: On")).toBeTruthy();

    // Click "Copy as Python" -> copies runnable snippet and NEVER leaks liveSecret
    const copied: string[] = [];
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText: async (s: string) => { copied.push(s); } } });
    await click(byText(m.container, ".page-header button", "Copy as Python"));
    await waitFor(() => expect(copied).toHaveLength(1));
    expect(copied[0]).toContain('with grad.Grad(project="Team \\"A\\"") as client:');
    expect(copied[0]).toContain("client.open_sampler(");
    expect(copied[0]).toContain("LoRA rank 8");
    expect(copied[0]).not.toContain(liveSecret);
    expect(m.container.textContent).toContain("Copied Python");

    // Clipboard failure shows graceful toast
    vi.stubGlobal("navigator", { ...navigator, clipboard: { writeText: async () => { throw new Error("denied"); } } });
    await click(byText(m.container, ".page-header button", "Copied Python"));
    await waitFor(() => expect(m.container.textContent).toContain("Copy failed"));
  });
});
