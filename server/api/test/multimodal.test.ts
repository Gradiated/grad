import { afterEach, describe, expect, it } from "vitest";

import { createModelCatalog } from "../src/catalog.js";
import {
  assertModalitiesSupported,
  chatMediaAwareTokenBound,
  summarizeContent,
  validateMediaItems,
  validateRecordsMedia,
  validateTrainerOpMedia,
} from "../src/media.js";
import { renderMessages } from "../src/render.js";
import { buildJudgeMessages } from "../src/services/evals/scoring.js";
import { makeTestApp, TINY_MODELS_JSON, type TestApp } from "./fixtures/app.js";
import { makeEvalHarness, seedDataset } from "./fixtures/evals.js";
import { FakeWorker, type ClaimedJob } from "./fixtures/worker.js";

const PNG_BYTES = Buffer.from([
  0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d,
]);
const PNG_B64 = PNG_BYTES.toString("base64");
const PNG_DATA_URI = `data:image/png;base64,${PNG_B64}`;

const WAV_BYTES = Buffer.from([
  0x52, 0x49, 0x46, 0x46, 0x24, 0x00, 0x00, 0x00, 0x57, 0x41, 0x56, 0x45, 0x66,
  0x6d, 0x74, 0x20,
]);
const WAV_B64 = WAV_BYTES.toString("base64");

const imagePart = (url = PNG_DATA_URI) => ({
  type: "image_url",
  image_url: { url },
});

const audioPart = (data = WAV_B64, format = "wav") => ({
  type: "input_audio",
  input_audio: { data, format },
});

const tensor = (values: number[], dtype: "int32" | "float32") => ({
  dtype,
  b64: Buffer.from(
    (dtype === "int32" ? new Int32Array(values) : new Float32Array(values))
      .buffer,
  ).toString("base64"),
});

describe("multimodal validation, planner, trainer API, render, and evals", () => {
  let t: TestApp | null = null;

  afterEach(async () => {
    if (t) {
      await t.close();
      t = null;
    }
  });

  it("enforces SSRF, MIME, role, count, and size guards in media.ts", () => {
    expect(() =>
      validateRecordsMedia([
        {
          schema: "grad.trajectory/1",
          messages: [
            {
              role: "user",
              content: [imagePart("https://169.254.169.254/latest/meta-data")],
            },
            { role: "assistant", content: "no" },
          ],
        },
      ]),
    ).toThrow(/Remote image URLs/);

    expect(() =>
      validateRecordsMedia([
        {
          schema: "grad.trajectory/1",
          messages: [
            { role: "user", content: [imagePart("file:///etc/passwd")] },
            { role: "assistant", content: "no" },
          ],
        },
      ]),
    ).toThrow(/Remote image URLs/);

    expect(() =>
      validateRecordsMedia([
        {
          schema: "grad.trajectory/1",
          messages: [
            { role: "user", content: [{ type: "video_url", video_url: {} }] },
            { role: "assistant", content: "no" },
          ],
        },
      ]),
    ).toThrow(/video inputs are not supported/);

    expect(() =>
      validateRecordsMedia([
        {
          schema: "grad.trajectory/1",
          messages: [
            { role: "system", content: [imagePart()] },
            { role: "user", content: "hi" },
            { role: "assistant", content: "ok" },
          ],
        },
      ]),
    ).toThrow(/'user' and 'tool'/);

    expect(() =>
      validateRecordsMedia([
        {
          schema: "grad.trajectory/1",
          messages: [
            { role: "user", content: "hi" },
            { role: "assistant", content: [audioPart()] },
          ],
        },
      ]),
    ).toThrow(/'user' and 'tool'/);

    expect(() =>
      validateRecordsMedia([
        {
          schema: "grad.trajectory/1",
          messages: [
            { role: "user", content: [audioPart(WAV_B64, "mp3")] },
            { role: "assistant", content: "ok" },
          ],
        },
      ]),
    ).toThrow(/wav/i);

    expect(() =>
      validateRecordsMedia([
        {
          schema: "grad.trajectory/1",
          messages: [
            {
              role: "user",
              content: [
                audioPart(Buffer.from("ID3not-a-wav-file").toString("base64")),
              ],
            },
            { role: "assistant", content: "ok" },
          ],
        },
      ]),
    ).toThrow(/RIFF\/WAVE/);

    // Too many images (> 8)
    expect(() =>
      validateRecordsMedia([
        {
          schema: "grad.trajectory/1",
          messages: [
            {
              role: "user",
              content: Array.from({ length: 9 }, () => imagePart()),
            },
            { role: "assistant", content: "ok" },
          ],
        },
      ]),
    ).toThrow(/maximum of 8/);

    // Too many audio clips (> 4)
    expect(() =>
      validateRecordsMedia([
        {
          schema: "grad.trajectory/1",
          messages: [
            {
              role: "user",
              content: Array.from({ length: 5 }, () => audioPart()),
            },
            { role: "assistant", content: "ok" },
          ],
        },
      ]),
    ).toThrow(/maximum of 4/);

    // Image > 5 MiB
    const bigPng = Buffer.concat([PNG_BYTES, Buffer.alloc(5 * 1024 * 1024)]);
    expect(() =>
      validateMediaItems(
        [
          {
            kind: "image",
            mime: "image/png",
            data: bigPng.toString("base64"),
          },
        ],
        "data[0].media",
      ),
    ).toThrow(/5 MiB|5242880/);

    // Per-op total > 20 MiB
    const fourMbPng = Buffer.concat([
      PNG_BYTES,
      Buffer.alloc(4 * 1024 * 1024 - 64),
    ]).toString("base64");
    expect(() =>
      validateTrainerOpMedia(
        "qwen/qwen3.5-2b",
        ["text", "image"],
        "forward_backward",
        {
          data: [
            {
              tokens: tensor([1, 2], "int32"),
              media: Array.from({ length: 6 }, () => ({
                kind: "image" as const,
                mime: "image/png" as const,
                data: fourMbPng,
              })),
            },
          ],
        },
      ),
    ).toThrow(/20 MiB|20971520/);

    // Modality check helper
    expect(() =>
      assertModalitiesSupported(
        "qwen/qwen3.5-2b",
        ["text", "image"],
        ["text", "image", "audio"],
      ),
    ).toThrow(/audio/);

    const observed = validateRecordsMedia([
      {
        schema: "grad.trajectory/1",
        messages: [
          {
            role: "user",
            content: [{ type: "text", text: "hi" }, imagePart(), audioPart()],
          },
          { role: "assistant", content: "ok" },
        ],
      },
    ]);
    expect(observed.has("image")).toBe(true);
    expect(observed.has("audio")).toBe(true);
  });

  it("bounds chat media token estimation independently of base64 payload size", () => {
    const oneMbPng = Buffer.concat([
      PNG_BYTES,
      Buffer.alloc(1024 * 1024),
    ]).toString("base64");
    const bound = chatMediaAwareTokenBound({
      messages: [
        {
          role: "user",
          content: [
            { type: "text", text: "What is in this photo?" },
            imagePart(`data:image/png;base64,${oneMbPng}`),
          ],
        },
        { role: "assistant", content: "A red square." },
      ],
    });
    // Bounded to 4096 for the image + small text overhead, NOT ~685,000 tokens from raw base64 length.
    expect(bound).toBeGreaterThan(4096);
    expect(bound).toBeLessThan(7000);
  });

  const MM_EXTRA_CATALOG = () =>
    createModelCatalog(
      JSON.stringify([
        ...JSON.parse(TINY_MODELS_JSON),
        {
          id: "test/omni-audio",
          hf_repo: null,
          family: "llm",
          modalities: ["text", "image", "audio"],
          adapters: ["lora"],
          price_per_million_tokens_usd: 0.22,
          max_context_tokens: 131_072,
          template_revision: "gemma4-e@1",
          calibrated_lrs: { sft: 1e-3, dpo: 3e-5, reward: 1.5e-4 },
          min_gpu_memory_gb: 24,
        },
        {
          id: "test/tiny-bert",
          hf_repo: null,
          family: "encoder",
          modalities: ["text"],
          adapters: ["encoder_full"],
          price_per_million_tokens_usd: 0.08,
          max_context_tokens: 512,
          template_revision: "bge@1",
          calibrated_lrs: { embedding: 2e-5 },
        },
      ]),
    );

  it("exposes catalog modalities and gates Trainer API ops + S3 offload + tight budget", async () => {
    t = await makeTestApp({
      settings: { maxAttempts: 3 },
      catalog: MM_EXTRA_CATALOG(),
    });
    const worker = new FakeWorker(t);

    const models = await t.json<{
      data: Array<{ id: string; modalities: string[] }>;
    }>("/v1/base-models");
    expect(models.status).toBe(200);
    const byId = new Map(models.body.data.map((m) => [m.id, m.modalities]));
    expect(byId.get("gradiated/linden-1")).toEqual(["text"]);
    expect(byId.get("qwen/qwen3.5-2b")).toEqual(["text", "image"]);
    expect(byId.get("thinkingmachines/inkling-2-mini")).toEqual([
      "text",
      "image",
    ]);
    expect(byId.get("test/omni-audio")).toEqual(["text", "image", "audio"]);

    // 1. Text-only trainer rejects image in render/sample/forward
    const txtTrainer = await t.json<{ id: string; modalities: string[] }>(
      "/v1/trainers",
      {
        method: "POST",
        body: { model: "test/tiny-qwen3", max_cost_usd: 2 },
      },
    );
    expect(txtTrainer.status).toBe(202);
    expect(txtTrainer.body.modalities).toEqual(["text"]);

    const rejectedRender = await t.json<{ code: string }>(
      `/v1/trainers/${txtTrainer.body.id}/render`,
      {
        method: "POST",
        body: {
          seq: 1,
          data: [
            {
              messages: [
                { role: "user", content: [imagePart()] },
                { role: "assistant", content: "cat" },
              ],
            },
          ],
        },
      },
    );
    expect(rejectedRender.status).toBe(422);
    expect(rejectedRender.body.code).toBe("unsupported_modality");

    const rejectedRaw = await t.json<{ code: string }>(
      `/v1/trainers/${txtTrainer.body.id}/forward`,
      {
        method: "POST",
        body: {
          seq: 1,
          data: [
            {
              tokens: tensor([1, 2, 3], "int32"),
              media: [{ kind: "image", mime: "image/png", data: PNG_B64 }],
            },
          ],
        },
      },
    );
    expect(rejectedRaw.status).toBe(422);
    expect(rejectedRaw.body.code).toBe("unsupported_modality");

    // 2. Vision trainer accepts large (>256 KiB) image without tripping tight budget and offloads to S3
    const vlmTrainer = await t.json<{ id: string; modalities: string[] }>(
      "/v1/trainers",
      {
        method: "POST",
        body: { model: "qwen/qwen3.5-2b", max_cost_usd: 0.05 },
      },
    );
    expect(vlmTrainer.status).toBe(202);
    expect(vlmTrainer.body.modalities).toEqual(["text", "image"]);

    // Rejects audio on vision-only model
    const rejectedAudio = await t.json<{ code: string }>(
      `/v1/trainers/${vlmTrainer.body.id}/sample`,
      {
        method: "POST",
        body: {
          seq: 1,
          prompts: [{ messages: [{ role: "user", content: [audioPart()] }] }],
          max_tokens: 16,
        },
      },
    );
    expect(rejectedAudio.status).toBe(422);
    expect(rejectedAudio.body.code).toBe("unsupported_modality");

    // Accepts a 350 KiB PNG (exceeds 256 KiB inline threshold -> offloads to S3) on a $0.05 budget!
    const largePng = Buffer.concat([
      PNG_BYTES,
      Buffer.alloc(350 * 1024),
    ]).toString("base64");
    const acceptedLarge = await t.json<{ id: string; seq: number }>(
      `/v1/trainers/${vlmTrainer.body.id}/forward_backward`,
      {
        method: "POST",
        body: {
          seq: 1,
          data: [
            {
              messages: [
                {
                  role: "user",
                  content: [
                    imagePart(`data:image/png;base64,${largePng}`),
                    { type: "text", text: "describe" },
                  ],
                },
                { role: "assistant", content: "a blank image" },
              ],
            },
          ],
          loss: { type: "cross_entropy" },
        },
      },
    );
    expect(acceptedLarge.status).toBe(202);

    // Close text-only trainer so worker claims the VLM trainer job deterministically
    await t.json(`/v1/trainers/${txtTrainer.body.id}/close`, {
      method: "POST",
      body: { abort: true },
    });
    const vlmJob = (await worker.claim({ kinds: ["trainer"] })) as ClaimedJob;
    await worker.call(`/v1/trainer-jobs/${vlmJob.id}/ready`, {
      ...worker.ref(vlmJob),
      tokenizer_repo: null,
      tokenizer_revision: null,
      template_revision: "qwen3.5@1",
      stop_token_ids: [248044],
    });
    const next = await worker.call<{
      op: {
        id: string;
        request: Record<string, unknown> | null;
        request_url: string | null;
      } | null;
      close: boolean;
    }>(`/v1/trainer-jobs/${vlmJob.id}/ops/next`, {
      ...worker.ref(vlmJob),
      after_seq: 0,
      wait_s: 0,
    });
    expect(next.body.op).not.toBeNull();
    expect(next.body.op?.request).toBeNull();
    expect(next.body.op?.request_url).toBeTruthy();

    // 3. Vision + Audio trainer accepts both image & WAV audio
    const omniTrainer = await t.json<{ id: string; modalities: string[] }>(
      "/v1/trainers",
      {
        method: "POST",
        body: { model: "test/omni-audio", max_cost_usd: 2 },
      },
    );
    expect(omniTrainer.status).toBe(202);
    expect(omniTrainer.body.modalities).toEqual(["text", "image", "audio"]);

    const acceptedOmni = await t.json<{ id: string }>(
      `/v1/trainers/${omniTrainer.body.id}/sample`,
      {
        method: "POST",
        body: {
          seq: 1,
          prompts: [
            {
              messages: [
                {
                  role: "user",
                  content: [
                    imagePart(),
                    audioPart(),
                    { type: "text", text: "What did you see and hear?" },
                  ],
                },
              ],
            },
          ],
          max_tokens: 16,
        },
      },
    );
    expect(acceptedOmni.status).toBe(202);
  });

  it("validates SFT vs non-SFT recipe modalities in runs/plan", async () => {
    t = await makeTestApp({ catalog: MM_EXTRA_CATALOG() });
    await seedDataset(t, "mm-vision", [
      {
        schema: "grad.trajectory/1",
        messages: [
          {
            role: "user",
            content: [imagePart(), { type: "text", text: "What color?" }],
          },
          { role: "assistant", content: "Blue." },
        ],
      },
      {
        schema: "grad.trajectory/1",
        messages: [
          {
            role: "user",
            content: [imagePart(), { type: "text", text: "What shape?" }],
          },
          { role: "assistant", content: "Circle." },
        ],
      },
    ]);

    const okPlan = await t.json<{ estimated_tokens: number }>("/v1/runs/plan", {
      method: "POST",
      body: {
        name: "mm-vision-sft",
        dataset: "mm-vision",
        recipe: { kind: "sft", model: "qwen/qwen3.5-2b" },
      },
    });
    expect(okPlan.status).toBe(200);
    expect(okPlan.body.estimated_tokens).toBeGreaterThan(500);

    const badModel = await t.json<{ code: string }>("/v1/runs/plan", {
      method: "POST",
      body: {
        name: "mm-vision-bad",
        dataset: "mm-vision",
        recipe: { kind: "sft", model: "test/tiny-qwen3" },
      },
    });
    expect(badModel.status).toBe(422);
    expect(badModel.body.code).toBe("unsupported_modality");

    // Audio dataset fails on vision-only qwen3.5-2b, succeeds on audio-capable model
    await seedDataset(t, "mm-audio", [
      {
        schema: "grad.trajectory/1",
        messages: [
          {
            role: "user",
            content: [audioPart(), { type: "text", text: "Transcribe." }],
          },
          { role: "assistant", content: "Hello world." },
        ],
      },
    ]);
    const badAudioModel = await t.json<{ code: string }>("/v1/runs/plan", {
      method: "POST",
      body: {
        name: "mm-audio-bad",
        dataset: "mm-audio",
        recipe: { kind: "sft", model: "qwen/qwen3.5-2b" },
      },
    });
    expect(badAudioModel.status).toBe(422);
    expect(badAudioModel.body.code).toBe("unsupported_modality");

    const okAudioPlan = await t.json<{ estimated_tokens: number }>(
      "/v1/runs/plan",
      {
        method: "POST",
        body: {
          name: "mm-audio-sft",
          dataset: "mm-audio",
          recipe: { kind: "sft", model: "test/omni-audio" },
        },
      },
    );
    expect(okAudioPlan.status).toBe(200);
    expect(okAudioPlan.body.estimated_tokens).toBeGreaterThan(250);

    // Multimodal DPO, Reward, and off-policy Distill succeed on multimodal models
    await seedDataset(t, "mm-dpo", [
      {
        schema: "grad.trajectory/1",
        group_id: "g1",
        role: "chosen",
        messages: [
          { role: "user", content: [imagePart()] },
          { role: "assistant", content: "cat" },
        ],
      },
      {
        schema: "grad.trajectory/1",
        group_id: "g1",
        role: "rejected",
        messages: [
          { role: "user", content: [imagePart()] },
          { role: "assistant", content: "dog" },
        ],
      },
      {
        prompt: [
          {
            role: "user",
            content: [imagePart(), { type: "text", text: "What is shown?" }],
          },
        ],
        chosen: [{ role: "assistant", content: "A red square." }],
        rejected: [{ role: "assistant", content: "A blue circle." }],
      },
      {
        prompt: [
          {
            role: "user",
            content: [imagePart(), { type: "text", text: "Count shapes." }],
          },
        ],
        chosen: [{ role: "assistant", content: "One." }],
        rejected: [{ role: "assistant", content: "Ten." }],
      },
    ]);
    const okDpo = await t.json<{
      estimated_tokens: number;
      resolved_config: { adapter: { train_multimodal_projector: boolean } };
    }>("/v1/runs/plan", {
      method: "POST",
      body: {
        name: "mm-dpo-ok",
        dataset: "mm-dpo",
        recipe: {
          kind: "dpo",
          model: "qwen/qwen3.5-2b",
          adapter: { kind: "lora", train_multimodal_projector: true },
        },
      },
    });
    expect(okDpo.status).toBe(200);
    expect(okDpo.body.estimated_tokens).toBeGreaterThan(500);
    expect(okDpo.body.resolved_config.adapter.train_multimodal_projector).toBe(
      true,
    );

    const badDpoTextModel = await t.json<{ code: string }>("/v1/runs/plan", {
      method: "POST",
      body: {
        name: "mm-dpo-text-model",
        dataset: "mm-dpo",
        recipe: { kind: "dpo", model: "test/tiny-qwen3" },
      },
    });
    expect(badDpoTextModel.status).toBe(422);
    expect(badDpoTextModel.body.code).toBe("unsupported_modality");

    // Multimodal Reward (pairwise + pointwise with image & audio)
    await seedDataset(t, "mm-reward", [
      {
        prompt: [
          {
            role: "user",
            content: [
              imagePart(),
              audioPart(),
              { type: "text", text: "Rate." },
            ],
          },
        ],
        chosen: [{ role: "assistant", content: "Great answer." }],
        rejected: [{ role: "assistant", content: "Wrong answer." }],
      },
      {
        messages: [
          {
            role: "user",
            content: [audioPart(), { type: "text", text: "Score this." }],
          },
          { role: "assistant", content: "Clear chime." },
        ],
        scores: { quality: 0.9 },
      },
    ]);
    const okReward = await t.json<{ estimated_tokens: number }>(
      "/v1/runs/plan",
      {
        method: "POST",
        body: {
          name: "mm-reward-ok",
          dataset: "mm-reward",
          recipe: {
            kind: "reward",
            model: "test/omni-audio",
            rubric: "quality",
            adapter: { kind: "lora", train_multimodal_projector: true },
          },
        },
      },
    );
    expect(okReward.status).toBe(200);
    expect(okReward.body.estimated_tokens).toBeGreaterThan(250);

    const badRewardVisionOnly = await t.json<{ code: string }>(
      "/v1/runs/plan",
      {
        method: "POST",
        body: {
          name: "mm-reward-no-audio",
          dataset: "mm-reward",
          recipe: {
            kind: "reward",
            model: "qwen/qwen3.5-2b",
            rubric: "quality",
          },
        },
      },
    );
    expect(badRewardVisionOnly.status).toBe(422);
    expect(badRewardVisionOnly.body.code).toBe("unsupported_modality");

    // On-policy distill rejects multimodal dataset cleanly
    const badOnPolicyDistill = await t.json<{ code: string; detail: string }>(
      "/v1/runs/plan",
      {
        method: "POST",
        body: {
          name: "mm-distill-on",
          dataset: "mm-vision",
          recipe: {
            kind: "distill",
            model: "qwen/qwen3.5-2b",
            teacher: "qwen/qwen3.5-9b",
          },
        },
      },
    );
    expect(badOnPolicyDistill.status).toBe(422);
    expect(badOnPolicyDistill.body.code).toBe("unsupported_modality");
    expect(badOnPolicyDistill.body.detail).toMatch(/off_policy/);

    // Incompatible recipes (router, decision, cartridge, embedding) reject multimodal datasets
    for (const badRecipe of [
      { kind: "router", model: "qwen/qwen3.5-2b", models: ["a", "b"] },
      { kind: "decision" },
      { kind: "cartridge", model: "test/tiny-qwen3", context_text: "doc" },
      { kind: "embedding", model: "test/tiny-bert" },
    ]) {
      const res = await t.json<{ code: string }>("/v1/runs/plan", {
        method: "POST",
        body: {
          name: `mm-bad-${badRecipe.kind}`,
          dataset: "mm-vision",
          recipe: badRecipe,
        },
      });
      expect(res.status).toBe(422);
      expect(res.body.code).toBe("unsupported_modality");
    }

    // train_multimodal_projector=true rejected on text-only model (runs & trainers)
    const badProjRun = await t.json<{ code: string }>("/v1/runs/plan", {
      method: "POST",
      body: {
        name: "proj-text-only",
        dataset: "mm-vision",
        recipe: {
          kind: "sft",
          model: "test/tiny-qwen3",
          adapter: { kind: "lora", train_multimodal_projector: true },
        },
      },
    });
    expect(badProjRun.status).toBe(422);
    expect(badProjRun.body.code).toBe("unsupported_modality");

    const badProjTrainer = await t.json<{ code: string }>("/v1/trainers", {
      method: "POST",
      body: {
        model: "test/tiny-qwen3",
        max_cost_usd: 2,
        adapter: { kind: "lora", train_multimodal_projector: true },
      },
    });
    expect(badProjTrainer.status).toBe(422);
    expect(badProjTrainer.body.code).toBe("unsupported_modality");

    const okProjTrainer = await t.json<{
      id: string;
      adapter: { train_multimodal_projector?: boolean };
    }>("/v1/trainers", {
      method: "POST",
      body: {
        model: "qwen/qwen3.5-2b",
        max_cost_usd: 2,
        adapter: { kind: "lora", rank: 16, train_multimodal_projector: true },
      },
    });
    expect(okProjTrainer.status).toBe(202);
    expect(okProjTrainer.body.adapter.train_multimodal_projector).toBe(true);

    // Dataset push rejects grad://media/med_..., input_audio.media_id, and video_url early with 422
    const badPushImg = await t.json<{ code: string }>(
      "/v1/datasets/mm-media-ref-img/records",
      {
        method: "POST",
        body: {
          records: [
            {
              messages: [
                {
                  role: "user",
                  content: [
                    imagePart("grad://media/med_0123456789abcdef01234567"),
                  ],
                },
                { role: "assistant", content: "ok" },
              ],
            },
          ],
        },
      },
    );
    expect(badPushImg.status).toBe(422);
    expect(badPushImg.body.code).toBe("invalid_media_uri");

    const badPushAud = await t.json<{ code: string }>(
      "/v1/datasets/mm-media-ref-aud/records",
      {
        method: "POST",
        body: {
          records: [
            {
              messages: [
                {
                  role: "user",
                  content: [
                    {
                      type: "input_audio",
                      input_audio: {
                        format: "wav",
                        media_id: "med_0123456789abcdef01234567",
                      },
                    },
                  ],
                },
                { role: "assistant", content: "ok" },
              ],
            },
          ],
        },
      },
    );
    expect(badPushAud.status).toBe(422);
    expect(badPushAud.body.code).toBe("invalid_media_uri");

    const badPushVideo = await t.json<{ code: string }>(
      "/v1/datasets/mm-video-unsupported/records",
      {
        method: "POST",
        body: {
          records: [
            {
              messages: [
                {
                  role: "user",
                  content: [
                    {
                      type: "video_url",
                      video_url: { url: "data:video/mp4;base64,AAAA" },
                    },
                  ],
                },
                { role: "assistant", content: "ok" },
              ],
            },
          ],
        },
      },
    );
    expect(badPushVideo.status).toBe(422);
    expect(badPushVideo.body.code).toBe("unsupported_modality");

    // Dataset render rejects unsupported modalities early with 422 before any training job queues
    const badRenderTextModel = await t.json<{ code: string }>(
      "/v1/datasets/mm-vision/render",
      {
        method: "POST",
        body: { model: "test/tiny-qwen3" },
      },
    );
    expect(badRenderTextModel.status).toBe(422);
    expect(badRenderTextModel.body.code).toBe("unsupported_modality");

    const okRenderVisionModel = await t.json<{ examples: unknown[] }>(
      "/v1/datasets/mm-vision/render",
      {
        method: "POST",
        body: { model: "qwen/qwen3.5-2b" },
      },
    );
    expect(okRenderVisionModel.status).toBe(200);
    expect(okRenderVisionModel.body.examples.length).toBeGreaterThan(0);

    // 5-image implicit-prompt DPO pair does NOT double-count shared prompt images across chosen+rejected
    const fiveImgs = Array.from({ length: 5 }, () => imagePart());
    const observedFive = validateRecordsMedia([
      {
        chosen: [
          { role: "user", content: fiveImgs },
          { role: "assistant", content: "good" },
        ],
        rejected: [
          { role: "user", content: fiveImgs },
          { role: "assistant", content: "bad" },
        ],
      },
    ]);
    expect(observedFive.has("image")).toBe(true);
  });

  it("plans off-policy multimodal distillation with inference endpoint configured", async () => {
    const h = await makeEvalHarness();
    try {
      await seedDataset(h.t, "mm-distill-off", [
        {
          messages: [
            {
              role: "user",
              content: [imagePart(), { type: "text", text: "What is this?" }],
            },
            { role: "assistant", content: "A cat." },
          ],
        },
      ]);
      const okOff = await h.t.json<{
        estimated_tokens: number;
        resolved_config: { adapter: { train_multimodal_projector: boolean } };
      }>("/v1/runs/plan", {
        method: "POST",
        body: {
          name: "mm-distill-off-ok",
          dataset: "mm-distill-off",
          recipe: {
            kind: "distill",
            model: "qwen/qwen3.5-2b",
            teacher: "qwen/qwen3.5-9b",
            rollout: { kind: "off_policy", max_new_tokens: 64 },
            adapter: { kind: "lora", train_multimodal_projector: true },
          },
        },
      });
      expect(okOff.status).toBe(200);
      expect(okOff.body.estimated_tokens).toBeGreaterThan(500);
      expect(
        okOff.body.resolved_config.adapter.train_multimodal_projector,
      ).toBe(true);

      const badOffTextTeacher = await h.t.json<{ code: string }>(
        "/v1/runs/plan",
        {
          method: "POST",
          body: {
            name: "mm-distill-off-bad-teacher",
            dataset: "mm-distill-off",
            recipe: {
              kind: "distill",
              model: "qwen/qwen3.5-2b",
              teacher: "test/tiny-qwen3",
              rollout: { kind: "off_policy", max_new_tokens: 64 },
            },
          },
        },
      );
      expect(badOffTextTeacher.status).toBe(422);
      expect(badOffTextTeacher.body.code).toBe("unsupported_modality");
    } finally {
      await h.close();
    }
  });

  it("renders exact Qwen3.5 and Gemma 4 multimodal placeholders", () => {
    const qwenRendered = renderMessages(
      "rec_qwen",
      [
        {
          role: "user",
          content: [imagePart(), { type: "text", text: "What is this?" }],
        },
        { role: "assistant", content: "A cat." },
      ],
      {
        templateRevision: "qwen3.5@1",
        train_on: "last",
        thinking: "auto",
        preserve_thinking: false,
      },
    );
    const qwenText = qwenRendered.spans.map((s) => s.text).join("");
    const qwenTrained = qwenRendered.spans
      .filter((s) => s.trained)
      .map((s) => s.text)
      .join("");
    expect(qwenText).toContain(
      "<|vision_start|><|image_pad|><|vision_end|>What is this?",
    );
    expect(qwenTrained).toContain("A cat.");
    expect(qwenRendered.total_tokens).toBeGreaterThan(500);

    const gemmaRendered = renderMessages(
      "rec_gemma",
      [
        {
          role: "user",
          content: [
            imagePart(),
            audioPart(),
            { type: "text", text: "Describe both." },
          ],
        },
        { role: "assistant", content: "Saw a cat and heard a chime." },
      ],
      {
        templateRevision: "gemma4-e@1",
        train_on: "last",
        thinking: "auto",
        preserve_thinking: false,
      },
    );
    const gemmaText = gemmaRendered.spans.map((s) => s.text).join("");
    expect(gemmaText).toContain("<|image|><|audio|>Describe both.");
    expect(gemmaRendered.total_tokens).toBeGreaterThan(750);
  });

  it("gates eval targets, strips base64 from scoring transcripts, and forwards media only to multimodal judges", async () => {
    const mmMsg = {
      role: "user" as const,
      content: [{ type: "text", text: "Look:" }, imagePart(), audioPart()],
    };
    const summary = summarizeContent(mmMsg.content);
    expect(summary).toContain("[image: image/png]");
    expect(summary).toContain("[audio: audio/wav]");
    expect(summary).not.toContain(PNG_B64);
    expect(summary).not.toContain(WAV_B64);

    const rubricItem = {
      name: "vision_check",
      kind: "judge" as const,
      weight: 1,
      prompt: "Did the assistant describe the image?",
      model: "judge-model",
    };
    const scoringInput = {
      prompt: [mmMsg],
      output: "A cat",
      reference: "A cat",
    };

    // Text-only judge gets plain string content with placeholders (zero base64)
    const textJudgeMsgs = buildJudgeMessages(rubricItem, scoringInput, [
      "text",
    ]);
    expect(typeof textJudgeMsgs[1]?.content).toBe("string");
    expect(textJudgeMsgs[1]?.content).toContain("[image: image/png]");
    expect(textJudgeMsgs[1]?.content).not.toContain(PNG_B64);

    // Multimodal vision judge gets image_url part forwarded, audio stripped
    const visionJudgeMsgs = buildJudgeMessages(rubricItem, scoringInput, [
      "text",
      "image",
    ]);
    expect(Array.isArray(visionJudgeMsgs[1]?.content)).toBe(true);
    const parts = visionJudgeMsgs[1]?.content as Array<Record<string, unknown>>;
    expect(parts.some((p) => p.type === "image_url")).toBe(true);
    expect(parts.some((p) => p.type === "input_audio")).toBe(false);

    // Eval planner rejects text-only model on image dataset and accepts vision model
    const h = await makeEvalHarness();
    try {
      await seedDataset(h.t, "eval-mm", [
        {
          schema: "grad.trajectory/1",
          messages: [
            {
              role: "user",
              content: [imagePart(), { type: "text", text: "What is this?" }],
            },
            { role: "assistant", content: "A cat." },
          ],
        },
      ]);

      const badEval = await h.t.json<{ code: string }>("/v1/evals/plan", {
        method: "POST",
        body: {
          dataset: "eval-mm",
          models: ["test/tiny-qwen3"],
          rubric: [
            { name: "exact", kind: "validator", validator: "exact_match" },
          ],
        },
      });
      expect(badEval.status).toBe(422);
      expect(badEval.body.code).toBe("unsupported_modality");

      const okEval = await h.t.json<{
        warnings: Array<{ code: string }>;
        estimated_model_calls: number;
      }>("/v1/evals/plan", {
        method: "POST",
        body: {
          dataset: "eval-mm",
          models: ["qwen/qwen3.5-2b"],
          rubric: [
            { name: "exact", kind: "validator", validator: "exact_match" },
          ],
        },
      });
      expect(okEval.status).toBe(200);
      expect(okEval.body.estimated_model_calls).toBeGreaterThanOrEqual(1);
    } finally {
      await h.close();
    }
  });
});
