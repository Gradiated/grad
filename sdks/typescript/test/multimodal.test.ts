import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";

import {
  audioPart,
  audioPartFromFile,
  Datum,
  extractMedia,
  GradUsageError,
  imagePart,
  imagePartFromFile,
  int32Tensor,
  float32Tensor,
  type MediaItem,
} from "../src/index.js";
import { FakeServer, json, makeGrad, wire } from "./helpers.js";

const PNG_BYTES = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00]);
const JPEG_BYTES = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10]);
const WEBP_BYTES = new Uint8Array([0x52, 0x49, 0x46, 0x46, 0x10, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50]);
const WAV_BYTES = new Uint8Array([0x52, 0x49, 0x46, 0x46, 0x24, 0x00, 0x00, 0x00, 0x57, 0x41, 0x56, 0x45, 0x66, 0x6d, 0x74, 0x20]);

interface Fixture {
  trainer: Record<string, unknown> & { id: string };
  ops: Record<string, Record<string, unknown> & { seq: number; type: string }>;
}
const fx = wire<Fixture>("trainer-parity.json");
const T = `/v1/trainers/${fx.trainer.id}`;

describe("multimodal helpers", () => {
  it("builds image parts from PNG, JPEG, WebP bytes and data URIs", () => {
    const png = imagePart(PNG_BYTES);
    expect(png.type).toBe("image_url");
    expect(png.image_url.url).toMatch(/^data:image\/png;base64,/);

    const jpg = imagePart(JPEG_BYTES, undefined, "low");
    expect(jpg.image_url.url).toMatch(/^data:image\/jpeg;base64,/);
    expect(jpg.image_url.detail).toBe("low");

    const webp = imagePart(WEBP_BYTES);
    expect(webp.image_url.url).toMatch(/^data:image\/webp;base64,/);

    const fromUri = imagePart(`data:image/jpg;base64,${Buffer.from(JPEG_BYTES).toString("base64")}`, "image/jpeg", "high");
    expect(fromUri.image_url.url).toMatch(/^data:image\/jpeg;base64,/);
    expect(fromUri.image_url.detail).toBe("high");
  });

  it("rejects remote URLs, bad magic bytes, empty buffers, and unsupported MIME types", () => {
    expect(() => imagePart("https://example.com/a.png")).toThrow(GradUsageError);
    expect(() => imagePart("file:///etc/passwd")).toThrow(GradUsageError);
    expect(() => imagePart(new Uint8Array())).toThrow(GradUsageError);
    expect(() => imagePart(new Uint8Array([1, 2, 3, 4]))).toThrow(GradUsageError);
    expect(() => imagePart(PNG_BYTES, "image/gif" as never)).toThrow(GradUsageError);
  });

  it("builds audio parts from WAV bytes, data URIs, and raw base64", () => {
    const fromBytes = audioPart(WAV_BYTES);
    expect(fromBytes.type).toBe("input_audio");
    expect(fromBytes.input_audio.format).toBe("wav");
    const b64 = fromBytes.input_audio.data;

    expect(audioPart(`data:audio/wav;base64,${b64}`)).toEqual(fromBytes);
    expect(audioPart(b64)).toEqual(fromBytes);
  });

  it("rejects non-WAV audio and remote audio URLs", () => {
    expect(() => audioPart("https://example.com/a.wav")).toThrow(GradUsageError);
    expect(() => audioPart("file:///tmp/a.wav")).toThrow(GradUsageError);
    expect(() => audioPart(new Uint8Array([0x49, 0x44, 0x33]))).toThrow(GradUsageError);
    expect(() => audioPart(Buffer.from("not-a-wav-file").toString("base64"))).toThrow(GradUsageError);
  });

  it("reads image and audio files from disk in Node and errors cleanly when missing", async () => {
    const dir = await mkdtemp(path.join(tmpdir(), "grad-mm-test-"));
    try {
      const pngPath = path.join(dir, "tiny.png");
      const wavPath = path.join(dir, "tiny.wav");
      await writeFile(pngPath, PNG_BYTES);
      await writeFile(wavPath, WAV_BYTES);

      const img = await imagePartFromFile(pngPath);
      expect(img.image_url.url).toMatch(/^data:image\/png;base64,/);

      const aud = await audioPartFromFile(wavPath);
      expect(aud.input_audio.format).toBe("wav");

      await expect(imagePartFromFile(path.join(dir, "missing.png"))).rejects.toThrow(GradUsageError);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it("extracts MediaItem list in left-to-right order across messages", () => {
    const img = imagePart(PNG_BYTES);
    const aud = audioPart(WAV_BYTES);
    const items = extractMedia([
      { role: "system", content: "You are helpful." },
      {
        role: "user",
        content: [{ type: "text", text: "Compare" }, img, aud],
      },
      { role: "assistant", content: "Done." },
    ]);
    expect(items).toHaveLength(2);
    expect(items[0]).toEqual({ kind: "image", mime: "image/png", data: Buffer.from(PNG_BYTES).toString("base64") });
    expect(items[1]).toEqual({ kind: "audio", mime: "audio/wav", data: Buffer.from(WAV_BYTES).toString("base64") });
  });
});

describe("multimodal Trainer / Snapshot / Datum plumbing", () => {
  it("propagates media through sample -> Datum.fromSample -> forward_backward, snapshot.sample, and render", async () => {
    const server = new FakeServer();
    const img = imagePart(PNG_BYTES);
    const expectedMedia: MediaItem[] = [{ kind: "image", mime: "image/png", data: Buffer.from(PNG_BYTES).toString("base64") }];
    const postedBodies: Record<string, Record<string, unknown>> = {};

    const trainerWire = { ...fx.trainer, modalities: ["text", "image"] };
    server.on("POST", "/v1/trainers", () => json(trainerWire, 202));
    server.on("POST", `${T}/render`, (call) => {
      postedBodies.render = JSON.parse(call.body ?? "{}") as Record<string, unknown>;
      return json({
        id: "op_render_1",
        seq: 1,
        type: "render",
        status: "done",
        result: {
          type: "render",
          data: [
            {
              tokens: int32Tensor([1, 2, 3]),
              weights: float32Tensor([0, 0, 1]),
              truncated: false,
              media: expectedMedia,
            },
          ],
        },
      });
    });
    server.on("POST", `${T}/sample`, (call) => {
      postedBodies.sample = JSON.parse(call.body ?? "{}") as Record<string, unknown>;
      return json({
        id: "op_sample_2",
        seq: 2,
        type: "sample",
        status: "done",
        result: {
          type: "sample",
          results: [
            {
              prompt_tokens: int32Tensor([1, 2]),
              reset: false,
              samples: [
                {
                  tokens: int32Tensor([3, 4]),
                  logprobs: float32Tensor([-0.1, -0.2]),
                  text: "ok",
                  finish_reason: "stop",
                },
              ],
            },
          ],
        },
      });
    });
    server.on("POST", `${T}/forward_backward`, (call) => {
      postedBodies.forward_backward = JSON.parse(call.body ?? "{}") as Record<string, unknown>;
      return json({
        id: "op_fb_3",
        seq: 3,
        type: "forward_backward",
        status: "done",
        result: { type: "forward_backward", loss: 0.42, token_count: 4, metrics: {} },
      });
    });
    server.on("POST", `${T}/snapshot`, () =>
      json({
        id: "op_snap_4",
        seq: 4,
        type: "snapshot",
        status: "done",
        result: { type: "snapshot", snapshot: { seq: 4, step: 0 } },
      }),
    );
    server.on("POST", `${T}/snapshots/4/sample`, (call) => {
      postedBodies.snapshot_sample = JSON.parse(call.body ?? "{}") as Record<string, unknown>;
      return json({
        id: "op_lane_1",
        seq: null,
        type: "sample",
        status: "done",
        result: {
          type: "sample",
          results: [
            {
              prompt_tokens: int32Tensor([10, 11]),
              reset: false,
              samples: [
                {
                  tokens: int32Tensor([12]),
                  logprobs: float32Tensor([-0.3]),
                  text: "hi",
                  finish_reason: "stop",
                },
              ],
            },
          ],
        },
      });
    });

    const { grad } = makeGrad(server, { sleep: () => new Promise((r) => setTimeout(r, 1)) });
    const trainer = await grad.trainers.create({ model: "qwen/qwen3.5-2b", maxCostUsd: 5 });
    expect(trainer.modalities).toEqual(["text", "image"]);

    const rendered = await trainer.render([{ messages: [{ role: "user", content: [img] }, { role: "assistant", content: "cat" }] }]);
    expect(rendered.data[0]?.media).toEqual(expectedMedia);

    const sampled = await trainer.sample([{ messages: [{ role: "user", content: [img, { type: "text", text: "what?" }] }] }], { maxTokens: 16 });
    const firstResult = sampled.results[0];
    expect(firstResult?.media).toEqual(expectedMedia);

    const datum = Datum.fromSample(firstResult!, firstResult!.samples[0]!);
    expect(datum.media).toEqual(expectedMedia);
    await trainer.forwardBackward([datum]);
    expect((postedBodies.forward_backward?.data as Array<{ media?: MediaItem[] }>)[0]?.media).toEqual(expectedMedia);

    const snap = trainer.snapshot();
    const laneSampled = await snap.sample([{ tokens: [10, 11], media: expectedMedia }], { maxTokens: 8 });
    expect(laneSampled.results[0]?.media).toEqual(expectedMedia);
    expect((postedBodies.snapshot_sample?.prompts as Array<{ media?: MediaItem[] }>)[0]?.media).toEqual(expectedMedia);
  });

  it("exposes modalities on SamplingClient", async () => {
    const server = new FakeServer();
    server.on("POST", "/v1/trainers", () => json({ ...fx.trainer, mode: "sample", modalities: ["text", "image", "audio"] }, 202));
    const { grad } = makeGrad(server);
    const sampler = await grad.trainers.openSampler({ model: "google/gemma-4-e2b-it", maxCostUsd: 2 });
    expect(sampler.modalities).toEqual(["text", "image", "audio"]);
  });
});
