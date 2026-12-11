import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { createModelCatalog } from "../src/catalog.js";
import {
  createMemoryOpStreamBus,
  type OpStreamBus,
} from "../src/services/op-stream-bus.js";
import {
  makeTestApp,
  TINY_MODELS_JSON,
  WORKSPACE_A,
  type TestApp,
} from "./fixtures/app.js";
import { FakeWorker, type ClaimedJob } from "./fixtures/worker.js";

const TINY_PNG = Buffer.from(
  "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de" +
    "0000000c4944415408d763f8cfc000000301010018dd8db00000000049454e44ae426082",
  "hex",
);

const makeTinyWav = (): Buffer => {
  const sr = 16000;
  const samples = 1600;
  const dataBytes = samples * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write("RIFF", 0, "ascii");
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write("WAVE", 8, "ascii");
  buf.write("fmt ", 12, "ascii");
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sr, 24);
  buf.writeUInt32LE(sr * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36, "ascii");
  buf.writeUInt32LE(dataBytes, 40);
  return buf;
};
const TINY_WAV = makeTinyWav();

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

const CATALOG_64K = JSON.stringify([
  ...JSON.parse(TINY_MODELS_JSON),
  {
    id: "test/long-qwen35",
    hf_repo: null,
    family: "llm",
    adapters: ["lora"],
    default_for: [],
    price_per_million_tokens_usd: 1,
    max_context_tokens: 65536,
    template_revision: "qwen3.5@1",
    modalities: ["text", "image"],
    calibrated_lrs: { sft: 1e-3 },
  },
  {
    id: "test/gemma4-audio",
    hf_repo: null,
    family: "llm",
    adapters: ["lora"],
    default_for: [],
    price_per_million_tokens_usd: 1,
    max_context_tokens: 32768,
    template_revision: "gemma4-e@1",
    modalities: ["text", "image", "audio"],
    calibrated_lrs: { sft: 1e-3 },
  },
]);

type TrainerJob = ClaimedJob & {
  trainer: { id: string; max_seq_len: number; mode?: string };
};

describe("p11 Wave 1B: 32K context, streaming, media uploads, hot-swap weights", () => {
  let t: TestApp;
  let worker: FakeWorker;

  beforeEach(async () => {
    t = await makeTestApp({
      catalog: createModelCatalog(CATALOG_64K),
      settings: { maxAttempts: 3 },
    });
    worker = new FakeWorker(t);
  });

  afterEach(async () => {
    await t.close();
  });

  const claimReady = async (w: FakeWorker = worker) => {
    const job = (await w.claim({ kinds: ["trainer"] })) as TrainerJob | null;
    expect(job?.kind).toBe("trainer");
    await w.call(`/v1/trainer-jobs/${job!.id}/ready`, {
      ...w.ref(job!),
      tokenizer_repo: null,
      tokenizer_revision: null,
      template_revision: "qwen3.5@1",
      stop_token_ids: [151645],
    });
    return job!;
  };

  it("uses full model max_seq_len on long-context models and rejects prompts exceeding it", async () => {
    const res = await t.json<{
      id: string;
      max_seq_len: number;
      template_revision: string | null;
    }>("/v1/trainers", {
      method: "POST",
      body: { model: "test/long-qwen35", max_cost_usd: 5 },
    });
    expect(res.status, JSON.stringify(res.body)).toBe(202);
    expect(res.body.max_seq_len).toBe(65536);
    expect(res.body.template_revision).toBe("qwen3.5@1");

    const sampleRes = await t.json("/v1/trainers/" + res.body.id + "/sample", {
      method: "POST",
      body: {
        seq: 1,
        prompts: [{ tokens: tensor([1, 2, 3], "int32") }],
        max_tokens: 40000,
      },
    });
    expect(sampleRes.status, JSON.stringify(sampleRes.body)).toBe(202);

    const tooBig = await t.json("/v1/trainers/" + res.body.id + "/sample", {
      method: "POST",
      body: {
        seq: 2,
        prompts: [{ tokens: tensor([1, 2, 3], "int32") }],
        max_tokens: 65534,
      },
    });
    expect(tooBig.status).toBe(422);
  });

  it("uploads content-addressed media (JSON + raw binary), deduplicates per workspace, enforces tenant isolation, and resolves media_urls", async () => {
    // 1. JSON PNG upload
    const upJson = await t.json<{
      id: string;
      kind: string;
      mime: string;
      size_bytes: number;
      sha256: string;
    }>("/v1/media", {
      method: "POST",
      body: {
        kind: "image",
        mime: "image/png",
        data: TINY_PNG.toString("base64"),
      },
    });
    expect(upJson.status, JSON.stringify(upJson.body)).toBe(201);
    expect(upJson.body.id).toMatch(/^med_[0-9a-f]{24}$/);
    expect(upJson.body.kind).toBe("image");
    expect(upJson.body.size_bytes).toBe(TINY_PNG.length);

    // 2. Raw binary upload of identical PNG deduplicates in same workspace
    const upBinRes = await t.request("/v1/media", {
      method: "POST",
      headers: { "content-type": "image/png" },
      body: TINY_PNG,
    });
    expect(upBinRes.status).toBe(201);
    const upBin = (await upBinRes.json()) as { id: string; sha256: string };
    expect(upBin.id).toBe(upJson.body.id);
    expect(upBin.sha256).toBe(upJson.body.sha256);

    // 3. Raw binary WAV upload
    const upWavRes = await t.request("/v1/media", {
      method: "POST",
      headers: { "content-type": "audio/wav" },
      body: TINY_WAV,
    });
    expect(upWavRes.status).toBe(201);
    const upWav = (await upWavRes.json()) as {
      id: string;
      kind: string;
      mime: string;
    };
    expect(upWav.kind).toBe("audio");
    expect(upWav.mime).toBe("audio/wav");

    // 4. GET metadata
    const getOk = await t.json<{ id: string }>(`/v1/media/${upJson.body.id}`);
    expect(getOk.status).toBe(200);
    expect(getOk.body.id).toBe(upJson.body.id);

    // 5. Validation errors: bad magic, unsupported content-type, missing scope
    const badMagic = await t.request("/v1/media", {
      method: "POST",
      headers: { "content-type": "image/png" },
      body: Buffer.from("not-a-png"),
    });
    expect(badMagic.status).toBe(422);

    const badCt = await t.request("/v1/media", {
      method: "POST",
      headers: { "content-type": "video/mp4" },
      body: Buffer.from("fake"),
    });
    expect(badCt.status).toBe(422);

    const readOnlyKey = await t.mintKey(WORKSPACE_A, ["runs:read"]);
    const forbidden = await t.json("/v1/media", {
      method: "POST",
      token: readOnlyKey,
      body: {
        kind: "image",
        mime: "image/png",
        data: TINY_PNG.toString("base64"),
      },
    });
    expect(forbidden.status).toBe(403);

    // 6. Multi-tenant isolation: workspace B gets distinct id & cannot read workspace A's media
    const wsBKey = await t.mintKey("ws_b", ["runs:write", "runs:read"]);
    const getCross = await t.json(`/v1/media/${upJson.body.id}`, {
      token: wsBKey,
    });
    expect(getCross.status).toBe(404);

    const upB = await t.json<{ id: string }>("/v1/media", {
      method: "POST",
      token: wsBKey,
      body: {
        kind: "image",
        mime: "image/png",
        data: TINY_PNG.toString("base64"),
      },
    });
    expect(upB.status).toBe(201);
    expect(upB.body.id).not.toBe(upJson.body.id);

    // 7. Use media_id in trainer sample & forward_backward; verify media_urls presigned on nextOp
    const tr = await t.json<{ id: string }>("/v1/trainers", {
      method: "POST",
      body: { model: "test/gemma4-audio", max_cost_usd: 5 },
    });
    expect(tr.status).toBe(202);
    const job = await claimReady();

    // Cross-workspace media_id rejected with 404 media_not_found
    const crossRef = await t.json(`/v1/trainers/${tr.body.id}/sample`, {
      method: "POST",
      body: {
        seq: 1,
        prompts: [
          {
            messages: [
              {
                role: "user",
                content: [
                  {
                    type: "image_url",
                    image_url: { url: `grad://media/${upB.body.id}` },
                  },
                  { type: "text", text: "what is this?" },
                ],
              },
            ],
          },
        ],
        max_tokens: 16,
      },
    });
    expect(crossRef.status).toBe(404);

    // Kind mismatch rejected with 422 (referencing audio media_id as image_url)
    const kindMismatch = await t.json(`/v1/trainers/${tr.body.id}/sample`, {
      method: "POST",
      body: {
        seq: 1,
        prompts: [
          {
            messages: [
              {
                role: "user",
                content: [
                  {
                    type: "image_url",
                    image_url: { url: `grad://media/${upWav.id}` },
                  },
                ],
              },
            ],
          },
        ],
        max_tokens: 16,
      },
    });
    expect(kindMismatch.status).toBe(422);

    // Valid sample using both grad://media/ image and input_audio.media_id
    const okSample = await t.json<{ id: string }>(
      `/v1/trainers/${tr.body.id}/sample`,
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
                    {
                      type: "image_url",
                      image_url: { url: `grad://media/${upJson.body.id}` },
                    },
                    {
                      type: "input_audio",
                      input_audio: { media_id: upWav.id, format: "wav" },
                    },
                    { type: "text", text: "describe" },
                  ],
                },
              ],
            },
          ],
          max_tokens: 16,
        },
      },
    );
    expect(okSample.status, JSON.stringify(okSample.body)).toBe(202);

    const next = await worker.call<{
      op: { id: string; media_urls?: Record<string, string> } | null;
    }>(`/v1/trainer-jobs/${job.id}/ops/next`, {
      ...worker.ref(job),
      after_seq: 0,
      wait_s: 0,
    });
    expect(next.status).toBe(200);
    expect(next.body.op?.id).toBe(okSample.body.id);
    expect(next.body.op?.media_urls?.[upJson.body.id]).toBeTruthy();
    expect(next.body.op?.media_urls?.[upWav.id]).toBeTruthy();

    // Presigned media URL actually downloads the exact PNG bytes from S3!
    const dl = await t.request(next.body.op!.media_urls![upJson.body.id]!);
    expect(dl.status).toBe(200);
    expect(Buffer.from(await dl.arrayBuffer()).equals(TINY_PNG)).toBe(true);
  });

  it("streams token deltas over SSE, supports Last-Event-ID resume, terminates on done/error, and never coalesces stream ops", async () => {
    const tr = await t.json<{ id: string }>("/v1/trainers", {
      method: "POST",
      body: { model: "test/tiny-qwen3", max_cost_usd: 5 },
    });
    expect(tr.status).toBe(202);
    const job = await claimReady();

    // Submit a streaming sample op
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

    // Claim the op on worker
    const next = await worker.call<{ op: { id: string; seq: number } | null }>(
      `/v1/trainer-jobs/${job.id}/ops/next`,
      { ...worker.ref(job), after_seq: 0, wait_s: 0 },
    );
    expect(next.body.op?.id).toBe(opId);

    // Post chunk batches (including idempotent duplicate start_seq)
    const c1 = await worker.call<{ accepted: number }>(
      `/v1/trainer-jobs/${job.id}/ops/${opId}/chunks`,
      {
        ...worker.ref(job),
        start_seq: 1,
        chunks: [
          {
            index: 0,
            delta_tokens: [10, 11],
            delta_text: "Hel",
            delta_logprobs: [-0.1, -0.2],
          },
          {
            index: 0,
            delta_tokens: [12],
            delta_text: "lo",
            delta_logprobs: [-0.05],
          },
        ],
      },
    );
    expect(c1.status, JSON.stringify(c1.body)).toBe(200);
    expect(c1.body.accepted).toBe(2);

    // Duplicate start_seq is idempotent (ON CONFLICT DO NOTHING)
    const c1Dup = await worker.call<{ accepted: number }>(
      `/v1/trainer-jobs/${job.id}/ops/${opId}/chunks`,
      {
        ...worker.ref(job),
        start_seq: 1,
        chunks: [{ index: 0, delta_tokens: [10, 11], delta_text: "Hel" }],
      },
    );
    expect(c1Dup.status).toBe(200);

    // Wrong lease rejected
    const badLease = await worker.call(
      `/v1/trainer-jobs/${job.id}/ops/${opId}/chunks`,
      {
        worker_id: "wrong-worker",
        attempt: 99,
        start_seq: 3,
        chunks: [{ index: 0, delta_tokens: [13], delta_text: "!" }],
      },
    );
    expect(badLease.status).toBe(409);

    // Complete the op with final result
    const doneRes = await worker.call(
      `/v1/trainer-jobs/${job.id}/ops/1/result`,
      {
        ...worker.ref(job),
        status: "done",
        step: 0,
        tokens: 5,
        compute_ms: 12,
        result: {
          results: [
            {
              prompt_tokens: tensor([1, 2], "int32"),
              reset: false,
              samples: [
                {
                  tokens: tensor([10, 11, 12], "int32"),
                  logprobs: tensor([-0.1, -0.2, -0.05], "float32"),
                  text: "Hello",
                  finish_reason: "stop",
                  message: { role: "assistant", content: "Hello" },
                  parsed: true,
                },
              ],
            },
          ],
        },
      },
    );
    expect(doneRes.status).toBe(200);

    // Stream the op from start -> receives both deltas + done with final TrainerOp
    const sseRes = await t.request(
      `/v1/trainers/${tr.body.id}/ops/${opId}/stream`,
    );
    expect(sseRes.status).toBe(200);
    expect(sseRes.headers.get("content-type")).toContain("text/event-stream");
    expect(sseRes.headers.get("cache-control")).toBe("no-store");
    expect(sseRes.headers.get("x-accel-buffering")).toBe("no");
    const frames = parseSse(await sseRes.text());
    expect(frames.map((f) => f.event)).toEqual(["delta", "delta", "done"]);
    expect((frames[0]!.data as { delta_text: string }).delta_text).toBe("Hel");
    expect((frames[1]!.data as { delta_text: string }).delta_text).toBe("lo");
    expect((frames[2]!.data as { status: string }).status).toBe("done");

    // Resume via Last-Event-ID: 1 -> skips seq 1, gets seq 2 + done
    const resumeRes = await t.request(
      `/v1/trainers/${tr.body.id}/ops/${opId}/stream`,
      {
        headers: { "last-event-id": "1" },
      },
    );
    const resumeFrames = parseSse(await resumeRes.text());
    expect(resumeFrames.map((f) => f.event)).toEqual(["delta", "done"]);
    expect(resumeFrames[0]!.id).toBe("2");

    // Failed op emits event: error
    const subFail = await t.json<{ id: string }>(
      `/v1/trainers/${tr.body.id}/sample`,
      {
        method: "POST",
        body: {
          seq: 2,
          prompts: [{ tokens: tensor([1, 2], "int32") }],
          max_tokens: 4,
          stream: true,
        },
      },
    );
    await worker.call(`/v1/trainer-jobs/${job.id}/ops/next`, {
      ...worker.ref(job),
      after_seq: 1,
      wait_s: 0,
    });
    await worker.call(`/v1/trainer-jobs/${job.id}/ops/2/result`, {
      ...worker.ref(job),
      status: "failed",
      step: 0,
      tokens: 0,
      compute_ms: 1,
      error: { code: "op_failed", message: "boom" },
    });
    const failSse = await t.request(
      `/v1/trainers/${tr.body.id}/ops/${subFail.body.id}/stream`,
    );
    const failFrames = parseSse(await failSse.text());
    expect(failFrames.map((f) => f.event)).toEqual(["error"]);

    // Sample-lane streaming ops are NEVER coalesced in claimSamples!
    const snap = await t.json<{ seq: number }>(
      `/v1/trainers/${tr.body.id}/snapshot`,
      {
        method: "POST",
        body: { seq: 3 },
      },
    );
    await worker.call(`/v1/trainer-jobs/${job.id}/ops/next`, {
      ...worker.ref(job),
      after_seq: 2,
      wait_s: 0,
    });
    await worker.call(`/v1/trainer-jobs/${job.id}/ops/3/result`, {
      ...worker.ref(job),
      status: "done",
      step: 0,
      tokens: 0,
      compute_ms: 1,
      result: { snapshot: { seq: snap.body.seq, step: 0 } },
    });
    const s1 = await t.json(
      `/v1/trainers/${tr.body.id}/snapshots/${snap.body.seq}/sample`,
      {
        method: "POST",
        body: {
          request_key: "stream-1",
          prompts: [{ tokens: tensor([1, 2], "int32") }],
          max_tokens: 8,
          stream: true,
        },
      },
    );
    const s2 = await t.json(
      `/v1/trainers/${tr.body.id}/snapshots/${snap.body.seq}/sample`,
      {
        method: "POST",
        body: {
          request_key: "stream-2",
          prompts: [{ tokens: tensor([1, 2], "int32") }],
          max_tokens: 8,
          stream: true,
        },
      },
    );
    expect(s1.status).toBe(202);
    expect(s2.status).toBe(202);
    const claimed1 = await worker.call<{ ops: Array<{ id: string }> }>(
      `/v1/trainer-jobs/${job.id}/samples/claim`,
      { ...worker.ref(job), max_tokens: 100000, gather_ms: 0 },
    );
    expect(claimed1.body.ops.length).toBe(1);
    const claimed2 = await worker.call<{ ops: Array<{ id: string }> }>(
      `/v1/trainer-jobs/${job.id}/samples/claim`,
      { ...worker.ref(job), max_tokens: 100000, gather_ms: 0 },
    );
    expect(claimed2.body.ops.length).toBe(1);
  });

  it("hot-swaps checkpoint & artifact weights on mode:'sample' sessions and enforces validation rules", async () => {
    // 1. Create a train session and save a checkpoint + export an artifact on test/tiny-qwen3
    const trainTr = await t.json<{ id: string }>("/v1/trainers", {
      method: "POST",
      body: { model: "test/tiny-qwen3", max_cost_usd: 5 },
    });
    expect(trainTr.status).toBe(202);
    const trainJob = await claimReady();

    // Hot-swap checkpoint weights rejected on mode:'train'
    const rejectTrain = await t.json<{ code: string }>(
      `/v1/trainers/${trainTr.body.id}/sample`,
      {
        method: "POST",
        body: {
          seq: 1,
          prompts: [{ tokens: tensor([1, 2], "int32") }],
          max_tokens: 4,
          weights: "checkpoint:chk_nonexistent",
        },
      },
    );
    expect(rejectTrain.status).toBe(422);
    expect(rejectTrain.body.code).toBe("invalid_weights");

    // Save state -> creates a checkpoint
    const saveSub = await t.json<{ seq: number }>(
      `/v1/trainers/${trainTr.body.id}/save_state`,
      {
        method: "POST",
        body: { seq: 1, name: "step-1", ttl_s: 300 },
      },
    );
    expect(saveSub.status).toBe(202);
    await worker.call(`/v1/trainer-jobs/${trainJob.id}/ops/next`, {
      ...worker.ref(trainJob),
      after_seq: 0,
      wait_s: 0,
    });
    const chkUploadId = await worker.upload(
      trainJob,
      "checkpoint",
      Buffer.from("fake-tar"),
    );
    const stateSaved = await worker.call<{ checkpoint_id: string }>(
      `/v1/trainer-jobs/${trainJob.id}/states`,
      {
        ...worker.ref(trainJob),
        seq: 1,
        step: 1,
        upload_id: chkUploadId,
        reason: "save_state",
        name: "step-1",
        ttl_s: 300,
      },
    );
    expect(stateSaved.status).toBe(200);
    const checkpointId = stateSaved.body.checkpoint_id;
    await worker.call(`/v1/trainer-jobs/${trainJob.id}/ops/1/result`, {
      ...worker.ref(trainJob),
      status: "done",
      step: 1,
      tokens: 0,
      compute_ms: 1,
      checkpoint_id: checkpointId,
    });

    // Export -> creates an artifact
    const expSub = await t.json<{ id: string; seq: number }>(
      `/v1/trainers/${trainTr.body.id}/export`,
      {
        method: "POST",
        body: { seq: 2 },
      },
    );
    expect(expSub.status).toBe(202);
    await worker.call(`/v1/trainer-jobs/${trainJob.id}/ops/next`, {
      ...worker.ref(trainJob),
      after_seq: 1,
      wait_s: 0,
    });
    const artUploadId = await worker.upload(
      trainJob,
      "artifact",
      Buffer.from("fake-art"),
    );
    await worker.call(`/v1/trainer-jobs/${trainJob.id}/ops/2/result`, {
      ...worker.ref(trainJob),
      status: "done",
      step: 1,
      tokens: 0,
      compute_ms: 1,
      upload_id: artUploadId,
      manifest: {
        kind: "final",
        format: "peft_lora",
        base_model: "test/tiny-qwen3",
      },
    });
    const expOp = await t.json<{ result: { artifact: { id: string } } }>(
      `/v1/trainers/${trainTr.body.id}/ops/${expSub.body.id}`,
    );
    const artifactId = expOp.body.result.artifact.id;

    // 2. Create a warm mode:'sample' session on the SAME base model
    const sampleTr = await t.json<{ id: string }>("/v1/trainers", {
      method: "POST",
      body: { model: "test/tiny-qwen3", mode: "sample", max_cost_usd: 5 },
    });
    expect(sampleTr.status).toBe(202);
    const worker2 = new FakeWorker(t, "worker-2");
    const sampleJob = await claimReady(worker2);
    expect(sampleJob.id).toBe(sampleTr.body.id);

    // Hot-swap checkpoint:<id>
    const hsChk = await t.json<{ id: string; seq: number; status: string }>(
      `/v1/trainers/${sampleTr.body.id}/sample`,
      {
        method: "POST",
        body: {
          seq: 1,
          prompts: [{ tokens: tensor([1, 2], "int32") }],
          max_tokens: 4,
          weights: `checkpoint:${checkpointId}`,
        },
      },
    );
    expect(hsChk.status, JSON.stringify(hsChk.body)).toBe(202);
    expect(hsChk.body.seq, JSON.stringify(hsChk.body)).toBe(1);

    const nextChk = await worker2.call<{
      op: {
        id: string;
        adapter_key?: string | null;
        adapter_url?: string | null;
        adapter_format?: string | null;
      } | null;
    }>(`/v1/trainer-jobs/${sampleJob.id}/ops/next`, {
      ...worker2.ref(sampleJob),
      after_seq: 0,
      wait_s: 0,
    });
    expect(nextChk.status, JSON.stringify(nextChk.body)).toBe(200);
    expect(nextChk.body.op?.adapter_key, JSON.stringify(nextChk.body)).toBe(
      `checkpoint:${checkpointId}`,
    );
    expect(nextChk.body.op?.adapter_url).toBeTruthy();
    expect(nextChk.body.op?.adapter_format).toBe("trainer_state");

    // Hot-swap artifact:<id>
    const hsArt = await t.json<{ id: string }>(
      `/v1/trainers/${sampleTr.body.id}/sample`,
      {
        method: "POST",
        body: {
          seq: 2,
          prompts: [{ tokens: tensor([1, 2], "int32") }],
          max_tokens: 4,
          weights: `artifact:${artifactId}`,
        },
      },
    );
    expect(hsArt.status, JSON.stringify(hsArt.body)).toBe(202);
    const nextArt = await worker2.call<{
      op: {
        id: string;
        adapter_key?: string | null;
        adapter_url?: string | null;
        adapter_format?: string | null;
      } | null;
    }>(`/v1/trainer-jobs/${sampleJob.id}/ops/next`, {
      ...worker2.ref(sampleJob),
      after_seq: 1,
      wait_s: 0,
    });
    expect(nextArt.body.op?.adapter_key).toBe(`artifact:${artifactId}`);
    expect(nextArt.body.op?.adapter_url).toBeTruthy();
    expect(nextArt.body.op?.adapter_format).toBe("peft_lora");

    // Incompatible base_model rejected with 422 incompatible_base_model
    const otherModelTr = await t.json<{ id: string }>("/v1/trainers", {
      method: "POST",
      body: {
        model: "test/tiny-qwen3-teacher",
        mode: "sample",
        max_cost_usd: 5,
      },
    });
    expect(otherModelTr.status).toBe(202);
    const badBase = await t.json<{ code: string }>(
      `/v1/trainers/${otherModelTr.body.id}/sample`,
      {
        method: "POST",
        body: {
          seq: 1,
          prompts: [{ tokens: tensor([1, 2], "int32") }],
          max_tokens: 4,
          weights: `checkpoint:${checkpointId}`,
        },
      },
    );
    expect(badBase.status).toBe(422);
    expect(badBase.body.code).toBe("incompatible_base_model");

    // Cross-workspace checkpoint rejected with 404
    const wsBKey = await t.mintKey("ws_b", ["runs:write", "runs:read"]);
    const wsBSampleTr = await t.json<{ id: string }>("/v1/trainers", {
      method: "POST",
      token: wsBKey,
      body: { model: "test/tiny-qwen3", mode: "sample", max_cost_usd: 5 },
    });
    expect(wsBSampleTr.status).toBe(202);
    const crossChk = await t.json(
      `/v1/trainers/${wsBSampleTr.body.id}/sample`,
      {
        method: "POST",
        token: wsBKey,
        body: {
          seq: 1,
          prompts: [{ tokens: tensor([1, 2], "int32") }],
          max_tokens: 4,
          weights: `checkpoint:${checkpointId}`,
        },
      },
    );
    expect(crossChk.status).toBe(404);

    // Expired checkpoint rejected with 410 checkpoint_expired
    t.clock.advance(400_000);
    const expiredRes = await t.json<{ code: string }>(
      `/v1/trainers/${sampleTr.body.id}/sample`,
      {
        method: "POST",
        body: {
          seq: 3,
          prompts: [{ tokens: tensor([1, 2], "int32") }],
          max_tokens: 4,
          weights: `checkpoint:${checkpointId}`,
        },
      },
    );
    expect(expiredRes.status).toBe(410);
    expect(expiredRes.body.code).toBe("checkpoint_expired");
  });

  it("drains all buffered and delayed trailing chunks before emitting SSE done on fast completion", async () => {
    // 1. Partial-batch drain: bus returns at most 2 entries per read even when 5 deltas + eof exist.
    const inner = createMemoryOpStreamBus({ readCount: 2 });
    let holdTrailing: (() => void) | null = null;
    const delayedBus: OpStreamBus = {
      append: async (opId, chunks, opts) => {
        if (chunks.some((c) => c.eof) && holdTrailing) {
          await new Promise<void>((resolve) => {
            const release = holdTrailing!;
            holdTrailing = null;
            setTimeout(() => {
              release();
              resolve();
            }, 35);
          });
        }

        return inner.append(opId, chunks, opts);
      },
      read: (opId, afterId, blockMs, signal) =>
        inner.read(opId, afterId, blockMs, signal),
      close: () => inner.close(),
    };

    const app2 = await makeTestApp({
      catalog: createModelCatalog(CATALOG_64K),
      opStreamBus: delayedBus,
    });
    const w2 = new FakeWorker(app2);
    try {
      const tr = await app2.json<{ id: string }>("/v1/trainers", {
        method: "POST",
        body: { model: "test/tiny-qwen3", max_cost_usd: 5 },
      });
      expect(tr.status).toBe(202);
      const job = (await w2.claim({ kinds: ["trainer"] })) as TrainerJob;
      await w2.call(`/v1/trainer-jobs/${job.id}/ready`, {
        ...w2.ref(job),
        tokenizer_repo: null,
        tokenizer_revision: null,
        template_revision: "qwen3@3",
        stop_token_ids: [151645],
      });

      const sub = await app2.json<{ id: string }>(
        `/v1/trainers/${tr.body.id}/sample`,
        {
          method: "POST",
          body: {
            seq: 1,
            prompts: [{ tokens: tensor([1, 2], "int32") }],
            max_tokens: 16,
            stream: true,
          },
        },
      );
      const opId = sub.body.id;
      await w2.call(`/v1/trainer-jobs/${job.id}/ops/next`, {
        ...w2.ref(job),
        after_seq: 0,
        wait_s: 0,
      });

      // Post initial 3 chunks.
      await w2.call(`/v1/trainer-jobs/${job.id}/ops/${opId}/chunks`, {
        ...w2.ref(job),
        start_seq: 1,
        chunks: [
          { index: 0, delta_tokens: [10], delta_text: "A" },
          { index: 0, delta_tokens: [11], delta_text: "B" },
          { index: 0, delta_tokens: [12], delta_text: "C" },
        ],
      });

      // Simulate fast completion race: Postgres commits op.status="done" BEFORE
      // trailing chunks ("D", "E") and eof land in opStreamBus 35ms later.
      holdTrailing = () => {
        void inner.append(
          opId,
          [
            { index: 0, delta_tokens: [13], delta_text: "D" },
            { index: 0, delta_tokens: [14], delta_text: "E", done: true },
          ],
          { startSeq: 4 },
        );
      };

      const donePromise = w2.call(`/v1/trainer-jobs/${job.id}/ops/1/result`, {
        ...w2.ref(job),
        status: "done",
        step: 0,
        tokens: 7,
        compute_ms: 5,
        result: {
          results: [
            {
              prompt_tokens: tensor([1, 2], "int32"),
              reset: false,
              samples: [
                {
                  tokens: tensor([10, 11, 12, 13, 14], "int32"),
                  logprobs: tensor([-0.1, -0.1, -0.1, -0.1, -0.1], "float32"),
                  text: "ABCDE",
                  finish_reason: "stop",
                  message: { role: "assistant", content: "ABCDE" },
                  parsed: true,
                },
              ],
            },
          ],
        },
      });

      // Open SSE stream immediately while Postgres has already marked done and trailing chunks are in flight.
      await new Promise((r) => setTimeout(r, 10));
      const sseRes = await app2.request(
        `/v1/trainers/${tr.body.id}/ops/${opId}/stream`,
      );
      await donePromise;
      const frames = parseSse(await sseRes.text());
      expect(frames.map((f) => f.event)).toEqual([
        "delta",
        "delta",
        "delta",
        "delta",
        "delta",
        "done",
      ]);
      expect(
        frames
          .slice(0, 5)
          .map((f) => (f.data as { delta_text: string }).delta_text)
          .join(""),
      ).toBe("ABCDE");
    } finally {
      await app2.close();
    }
  });
});
