import { expect } from "vitest";

import type { TestApp } from "./app.js";
import type { ClaimedJob, FakeWorker } from "./worker.js";

/** A little-endian tensor, as the SDKs send it. */
export const tensor = (values: number[], dtype: "int32" | "float32") => ({
  dtype,
  b64: Buffer.from(
    (dtype === "int32" ? new Int32Array(values) : new Float32Array(values))
      .buffer,
  ).toString("base64"),
});

/** A token datum of `n` tokens, weight 1 on all but the first. */
export const datum = (n: number) => ({
  tokens: tensor(
    Array.from({ length: n }, (_, i) => i + 1),
    "int32",
  ),
  weights: tensor(
    Array.from({ length: n }, (_, i) => (i === 0 ? 0 : 1)),
    "float32",
  ),
});

export interface Op {
  id: string;
  seq: number;
  status: string;
  type: string;
  result?: Record<string, unknown>;
  result_url: string | null;
  error: Record<string, unknown> | null;
  usage: { tokens: number; cost_usd: number };
}

export interface Trainer {
  id: string;
  status: string;
  step: number;
  next_seq: number;
  pending_ops: number;
  closing: boolean;
  usage: { tokens: number; cost_usd: number };
  reserved_cost_usd: number;
  last_checkpoint: string | null;
  error: string | null;
}

export type TrainerJob = ClaimedJob & {
  trainer: { id: string; applied_seq: number | null; idle_timeout_s: number };
  base: { artifact_id: string } | null;
};

export interface NextOp {
  op: {
    seq: number;
    type: string;
    request: Record<string, unknown> | null;
    request_url: string | null;
  } | null;
  close: boolean;
}

/** The trainer API and worker protocol over HTTP, for tests. */
export const trainerClient = (t: TestApp, worker: FakeWorker) => {
  const create = async (body: Record<string, unknown> = {}) => {
    const res = await t.json<Trainer>("/v1/trainers", {
      method: "POST",
      body: { model: "test/tiny-qwen3", max_cost_usd: 1, ...body },
    });
    expect(res.status, JSON.stringify(res.body)).toBe(202);

    return res.body;
  };

  const submit = (id: string, type: string, body: Record<string, unknown>) =>
    t.json<Op>(`/v1/trainers/${id}/${type}`, { method: "POST", body });

  const ready = (job: ClaimedJob, w: FakeWorker = worker) =>
    w.call(`/v1/trainer-jobs/${job.id}/ready`, {
      ...w.ref(job),
      tokenizer_repo: null,
      tokenizer_revision: null,
      template_revision: "qwen3@3",
      stop_token_ids: [151645],
    });

  const claim = async (w: FakeWorker = worker) => {
    const job = (await w.claim({ kinds: ["trainer"] })) as TrainerJob | null;
    expect(job?.kind).toBe("trainer");
    await ready(job!, w);

    return job!;
  };

  const next = (
    job: ClaimedJob,
    afterSeq: number,
    wait = 0,
    w: FakeWorker = worker,
  ) =>
    w.call<NextOp>(`/v1/trainer-jobs/${job.id}/ops/next`, {
      ...w.ref(job),
      after_seq: afterSeq,
      wait_s: wait,
    });

  const result = (
    job: ClaimedJob,
    seq: number,
    body: Record<string, unknown>,
    w: FakeWorker = worker,
  ) =>
    w.call<{ accepted: boolean }>(
      `/v1/trainer-jobs/${job.id}/ops/${seq}/result`,
      { ...w.ref(job), status: "done", tokens: 0, step: 0, ...body },
    );

  const skipped = { result: { step: 0, grad_norm: null, skipped: true } };

  const getTrainer = async (id: string) =>
    (await t.json<Trainer>(`/v1/trainers/${id}`)).body;

  const ops = async (id: string) =>
    (await t.json<{ data: Op[] }>(`/v1/trainers/${id}/ops`)).body.data;

  /** Saves a fake state bundle for the trainer at `seq`; returns its checkpoint id. */
  const saveState = async (
    job: ClaimedJob,
    seq: number,
    reason = "park",
    step = 0,
    w: FakeWorker = worker,
  ) => {
    const uploadId = await w.upload(
      job,
      "checkpoint",
      `state-${job.attempt}-${seq}-${reason}`,
    );
    const res = await w.call<{ checkpoint_id: string }>(
      `/v1/trainer-jobs/${job.id}/states`,
      { ...w.ref(job), seq, step, upload_id: uploadId, reason },
    );
    expect(res.status, JSON.stringify(res.body)).toBe(200);

    return res.body.checkpoint_id;
  };

  const park = (
    job: ClaimedJob,
    checkpointId: string,
    draining = false,
    w: FakeWorker = worker,
  ) =>
    w.call<{ parked: boolean }>(`/v1/trainer-jobs/${job.id}/park`, {
      ...w.ref(job),
      checkpoint_id: checkpointId,
      draining,
    });

  return {
    create,
    submit,
    claim,
    ready,
    next,
    result,
    skipped,
    getTrainer,
    ops,
    saveState,
    park,
  };
};
