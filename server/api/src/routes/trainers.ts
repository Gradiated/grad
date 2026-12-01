import { createRoute, type OpenAPIHono, z } from "@hono/zod-openapi";
import { streamSSE, type SSEStreamingApi } from "hono/streaming";

import {
  CloseTrainerRequestSchema,
  MAX_TRAINER_SEQ,
  CreateTrainerRequestSchema,
  ExportRequestSchema,
  ForwardBackwardRequestSchema,
  ForwardRequestSchema,
  LogTrainerMetricsRequestSchema,
  NextOpRequestSchema,
  NextOpResponseSchema,
  OpResultRequestSchema,
  OpResultResponseSchema,
  OptimStepRequestSchema,
  OpWaitQuerySchema,
  PageQuerySchema,
  pageOf,
  ParkRequestSchema,
  ParkResponseSchema,
  PostOpChunksRequestSchema,
  PostOpChunksResponseSchema,
  RenderRequestSchema,
  SampleRequestSchema,
  SampleClaimRequestSchema,
  SampleClaimResponseSchema,
  SampleResultRequestSchema,
  SaveStateRequestSchema,
  SearchQuerySchema,
  SnapshotRequestSchema,
  SnapshotSampleRequestSchema,
  SnapshotSchema,
  WaitOpsRequestSchema,
  TrainerCheckpointRequestSchema,
  TrainerCheckpointResponseSchema,
  TrainerMetricPointSchema,
  TrainerOpSchema,
  TrainerReadyRequestSchema,
  TrainerSchema,
} from "../contracts.js";
import type { AppDependencies } from "../deps.js";
import { idempotencyOf, replayAware } from "../idempotency.js";
import { conflict, invalid } from "../errors.js";
import { jobKindOf } from "../ids.js";
import type { Services } from "../services/index.js";
import {
  DEFAULT_OP_STREAM_READ_COUNT,
  isValidRedisStreamId,
} from "../services/op-stream-bus.js";
import {
  defaultErrors,
  IdParamSchema,
  jsonBody,
  jsonResponse,
  optionalJson,
  requireScope,
  workspaceOf,
  type AppEnv,
} from "./helpers.js";
import { createSseLimits } from "./sse-limits.js";

const OPS = [
  [
    "forward_backward",
    ForwardBackwardRequestSchema,
    "Add the gradient of a loss over a batch (gradients accumulate until optim_step)",
  ],
  [
    "forward",
    ForwardRequestSchema,
    "Per-token log-probs of a batch (current, base or initial weights); no gradient",
  ],
  [
    "optim_step",
    OptimStepRequestSchema,
    "One AdamW step from the accumulated gradients",
  ],
  [
    "sample",
    SampleRequestSchema,
    "Sample from the current weights, in op order",
  ],
  [
    "save_state",
    SaveStateRequestSchema,
    "Save the weights, optimizer, pending gradients and step as a checkpoint",
  ],
  [
    "export",
    ExportRequestSchema,
    "Release the current adapter as a peft_lora artifact",
  ],
  [
    "render",
    RenderRequestSchema,
    "Render chats with the base's chat template: the exact tokens and weights a messages datum trains",
  ],
  [
    "snapshot",
    SnapshotRequestSchema,
    "Freeze the adapter as a snapshot to sample from while training goes on",
  ],
] as const;

const camel = (s: string): string =>
  s.replace(/_([a-z])/g, (_, c: string) => c.toUpperCase());

const OpParamSchema = z.object({
  id: z.string().min(1).max(200),
  op_id: z.string().min(1).max(200),
});

const SnapshotParamSchema = z.object({
  id: z.string().min(1).max(200),
  seq: z.coerce.number().int().min(1).max(MAX_TRAINER_SEQ),
});

const OP_STREAM_BLOCK_MS = 2_000;
const OP_STREAM_KEEPALIVE_MS = 15_000;

const parseLastEventId = (
  header: string | undefined,
): { cursor: string; skipCount: number } => {
  const trimmed = header?.trim() ?? "";
  if (!trimmed || trimmed === "0" || trimmed === "0-0") {
    return { cursor: "0-0", skipCount: 0 };
  }
  if (isValidRedisStreamId(trimmed)) {
    return { cursor: trimmed, skipCount: 0 };
  }
  if (/^\d+$/.test(trimmed)) {
    const parsed = Number.parseInt(trimmed, 10);
    if (Number.isSafeInteger(parsed) && parsed > 0) {
      return { cursor: "0-0", skipCount: parsed };
    }
  }

  return { cursor: "0-0", skipCount: 0 };
};

export const registerTrainerRoutes = (
  app: OpenAPIHono<AppEnv>,
  deps: AppDependencies,
  services: Services,
): void => {
  const tags = ["Trainers"];
  const reserveStream = createSseLimits(deps.settings.sseStreamsPerKey);

  const streamOp = async (
    stream: SSEStreamingApi,
    workspaceId: string,
    trainerId: string,
    opId: string,
    resume: { cursor: string; skipCount: number },
    reqSignal: AbortSignal,
  ): Promise<void> => {
    const abort = new AbortController();
    const stop = () => abort.abort();
    reqSignal.addEventListener("abort", stop, { once: true });
    stream.onAbort(stop);
    let cursor = resume.cursor;
    let skipCount = resume.skipCount;
    let sawEof = false;
    let terminalDrainDeadline: number | null = null;
    let lastWriteAt = Date.now();
    try {
      while (!abort.signal.aborted) {
        const pollTimeoutMs =
          terminalDrainDeadline !== null
            ? Math.max(0, terminalDrainDeadline - Date.now())
            : OP_STREAM_BLOCK_MS;
        const step = await services.trainers.pollOpStream(
          workspaceId,
          trainerId,
          opId,
          cursor,
          pollTimeoutMs,
          abort.signal,
        );
        for (const entry of step.entries) {
          if (abort.signal.aborted) return;
          cursor = entry.id;
          if (entry.chunk.eof) {
            sawEof = true;
            continue;
          }
          if (skipCount > 0) {
            skipCount -= 1;
            continue;
          }
          await stream.writeSSE({
            event: "delta",
            id: entry.id,
            data: JSON.stringify(entry.chunk),
          });
          lastWriteAt = Date.now();
        }
        if (step.terminal && step.op) {
          if (step.entries.length >= DEFAULT_OP_STREAM_READ_COUNT) {
            // Drain any remaining entries before emitting the terminal frame.
            continue;
          }
          if (!sawEof && !step.busError) {
            if (terminalDrainDeadline === null) {
              terminalDrainDeadline = Date.now() + 300;
            }
            if (step.entries.length > 0) {
              // More chunks or the eof marker may still be buffered/in-flight.
              continue;
            }
          }
          if (step.op.status === "failed" || step.op.error) {
            await stream.writeSSE({
              event: "error",
              data: JSON.stringify(
                step.op.error ?? {
                  code: "op_failed",
                  message: "The op failed.",
                },
              ),
            });
          } else {
            await stream.writeSSE({
              event: "done",
              data: JSON.stringify(step.op),
            });
          }
          return;
        }
        if (
          step.entries.length === 0 &&
          !abort.signal.aborted &&
          Date.now() - lastWriteAt >= OP_STREAM_KEEPALIVE_MS
        ) {
          await stream.write(": keepalive\n\n");
          lastWriteAt = Date.now();
        }
      }
    } finally {
      reqSignal.removeEventListener("abort", stop);
    }
  };

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/trainers",
      operationId: "createTrainer",
      summary: "Start a trainer: a LoRA on one GPU that you drive op by op",
      tags,
      request: jsonBody(CreateTrainerRequestSchema),
      responses: {
        202: jsonResponse(TrainerSchema, "The trainer, queued for a GPU."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const workspaceId = workspaceOf(c, "runs:write");
      const body = c.req.valid("json");
      if (body.model) {
        const entry = deps.catalog.find(body.model);
        if (entry?.family === "encoder") {
          throw invalid(
            "trainer_unsupported_model",
            `Model '${entry.id}' is an embedding encoder; the interactive Trainer API only supports causal LMs. Use EmbeddingRecipe to fine-tune encoders.`,
          );
        }
      }
      const created = await services.trainers.create(
        workspaceId,
        body,
        await idempotencyOf(c),
      );

      return c.json(replayAware(c, created), 202);
    },
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/trainers",
      operationId: "listTrainers",
      summary: "List trainers (newest first)",
      tags,
      request: { query: PageQuerySchema.extend({ q: SearchQuerySchema }) },
      responses: {
        200: jsonResponse(pageOf(TrainerSchema), "Trainers."),
        ...defaultErrors,
      },
    }),
    async (c) =>
      c.json(
        await services.trainers.list(
          workspaceOf(c, "runs:read"),
          c.req.valid("query"),
        ),
        200,
      ),
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/trainers/{id}",
      operationId: "getTrainer",
      summary: "Get a trainer",
      tags,
      request: { params: IdParamSchema },
      responses: {
        200: jsonResponse(TrainerSchema, "The trainer."),
        ...defaultErrors,
      },
    }),
    async (c) =>
      c.json(
        await services.trainers.get(
          workspaceOf(c, "runs:read"),
          c.req.valid("param").id,
        ),
        200,
      ),
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/trainers/{id}/metrics",
      operationId: "logTrainerMetrics",
      summary:
        "Log client-side scalar metrics (e.g. mean_reward, mean_turns) for a trainer step",
      tags,
      request: {
        params: IdParamSchema,
        ...jsonBody(LogTrainerMetricsRequestSchema),
      },
      responses: {
        201: jsonResponse(TrainerMetricPointSchema, "Logged metrics point."),
        ...defaultErrors,
      },
    }),
    async (c) =>
      c.json(
        await services.trainers.logMetrics(
          workspaceOf(c, "runs:write"),
          c.req.valid("param").id,
          c.req.valid("json"),
        ),
        201,
      ),
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/trainers/{id}/close",
      operationId: "closeTrainer",
      summary:
        "Close a trainer: run the ops already submitted (or fail them with abort), save the final state, release the GPU",
      tags,
      request: {
        params: IdParamSchema,
        ...jsonBody(CloseTrainerRequestSchema, false),
      },
      responses: {
        200: jsonResponse(TrainerSchema, "The trainer (closing or closed)."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const workspaceId = workspaceOf(c, "runs:write");
      const body = await optionalJson(c, CloseTrainerRequestSchema);

      return c.json(
        await services.trainers.close(
          workspaceId,
          c.req.valid("param").id,
          body.abort,
        ),
        200,
      );
    },
  );

  for (const [type, schema, summary] of OPS) {
    app.openapi(
      createRoute({
        method: "post",
        path: `/v1/trainers/{id}/${type}`,
        operationId: camel(`trainer_${type}`),
        summary,
        tags,
        request: { params: IdParamSchema, ...jsonBody(schema) },
        responses: {
          200: jsonResponse(
            TrainerOpSchema,
            "A resend: the op this seq created.",
          ),
          202: jsonResponse(TrainerOpSchema, "Queued: the op (its future)."),
          ...defaultErrors,
        },
      }),
      async (c) => {
        const workspaceId = workspaceOf(c, "runs:write");
        const body = c.req.valid("json") as { seq: number } & Record<
          string,
          unknown
        >;
        const { op, created } = await services.trainers.submit(
          workspaceId,
          c.req.valid("param").id,
          type,
          body,
          await c.req.text(),
        );

        return c.json(op, created ? 202 : 200);
      },
    );
  }

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/trainers/{id}/ops",
      operationId: "listTrainerOps",
      summary:
        "List a trainer's ops (newest first), or with after_seq the finished ones after it, in order, waiting for the first",
      tags,
      request: {
        params: IdParamSchema,
        query: PageQuerySchema.extend({
          after_seq: z.coerce
            .number()
            .int()
            .min(0)
            .max(MAX_TRAINER_SEQ)
            .optional()
            .openapi({
              description:
                "Only finished ops after this seq, ascending; with `wait`, answers once the first is done (one long-poll resolves every future).",
            }),
          wait: OpWaitQuerySchema.shape.wait,
        }),
      },
      responses: {
        200: jsonResponse(pageOf(TrainerOpSchema), "Ops."),
        ...defaultErrors,
      },
    }),
    async (c) =>
      c.json(
        await services.trainers.listOps(
          workspaceOf(c, "runs:read"),
          c.req.valid("param").id,
          c.req.valid("query"),
          c.req.raw.signal,
        ),
        200,
      ),
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/trainers/{id}/ops/{op_id}",
      operationId: "getTrainerOp",
      summary: "Get an op; with wait, long-poll until it finishes",
      tags,
      request: { params: OpParamSchema, query: OpWaitQuerySchema },
      responses: {
        200: jsonResponse(TrainerOpSchema, "The op."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const { id, op_id } = c.req.valid("param");

      return c.json(
        await services.trainers.getOp(
          workspaceOf(c, "runs:read"),
          id,
          op_id,
          c.req.valid("query").wait,
          c.req.raw.signal,
        ),
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/trainers/{id}/ops/{op_id}/stream",
      operationId: "streamTrainerOp",
      summary:
        "Stream incremental token deltas of a sample op as Server-Sent Events",
      description:
        "Emits `event: delta` JSON frames in `seq` order (`id` = chunk seq; pass `Last-Event-ID` to resume) and terminates with `event: done` carrying the final `TrainerOp`, or `event: error` on failure.",
      tags,
      request: { params: OpParamSchema },
      responses: {
        200: {
          description: "SSE stream of sample deltas and terminal op event.",
          content: {
            "text/event-stream": { schema: z.string() },
          },
        },
        ...defaultErrors,
      },
    }),
    async (c) => {
      const workspaceId = workspaceOf(c, "runs:read");
      const { id, op_id } = c.req.valid("param");
      await services.trainers.getOpRecord(workspaceId, id, op_id);
      c.header("X-Accel-Buffering", "no");
      const resume = parseLastEventId(c.req.header("last-event-id"));

      const res = streamSSE(
        c,
        reserveStream(c, (stream) =>
          streamOp(stream, workspaceId, id, op_id, resume, c.req.raw.signal),
        ),
      );
      res.headers.set("Cache-Control", "no-store");

      return res as never;
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/trainers/{id}/ops/wait",
      operationId: "waitTrainerOps",
      summary:
        "Long-poll many ops (either lane): the finished ones among ids, as soon as there is one",
      tags,
      request: { params: IdParamSchema, ...jsonBody(WaitOpsRequestSchema) },
      responses: {
        200: jsonResponse(
          z.object({ data: z.array(TrainerOpSchema) }),
          "The finished ops among ids (none after wait_s).",
        ),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const body = c.req.valid("json");

      return c.json(
        {
          data: await services.trainers.waitOps(
            workspaceOf(c, "runs:read"),
            c.req.valid("param").id,
            body.ids,
            body.wait_s,
            c.req.raw.signal,
          ),
        },
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/trainers/{id}/snapshots",
      operationId: "listTrainerSnapshots",
      summary: "List a trainer's pending and live snapshots",
      tags,
      request: { params: IdParamSchema },
      responses: {
        200: jsonResponse(
          z.object({ data: z.array(SnapshotSchema) }),
          "Snapshots, oldest first.",
        ),
        ...defaultErrors,
      },
    }),
    async (c) =>
      c.json(
        {
          data: await services.trainers.listSnapshots(
            workspaceOf(c, "runs:read"),
            c.req.valid("param").id,
          ),
        },
        200,
      ),
  );

  app.openapi(
    createRoute({
      method: "delete",
      path: "/v1/trainers/{id}/snapshots/{seq}",
      operationId: "releaseTrainerSnapshot",
      summary:
        "Release a snapshot (idempotent): its queued samples fail snapshot_released",
      tags,
      request: { params: SnapshotParamSchema },
      responses: {
        200: jsonResponse(SnapshotSchema, "The snapshot, released."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const { id, seq } = c.req.valid("param");

      return c.json(
        await services.trainers.releaseSnapshot(
          workspaceOf(c, "runs:write"),
          id,
          seq,
        ),
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/trainers/{id}/snapshots/{seq}/sample",
      operationId: "sampleTrainerSnapshot",
      summary:
        "Sample from a snapshot on the sample lane (no seq; runs between train ops)",
      tags,
      request: {
        params: SnapshotParamSchema,
        ...jsonBody(SnapshotSampleRequestSchema),
      },
      responses: {
        200: jsonResponse(
          TrainerOpSchema,
          "A resend: the op this request_key created.",
        ),
        202: jsonResponse(TrainerOpSchema, "Queued: the op (its future)."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const { id, seq } = c.req.valid("param");
      const { op, created } = await services.trainers.submitSample(
        workspaceOf(c, "runs:write"),
        id,
        seq,
        c.req.valid("json"),
        await c.req.text(),
      );

      return c.json(op, created ? 202 : 200);
    },
  );

  // -- worker protocol (trainer:worker, checked for /v1/trainer-jobs/*) -------

  const worker = (path: string, operationId: string, summary: string) => ({
    method: "post" as const,
    path: `/v1/trainer-jobs/{id}/${path}`,
    operationId,
    summary,
    tags: ["TrainerJobs"],
    "x-internal": true,
  });
  /** Trainer jobs only (their ids are `trn_…`). */
  const trainerJob = (id: string): string => {
    if (jobKindOf(id) !== "trainer") {
      throw conflict("wrong_job_kind", "Only trainer jobs serve ops.");
    }

    return id;
  };

  app.openapi(
    createRoute({
      ...worker(
        "ready",
        "readyTrainerJob",
        "The trainer is loaded: report its tokenizer and stop tokens",
      ),
      request: {
        params: IdParamSchema,
        ...jsonBody(TrainerReadyRequestSchema),
      },
      responses: { 204: { description: "Ready." }, ...defaultErrors },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");
      await services.trainers.ready(
        principal,
        trainerJob(c.req.valid("param").id),
        c.req.valid("json"),
      );

      return c.body(null, 204);
    },
  );

  app.openapi(
    createRoute({
      ...worker(
        "ops/next",
        "nextTrainerOp",
        "Take the trainer's next op (long-poll)",
      ),
      request: { params: IdParamSchema, ...jsonBody(NextOpRequestSchema) },
      responses: {
        200: jsonResponse(NextOpResponseSchema, "The op, or none yet."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");

      return c.json(
        await services.trainers.nextOp(
          principal,
          trainerJob(c.req.valid("param").id),
          c.req.valid("json"),
          c.req.raw.signal,
        ),
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      ...worker(
        "ops/{seq}/result",
        "postTrainerOpResult",
        "Post an op's result (stored once per seq), or requeue it",
      ),
      request: {
        params: z.object({
          id: z.string().min(1).max(200),
          seq: z.coerce.number().int().min(1).max(MAX_TRAINER_SEQ),
        }),
        ...jsonBody(OpResultRequestSchema),
      },
      responses: {
        200: jsonResponse(
          OpResultResponseSchema,
          "Stored (false: it already was).",
        ),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");
      const { id, seq } = c.req.valid("param");

      return c.json(
        await services.trainers.opResult(
          principal,
          trainerJob(id),
          seq,
          c.req.valid("json"),
        ),
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      ...worker(
        "states",
        "saveTrainerState",
        "Register an uploaded saved state (one per seq)",
      ),
      request: {
        params: IdParamSchema,
        ...jsonBody(TrainerCheckpointRequestSchema),
      },
      responses: {
        200: jsonResponse(TrainerCheckpointResponseSchema, "The checkpoint."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");

      return c.json(
        await services.trainers.saveState(
          principal,
          trainerJob(c.req.valid("param").id),
          c.req.valid("json"),
        ),
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      ...worker(
        "park",
        "parkTrainerJob",
        "Park the idle trainer from its saved state, unless ops arrived meanwhile",
      ),
      request: { params: IdParamSchema, ...jsonBody(ParkRequestSchema) },
      responses: {
        200: jsonResponse(ParkResponseSchema, "Parked, or keep serving."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");

      return c.json(
        await services.trainers.park(
          principal,
          trainerJob(c.req.valid("param").id),
          c.req.valid("json"),
        ),
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      ...worker(
        "samples/claim",
        "claimTrainerSamples",
        "Take a batch of runnable sample-lane ops (one snapshot, one generation config)",
      ),
      request: {
        params: IdParamSchema,
        ...jsonBody(SampleClaimRequestSchema),
      },
      responses: {
        200: jsonResponse(SampleClaimResponseSchema, "The batch (maybe none)."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");

      return c.json(
        await services.trainers.claimSamples(
          principal,
          trainerJob(c.req.valid("param").id),
          c.req.valid("json"),
          c.req.raw.signal,
        ),
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      ...worker(
        "samples/{op_id}/result",
        "postTrainerSampleResult",
        "Post a sample-lane op's result, or requeue it",
      ),
      request: {
        params: OpParamSchema,
        ...jsonBody(SampleResultRequestSchema),
      },
      responses: {
        200: jsonResponse(
          OpResultResponseSchema,
          "Stored (false: it already was, or this attempt doesn't run it).",
        ),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");
      const { id, op_id } = c.req.valid("param");

      return c.json(
        await services.trainers.sampleResult(
          principal,
          trainerJob(id),
          op_id,
          c.req.valid("json"),
        ),
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      ...worker(
        "ops/{op_id}/chunks",
        "postTrainerOpChunks",
        "Append streaming token delta chunks for a running sample op",
      ),
      request: {
        params: OpParamSchema,
        ...jsonBody(PostOpChunksRequestSchema),
      },
      responses: {
        200: jsonResponse(
          PostOpChunksResponseSchema,
          "Number of newly stored chunks.",
        ),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");
      const { id, op_id } = c.req.valid("param");

      return c.json(
        await services.trainers.postOpChunks(
          principal,
          trainerJob(id),
          op_id,
          c.req.valid("json"),
        ),
        200,
      );
    },
  );
};
