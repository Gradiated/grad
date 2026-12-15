import { createRoute, type OpenAPIHono, z } from "@hono/zod-openapi";

import {
  CheckpointSchema,
  DatasetReadPlanSchema,
  ClaimJobRequestSchema,
  ClaimJobResponseSchema,
  CompleteJobRequestSchema,
  CompleteJobResponseSchema,
  HeartbeatRequestSchema,
  HeartbeatResponseSchema,
  PostEvalOutputsRequestSchema,
  PostEvalOutputsResponseSchema,
  PostWorkerEvalScoresRequestSchema,
  PostWorkerEvalScoresResponseSchema,
  RegisterImportPartRequestSchema,
  RegisterImportPartResponseSchema,
  RegisterCheckpointRequestSchema,
  ReportEventRequestSchema,
  ReportProgressRequestSchema,
  ReportProgressResponseSchema,
  TRAINER_PROTOCOL_VERSION,
  UploadTicketSchema,
  WorkerListEvalOutputsRequestSchema,
  WorkerListEvalOutputsResponseSchema,
  WorkerUploadRequestSchema,
} from "../contracts.js";
import { claimableKinds } from "../adapters.js";
import { conflict, forbidden, notFound } from "../errors.js";
import type { Services } from "../services/index.js";
import {
  defaultErrors,
  IdParamSchema,
  jsonBody,
  jsonResponse,
  requireScope,
  type AppEnv,
} from "./helpers.js";
import { jobKindOf } from "../ids.js";
import type { JobKind } from "../store/types.js";
import { assertClaimAllowed } from "../worker-auth/principal.js";

/** The kind of job `id` names (ids carry their kind's prefix), else 404. */
const kindOf = (id: string): JobKind => {
  const kind = jobKindOf(id);
  if (!kind) throw notFound("trainer_job", id);

  return kind;
};

/** An endpoint only `kinds` have refuses the other kinds' jobs (409 wrong_job_kind). */
const requireKind = (
  id: string,
  kinds: readonly JobKind[],
  detail: string,
): JobKind => {
  const kind = kindOf(id);
  if (!kinds.includes(kind)) throw conflict("wrong_job_kind", detail);

  return kind;
};

/** Who uploads what: eval jobs upload nothing. */
const UPLOADERS: Readonly<
  Record<z.infer<typeof WorkerUploadRequestSchema>["kind"], JobKind[]>
> = {
  checkpoint: ["train", "trainer"],
  artifact: ["train", "import", "trainer"],
  records: ["import", "dataset"],
};

export const registerTrainerJobRoutes = (
  app: OpenAPIHono<AppEnv>,
  services: Services,
): void => {
  const tags = ["TrainerJobs"];

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/trainer-jobs/claim",
      operationId: "claimTrainerJob",
      summary:
        "Claim the next queued train, import or eval job (trainer:worker)",
      tags,
      "x-internal": true,
      request: jsonBody(ClaimJobRequestSchema),
      responses: {
        200: jsonResponse(
          ClaimJobResponseSchema,
          "Claimed job, or null when idle.",
        ),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");
      const input = c.req.valid("json");
      // The key decides what it may claim: import jobs carry workspace secrets.
      const kinds = claimableKinds(principal, input.kinds);
      if (input.kinds.length > 0 && kinds.length === 0) {
        throw forbidden(
          "job_kind_forbidden",
          `This trainer key may claim only ${(principal.workerKinds ?? []).join(", ")} jobs, not ${input.kinds.join(", ")}.`,
        );
      }
      // A lease token is bound to its host and bounds the GPU the worker reports.
      assertClaimAllowed(principal, input);
      // One queue, fair across workspaces, over the requested kinds.
      const job = await services.queue.claim(principal, {
        workerId: input.worker_id,
        leaseSeconds: input.lease_seconds,
        kinds,
        recipes: input.recipes,
        gpu: input.gpu,
        device: input.device,
        capabilities: input.capabilities,
      });

      return c.json(
        {
          protocol: TRAINER_PROTOCOL_VERSION as typeof TRAINER_PROTOCOL_VERSION,
          job,
        },
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/trainer-jobs/{id}/heartbeat",
      operationId: "heartbeatTrainerJob",
      summary: "Renew the job lease; reports whether the worker should stop",
      tags,
      "x-internal": true,
      request: { params: IdParamSchema, ...jsonBody(HeartbeatRequestSchema) },
      responses: {
        200: jsonResponse(HeartbeatResponseSchema, "Lease renewed."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");
      const { id } = c.req.valid("param");
      const result = await services.queue.heartbeat(
        principal,
        id,
        c.req.valid("json"),
      );

      return c.json(result, 200);
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/trainer-jobs/{id}/events",
      operationId: "reportTrainerEvent",
      summary: "Report a train job's phase, or a log or warning line",
      tags,
      "x-internal": true,
      request: { params: IdParamSchema, ...jsonBody(ReportEventRequestSchema) },
      responses: {
        204: { description: "Stored (a replay is stored once)." },
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");
      const { id } = c.req.valid("param");
      requireKind(id, ["train"], "Only train jobs report events.");
      await services.runs.reportEvent(principal, id, c.req.valid("json"));

      return c.body(null, 204);
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/trainer-jobs/{id}/progress",
      operationId: "reportTrainerProgress",
      summary: "Report one training step's metrics",
      tags,
      "x-internal": true,
      request: {
        params: IdParamSchema,
        ...jsonBody(ReportProgressRequestSchema),
      },
      responses: {
        200: jsonResponse(
          ReportProgressResponseSchema,
          "Stop flag and server-side cost.",
        ),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");
      const { id } = c.req.valid("param");
      requireKind(id, ["train"], "Only train jobs report progress.");

      return c.json(
        await services.runs.progress(principal, id, c.req.valid("json")),
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/trainer-jobs/{id}/uploads",
      operationId: "createTrainerUpload",
      summary:
        "Get an upload URL for a checkpoint or artifact bundle, or an import's dataset part",
      tags,
      "x-internal": true,
      request: {
        params: IdParamSchema,
        ...jsonBody(WorkerUploadRequestSchema),
      },
      responses: {
        201: jsonResponse(UploadTicketSchema, "Upload ticket."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");
      const { id } = c.req.valid("param");
      const input = c.req.valid("json");
      const kind = requireKind(
        id,
        UPLOADERS[input.kind],
        "Train jobs upload checkpoints and artifacts; import jobs upload records parts (dataset imports) or their artifact bundle (artifact imports); eval jobs upload nothing.",
      );
      const ticket =
        kind === "dataset"
          ? await services.datasetJobs.createUpload(principal, id, input)
          : kind === "import"
            ? await services.imports.createUpload(principal, id, input)
            : kind === "trainer"
              ? await services.trainers.createUpload(principal, id, input)
              : await services.runs.createUpload(principal, id, input);

      return c.json(ticket, 201);
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/trainer-jobs/{id}/checkpoints",
      operationId: "registerTrainerCheckpoint",
      summary: "Register an uploaded checkpoint bundle",
      tags,
      "x-internal": true,
      request: {
        params: IdParamSchema,
        ...jsonBody(RegisterCheckpointRequestSchema),
      },
      responses: {
        200: jsonResponse(CheckpointSchema, "Existing identical checkpoint."),
        201: jsonResponse(CheckpointSchema, "Registered checkpoint."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");
      const { id } = c.req.valid("param");
      requireKind(id, ["train"], "Only train jobs have checkpoints.");
      const { checkpoint, created } = await services.runs.registerCheckpoint(
        principal,
        id,
        c.req.valid("json"),
      );

      return created ? c.json(checkpoint, 201) : c.json(checkpoint, 200);
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/trainer-jobs/{id}/parts",
      operationId: "registerImportPart",
      summary:
        "Stage an uploaded dataset part of an import job (the worker uploads it directly to storage)",
      tags,
      "x-internal": true,
      request: {
        params: IdParamSchema,
        ...jsonBody(RegisterImportPartRequestSchema),
      },
      responses: {
        200: jsonResponse(RegisterImportPartResponseSchema, "Staged."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");
      const { id } = c.req.valid("param");
      requireKind(id, ["import"], "Only import jobs stage parts.");

      return c.json(
        await services.imports.registerPart(principal, id, c.req.valid("json")),
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/trainer-jobs/{id}/outputs",
      operationId: "postTrainerEvalOutputs",
      summary:
        "Store a batch of an eval job's generated and scored outputs (priced and billed by the server)",
      tags,
      "x-internal": true,
      request: {
        params: IdParamSchema,
        ...jsonBody(PostEvalOutputsRequestSchema),
      },
      responses: {
        200: jsonResponse(PostEvalOutputsResponseSchema, "Stored."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");
      const { id } = c.req.valid("param");
      requireKind(id, ["eval"], "Only eval jobs post outputs.");

      return c.json(
        await services.evals.postOutputs(principal, id, c.req.valid("json")),
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/trainer-jobs/{id}/eval-outputs",
      operationId: "listTrainerEvalOutputs",
      summary:
        "Page through stored env-eval outputs and trajectories awaiting worker judge scoring",
      tags,
      "x-internal": true,
      request: {
        params: IdParamSchema,
        ...jsonBody(WorkerListEvalOutputsRequestSchema),
      },
      responses: {
        200: jsonResponse(
          WorkerListEvalOutputsResponseSchema,
          "Outputs to judge.",
        ),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");
      const { id } = c.req.valid("param");
      requireKind(id, ["eval"], "Only eval jobs read stored outputs.");

      return c.json(
        await services.evals.listWorkerOutputs(
          principal,
          id,
          c.req.valid("json"),
        ),
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/trainer-jobs/{id}/eval-scores",
      operationId: "postTrainerEvalScores",
      summary:
        "Store worker-computed judge scores for env-eval outputs and bill judge tokens",
      tags,
      "x-internal": true,
      request: {
        params: IdParamSchema,
        ...jsonBody(PostWorkerEvalScoresRequestSchema),
      },
      responses: {
        200: jsonResponse(PostWorkerEvalScoresResponseSchema, "Stored."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");
      const { id } = c.req.valid("param");
      requireKind(id, ["eval"], "Only eval jobs post judge scores.");

      return c.json(
        await services.evals.postWorkerScores(
          principal,
          id,
          c.req.valid("json"),
        ),
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/trainer-jobs/{id}/complete",
      operationId: "completeTrainerJob",
      summary:
        "Finish a job attempt: publish its artifact, bill it, release the lease",
      tags,
      "x-internal": true,
      request: { params: IdParamSchema, ...jsonBody(CompleteJobRequestSchema) },
      responses: {
        200: jsonResponse(CompleteJobResponseSchema, "Final job state."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");
      const { id } = c.req.valid("param");
      const input = c.req.valid("json");
      const kind = kindOf(id);

      if (kind === "eval") {
        const ev = await services.evals.complete(principal, id, input);

        return c.json(
          {
            job_id: id,
            kind: "eval" as const,
            status: ev.status,
            run: null,
            artifact: null,
            import: null,
            eval: ev,
          },
          200,
        );
      }

      if (kind === "dataset") {
        const done = await services.datasetJobs.complete(principal, id, input);

        return c.json(
          {
            job_id: id,
            kind: "dataset" as const,
            status: done.status,
            run: null,
            artifact: null,
            import: null,
          },
          200,
        );
      }

      if (kind === "import") {
        const done = await services.imports.complete(principal, id, input);

        return c.json(
          {
            job_id: id,
            kind: "import" as const,
            status: (done.import ?? done.artifactImport).status,
            run: null,
            artifact: done.artifact,
            import: done.import,
            artifact_import: done.artifactImport,
          },
          200,
        );
      }

      if (kind === "trainer") {
        const trainer = await services.trainers.complete(principal, id, input);

        return c.json(
          {
            job_id: id,
            kind: "trainer" as const,
            status: trainer.status,
            run: null,
            artifact: null,
            import: null,
            trainer,
          },
          200,
        );
      }

      const { run, artifact } = await services.runs.complete(
        principal,
        id,
        input,
      );

      return c.json(
        {
          job_id: id,
          kind: "train" as const,
          status: run.status,
          run,
          artifact,
          import: null,
        },
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/trainer-jobs/{id}/dataset",
      operationId: "downloadTrainerDataset",
      summary:
        "The pinned dataset version of a claimed train or eval job as a read plan of Parquet segments; for a fold job, its input base and delta, signed again",
      tags,
      "x-internal": true,
      request: {
        params: IdParamSchema,
        query: z.object({ attempt: z.coerce.number().int().min(1) }),
      },
      responses: {
        200: {
          description:
            "Presigned URLs of the version's segments; the worker merges them by id (docs/DATASET_STORAGE.md).",
          content: {
            "application/json": { schema: DatasetReadPlanSchema },
          },
        },
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "trainer:worker");
      const { id } = c.req.valid("param");
      const kind = kindOf(id);
      if (kind === "import" || kind === "trainer")
        throw notFound("trainer_job", id);
      const { attempt } = c.req.valid("query");
      // A fold's base downloads one bucket at a time for hours: its worker asks for fresh
      // URLs when storage refuses old ones (signed with expired credentials).
      const plan =
        kind === "dataset"
          ? await services.datasetJobs.inputPlan(principal, id, attempt)
          : kind === "eval"
            ? await services.evals.datasetPlan(principal, id, attempt)
            : await services.runs.datasetPlan(principal, id, attempt);

      return c.json(plan, 200);
    },
  );
};
