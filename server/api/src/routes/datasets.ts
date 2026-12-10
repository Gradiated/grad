import { createRoute, type OpenAPIHono, z } from "@hono/zod-openapi";

import {
  CreateDatasetRequestSchema,
  CreateExportRequestSchema,
  CreateImportRequestSchema,
  CreateUploadRequestSchema,
  DatasetExportSchema,
  DatasetRecordsPageSchema,
  DatasetSchema,
  DatasetVersionSummarySchema,
  EvalRunSchema,
  FilterDatasetRequestSchema,
  ImportJobSchema,
  pageLimitSchema,
  pageOf,
  PageQuerySchema,
  SearchQuerySchema,
  statusFilterSchema,
  PushDatasetRequestSchema,
  RenderDatasetRequestSchema,
  RenderDatasetResponseSchema,
  ScoreDatasetRequestSchema,
  SlugSchema,
  UploadTicketSchema,
  type Dataset,
} from "../contracts.js";
import { consolePath, consoleUrlField } from "../deps.js";
import { idempotencyOf, replayAware } from "../idempotency.js";
import { invalid, notFound } from "../errors.js";
import { MAX_ENV_BUNDLE_BYTES } from "../services/environment-archive.js";
import type { Services } from "../services/index.js";
import { stagingKey } from "../services/uploads.js";
import {
  defaultErrors,
  problem,
  IdParamSchema,
  jsonBody,
  jsonResponse,
  workspaceOf,
  type AppEnv,
} from "./helpers.js";

const NameParamSchema = z.object({ name: SlugSchema });

export const registerDatasetRoutes = (
  app: OpenAPIHono<AppEnv>,
  services: Services,
  consoleUrl: string | null = null,
): void => {
  const tags = ["Datasets"];
  const linked = (d: Dataset): Dataset => ({
    ...d,
    ...consoleUrlField(consoleUrl, consolePath.dataset(d.name)),
  });

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/datasets",
      operationId: "listDatasets",
      summary: "List datasets (newest first)",
      tags,
      request: { query: PageQuerySchema.extend({ q: SearchQuerySchema }) },
      responses: {
        200: jsonResponse(pageOf(DatasetSchema), "Datasets."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const page = await services.datasets.list(
        workspaceOf(c, "datasets:read"),
        c.req.valid("query"),
      );

      return c.json({ ...page, data: page.data.map(linked) }, 200);
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/datasets",
      operationId: "createDataset",
      summary: "Create an empty dataset",
      tags,
      request: jsonBody(CreateDatasetRequestSchema),
      responses: {
        201: jsonResponse(DatasetSchema, "Created dataset (version 0)."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const input = c.req.valid("json");
      const created = await services.datasets.create(
        workspaceOf(c, "datasets:write"),
        input.name,
        input.metadata ?? {},
        await idempotencyOf(c),
      );

      return c.json(replayAware(c, created), 201);
    },
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/datasets/{name}",
      operationId: "getDataset",
      summary: "Get a dataset by name",
      tags,
      request: { params: NameParamSchema },
      responses: {
        200: jsonResponse(DatasetSchema, "Dataset metadata."),
        ...defaultErrors,
      },
    }),
    async (c) =>
      c.json(
        linked(
          await services.datasets.show(
            workspaceOf(c, "datasets:read"),
            c.req.valid("param").name,
          ),
        ),
        200,
      ),
  );

  app.openapi(
    createRoute({
      method: "delete",
      path: "/v1/datasets/{name}",
      operationId: "deleteDataset",
      summary:
        "Delete a dataset and its versions (409 while referenced by runs, evals, sources, or active imports)",
      tags,
      request: { params: NameParamSchema },
      responses: {
        204: { description: "Deleted." },
        ...defaultErrors,
      },
    }),
    async (c) => {
      await services.datasets.delete(
        workspaceOf(c, "datasets:write"),
        c.req.valid("param").name,
      );

      return c.body(null, 204);
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/datasets/{name}/records",
      operationId: "pushDatasetRecords",
      summary:
        "Append records as a new dataset version (creates the dataset if needed)",
      tags,
      request: {
        params: NameParamSchema,
        ...jsonBody(PushDatasetRequestSchema),
      },
      responses: {
        200: jsonResponse(DatasetSchema, "Updated dataset."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const input = c.req.valid("json");
      const workspaceId = workspaceOf(c, "datasets:write");
      const name = c.req.valid("param").name;
      const idempotency = await idempotencyOf(c);
      const pushed =
        input.upload_id !== undefined
          ? await services.datasets.pushStaged(
              workspaceId,
              name,
              {
                uploadId: input.upload_id,
                format: input.format,
                metadata: input.metadata,
              },
              idempotency,
              { wait: false },
            )
          : await services.datasets.push(
              workspaceId,
              name,
              input.records ?? [],
              input.metadata,
              idempotency,
              { wait: false },
            );

      // The body is handled: free its slot, then wait for the fold (a small
      // push reads back at once, as before versions were folded).
      c.get("releaseBody")?.();
      const readable = await services.datasets.waitReadable(pushed.value);

      return c.json(replayAware(c, { ...pushed, value: readable }), 200);
    },
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/datasets/{name}/records",
      operationId: "listDatasetRecords",
      summary: "Read records of a dataset version",
      tags,
      request: {
        params: NameParamSchema,
        query: z.object({
          version: z.coerce.number().int().min(0).optional(),
          limit: pageLimitSchema(1000, 100),
          cursor: z.string().min(1).max(512).optional(),
          id: z.string().min(1).max(160).optional().openapi({
            description:
              "Return just this exact record ID from the selected version.",
          }),
          include_raw: z
            .preprocess(
              (value) =>
                value === "true" ? true : value === "false" ? false : value,
              z.boolean(),
            )
            .optional()
            .openapi({
              description: "Include original provider objects when present.",
            }),
        }),
      },
      responses: {
        200: jsonResponse(DatasetRecordsPageSchema, "Dataset records page."),
        ...defaultErrors,
      },
    }),
    async (c) =>
      c.json(
        await services.datasets.listRecords(
          workspaceOf(c, "datasets:read"),
          c.req.valid("param").name,
          c.req.valid("query"),
        ),
        200,
      ),
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/datasets/{name}/versions",
      operationId: "listDatasetVersions",
      summary: "List dataset versions and their publication status",
      tags,
      request: { params: NameParamSchema, query: PageQuerySchema },
      responses: {
        200: jsonResponse(
          pageOf(DatasetVersionSummarySchema),
          "Dataset version history, newest first.",
        ),
        ...defaultErrors,
      },
    }),
    async (c) =>
      c.json(
        await services.datasets.listVersions(
          workspaceOf(c, "datasets:read"),
          c.req.valid("param").name,
          c.req.valid("query"),
        ),
        200,
      ),
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/datasets/{name}/score",
      operationId: "scoreDataset",
      summary:
        "Score a dataset's records with a rubric (async; the scores become the next version)",
      description:
        "Runs the rubric (judges, validators, regexes, code scorers) on each record's own answer, skipping records that already have every score. It is an eval with `mode: \"score\"`: poll it at /v1/evals/{id}, and it is billed like one. On completion the scores are appended as a score-update part, so the dataset's next version (`scored_dataset_version`) carries them in `record.scores`.",
      tags,
      request: {
        params: NameParamSchema,
        ...jsonBody(ScoreDatasetRequestSchema),
      },
      responses: {
        202: jsonResponse(EvalRunSchema, "Queued scoring job."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      // A scoring job writes a dataset version and is a billed eval.
      workspaceOf(c, "runs:write");

      const created = await services.evals.scoreDataset(
        workspaceOf(c, "datasets:write"),
        c.req.valid("param").name,
        c.req.valid("json"),
        await idempotencyOf(c),
      );

      return c.json(replayAware(c, created), 202);
    },
  );

  const exportView = async (
    job: Awaited<ReturnType<Services["datasetJobs"]["getExport"]>>,
    dataset: string,
  ) => ({
    id: job.id,
    dataset,
    version: job.params?.version ?? 0,
    format: job.params?.format ?? "jsonl",
    include_raw: job.params?.include_raw ?? false,
    status: job.status,
    files: await services.datasetJobs.exportFiles(job),
    error: job.error,
    created_at: job.created_at,
    finished_at: job.finished_at,
  });

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/datasets/{name}/exports",
      operationId: "createDatasetExport",
      summary: "Export a dataset version as downloadable files",
      description:
        "Queues a dataset job that writes the version's merged records as gzip JSON Lines (default) or Parquet files. Poll `GET /v1/datasets/{name}/exports/{id}` for their download URLs; the SDKs' `datasets.download` and `grad datasets download` do both.",
      tags,
      request: {
        params: NameParamSchema,
        ...jsonBody(CreateExportRequestSchema),
      },
      responses: {
        202: jsonResponse(DatasetExportSchema, "Queued export."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const workspaceId = workspaceOf(c, "datasets:read");
      const name = c.req.valid("param").name;
      const input = c.req.valid("json");
      const { dataset, version } = await services.datasets.resolve(
        workspaceId,
        name,
        input.version,
      );
      const job = await services.datasetJobs.createExport(
        workspaceId,
        { dataset_id: dataset.id, version: version.version },
        input.format,
        input.include_raw,
      );

      return c.json(await exportView(job, dataset.name), 202);
    },
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/datasets/{name}/exports/{id}",
      operationId: "getDatasetExport",
      summary: "An export's status and, once completed, its files",
      tags,
      request: {
        params: NameParamSchema.extend({ id: z.string().min(1).max(64) }),
      },
      responses: {
        200: jsonResponse(DatasetExportSchema, "The export."),
        ...defaultErrors,
        410: problem(
          "export_expired: the export's files are gone (a day before the orphan sweep removes them); create a new export.",
        ),
      },
    }),
    async (c) => {
      const workspaceId = workspaceOf(c, "datasets:read");
      const { name, id } = c.req.valid("param");
      const dataset = await services.datasets.get(workspaceId, name);
      const job = await services.datasetJobs.getExport(workspaceId, id);
      if (job.dataset_id !== dataset.id) throw notFound("export", id);

      return c.json(await exportView(job, dataset.name), 200);
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/datasets/{name}/filter",
      operationId: "filterDataset",
      summary: "Save a filtered view of a dataset version",
      description:
        "Keeps the records whose stored scores, metadata, timestamp or id match, and saves them as a dataset named `<dataset>-f-<hash>` (or `name`). The same filter on the same version returns the same view (200) without recomputing; a new threshold is a new view (201). Filtering calls no model and costs nothing.",
      tags,
      request: {
        params: NameParamSchema,
        ...jsonBody(FilterDatasetRequestSchema),
      },
      responses: {
        200: jsonResponse(DatasetSchema, "The existing view."),
        201: jsonResponse(DatasetSchema, "Created view."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const { dataset, created } = await services.datasets.filter(
        workspaceOf(c, "datasets:write"),
        c.req.valid("param").name,
        c.req.valid("json"),
        { wait: false },
      );
      c.get("releaseBody")?.();
      const readable = created
        ? await services.datasets.waitFiltered(dataset)
        : dataset;

      return created ? c.json(readable, 201) : c.json(readable, 200);
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/datasets/{name}/render",
      operationId: "renderDataset",
      summary:
        "Preview chat-template rendering and loss masks (estimated token counts)",
      tags,
      request: {
        params: NameParamSchema,
        ...jsonBody(RenderDatasetRequestSchema),
      },
      responses: {
        200: jsonResponse(RenderDatasetResponseSchema, "Rendered examples."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      return c.json(
        await services.datasets.render(
          workspaceOf(c, "datasets:read"),
          c.req.valid("param").name,
          c.req.valid("json"),
        ),
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/uploads",
      operationId: "createUpload",
      summary:
        "Get an upload URL for a file to import (PUT the bytes, then create a dataset import, artifact import, or environment)",
      description:
        "The staged file expires after 7 days unless an import or environment uses it.",
      tags,
      request: jsonBody(CreateUploadRequestSchema),
      responses: {
        201: jsonResponse(UploadTicketSchema, "Upload ticket."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const input = c.req.valid("json");
      if (
        input.purpose === "environment_bundle" &&
        input.size_bytes > MAX_ENV_BUNDLE_BYTES
      ) {
        throw invalid(
          "invalid_environment_bundle",
          `Environment bundle (${input.size_bytes} bytes) exceeds the ${MAX_ENV_BUNDLE_BYTES / (1024 * 1024)} MiB size limit.`,
        );
      }
      // Dataset files, artifact uploads, and environment bundles share the staging prefix.
      const scope =
        input.purpose === "artifact_import"
          ? "artifacts:write"
          : input.purpose === "environment_bundle"
            ? "runs:write"
            : "datasets:write";
      const ticket = await services.uploads.ticket(
        stagingKey(workspaceOf(c, scope), input.sha256),
        input.size_bytes,
        { forClient: true },
      );

      return c.json(ticket, 201);
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/datasets/{name}/imports",
      operationId: "createDatasetImport",
      summary:
        "Import an uploaded file or a Hugging Face dataset into a dataset (async job)",
      tags,
      request: {
        params: NameParamSchema,
        ...jsonBody(CreateImportRequestSchema),
      },
      responses: {
        202: jsonResponse(ImportJobSchema, "Queued import job."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const workspaceId = workspaceOf(c, "datasets:write");
      const body = c.req.valid("json");
      const created = await services.imports.create(
        workspaceId,
        c.req.valid("param").name,
        body,
        await idempotencyOf(c),
      );

      return c.json(replayAware(c, created), 202);
    },
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/imports",
      operationId: "listImports",
      summary: "List dataset import jobs (newest first)",
      tags,
      request: {
        query: PageQuerySchema.extend({
          status: statusFilterSchema([
            "queued",
            "running",
            "completed",
            "failed",
          ]),
          dataset: SlugSchema.optional().openapi({
            description: "Only imports into this dataset.",
          }),
        }),
      },
      responses: {
        200: jsonResponse(pageOf(ImportJobSchema), "Import jobs."),
        ...defaultErrors,
      },
    }),
    async (c) =>
      c.json(
        await services.imports.list(
          workspaceOf(c, "datasets:read"),
          c.req.valid("query"),
        ),
        200,
      ),
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/imports/{id}",
      operationId: "getImport",
      summary: "Get a dataset import job",
      tags,
      request: { params: IdParamSchema },
      responses: {
        200: jsonResponse(ImportJobSchema, "Import job."),
        ...defaultErrors,
      },
    }),
    async (c) =>
      c.json(
        await services.imports.get(
          workspaceOf(c, "datasets:read"),
          c.req.valid("param").id,
        ),
        200,
      ),
  );
};
