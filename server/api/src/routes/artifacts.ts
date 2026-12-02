import { createRoute, type OpenAPIHono, z } from "@hono/zod-openapi";

import {
  ArtifactDownloadUrlSchema,
  ArtifactImportSchema,
  ArtifactSchema,
  CreateArtifactImportRequestSchema,
  pageOf,
  PageQuerySchema,
  SearchQuerySchema,
  SlugSchema,
  statusFilterSchema,
  type Artifact,
} from "../contracts.js";
import { consolePath, consoleUrlField } from "../deps.js";
import { idempotencyOf, replayAware } from "../idempotency.js";
import { toPublicArtifact } from "../services/artifacts.js";
import type { Services } from "../services/index.js";
import { attachmentDisposition } from "../storage/types.js";
import {
  defaultErrors,
  IdParamSchema,
  jsonBody,
  jsonResponse,
  requireScope,
  workspaceOf,
  type AppEnv,
} from "./helpers.js";

export const registerArtifactRoutes = (
  app: OpenAPIHono<AppEnv>,
  services: Services,
  consoleUrl: string | null = null,
): void => {
  const tags = ["Artifacts"];
  const linked = (a: Artifact): Artifact => ({
    ...a,
    ...consoleUrlField(consoleUrl, consolePath.artifact(a.id)),
  });

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/artifacts",
      operationId: "listArtifacts",
      summary: "List immutable artifacts (newest first)",
      tags,
      request: {
        query: PageQuerySchema.extend({
          name: SlugSchema.optional(),
          q: SearchQuerySchema,
        }),
      },
      responses: {
        200: jsonResponse(pageOf(ArtifactSchema), "Artifacts."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const workspaceId = workspaceOf(c, "artifacts:read");
      const { name, q, limit, cursor } = c.req.valid("query");
      const page = await services.artifacts.list(
        workspaceId,
        { name, q },
        { limit, cursor },
      );

      return c.json({ ...page, data: page.data.map(linked) }, 200);
    },
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/artifacts/{id}",
      operationId: "getArtifact",
      summary: "Get an artifact by id or name@latest",
      tags,
      request: { params: IdParamSchema },
      responses: {
        200: jsonResponse(ArtifactSchema, "Artifact metadata."),
        ...defaultErrors,
      },
    }),
    async (c) =>
      c.json(
        linked(
          toPublicArtifact(
            await services.artifacts.get(
              workspaceOf(c, "artifacts:read"),
              c.req.valid("param").id,
            ),
          ),
        ),
        200,
      ),
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/artifacts/{id}/download-url",
      operationId: "getArtifactDownloadUrl",
      summary:
        "A short-lived presigned URL of an artifact bundle (browsers download straight from storage)",
      tags,
      request: { params: IdParamSchema },
      responses: {
        200: jsonResponse(ArtifactDownloadUrlSchema, "Presigned download."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      return c.json(
        await services.artifacts.downloadUrl(
          workspaceOf(c, "artifacts:read"),
          c.req.valid("param").id,
        ),
        200,
        { "Cache-Control": "no-store" },
      );
    },
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/artifacts/{id}/download",
      operationId: "downloadArtifact",
      summary:
        "Download an artifact bundle (.grad.tar.gz); verify X-Artifact-Sha256",
      tags,
      request: { params: IdParamSchema },
      responses: {
        200: {
          description: "Artifact bundle.",
          content: {
            "application/octet-stream": {
              schema: z.string().openapi({ format: "binary" }),
            },
          },
        },
        ...defaultErrors,
      },
    }),
    async (c) => {
      const { artifact, filename, stream } = await services.artifacts.download(
        workspaceOf(c, "artifacts:read"),
        c.req.valid("param").id,
      );

      return new Response(stream, {
        status: 200,
        headers: {
          "Content-Type": "application/octet-stream",
          "Content-Length": String(artifact.size_bytes),
          "X-Content-Type-Options": "nosniff",
          "X-Artifact-Sha256": artifact.sha256,
          "Content-Disposition": attachmentDisposition(filename),
        },
      });
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/artifact-imports",
      operationId: "createArtifactImport",
      summary:
        "Register uploaded files or a Hugging Face repo as an artifact (async import job)",
      description:
        "An import worker validates the files against docs/ARTIFACT_FORMATS.md and the base model's config.json, bundles them as grad.artifact/1 and releases them as name@YYYY-MM-DD-n. A validation failure fails the import with error_code invalid_artifact and an error that names the file.",
      tags,
      request: jsonBody(CreateArtifactImportRequestSchema),
      responses: {
        202: jsonResponse(ArtifactImportSchema, "Queued import."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const principal = requireScope(c, "artifacts:write");
      const body = c.req.valid("json");
      const created = await services.artifactImports.create(
        principal,
        body,
        await idempotencyOf(c),
      );

      return c.json(replayAware(c, created), 202);
    },
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/artifact-imports",
      operationId: "listArtifactImports",
      summary: "List artifact imports (newest first)",
      tags,
      request: {
        query: PageQuerySchema.extend({
          status: statusFilterSchema([
            "queued",
            "running",
            "completed",
            "failed",
          ]),
        }),
      },
      responses: {
        200: jsonResponse(pageOf(ArtifactImportSchema), "Artifact imports."),
        ...defaultErrors,
      },
    }),
    async (c) =>
      c.json(
        await services.artifactImports.list(
          workspaceOf(c, "artifacts:read"),
          c.req.valid("query"),
        ),
        200,
      ),
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/artifact-imports/{id}",
      operationId: "getArtifactImport",
      summary: "Get an artifact import",
      tags,
      request: { params: IdParamSchema },
      responses: {
        200: jsonResponse(ArtifactImportSchema, "Artifact import."),
        ...defaultErrors,
      },
    }),
    async (c) =>
      c.json(
        await services.artifactImports.get(
          workspaceOf(c, "artifacts:read"),
          c.req.valid("param").id,
        ),
        200,
      ),
  );
};
