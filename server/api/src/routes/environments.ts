import { createRoute, type OpenAPIHono, z } from "@hono/zod-openapi";

import {
  CreateEnvironmentRequestSchema,
  DeleteEnvironmentResponseSchema,
  EnvironmentSchema,
  pageOf,
  PageQuerySchema,
  SearchQuerySchema,
  SlugSchema,
} from "../contracts.js";
import type { Services } from "../services/index.js";
import {
  defaultErrors,
  IdParamSchema,
  jsonBody,
  jsonResponse,
  workspaceOf,
  type AppEnv,
} from "./helpers.js";

const IncludeBundleUrlQuerySchema = z.object({
  include_bundle_url: z
    .enum(["true", "false"])
    .optional()
    .transform((v) => v === "true")
    .openapi({
      type: "boolean",
      description:
        "When true, include a short-lived presigned S3 download URL (`bundle_url`) for the `.tar.gz` bundle.",
    }),
});

export const registerEnvironmentRoutes = (
  app: OpenAPIHono<AppEnv>,
  services: Services,
): void => {
  const tags = ["Environments"];

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/environments",
      operationId: "createEnvironment",
      summary: "Register a versioned Harbor or sandbox environment bundle",
      tags,
      request: jsonBody(CreateEnvironmentRequestSchema),
      responses: {
        201: jsonResponse(EnvironmentSchema, "Created environment."),
        ...defaultErrors,
      },
    }),
    async (c) =>
      c.json(
        await services.environments.create(
          workspaceOf(c, "runs:write"),
          c.req.valid("json"),
        ),
        201,
      ),
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/environments",
      operationId: "listEnvironments",
      summary: "List registered environments (newest first)",
      tags,
      request: {
        query: PageQuerySchema.extend({
          name: SlugSchema.optional(),
          q: SearchQuerySchema,
        }),
      },
      responses: {
        200: jsonResponse(pageOf(EnvironmentSchema), "Environments."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const { name, q, limit, cursor } = c.req.valid("query");

      return c.json(
        await services.environments.list(
          workspaceOf(c, "runs:read"),
          { name, q },
          { limit, cursor },
        ),
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/environments/{id}",
      operationId: "getEnvironment",
      summary:
        "Get an environment by id (`env_...`) or `name@version` / `name@latest`",
      tags,
      request: {
        params: IdParamSchema,
        query: IncludeBundleUrlQuerySchema,
      },
      responses: {
        200: jsonResponse(EnvironmentSchema, "Environment metadata."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const { id } = c.req.valid("param");
      const { include_bundle_url } = c.req.valid("query");

      return c.json(
        await services.environments.get(workspaceOf(c, "runs:read"), id, {
          includeBundleUrl: include_bundle_url,
        }),
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      method: "delete",
      path: "/v1/environments/{id}",
      operationId: "deleteEnvironment",
      summary: "Soft-delete a registered environment",
      tags,
      request: { params: IdParamSchema },
      responses: {
        200: jsonResponse(
          DeleteEnvironmentResponseSchema,
          "Deleted environment.",
        ),
        ...defaultErrors,
      },
    }),
    async (c) =>
      c.json(
        await services.environments.delete(
          workspaceOf(c, "runs:write"),
          c.req.valid("param").id,
        ),
        200,
      ),
  );
};
