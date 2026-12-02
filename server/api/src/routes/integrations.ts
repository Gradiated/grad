import { createRoute, type OpenAPIHono } from "@hono/zod-openapi";

import {
  CreateIntegrationRequestSchema,
  IntegrationNameParamSchema,
  IntegrationSchema,
  ListIntegrationsQuerySchema,
  pageOf,
  PageQuerySchema,
  UpdateIntegrationRequestSchema,
} from "../contracts.js";
import type { Services } from "../services/index.js";
import {
  defaultErrors,
  jsonBody,
  jsonResponse,
  notImplementedError,
  workspaceOf,
  type AppEnv,
} from "./helpers.js";

/** Integrations: connections to providers; credentials are write-only. */
export const registerIntegrationRoutes = (
  app: OpenAPIHono<AppEnv>,
  services: Services,
): void => {
  const tags = ["Integrations"];

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/integrations",
      operationId: "createIntegration",
      summary: "Connect a provider (credentials are write-only)",
      tags,
      request: jsonBody(CreateIntegrationRequestSchema),
      responses: {
        201: jsonResponse(IntegrationSchema, "The new integration (untested)."),
        ...defaultErrors,
        ...notImplementedError,
      },
    }),
    async (c) =>
      c.json(
        await services.integrations.create(
          workspaceOf(c, "integrations:write"),
          c.req.valid("json"),
        ),
        201,
      ),
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/integrations",
      operationId: "listIntegrations",
      summary: "List integrations",
      tags,
      request: {
        query: PageQuerySchema.merge(ListIntegrationsQuerySchema),
      },
      responses: {
        200: jsonResponse(pageOf(IntegrationSchema), "Integrations."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const { provider, ...page } = c.req.valid("query");

      return c.json(
        await services.integrations.list(
          workspaceOf(c, "integrations:read"),
          { provider },
          page,
        ),
        200,
      );
    },
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/integrations/{name}",
      operationId: "getIntegration",
      summary: "Get an integration (never its credentials)",
      tags,
      request: { params: IntegrationNameParamSchema },
      responses: {
        200: jsonResponse(IntegrationSchema, "The integration."),
        ...defaultErrors,
      },
    }),
    async (c) =>
      c.json(
        await services.integrations.get(
          workspaceOf(c, "integrations:read"),
          c.req.valid("param").name,
        ),
        200,
      ),
  );

  app.openapi(
    createRoute({
      method: "patch",
      path: "/v1/integrations/{name}",
      operationId: "updateIntegration",
      summary:
        "Rotate credentials or change the host (resumes paused sources that use it)",
      tags,
      request: {
        params: IntegrationNameParamSchema,
        ...jsonBody(UpdateIntegrationRequestSchema),
      },
      responses: {
        200: jsonResponse(IntegrationSchema, "The updated integration."),
        ...defaultErrors,
        ...notImplementedError,
      },
    }),
    async (c) =>
      c.json(
        await services.integrations.update(
          workspaceOf(c, "integrations:write"),
          c.req.valid("param").name,
          c.req.valid("json"),
        ),
        200,
      ),
  );

  app.openapi(
    createRoute({
      method: "delete",
      path: "/v1/integrations/{name}",
      operationId: "deleteIntegration",
      summary:
        "Delete an integration (409 integration_in_use, with `used_by`, while anything uses it)",
      tags,
      request: { params: IntegrationNameParamSchema },
      responses: {
        204: { description: "Deleted." },
        ...defaultErrors,
      },
    }),
    async (c) => {
      await services.integrations.delete(
        workspaceOf(c, "integrations:write"),
        c.req.valid("param").name,
      );

      return c.body(null, 204);
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/integrations/{name}/test",
      operationId: "testIntegration",
      summary:
        "Test the connection: one cheap authenticated call to the provider; updates status",
      tags,
      request: { params: IntegrationNameParamSchema },
      responses: {
        200: jsonResponse(
          IntegrationSchema,
          "The integration with the test's status (`ok` or `failing`, and `last_error`).",
        ),
        ...defaultErrors,
        ...notImplementedError,
      },
    }),
    async (c) =>
      c.json(
        await services.integrations.test(
          workspaceOf(c, "integrations:write"),
          c.req.valid("param").name,
        ),
        200,
      ),
  );
};
