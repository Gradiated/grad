import { createRoute, type OpenAPIHono } from "@hono/zod-openapi";

import {
  ApiKeySchema,
  CreateApiKeyRequestSchema,
  CreatedApiKeySchema,
  pageOf,
  PageQuerySchema,
} from "../contracts.js";
import type { AppDependencies } from "../deps.js";
import { ApiError, notFound } from "../errors.js";
import { createOnce, idempotencyOf } from "../idempotency.js";
import {
  defaultErrors,
  IdParamSchema,
  jsonResponse,
  workspaceOf,
  type AppEnv,
} from "./helpers.js";

/** AUTH_MODE=cloud: every /v1/keys request answers 501. */
const keysManagedByCloud = (): never => {
  throw new ApiError(
    501,
    "keys_managed_by_cloud",
    "API keys are managed by Gradiated Cloud",
    "Create and revoke API keys in the Gradiated console (Settings, API keys); they work for training and inference.",
  );
};

export const registerKeyRoutes = (
  app: OpenAPIHono<AppEnv>,
  deps: AppDependencies,
): void => {
  // AUTH_MODE=cloud: keys live in the Gradiated console, not here.
  if (deps.settings.keysManagedByCloud) {
    app.use("/v1/keys", keysManagedByCloud);
    app.use("/v1/keys/*", keysManagedByCloud);
  }

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/keys",
      operationId: "createApiKey",
      summary:
        "Create a scoped workspace API key (trainer worker keys are platform config, not keys)",
      tags: ["Keys"],
      request: {
        body: {
          required: true,
          content: {
            "application/json": { schema: CreateApiKeyRequestSchema },
          },
        },
      },
      responses: {
        201: jsonResponse(
          CreatedApiKeySchema,
          "Created API key (secret returned once).",
        ),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const workspaceId = workspaceOf(c, "admin");
      const input = c.req.valid("json");
      const idempotency = await idempotencyOf(c);
      const created = await createOnce(
        idempotency,
        (key) => deps.store.apiKeys.findIdempotent(workspaceId, key),
        () => {
          // The secret is never stored, so a replay cannot return it.
          throw new ApiError(
            409,
            "idempotency_replay_unavailable",
            "Response not replayable",
            "The first request with this Idempotency-Key created the key, but its secret is shown only once. List the keys to find it, or revoke it and create a new one.",
          );
        },
        async () =>
          deps.store.apiKeys.create({
            workspaceId,
            name: input.name,
            scopes: [...new Set(input.scopes)],
            idempotency,
          }),
      );

      return c.json(created.value, 201);
    },
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/keys",
      operationId: "listApiKeys",
      summary: "List workspace API keys",
      tags: ["Keys"],
      request: { query: PageQuerySchema },
      responses: {
        200: jsonResponse(pageOf(ApiKeySchema), "Workspace keys."),
        ...defaultErrors,
      },
    }),
    async (c) =>
      c.json(
        await deps.store.apiKeys.list(
          workspaceOf(c, "admin"),
          c.req.valid("query"),
        ),
        200,
      ),
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/keys/{id}",
      operationId: "getApiKey",
      summary: "Get a workspace API key by id (metadata only)",
      tags: ["Keys"],
      request: { params: IdParamSchema },
      responses: {
        200: jsonResponse(ApiKeySchema, "Workspace API key."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const { id } = c.req.valid("param");
      const key = await deps.store.apiKeys.get(workspaceOf(c, "admin"), id);
      if (!key) throw notFound("key", id);

      return c.json(key, 200);
    },
  );

  app.openapi(
    createRoute({
      method: "delete",
      path: "/v1/keys/{id}",
      operationId: "revokeApiKey",
      summary: "Revoke a workspace API key",
      tags: ["Keys"],
      request: { params: IdParamSchema },
      responses: {
        200: jsonResponse(ApiKeySchema, "Revoked API key."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const { id } = c.req.valid("param");
      const revoked = await deps.store.apiKeys.revoke(
        workspaceOf(c, "admin"),
        id,
      );
      if (!revoked) throw notFound("key", id);

      return c.json(revoked, 200);
    },
  );
};
