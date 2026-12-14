import { parseBearer } from "@gradiated/auth";
import { createRoute, z, type OpenAPIHono } from "@hono/zod-openapi";
import type { Context } from "hono";

import { isCloudMode } from "../cloud/gateway.js";
import type { DeployCall, DeployScope } from "../cloud/deployments.js";
import type { AppDependencies } from "../deps.js";
import { ApiError, unauthorized } from "../errors.js";
import {
  defaultErrors,
  jsonBody,
  jsonResponse,
  type AppEnv,
} from "./helpers.js";

/**
 * Deploy on Gradiated Cloud with a login (`grad login`): a user's access
 * token is for grad only, so these routes carry deploy and the model reads
 * a handle needs to the product, on a delegated token (cloud/deployments.ts).
 * `grad_` API keys keep calling the product's public routes directly
 * (`/api/v1/credentials/current`, `/api/v1/workspaces/{ws}/tasks/…`), and
 * are refused here. A self-hosted server answers 404 deploy_unavailable.
 */

const ModelParam = z
  .string()
  .min(1)
  .max(128)
  .refine((v) => v !== "." && v !== "..", "Not a model name.")
  .openapi({ param: { name: "model", in: "path" }, example: "support-triage" });
const VersionParam = z
  .string()
  .min(1)
  .max(256)
  .refine((v) => v !== "." && v !== "..", "Not a version.")
  .openapi({ param: { name: "version", in: "path" }, example: "v3" });

const DeploymentIdentitySchema = z
  .object({
    user_id: z.string(),
    role: z.string().openapi({ description: "`admin` or `member`." }),
    workspace_id: z.string(),
    workspace_name: z.string().nullable().optional(),
    organization_id: z.string(),
    organization_name: z.string().nullable().optional(),
    organization_slug: z.string().openapi({
      description:
        "The organization's slug: served models are `<slug>/<model>`.",
    }),
  })
  .passthrough()
  .openapi("DeploymentIdentity");

const DeployedModelSchema = z
  .object({
    id: z.string(),
    name: z.string(),
    production_version_id: z.string().nullable().optional(),
  })
  .passthrough()
  .openapi("DeployedModel", {
    description: "A served model (the Cloud API's task record).",
  });

const DeployedVersionSchema = z
  .object({ id: z.string(), name: z.string() })
  .passthrough()
  .openapi("DeployedModelVersion", {
    description:
      "A version of a served model (the Cloud API's version record: status, adapter, qualification, contract).",
  });

const PublishVersionSchema = z
  .object({
    artifact: z.string().min(1).max(256).openapi({
      description: "The grad artifact to publish: `name@version`.",
    }),
    name: z
      .string()
      .min(1)
      .max(128)
      .regex(/^[a-zA-Z0-9][a-zA-Z0-9._-]*$/)
      .optional()
      .openapi({ description: "Version name. Defaults to the artifact's." }),
  })
  .strict()
  .openapi("PublishModelVersion");

const PromoteSchema = z
  .object({
    version_id: z
      .string()
      .min(1)
      .max(256)
      .openapi({ description: "The version's name or id." }),
  })
  .strict()
  .openapi("PromoteModelVersion");

const PlaygroundCredentialSchema = z
  .object({
    secret: z.string().openapi({
      description: "A one-hour hidden inference API key (`grad_…`).",
    }),
    expires_at: z
      .string()
      .openapi({ description: "ISO-8601 expiry timestamp of the key." }),
  })
  .passthrough()
  .openapi("DeploymentPlaygroundCredential");

const segment = (value: string) => encodeURIComponent(value);

export const registerDeploymentRoutes = (
  app: OpenAPIHono<AppEnv>,
  deps: AppDependencies,
): void => {
  /** The caller's access token, after checking deploy can run here for them. */
  const loginOf = (c: Context<AppEnv>) => {
    const bridge = deps.deployBridge;
    if (!bridge) {
      if (isCloudMode(deps)) {
        throw new ApiError(
          503,
          "deploy_unavailable",
          "Deploy unavailable",
          "This Gradiated Cloud server is not configured to deploy for logins (GRAD_CLOUD_TOKEN_URL, CLOUD_INTERNAL_API_URL).",
        );
      }
      throw new ApiError(
        404,
        "deploy_unavailable",
        "Deploy unavailable",
        "Deploy is Gradiated Cloud only: a self-hosted grad server trains models but doesn't serve them. Download the artifact and serve it yourself (docs/ARTIFACT_FORMATS.md).",
      );
    }
    const principal = c.get("principal");
    if (principal.authKind === "api_key") {
      throw new ApiError(
        403,
        "api_key_deploys_direct",
        "Use the Cloud API",
        "API keys deploy through the Gradiated Cloud API directly (/api/v1/workspaces/{ws}/tasks/…); these routes are for `grad login` sessions.",
      );
    }
    // The access token the request was authenticated with (a legacy
    // training JWT can't be exchanged).
    const bearer = parseBearer({
      authorization: c.req.header("authorization"),
    });
    if (principal.authKind !== "session" || bearer.kind !== "access") {
      throw unauthorized(
        "Deploy needs a Gradiated Cloud login: run `grad login`, or use an API key with the Cloud API.",
      );
    }
    const token = `grada_${bearer.secret}`;

    return { bridge, token, workspaceId: principal.workspaceId };
  };

  const call = async (
    c: Context<AppEnv>,
    scope: DeployScope,
    request: Pick<DeployCall, "method" | "path" | "body">,
  ) => {
    const { bridge, token, workspaceId } = loginOf(c);

    return bridge.call({ userToken: token, workspaceId, scope, ...request });
  };

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/deployments/identity",
      operationId: "getDeploymentIdentity",
      summary: "Identify the signed-in user's Cloud workspace and organization",
      description:
        "Gradiated Cloud with a `grad login` session: the user's membership of the session's workspace, from the Cloud API. API keys use `GET /api/v1/credentials/current` instead (403 `api_key_deploys_direct` here); a self-hosted server answers 404 `deploy_unavailable`.",
      tags: ["Deployments"],
      responses: {
        200: jsonResponse(
          DeploymentIdentitySchema,
          "The user, workspace and organization.",
        ),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const res = await call(c, "models:read", {
        method: "GET",
        path: "/member",
      });

      return c.json(res.json as z.infer<typeof DeploymentIdentitySchema>, 200);
    },
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/deployments/models/{model}",
      operationId: "getDeployedModel",
      summary: "Get a served model",
      description:
        "Gradiated Cloud with a `grad login` session: the model's record (its production version). API keys use the Cloud API directly.",
      tags: ["Deployments"],
      request: { params: z.object({ model: ModelParam }) },
      responses: {
        200: jsonResponse(DeployedModelSchema, "The served model."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const { model } = c.req.valid("param");
      const res = await call(c, "models:read", {
        method: "GET",
        path: `/tasks/${segment(model)}`,
      });

      return c.json(res.json as z.infer<typeof DeployedModelSchema>, 200);
    },
  );

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/deployments/models/{model}/versions/{version}",
      operationId: "getDeployedModelVersion",
      summary: "Get a version of a served model",
      description:
        "Gradiated Cloud with a `grad login` session: the version's record and contract. API keys use the Cloud API directly.",
      tags: ["Deployments"],
      request: {
        params: z.object({ model: ModelParam, version: VersionParam }),
      },
      responses: {
        200: jsonResponse(DeployedVersionSchema, "The version."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const { model, version } = c.req.valid("param");
      const res = await call(c, "models:read", {
        method: "GET",
        path: `/tasks/${segment(model)}/versions/${segment(version)}`,
      });

      return c.json(res.json as z.infer<typeof DeployedVersionSchema>, 200);
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/deployments/models/{model}/versions",
      operationId: "publishDeployedModelVersion",
      summary: "Publish an artifact as a version of a served model",
      description:
        "Gradiated Cloud with a `grad login` session (workspace admins): the Cloud API's publish. The version is tested on serving capacity and not promoted; the same artifact again returns its version (200). API keys use the Cloud API directly.",
      tags: ["Deployments"],
      request: {
        params: z.object({ model: ModelParam }),
        ...jsonBody(PublishVersionSchema),
      },
      responses: {
        200: jsonResponse(DeployedVersionSchema, "The artifact's version."),
        201: jsonResponse(DeployedVersionSchema, "The new version."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const { model } = c.req.valid("param");
      const res = await call(c, "models:deploy", {
        method: "POST",
        path: `/tasks/${segment(model)}/versions`,
        body: c.req.valid("json"),
      });

      return c.json(
        res.json as z.infer<typeof DeployedVersionSchema>,
        res.status === 201 ? 201 : 200,
      );
    },
  );

  app.openapi(
    createRoute({
      method: "put",
      path: "/v1/deployments/models/{model}/production",
      operationId: "promoteDeployedModelVersion",
      summary: "Promote a version of a served model to production",
      description:
        "Gradiated Cloud with a `grad login` session (workspace admins): the Cloud API's promote. 409: serving rejected the version; 503: no capacity could test it yet. API keys use the Cloud API directly.",
      tags: ["Deployments"],
      request: {
        params: z.object({ model: ModelParam }),
        ...jsonBody(PromoteSchema),
      },
      responses: {
        200: jsonResponse(DeployedModelSchema, "The model, promoted."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const { model } = c.req.valid("param");
      const res = await call(c, "models:deploy", {
        method: "PUT",
        path: `/tasks/${segment(model)}/production`,
        body: c.req.valid("json"),
      });

      return c.json(res.json as z.infer<typeof DeployedModelSchema>, 200);
    },
  );

  app.openapi(
    createRoute({
      method: "post",
      path: "/v1/deployments/playground-credential",
      operationId: "createDeploymentPlaygroundCredential",
      summary: "Create a one-hour inference key for the CLI deploy playground",
      description:
        "Gradiated Cloud with a `grad login` session: mints or rotates the signed-in member's hidden one-hour playground inference key (`grad_…`) so `grad deploy` can chat with the deployed model immediately. API keys call inference directly (403 `api_key_deploys_direct` here); a self-hosted server answers 404 `deploy_unavailable`.",
      tags: ["Deployments"],
      responses: {
        201: jsonResponse(
          PlaygroundCredentialSchema,
          "A one-hour hidden inference key.",
        ),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const res = await call(c, "models:read", {
        method: "POST",
        path: "/playground-credentials",
      });

      c.header("Cache-Control", "no-store");
      return c.json(
        res.json as z.infer<typeof PlaygroundCredentialSchema>,
        201,
      );
    },
  );
};
