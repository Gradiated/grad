import { createRoute, type OpenAPIHono } from "@hono/zod-openapi";

import type { AuthKind, AuthPrincipal } from "../adapters.js";
import { isCloudMode } from "../cloud/gateway.js";
import { WhoamiResponseSchema } from "../contracts.js";
import { consolePath, consoleUrlField, type AppDependencies } from "../deps.js";
import { defaultErrors, jsonResponse, type AppEnv } from "./helpers.js";

const resolveAuthKind = (principal: AuthPrincipal): AuthKind => {
  if (principal.authKind) return principal.authKind;
  if (principal.kind === "dev") return "dev";
  if (principal.kind === "worker") return "worker";
  if (principal.actor.startsWith("user:")) return "session";

  return "api_key";
};

export const registerWhoamiRoutes = (
  app: OpenAPIHono<AppEnv>,
  deps: AppDependencies,
): void => {
  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/whoami",
      operationId: "whoami",
      summary: "Identify the authenticated caller, workspace, and server mode",
      tags: ["Auth"],
      responses: {
        200: jsonResponse(
          WhoamiResponseSchema,
          "Authenticated identity and server capabilities.",
        ),
        ...defaultErrors,
      },
    }),
    (c) => {
      const principal = c.get("principal");

      const deployment_mode = isCloudMode(deps)
        ? ("cloud" as const)
        : ("self-hosted" as const);

      return c.json(
        {
          workspace_id: principal.workspaceId,
          workspace_name: principal.workspaceName ?? null,
          auth_kind: resolveAuthKind(principal),
          deployment_mode,
          capabilities: {
            inference_evals: deps.inferenceConfigured,
          },
          console_url:
            consoleUrlField(deps.settings.consoleUrl, consolePath.runs())
              .console_url ?? null,
        },
        200,
      );
    },
  );
};
