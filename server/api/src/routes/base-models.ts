import { createRoute, type OpenAPIHono, z } from "@hono/zod-openapi";

import { TrainableModelSchema } from "../contracts.js";
import type { AppDependencies } from "../deps.js";
import { defaultErrors, jsonResponse, type AppEnv } from "./helpers.js";

export const registerBaseModelRoutes = (
  app: OpenAPIHono<AppEnv>,
  deps: AppDependencies,
): void => {
  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/base-models",
      operationId: "listBaseModels",
      summary:
        "List trainable base models (the server catalog and price source)",
      tags: ["Models"],
      responses: {
        200: jsonResponse(
          z.object({ data: z.array(TrainableModelSchema) }),
          "Trainable catalog models.",
        ),
        ...defaultErrors,
      },
    }),
    (c) => c.json({ data: [...deps.catalog.list()] }, 200),
  );
};
