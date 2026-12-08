import { randomUUID } from "node:crypto";
import { OpenAPIHono } from "@hono/zod-openapi";
import { Hono, type Context } from "hono";
import { bodyLimit } from "hono/body-limit";
import { cors } from "hono/cors";

import type { AppDependencies } from "./deps.js";
import { ApiError, bodyInvalid, parseBearer } from "./errors.js";
import { largeBodyGate, unauthenticatedGuard } from "./http-guards.js";
import { documentIdempotencyHeader } from "./idempotency.js";
import { registerArtifactRoutes } from "./routes/artifacts.js";
import { registerBaseModelRoutes } from "./routes/base-models.js";
import { registerCheckpointRoutes } from "./routes/checkpoints.js";
import { registerDatasetRoutes } from "./routes/datasets.js";
import { registerEnvironmentRoutes } from "./routes/environments.js";
import { registerEvalRoutes } from "./routes/evals.js";
import {
  errorResponse,
  problemResponse as problemJson,
  requireScope,
  securityHeaders,
  type AppEnv,
} from "./routes/helpers.js";
import { registerKeyRoutes } from "./routes/keys.js";
import { registerMediaRoutes } from "./routes/media.js";
import { registerRunRoutes } from "./routes/runs.js";
import { registerIntegrationRoutes } from "./routes/integrations.js";
import { registerSourceRoutes } from "./routes/sources.js";
import { registerTrainerJobRoutes } from "./routes/trainer-jobs.js";
import {
  formatProtocolError,
  isTrainerEndpointPath,
  registerTrainerEndpointRoutes,
} from "./routes/trainer-endpoint.js";
import { registerTrainerRoutes } from "./routes/trainers.js";
import { registerUsageRoutes } from "./routes/usage.js";
import { registerDeploymentRoutes } from "./routes/deployments.js";
import { registerWhoamiRoutes } from "./routes/whoami.js";
import { createServices, type Services } from "./services/index.js";
import { registerMetricsEndpoints } from "./telemetry/endpoint.js";
import { httpTelemetry } from "./telemetry/http.js";
import { withLogContext } from "./telemetry/log.js";
import { metrics } from "./telemetry/metrics.js";
import { serveUiFallback, serveUiFile } from "./ui.js";

export type { AppDependencies } from "./deps.js";

const API_TITLE = "Gradiated Training & Serving API";
export const API_VERSION = "0.2.0-alpha.25";

const REQUEST_ID_RE = /^[A-Za-z0-9._-]{1,128}$/;
/** SDKs push records in 8-16 MiB batches; bigger files go through upload tickets. */
export const MAX_JSON_BODY_BYTES = 32 * 1024 * 1024;
/** A trainer op's body (an RL batch or multimodal batch with base64 media). */
export const MAX_TRAINER_BODY_BYTES = 32 * 1024 * 1024;
/** An env-eval outputs batch body. */
export const MAX_EVAL_OUTPUTS_BODY_BYTES = 16 * 1024 * 1024;
/** Environment bundle push body (upload_id JSON or inline base64 up to 2 MiB decoded). */
export const MAX_ENVIRONMENT_BODY_BYTES = 4 * 1024 * 1024;
/** Large trainer op bodies handled at once per replica. */
const TRAINER_BODY_SLOTS = 4;

/** Trainer op requests and worker results: binary tensors, their own gate. */
const isTrainerPayload = (path: string): boolean =>
  path.startsWith("/v1/trainers/") ||
  /^\/v1\/trainer-jobs\/[^/]+\/(ops|samples)\//.test(path);
/** Large bodies handled at once per replica (src/http-guards.ts). */
const LARGE_BODY_SLOTS = 2;

/** What a browser may send cross-origin (GRAD_CORS_ORIGINS). */
const CORS_REQUEST_HEADERS = [
  "Authorization",
  "Content-Type",
  "Idempotency-Key",
  "Last-Event-ID",
  "X-Request-Id",
  "x-api-key",
  "anthropic-version",
  "X-Grad-Session",
  "X-Grad-Session-Id",
  "X-Session-Id",
];
/** What it may read back. */
const CORS_EXPOSED_HEADERS = [
  "x-request-id",
  "Retry-After",
  "X-Artifact-Sha256",
  "Content-Disposition",
];

const problemResponse = (
  c: Context<AppEnv>,
  status: number,
  code: string,
  title: string,
  detail: string,
): Response =>
  problemJson(c.get("requestId") ?? "req_unknown", status, code, title, detail);

interface GradApp {
  app: OpenAPIHono<AppEnv>;
  services: Services;
  /** SIGTERM: /health/ready answers 503 so traffic moves elsewhere first. */
  startDraining: () => void;
}

export const createGradApp = (deps: AppDependencies): GradApp => {
  const services = createServices(deps);
  let draining = false;
  metrics.buildInfo.set({ version: API_VERSION }, 1);
  const app = new OpenAPIHono<AppEnv>({
    defaultHook: (result) => {
      if (!result.success) {
        throw bodyInvalid(result.error);
      }

      return undefined;
    },
  });

  app.onError((error, c) => {
    const endpointKind = isTrainerEndpointPath(c.req.path);
    if (endpointKind) {
      const status = error instanceof ApiError ? error.status : 500;
      const msg =
        error instanceof ApiError
          ? error.detail || error.message
          : "Internal server error.";
      const etype =
        status === 401
          ? "authentication_error"
          : status === 403
            ? "permission_error"
            : status === 404
              ? "not_found_error"
              : status >= 500
                ? "api_error"
                : "invalid_request_error";

      return formatProtocolError(
        endpointKind,
        status === 503 && endpointKind === "anthropic" ? 529 : status,
        msg,
        status === 503 && endpointKind === "anthropic"
          ? "overloaded_error"
          : etype,
        error instanceof ApiError ? error.code : etype,
      );
    }

    return errorResponse(
      error,
      c.get("requestId") ?? "req_unknown",
      c.req.path,
    );
  });

  app.notFound(
    (c) =>
      (deps.ui && serveUiFallback(c, deps.ui, c.get("requestId"))) ??
      problemResponse(
        c,
        404,
        "route_not_found",
        "Route not found",
        `No route matches ${c.req.method} ${c.req.path}.`,
      ),
  );

  app.use("*", async (c, next) => {
    const incoming = c.req.header("x-request-id");
    const requestId =
      incoming && REQUEST_ID_RE.test(incoming)
        ? incoming
        : `req_${randomUUID()}`;
    c.set("requestId", requestId);
    c.header("x-request-id", requestId);
    await next();
  });

  app.use("*", securityHeaders("/v1/"));

  app.use("*", httpTelemetry());

  // While draining, keep-alive clients reconnect (to another replica) after
  // each response instead of racing the listener's close on an idle socket.
  app.use("*", async (c, next) => {
    await next();
    if (draining) c.header("Connection", "close");
  });

  if (deps.settings.unauthenticated) {
    app.use(
      "*",
      unauthenticatedGuard(deps.settings.corsOrigins, (c, code, detail) =>
        problemResponse(c, 403, code, "Forbidden", detail),
      ),
    );
  }

  const metricsSettings = deps.settings.metrics;
  if (metricsSettings.enabled && !metricsSettings.separatePort) {
    registerMetricsEndpoints(app as unknown as Hono, {
      token: metricsSettings.token,
      sampler: services.telemetry,
      now: () => deps.clock.now(),
    });
  }
  const ui = deps.ui;
  if (ui)
    app.use(
      "*",
      async (c, next) => serveUiFile(c, ui, c.get("requestId")) ?? next(),
    );

  // Browser clients (the Gradiated console) on allowlisted origins: bearer
  // tokens only, never cookies, so no credentials mode. Off by default.
  const corsOrigins = deps.settings.corsOrigins;
  if (corsOrigins.length > 0) {
    app.use(
      "/v1/*",
      cors({
        origin: (origin) => (corsOrigins.includes(origin) ? origin : null),
        allowMethods: ["GET", "POST", "PUT", "PATCH", "DELETE"],
        allowHeaders: CORS_REQUEST_HEADERS,
        exposeHeaders: CORS_EXPOSED_HEADERS,
        maxAge: 600,
      }),
    );
  }

  app.use(
    "/v1/trainers/*",
    bodyLimit({
      maxSize: MAX_TRAINER_BODY_BYTES,
      onError: (c) =>
        problemResponse(
          c,
          413,
          "payload_too_large",
          "Request payload too large",
          `Trainer op bodies are limited to ${MAX_TRAINER_BODY_BYTES / (1024 * 1024)} MiB; split the batch across several forward_backward calls (pass the whole batch's loss scale to each).`,
        ),
    }),
  );

  app.use(
    "/v1/evals/*/outputs",
    bodyLimit({
      maxSize: MAX_EVAL_OUTPUTS_BODY_BYTES,
      onError: (c) =>
        problemResponse(
          c,
          413,
          "payload_too_large",
          "Request payload too large",
          `Env-eval output batches are limited to ${MAX_EVAL_OUTPUTS_BODY_BYTES / (1024 * 1024)} MiB; send fewer outputs per request.`,
        ),
    }),
  );

  app.use(
    "/v1/environments",
    bodyLimit({
      maxSize: MAX_ENVIRONMENT_BODY_BYTES,
      onError: (c) =>
        problemResponse(
          c,
          413,
          "payload_too_large",
          "Request payload too large",
          `Environment creation bodies are limited to ${MAX_ENVIRONMENT_BODY_BYTES / (1024 * 1024)} MiB (2 MiB inline tar.gz); upload larger bundles via POST /v1/uploads with purpose "environment_bundle" and pass upload_id.`,
        ),
    }),
  );

  app.use(
    "/v1/*",
    bodyLimit({
      maxSize: MAX_JSON_BODY_BYTES,
      onError: (c) =>
        problemResponse(
          c,
          413,
          "payload_too_large",
          "Request payload too large",
          `Request bodies are limited to ${MAX_JSON_BODY_BYTES / (1024 * 1024)} MiB; upload large files with an upload ticket.`,
        ),
    }),
  );

  app.get("/health/live", (c) => c.json({ status: "ok" }, 200));

  app.get("/health/ready", async (c) => {
    if (draining) {
      return problemResponse(
        c,
        503,
        "shutting_down",
        "Shutting down",
        "This replica is draining; retry on another one.",
      );
    }
    if (!(await deps.store.ping())) {
      return problemResponse(
        c,
        503,
        "store_unavailable",
        "Database unavailable",
        "The training store failed its readiness check.",
      );
    }

    return c.json({ status: "ready" }, 200);
  });

  app.use("/v1/*", async (c, next) => {
    const workerRoute = c.req.path.startsWith("/v1/trainer-jobs/");
    const endpointKind = isTrainerEndpointPath(c.req.path);
    const bearer = parseBearer(c.req.header("authorization"));
    const apiKeyHeader =
      endpointKind !== null ? c.req.header("x-api-key")?.trim() : undefined;
    const rawToken = bearer ?? (apiKeyHeader || undefined);
    let principal: Awaited<ReturnType<typeof deps.auth.authenticate>>;
    try {
      if (rawToken?.startsWith("grad_ep_")) {
        principal = await services.trainerEndpoint.authenticateToken(rawToken);
      } else {
        principal = await deps.auth.authenticate(rawToken);
      }
    } catch (error) {
      if (workerRoute) {
        metrics.workerAuth.inc({
          mode:
            error instanceof ApiError &&
            error.code === "worker_auth_unavailable"
              ? "kubernetes"
              : "none",
          result: "unavailable",
        });
      }
      throw error;
    }
    if (workerRoute) {
      // AUTH_MODE=none's dev principal is every worker, unauthenticated.
      metrics.workerAuth.inc(
        principal?.worker
          ? { mode: principal.worker.mode, result: "ok" }
          : {
              mode: "none",
              result: principal?.kind === "dev" ? "ok" : "rejected",
            },
      );
    }
    if (!principal) {
      if (endpointKind) {
        return formatProtocolError(
          endpointKind,
          401,
          "Authentication required: provide a valid API key or trainer endpoint token.",
          "authentication_error",
          "unauthorized",
        );
      }

      return problemResponse(
        c,
        401,
        "unauthorized",
        "Authentication required",
        "Provide a valid API key as 'Authorization: Bearer <key>' (SDKs read GRADIATED_API_KEY).",
      );
    }

    c.set("principal", principal);
    // Log lines of a workspace request carry its workspace (never a metric label).
    if (principal.kind === "worker") await next();
    else {
      await withLogContext({ workspace_id: principal.workspaceId }, () =>
        next(),
      );
    }
  });

  // Trainer ops carry binary tensors (base64 strings, about twice their size
  // in heap once parsed, not ten times): they wait on a gate of their own,
  // so RL batches don't queue behind dataset pushes or each other as much.
  app.use("/v1/*", largeBodyGate(LARGE_BODY_SLOTS, isTrainerPayload));
  app.use(
    "/v1/*",
    largeBodyGate(TRAINER_BODY_SLOTS, (path) => !isTrainerPayload(path)),
  );

  // Worker routes check the platform scope before body validation so tenants
  // learn nothing about the protocol from validation errors.
  app.use("/v1/trainer-jobs/*", async (c, next) => {
    requireScope(c, "trainer:worker");
    await next();
  });

  documentIdempotencyHeader(app);

  registerBaseModelRoutes(app, deps);
  registerWhoamiRoutes(app, deps);
  registerDeploymentRoutes(app, deps);
  registerKeyRoutes(app, deps);
  registerDatasetRoutes(app, services, deps.settings.consoleUrl);
  registerEnvironmentRoutes(app, services);
  registerRunRoutes(app, deps, services);
  registerCheckpointRoutes(app, services);
  registerTrainerJobRoutes(app, services);
  registerArtifactRoutes(app, services, deps.settings.consoleUrl);
  registerUsageRoutes(app, services);
  registerEvalRoutes(app, services);
  registerIntegrationRoutes(app, services);
  registerSourceRoutes(app, services);
  registerMediaRoutes(app, services);
  registerTrainerRoutes(app, deps, services);
  registerTrainerEndpointRoutes(app, deps, services);

  app.doc31("/openapi.json", {
    openapi: "3.1.0",
    info: { title: API_TITLE, version: API_VERSION },
  });

  return {
    app,
    services,
    startDraining: () => {
      draining = true;
    },
  };
};

export const createApp = (deps: AppDependencies): OpenAPIHono<AppEnv> =>
  createGradApp(deps).app;

/** The metrics-only app main.ts serves on METRICS_PORT. */
export const createMetricsApp = (
  deps: AppDependencies,
  services: Services,
): Hono => {
  const app = new Hono();
  app.use("*", securityHeaders());
  registerMetricsEndpoints(app, {
    token: deps.settings.metrics?.token,
    sampler: services.telemetry,
    now: () => deps.clock.now(),
  });

  return app;
};

export const buildOpenApiDocument = (
  app: OpenAPIHono<AppEnv>,
): {
  openapi: string;
  info: { title: string; version: string };
  paths?: Record<string, unknown>;
  components?: Record<string, unknown>;
} =>
  app.getOpenAPI31Document({
    openapi: "3.1.0",
    info: { title: API_TITLE, version: API_VERSION },
  }) as {
    openapi: string;
    info: { title: string; version: string };
    paths?: Record<string, unknown>;
    components?: Record<string, unknown>;
  };
