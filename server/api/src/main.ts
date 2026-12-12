import type { Server } from "node:http";

import { serve } from "@hono/node-server";

import { API_VERSION, createGradApp, createMetricsApp } from "./app.js";
import { buildDependencies, waitForRedis } from "./bootstrap.js";
import { reportIgnoredLocalIntegrations } from "./integrations/adapter.js";
import { log, setLogComponent } from "./telemetry/log.js";
import { parseServerEnvironment } from "./environment.js";
import { createInternalApp } from "./routes/internal.js";
import { runMigrations } from "./migrations.js";
import { gracefulShutdown } from "./shutdown.js";
import { startTracing, stopTracing } from "./telemetry/tracing.js";
import { runWorker } from "./worker/main.js";

// A stray rejection is a bug to log, not a reason to take the replica down.
process.on("unhandledRejection", (reason: unknown) => {
  log("error", "unhandled promise rejection", {
    error: reason,
  });
});

const main = async () => {
  const env = parseServerEnvironment();
  for (const warning of env.warnings) log("warn", warning);
  const tracing = await startTracing(process.env, { version: API_VERSION });

  const deps = await buildDependencies(env);
  const { app, services, startDraining } = createGradApp(deps);
  // Cloud ignores grad's own integrations table (rows 0026 made from old
  // secrets): say how many, once.
  if (deps.integrations) await reportIgnoredLocalIntegrations(deps.store);

  if (env.REDIS_REQUIRED_AT_STARTUP) {
    try {
      if (deps.ephemeral?.mode !== "redis") {
        throw new Error("Redis startup check requires a Redis client.");
      }
      await waitForRedis(deps.ephemeral.ping);
    } catch (error) {
      await Promise.allSettled([
        deps.ephemeral?.close(),
        deps.store.close(),
        stopTracing(),
      ]);
      throw error;
    }
  }
  services.maintenance.start(env.MAINTENANCE_INTERVAL_MS);
  const stopRedisProbe = env.METRICS_ENABLED
    ? deps.ephemeral?.startRedisProbe?.()
    : undefined;

  const server = serve({
    fetch: app.fetch,
    hostname: env.HOST,
    port: env.PORT,
  });
  const metricsServer =
    env.METRICS_ENABLED && env.METRICS_PORT !== undefined
      ? serve({
          fetch: createMetricsApp(deps, services).fetch,
          hostname: env.HOST,
          port: env.METRICS_PORT,
        })
      : null;
  const { internalPort, orchestratorKeys } = env.workerAuth;
  const internalServer =
    internalPort !== undefined
      ? serve({
          fetch: createInternalApp({
            tokens: deps.store.workerTokens,
            clock: deps.clock,
            orchestratorKeys,
            activeWorkerIds: (now, kinds) =>
              deps.store.telemetry.activeWorkerIds(now, kinds),
            cloud: deps.jwt
              ? {
                  jwt: deps.jwt,
                  legacyJwt: deps.legacyServiceJwt ?? null,
                  deps,
                  services,
                }
              : undefined,
          }).fetch,
          hostname: env.HOST,
          port: internalPort,
        })
      : null;
  log("info", "grad-server listening", {
    url: `http://${env.HOST}:${env.PORT}`,
    auth_mode: env.AUTH_MODE,
    storage: env.S3_ENDPOINT ? `s3 ${env.S3_ENDPOINT}` : "s3",
    evals: deps.inferenceConfigured
      ? "on eval workers"
      : "unavailable (no GRAD_INFERENCE_BASE_URL)",
    metrics: env.METRICS_ENABLED
      ? `:${env.METRICS_PORT ?? env.PORT}/metrics`
      : "off",
    tracing: tracing ? "otlp" : "off",
    worker_auth: env.workerAuth.modes.join(","),
    internal: internalPort !== undefined ? `:${internalPort}` : "off",
    ephemeral: env.REDIS_URL ? "redis" : "memory",
    op_stream: env.REDIS_URL ? "redis" : "memory",
    ui: deps.ui ? `http://${env.HOST}:${env.PORT}/` : "disabled",
  });

  let stopping = false;
  const shutdown = async (signal: string) => {
    if (stopping) return;
    stopping = true;
    log("info", "grad-server shutting down", { signal });
    const ok = await gracefulShutdown({
      servers: [server, internalServer, metricsServer].filter(
        (s) => s !== null,
      ) as Server[],
      startDraining,
      drainMs: env.SHUTDOWN_DRAIN_SECONDS * 1000,
      stopBackground: async () => {
        stopRedisProbe?.();
        await services.maintenance.stop();
        // Ends every SSE stream now; clients resume on another replica with Last-Event-ID.
        await services.events.close();
        // Ends trainer long-polls now; SDKs and workers poll again elsewhere.
        await services.trainerSignals.close();
        // Ends trainer sample SSE streams and closes Redis/Valkey readers.
        await services.opStreamBus.close();
      },
      closeResources: async () => {
        await deps.ephemeral?.close();
        await deps.store.close();
        await stopTracing();
      },
    });
    process.exit(ok ? 0 : 1);
  };

  process.once("SIGTERM", () => void shutdown("SIGTERM"));
  process.once("SIGINT", () => void shutdown("SIGINT"));
};

const migrateOnly = async () => {
  const applied = await runMigrations(process.env.DATABASE_URL);
  log("info", "grad-server migrations applied", { applied });
};

const command = process.argv[2];
if (command === "migrate") setLogComponent("migrate");
if (command === "worker") setLogComponent("eval-worker");
(command === "migrate"
  ? migrateOnly()
  : command === "worker"
    ? runWorker(process.argv.slice(3))
    : main()
).catch((error: unknown) => {
  // The worker's promise settles when its loop ends, so it fails mid-run too.
  log(
    "error",
    command === "worker"
      ? "grad-server worker stopped on an error"
      : "grad-server failed to start",
    { error },
  );
  process.exit(1);
});
