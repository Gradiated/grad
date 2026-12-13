import { createJwksCache, createVerifier } from "@gradiated/auth";

import {
  createLocalApiKeyAuth,
  createLocalNoneAuth,
  createNoopBillingAdapter,
  hashApiKey,
  trainerKeysOf,
} from "./adapters.js";
import { createCloudAuth } from "./cloud/auth.js";
import { assertCloudAuthReady, createAuthView } from "./cloud/auth-view.js";
import { createCloudBilling } from "./cloud/billing.js";
import { createEvalModelResolver } from "./cloud/gateway.js";
import {
  createLegacyServiceVerifier,
  createLegacyVerifier,
} from "./cloud/jwt.js";
import { createKmsKeyWrapper } from "./cloud/kms.js";
import { createDeployBridge } from "./cloud/deployments.js";
import { createTokenClient } from "./cloud/token-client.js";
import { createCloudPrices, pricedCatalog } from "./cloud/prices.js";
import {
  createCloudIntegrations,
  createUnconfiguredCloudIntegrations,
} from "./cloud/integrations.js";
import { createCloudTracesAdapter } from "./cloud/traces.js";
import { createEphemeralRuntime } from "./cache/index.js";
import { sanitizeRedisError } from "./cache/backend.js";
import { createModelCatalog } from "./catalog.js";
import { createDbAnchoredClock } from "./clock.js";
import { resolveSettings, type AppDependencies } from "./deps.js";
import {
  CLOUD_CHANNEL_SCOPES,
  type CloudChannel,
  type ServerEnvironment,
} from "./environment.js";
import type { CloudBearer } from "./cloud/http.js";
import { assertMigrated } from "./migrations.js";
import { resolveUiBundle, type UiBundle } from "./ui.js";
import { S3ObjectStore } from "./storage/s3.js";
import { createSecretsCipher } from "./secrets.js";
import { createPostgresStore } from "./store/postgres/index.js";
import { log } from "./telemetry/log.js";
import { instrumentObjectStore } from "./telemetry/storage.js";
import { buildWorkerAuthenticator } from "./worker-auth/index.js";

export const waitForRedis = async (
  ping: () => Promise<boolean>,
): Promise<void> => {
  const deadline = performance.now() + 75_000;
  while (true) {
    // The client normally times out commands after two seconds, but its URL
    // can override that. Wait for the actual result without queuing a second
    // PING. Even a hung command gets at most the startup window plus 2s.
    let timer: NodeJS.Timeout | undefined;
    let reason: string;
    try {
      const pong = await Promise.race([
        ping(),
        new Promise<never>((_, reject) => {
          timer = setTimeout(
            () => reject(new Error("PING timed out")),
            Math.max(0, deadline + 2_000 - performance.now()),
          );
        }),
      ]);
      if (pong) return;
      reason = "unexpected PING response";
    } catch (error) {
      reason = sanitizeRedisError(error).message;
    } finally {
      clearTimeout(timer);
    }

    const remaining = deadline - performance.now();
    if (remaining <= 0) {
      throw new Error(`Redis startup check failed: ${reason}`);
    }
    await new Promise((resolve) =>
      setTimeout(resolve, Math.min(1_000, remaining)),
    );
  }
};

export const buildDependencies = async (
  env: ServerEnvironment,
): Promise<AppDependencies> => {
  if (env.AUTH_MODE === "cloud") {
    await assertCloudAuthReady(env.GRAD_CLOUD_AUTH_DATABASE_URL as string);
  }

  const clock = createDbAnchoredClock();
  const ephemeral = createEphemeralRuntime({
    redisUrl: env.REDIS_URL,
    caFile: env.REDIS_CA_FILE,
    clock,
  });
  const store = createPostgresStore({
    connectionString: env.DATABASE_URL,
    clock,
    cache: ephemeral.cache,
    workers: ephemeral.workers,
    notify: ephemeral.notify,
  });
  if (env.MIGRATE_ON_BOOT) await store.migrate();
  else await assertMigrated(env.DATABASE_URL);
  // Lease times follow the database clock: sync now and every minute.
  await clock.sync(store.dbNow);
  setInterval(() => {
    clock.sync(store.dbNow).catch((error: unknown) => {
      // The clock runs on from its last sync meanwhile.
      log("warn", "database clock sync failed", { error });
    });
  }, 60_000).unref();

  const storage = instrumentObjectStore(
    new S3ObjectStore({
      bucket: env.S3_BUCKET,
      region: env.S3_REGION,
      endpoint: env.S3_ENDPOINT,
      publicEndpoint: env.S3_PUBLIC_ENDPOINT,
    }),
  );

  const trainerKeyHash =
    env.TRAINER_API_KEY_HASH ??
    (env.TRAINER_API_KEY ? hashApiKey(env.TRAINER_API_KEY) : undefined);
  const workers = buildWorkerAuthenticator(env.workerAuth, {
    staticKeys: trainerKeysOf(trainerKeyHash, env.trainerKeys),
    tokens: store.workerTokens,
    clock,
    cacheBackend: ephemeral.cache,
  });
  // One key cache (@gradiated/auth) for every verifier of the product's tokens.
  const now = () => clock.now().getTime();
  const jwks =
    env.AUTH_MODE === "cloud" && env.GRAD_CLOUD_JWKS_URL
      ? createJwksCache({ url: env.GRAD_CLOUD_JWKS_URL, now })
      : null;
  await jwks?.prefetch();
  const issuer = env.GRAD_CLOUD_JWT_ISSUER as string;
  const jwt = jwks
    ? createVerifier({
        issuer,
        audience: env.GRAD_CLOUD_TRAINING_AUDIENCE ?? issuer,
        jwks,
        now,
      })
    : null;
  const legacyUserJwt =
    jwks && env.GRAD_CLOUD_LEGACY_USER_JWTS
      ? createLegacyVerifier({ keys: jwks, issuer, clock })
      : null;
  const legacyServiceJwt =
    jwks && env.GRAD_CLOUD_LEGACY_SERVICE_JWTS
      ? createLegacyServiceVerifier({ keys: jwks, issuer, clock })
      : null;
  const cloudTokens =
    env.GRAD_CLOUD_TOKEN_URL && env.GRAD_CLOUD_CLIENT_ASSERTION_FILE
      ? {
          client: createTokenClient({
            tokenUrl: env.GRAD_CLOUD_TOKEN_URL,
            clientId: env.GRAD_CLOUD_CLIENT_ID,
            assertionFile: env.GRAD_CLOUD_CLIENT_ASSERTION_FILE,
            clock,
          }),
          internal:
            env.GRAD_CLOUD_INTERNAL_AUDIENCE ??
            `${issuer.replace(/\/+$/, "")}/internal`,
        }
      : null;
  // Each channel to the product sends a service access token once it is
  // listed in GRAD_CLOUD_SERVICE_TOKEN_CHANNELS, else CLOUD_SERVICE_TOKEN.
  const channelBearer = (channel: CloudChannel): CloudBearer => {
    if (cloudTokens && env.serviceTokenChannels.has(channel)) {
      const scope = CLOUD_CHANNEL_SCOPES[channel];
      return {
        token: () =>
          cloudTokens.client.serviceToken(cloudTokens.internal, scope),
        refused: (token) => cloudTokens.client.refused(token),
      };
    }
    return env.CLOUD_SERVICE_TOKEN as string;
  };
  const auth =
    env.AUTH_MODE === "cloud"
      ? createCloudAuth({
          view: createAuthView(env.GRAD_CLOUD_AUTH_DATABASE_URL as string),
          verifier: jwt as NonNullable<typeof jwt>,
          issuer,
          legacyUserJwt,
          ...(env.GRAD_CLOUD_USER_CLIENTS
            ? {
                userClients: new Set(
                  env.GRAD_CLOUD_USER_CLIENTS.split(",")
                    .map((c) => c.trim())
                    .filter(Boolean),
                ),
              }
            : {}),
          workers,
          clock,
          cache: { backend: ephemeral.cache },
        })
      : env.AUTH_MODE === "api_key"
        ? createLocalApiKeyAuth({
            adminKeyHash: env.ADMIN_API_KEY_HASH,
            workers,
            workspaceId: env.DEFAULT_WORKSPACE_ID,
            lookup: store.apiKeys,
          })
        : createLocalNoneAuth(env.DEFAULT_WORKSPACE_ID);

  let ui: UiBundle | null = null;
  if (env.uiEnabled) {
    ui = resolveUiBundle(env.UI_DIR);
    if (!ui) {
      log(
        "warn",
        `UI_ENABLED but no built UI found${env.UI_DIR ? ` in UI_DIR=${env.UI_DIR}` : ""}: run \`pnpm -C server/ui build\` (the image ships one).`,
      );
    }
  }

  const catalog = createModelCatalog(
    env.GRAD_EXTRA_MODELS_JSON,
    env.GRAD_JUDGE_MODELS_JSON,
  );
  const prices =
    env.BILLING_MODE === "cloud"
      ? createCloudPrices({
          url: env.GRAD_CLOUD_PRICES_URL as string,
          token: channelBearer("prices"),
          clock,
        })
      : null;
  // The first price list before serving; an outage keeps going (creates 503).
  await prices?.refresh(true);

  return {
    store,
    storage,
    ui,
    ephemeral,
    opStreamBus: ephemeral.opStreamBus,
    auth,
    jwt,
    legacyServiceJwt,
    cloudTokens,
    deployBridge:
      env.AUTH_MODE === "cloud" && cloudTokens && env.CLOUD_INTERNAL_API_URL
        ? createDeployBridge({
            internalApiBaseUrl: env.CLOUD_INTERNAL_API_URL,
            tokens: cloudTokens.client,
            resource: cloudTokens.internal,
          })
        : null,
    prices,
    billing: prices
      ? createCloudBilling({
          baseUrl: env.GRAD_CLOUD_BILLING_URL as string,
          token: channelBearer("billing_check"),
          usageToken: channelBearer("billing_usage"),
          prices,
          clock,
          cacheBackend: ephemeral.cache,
          gatewayBillsEvals: env.GRAD_CLOUD_GATEWAY_URL !== undefined,
        })
      : createNoopBillingAdapter(),
    evalModels: env.GRAD_CLOUD_GATEWAY_URL
      ? createEvalModelResolver({
          internalApiBaseUrl: env.CLOUD_INTERNAL_API_URL as string,
          serviceToken: env.CLOUD_SERVICE_TOKEN as string,
        })
      : null,
    catalog: prices ? pricedCatalog(catalog, prices) : catalog,
    clock,
    inferenceConfigured: env.inferenceConfigured,
    secrets: createSecretsCipher({
      key: env.GRAD_SECRETS_KEY,
      oldKeys: env.GRAD_SECRETS_KEYS_OLD,
      kmsKeyId: env.GRAD_SECRETS_KMS_KEY_ID,
      kms: env.GRAD_SECRETS_KMS_KEY_ID
        ? createKmsKeyWrapper({ region: env.S3_REGION })
        : undefined,
    }),
    // The `gradiated` source reads Cloud gateway traces: Cloud only, and
    // only once the product serves traces:pull (GRAD_CLOUD_TRACES_ENABLED).
    traces:
      env.AUTH_MODE === "cloud" &&
      env.GRAD_CLOUD_TRACES_ENABLED &&
      env.CLOUD_INTERNAL_API_URL &&
      env.CLOUD_SERVICE_TOKEN
        ? createCloudTracesAdapter({
            internalApiBaseUrl: env.CLOUD_INTERNAL_API_URL,
            serviceToken: env.CLOUD_SERVICE_TOKEN,
          })
        : null,
    // Cloud keeps integrations in the main API, never in grad's own table.
    integrations:
      env.AUTH_MODE !== "cloud"
        ? null
        : env.CLOUD_INTERNAL_API_URL && env.CLOUD_SERVICE_TOKEN
          ? createCloudIntegrations({
              internalApiBaseUrl: env.CLOUD_INTERNAL_API_URL,
              serviceToken: channelBearer("integrations"),
            })
          : createUnconfiguredCloudIntegrations(),
    settings: resolveSettings({
      maxAttempts: env.MAX_ATTEMPTS,
      maxPreemptions: env.MAX_PREEMPTIONS,
      workerAutoscaling: env.GRAD_WORKER_AUTOSCALING,
      queue: {
        maxRunning: {
          train: env.GRAD_MAX_RUNNING_PER_WORKSPACE_TRAIN,
          import: env.GRAD_MAX_RUNNING_PER_WORKSPACE_IMPORT,
          eval: env.GRAD_MAX_RUNNING_PER_WORKSPACE_EVAL,
          trainer: env.GRAD_MAX_RUNNING_PER_WORKSPACE_TRAINER,
        },
        maxQueued: env.GRAD_MAX_QUEUED_PER_WORKSPACE,
      },
      ssePollMs: env.SSE_POLL_MS,
      jobEventRetentionDays: env.JOB_EVENT_RETENTION_DAYS,
      orphanBlobDays: env.ORPHAN_BLOB_DAYS,
      workspacePurgeDelaySeconds: env.GRAD_WORKSPACE_PURGE_DELAY_SECONDS,
      corsOrigins: env.corsOrigins,
      consoleUrl: env.consoleUrl,
      unauthenticated: env.AUTH_MODE === "none",
      keysManagedByCloud: env.AUTH_MODE === "cloud",
      blockPrivateUrls: env.AUTH_MODE === "cloud",
      sourceSyncIntervalSeconds: env.SOURCE_SYNC_INTERVAL_SECONDS,
      sourceReconciliationSeconds: env.SOURCE_RECONCILIATION_SECONDS,
      metrics: {
        enabled: env.METRICS_ENABLED,
        token: env.METRICS_TOKEN,
        separatePort: env.METRICS_PORT !== undefined,
        workspaceLabel: env.METRICS_WORKSPACE_LABEL,
      },
    }),
  };
};
