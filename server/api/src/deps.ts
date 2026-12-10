import type { IntegrationsAdapter } from "./integrations/adapter.js";
import type { AuthAdapter, BillingAdapter, TracesAdapter } from "./adapters.js";
import type { EphemeralRuntime } from "./cache/index.js";
import type { EvalModelResolver } from "./cloud/gateway.js";
import type { Verifier } from "@gradiated/auth";

import type { LegacyServiceVerifier } from "./cloud/jwt.js";
import type { DeployBridge } from "./cloud/deployments.js";
import type { TokenClient } from "./cloud/token-client.js";

/** grad-server's token client and the resource URIs of docs/AUTH_TOKENS.md §2. */
export interface CloudTokens {
  client: TokenClient;
  /** The product's internal routes. */
  internal: string;
}
import type { CloudPrices } from "./cloud/prices.js";
import type { ModelCatalog } from "./catalog.js";
import type { Clock } from "./clock.js";
import type { SecretsCipher } from "./secrets.js";
import type { OpStreamBus } from "./services/op-stream-bus.js";
import type { ObjectStore } from "./storage/types.js";
import type { JobKind, QueueCaps, Store } from "./store/types.js";
import type { UiBundle } from "./ui.js";

/** Server settings, every one resolved (resolveSettings applies the defaults). */
interface AppSettings {
  /** Attempts that end without a result (a lost lease, a worker error) before a job fails. */
  maxAttempts: number;
  /** Preempted attempts in a row a job survives (MAX_PREEMPTIONS). */
  maxPreemptions: number;
  /** A queued run nobody claimed for this long is waiting_for_compute. */
  waitingForComputeSeconds: number;
  /** Workers scale from zero (KEDA): waiting runs say a worker is starting. */
  workerAutoscaling: boolean;
  /** The SSE event hub's safety poll interval (SSE_POLL_MS). */
  ssePollMs: number;
  /** Event streams one API key may hold open per replica. */
  sseStreamsPerKey: number;
  /** Maximum concurrent OpenAI/Anthropic trainer endpoint requests per replica. */
  trainerEndpointMaxConcurrency: number;
  /** Bill an open attempt once this many tokens are unbilled ... */
  usageFlushTokens: number;
  /** ... or once this long passed since its last usage row. */
  usageFlushSeconds: number;
  /** AUTH_MODE=cloud: /v1/keys answers 501 keys_managed_by_cloud. */
  keysManagedByCloud: boolean;
  /** AUTH_MODE=cloud: block loopback/RFC1918/CGNAT/ULA IPs in user-supplied URLs. */
  blockPrivateUrls: boolean;
  /** AUTH_MODE=none: refuse public Host names and cross-site browser requests. */
  unauthenticated: boolean;
  /** Browser origins allowed cross-origin on /v1 (GRAD_CORS_ORIGINS; empty: none). */
  corsOrigins: readonly string[];
  /** Base URL of the web console for deep-links (GRAD_CONSOLE_URL, trimmed, no trailing slash; null: omitted). */
  consoleUrl: string | null;
  /** Seconds between a workspace delete and its purge. */
  workspacePurgeDelaySeconds: number;
  /** A source starts at most one sync per this long (live tests use 0). */
  sourceSyncIntervalSeconds: number;
  sourceReconciliationSeconds: number;
  /** A new source's version_interval. */
  sourceVersionIntervalSeconds: number;
  /** Waiting records that commit a scheduled sync's version at once. */
  sourceVersionMaxRecords: number;
  /** Job events (metrics) older than this are deleted. */
  jobEventRetentionDays: number;
  /** Unreferenced job blobs older than this are deleted. */
  orphanBlobDays: number;
  /**
   * Tests: a read of a dataset's latest version waits for a pending head's
   * fold, so a test reads what it just wrote. Off in production: reads serve
   * the last ready version.
   */
  waitForFolds?: boolean;
  /** The Prometheus endpoint. */
  metrics: MetricsSettings;
  /** Per-workspace queue caps. */
  queue: QueueLimits;
}

export interface QueueLimits {
  /** Running jobs per workspace and kind; past it the workspace's jobs wait. */
  maxRunning: QueueCaps;
  /** Queued jobs per workspace; past it creates answer 429 queue_limit. */
  maxQueued: number;
}

interface MetricsSettings {
  enabled: boolean;
  token?: string | undefined;
  /** Served on METRICS_PORT by main.ts instead of the API app. */
  separatePort?: boolean;
  workspaceLabel?: boolean;
}

/** Every setting's default, in one place (environment.ts defaults its variables from it). */
export const DEFAULT_SETTINGS: AppSettings = {
  maxAttempts: 10,
  maxPreemptions: 20,
  waitingForComputeSeconds: 30,
  workerAutoscaling: false,
  ssePollMs: 2000,
  sseStreamsPerKey: 20,
  trainerEndpointMaxConcurrency: 64,
  usageFlushTokens: 1_000_000,
  usageFlushSeconds: 300,
  keysManagedByCloud: false,
  blockPrivateUrls: false,
  unauthenticated: false,
  corsOrigins: [],
  consoleUrl: null,
  workspacePurgeDelaySeconds: 7 * 86_400,
  sourceSyncIntervalSeconds: 60,
  sourceReconciliationSeconds: 3600,
  sourceVersionIntervalSeconds: 900,
  sourceVersionMaxRecords: 100_000,
  jobEventRetentionDays: 90,
  orphanBlobDays: 7,
  metrics: { enabled: true },
  queue: {
    maxRunning: { train: 8, import: 8, eval: 8, trainer: 8, dataset: 8 },
    maxQueued: 500,
  },
};

/** Settings to override (the queue caps one by one). */
export type SettingsOverrides = Partial<Omit<AppSettings, "queue">> & {
  queue?: {
    maxRunning?: Partial<Record<JobKind, number>>;
    maxQueued?: number;
  };
};

export const resolveSettings = (
  overrides: SettingsOverrides = {},
): AppSettings => {
  const { queue, ...rest } = overrides;

  return {
    ...DEFAULT_SETTINGS,
    ...rest,
    consoleUrl:
      rest.consoleUrl && rest.consoleUrl.trim()
        ? rest.consoleUrl.trim().replace(/\/+$/, "")
        : null,
    queue: {
      maxRunning: {
        ...DEFAULT_SETTINGS.queue.maxRunning,
        ...queue?.maxRunning,
      },
      maxQueued: queue?.maxQueued ?? DEFAULT_SETTINGS.queue.maxQueued,
    },
  };
};

/**
 * The web console's page for each resource, under `GRAD_CONSOLE_URL`. This is
 * the one place the console's paths live: every `console_url` the API returns
 * is built from it, and `grad ui` / `grad <resource> view` open those links on
 * Gradiated Cloud without building paths of their own. If the console's routes
 * change, change them here.
 */
export const consolePath = {
  runs: (): string => "/runs",
  run: (id: string): string => `/runs/${encodeURIComponent(id)}`,
  trainer: (id: string): string => `/trainers/${encodeURIComponent(id)}`,
  eval: (id: string): string => `/evals/${encodeURIComponent(id)}`,
  dataset: (name: string): string => `/datasets/${encodeURIComponent(name)}`,
  artifact: (id: string): string => `/artifacts/${encodeURIComponent(id)}`,
  checkpoint: (id: string): string =>
    `/artifacts?checkpoint=${encodeURIComponent(id)}`,
} as const;

/** Computes a console deep-link field when `GRAD_CONSOLE_URL` is configured, else empty object. */
export const consoleUrlField = (
  base: string | null | undefined,
  path: string,
): { console_url?: string | null } =>
  base ? { console_url: `${base}${path}` } : {};

export interface AppDependencies {
  store: Store;
  storage: ObjectStore;
  auth: AuthAdapter;
  billing: BillingAdapter;
  catalog: ModelCatalog;
  clock: Clock;
  /**
   * GRAD_INFERENCE_BASE_URL is set, so eval workers have a model endpoint
   * (false: evals → inference_unavailable). The API makes no model calls.
   */
  inferenceConfigured: boolean;
  settings: AppSettings;
  /** Null or absent when GRAD_SECRETS_KEY is unset (secret writes → 501). */
  secrets?: SecretsCipher | null | undefined;
  /** Cloud only: the gateway names of artifacts under evaluation (eval-only Versions). */
  evalModels?: EvalModelResolver | null | undefined;
  /** Cloud only: verifies `grada_` access tokens for grad (the training audience). */
  jwt?: Verifier | null | undefined;
  /** Cloud only: grad-server's tokens from the product's token endpoint, and the resources it asks for. */
  cloudTokens?: CloudTokens | null | undefined;
  /** Cloud only: deploy and model reads for logins, through the product's internal routes. */
  deployBridge?: DeployBridge | null | undefined;
  /** Cloud only: today's bare service JWTs on the internal listener, until they are retired. */
  legacyServiceJwt?: LegacyServiceVerifier | null | undefined;
  /** Cloud only: the versioned price list (polled by the maintenance tick). */
  prices?: CloudPrices | null | undefined;
  /** Cloud only: gateway traces for the `gradiated` source. */
  traces?: TracesAdapter | null | undefined;
  /**
   * Cloud (AUTH_MODE=cloud): integrations in the main API. Unset
   * (self-hosted): grad's own table, credentials sealed with `secrets`.
   */
  integrations?: IntegrationsAdapter | null | undefined;
  /** The built web UI, served at `/` (null or absent: UI disabled or not built). */
  ui?: UiBundle | null | undefined;
  /** Ephemeral stream bus for trainer sample SSE (defaults to `ephemeral.opStreamBus` or in-memory). */
  opStreamBus?: OpStreamBus | undefined;
  /** Shared ephemeral Redis/Valkey (or in-memory) runtime for cache, worker presence, pub/sub, and leader locks. */
  ephemeral?: EphemeralRuntime | undefined;
}
