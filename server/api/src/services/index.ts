import {
  createDatasetJobService,
  type DatasetJobService,
} from "./dataset-jobs.js";
import { createEphemeralRuntime, ReadThroughCache } from "../cache/index.js";
import type { AppDependencies } from "../deps.js";
import type { TelemetrySnapshot } from "../store/types.js";
import {
  createArtifactImportService,
  type ArtifactImportService,
} from "./artifact-imports.js";
import { createArtifactService, type ArtifactService } from "./artifacts.js";
import {
  createCheckpointService,
  type CheckpointService,
} from "./checkpoints.js";
import {
  createTelemetrySampler,
  type TelemetrySampler,
} from "../telemetry/sampler.js";
import { createDatasetService, type DatasetService } from "./datasets.js";
import {
  createEnvironmentService,
  type EnvironmentService,
} from "./environments.js";
import { createEvalService, type EvalService } from "./evals/service.js";
import { createEventHub, type EventHub } from "./event-hub.js";
import { createImportService, type ImportService } from "./imports.js";
import { createJobQueue, type JobQueue } from "./jobs.js";
import { createMaintenance, type Maintenance } from "./maintenance.js";
import { createMediaService, type MediaService } from "./media.js";
import type { OpStreamBus } from "./op-stream-bus.js";
import { createRunLifecycle, type RunLifecycle } from "./runs.js";
import {
  createTrainerEndpointService,
  type TrainerEndpointService,
} from "./trainer-endpoint.js";
import {
  createTrainerSignals,
  type TrainerSignals,
} from "./trainer-signals.js";
import { createTrainerService, type TrainerService } from "./trainers.js";
import { createLocalIntegrations } from "../integrations/adapter.js";
import {
  createIntegrationService,
  type IntegrationService,
} from "./integrations.js";
import { createSecretService, type SecretService } from "./secrets.js";
import { createSourceService, type SourceService } from "./sources.js";
import { createUploadService, type UploadService } from "./uploads.js";
import { createUsageService, type UsageService } from "./usage.js";
import {
  createWorkspaceLifecycle,
  type WorkspaceLifecycle,
} from "./workspaces.js";

export interface Services {
  datasets: DatasetService;
  datasetJobs: DatasetJobService;
  environments: EnvironmentService;
  uploads: UploadService;
  imports: ImportService;
  artifacts: ArtifactService;
  checkpoints: CheckpointService;
  artifactImports: ArtifactImportService;
  runs: RunLifecycle;
  trainers: TrainerService;
  trainerEndpoint: TrainerEndpointService;
  media: MediaService;
  /** The replica's trainer long-poll wake-ups (one LISTEN). */
  trainerSignals: TrainerSignals;
  /** Ephemeral stream bus for trainer sample SSE (Redis/Valkey or in-memory). */
  opStreamBus: OpStreamBus;
  usage: UsageService;
  evals: EvalService;
  queue: JobQueue;
  sources: SourceService;
  integrations: IntegrationService;
  secrets: SecretService;
  telemetry: TelemetrySampler;
  maintenance: Maintenance;
  /** The replica's SSE fan-out (one LISTEN + safety poll for every stream). */
  events: EventHub;
  /** Cloud's workspace lifecycle hooks (suspend, reinstate, delete and purge). */
  workspaces: WorkspaceLifecycle;
}

export const createServices = (deps: AppDependencies): Services => {
  const uploads = createUploadService(deps);
  const datasetJobs = createDatasetJobService(deps, { uploads });
  const datasets = createDatasetService(deps, { uploads, datasetJobs });
  const environments = createEnvironmentService(deps, { uploads });
  const usage = createUsageService(deps);
  const secrets = createSecretService(deps);
  const integrations = createIntegrationService(deps, {
    adapter:
      deps.integrations ??
      createLocalIntegrations({
        integrations: deps.store.integrations,
        secrets,
        transaction: (fn) => deps.store.transaction(fn),
      }),
  });
  const sources = createSourceService(deps, {
    integrations,
    uploads,
    requestFold: datasetJobs.requestFold,
  });
  const artifacts = createArtifactService(deps);
  const checkpoints = createCheckpointService(deps);
  const artifactImports = createArtifactImportService(deps, {
    uploads,
    integrations,
  });
  const imports = createImportService(deps, {
    uploads,
    sources,
    integrations,
    datasets,
    artifactImports,
  });
  const evals = createEvalService(deps, { datasets, usage });
  const runs = createRunLifecycle(deps, {
    datasets,
    uploads,
    usage,
    evals,
    checkpoints,
    integrations,
  });
  const ownsEphemeral = deps.ephemeral === undefined;
  const ephemeral =
    deps.ephemeral ??
    createEphemeralRuntime({
      clock: deps.clock,
      opStreamBus: deps.opStreamBus,
    });
  const baseSignals = createTrainerSignals(ephemeral.notify);
  const trainerSignals: TrainerSignals = ownsEphemeral
    ? {
        waitFor: baseSignals.waitFor,
        close: async () => {
          await baseSignals.close();
          await ephemeral.close();
        },
      }
    : baseSignals;
  const opStreamBus = deps.opStreamBus ?? ephemeral.opStreamBus;
  const trainers = createTrainerService(deps, {
    uploads,
    signals: trainerSignals,
    opStreamBus,
    cacheBackend: ephemeral.cache,
  });
  const trainerEndpoint = createTrainerEndpointService(deps, {
    trainers,
    cacheBackend: ephemeral.cache,
  });
  const media = createMediaService(deps);
  const queue = createJobQueue(deps, {
    train: runs.handler,
    import: imports.handler,
    eval: evals.handler,
    trainer: trainers.handler,
    dataset: datasetJobs.handler,
  });
  const telemetryCache =
    ephemeral.mode === "redis"
      ? new ReadThroughCache<TelemetrySnapshot>({
          namespace: "telemetry",
          backend: ephemeral.cache,
          clock: deps.clock,
          ttlMs: 10_000,
          validate: (raw) => {
            if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
              return undefined;
            }
            const candidate = raw as Record<string, unknown>;
            if (
              !Array.isArray(candidate.jobs) ||
              !Array.isArray(candidate.queue) ||
              !Array.isArray(candidate.workers) ||
              !Array.isArray(candidate.workerStats) ||
              typeof candidate.unfit !== "number"
            ) {
              return undefined;
            }

            return candidate as unknown as TelemetrySnapshot;
          },
        })
      : undefined;
  const telemetry = createTelemetrySampler(deps.store, {
    workspaceLabel: deps.settings.metrics?.workspaceLabel === true,
    maxRunning: deps.settings.queue.maxRunning,
    cache: telemetryCache,
  });
  const workspaces = createWorkspaceLifecycle(deps, { runs, evals, trainers });
  const maintenance = createMaintenance(deps, {
    trainers,
    workspaces,
    telemetry,
    leader: ephemeral.leader,
    queue,
    runs,
    checkpoints,
    evals,
    uploads,
    usage,
    sources,
    datasetJobs,
    secrets,
  });

  return {
    datasets,
    datasetJobs,
    environments,
    uploads,
    imports,
    artifacts,
    checkpoints,
    artifactImports,
    runs,
    trainers,
    trainerEndpoint,
    media,
    trainerSignals,
    opStreamBus,
    usage,
    evals,
    queue,
    sources,
    integrations,
    secrets,
    telemetry,
    maintenance,
    workspaces,
    events: createEventHub(deps.store, {
      pollMs: deps.settings.ssePollMs,
      clock: deps.clock,
      notify: ephemeral.notify,
    }),
  };
};
