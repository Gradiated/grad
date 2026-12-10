import type { Source as SourceData, SourceManifest, SourceProvider as SourceProviderData } from "../generated/models.js";
import type { RequestOptions } from "../transport.js";
import type { Core } from "../core.js";
import { GradUsageError } from "../errors.js";
import { Paginator } from "../pagination.js";
import { Pending } from "../pending.js";
import { datasetName, ImportJob, type DatasetRef, type PendingImport } from "./datasets.js";
import { integrationName, type IntegrationLike } from "./integrations.js";

/** What every provider factory takes; the host and credentials live on the integration. */
export interface ProviderOptions {
  /** The integration to read through (default: the workspace's only one of this provider). */
  integration?: IntegrationLike;
  project?: string;
  filters?: Record<string, unknown>;
}

export interface GradiatedOptions {
  models?: string[];
  tasks?: string[];
  versions?: string[];
  filters?: Record<string, unknown>;
}

export type SourceProvider = SourceProviderData;

const provider = (kind: string, options: ProviderOptions = {}): SourceProvider => ({
  kind,
  ...(options.integration !== undefined ? { integration: integrationName(options.integration) } : {}),
  ...(options.project !== undefined ? { project: options.project } : {}),
  ...(options.filters !== undefined && Object.keys(options.filters).length > 0 ? { filters: options.filters } : {}),
});

/**
 * Observability providers a dataset can sync from, when you pick by provider rather than by
 * integration: `dataset.addSource({ provider: sources.langfuse({ filters }) })` uses the
 * workspace's only Langfuse integration. Usually simpler: `dataset.addSource({ integration: "langfuse" })`.
 */
export const sources = {
  /** Langfuse traces and scores. */
  langfuse: (options?: ProviderOptions): SourceProvider => provider("langfuse", options),
  /** LangSmith runs and feedback, including corrections. */
  langsmith: (options?: ProviderOptions): SourceProvider => provider("langsmith", options),
  /** Braintrust project logs, scores and `expected` answers (`project` is required). */
  braintrust: (options?: ProviderOptions): SourceProvider => provider("braintrust", options),
  /** PostHog LLM events and survey feedback (`project` is the numeric project id). */
  posthog: (options?: ProviderOptions): SourceProvider => provider("posthog", options),
  /** Gradiated Cloud gateway traces and feedback (Cloud only; no integration). */
  gradiated: (options: GradiatedOptions = {}): SourceProvider => {
    const filters: Record<string, unknown> = { ...(options.filters ?? {}) };
    for (const key of ["models", "tasks", "versions"] as const) {
      const values = options[key];
      if (values && values.length > 0) filters[key] = values;
    }
    return provider("gradiated", { filters });
  },
};

/** Sampling and record caps of a source (`sources.create` / `addSource` and `update`). */
export interface SourceLimits {
  /** The share of traces to sync (0, 1], chosen by a hash of the trace id, so re-syncs keep the same sample. */
  sampleRate?: number;
  /** At most this many new traces per sync (null: no cap). Feedback on synced traces always lands. */
  maxRecordsPerSync?: number | null;
  /** At most this many new traces per UTC day (null: no cap). */
  maxRecordsPerDay?: number | null;
  /** Publish interval for legacy scheduled workers. Current syncs publish atomically. */
  versionInterval?: number;
}

export interface AddSourceOptions extends RequestOptions, SourceLimits {
  /**
   * The integration to sync from (an Integration or its name); its provider, host and credentials
   * apply. Optional with `provider`, and when the workspace has one integration of that provider.
   */
  integration?: IntegrationLike;
  /** A provider factory (`sources.langfuse({...})`), when picking by provider instead of `integration`. */
  provider?: SourceProvider;
  /** The provider project (required for Braintrust and PostHog). */
  project?: string;
  /**
   * Which traces to sync (every provider takes `tags`, `environment`, `model`, `version`,
   * `release`, `name`, `user_id`, `session_id`, `metadata`, `from`/`to`, `has_feedback` and
   * `min_score`; other keys are a 422 ValidationError). Merged over `provider.filters`.
   */
  filters?: Record<string, unknown>;
  /** Five-field UTC cron (fires at most once a minute); leave it out to sync only on request. */
  schedule?: string;
}

/** Fields left out keep their value; `filters` replaces them all (`{}` clears them). */
export interface UpdateSourceOptions extends RequestOptions, SourceLimits {
  filters?: Record<string, unknown>;
  /** A five-field UTC cron, or null to sync only on request. */
  schedule?: string | null;
}

export interface SyncSourceOptions extends RequestOptions {
  full?: boolean;
  /** Inclusive start of a repair range, with `to`. */
  from?: string | Date;
  /** Exclusive end of a repair range, with `from`. */
  to?: string | Date;
  /** Reapply the current mapping to stored provider payloads. */
  replay?: boolean;
  /** Export manifest and files staged with purpose `dataset_import`. */
  manifest?: SourceManifest;
}

/**
 * An observability provider synced into a dataset. A source
 * feeds exactly one dataset; a dataset can have several sources, and deleting the dataset deletes
 * them. `status` is `"paused"` after 10 failed syncs in a row (`pausedReason`, `lastError` say
 * why); `sync()` or rotating its integration's credentials (`grad.integrations.update`) resumes it.
 */
export interface Source extends SourceData {}
export class Source {
  readonly #core: Core;

  constructor(core: Core, data: SourceData) {
    this.#core = core;
    Object.assign(this, data);
  }

  async refresh(options?: RequestOptions): Promise<this> {
    Object.assign(this, await this.#core.api.getSource(this.id, options));
    return this;
  }

  /** The effective filters, as the server validated them (single values as lists). */
  get filters(): Record<string, unknown> {
    return { ...(this.provider.filters ?? {}) };
  }

  /**
   * Changes filters, sampling, the record caps or the schedule from the next sync; updates this
   * object. Traces already synced stay (`sync({ full: true })` rescans with the new settings).
   */
  async update(options: UpdateSourceOptions): Promise<this> {
    Object.assign(this, await updateSource(this.#core, this.id, options));
    return this;
  }

  /**
   * Sync, repair a range or replay the mapping. `source.sync().wait()` waits until any new
   * version is readable. The job's `syncRequest.disposition` reports when an existing job was returned.
   */
  sync(options: SyncSourceOptions = {}): PendingImport {
    return new Pending(syncSource(this.#core, this.id, options));
  }

  /** Disconnects the source; the dataset and its versions stay. */
  async delete(options?: RequestOptions): Promise<void> {
    await this.#core.api.deleteSource(this.id, options);
  }

  /** @deprecated Use `delete`. */
  remove(options?: RequestOptions): Promise<void> {
    return this.delete(options);
  }

  toJSON(): SourceData {
    return { ...this } as SourceData;
  }
}

const syncSource = async (core: Core, id: string, options: SyncSourceOptions): Promise<ImportJob> => {
  const { full = false, from, to, replay, manifest, ...request } = options;
  return new ImportJob(core, await core.api.syncSource(id, defined({
    full,
    from: from instanceof Date ? from.toISOString() : from,
    to: to instanceof Date ? to.toISOString() : to,
    replay,
    manifest,
  }), request));
};

const defined = <T extends object>(fields: T): Partial<T> =>
  Object.fromEntries(Object.entries(fields).filter(([, v]) => v !== undefined)) as Partial<T>;

/** The wire `provider` of `addSource` options: the factory's, with `integration`, `project` and `filters` merged in. */
export const sourceProvider = (options: {
  integration?: IntegrationLike | undefined;
  provider?: SourceProvider | undefined;
  project?: string | undefined;
  filters?: Record<string, unknown> | undefined;
}): SourceProvider => {
  const { integration, provider: base, project, filters } = options;
  if (integration === undefined && base === undefined) {
    throw new GradUsageError(
      "addSource needs an integration (its name or Integration object) or a provider (sources.langfuse(), ...).",
      "invalid_source",
    );
  }
  const merged = { ...(base?.filters ?? {}), ...(filters ?? {}) };
  return {
    ...(base ?? {}),
    ...(integration !== undefined ? { integration: integrationName(integration) } : {}),
    ...(project !== undefined ? { project } : {}),
    ...(Object.keys(merged).length > 0 ? { filters: merged } : {}),
  };
};

export const addSource = async (core: Core, dataset: DatasetRef, options: AddSourceOptions): Promise<Source> => {
  const { integration, provider, project, filters, schedule, sampleRate, maxRecordsPerSync, maxRecordsPerDay, versionInterval, ...request } =
    options;
  const data = await core.api.createDatasetSource(
    datasetName(dataset),
    {
      provider: sourceProvider({ integration, provider, project, filters }),
      ...defined({ schedule, sampleRate, maxRecordsPerSync, maxRecordsPerDay, versionInterval }),
    },
    request,
  );
  return new Source(core, data);
};

const updateSource = async (core: Core, id: string, options: UpdateSourceOptions): Promise<SourceData> => {
  const { filters, schedule, sampleRate, maxRecordsPerSync, maxRecordsPerDay, versionInterval, ...request } = options;
  return core.api.updateSource(id, defined({ filters, schedule, sampleRate, maxRecordsPerSync, maxRecordsPerDay, versionInterval }), request);
};

export class SourcesResource {
  private readonly core: Core;

  constructor(core: Core) {
    this.core = core;
  }

  /**
   * Connects an integration (or a provider) to `dataset` (see also `dataset.addSource`). A source
   * feeds one dataset; a dataset can have several sources, and one integration can feed many.
   */
  create(dataset: DatasetRef, options: AddSourceOptions): Promise<Source> {
    return addSource(this.core, dataset, options);
  }

  async get(id: string, options?: RequestOptions): Promise<Source> {
    return new Source(this.core, await this.core.api.getSource(id, options));
  }

  /** Sources, newest first; `dataset` keeps one dataset's. */
  list(options: { dataset?: DatasetRef; limit?: number } & RequestOptions = {}): Paginator<Source> {
    const { dataset, limit, ...request } = options;
    return new Paginator(async (cursor) => {
      const page = await this.core.api.listSources(
        {
          ...(limit !== undefined ? { limit } : {}),
          ...(cursor ? { cursor } : {}),
          ...(dataset !== undefined ? { dataset: datasetName(dataset) } : {}),
        },
        request,
      );
      return { data: page.data.map((s) => new Source(this.core, s)), nextCursor: page.nextCursor };
    }, request.signal);
  }

  sync(id: string, options: SyncSourceOptions = {}): PendingImport {
    return new Pending(syncSource(this.core, id, options));
  }
  /** Changes a source from its next sync (see `Source.update`). */
  async update(id: string, options: UpdateSourceOptions): Promise<Source> {
    return new Source(this.core, await updateSource(this.core, id, options));
  }

  /** Disconnects a source; its dataset and versions stay. */
  async delete(id: string, options?: RequestOptions): Promise<void> {
    await this.core.api.deleteSource(id, options);
  }

  /** @deprecated Use `delete`. */
  remove(id: string, options?: RequestOptions): Promise<void> {
    return this.delete(id, options);
  }
}
