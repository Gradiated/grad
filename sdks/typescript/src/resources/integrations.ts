import type {
  Integration as IntegrationData,
  IntegrationCredentials,
  IntegrationProvider,
} from "../generated/models.js";
import type { Core } from "../core.js";
import { GradUsageError } from "../errors.js";
import { Paginator } from "../pagination.js";
import type { RequestOptions } from "../transport.js";

export type { IntegrationCredentials, IntegrationProvider };

export interface CreateIntegrationOptions extends RequestOptions {
  provider: IntegrationProvider;
  /** Unique per workspace (default: the provider, then `langfuse-2`, ...). */
  name?: string;
  /** The provider's base URL (default: its public host; required for phoenix and mlflow). */
  host?: string;
  /**
   * Write-only, never returned. Langfuse `publicKey` + `secretKey`; LangSmith, Braintrust and W&B
   * `apiKey`; PostHog `personalApiKey`; Phoenix `apiKey` (optional); Hugging Face `token`; MLflow
   * `token` (optional).
   */
  credentials?: IntegrationCredentials;
}

export interface UpdateIntegrationOptions extends RequestOptions {
  /** A new base URL (null: the provider's public host). A host change needs every credential again. */
  host?: string | null;
  /** Rotates credentials; fields left out keep their value. Paused sources using it resume. */
  credentials?: IntegrationCredentials;
}

/**
 * A connection to a provider (Langfuse, Hugging Face, W&B, ...) that sources, HF imports and
 * training loggers use. Credentials are write-only; `status` is the last connection test's result.
 */
export interface Integration extends IntegrationData {}
export class Integration {
  readonly #core: Core;

  constructor(core: Core, data: IntegrationData) {
    this.#core = core;
    Object.assign(this, data);
  }

  async refresh(options?: RequestOptions): Promise<this> {
    Object.assign(this, await this.#core.api.getIntegration(this.name, options));
    return this;
  }

  /** Tests the connection (one cheap authenticated call to the provider); updates `status`. */
  async test(options?: RequestOptions): Promise<this> {
    Object.assign(this, await this.#core.api.testIntegration(this.name, options));
    return this;
  }

  /** Rotates credentials or changes the host; resumes paused sources that use it. */
  async update(options: UpdateIntegrationOptions): Promise<this> {
    Object.assign(this, await updateIntegration(this.#core, this.name, options));
    return this;
  }

  /** Deletes it (409 ConflictError with `usedBy` while anything uses it). */
  async delete(options?: RequestOptions): Promise<void> {
    await this.#core.api.deleteIntegration(this.name, options);
  }

  toString(): string {
    return this.name;
  }

  toJSON(): IntegrationData {
    return { ...this } as IntegrationData;
  }
}

/** An integration object or its name. */
export type IntegrationLike = Integration | { name: string } | string;

export const integrationName = (integration: IntegrationLike): string => {
  const name = typeof integration === "string" ? integration : integration?.name;
  if (typeof name !== "string" || name === "") {
    throw new GradUsageError("integration must be an Integration or an integration name.", "invalid_integration");
  }
  return name;
};

const updateIntegration = (core: Core, name: string, options: UpdateIntegrationOptions): Promise<IntegrationData> => {
  const { host, credentials, ...request } = options;
  return core.api.updateIntegration(
    name,
    { ...(host !== undefined ? { host } : {}), ...(credentials !== undefined ? { credentials } : {}) },
    request,
  );
};

export class IntegrationsResource {
  private readonly core: Core;

  constructor(core: Core) {
    this.core = core;
  }

  /** Connects a provider. It starts `untested`: call `test()` to check the credentials. */
  async create(options: CreateIntegrationOptions): Promise<Integration> {
    const { provider, name, host, credentials, ...request } = options;
    const data = await this.core.api.createIntegration(
      {
        provider,
        ...(name !== undefined ? { name } : {}),
        ...(host !== undefined ? { host } : {}),
        ...(credentials !== undefined ? { credentials } : {}),
      },
      request,
    );
    return new Integration(this.core, data);
  }

  async get(integration: IntegrationLike, options?: RequestOptions): Promise<Integration> {
    return new Integration(this.core, await this.core.api.getIntegration(integrationName(integration), options));
  }

  /** Integrations, optionally of one provider. */
  list(options: { provider?: IntegrationProvider; limit?: number } & RequestOptions = {}): Paginator<Integration> {
    const { provider, limit, ...request } = options;
    return new Paginator(async (cursor) => {
      const page = await this.core.api.listIntegrations(
        {
          ...(limit !== undefined ? { limit } : {}),
          ...(cursor ? { cursor } : {}),
          ...(provider !== undefined ? { provider } : {}),
        },
        request,
      );
      return { data: page.data.map((i) => new Integration(this.core, i)), nextCursor: page.nextCursor };
    }, request.signal);
  }

  /** Rotates credentials (fields left out keep their value) or changes the host. */
  async update(integration: IntegrationLike, options: UpdateIntegrationOptions): Promise<Integration> {
    return new Integration(this.core, await updateIntegration(this.core, integrationName(integration), options));
  }

  /** Deletes an integration (409 ConflictError with `usedBy` while anything uses it). */
  async delete(integration: IntegrationLike, options?: RequestOptions): Promise<void> {
    await this.core.api.deleteIntegration(integrationName(integration), options);
  }

  /** Tests the connection and returns the integration with its new `status`. */
  async test(integration: IntegrationLike, options?: RequestOptions): Promise<Integration> {
    return new Integration(this.core, await this.core.api.testIntegration(integrationName(integration), options));
  }
}
