import type { ApiKey, ApiKeyScope, CreatedApiKey, MediaObject, TrainableModel, UploadMediaRequest, UsageGroupBy, UsageKind, UsageRecord, UsageSummary } from "../generated/models.js";
import { NotFoundError, type RequestOptions } from "../transport.js";
import type { Core } from "../core.js";
import { Paginator } from "../pagination.js";

/** A trainable base model with both `pricePerMillionTokens` (aligned with `Run`/`Trainer`/`RunPlan`) and the wire `pricePerMillionTokensUsd` alias. */
export type BaseModel = TrainableModel & {
  readonly pricePerMillionTokens: number;
};

const withPriceAlias = (model: TrainableModel): BaseModel => ({
  ...model,
  pricePerMillionTokens: model.pricePerMillionTokensUsd,
});

export class ModelsResource {
  private readonly core: Core;

  constructor(core: Core) {
    this.core = core;
  }

  /** Trainable base models with their adapters, recipes and prices. */
  async list(options?: RequestOptions): Promise<BaseModel[]> {
    return (await this.core.api.listBaseModels(options)).data.map(withPriceAlias);
  }

  /** One catalog model by id; throws `NotFoundError` (`model_not_found`) if the server does not offer it. */
  async get(modelId: string, options?: RequestOptions): Promise<BaseModel> {
    const models = await this.list(options);
    const found = models.find((m) => m.id === modelId);
    if (found !== undefined) return found;

    const baseURL = await this.core.baseURL();
    const detail = `Model '${modelId}' is not in this server's catalog (see grad.models.list()).`;
    throw new NotFoundError(detail, {
      status: 404,
      code: "model_not_found",
      title: "Model not found",
      detail,
      type: "https://gradiated.com/problems/model_not_found",
      requestId: undefined,
      method: "GET",
      url: `${baseURL}/v1/base-models`,
      headers: new Headers(),
      body: undefined,
      fieldErrors: [],
      retryAfterMs: undefined,
    });
  }
}

export class KeysResource {
  private readonly core: Core;

  constructor(core: Core) {
    this.core = core;
  }

  /**
   * Mints a key; `secret` is shown only once. Without `scopes` it is an `admin` key on a
   * self-hosted server, or one with your role on Gradiated Cloud (after `grad login`).
   * `expiresAt` (RFC 3339) is Cloud-only.
   */
  create(input: { name: string; scopes?: ApiKeyScope[]; expiresAt?: string }, options?: RequestOptions): Promise<CreatedApiKey> {
    // Only leaving `scopes` out asks for an unscoped key; `scopes: undefined` is an empty list (422).
    return this.core.api.createApiKey("scopes" in input ? { ...input, scopes: input.scopes ?? [] } : input, options);
  }

  /** Fetches a workspace API key by id (metadata only). */
  get(id: string, options?: RequestOptions): Promise<ApiKey> {
    return this.core.api.getApiKey(id, options);
  }

  list(options: { limit?: number } & RequestOptions = {}): Paginator<ApiKey> {
    const { limit, ...request } = options;
    return new Paginator(async (cursor) => {
      const page = await this.core.api.listApiKeys({ ...(limit !== undefined ? { limit } : {}), ...(cursor ? { cursor } : {}) }, request);
      return { data: page.data, nextCursor: page.nextCursor };
    }, request.signal);
  }

  revoke(id: string, options?: RequestOptions): Promise<ApiKey> {
    return this.core.api.revokeApiKey(id, options);
  }
}

/**
 * A period bound, in UTC: `"YYYY-MM-DD"` (as `to`, it covers that whole day), an ISO timestamp
 * string, or a `Date` (an instant; as `to`, exclusive).
 */
export type UsageBound = string | Date;

export interface UsagePeriod {
  /** Start of the period (inclusive). */
  from?: UsageBound;
  /** End of the period: a date covers that whole UTC day; a timestamp is exclusive. */
  to?: UsageBound;
}

export interface UsageListOptions extends UsagePeriod {
  /** A run (or its id): its training and the evals it started (labeling, teacher answers, checkpoint evals). */
  runId?: string | { id: string };
  /** An eval (or its id). */
  evalId?: string | { id: string };
  kind?: UsageKind;
  /** Page size. */
  limit?: number;
}

const bound = (value: UsageBound | undefined): string | undefined => (value instanceof Date ? value.toISOString() : value);

const refId = (value: string | { id: string } | undefined): string | undefined => (typeof value === "object" ? value.id : value);

export class UsageResource {
  private readonly core: Core;

  constructor(core: Core) {
    this.core = core;
  }

  /** Total cost and tokens, by kind, the top runs and evals, and `groupBy` groups. Default period: this UTC month. */
  summary(options: UsagePeriod & { groupBy?: UsageGroupBy } & RequestOptions = {}): Promise<UsageSummary> {
    const { from, to, groupBy, ...request } = options;
    return this.core.api.getUsageSummary({ from: bound(from), to: bound(to), groupBy }, request);
  }

  /** Billed rows, newest first: one per billed increment of a run or eval attempt. */
  list(options: UsageListOptions & RequestOptions = {}): Paginator<UsageRecord> {
    const { from, to, runId, evalId, kind, limit, ...request } = options;
    const filters = { from: bound(from), to: bound(to), runId: refId(runId), evalId: refId(evalId), kind, limit };
    return new Paginator(async (cursor) => {
      const page = await this.core.api.listUsage({ ...filters, ...(cursor ? { cursor } : {}) }, request);
      return { data: page.data, nextCursor: page.nextCursor };
    }, request.signal);
  }
}

export class MediaResource {
  private readonly core: Core;

  constructor(core: Core) {
    this.core = core;
  }

  /** Upload a content-addressed image or WAV audio blob (`POST /v1/media`). */
  upload(body: UploadMediaRequest, options?: RequestOptions): Promise<MediaObject> {
    return this.core.api.uploadMedia(body, options);
  }

  /** Fetch metadata for an uploaded media object by `med_...` id. */
  get(id: string, options?: RequestOptions): Promise<MediaObject> {
    return this.core.api.getMedia(id, options);
  }
}
