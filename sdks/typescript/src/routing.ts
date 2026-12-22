import { checkRouter, type Contract, type ContractCheck, ContractMismatch, contractFromVersion } from "./contracts.js";
import type { Core } from "./core.js";
import { cloudIdentity, Drains, type ModelRef, parseModelRef, systemOneLatency, systemOneRequestId, type Usage, usageFrom } from "./deployed.js";
import { routingState, type RouterInput, type RouterInputFormat } from "./routing-input.js";
import { APIError, APITimeoutError, GradError, NotFoundError, workspaceKeyError } from "./transport.js";

/** Milliseconds `select` waits for the router before falling back. */
export const DEFAULT_ROUTER_TIMEOUT_MS = 3_000;

/** Milliseconds the router's metadata (its production version's candidates) is reused before re-reading. */
export const ROUTER_INFO_TTL_MS = 300_000;
/** Milliseconds a background metadata load may take; it never counts against a select's own timeout. */
export const ROUTER_INFO_LOAD_TIMEOUT_MS = 5_000;

/** After a failed metadata load, calls fall back at once for this long before another load is tried. */
export const ROUTER_INFO_FAILURE_BACKOFF_MS = 30_000;

const QUESTION = "model";
// A promoted version can change the candidates: these answers drop the cached metadata.
const STALE_METADATA = new Set([400, 404, 409, 422]);
const GENERATION_ID_HEADER = "x-gradiated-generation-id";

/** A router call failed; thrown by {@link Router.select} only with `strict: true`. */
export class RouterError extends GradError {
  constructor(message: string, options: { cause?: unknown } = {}) {
    super(message, { code: "router_error", cause: options.cause });
  }
}

/** A legacy Chat Completions message. Bare message arrays are sent unmodified. */
export type RouterMessage = Record<string, unknown>;

/** Router candidates: an `as const` array or a Zod/Standard Schema enum of model IDs. */
export type Candidates<M extends string> = readonly M[] | { readonly options: readonly M[] } | { readonly "~standard": { readonly types?: { readonly output: M } | undefined } };

export interface RouterOptions<M extends string = string> {
  /** The model `select` returns when the router cannot answer (default: the router's trained fallback, once its metadata has loaded). */
  fallback?: NoInfer<M> | undefined;
  /** The candidates to offer and type `pick.model` with: an `as const` array or `z.enum([...])` (default: the router's trained candidates). Checked against the deployed router's. */
  candidates?: Candidates<M> | undefined;
  /** How long `select` waits before falling back (default 3 s). */
  timeoutMs?: number | undefined;
}

export interface RouterSelectOptions<M extends string = string> {
  /** Override format detection for an ambiguous request or history. */
  format?: RouterInputFormat | undefined;
  /** Restrict this call to some trained candidates (e.g. while a provider is down). */
  candidates?: readonly M[] | undefined;
  /** Selection budget after initial configuration and any required fallback lookup. */
  timeoutMs?: number | undefined;
  /** Throw {@link RouterError} instead of falling back. */
  strict?: boolean | undefined;
  /** The model to return on a failure for this call (default the router's, or the first of `candidates` when they leave it out). */
  fallback?: M | undefined;
}

/**
 * The model to call for one prompt. `probabilities` are each offered candidate's calibrated success
 * probability: independent estimates rather than a distribution. The router may choose a lower cost
 * candidate with a lower probability. `decisionId` (the gateway's generation ID)
 * and `routerVersion` can tag your LLM call's metadata to join decisions to traces. On a fallback,
 * `fallback` is true and `fallbackReason` describes the failure.
 */
export interface RouterSelection<M extends string = string> {
  model: M;
  confidence: number | null;
  probabilities: Record<string, number>;
  /** The decision ID (the gateway's generation ID). */
  id: string | null;
  /** The router version that answered (its name). */
  version: string | null;
  /** Same as `id`. */
  decisionId: string | null;
  /** `org/name/version` of the router that answered. */
  routerVersion: string | null;
  fallback: boolean;
  fallbackReason: string | null;
  requestId: string | null;
  usage: Usage | null;
  serverLatencyMs: number | null;
}

/** A published router's production version: what it chooses between and its trained fallback. */
export interface RouterInfo {
  name: string;
  versionId: string;
  versionName: string;
  candidates: string[];
  fallbackModel: string;
  /** The deployed version's contract fingerprint (docs/MODEL_CONTRACTS.md). */
  fingerprint: string;
}

type Logger = (message: string) => void;

/** A router deployed on Gradiated Cloud. Creating one makes no network call; see `grad.router()`. */
export class Router<M extends string = string> {
  readonly name: string;
  readonly ref: ModelRef;
  readonly fallback: M | undefined;
  readonly candidates: readonly M[] | undefined;
  readonly timeoutMs: number;
  readonly #core: Core;
  readonly #warn: Logger;
  readonly #drains = new Drains();
  #info: RouterInfo | undefined;
  #contract: Contract | undefined;
  #infoAt = 0;
  #loading: Promise<RouterInfo> | undefined;
  #failed: { reason: string; at: number } | undefined;

  constructor(core: Core, name: string, options: RouterOptions<M> = {}, warn: Logger = (m) => console.warn(m)) {
    if (typeof name !== "string" || name.trim() === "") throw new Error("router name is required, e.g. 'support-router' or 'support-router@v3'.");
    if (options?.fallback !== undefined && (typeof options.fallback !== "string" || options.fallback.trim() === "")) throw new Error("fallback must be a model name.");
    this.#core = core;
    this.#warn = warn;
    this.name = name.trim();
    this.ref = parseModelRef(this.name);
    this.candidates = options?.candidates !== undefined ? (candidateList(nativeCandidates(options.candidates)) as M[]) : undefined;
    this.fallback = options?.fallback?.trim() as M | undefined;
    if (this.fallback !== undefined && this.candidates !== undefined && !this.candidates.includes(this.fallback)) throw new Error("fallback must be one of the router's candidates.");
    this.timeoutMs = positive(options?.timeoutMs ?? DEFAULT_ROUTER_TIMEOUT_MS, "timeoutMs");
  }

  /**
   * Choose a model for your provider request or message list. Invalid input throws
   * `RouterInputError`. A training-only login raises `api_key_required`.
   * Router failures fall back with `fallback: true` unless `strict`.
   */
  async select<Input extends RouterInput>(input: Input, options?: RouterSelectOptions<M>): Promise<RouterSelection<M>>;
  async select(input: object, options: RouterSelectOptions<M> & { format: "gemini" }): Promise<RouterSelection<M>>;
  async select(input: unknown, options: RouterSelectOptions<M> = {}): Promise<RouterSelection<M>> {
    const state = routingState(input, options.format);
    const perCall = options.candidates !== undefined ? this.subset(options.candidates) : undefined;
    const budget = positive(options.timeoutMs ?? this.timeoutMs, "timeoutMs");
    let chosen: string | undefined = options.fallback !== undefined || this.fallback !== undefined ? callFallback(options.fallback, this.fallback, perCall) : undefined;
    // Resolve local credentials before a short selection timeout can hide a configuration error.
    if (await withDeadline(this.#core.usesCliLogin(), Date.now() + ROUTER_INFO_LOAD_TIMEOUT_MS)) {
      throw workspaceKeyError();
    }
    if (chosen === undefined && this.#info === undefined) {
      // No fallback known yet: the first metadata load (the trained fallback) gets its own budget
      // before selecting, so failing open never has nothing to fall back to.
      await withDeadline(this.#refresh(), Date.now() + ROUTER_INFO_LOAD_TIMEOUT_MS).catch(() => undefined);
    }
    const deadline = Date.now() + budget;
    let usedInfo = false;
    let offered: readonly string[] | undefined = perCall ?? this.candidates;
    try {
      return await withDeadline(
        (async () => {
          let model = this.#direct();
          if (offered === undefined || model === undefined) {
            usedInfo = true;
            // Cached metadata (stale too, while a refresh runs), else the load; it keeps going if this call gives up.
            const info = this.#info ?? (await this.#refresh());
            if (this.#info !== undefined) void this.#refresh().catch(() => undefined);
            offered ??= info.candidates;
            model = this.#pinned(info);
          } else if (this.candidates !== undefined) {
            void this.#refresh().catch(() => undefined); // Load the contract in the background to check the candidates.
          }
          await this.#checkCached();
          return (await this.#select(state, offered, model, deadline)) as RouterSelection<M>;
        })(),
        deadline,
      );
    } catch (error) {
      if (usedInfo && STALE_METADATA.has(statusOf(error))) this.#info = undefined;
      if (options.strict && error instanceof ContractMismatch) throw error;
      const why = reason(error);
      if (options.strict) throw new RouterError(`Router ${this.name} failed: ${why}`, { cause: error });
      chosen ??= this.#trainedFallback(offered);
      if (chosen === undefined) throw new RouterError(`Router ${this.name} failed (${why}) before its trained fallback was known: pass fallback to fail open.`, { cause: error });
      this.#warn(`router ${this.name} failed (${why}); using fallback ${chosen}`);
      return {
        model: chosen as M, confidence: null, probabilities: {}, id: null, version: null, decisionId: null, routerVersion: null,
        fallback: true, fallbackReason: why, usage: null, serverLatencyMs: null,
        requestId: error instanceof GradError ? error.requestId ?? null : null,
      };
    }
  }

  /** Compare this handle's candidates with the deployed router's (what `grad check` runs). */
  async check(): Promise<ContractCheck> {
    await this.info();
    return checkRouter(this.candidates, this.#contract!, this.fallback);
  }

  /** The production version's candidates and trained fallback (cached for 5 minutes and dropped after the router rejects a request; `refresh` re-reads). */
  async info(options: { refresh?: boolean; timeoutMs?: number } = {}): Promise<RouterInfo> {
    if (options.refresh) this.#info = undefined;
    const fresh = this.#info !== undefined && Date.now() - this.#infoAt < ROUTER_INFO_TTL_MS;
    return fresh ? this.#info! : withDeadline(this.#refresh(true), Date.now() + (options.timeoutMs ?? ROUTER_INFO_LOAD_TIMEOUT_MS + 1_000));
  }

  /** `org/name/version`: the version whose candidates are offered (a production alias moves). */
  #pinned(_info: RouterInfo): string {
    return this.#contract?.servedAs ?? this.name;
  }

  /** The model to send without reading metadata, when the name gives the organization. */
  #direct(): string | undefined {
    if (this.ref.org === undefined) return undefined;
    return `${this.ref.org}/${this.ref.model}${this.ref.version ? `/${this.ref.version}` : ""}`;
  }

  subset(candidates: readonly M[]): M[] {
    const names = candidateList(candidates) as M[];
    const unknown = this.candidates === undefined ? [] : names.filter((n) => !this.candidates!.includes(n));
    if (unknown.length) throw new Error(`candidates ${JSON.stringify(unknown)} aren't among the router's candidates ${JSON.stringify(this.candidates)}.`);
    return names;
  }

  async #checkCached(): Promise<void> {
    if (this.candidates === undefined || this.#contract === undefined || this.#info === undefined) return;
    const check = await checkRouter(this.candidates, this.#contract, this.fallback);
    if (!check.ok) throw new ContractMismatch(check);
  }

  #trainedFallback(offered: readonly string[] | undefined): string | undefined {
    const trained = this.#info?.fallbackModel;
    if (!trained) return offered?.[0];
    return callFallback(undefined, trained, offered);
  }

  /**
   * One background metadata load at a time, under its own budget; resolves with fresh or newly
   * loaded metadata. Within ROUTER_INFO_FAILURE_BACKOFF_MS of a failed load it rejects at once
   * (the call falls back) instead of loading again; `force` ignores the backoff.
   */
  #refresh(force = false): Promise<RouterInfo> {
    if (this.#info !== undefined && Date.now() - this.#infoAt < ROUTER_INFO_TTL_MS) return Promise.resolve(this.#info);
    const failed = this.#failed;
    if (this.#loading === undefined && !force && failed !== undefined && Date.now() - failed.at < ROUTER_INFO_FAILURE_BACKOFF_MS) {
      return Promise.reject(new RouterError(failed.reason));
    }
    this.#loading ??= this.#fetchInfo(Date.now() + ROUTER_INFO_LOAD_TIMEOUT_MS)
      .then(
        (info) => {
          this.#info = info;
          this.#infoAt = Date.now();
          this.#failed = undefined;
          return info;
        },
        (error: unknown) => {
          this.#failed = { reason: reason(error), at: Date.now() };
          throw error;
        },
      )
      .finally(() => {
        this.#loading = undefined;
      });
    return this.#loading;
  }

  async #select(state: RouterMessage[], offered: readonly string[], model: string, deadline: number): Promise<RouterSelection> {
    let headers: Headers | undefined;
    let data: unknown;
    try {
      // Past the deadline the caller has its fallback; the request may still finish to keep its
      // connection warm. Never resent: the server may already have answered it.
      remaining(deadline);
      data = await this.#drains.run(deadline, (timeoutMs, signal) =>
        this.#core.transport.json(
          {
            method: "POST",
            path: "/v1/systemone",
            json: { model, state, questions: { [QUESTION]: { type: "choice", criteria: [...offered] } } },
          },
          { timeoutMs, signal, maxRetries: 0, onResponse: (info) => (headers = info.headers) },
        ),
      );
    } catch (error) {
      if (error instanceof NotFoundError) {
        throw new RouterError(
          "HTTP 404 from /v1/systemone: the router was not found, or this server is not Gradiated Cloud (routers are served on Gradiated Cloud only).",
          { cause: error },
        );
      }
      throw error;
    }

    const body = record(data);
    const answer = record(record(body.answers)[QUESTION]);
    const { choice, confidence, probabilities } = answer;
    if (Object.keys(answer).length === 0) throw new RouterError("the router's answer is missing");
    if (typeof choice !== "string" || !offered.includes(choice)) throw new RouterError(`the router chose ${JSON.stringify(choice)}, which was not offered`);
    const probs = record(probabilities);
    if (typeof probabilities !== "object" || probabilities === null || !Object.values(probs).every(isProbability)) {
      throw new RouterError("the router's probabilities are invalid");
    }
    if (!isProbability(confidence)) throw new RouterError("the router's confidence is invalid");
    const routerVersion = typeof body.model === "string" ? body.model : null;
    const decisionId = headers?.get(GENERATION_ID_HEADER) ?? null;
    return {
      model: choice,
      confidence,
      probabilities: probs as Record<string, number>,
      id: decisionId,
      version: routerVersion !== null && routerVersion.split("/").length === 3 ? routerVersion.split("/")[2]! : null,
      decisionId,
      routerVersion,
      fallback: false,
      fallbackReason: null,
      requestId: systemOneRequestId(headers),
      usage: body.usage == null ? null : usageFrom(body.usage),
      serverLatencyMs: systemOneLatency(body, headers),
    };
  }

  async #fetchInfo(deadline: number): Promise<RouterInfo> {
    const get = async (path: string, until: number): Promise<Record<string, unknown>> =>
      record(await this.#core.transport.json({ method: "GET", path, requiresWorkspaceKey: true }, remaining(until)));
    const identity = await cloudIdentity(this.#core, get, deadline);
    if (this.ref.org !== undefined && this.ref.org !== identity.org) throw new RouterError(`router ${this.name} belongs to another organization than this API key (${identity.org})`);
    const base = `/api/v1/workspaces/${encodeURIComponent(identity.workspaceId)}/tasks/${encodeURIComponent(this.ref.model)}`;
    let reference = this.ref.version;
    if (reference === undefined) {
      const production = (await get(base, deadline)).production_version_id;
      if (typeof production !== "string" || production === "") throw new RouterError(`router ${this.name} has no production version`);
      reference = production;
    }
    const version = await get(`${base}/versions/${encodeURIComponent(reference)}`, deadline);
    if (record(version.adapter).format !== "router_bundle" && record(version.contract).kind !== "router") throw new RouterError(`${this.name} is not a router`);
    const contract = await contractFromVersion(this.ref.model, identity.org, version);
    candidateList(contract.candidates);
    this.#contract = contract;
    const info: RouterInfo = {
      name: this.name,
      versionId: contract.versionId,
      versionName: contract.version,
      candidates: contract.candidates,
      fallbackModel: contract.fallback ?? "",
      fingerprint: contract.fingerprint,
    };
    if (this.fallback !== undefined && info.fallbackModel !== this.fallback) {
      this.#warn(`router ${this.name} was trained with fallback ${info.fallbackModel}; this handle falls back to ${this.fallback}`);
    }
    if (this.candidates !== undefined) {
      for (const w of (await checkRouter(this.candidates, contract, this.fallback)).warnings) this.#warn(`router ${this.name}: ${w}`);
    }
    return info;
  }
}

/** Candidates from an array, a Zod enum (`.options`) or a Standard Schema enum's JSON Schema. */
export const nativeCandidates = (candidates: unknown): string[] => {
  if (typeof candidates === "string") throw new Error("candidates must be an array of model IDs or an enum schema, not one string.");
  if (Array.isArray(candidates)) return candidates.map(String);
  const c = candidates as { options?: unknown; "~standard"?: { jsonSchema?: { output?: (o: object) => unknown } } };
  if (Array.isArray(c?.options)) return c.options.map(String);
  const js = c?.["~standard"]?.jsonSchema?.output?.call(c["~standard"]!.jsonSchema, { target: "draft-2020-12" });
  if (Array.isArray(record(js).enum)) return (record(js).enum as unknown[]).map(String);
  throw new Error("candidates must be an array of model IDs (as const) or an enum schema such as z.enum([...]).");
};

// No retries: a router answer is only useful before the LLM call it precedes.
const remaining = (deadline: number): { timeoutMs: number; maxRetries: number } => {
  const left = deadline - Date.now();
  if (left <= 0) throw new APITimeoutError("timed out", { code: "timeout" });
  return { timeoutMs: left, maxRetries: 0 };
};

/** Settles by `deadline` even if a request ignores its abort signal. */
const withDeadline = <T>(work: Promise<T>, deadline: number): Promise<T> => {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const expired = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new APITimeoutError("timed out", { code: "timeout" })), Math.max(0, deadline - Date.now()));
  });
  work.catch(() => undefined);
  return Promise.race([work, expired]).finally(() => clearTimeout(timer));
};

const record = (value: unknown): Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {};

const isProbability = (value: unknown): value is number => typeof value === "number" && value >= 0 && value <= 1;

const positive = (value: number, name: string): number => {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) throw new Error(`${name} must be a positive number of milliseconds.`);
  return value;
};

/** A fallback this call allows: an explicit one, else the router's, else the first offered candidate. */
const callFallback = (explicit: string | undefined, fallback: string | undefined, offered: readonly string[] | undefined): string => {
  if (explicit !== undefined) {
    const name = explicit.trim();
    if (name === "") throw new Error("fallback must be a model name.");
    if (offered !== undefined && !offered.includes(name)) throw new Error("fallback must be one of this call's candidates.");
    return name;
  }
  if (fallback === undefined) throw new Error("no fallback");
  return offered === undefined || offered.includes(fallback) ? fallback : offered[0]!;
};

const candidateList = (candidates: readonly string[] | undefined): string[] => {
  if (!Array.isArray(candidates) || candidates.length === 0) throw new Error("candidates must be a non-empty array of model names.");
  const names = candidates.map(String);
  if (names.some((n) => n === "") || new Set(names).size !== names.length) throw new Error("candidates must be distinct, non-empty model names.");
  return names;
};

const statusOf = (error: unknown): number => {
  const cause = error instanceof RouterError ? error.cause : error;
  return cause instanceof APIError ? cause.status : 0;
};

const reason = (error: unknown): string => {
  if (error instanceof APITimeoutError) return "timed out";
  if (error instanceof APIError) {
    // The gateway answers `{error: {message}}`, the product API problem+json.
    const nested = record(record(error.body).error).message;
    const detail = typeof nested === "string" && nested !== "" ? nested : error.detail;
    return `HTTP ${error.status}${detail ? `: ${detail}` : ""}`;
  }
  if (error instanceof Error) return error.message || error.name;
  return String(error);
};
