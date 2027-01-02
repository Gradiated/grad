import { type Contract, contractFromVersion, contractJson, ContractMismatch, type ContractCheck, DeployedModelError } from "./contracts.js";
import type { Core } from "./core.js";
import { APIConnectionError, APIError, APITimeoutError, GradError, NotFoundError, RESPONSE_INTERRUPTED } from "./transport.js";

/**
 * The base every deployed-model handle shares (docs/MODEL_CONTRACTS.md): name and version
 * resolution, the cached contract, retries under a hard deadline, typed errors and batching.
 */

/** Milliseconds a contract is reused before it is refreshed in the background. */
export const CONTRACT_TTL_MS = 300_000;
/** Milliseconds a background contract load may take (a first load also gets the caller's deadline). */
export const CONTRACT_LOAD_TIMEOUT_MS = 10_000;
export const DEFAULT_CONCURRENCY = 8;
/**
 * Milliseconds a request may run past its caller's deadline to finish, so its connection goes back
 * to the pool instead of being torn down: a new connection's TCP and TLS handshakes can take longer
 * than a whole router deadline, so tearing one down could make every later call time out too.
 */
export const DRAIN_GRACE_MS = 2_000;
/** Requests per handle that may run past their deadline at once; the rest stop at it. */
export const MAX_DRAINING = 8;
const GENERATION_ID_HEADER = "x-gradiated-generation-id";
const RETRY_STATUSES = new Set([408, 429, 500, 502, 503, 504]);
const MAX_RETRY_AFTER_MS = 60_000;

/** The model or version doesn't exist, isn't this shape, has no production version, or the server isn't Gradiated Cloud (code `cloud_only`). */
export class ModelNotFound extends DeployedModelError {}
/** 429 after retries. */
export class RateLimited extends DeployedModelError {}
/** The model couldn't answer: 5xx or connection failures after retries. */
export class Unavailable extends DeployedModelError {}
/** The call's timeout passed before an answer. */
export class DeadlineExceeded extends Unavailable {}
/** The request was rejected (400/422), or the arguments are invalid for this model. */
export class InvalidInput extends DeployedModelError {}

/** Input tokens a call used. */
export interface Usage {
  inputTokens: number;
  cachedInputTokens: number;
  outputTokens: number;
}

export const systemOneRequestId = (headers: Headers | undefined): string | null =>
  headers?.get("x-request-id") ?? headers?.get("x-typesafe-request-id") ?? null;

export const systemOneLatency = (data: Record<string, unknown>, headers: Headers | undefined): number | null => {
  const latency = data.latency_ms;
  if (typeof latency === "number" && Number.isFinite(latency) && latency >= 0) return latency;
  for (const metric of (headers?.get("server-timing") ?? "").split(",")) {
    const [name, ...params] = metric.split(";");
    if (name?.trim() !== "systemone") continue;
    for (const param of params) {
      const [key, value] = param.split("=", 2);
      if (key?.trim() !== "dur" || !value?.trim()) continue;
      const ms = Number(value);
      if (Number.isFinite(ms) && ms >= 0) return ms;
    }
  }
  return null;
};

export const usageFrom = (raw: unknown): Usage => {
  const r = record(raw);
  const n = (v: unknown): number => (typeof v === "number" && Number.isInteger(v) && v >= 0 ? v : 0);
  return { inputTokens: n(r.input_tokens), cachedInputTokens: n(r.cached_input_tokens), outputTokens: n(r.output_tokens) };
};

/** The typed error for an HTTP failure of a deployed-model call. */
export const typedError = (error: unknown, what: string): GradError => {
  if (error instanceof DeployedModelError) return error;
  if (error instanceof APITimeoutError) return new DeadlineExceeded(`${what} didn't answer within the timeout.`, { code: "timeout", cause: error });
  if (error instanceof APIConnectionError) {
    return error.code === RESPONSE_INTERRUPTED
      ? new Unavailable(`${what}'s answer broke off: ${error.message}`, { code: RESPONSE_INTERRUPTED, cause: error })
      : new Unavailable(`${what} is unreachable: ${error.message}`, { code: "connection_error", cause: error });
  }
  if (!(error instanceof APIError)) return error instanceof GradError ? error : new Unavailable(`${what} failed: ${String(error)}`, { code: "error", cause: error });
  const init = { code: error.code, status: error.status, requestId: error.requestId, cause: error };
  const detail = error.detail || error.title;
  if (error.status === 404) return new ModelNotFound(`${what} was not found (${detail}). Deployed models are served on Gradiated Cloud only.`, init);
  if (error.status === 429) return new RateLimited(`${what} is rate limited: ${detail}`, init);
  if ([400, 413, 422].includes(error.status)) return new InvalidInput(`${what} rejected the request: ${detail}`, init);
  if (error.status >= 500 || error.status === 408 || error.status === 409) return new Unavailable(`${what} is unavailable: ${detail}`, init);
  return new DeployedModelError(`${what} failed: ${detail}`, init);
};

/** A parsed model name: `name`, `name@version`, `name@live`, `org/name`, `org/name/version`. */
export interface ModelRef {
  model: string;
  org: string | undefined;
  /** undefined: the production version. */
  version: string | undefined;
}

export const parseModelRef = (name: string): ModelRef => {
  if (typeof name !== "string" || name.trim() === "") throw new Error("model name is required, e.g. 'support-triage' or 'support-triage@v3'.");
  let text = name.trim();
  let pinned: string | undefined;
  if (text.includes("@")) [text, pinned] = [text.slice(0, text.indexOf("@")), text.slice(text.indexOf("@") + 1)];
  let parts = text.split("/");
  if (parts.length === 3 && pinned === undefined) [parts, pinned] = [parts.slice(0, 2), parts[2]];
  if (parts.length < 1 || parts.length > 2 || parts.some((p) => p === "") || (pinned !== undefined && (pinned === "" || pinned.includes("/")))) {
    throw new Error(`model name '${name}' must be 'name', 'name@version', 'org/name' or 'org/name/version'.`);
  }
  return { model: parts[parts.length - 1]!, org: parts.length === 2 ? parts[0] : undefined, version: pinned === "live" ? undefined : pinned };
};

export const refString = (ref: ModelRef): string => `${ref.org ? `${ref.org}/` : ""}${ref.model}${ref.version ? `@${ref.version}` : ""}`;

interface Identity {
  workspaceId: string;
  org: string;
}

const identities = new WeakMap<Core, Promise<Identity>>();

type Getter = (path: string, deadline: number) => Promise<Record<string, unknown>>;

/** The workspace and organization of the client's credential, read once per client. */
export const cloudIdentity = (core: Core, get: Getter, deadline: number, baseURL = ""): Promise<Identity> => {
  const cached = identities.get(core);
  if (cached) return cached;
  const loading = (async () => {
    const whoami = await get("/v1/whoami", deadline);
    if (whoami.deployment_mode !== "cloud") {
      throw new ModelNotFound(
        `Deployed models are served on Gradiated Cloud only; ${baseURL || "this server"} is a ${String(whoami.deployment_mode ?? "self-hosted")} grad server. Download the artifact and use the reference loaders in docs/ARTIFACT_FORMATS.md instead.`,
        { code: "cloud_only" },
      );
    }
    const credential = await get("/api/v1/credentials/current", deadline);
    const workspaceId = credential.workspace_id ?? whoami.workspace_id;
    const org = credential.organization_slug;
    if (typeof workspaceId !== "string" || workspaceId === "" || typeof org !== "string" || org === "") {
      throw new ModelNotFound("Could not resolve the workspace and organization of this API key.", { code: "cloud_only" });
    }
    return { workspaceId, org };
  })();
  identities.set(core, loading);
  loading.catch(() => identities.delete(core));
  return loading;
};

export interface DeployedModelOptions {
  /** Bounds each call, retries and the first contract load (default 30 s). */
  timeoutMs?: number | undefined;
  /** Retries for 408/429/5xx/connection failures (default 2). */
  maxRetries?: number | undefined;
}

/**
 * How a handle sends one inference request. Every request may run {@link DRAIN_GRACE_MS} past its
 * deadline; the caller still settles at the deadline (`withDeadline`). At the deadline an
 * unsettled request takes one of the handle's {@link MAX_DRAINING} places and finishes in the
 * background, so its connection returns to the pool warm (aborting a request mid-flight closes
 * its connection); with no place free it is aborted then. Places are taken at the deadline, not
 * at the start, so fast calls in flight never leave a slow one without a place.
 */
export class Drains {
  #draining = 0;

  /** `send` with a timeout of the time left to `deadline` plus the grace, and a signal that aborts it at the deadline if no place is free. */
  run<T>(deadline: number, send: (timeoutMs: number, signal: AbortSignal) => Promise<T>): Promise<T> {
    const controller = new AbortController();
    const work = send(deadline - Date.now() + DRAIN_GRACE_MS, controller.signal);
    let settled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const done = (): void => {
      settled = true;
      clearTimeout(timer);
    };
    work.then(done, done);
    timer = setTimeout(() => {
      if (settled) return;
      if (this.#draining >= MAX_DRAINING) {
        controller.abort();
        return;
      }
      this.#draining++;
      const release = (): void => {
        this.#draining--;
      };
      work.then(release, release);
    }, Math.max(0, deadline - Date.now()));
    // Aborted at the deadline: the caller sees the timeout, not the abort.
    return work.catch((error: unknown) => {
      if (controller.signal.aborted) throw new APITimeoutError("timed out", { code: "timeout", cause: error });
      throw error;
    });
  }

  get draining(): number {
    return this.#draining;
  }
}

/** A model deployed on Gradiated Cloud. Creating a handle makes no network call; `grad.model(name)` returns one for discovery. */
export class DeployedModel {
  readonly ref: ModelRef;
  readonly timeoutMs: number;
  readonly maxRetries: number;
  protected readonly core: Core;
  protected readonly drains = new Drains();
  protected shape: string | undefined;
  #contract: { contract: Contract; at: number } | undefined;
  #loading: Promise<Contract> | undefined;
  #checked: string | undefined;
  protected warn: (message: string) => void = (m) => console.warn(m);

  constructor(core: Core, name: string, options: DeployedModelOptions = {}) {
    this.core = core;
    this.ref = parseModelRef(name);
    this.timeoutMs = positive(options.timeoutMs ?? 30_000, "timeoutMs");
    this.maxRetries = Math.max(0, options.maxRetries ?? 2);
  }

  /** The model name, e.g. `support-triage`. */
  get name(): string {
    return this.ref.model;
  }

  /** The pinned version, or undefined for production. */
  get version(): string | undefined {
    return this.ref.version;
  }

  /** The deployed version's contract (cached for 5 minutes; `refresh` re-reads). */
  async contract(options: { refresh?: boolean; timeoutMs?: number } = {}): Promise<Contract> {
    if (options.refresh) this.forget();
    return this.currentContract(Date.now() + (options.timeoutMs ?? this.timeoutMs));
  }

  /** The deployed version's shape: `decision`, `router`, `chat`, ... */
  async kind(): Promise<string> {
    return (await this.contract()).kind;
  }

  /** The contract as JSON (docs/MODEL_CONTRACTS.md). */
  async contractJson(): Promise<Record<string, unknown>> {
    return contractJson(await this.contract());
  }

  /** The model's versions, newest first (the Cloud API's version records). */
  async versions(): Promise<Record<string, unknown>[]> {
    const deadline = Date.now() + this.timeoutMs;
    const identity = await cloudIdentity(this.core, this.getter(), deadline);
    const data = await this.getter()(`${this.modelPath(identity)}/versions`, deadline);
    if (!Array.isArray(data.data)) return [];

    return data.data.map((item) => {
      const version = record(item);
      return { ...version, task: version.model };
    });
  }

  // -- for shapes ------------------------------------------------------------------------

  /** Compare the handle's local typing with `contract` (shapes override). */
  protected async checkContract(_contract: Contract): Promise<ContractCheck | undefined> {
    return undefined;
  }

  /** The contract, checked against the local typing once per version: structural drift throws ContractMismatch, wording drift warns once. */
  protected async checkedContract(deadline: number): Promise<Contract> {
    const contract = await this.currentContract(deadline);
    if (this.shape !== undefined && contract.kind !== this.shape) {
      throw new ModelNotFound(`${refString(this.ref)} is a ${contract.kind} model, not a ${this.shape} model.`, { code: `not_a_${this.shape}` });
    }
    const key = contract.fingerprint + contract.versionId;
    if (this.#checked !== key) {
      const check = await this.checkContract(contract);
      if (check !== undefined) {
        if (!check.ok) throw new ContractMismatch(check);
        for (const warning of check.warnings) this.warn(`${contract.model}@${contract.version}: ${warning}`);
      }
      this.#checked = key;
    }
    return contract;
  }

  protected currentContract(deadline: number): Promise<Contract> {
    const cached = this.#contract;
    if (cached && Date.now() - cached.at < CONTRACT_TTL_MS) return Promise.resolve(cached.contract);
    this.#loading ??= this.fetchContract(Math.max(deadline, Date.now() + CONTRACT_LOAD_TIMEOUT_MS))
      .then((contract) => {
        this.#contract = { contract, at: Date.now() };
        return contract;
      })
      .finally(() => {
        this.#loading = undefined;
      });
    if (cached) {
      this.#loading.catch(() => undefined);
      return Promise.resolve(cached.contract);
    }
    return withDeadline(this.#loading, deadline, () => new DeadlineExceeded(`Timed out loading ${refString(this.ref)}'s contract.`, { code: "timeout" }));
  }

  protected forget(): void {
    this.#contract = undefined;
    this.#checked = undefined;
  }

  private async fetchContract(deadline: number): Promise<Contract> {
    const get = this.getter();
    const identity = await cloudIdentity(this.core, get, deadline, await this.core.baseURL());
    if (this.ref.org !== undefined && this.ref.org !== identity.org) {
      throw new ModelNotFound(`${refString(this.ref)} belongs to another organization than this API key (${identity.org}).`, { code: "not_found" });
    }
    const base = this.modelPath(identity);
    let reference = this.ref.version;
    if (reference === undefined) {
      const production = (await get(base, deadline)).production_version_id;
      if (typeof production !== "string" || production === "") {
        throw new ModelNotFound(`${refString(this.ref)} has no production version: deploy one (grad.deploy or \`grad deploy\`) or pin a version.`, { code: "no_production_version" });
      }
      reference = production;
    }
    const version = await get(`${base}/versions/${encodeURIComponent(reference)}`, deadline);
    const adapter = record(version.adapter);
    const sent = record(record(record(version.contract).decision).questions);
    const questions = Object.keys(sent).length ? sent : adapter.format === "decision_bundle" ? record(adapter.questions) : {};
    let definitions: Record<string, unknown> = {};
    // Versions published before the wording was kept have type and options only: the trained
    // wording comes from the source artifact's manifest.
    if (Object.keys(questions).length && !Object.values(questions).every((q) => "criteria" in record(q))) {
      definitions = await this.definitions(adapter, deadline);
    }
    return contractFromVersion(this.ref.model, identity.org, version, definitions);
  }

  private async definitions(adapter: Record<string, unknown>, deadline: number): Promise<Record<string, unknown>> {
    const artifact = record(adapter.source).artifact_id;
    if (typeof artifact !== "string" || artifact === "") return {};
    try {
      const data = record(await this.core.transport.json({ method: "GET", path: `/v1/artifacts/${encodeURIComponent(artifact)}` }, { timeoutMs: remaining(deadline) }));
      return record(record(data.manifest).questions);
    } catch (error) {
      if (error instanceof APIError && (error.status === 403 || error.status === 404)) return {};
      throw error;
    }
  }

  protected getter(): Getter {
    return async (path, deadline) => {
      try {
        return record(await this.core.transport.json({ method: "GET", path, requiresWorkspaceKey: true }, { timeoutMs: remaining(deadline) }));
      } catch (error) {
        throw typedError(error, refString(this.ref));
      }
    };
  }

  private modelPath(identity: Identity): string {
    return `/api/v1/workspaces/${encodeURIComponent(identity.workspaceId)}/models/${encodeURIComponent(this.ref.model)}`;
  }

  /** One inference request (idempotent): transient failures are retried while the deadline allows a backoff; failures throw typed errors. A 4xx drops the cached contract. */
  protected async post(path: string, body: unknown, deadline: number): Promise<{ data: unknown; id: string | null; headers: Headers | undefined }> {
    for (let attempt = 0; ; attempt++) {
      let headers: Headers | undefined;
      try {
        remaining(deadline);
        const data = await withDeadline(
          this.drains.run(deadline, (timeoutMs, signal) =>
            this.core.transport.json(
              { method: "POST", path, json: body },
              { timeoutMs, signal, maxRetries: 0, onResponse: (info) => (headers = info.headers) },
            ),
          ),
          deadline,
          () => new DeadlineExceeded(`${refString(this.ref)} didn't answer within the timeout.`, { code: "timeout" }),
        );
        return { data, id: headers?.get(GENERATION_ID_HEADER) ?? null, headers };
      } catch (error) {
        const status = error instanceof APIError ? error.status : undefined;
        // Never resent once the server started answering: the body broke off mid-read.
        const transient =
          status === undefined
            ? error instanceof APIConnectionError && !(error instanceof APITimeoutError) && error.code !== RESPONSE_INTERRUPTED
            : RETRY_STATUSES.has(status);
        if (transient && attempt < this.maxRetries) {
          const wait = (error instanceof APIError ? error.retryAfterMs : undefined) ?? Math.min(8_000, 500 * 2 ** attempt) * (0.5 + Math.random() / 2);
          if (wait <= MAX_RETRY_AFTER_MS && Date.now() + wait < deadline) {
            await new Promise((r) => setTimeout(r, wait));
            continue;
          }
        }
        if (status !== undefined && status >= 400 && status < 500 && status !== 429) this.forget();
        if (error instanceof NotFoundError || error instanceof DeadlineExceeded) throw typedError(error, refString(this.ref));
        throw typedError(error, refString(this.ref));
      }
    }
  }
}

/** `call` over `items` with at most `concurrency` in flight; results in input order, the first failure thrown after all settle. */
export const runMany = async <T, R>(items: readonly T[], call: (item: T) => Promise<R>, concurrency = DEFAULT_CONCURRENCY): Promise<R[]> => {
  if (!Number.isInteger(concurrency) || concurrency < 1) throw new Error("concurrency must be a positive integer.");
  const results: PromiseSettledResult<R>[] = new Array(items.length);
  let next = 0;
  const worker = async (): Promise<void> => {
    while (next < items.length) {
      const i = next++;
      results[i] = await call(items[i]!).then(
        (value) => ({ status: "fulfilled", value }) as const,
        (reason: unknown) => ({ status: "rejected", reason }) as const,
      );
    }
  };
  await Promise.all(Array.from({ length: Math.min(concurrency, items.length) }, worker));
  return results.map((r) => {
    if (r.status === "rejected") throw r.reason;
    return r.value;
  });
};

export const record = (value: unknown): Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {};

export const positive = (value: number, name: string): number => {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) throw new Error(`${name} must be a positive number of milliseconds.`);
  return value;
};

const remaining = (deadline: number): number => {
  const left = deadline - Date.now();
  if (left <= 0) throw new DeadlineExceeded("timed out", { code: "timeout" });
  return left;
};

/** Settles by `deadline` even if a request ignores its abort signal. */
export const withDeadline = <T>(work: Promise<T>, deadline: number, error: () => Error): Promise<T> => {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const expired = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(error()), Math.max(0, deadline - Date.now()));
  });
  work.catch(() => undefined);
  return Promise.race([work, expired]).finally(() => clearTimeout(timer));
};
