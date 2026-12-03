import type { Core } from "./core.js";
import { APIError, APITimeoutError, GradError, NotFoundError } from "./transport.js";

/** Milliseconds `select` waits for the router before falling back. */
export const DEFAULT_ROUTER_TIMEOUT_MS = 300;

/** Milliseconds the router's metadata (its production version's candidates) is reused before re-reading. */
export const ROUTER_INFO_TTL_MS = 300_000;
/** Milliseconds a background metadata load may take; it never counts against a select's own timeout. */
export const ROUTER_INFO_LOAD_TIMEOUT_MS = 5_000;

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

/** A chat message as you will send it to the LLM. Sent to the router unmodified. */
export type RouterMessage = Record<string, unknown>;

export interface RouterOptions {
  /** The model `select` returns when the router cannot answer; required so failing open needs no network call. */
  fallback: string;
  /** The candidates to offer (default: the router's trained candidates, read once from the API). */
  candidates?: readonly string[] | undefined;
  /** How long `select` waits before falling back (default 300 ms). */
  timeoutMs?: number | undefined;
}

export interface RouterSelectOptions {
  /** Restrict this call to some trained candidates (e.g. while a provider is down). */
  candidates?: readonly string[] | undefined;
  /** Bounds the whole call (default the router's `timeoutMs`). */
  timeoutMs?: number | undefined;
  /** Throw {@link RouterError} instead of falling back. */
  strict?: boolean | undefined;
  /** The model to return on a failure for this call (default the router's, or the first of `candidates` when they leave it out). */
  fallback?: string | undefined;
}

/**
 * The model to call for one prompt. `probabilities` are each offered candidate's calibrated success
 * probability: independent estimates, not a distribution. `decisionId` (the gateway's generation ID)
 * and `routerVersion` can tag your LLM call's metadata to join decisions to traces. On a fallback,
 * `fallback` is true and the other fields are empty.
 */
export interface RouterSelection {
  model: string;
  confidence: number | null;
  probabilities: Record<string, number>;
  decisionId: string | null;
  routerVersion: string | null;
  fallback: boolean;
}

/** A published router's production version: what it chooses between and its trained fallback. */
export interface RouterInfo {
  name: string;
  versionId: string;
  versionName: string;
  candidates: string[];
  fallbackModel: string;
}

type Logger = (message: string) => void;

/** A router published on Gradiated Cloud. Creating one makes no network call; see `grad.router()`. */
export class Router {
  readonly name: string;
  readonly fallback: string;
  readonly candidates: readonly string[] | undefined;
  readonly timeoutMs: number;
  readonly #core: Core;
  readonly #warn: Logger;
  #info: RouterInfo | undefined;
  #infoAt = 0;
  #loading: Promise<RouterInfo> | undefined;

  constructor(core: Core, name: string, options: RouterOptions, warn: Logger = (m) => console.warn(m)) {
    if (typeof name !== "string" || name.trim() === "") throw new Error("router name is required, e.g. 'acme/support-router'.");
    if (typeof options?.fallback !== "string" || options.fallback.trim() === "") {
      throw new Error("fallback is required: the model select() returns when the router cannot answer.");
    }
    this.#core = core;
    this.#warn = warn;
    this.name = name.trim();
    this.fallback = options.fallback.trim();
    this.candidates = options.candidates !== undefined ? candidateList(options.candidates) : undefined;
    this.timeoutMs = positive(options.timeoutMs ?? DEFAULT_ROUTER_TIMEOUT_MS, "timeoutMs");
  }

  /**
   * The model to call for `messages` (exactly as you will send them). Never throws on a router
   * failure: it returns the fallback with `fallback: true` and logs a warning, unless `strict`.
   */
  async select(messages: readonly RouterMessage[], options: RouterSelectOptions = {}): Promise<RouterSelection> {
    const state = messageList(messages);
    const perCall = options.candidates !== undefined ? candidateList(options.candidates) : undefined;
    const deadline = Date.now() + positive(options.timeoutMs ?? this.timeoutMs, "timeoutMs");
    const fromInfo = perCall === undefined && this.candidates === undefined;
    const fallback = callFallback(options.fallback, this.fallback, perCall);
    try {
      return await withDeadline(
        (async () => {
          let offered = perCall ?? this.candidates;
          let model = this.name;
          if (offered === undefined) {
            // Cached metadata (stale too, while a refresh runs), else the load; it keeps going if this call gives up.
            const info = this.#info ?? (await this.#refresh());
            if (this.#info !== undefined) void this.#refresh().catch(() => undefined);
            offered = info.candidates;
            model = this.#pinned(info);
          }
          return this.#select(state, offered, model, deadline);
        })(),
        deadline,
      );
    } catch (error) {
      if (fromInfo && STALE_METADATA.has(statusOf(error))) this.#info = undefined;
      const why = reason(error);
      if (options.strict) throw new RouterError(`Router ${this.name} failed: ${why}`, { cause: error });
      this.#warn(`router ${this.name} failed (${why}); using fallback ${fallback}`);
      return { model: fallback, confidence: null, probabilities: {}, decisionId: null, routerVersion: null, fallback: true };
    }
  }

  /** The production version's candidates and trained fallback (cached for 5 minutes and dropped after the router rejects a request; `refresh` re-reads). */
  async info(options: { refresh?: boolean; timeoutMs?: number } = {}): Promise<RouterInfo> {
    if (options.refresh) this.#info = undefined;
    const fresh = this.#info !== undefined && Date.now() - this.#infoAt < ROUTER_INFO_TTL_MS;
    return fresh ? this.#info! : withDeadline(this.#refresh(), Date.now() + (options.timeoutMs ?? ROUTER_INFO_LOAD_TIMEOUT_MS + 1_000));
  }

  /** `org/name/version`: the version whose candidates are offered (a production alias moves). */
  #pinned(info: RouterInfo): string {
    return this.name.split("/").length === 2 && info.versionName !== "" ? `${this.name}/${info.versionName}` : this.name;
  }

  /** One background metadata load at a time, under its own budget; resolves with fresh or newly loaded metadata. */
  #refresh(): Promise<RouterInfo> {
    if (this.#info !== undefined && Date.now() - this.#infoAt < ROUTER_INFO_TTL_MS) return Promise.resolve(this.#info);
    this.#loading ??= this.#fetchInfo(Date.now() + ROUTER_INFO_LOAD_TIMEOUT_MS)
      .then((info) => {
        this.#info = info;
        this.#infoAt = Date.now();
        return info;
      })
      .finally(() => {
        this.#loading = undefined;
      });
    return this.#loading;
  }

  async #select(state: RouterMessage[], offered: readonly string[], model: string, deadline: number): Promise<RouterSelection> {
    let decisionId: string | null = null;
    let data: unknown;
    try {
      data = await this.#core.transport.json(
        {
          method: "POST",
          path: "/v1/systemone",
          json: { model, state, questions: { [QUESTION]: { type: "choice", criteria: [...offered] } } },
        },
        { ...remaining(deadline), onResponse: (info) => (decisionId = info.headers.get(GENERATION_ID_HEADER)) },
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
    return {
      model: choice,
      confidence,
      probabilities: probs as Record<string, number>,
      decisionId,
      routerVersion: typeof body.model === "string" ? body.model : null,
      fallback: false,
    };
  }

  async #fetchInfo(deadline: number): Promise<RouterInfo> {
    const parts = this.name.split("/");
    if ((parts.length !== 2 && parts.length !== 3) || parts.some((p) => p === "")) {
      throw new RouterError(`router name '${this.name}' must be 'org/name' or 'org/name/version'`);
    }
    const get = async (path: string): Promise<Record<string, unknown>> =>
      record(await this.#core.transport.json({ method: "GET", path }, remaining(deadline)));

    const whoami = await get("/v1/whoami");
    if (whoami.deployment_mode === "self-hosted") throw new RouterError("routers are served on Gradiated Cloud only");
    const workspace = whoami.workspace_id;
    if (typeof workspace !== "string" || workspace === "") throw new RouterError("could not resolve the workspace for this API key");

    const base = `/api/v1/workspaces/${encodeURIComponent(workspace)}/tasks/${encodeURIComponent(parts[1]!)}`;
    let reference = parts[2];
    if (reference === undefined) {
      const production = (await get(base)).production_version_id;
      if (typeof production !== "string" || production === "") throw new RouterError(`router ${this.name} has no production version`);
      reference = production;
    }
    const version = await get(`${base}/versions/${encodeURIComponent(reference)}`);
    const adapter = record(version.adapter);
    if (adapter.format !== "router_bundle") throw new RouterError(`${this.name} is not a router`);

    const info: RouterInfo = {
      name: this.name,
      versionId: String(version.id ?? ""),
      versionName: String(version.name ?? ""),
      candidates: [...candidateList(adapter.candidates as readonly string[])],
      fallbackModel: String(adapter.fallback_model ?? ""),
    };
    if (info.fallbackModel !== this.fallback) {
      this.#warn(`router ${this.name} was trained with fallback ${info.fallbackModel}; this handle falls back to ${this.fallback}`);
    }
    return info;
  }
}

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

const messageList = (messages: readonly RouterMessage[]): RouterMessage[] => {
  if (!Array.isArray(messages) || messages.length === 0) throw new Error("messages must be a non-empty array of chat messages.");
  for (const m of messages) {
    if (m === null || typeof m !== "object" || Array.isArray(m)) throw new Error("each message must be an object such as { role: 'user', content: '...' }.");
  }
  return [...messages];
};

/** A fallback this call allows: an explicit one, else the router's, else the first offered candidate. */
const callFallback = (explicit: string | undefined, fallback: string, offered: readonly string[] | undefined): string => {
  if (explicit !== undefined) {
    const name = explicit.trim();
    if (name === "") throw new Error("fallback must be a model name.");
    if (offered !== undefined && !offered.includes(name)) throw new Error("fallback must be one of this call's candidates.");
    return name;
  }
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
