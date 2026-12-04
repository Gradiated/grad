import { errorMessage } from "../errors.js";

const LOOPBACK_HOSTS = new Set(["localhost", "127.0.0.1", "::1", "[::1]"]);

/** Plain HTTP is allowed to loopback and to in-cluster Services only. */
const allowsHttp = (host: string): boolean =>
  LOOPBACK_HOSTS.has(host) ||
  host.endsWith(".svc") ||
  host.endsWith(".svc.cluster.local");

/**
 * Validates a Gradiated Cloud endpoint setting: https, or http to loopback or
 * a cluster-internal Service (`*.svc`, `*.svc.cluster.local`); never embedded
 * credentials. Returns the URL without a trailing slash.
 */
export const cloudUrl = (setting: string, raw: string): string => {
  let parsed: URL;
  try {
    parsed = new URL(raw.trim());
  } catch {
    throw new Error(`${setting} is not a URL: '${raw}'.`);
  }
  if (parsed.username || parsed.password) {
    throw new Error(`${setting} must not contain credentials.`);
  }
  const host = parsed.hostname.toLowerCase();
  if (parsed.protocol === "http:" && !allowsHttp(host)) {
    throw new Error(
      `${setting} must use https:// (plain http is allowed only to loopback or a cluster-internal *.svc host, not '${host}').`,
    );
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(`${setting} must be an http(s) URL.`);
  }

  return parsed.toString().replace(/\/+$/, "");
};

/** The Cloud endpoint could not be reached (network error or timeout). */
class CloudUnreachableError extends Error {}

/**
 * The bearer grad sends to a Cloud channel: today's static
 * CLOUD_SERVICE_TOKEN, or a provider of a service access token from the
 * product's token endpoint (docs/AUTH_TOKENS.md step 4), cached by the
 * token client.
 */
export type CloudBearer = string | ServiceBearer;

/** A service access token from the token client, and how to report one the channel refused. */
export interface ServiceBearer {
  token(): Promise<string>;
  /** The channel answered 401 with `token`: drop it from the cache. */
  refused(token: string): void;
}

export interface CloudResponse {
  status: number;
  headers: Headers;
  json: Record<string, unknown>;
}

/**
 * One JSON request to a Cloud endpoint: bearer `token`, a timeout, no
 * redirects (a redirect could carry the token elsewhere). A non-JSON body
 * becomes `{detail: <text>}`.
 */
export const cloudRequest = async (
  fetchFn: typeof fetch,
  url: string,
  init: {
    method?: "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
    token?: CloudBearer | undefined;
    body?: unknown;
    headers?: Record<string, string>;
    timeoutMs: number;
  },
): Promise<CloudResponse> => {
  let { token, ...res } = await cloudAttempt(fetchFn, url, init);
  // A service token the channel refused (key rotation, a product-side
  // change): drop it and try once more with a new one.
  if (res.status === 401 && token && typeof init.token === "object") {
    init.token.refused(token);
    ({ token, ...res } = await cloudAttempt(fetchFn, url, init));
  }
  return res;
};

const cloudAttempt = async (
  fetchFn: typeof fetch,
  url: string,
  init: Parameters<typeof cloudRequest>[2],
): Promise<CloudResponse & { token?: string | undefined }> => {
  const headers: Record<string, string> = {
    Accept: "application/json",
    ...init.headers,
  };
  let token: string | undefined;
  try {
    token =
      typeof init.token === "object" ? await init.token.token() : init.token;
  } catch (error) {
    // No service token (the token endpoint down, say): the channel is as
    // unreachable as the endpoint itself, and its retries apply.
    throw new CloudUnreachableError(
      `${new URL(url).pathname}: no service token: ${errorMessage(error)}`,
    );
  }
  if (token) headers.Authorization = `Bearer ${token}`;
  if (init.body !== undefined) headers["Content-Type"] = "application/json";

  let resp: Response;
  try {
    resp = await fetchFn(url, {
      method: init.method ?? (init.body === undefined ? "GET" : "POST"),
      headers,
      ...(init.body === undefined ? {} : { body: JSON.stringify(init.body) }),
      redirect: "error",
      signal: AbortSignal.timeout(init.timeoutMs),
    });
  } catch (error) {
    throw new CloudUnreachableError(
      `${new URL(url).pathname} unreachable: ${errorMessage(error)}`,
    );
  }

  const text = await resp.text().catch(() => "");
  let json: Record<string, unknown> = {};
  if (text.trim()) {
    try {
      const decoded = JSON.parse(text) as unknown;
      json =
        decoded && typeof decoded === "object" && !Array.isArray(decoded)
          ? (decoded as Record<string, unknown>)
          : { detail: text };
    } catch {
      json = { detail: text.slice(0, 500) };
    }
  }

  return { status: resp.status, headers: resp.headers, json, token };
};

export const isOk = (status: number): boolean => status >= 200 && status < 300;

export const detailOf = (res: CloudResponse): string =>
  typeof res.json.detail === "string" ? `: ${res.json.detail}` : "";
