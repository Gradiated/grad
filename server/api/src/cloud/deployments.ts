import { ApiError, errorMessage } from "../errors.js";
import { log } from "../telemetry/log.js";
import { cloudRequest, isOk } from "./http.js";
import type { TokenClient } from "./token-client.js";

/**
 * Deploy through grad-server (docs/AUTH_TOKENS.md step 2): a user signed in
 * with `grad login` holds an access token for grad only, so grad exchanges
 * it for a delegated token (`act: service:grad`) and calls the product's
 * internal deploy routes, which run the same publish and promote as the
 * public ones (membership and the admin check stay in the product):
 *
 *   GET  /api/internal/v1/training/workspaces/{ws}/member                         models:read
 *   GET  …/workspaces/{ws}/tasks/{task}                                           models:read
 *   GET  …/workspaces/{ws}/tasks/{task}/versions/{version_id}                     models:read
 *   POST …/workspaces/{ws}/tasks/{task}/versions                                  models:deploy
 *   PUT  …/workspaces/{ws}/tasks/{task}/production                                models:deploy
 *
 * The product's answers (status and problem) pass through; only its auth
 * failures become grad's own 503, since they are grad's misconfiguration.
 */

export type DeployScope = "models:read" | "models:deploy";

export interface DeployCall {
  /** The user's access token for grad, as presented (`grada_…`). */
  userToken: string;
  workspaceId: string;
  scope: DeployScope;
  method: "GET" | "POST" | "PUT";
  /** Under `/workspaces/{ws}`: `/member`, `/tasks/{task}`, …; segments already encoded. */
  path: string;
  body?: unknown;
}

export interface DeployResponse {
  status: number;
  json: Record<string, unknown>;
}

export interface DeployBridge {
  call(request: DeployCall): Promise<DeployResponse>;
}

const PASSED_THROUGH = new Set([400, 403, 404, 409, 410, 413, 422, 429, 503]);

const productError = (
  status: number,
  json: Record<string, unknown>,
  headers: Headers,
): ApiError => {
  const code =
    typeof json.code === "string" && /^[a-z][a-z0-9_]{0,63}$/.test(json.code)
      ? json.code
      : "deploy_failed";
  const title = typeof json.title === "string" ? json.title : "Deploy failed";
  const detail =
    typeof json.detail === "string"
      ? json.detail
      : `Gradiated Cloud answered HTTP ${status}.`;
  const retryAfter = Number(headers.get("retry-after"));
  const mapped = (
    status === 402 ? 403 : PASSED_THROUGH.has(status) ? status : 502
  ) as 403;

  return new ApiError(
    mapped,
    code,
    title,
    detail,
    Number.isFinite(retryAfter) && retryAfter > 0 ? retryAfter : undefined,
  );
};

export const createDeployBridge = (options: {
  /** The product's internal listener (CLOUD_INTERNAL_API_URL). */
  internalApiBaseUrl: string;
  tokens: TokenClient;
  /** The internal routes' resource URI. */
  resource: string;
  fetchImpl?: typeof fetch | undefined;
  timeoutMs?: number | undefined;
}): DeployBridge => {
  const fetchFn = options.fetchImpl ?? globalThis.fetch;
  const base = `${options.internalApiBaseUrl.replace(/\/+$/, "")}/api/internal/v1/training/workspaces`;

  return {
    call: async (request) => {
      const token = await options.tokens.exchange(
        request.userToken,
        options.resource,
        request.scope,
      );
      const url = `${base}/${encodeURIComponent(request.workspaceId)}${request.path}`;
      let res;
      try {
        res = await cloudRequest(fetchFn, url, {
          method: request.method,
          token,
          body: request.body,
          // Publish and promote test the version on serving capacity.
          timeoutMs: options.timeoutMs ?? 300_000,
        });
      } catch (error) {
        log("warn", "cloud deploy route unreachable", {
          error: errorMessage(error),
        });
        throw new ApiError(
          503,
          "cloud_unavailable",
          "Gradiated Cloud unavailable",
          "Gradiated Cloud's deploy routes are unreachable; retry shortly.",
        );
      }
      if (isOk(res.status)) return { status: res.status, json: res.json };
      if (res.status === 401) {
        log("error", "cloud deploy route refused grad's delegated token", {
          status: res.status,
          code: res.json.code,
        });
        throw new ApiError(
          503,
          "cloud_auth_unavailable",
          "Gradiated Cloud unavailable",
          "Gradiated Cloud refused grad-server's delegated token; retry shortly.",
        );
      }

      throw productError(res.status, res.json, res.headers);
    },
  };
};
