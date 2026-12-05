import { readFile } from "node:fs/promises";

import {
  createServiceTokens,
  createTokenEndpoint,
  kubernetesServiceAccount,
  OAuthError,
} from "@gradiated/auth";

import type { Clock } from "../clock.js";
import { ApiError } from "../errors.js";
import { log } from "../telemetry/log.js";

/**
 * grad-server's OAuth client at the product API's token endpoint
 * (docs/AUTH_TOKENS.md §5), the confidential client `service:grad`, on
 * @gradiated/auth:
 *
 * - client credentials: a service token for a resource and scope, with no
 *   user (billing, prices, integrations, traces, evals);
 * - RFC 8693 token exchange: a user's access token for grad becomes a
 *   delegated token (`sub` the user, `act.sub` service:grad) for the
 *   product's internal routes (deploy, identity).
 *
 * The client authenticates with its Kubernetes projected service-account
 * token, re-read on every request. Tokens are cached until a minute before
 * they expire, one request per resource and scope (and subject) at a time.
 * This module maps the library's errors to grad's: an invalid subject is
 * 401, a refused scope 403, anything else 503.
 */

export interface TokenClient {
  /** A client-credentials token (`grada_…`) for `resource` with `scope`. */
  serviceToken(resource: string, scope: string): Promise<string>;
  /** A resource refused `token` (401): drop it from the cache. */
  refused(token: string): void;
  /** A delegated token (`grada_…`) from the user's access token (with or without `grada_`). */
  exchange(
    subjectToken: string,
    resource: string,
    scope: string,
  ): Promise<string>;
}

export interface TokenClientOptions {
  tokenUrl: string;
  clientId: string;
  /** The projected service-account token's path. */
  assertionFile: string;
  clock: Clock;
  fetchImpl?: typeof fetch | undefined;
  /** Reads the assertion (tests); default: the file. */
  readAssertion?: (() => Promise<string>) | undefined;
  timeoutMs?: number | undefined;
}

const unavailable = (detail: string) =>
  new ApiError(
    503,
    "cloud_auth_unavailable",
    "Gradiated Cloud unavailable",
    detail,
  );

const REFUSED_SCOPE = new Set(["invalid_scope", "access_denied"]);

/** The library's failure as grad's answer. */
const mapped = (error: unknown, delegated: boolean): unknown => {
  if (!(error instanceof OAuthError)) return error;
  log("warn", "cloud token request failed", {
    status: error.status,
    error: error.error,
    delegated,
  });
  if (error.error === "unauthorized_client") {
    // grad-server's own client may not use this grant: its registration in
    // the product is wrong, not the user's rights.
    log(
      "error",
      "Gradiated Cloud refused grad-server's OAuth client this grant (unauthorized_client): check service:grad's registration in the product",
      { delegated },
    );
    return unavailable(
      "grad-server's Gradiated Cloud client is misconfigured; contact Gradiated support.",
    );
  }
  if (delegated && error.error === "invalid_grant") {
    return new ApiError(
      401,
      "invalid_token",
      "Authentication required",
      "Gradiated Cloud refused your access token (expired, revoked or not a member): run `grad login` again.",
    );
  }
  if (delegated && REFUSED_SCOPE.has(error.error)) {
    return new ApiError(
      403,
      "forbidden",
      "Forbidden",
      "Gradiated Cloud does not allow this action for your account.",
    );
  }
  if (error.status === 0 && error.error === "invalid_client") {
    return unavailable(
      "grad-server could not read its service-account token for Gradiated Cloud.",
    );
  }

  return error.transient
    ? unavailable(
        "Gradiated Cloud's token endpoint is unreachable; retry shortly.",
      )
    : unavailable(
        `Gradiated Cloud's token endpoint refused grad-server (HTTP ${error.status} ${error.error}).`,
      );
};

export const createTokenClient = (options: TokenClientOptions): TokenClient => {
  const read =
    options.readAssertion ?? (() => readFile(options.assertionFile, "utf8"));
  const tokens = createServiceTokens({
    endpoint: createTokenEndpoint({
      url: options.tokenUrl,
      auth: kubernetesServiceAccount(
        options.clientId,
        options.assertionFile,
        async () => {
          try {
            return await read();
          } catch {
            // No token file: refused before any request (invalid_client).
            return "";
          }
        },
      ),
      ...(options.fetchImpl ? { fetch: options.fetchImpl } : {}),
      ...(options.timeoutMs ? { timeoutMs: options.timeoutMs } : {}),
    }),
    now: () => options.clock.now().getTime(),
  });

  return {
    refused: (token) => tokens.refused(token),
    serviceToken: (resource, scope) =>
      tokens.token(resource, scope).catch((error: unknown) => {
        throw mapped(error, false);
      }),
    exchange: (subjectToken, resource, scope) =>
      tokens.exchange(subjectToken, resource, scope).catch((error: unknown) => {
        throw mapped(error, true);
      }),
  };
};
