import { lookup } from "node:dns/promises";

import type { Credentials, IntegrationProvider } from "../contracts.js";
import { errorMessage } from "../errors.js";
import { isBlockedHostname } from "../secret-hosts.js";
import { probeRequest } from "./providers.js";

/** A connection test's outcome: null error when the provider accepted the credentials. */
export interface ProbeResult {
  ok: boolean;
  error: string | null;
}

const PROBE_TIMEOUT_MS = 10_000;

const authHint = (
  provider: IntegrationProvider,
  credentials: Credentials,
): string => {
  switch (provider) {
    case "posthog":
      if (credentials.personal_api_key?.startsWith("phc_")) {
        return " That looks like a project capture token (phc_...); create a Personal API key (phx_...) with user and query read access (user:read, query:read).";
      }
      return " Check that the Personal API key (POSTHOG_PERSONAL_API_KEY) is valid and has read access (including user:read for verification and query:read for syncing).";
    case "langsmith":
      if (credentials.api_key?.startsWith("lsv2_tr_")) {
        return " A tracing-only key (lsv2_tr_...) cannot read runs back; create a personal access token or workspace-scoped service key with read access.";
      }
      return " Check that LANGSMITH_API_KEY is a personal access token or workspace-scoped service key with read access (tracing-only keys cannot read runs).";
    case "braintrust":
      return " Check that BRAINTRUST_API_KEY is valid and belongs to a user with read access to the project.";
    default:
      return "";
  }
};

/**
 * One authenticated request to the provider. The host must not resolve to a
 * blocked address (metadata and link-local always; private ranges on Cloud),
 * and redirects are not followed, so the credentials reach only `host`.
 */
export const probeIntegration = async (
  provider: IntegrationProvider,
  host: string,
  credentials: Credentials,
  options: { blockPrivate: boolean; fetchImpl?: typeof fetch },
): Promise<ProbeResult> => {
  const { url, init } = probeRequest(provider, host, credentials);
  const hostname = new URL(url).hostname.replace(/^\[|\]$/g, "");
  try {
    const addresses = await lookup(hostname, { all: true });
    if (
      addresses.some(({ address }) =>
        isBlockedHostname(address, options.blockPrivate),
      )
    ) {
      return {
        ok: false,
        error: `${hostname} resolves to an address grad may not connect to.`,
      };
    }
  } catch (error) {
    return {
      ok: false,
      error: `Could not resolve ${hostname}: ${errorMessage(error)}`,
    };
  }

  let res: Response;
  try {
    res = await (options.fetchImpl ?? globalThis.fetch)(url, {
      ...init,
      redirect: "manual",
      signal: AbortSignal.timeout(PROBE_TIMEOUT_MS),
    });
  } catch (error) {
    return {
      ok: false,
      error: `Could not reach ${host}: ${errorMessage(error)}`,
    };
  }
  await res.body?.cancel().catch(() => undefined);
  if (res.status >= 200 && res.status < 300) return { ok: true, error: null };
  if (res.status === 401 || res.status === 403) {
    return {
      ok: false,
      error: `${provider} rejected the credentials (HTTP ${res.status}).${authHint(provider, credentials)}`,
    };
  }

  return {
    ok: false,
    error: `${host} answered HTTP ${res.status}${res.status >= 300 && res.status < 400 ? " (a redirect: check the host)" : ""}.`,
  };
};
