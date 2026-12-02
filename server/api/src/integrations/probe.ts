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
      error: `${provider} rejected the credentials (HTTP ${res.status}).`,
    };
  }

  return {
    ok: false,
    error: `${host} answered HTTP ${res.status}${res.status >= 300 && res.status < 400 ? " (a redirect: check the host)" : ""}.`,
  };
};
