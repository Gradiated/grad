import { z } from "zod";

import {
  CREDENTIAL_FIELDS,
  INTEGRATION_PROVIDERS,
  isRemovedProvider,
  type Credentials,
  type StoredIntegrationProvider,
} from "../contracts.js";
import { ApiError, conflict } from "../errors.js";
import type {
  IntegrationPatch,
  IntegrationRecord,
  IntegrationsAdapter,
} from "../integrations/adapter.js";
import { log } from "../telemetry/log.js";
import {
  cloudRequest,
  cloudUrl,
  detailOf,
  isOk,
  type CloudResponse,
  type CloudBearer,
} from "./http.js";

const RecordSchema = z.object({
  id: z.string().min(1),
  name: z.string().min(1),
  // A removed provider's record still parses: grad answers it as failing.
  provider: z
    .string()
    .refine(
      (p): p is StoredIntegrationProvider =>
        (INTEGRATION_PROVIDERS as readonly string[]).includes(p) ||
        isRemovedProvider(p),
    ),
  host: z.string().min(1),
  status: z.enum(["pending", "active", "failing"]),
  last_error: z.string().nullable(),
  last_checked_at: z.string().nullable(),
  created_at: z.string(),
  updated_at: z.string(),
  /** Opaque; changes whenever the host or credentials do. */
  version: z.string().min(1),
});

const PageSchema = z.object({
  data: z.array(RecordSchema),
  next_cursor: z.string().nullable(),
});

const ResolvedSchema = RecordSchema.extend({
  credentials: z.partialRecord(z.enum(CREDENTIAL_FIELDS), z.string()),
});

/** 503: the main API is down; callers treat it as transient. */
export const integrationsUnavailable = (why: string): ApiError =>
  new ApiError(
    503,
    "integrations_unavailable",
    "Integrations unavailable",
    `Gradiated Cloud integrations are unavailable (${why}); retry shortly.`,
  );

/**
 * Any other answer from the main API is its fault, never the caller's: a 401
 * or 403 (an expired or mis-scoped service token), a 429, a 4xx it should not
 * send, or a body that doesn't parse. All of them are transient for grad, so
 * a misconfigured token never counts toward a source's failure pause; they
 * are logged so the misconfiguration is visible.
 */
const upstreamError = (what: string, res: CloudResponse): ApiError => {
  if (res.status < 500) {
    log("warn", "cloud integrations: unexpected status", {
      what,
      status: res.status,
    });
  }
  return integrationsUnavailable(
    `${what} returned HTTP ${res.status}${detailOf(res)}`,
  );
};

/**
 * 409: the host or credentials changed since the record the update was
 * based on; nothing was written. Re-read and retry.
 */
export const integrationChanged = (): ApiError =>
  conflict(
    "integration_changed",
    "The integration changed (its host or credentials) while this request ran; nothing was written. Retry.",
  );

const unexpectedBody = (what: string): ApiError => {
  log("warn", "cloud integrations: unexpected body", { what });
  return integrationsUnavailable(`${what} returned an unexpected body`);
};

/**
 * Gradiated Cloud: integrations live in the main API's database, next to the
 * workspace (encrypted with its KMS key). grad calls its internal routes with
 * the service token and keeps no credentials; `resolve` is called for each
 * use and the result is never stored.
 *
 *   GET    {base}/api/internal/v1/training/workspaces/{ws}/integrations?provider=&name=&cursor=&limit=
 *   GET    …/integrations/{id}
 *   POST   …/integrations                {name, provider, host, credentials}
 *          (a complete credential set; the main API assigns the id, a UUID)
 *   PATCH  …/integrations/{id}           {version, host?, credentials?, status?, last_error?, last_checked_at?}
 *          (version: the record's the change is based on; 409 integration_changed when the
 *          host or credentials changed since. A host change carries credentials; an ok or
 *          failing status carries last_checked_at, and an older result is ignored.)
 *   DELETE …/integrations/{id}
 *   POST   …/integrations/{id}/resolve   {use} -> the record plus `credentials`
 */
export const createCloudIntegrations = (options: {
  internalApiBaseUrl: string;
  serviceToken: CloudBearer;
  timeoutMs?: number;
  fetchImpl?: typeof fetch;
}): IntegrationsAdapter => {
  const base = `${cloudUrl("CLOUD_INTERNAL_API_URL", options.internalApiBaseUrl)}/api/internal/v1/training/workspaces`;
  const fetchFn = options.fetchImpl ?? globalThis.fetch;

  const call = async (
    method: "GET" | "POST" | "PATCH" | "DELETE",
    workspaceId: string,
    path: string,
    body?: unknown,
  ): Promise<CloudResponse> => {
    const url = `${base}/${encodeURIComponent(workspaceId)}/integrations${path}`;
    try {
      return await cloudRequest(fetchFn, url, {
        method,
        token: options.serviceToken,
        body,
        timeoutMs: options.timeoutMs ?? 10_000,
      });
    } catch (error) {
      log("warn", "cloud integrations request failed", {
        workspace_id: workspaceId,
        method,
        error,
      });
      throw integrationsUnavailable("the main API is unreachable");
    }
  };

  const record = (
    workspaceId: string,
    what: string,
    res: CloudResponse,
  ): IntegrationRecord => {
    const parsed = RecordSchema.safeParse(res.json);
    if (!parsed.success) throw unexpectedBody(what);

    return { ...parsed.data, workspace_id: workspaceId };
  };

  /** A record, or null on 404. */
  const maybe = (
    workspaceId: string,
    what: string,
    res: CloudResponse,
  ): IntegrationRecord | null => {
    if (res.status === 404) return null;
    if (!isOk(res.status)) throw upstreamError(what, res);

    return record(workspaceId, what, res);
  };

  const id = (value: string) => `/${encodeURIComponent(value)}`;

  const list = async (
    workspaceId: string,
    query: Record<string, string | number | undefined>,
  ) => {
    const qs = new URLSearchParams();
    for (const [key, value] of Object.entries(query)) {
      if (value !== undefined) qs.set(key, String(value));
    }
    const res = await call("GET", workspaceId, `?${qs.toString()}`);
    if (!isOk(res.status)) throw upstreamError("integrations list", res);
    const page = PageSchema.safeParse(res.json);
    if (!page.success) {
      throw unexpectedBody("integrations list");
    }

    return {
      data: page.data.data.map((r) => ({ ...r, workspace_id: workspaceId })),
      next_cursor: page.data.next_cursor,
    };
  };

  const patchBody = (patch: IntegrationPatch) => ({
    version: patch.version,
    ...(patch.host !== undefined ? { host: patch.host } : {}),
    ...(patch.credentials !== undefined
      ? { credentials: patch.credentials }
      : {}),
    ...(patch.status !== undefined ? { status: patch.status } : {}),
    ...(patch.lastError !== undefined ? { last_error: patch.lastError } : {}),
    ...(patch.lastCheckedAt !== undefined
      ? { last_checked_at: patch.lastCheckedAt }
      : {}),
  });

  return {
    list: (workspaceId, filter, page) =>
      list(workspaceId, {
        provider: filter.provider,
        cursor: page.cursor ?? undefined,
        limit: page.limit,
      }),

    get: async (workspaceId, integrationId) =>
      maybe(
        workspaceId,
        "integration get",
        await call("GET", workspaceId, id(integrationId)),
      ),

    getByName: async (workspaceId, name) =>
      (await list(workspaceId, { name, limit: 1 })).data.find(
        (r) => r.name === name,
      ) ?? null,

    create: async (workspaceId, input) => {
      const res = await call("POST", workspaceId, "", {
        name: input.name,
        provider: input.provider,
        host: input.host,
        credentials: input.credentials,
      });
      if (res.status === 409) {
        throw conflict(
          "integration_exists",
          `An integration named '${input.name}' already exists in this workspace.`,
        );
      }
      if (!isOk(res.status)) throw upstreamError("integration create", res);

      return record(workspaceId, "integration create", res);
    },

    update: async (workspaceId, integrationId, patch) => {
      if (patch.version === undefined) {
        // A programming error, not the main API's: every Cloud read has one.
        throw new Error("Cloud integration updates need the record's version.");
      }
      const res = await call(
        "PATCH",
        workspaceId,
        id(integrationId),
        patchBody(patch),
      );
      if (res.status === 409) throw integrationChanged();

      return maybe(workspaceId, "integration update", res);
    },

    delete: async (workspaceId, integrationId) => {
      const res = await call("DELETE", workspaceId, id(integrationId));
      if (res.status === 404) return false;
      if (!isOk(res.status)) throw upstreamError("integration delete", res);

      return true;
    },

    resolve: async (workspaceId, integrationId, use) => {
      const res = await call(
        "POST",
        workspaceId,
        `${id(integrationId)}/resolve`,
        { use },
      );
      if (res.status === 404) return null;
      if (!isOk(res.status)) throw upstreamError("integration resolve", res);
      const parsed = ResolvedSchema.safeParse(res.json);
      if (!parsed.success) {
        throw unexpectedBody("integration resolve");
      }
      const { credentials, ...rest } = parsed.data;

      return {
        record: { ...rest, workspace_id: workspaceId },
        credentials: credentials as Credentials,
      };
    },
  };
};

/**
 * Cloud mode without the main API's address or token: every call is 503
 * integrations_unavailable (grad's own table is never used on Cloud).
 */
export const createUnconfiguredCloudIntegrations = (): IntegrationsAdapter => {
  const fail = (): never => {
    throw integrationsUnavailable(
      "CLOUD_INTERNAL_API_URL and CLOUD_SERVICE_TOKEN are not set",
    );
  };

  return {
    list: async () => fail(),
    get: async () => fail(),
    getByName: async () => fail(),
    create: async () => fail(),
    update: async () => fail(),
    delete: async () => fail(),
    resolve: async () => fail(),
  };
};
