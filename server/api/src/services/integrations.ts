import type { z } from "@hono/zod-openapi";

import {
  MAX_USED_BY_IDS,
  type CreateIntegrationRequestSchema,
  type Credentials,
  type Integration,
  type IntegrationProvider,
  type IntegrationUsage,
  type UpdateIntegrationRequestSchema,
  isRemovedProvider,
  providerRemovedMessage,
} from "../contracts.js";
import type { AppDependencies } from "../deps.js";
import { ApiError, conflict, invalid, notFound } from "../errors.js";
import type {
  IntegrationRecord,
  IntegrationsAdapter,
} from "../integrations/adapter.js";
import { probeIntegration } from "../integrations/probe.js";
import { assertSafeExternalUrl } from "../secret-hosts.js";
import {
  allowedHostsOf,
  checkCredentials,
  integrationHost,
  supportedProvider,
  wireValue,
} from "../integrations/providers.js";
import type { Page, PageRequest } from "../store/types.js";
import { log } from "../telemetry/log.js";
import { resumeSource } from "./sources.js";

type CreateBody = z.infer<typeof CreateIntegrationRequestSchema>;
type UpdateBody = z.infer<typeof UpdateIntegrationRequestSchema>;

/** Where a credential is about to go, for the host check and the log. */
export interface IntegrationUse {
  /** "langfuse source", "HF import", "wandb logger", ... */
  use: string;
  /** Where it is sent when that isn't the integration's own host (the HF Hub). */
  url?: string;
}

/** An integration a request names, or the default for its provider. */
export interface IntegrationRef {
  id: string;
  name: string;
}

export interface IntegrationService {
  create(workspaceId: string, body: CreateBody): Promise<Integration>;
  list(
    workspaceId: string,
    filter: { provider?: IntegrationProvider | undefined },
    page: PageRequest,
  ): Promise<Page<Integration>>;
  get(workspaceId: string, name: string): Promise<Integration>;
  /** Rotates credentials or changes the host; resumes the paused sources that use it. */
  update(
    workspaceId: string,
    name: string,
    body: UpdateBody,
  ): Promise<Integration>;
  /** 409 integration_in_use (with `used_by`) while anything uses it. */
  delete(workspaceId: string, name: string): Promise<void>;
  /** Probes the provider with the stored credentials and records the status. */
  test(workspaceId: string, name: string): Promise<Integration>;
  /**
   * The integration a source, import or logger uses: `name` (422 unless it
   * exists and is a `provider` integration), else the workspace's only
   * `provider` integration. None: null, or 422 integration_required when
   * `required`. Several: 422 integration_ambiguous listing them.
   */
  pick(
    workspaceId: string,
    provider: IntegrationProvider,
    name: string | undefined,
    options: { required: boolean; use: string },
  ): Promise<IntegrationRef | null>;
  /** By name, whatever its provider (a source naming only an integration). */
  byName(workspaceId: string, name: string): Promise<IntegrationRecord>;
  /**
   * The integration's record and the provider's wire value of its
   * credentials (null without any), checked against its allowed hosts.
   * Null when it was deleted. The only path to plaintext credentials.
   */
  credentials(
    workspaceId: string,
    id: string,
    to: IntegrationUse,
  ): Promise<{ record: IntegrationRecord; value: string | null } | null>;
  usage(workspaceId: string, id: string): Promise<IntegrationUsage>;
  /** Credentials changed (here or in the Cloud console): resume its paused sources. */
  rotated(workspaceId: string, id: string): Promise<string[]>;
}

/** Connection tests re-probed after the integration changed under them. */
const TEST_ATTEMPTS = 3;

const isChanged = (error: unknown): boolean =>
  error instanceof ApiError && error.code === "integration_changed";

/** How many `-N` suffixes a generated name tries. */
const MAX_NAME_TRIES = 50;

export const createIntegrationService = (
  deps: AppDependencies,
  collaborators: { adapter: IntegrationsAdapter },
  options: { fetchImpl?: typeof fetch } = {},
): IntegrationService => {
  const { store, clock } = deps;
  const { adapter } = collaborators;
  const urlOptions = { blockPrivate: deps.settings.blockPrivateUrls };

  const usage = (workspaceId: string, id: string) =>
    store.integrations.usage(workspaceId, id, MAX_USED_BY_IDS);

  const toPublic = async (record: IntegrationRecord): Promise<Integration> => ({
    id: record.id,
    workspace_id: record.workspace_id,
    name: record.name,
    // A removed provider's integration (self-hosted rows from before) still
    // reads back, failing, so it can be found and removed.
    provider: record.provider as Integration["provider"],
    host: record.host,
    ...(isRemovedProvider(record.provider)
      ? {
          status: "failing" as const,
          last_error: `${providerRemovedMessage(record.provider)} Remove this integration with 'grad integrations rm ${record.name}'.`,
        }
      : { status: record.status, last_error: record.last_error }),
    last_checked_at: record.last_checked_at,
    used_by: await usage(record.workspace_id, record.id),
    created_at: record.created_at,
    updated_at: record.updated_at,
  });

  const load = async (workspaceId: string, name: string) => {
    const record = await adapter.getByName(workspaceId, name);
    if (!record) throw notFound("integration", name);

    return record;
  };

  /**
   * 422 integration_host_not_allowed unless `url` is safe and its host is the
   * integration's. Checked at send time against the host alone, never against
   * a stored allow-list: on Cloud the main API supplies the record, and grad
   * still applies its own URL policy (private addresses on Cloud) to it.
   */
  const assertHost = (record: IntegrationRecord, to: IntegrationUse) => {
    const url = to.url ?? record.host;
    assertSafeExternalUrl(
      url,
      "integration_host_not_allowed",
      `Integration '${record.name}' (${to.use})`,
      urlOptions,
    );
    let host: string | null = null;
    let allowed: string[] = [];
    try {
      host = new URL(url).host.toLowerCase();
      allowed = allowedHostsOf(record.host);
    } catch {
      host = null;
    }
    if (host !== null && allowed.includes(host)) return;
    throw invalid(
      "integration_host_not_allowed",
      `Integration '${record.name}' may only be used with ${record.host}, not ${host ?? url} (${to.use}).`,
    );
  };

  const resumeSources = async (workspaceId: string, id: string) => {
    const resumed: string[] = [];
    for (const sourceId of await store.sources.usingIntegration(
      workspaceId,
      id,
    )) {
      await store.transaction(async () => {
        const locked = await store.sources.lock(workspaceId, sourceId);
        if (locked?.status === "paused") {
          await resumeSource(store, clock.now(), locked);
          resumed.push(sourceId);
        }
      });
    }

    return resumed;
  };

  /** The first free name: `provider`, then `provider-2`, `provider-3`, ... */
  const freeName = async (workspaceId: string, base: string, from: number) => {
    for (let n = from; n < from + MAX_NAME_TRIES; n += 1) {
      const name = n === 1 ? base : `${base}-${n}`;
      if (!(await adapter.getByName(workspaceId, name))) return { name, n };
    }
    throw conflict(
      "integration_exists",
      `Too many '${base}' integrations; pass a name.`,
    );
  };

  const isNameTaken = (error: unknown) =>
    error instanceof ApiError && error.code === "integration_exists";

  return {
    create: async (workspaceId, body) => {
      const host = integrationHost(body.provider, body.host, urlOptions);
      const credentials = checkCredentials(
        body.provider,
        body.credentials ?? {},
      );
      const input = {
        provider: body.provider,
        host,
        credentials,
      };
      if (body.name !== undefined) {
        return toPublic(
          await adapter.create(workspaceId, { ...input, name: body.name }),
        );
      }
      // A generated name races other creates: take the next one on a clash.
      let from = 1;
      for (;;) {
        const { name, n } = await freeName(workspaceId, body.provider, from);
        try {
          return await toPublic(
            await adapter.create(workspaceId, { ...input, name }),
          );
        } catch (error) {
          if (!isNameTaken(error) || n - 1 >= MAX_NAME_TRIES) throw error;
          from = n + 1;
        }
      }
    },

    list: async (workspaceId, filter, page) => {
      const result = await adapter.list(workspaceId, filter, page);

      return {
        data: await Promise.all(result.data.map(toPublic)),
        next_cursor: result.next_cursor,
      };
    },

    get: async (workspaceId, name) => toPublic(await load(workspaceId, name)),

    update: async (workspaceId, name, body) => {
      const record = await load(workspaceId, name);
      const provider = supportedProvider(record);
      const host =
        body.host === undefined
          ? record.host
          : integrationHost(provider, body.host, urlOptions);
      const hostChanged = host !== record.host;
      const given = checkCredentials(provider, body.credentials ?? {}, true);
      const rotating = body.credentials !== undefined;

      let credentials: Credentials | undefined;
      // The version the change is based on: Cloud refuses it (409
      // integration_changed) if the host or credentials moved on since.
      let version = record.version;
      if (rotating || hostChanged) {
        const resolved = await adapter.resolve(
          workspaceId,
          record.id,
          "integration update",
        );
        if (!resolved) throw notFound("integration", name);
        const current = resolved.credentials;
        version = resolved.record.version;
        if (hostChanged && !rotating && wireValue(provider, current)) {
          throw invalid(
            "integration_credentials_required",
            `Moving integration '${name}' to another host needs its credentials again, in the same request, so they are never sent to a host they weren't given for.`,
          );
        }
        // A new host gets only what this request sent; the same host keeps
        // the fields it left out.
        credentials = checkCredentials(
          provider,
          hostChanged ? given : { ...current, ...given },
        );
      }

      const updated = await adapter.update(workspaceId, record.id, {
        version,
        ...(hostChanged ? { host } : {}),
        ...(credentials !== undefined ? { credentials } : {}),
        status: "pending",
        lastError: null,
      });
      if (!updated) throw notFound("integration", name);
      // New credentials or a new host can fix a paused source either way.
      if (rotating || hostChanged) await resumeSources(workspaceId, record.id);

      return toPublic(updated);
    },

    delete: async (workspaceId, name) => {
      const record = await load(workspaceId, name);
      const usedBy = await usage(workspaceId, record.id);
      if (usedBy.count > 0) {
        const parts = [
          usedBy.sources.length > 0
            ? `sources ${usedBy.sources.map((s) => `${s.id} (dataset ${s.dataset})`).join(", ")}`
            : null,
          usedBy.imports.length > 0
            ? `imports ${usedBy.imports.map((i) => i.id).join(", ")}`
            : null,
          usedBy.runs.length > 0
            ? `runs ${usedBy.runs.map((r) => r.name).join(", ")}`
            : null,
        ].filter((p): p is string => p !== null);
        throw new ApiError(
          409,
          "integration_in_use",
          "Conflict",
          `Integration '${name}' is used by ${parts.join("; ")}; remove those first (or wait for the imports and runs to finish).`,
          undefined,
          { used_by: usedBy },
        );
      }
      if (!(await adapter.delete(workspaceId, record.id))) {
        throw notFound("integration", name);
      }
    },

    test: async (workspaceId, name) => {
      const record = await load(workspaceId, name);
      const provider = supportedProvider(record);
      // The result is written against the version whose credentials were
      // probed. If they changed meanwhile (409 integration_changed), it says
      // nothing about the new ones: probe again, a few times.
      for (let attempt = 1; ; attempt += 1) {
        const resolved = await adapter.resolve(
          workspaceId,
          record.id,
          "connection test",
        );
        if (!resolved) throw notFound("integration", name);
        assertHost(resolved.record, { use: "connection test" });
        const result = await probeIntegration(
          provider,
          resolved.record.host,
          resolved.credentials,
          {
            ...urlOptions,
            ...(options.fetchImpl ? { fetchImpl: options.fetchImpl } : {}),
          },
        );
        try {
          const updated = await adapter.update(workspaceId, record.id, {
            version: resolved.record.version,
            status: result.ok ? "active" : "failing",
            lastError: result.error,
            lastCheckedAt: clock.now().toISOString(),
          });
          if (!updated) throw notFound("integration", name);

          return await toPublic(updated);
        } catch (error) {
          if (!isChanged(error) || attempt >= TEST_ATTEMPTS) throw error;
        }
      }
    },

    pick: async (workspaceId, provider, name, { required, use }) => {
      if (name !== undefined) {
        const record = await adapter.getByName(workspaceId, name);
        if (!record) {
          throw invalid(
            "integration_not_found",
            `No integration named '${name}' in this workspace. Connect one with 'grad integrations add ${provider} --name ${name}'.`,
          );
        }
        if (record.provider !== provider) {
          throw invalid(
            "integration_provider_mismatch",
            `Integration '${name}' is a ${record.provider} integration; the ${use} needs a ${provider} one.`,
          );
        }

        return { id: record.id, name: record.name };
      }
      const found = await adapter.list(
        workspaceId,
        { provider },
        { limit: MAX_USED_BY_IDS },
      );
      const [only, ...more] = found.data;
      if (only && more.length === 0) return { id: only.id, name: only.name };
      if (only) {
        const names = found.data.map((r) => r.name);
        throw new ApiError(
          422,
          "integration_ambiguous",
          "Validation failed",
          `The workspace has several ${provider} integrations (${names.join(", ")}); pass integration to choose one for the ${use}.`,
          undefined,
          { integrations: names },
        );
      }
      if (!required) return null;
      throw invalid(
        "integration_required",
        `The ${use} needs a ${provider} integration, and the workspace has none. Connect one first: 'grad integrations add ${provider}'.`,
      );
    },

    byName: async (workspaceId, name) => {
      const record = await adapter.getByName(workspaceId, name);
      if (!record) {
        throw invalid(
          "integration_not_found",
          `No integration named '${name}' in this workspace ('grad integrations list' shows them).`,
        );
      }

      return record;
    },

    credentials: async (workspaceId, id, to) => {
      const resolved = await adapter.resolve(workspaceId, id, to.use);
      if (!resolved) return null;
      const provider = supportedProvider(resolved.record);
      assertHost(resolved.record, to);
      log("info", "integration credentials resolved", {
        workspace_id: workspaceId,
        integration_id: id,
        use: to.use,
      });

      return {
        record: resolved.record,
        value: wireValue(provider, resolved.credentials),
      };
    },

    usage,

    rotated: (workspaceId, id) => resumeSources(workspaceId, id),
  };
};
