import type {
  Credentials,
  IntegrationProvider,
  IntegrationStatus,
  StoredIntegrationProvider,
} from "../contracts.js";
import { newId } from "../ids.js";
import type { SecretService } from "../services/secrets.js";
import type {
  IntegrationRepository,
  IntegrationRow,
  Page,
  PageRequest,
  Store,
} from "../store/types.js";
import { log } from "../telemetry/log.js";
import { credentialsOf, supportedProvider, wireValue } from "./providers.js";

/** An integration as its store keeps it (never with credentials). */
export interface IntegrationRecord {
  id: string;
  workspace_id: string;
  name: string;
  provider: StoredIntegrationProvider;
  host: string;
  status: IntegrationStatus;
  last_error: string | null;
  last_checked_at: string | null;
  created_at: string;
  updated_at: string;
  /**
   * Cloud: the main API's opaque version of the record, which changes with
   * its host or credentials. Unset in grad's own store.
   */
  version?: string | undefined;
}

export interface IntegrationPatch {
  /**
   * The version of the record the change is based on (from the get or
   * resolve it was read from). Cloud requires it: when the host or
   * credentials changed since, the update fails with 409
   * integration_changed and writes nothing.
   */
  version?: string | undefined;
  host?: string;
  /** The full set (replaces the stored one); {} clears them. */
  credentials?: Credentials;
  status?: IntegrationStatus;
  lastError?: string | null;
  lastCheckedAt?: string | null;
}

/**
 * Where integrations live: grad's own database (self-hosted), or the
 * Gradiated main API (Cloud, cloud/integrations.ts). Credentials are read
 * only through `resolve`, for one use, and never cached.
 */
export interface IntegrationsAdapter {
  list(
    workspaceId: string,
    filter: { provider?: IntegrationProvider | undefined },
    page: PageRequest,
  ): Promise<Page<IntegrationRecord>>;
  get(workspaceId: string, id: string): Promise<IntegrationRecord | null>;
  getByName(
    workspaceId: string,
    name: string,
  ): Promise<IntegrationRecord | null>;
  /** 409 integration_exists when the name is taken. */
  create(
    workspaceId: string,
    input: {
      name: string;
      provider: IntegrationProvider;
      host: string;
      credentials: Credentials;
    },
  ): Promise<IntegrationRecord>;
  /** 409 integration_changed (Cloud) when `patch.version` is stale. */
  update(
    workspaceId: string,
    id: string,
    patch: IntegrationPatch,
  ): Promise<IntegrationRecord | null>;
  delete(workspaceId: string, id: string): Promise<boolean>;
  /** The integration and its credentials, for `use`; null once deleted. */
  resolve(
    workspaceId: string,
    id: string,
    use: string,
  ): Promise<{ record: IntegrationRecord; credentials: Credentials } | null>;
}

const toRecord = (row: IntegrationRow): IntegrationRecord => ({
  id: row.id,
  workspace_id: row.workspace_id,
  name: row.name,
  provider: row.provider,
  host: row.host,
  status: row.status,
  last_error: row.last_error,
  last_checked_at: row.last_checked_at,
  created_at: row.created_at,
  updated_at: row.updated_at,
});

/** The secret an integration's credentials are sealed under. */
const secretNameOf = (id: string): string => `integration:${id}`;

/**
 * Self-hosted: integrations in grad_integrations, credentials sealed in
 * grad_secrets (GRAD_SECRETS_KEY or KMS) as the provider's wire value.
 */
export const createLocalIntegrations = (deps: {
  integrations: IntegrationRepository;
  secrets: SecretService;
  transaction: <T>(fn: () => Promise<T>) => Promise<T>;
}): IntegrationsAdapter => {
  const { integrations: repo, secrets } = deps;

  /** Seals `credentials` under the integration's own secret; null when empty. */
  const store = async (
    workspaceId: string,
    id: string,
    provider: IntegrationProvider,
    credentials: Credentials,
  ): Promise<string | null> => {
    const value = wireValue(provider, credentials);
    if (value === null) return null;
    const name = secretNameOf(id);
    // Where it may go is the integration's host, checked at send time.
    await secrets.put(workspaceId, name, value);

    return name;
  };

  /** Drops `secretName` unless another integration (a migrated one) shares it. */
  const release = async (
    workspaceId: string,
    id: string,
    secretName: string | null,
  ) => {
    if (secretName === null) return;
    if ((await repo.sharingSecret(workspaceId, secretName, id)) > 0) return;
    await secrets.delete(workspaceId, secretName);
  };

  return {
    list: async (workspaceId, filter, page) => {
      const result = await repo.list(workspaceId, filter, page);

      return {
        data: result.data.map(toRecord),
        next_cursor: result.next_cursor,
      };
    },

    get: async (workspaceId, id) => {
      const row = await repo.get(workspaceId, id);

      return row ? toRecord(row) : null;
    },

    getByName: async (workspaceId, name) => {
      const row = await repo.getByName(workspaceId, name);

      return row ? toRecord(row) : null;
    },

    create: (workspaceId, input) =>
      deps.transaction(async () => {
        const id = newId("int");
        const secretName = await store(
          workspaceId,
          id,
          input.provider,
          input.credentials,
        );

        return toRecord(
          await repo.create({
            id,
            workspaceId,
            name: input.name,
            provider: input.provider,
            host: input.host,
            secretName,
          }),
        );
      }),

    update: (workspaceId, id, patch) =>
      deps.transaction(async () => {
        const row = await repo.get(workspaceId, id);
        if (!row) return null;
        let secretName: string | null | undefined;
        if (patch.credentials !== undefined) {
          const previous = row.secret_name;
          secretName = await store(
            workspaceId,
            id,
            supportedProvider(row),
            patch.credentials,
          );
          if (previous !== secretName) await release(workspaceId, id, previous);
        }
        const updated = await repo.update(workspaceId, id, {
          ...(patch.host !== undefined ? { host: patch.host } : {}),
          ...(secretName !== undefined ? { secret_name: secretName } : {}),
          ...(patch.status !== undefined ? { status: patch.status } : {}),
          ...(patch.lastError !== undefined
            ? { last_error: patch.lastError }
            : {}),
          ...(patch.lastCheckedAt !== undefined
            ? { last_checked_at: patch.lastCheckedAt }
            : {}),
        });

        return updated ? toRecord(updated) : null;
      }),

    delete: (workspaceId, id) =>
      deps.transaction(async () => {
        const row = await repo.get(workspaceId, id);
        if (!row) return false;
        await repo.delete(workspaceId, id);
        await release(workspaceId, id, row.secret_name);

        return true;
      }),

    resolve: async (workspaceId, id) => {
      const row = await repo.get(workspaceId, id);
      if (!row) return null;
      const value =
        row.secret_name === null
          ? null
          : await secrets.open(workspaceId, row.secret_name);

      return {
        record: toRecord(row),
        credentials: credentialsOf(supportedProvider(row), value),
      };
    },
  };
};

/**
 * Cloud: rows in grad's own integrations table (made by migration 0026 from
 * old workspace secrets) are never used. Logs how many, once at boot: a
 * count only, never names or credentials.
 */
export const reportIgnoredLocalIntegrations = async (
  store: Pick<Store, "integrations">,
): Promise<number> => {
  const count = await store.integrations.countAll();
  if (count > 0) {
    log("warn", `${count} local integrations are ignored in Cloud mode`, {
      count,
    });
  }

  return count;
};
