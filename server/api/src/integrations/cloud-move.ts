import { ApiError } from "../errors.js";
import type { SecretService } from "../services/secrets.js";
import type { Store } from "../store/types.js";
import { log } from "../telemetry/log.js";
import type { IntegrationsAdapter } from "./adapter.js";
import { assertSafeExternalUrl } from "../secret-hosts.js";
import {
  allowedHostsOf,
  checkCredentials,
  credentialsOf,
} from "./providers.js";

const BATCH = 100;
/** How many `-N` names a moved integration tries when its name is taken. */
const MAX_RENAMES = 20;

const isTaken = (error: unknown) =>
  error instanceof ApiError && error.code === "integration_exists";

/**
 * Cloud (GRAD_CLOUD_INTEGRATIONS), once at boot: every integration still in
 * grad's database moves to the main API under the same id (so the sources,
 * imports and runs that reference it keep working), and its credentials
 * leave grad's database. Idempotent: an id the main API already has counts
 * as moved. Returns how many moved.
 *
 * The main API takes only complete credential sets and https hosts. An
 * integration without them (a migrated secret holding half a Langfuse key,
 * credentials that went missing, a plain-http self-hosted tool) is reported
 * and stays where it is, not moved: on Cloud its references then resolve to
 * nothing and their sources pause with "integration deleted" until someone
 * connects it again.
 */
export const moveIntegrationsToCloud = async (deps: {
  store: Pick<Store, "integrations" | "transaction">;
  secrets: SecretService;
  cloud: IntegrationsAdapter;
}): Promise<number> => {
  const { store, secrets, cloud } = deps;
  let moved = 0;
  let skipped = 0;
  let after = "";

  for (;;) {
    const rows = await store.integrations.listAll(after, BATCH);
    if (rows.length === 0) break;
    for (const row of rows) {
      const ws = row.workspace_id;
      if (!(await cloud.get(ws, row.id))) {
        const value =
          row.secret_name === null
            ? null
            : await secrets.open(ws, row.secret_name);
        const credentials = credentialsOf(row.provider, value);
        const problem = unmovable(row.provider, row.host, credentials);
        if (problem !== null) {
          log("warn", "integration not moved to Cloud", {
            workspace_id: ws,
            integration_id: row.id,
            name: row.name,
            provider: row.provider,
            reason: problem,
          });
          skipped += 1;
          continue;
        }
        const input = {
          id: row.id,
          provider: row.provider,
          host: row.host,
          allowedHosts: allowedHostsOf(row.host),
          credentials,
        };
        let created = false;
        for (let n = 1; !created && n <= MAX_RENAMES; n += 1) {
          const name = n === 1 ? row.name : `${row.name.slice(0, 60)}-${n}`;
          try {
            await cloud.create(ws, { ...input, name });
            created = true;
            if (n > 1) {
              log("warn", "integration renamed on its move to Cloud", {
                workspace_id: ws,
                integration_id: row.id,
                from: row.name,
                to: name,
              });
            }
          } catch (error) {
            if (!isTaken(error)) throw error;
            // The same id got there first (a retried boot): it is moved.
            if (await cloud.get(ws, row.id)) created = true;
          }
        }
        if (!created) {
          throw new Error(
            `Integration ${row.id} (${row.name}) could not be moved to Cloud: every name is taken.`,
          );
        }
        // The last connection test's result, against the version just made.
        const current = await cloud.get(ws, row.id);
        if (current && row.status !== "untested") {
          await cloud.update(ws, row.id, {
            version: current.version,
            status: row.status,
            lastError: row.last_error,
            lastCheckedAt: row.last_checked_at ?? current.created_at,
          });
        }
      }
      await store.transaction(async () => {
        await store.integrations.delete(ws, row.id);
        if (
          row.secret_name !== null &&
          (await store.integrations.sharingSecret(
            ws,
            row.secret_name,
            row.id,
          )) === 0
        ) {
          await secrets.delete(ws, row.secret_name);
        }
      });
      moved += 1;
    }
    after = rows.at(-1)?.id ?? after;
  }

  if (moved > 0 || skipped > 0) {
    log("info", "integrations moved to Cloud", { moved, not_moved: skipped });
  }

  return moved;
};

/** Why the main API would refuse `credentials` at `host`, or null. */
const unmovable = (
  provider: Parameters<typeof checkCredentials>[0],
  host: string,
  credentials: ReturnType<typeof credentialsOf>,
): string | null => {
  try {
    assertSafeExternalUrl(host, "integration_host_invalid", "Its host", {
      blockPrivate: true,
    });
    checkCredentials(provider, credentials);
  } catch (error) {
    return error instanceof ApiError ? error.detail : String(error);
  }

  return null;
};
