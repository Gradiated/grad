import type { AppDependencies } from "../deps.js";
import { secretsUnavailable, type SecretsCipher } from "../secrets.js";
import { log } from "../telemetry/log.js";

/**
 * Sealed storage for integration credentials (the local integrations
 * adapter is its only user): values are sealed at rest and opened only to
 * hand to a worker. Never logged, never returned by a public endpoint.
 */
export interface SecretService {
  /** True when a key (GRAD_SECRETS_KEY or KMS) is configured. */
  readonly configured: boolean;
  put(workspaceId: string, name: string, value: string): Promise<void>;
  /** The plaintext, or null when no value is stored under `name`. */
  open(workspaceId: string, name: string): Promise<string | null>;
  delete(workspaceId: string, name: string): Promise<void>;
  /**
   * KMS mode: re-seals up to `limit` values sealed under another key (a KMS
   * key rotated out, or a local GRAD_SECRETS_KEY being migrated onto KMS);
   * returns how many. A value that fails is logged and retried next pass.
   */
  reseal(limit?: number): Promise<number>;
}

export const createSecretService = (deps: AppDependencies): SecretService => {
  const { store } = deps;

  // The re-seal pass's position (by secret id); "" starts a new pass.
  let resealCursor = "";

  const cipher = (): SecretsCipher => {
    if (!deps.secrets) throw secretsUnavailable();

    return deps.secrets;
  };

  return {
    configured: deps.secrets !== undefined && deps.secrets !== null,

    put: async (workspaceId, name, value) => {
      await store.secrets.put({
        workspaceId,
        name,
        sealed: await cipher().seal(workspaceId, name, value),
        // Legacy column: integrations bind credentials to their own host.
        allowedHosts: [],
      });
    },

    open: async (workspaceId, name) => {
      const sealed = await store.secrets.getSealed(workspaceId, name);
      if (!sealed) return null;

      return await cipher().open(workspaceId, name, sealed);
    },

    delete: async (workspaceId, name) => {
      await store.secrets.delete(workspaceId, name);
    },

    reseal: async (limit = 100) => {
      const secrets = deps.secrets;
      if (!secrets?.reseals) return 0;
      const batch = await store.secrets.listSealedNotUnder(
        secrets.keyId,
        resealCursor,
        limit,
      );
      resealCursor = batch.length < limit ? "" : (batch.at(-1)?.id ?? "");
      let done = 0;
      for (const { workspaceId, name, sealed } of batch) {
        try {
          const next = await secrets.reseal(workspaceId, name, sealed);
          if (
            await store.secrets.replaceSealed(
              workspaceId,
              name,
              sealed.keyId,
              next,
            )
          ) {
            done += 1;
          }
        } catch (error) {
          log("error", "could not re-seal a workspace secret", {
            workspace_id: workspaceId,
            secret: name,
            key_id: sealed.keyId,
            error,
          });
        }
      }

      return done;
    },
  };
};
