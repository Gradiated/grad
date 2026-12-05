import pg from "pg";

import { postgresConnection } from "../store/postgres/tls.js";

/** One usable principal from the product's `auth_principals_v1` view. */
export interface AuthViewRow {
  api_key_id: string;
  org_id: string;
  org_slug: string;
  workspace_id: string;
  user_id: string;
  /** `key:<api_key_id>`. */
  actor: string;
  role: string;
  /** `active`, or `suspended` (organization suspended, workspace archived, creator inactive). */
  status: string;
  /** NULL or empty: the role's full rights. */
  scopes: string[] | null;
  expires_at: Date | null;
}

/** One membership from the product's `auth_members_v1` view. */
export interface AuthMemberRow {
  user_id: string;
  workspace_id: string;
  organization_id: string;
  organization_slug: string;
  workspace_name: string | null;
  /** `admin` or `member`. */
  role: string;
  /** `active` while the membership and organization are active and the workspace is not archived; else `suspended`. */
  status: string;
}

export interface AuthView {
  /** The principal whose key has SHA-256 `digest`, or null. Throws when the database is unreachable. */
  find(digest: Buffer): Promise<AuthViewRow | null>;
  /** The user's membership of the workspace, or null (not a member). Throws when the database is unreachable. */
  member(userId: string, workspaceId: string): Promise<AuthMemberRow | null>;
  close(): Promise<void>;
}

/**
 * Reads `auth_principals_v1` (API keys) and `auth_members_v1` (the
 * memberships behind access tokens) over its own small, read-only pool (role
 * `grad_auth_reader`, CONNECTION LIMIT 10 across replicas). The view returns
 * only usable rows, so no business rules live here; expiry is checked by the
 * caller against the app clock.
 */
export const createAuthView = (connectionString: string): AuthView => {
  const pool = new pg.Pool({
    ...postgresConnection(connectionString),
    max: 4,
    connectionTimeoutMillis: 2_000,
    idleTimeoutMillis: 30_000,
    keepAlive: true,
    // Not `options`: the URL may carry its own (a search_path, say).
    statement_timeout: 2_000,
    query_timeout: 3_000,
  });
  // An idle client's error must not crash the process; the next query fails.
  pool.on("error", () => undefined);

  return {
    find: async (digest) => {
      const { rows } = await pool.query<AuthViewRow>(
        `SELECT api_key_id::text, org_id::text, org_slug, workspace_id::text,
                user_id::text, actor, role, status, scopes, expires_at
           FROM auth_principals_v1 WHERE key_hash = $1 LIMIT 1`,
        [digest],
      );

      return rows[0] ?? null;
    },
    member: async (userId, workspaceId) => {
      const { rows } = await pool.query<AuthMemberRow>(
        `SELECT user_id::text, workspace_id::text, organization_id::text,
                organization_slug, workspace_name, role, status
           FROM auth_members_v1
          WHERE user_id = $1::uuid AND workspace_id = $2::uuid LIMIT 1`,
        [userId, workspaceId],
      );

      return rows[0] ?? null;
    },
    close: () => pool.end(),
  };
};
