import pg from "pg";

import { postgresConnection } from "../store/postgres/tls.js";

/** One usable principal from the product's key lookup. */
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

/** One membership from the product's membership lookup. */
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
 * The product grants grad_auth_reader EXECUTE on two point lookups.
 * Keep the pool small (CONNECTION LIMIT 10 across replicas) and check
 * expiry against the app clock in the caller.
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
           FROM public.grad_lookup_key_v1($1::bytea) LIMIT 1`,
        [digest],
      );

      return rows[0] ?? null;
    },
    member: async (userId, workspaceId) => {
      const { rows } = await pool.query<AuthMemberRow>(
        `SELECT user_id::text, workspace_id::text, organization_id::text,
                organization_slug, workspace_name, role, status
           FROM public.grad_lookup_member_v1($1::uuid, $2::uuid) LIMIT 1`,
        [userId, workspaceId],
      );

      return rows[0] ?? null;
    },
    close: () => pool.end(),
  };
};

// Exercise the actual projections and grants before a new replica accepts
// traffic. Non-null arguments make PostgreSQL execute both STRICT functions.
export const assertCloudAuthReady = async (connectionString: string) => {
  const view = createAuthView(connectionString);
  let name = "public.grad_lookup_key_v1(bytea)";
  try {
    await view.find(Buffer.alloc(32));
    name = "public.grad_lookup_member_v1(uuid, uuid)";
    await view.member(
      "00000000-0000-4000-8000-000000000001",
      "00000000-0000-4000-8000-000000000002",
    );
  } catch (error) {
    const code = error instanceof pg.DatabaseError ? error.code : undefined;
    const reason =
      code === "42883"
        ? "function missing"
        : code === "42501"
          ? "permission denied, verify schema USAGE and function EXECUTE"
          : "lookup failed";
    throw new Error(`Cloud auth startup check failed for ${name}: ${reason}`);
  } finally {
    await view.close();
  }
};
