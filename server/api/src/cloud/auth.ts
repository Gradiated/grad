import { createHash } from "node:crypto";
import { z } from "zod";

import type { AuthAdapter, AuthPrincipal } from "../adapters.js";
import {
  MemoryCacheBackend,
  ReadThroughCache,
  type CacheBackend,
} from "../cache/index.js";
import type { Clock } from "../clock.js";
import { ApiError } from "../errors.js";
import { log } from "../telemetry/log.js";
import { metrics } from "../telemetry/metrics.js";
import type { AuthMemberRow, AuthView, AuthViewRow } from "./auth-view.js";
import {
  AuthError,
  classifyToken,
  type Principal,
  type Verifier,
} from "@gradiated/auth";
import {
  authUnavailable,
  issuedBy,
  looksLikeJwt,
  type LegacyVerifier,
} from "./jwt.js";
import {
  authenticateWorkerFirst,
  type WorkerAuthenticator,
} from "../worker-auth/principal.js";
import { cloudPrincipal, isCloudRole } from "./roles.js";

const WORKSPACE_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;

/** The longest a membership answer is trusted (docs/AUTH_TOKENS.md §4, step 6). */
export const MEMBERSHIP_CACHE_MAX_MS = 15_000;

interface CloudAuthOptions {
  view: AuthView;
  /** Access tokens for grad (`grada_`, the training audience), from @gradiated/auth. */
  verifier: Verifier;
  /** The tokens' issuer: a bare JWT it signed never goes to the worker lookup. */
  issuer: string;
  /**
   * Today's bare user training JWTs (`sub` user:<id>, `ws`, `org`, `role`),
   * accepted during the cut-over (docs/AUTH_TOKENS.md §7 step 1) and refused
   * once step 1b sets GRAD_CLOUD_LEGACY_USER_JWTS=false; null refuses them.
   */
  legacyUserJwt?: LegacyVerifier | null;
  /**
   * The OAuth clients whose user tokens grad accepts (`client_id`; default
   * grad-cli and the console). A third-party app's token is refused even
   * with the `training` scope. The MCP service has a separate delegated capability.
   */
  userClients?: ReadonlySet<string>;
  clock: Clock;
  /** Worker credentials are grad-local (static, Kubernetes, lease) and never touch the view. */
  workers: WorkerAuthenticator;
  cache?: {
    backend?: CacheBackend | undefined;
    positiveTtlMs?: number;
    negativeTtlMs?: number;
    /** With the view unreachable, a key's last answer is reused this long (default 5 min). */
    staleTtlMs?: number;
    maxEntries?: number;
    /** How long a membership answer is reused (default and maximum 15 s). */
    membershipTtlMs?: number;
  };
}

type CloudAuthCached =
  | { kind: "ok"; principal: AuthPrincipal; keyExpiresAtMs: number | null }
  | { kind: "suspended" };

const CachedCloudAuthSchema = z.discriminatedUnion("kind", [
  z.object({
    kind: z.literal("ok"),
    principal: z.object({
      kind: z.literal("workspace"),
      workspaceId: z.string(),
      workspaceName: z.string().nullable().optional(),
      authKind: z.enum(["api_key", "session", "dev", "worker"]).optional(),
      actor: z.string(),
      scopes: z.array(z.string()),
    }),
    keyExpiresAtMs: z.number().nullable(),
  }),
  z.object({ kind: z.literal("suspended") }),
]);

const keySuspended = () =>
  new ApiError(
    403,
    "workspace_suspended",
    "Forbidden",
    "This API key's organization or workspace is suspended, or its creator is no longer an active member.",
  );

/** A user's access token for grad, from its verified principal. */
interface UserClaims {
  userId: string;
  workspaceId: string;
  organizationId: string;
}

/** The first-party clients whose user tokens grad accepts by default. */
export const DEFAULT_USER_CLIENTS: ReadonlySet<string> = new Set([
  "grad-cli",
  "gradiated-console",
]);

// The hosted MCP catalog can read and write training data and runs. It can read
// artifacts. The member's current role still limits each of these scopes.
const MCP_TRAINING_SCOPES = [
  "datasets:read",
  "datasets:write",
  "runs:read",
  "runs:write",
  "artifacts:read",
];

interface TrainingUser extends UserClaims {
  scopes: readonly string[] | null;
}

const userClaimsOf = (
  principal: Principal,
  clients: ReadonlySet<string>,
): TrainingUser | null => {
  if (principal.kind !== "user" || !principal.ws || !principal.org) return null;

  const direct =
    clients.has(principal.clientId) &&
    principal.act === null &&
    principal.scopes.includes("training");
  const mcp =
    principal.clientId === "service:mcp" &&
    principal.act?.sub === "service:mcp" &&
    principal.scopes.length === 1 &&
    principal.scopes[0] === "training:mcp";
  if (!direct && !mcp) return null;

  return {
    userId: principal.sub.toLowerCase(),
    workspaceId: principal.ws.toLowerCase(),
    organizationId: principal.org.toLowerCase(),
    scopes: mcp ? MCP_TRAINING_SCOPES : null,
  };
};

/** A legacy training JWT's principal, as grad read them before access tokens: the role it carries. */
const legacyUserPrincipal = (
  claims: Record<string, unknown>,
): AuthPrincipal | null => {
  const { sub, ws, org, role, scopes } = claims;
  if (
    typeof sub !== "string" ||
    !sub.startsWith("user:") ||
    typeof ws !== "string" ||
    !WORKSPACE_ID_RE.test(ws) ||
    typeof org !== "string" ||
    !isCloudRole(role)
  ) {
    return null;
  }

  return cloudPrincipal({
    workspaceId: ws,
    authKind: "session",
    actor: sub,
    role,
    scopes: Array.isArray(scopes)
      ? scopes.filter((s): s is string => typeof s === "string")
      : null,
  });
};

export const refreshTokenAsBearer = () =>
  new ApiError(
    401,
    "invalid_token",
    "Authentication required",
    "Refresh tokens are not bearer credentials: send the gradr_ token only to the token endpoint, and its grada_ access token as the bearer.",
  );

type MemberCached =
  | {
      kind: "ok";
      role: string;
      organizationId: string;
      workspaceName: string | null;
    }
  | { kind: "suspended" };

const CachedMemberSchema = z.discriminatedUnion("kind", [
  z.object({
    kind: z.literal("ok"),
    role: z.string(),
    organizationId: z.string(),
    workspaceName: z.string().nullable(),
  }),
  z.object({ kind: z.literal("suspended") }),
]);

const memberSuspended = () =>
  new ApiError(
    403,
    "workspace_suspended",
    "Forbidden",
    "This workspace is archived, its organization is suspended, or your membership is not active.",
  );

const isUnavailable = (error: unknown): boolean =>
  error instanceof ApiError && error.code === "auth_unavailable";

const principalOfRow = (row: AuthViewRow, now: Date): AuthPrincipal | null => {
  if (row.expires_at && row.expires_at.getTime() <= now.getTime()) return null;
  if (!WORKSPACE_ID_RE.test(row.workspace_id) || !isCloudRole(row.role)) {
    return null;
  }

  return cloudPrincipal({
    workspaceId: row.workspace_id,
    authKind: "api_key",
    actor: row.actor || `key:${row.api_key_id}`,
    role: row.role,
    scopes: row.scopes,
  });
};

/**
 * Gradiated Cloud auth (docs/AUTH_TOKENS.md §4):
 *
 * - `grada_` + a JWT: a user's access token for grad, verified locally
 *   by @gradiated/auth (JWKS, ES256, `typ: at+jwt`, the training audience),
 *   from a first-party user client or delegated to the hosted MCP service.
 *   It carries no role:
 *   the membership is read from the product's `auth_members_v1` view on
 *   every request, cached at most 15 s, so a removed member or demoted
 *   admin loses access within that bound. No stale answer is served: the
 *   view unreachable means 503.
 * - `gradr_`: 401 before any lookup; refresh tokens are not bearers.
 * - A bare JWT this issuer signed (today's console tokens): refused.
 * - Anything else: worker credentials first, then a `grad_` key, looked up
 *   by SHA-256 in `auth_principals_v1` and cached (5 s either way, bounded
 *   LRU; no revocation push). With the database unreachable (a failover,
 *   say), a key's last answer stands in for up to 5 min (never past the
 *   key's own expiry); a key without one gets 503 auth_unavailable.
 */
export const createCloudAuth = (options: CloudAuthOptions): AuthAdapter => {
  const { clock, view, verifier } = options;
  const positiveTtlMs = options.cache?.positiveTtlMs ?? 5_000;
  const negativeTtlMs = options.cache?.negativeTtlMs ?? 5_000;
  const staleTtlMs = options.cache?.staleTtlMs ?? 300_000;
  const maxEntries = options.cache?.maxEntries ?? 10_000;
  const membershipTtlMs = Math.min(
    options.cache?.membershipTtlMs ?? MEMBERSHIP_CACHE_MAX_MS,
    MEMBERSHIP_CACHE_MAX_MS,
  );

  const cache = new ReadThroughCache<CloudAuthCached>({
    namespace: "cloud-auth",
    backend:
      options.cache?.backend ?? new MemoryCacheBackend({ clock, maxEntries }),
    clock,
    ttlMs: positiveTtlMs,
    ttlFor: (entry) => (entry.kind === "ok" ? positiveTtlMs : negativeTtlMs),
    negativeTtlMs,
    staleTtlMs,
    maxStaleEntries: maxEntries,
    serveStaleOnError: isUnavailable,
    expiresAt: (entry) => (entry.kind === "ok" ? entry.keyExpiresAtMs : null),
    validate: (raw) => {
      const parsed = CachedCloudAuthSchema.safeParse(raw);

      return parsed.success ? (parsed.data as CloudAuthCached) : undefined;
    },
    onHit: () => metrics.authCache.inc({ mode: "cloud_key", result: "hit" }),
    onMiss: () => metrics.authCache.inc({ mode: "cloud_key", result: "miss" }),
    onStale: () => metrics.cloudAuthLookups.inc({ result: "stale" }),
  });

  const lookup = async (digest: Buffer): Promise<CloudAuthCached | null> => {
    let row: AuthViewRow | null;
    try {
      row = await view.find(digest);
    } catch (error) {
      metrics.cloudAuthLookups.inc({ result: "error" });
      log("warn", "cloud auth lookup failed", { error });
      throw authUnavailable(
        "Could not check the API key with Gradiated Cloud; retry shortly.",
      );
    }
    if (row && row.status !== "active") {
      metrics.cloudAuthLookups.inc({ result: "inactive" });

      return { kind: "suspended" };
    }
    const principal = row ? principalOfRow(row, clock.now()) : null;
    metrics.cloudAuthLookups.inc({ result: principal ? "found" : "not_found" });
    if (!principal) return null;

    return {
      kind: "ok",
      principal,
      keyExpiresAtMs: row?.expires_at ? row.expires_at.getTime() : null,
    };
  };

  const members = new ReadThroughCache<MemberCached>({
    namespace: "cloud-member",
    backend:
      options.cache?.backend ?? new MemoryCacheBackend({ clock, maxEntries }),
    clock,
    ttlMs: membershipTtlMs,
    negativeTtlMs: membershipTtlMs,
    validate: (raw) => {
      const parsed = CachedMemberSchema.safeParse(raw);

      return parsed.success ? (parsed.data as MemberCached) : undefined;
    },
    onHit: () => metrics.authCache.inc({ mode: "cloud_member", result: "hit" }),
    onMiss: () =>
      metrics.authCache.inc({ mode: "cloud_member", result: "miss" }),
  });

  const memberLookup = async (
    user: UserClaims,
  ): Promise<MemberCached | null> => {
    let row: AuthMemberRow | null;
    try {
      row = await view.member(user.userId, user.workspaceId);
    } catch (error) {
      metrics.cloudAuthLookups.inc({ result: "error" });
      log("warn", "cloud membership lookup failed", { error });
      throw authUnavailable(
        "Could not check your workspace membership with Gradiated Cloud; retry shortly.",
      );
    }
    if (!row) {
      metrics.cloudAuthLookups.inc({ result: "not_found" });

      return null;
    }
    if (row.status !== "active") {
      metrics.cloudAuthLookups.inc({ result: "inactive" });

      return { kind: "suspended" };
    }
    metrics.cloudAuthLookups.inc({ result: "found" });

    return {
      kind: "ok",
      role: row.role,
      organizationId: row.organization_id.toLowerCase(),
      workspaceName: row.workspace_name,
    };
  };

  const accessToken = async (token: string): Promise<AuthPrincipal | null> => {
    let principal: Principal;
    try {
      principal = await verifier.verify(token);
    } catch (error) {
      if (error instanceof AuthError && error.code === "keys_unavailable") {
        throw authUnavailable(
          "Could not fetch the Gradiated Cloud signing keys; retry shortly.",
        );
      }
      if (error instanceof AuthError) return null;
      throw error;
    }
    const user = userClaimsOf(
      principal,
      options.userClients ?? DEFAULT_USER_CLIENTS,
    );
    if (!user) return null;
    const entry = await members.get(`${user.userId}:${user.workspaceId}`, () =>
      memberLookup(user),
    );
    if (!entry) return null;
    if (entry.kind === "suspended") throw memberSuspended();
    if (
      entry.organizationId !== user.organizationId ||
      !isCloudRole(entry.role)
    ) {
      return null;
    }

    return cloudPrincipal({
      workspaceId: user.workspaceId,
      workspaceName: entry.workspaceName,
      authKind: "session",
      actor: `user:${user.userId}`,
      role: entry.role,
      scopes: user.scopes,
    });
  };

  const apiKey = async (token: string): Promise<AuthPrincipal | null> => {
    const digest = createHash("sha256").update(token).digest();
    const key = digest.toString("hex");
    const entry = await cache.get(key, () => lookup(digest));
    if (!entry) return null;
    if (entry.kind === "suspended") throw keySuspended();

    return entry.principal;
  };

  return {
    authenticate: async (bearerToken) => {
      const token = bearerToken?.trim();
      if (!token) return null;
      const kind = classifyToken(token).kind;
      if (kind === "refresh") throw refreshTokenAsBearer();
      if (kind === "invalid") return null;
      // An access token exactly as sent (grad_ keys keep today's trimming).
      if (kind === "access") {
        return token === bearerToken ? accessToken(token) : null;
      }
      // A bare JWT from the product never goes to the worker authenticators
      // (a Kubernetes TokenReview per request): today's training JWTs during
      // the cut-over, refused once they are retired.
      if (looksLikeJwt(token) && issuedBy(token, options.issuer)) {
        const claims = options.legacyUserJwt
          ? await options.legacyUserJwt.verify(token)
          : null;
        return claims ? legacyUserPrincipal(claims) : null;
      }

      return authenticateWorkerFirst(options.workers, token, async () =>
        looksLikeJwt(token) ? null : apiKey(token),
      );
    },
  };
};
