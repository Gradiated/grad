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
import type { AuthView, AuthViewRow } from "./auth-view.js";
import {
  authUnavailable,
  looksLikeJwt,
  type JwtClaims,
  type JwtVerifier,
} from "./jwt.js";
import {
  authenticateWorkerFirst,
  type WorkerAuthenticator,
} from "../worker-auth/principal.js";
import { cloudPrincipal, isCloudRole } from "./roles.js";

const WORKSPACE_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;

interface CloudAuthOptions {
  view: AuthView;
  jwt: JwtVerifier;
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

/** A console JWT's principal: a member of `ws` with `role`; service tokens are internal only. */
const principalOfClaims = (claims: JwtClaims): AuthPrincipal | null => {
  const ws = claims.ws;
  if (
    typeof ws !== "string" ||
    !WORKSPACE_ID_RE.test(ws) ||
    typeof claims.org !== "string" ||
    !isCloudRole(claims.role) ||
    !claims.sub.startsWith("user:")
  ) {
    return null;
  }
  const scopes = Array.isArray(claims.scopes)
    ? claims.scopes.filter((s): s is string => typeof s === "string")
    : null;

  return cloudPrincipal({
    workspaceId: ws,
    authKind: "session",
    actor: claims.sub,
    role: claims.role,
    scopes,
  });
};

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
 * Gradiated Cloud auth. A JWT is verified locally (JWKS); any other token is
 * a `grad_` key, looked up by SHA-256 in the product's read-only
 * `auth_principals_v1` view and cached in-process (5 s either way, bounded
 * LRU; no revocation push). With the database unreachable (a failover, say),
 * a key's last answer stands in for up to 5 min (never past the key's own
 * expiry); a key without one gets 503 auth_unavailable: auth fails closed.
 */
export const createCloudAuth = (options: CloudAuthOptions): AuthAdapter => {
  const { clock, view, jwt } = options;
  const positiveTtlMs = options.cache?.positiveTtlMs ?? 5_000;
  const negativeTtlMs = options.cache?.negativeTtlMs ?? 5_000;
  const staleTtlMs = options.cache?.staleTtlMs ?? 300_000;
  const maxEntries = options.cache?.maxEntries ?? 10_000;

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

      const viaJwt = async () => {
        const claims = await jwt.verify(token);
        return claims ? principalOfClaims(claims) : null;
      };
      // A Cloud JWT never goes to the worker authenticators (a Kubernetes
      // TokenReview per console request): its issuer says whose it is.
      if (looksLikeJwt(token) && jwt.issuedHere(token)) return viaJwt();

      return authenticateWorkerFirst(options.workers, token, () =>
        looksLikeJwt(token) ? viaJwt() : apiKey(token),
      );
    },
  };
};
