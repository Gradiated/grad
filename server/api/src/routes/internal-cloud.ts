/**
 * Gradiated Cloud's internal route on the internal listener (INTERNAL_PORT):
 * what the product API calls on grad, never on the public port. Callers send
 * a service token signed by the product API (docs/AUTH_TOKENS.md):
 *
 * - `grada_` + a client-credentials access token (`typ: at+jwt`, the
 *   training audience, `sub` = `service:<name>`, no `act`): the path names
 *   the workspace and the route's scope must be in `scope`;
 * - until step 4 retires them, today's bare service JWTs (`aud` training,
 *   `sub` = `service:<name>`, `ws` = the path's workspace, the route's scope
 *   in `scopes`), now ES256 only and at most 10 minutes long.
 *
 *   GET    /internal/v1/workspaces/{ws}/artifacts/{id}               artifacts:read | artifacts:pin
 *          -> {artifact, object, download_url (presigned GET, 15 min), expires_at}
 *   GET    /internal/v1/workspaces/{ws}/integrations/{id}/usage      integrations:usage
 *          -> {used_by} (the main API answers a delete with 409 while count > 0)
 *   POST   /internal/v1/workspaces/{ws}/integrations/{id}/rotated    integrations:rotated
 *          -> {resumed: [source ids]} (credentials changed: paused sources resume)
 */
import { Hono, type Context } from "hono";

import { addSeconds } from "../clock.js";
import { AuthError, parseBearer, type Verifier } from "@gradiated/auth";

import type { LegacyServiceVerifier } from "../cloud/jwt.js";
import type { AppDependencies } from "../deps.js";
import {
  ApiError,
  insufficientScope,
  unauthorized,
  validationFailed,
} from "../errors.js";
import { refreshTokenAsBearer } from "../cloud/auth.js";
import { authUnavailable } from "../cloud/jwt.js";
import { toPublicArtifact } from "../services/artifacts.js";
import type { Services } from "../services/index.js";

const CLOUD_SERVICE_SCOPES = [
  "artifacts:read",
  "artifacts:pin",
  "integrations:usage",
  "integrations:rotated",
] as const;
type ServiceScope = (typeof CLOUD_SERVICE_SCOPES)[number];

const WORKSPACE_RE = /^[A-Za-z0-9_-]{1,64}$/;
const INTEGRATION_ID_RE = /^[A-Za-z0-9_-]{1,64}$/;

const integrationIdOf = (c: Context): string => {
  const id = c.req.param("id") ?? "";
  if (!INTEGRATION_ID_RE.test(id)) throw validationFailed("id: invalid.");

  return id;
};

export interface CloudInternalDeps {
  /** `grada_` access tokens with the training audience (@gradiated/auth). */
  jwt: Verifier;
  /** Today's bare service JWTs (`aud` training); null once they are retired. */
  legacyJwt: LegacyServiceVerifier | null;
  deps: Pick<AppDependencies, "storage" | "clock">;
  services: Pick<Services, "artifacts" | "integrations">;
}

/** How long a resolve's presigned GET stays valid. */
const RESOLVE_URL_SECONDS = 900;

const notAService = () =>
  unauthorized(
    "Cloud internal routes need a service access token from Gradiated Cloud (sub service:<name>) as 'Authorization: Bearer grada_<jwt>'.",
  );

interface Service {
  sub: string;
  scopes: string[];
  /** A legacy JWT's one workspace; an access token names none (the path does). */
  ws: string | null;
}

/** A service's claims, from either token form, or null. */
const serviceOf = async (
  authorization: string | undefined,
  verifiers: Pick<CloudInternalDeps, "jwt" | "legacyJwt">,
): Promise<Service | null> => {
  const bearer = parseBearer({ authorization });
  if (bearer.kind === "refresh") throw refreshTokenAsBearer();
  if (bearer.kind === "access") {
    try {
      const principal = await verifiers.jwt.verify(`grada_${bearer.secret}`);
      // Services only, for themselves: not a user, not a delegation.
      if (principal.kind !== "service" || principal.act !== null) return null;
      return { sub: principal.sub, scopes: principal.scopes, ws: null };
    } catch (error) {
      if (error instanceof AuthError && error.code === "keys_unavailable") {
        throw authUnavailable(
          "Could not fetch the Gradiated Cloud signing keys; retry shortly.",
        );
      }
      if (error instanceof AuthError) return null;
      throw error;
    }
  }
  if (bearer.kind !== "unknown" || !verifiers.legacyJwt) return null;
  const legacy = await verifiers.legacyJwt.verify(bearer.secret);

  return legacy
    ? { sub: legacy.sub, scopes: legacy.scopes, ws: legacy.ws }
    : null;
};

/** The service the token names, after checking its workspace and scope. */
const authorize = async (
  c: Context,
  verifiers: Pick<CloudInternalDeps, "jwt" | "legacyJwt">,
  requiredScopes: ServiceScope | readonly ServiceScope[],
): Promise<{ workspaceId: string; service: string }> => {
  const workspaceId = c.req.param("ws") ?? "";
  if (!WORKSPACE_RE.test(workspaceId)) {
    throw validationFailed("ws: invalid.");
  }
  const found = await serviceOf(c.req.header("authorization"), verifiers);
  if (!found) throw notAService();
  const allowed =
    typeof requiredScopes === "string" ? [requiredScopes] : requiredScopes;
  if (
    (found.ws !== null && found.ws !== workspaceId) ||
    !allowed.some((s) => found.scopes.includes(s))
  ) {
    throw insufficientScope(
      `This route needs a service token for workspace '${workspaceId}' with scope '${allowed.join("' or '")}'.`,
      "insufficient_scope",
    );
  }

  return { workspaceId, service: found.sub };
};

/** The Cloud routes, mounted on the internal app (routes/internal.ts). */
export const createCloudInternalRoutes = (deps: CloudInternalDeps): Hono => {
  const app = new Hono();
  const { artifacts } = deps.services;
  const { storage, clock } = deps.deps;

  /** A release of the workspace (checkpoints are not found) that can be served. */
  const release = async (workspaceId: string, reference: string) => {
    const artifact = await artifacts.get(workspaceId, reference);
    if (artifact.format === "reference") {
      throw new ApiError(
        409,
        "artifact_not_servable",
        "Artifact not servable",
        `'${artifact.id}' is a reference bundle (the reference trainer's output), which nothing can serve.`,
      );
    }

    return artifact;
  };

  // Serving's view of an artifact: its metadata and manifest, the stored
  // object (key and its full-object SHA-256 checksum, which S3 recorded on
  // the checksummed PUT or copy and HEAD reports), and a short-lived
  // presigned GET of the bundle. Accepts both artifacts:read and legacy
  // artifacts:pin for rolling-upgrade compatibility with Cloud callers.
  app.get("/internal/v1/workspaces/:ws/artifacts/:id", async (c) => {
    const { workspaceId } = await authorize(c, deps, [
      "artifacts:read",
      "artifacts:pin",
    ]);
    const artifact = await release(workspaceId, c.req.param("id"));
    const head = await storage.head(artifact.storage_key);
    if (!head || head.sha256 !== artifact.sha256) {
      throw new ApiError(
        409,
        "artifact_checksum_mismatch",
        "Artifact checksum unavailable",
        `The stored bundle of '${artifact.id}' has no full-object SHA-256 checksum equal to its recorded sha256 (${head ? (head.sha256 ?? "none") : "missing object"}).`,
      );
    }
    const expiresAt = addSeconds(clock.now(), RESOLVE_URL_SECONDS);

    return c.json(
      {
        artifact: toPublicArtifact(artifact),
        object: {
          key: artifact.storage_key,
          sha256: artifact.sha256,
          // As S3 returns it (x-amz-checksum-sha256, ChecksumMode=ENABLED).
          checksum_sha256: Buffer.from(artifact.sha256, "hex").toString(
            "base64",
          ),
          checksum_type: "FULL_OBJECT",
          size_bytes: head.sizeBytes,
        },
        download_url: await storage.presignDownload(
          artifact.storage_key,
          RESOLVE_URL_SECONDS,
        ),
        expires_at: expiresAt.toISOString(),
      },
      200,
      { "Cache-Control": "no-store" },
    );
  });

  app.get("/internal/v1/workspaces/:ws/integrations/:id/usage", async (c) => {
    const { workspaceId } = await authorize(c, deps, "integrations:usage");
    const usedBy = await deps.services.integrations.usage(
      workspaceId,
      integrationIdOf(c),
    );

    return c.json({ used_by: usedBy }, 200, { "Cache-Control": "no-store" });
  });

  app.post(
    "/internal/v1/workspaces/:ws/integrations/:id/rotated",
    async (c) => {
      const { workspaceId } = await authorize(c, deps, "integrations:rotated");
      const resumed = await deps.services.integrations.rotated(
        workspaceId,
        integrationIdOf(c),
      );

      return c.json({ resumed }, 200);
    },
  );

  return app;
};
