/**
 * Gradiated Cloud's internal route on the internal listener (INTERNAL_PORT):
 * what the product API calls on grad, never on the public port. Callers send
 * a service JWT signed by the control plane (the same JWKS as console
 * tokens): `sub` = `service:<name>`, `ws` = the path's workspace, and the
 * route's scope in `scopes`.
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
import type { JwtVerifier } from "../cloud/jwt.js";
import type { AppDependencies } from "../deps.js";
import {
  ApiError,
  insufficientScope,
  parseBearer,
  unauthorized,
  validationFailed,
} from "../errors.js";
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
  jwt: JwtVerifier;
  deps: Pick<AppDependencies, "storage" | "clock">;
  services: Pick<Services, "artifacts" | "integrations">;
}

/** How long a resolve's presigned GET stays valid. */
const RESOLVE_URL_SECONDS = 900;

/** The service the token names, after checking its workspace and scope. */
const authorize = async (
  c: Context,
  jwt: JwtVerifier,
  requiredScopes: ServiceScope | readonly ServiceScope[],
): Promise<{ workspaceId: string; service: string }> => {
  const workspaceId = c.req.param("ws") ?? "";
  if (!WORKSPACE_RE.test(workspaceId)) {
    throw validationFailed("ws: invalid.");
  }
  const token = parseBearer(c.req.header("authorization"));
  const claims = token ? await jwt.verify(token) : null;
  if (!claims || !claims.sub.startsWith("service:")) {
    throw unauthorized(
      "Cloud internal routes need a service JWT from the Gradiated control plane (sub service:<name>) as 'Authorization: Bearer <jwt>'.",
    );
  }
  const scopes = Array.isArray(claims.scopes) ? claims.scopes : [];
  const allowed =
    typeof requiredScopes === "string" ? [requiredScopes] : requiredScopes;
  if (claims.ws !== workspaceId || !allowed.some((s) => scopes.includes(s))) {
    throw insufficientScope(
      `This route needs a service token for workspace '${workspaceId}' with scope '${allowed.join("' or '")}'.`,
      "insufficient_scope",
    );
  }

  return { workspaceId, service: claims.sub };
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
    const { workspaceId } = await authorize(c, deps.jwt, [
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
    const { workspaceId } = await authorize(c, deps.jwt, "integrations:usage");
    const usedBy = await deps.services.integrations.usage(
      workspaceId,
      integrationIdOf(c),
    );

    return c.json({ used_by: usedBy }, 200, { "Cache-Control": "no-store" });
  });

  app.post(
    "/internal/v1/workspaces/:ws/integrations/:id/rotated",
    async (c) => {
      const { workspaceId } = await authorize(
        c,
        deps.jwt,
        "integrations:rotated",
      );
      const resumed = await deps.services.integrations.rotated(
        workspaceId,
        integrationIdOf(c),
      );

      return c.json({ resumed }, 200);
    },
  );

  return app;
};
