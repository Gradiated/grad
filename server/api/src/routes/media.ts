import { createRoute, type OpenAPIHono, z } from "@hono/zod-openapi";

import { hasScope } from "../adapters.js";
import {
  MediaObjectSchema,
  UploadMediaRequestSchema,
  type MediaMime,
  type Scope,
} from "../contracts.js";
import { bodyInvalid, insufficientScope, invalid } from "../errors.js";
import {
  idempotencyHeaderSchema,
  validateIdempotencyKey,
} from "../idempotency.js";
import type { Services } from "../services/index.js";
import {
  defaultErrors,
  IdParamSchema,
  jsonResponse,
  readJson,
  type AppEnv,
} from "./helpers.js";

const BINARY_MEDIA_MIMES: ReadonlySet<MediaMime> = new Set([
  "image/png",
  "image/jpeg",
  "image/webp",
  "audio/wav",
]);

const binarySchema = z.string().openapi({ format: "binary" });

const workspaceWithAnyScope = (
  principal: AppEnv["Variables"]["principal"],
  scopes: readonly Scope[],
): string => {
  if (scopes.some((scope) => hasScope(principal, scope))) {
    return principal.workspaceId;
  }

  throw insufficientScope(
    `This endpoint requires one of these scopes: ${scopes.join(", ")}.`,
  );
};

export const registerMediaRoutes = (
  app: OpenAPIHono<AppEnv>,
  services: Services,
): void => {
  const tags = ["Media"];

  app.openAPIRegistry.registerPath({
    method: "post",
    path: "/v1/media",
    operationId: "uploadMedia",
    summary:
      "Upload a content-addressed image or WAV audio blob for multimodal trainer ops",
    description:
      "Idempotent per workspace by SHA-256. Accepts JSON (`{ kind, mime, data }`) or raw binary bytes with `Content-Type: image/png`, `image/jpeg`, `image/webp`, or `audio/wav`. Reference the returned `id` as `grad://media/<id>` in `image_url.url` or `media_id` in `input_audio` / `MediaItem`.",
    tags,
    request: {
      headers: idempotencyHeaderSchema(app),
      body: {
        required: true,
        content: {
          "application/json": { schema: UploadMediaRequestSchema },
          "image/png": { schema: binarySchema },
          "image/jpeg": { schema: binarySchema },
          "image/webp": { schema: binarySchema },
          "audio/wav": { schema: binarySchema },
        },
      },
    },
    responses: {
      201: jsonResponse(MediaObjectSchema, "Uploaded (or existing) media."),
      ...defaultErrors,
    },
  });

  app.post("/v1/media", validateIdempotencyKey, async (c) => {
    const workspaceId = workspaceWithAnyScope(c.get("principal"), [
      "runs:write",
      "datasets:write",
    ]);
    const rawCt = (c.req.header("content-type") ?? "")
      .split(";")[0]
      ?.trim()
      .toLowerCase();

    if (rawCt && BINARY_MEDIA_MIMES.has(rawCt as MediaMime)) {
      const mime = rawCt as MediaMime;
      const bytes = Buffer.from(await c.req.arrayBuffer());
      const media = await services.media.uploadBytes(workspaceId, {
        kind: mime === "audio/wav" ? "audio" : "image",
        mime,
        bytes,
      });

      return c.json(media, 201);
    }

    if (rawCt && rawCt !== "application/json" && !rawCt.endsWith("+json")) {
      throw invalid(
        "unsupported_media_type",
        `Unsupported Content-Type '${rawCt}'; send application/json, image/png, image/jpeg, image/webp, or audio/wav.`,
      );
    }

    const parsed = UploadMediaRequestSchema.safeParse(await readJson(c));
    if (!parsed.success) throw bodyInvalid(parsed.error);

    return c.json(
      await services.media.uploadBase64(workspaceId, parsed.data),
      201,
    );
  });

  app.openapi(
    createRoute({
      method: "get",
      path: "/v1/media/{id}",
      operationId: "getMedia",
      summary: "Get metadata for an uploaded media blob",
      tags,
      request: { params: IdParamSchema },
      responses: {
        200: jsonResponse(MediaObjectSchema, "Media metadata."),
        ...defaultErrors,
      },
    }),
    async (c) => {
      const workspaceId = workspaceWithAnyScope(c.get("principal"), [
        "runs:read",
        "datasets:read",
      ]);

      return c.json(
        await services.media.get(workspaceId, c.req.valid("param").id),
        200,
      );
    },
  );
};
