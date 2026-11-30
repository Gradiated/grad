import { z } from "@hono/zod-openapi";

import { IsoTimestampSchema, Sha256HexSchema } from "./common.js";

export const MEDIA_ID_RE = /^med_[0-9a-f]{24}$/;
export const GRAD_MEDIA_URI_RE = /^grad:\/\/media\/(med_[0-9a-f]{24})$/;

export const MediaKindSchema = z.enum(["image", "audio"]).openapi("MediaKind");
export type MediaKind = z.infer<typeof MediaKindSchema>;

export const MediaMimeSchema = z
  .enum(["image/png", "image/jpeg", "image/webp", "audio/wav"])
  .openapi("MediaMime");
export type MediaMime = z.infer<typeof MediaMimeSchema>;

export const MediaIdSchema = z
  .string()
  .regex(MEDIA_ID_RE, "Must be a media id (med_ followed by 24 hex chars).");

export const UploadMediaRequestSchema = z
  .strictObject({
    kind: MediaKindSchema,
    mime: MediaMimeSchema,
    data: z
      .string()
      .min(4)
      .regex(/^[A-Za-z0-9+/]+={0,2}$/, "Must be standard base64.")
      .refine(
        (v) => v.length % 4 === 0,
        "Base64 length must be a multiple of 4.",
      ),
  })
  .superRefine((m, ctx) => {
    if (m.kind === "image" && !m.mime.startsWith("image/")) {
      ctx.addIssue({
        code: "custom",
        path: ["mime"],
        message: "Image media requires an image/* mime type.",
      });
    }
    if (m.kind === "audio" && m.mime !== "audio/wav") {
      ctx.addIssue({
        code: "custom",
        path: ["mime"],
        message: "Audio media requires mime 'audio/wav'.",
      });
    }
  })
  .openapi("UploadMediaRequest", {
    description:
      "Content-addressed image (<= 5 MiB: PNG, JPEG, WebP) or WAV audio (<= 10 MiB) upload. Also accepts raw binary bodies with Content-Type image/png, image/jpeg, image/webp, or audio/wav.",
  });
export type UploadMediaRequest = z.infer<typeof UploadMediaRequestSchema>;

export const MediaObjectSchema = z
  .object({
    id: MediaIdSchema.openapi({ description: "`med_` and 24 hex." }),
    kind: MediaKindSchema,
    mime: MediaMimeSchema,
    size_bytes: z.number().int().min(1),
    sha256: Sha256HexSchema,
    created_at: IsoTimestampSchema,
  })
  .openapi("MediaObject", {
    description:
      "Content-addressed uploaded media blob scoped to the caller's workspace; reference as `grad://media/<id>` in `image_url.url` or `media_id` in `input_audio` / `MediaItem`.",
  });
export type MediaObject = z.infer<typeof MediaObjectSchema>;
