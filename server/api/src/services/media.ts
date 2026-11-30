import { createHash } from "node:crypto";

import type {
  MediaKind,
  MediaMime,
  MediaObject,
  UploadMediaRequest,
} from "../contracts.js";
import type { AppDependencies } from "../deps.js";
import { invalid, notFound } from "../errors.js";
import {
  MAX_AUDIO_BYTES,
  MAX_IMAGE_BYTES,
  decodedBase64Bytes,
  validateUploadedMediaBytes,
} from "../media.js";
import { ObjectExistsError } from "../storage/types.js";
import type { MediaRecord } from "../store/types.js";

const toPublic = (m: MediaRecord): MediaObject => ({
  id: m.id,
  kind: m.kind,
  mime: m.mime,
  size_bytes: m.size_bytes,
  sha256: m.sha256,
  created_at: m.created_at,
});

export const mediaStorageKey = (workspaceId: string, sha256: string): string =>
  `media/${encodeURIComponent(workspaceId)}/${sha256}`;

export interface MediaService {
  uploadBase64(
    workspaceId: string,
    input: UploadMediaRequest,
  ): Promise<MediaObject>;
  uploadBytes(
    workspaceId: string,
    input: { kind: MediaKind; mime: MediaMime; bytes: Buffer },
  ): Promise<MediaObject>;
  get(workspaceId: string, id: string): Promise<MediaObject>;
}

export const createMediaService = (deps: AppDependencies): MediaService => {
  const { store, storage } = deps;

  const storeBytes = async (
    workspaceId: string,
    kind: MediaKind,
    mime: MediaMime,
    bytes: Buffer,
  ): Promise<MediaObject> => {
    validateUploadedMediaBytes(kind, mime, bytes, "media");
    const sha256 = createHash("sha256").update(bytes).digest("hex");
    const key = mediaStorageKey(workspaceId, sha256);

    try {
      await storage.put(key, bytes);
    } catch (error) {
      if (!(error instanceof ObjectExistsError)) throw error;
    }

    const { media } = await store.media.upsert({
      workspaceId,
      kind,
      mime,
      sha256,
      sizeBytes: bytes.length,
      storageKey: key,
    });

    return toPublic(media);
  };

  return {
    uploadBase64: async (workspaceId, input) => {
      const maxBytes =
        input.kind === "image" ? MAX_IMAGE_BYTES : MAX_AUDIO_BYTES;
      const estimated = decodedBase64Bytes(input.data);
      if (estimated <= 0) {
        throw invalid("invalid_media", "media: payload is empty.");
      }
      if (estimated > maxBytes) {
        throw invalid(
          "media_too_large",
          `media: ${input.kind} is ${estimated} decoded bytes, exceeding the ${maxBytes}-byte limit.`,
        );
      }
      const bytes = Buffer.from(input.data, "base64");

      return storeBytes(workspaceId, input.kind, input.mime, bytes);
    },

    uploadBytes: (workspaceId, input) =>
      storeBytes(workspaceId, input.kind, input.mime, input.bytes),

    get: async (workspaceId, id) => {
      const found = await store.media.get(workspaceId, id);
      if (!found) throw notFound("media", id);

      return toPublic(found);
    },
  };
};
