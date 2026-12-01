import type {
  ChatMessage,
  DatasetRecord,
  MediaItem,
  MediaKind,
  MediaMime,
  Modality,
} from "./contracts.js";
import { GRAD_MEDIA_URI_RE, MEDIA_ID_RE } from "./contracts.js";
import { invalid } from "./errors.js";
import { recordConversation, stripSharedPairPrefix } from "./records.js";

/** Maximum decoded bytes of one image (5 MiB). */
export const MAX_IMAGE_BYTES = 5 * 1024 * 1024;
/** Maximum decoded bytes of one WAV audio clip (10 MiB). */
export const MAX_AUDIO_BYTES = 10 * 1024 * 1024;
/** Maximum images in a single datum, prompt, or record. */
export const MAX_IMAGES_PER_DATUM = 8;
/** Maximum audio clips in a single datum, prompt, or record. */
export const MAX_AUDIO_PER_DATUM = 4;
/** Maximum combined media items in a single datum, prompt, or record. */
export const MAX_MEDIA_ITEMS_PER_DATUM = 8;
/** Maximum total decoded media bytes in a single trainer op (20 MiB). */
export const MAX_MEDIA_BYTES_PER_OP = 20 * 1024 * 1024;

/** Conservative token upper bounds for budget reservation on chat ops. */
export const MAX_IMAGE_TOKENS_BOUND = 4096;
export const MAX_AUDIO_TOKENS_BOUND = 1024;

/** Planning token estimates for SFT runs and eval cost estimates. */
export const ESTIMATED_TOKENS_PER_IMAGE = 512;
export const ESTIMATED_TOKENS_PER_AUDIO = 256;

const BASE64_RE = /^[A-Za-z0-9+/]+={0,2}$/;
const IMAGE_DATA_URI_RE =
  /^data:(image\/(?:png|jpeg|jpg|webp));base64,([A-Za-z0-9+/]+={0,2})$/;
const ALLOWED_MEDIA_ROLES = new Set(["user", "tool"]);

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value);

/** Exact decoded byte count of a validated standard base64 string without allocating. */
export const decodedBase64Bytes = (b64: string): number => {
  const pad = b64.endsWith("==") ? 2 : b64.endsWith("=") ? 1 : 0;

  return (b64.length / 4) * 3 - pad;
};

const assertValidBase64 = (
  value: unknown,
  where: string,
  maxBytes: number,
  label: string,
): number => {
  if (
    typeof value !== "string" ||
    value.length < 4 ||
    value.length % 4 !== 0 ||
    !BASE64_RE.test(value)
  ) {
    throw invalid(
      "invalid_media",
      `${where}: ${label} must be standard base64.`,
    );
  }
  const bytes = decodedBase64Bytes(value);
  if (bytes <= 0) {
    throw invalid("invalid_media", `${where}: ${label} payload is empty.`);
  }
  if (bytes > maxBytes) {
    throw invalid(
      "media_too_large",
      `${where}: ${label} is ${bytes} decoded bytes, exceeding the ${maxBytes}-byte limit.`,
    );
  }

  return bytes;
};

const checkDatumCounts = (
  images: number,
  audios: number,
  where: string,
): void => {
  if (images > MAX_IMAGES_PER_DATUM) {
    throw invalid(
      "too_many_media_items",
      `${where}: ${images} images exceed the maximum of ${MAX_IMAGES_PER_DATUM} per item.`,
    );
  }
  if (audios > MAX_AUDIO_PER_DATUM) {
    throw invalid(
      "too_many_media_items",
      `${where}: ${audios} audio clips exceed the maximum of ${MAX_AUDIO_PER_DATUM} per item.`,
    );
  }
  if (images + audios > MAX_MEDIA_ITEMS_PER_DATUM) {
    throw invalid(
      "too_many_media_items",
      `${where}: ${images + audios} media items exceed the maximum of ${MAX_MEDIA_ITEMS_PER_DATUM} per item.`,
    );
  }
};

export interface MediaSummary {
  modalities: Set<Modality>;
  images: number;
  audios: number;
  totalBytes: number;
  mediaIds: Map<string, MediaKind>;
}

const isValidImageMagic = (bytes: Buffer, mime: MediaMime): boolean => {
  if (mime === "image/png") {
    return (
      bytes.length >= 8 &&
      bytes[0] === 0x89 &&
      bytes[1] === 0x50 &&
      bytes[2] === 0x4e &&
      bytes[3] === 0x47 &&
      bytes[4] === 0x0d &&
      bytes[5] === 0x0a &&
      bytes[6] === 0x1a &&
      bytes[7] === 0x0a
    );
  }
  if (mime === "image/jpeg") {
    return (
      bytes.length >= 3 &&
      bytes[0] === 0xff &&
      bytes[1] === 0xd8 &&
      bytes[2] === 0xff
    );
  }
  if (mime === "image/webp") {
    return (
      bytes.length >= 12 &&
      bytes[0] === 0x52 &&
      bytes[1] === 0x49 &&
      bytes[2] === 0x46 &&
      bytes[3] === 0x46 &&
      bytes[8] === 0x57 &&
      bytes[9] === 0x45 &&
      bytes[10] === 0x42 &&
      bytes[11] === 0x50
    );
  }

  return false;
};

const isValidWavBytes = (bytes: Buffer): boolean =>
  bytes.length >= 12 &&
  bytes[0] === 0x52 &&
  bytes[1] === 0x49 &&
  bytes[2] === 0x46 &&
  bytes[3] === 0x46 &&
  bytes[8] === 0x57 &&
  bytes[9] === 0x41 &&
  bytes[10] === 0x56 &&
  bytes[11] === 0x45;

/** Validates decoded media bytes for `POST /v1/media` (size limits + magic header). */
export const validateUploadedMediaBytes = (
  kind: MediaKind,
  mime: MediaMime,
  bytes: Buffer,
  where = "media",
): void => {
  if (bytes.length === 0) {
    throw invalid("invalid_media", `${where}: ${kind} payload is empty.`);
  }
  const maxBytes = kind === "image" ? MAX_IMAGE_BYTES : MAX_AUDIO_BYTES;
  if (bytes.length > maxBytes) {
    throw invalid(
      "media_too_large",
      `${where}: ${kind} is ${bytes.length} bytes, exceeding the ${maxBytes}-byte limit.`,
    );
  }
  if (kind === "image") {
    if (!isValidImageMagic(bytes, mime)) {
      throw invalid(
        "invalid_media",
        `${where}: image bytes do not match declared mime '${mime}'.`,
      );
    }
  } else if (!isValidWavBytes(bytes)) {
    throw invalid(
      "invalid_media",
      `${where}: audio payload must be a valid RIFF/WAVE (.wav) file.`,
    );
  }
};

const assertWavHeader = (b64: string, where: string): void => {
  const head = Buffer.from(b64.slice(0, 16), "base64");
  if (!isValidWavBytes(head)) {
    throw invalid(
      "invalid_media",
      `${where}: audio payload must be a valid RIFF/WAVE (.wav) file.`,
    );
  }
};

const recordMediaRef = (
  mediaIds: Map<string, MediaKind>,
  id: string,
  kind: MediaKind,
  where: string,
): void => {
  const prev = mediaIds.get(id);
  if (prev !== undefined && prev !== kind) {
    throw invalid(
      "invalid_media",
      `${where}: media_id '${id}' cannot be used as both '${prev}' and '${kind}'.`,
    );
  }
  mediaIds.set(id, kind);
};

/** Validates OpenAI multimodal content parts inside `messages` and returns counts/modalities. */
export const validateMessagesMedia = (
  messages: readonly ChatMessage[],
  where: string,
  options: { allowMediaRefs?: boolean } = {},
): MediaSummary => {
  const allowMediaRefs = options.allowMediaRefs ?? true;
  const modalities = new Set<Modality>(["text"]);
  const mediaIds = new Map<string, MediaKind>();
  let images = 0;
  let audios = 0;
  let totalBytes = 0;

  messages.forEach((message, msgIdx) => {
    const content = message.content;
    if (!Array.isArray(content)) return;

    content.forEach((rawPart, partIdx) => {
      if (!isRecord(rawPart)) return;
      const partWhere = `${where}.messages[${msgIdx}].content[${partIdx}]`;
      const type = rawPart.type;

      if (type === "text" || type === undefined) return;

      if (type === "video" || type === "video_url") {
        throw invalid(
          "unsupported_modality",
          `${partWhere}: video inputs are not supported; supported modalities are text, image, audio.`,
        );
      }

      if (type === "image" || type === "audio") {
        throw invalid(
          "invalid_media",
          `${partWhere}: unsupported content part type '${type}'; use OpenAI 'image_url' (base64 data URI or grad://media/med_...) or 'input_audio' (WAV base64 or media_id).`,
        );
      }

      if (type === "image_url") {
        if (!ALLOWED_MEDIA_ROLES.has(message.role)) {
          throw invalid(
            "invalid_media_role",
            `${partWhere}: image parts are only allowed in 'user' and 'tool' messages (found in '${message.role}').`,
          );
        }
        const imageUrl = rawPart.image_url;
        const url = isRecord(imageUrl) ? imageUrl.url : undefined;
        if (typeof url !== "string" || url.length === 0) {
          throw invalid(
            "invalid_media",
            `${partWhere}: image_url.url must be a non-empty base64 data URI or grad://media/med_... reference.`,
          );
        }
        if (url.startsWith("grad://")) {
          if (!allowMediaRefs) {
            throw invalid(
              "invalid_media_uri",
              `${partWhere}: dataset records must embed inline base64 data URIs (data:image/png;base64,...); grad://media/med_... references are supported in the Trainer API.`,
            );
          }
          const mediaMatch = GRAD_MEDIA_URI_RE.exec(url);
          if (!mediaMatch?.[1]) {
            throw invalid(
              "invalid_media_uri",
              `${partWhere}: invalid grad media URI; expected 'grad://media/med_<24-hex>'.`,
            );
          }
          recordMediaRef(mediaIds, mediaMatch[1], "image", partWhere);
          images += 1;
          modalities.add("image");
          return;
        }
        if (!url.startsWith("data:")) {
          throw invalid(
            "invalid_media_uri",
            `${partWhere}: Remote image URLs are not fetched by the server; embed base64 data URIs (data:image/png;base64,...) or upload via POST /v1/media (grad://media/med_...).`,
          );
        }
        const match = IMAGE_DATA_URI_RE.exec(url);
        if (!match) {
          throw invalid(
            "invalid_media",
            `${partWhere}: image_url.url must be a base64 data URI with mime image/png, image/jpeg, or image/webp.`,
          );
        }
        totalBytes += assertValidBase64(
          match[2],
          partWhere,
          MAX_IMAGE_BYTES,
          "image",
        );
        images += 1;
        modalities.add("image");
        return;
      }

      if (type === "input_audio") {
        if (!ALLOWED_MEDIA_ROLES.has(message.role)) {
          throw invalid(
            "invalid_media_role",
            `${partWhere}: audio parts are only allowed in 'user' and 'tool' messages (found in '${message.role}').`,
          );
        }
        const audio = rawPart.input_audio;
        if (!isRecord(audio)) {
          throw invalid(
            "invalid_media",
            `${partWhere}: input_audio must be an object with 'format' and either 'data' or 'media_id'.`,
          );
        }
        const format =
          typeof audio.format === "string"
            ? audio.format.trim().toLowerCase()
            : "";
        if (format !== "wav") {
          throw invalid(
            "invalid_media",
            `${partWhere}: unsupported audio format '${format || "(missing)"}'; only 'wav' is supported.`,
          );
        }
        const hasData = audio.data !== undefined;
        const hasMediaId = audio.media_id !== undefined;
        if (hasData && hasMediaId) {
          throw invalid(
            "invalid_media",
            `${partWhere}: input_audio cannot specify both 'data' and 'media_id'.`,
          );
        }
        if (hasMediaId) {
          if (!allowMediaRefs) {
            throw invalid(
              "invalid_media_uri",
              `${partWhere}: dataset records must embed inline base64 audio (input_audio.data); input_audio.media_id references are supported in the Trainer API.`,
            );
          }
          if (
            typeof audio.media_id !== "string" ||
            !MEDIA_ID_RE.test(audio.media_id)
          ) {
            throw invalid(
              "invalid_media",
              `${partWhere}: input_audio.media_id must be a valid media id (med_<24-hex>).`,
            );
          }
          recordMediaRef(mediaIds, audio.media_id, "audio", partWhere);
        } else {
          totalBytes += assertValidBase64(
            audio.data,
            partWhere,
            MAX_AUDIO_BYTES,
            "audio",
          );
          assertWavHeader(audio.data as string, partWhere);
        }
        audios += 1;
        modalities.add("audio");
      }
    });
  });

  checkDatumCounts(images, audios, where);

  return { modalities, images, audios, totalBytes, mediaIds };
};

/** Validates explicit `MediaItem[]` attached to a raw-token datum or prompt. */
export const validateMediaItems = (
  media: readonly MediaItem[] | undefined,
  where: string,
): MediaSummary => {
  const modalities = new Set<Modality>(["text"]);
  const mediaIds = new Map<string, MediaKind>();
  let images = 0;
  let audios = 0;
  let totalBytes = 0;

  if (!media || media.length === 0) {
    return { modalities, images, audios, totalBytes, mediaIds };
  }

  media.forEach((item, idx) => {
    const itemWhere = `${where}.media[${idx}]`;
    const hasData = item.data !== undefined;
    const hasId = item.media_id !== undefined;
    if (hasData === hasId) {
      throw invalid(
        "invalid_media",
        `${itemWhere}: provide exactly one of 'data' or 'media_id'.`,
      );
    }
    if (item.kind === "image") {
      if (item.media_id !== undefined) {
        if (!MEDIA_ID_RE.test(item.media_id)) {
          throw invalid(
            "invalid_media",
            `${itemWhere}: media_id must be a valid media id (med_<24-hex>).`,
          );
        }
        recordMediaRef(mediaIds, item.media_id, "image", itemWhere);
      } else {
        totalBytes += assertValidBase64(
          item.data,
          itemWhere,
          MAX_IMAGE_BYTES,
          "image",
        );
      }
      images += 1;
      modalities.add("image");
    } else {
      if (item.media_id !== undefined) {
        if (!MEDIA_ID_RE.test(item.media_id)) {
          throw invalid(
            "invalid_media",
            `${itemWhere}: media_id must be a valid media id (med_<24-hex>).`,
          );
        }
        recordMediaRef(mediaIds, item.media_id, "audio", itemWhere);
      } else {
        totalBytes += assertValidBase64(
          item.data,
          itemWhere,
          MAX_AUDIO_BYTES,
          "audio",
        );
        assertWavHeader(item.data as string, itemWhere);
      }
      audios += 1;
      modalities.add("audio");
    }
  });

  checkDatumCounts(images, audios, where);

  return { modalities, images, audios, totalBytes, mediaIds };
};

/** Throws `422 unsupported_modality` when any observed modality is not supported by the model. */
export const assertModalitiesSupported = (
  modelId: string,
  supported: readonly Modality[],
  observed: Iterable<Modality>,
): void => {
  for (const modality of observed) {
    if (!supported.includes(modality)) {
      throw invalid(
        "unsupported_modality",
        `Model '${modelId}' supports modalities [${supported.join(", ")}]; request includes '${modality}'.`,
      );
    }
  }
};

const mergeSummary = (
  target: MediaSummary,
  part: MediaSummary,
  opWhere: string,
): void => {
  for (const m of part.modalities) target.modalities.add(m);
  for (const [id, kind] of part.mediaIds) {
    recordMediaRef(target.mediaIds, id, kind, opWhere);
  }
  target.images += part.images;
  target.audios += part.audios;
  target.totalBytes += part.totalBytes;
  if (target.totalBytes > MAX_MEDIA_BYTES_PER_OP) {
    throw invalid(
      "media_too_large",
      `${opWhere}: total decoded media (${target.totalBytes} bytes) exceeds the ${MAX_MEDIA_BYTES_PER_OP}-byte per-op limit.`,
    );
  }
};

/** Validates every media payload in a trainer op body (`data` or `prompts`) against `supported`. */
export const validateTrainerOpMedia = (
  modelId: string,
  supported: readonly Modality[],
  type: string,
  body: Record<string, unknown>,
): MediaSummary => {
  const total: MediaSummary = {
    modalities: new Set<Modality>(["text"]),
    images: 0,
    audios: 0,
    totalBytes: 0,
    mediaIds: new Map<string, MediaKind>(),
  };

  if (type === "forward_backward" || type === "forward" || type === "render") {
    const data = body.data;
    if (Array.isArray(data)) {
      data.forEach((d, i) => {
        if (!isRecord(d)) return;
        const where = `data[${i}]`;
        if (Array.isArray(d.messages)) {
          mergeSummary(
            total,
            validateMessagesMedia(d.messages as ChatMessage[], where),
            type,
          );
        } else if (Array.isArray(d.media)) {
          mergeSummary(
            total,
            validateMediaItems(d.media as MediaItem[], where),
            type,
          );
        }
      });
    }
  } else if (type === "sample") {
    const prompts = body.prompts;
    if (Array.isArray(prompts)) {
      prompts.forEach((p, i) => {
        if (!isRecord(p)) return;
        const where = `prompts[${i}]`;
        if (Array.isArray(p.messages)) {
          mergeSummary(
            total,
            validateMessagesMedia(p.messages as ChatMessage[], where),
            type,
          );
        } else if (isRecord(p.continue) && Array.isArray(p.continue.messages)) {
          mergeSummary(
            total,
            validateMessagesMedia(
              p.continue.messages as ChatMessage[],
              `${where}.continue`,
            ),
            type,
          );
        } else if (Array.isArray(p.media)) {
          mergeSummary(
            total,
            validateMediaItems(p.media as MediaItem[], where),
            type,
          );
        }
      });
    }
  }

  assertModalitiesSupported(modelId, supported, total.modalities);

  return total;
};

const extractChatField = (value: unknown): ChatMessage[] => {
  if (Array.isArray(value)) {
    const out: ChatMessage[] = [];
    for (const item of value) {
      if (isRecord(item) && typeof item.role === "string") {
        out.push(item as ChatMessage);
      }
    }
    return out;
  }
  if (isRecord(value)) {
    if (typeof value.role === "string") return [value as ChatMessage];
    if (Array.isArray(value.messages)) return extractChatField(value.messages);
  }
  return [];
};

/** Collects per-datum chat message sequences inside a dataset record for modality scanning. */
const recordChatGroups = (record: DatasetRecord): ChatMessage[][] => {
  const hasPair = record.chosen !== undefined || record.rejected !== undefined;
  if (hasPair) {
    let prompt =
      extractChatField(record.prompt).length > 0
        ? extractChatField(record.prompt)
        : recordConversation(record);
    let chosen = extractChatField(record.chosen);
    let rejected = extractChatField(record.rejected);
    if (prompt.length > 0 && chosen.length > 0 && rejected.length > 0) {
      [prompt, chosen, rejected] = stripSharedPairPrefix(
        prompt,
        chosen,
        rejected,
      );
    }
    const groups: ChatMessage[][] = [];
    if (prompt.length > 0 || chosen.length > 0) {
      groups.push([...prompt, ...chosen]);
    }
    if (prompt.length > 0 || rejected.length > 0) {
      groups.push([...prompt, ...rejected]);
    }
    return groups;
  }
  const conv = recordConversation(record);
  if (conv.length > 0) return [conv];
  const prompt = extractChatField(record.prompt);
  return prompt.length > 0 ? [prompt] : [];
};

/** Validates media across dataset records and returns the union of observed modalities. */
export const validateRecordsMedia = (
  records: readonly DatasetRecord[],
): Set<Modality> => {
  const modalities = new Set<Modality>(["text"]);
  records.forEach((record, i) => {
    const groups = recordChatGroups(record);
    for (const messages of groups) {
      if (messages.length === 0) continue;
      const summary = validateMessagesMedia(
        messages,
        `records[${record.id ?? i}]`,
        { allowMediaRefs: false },
      );
      for (const m of summary.modalities) modalities.add(m);
    }
  });

  return modalities;
};

/** Counts image_url and input_audio parts across chat messages (fast, non-throwing). */
export const countMediaInMessages = (
  messages: readonly ChatMessage[],
): { images: number; audios: number } => {
  let images = 0;
  let audios = 0;
  for (const message of messages) {
    if (!Array.isArray(message.content)) continue;
    for (const part of message.content) {
      if (!isRecord(part)) continue;
      if (part.type === "image_url") images += 1;
      else if (part.type === "input_audio") audios += 1;
    }
  }

  return { images, audios };
};

const utf8 = (value: unknown): number =>
  Buffer.byteLength(JSON.stringify(value) ?? "", "utf8");

/**
 * Media-aware upper bound on a chat's tokens before the trainer tokenizes it:
 * excludes raw base64 media strings (which would inflate a 1 MiB image to 1.4M
 * "tokens") and instead reserves bounded per-image / per-audio token caps.
 */
export const chatMediaAwareTokenBound = (d: {
  messages: readonly unknown[];
  tools?: unknown;
}): number => {
  let hasMedia = false;
  let textBytes = 0;
  let mediaTokens = 0;

  for (const rawMsg of d.messages) {
    if (!isRecord(rawMsg) || !Array.isArray(rawMsg.content)) {
      textBytes += utf8(rawMsg);
      continue;
    }
    const { content, ...rest } = rawMsg;
    textBytes += utf8(rest);
    for (const part of content) {
      if (!isRecord(part)) {
        textBytes += utf8(part);
        continue;
      }
      if (part.type === "image_url") {
        hasMedia = true;
        mediaTokens += MAX_IMAGE_TOKENS_BOUND;
      } else if (part.type === "input_audio") {
        hasMedia = true;
        mediaTokens += MAX_AUDIO_TOKENS_BOUND;
      } else {
        textBytes += utf8(part);
      }
    }
  }

  const baseBytes = hasMedia ? textBytes : utf8(d.messages);
  return (
    baseBytes +
    mediaTokens +
    (d.tools === undefined ? 0 : utf8(d.tools)) +
    64 * d.messages.length +
    1024
  );
};

/**
 * Compact text representation of `ChatMessage.content` that strips base64 media
 * payloads into readable `[image: image/png]` / `[audio: audio/wav]` markers.
 */
export const summarizeContent = (content: unknown): string => {
  if (typeof content === "string") return content;
  if (content === null || content === undefined) return "";
  if (!Array.isArray(content)) return JSON.stringify(content);

  const pieces: string[] = [];
  for (const part of content) {
    if (!isRecord(part)) continue;
    if (part.type === "text" && typeof part.text === "string") {
      pieces.push(part.text);
    } else if (part.type === "image_url") {
      const url = isRecord(part.image_url) ? part.image_url.url : undefined;
      const mimeMatch =
        typeof url === "string" ? /^data:([^;,]+)/.exec(url) : null;
      const mime =
        mimeMatch?.[1]?.replace("image/jpg", "image/jpeg") ?? "image";
      pieces.push(`[image: ${mime}]`);
    } else if (part.type === "input_audio") {
      const fmt = isRecord(part.input_audio)
        ? String(part.input_audio.format ?? "wav").toLowerCase()
        : "wav";
      pieces.push(`[audio: audio/${fmt}]`);
    } else if (typeof part.text === "string") {
      pieces.push(part.text);
    }
  }

  return pieces.join("\n");
};

/** Extracts prompt media content parts supported by a multimodal judge model. */
export const extractPromptMediaParts = (
  messages: readonly ChatMessage[],
  allowed: readonly Modality[],
): Record<string, unknown>[] => {
  const allowImage = allowed.includes("image");
  const allowAudio = allowed.includes("audio");
  if (!allowImage && !allowAudio) return [];

  const parts: Record<string, unknown>[] = [];
  for (const message of messages) {
    if (!Array.isArray(message.content)) continue;
    for (const part of message.content) {
      if (!isRecord(part)) continue;
      if (allowImage && part.type === "image_url") {
        parts.push(part);
      } else if (allowAudio && part.type === "input_audio") {
        parts.push(part);
      }
    }
  }

  return parts;
};
