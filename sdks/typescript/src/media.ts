import { isNodeRuntime } from "./core.js";
import { GradUsageError } from "./errors.js";
import type { ChatMessage, MediaItem } from "./generated/models.js";

export type ImageMime = "image/png" | "image/jpeg" | "image/webp";

export type TextContentPart = {
  type: "text";
  text: string;
};

export type ImageContentPart = {
  type: "image_url";
  image_url: {
    url: string;
    detail?: "auto" | "low" | "high" | undefined;
  };
};

export type AudioContentPart = {
  type: "input_audio";
  input_audio: {
    data: string;
    format: "wav";
  };
};

export type MediaAudioContentPart = {
  type: "input_audio";
  input_audio: {
    media_id: string;
    format: "wav";
  };
};

const IMAGE_DATA_URI_RE = /^data:image\/(png|jpeg|jpg|webp);base64,([A-Za-z0-9+/=\s]+)$/i;
const AUDIO_DATA_URI_RE = /^data:audio\/(?:wav|x-wav|wave);base64,([A-Za-z0-9+/=\s]+)$/i;
const GRAD_MEDIA_URI_RE = /^grad:\/\/media\/(med_[0-9a-f]{24})$/;
const MEDIA_ID_RE = /^med_[0-9a-f]{24}$/;
const URL_SCHEME_RE = /^[a-zA-Z][a-zA-Z0-9+.-]*:/;

const toBase64 = (bytes: Uint8Array): string => {
  const B = (globalThis as { Buffer?: { from(b: Uint8Array): { toString(enc: string): string } } }).Buffer;
  if (B) return B.from(bytes).toString("base64");
  let text = "";
  for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(text);
};

const fromBase64 = (b64: string): Uint8Array => {
  const cleaned = b64.replace(/\s+/g, "");
  const B = (globalThis as { Buffer?: { from(s: string, enc: string): Uint8Array } }).Buffer;
  if (B) return new Uint8Array(B.from(cleaned, "base64"));
  return Uint8Array.from(atob(cleaned), (c) => c.charCodeAt(0));
};

const sniffImageMime = (bytes: Uint8Array): ImageMime | undefined => {
  if (
    bytes.length >= 8 &&
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47 &&
    bytes[4] === 0x0d &&
    bytes[5] === 0x0a &&
    bytes[6] === 0x1a &&
    bytes[7] === 0x0a
  ) {
    return "image/png";
  }
  if (bytes.length >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) {
    return "image/jpeg";
  }
  if (
    bytes.length >= 12 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46 &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x45 &&
    bytes[10] === 0x42 &&
    bytes[11] === 0x50
  ) {
    return "image/webp";
  }
  return undefined;
};

const isWavBytes = (bytes: Uint8Array): boolean =>
  bytes.length >= 12 &&
  bytes[0] === 0x52 &&
  bytes[1] === 0x49 &&
  bytes[2] === 0x46 &&
  bytes[3] === 0x46 &&
  bytes[8] === 0x57 &&
  bytes[9] === 0x41 &&
  bytes[10] === 0x56 &&
  bytes[11] === 0x45;

const normalizeImageMime = (raw: string): ImageMime => {
  const lower = raw.toLowerCase();
  if (lower === "image/jpg" || lower === "image/jpeg") return "image/jpeg";
  if (lower === "image/png") return "image/png";
  if (lower === "image/webp") return "image/webp";
  throw new GradUsageError(`Unsupported image MIME type '${raw}'; expected image/png, image/jpeg, or image/webp.`, "invalid_media");
};

const parseImageDataUri = (uri: string): { mime: ImageMime; data: string } => {
  const m = IMAGE_DATA_URI_RE.exec(uri);
  if (!m || !m[1] || !m[2]) {
    throw new GradUsageError(
      "Images must be inline base64 data: URIs (data:image/png|jpeg|webp;base64,...); remote URLs and file paths are rejected.",
      "invalid_media_uri",
    );
  }
  const subtype = m[1].toLowerCase() === "jpg" ? "jpeg" : m[1].toLowerCase();
  return { mime: `image/${subtype}` as ImageMime, data: m[2].replace(/\s+/g, "") };
};

/**
 * Builds an OpenAI-compatible `image_url` content part from raw image bytes or an inline `data:` URI.
 * Auto-detects PNG/JPEG/WebP magic bytes when `mime` is omitted; rejects `http(s)://` and `file://` URIs.
 */
export const imagePart = (
  source: Uint8Array | string,
  mime?: ImageMime,
  detail?: "auto" | "low" | "high",
): ImageContentPart => {
  if (typeof source === "string") {
    const mediaRef = GRAD_MEDIA_URI_RE.exec(source.trim());
    if (mediaRef?.[1]) {
      return {
        type: "image_url",
        image_url: {
          url: `grad://media/${mediaRef[1]}`,
          ...(detail !== undefined ? { detail } : {}),
        },
      };
    }
    const parsed = parseImageDataUri(source);
    const resolvedMime = mime !== undefined ? normalizeImageMime(mime) : parsed.mime;
    return {
      type: "image_url",
      image_url: {
        url: `data:${resolvedMime};base64,${parsed.data}`,
        ...(detail !== undefined ? { detail } : {}),
      },
    };
  }
  if (!(source instanceof Uint8Array) || source.byteLength === 0) {
    throw new GradUsageError("Image bytes must be a non-empty Uint8Array.", "invalid_media");
  }
  const detected = sniffImageMime(source);
  const resolvedMime = mime !== undefined ? normalizeImageMime(mime) : detected;
  if (resolvedMime === undefined) {
    throw new GradUsageError("Could not detect image format from magic bytes; expected PNG, JPEG, or WebP.", "invalid_media");
  }
  return {
    type: "image_url",
    image_url: {
      url: `data:${resolvedMime};base64,${toBase64(source)}`,
      ...(detail !== undefined ? { detail } : {}),
    },
  };
};

/** Reads a local PNG/JPEG/WebP file (Node.js only) and returns an OpenAI-compatible `image_url` content part. */
export const imagePartFromFile = async (
  filePath: string,
  mime?: ImageMime,
  detail?: "auto" | "low" | "high",
): Promise<ImageContentPart> => {
  if (!isNodeRuntime()) {
    throw new GradUsageError("imagePartFromFile reads files from disk and needs Node.js; use imagePart(bytes) in a browser.", "node_only");
  }
  const { readBinaryFile } = await import("./node/files.js");
  return imagePart(await readBinaryFile(filePath), mime, detail);
};

/**
 * Builds an OpenAI-compatible `input_audio` WAV content part from raw WAV bytes, a `data:audio/wav;base64,...` URI,
 * or raw base64-encoded WAV bytes. Rejects non-WAV payloads and remote URLs.
 */
export const audioPart = (source: Uint8Array | string): AudioContentPart => {
  if (typeof source === "string") {
    const trimmed = source.trim();
    const dataUri = AUDIO_DATA_URI_RE.exec(trimmed);
    let b64: string;
    if (dataUri?.[1]) {
      b64 = dataUri[1].replace(/\s+/g, "");
    } else if (URL_SCHEME_RE.test(trimmed)) {
      throw new GradUsageError(
        "Audio must be inline WAV bytes or base64 (not a remote URL or file URI).",
        "invalid_media_uri",
      );
    } else {
      b64 = trimmed.replace(/\s+/g, "");
    }
    let bytes: Uint8Array;
    try {
      bytes = fromBase64(b64);
    } catch {
      throw new GradUsageError("Audio base64 payload is not valid base64.", "invalid_media");
    }
    if (!isWavBytes(bytes)) {
      throw new GradUsageError("Audio payload must be a RIFF/WAVE (.wav) file.", "invalid_media");
    }
    return { type: "input_audio", input_audio: { data: b64, format: "wav" } };
  }
  if (!(source instanceof Uint8Array) || !isWavBytes(source)) {
    throw new GradUsageError("Audio bytes must be a valid RIFF/WAVE (.wav) Uint8Array.", "invalid_media");
  }
  return { type: "input_audio", input_audio: { data: toBase64(source), format: "wav" } };
};

/** Reads a local RIFF/WAVE file (Node.js only) and returns an OpenAI-compatible `input_audio` content part. */
export const audioPartFromFile = async (filePath: string): Promise<AudioContentPart> => {
  if (!isNodeRuntime()) {
    throw new GradUsageError("audioPartFromFile reads files from disk and needs Node.js; use audioPart(bytes) in a browser.", "node_only");
  }
  const { readBinaryFile } = await import("./node/files.js");
  return audioPart(await readBinaryFile(filePath));
};

/** Extracts inline `MediaItem` payloads from OpenAI chat messages in left-to-right appearance order. */
export const extractMedia = (messages: readonly ChatMessage[]): MediaItem[] => {
  const out: MediaItem[] = [];
  for (const msg of messages) {
    const content = msg.content;
    if (!Array.isArray(content)) continue;
    for (const part of content) {
      if (typeof part !== "object" || part === null) continue;
      const p = part as Record<string, unknown>;
      if (p.type === "image_url") {
        const img = p.image_url;
        const url = typeof img === "object" && img !== null ? (img as Record<string, unknown>).url : undefined;
        if (typeof url === "string") {
          const mediaRef = GRAD_MEDIA_URI_RE.exec(url);
          if (mediaRef?.[1]) {
            out.push({ kind: "image", mime: "image/png", mediaId: mediaRef[1] });
          } else {
            const parsed = parseImageDataUri(url);
            out.push({ kind: "image", mime: parsed.mime, data: parsed.data });
          }
        }
      } else if (p.type === "input_audio") {
        const aud = p.input_audio;
        if (typeof aud === "object" && aud !== null) {
          const rec = aud as Record<string, unknown>;
          if (typeof rec.media_id === "string" && MEDIA_ID_RE.test(rec.media_id)) {
            out.push({ kind: "audio", mime: "audio/wav", mediaId: rec.media_id });
          } else if (typeof rec.data === "string") {
            out.push({ kind: "audio", mime: "audio/wav", data: rec.data.replace(/\s+/g, "") });
          }
        }
      }
    }
  }
  return out;
};
