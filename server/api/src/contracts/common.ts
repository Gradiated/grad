import { z } from "@hono/zod-openapi";

import { closest } from "../errors.js";

type Shape = Readonly<Record<string, z.core.$ZodType>>;

/** The object shapes a field's schema accepts, through optional, default, union, ... */
const shapesOf = (schema: z.core.$ZodType | undefined): Shape[] => {
  const def = schema?._zod.def;
  switch (def?.type) {
    case "object":
      return [(def as z.core.$ZodObjectDef).shape];
    case "optional":
    case "nullable":
    case "default":
    case "prefault":
    case "readonly":
    case "nonoptional":
    case "catch":
      return shapesOf((def as z.core.$ZodOptionalDef).innerType);
    case "pipe":
      return shapesOf((def as z.core.$ZodPipeDef).in);
    case "union":
      return (def as z.core.$ZodUnionDef).options.flatMap(shapesOf);
    default:
      return [];
  }
};

/**
 * The field an unknown key in `shape` most likely meant: one of its own, or
 * one a level down (`merge_on_export` in a recipe: `adapter.merge_on_export`).
 */
const meantField = (key: string, shape: Shape): string | undefined => {
  const nested = Object.entries(shape).flatMap(([field, schema]) =>
    shapesOf(schema).flatMap((inner) =>
      Object.keys(inner).map((k) => [`${field}.${k}`, k] as const),
    ),
  );

  return closest(key, [...Object.keys(shape), ...nested]);
};

/**
 * Request bodies are strict: an unknown key is a 422 naming the key and the
 * field it most likely meant, else the fields there are (`issuesOf` puts a
 * single key in the path). No "; " in the text: the SDKs split on it.
 */
z.config({
  customError: (issue) => {
    if (issue.code !== "unrecognized_keys") return undefined;
    const shape = shapesOf(issue.inst as z.core.$ZodType | undefined)[0] ?? {};
    const keys = issue.keys.map((key) => ({
      key,
      meant: meantField(key, shape),
    }));
    const fields = keys.some((k) => !k.meant)
      ? ` (fields here: ${Object.keys(shape).join(", ")})`
      : "";
    const [only] = keys;
    if (keys.length === 1 && only) {
      return only.meant
        ? `unknown field (did you mean '${only.meant}'?)`
        : `unknown field${fields}`;
    }

    return `unknown fields ${keys
      .map((k) => `'${k.key}'${k.meant ? ` (did you mean '${k.meant}'?)` : ""}`)
      .join(", ")}${fields}`;
  },
});

export const MODALITIES = ["text", "image", "audio"] as const;

export const ModalitySchema = z.enum(MODALITIES).openapi("Modality", {
  description:
    "Input modality supported by a model (`text`, `image`, `audio`).",
});

export type Modality = z.infer<typeof ModalitySchema>;

export const REASONING_EFFORTS = ["low", "medium", "xhigh"] as const;

export const ReasoningEffortSchema = z
  .enum(REASONING_EFFORTS)
  .openapi("ReasoningEffort", {
    description:
      "Reasoning effort level for chat templates that support it (e.g. `qwen3.8@1`: `low`, `medium`, `xhigh`; template default when omitted).",
  });

export type ReasoningEffort = z.infer<typeof ReasoningEffortSchema>;

export const SlugSchema = z
  .string()
  .min(1)
  .max(64)
  .regex(/^[a-z0-9][a-z0-9._-]{0,63}$/);

export const ModelIdSchema = z
  .string()
  .min(1)
  .max(160)
  .transform((value) => value.trim().toLowerCase());

export const IsoTimestampSchema = z.string().datetime({ offset: true });

export const Sha256HexSchema = z
  .string()
  .regex(/^[0-9a-f]{64}$/, "Must be a lowercase hex SHA-256 digest.");

/** At most this many ids of each kind in `used_by`; `count` is the total. */
export const MAX_USED_BY_IDS = 100;

export const IntegrationUsageSchema = z
  .object({
    count: z
      .number()
      .int()
      .min(0)
      .openapi({
        description: `Everything that uses the integration: sources, plus imports and runs that have not finished. At most ${MAX_USED_BY_IDS} of each kind are listed.`,
      }),
    sources: z
      .array(z.object({ id: z.string().min(1), dataset: z.string().min(1) }))
      .openapi({ description: "Sources syncing through it." }),
    imports: z
      .array(z.object({ id: z.string().min(1) }))
      .openapi({ description: "Queued or running HF imports." }),
    runs: z
      .array(z.object({ id: z.string().min(1), name: z.string().min(1) }))
      .openapi({ description: "Queued or running runs logging through it." }),
  })
  .openapi("IntegrationUsage");

export type IntegrationUsage = z.infer<typeof IntegrationUsageSchema>;

export const ProblemSchema = z
  .object({
    type: z.string().url(),
    title: z.string().min(1).max(200),
    status: z.number().int().min(400).max(599),
    detail: z.string().min(1).max(4000),
    code: z.string().min(1).max(80),
    request_id: z.string().min(1),
    // 409 integration_in_use: what still uses the integration.
    used_by: IntegrationUsageSchema.optional(),
    integrations: z.array(z.string()).optional().openapi({
      description:
        "422 integration_ambiguous: the integrations to choose from (pass one as `integration`).",
    }),
  })
  .openapi("Problem");

export const MAX_PAGE_LIMIT = 200;

/**
 * `limit` query parameter of a list endpoint: values above `max` are clamped
 * to `max` (never a 422), values below 1 are rejected. The documented
 * `maximum` is what codegen emits as each SDK's page-size constant.
 */
export const pageLimitSchema = (max: number, fallback: number) =>
  z.coerce
    .number()
    .int()
    .min(1)
    .default(fallback)
    .transform((value) => Math.min(value, max))
    .openapi({
      type: "integer",
      minimum: 1,
      maximum: max,
      default: fallback,
      description: `Page size (default ${fallback}). Values above ${max} are clamped to ${max}.`,
    });

export const PageQuerySchema = z.object({
  limit: pageLimitSchema(MAX_PAGE_LIMIT, 50),
  cursor: z.string().min(1).max(512).optional(),
});

/**
 * `schema` or null. A registered (named) schema's own `.nullable()` makes the
 * generator mark the whole component nullable (or emit an `allOf` with null that
 * no value matches), so every use of it in the SDKs reads `T | null`. A union
 * keeps the null at this use: `anyOf: [{$ref}, {type: "null"}]`.
 */
export const nullable = <T extends z.ZodType>(schema: T) =>
  z.union([schema, z.null()]);

/** `?status=queued,running`: a comma-separated subset of `values`. */
export const statusFilterSchema = <
  const T extends readonly [string, ...string[]],
>(
  values: T,
) =>
  z
    .string()
    .max(200)
    .transform((s) => [
      ...new Set(
        s
          .split(",")
          .map((v) => v.trim())
          .filter(Boolean),
      ),
    ])
    .pipe(z.array(z.enum(values)).min(1))
    .optional()
    .openapi({
      type: "string",
      example: values.slice(0, 2).join(","),
      description: `Only these statuses, comma-separated: ${values.join(", ")}.`,
    });

/** `?q=`: a case-insensitive substring of the name, or an exact id. */
export const SearchQuerySchema = z
  .string()
  .trim()
  .min(1)
  .max(200)
  .optional()
  .openapi({
    description:
      "Only items whose name contains this text (any case), or whose id is exactly this.",
  });

export const NextCursorSchema = z.string().nullable().openapi({
  description:
    "Pass back as `cursor` for the next page; null on the last page (every list endpoint).",
});

export const pageOf = <T extends z.ZodType>(item: T) =>
  z.object({
    data: z.array(item),
    next_cursor: NextCursorSchema,
  });

export const ChatMessageSchema = z
  .looseObject({
    role: z.enum(["system", "user", "assistant", "tool"]),
    content: z
      .union([z.string(), z.array(z.record(z.string(), z.unknown()))])
      .nullable()
      .optional(),
    reasoning_content: z.string().optional(),
    tool_calls: z.array(z.record(z.string(), z.unknown())).optional(),
    tool_call_id: z.string().optional(),
    name: z.string().optional(),
    train: z.boolean().optional(),
  })
  .openapi("ChatMessage");

export type ChatMessage = z.infer<typeof ChatMessageSchema>;

export const messageText = (message: ChatMessage): string => {
  const { content } = message;
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";

  return content
    .map((part) => (typeof part.text === "string" ? part.text : ""))
    .join("");
};

/** Bounds for checkpoint TTLs: 5 minutes to 90 days. */
export const MIN_CHECKPOINT_TTL_S = 300;
export const MAX_CHECKPOINT_TTL_S = 7_776_000;
/** Max serialized UTF-8 JSON size for user checkpoint metadata (16 KiB). */
export const MAX_CHECKPOINT_METADATA_BYTES = 16 * 1024;

export const CheckpointTtlSchema = z
  .number()
  .int()
  .min(MIN_CHECKPOINT_TTL_S)
  .max(MAX_CHECKPOINT_TTL_S);

export const CheckpointMetadataSchema = z
  .record(z.string(), z.unknown())
  .refine(
    (m) =>
      Buffer.byteLength(JSON.stringify(m), "utf8") <=
      MAX_CHECKPOINT_METADATA_BYTES,
    {
      message: "Checkpoint metadata must be at most 16 KiB serialized JSON.",
    },
  );
