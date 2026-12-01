import { z } from "@hono/zod-openapi";

import {
  IsoTimestampSchema,
  nullable,
  Sha256HexSchema,
  SlugSchema,
} from "./common.js";

export const ENVIRONMENT_FORMATS = ["harbor", "sandbox"] as const;

export const EnvironmentFormatSchema = z
  .enum(ENVIRONMENT_FORMATS)
  .openapi("EnvironmentFormat", {
    description:
      "Environment bundle format: `harbor` (Harbor task or benchmark suite) or `sandbox` (Dockerfile/Compose workspace).",
  });

export type EnvironmentFormat = z.infer<typeof EnvironmentFormatSchema>;

export const EnvironmentVersionSchema = z
  .string()
  .min(1)
  .max(64)
  .regex(
    /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/,
    "Version must start with an alphanumeric character and contain only letters, digits, '.', '_' or '-'.",
  );

export const EnvironmentTaskMetaSchema = z
  .object({
    name: z.string().min(1),
    instruction_summary: z.string(),
    timeout_s: z.number().positive(),
    cpus: z.number().positive(),
    memory_mb: z.number().int().positive(),
    requires_compose: z.boolean(),
  })
  .openapi("EnvironmentTaskMeta");

export type EnvironmentTaskMeta = z.infer<typeof EnvironmentTaskMetaSchema>;

export const SANDBOX_DRIVERS = [
  "auto",
  "docker",
  "kubernetes",
  "firecracker",
] as const;

export const RemoteEnvironmentOptionsSchema = z
  .strictObject({
    driver: z.enum(SANDBOX_DRIVERS).optional().openapi({
      description:
        "Sandbox daemon driver (`auto`, `docker`, `kubernetes`, `firecracker`).",
    }),
    max_turns: z.number().int().min(1).max(256).optional().openapi({
      description: "Maximum multi-turn tool iterations per task rollout.",
    }),
    tools: z.enum(["coding", "bash"]).optional().openapi({
      description:
        "Built-in agent tool profile: `coding` (bash + file/search tools) or `bash` only.",
    }),
    harness_cmd: z.string().min(1).max(4000).optional().openapi({
      description:
        "Optional external agent harness command executed inside the sandbox instead of the built-in tool loop.",
    }),
    timeout_s: z.number().int().min(1).max(86_400).optional().openapi({
      description: "Per-task rollout timeout override in seconds.",
    }),
  })
  .openapi("RemoteEnvironmentOptions");

export type RemoteEnvironmentOptions = z.infer<
  typeof RemoteEnvironmentOptionsSchema
>;

export const CreateEnvironmentRequestSchema = z
  .strictObject({
    name: SlugSchema.openapi({
      description: "Environment name slug (unique per workspace with version).",
    }),
    version: EnvironmentVersionSchema.optional().openapi({
      description:
        "Optional version tag; auto-increments `v1`, `v2`, ... when omitted.",
    }),
    format: EnvironmentFormatSchema.optional(),
    upload_id: Sha256HexSchema.optional().openapi({
      description:
        'Staged `.tar.gz` bundle uploaded via `POST /v1/uploads` (`purpose: "environment_bundle"`, max 64 MiB). Mutually exclusive with `bundle_tar_gz_b64`.',
    }),
    bundle_tar_gz_b64: z.string().min(1).optional().openapi({
      description:
        "Base64-encoded gzipped tar archive for small inline uploads (max 2 MiB decoded). Prefer `upload_id` for larger bundles; mutually exclusive with `upload_id`.",
    }),
    default_spec: z.record(z.string(), z.unknown()).optional().openapi({
      description:
        "Optional default sandbox spec overrides (cpus, memory_mb, network, env, workdir, etc.).",
    }),
  })
  .refine((v) => Boolean(v.upload_id) !== Boolean(v.bundle_tar_gz_b64), {
    message: "Provide exactly one of 'upload_id' or 'bundle_tar_gz_b64'.",
  })
  .openapi("CreateEnvironmentRequest");

export type CreateEnvironmentRequest = z.infer<
  typeof CreateEnvironmentRequestSchema
>;

export const EnvironmentSchema = z
  .object({
    id: z.string().min(1).openapi({
      description: "Environment id (`env_` and 24 hex characters).",
    }),
    workspace_id: z.string().min(1),
    name: SlugSchema,
    version: z.string().min(1),
    format: EnvironmentFormatSchema,
    bundle_sha256: Sha256HexSchema,
    bundle_bytes: z.number().int().min(0),
    task_count: z.number().int().min(0),
    tasks_meta: z.array(EnvironmentTaskMetaSchema),
    default_spec: z.record(z.string(), z.unknown()),
    requires_compose: z.boolean(),
    created_at: IsoTimestampSchema,
    bundle_url: nullable(z.string()).optional().openapi({
      description:
        "Short-lived presigned bundle download URL (returned only when `include_bundle_url=true`).",
    }),
  })
  .openapi("Environment");

export type Environment = z.infer<typeof EnvironmentSchema>;

export const DeleteEnvironmentResponseSchema = z
  .object({
    id: z.string().min(1),
    deleted: z.boolean(),
  })
  .openapi("DeleteEnvironmentResponse");

export type DeleteEnvironmentResponse = z.infer<
  typeof DeleteEnvironmentResponseSchema
>;
