import { z } from "@hono/zod-openapi";

import {
  IsoTimestampSchema,
  ModalitySchema,
  nullable,
  SlugSchema,
} from "./common.js";
import { RecipeKindSchema } from "./runs.js";

export const WORKSPACE_SCOPES = [
  "admin",
  "datasets:read",
  "datasets:write",
  "runs:read",
  "runs:write",
  "artifacts:read",
  "artifacts:write",
  "artifacts:pin",
  "integrations:read",
  "integrations:write",
  "sources:read",
  "sources:write",
  "deployments:write",
  "feedback:write",
  "env:serve",
] as const;

/** Platform scopes are never implied by `admin` and cannot be minted via `/v1/keys`. */
export const PLATFORM_SCOPES = ["trainer:worker"] as const;

export const ApiKeyScopeSchema = z
  .enum(WORKSPACE_SCOPES)
  .openapi("ApiKeyScope", {
    description:
      "`x:write` implies `x:read`; `admin` implies every workspace scope. `artifacts:pin`, `deployments:write`, `feedback:write` and `env:serve` are Gradiated Cloud or compatibility scopes: grad-server accepts them on a key but none of its public endpoints checks them.",
  });

export type ApiKeyScope = z.infer<typeof ApiKeyScopeSchema>;

export type PlatformScope = (typeof PLATFORM_SCOPES)[number];

export type Scope = ApiKeyScope | PlatformScope;

export const CreateApiKeyRequestSchema = z
  .strictObject({
    name: SlugSchema.openapi({ description: "Key name." }),
    scopes: z.array(ApiKeyScopeSchema).min(1).openapi({
      description:
        "The scopes the key gets (at least one); a `:write` scope includes its `:read`, and `admin` includes every workspace scope.",
    }),
  })
  .openapi("CreateApiKeyRequest");

export const ApiKeySchema = z
  .object({
    id: z
      .string()
      .min(1)
      .openapi({ description: "Key id (`key_` and 24 hex characters)." }),
    workspace_id: z.string().min(1),
    name: SlugSchema.openapi({ description: "Key name." }),
    prefix: z.string().min(1).openapi({
      description: "The first 12 characters of the secret, to tell keys apart.",
    }),
    scopes: z.array(ApiKeyScopeSchema).openapi({
      description:
        "What the key may do; a `:write` scope includes its `:read`, and `admin` includes every workspace scope.",
    }),
    created_at: IsoTimestampSchema,
    revoked_at: IsoTimestampSchema.nullable().openapi({
      description: "When the key was revoked; null while it works.",
    }),
  })
  .openapi("ApiKey");

export type ApiKey = z.infer<typeof ApiKeySchema>;

export const CreatedApiKeySchema = z
  .object({
    key: ApiKeySchema,
    secret: z.string().openapi({
      description:
        "The full key (`grad_` and 48 hex characters). Shown only in this response.",
    }),
  })
  .openapi("CreatedApiKey");

export const TrainableModelSchema = z
  .object({
    id: z.string().min(1).max(160),
    hf_repo: z.string().min(1).max(200).nullable(),
    family: z.enum(["llm", "encoder"]),
    modalities: z.array(ModalitySchema).min(1).openapi({
      description:
        "Input modalities the model accepts (`text`, `image`, `audio`).",
    }),
    adapters: z.array(
      z.enum(["lora", "prefix_kv", "frozen_head", "encoder_full"]),
    ),
    recipes: z.array(RecipeKindSchema),
    default_for: z.array(RecipeKindSchema),
    price_per_million_tokens_usd: z.number().positive(),
    max_context_tokens: z.number().int().positive(),
    template_revision: z.string().min(1),
    calibrated_lrs: z.record(z.string(), z.number().positive()),
    min_gpu_memory_gb: z.number().positive().nullable().openapi({
      description:
        "GPU memory (GB) training this base needs at the recipe defaults, measured on an H100 80 GB. v0 trains on one GPU, and runs.plan refuses (422 model_exceeds_gpu_memory) a run that needs more than 80 GB. Null when unknown.",
    }),
    default_pooling: z.enum(["mean", "cls", "last_token"]).optional().openapi({
      description:
        "Encoder models only: native pooling mode used when recipe.pool is omitted ('cls' for BGE, 'mean' for mean-pooled encoders, 'last_token' for causal-architecture encoders).",
    }),
  })
  .openapi("TrainableModel");

export type TrainableModel = z.infer<typeof TrainableModelSchema>;

export const DeploymentModeSchema = z
  .enum(["cloud", "self-hosted"])
  .openapi("DeploymentMode", {
    description:
      "Whether this server is Gradiated Cloud (`cloud`) or a self-hosted deployment (`self-hosted`).",
  });

export type DeploymentMode = z.infer<typeof DeploymentModeSchema>;

export const WhoamiCapabilitiesSchema = z
  .object({
    inference_evals: z.boolean().openapi({
      description:
        "Whether server-side evals, LLM judges, and prompt-labeling evals are enabled on this server.",
    }),
  })
  .openapi("WhoamiCapabilities");

export const WhoamiResponseSchema = z
  .object({
    workspace_id: z.string().min(1).openapi({
      description: "Authenticated workspace id.",
    }),
    workspace_name: nullable(z.string().min(1)).openapi({
      description: "Workspace display name when available, else null.",
    }),
    auth_kind: z.string().min(1).openapi({
      description:
        'How the request authenticated (e.g. `"api_key"`, `"session"`, `"dev"`, `"worker"`).',
    }),
    deployment_mode: DeploymentModeSchema,
    capabilities: WhoamiCapabilitiesSchema,
    console_url: nullable(z.string()).optional().openapi({
      description:
        "Base URL of the web console's training pages (GRAD_CONSOLE_URL), or null when unset. Resource pages sit under it as in grad's own web UI: `/runs/{id}`, `/trainers/{id}`, `/datasets/{name}`, `/evals/{id}`, `/artifacts/{id}`. `grad <resource> view` opens these on Gradiated Cloud.",
    }),
  })
  .openapi("WhoamiResponse");

export type WhoamiResponse = z.infer<typeof WhoamiResponseSchema>;
