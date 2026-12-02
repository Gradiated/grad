import { z } from "@hono/zod-openapi";

import {
  IntegrationUsageSchema,
  IsoTimestampSchema,
  SlugSchema,
} from "./common.js";

export {
  IntegrationUsageSchema,
  MAX_USED_BY_IDS,
  type IntegrationUsage,
} from "./common.js";

/** Tools a workspace can connect: trace sources, the HF Hub, training loggers. */
export const INTEGRATION_PROVIDERS = [
  "langfuse",
  "langsmith",
  "braintrust",
  "posthog",
  "huggingface",
  "wandb",
  "mlflow",
] as const;

export type IntegrationProvider = (typeof INTEGRATION_PROVIDERS)[number];

/**
 * Providers grad no longer supports. The API refuses them, but a self-hosted
 * server may still hold integrations and sources of one: those read back
 * failing or paused, and can only be removed.
 */
export const REMOVED_PROVIDERS = { phoenix: "Arize Phoenix" } as const;

export type RemovedProvider = keyof typeof REMOVED_PROVIDERS;

/** A provider as a stored row may hold it. */
export type StoredIntegrationProvider = IntegrationProvider | RemovedProvider;

export const isRemovedProvider = (
  provider: string,
): provider is RemovedProvider => Object.hasOwn(REMOVED_PROVIDERS, provider);

/** Why a stored integration or source of a removed provider can't be used. */
export const providerRemovedMessage = (provider: RemovedProvider): string =>
  `${REMOVED_PROVIDERS[provider]} support was removed from grad.`;

export const IntegrationProviderSchema = z
  .enum(INTEGRATION_PROVIDERS)
  .openapi("IntegrationProvider");

/** Credential fields, by their wire names. */
export const CREDENTIAL_FIELDS = [
  "public_key",
  "secret_key",
  "api_key",
  "personal_api_key",
  "token",
] as const;

export type CredentialField = (typeof CREDENTIAL_FIELDS)[number];

/** Typed credentials, by wire field name; never returned by any endpoint. */
export type Credentials = { [K in CredentialField]?: string | undefined };

export const MAX_CREDENTIAL_BYTES = 8 * 1024;

const credential = (description: string) =>
  z
    .string()
    .min(1)
    .refine((v) => Buffer.byteLength(v, "utf8") <= MAX_CREDENTIAL_BYTES, {
      message: `Credential values are limited to ${MAX_CREDENTIAL_BYTES} bytes.`,
    })
    .optional()
    .openapi({ description });

export const IntegrationCredentialsSchema = z
  .strictObject({
    public_key: credential("Langfuse public key (`pk-lf-...`)."),
    secret_key: credential("Langfuse secret key (`sk-lf-...`)."),
    api_key: credential("LangSmith, Braintrust or W&B API key."),
    personal_api_key: credential("PostHog personal API key (`phx_...`)."),
    token: credential(
      "Hugging Face access token; MLflow tracking-server bearer token (optional).",
    ),
  })
  .openapi("IntegrationCredentials", {
    description:
      "Write-only: stored encrypted and never returned. Each provider takes its own fields: langfuse `public_key` + `secret_key`; langsmith, braintrust and wandb `api_key`; posthog `personal_api_key`; huggingface `token`; mlflow `token` (optional). Any other field is 422 integration_credentials_invalid.",
  });

const HOST_DESCRIPTION =
  "The provider's base URL (https). Defaults to its public host: https://cloud.langfuse.com, https://api.smith.langchain.com, https://api.braintrust.dev, https://us.posthog.com, https://huggingface.co, https://api.wandb.ai. Required for mlflow (the tracking URI). Credentials are only ever sent to this host.";

export const CreateIntegrationRequestSchema = z
  .strictObject({
    provider: IntegrationProviderSchema,
    name: SlugSchema.optional().openapi({
      description:
        "Unique per workspace; how sources, imports and loggers refer to it. Default: the provider (`langfuse`), then `langfuse-2`, `langfuse-3`, ...",
      example: "langfuse-prod",
    }),
    host: z.string().max(2048).optional().openapi({
      description: HOST_DESCRIPTION,
      example: "https://cloud.langfuse.com",
    }),
    credentials: IntegrationCredentialsSchema.optional(),
  })
  .openapi("CreateIntegrationRequest");

export const UpdateIntegrationRequestSchema = z
  .strictObject({
    host: z
      .string()
      .max(2048)
      .nullable()
      .optional()
      .openapi({
        description: `${HOST_DESCRIPTION} Null resets it to the provider's public host. Changing the host of an integration that holds credentials needs every credential again, in this request.`,
      }),
    credentials: IntegrationCredentialsSchema.optional(),
  })
  .openapi("UpdateIntegrationRequest", {
    description:
      "Changes the host or rotates credentials; the status returns to `pending`. Credential fields left out keep their value (send only `secret_key` to rotate a Langfuse secret key). Rotating resumes every paused source that uses the integration.",
  });

export const IntegrationStatusSchema = z
  .enum(["pending", "active", "failing"])
  .openapi("IntegrationStatus", {
    description:
      "`pending`: not verified yet (created or changed since its last connection test). `active`: the last connection test passed. `failing`: it failed (`last_error` says why).",
  });

export type IntegrationStatus = z.infer<typeof IntegrationStatusSchema>;

export const IntegrationSchema = z
  .object({
    id: z.string().min(1).openapi({
      description:
        "Opaque id: `int_…` on a self-hosted server, a UUID on Gradiated Cloud. Never parse it.",
    }),
    workspace_id: z.string().min(1),
    name: SlugSchema,
    provider: IntegrationProviderSchema,
    host: z.string().min(1).openapi({
      description: "Where its credentials go: the provider's base URL.",
    }),
    status: IntegrationStatusSchema,
    last_error: z.string().nullable().openapi({
      description: "Why the last connection test failed (null otherwise).",
    }),
    last_checked_at: IsoTimestampSchema.nullable().openapi({
      description: "When the connection was last tested.",
    }),
    used_by: IntegrationUsageSchema,
    created_at: IsoTimestampSchema,
    updated_at: IsoTimestampSchema,
  })
  .openapi("Integration", {
    description:
      "A connection to a provider (Langfuse, Hugging Face, W&B, ...), used by sources, HF imports and training loggers. Its credentials are write-only.",
  });

export type Integration = z.infer<typeof IntegrationSchema>;

export const IntegrationNameParamSchema = z.object({ name: SlugSchema });

export const ListIntegrationsQuerySchema = z.object({
  // Only integrations of this provider.
  provider: z.enum(INTEGRATION_PROVIDERS).optional(),
});

/**
 * The reference a source, import or logger takes: an integration name.
 * Optional where a default applies (the workspace's only integration of
 * that provider).
 */
export const IntegrationRefSchema = SlugSchema.openapi({
  description:
    "Name of the integration to use. Optional when the workspace has exactly one integration of the provider; with several, 422 integration_ambiguous lists them.",
  example: "langfuse",
});
