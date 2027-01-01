# Integrations and sources

An **integration** is a workspace's connection to a provider: Langfuse, LangSmith, Braintrust, PostHog, Hugging Face, Weights & Biases or MLflow. You connect a provider once, then use the integration for:

- **trace sources** (Langfuse, LangSmith, Braintrust, PostHog): an integration plus one dataset, filters, a schedule and sampling. One integration can feed many datasets.
- **Hugging Face imports** of private or gated datasets and artifacts.
- **training loggers** (W&B, MLflow) for self-hosted managed workers.

Cloud training reports metrics to Grad only. W&B and MLflow export is paused. Cloud still validates any logger integrations you specify.

Credentials are write-only. They are stored encrypted, sent only to the integration's host, and never returned by any endpoint, SDK or CLI command.

## Connect a provider

From the CLI, `--from-env` reads the variables you already set for the provider's own SDK, and `add` tests the connection:

```bash
export LANGFUSE_PUBLIC_KEY=pk-lf-...  LANGFUSE_SECRET_KEY=sk-lf-...
grad integrations add langfuse --from-env
grad sources add my-dataset --from langfuse
```

Without flags, `grad integrations add PROVIDER` prompts for each credential with hidden input; it also reads them from stdin. Credentials are never command-line arguments.

```bash
grad integrations list
grad integrations get langfuse
grad integrations test langfuse
grad integrations update langfuse     # rotate credentials (prompts), or --host to move it
grad integrations rm langfuse
```

From the TypeScript SDK (the other SDKs use the same names):

```ts
const lf = await grad.integrations.create({
  provider: "langfuse",
  name: "langfuse-prod",
  credentials: { publicKey, secretKey },
});
await lf.test();

const dataset = await grad.datasets.get("support-prod");
await dataset.addSource({
  integration: "langfuse-prod", // optional when it's the workspace's only Langfuse integration
  filters: { tags: ["prod"], has_feedback: true },
  schedule: "*/15 * * * *",
});

await grad.datasets.fromHf("org/private-set", { integration: "hf" });
loggers.wandb({ project: "rl", integration: "wandb" });

await grad.integrations.update("langfuse-prod", { credentials: { secretKey: newKey } });
```

Over HTTP: `POST /v1/integrations`, `GET /v1/integrations`, `GET|PATCH|DELETE /v1/integrations/{name}` and `POST /v1/integrations/{name}/test` ([spec/openapi.yaml](../spec/openapi.yaml)).

## Providers

| Provider | Credentials | Host | `--from-env` reads |
| --- | --- | --- | --- |
| `langfuse` | `publicKey`, `secretKey` | `https://cloud.langfuse.com` | `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` or `LANGFUSE_BASE_URL` |
| `langsmith` | `apiKey` | `https://api.smith.langchain.com` | `LANGSMITH_API_KEY`, `LANGSMITH_ENDPOINT` |
| `braintrust` | `apiKey` | `https://api.braintrust.dev` | `BRAINTRUST_API_KEY` |
| `posthog` | `personalApiKey` | `https://us.posthog.com` | `POSTHOG_PERSONAL_API_KEY`, `POSTHOG_HOST` |
| `huggingface` | `token` | `https://huggingface.co` (fixed) | `HF_TOKEN` |
| `wandb` | `apiKey` | `https://api.wandb.ai` | `WANDB_API_KEY` |
| `mlflow` | `token` (optional) | required: the tracking URI | `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_TOKEN` |

The wire names are snake_case (`public_key`, `secret_key`, `api_key`, `personal_api_key`, `token`). A self-hosted Langfuse, LangSmith, PostHog or W&B server takes its URL as `host`.

## Names and defaults

`name` is unique per workspace and defaults to the provider (`langfuse`, then `langfuse-2`, ...). Sources, imports and loggers name the integration they use, and may leave it out:

- exactly one integration of that provider: it is used;
- none: Hugging Face imports read public repos; anything that needs credentials fails with `422 integration_required`;
- several: `422 integration_ambiguous`, whose problem body lists them in `integrations`.

The server stores a stable integration id with each source, import and logger, so a deleted and recreated integration with the same name is not picked up by older references.

## Status, rotation and paused sources

Each integration has a `status`: `pending` until it is verified (after it was created or changed), then `active` or `failing` after a connection test (`last_error`, `last_checked_at`). `test` makes one cheap authenticated call to the provider.

A source pauses after 10 failed syncs in a row. Rotating the integration's credentials (`grad integrations update NAME`) resumes every paused source that uses it; `grad sources sync ID` resumes one source. If an integration a source uses is gone, the source pauses with "integration deleted".

Changing the host of an integration that holds credentials needs every credential again in the same request, so a host change can't send stored credentials somewhere new.

## Deleting

`DELETE /v1/integrations/{name}` answers `409 integration_in_use` while anything uses it. The problem body's `used_by` lists the sources (with their datasets), the unfinished imports and the unfinished runs that log through it. Every `Integration` also carries `used_by`.

## Removed providers

Arize Phoenix is no longer supported. Creating a `phoenix` integration is a `422` (an unknown provider), and so is a `phoenix` source (`422 source_provider_removed`). A self-hosted server that still holds Phoenix integrations or sources from an earlier release keeps them readable so you can remove them: the integration reads back `failing`, and testing or updating it is `422 integration_provider_removed`. The source reads back `paused` with a `paused_reason` that says Phoenix support was removed, and syncing or updating it is `422 source_provider_removed`. Remove the sources (`grad sources rm ID`; their datasets and versions stay), then the integration (`grad integrations rm NAME`).

## Permissions

`integrations:read` lists and reads integrations; `integrations:write` creates, tests, rotates and deletes them. These replace the `secrets:read` and `secrets:write` scopes.

## Where credentials live

- **Self-hosted:** in grad's PostgreSQL, sealed with `GRAD_SECRETS_KEY` or AWS KMS ([SELF_HOSTING.md](SELF_HOSTING.md), [CLOUD_MODE.md](CLOUD_MODE.md#secrets-on-kms)). If the keys are missing or invalid, operations that store or read credentials return `503 secrets_unavailable`.
- **Gradiated Cloud:** in the main Gradiated API, next to the workspace; grad keeps none ([CLOUD_MODE.md](CLOUD_MODE.md#integrations)).

The API is the same in both modes.

## Upgrading from workspace secrets

The migration turns every workspace secret that a source, Hugging Face import or logger referenced into an integration (named after the secret, with the provider and host of the record that used it) and rewrites the references. A secret nothing referenced is reported in the migration log rather than guessed, since its provider is unknown: recreate it with `grad integrations add`. `/v1/secrets`, `grad secrets` and the SDKs' `secrets` resources are gone.
