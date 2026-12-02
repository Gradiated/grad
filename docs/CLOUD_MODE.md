# Cloud Mode

Cloud mode configures `grad-server` as the training plane for Gradiated Cloud. Everything described here is inactive unless `AUTH_MODE=cloud`, `BILLING_MODE=cloud`, or a `GRAD_CLOUD_*` variable is set — self-hosted deployments never read these settings.

## Settings

| Setting | Needed for | What it does |
| --- | --- | --- |
| `AUTH_MODE=cloud` | auth | Validates API keys via the Cloud auth view and console JWTs via JWKS. Disables `/v1/keys`. |
| `GRAD_CLOUD_AUTH_DATABASE_URL` | `AUTH_MODE=cloud` | Read-only Postgres URL for the product database (`SELECT` on `auth_principals_v1` only). Verified by `PGSSLROOTCERT` like `DATABASE_URL` ([Postgres TLS](SELF_HOSTING.md#postgres-tls)). |
| `GRAD_CLOUD_JWKS_URL` | `AUTH_MODE=cloud` | Control plane JWKS URL (e.g. `https://cloud.example.com/.well-known/jwks.json`). |
| `GRAD_CLOUD_JWT_ISSUER` | `AUTH_MODE=cloud` | Expected `iss` claim for console and service JWTs. |
| `BILLING_MODE=cloud` | billing | Enables balance checks, price list sync, and usage event export. |
| `GRAD_CLOUD_BILLING_URL` | `BILLING_MODE=cloud` | Internal billing API base URL (`POST /check` and `POST /usage-events`). |
| `GRAD_CLOUD_PRICES_URL` | `BILLING_MODE=cloud` | Full URL for the training/inference price list JSON. |
| `CLOUD_SERVICE_TOKEN` | `BILLING_MODE=cloud`, gateway evals | Bearer token authenticating `grad-server` to the product's internal API. |
| `CLOUD_INTERNAL_API_URL` | gateway evals, the `gradiated` source | Product internal API base URL (`/api/internal/v1/training/...`). |
| `GRAD_CLOUD_TRACES_ENABLED` | the `gradiated` source | Default `false` (`gradiated` sources return `501 source_unavailable`). Set `true` when the product trace-pull endpoint is live. |
| `GRAD_CLOUD_GATEWAY_URL` | evals | OpenAI-compatible inference gateway URL. Required on both API and eval workers (mutually exclusive with `GRAD_INFERENCE_BASE_URL` in Cloud billing mode). |
| `GRAD_CLOUD_GATEWAY_TOKEN` | eval workers | Service credential for the inference gateway (provided to eval workers only). |
| `INTERNAL_PORT` | workspace hooks, pins | ClusterIP-only internal listener port (Helm: `api.internalPort`, Service `<fullname>-internal`). Serves Cloud internal routes and/or lease-token minting. |
| `GRAD_WORKSPACE_PURGE_DELAY_SECONDS` | | Grace period before purging a deleted workspace (default 7 days). |
| `GRAD_CLOUD_INTEGRATIONS` | integrations | Default `false` (grad stores integrations itself). Set `true` once the product serves its integration routes: integrations then live in the main API ([Integrations](#integrations)). |
| `GRAD_CONSOLE_URL` | the console | The console's training pages (e.g. `https://console.example.com/training`; Helm `cloud.consoleUrl`). Adds `console_url` links to runs, trainers, evals, datasets, artifacts, checkpoints and `GET /v1/whoami` (the runs page). `grad ui` and `grad <resource> view` open exactly those links on Cloud, signed in by the browser's console session with no key in the URL. The paths under it live in one place, `consolePath` in `server/api/src/deps.ts`: when the console's routes change, change them there; the CLI builds none. |
| `GRAD_CORS_ORIGINS` | the console | Comma-separated allowed browser origins on `/v1` (`https://host[:port]`; `http` for localhost only). Off by default. |
| `GRAD_SECRETS_KMS_KEY_ID` | secrets | AWS KMS key ID, ARN, or alias for envelope-encrypting integration credentials stored by grad (uses AWS credential chain / Pod Identity; `AWS_ENDPOINT_URL_KMS` overrides endpoint). |

Plain `http://` Cloud URLs are permitted only for loopback and in-cluster Services (`*.svc`, `*.svc.cluster.local`); all other URLs must use `https://`. In Helm, configure these under `cloud.*` and store credentials in the `grad` Secret (`cloud-auth-database-url`, `cloud-service-token`, `cloud-gateway-token`).

## Authentication

Bearer tokens on `/v1` are resolved in order:

1. **Worker credentials** (`static`, `kubernetes`, or `lease`). JWTs matching `GRAD_CLOUD_JWT_ISSUER` bypass worker auth so console traffic never triggers a Kubernetes TokenReview.
2. **Console JWTs** verified locally against `GRAD_CLOUD_JWKS_URL`.
3. **`grad_` API keys** looked up against `auth_principals_v1`.

### API keys (`auth_principals_v1`)

```sql
SELECT api_key_id::text, org_id::text, org_slug, workspace_id::text,
       user_id::text, actor, role, status, scopes, expires_at
  FROM auth_principals_v1 WHERE key_hash = $1   -- sha256(token), bytea
```

- Missing or expired rows return `401`; non-`active` status returns `403 workspace_suspended`.
- Lookups cache for 5 s per replica (revocations apply within 5 s). During an auth DB outage, previously seen keys reuse their last answer for up to 5 min (never past `expires_at`); unseen keys fail closed with `503 auth_unavailable`.

### Console JWTs and roles

- Sent via `Authorization: Bearer` (never cookies). Requires `alg` in `EdDSA`/`ES256`/`RS256` (≥ 2048-bit), `kid`, `iss = GRAD_CLOUD_JWT_ISSUER`, `aud` containing `training`, `sub = user:<id>`, `ws`, `org`, `role` (`admin` \| `member`), and `exp` at most 1 hour ahead. Service JWTs (`sub = service:<name>`) are rejected on the public API.
- JWKS refreshes in the background every 10 min and on unknown `kid` (throttled to 30 s).

| Role | Effective scopes |
| --- | --- |
| `admin` | Full workspace access (`admin`), including secrets and trace sources |
| `member` | `datasets:read/write`, `runs:read/write` (including evals and trainers), `artifacts:read/write`, `sources:read` |

Non-empty `scopes` on a key or JWT further narrow the role's permissions.

## Billing

### Price list

`grad-server` polls `GRAD_CLOUD_PRICES_URL` (with `ETag`) every 5 minutes and keeps the last valid list in memory for up to 24 hours on outage (after 24 h or on a cold boot during an outage, plans, creates, and `/v1/base-models` return `503 billing_unavailable`).

- Only catalog models with a `train:<id>` SKU appear in `/v1/base-models`.
- Eval targets and judges price via `inference:<model>` (missing judge SKUs fail `422 unknown_judge_model`).
- Each run and trainer pins its creation `price_version` and bills at that price for its lifetime.

### Balance checks

`POST {GRAD_CLOUD_BILLING_URL}/check` (`{workspace_id, estimated_amount_nano_usd}`) runs:
- On run, eval, trainer, and resume creation (`403 billing_denied` if refused, `503 billing_unavailable` if unreachable).
- On running heartbeats (cached 30 s per workspace): an exhausted balance checkpoints and stops the run as `stopped_balance` (or parks an active trainer), resumable after top-up. Billing outages never stop active runs.

### Usage export

Training and trainer rows in `grad_usage` export in batches of up to 500 to `POST {GRAD_CLOUD_BILLING_URL}/usage-events`, deduplicated by `event_id` (`amount_nano_usd = (quantity × price_nano_usd_per_mtok + 500000) / 1000000`, capped at `max_cost_usd`).

- On transient failures (5xx/timeouts), rows remain safely in Postgres and retry indefinitely with backoff (15 s–5 min). Monitor `grad_usage_export_lag_seconds`, `grad_usage_export_pending_rows`, and `grad_usage_export_failures_total`.
- On permanent per-row refusals (`422` / `409`), the offending row is parked (`parked_code`, `parked_at`) so the rest of the stream continues exporting, triggering `GradUsageRowsParked`.

### Parked usage rows

Inspect parked rows, resolve the billing-side mismatch (such as a missing SKU or price version), then re-stamp `txid` to re-enqueue them for export:

```sql
SELECT seq, idempotency_key, workspace_id, sku, price_version, parked_code, parked_at
  FROM grad_usage WHERE parked_at IS NOT NULL ORDER BY seq;

-- Re-enqueue all parked rows (or filter with AND seq IN (...)):
UPDATE grad_usage SET parked_code = NULL, parked_at = NULL, txid = pg_current_xact_id()
 WHERE parked_at IS NOT NULL;
```

## Gateway evals

With `GRAD_CLOUD_GATEWAY_URL` set, eval workers send completions to `{GRAD_CLOUD_GATEWAY_URL}/chat/completions` with `Authorization: Bearer <GRAD_CLOUD_GATEWAY_TOKEN>`, `X-Gradiated-Workspace`, `X-Gradiated-Source: eval`, and `X-Gradiated-Eval-Id`.

- **Artifact targets:** creating an eval against an artifact calls `POST {CLOUD_INTERNAL_API_URL}/api/internal/v1/training/eval-versions` to publish an eval-only version (up to 10 min timeout for first-time bundle copy; idempotent per workspace and artifact).
- **Cold pools and rate limits:** workers sleep `Retry-After` and wait in place up to `GRAD_EVAL_CAPACITY_WAIT_SECONDS` (default 720 s), surfacing `waiting_reason` (`capacity_unavailable`, `rate_limited`, or `inference_unavailable`) without storing error outputs or burning attempts.
- **Checkpoint evals:** `recipe.evals` during training is unsupported in Cloud mode (`422 checkpoint_evals_unsupported_on_cloud`); evaluate the final or promoted artifact instead.
- **Billing:** gateway-billed eval rows appear in `/v1/usage` with `billed_by: "gateway"` and are not re-exported by `grad`.

## The internal listener

`INTERNAL_PORT` (Helm: `api.internalPort`, Service `<fullname>-internal`, kept off Ingress and restricted by `networkPolicy.internalIngressFrom`) serves internal product routes authenticated by service JWTs (`sub = service:<name>`, `aud = training`, `ws` matching the path workspace):

| Route | Scope | Behavior |
| --- | --- | --- |
| `GET /internal/v1/workspaces/{ws}/integrations/{id}/usage`, `POST …/rotated` | `integrations:usage`, `integrations:rotated` | Integration integrity on Cloud ([Integrations](#integrations)). |
| `GET /internal/v1/workspaces/{ws}/artifacts/{id}` | `artifacts:read` (or `artifacts:pin`) | Resolves a released artifact for serving: returns `{artifact, object, download_url, expires_at}` (15-min presigned GET), verifying the stored bundle's full-object SHA-256 on every call (`409 artifact_not_servable` for `reference` bundles, `409 artifact_checksum_mismatch` on mismatch). |

## Integrations

With `GRAD_CLOUD_INTEGRATIONS=true` (and `CLOUD_INTERNAL_API_URL`, `CLOUD_SERVICE_TOKEN`), integrations live in the main Gradiated API, next to the workspace, encrypted with its KMS key; grad's database holds none of their credentials. The public `/v1/integrations` API is unchanged: grad proxies it to the main API (the console calls the main API directly). Sources, imports and loggers store the integration's stable id.

grad calls the main API with its service token under `/api/internal/v1/training/workspaces/{ws}/integrations`:

| Route | Use |
| --- | --- |
| `GET …/integrations?provider=&name=&cursor=&limit=`, `GET …/integrations/{id}` | list and look up |
| `POST …/integrations`, `PATCH …/integrations/{id}`, `DELETE …/integrations/{id}` | proxied writes; `PATCH` also records test results (`status`, `last_error`, `last_checked_at`) |
| `POST …/integrations/{id}/resolve` | the credentials, host and allowed hosts, fetched for one use (a sync, an import claim, a train job) and never stored or cached |

Every record carries an opaque `version`, which changes whenever its host or credentials do. Each `PATCH` sends back the version it is based on: for a rotation, the one grad merged the credentials from; for a test result, the one whose credentials were probed. If the host or credentials changed in between, the main API answers `409 integration_changed` and writes nothing. grad then probes a connection test again (up to three times), and returns `409 integration_changed` for an update so the caller can retry. Creates carry a complete credential set, a host change carries credentials (an empty set for a Phoenix or MLflow server without auth), and a test result carries `last_checked_at`; the main API keeps a newer result over an older one.

Integration hosts must be https on Cloud: grad refuses a plain-http host when one is given, and again when it is about to send a credential.

grad checks the destination at the moment it sends a credential: it must be the record's own `host` (grad doesn't trust a wider `allowed_hosts`) and pass grad's URL policy, which blocks private addresses on Cloud. It also runs connection tests itself (the provider clients live there). Any failed call to the main API is transient (unreachable, a 5xx, a 401/403 from a bad service token, a 429, a body that doesn't parse): the sync doesn't count toward a source's 10-failure pause, and grad logs the status. An integration the main API no longer has pauses its sources with "integration deleted".

The main API must keep its side of the contract: integration names never change; `allowed_hosts` is derived from `host`, never set on its own; changing `host` needs a full new set of credentials in the same request; and a host on a private address is refused.

The main API calls grad's internal listener for integrity across the two databases:

| Route | Scope | Behavior |
| --- | --- | --- |
| `GET /internal/v1/workspaces/{ws}/integrations/{id}/usage` | `integrations:usage` | `{used_by}`: the sources, unfinished imports and unfinished runs using it. The main API answers a delete with `409` and this list while it isn't empty. |
| `POST /internal/v1/workspaces/{ws}/integrations/{id}/rotated` | `integrations:rotated` | Resumes the paused sources that use it (after its credentials change); returns `{resumed}`. Idempotent. |

On the switch, grad moves the integrations its own migration created (from workspace secrets) to the main API, keeping their ids, and drops them from its database. The main API takes only complete credential sets and https hosts, so grad doesn't move an integration that lacks them, such as a migrated Langfuse secret holding only a secret key, credentials that went missing, or a plain-http self-hosted tool. Each one is logged as `integration not moved to Cloud`, with its workspace, id, name and the reason, and stays in grad's database until someone connects it again in the console. On Cloud its references resolve to nothing, so its sources pause with "integration deleted".

**Switch without a rolling update.** The first pod with `GRAD_CLOUD_INTEGRATIONS=true` moves the integrations and deletes grad's copies, and any pod still on the old setting then finds none: its source syncs pause as "integration deleted", HF imports fail, and runs lose their loggers. So:

1. Deploy the main API's integration routes. Check that grad's service token can call them, and give the main API's service JWT the `integrations:usage` and `integrations:rotated` scopes.
2. Scale the grad API and every worker to zero (or use a `Recreate` rollout), then start the API with the new setting; the move runs at boot and the pod fails to start while the main API is unreachable.
3. Start the workers.
4. Run `grad sources sync SOURCE` for any source paused during the switch.

Rolling back to a release before migration 0026 can't read integration credentials set after it: roll forward only.

## Secrets on KMS

With `GRAD_SECRETS_KMS_KEY_ID`, each integration's credentials are envelope-encrypted (AES-256-GCM) under a unique KMS data key (`GenerateDataKey` with encryption context `{grad_workspace, grad_secret}`).

- **Key rotation:** KMS automatic rotation works transparently. To migrate to a different KMS key, update `GRAD_SECRETS_KMS_KEY_ID` — background maintenance re-wraps data keys with `ReEncrypt` without re-encrypting ciphertext.
- **Migrating from `GRAD_SECRETS_KEY`:** keep the local key in `GRAD_SECRETS_KEYS_OLD` while setting `GRAD_SECRETS_KMS_KEY_ID`. Existing secrets stay readable and re-seal onto KMS automatically; remove `GRAD_SECRETS_KEYS_OLD` once no rows reference a local key ID.
- **Required IAM permissions:** `kms:GenerateDataKey`, `kms:Decrypt`, and `kms:ReEncrypt*`.

## Browsers (the console)

`GRAD_CORS_ORIGINS` enables cross-origin `/v1` calls from the browser console using bearer tokens (no cookies). For SSE streams (`/v1/runs/{id}/events`), use `fetch` since `EventSource` cannot attach `Authorization` headers.

- **Direct downloads:** `GET /v1/artifacts/{id}/download-url` returns a 15-minute presigned GET URL (`artifacts.download_url` / `downloadUrl` / `grad artifacts download REF --url`).
- **Direct uploads:** browsers PUT directly to the presigned upload URL using the ticket's headers. Configure S3 bucket CORS for the console origin:

```json
[
  {
    "AllowedOrigins": ["https://console.example.com"],
    "AllowedMethods": ["PUT", "GET", "HEAD"],
    "AllowedHeaders": [
      "content-type",
      "content-length",
      "x-amz-checksum-sha256",
      "x-amz-sdk-checksum-algorithm",
      "x-amz-tagging"
    ],
    "ExposeHeaders": ["ETag"],
    "MaxAgeSeconds": 600
  }
]
```
