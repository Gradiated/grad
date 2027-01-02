# Cloud Mode

Cloud mode configures `grad-server` as the training plane for Gradiated Cloud. Everything described here is inactive unless `AUTH_MODE=cloud`, `BILLING_MODE=cloud`, or a `GRAD_CLOUD_*` variable is set - self-hosted deployments never read these settings.

## Settings

| Setting | Needed for | What it does |
| --- | --- | --- |
| `AUTH_MODE=cloud` | auth | Validates API keys via a Cloud key lookup and `grada_` access tokens via JWKS and a membership lookup. `/v1/keys` manages product API keys ([API keys from the CLI](#api-keys-from-the-cli)). |
| `GRAD_CLOUD_AUTH_DATABASE_URL` | `AUTH_MODE=cloud` | Postgres URL for the product database. The `grad_auth_reader` role needs schema usage and `EXECUTE` on the two lookup functions below. Verified by `PGSSLROOTCERT` like `DATABASE_URL` ([Postgres TLS](SELF_HOSTING.md#postgres-tls)). |
| `GRAD_CLOUD_AUTH_POOL_SIZE` | Optional | Maximum product auth connections per API process (1–10, default 10 when unset or blank). Set this in Helm with `api.env.GRAD_CLOUD_AUTH_POOL_SIZE: "1"`. Budget for all replicas, including surge and draining pods, against the shared role limit. Startup validates the size. Connections open lazily. Cloud lookups use transaction-local PostgreSQL limits of 2.5s per statement and 3s idle in a transaction. The client also enforces a 3s deadline for the whole transaction after checkout. Timeouts return 503. A disconnected request retains its slot until cleanup completes or the deadline expires. Only connections without confirmed cleanup are discarded. This leaves the main database pool unchanged. |
| `GRAD_CLOUD_JWKS_URL` | `AUTH_MODE=cloud` | The product API's JWKS (`/api/auth/jwks`) for logins, service tokens and product-issued delegation. |
| `GRAD_CLOUD_MCP_ISSUER_MODE` | Optional | `off` (default) accepts MCP delegation only from the product API. `compat` accepts either issuer during migration. `private-only` requires the private issuer for MCP delegation. |
| `GRAD_CLOUD_MCP_JWKS_FILE` | `compat` or `private-only` | Absolute path to a read-only mount of the private issuer's public ES256 JWKS. Omit in `off` mode. Invalid configurations fail startup. |
| `GRAD_CLOUD_JWT_ISSUER` | `AUTH_MODE=cloud` | Expected `iss` claim (the product API's URL, e.g. `https://api.gradiated.com`). |
| `GRAD_CLOUD_TRAINING_AUDIENCE` | `AUTH_MODE=cloud` | The `aud` of access tokens for grad, its resource URI. Default: `GRAD_CLOUD_JWT_ISSUER`. |
| `GRAD_CLOUD_USER_CLIENTS` | `AUTH_MODE=cloud` | Comma-separated client IDs for direct user tokens. When unset, grad-server allows `grad-cli` and `gradiated-console`. An explicitly empty environment variable rejects all direct clients. Helm omits the variable when `cloud.userClients` is empty. MCP delegation is checked separately. |
| `GRAD_CLOUD_TOKEN_URL` | service tokens | The product API's OAuth token endpoint, on its private in-cluster training listener, because the product accepts a service-account assertion only there: `http://api-training-internal.gradiated.svc:3005/api/auth/oauth2/token`. grad-server gets a client-credentials token there for every call to the product's internal API, one scope per call, on the internal resource `GRAD_CLOUD_INTERNAL_AUDIENCE` (see [Service tokens to the product](#service-tokens-to-the-product)). `BILLING_MODE=cloud` requires it. By default it also exchanges a first-party user's token (`grad-cli`, the console) there for a delegated one (`models:read` for deployment reads, `models:deploy` for model changes, `playground:issue` for playground credentials, `keys:manage` for `/v1/keys`). Set with `GRAD_CLOUD_CLIENT_ASSERTION_FILE`: a kubelet-projected, pod-bound token with audience `https://api.gradiated.com/api/auth/oauth2/token`. Helm `cloud.tokenUrl`. |
| `GRAD_CLOUD_CLIENT_ID` | service tokens | grad-server's OAuth client, default `service:grad` (Helm `cloud.clientId`). |
| `GRAD_CLOUD_CLIENT_ASSERTION_FILE` | service tokens | The projected service-account token grad-server authenticates with (audience: the token endpoint), re-read on every request because the kubelet rotates it. Helm mounts it with `cloud.tokenEndpointAudience`. No stored secret. |
| `GRAD_CLOUD_DELEGATION_CA_FILE`, `GRAD_CLOUD_DELEGATION_ASSERTION_FILE` | Optional pair | Absolute paths to a dedicated TLS CA bundle and a separate, rotating pod assertion for [private deployment exchanges](#private-deployment-exchanges). Omit both to keep using product OAuth. |
| `GRAD_CLOUD_INTERNAL_AUDIENCE` | service tokens | The product's internal routes' resource URI. Default: `GRAD_CLOUD_JWT_ISSUER` + `/internal`. |
| `BILLING_MODE=cloud` | billing | Enables balance checks, price list sync, and usage event export. |
| `GRAD_CLOUD_BILLING_URL` | `BILLING_MODE=cloud` | Internal billing API base URL (`POST /check` and `POST /usage-events`). |
| `GRAD_CLOUD_PRICES_URL` | `BILLING_MODE=cloud` | Full URL for the training/inference price list JSON. |
| `CLOUD_INTERNAL_API_URL` | gateway evals, the `gradiated` source | Product internal API base URL (`/api/internal/v1/training/...`). |
| `GRAD_CLOUD_TRACES_ENABLED` | the `gradiated` source | Default `false` (`gradiated` sources return `501 source_unavailable`). Set `true` when the product trace-pull endpoint is live. |
| `GRAD_CLOUD_GATEWAY_URL` | evals | OpenAI-compatible inference gateway URL. Required on both API and eval workers (mutually exclusive with `GRAD_INFERENCE_BASE_URL` in Cloud billing mode). |
| `GRAD_CLOUD_GATEWAY_TOKEN` | eval workers | Service credential for the inference gateway (provided to eval workers only). |
| `INTERNAL_PORT` | workspace hooks, pins | ClusterIP-only internal listener port (Helm: `api.internalPort`, Service `<fullname>-internal`). Serves Cloud internal routes and/or lease-token minting. |
| `GRAD_WORKSPACE_PURGE_DELAY_SECONDS` | | Grace period before purging a deleted workspace (default 7 days). |
| `GRAD_CONSOLE_URL` | the console | The console's training pages (e.g. `https://console.example.com/training`; Helm `cloud.consoleUrl`). Adds `console_url` links to runs, trainers, evals, datasets, artifacts, checkpoints and `GET /v1/whoami` (the runs page). `grad ui` and `grad <resource> view` open exactly those links on Cloud, signed in by the browser's console session with no key in the URL. The paths under it live in one place, `console_path` in `server/rust/src/console.rs`: when the console's routes change, change them there; the CLI builds none. |
| `GRAD_CORS_ORIGINS` | the console | Comma-separated allowed browser origins on `/v1` (`https://host[:port]`; `http` for localhost only). Off by default. |
| `GRAD_SECRETS_KMS_KEY_ID` | secrets | AWS KMS key ID, ARN, or alias for envelope-encrypting integration credentials stored by grad (uses AWS credential chain / Pod Identity; `AWS_ENDPOINT_URL_KMS` overrides endpoint). |

Plain `http://` Cloud URLs are permitted only for loopback and in-cluster Services (`*.svc`, `*.svc.cluster.local`); all other URLs must use `https://`. In Helm, configure these under `cloud.*` and store credentials in the `grad` Secret (`cloud-auth-database-url`, `cloud-gateway-token`).

## Authentication

`POST /v1/deployments/playground-credential` exchanges a member's existing
`training` login for `playground:issue` in the same workspace. Grad never
retries with `models:read` or service credentials.

**Manual Cloud release gate.** Hold Grad on the previous build until all
issuer and receiver replicas support the new scope. After all older API
replicas drain, refresh the shared client registration from the new API
build and prevent older builds from starting. Verify that a training-only
CLI login and the Grad workload can exchange for the single scope and use
it for the matching workspace POST in an authorized test workspace.
If the check fails or an older API restarts, keep the hold and repeat the
registration and verification steps. Do not rely on pod readiness alone.

After promotion, drain older Grad replicas and wait out the delegated
token lifetime and clock skew before retiring the old receiver permission.
For rollback, restore receiver compatibility first, roll back and drain
Grad, then revert API support if necessary.

Before deploying this client, install `public.grad_lookup_key_v1(bytea)` and
`public.grad_lookup_member_v1(uuid, uuid)` in the product database and verify
both calls as `grad_auth_reader`. With Cloud auth enabled, every server starts
by running both lookups with synthetic inputs. Missing functions, insufficient
permissions or an unreachable product database stop the replica before it
accepts traffic. Grad never falls back to reading the views.
Keep the previous view grants until every replica has served both lookup
types and the rollback window has closed. Retire those grants through
reviewed database maintenance. Restore them before reverting to a client
that still reads the views.

Before deploying a release without the legacy user verifier, confirm every
product API replica issues scoped training tokens to the console and CLI.
Confirm the API and Grad clocks are within one minute of each other.
Wait at least 12 minutes after the last possible bare user JWT issuance
(10-minute lifetime, one minute of verifier leeway and one minute of issuer
lead). If the issuer was further ahead, extend the wait by the excess.
On the previous compatible Grad image, omitting `GRAD_CLOUD_LEGACY_USER_JWTS`
enables bare user JWTs by default. Set it to `false` on that image and verify
console access and CLI refresh. If either fails, restore the
previous setting on that image and stop the upgrade. After upgrading, restoring
legacy acceptance requires rolling back the image as well as the setting.
Keep scoped issuance enabled on any product API rollback.

Before upgrading the internal listener, confirm all product callers use
OAuth client credentials for the training audience. Keep
`GRAD_CLOUD_LEGACY_SERVICE_JWTS=false` on any older Grad image that can
serve traffic during rollout or rollback. Older images accept bare service
JWTs by default. The current image ignores this setting.

Bearer tokens on `/v1` are resolved in order:

1. **`gradr_` refresh tokens**: `401 invalid_token` before any lookup. Refresh tokens are only ever sent to the token endpoint.
2. **`grada_` access tokens** for the training audience are verified locally against the configured issuer's keys. For direct, SDK and MCP-delegated user tokens, grad-server checks workspace membership and role through `public.grad_lookup_member_v1`. See the access token rules below.
3. **Bare JWTs** are no longer accepted as session credentials on `/v1`. The old `GRAD_CLOUD_LEGACY_USER_JWTS` setting has no effect. If a previous login returns `401`, run `grad login` again or refresh the console session.
4. **Worker credentials** (`static`, `kubernetes`, or `lease`).
5. **`grad_` API keys** looked up by digest with `public.grad_lookup_key_v1`.

`Authorization: Bearer` wins over `x-api-key` (read only on the trainer endpoint routes).

### API keys (`public.grad_lookup_key_v1`)

```sql
SELECT api_key_id::text, org_id::text, org_slug, workspace_id::text,
       user_id::text, actor, role, status, scopes, expires_at
  FROM public.grad_lookup_key_v1($1::bytea)   -- sha256(token), bytea
```

- Missing or expired rows return `401`; non-`active` status returns `403 workspace_suspended`.
- Lookups cache for 5 s per replica (revocations apply within 5 s). During an auth DB outage, previously seen keys reuse their last answer for up to 5 min (never past `expires_at`); unseen keys fail closed with `503 auth_unavailable`.

### API keys from the CLI

After `grad login`, `grad keys create --name NAME [--expires-in 30d]`, `grad keys list`, `grad keys get ID` and `grad keys revoke ID` work on Cloud with no browser. The CLI calls grad-server's `/v1/keys` with its login token. grad-server exchanges that token for a delegated one with scope `keys:manage` (like deploy's `models:*`) and calls the product API's internal routes as the member:

| grad-server | Product API (`CLOUD_INTERNAL_API_URL`) |
| --- | --- |
| `GET /v1/keys` | `GET /api/internal/v1/training/workspaces/{ws}/api-keys` (grad-server follows `next_cursor` and pages the keys newest first) |
| `GET /v1/keys/{id}` | `GET …/api-keys/{id}` |
| `POST /v1/keys` (`name`, optional `expires_at`) | `POST …/api-keys`, with the request's `Idempotency-Key` |
| `DELETE /v1/keys/{id}` | `DELETE …/api-keys/{id}` |

- A key made this way is the console's key: it belongs to the member (`created_by`), has their role, shows in the console's key list, and works for inference and the product API too. Its `scopes` are empty and its `prefix` is `grad_`: the product keeps neither. A request with `scopes` gets `422`.
- `expires_at` (from `--expires-in`) is optional; without it the key works until revoked, as in the console.
- The secret appears only in the create response. The CLI prints it once (`data.secret` with `--json`) and never saves it.
- Only the member's own login (a `GRAD_CLOUD_USER_CLIENTS` client, with no `act` and the `training` scope) can manage keys: an API key, an SDK grant or an MCP agent's token gets `403 keys_need_login`, so nothing narrower than a login can mint a key with the member's full role.
- The product stores the `Idempotency-Key` on the key. A create retried with the same one (say, after a slow product response) gets `409 idempotency_replay_unavailable` and makes no second key; the first key's secret is gone, so list the keys and revoke it if you do not have it. Members may revoke only their own keys (`403`); a missing key, or one in another workspace, is `404 key_not_found`.
- Product API errors pass through with their status and code. Unreachable, or a product 401 or 5xx, is `503`.

### Private deployment exchanges

Enable only after every private issuer replica supports `models:read`,
`models:deploy` and `playground:issue`, and every product receiver accepts
these private grants. Verify that network policy permits the Grad API to
reach `https://auth.gradiated.svc:3445/api/auth/oauth2/token`. The training
audience must equal the product issuer and the resource must be that issuer
plus `/internal`. Keep the existing product OAuth settings for `keys:manage`
and all client credentials.

Even with private exchange disabled, use a rotating, pod-bound product
assertion with a single audience. Grad refuses JWTs with missing, blank or
multiple audiences and reserves the private service name across cluster
domains. The product API requires a pod binding and expiration. A legacy
service-account Secret cannot authenticate this flow.

Before upgrading a product-only installation, check the exact audience in
`cloud.tokenEndpointAudience` or the manually mounted projection against the
issuer configuration. Helm and Grad reject surrounding whitespace and control
characters. Use literal ASCII hostnames without userinfo or percent encoding
to avoid ambiguous spellings of the private service. For an internationalized
domain, configure the same ASCII (Punycode) audience on both sides before
upgrading. Avoid backslashes anywhere in the audience, including in file
URLs. Use forward slashes as in `file:///var/run/product.sock`.

Bare names cannot contain `@` or `%`. Opaque URIs such as
`mailto:svc@example.org`, `urn:service:product` and `custom:team%20one` are
accepted. If the first segment contains `@`, the part after it must be a
literal ASCII host outside the private service domain. The default
product audience needs no change.

For the `training/grad-server` ServiceAccount, set Helm
`cloud.delegationCAConfigMap` to an immutable ConfigMap containing the
private service's public `ca.crt`. Helm mounts it with a separate 600-second
assertion for audience `https://auth.gradiated.svc/api/auth/oauth2/token`.
Use separate projections. This opt-in requires the product issuer
`https://api.gradiated.com` and the product training listener
`api-training-internal.gradiated.svc` (HTTP on port 3005 or HTTPS on 443).
The product token endpoint uses the same origin as the internal API.
The product assertion must have the sole audience
`https://api.gradiated.com/api/auth/oauth2/token`. Grad checks both
audiences at startup and on the bytes sent after each rotation. TokenReview
authenticates the private assertion. The issuer must echo the single requested
`scope` and return a Bearer access token with `issued_token_type` set to
`urn:ietf:params:oauth:token-type:access_token` and an integer `expires_in`
between 1 and 300 seconds inclusive. The client
uses only this CA and never follows redirects, uses a proxy or falls back to
the product endpoint on failure. A partial or unreadable pair fails startup.

Canary all three operations with a direct login in a test workspace and
check key management and service calls separately. Rotate the CA with
overlapping trust bundles and a new ConfigMap name per rollout. To roll
back while product exchange still supports all three scopes, clear
`cloud.delegationCAConfigMap` and drain private senders before removing
private verification. If product exchange has been retired, restore and
verify product support on the issuer and receivers first.

### Migrating MCP delegation

For inbound requests, only the `training:mcp` delegation can use `https://auth.gradiated.svc`. The private token must also have `azp=service:mcp`, a token ID, a start time and a lifetime of at most 300 seconds. A five-second clock allowance applies to start times only. Credentials with additional resource or sender restrictions are rejected. Direct logins, SDK grants and internal service grants require the product issuer. Deployment and key management require a direct login.

With Helm, set `api.authMode=cloud`, `cloud.mcpIssuerMode` and `cloud.mcpJwksConfigMap` together. The ConfigMap in the Grad namespace must contain only the private issuer's **public** key set under `jwks.json`. Use a new immutable ConfigMap name for each revision so the API pods restart and load it. Leave the mode at `"off"` and the name empty until the verifier is deployed.

1. Mount dedicated public keys disjoint from the product keys and roll every Grad replica to `compat` before switching MCP. The private exchange must target the configured training audience, which is the product issuer URL for this exchange.
2. Confirm delegated requests succeed with current members and fail with removed members. Switch MCP to private issuance. Drain all old senders and allow the last product tokens to expire, including clock skew, before rolling Grad to `private-only`.
3. Rotate keys by rolling Grad with both public keys first, switching the signer, then removing the old key and restarting replicas after outstanding tokens expire. To roll back a healthy migration, restore `compat` on all replicas before switching MCP back. Do not restore trust in a compromised issuer.

### Access tokens (`grada_`) and roles

The product API issues login tokens ([`docs/AUTH_TOKENS.md`](https://github.com/Gradiated/gradiated/blob/main/docs/AUTH_TOKENS.md) §4 in Gradiated/gradiated); `grad login` stores them.

- Product tokens use `grada_` + a JWT, sent via `Authorization: Bearer` (never cookies). The header has `alg` exactly `ES256`, `typ` exactly `at+jwt` and a `kid`; then `iss = GRAD_CLOUD_JWT_ISSUER`, `aud` exactly `GRAD_CLOUD_TRAINING_AUDIENCE` (one audience), `exp` within 60 s skew, `iat` at most 60 s ahead, and `exp - iat` at most 600 s.
- Both direct and delegated user tokens require UUIDs for the user (`sub`), workspace (`ws`) and organization (`org`). Service subjects (`sub = service:<name>`) are rejected on the public API.
- Direct tokens require a `client_id` allowed by `GRAD_CLOUD_USER_CLIENTS`, the `training` scope and no `act` claim.
- A direct CLI login can request a training grant at `POST /api/auth/grad/sdk-token`. The CLI uses the selected profile and its refresh lock. The SDK receives a bearer valid for at most five minutes with `client_id=grad-sdk`, no actor and exactly `training:sdk`. This grants dataset, run and artifact read/write access even when the member is an admin. It cannot authorize API key management or another exchange.
- The only accepted delegation with an actor has `client_id` and `act.sub` both set to `service:mcp` and exactly one token scope, `training:mcp`. Even for admins, this grants only `datasets:read`, `datasets:write`, `runs:read`, `runs:write` and `artifacts:read`. These permissions apply to every route that accepts them. For example, `runs:read` permits reading workspace usage and `runs:write` permits creating evals.
- The token carries no role. Each request reads the user's membership of `ws` through the product's membership function, cached at most 15 s per replica, so a removed member loses access, and a demoted admin loses admin rights, within 15 s. A lookup outage answers `503 auth_unavailable` (no stale membership is served).

```sql
SELECT user_id::text, workspace_id::text, organization_id::text,
       organization_slug, workspace_name, role, status
  FROM public.grad_lookup_member_v1($1::uuid, $2::uuid)  -- user, workspace
```

No row is `401`; `status` other than `active` (membership or organization inactive, workspace archived) is `403 workspace_suspended`; an `organization_id` other than the token's `org` is `401`.

- The product JWKS refreshes on unknown `kid` (throttled to 30 s). The private JWKS is loaded once at startup and has no network fallback.
- tests/fixtures/auth-tokens/tokens.json holds valid tokens and every negative case, signed by a throwaway key, for any verifier to test against.

| Role | Effective scopes |
| --- | --- |
| `admin` | Full workspace access (`admin`), including secrets and trace sources |
| `member` | `datasets:read/write`, `runs:read/write` (including evals and trainers), `artifacts:read/write`, `sources:read` |

Non-empty `scopes` on a key further narrow the role's permissions.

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

### Service tokens to the product

grad-server requests a fresh client-credentials `grada_` token for each call to the product's internal API, with the call's one scope:

| grad channel | route | scope |
| --- | --- | --- |
| `prices` | `GET /api/internal/v1/billing/prices` | `billing:prices` |
| `billing_check` | `POST /api/internal/v1/billing/check` | `billing:check` |
| `billing_usage` | `POST /api/internal/v1/billing/usage-events` | `billing:usage` |
| `integrations` | `/api/internal/v1/training/workspaces/{ws}/integrations…` | `integrations:resolve` |
| `eval_versions` | `POST /api/internal/v1/training/eval-versions` | `evals:versions` |
| `traces` | `POST /api/internal/v1/training/traces:pull` | `traces:pull` (the product does not grant it yet; `GRAD_CLOUD_TRACES_ENABLED` stays off) |

There is no shared static token: an unreachable token endpoint makes the call fail with `503`.

## Gateway evals

With `GRAD_CLOUD_GATEWAY_URL` set, eval workers send completions to `{GRAD_CLOUD_GATEWAY_URL}/chat/completions` with `Authorization: Bearer <GRAD_CLOUD_GATEWAY_TOKEN>`, `X-Gradiated-Workspace`, `X-Gradiated-Source: eval`, and `X-Gradiated-Eval-Id`.

- **Artifact targets:** creating an eval against an artifact calls `POST {CLOUD_INTERNAL_API_URL}/api/internal/v1/training/eval-versions` to publish an eval-only version (up to 10 min timeout for first-time bundle copy; idempotent per workspace and artifact).
- **Upgrade order** — Deploy every API replica before rolling out eval workers that send `retry_after_seconds`. Older replicas may ignore the delay when completing or claiming a job.
- Workers start retries during `GRAD_EVAL_CAPACITY_WAIT_SECONDS` (default 720 s). Requests started in time keep their normal timeout, including generation time before the first response header. An explicit cold-pool response at expiry ends the evaluation with `capacity_unavailable`. A transport failure or generic gateway error remains retryable.
- At zero, HTTP 429 still gets ordinary retries for delays up to 120 seconds each. A longer rate limit requeues the evaluation with `waiting_reason: rate_limited` for up to 24 hours. This counts toward the attempt limit. A worker shutting down preserves the delay and reports a preemption instead.
- During a rate limit, workers stop taking new rows. In-flight generation has five seconds to finish. A dedicated judge can finish grading those rows for up to another 120 seconds. A shared judge respects the same quota. During an ordinary outage or shutdown, the worker can finish grading an accepted generation but stops retrying the affected endpoint. Shutdown limits the entire drain of inference calls to ten seconds.
- **Checkpoint evals:** `recipe.evals` during training is unsupported in Cloud mode (`422 checkpoint_evals_unsupported_on_cloud`); evaluate the final or promoted artifact instead.
- **Billing:** gateway-billed eval rows appear in `/v1/usage` with `billed_by: "gateway"` and are not re-exported by `grad`.

## The internal listener

`INTERNAL_PORT` (Helm `api.internalPort`, Service `<fullname>-internal`) serves internal product routes. Keep this listener off Ingress and restrict callers with `networkPolicy.internalIngressFrom`.

Callers must use a `grada_` OAuth client-credentials access token for `GRAD_CLOUD_TRAINING_AUDIENCE`. Grad requires a service subject (`sub = service:<name>`) with an identical `client_id` and no `act`, `ws` or `org` claim. Bare JWTs, user tokens and mismatched client identities receive `401`. A verified service without the required grant receives `403`.

Artifact resolution requires `service:inference`. Integration callbacks and shared-run reads require `service:api`. The issuer signs one operation in `scope` and one object in the OAuth `authorization_details` array (RFC 9396). An artifact read uses these claims.

```json
{
  "scope": "artifacts:read",
  "authorization_details": [
    {
      "type": "gradiated_artifact",
      "workspace_id": "38e54275-71af-451e-ae62-a3725b95809d",
      "identifier": "demo@latest"
    }
  ]
}
```

The object contains exactly those three fields. Use `gradiated_artifact` for artifact reads and pins, `gradiated_integration` for integration callbacks and `gradiated_run` for shared-run reads. Grad compares the canonical lowercase, hyphenated workspace UUID and the exact decoded artifact reference, integration ID, run ID or trainer ID to the path before accessing storage. Missing or extra details, combined scopes and legacy `resource:` scopes receive `403`.

**Deploy the product issuer first.** Verify every caller sends bound grants, including `runs:share` if sharing is enabled. Drain older replicas and let outstanding unbound tokens expire before upgrading Grad. The previous Grad release ignores the additional claim. Roll back Grad before rolling back the issuer.

| Route | Scope | Behavior |
| --- | --- | --- |
| `GET /internal/v1/workspaces/{ws}/integrations/{id}/usage`, `POST …/rotated` | `integrations:usage`, `integrations:rotated` | Integration integrity on Cloud ([Integrations](#integrations)). |
| `GET /internal/v1/workspaces/{ws}/shared-runs/{id}` | `runs:share` | Returns the shared run view after the product API validates the share signature. |
| `GET /internal/v1/workspaces/{ws}/artifacts/{id}` | `artifacts:read` or `artifacts:pin` | Returns `{artifact, object, download_url, expires_at}` with a 15-minute signed URL. Grad checks the returned object's full SHA-256 on every call. Reference bundles return `409 artifact_not_servable`. A checksum mismatch returns `409 artifact_checksum_mismatch`. |

Use `artifacts:pin` when publishing to Cloud. For interactive trainer exports up to Cloud's 4 GiB limit, Grad keeps a verified serving copy under `artifacts/` alongside the original job upload. Both remain available for the lifetime of the release. A caller with only `artifacts:read` gets the original download URL and key, which can be under `ws/`. That request never creates a serving copy.

## Integrations

Cloud training continues to report metrics to Grad. W&B and MLflow export is paused.
Plans and new runs that specify loggers still require a matching integration and
include a warning. Omit loggers to skip this validation. The server keeps the
integration references with the run and removes logger configuration from every
GPU training claim and completion response, including retries of older jobs.
It skips logger credential resolution for these claims. Self-hosted managed
workers retain direct export.

This protection covers training loggers. Import jobs can still carry Hugging Face
or source-provider credentials. Keep `import` and `dataset` on dedicated trusted
CPU identities. A worker with the legacy all-kinds `TRAINER_API_KEY` or
`TRAINER_API_KEY_HASH` can claim imports even if its process normally polls
only for training. Never provision that credential on an external host. Scope
the grant on the server and verify the import pool before retiring older keys.

Update all Grad server replicas before relying on this boundary. Earlier servers
can still deliver credentials. A running job may already have received them.
Rotate affected tracker keys after draining those attempts. Do not roll back to
a server that sends tracker credentials to external workers.

In Cloud mode (`AUTH_MODE=cloud`), integrations always live in the main Gradiated API: one `integrations` table, next to the workspace's GitHub and Slack ones, with credentials encrypted under its KMS key. grad never uses its own `grad_integrations` table on Cloud. If migration 0026 made rows there from old workspace secrets, grad ignores them and logs once at boot `N local integrations are ignored in Cloud mode` (a count only). The public `/v1/integrations` API is the same as self-hosted: grad proxies it to the main API, and the console calls the main API directly. Sources, imports and loggers store the integration's id, which grad treats as an opaque string (a UUID on Cloud, `int_…` self-hosted). Without `CLOUD_INTERNAL_API_URL` and the service-token settings (`GRAD_CLOUD_TOKEN_URL`, `GRAD_CLOUD_CLIENT_ASSERTION_FILE`), integration calls answer `503`.

grad calls the main API with an `integrations:resolve` service token under `/api/internal/v1/training/workspaces/{ws}/integrations`:

| Route | Use |
| --- | --- |
| `GET …/integrations?provider=&name=&cursor=&limit=`, `GET …/integrations/{id}` | list and look up (the workspace's training integrations only) |
| `POST …/integrations`, `PATCH …/integrations/{id}`, `DELETE …/integrations/{id}` | proxied writes; `PATCH` also records test results (`status`, `last_error`, `last_checked_at`) |
| `POST …/integrations/{id}/resolve` | the record and its credentials, fetched for one use (a sync or an import claim) and never stored or cached |

A record is `{id, name, provider, host, status, last_error, last_checked_at, created_at, updated_at, version}`, with `status` one of `pending`, `active` or `failing`. There is no `allowed_hosts`: the only place a credential may go is the record's `host`. `version` is opaque and changes whenever the host or credentials do. Each `PATCH` sends back the version it is based on: for a rotation, the one grad merged the credentials from; for a test result, the one whose credentials were probed. If the host or credentials changed in between, the main API answers `409 integration_changed` and writes nothing. grad then probes a connection test again (up to three times), and returns `409 integration_changed` for an update so the caller can retry. Creates carry a complete credential set, a host change carries credentials (an empty set for an MLflow server without auth), and a test result carries `last_checked_at`; the main API keeps a newer result over an older one.

Integration hosts must be https on Cloud: grad refuses a plain-http host when one is given, and again when it is about to send a credential.

grad checks the destination at the moment it sends a credential: it must be the record's own `host` and pass grad's URL policy, which blocks private addresses on Cloud. It also runs connection tests itself (the provider clients live there). Any failed call to the main API is transient (unreachable, a 5xx, a 401/403 from a bad service token, a 429, a body that doesn't parse): the sync doesn't count toward a source's 10-failure pause, and grad logs the status. An integration the main API no longer has pauses its sources with "integration deleted".

The main API must keep its side of the contract: integration names never change; changing `host` needs a full new set of credentials in the same request; and a host on a private address is refused.

The main API calls grad's internal listener for integrity across the two databases:

| Route | Scope | Behavior |
| --- | --- | --- |
| `GET /internal/v1/workspaces/{ws}/integrations/{id}/usage` | `integrations:usage` | `{used_by}`: the sources, unfinished imports and unfinished runs using it. The main API answers a delete with `409` and this list while it isn't empty. |
| `POST /internal/v1/workspaces/{ws}/integrations/{id}/rotated` | `integrations:rotated` | Resumes the paused sources that use it (after its credentials change); returns `{resumed}`. Idempotent. |

Deploy the main API's integration routes before a grad release with this behavior reaches Cloud. Until they answer, integrations on Cloud are unavailable (`503`) or not found.

Rolling back to a release before migration 0026 can't read integration credentials set after it: roll forward only.

## Secrets on KMS

The server image includes the AWS KMS integration. For a source build, run
`cargo build --locked --release -p grad-server --features kms`. The desktop
release omits the AWS KMS client and uses the local key configuration.

With `GRAD_SECRETS_KMS_KEY_ID`, each integration's credentials are envelope-encrypted (AES-256-GCM) under a unique KMS data key (`GenerateDataKey` with encryption context `{grad_workspace, grad_secret}`).

- **Key rotation:** KMS automatic rotation works transparently. To migrate to a different KMS key, update `GRAD_SECRETS_KMS_KEY_ID` - background maintenance re-wraps data keys with `ReEncrypt` without re-encrypting ciphertext.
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
