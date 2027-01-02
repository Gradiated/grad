# Self-Hosting Guide

For local training versus server uploads, trace capture, and private judge routing, see [Data Handling](DATA_HANDLING.md).

The Rust server uses **PostgreSQL 17** for metadata, queues, trainer sessions and final results. Self-hosted workers share **S3-compatible object storage**. The single-machine workspace uses SQLite and local files.

`grad-server` is a training and evaluation control plane; to serve trained artifacts self-hosted, download the verified bundle with `grad artifacts download` and load it on vLLM, SGLang, or the standalone loaders in [ARTIFACT_FORMATS.md](ARTIFACT_FORMATS.md).

## Local workspace

Install Grad on Linux or macOS. The first local workspace command starts one authenticated API on loopback. Grad sets up Python on demand for training and Hugging Face imports. Closing the dashboard leaves the API running for SDK clients and queued jobs.

```bash
grad --profile local datasets import hf gradiated/yoda --split train
grad --profile local ui
# For scripts, start the API without opening a browser.
grad --profile local ui --no-open
export GRADIATED_PROFILE=local
# Stop the workspace after training finishes.
grad ui --stop
```

The local server imports public Hugging Face datasets without using your Hugging Face login. It uses the same split selection and column mapping as hosted imports. Local imports accept up to 200,000 records and 128 MiB of normalized JSONL. Use `--limit` to try a smaller sample. File imports still work offline.

Grad prefers port 18787 and saves the URL and random key in the `local` profile. Set `GRAD_PORT` to pin a port or `GRAD_TRAINER_DEVICE` to select a device before first use. Restart the API to change either setting. No database or cache service is required. The local API supports projects, file imports, dataset records, training, run history, cancellation and artifact downloads. Use a self-hosted or Cloud profile for interactive trainer sessions, private integrations and evaluations.

The default directory is `~/.local/share/gradiated/local/workspace`, or `$XDG_DATA_HOME/gradiated/local/workspace`. It holds `workspace.sqlite3`, staged data, bundles and `grad-server.log`. Stop the workspace before copying the whole directory for backup. A restart picks up waiting jobs. Grad marks a training job interrupted during execution as failed to avoid silently repeating it. Transfer tickets expire after 15 minutes or at restart. Grad removes staged uploads older than 24 hours at startup and hourly while running. Imported records stay in SQLite.

### Upgrading from a local PostgreSQL workspace

**SQLite starts empty.** Grad keeps the previous data on disk. It does not import datasets, run history or artifacts automatically.

If the previous server is running, the new CLI can still use it with `--profile local`. If it is stopped and you need its data, start it with your previous release before using the new workspace. Finish or cancel active jobs and download any datasets and artifacts you need. For example, to move the latest version of a dataset named `mini`, use the new CLI while the old server is running.

```bash
grad --profile local datasets download mini --output ./mini.jsonl
# Older servers cannot check for active jobs. Finish them and verify exports first.
grad ui --stop --force
# The next local workspace command starts SQLite.
grad --profile local datasets push mini ./mini.jsonl
```

Grad preserves the old `local/native` data directory, reserves the previous port and archives the managed profile as `local-postgres` with a suffix if needed. To export after switching, stop the SQLite workspace with `grad ui --stop`. Use the previous release with a separate private configuration directory (`XDG_CONFIG_HOME`) and the same data directory. In that configuration, restore the archived profile as `local` including its secrets key before starting the old server. Compose volumes and external databases remain separate.

### Self-hosted filesystem transfers

New filesystem transfers use encrypted, signed links. Treat the entire URL as sensitive. Each API process keeps its private signing key in memory. PostgreSQL stores the public verification key and a separate payload encryption key so replicas can read links after restarts. Protect database backups accordingly. Each process rotates its keys daily and checks registration every 30 seconds during use and before signing each fold input list. Concurrent requests share a registration check. After a lookup error, the API can keep signing for up to 60 seconds from the last successful check. Requests share a two-second retry delay within that window. Once it ends, the next request retries immediately. A confirmed missing or changed registration requires a new key. Redeeming a link still requires PostgreSQL. After a restore, request fresh links if earlier ones fail. S3 deployments use S3 presigning instead.

**Upgrading filesystem deployments** — Drain active uploads and downloads before switching all API replicas together. Older replicas cannot read encrypted links. The new server can still verify unexpired signed plaintext links from preview builds with a registered public key. Earlier process-local and integration-key tickets require fresh links. Retry interrupted transfers after upgrading.

## Container deployments

Before a rolling upgrade, pause file imports and wait for pending dataset versions to become readable. Resume file imports and start sending import metadata after **all Grad server replicas** finish upgrading. An older replica can skip pending metadata or report success for an inline import whose rows a reset discarded.

Compose remains available for testing the images and exercising presigned S3 transfers against SeaweedFS. Use the deployment files directly. Set `GRAD_AUTH_MODE=api_key`, `GRAD_ADMIN_API_KEY_HASH` (SHA-256 hex of your `GRADIATED_API_KEY`), `GRAD_TRAINER_API_KEY`, `GRAD_SECRETS_KEY` (32 random bytes, base64 encoded), `GRAD_S3_ACCESS_KEY`, `GRAD_S3_SECRET_KEY` and a URL-safe `GRAD_POSTGRES_PASSWORD` in your environment. Keep these values outside version control and reuse them when restarting.

```bash
docker compose -f server/docker-compose.yml up -d --build --wait
export GRADIATED_BASE_URL=http://127.0.0.1:18787
grad doctor
docker compose -f server/docker-compose.yml down
```

To include test models and the CPU inference service, set `GRAD_DEV_INFERENCE_API_KEY` to the admin key and add `-f server/docker-compose.dev-models.yml --profile dev-models` before both `up` and `down`.

### AMD training without Gradiated Cloud

On Linux with a compatible AMD GPU, use `GRAD_TRAINER_DEVICE=rocm:0 grad --profile local ui`.
For a source deployment using Compose directly, the following example selects
GPU 0 on a host where its render node is `renderD128`. Adjust the node and
`GRAD_AMD_DEVICE_INDEX` together for other allocations. Keep the existing
local credentials and storage configuration.

```bash
export GRAD_KFD_GID=$(stat -c %g /dev/kfd)
export GRAD_RENDER_GID=$(stat -c %g /dev/dri/renderD128)
docker compose -f server/docker-compose.yml -f server/docker-compose.dev-models.yml \
  -f server/docker-compose.rocm.yml --profile gpu up -d --build
```

With the AMD Kubernetes device plugin, set `workers.train.gpuResource=amd.com/gpu`,
`workers.train.image.tag=<your-version>-rocm` and keep the default worker kinds
`[train, trainer]` to enable both batch and interactive jobs.
If the runtime preserves host device ownership, set
`workers.train.supplementalGroups` to the numeric group IDs for `/dev/kfd`
and the allocated render nodes. Run `stat -c %g /dev/kfd /dev/dri/renderD* | sort -u`
on the worker nodes and use the distinct device GIDs, for example `[44, 108]`.
Use nodes with consistent device groups in each pool.
A GPU worker exits if its optimizer probe fails so it never claims jobs it cannot
run. Use a separate CPU worker for imports and dataset jobs that must remain
available during GPU outages.
The server matches workers locally. Neither path requires a cloud autoscaler.

### Images

Public multi-arch container images are published on Docker Hub (no login required):

| Image | Platforms | Release tags |
| --- | --- | --- |
| [`docker.io/gradiated/grad-server`](https://hub.docker.com/r/gradiated/grad-server) | `linux/amd64`, `linux/arm64` | `X.Y.Z`, `latest` |
| [`docker.io/gradiated/grad-trainer`](https://hub.docker.com/r/gradiated/grad-trainer) (CPU) | `linux/amd64`, `linux/arm64` | `X.Y.Z`, `latest` |
| [`docker.io/gradiated/grad-trainer`](https://hub.docker.com/r/gradiated/grad-trainer) (CUDA) | `linux/amd64` | `X.Y.Z-gpu`, `latest-gpu` |

Mirror container images via `GRAD_SERVER_IMAGE` / `GRAD_TRAINER_IMAGE` / `GRAD_TRAINER_GPU_IMAGE` (Helm: `api.image.repository` and `workerDefaults.image.repository`). Every release image includes an SBOM and provenance attestation.

For dataset imports, keep at least one Python worker polling with `import` enabled. The v0.4.2 and v0.5.0 workers also request `dataset` jobs and advertise `dataset_provider_snapshots`. Upgrade older or custom workers to support both before rolling out the API. Without a compatible worker, Parquet versions stay pending. Monitor `grad_dataset_unfolded_age_seconds` and check that `ready_version` catches up to the imported version. The API does not merge a Parquet backlog on timeout because that can exhaust its memory.

When upgrading to eval workers that send `retry_after_seconds`, upgrade **all API replicas first**. Older replicas can ignore a rate limit delay on completion or claim the job early. Keep the existing eval worker image pinned until the API rollout finishes, then roll the workers. Reverse this order for a rollback.

By default, the Helm chart uses `api.image.tag` for the API, migrations and every
eval container. To change only the API and migration image tag within the same
chart version, first check that all eval workers support the new API and have
the required security fixes. From the deployed `grad-eval-worker` container's
`image` field, remove the exact `api.image.repository` prefix and the colon
immediately following it. Copy the rest unchanged into `evals.workerImageTag`.
For example, `registry:5000/grad-server:0.3.0` gives `0.3.0`. Keep a digest
only if already present. The override accepts SHA-256, SHA-384 and SHA-512
digests and applies to all eval pools. The repository and pull policy still
come from the API settings. Before changing `api.image.repository`, mirror
both images there and verify that the workers can pull the pinned image.

Set `evals.workerImageTagChartVersion` to the exact `version` from the
reviewed chart's `Chart.yaml`. For example, for chart `0.3.0` and an eval
image already deployed with the bare tag `0.3.0`, use

```yaml
evals:
  workerImageTag: "0.3.0"
  workerImageTagChartVersion: "0.3.0"
```

Keep the reviewed version literal in GitOps. With a nonempty tag, a missing
or different chart version stops rendering, including with `--reuse-values`.
Before a chart change, clear both values or review the new worker command,
environment and API compatibility before explicitly renewing the pin.
Matching the chart version alone cannot establish image compatibility.

A mutable tag preserves only the image reference. A replacement pod can pull
a different build if the tag moves. Use an immutable tag or a digest to lock
the build. When the tags differ, Helm release notes warn and the API
Deployment's `grad.gradiated.com/eval-image-override` annotation shows the
configured eval image in GitOps renders. Check both images on each API change.

Compare each rendered worker Deployment's `spec.template` with the deployed
template before changing `api.image.tag`. An unchanged template avoids a worker
rollout. **A chart upgrade still rolls workers** because the chart and app
versions appear in pod labels. Default trainer tags can also change. Even
adding a digest to the same tag changes the pod template.

Drain all work in each affected pool, including training and imports sharing
eval pods, before applying any template change. This includes switching a bare
tag to a digest pin and clearing the override to follow the API again. Repeat
the compatibility, template and drain checks on rollback.

## Web UI

`grad-server` serves a built-in Web UI at `/` (`http://127.0.0.1:18787/` locally; disable with `UI_ENABLED=false` or Helm `ui.enabled=false`). Run `grad ui` to open its runs page, or `grad <resource> view` to open one run, trainer, dataset, eval, artifact or checkpoint (`grad runs view RUN`, `grad datasets view NAME`, `grad artifacts view NAME@latest`, ...), in your browser with your profile's API key pre-filled in the URL fragment (one click to sign in; credentials stay in tab-scoped `sessionStorage` only, never cookies or `localStorage`). `--no-open` prints the URL without the key.

- **Runs & Compare:** filter runs by status or search, watch live loss/LR/throughput/budget curves, promote or update checkpoints, view resolved YAML, cancel/resume runs, and compare 2–10 runs side by side (`/runs/compare?ids=...`).
- **Playground (`/playground`):** chat interactively against checkpoints, `peft_lora` artifacts, or catalog models side by side - with image/audio uploads on multimodal models, collapsible `<think>` blocks, and per-token logprob/top-5 inspection.
- **Trainers:** inspect `train` and `sample` sessions, pending ops, cost reservations, checkpoints, RL diagnostics (`entropy`, `clip_fraction`), and close or abort sessions.
- **Artifacts, Datasets, Evals, Usage, Health:** browse immutable artifacts with direct presigned downloads, preview dataset versions and trigger source syncs, inspect eval confidence intervals and failures, review UTC usage breakdowns, and monitor worker pool health.

## Security controls

- **Loopback local defaults**. The SQLite workspace binds to `127.0.0.1` and authenticates API requests with a generated workspace key.
- **API keys & credential hygiene:** on self-hosted servers (`AUTH_MODE=api_key`), both the CLI and all four SDKs authenticate with workspace API keys (`grad login --base-url URL --api-key KEY` or `GRADIATED_BASE_URL` + `GRADIATED_API_KEY`; mint keys with `grad keys create`). OAuth `grad login` sessions are for Gradiated Cloud and used by the CLI only (the SDKs accept API keys only). `grad login` and the local workspace write `$XDG_CONFIG_HOME/gradiated/config.json` with mode `0600` in a `0700` directory; `grad doctor` warns if permissions loosen.
- **Unprivileged containers & isolated pools:** all images run non-root. In Helm, `workers.import` isolates integration credentials and source syncs from GPU pods, `NetworkPolicy` restricts ingress/egress, and `INTERNAL_PORT` separates internal routes from public traffic.
- **No remote media fetches (SSRF protection):** multimodal inputs accept only inline base64 data URIs or workspace-scoped `POST /v1/media` uploads; `http(s)://` and `file://` URLs are rejected (`422 invalid_media_uri`).

## Server configuration

| Variable | Default | Notes |
| --- | --- | --- |
| `HOST` / `PORT` | `127.0.0.1` / `8787` | Listener bind address and port (containers set `HOST=0.0.0.0`). |
| `AUTH_MODE` | `api_key` | `api_key` (requires `ADMIN_API_KEY_HASH`), `none` (dev only; enforces loopback/private `Host` and CORS guards), or `cloud` ([CLOUD_MODE.md](CLOUD_MODE.md)). |
| `AUTH_MODE_NONE_ALLOW_REMOTE` | `false` | Allows `AUTH_MODE=none` on a non-loopback `HOST` (private networks only). |
| `ADMIN_API_KEY_HASH` | none | SHA-256 hex of the bootstrap admin key used to mint workspace keys via `/v1/keys`. |
| `TRAINER_API_KEY` or `TRAINER_API_KEY_HASH` | none | Platform worker key for `GRAD_WORKER_AUTH=static`. Grants all kinds when self-hosted. Cloud excludes imports and dataset folds. |
| `TRAINER_KEYS_JSON` | none | Scoped static worker keys by job kind: `[{"label": "gpu", "sha256": "<hex>", "kinds": ["train", "trainer"]}]`. |
| `GRAD_WORKER_AUTH` | `static` | Comma-separated worker auth modes tried in order: `static`, `kubernetes`, `lease`. |
| `GRAD_WORKER_K8S_SERVICE_ACCOUNTS` | none | `kubernetes` mode map of `namespace/serviceaccount` to allowed job kinds. |
| `GRAD_ORCHESTRATOR_KEYS_JSON` | none | `lease` mode orchestrator keys allowed to mint lease tokens on `INTERNAL_PORT`. |
| `INTERNAL_PORT` | off | Internal-only port for `lease` token minting and/or Cloud internal routes (never exposed publicly). |
| `DATABASE_URL` | required | PostgreSQL 17 connection string (direct or session-mode; avoid transaction-pooling PgBouncer). |
| `PGSSLMODE` | `disable` | Default Postgres TLS mode when the URL omits `sslmode`. A configured CA always enforces verification. |
| `PGSSLROOTCERT` | none | PEM CA bundle path enforcing `verify-full` TLS on all Postgres connections ([Postgres TLS](#postgres-tls)). |
| `REDIS_URL` | none | Shared Valkey or Redis for trainer stream replay, worker presence and notifications. Set the same URL on all replicas (Helm `redis.url` or `redis.existingSecret`). Without a URL, a standalone self-hosted server keeps this state in process memory. |
| `REDIS_REQUIRED_AT_STARTUP` | `false` | Require a configured URL. Helm enables this for multiple API replicas. With a URL configured, startup always checks connectivity. When required, Grad starts retries for up to 75 seconds. A hard 77-second deadline covers connection, subscription and PING, including any attempt still in flight. |
| `REDIS_CA_FILE` | none | PEM CA bundle for TLS connections using `rediss://`. |
| `GRAD_PUBLIC_URL` | request origin | Set this to the externally reachable API origin for trainer sessions behind an ingress or TLS proxy. The Helm setting is `api.publicUrl`. |
| `MIGRATE_ON_BOOT` | `true` | Set `false` when running migrations via a separate Job (`grad-server migrate`). In either mode, check [migration permissions](#migration-permissions) before installing or upgrading. |
| `S3_BUCKET` | required | Object storage bucket for datasets, checkpoints, and artifacts (uses AWS default credential chain). |
| `S3_REGION`, `S3_ENDPOINT` | AWS default, AWS S3 | Region and custom endpoint for SeaweedFS, MinIO, R2, etc. (enables path-style addressing). |
| `S3_PUBLIC_ENDPOINT` | `S3_ENDPOINT` | Client-reachable S3 endpoint used when signing browser/SDK upload and download URLs. |
| `BILLING_MODE` | `noop` | `noop` (self-hosted usage ledger at `/v1/usage`) or `cloud` ([CLOUD_MODE.md](CLOUD_MODE.md)). |
| `GRAD_INFERENCE_BASE_URL` | none | OpenAI-compatible inference URL enabling evals, dataset scoring, router labeling, and distillation. |
| `GRAD_JUDGE_BASE_URL` | inference endpoint | Optional separate endpoint for `Judge` rubric items (set on eval workers). |
| `GRAD_INFERENCE_API_KEY`, `GRAD_JUDGE_API_KEY` | none | Eval worker credentials (kept off API pods; ignored with a warning on `grad-server`). |
| `GRAD_EXTRA_MODELS_JSON` | none | JSON array adding or overriding catalog models and prices. |
| `GRAD_JUDGE_MODELS_JSON` | none | JSON array of additional judge models with prices (required for external judge models). |
| `DEFAULT_WORKSPACE_ID` | `local` | Default workspace ID for the bootstrap admin key and `AUTH_MODE=none` (Helm sets `default`). |
| `GRAD_SECRETS_KEY` / `GRAD_SECRETS_KEYS_OLD` | none | Base64 32-byte key(s) encrypting integration credentials at rest (keep old keys in `_OLD` during rotation). Missing or invalid key settings make operations that store or read credentials return `503 secrets_unavailable`. Other API operations remain available. See [INTEGRATIONS.md](INTEGRATIONS.md). |
| `MAX_ATTEMPTS` | `10` | Max failed/lost attempts before a job fails permanently. |
| `MAX_PREEMPTIONS` | `20` | Max consecutive preemptions without progress (checkpoint/outputs) before failing. |
| `GRAD_MAX_RUNNING_PER_WORKSPACE_TRAIN`, `GRAD_MAX_RUNNING_PER_WORKSPACE_IMPORT`, `GRAD_MAX_RUNNING_PER_WORKSPACE_EVAL`, `GRAD_MAX_RUNNING_PER_WORKSPACE_TRAINER` | `8` each | Max concurrent running jobs per workspace for each kind (parked trainers do not count). |
| `GRAD_MAX_QUEUED_PER_WORKSPACE` | `500` | Max queued jobs per workspace before returning `429 queue_limit` (source syncs exempt). |
| `GRAD_WORKER_AUTOSCALING` | `false` | Set `true` when GPU workers scale from zero (KEDA) so waiting runs report autoscaling status. |
| `SOURCE_SYNC_INTERVAL_SECONDS` | `60` | Minimum interval between syncs of the same trace source. |
| `SOURCE_RECONCILIATION_SECONDS` | `3600` | How far back scheduled reconciliation rereads timestamp-based sources. Set `0` to disable these rereads. Providers with change cursors use their own checkpoints. |
| `MAINTENANCE_INTERVAL_MS` | `15000` | Interval between background checks for expired leases, checkpoints, and unreferenced objects. |
| `SHUTDOWN_DRAIN_SECONDS` | `0` | Grace window on SIGTERM where `/health/ready` returns 503 while in-flight requests finish (Helm: `5`). |
| `JOB_EVENT_RETENTION_DAYS` | `90` | Days to retain run metrics and job events. |
| `ORPHAN_BLOB_DAYS` | `7` | Days before unreferenced job blobs and staged uploads are deleted. |
| `METRICS_ENABLED` | auto | Without a token or dedicated port, the server warns and disables both routes. Explicit `true` requires one of those settings at startup. Set `false` to disable metrics without a warning. |
| `METRICS_PORT` | unset | Serve metrics on a separate port instead of the API port. Restrict access to your monitoring network if you omit the token. |
| `METRICS_TOKEN` | none | Require `Authorization: Bearer <token>` on both endpoints. Surrounding whitespace is trimmed. Whitespace-only values fail startup. Without a token, neither endpoint is available on the API port. |
| `METRICS_WORKSPACE_LABEL` | `false` | Emit per-workspace `grad_workspace_jobs{workspace}` gauge (use only with small workspace counts). |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | none (tracing off) | Enable OpenTelemetry OTLP/HTTP tracing (supports standard `OTEL_*` env vars). |
| `UI_ENABLED` | `true` (`false` with `AUTH_MODE=cloud`) | Serve the built-in Web UI at `/`. |
| `GRAD_CONSOLE_URL` | none | Optional base URL used to populate `console_url` links on API responses (runs, trainers, evals, datasets, artifacts, checkpoints, `GET /v1/whoami`). `grad ui` and `grad <resource> view` open those links only on Gradiated Cloud; on a self-hosted server they open grad's own Web UI. |
| `GRAD_CORS_ORIGINS` | none (CORS off) | Comma-separated allowed browser origins for `/v1` (bearer tokens only). |
| `GRAD_SECRETS_KMS_KEY_ID` | none | AWS KMS key ID, ARN or alias for envelope encryption. Use the server image or build `grad-server` with `--features kms` ([CLOUD_MODE.md](CLOUD_MODE.md#secrets-on-kms)). |
| `UI_DIR` | the image's `/app/ui` | Override path to built Web UI static assets. |

### Queue fairness

- **Per-workspace fairness:** among workspaces below their running cap, the workspace with the fewest active jobs of that kind claims next - preventing one noisy workspace from starving others.
- **GPU tier matching:** GPU workers report VRAM (`nvidia-smi` or `GRAD_WORKER_GPU`) and claim runs matching `min_gpu_memory_gb`, prioritizing jobs that no smaller online GPU can fit.
- **Visibility:** queued runs report `queue_position` and `queue_message` across the CLI, TUI, SDKs, and Web UI; runs exceeding all online GPU sizes increment `grad_jobs_unfit`.

### Worker authentication

For machines registered with `grad worker start`, route `/v1/workers` and its subpaths to the workspace API over HTTPS. Keep the platform's `/v1/trainer-jobs/` endpoints on the private network.

Registered workers use `/v1/workers/trainer-jobs/` for training assigned to their registration. Upgrade the server and worker CLI together and restart registered workers. The 0.11.0 worker uses the old private path and cannot claim jobs from the updated server.

For laptop reports, recovery and remote file submissions, also allow `/v1/device-runs`, `/v1/device-checkpoints` and `/v1/training-inputs` and their subpaths alongside the existing workspace routes. The worker needs outbound access to signed storage URLs. For local blob storage, also route the ticket endpoints `/uploads/`, `/objects/` and `/downloads/` under the configured public URL.

Platform workers authenticate `/v1/trainer-jobs/*` requests using `GRAD_WORKER_TOKEN`, `GRAD_WORKER_TOKEN_FILE` (re-read automatically on rotation), or `TRAINER_API_KEY`. Configure `GRAD_WORKER_AUTH` as a comma-separated list of modes tried in order:

| Mode | How it works | Recommended for |
| --- | --- | --- |
| `static` (default) | Constant-time SHA-256 match against `TRAINER_KEYS_JSON` (scoped by job kind) or `TRAINER_API_KEY(_HASH)`. | Docker Compose, small VM fleets. |
| `kubernetes` | Projected 1-hour ServiceAccount JWT (`aud: grad`) verified via Kubernetes `TokenReview` and mapped via `GRAD_WORKER_K8S_SERVICE_ACCOUNTS`. Zero static secrets to rotate; tolerates 15-min API server blips for previously verified tokens. | Production Kubernetes (Helm chart default). |
| `lease` | Short-lived `gradwt_` tokens (max 7 days) minted by an external fleet orchestrator on `INTERNAL_PORT`, bound to `host_id`, `kinds`, and `gpu_memory_gb`. | Elastic/borrowed GPU fleets outside the cluster. |

In Cloud mode, any credential granting `train` or `trainer` loses `import` and
`dataset` access, including the legacy all-kinds worker key. This applies to
static, Kubernetes and leased workers regardless of the job kinds they request.
Cloud also rejects import and fold leases from training-capable orchestrators,
even for a separate lease on the same host. Each request using a Cloud lease
can use only kinds still granted to its issuer. Removing an issuer invalidates
its leases when replicas load the new configuration. Drain affected work before
narrowing or removing an issuer and revoke its old leases. The issuer label
identifies the orchestrator across key rotations and in job ownership records.
Never reassign a label to a different orchestrator.
Self-hosted workers keep their configured job kinds.

Before upgrading a Cloud deployment with `lease` in `GRAD_WORKER_AUTH`,
configure the same `GRAD_ORCHESTRATOR_KEYS_JSON` on **every API replica**,
including those without `INTERNAL_PORT`. Cloud lease mode refuses to start
with an empty or missing issuer list. The API checks this before opening
the job store or running migrations. Disable lease mode when removing the
last issuer. Each replica verifies the issuer label and permissions on
claims and heartbeats. A partial list still causes HTTP 401 for omitted
issuers. Check all active issuer labels before rolling any replica. Keep
the issuance listener private and enable it only where needed.

For local Cloud storage, a dedicated `import` grant on an enabled static
key, Kubernetes service account or lease issuer tells the API to queue
uploads. Configure the same import pool on every replica. HTTP 202 can
mean queued even with zero workers, so an autoscaler can see demand.
Only configure a pool you operate. For leased imports, ensure the
orchestrator can reach a private issuance listener on at least one replica.
Verify a cold import from zero and monitor the backlog with the
[GradNoWorkersForQueuedJobs](#gradnoworkersforqueuedjobs) alert. Jobs wait for an
authorized CPU worker even if a previous lease expires or is revoked.

Without a configured import pool, Cloud logs a startup warning. Eligible
local uploads use inline validation (128 MiB limit, no worker normalization).
Queued imports, including uploads to object storage, need a CPU worker even
when small. They keep worker normalization and do not have this inline limit.
Enable the chart's Prometheus rules or equivalent queue monitoring before rollout.

Cloud rejects `GRAD_LOCAL_WORKER=1` at startup because the embedded worker
combines training and imports. Disable it and provision separate pools before
upgrading. Set GPU autoscalers to `/metrics/queue?kinds=train` and CPU import
autoscalers to `/metrics/queue?kinds=import`. Without a filter, the default
remains `train,import` in both Cloud and self-hosted deployments.

Before upgrading Cloud, provision a separate trusted CPU identity for imports
and dataset folds. For leases, use a dedicated orchestrator with a distinct
label. Keep its credentials and grants off external GPUs. Verify that the CPU
pool can claim both kinds. Stop new imports and folds on mixed workers, then
wait for all their in-flight imports and folds to finish, including those on
split leases from training orchestrators. Roll the API only after both counts
reach zero. Otherwise the upgraded API rejects their heartbeats and completions
with HTTP 401 or 403, leaving jobs pending until lease expiry.

For a host with a prior mixed lease, drain all its jobs, revoke the old lease
and issue a fresh training-only lease with a new ID. Retirement checks every
grant issued for the host and lease pair, including revoked grants. Reusing the
old ID will keep returning `retired: false`. For job kinds the issuer has
lost, the Cloud active-worker list shows its own busy workers until the job
lease expires or ownership clears. This does not authorize further claims,
heartbeats or completions. For kinds still granted, the active list continues
to report ownership past lease expiry. Always check retirement before release.

Lease token API (on `INTERNAL_PORT` with an orchestrator bearer key from `GRAD_ORCHESTRATOR_KEYS_JSON`):

```http
POST /internal/v1/worker-tokens
Authorization: Bearer <orchestrator key>
{"host_id": "gpu-host-17", "lease_id": "lease-8c1f", "kinds": ["train", "trainer"], "gpu_memory_gb": 80, "expires_at": "2026-11-28T06:00:00Z"}

DELETE /internal/v1/worker-tokens/lease-8c1f
```

For rolling GPU upgrades, `GET /internal/v1/workers/active` also returns `ready_lease_ids`. These leases belong to the caller, are valid and reported GPU capacity for both training and interactive jobs within the past 15 seconds. In Cloud, the caller must still have both `train` and `trainer` permissions. Removing either clears the readiness list even if a recent GPU report covers both. Use a distinct lease ID for each host. Grad omits IDs shared by multiple live hosts. Wait for the replacement to report readiness across multiple polls. A missing or empty list cannot establish readiness.

Upgrade all API replicas and at least one training worker before submitting embedding runs or creating interactive encoder sessions. Both require a worker advertising `encoder_trainer_v1`. Older workers can still claim other recipes and LoRA sessions during the rollout.

To retire an idle training worker, send `POST /internal/v1/worker-tokens/{lease_id}/retire` with `{"host_id":"gpu-host-17"}`. Only release the host after `{"retired":true}`. A busy, mismatched or unknown lease returns `false`. Only host and lease pairs issued exclusively for `train` or `trainer` are eligible, including prior grants. Complete the API rollout on every replica before enabling retirement. A successful retirement prevents new claims, revokes all grants for that host and lease and can be retried after a lost response. Use a new lease ID for each replacement. Retirement permanently closes the host and lease pair. Ordinary token revocation still allows rotation. A job stays busy until it finishes or the scheduler clears its ownership, even if a heartbeat is late.

Start leased trainers with `GRAD_WORKER_ID=<host_id>`. Drain a leased worker with SIGTERM before revoking its token so active jobs hand back as preemptions rather than failed attempts.

### Postgres TLS

For compatibility with existing deployments, a URL with no TLS options uses an unencrypted connection by default. For remote databases, set `sslmode=verify-full` in the URL or `PGSSLMODE=verify-full` in the environment. The URL takes precedence over `PGSSLMODE`. With `sslmode=prefer`, Grad accepts a server that does not offer TLS but rejects an invalid certificate when TLS is offered.

Set `PGSSLROOTCERT` to a PEM CA bundle to enforce `sslmode=verify-full` (certificate chain + hostname check) across `DATABASE_URL`, `migrate`, and Cloud auth DB connections. For Amazon RDS/Aurora, mount the [AWS RDS global CA bundle](https://truststore.pki.rds.amazonaws.com/global/global-bundle.pem) via Helm's `database.caBundle`. Create the ConfigMap, then add `--set database.caBundle.configMap.name=rds-ca` (or the same key in your values file) to the [install command](#2-install-the-chart):

```bash
curl -fsSLo global-bundle.pem https://truststore.pki.rds.amazonaws.com/global/global-bundle.pem
kubectl -n grad create configmap rds-ca --from-file=ca.pem=global-bundle.pem
```

Include `sslmode=verify-full` in `DATABASE_URL` as well so connections fail closed if the CA mount is missing.

### Object storage layout

Every upload uses checksum-bound presigned PUTs (`Content-Length` + `x-amz-checksum-sha256`), and objects are written once without overwrite:

| Prefix | Contents | Lifecycle |
| --- | --- | --- |
| `artifacts/<workspace>/<sha256>` | Immutable released bundles (trained, promoted, uploaded, imported) | Kept for the life of the workspace |
| `ws/<workspace>/jobs/<job>/<attempt>/<sha256>` | Checkpoints and staged import parts | Checkpoint retention / `ORPHAN_BLOB_DAYS` |
| `ws/<workspace>/datasets/...` | Versioned Parquet dataset segments ([DATASET_STORAGE.md](DATASET_STORAGE.md)) | Kept |
| `ws/<workspace>/environments/<id>/bundle.tar.gz` | Immutable versioned Harbor / sandbox environment bundles | Kept while environment is active |
| `uploads/<workspace>/<sha256>` | Staged dataset and artifact uploads | Swept after 7 days |

Serving stacks only need read-only access to the `artifacts/` prefix. For artifact uploads and `hf://` imports, import workers fetch only the base model's `config.json` (respecting `GRAD_MODEL_PATHS`, `GRAD_MODELS_MIRROR`, `HF_ENDPOINT`, and `HF_HUB_OFFLINE`).

## Eval workers

Evals, `dataset.score()`, router labeling, distillation teacher generation, and checkpoint evals run on dedicated eval workers (a second entrypoint of `grad-server`, so API deploys never interrupt evals):

```bash
grad-server worker --kinds eval
```

| Variable | Default | Notes |
| --- | --- | --- |
| `GRAD_SERVER_URL` | `http://127.0.0.1:8787` | Control plane base URL. |
| `GRAD_WORKER_TOKEN` / `GRAD_WORKER_TOKEN_FILE` | none | Worker bearer token or rotating token file path. |
| `TRAINER_API_KEY` | none | Fallback static worker key scoped to `eval`. |
| `GRAD_INFERENCE_BASE_URL`, `GRAD_INFERENCE_API_KEY` | none | OpenAI-compatible endpoint for models under eval (receives `X-Grad-Workspace` header). |
| `GRAD_JUDGE_BASE_URL`, `GRAD_JUDGE_API_KEY` | inference endpoint | OpenAI-compatible endpoint for `Judge` rubric items. |
| `EVAL_CONCURRENCY` | `8` | Max concurrent model/judge calls per worker. |
| `GRAD_EVAL_CAPACITY_WAIT_SECONDS` | `720` | Window for starting retries on a cold pool or rate limit. Requests started within the window keep their normal 90-second timeout (120 seconds through the cloud gateway). At zero, a cold pool fails immediately and HTTP 429 still gets ordinary retries for delays up to 120 seconds each. Longer rate limits requeue the eval for up to one day and count toward `MAX_ATTEMPTS`. Shutdown preserves the delay and uses the preemption budget. |
| `GRAD_WORKER_ID` | hostname | Worker identifier shown in leases and logs. |
| `GRAD_LEASE_SECONDS` / `GRAD_POLL_INTERVAL_S` | `180` / `1` | Lease duration and idle poll interval. |

## Migration permissions

Before installing or upgrading, use the login that runs `grad-server migrate`
or the API login for migrations at startup. Check database-level access to
create temporary tables:

```sql
SELECT has_database_privilege(current_user, current_database(), 'TEMP');
```

Fresh installs need this privilege for migration 0026. Skip the history
query on an empty database. On an upgrade, use the existing owner's or
API's connection to the intended Grad schema to check migration history.
First run `SELECT to_regclass('grad_schema_migrations');`. If it returns
`NULL` on an existing installation, stop and verify the database, schema
and access before proceeding. Once the history table is visible and
readable, run:

```sql
SELECT EXISTS (SELECT 1 FROM grad_schema_migrations WHERE version = '0026');
```

If 0026 is already recorded, it will not run again. For a fresh install or
a pending 0026, if the privilege check returned false, have the database
owner grant `TEMP` to the migration login on the Grad database before
proceeding. No change to `PUBLIC` is needed.

## Production Kubernetes (Helm)

Each release publishes the Helm chart to Docker Hub as `oci://registry-1.docker.io/gradiated/grad`, next to the images. Pulling it needs no login. The chart's source is [`server/helm/grad`](https://github.com/Gradiated/grad/tree/main/server/helm/grad); the same `.tgz` is attached to each [GitHub Release](https://github.com/Gradiated/grad/releases).

The Helm chart deploys API replicas, a `pre-install`/`pre-upgrade` migrations Job, a GPU `train` pool (`kinds: [train, trainer]`), and a CPU `import` pool (`kinds: [import, eval]`).

Argo CD applies the worker Deployments and their KEDA ScaledObjects in sync wave 1, after the API replicas are healthy. For other deployment tools, upgrade all APIs before workers that use new request fields.

### 1. Create the Secret

By default the migration Job reads the API's `database-url`. To separate
schema changes from runtime access, set `migrations.databaseSecretName` to
an existing Secret in the release namespace. Provision its `database-url`
before the install or upgrade hook runs. This setting requires
`migrations.enabled=true` and changes only the Job's Secret reference.
The chart does not create roles or grant privileges.

For a shared login, check [migration permissions](#migration-permissions)
using the API connection. For a separate migration login, complete these
steps before the first install and before each upgrade:

1. Point both URLs at the same database with the configured CA. Ensure
   the intended Grad schema exists. Give both roles schema `USAGE` and
   the migration role `CREATE` on that schema.
2. Set the same explicit `search_path` for both roles with the Grad schema
   first. The default `"$user", public` can resolve differently by login.
   Check `current_schema()` under both connections. On an existing install,
   verify that `to_regclass('grad_schema_migrations')::oid` returns the same
   non-null OID for both. Grad uses unqualified table names. Check
   [migration permissions](#migration-permissions) using the new login for
   `TEMP` and the existing owner or API login for upgrade history.
3. Before switching an existing installation, arrange ownership
   of existing Grad objects, including the migration history table. Transfer
   those objects to the migration role or ensure it inherits the owning role's
   rights. Table grants alone cannot authorize ownership changes or DDL such
   as altering a table or creating an index.
4. Configure the object creator's default privileges in the Grad schema
   **before the install or upgrade hook runs**. Helm and Argo CD can start
   the API immediately after the hook succeeds. There is no pause for
   manual grants. The API needs `SELECT` on `grad_schema_migrations` at
   startup, runtime access to application tables (`SELECT`, `INSERT`,
   `UPDATE`, `DELETE` as needed) and `USAGE` on the sequences it uses.
   Verify existing objects separately, since defaults affect only new ones.
   For example, the API needs `SELECT` on `grad_local_transfer_signers` for
   lookup and `DELETE` and `INSERT` to retire expired signers and register
   new ones. Rehearse startup, uploads and transfers before retiring prior
   access. Startup alone does not exercise those permissions.

With Argo CD, ensure the migration Secret and its `database-url` key exist
before PreSync. An ExternalSecret first applied in the following Sync
phase arrives too late. A missing Secret or key can leave the hook Pod in
`CreateContainerConfigError`. The Job has no deadline by default.

With `migrations.enabled=true`, set `migrations.activeDeadlineSeconds` to a
value from 1 to 2147483647 seconds to bound the Job, including startup, database
locks and retries. This works with either database Secret. Rehearse the
longest upgrade on a disposable database before choosing a limit. Leave
time for Pod termination and failure reporting before the Helm or Argo CD
timeout. An expired deadline can interrupt a running migration. On
`DeadlineExceeded`, check the Secret mapping, database state and migration
history before retrying. A deadline does not roll back applied changes.

For GitOps (Argo CD / `helm template`), create the Secret outside Helm and pass `secrets.create=false --set secrets.existingSecret=grad`:

```bash
kubectl create namespace grad
kubectl -n grad create secret generic grad \
  --from-literal=database-url="postgres://..." \
  --from-literal=admin-api-key-hash="$(printf '%s' "$MY_ADMIN_KEY" | sha256sum | awk '{print $1}')" \
  --from-literal=secrets-key="$(openssl rand -base64 32)"
```

| Secret key | Used by | Purpose |
| --- | --- | --- |
| `database-url` | API and migrations unless `migrations.databaseSecretName` overrides the Job | PostgreSQL 17 connection string (required) |
| `admin-api-key-hash` | API | SHA-256 hex of bootstrap admin key (`AUTH_MODE=api_key`) |
| `secrets-key` | API | Base64 32-byte `GRAD_SECRETS_KEY` |
| `redis-url` | API | Shared Valkey/Redis URL, required for multiple replicas unless supplied through `redis.url` or `redis.existingSecret` |
| `inference-api-key`, `judge-api-key` | Eval workers | API keys for `evals.inferenceBaseUrl` / `evals.judgeBaseUrl` |
| `metrics-token` | API, Prometheus, KEDA | Bearer token when `metrics.requireToken=true` |
| `trainer-api-key`, `trainer-keys-json` | API, workers | Static worker auth only (`workers.auth=static`) |
| `orchestrator-keys-json` | API | Lease worker auth only (`workers.auth` includes `lease`) |
| `aws-access-key-id`, `aws-secret-access-key` | API | Static S3 credentials (omit when using IRSA / EKS Pod Identity) |
| `cloud-auth-database-url`, `cloud-gateway-token` | API / eval workers | Cloud mode only |

### 2. Install the chart

```bash
GRAD_VERSION=0.14.1
helm upgrade --install grad oci://registry-1.docker.io/gradiated/grad --version "$GRAD_VERSION" \
  --namespace grad \
  --set secrets.create=false --set secrets.existingSecret=grad \
  --set storage.s3Bucket=my-grad-artifacts \
  --set evals.inferenceBaseUrl=https://vllm.internal.example.com/v1
```

Always pass `--version`: without it Helm installs the newest chart, and the chart's version also picks the image tags. To install from a checkout instead, use `server/helm/grad` in place of the `oci://` reference and drop `--version`. For Argo CD, register `registry-1.docker.io/gradiated` as a Helm repository with `enableOCI: "true"` and no credentials, then use it as the source's `repoURL` with `chart: grad` and `targetRevision` set to the version.

Sign in from the CLI with `grad login --base-url https://grad.internal.example --api-key "$MY_ADMIN_KEY"` (when `secrets.create=true`, read the generated key from secret `<release>-grad`, key `admin-api-key`), then mint keys for CI and SDKs with `grad keys create`.

### Key production Helm options

- **API scaling** defaults to one replica. Before increasing `api.replicaCount` or allowing the HPA to scale above one, configure shared Valkey/Redis for stream replay, worker presence and notifications. Set `redis.url`, point `redis.existingSecret` at a Secret containing `redis-url`, or supply the URL in the main Secret (`secrets.redisUrl` when Helm creates it).
- **Postgres sizing:** each API replica opens up to 11 connections (10 pooled + 1 LISTEN); size `max_connections` for `11 × maxReplicas` plus upgrade headroom. Enable API HPA with `api.autoscaling.enabled=true`.
- **GPU pool & concurrency:** each `workers.train` pod claims 1 GPU (`nvidia.com/gpu: 1`) and trains one run at a time; raise `workers.train.replicaCount` (or enable KEDA) to match your GPUs, and raise `api.queue.maxRunningPerWorkspace.train` (default `8`) if you run more than 8 GPUs.
- **Model cache & air-gapped mirrors:** mount a node-local `models.cache` (`hostPath`, writable by UID `10001`) so GPU pods don't re-download multi-GB base weights on every restart or KEDA scale-up. For air-gapped environments, set `models.mirror` (`s3://...` or path) and `GRAD_OFFLINE: "1"` in each worker pool's `env`.
- **Spot GPUs & priority:** `workers.train` defaults to a low-priority non-preempting `PriorityClass` (`-10`) and updates one GPU pod at a time (`maxSurge: 0`). On spot nodes with a 2-minute termination notice, set `workers.train.env.GRAD_RECLAIM_GRACE_SECONDS: "25"` (or `GRAD_TERMINATION_NOTICE=aws` on plain EC2).
- **NetworkPolicies & Ingress:** set `networkPolicy.enabled=true` to lock down API ingress and block worker egress to private/metadata IPs (allow private S3, inference, or MLflow/Langfuse hosts via `networkPolicy.*Egress` and `GRAD_SOURCES_EGRESS_ALLOW`). Enable `ingress.enabled=true` to expose API + Web UI (SSE responses automatically send `X-Accel-Buffering: no` and 15 s pings).
- **KEDA scale-to-zero:** set `keda.enabled=true` and `keda.workers.train.minReplicaCount=0` (see [KEDA](#keda)).

## Monitoring

`grad-server` exports `grad_*` Prometheus metrics at `/metrics` (full reference: [METRICS.md](METRICS.md)) on dedicated port `9464` in Helm. Trainer workers export `grad_trainer_*` metrics (step latency, tokens/s, NVML GPU utilization/memory, setup timing, checkpoints) on `GRAD_WORKER_METRICS_PORT` (`9465`).

Before upgrading a standalone server that serves `/metrics` or `/metrics/queue` on the API port, set `METRICS_TOKEN` and configure Prometheus and KEDA to send the same bearer token. For anonymous scrapes, set `METRICS_PORT` and restrict that listener to the monitoring network.

**Compose:** Export a dedicated random `GRAD_METRICS_TOKEN` before starting the `observability` profile. Compose passes it to the server as `METRICS_TOKEN` and mounts it as a secret for the bundled Prometheus. External scrapers can keep the published API port and must send the same bearer token. Without the token, the default Compose stack serves neither metrics route.

To rotate `GRAD_METRICS_TOKEN`, export the new value and update any external scrapers. Recreate both running services so Prometheus reloads its mounted secret. A normal `up -d` can leave Prometheus using the old token and receiving HTTP 401. Reuse the original project name, Compose files in order, profiles, environment files and environment variables, including any overrides such as `-f server/docker-compose.dev-models.yml --profile dev-models`. For the base stack, run this from the repository root.

```bash
docker compose -f server/docker-compose.yml --profile observability run --rm check-metrics-token &&
docker compose -f server/docker-compose.yml --profile observability up -d --wait --no-deps --force-recreate grad-server prometheus
```

Enable the full monitoring bundle with `kube-prometheus-stack`:

```yaml
metrics:
  requireToken: true
  serviceMonitor: { enabled: true, labels: { release: kube-prometheus-stack } }
  podMonitor: { enabled: true, labels: { release: kube-prometheus-stack } }
  prometheusRule: { enabled: true, labels: { release: kube-prometheus-stack } }
  grafanaDashboards: { enabled: true }
```

With `REDIS_URL` configured, `/metrics` reports `grad_valkey_up` as 1 on a successful ping and 0 on failure or timeout: no answer within half a second, or within the scrape's own wait if that is shorter. After startup, loss of Valkey can interrupt trainer streams while `/health/ready` continues to serve PostgreSQL-backed traffic.

Every 30 seconds each API replica also opens a fresh connection and checks for PONG within three seconds. Confirm that `grad_redis_probe_last_success_timestamp_seconds` advances and `grad_redis_probe_failures_total` stays flat after networking changes. The existing connection can keep working when new connections fail.

In Cloud mode, `grad_price_list_age_seconds` measures time since the last successful price refresh. Until the first confirmation, age is `+Inf` and `grad_price_list_confirmed` is zero. Monitor `grad_usage_export_lag_seconds` and `grad_usage_export_pending_rows` for delayed exports, `grad_usage_export_failures_total` for failed attempts and `grad_usage_parked_rows` for permanent rejections. If the billing ledger cannot be sampled within half a second, Grad omits its backlog gauges and still publishes queue metrics.

Import [`deploy/grafana/grad.json`](../deploy/grafana/grad.json) into any Grafana instance. Aggregate Postgres-backed gauges across replicas with `max`, not `sum`.

### KEDA

Configure `keda.trigger` as either:
- **`prometheus` (default):** scales each worker pool on `grad_jobs_open` (queued + running) from `keda.prometheus.serverAddress`.
- **`metrics-api`:** polls `grad-server`'s `/metrics/queue?kinds=...` directly - no Prometheus or DB credentials required.

Both triggers count dataset folds, filters and exports for pools with the `import` kind, alongside imports and source syncs. Upgrade the API and chart together for this behavior. The API reports dataset work separately under `kind="dataset"`. Use `/metrics/queue?kinds=dataset` for dataset work alone or `?kinds=import` for the whole import queue. Jobs waiting behind their own workspace concurrency cap (`grad_jobs_over_workspace_limit`) never trigger scale-up.

Use one autoscaler for the import pool. A separate dataset scaler would count the same dataset backlog again. For interactive GPU trainers, keep the default `[train, trainer]` kinds. A worker configured with only `train` cannot claim trainer jobs. The Prometheus trigger uses the listed GPU kinds, while the metrics API includes trainers in the aggregate train depth.

### Tracing and structured logs

Set `OTEL_EXPORTER_OTLP_ENDPOINT` to export end-to-end traces across HTTP requests, Postgres, S3, and worker jobs (`traceparent` propagated automatically). All components log single-line JSON to stdout carrying `request_id`, `trace_id`, `job_id`, `run_id`, `worker_id`, and `workspace_id`, with API keys, tokens, and presigned URLs automatically redacted.

### Alerts & Runbook

All chart alerts are `severity: warning`. Commands below assume release `grad` in namespace `grad`.

#### GradApiErrorRateHigh
More than 5% of API requests return 5xx over 5 min (501s excluded). Inspect errors: `kubectl -n grad logs -l app.kubernetes.io/component=api --since=15m | grep '"level":"error"'`. Check for `database_unavailable` ([GradDatabaseErrors](#graddatabaseerrors)), `storage_unavailable` ([GradStorageErrors](#gradstorageerrors)), `auth_unavailable`, or `storage_object_missing` ([Backup and restore](#backup-and-restore)). If isolated to one pod, restart that pod.

#### GradJobQueuedTooLong
Oldest claimable job waited > 30 min. Verify worker pods (`kubectl -n grad get pods -l app.kubernetes.io/component=worker`), KEDA (`kubectl -n grad get scaledobject`), and `grad_jobs_unfit` (runs requiring more VRAM than any online GPU).

#### GradRunSetupSlow
Runs spend > 10 min (p90) before step 1. Check `grad_trainer_setup_duration_seconds{step}` or the run's `"Ready to train in ..."` event. Usually caused by cold model downloads on ephemeral `emptyDir` caches - configure a persistent node-local `models.cache` or regional `models.mirror`.

#### GradNoWorkersForQueuedJobs
Jobs have queued for 15 minutes without a lease of that kind. Source syncs use import leases. Dataset folds, filters and exports have their own alert even when the import pool handles them. Interactive trainers also have their own alert. A shared pool can be busy on another kind, so check capacity alongside `kubectl -n grad describe pod` (image pull, GPU quota, PriorityClass) and `grad_worker_auth_total{result!="ok"}` (ServiceAccount mapping or static worker key mismatch).

#### GradJobFailureRateHigh
More than 25% of jobs failed over 30 min (≥ 3 failures). Break down `grad_job_failures_total` by `error_code`: `attempts_exhausted` (check worker logs by `job_id`, often OOM), `preemptions_exhausted` (tune `GRAD_RECLAIM_GRACE_SECONDS` or checkpoint cadence), `invalid_artifact`, `source_unavailable`, or `job_error`.

#### GradUsageBacklogIncomplete
A Cloud replica reported incomplete billing samples more than 10% of the time over ten minutes. Grad reads up to 10,001 pending rows in export order and up to 10,001 parked rows. A count of 10,001 is a lower bound. If pending rows exceed 10,000, lag measures the oldest event in the sample and may understate the age of a requeued event outside it. Check the export cursor and billing ingest. If gauges are missing, check PostgreSQL pool saturation and locks on `grad_usage_export`. Both truncated and failed samples report `grad_usage_backlog_sample_complete 0`. Queue metrics continue independently.

#### GradUsagePushLagging
Cloud mode: usage export lagged > 30 min. Rows stay safely in Postgres. Check `grad_usage_export_failures_total`, API logs for `"usage export"`, and `pg_stat_activity` for long-running open transactions holding back the export cursor.

#### GradUsageRowsParked
Cloud mode: billing permanently rejected (422/409) one or more usage rows and parked them. Fix the billing mismatch, then re-enqueue them following [Parked usage rows](CLOUD_MODE.md#parked-usage-rows).

#### GradUsageFlushLagging
A running attempt has written no usage row for > 15 min. Check whether the worker hung/partitioned (lease will expire and requeue) or whether DB writes are failing (`grad_maintenance_step_errors_total`).

#### GradTokenReviewSaturated
In-flight Kubernetes TokenReviews hit the per-replica cap (8). Check Kubernetes API latency (`grad_token_review_duration_seconds`) or unexpected token traffic. Previously verified tokens remain valid for up to 15 min.

#### GradDatabaseErrors
More than 5% of Postgres queries failed over 5 min. Check Postgres health, failover status, CPU/disk, and `max_connections` utilization. Clients automatically retry `503 database_unavailable`.

#### GradStorageErrors
Object storage requests are failing repeatedly. Check bucket health, IRSA/Pod Identity/static credentials, KMS permissions, and API logs for the S3 error code.

#### GradDatasetFoldBacklog

A dataset version has been pending for more than 15 minutes. New versions become readable only after a fold job (job kind `dataset`, run by the CPU workers of the import pool) merges them; until then reads, runs and evals use the dataset's last ready version ([DATASET_STORAGE.md](DATASET_STORAGE.md#folds)). Check that the import pool has workers (`grad_workers_online{kind="dataset"}`) and look for failed `dataset` jobs in the worker logs. A dataset over 4M records folds at most every `GRAD_DATASET_FOLD_INTERVAL_SECONDS` (120).

#### GradMaintenanceStalled
No API replica has completed both job and trainer maintenance successfully for five minutes. Check `grad_maintenance_step_errors_total` by step and inspect the API logs. Job maintenance can still expire leases when trainer maintenance fails.

#### GradSourcePaused
A trace source paused after 10 consecutive sync failures. Run `grad sources list` to view the error, rotate its integration's credentials with `grad integrations update NAME` (which resumes every source using it), or trigger `grad sources sync ID`.

## Backup and restore

Back up **PostgreSQL** and your **S3 bucket** together, plus `GRAD_SECRETS_KEY` (or your KMS key) and `ADMIN_API_KEY_HASH`.

**Always snapshot Postgres first, then sync the bucket.** Because `grad` writes content-addressed objects before committing DB rows and deletes rows before objects, a bucket backup taken after a DB snapshot is guaranteed to contain every referenced object (enable 7-day S3 versioning to cover concurrent checkpoint expirations).

```bash
# Live backup
pg_dump -Fc "$DATABASE_URL" > grad.dump
aws s3 sync s3://my-grad-artifacts s3://my-grad-backup/latest
```

Restore by scaling `grad` to zero, restoring Postgres and S3, then upgrading via Helm (which runs migrations and restores replicas). The block reads the chart version the release already runs and installs that version's chart from its GitHub Release, which has every version, so the restore doesn't also upgrade:

```bash
GRAD_VERSION=$(helm get metadata grad --namespace grad -o json | jq -r .version)
kubectl -n grad scale deploy -l app.kubernetes.io/instance=grad --replicas 0
pg_restore --no-owner --exit-on-error -d "$DATABASE_URL" grad.dump
aws s3 sync s3://my-grad-backup/latest s3://my-grad-artifacts
helm upgrade grad --namespace grad --reuse-values \
  "https://github.com/Gradiated/grad/releases/download/v${GRAD_VERSION:?could not read the installed chart version}/grad-$GRAD_VERSION.tgz"
```

Any job active at snapshot time resumes automatically from its latest checkpoint after its old lease expires, with no duplicate billing.

## Retention

Managed Cloud checks the workspace retention period through the product auth
reader. A missing policy or failed lookup never enables expiration. A configured
period (7–365 days) applies to inactive datasets after their latest update or
job completion, per-example evaluation outputs after completion and expiring
intermediate checkpoints. Released models and best and final checkpoints are
excluded. Deleting a dataset detaches finished jobs and preserves run history.
Cleanup of unreferenced objects is asynchronous. Versioned storage can retain
noncurrent versions independently. Self-hosted servers do not poll Cloud.

If a local file disappears, verify the original volume is mounted at
`GRAD_STORAGE_DIR`. Grad retries each missing primary file every five minutes
for `ORPHAN_BLOB_DAYS` (seven days by default). After that, the orphan scan
takes over. It removes unreferenced files older than that threshold on the
next pass that sees them, including after a remount. An unavailable storage
root keeps retries pending. A missing file alone does not confirm physical
deletion.

After switching to S3, keep the original `GRAD_STORAGE_DIR` mounted and writable
until legacy local dataset parts are gone. Their layout is outside the orphan
scan, so missing legacy files stay queued for retry until removed by Grad.
To match the hash in the log to a row in `grad_content_cleanup`, compare it with
`encode(sha256(convert_to(key, 'UTF8')), 'hex')` in PostgreSQL.

- **Run checkpoints:** active runs retain their last 3 checkpoints plus their best by eval score. Kept checkpoints expire after `checkpoint_ttl_days` (default 30), while every completed run's best and final checkpoints are retained permanently.
- **Trainer checkpoints:** expire according to `ttl_s` / `checkpoint_ttl_s` (`PATCH /v1/checkpoints/{id}` updates TTL or makes them permanent).
- **Released artifacts:** immutable and never expire (promoting a checkpoint copies it under `artifacts/`).
- **Events & staged uploads:** run events retain for `JOB_EVENT_RETENTION_DAYS` (90); unused uploads and orphan blobs sweep after 7 days.

### Uploaded training media

Images and WAV audio uploaded via `POST /v1/media` follow the workspace
retention period when workspace retention is configured. The clock starts
at the latest upload or completion of a trainer operation using the file,
whichever came later. Pending operations keep their media available.
Uploading the same file again refreshes its lifetime within that workspace.

## Permanent S3 version cleanup

On versioned S3, ordinary deletes hide files. A successful dataset DELETE
confirms the catalog change. It does not confirm destruction of every copy.
For UUID workspaces, opt in with `GRAD_QUEUE_VERSION_PURGE=true` on all
servers and run `grad-server purge-versions` once a minute with no overlapping
invocations. Run migrations first. Use the same database, bucket and region
as the API and a separate identity with ListBucketVersions and
DeleteObjectVersion only on the approved prefixes. Never grant the API those
permissions. Test with disposable data before enabling this irreversible mode.

After a successful S3 delete, maintenance queues eligible keys. The worker
checks the workspace against dataset deletion records, expired evaluations,
retired training media, finished dataset and import job outputs or expired
intermediate run checkpoints. For encrypted checkpoints and live trainer
exports it can also retire the separate job staging key under `ws/` once
the job finishes. A queued run waiting for secure checkpoint delivery can
also release its checkpoint staging upload during the hold. In both cases
the workspace, job, attempt and digest must match the published record.
The worker locks and checks references again, requires a current delete
marker before deleting any data versions and verifies the exact key afterward.
A reused key with a live version blocks deletion. Released artifacts and best
and final checkpoints are excluded. Objects deleted before activation, all
staged files under `uploads/` and files without ownership evidence keep the
bucket lifecycle. Orphan scans still control when untracked files are found.

Monitor nonzero exits and the age of the oldest queued request in
`grad_version_purge`. Each run considers at most 32 keys and deletes up
to 32 immutable versions per key. Longer histories stay queued. Each batch
starts at the latest delete marker and rechecks ownership and references.
Only a final listing without data versions confirms deletion. Incomplete
listings without a safe continuation require investigation. Failed keys
retry after five minutes.

By default, more than 1,000 queued keys stops the worker. Requests waiting
on unfinished training runs and interactive trainers are excluded. Eligible
staging uploads for runs held for secure resume count toward the limit. Before
raising the threshold, verify the backlog against expected deletions and
compare logged key hashes with the database. For a reviewed recovery, set `versionPurgeQueueLimit`
in Helm or `GRAD_VERSION_PURGE_QUEUE_LIMIT` on the worker to a finite
integer from 1 to 100000 covering the verified backlog. The next invocation
can drain existing requests without database edits. This does not change
batch sizes. Remove the override after recovery and before rolling back to
an older chart. Stop the worker to pause destruction. Disabling `GRAD_QUEUE_VERSION_PURGE` stops new purge
requests. Ordinary deletion continues in the original bucket, including
pending cleanup. Noncurrent versions from those deletes follow bucket
lifecycle. Existing purge requests remain queued for the worker. Neither
action restores erased versions. This does not purge PostgreSQL backups or external
copies.

The Helm switch `versionPurgeEnabled` requires AWS S3 without a custom
endpoint and separate AWS workload identities. In this mode the API does
not read static AWS credentials from the runtime Secret. Set `versionPurgeImage` to
a reviewed `repository@sha256:<digest>` after the API rollout passes. API
image changes leave this pin untouched. Set `versionPurgeDatabaseSecret`
to a separate Secret containing `database-url`. The worker needs SELECT,
DELETE and UPDATE (retry_at) on `grad_version_purge`, plus read access to
the ownership and reference columns queried in `server/store/src/purge.rs`
and `server/store/src/referenced.sql`. Do not reuse the API or migration
role.

The existing column grants suffice for an image upgrade. Before enabling
encrypted model writes, grant the dedicated purge role and API collector
`SELECT (trainer_id, attempt) ON grad_artifacts` in addition to those grants.
Keep both columns readable until encrypted staging cleanup finishes. Without
them the purge worker defers trainer and encrypted checkpoint staging keys.
No access to artifact manifests or key material is needed.

Bind the S3 identity to `<release>-version-purge`. With chart-managed
networking, configure `networkPolicy.workerDnsTo` and explicit
`networkPolicy.versionPurgeEgress` destinations and ports for PostgreSQL,
Pod Identity and S3. With external networking, enforce equivalent isolation.

The worker retries hidden versions while a temporary reference exists.
A live replacement retires the stale request without erasing any versions.
Never grant the worker access to `uploads/`. A presigned PUT can replace a
staged file between the age check and the ordinary S3 delete. The delete
can hide that replacement. The worker excludes all files under `uploads/` from
permanent deletion, even after a completed import. The ordinary orphan
sweep defaults to seven days. Configure bucket lifecycle expiration for
noncurrent versions separately. Workspace retention does not shorten it.

**Upgrading an existing purge deployment requires a coordinated pause.**
Before starting the Helm upgrade or running migration 0063, stop every old
API collector, suspend the CronJob and wait for running purge Jobs to exit.
Helm runs the migration hook before replacing API pods. Older collectors
use the old queue key and older workers ignore the bucket. Keep the feature
disabled through migrations 0063 and 0064 and the API rollout. After the
API passes its health checks, pin a compatible worker and re-enable purge.
Do not start old binaries against the migrated database with purge enabled.

Before changing buckets, stop new writes and drain **both**
`grad_content_cleanup` and `grad_version_purge` against the original bucket.
Then pause collectors and Jobs for the switch. Pending orphan replays with
no `purge_bucket` and legacy purge requests with an empty `bucket` need
independent evidence of the original bucket before
an operator fills it in. A missing object in a new bucket proves nothing
about the original delete.
Mismatched or unknown buckets and mutable `null` versions require operator
review. Restore the original bucket configuration or reconcile the affected
keys independently. Never retarget queued requests to a replacement bucket.
The worker does not delete `null` versions, which a PUT can replace if
versioning is suspended.

The CronJob schedules only on nodes labelled
`gradiated.com.node-restriction.kubernetes.io/purge-egress=verified`.
Use NodeRestriction and grant this label only after verifying that egress
is denied from pod creation until policies take effect. Standard-mode VPC
CNI alone does not meet that requirement. Keep the feature off unless
the startup isolation check passes, and remove the label before changing
the verified network configuration.
