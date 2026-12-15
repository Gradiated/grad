# Self-Hosting Guide

Self-hosted `grad` requires **PostgreSQL 17** and **S3-compatible object storage** (AWS S3, SeaweedFS, MinIO, Cloudflare R2), plus **Valkey / Redis** (`REDIS_URL`) for multi-replica API deployments (ephemeral worker presence, read-through caches, cross-replica pub/sub, maintenance leader locks, and trainer SSE token streaming; single-replica deployments fall back to in-process memory when unset).

`grad-server` is a training and evaluation control plane; to serve trained artifacts self-hosted, download the verified bundle with `grad artifacts download` and load it on vLLM, SGLang, or the standalone loaders in [ARTIFACT_FORMATS.md](ARTIFACT_FORMATS.md).

## Local stack (`grad local up`)

`grad local up` runs PostgreSQL 17, SeaweedFS (S3), Valkey, `grad-server`, a CPU trainer worker, and an eval worker in Docker from any directory:

```bash
grad local up      # API & Web UI on http://127.0.0.1:18787, one mprocs pane per service
grad local up -d   # the same core services in the background (CI, scripts, agents)
```

The default stack probes a local accelerator on startup. Override selection
with `GRAD_TRAINER_DEVICE=cpu`, `mps`, `cuda:0` or `rocm:0`. Auto mode reports
a failed setup and continues on CPU. An explicit accelerator request reports
an error if its probe fails. Custom Compose files and custom CPU images
require explicit accelerator selection.

- Apple Silicon with macOS 14+ and `uv` runs the matching trainer natively
  using the CPU image's Python source and hashed dependencies. Only use
  trusted images. Check the native worker with `grad local status` and
  follow its output with `grad local logs metal --follow`. The reported
  memory budget is the amount reserved for scheduling, not total system RAM.
  The first job may take longer to initialize. `grad local down` stops the
  worker and keeps its Python environment for reuse. Add `--volumes` to
  delete the stack data and that project's environment.
- Linux uses the NVIDIA Container Toolkit or AMD CDI with Docker Compose
  2.24.4+. The GPU image downloads on first use. Select an attached device
  by its host index. Each worker sees one allocation.
- Metal and ROCm workers accept SFT on `test/tiny-qwen3` by default.
  Other jobs can still use the CPU. On self-hosted servers set
  `GRAD_PORTABLE_SFT_MODELS` to a comma-separated list of tested model IDs.
  Upgrade the server before these workers so it enforces the model list.

### AMD training without Gradiated Cloud

On a Linux host with AMD CDI, use `GRAD_TRAINER_DEVICE=rocm:0 grad local up`.
For a source deployment using Compose directly, the following example selects
GPU 0 on a host where its render node is `renderD128`. Adjust the node and
`GRAD_AMD_DEVICE_INDEX` together for other allocations. Keep the existing
local credentials and storage configuration.

```bash
export GRAD_KFD_GID=$(stat -c %g /dev/kfd)
export GRAD_RENDER_GID=$(stat -c %g /dev/dri/renderD128)
docker compose -f server/docker-compose.yml -f cli/assets/dev-models.yml \
  -f server/docker-compose.rocm.yml --profile gpu up -d --build
```

With the AMD Kubernetes device plugin, set `workers.train.gpuResource=amd.com/gpu`,
`workers.train.image.tag=<your-version>-rocm` and `workers.train.kinds=[train]`.
If the runtime preserves host device ownership, set
`workers.train.supplementalGroups` to the numeric group IDs for `/dev/kfd`
and the allocated render nodes. Run `stat -c %g /dev/kfd /dev/dri/renderD* | sort -u`
on the worker nodes and use the distinct device GIDs, for example `[44, 108]`.
Use nodes with consistent device groups in each pool.
Set `api.env.GRAD_PORTABLE_SFT_MODELS` to an approved catalog model ID before
submitting work. Keep a general worker for other recipes or interactive sessions.
Use a fixed replica count with `keda.enabled=false` for ROCm. The chart's KEDA
trigger counts all open training jobs, including those a portable worker cannot claim.
A GPU worker exits if its optimizer probe fails so it never claims jobs it cannot
run. Use a separate CPU worker for imports and dataset jobs that must remain
available during GPU outages.
The server matches workers locally. Neither path requires a cloud autoscaler.

### Local process controls

In a terminal with [mprocs](https://github.com/pvolok/mprocs) installed (`brew install mprocs` or `cargo install mprocs`), each service gets a pane (if mprocs is missing in a terminal, `grad local up` offers to install it with Homebrew). The core services start; the optional ones are stopped panes you start when you need them:

| Pane                 | Starts                                                                 |
| -------------------- | ---------------------------------------------------------------------- |
| `grad-dev-inference` | A CPU OpenAI-compatible endpoint for evals on the test models          |
| `grad-trainer-gpu`   | Linux GPU trainer (automatic when detected)                            |
| `grafana`            | Prometheus (18789) and Grafana with the grad dashboards (18788)        |

If automatic GPU startup fails, the GPU pane controls a surviving container without recreating it. If none survives, the pane is hidden until you retry with `grad local up`.

Stopping a pane stops its containers. With Metal, core panes only follow logs so the services stay available while the native trainer drains. Quitting mprocs stops the stack. The native worker gets 30 seconds to hand back its job and exits after 35 seconds if still stuck. With `-d`, `--json`, no terminal or no mprocs, the core services and detected trainer start in the background.

On first boot, `grad local up` generates random admin, trainer, workspace-secrets, and S3 keys, saves them to the `local` CLI profile (`0600`), sets `local` as the default profile if none exists yet, runs migrations, and waits for `/health/ready`:

```bash
export GRADIATED_PROFILE=local   # only needed if you already have another default profile
grad doctor
grad models list
```

Manage the stack with `grad local status`, `grad local logs [SERVICE] [--follow]`, `grad local down [--volumes]`, and `grad local reset` (wipes volumes and keys).

- **Test models:** every local stack registers `test/tiny-qwen3`, `test/tiny-qwen3-teacher`, `test/tiny-bert`, and `test/tiny-judge` (random tiny weights; artifacts are marked test-only), so training, evals, and artifact downloads run end to end in seconds without a GPU. Evals call the `grad-dev-inference` pane; export `GRAD_INFERENCE_BASE_URL` before `grad local up` to use your own endpoint instead.
- **Port collisions:** all host ports bind to `127.0.0.1` only. Busy default ports automatically shift to a free port in `18790–18809` and update your `local` profile (`grad local status` prints the active URLs).
- **Local observability sources:** to sync from a local provider (such as Langfuse on port 3000), create its integration with `--host http://host.docker.internal:3000` and start with `GRAD_SOURCES_EGRESS_ALLOW=172.16.0.0/12 grad local up`.
- **Custom compose & resource caps:** pass `--file` (or `GRAD_COMPOSE_FILE`) to layer overrides; tune container memory with `GRAD_SERVER_MEMORY`, `GRAD_TRAINER_MEMORY`, `GRAD_TRAINER_GPU_MEMORY`, `GRAD_TRAINER_SHM_SIZE` (default `2g` for vLLM LoRA hot-sync), `GRAD_DEV_INFERENCE_MEMORY`, `GRAD_POSTGRES_MEMORY`, `GRAD_S3_MEMORY`, `GRAD_VALKEY_MEMORY`, and `GRAD_EVAL_WORKER_MEMORY`.

### Images

Public multi-arch container images are published on Docker Hub (no login required):

| Image | Platforms | Release tags |
| --- | --- | --- |
| [`docker.io/gradiated/grad-server`](https://hub.docker.com/r/gradiated/grad-server) | `linux/amd64`, `linux/arm64` | `X.Y.Z`, `latest` |
| [`docker.io/gradiated/grad-trainer`](https://hub.docker.com/r/gradiated/grad-trainer) (CPU) | `linux/amd64`, `linux/arm64` | `X.Y.Z`, `latest` |
| [`docker.io/gradiated/grad-trainer`](https://hub.docker.com/r/gradiated/grad-trainer) (CUDA) | `linux/amd64` | `X.Y.Z-gpu`, `latest-gpu` |

Use `--image-tag TAG` with `grad local up` to select a specific tag, or mirror images via `GRAD_SERVER_IMAGE` / `GRAD_TRAINER_IMAGE` / `GRAD_TRAINER_GPU_IMAGE` (Helm: `api.image.repository` and `workerDefaults.image.repository`). Every release image includes an SBOM and provenance attestation.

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

- **Loopback local defaults:** `grad local up` binds all exposed ports strictly to `127.0.0.1`, keeps Postgres internal, enables `AUTH_MODE=api_key`, and generates random credentials.
- **API keys & credential hygiene:** on self-hosted servers (`AUTH_MODE=api_key`), both the CLI and all four SDKs authenticate with workspace API keys (`grad login --base-url URL --api-key KEY` or `GRADIATED_BASE_URL` + `GRADIATED_API_KEY`; mint scoped keys with `grad keys create`). OAuth `grad login` sessions are for Gradiated Cloud and used by the CLI only (the SDKs accept API keys only). `grad login` and `grad local up` write `$XDG_CONFIG_HOME/gradiated/config.json` with mode `0600` in a `0700` directory; `grad doctor` warns if permissions loosen.
- **Unprivileged containers & isolated pools:** all images run non-root. In Helm, `workers.import` isolates integration credentials and source syncs from GPU pods, `NetworkPolicy` restricts ingress/egress, and `INTERNAL_PORT` separates internal routes from public traffic.
- **No remote media fetches (SSRF protection):** multimodal inputs accept only inline base64 data URIs or workspace-scoped `POST /v1/media` uploads; `http(s)://` and `file://` URLs are rejected (`422 invalid_media_uri`).

## Server configuration

| Variable | Default | Notes |
| --- | --- | --- |
| `HOST` / `PORT` | `127.0.0.1` / `8787` | Listener bind address and port (containers set `HOST=0.0.0.0`). |
| `AUTH_MODE` | `api_key` | `api_key` (requires `ADMIN_API_KEY_HASH`), `none` (dev only; enforces loopback/private `Host` and CORS guards), or `cloud` ([CLOUD_MODE.md](CLOUD_MODE.md)). |
| `AUTH_MODE_NONE_ALLOW_REMOTE` | `false` | Allows `AUTH_MODE=none` on a non-loopback `HOST` (private networks only). |
| `ADMIN_API_KEY_HASH` | none | SHA-256 hex of the bootstrap admin key used to mint workspace keys via `/v1/keys`. |
| `TRAINER_API_KEY` or `TRAINER_API_KEY_HASH` | none | Platform worker key (all job kinds) for `GRAD_WORKER_AUTH=static`. |
| `TRAINER_KEYS_JSON` | none | Scoped static worker keys by job kind: `[{"label": "gpu", "sha256": "<hex>", "kinds": ["train", "trainer"]}]`. |
| `GRAD_WORKER_AUTH` | `static` | Comma-separated worker auth modes tried in order: `static`, `kubernetes`, `lease`. |
| `GRAD_WORKER_K8S_SERVICE_ACCOUNTS` | none | `kubernetes` mode map of `namespace/serviceaccount` to allowed job kinds. |
| `GRAD_ORCHESTRATOR_KEYS_JSON` | none | `lease` mode orchestrator keys allowed to mint lease tokens on `INTERNAL_PORT`. |
| `INTERNAL_PORT` | off | Internal-only port for `lease` token minting and/or Cloud internal routes (never exposed publicly). |
| `DATABASE_URL` | required | PostgreSQL 17 connection string (direct or session-mode; avoid transaction-pooling PgBouncer). |
| `PGSSLROOTCERT` | none | PEM CA bundle path enforcing `verify-full` TLS on all Postgres connections ([Postgres TLS](#postgres-tls)). |
| `MIGRATE_ON_BOOT` | `true` | Set `false` when running migrations via a separate Job (`node dist/main.js migrate`). |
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
| `GRAD_SECRETS_KEY` / `GRAD_SECRETS_KEYS_OLD` | none | Base64 32-byte key(s) encrypting integration credentials at rest (keep old keys in `_OLD` during rotation). Without it (or `GRAD_SECRETS_KMS_KEY_ID`), the integration endpoints answer `501`. See [INTEGRATIONS.md](INTEGRATIONS.md). |
| `MAX_ATTEMPTS` | `10` | Max failed/lost attempts before a job fails permanently. |
| `MAX_PREEMPTIONS` | `20` | Max consecutive preemptions without progress (checkpoint/outputs) before failing. |
| `GRAD_MAX_RUNNING_PER_WORKSPACE_TRAIN`, `GRAD_MAX_RUNNING_PER_WORKSPACE_IMPORT`, `GRAD_MAX_RUNNING_PER_WORKSPACE_EVAL`, `GRAD_MAX_RUNNING_PER_WORKSPACE_TRAINER` | `8` each | Max concurrent running jobs per workspace for each kind (parked trainers do not count). |
| `GRAD_MAX_QUEUED_PER_WORKSPACE` | `500` | Max queued jobs per workspace before returning `429 queue_limit` (source syncs exempt). |
| `GRAD_WORKER_AUTOSCALING` | `false` | Set `true` when GPU workers scale from zero (KEDA) so waiting runs report autoscaling status. |
| `SOURCE_SYNC_INTERVAL_SECONDS` | `60` | Minimum interval between syncs of the same trace source. |
| `SOURCE_RECONCILIATION_SECONDS` | `3600` | How far back scheduled reconciliation rereads timestamp-based sources. Set `0` to disable these rereads. Providers with change cursors use their own checkpoints. |
| `MAINTENANCE_INTERVAL_MS` | `15000` | Interval for background lease expiry, retention sweeps, and metric gauge refreshes. |
| `SHUTDOWN_DRAIN_SECONDS` | `0` | Grace window on SIGTERM where `/health/ready` returns 503 while in-flight requests finish (Helm: `5`). |
| `JOB_EVENT_RETENTION_DAYS` | `90` | Days to retain run metrics and job events. |
| `ORPHAN_BLOB_DAYS` | `7` | Days before unreferenced job blobs and staged uploads are deleted. |
| `SSE_POLL_MS` | `2000` | Safety poll interval backing Postgres `LISTEN/NOTIFY` run event streams. |
| `REDIS_URL` | none (in-memory) | Valkey/Redis 6.2+ URL (`redis://` or `rediss://`) for multi-replica API deployments (worker presence, caches, pub/sub, leader locks, and trainer SSE token streaming). |
| `REDIS_REQUIRED_AT_STARTUP` | `false` | Require `REDIS_URL` and a successful PING before starting the API and maintenance. Any boot migrations run before this check. The API retries for 75 seconds with up to one second between attempts. The final PING can take up to two more seconds. Budget for bootstrap plus this 77-second window. With the check enabled, Helm allows about 200 seconds instead of 120. For slower migrations set `api.startupFailureThreshold` (one probe every two seconds). The server image gives all containers a 200-second health check start period. Override it with `docker run --health-start-period` or Compose `healthcheck.start_period` if needed. Startup fails if the cache remains unavailable. Later outages leave the existing readiness and retry behavior unchanged. |
| `REDIS_CA_FILE` | none | Optional PEM CA bundle for `rediss://` connections. |
| `METRICS_ENABLED` | `true` | Expose Prometheus metrics at `/metrics` and KEDA queue depth at `/metrics/queue`. |
| `METRICS_PORT` | the API port | Optional separate listener port for `/metrics` and `/metrics/queue`. |
| `METRICS_TOKEN` | none | Require `Authorization: Bearer <token>` on metrics endpoints. |
| `METRICS_WORKSPACE_LABEL` | `false` | Emit per-workspace `grad_workspace_jobs{workspace}` gauge (use only with small workspace counts). |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | none (tracing off) | Enable OpenTelemetry OTLP/HTTP tracing (supports standard `OTEL_*` env vars). |
| `UI_ENABLED` | `true` (`false` with `AUTH_MODE=cloud`) | Serve the built-in Web UI at `/`. |
| `GRAD_CONSOLE_URL` | none | Optional base URL used to populate `console_url` links on API responses (runs, trainers, evals, datasets, artifacts, checkpoints, `GET /v1/whoami`). `grad ui` and `grad <resource> view` open those links only on Gradiated Cloud; on a self-hosted server they open grad's own Web UI. |
| `GRAD_CORS_ORIGINS` | none (CORS off) | Comma-separated allowed browser origins for `/v1` (bearer tokens only). |
| `GRAD_SECRETS_KMS_KEY_ID` | none | AWS KMS key ID/ARN/alias for envelope-encrypting integration credentials ([CLOUD_MODE.md](CLOUD_MODE.md#secrets-on-kms)). |
| `UI_DIR` | the image's `/app/ui` | Override path to built Web UI static assets. |

### Queue fairness

- **Per-workspace fairness:** among workspaces below their running cap, the workspace with the fewest active jobs of that kind claims next - preventing one noisy workspace from starving others.
- **GPU tier matching:** GPU workers report VRAM (`nvidia-smi` or `GRAD_WORKER_GPU`) and claim runs matching `min_gpu_memory_gb`, prioritizing jobs that no smaller online GPU can fit.
- **Visibility:** queued runs report `queue_position` and `queue_message` across the CLI, TUI, SDKs, and Web UI; runs exceeding all online GPU sizes increment `grad_jobs_unfit`.

### Worker authentication

Workers authenticate `/v1/trainer-jobs/*` requests using `GRAD_WORKER_TOKEN`, `GRAD_WORKER_TOKEN_FILE` (re-read automatically on rotation), or `TRAINER_API_KEY`. Configure `GRAD_WORKER_AUTH` as a comma-separated list of modes tried in order:

| Mode | How it works | Recommended for |
| --- | --- | --- |
| `static` (default) | Constant-time SHA-256 match against `TRAINER_KEYS_JSON` (scoped by job kind) or `TRAINER_API_KEY(_HASH)`. | `grad local up`, Docker Compose, small VM fleets. |
| `kubernetes` | Projected 1-hour ServiceAccount JWT (`aud: grad`) verified via Kubernetes `TokenReview` and mapped via `GRAD_WORKER_K8S_SERVICE_ACCOUNTS`. Zero static secrets to rotate; tolerates 15-min API server blips for previously verified tokens. | Production Kubernetes (Helm chart default). |
| `lease` | Short-lived `gradwt_` tokens (max 7 days) minted by an external fleet orchestrator on `INTERNAL_PORT`, bound to `host_id`, `kinds`, and `gpu_memory_gb`. | Elastic/borrowed GPU fleets outside the cluster. |

Lease token API (on `INTERNAL_PORT` with an orchestrator bearer key from `GRAD_ORCHESTRATOR_KEYS_JSON`):

```http
POST /internal/v1/worker-tokens
Authorization: Bearer <orchestrator key>
{"host_id": "gpu-host-17", "lease_id": "lease-8c1f", "kinds": ["train", "trainer"], "gpu_memory_gb": 80, "expires_at": "2026-11-28T06:00:00Z"}

DELETE /internal/v1/worker-tokens/lease-8c1f
```

Start leased trainers with `GRAD_WORKER_ID=<host_id>`. Drain a leased worker with SIGTERM before revoking its token so active jobs hand back as preemptions rather than failed attempts.

### Postgres TLS

Set `PGSSLROOTCERT` to a PEM CA bundle to enforce `sslmode=verify-full` (certificate chain + hostname check) across `DATABASE_URL`, `migrate`, and Cloud auth DB connections. For Amazon RDS/Aurora, mount the [AWS RDS global CA bundle](https://truststore.pki.rds.amazonaws.com/global/global-bundle.pem) via Helm's `database.caBundle`:

```bash
curl -fsSLo global-bundle.pem https://truststore.pki.rds.amazonaws.com/global/global-bundle.pem
kubectl -n grad create configmap rds-ca --from-file=ca.pem=global-bundle.pem
helm upgrade --install grad server/helm/grad --namespace grad \
  --set database.caBundle.configMap.name=rds-ca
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
node dist/main.js worker --kinds eval
```

| Variable | Default | Notes |
| --- | --- | --- |
| `GRAD_SERVER_URL` | `http://127.0.0.1:8787` | Control plane base URL. |
| `GRAD_WORKER_TOKEN` / `GRAD_WORKER_TOKEN_FILE` | none | Worker bearer token or rotating token file path. |
| `TRAINER_API_KEY` | none | Fallback static worker key scoped to `eval`. |
| `GRAD_INFERENCE_BASE_URL`, `GRAD_INFERENCE_API_KEY` | none | OpenAI-compatible endpoint for models under eval (receives `X-Grad-Workspace` header). |
| `GRAD_JUDGE_BASE_URL`, `GRAD_JUDGE_API_KEY` | inference endpoint | OpenAI-compatible endpoint for `Judge` rubric items. |
| `EVAL_CONCURRENCY` | `8` | Max concurrent model/judge calls per worker. |
| `GRAD_EVAL_CAPACITY_WAIT_SECONDS` | `720` | Max seconds a call waits in place on `503 capacity_unavailable` or `429` before failing the eval. |
| `GRAD_WORKER_ID` | hostname | Worker identifier shown in leases and logs. |
| `GRAD_LEASE_SECONDS` / `GRAD_POLL_INTERVAL_S` | `180` / `1` | Lease duration and idle poll interval. |

## Production Kubernetes (Helm)

The Helm chart (`server/helm/grad`) deploys API replicas, a `pre-install`/`pre-upgrade` migrations Job, a GPU `train` pool (`kinds: [train, trainer]`), and a CPU `import` pool (`kinds: [import, eval]`).

### 1. Create the Secret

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
| `database-url` | API, migrations | PostgreSQL 17 connection string (required) |
| `admin-api-key-hash` | API | SHA-256 hex of bootstrap admin key (`AUTH_MODE=api_key`) |
| `secrets-key` | API | Base64 32-byte `GRAD_SECRETS_KEY` |
| `inference-api-key`, `judge-api-key` | Eval workers | API keys for `evals.inferenceBaseUrl` / `evals.judgeBaseUrl` |
| `redis-url` | API | Valkey/Redis URL (required for multi-replica API deployments; ephemeral state, caches, pub/sub, leader locks, and trainer SSE) |
| `metrics-token` | API, Prometheus, KEDA | Bearer token when `metrics.requireToken=true` |
| `trainer-api-key`, `trainer-keys-json` | API, workers | Static worker auth only (`workers.auth=static`) |
| `orchestrator-keys-json` | API | Lease worker auth only (`workers.auth` includes `lease`) |
| `aws-access-key-id`, `aws-secret-access-key` | API | Static S3 credentials (omit when using IRSA / EKS Pod Identity) |
| `cloud-service-token`, `cloud-auth-database-url`, `cloud-gateway-token` | API / eval workers | Cloud mode only |

### 2. Install the chart

```bash
helm upgrade --install grad server/helm/grad --namespace grad \
  --set secrets.create=false --set secrets.existingSecret=grad \
  --set storage.s3Bucket=my-grad-artifacts \
  --set evals.inferenceBaseUrl=https://vllm.internal.example.com/v1
```

(Release charts are also published to `oci://ghcr.io/gradiated/charts/grad`.) Sign in from the CLI with `grad login --base-url https://grad.internal.example --api-key "$MY_ADMIN_KEY"` (when `secrets.create=true`, read the generated key from secret `<release>-grad`, key `admin-api-key`), then mint scoped keys for CI and SDKs with `grad keys create`.

### Key production Helm options

- **Postgres sizing:** each API replica opens up to 11 connections (10 pooled + 1 LISTEN); size `max_connections` for `11 × maxReplicas` plus upgrade headroom. Enable API HPA with `api.autoscaling.enabled=true`.
- **GPU pool & concurrency:** each `workers.train` pod claims 1 GPU (`nvidia.com/gpu: 1`) and trains one run at a time; raise `workers.train.replicaCount` (or enable KEDA) to match your GPUs, and raise `api.queue.maxRunningPerWorkspace.train` (default `8`) if you run more than 8 GPUs.
- **Model cache & air-gapped mirrors:** mount a node-local `models.cache` (`hostPath`, writable by UID `10001`) so GPU pods don't re-download multi-GB base weights on every restart or KEDA scale-up. For air-gapped environments, set `models.mirror` (`s3://...` or path) and `GRAD_OFFLINE: "1"` in each worker pool's `env`.
- **Spot GPUs & priority:** `workers.train` defaults to a low-priority non-preempting `PriorityClass` (`-10`) and updates one GPU pod at a time (`maxSurge: 0`). On spot nodes with a 2-minute termination notice, set `workers.train.env.GRAD_RECLAIM_GRACE_SECONDS: "25"` (or `GRAD_TERMINATION_NOTICE=aws` on plain EC2).
- **NetworkPolicies & Ingress:** set `networkPolicy.enabled=true` to lock down API ingress and block worker egress to private/metadata IPs (allow private S3, inference, Redis, or private MLflow/Langfuse hosts via `networkPolicy.*Egress` and `GRAD_SOURCES_EGRESS_ALLOW`). Enable `ingress.enabled=true` to expose API + Web UI (SSE responses automatically send `X-Accel-Buffering: no` and 15 s pings).
- **KEDA scale-to-zero:** set `keda.enabled=true` and `keda.workers.train.minReplicaCount=0` (see [KEDA](#keda)).

## Monitoring

`grad-server` exports `grad_*` Prometheus metrics at `/metrics` (full reference: [METRICS.md](METRICS.md)) on dedicated port `9464` in Helm. Trainer workers export `grad_trainer_*` metrics (step latency, tokens/s, NVML GPU utilization/memory, setup timing, checkpoints) on `GRAD_WORKER_METRICS_PORT` (`9465`).

Enable the full monitoring bundle with `kube-prometheus-stack`:

```yaml
metrics:
  requireToken: true
  serviceMonitor: { enabled: true, labels: { release: kube-prometheus-stack } }
  podMonitor: { enabled: true, labels: { release: kube-prometheus-stack } }
  prometheusRule: { enabled: true, labels: { release: kube-prometheus-stack } }
  grafanaDashboards: { enabled: true }
```

Import [`deploy/grafana/grad.json`](../deploy/grafana/grad.json) into any Grafana instance (or start the `grafana` pane of `grad local up` locally). Aggregate Postgres-backed gauges across replicas with `max`, not `sum`.

### Fresh Valkey / Redis connections

With `REDIS_URL` and metrics enabled, each API replica opens a separate connection at startup and every 30 seconds using the configured credentials and TLS settings. The probe inherits the shared client's 2-second connection timeout and 2-second command timeout. It allows at most 3 seconds overall to connect and receive a `PONG`, then disconnects. The probe never accesses keys. It runs independently of scrapes, worker processes, readiness and `REDIS_REQUIRED_AT_STARTUP`.

Check `grad_redis_probe_last_success_timestamp_seconds` **per scrape target**. After a network change, allow for clock skew and require a timestamp more than 3 seconds after the change on every expected replica and check `grad_redis_probe_failures_total` for increases. A missing target or a zero timestamp gives no evidence of success. Failures leave the timestamp unchanged. Both values start at zero on process restart and stay zero in memory mode. A successful probe confirms a fresh connection to the configured endpoint only, without testing worker isolation or permissions on keys.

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
No API replica finished a maintenance tick for 5 min (affecting lease expiry, retention, and KEDA gauges). Usually caused by Postgres issues ([GradDatabaseErrors](#graddatabaseerrors)); otherwise roll API pods one at a time.

#### GradSourcePaused
A trace source paused after 10 consecutive sync failures. Run `grad sources list` to view the error, rotate its integration's credentials with `grad integrations update NAME` (which resumes every source using it), or trigger `grad sources sync ID`.

## Backup and restore

Back up **PostgreSQL** and your **S3 bucket** together, plus `GRAD_SECRETS_KEY` (or your KMS key) and `ADMIN_API_KEY_HASH`. Valkey / Redis holds only ephemeral state and does not need backing up.

**Always snapshot Postgres first, then sync the bucket.** Because `grad` writes content-addressed objects before committing DB rows and deletes rows before objects, a bucket backup taken after a DB snapshot is guaranteed to contain every referenced object (enable 7-day S3 versioning to cover concurrent checkpoint expirations).

```bash
# Live backup
pg_dump -Fc "$DATABASE_URL" > grad.dump
aws s3 sync s3://my-grad-artifacts s3://my-grad-backup/latest
```

Restore by scaling `grad` to zero, restoring Postgres and S3, then upgrading via Helm (which runs migrations and restores replicas):

```bash
kubectl -n grad scale deploy -l app.kubernetes.io/instance=grad --replicas 0
pg_restore --no-owner --exit-on-error -d "$DATABASE_URL" grad.dump
aws s3 sync s3://my-grad-backup/latest s3://my-grad-artifacts
helm upgrade grad server/helm/grad --namespace grad --reuse-values
```

Any job active at snapshot time resumes automatically from its latest checkpoint after its old lease expires, with no duplicate billing.

## Retention

- **Run checkpoints:** active runs retain their last 3 checkpoints plus their best by eval score. Kept checkpoints expire after `checkpoint_ttl_days` (default 30), while every completed run's best and final checkpoints are retained permanently.
- **Trainer checkpoints:** expire according to `ttl_s` / `checkpoint_ttl_s` (`PATCH /v1/checkpoints/{id}` updates TTL or makes them permanent).
- **Released artifacts:** immutable and never expire (promoting a checkpoint copies it under `artifacts/`).
- **Events & staged uploads:** run events retain for `JOB_EVENT_RETENTION_DAYS` (90); unused uploads and orphan blobs sweep after 7 days.
