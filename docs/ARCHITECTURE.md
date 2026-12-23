# Architecture

`grad` is a self-hostable training and evaluation platform built around one OpenAPI 3.1 contract (`spec/openapi.yaml`), stateless API replicas, and pull-based workers. Self-hosted and Gradiated Cloud run the exact same codebase - Cloud attaches auth, billing, and gateway adapters without forking.

## Native execution

The Rust CLI and native HTTP server share `grad-core` for validation, model selection and planning. `grad-runtime` packages Python sources and backend dependency locks. A direct run consumes an immutable local record snapshot and writes its plan, metrics and canonical bundle to the project. Its last complete optimizer checkpoint is retained until publication. Conversion happens only when exporting or serving.

For a local workspace, the CLI starts a single loopback API on first use. The workspace owns a SQLite database in WAL mode. It keeps records, projects, queue state, run events and artifact metadata there. The trainer reads a pinned snapshot and writes bundles on disk. A process lock enforces a single scheduler. SQLite transactions end before training, network transfers or stream waits. The hosted and local routers share the SDK protocol, project handlers, event stream, upload checks, artifact downloads, dashboard, planner and trainer.

The CLI and server ship as native binaries. Compose and Helm run the same Rust server with S3-compatible storage, a separate `grad-server worker --kinds eval` process and Python trainers. The TypeScript dashboard is compiled before distribution. The Rust server embeds the published OpenAPI contract. The SDK generator and the Rust record schema generator read the same document.

## Hosted system overview

```mermaid
flowchart TB
    Clients["SDKs (Python · TS · Go · Rust)<br/>CLI · Web UI & Playground"] -->|HTTPS / SSE| API["grad-server (stateless replicas)"]
    API --> PG[("PostgreSQL 17<br/>metadata · queue · usage")]
    API --> VK[("Valkey<br/>sample streams · worker presence · notifications")]
    API --> S3[("S3-compatible storage<br/>datasets · checkpoints · artifacts")]

    Trainers["grad-trainer (GPU workers)<br/>recipes · interactive trainers"] -->|poll / heartbeat| API
    Imports["grad-trainer (CPU workers)<br/>imports · source syncs"] -->|poll / heartbeat| API
    Evals["grad-eval-worker (CPU workers)<br/>evals · scoring · judges"] -->|poll / heartbeat| API

    Trainers -->|presigned PUT / GET| S3
    Imports -->|presigned PUT / GET| S3
    Evals -->|OpenAI API| Infer["Inference & Judge endpoints<br/>(vLLM · SGLang · Cloud gateway)"]
```

## Core components

### Control plane (`grad-server`)
- **Stateless API replicas:** handle datasets, trace sources, secrets, runs, checkpoints, immutable artifacts, interactive trainers, evals, API keys, usage reporting, and the built-in Web UI. Any replica can serve any request or resume any SSE stream via `Last-Event-ID`.
- **Request validation** uses typed request bodies, shared planning validation and structured `application/problem+json` errors with a request ID.
- **Transfers** use checksum-bound signed URLs for S3 uploads and short-lived transfer tickets on the local filesystem. Some dataset operations, including recovery of pre-upgrade versions, materialize rows in API memory.

### Storage and state
- **PostgreSQL 17** is the single source of truth for metadata, the job queue, run event streams, trainer op ordering, and the usage ledger. No ClickHouse, Temporal, or separate broker is required.
- **S3-compatible object storage** (AWS S3, SeaweedFS, MinIO, Cloudflare R2) stores immutable, content-addressed objects: dataset versions as Parquet segments (`ws/.../datasets/`, [DATASET_STORAGE.md](DATASET_STORAGE.md)), checkpoints (`ws/.../jobs/`), staged uploads (`uploads/`), and released artifact bundles (`artifacts/<workspace>/<sha256>`).
- **Interactive sessions** keep endpoint grant hashes, conversation state, leases and final results in PostgreSQL.
- **Valkey** shares worker presence, notifications and ordered sample chunks between replicas. Chunk streams expire after 15 minutes of inactivity. Clients can recover the final result from PostgreSQL after expiry. Notifications wake readers early and a timeout triggers a fresh read even if a notification is lost. A single self-hosted API can run without Valkey using bounded process memory.

### Workers and fair scheduling
Workers never connect to Postgres or hold S3 credentials - they poll `grad-server` over HTTP with scoped worker tokens (`static`, Kubernetes projected `TokenReview`, or short-lived `lease` tokens) and transfer bytes via presigned URLs.

- **GPU trainer workers (`grad-trainer`):** execute managed recipes (`sft`, `dpo`, `router`, `decision`, `cartridge`, `embedding`, `distill`, `reward`) and interactive [Trainer sessions](TRAINER_API.md) (LoRA training + colocated vLLM/HF sampling).
- **CPU import workers (`grad-trainer` with `import` kind):** ingest local files, Hugging Face datasets/benchmarks, external artifact uploads/imports, and scheduled observability source syncs (Langfuse, LangSmith, Braintrust, PostHog). Isolating imports on a separate pool keeps integration credentials off GPU pods.
- **Eval workers (`grad-eval-worker`):** run single-turn evals, dataset scoring, router labeling, and distillation teacher calls against OpenAI-compatible inference/judge endpoints (`GRAD_INFERENCE_BASE_URL`, `GRAD_JUDGE_BASE_URL`). API deploys never interrupt in-flight evals.
- **Queue scheduling** favors workspaces with fewer running jobs. PostgreSQL enforces workspace limits across replicas. All device backends share one claim protocol. The scheduler matches the job kind, memory requirement and any worker recipe or model filters. The server translates restrictions from older worker versions when it receives a claim.

### Clients, environments, and serving boundary
- **SDKs and CLI:** thin idiomatic clients (Python, TypeScript, Go, Rust, and the `grad` binary) built over code-generated OpenAPI transports.
- **Client-side environments:** multi-turn tool agents, MCP servers, context compaction, `SnapshotProxy`, and agent evals (`mode="env"`) execute in your own process or CI - untrusted tool code never runs on `grad` workers ([ENVIRONMENTS.md](ENVIRONMENTS.md)).
- **Serving boundary:** `grad` produces immutable, SHA-256-verified bundles under `artifacts/`. Self-hosted deployments download and serve them on vLLM, SGLang, or the standalone loaders in [ARTIFACT_FORMATS.md](ARTIFACT_FORMATS.md); Gradiated Cloud reads the same prefix to serve published model versions.

## Failure modes and recovery

`grad` uses at-least-once execution with idempotent writes: every create accepts an `Idempotency-Key`, every worker report is fenced by `(attempt, worker_key)` and deduplicated by `(job, attempt, seq|step)`, and leases use the database clock.

| Failure | Impact | Recovery |
| --- | --- | --- |
| **API replica crash or rolling deploy** | Only in-flight requests on that replica. | On SIGTERM, `/health/ready` returns 503 during drain, then closes SSE streams. Clients reconnect on another replica with `Last-Event-ID`; keyed creates replay safely. |
| **Postgres failover or connection reset** | Requests get `503 database_unavailable` (`Retry-After: 1`). | Broken connections drop immediately; hung queries time out after 35 s. Worker leases survive outages shorter than one-third of the lease duration. |
| **Object storage outage or 5xx** | Uploads/downloads get `503 storage_unavailable` (`Retry-After: 1`). | Clients and workers retry safely; objects are content-addressed and database commits only happen after storage confirms the write. |
| **Worker SIGTERM or spot preemption** | Current attempt only. | Managed runs save a checkpoint within `GRAD_RECLAIM_GRACE_SECONDS` and requeue immediately as a preemption (does not consume `MAX_ATTEMPTS`). Interactive trainers pause at an op boundary and park with zero lost steps. |
| **Worker crash (`kill -9`, OOM, host loss)** | Work since last checkpoint. | Managed runs and evals requeue after lease expiry and resume from the latest checkpoint / stored outputs without double-billing. Interactive trainers fail loudly (`trainer_lost`) with the last saved `checkpoint_id` for explicit resume. |
| **Eval inference endpoint down or cold pool** | Eval pauses. | Workers retry within the capacity wait window. PostgreSQL defers the next claim when a rate limit outlasts the window. Failed calls do not produce outputs or zero scores. |
| **Kubernetes TokenReview API outage** | Unseen worker tokens get `503 worker_auth_unavailable`. | Tokens verified in the last 15 minutes continue working until their `exp`, letting active leases ride out control-plane blips. |
| **Cloud auth, billing, or usage ingest outage** | Requests requiring an unavailable membership lookup or balance check fail closed. | The API caches signing keys and prices. Usage remains in PostgreSQL for idempotent export when billing recovers. |
