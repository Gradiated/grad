# `grad` SDKs & CLI

`grad` ships four idiomatic SDKs and a single-binary CLI, all backed by the same OpenAPI 3.1 contract (`spec/openapi.yaml`).

| Client | Install | Runtime | Guide |
| --- | --- | --- | --- |
| **Python** | `pip install grad-sdk` | Python 3.11+ (`httpx`; optional `[torch]`, `[inspect]`, `[verifiers]`) | [Python SDK](python/README.md) |
| **TypeScript** | `npm install @gradiated/grad` | Node 20+ (ESM, browser-safe except file helpers) | [TypeScript SDK](typescript/README.md) |
| **Go** | `go get github.com/Gradiated/grad/sdks/go@latest` | Go 1.24+ (standard library only) | [Go SDK](go/README.md) |
| **Rust** | `cargo add grad-sdk` (`use grad::Client`) | Async Tokio (`reqwest` + rustls) | [Rust SDK](rust/README.md) |
| **CLI** | `brew install gradiated/tap/grad` | macOS / Linux single binary | [CLI & TUI](../docs/CLI_TUI.md) |

## Choosing an SDK

Every SDK and the CLI cover the full control-plane API: datasets, trace sources, secrets, runs, checkpoints, immutable artifacts (download, upload, Hugging Face import), evals, usage, API keys, models, and interactive trainers (including RL losses, snapshots, `continue` prompts, token streaming, and decoupled `SamplingClient`).

- **Choose Python** if you are running client-side RL environments (`Environment`, `ToolsEnvironment`, `MCP`, `ContextCompactor`), PyTorch `CustomLoss`, `SnapshotProxy` for external agent harnesses, `grad.distillation`, `inspect-ai`/`verifiers` adapters, or Python-function eval scorers.
- **Choose TypeScript, Go, or Rust** for application backends, data pipelines, CI automation, or custom trainer/sampling loops integrated into non-Python services.
- **Choose the CLI** for interactive exploration, local workspaces (`grad ui`), shell scripts, and coding agents (`--json` emits one structured envelope on stdout).

## Shared guarantees

All four SDKs and the CLI follow identical rules so switching between them has zero surprises:

- **Configuration precedence (highest first):**
  1. Explicit constructor/flag arguments (`api_key`, `base_url`)
  2. Selected profile (`profile` argument or `GRADIATED_PROFILE`, e.g. `local` after `grad --profile local ui --no-open`)
  3. Environment variables (`GRADIATED_API_KEY`, `GRADIATED_BASE_URL`)
  4. The `default` profile in `$XDG_CONFIG_HOME/gradiated/config.json`
  5. `https://api.gradiated.com`
- **Local sign-in.** Run `grad login` once and keep `grad` on your PATH. When no API key applies, the SDK asks the CLI for a short-lived training grant for the selected profile and server. If the CLI is unavailable or cannot renew the login, set `GRADIATED_API_KEY` and restart the script. An explicit empty key opts out. Browsers and custom config files cannot use the CLI.
- **Renewal.** Each client caches its grant in memory and renews it before expiry or once after a 401. The CLI handles refresh-token rotation across processes. After switching accounts or logging out, create a new client. An issued grant can last up to five minutes.
- **Scope.** The grant covers datasets, runs, evaluations, trainers and artifacts. Use the CLI for key management. Use a workspace API key for automation, deployment and inference. Review downloaded scripts before running them with access to your account.
- **Redirects.** With a CLI login, Go, Rust and TypeScript follow same-origin GET and HEAD redirects only to public training GET routes in the OpenAPI contract under the configured `/v1/` root. Redirected path parameters must use unescaped letters, digits or `._~-`. Deployment and key management redirects are refused. Python refuses redirects. Configure the final server URL to avoid redirection.
- **Credential safety.** A saved profile key is only sent to that profile's base URL, redirects leaving the API origin are refused, and missing credentials for a non-loopback server fail fast before sending any network request.
- **Idempotent retries:** Requests time out after 60 s per attempt (uploads, downloads, and SSE streams use connect/idle timeouts instead) and retry twice with jittered exponential backoff (0.5 s doubling to 8 s) on `408`, `429`, and `5xx`. Every `POST` reuses one `Idempotency-Key` across retries (or accepts a caller-supplied key on creates). A `Retry-After` over 60 s or a `429 queue_limit` fails immediately without blocking.
- **Verified downloads:** Every artifact download checks the bundle's SHA-256 and each extracted file against its manifest before succeeding.
- **Typed errors & waits:** Every HTTP problem maps to a typed error carrying `status`, `code`, `detail`, and `request_id`. Calling `wait()` on a run raises on any unsuccessful terminal status (`failed`, `cancelled`, `stopped_budget`, `stopped_balance`).

Use [typed decision models](../docs/MODEL_CONTRACTS.md#use-a-trained-decision-model) for trained questions and [provider-native router inputs](../docs/ROUTER_PROVIDER_INPUTS.md) to select a generation model.

## Retrying file imports

Reuse one key for retries of the same import. A fresh upload ticket lets you retry after an upload URL expires. Changing the file or metadata under the same key fails. A new import merges metadata into the dataset on success. A fresh key can update metadata on an already imported file without duplicating rows. If the file is still being imported, wait for publication before changing metadata. Reusing the original key leaves the current metadata alone. After deleting a dataset, use a new key even if you reuse its name. Grad manages the `view` and `benchmark` fields. A custom `rubric` must be a valid, nonempty list of evaluation rubric items. Imports and record pushes reject `null`.

| SDK | File import options |
| --- | --- |
| Python | `import_file(path, metadata=fields, idempotency_key=key)` or `push(path, metadata=fields, idempotency_key=key)` |
| TypeScript | `importFile(path, { metadata: fields, idempotencyKey: key })` |
| Go | `ImportFile(ctx, path, grad.WithImportMetadata(fields), grad.WithImportIdempotencyKey(key))` |
| Rust | `ImportFileOptions { metadata: Some(fields), idempotency_key: Some(key), ..Default::default() }` |

Upgrade every server replica before sending import metadata. An older replica can publish a pending version without applying its metadata. In Rust, add `..Default::default()` to existing `ImportFileOptions` and `CreateImportRequest` literals that omit the new fields.

## Cross-language quick reference

| Operation | Python | TypeScript | Go | Rust | CLI |
| --- | --- | --- | --- | --- | --- |
| Push dataset | `client.datasets.push(...)` | `grad.datasets.push(...)` | `client.Datasets.Push(...)` | `client.datasets().push(...)` | `grad datasets push` |
| Import traces | `dataset.import_file(...)` | `dataset.importFile(...)` | `dataset.ImportFile(...)` | `client.datasets().push_file(...)` | `grad datasets import file` |
| Import HF / benchmark | `datasets.from_hf` / `from_benchmark` | `datasets.fromHf` / `fromBenchmark` | `Datasets.FromHF` / `FromBenchmark` | `datasets().from_hf` / `from_benchmark` | `grad datasets import hf\|benchmark` |
| Score & filter dataset | `dataset.score` / `dataset.filter` | `dataset.score` / `dataset.filter` | `Datasets.Score` / `Filter` | `datasets().score` / `filter` | `grad datasets score\|filter` |
| Plan & create run | `runs.plan` / `runs.create` | `runs.plan` / `runs.create` | `Runs.Plan` / `Runs.Create` | `runs().plan` / `runs().create` | `grad runs plan` / `grad train` |
| Stream run events | `run.events(follow=True)` | `run.events({ follow: true })` | `run.Events(ctx, ...)` | `runs().events(id, true)` | `grad runs events --follow` |
| Checkpoint update/promote | `checkpoints.update` / `promote` | `checkpoints.update` / `promote` | `Checkpoints.Update` / `Promote` | `checkpoints().update` / `promote` | `grad checkpoints update\|promote` |
| Artifact download/upload/HF | `artifacts.download` / `upload` / `from_hf` | `artifacts.download` / `upload` / `fromHf` | `Artifacts.Download` / `Upload` / `FromHF` | `artifacts().download` / `upload` / `import_hf` | `grad artifacts download\|upload\|import` |
| Create & wait eval | `evals.create(...).wait()` | `evals.create(...).wait()` | `Evals.Create(...).Wait(ctx)` | `evals().create` / `wait` | `grad eval --wait` |
| Interactive trainer | `client.trainers.create(...)` | `grad.trainers.create(...)` | `client.Trainers.Create(...)` | `client.trainers().create(...)` | `grad runs get\|stop\|view trn_...` |
| Decoupled sampler | `client.open_sampler(...)` | `grad.openSampler(...)` | `client.Trainers.OpenSampler(...)` | `client.open_sampler(...)` | — |
| Stream sample tokens | `trainer.sample_stream(...)` | `trainer.sampleStream(...)` | `tr.SampleStream(...)` | `s.sample_stream(...)` | — |
| Usage summary | `client.usage.summary(...)` | `grad.usage.summary(...)` | `client.Usage.Summary(...)` | `client.usage().summary(...)` | `grad usage` |

See each SDK's README for full examples, error types, and idiomatic patterns:
[Python](python/README.md) · [TypeScript](typescript/README.md) · [Go](go/README.md) · [Rust](rust/README.md).
