<p align="center">
  <a href="https://gradiated.com/docs/training/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/grad-wordmark-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="docs/assets/grad-wordmark.svg">
      <img alt="GRAD" src="docs/assets/grad-wordmark.svg" width="227">
    </picture>
  </a>
</p>

<h3 align="center">Turn your production traces into small models that do one job well.</h3>

<p align="center">
  <a href="https://github.com/Gradiated/grad/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Gradiated/grad/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://codecov.io/gh/Gradiated/grad"><img alt="Coverage" src="https://codecov.io/gh/Gradiated/grad/graph/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <a href="https://gradiated.com/docs/training/"><img alt="Docs" src="https://img.shields.io/badge/docs-gradiated.com-bb5b16.svg"></a>
  <a href="#sdks-and-cli"><img alt="SDKs: Python, TypeScript, Go, Rust" src="https://img.shields.io/badge/SDKs-Python%20%C2%B7%20TypeScript%20%C2%B7%20Go%20%C2%B7%20Rust-211d17.svg"></a>
  <a href="#self-hosting"><img alt="Self-host: Postgres + S3 + Redis" src="https://img.shields.io/badge/self--host-Postgres%20%2B%20S3%20%2B%20Redis-336791.svg"></a>
</p>

<p align="center">
  <a href="https://gradiated.com/docs/training/"><b>Docs</b></a> ·
  <a href="#quickstart"><b>Quickstart</b></a> ·
  <a href="#what-you-can-train"><b>Recipes</b></a> ·
  <a href="#self-hosting"><b>Self-hosting</b></a> ·
  <a href="https://gradiated.com/docs/reference/training-api/"><b>API</b></a> ·
  <a href="#roadmap"><b>Roadmap</b></a>
</p>

---

`grad` trains and evaluates small task-specific models: a router that sends easy requests to a cheap model, an 8B fine-tune that replaces a frontier call, an embedding model tuned to your docs. You bring the traces you already log. `grad` tells you what a run will cost before it starts, scores the result against a baseline with confidence intervals, and hands you verified weights to serve on vLLM or SGLang (or, soon, publish on Gradiated Cloud).

It is one open-source codebase. The same server runs on your laptop (`grad local up`), in your Kubernetes cluster (Helm), and soon as [Gradiated Cloud](https://gradiated.com/docs/training/).

## Quickstart

Install the CLI and an SDK:

```bash
brew install gradiated/tap/grad   # the `grad` binary (macOS and Linux)
pip install grad-sdk
npm install @gradiated/grad
```

Without Homebrew, take a binary from the [GitHub Releases](https://github.com/Gradiated/grad/releases) or build one with `cargo install --locked grad-cli@0.2.0-alpha.10` (cargo needs the version while every release is a pre-release). `grad completion bash|zsh|fish` (alias `grad completions`) prints a shell completion script.

### 5-minute quickstart

Start a local stack in Docker (`grad-server`, Postgres, SeaweedFS S3, and a trainer from the public [Docker Hub images](#self-hosting)), verify it with `grad doctor`, and open the Web Console or interactive Playground (`/playground`). On Kubernetes, install the [Helm chart](#self-hosting) instead.

```bash
grad local up                    # add --gpu for CUDA, or --dev-models for instant CPU try-it-out
export GRADIATED_PROFILE=local   # the CLI and every SDK now use the local stack
grad doctor                      # verifies config perms, server health, models, Docker, GPU/shm & SDK
python3 examples/rl_math.py --dry-run   # offline RL cookbook check ($0, no GPU required)
```

> **Gradiated Cloud is coming soon.** It runs this same server with billing and hosted serving on top. Until it opens, run your own server as above.

Train a router on support traces that already carry a `resolved` score. [`examples/support_traces.jsonl`](examples/support_traces.jsonl) is a synthetic sample (two models answering 48 made-up tickets) you can use to try it:

```python
from grad import Grad
from grad.recipes import RouterRecipe

client = Grad()  # GRADIATED_PROFILE=local, or GRADIATED_BASE_URL and GRADIATED_API_KEY for your server

# 1. Push traces: OpenAI chat JSONL, OTel, Langfuse, PostHog, Braintrust or LangSmith exports
dataset = client.datasets.push("support-prod", "./examples/support_traces.jsonl")

# 2. Preview the resolved defaults, data warnings, tokens and cost for $0
recipe = RouterRecipe(rubric="resolved")  # the score already in each trace
print(client.runs.plan(dataset=dataset, name="support-router", recipe=recipe))

# 3. Train under a hard spend cap; wait() raises if the run fails, is cancelled or hits the cap
run = client.runs.create(
    dataset=dataset, name="support-router", recipe=recipe, max_cost_usd=20
).wait()
print(run.eval_report)
```

No scores in your traces yet? Pass `models=[...]` and a `Judge` instead, and Gradiated replays the prompts against each candidate and grades the answers in a labeling eval first. That eval needs an OpenAI-compatible model endpoint: set `GRAD_INFERENCE_BASE_URL` on the server.

```python
from grad import Judge

recipe = RouterRecipe(
    models=["qwen/qwen3-8b", "qwen/qwen3-32b"],
    rubric=Judge(model="qwen/qwen3-32b", prompt="Did the reply resolve the customer's issue?"),
)
```

Download the artifact, a router bundle here, and load it on your own stack with its reference loader in [docs/ARTIFACT_FORMATS.md](docs/ARTIFACT_FORMATS.md):

```python
run.download("./support-router", format="files")
```

The same loop from the CLI (for a server of your own, `grad login --base-url https://grad.example.com` saves its key):

```bash
grad import ./examples/support_traces.jsonl --dataset support-prod
grad train --dataset support-prod --name support-router --recipe router --set rubric=resolved --plan
grad train --dataset support-prod --name support-router --recipe router --set rubric=resolved --max-cost-usd 20 --wait
grad artifacts download support-router@latest --output ./support-router
```

<details>
<summary><b>TypeScript, Go and Rust</b></summary>

```ts
import { Grad, recipes } from "@gradiated/grad";

const grad = new Grad();
const dataset = await grad.datasets.push("support-prod", "./examples/support_traces.jsonl");

const params = { dataset, name: "support-router", recipe: recipes.router({ rubric: "resolved" }), maxCostUsd: 20 };
console.log(await grad.runs.plan(params));
const run = await grad.runs.create(params).wait();
await run.download("./support-router", { extract: true });
```

```go
client := grad.NewClient()
dataset, _ := client.Datasets.PushFile(ctx, "support-prod", "./examples/support_traces.jsonl")

params := grad.RunParams{
	Dataset:    dataset,
	Name:       "support-router",
	Recipe:     grad.RouterRecipe{Rubric: "resolved"},
	MaxCostUSD: 20,
}
plan, _ := client.Runs.Plan(ctx, params)
fmt.Println(plan)
run, _ := client.Runs.Create(ctx, params).Wait(ctx)
_, _ = run.Download(ctx, "./support-router", grad.Extract())
```

```rust
use grad::{Client, CreateOptions, DownloadOptions, PlanRunRequest, PushOptions, RecipeKind, RecipeSpec, WaitOptions};

let client = Client::new();
let path = std::path::Path::new("./examples/support_traces.jsonl");
client.datasets().push_file("support-prod", path, &PushOptions::default(), |_| {}).await?;

let recipe = RecipeSpec { rubric: Some("resolved".into()), ..RecipeSpec::new(RecipeKind::Router) };
let req = PlanRunRequest::new("support-prod", "support-router", recipe).max_cost_usd(20.0);
println!("~${:.2}", client.runs().plan(&req).await?.estimated_cost_usd);
let run = client.runs().create(&req, &CreateOptions::default()).await?;
client.runs().wait(&run.id, &WaitOptions::default()).await?;

client.artifacts().download("support-router@latest", &DownloadOptions::extract("./support-router")).await?;
```

</details>

### Try it on your laptop

`grad local up` runs the same server in Docker. `--dev-models` adds tiny, randomly initialised test models (`test/tiny-qwen3`, `test/tiny-bert`) so a run finishes in seconds on a CPU, and a CPU inference endpoint that serves them, the adapters you train on them and a deterministic test judge (`test/tiny-judge`) to evals. What they produce is for trying the workflow (train, eval, compare) only.

```bash
grad local up --dev-models
export GRADIATED_PROFILE=local   # the CLI and every SDK now use the local stack
curl -LO https://raw.githubusercontent.com/Gradiated/grad/main/examples/support_traces.jsonl
grad import ./support_traces.jsonl --dataset support-prod
grad train --dataset support-prod --name support-router --recipe router --model test/tiny-qwen3 \
  --set rubric=resolved --max-cost-usd 1 --wait
grad artifacts download support-router@latest --output ./support-router

# Eval an SFT adapter against its base on the same traces, with a judge
grad train --dataset support-prod --name support-sft --recipe sft --model test/tiny-qwen3 --max-cost-usd 1 --wait
printf -- '- name: overlap\n  kind: judge\n  model: test/tiny-judge\n' > rubric.yaml
grad eval --name sft-vs-base --models support-sft@latest,test/tiny-qwen3 --dataset support-prod \
  --rubric rubric.yaml --limit 20 --baseline test/tiny-qwen3 --wait
```

Don't expect the adapter to beat its base here: four steps on a tiny random model change nothing, and the example only shows the loop working. `grad eval` prints the report when the eval finishes (`grad evals get EVAL_ID` shows it again); the SDKs have `ev.summary_table()` and the web UI an Evals page (`grad ui`). New to it? The [training overview](https://gradiated.com/docs/training/) walks the full loop, and the [router guide](https://gradiated.com/docs/training/recipes/router/) covers the data a router needs.

## What you can train

Eight recipes. Each one has calibrated defaults (learning rate, batch size, schedule, split) that `runs.plan` prints before you spend anything.

| Recipe | What you get | Data | Default base |
| --- | --- | --- | --- |
| [`SFTRecipe`](https://gradiated.com/docs/training/recipes/sft/) | A LoRA fine-tune that produces the outputs you show it | Chat records; the last assistant turn is the target | `qwen/qwen3-8b` |
| [`DPORecipe`](https://gradiated.com/docs/training/recipes/dpo/) | A model that prefers your good answers over your bad ones | `prompt` + `chosen` + `rejected` | `qwen/qwen3-8b` |
| [`RouterRecipe`](https://gradiated.com/docs/training/recipes/router/) | Picks the cheapest model per request within a quality budget | Prompts + scores, or a `Judge` to grade them | `qwen/qwen3-0.6b` |
| [`DecisionModelRecipe`](https://gradiated.com/docs/training/recipes/decision-model/) | A calibrated multi-head model for `choice`, `noul` and `score` questions | State + questions + `expected_output` | `gradiated/linden-1` |
| [`CartridgeRecipe`](https://gradiated.com/docs/training/recipes/cartridges/) | A PrefixKV cartridge that stands in for a long, repeated prompt | A static `Context` (text or file) | `qwen/qwen3-8b` |
| [`EmbeddingRecipe`](https://gradiated.com/docs/training/recipes/embeddings/) | An encoder tuned for search over your docs and code | `query` + `positive` (+ `negatives`) | `baai/bge-small-en-v1.5` |
| [`DistillRecipe`](https://gradiated.com/docs/training/recipes/distillation/) | A small LoRA student that copies a larger teacher on your prompts | Prompts only, plus a `teacher` | `qwen/qwen3-4b` |
| [`RewardModelRecipe`](https://gradiated.com/docs/training/recipes/reward-models/) | A model that scores answers in `[0, 1]`, for gating and best-of-N | `prompt` + `chosen` + `rejected` (and/or scored answers) | `qwen/qwen3-8b` |

SFT and DPO also train the Qwen3.5 (0.8B, 2B, 4B, 9B), Qwen3.8-27B, Qwen3.6-35B-A3B and Gemma 4 (E2B, E4B, 12B, 26B-A4B) bases on one 80 GB GPU; `GET /v1/base-models` (`grad models list`) lists every base with its modalities (including vision on Qwen3.5+ / Gemma 4 and audio on Gemma 4 E2B/E4B), recipes, and `min_gpu_memory_gb`.

The `gradiated/linden-1` weights are not public. Self-hosted, train a decision model on `qwen/qwen3-0.6b` or `qwen/qwen3-1.7b` (`DecisionModelRecipe(model="qwen/qwen3-1.7b")`) or supply the weights through `GRAD_MODEL_PATHS` ([trainer README](server/trainer/README.md)).

For your own training loop there are **trainers**: a LoRA on one GPU that you drive op by op (`forward_backward` with `cross_entropy`, `linear`, `importance_sampling`, `ppo`, `cispo`, `dro`, `stable_reinforce` with per-step `entropy` and `clip_fraction` diagnostics, or your own torch `CustomLoss`, `forward`, `optim_step` with calibrated `lr="auto"`, `sample` with colocated `VLLMSampler` hot-sync and `top_k`/`top_logprobs`/`prompt_logprobs`, `snapshot`, `save_state` with TTL & metadata, `export`, and decoupled `mode="sample"` / `client.open_sampler(...)`). Every call returns a future and runs in order on the server; snapshots freeze the adapter for batched multi-turn sampling on the sample lane; an idle trainer parks (its state saved, no GPU held, nothing billed) and resumes on the next call. Trainers and recipes share one engine, so a hand-written cross-entropy loop and `SFTRecipe` give the same losses. Pair a trainer with a client-side `Environment`, `environments.Tools`, `MCP` (`MCP.stdio` / `MCP.http`), `ContextCompactor`, `SnapshotProxy` (live OpenAI + Anthropic capturing proxy for external harnesses), or `grad.distillation` (`OnPolicyDistiller`, `PromptDistiller`, `SelfDistiller`) to run RL and distillation loops with your own tools on your machine. Manage checkpoint TTLs and metadata with `PATCH /v1/checkpoints/{id}` (`grad checkpoints update`), and link directly to the console via `console_url` (`GRAD_CONSOLE_URL`). See [docs/TRAINER_API.md](docs/TRAINER_API.md), [docs/ENVIRONMENTS.md](docs/ENVIRONMENTS.md), and the 8 runnable `--dry-run` cookbook recipes in [`examples/README.md`](examples/README.md).

```python
with client.trainers.create(model="qwen/qwen3-8b", max_cost_usd=20) as trainer:
    fb = trainer.forward_backward(batch, loss=losses.CrossEntropy())
    trainer.optim_step(optim.AdamW(lr=5e-4))
    print(fb.result().loss)
    artifact = trainer.export("my-lora").result()
```

What every run gives you:

- **Datasets from anywhere.** Push records or a `.jsonl`/`.json`/`.parquet` file (trace exports from OpenAI, OTel, Langfuse, PostHog, Braintrust and LangSmith are detected automatically), or pull a Hugging Face dataset server-side with `client.datasets.from_hf(...)`. Datasets are versioned, and every run pins the version it trained on.
- **Cost before compute.** `runs.plan(...)` (`grad runs plan` or `grad train --plan`) returns the resolved recipe, data warnings, token count and price. `max_cost_usd` is a hard cap: the run stops and keeps its checkpoint, and it is never billed past the cap (the step that crosses it is billed only up to it).
- **Real weights.** LLM runs train LoRA adapters (or PrefixKV cartridges). Downloads are SHA-256-verified PEFT directories (`adapter_config.json`, `adapter_model.safetensors`) that load straight into vLLM or SGLang. `SFTRecipe(model="qwen/qwen3-1.7b", merge_on_export=True)` exports merged safetensors instead (bases up to about 2B parameters: a bundle is at most 5 GiB).
- **Checkpoints and resume.** A run keeps its last three checkpoints and its best for 30 days (its best and final forever); `runs.resume(...)` continues a stopped run, and any checkpoint can be promoted to an artifact.

## Evaluate before you ship

Compare base models and your artifacts on a held-out dataset or any of **13 verified built-in benchmarks** (`gsm8k`, `mmlu`, `mmlu_pro`, `arc_challenge`, `arc_easy`, `hellaswag`, `winogrande`, `truthfulqa_mc1`, `boolq`, `openbookqa`, `commonsense_qa`, `math500`, `ifeval` via `grad datasets import benchmark <name>`) with the same rubric you train with. Rubrics mix LLM judges and deterministic validators (`JSON`, `NonEmpty`, `ExactMatch`, `Regex`, `MathEquivalence`, `IFEval`). Reports include a 95% bootstrap confidence interval per model, pass@k, and a paired difference against the baseline.

```python
from grad import Judge, Rubric, validators

ev = client.evals.create(
    models=["qwen/qwen3-8b", "sql-helper@latest"],
    dataset="sql-holdout",
    rubric=Rubric([
        validators.Regex(r"^\s*SELECT", flags="i"),
        Judge(model="qwen/qwen3-32b", prompt="Does the query answer the question?"),
    ]),
    baseline="qwen/qwen3-8b",
).wait()
print(ev.summary_table())
```

`grad eval --models ... --dataset ... --rubric rubric.yaml --wait` does the same from the CLI, and `ev.failures().to_dataset("sql-hard")` turns misses into your next training set.

For multi-turn tool-using agents, run **agent evals** (`mode: "env"`) with your Python `Environment` or `environments.Tools` on your own machine or in CI: rollouts run in your process, trajectories and local scores post to `grad-server`, optional `Judge` items score the trajectories server-side, and regression gates (`Gate(max_drop=0.02)` / `--max-drop`) exit `8` on a statistically significant drop against `--baseline` or `--baseline-eval` (and `9` when failed rollouts exceed `--max-error-rate`). See [docs/ENVIRONMENTS.md](docs/ENVIRONMENTS.md), [`examples/workflows/agent-eval.yml`](examples/workflows/agent-eval.yml), and [Evaluations](https://gradiated.com/docs/training/evaluations/).

## Artifacts

Every run produces a versioned, immutable artifact (`sql-helper@2026-11-27-1`) under one content-addressed `artifacts/` prefix in your bucket. Download the weights and serve them yourself:

```bash
grad artifacts download sql-helper@latest --output ./sql-helper
vllm serve Qwen/Qwen3-8B --enable-lora --max-lora-rank 32 --lora-modules sql-helper=./sql-helper
```

Weights trained elsewhere become artifacts too. `grad artifacts upload ./my-lora --base qwen/qwen3-8b` and `grad artifacts import hf://acme/support-lora --base qwen/qwen3-8b` check the files against the [format spec](docs/ARTIFACT_FORMATS.md) and the base model (for a LoRA: the adapter config, base and revision, target modules and every tensor shape), then register `my-lora@YYYY-MM-DD-n`. A directory is first packed into a `.tar.gz` in the system temporary directory (as much disk as the directory holds; set `TMPDIR` to put it elsewhere when `/tmp` is a small tmpfs). You can evaluate an uploaded artifact, download it or continue training from it like a trained one, and its `provenance` records where it came from.

On Gradiated Cloud, publishing an artifact as a model version goes through the Cloud Models API, which pins the artifact so grad never deletes it. See [Deploying](https://gradiated.com/docs/training/deploying/) for SGLang and the other bundle formats.

## How it works

```mermaid
flowchart LR
    T["Traces · JSONL · Hugging Face"] --> D[("Dataset<br/>versioned")]
    D --> P["runs.plan<br/>tokens + cost"]
    P --> R["Run<br/>grad-trainer"]
    R --> A["Artifact<br/>LoRA · cartridge · encoder"]
    A --> E["Eval<br/>judges · validators · CIs"]
    A --> C["Model version<br/>Gradiated Cloud"]
    A --> S["vLLM / SGLang<br/>your GPUs"]
    C -. new traces via sources .-> D
```

- **`grad-server`** ([`server/api`](server/api)) is the control plane: datasets, runs, checkpoints, artifacts, evals and keys. It needs PostgreSQL and S3-compatible storage, nothing else. Every route is defined in one OpenAPI 3.1 contract, [`spec/openapi.yaml`](spec/openapi.yaml).
- **`grad-trainer`** ([`server/trainer`](server/trainer)) is a worker that claims jobs over HTTP, trains the recipe, uploads checkpoints and bundles, and drains cleanly on SIGTERM. Add workers to add capacity.
- **Four SDKs and a CLI** are thin layers over transports generated from the spec, so they cannot drift from the server.

Cloud adds adapters on top of the same code (auth and per-token billing) and serves published artifacts from its inference stack; it never forks grad. Details in [ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Self-hosting

Self-hosted `grad` needs only PostgreSQL 17 and S3-compatible storage (AWS S3, SeaweedFS, MinIO, R2). `grad local up` runs both, with SeaweedFS as the S3 store, so a laptop stores data the way production does. Start everything locally with one command:

```bash
grad local up                 # Postgres, grad-server on 127.0.0.1:18787, a CPU trainer
grad local up --gpu           # add the CUDA trainer (NVIDIA Container Toolkit)
grad local up --dev-models    # add tiny test models that train and eval in seconds (try-it-out only)
export GRADIATED_PROFILE=local
```

The CPU trainer is for trying the workflow on small data; real training uses `grad local up --gpu` or GPU nodes.

The images are public on Docker Hub: [`gradiated/grad-server`](https://hub.docker.com/r/gradiated/grad-server) and [`gradiated/grad-trainer`](https://hub.docker.com/r/gradiated/grad-trainer) (CPU, amd64 and arm64; CUDA as `grad-trainer:*-gpu`, amd64). Releases are tagged `X.Y.Z` and `latest` (pre-releases only `X.Y.Z`); every push to `main` publishes `main` and `sha-<7>`. A release `grad` pulls its own version and a source build pulls `main`; `grad local up --image-tag TAG` picks another. See [docs/SELF_HOSTING.md](docs/SELF_HOSTING.md#images).

The first run generates an admin key, a trainer key and the workspace-secrets key and saves them to a `local` CLI profile. `grad local status`, `grad local logs` and `grad local down` manage the stack.

`grad-server` also serves a web UI at `http://127.0.0.1:18787/` and an interactive **Playground** at `http://127.0.0.1:18787/playground` (if that port is busy, `grad local up` picks a free one and says so; `grad local status` prints the real URLs); `grad ui` opens it with your CLI profile's key filled in (one click signs in). It lists runs with their status, phase, model and cost, and each run page shows live loss, learning-rate, throughput and cost-versus-cap charts, the attempt and phase, the event timeline, checkpoints (promote them or edit their TTL and metadata inline), the eval report, the artifact download and the resolved config. The Playground lets you chat with active checkpoints, promoted LoRA artifacts, or catalog models side by side (with image/audio attachments, collapsible `<think>` blocks, and a per-token logprob/top-5 inspector). Trainers (mode, ops, entropy/clip-fraction, cost against the cap, close), artifacts (provenance, pins, manifest, download, delete), datasets (versions, records with scores, source syncs), evals (scores with confidence intervals and failures), usage (including sampled tokens) and worker health have pages too. It calls only the public `/v1` API with your key, kept in the browser tab. See [Web UI](docs/SELF_HOSTING.md#web-ui).

For production, create the `grad` Secret described in [docs/SELF_HOSTING.md](docs/SELF_HOSTING.md) (database URL, admin key hash, secrets key), then install the Helm chart with `secrets.existingSecret=grad` against your own Postgres and S3 bucket. It runs migrations in a Job, two API replicas, a GPU `train` worker pool and a CPU `import` worker pool, with optional KEDA scale-to-zero and NetworkPolicies:

```bash
helm upgrade --install grad server/helm/grad --namespace grad \
  --set secrets.create=false --set secrets.existingSecret=grad \
  --set storage.s3Bucket=my-grad-artifacts \
  --set evals.inferenceBaseUrl=https://vllm.internal.example.com/v1 \
  --set keda.enabled=true --set keda.trigger=metrics-api
```

Datasets, training, evals (against your own OpenAI-compatible endpoint), artifact uploads, imports and downloads all work self-hosted; hosted serving is a Gradiated Cloud feature. Server configuration and retention are in [docs/SELF_HOSTING.md](docs/SELF_HOSTING.md) and the [self-hosting guide](https://gradiated.com/docs/training/self-hosting/).

## SDKs and CLI

| | Install | Source |
| --- | --- | --- |
| Python | `pip install grad-sdk` ([PyPI](https://pypi.org/project/grad-sdk/)) | [`sdks/python`](sdks/python) |
| TypeScript | `npm install @gradiated/grad` ([npm](https://www.npmjs.com/package/@gradiated/grad)) | [`sdks/typescript`](sdks/typescript) |
| Go | `go get github.com/Gradiated/grad/sdks/go@latest` ([pkg.go.dev](https://pkg.go.dev/github.com/Gradiated/grad/sdks/go)) | [`sdks/go`](sdks/go) |
| Rust | `cargo add grad-sdk` ([crates.io](https://crates.io/crates/grad-sdk); `use grad::Client`) | [`sdks/rust`](sdks/rust) |
| CLI | `brew install gradiated/tap/grad`, a [release binary](https://github.com/Gradiated/grad/releases), or the `grad-cli` crate | [`cli`](cli) |

All four SDKs cover the same surface: datasets, sources and secrets, runs, checkpoints, artifacts (including uploads and Hugging Face imports), evals and usage. They and the CLI resolve configuration the same way (explicit arguments, then the profile named by `GRADIATED_PROFILE`, then `GRADIATED_API_KEY` / `GRADIATED_BASE_URL`, then the `default` profile that `grad login` saves), fail before any request when no key is found, and verify every artifact download against its SHA-256.

The CLI is built for scripts and coding agents: `--json` on any command prints one machine-readable envelope on stdout, and `grad --help` lists every command, the configuration precedence and the exit codes.

Every endpoint, with its fields, an example request and response and the SDK call that sends it, is in the [API reference](https://gradiated.com/docs/reference/training-api/), generated from `spec/openapi.yaml`. Every error `code` is explained in [Errors](https://gradiated.com/docs/training/errors/); each problem's `type` URL (`https://gradiated.com/problems/<code>`) links to its entry. What changed in each release is in [CHANGELOG.md](CHANGELOG.md).

On a terminal, `grad train --wait` and `grad runs watch RUN` follow the run full-screen: phase and attempt, step and cost bars, a loss chart, checkpoints and an event log. `q` detaches and leaves the run going. See [docs/CLI_TUI.md](docs/CLI_TUI.md) for a capture. `grad trainers list|show|close` inspects and closes [trainers](docs/TRAINER_API.md) (custom training loops an SDK drives op by op).

<details>
<summary><b>Repository layout</b></summary>

```text
spec/openapi.yaml        OpenAPI 3.1 contract, emitted from server/api
server/api/              grad-server: TypeScript + Hono, Postgres + S3
server/trainer/          grad-trainer: Python recipes, trace connectors, bundle export
server/helm/grad/        Helm chart (KEDA scale-to-zero, air-gapped overrides)
server/docker-compose.yml  Source-build stack for `grad local up --build`
cli/                     Rust `grad` CLI (embeds the compose file for `grad local up`)
sdks/python/             grad-sdk
sdks/typescript/         @gradiated/grad
sdks/go/                 github.com/Gradiated/grad/sdks/go
sdks/rust/               grad-sdk crate
scripts/generate-sdks.mjs  OpenAPI -> SDK transport codegen (`--check` in CI)
scripts/check-docs-snippets.py  Runs the docs' blocks against a live stack and type-checks the TS, Go and Rust ones
tests/harness/           Live stack (Postgres, SeaweedFS S3, fake Cloud) the SDK and CLI suites run against
tests/fixtures/wire/     Wire fixtures every SDK replays, including the parity fixture
```

</details>

## Development

Toolchain versions are pinned in [`mise.toml`](mise.toml). Run `mise install`, then:

```bash
pnpm -C server/api install --frozen-lockfile
pnpm -C server/api check                     # API typecheck + tests
pnpm -C server/api openapi:generate          # re-emit spec/openapi.yaml after API changes
node scripts/generate-sdks.mjs               # regenerate the four SDK transports from the spec

pip install -e "sdks/python[dev]" && python3 -m unittest discover -s sdks/python/tests
pnpm -C sdks/typescript install --frozen-lockfile && pnpm -C sdks/typescript check
pnpm -C server/ui install --frozen-lockfile && pnpm -C server/ui check   # web UI (pnpm -C server/ui dev to work on it)
pnpm -C server/ui exec vite build && pnpm -C server/ui e2e               # web UI journeys in Chromium (needs Docker; first: pnpm -C server/ui exec playwright install --only-shell chromium)
(cd sdks/go && go test ./...)
cargo test --workspace                       # Rust SDK + CLI

grad local up --build                        # run the stack from this checkout
```

To check the code blocks of the public training docs (a checkout of the website repo), build the CLI and run:

```bash
python3 scripts/check-docs-snippets.py --docs ../workspace/product/website/src/docs/training          # reference worker
GRAD_TRAINER_PYTHON=/path/to/torch/python python3 scripts/check-docs-snippets.py --docs ... --cloud   # blocks that need the torch worker (fake Cloud API)
python3 scripts/check-docs-snippets.py --docs ... --compile    # type-check the TypeScript, Go and Rust blocks (no stack)
python3 scripts/check-docs-snippets.py --docs README.md --compile
```

It prints PASS, FAIL or SKIP (with the reason) for every block. Blocks that need a GPU, Hugging Face, the inference gateway or a cluster are skipped; the skip list and fixtures are at the top of the script.

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs the Development checks above (the docs-snippet checks are run by hand), plus the server on real Postgres and S3, every recipe on tiny models on CPU, the codegen drift check, and every SDK and the CLI against a live stack. Pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md), and please keep the self-hosted path free of Cloud-only dependencies.

## Roadmap

v0 ships the eight recipes above. Next, in rough order:

- [ ] `GRPORecipe` for multi-turn agents, with environments served from your machine by `grad env serve`
- [ ] Chained runs (`run.then(...)`, e.g. SFT then DPO) and an async Python client
- [x] Interactive `Trainer` API: `forward_backward()`, `optim_step()`, `sample()`, `mode="sample"`, custom losses, and `grad.distillation` ([docs/TRAINER_API.md](docs/TRAINER_API.md))
- [x] RL on trainers: `importance_sampling`, `ppo`, `cispo`, `dro`, `stable_reinforce`, `trainer.snapshot()`, `SnapshotProxy`, `MCP`, `ContextCompactor`, client-side environments and agent evals ([docs/ENVIRONMENTS.md](docs/ENVIRONMENTS.md))
- [ ] Canary and shadow deploys with automatic rollback on a quality drop
- [ ] Managed sandboxes for untrusted environments and Python scorers
- [x] Multimodal vision & audio records (Qwen3.5+, Gemma 4) and MoE base models (Qwen3.6-35B-A3B, Gemma 4 26B-A4B)

## License

MIT. See [LICENSE](LICENSE).
