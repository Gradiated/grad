<p align="center">
  <a href="https://gradiated.com/docs/training/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/grad-wordmark-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="docs/assets/grad-wordmark.svg">
      <img alt="GRAD" src="docs/assets/grad-wordmark.svg" width="227">
    </picture>
  </a>
</p>

<h3 align="center">Turn production traces into small models that do one job well.</h3>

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
  <a href="#interactive-trainers-and-rl"><b>Trainers &amp; RL</b></a> ·
  <a href="#self-hosting"><b>Self-hosting</b></a> ·
  <a href="https://gradiated.com/docs/reference/training-api/"><b>API</b></a>
</p>

---

`grad` trains and evaluates small, task-specific models from your production traces: a router that sends easy requests to a cheaper model, an 8B LoRA fine-tune that replaces a frontier call, or a domain-tuned embedding model.

Preview cost and data warnings for `$0` before starting, train under a hard spend cap, evaluate against a baseline with 95% confidence intervals, and download SHA-256-verified weights ready for vLLM or SGLang.

Run the same server on your laptop (`grad local up`), in Kubernetes (Helm), or on Gradiated Cloud.

## Quickstart

### 1. Install

```bash
brew install gradiated/tap/grad   # CLI (macOS and Linux)
pip install grad-sdk              # Python SDK
npm install @gradiated/grad       # TypeScript SDK
```

Or download a binary from [GitHub Releases](https://github.com/Gradiated/grad/releases), or install via Cargo with `cargo install --locked grad-cli@0.2.0-alpha.25`. Enable shell completions with `grad completion bash|zsh|fish`.

### 2. Connect to a server

Start a local stack on your machine (Docker) or sign in to an existing server:

```bash
# Local stack (Postgres, S3, Valkey, grad-server, Web UI & Playground)
grad local up                     # one mprocs pane per service; -d runs it in the background
export GRADIATED_PROFILE=local
grad doctor

# Existing server (OAuth 2.1 browser flow, device code for SSH/containers, or API key)
grad login
grad login --device
grad login --base-url https://grad.example.com
```

### 3. Train your first router

Train a router on [`examples/support_traces.jsonl`](examples/support_traces.jsonl) (sample support tickets with a `resolved` score):

```python
from grad import Grad
from grad.recipes import RouterRecipe

client = Grad()  # uses GRADIATED_PROFILE, or GRADIATED_API_KEY/GRADIATED_BASE_URL

# 1. Push traces (OpenAI chat JSONL, OTel, Langfuse, PostHog, Braintrust, or LangSmith)
dataset = client.datasets.push("support-prod", "./examples/support_traces.jsonl")

# 2. Preview defaults, data warnings, tokens, and cost for $0
recipe = RouterRecipe(rubric="resolved")
print(client.runs.plan(dataset=dataset, name="support-router", recipe=recipe))

# 3. Train under a hard spend cap; wait() raises on failure, cancellation, or budget stop
run = client.runs.create(
    dataset=dataset, name="support-router", recipe=recipe, max_cost_usd=20
).wait()
print(run.eval_report)
```

No scores in your traces yet? Pass candidate `models` and a `Judge` to grade prompts automatically before training (requires `GRAD_INFERENCE_BASE_URL` on the server):

```python
from grad import Judge

recipe = RouterRecipe(
    models=["qwen/qwen3-8b", "qwen/qwen3-32b"],
    rubric=Judge(model="qwen/qwen3-32b", prompt="Did the reply resolve the customer's issue?"),
)
```

Download the verified artifact bundle and load it with the reference loader in [docs/ARTIFACT_FORMATS.md](docs/ARTIFACT_FORMATS.md):

```python
run.download("./support-router", format="files")
```

The same workflow from the CLI:

```bash
grad import ./examples/support_traces.jsonl --dataset support-prod
grad runs plan --dataset support-prod --name support-router --recipe router --set rubric=resolved
grad train --dataset support-prod --name support-router --recipe router --set rubric=resolved --max-cost-usd 20 --wait
grad artifacts download support-router@latest --output ./support-router
```

<details>
<summary><b>TypeScript, Go, and Rust examples</b></summary>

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

### Try the full train → eval loop on a laptop

Every local stack registers tiny CPU test models (`test/tiny-qwen3`, `test/tiny-bert`) and a deterministic test judge (`test/tiny-judge`), so you can run training, evaluation, and artifact downloads end to end in seconds without a GPU. Start the `grad-dev-inference` pane in mprocs before running evals:

```bash
grad local up
export GRADIATED_PROFILE=local
curl -LO https://raw.githubusercontent.com/Gradiated/grad/main/examples/support_traces.jsonl
grad import ./support_traces.jsonl --dataset support-prod

grad train --dataset support-prod --name support-sft --recipe sft --model test/tiny-qwen3 --max-cost-usd 1 --wait
printf -- '- name: overlap\n  kind: judge\n  model: test/tiny-judge\n' > rubric.yaml
grad eval --name sft-vs-base --models support-sft@latest,test/tiny-qwen3 --dataset support-prod \
  --rubric rubric.yaml --limit 20 --baseline test/tiny-qwen3 --wait
```

Inspect the report again with `grad evals get EVAL_ID`, or open it in the web UI with `grad evals view EVAL_ID`.

## What you can train

Eight managed recipes ship with calibrated defaults (learning rate, batch size, schedule, validation split) that `runs.plan` previews before spending anything:

| Recipe | Output | Data format | Default base |
| --- | --- | --- | --- |
| [`SFTRecipe`](https://gradiated.com/docs/training/recipes/sft/) | LoRA fine-tune matching target outputs | Chat records (last assistant turn trained) | `qwen/qwen3-8b` |
| [`DPORecipe`](https://gradiated.com/docs/training/recipes/dpo/) | Preference-aligned LoRA | `prompt` + `chosen` + `rejected` | `qwen/qwen3-8b` |
| [`RouterRecipe`](https://gradiated.com/docs/training/recipes/router/) | Picks the cheapest model meeting a quality budget | Prompts + scores, or a `Judge` | `qwen/qwen3.5-2b` cut after layer 12 (frozen, head only; fixed) |
| [`DecisionModelRecipe`](https://gradiated.com/docs/training/recipes/decision-model/) | Calibrated answers to SystemOne questions (`choice`, `noul`, `score`): one head per question on frozen linden-1; `grad deploy` serves it on Cloud | State + questions + `expected_output` | `gradiated/linden-1` (the only base) |
| [`CartridgeRecipe`](https://gradiated.com/docs/training/recipes/cartridges/) | PrefixKV cartridge replacing a long system prompt | Static `Context` (text or file) | `qwen/qwen3-8b` |
| [`EmbeddingRecipe`](https://gradiated.com/docs/training/recipes/embeddings/) | Domain-tuned dense retrieval encoder | `query` + `positive` (+ `negatives`) | `baai/bge-small-en-v1.5` |
| [`DistillRecipe`](https://gradiated.com/docs/training/recipes/distillation/) | Small LoRA student trained from a larger teacher | Prompts + `teacher` model | `qwen/qwen3-4b` |
| [`RewardModelRecipe`](https://gradiated.com/docs/training/recipes/reward-models/) | Scalar `[0, 1]` scorer for gating and best-of-N | Preference pairs and/or scored answers | `qwen/qwen3-8b` |

**Catalog bases & modalities:** Beyond Qwen3, SFT, DPO, distillation, reward modeling, and interactive trainers support Qwen3.5 (0.8B–9B), Qwen3.8-27B, Qwen3.6-35B-A3B, and Gemma 4 (E2B, E4B, 12B, 26B-A4B) — including vision inputs on Qwen3.5+/Gemma 4 and audio inputs on Gemma 4 E2B/E4B. Run `grad models list` to see every available model, its supported recipes, modalities, and GPU requirements.

> Decision models train on frozen `gradiated/linden-1` only, whose weights are public on Hugging Face (62.5 GB in BF16; the trainer downloads them, or reads them through `GRAD_MODEL_PATHS` / `GRAD_MODELS_MIRROR`) and need a GPU with at least 80 GB. `grad deploy NAME@latest` publishes one on Gradiated Cloud and prints how to call it through `/v1/systemone`; self-hosted, the reference loader in [docs/ARTIFACT_FORMATS.md](docs/ARTIFACT_FORMATS.md#decision_bundle) serves the heads.

Every managed run includes:

- **Versioned datasets from any source:** push records, import `.jsonl`/`.json`/`.parquet` (auto-detecting OpenAI, OTel, Langfuse, PostHog, Braintrust, and LangSmith exports), sync live observability providers through an integration (`grad integrations add langfuse --from-env`, then `grad sources add DATASET --from langfuse`), or pull directly from Hugging Face (`client.datasets.from_hf`).
- **Upfront cost & hard caps:** `runs.plan` (`grad runs plan` / `grad train --plan`) shows resolved settings, data warnings, token counts, and estimated cost before launch. `max_cost_usd` stops the run cleanly at the cap and preserves its checkpoint.
- **Portable, verified weights:** LLM runs export SHA-256-verified PEFT LoRA directories (`adapter_config.json`, `adapter_model.safetensors`) or merged safetensors (`merge_on_export=True` on models up to ~2B).
- **Automatic checkpointing & resume:** runs retain recent, best, and final checkpoints; continue any stopped run with `runs.resume`, or promote any checkpoint to an artifact with `grad checkpoints promote`.

## Interactive trainers and RL

When managed recipes aren't flexible enough, drive a LoRA directly on a GPU op by op with the **Trainer API** ([docs/TRAINER_API.md](docs/TRAINER_API.md)):

```python
from grad import Grad, losses, optim

client = Grad()
with client.trainers.create(model="qwen/qwen3-8b", max_cost_usd=20) as trainer:
    fb = trainer.forward_backward(batch, loss=losses.CrossEntropy())
    trainer.optim_step(optim.AdamW(lr="auto"))
    print(fb.result().loss)
    artifact = trainer.export("my-lora").result().artifact
```

- **Pipelined ops & RL losses:** `forward_backward`, `forward`, `optim_step` (with calibrated `lr="auto"`), `sample` / `sample_stream`, `snapshot`, `save_state` (with TTL and metadata), and `export`. Built-in losses include `CrossEntropy`, `Linear`, `PPO`, `StableReinforce`, `ImportanceSampling`, `CISPO`, `DRO`, and PyTorch `CustomLoss`.
- **Decoupled sampling:** open a sample-only session (`client.open_sampler(...)` / `mode="sample"`) with zero optimizer memory overhead and fast LoRA adapter hot-swapping across checkpoints and artifacts.
- **Client-side environments & MCP:** run multi-turn tool agents, `MCP.stdio` / `MCP.http` servers, `ContextCompactor`, and `SnapshotProxy` (live OpenAI + Anthropic capturing proxy for external coding harnesses) locally on your machine ([docs/ENVIRONMENTS.md](docs/ENVIRONMENTS.md)).
- **On-policy & self-distillation:** `OnPolicyDistiller`, `PromptDistiller`, and `SelfDistiller` in `grad.distillation`.
- **Idle parking:** idle trainers automatically checkpoint and release their GPU (zero spend while parked), then resume transparently on the next op.

Try any of the 8 cookbook scripts offline with zero GPU cost:

```bash
python3 examples/rl_math.py --dry-run
```

See [`examples/README.md`](examples/README.md) for the full cookbook (math RL, calculator tools, MCP agents, on-policy distillation, Trainer DPO, coding-agent proxy, multimodal VLM, and numerics checks).

## Evaluate before you ship

Compare base models and trained artifacts on your own holdout set or any of **13 built-in benchmarks** (`gsm8k`, `mmlu`, `mmlu_pro`, `arc_challenge`, `arc_easy`, `hellaswag`, `winogrande`, `truthfulqa_mc1`, `boolq`, `openbookqa`, `commonsense_qa`, `math500`, `ifeval` via `grad datasets import benchmark <name>`).

Combine deterministic validators (`JSON`, `NonEmpty`, `ExactMatch`, `Regex`, `MathEquivalence`, `IFEval`), Python scorers, and LLM judges into one rubric. Reports include 95% bootstrap confidence intervals, pass@k, and paired differences against a baseline:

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

Turn misses directly into your next dataset with `ev.failures().to_dataset("sql-hard")`.

For multi-turn tool-using agents, run **agent evals** (`mode="env"`) locally or in CI with statistical regression gates (`Gate(max_drop=0.02)` / `grad eval --env ... --max-drop 0.02`, exiting `8` on regression and `9` on excessive rollout errors). See [docs/ENVIRONMENTS.md](docs/ENVIRONMENTS.md) and [`examples/workflows/agent-eval.yml`](examples/workflows/agent-eval.yml).

Already have your own local eval script or agent harness? Compare BYOK frontier models, personal-subscription CLIs, and Gradiated models in under 5 minutes — and optimize system prompts with GEPA (`optimize_prompt`) — using `RolloutProxy`, `createRolloutProxy`, or `grad proxy` ([docs/BYO_EVALS.md](docs/BYO_EVALS.md)).

## Artifacts

Every completed run or trainer export publishes an immutable, versioned artifact (`sql-helper@2026-11-27-1`). Download the verified weights and serve them anywhere:

```bash
grad artifacts download sql-helper@latest --output ./sql-helper
vllm serve Qwen/Qwen3-8B --enable-lora --max-lora-rank 32 --lora-modules sql-helper=./sql-helper
```

Bring external weights into `grad` to evaluate or continue training from them:

```bash
grad artifacts upload ./my-lora --base qwen/qwen3-8b
grad artifacts import hf://acme/support-lora --base qwen/qwen3-8b
```

Uploads and imports are validated against [docs/ARTIFACT_FORMATS.md](docs/ARTIFACT_FORMATS.md) and the base model's architecture before registration.

## Self-hosting

Self-hosted `grad` requires **PostgreSQL 17**, **S3-compatible object storage** (AWS S3, SeaweedFS, MinIO, Cloudflare R2), and optionally **Valkey/Redis** for multi-replica trainer token streaming.

```mermaid
flowchart LR
    T["Traces · JSONL · HF"] --> D[("Dataset<br/>versioned")]
    D --> P["runs.plan<br/>tokens + cost"]
    P --> R["Run / Trainer<br/>grad-trainer"]
    R --> A["Artifact<br/>LoRA · cartridge · encoder"]
    A --> E["Eval<br/>judges · validators · CIs"]
    A --> S["vLLM / SGLang<br/>your GPUs"]
```

### Local stack

```bash
grad local up      # Postgres, S3, Valkey, grad-server (127.0.0.1:18787), CPU trainer & eval worker, one mprocs pane each
grad local up -d   # the same core services in the background (CI, scripts, agents)
```

In mprocs, the optional services are stopped panes you start when you need them: `grad-dev-inference` (CPU evals on the test models), `grad-trainer-gpu` (NVIDIA Container Toolkit) and `grafana` (with Prometheus). Quitting mprocs stops the stack. Install mprocs with `brew install mprocs` or `cargo install mprocs`; without it, `grad local up` runs in the background.

Manage the stack with `grad local status`, `grad local logs`, and `grad local down`. Open the built-in **Web UI** and interactive **Playground** (`/playground`, with side-by-side model comparison, image/audio inputs, and per-token logprob inspection) with `grad ui`.

### Production Kubernetes (Helm)

Create your `grad` Secret (see [docs/SELF_HOSTING.md](docs/SELF_HOSTING.md)) and deploy with Helm:

```bash
helm upgrade --install grad server/helm/grad --namespace grad \
  --set secrets.create=false --set secrets.existingSecret=grad \
  --set storage.s3Bucket=my-grad-artifacts \
  --set evals.inferenceBaseUrl=https://vllm.internal.example.com/v1 \
  --set keda.enabled=true --set keda.trigger=metrics-api
```

Public container images live on Docker Hub (`gradiated/grad-server` and `gradiated/grad-trainer` / `gradiated/grad-trainer:*-gpu`). See [docs/SELF_HOSTING.md](docs/SELF_HOSTING.md) for configuration, worker authentication, Postgres TLS, KEDA scale-to-zero, monitoring, and backup/restore.

## SDKs and CLI

Start with `grad --help` for commands and `grad docs list` for offline articles.
Use `grad docs search resume checkpoint --json` to find sections in the training
and reference docs. `grad docs show agents` has the automation guide.
Prefer native commands such as `grad runs examples` for terminal workflows,
including scripts. Use `grad tools` when you need to reuse hosted MCP tool
names and JSON arguments. It calls the configured Grad API directly and offers
JSON, table, or CSV output. [CLI agent guide](cli/docs/agents.md)

| Client | Install | Docs |
| --- | --- | --- |
| Python | `pip install grad-sdk` ([PyPI](https://pypi.org/project/grad-sdk/)) | [`sdks/python/README.md`](sdks/python/README.md) |
| TypeScript | `npm install @gradiated/grad` ([npm](https://www.npmjs.com/package/@gradiated/grad)) | [`sdks/typescript/README.md`](sdks/typescript/README.md) |
| Go | `go get github.com/Gradiated/grad/sdks/go@latest` ([pkg.go.dev](https://pkg.go.dev/github.com/Gradiated/grad/sdks/go)) | [`sdks/go/README.md`](sdks/go/README.md) |
| Rust | `cargo add grad-sdk` ([crates.io](https://crates.io/crates/grad-sdk)) | [`sdks/rust/README.md`](sdks/rust/README.md) |
| CLI | `brew install gradiated/tap/grad` or [GitHub Releases](https://github.com/Gradiated/grad/releases) | [`docs/CLI_TUI.md`](docs/CLI_TUI.md) |

All four SDKs and the CLI share one OpenAPI 3.1 contract ([`spec/openapi.yaml`](spec/openapi.yaml)), identical credential resolution (explicit args → `GRADIATED_PROFILE` → `GRADIATED_API_KEY`/`GRADIATED_BASE_URL` → `default` profile). The SDKs take API keys only; a `grad login` session is the CLI's own, idempotent retries, and SHA-256 download verification. Every CLI command supports `--json` for scripts and coding agents.

On an interactive terminal, `grad train --wait` and `grad runs watch RUN` open a full-screen run monitor (`q` detaches without stopping the run). Inspect interactive trainers with `grad runs list --kind interactive`, `grad runs get trn_...` and `grad runs stop trn_...`.

Start with `grad runs get RUN` for the training configuration, cost, results and commands for further inspection. `--json` includes the full report and a `commands` object. For routers and decision models, list held-out predictions with `grad runs examples RUN --fold report --limit 10`. Use `--filter`, `--search` and `--cursor` to narrow or page through the results, or `grad runs examples RUN --id EXAMPLE_ID --json` for one complete recorded prediction. `grad runs deployments RUN` checks the artifact's default model. Pass `--model NAME` for a custom name or use a Cloud API key and `--all-models` to look across the workspace. A login can look up the original version name and current production version for each named model.

For datasets, `grad datasets get NAME` shows the available drill-down commands. `grad datasets records NAME --version VERSION --table` previews a pinned version, `grad datasets record NAME RECORD_ID --version VERSION --json` reads one full record, and `grad datasets export NAME --version VERSION --format csv -o records.csv` exports rows with their complete JSON in the `record_json` column.

Open a page of the web UI with `grad ui` (the runs page) or `grad <resource> view` for one run, trainer, dataset, eval, artifact or checkpoint (`grad runs view support-sft`, `grad artifacts view support-sft@latest`). On Gradiated Cloud it opens the console link the server returns for that resource (grad-server owns the console's paths), signed in by your browser's console session; on a local or self-hosted server it opens grad's own web UI with your profile's key handed over once in the URL fragment. `--no-open` prints the URL instead. Every resource group also answers to its singular (`grad run view`, `grad dataset get`, ...).

## Documentation

| Guide | What it covers |
| --- | --- |
| [SDKs overview](sdks/README.md) | Choosing an SDK, shared guarantees, cross-language API cheatsheet |
| [Trainer API](docs/TRAINER_API.md) | Custom training loops, RL losses, snapshots, streaming, adapter hot-swap, distillation |
| [Environments & agent evals](docs/ENVIRONMENTS.md) | Tool environments, MCP, context compaction, `SnapshotProxy`, CI regression gates |
| [Local BYO evals & GEPA](docs/BYO_EVALS.md) | 5-minute `RolloutProxy` / `createRolloutProxy` / `grad proxy`, BYOK + proxy-optional evals, GEPA prompt optimization |
| [CLI terminal UI](docs/CLI_TUI.md) | Live run monitor, keybindings, plain/JSON modes, trainer inspection |
| [Integrations & sources](docs/INTEGRATIONS.md) | Connect Langfuse, LangSmith, Braintrust, PostHog, Hugging Face, W&B and MLflow; trace sources, HF imports, loggers |
| [Artifact formats](docs/ARTIFACT_FORMATS.md) | Bundle envelope, schemas, reference loaders, upload/import validation |
| [Self-hosting](docs/SELF_HOSTING.md) | Docker Compose, Helm, server & eval config, worker auth, TLS, monitoring, runbooks |
| [Cloud mode](docs/CLOUD_MODE.md) | Cloud auth, billing, gateway evals, integrations, KMS, internal API |
| [Architecture](docs/ARCHITECTURE.md) | System components, scaling boundaries, failure modes and recovery |
| [Prometheus metrics](docs/METRICS.md) | Generated server metrics reference |
| [Cookbook](examples/README.md) | 8 runnable Python recipes with offline `--dry-run` mode |

## Contributing

Pull requests are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, codegen, and test commands. Release history is in [CHANGELOG.md](CHANGELOG.md).

## License

MIT. See [LICENSE](LICENSE).
