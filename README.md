<p align="center">
  <a href="https://gradiated.com/docs/training/">
    <img alt="GRAD Beta" src="docs/assets/grad-logo-readme.svg" width="320">
  </a>
</p>

<h3 align="center">Turn production traces into small models that do one job well.</h3>

<p align="center">
  <a href="https://github.com/Gradiated/grad/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Gradiated/grad/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://codecov.io/gh/Gradiated/grad"><img alt="Coverage" src="https://codecov.io/gh/Gradiated/grad/graph/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg"></a>
  <a href="https://gradiated.com/docs/training/"><img alt="Docs" src="https://img.shields.io/badge/docs-gradiated.com-bb5b16.svg"></a>
  <a href="#sdks-and-cli"><img alt="SDKs: Python, TypeScript, Go, Rust" src="https://img.shields.io/badge/SDKs-Python%20%C2%B7%20TypeScript%20%C2%B7%20Go%20%C2%B7%20Rust-211d17.svg"></a>
  <a href="#self-hosting"><img alt="Self-host: Postgres + S3" src="https://img.shields.io/badge/self--host-Postgres%20%2B%20S3-336791.svg"></a>
  <a href="https://discord.gg/RbpyBCX29q"><img alt="Discord" src="https://img.shields.io/badge/Discord-join%20the%20community-5865F2.svg?logo=discord&logoColor=white"></a>
</p>

<p align="center">
  <a href="https://gradiated.com/docs/training/"><b>Docs</b></a> ·
  <a href="#quickstart"><b>Quickstart</b></a> ·
  <a href="#recipes"><b>Recipes</b></a> ·
  <a href="https://github.com/Gradiated/OpenFrontier"><b>Papers</b></a> ·
  <a href="#interactive-trainers-and-rl"><b>Trainers &amp; RL</b></a> ·
  <a href="#self-hosting"><b>Self-hosting</b></a>
</p>

<p align="center">
  <img alt="grad quickstart demo: train with live loss curve and deploy" src="docs/assets/demo.gif" width="90%">
</p>

`grad` is an open-source post-training stack for building task-specific models.

A small model (100M-27B parameters) trained on the right context outperforms Astra / Fable for a tiny fraction of the cost and latency, often being 100-1000x cheaper. This allows you to use them in production for use cases a frontier model would be prohibitively expensive or slow for - like model-routing, safety classifiers, decision models or embeddings.

`grad` makes training and deploying these models easy. It does that by providing a CLI to manage training jobs, and recipes you can apply to your production data to turn them into useful models.

You can run it locally (`grad ui`), self-host on Kubernetes, or use [Gradiated](https://gradiated.com). You keep your data and own your models, you can serve them yourself or let us serve them for you.

> **Beta:** `grad` is in active development and currently in beta. APIs, CLI flags, and recipes may change between releases. If you hit a bug or have feedback, please [open an issue](https://github.com/Gradiated/grad/issues).

## Quickstart

This quickstart trains a small model with `grad`. Prefer to run locally? See [local development](#local-development) - or [self-hosting](#self-hosting) for setting up in your Kubernetes cluster.

### 1. Install the CLI

**Native**

```bash
curl -fsSL https://gradiated.com/install.sh | sh
```

**Brew**

```bash
brew install gradiated/tap/grad
```

<details>
<summary>npm, uv and Nix</summary>

**npm**

```bash
npm install -g --allow-remote=all https://gradiated.com/grad-cli.tgz
```

**uv**

```bash
uv tool install --no-index -f https://gradiated.com/uv/ grad-cli
```

**Nix**

```bash
nix profile install github:Gradiated/grad/nix
```

</details>

### 2. Sign in

```bash
grad login
```

Use `grad login --device` over SSH or in containers.

### 3. Import a dataset

```bash
grad datasets import hf gradiated/yoda --split train
```

Let's pull in some Yoda conversations to train on. Much to learn, your model has. You can pull your own data in from integrations like Langfuse, Braintrust or PostHog.

### 4. See what training will cost

```bash
grad train --plan \
  --dataset yoda --name yoda --recipe sft \
  --model qwen/qwen3.5-0.8b --batch-size 8 --epochs 2 --thinking off
```

This training run will use the SFT recipe, we'll train a 0.8B parameter Qwen 3.5 model to talk like Yoda.

The `--plan` flag gives you the configuration for the run (learning rate, training data size, estimated cost etc.). This run would cost about $0.02, covered from your free credits.

### 5. Train your model

Run the training job in your terminal, and watch the loss go down:

```bash
grad train \
  --dataset yoda --name yoda --recipe sft \
  --model qwen/qwen3.5-0.8b --batch-size 8 --epochs 2 --thinking off \
  --max-cost-usd 1 --wait
```

<p align="center">
  <a href="docs/assets/demo.gif"><img alt="grad train live view: loss curve dropping during an SFT run. Click to watch the full demo GIF" src="docs/assets/train-loss.png" width="75%"></a>
  <br>
  <sub><a href="docs/assets/demo.gif">▶ Watch the full demo</a></sub>
</p>

### 6. Deploy or download your model

Deploy the model:

```bash
grad deploy yoda@latest
```

or download the LoRA adapter weights to serve on your own GPUs using vLLM or SGLang:

```bash
grad artifacts download yoda@latest --output ./yoda
vllm serve Qwen/Qwen3.5-0.8B --enable-lora --lora-modules yoda=./yoda
```

Use an SDK to automate training in CI or run it in a background job:

<details>
<summary><b>SDK examples (Python, TypeScript, Go, Rust)</b></summary>

#### Python

```python
import os
from grad import Grad
from grad.recipes import SFTRecipe

client = Grad(api_key=os.environ["GRADIATED_API_KEY"])

dataset = client.datasets.from_hf(
    "gradiated/yoda",
    split="train",
)

recipe = SFTRecipe(model="qwen/qwen3.5-0.8b", batch_size=8, epochs=2, thinking="off")
print(client.runs.plan(dataset=dataset, name="yoda", recipe=recipe))

run = client.runs.create(dataset=dataset, name="yoda", recipe=recipe, max_cost_usd=0.05).wait()
run.download("./yoda", format="files")
```

#### TypeScript

```ts
import { Grad, recipes } from "@gradiated/grad";

const grad = new Grad({ apiKey: process.env.GRADIATED_API_KEY });

const dataset = await grad.datasets.fromHf("gradiated/yoda", {
  split: "train",
});

const params = {
  dataset,
  name: "yoda",
  recipe: recipes.sft({ model: "qwen/qwen3.5-0.8b", batchSize: 8, epochs: 2, thinking: "off" }),
  maxCostUsd: 0.05,
};

console.log(await grad.runs.plan(params));

const run = await grad.runs.create(params).wait();
await run.download("./yoda", { extract: true });
```

#### Go

```go
client := grad.NewClient(grad.WithAPIKey(os.Getenv("GRADIATED_API_KEY")))

dataset, _ := client.Datasets.FromHF(ctx, "gradiated/yoda", grad.HFOptions{
	Split: "train",
})

params := grad.RunParams{
	Dataset:    dataset,
	Name:       "yoda",
	Recipe:     grad.SFTRecipe{Common: grad.Common{Model: "qwen/qwen3.5-0.8b", BatchSize: 8, Epochs: 2}},
	MaxCostUSD: 0.05,
}

plan, _ := client.Runs.Plan(ctx, params)
fmt.Println(plan)

run, _ := client.Runs.Create(ctx, params).Wait(ctx)
_, _ = run.Download(ctx, "./yoda", grad.Extract())
```

#### Rust

```rust
use grad::{Client, CreateOptions, DownloadOptions, PlanRunRequest, RecipeKind, RecipeSpec, WaitOptions};

let client = Client::builder().api_key(std::env::var("GRADIATED_API_KEY")?).build()?;

let recipe = RecipeSpec::new(RecipeKind::Sft).model("qwen/qwen3.5-0.8b");
let req = PlanRunRequest::new("yoda", "yoda", recipe).max_cost_usd(0.05);
println!("~${:.2}", client.runs().plan(&req).await?.estimated_cost_usd);

let run = client.runs().create(&req, &CreateOptions::default()).await?;
client.runs().wait(&run.id, &WaitOptions::default()).await?;

client.artifacts().download("yoda@latest", &DownloadOptions::extract("./yoda")).await?;
```

</details>

## Recipes

Recipes allow you to use pre-defined training setups for common use cases, like training a router, decision model or running RL.

We sweat over the defaults of these recipes a lot, and make sure they are sensible across different datasets, but everything is configurable by you or an agent.

You can import data from `.jsonl`/`.parquet`, Hugging Face, or live trace sources (Langfuse, LangSmith, Braintrust, PostHog).

| Recipe | What it trains | Input data |
| --- | --- | --- |
| [`RouterRecipe`](https://gradiated.com/docs/training/recipes/router/) | Picks the cheapest model that meets your quality bar | Prompts + scores, or a `Judge` |
| [`DecisionModelRecipe`](https://gradiated.com/docs/training/recipes/decision-model/) | Calibrated answers to structured SystemOne questions (`grad deploy` ready) | State + questions + `expected_output` |
| [`SFTRecipe`](https://gradiated.com/docs/training/recipes/sft/) | Supervised LoRA fine-tune | Chat messages or `prompt` + `completion` |
| `DPORecipe` *(coming soon)* | Preference-aligned LoRA | `prompt` + `chosen` + `rejected` |
| `GRPORecipe` *(coming soon)* | Verifiable RL with deterministic validators | Prompts + `expected_output` |
| `CartridgeRecipe` *(coming soon)* | PrefixKV cartridge replacing a long system prompt | Static `Context` + prompts |
| [`EmbeddingRecipe`](docs/TRAINER_API.md#encoder-training) | Domain-tuned dense retrieval encoder | `query` + `positive` (+ `negatives`) |
| `DistillRecipe` *(coming soon)* | Small LoRA student trained from a larger teacher | Prompts + `teacher` model |

### Train a router from local traces

The sample support traces include cost and quality scores. This example estimates the cost of training a router, then submits a run with a $20 cap to the active profile.

```python
from grad import Grad
from grad.recipes import RouterRecipe

client = Grad()
dataset = client.datasets.push("support-prod", "./examples/support_traces.jsonl")
recipe = RouterRecipe(rubric="resolved")
print(client.runs.plan(dataset=dataset, name="support-router", recipe=recipe))
run = client.runs.create(
    dataset=dataset, name="support-router", recipe=recipe, max_cost_usd=20
).wait()
print(run.eval_report)
```

## Hyperparameter sweeps

Run the same recipe on three training seeds with `grad train -f recipe.yaml --seeds 42,123,999`. To vary several settings, put a grid in the run file. For example, save this as `grid.yaml` after importing the quickstart dataset.

```yaml
name: yoda-study
dataset: yoda
recipe: sft
model: qwen/qwen3.5-0.8b
thinking: off
split: {strategy: by_session, seed: 7}
sweep:
  lr: [0.0001, 0.0002]
  adapter.rank: [8, 16]
```

```sh
grad train -f grid.yaml --seeds 42,123,999 --count
grad train -f grid.yaml --seeds 42,123,999 --plan --max-cost-usd 12
grad train -f grid.yaml --seeds 42,123,999 --max-cost-usd 12 --idempotency-key yoda-study-v1 --wait
```

The grid gives **12 runs** (2 learning rates × 2 ranks × 3 seeds). To test only two pairs, replace the `sweep` section with this list. The same three seeds now give **6 runs**.

```yaml
sweep:
  - {lr: 0.0001, adapter.rank: 8}
  - {lr: 0.0002, adapter.rank: 16}
```

Lists inside a row expand only within that row. Use `--count --json` to see the exact combinations offline. Use `--plan` to check the pinned dataset and estimate total cost without creating jobs. The training limit applies to the whole sweep and is divided evenly across runs. Each run has its own ID and artifact. With `--wait`, Grad also reports the mean and sample standard deviation of the selection metric across seeds for each configuration.

Sweeps use a named dataset in a local, self-hosted or Cloud workspace. Upgrade the server before using independent training seeds. See [the CLI guide](cli/docs/training.md#hyperparameter-sweeps) for supported fields, limits and retries.

## Workspace projects

Project names are unique within each workspace. Use 1–200 lowercase ASCII letters and digits with single hyphens between words, for example `reasoning-v2`. Creating a duplicate returns HTTP 409.

Grad stores projects in the workspace on your local, self-hosted or Cloud server. Each managed run and interactive trainer belongs to one project. In a directory you want to share, choose a project in the active workspace.

```bash
grad projects list
grad projects create reasoning --link
# For an existing project, use grad projects link reasoning
grad projects current
grad run train.py
grad runs list
```

Commit the generated `grad.toml` to share the selection. Grad writes only the project name and preserves any other settings already in the file. Each collaborator uses their own credentials and workspace.

```toml
[project]
name = "reasoning"
```

The CLI checks `--project`, then `GRAD_PROJECT`, then the nearest `grad.toml` up to the Git root or your home directory. On Unix, discovery stops before a world-writable parent such as `/tmp`. Discovery starts beside the Python script or training recipe file, or in the current directory for other commands. This lets several projects share a repository. Discovery skips symlinks and other non-regular files. Files larger than 64 KiB are rejected. An unreadable configuration stops planning, submission and script execution. Listing and `grad projects current` warn and stop searching. Set `GRAD_PROJECT` or pass `--project` to override discovery. `grad projects current` shows the directory selection offline.

```bash
grad run --project ablations reasoning/train.py
grad train -f reasoning/recipe.yaml --project ablations
grad runs list --all-projects
grad projects move run_123 default-project
```

`grad runs counts` counts managed runs across all projects in the workspace, even in a linked directory. Use `--search` to narrow the counts by name or ID.

Moving a run requires `runs:write`. Grad resolves the destination name during the move without a separate lookup. With `--json`, the result includes the stored name in `data.project`.

Grad migrates existing runs to an ordinary project named **default-project**. In an empty workspace, the first run without a selection creates **default-project**. If you create a named project first, that is the only project. When only one project exists, Grad selects it automatically. Otherwise, choose a project before launching. With no selection, `grad runs list` shows all projects. Grad filters by project before pagination. If the folder or environment names a project missing from this workspace, listing warns and shows all runs. Explicit filters and submissions still require a matching project. If the server cannot filter an implicit selection, listing warns and shows all runs. Plans and submissions preserve that selection during rolling upgrades. Only for a server known to predate projects, set `GRAD_ALLOW_LEGACY_PROJECTS=1` to allow plans and submissions without the implicit project if the lookup returns 404 or 501. An explicit `--project` still requires project support. Direct `grad train --local` records the selected name in `plan.json`. Signed-in text runs also report it with their progress.

For rolling upgrades, schedule migration 0043 during low traffic. It locks the jobs and artifacts tables while backfilling existing rows. Migration 0044 builds the jobs index online. Migration 0046 converts existing names to slugs and preserves project IDs. Existing slugs take precedence, with collisions suffixed `-2`, `-3`, etc. Apply 0046 and upgrade the server before distributing slug-only clients. Run `grad projects list` after the migration, then update older `grad.toml` links and `GRAD_PROJECT` values. A stale selection warns and shows all runs when listing. Submissions require the new slug. If a create response was lost, check the list and use `grad projects link NAME` instead of repeating creation. Drain servers running migrations 0043–0045 before applying 0046 because it renames the artifact column and removes project creation keys. Upgrade every API writer before exposing project creation. Older writers can only submit to single-project workspaces. Once a workspace has multiple projects, keep all writers on a project-aware version.

`grad run` passes the name through `GRAD_PROJECT`. Use a Python SDK with project support to apply it to Grad submissions. The launcher leaves ordinary Python training loops alone. An unknown project stops submission. The server assigns the project when it creates the run. Moving a run leaves existing model artifacts in the workspace with their original `provenance.project_id`.

## Interactive trainers and RL

When a managed recipe isn't flexible enough, you can drive a custom training loop with the [Trainer API](https://gradiated.com/docs/training/trainer-api/).

This splits the work into two: the training loop, data loading and any environment code run on your laptop or compute, and weight updates run on a cloud GPU - so you can do training runs without needing to manage your own training infrastructure.

Here is a simple training loop with the Python SDK:

```python
import os
from grad import Grad, losses, optim

client = Grad(api_key=os.environ["GRADIATED_API_KEY"])

with client.trainers.create(model="qwen/qwen3.5-0.8b", max_cost_usd=20) as trainer:
    fb = trainer.forward_backward(batch, loss=losses.CrossEntropy())
    trainer.optim_step(optim.AdamW(lr="auto"))
    print(fb.result().loss)
    artifact = trainer.export("my-lora").result().artifact
```

All the SDKs support this, so you can run training loops in your own backend or in CI in the language you use.

We've implemented popular training methods for you using the Trainer API:

- [GRPO](https://gradiated.com/papers/grpo): Generate several answers to the same question and reinforce the ones that score above the group average.
- [DAPO](https://gradiated.com/papers/dapo): Trains on questions with mixed outcomes and gives promising rare tokens more room to gain probability.
- [Dr. GRPO](https://gradiated.com/papers/dr-grpo): Keeps long mistakes from getting a lighter penalty per token.
- [GKD](https://gradiated.com/papers/gkd): The student writes its own answer and learns what the teacher would predict next at each step.
- [SDFT](https://gradiated.com/papers/sdft): Helps a model learn to answer on its own by using a version of itself that sees a worked example as its teacher.

See more in the [paper library](https://gradiated.com/papers).

## Run a text model

```sh
grad models list --local
grad models recommend
grad infer qwen/qwen3.5-0.8b "What is two plus two?" --local
echo "What is two plus two?" | grad infer qwen/qwen3.5-0.8b --local --offline --json
```

A fresh install runs locally. The first local call downloads a pinned llama.cpp build and verified GGUF weights. Physical Apple Silicon Macs default to Metal. Grad uses CPU on virtual Macs that advertise a paravirtual GPU. Set `GRAD_LLAMA_SERVER` to an installed `llama-server` for other builds. These native builds run catalog models without Python. On other platforms, plain `grad infer` and `grad models pull` fall back to the Python runtime where supported. On Intel Macs, set `GRAD_TRAINER_PYTHON` to a compatible environment for that fallback. Pause with Ctrl+C and repeat to resume. To download ahead of time, run `grad models pull qwen/qwen3.5-0.8b`. Use `--max-download-gb 2` to limit uncached model files to 2 GB. Runtime dependencies are separate. Use `grad models remove MODEL` or `grad models prune` to preview cleanup, then repeat with `--yes` to apply.

On Linux x86-64 and arm64, Grad selects CUDA for a visible NVIDIA GPU or Vulkan for an AMD render device. Install a compatible driver first. The first NVIDIA download includes about 680–850 MB of runtime files. On x86-64 hosts with only B300 SXM6 cards (PCI ID 3182) and driver 580 or newer, Grad selects a build with precompiled kernels when it can identify the hardware through sysfs. Use `--device cpu` to skip GPU acceleration, or `GRAD_LLAMA_SERVER` to supply your own build. Set `CUDA_VISIBLE_DEVICES` before starting a model to restrict NVIDIA cards. Vulkan uses `GGML_VK_VISIBLE_DEVICES`. Grad skips automatic Vulkan selection when a CUDA, HIP or ROCm visibility mask is set because the device numbers can differ. If the GPU is unavailable offline, Grad can reuse a cached GPU build in CPU mode.

The first request on a new NVIDIA GPU can take a minute or more while the driver compiles kernels. Grad keeps the managed inference cache separate from training so switching workloads can reuse those kernels. Set `CUDA_CACHE_PATH` before starting the model to choose another cache directory. Grad also respects `CUDA_CACHE_MAXSIZE` and `CUDA_CACHE_DISABLE`.

Grad reuses a warm model. For a new load it checks free GPU memory and prefers the smallest set of visible cards that fits the estimated weights, context and overhead. If the estimate exceeds available VRAM, the runtime can offload part of the model to CPU. When a base model fits comfortably on one CUDA card and the host has enough memory, Grad serves up to four requests concurrently. Each request keeps its full context window. Additional requests queue. `grad ps` shows device numbers relative to the visibility mask of the shell that loaded the model. When Grad assigns a single CUDA card, the worker may see it as `CUDA0`.

`cached_locally` indicates that the pinned files are present at the expected sizes. Pull and inference verify changed files before use. Concurrent pulls and inference for the same model wait for the active operation. Set `GRAD_MODEL_LOCK_TIMEOUT_SECONDS` to bound the wait, or use `0` to fail immediately if busy.

`grad target` shows where inference runs. With no saved preference, Grad uses Cloud when your login grants inference access. Signing in does not save a target. Training-only logins leave the target unchanged. A saved local target survives login and logout. A Cloud API key also selects Cloud when no target is saved. Cloud requests send the prompt to Gradiated and can incur charges. Use `grad target local` or `grad target cloud` to switch persistently, or pass `--local` or `--cloud` to override once. These settings apply to inference. Unflagged `grad models list` and `grad models get` query the training server. Use `--local` or `--cloud` for the inference catalog, or `grad capabilities` for the active inference target.

### Train on a private machine

On a Linux or macOS training machine, sign in and start a worker.

```sh
grad login --device
grad worker start --name lab-gpu --detach
```

A private worker can start compiling GPU kernels during the first model download while it holds the compute lock. Set `GRAD_KERNEL_PREWARM=0` to disable this. If a temporary connection failure interrupts a checkpoint upload, the worker keeps one packed checkpoint for the current attempt. A newer successful save replaces it. Otherwise the worker retries it once after the final model uploads, with a ten-second network budget. If packing the final model runs out of disk space, Grad drops the pending backup and tries packing again. If the worker exits first, recovery starts from the last checkpoint the server confirmed.

Grad keeps the worker’s Python environment in its data directory. To use a larger disk, set `UV_CACHE_DIR=/mnt/fast/uv` and `GRAD_WORKER_ENV_DIR=/mnt/fast/grad-workers` before starting the worker. Separate directories on the same filesystem let uv link packages while keeping the worker usable after `uv cache clean`.

Set `HF_HUB_CACHE` to choose where the worker caches model weights. Workers respect `HF_HOME`, `HF_ENDPOINT` and the host’s proxy and CA settings. The CLI leaves `HF_TOKEN` out of the worker environment. Hugging Face can still use a saved login under `HF_HOME` on `https://huggingface.co`. Set `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` to disable that behavior. Workers default to anonymous access on custom mirrors. Only set `HF_HUB_DISABLE_IMPLICIT_TOKEN=0` for a trusted HTTPS mirror that needs your saved login.

Upgrades can leave older Python environments on disk because running workers may still use them. To reclaim space, drain all workers sharing the directory and wait for them to exit. You can then remove Grad’s generated environment directories under `GRAD_WORKER_ENV_DIR` (by default `~/.local/share/gradiated/local/runtime/workers`, or under `$XDG_DATA_HOME/gradiated/local/runtime/workers`). The next start recreates missing environments and may need network access.

From another machine signed into the same account and workspace, submit text LoRA training. The name binds to a specific registration. If the machine goes offline the run waits for it. Grad never moves it to paid compute. Your hosting provider may charge for the machine.

```sh
grad compute list
grad train --compute lab-gpu --name support --recipe sft --model qwen/qwen3.5-0.8b --dataset ./support.jsonl --wait
grad worker list
```

While a worker is training, `grad compute list` and `grad worker list` show its active run and the command to watch it. Otherwise they show the last poll.

Choosing a registered machine authorizes saving the input file to the workspace. Check the destination and file size with `--plan`. A worker needs outbound HTTPS access to the API, signed storage URLs, and the sources of any uncached dependencies and base weights. No inbound port or connection between the two machines is required. Loopback HTTP is supported for development. The worker polls with a separate revocable training credential. Run it under a dedicated OS account on a machine you trust with the training data.

With `--detach`, the CLI waits for the worker to authenticate. Interrupting the wait leaves the worker running. Omit `--detach` to tie the worker to the foreground command.

A private worker reserves this user's local runtime before claiming work. A conflicting Grad training, calibration or inference session keeps the assignment queued. Other users, containers and applications can still use the same GPU. Dedicate the GPU to your worker where possible.

Run `grad worker drain lab-gpu` on the worker machine to stop after the current job. Restart with the original start command. Run `grad worker revoke lab-gpu` from either machine to invalidate its credential and cancel unfinished jobs. Revocation cannot erase downloaded data on that machine. Signing out of the submitting CLI leaves the worker registered.

The worker accepts catalog SFT without external integrations or a managed spending cap. The workspace validates the uploaded adapter before attaching its version to the run. Use the resulting version with `grad chat` or `grad serve`. Serving always runs on the machine invoking it.

### Choose compute for one command

Use `--compute local` or `--compute cloud` with `grad train`, `grad runs create`, `grad chat`, `grad infer` or `grad launch`. The shorter `--local` and `--cloud` flags still work. Choose one selector. `--device` chooses hardware on this machine. A standalone installation can train directly from a file. Named datasets use the workspace queue.

After a verified `grad login` to a server supporting device reports, new local text SFT runs share settings, an input fingerprint, status and numeric metrics with that workspace. With artifact write access, Grad also saves the completed LoRA for workspace members. The training file stays here. Check `grad train --compute local --plan --json` for the destination in `data.sharing`. Existing profiles need a fresh login to activate sharing. Old runs stay on disk.

To add a completed standalone text SFT adapter to a workspace, run `grad runs import .grad/runs/RUN_ID` in the training directory. This previews the workspace, settings and model size. Repeat with `--yes` to send the model, settings, input fingerprint and numeric metrics. Training examples and old optimizer checkpoints stay on this machine. A retry uses the same workspace run ID. Use `grad runs sync` for interrupted uploads from signed-in training.

After signing in, `grad models list` includes saved workspace versions alongside the base catalog. A cached version is available on this machine. Use `grad models get NAME@VERSION` to inspect it or `grad models list --local` for this machine's library.

Use `grad runs watch RUN_ID` on a second machine signed into the same workspace. The owner can request cancellation with `grad runs cancel RUN_ID`. If disconnected, training continues locally and cancellation stays pending. Grad retries progress on reconnect during training or when you run `grad runs list` on the training machine. Run `grad runs sync` on the training machine to wait for pending transfers. Keep the original `.grad/runs` folder until delivery completes. If the drive disconnects, reconnect it at the same path and run `grad runs sync` again. The workspace validates the uploaded model before assigning its version. Check `grad runs get RUN_ID` for the resulting `artifact_id`. Signing into a different workspace never redirects a pending report.

To retry just one pending run, use `grad runs sync RUN_ID`. If an interrupted run has no checkpoint or saved dataset fingerprint, use `grad runs sync RUN_ID --dataset-sha256 SHA256`. Supply the original 64-character fingerprint from an independent backup of `records.sha256`. The hash of the raw input file can differ. Grad compares the fingerprint with the restored run before uploading. If you cannot verify it, leave the run pending.

If the last row of `metrics.jsonl` is incomplete, restore the original log and retry sync. Older runs may lack the original log length. In that case Grad asks you to verify the log because an interrupted restore can look like a crash during training. If the machine lost power while the run still showed as running, restore the run directory before syncing so Grad can verify the outcome.

For a completed, failed or cancelled run with permanently damaged metrics, use `grad runs sync RUN_ID --discard-unsynced-metrics`. Keep the original run directory and model bundle in place for a completed run or pending historical import. You can combine this with `--dataset-sha256 SHA256` when you have the run directory and an independent fingerprint. Grad preserves workspace metrics, recovers readable rows and retries pending model and checkpoint uploads.

If Grad reports `Workspace metric history is incomplete`, it cannot identify which rows were already synced. At this point Grad has yet to save a recovery selection. Restore the complete original `metrics.jsonl` and run plain `grad runs sync` to keep those rows. Only for this error, if the log is permanently damaged, move it to a private backup and repeat the discard command. **This skips every remaining local metric, including readable rows.**

Before sending recovered metrics, Grad saves a private copy of the selected numeric rows. If interrupted, run `grad runs sync` to finish that selection. Moving or editing `metrics.jsonl` has no effect on a saved selection. If Grad can no longer verify that selection against workspace history, keep the recovery receipt and finish on the machine that synced the run if possible. If a checkpoint upload fails, repair the archive and run `grad runs sync` to retry the upload.

Cloud training requires a positive `--max-cost-usd` or `max_cost_usd` in the run file. Update unattended scripts before upgrading. Preview a run with `--plan`. For a text SFT file the preview validates the rows on device and shows transfer bytes, a fingerprint and a catalog estimate. The server enforces the spending limit. An explicit `--compute cloud` authorizes saving the input as a workspace dataset. An implicit remote file submission asks first. To keep the examples here, use `--compute local`.

```sh
grad train --compute cloud --dataset ./support.jsonl --name support --recipe sft --model qwen/qwen3.5-0.8b --plan
grad train --compute cloud --dataset ./support.jsonl --name support --recipe sft --model qwen/qwen3.5-0.8b --max-cost-usd 2
```

Grad reuses the first verified version of the same input in that workspace. Changing the records produces a new snapshot. Named datasets keep their usual versioning. Use the same `--idempotency-key` to retry a submission without starting another run.

Use the version returned by the workspace when you need the exact result. For example, replace the example ID with one from `grad artifacts list`.

```sh
grad models get support@2026-12-01-1 --cloud
grad chat support@2026-12-01-1 --cloud
grad serve support@2026-12-01-1 --detach
```

Cloud chat and inference qualify a supported LoRA as a workspace serving version. This requires publication and inference permissions and uses standard inference pricing. Production traffic stays on the existing version. Use `grad deploy` to change it. Local serving downloads and verifies the bundle before preparing it. Use the resulting local digest version for offline work. Local files always require local compute.

When you set a profile, API key or endpoint explicitly (including through environment variables), a missing workspace version is an error. To use a standalone version with the same name, run `grad chat support@latest --local --offline`. Among downloaded copies the latest pull wins. Local training results and explicit pins take precedence.

### Tune local inference

`grad models recommend --json` shows the detected hardware and each model's estimated memory at the selected context and quantization. `grad ps --json` shows the running engine and profile. Use `--device cpu` to force managed CPU inference or `--device auto` to leave placement to llama.cpp. An explicit `GRAD_LLAMA_SERVER` keeps its own launch settings.

```sh
MODEL=qwen/qwen3.5-0.8b
grad models pull "$MODEL" --quantization q4
grad optimize "$MODEL" --quantization q4 --context 8192
grad infer "$MODEL" "What is two plus two?" --local --quantization q4 --context 8192
```

Run `grad optimize` on an idle machine after stopping local workers. It uses installed files and synthetic prompts offline. Each candidate gets a warmup and three 24-token replies per workload. Grad switches profiles when the average relative latency across short and longer prompts improves by more than 10% and neither workload slows by more than 5%. The preference stays on this machine in SQLite and applies to new automatic local infer and chat sessions at the same model, precision and context. Active sessions and explicit settings take precedence. Re-run after hardware or runtime upgrades.

### Experimental MLX on Apple Silicon

Apple Silicon release archives and Homebrew installs include the Swift worker. It uses separate, verified MLX weights. Pull both formats at the same precision to include MLX in calibration on physical Apple Silicon. MLX supports plain text for catalog models. Public serving defaults to llama.cpp for tool compatibility. Coding agents, GGUF files and Grad bundles use llama.cpp.

```sh
grad models pull qwen/qwen3.5-0.8b --engine mlx --quantization q4
grad infer qwen/qwen3.5-0.8b "What is two plus two?" --local --engine mlx --offline
grad serve qwen/qwen3.5-0.8b --engine mlx --detach
```

From a source checkout with Xcode 26 and the Metal toolchain, build the CLI with `cargo build --locked -p grad-cli --bin grad`, run `bash cli/mlx/build.sh`, then copy `target/grad-mlx/{grad-mlx,mlx.metallib}` beside `target/debug/grad`. Run `python3 tests/native/inference.py --mlx` for the isolated end-to-end test. Manually triggering CI also exercises MLX on the macOS runner.

Training sets up dependencies automatically. To do this ahead of time, run `grad doctor --prepare-training mlx` or `grad doctor --prepare-training torch`. This checks the selected device with a small operation and downloads no model weights. Plain `grad doctor` keeps its lightweight checks.

For text SFT, add `--engine mlx` to `grad train --local` on Apple Silicon with macOS 15 or newer. This uses the managed Python training environment with MLX, a Qwen3.5 base (0.8B, 2B, 4B or 9B) and PEFT LoRA export. The base keeps its original precision by default. Add `--mlx-bits 4` or `--mlx-bits 8` to quantize the frozen weights during loading. This still requires the source model. Resume with the same engine and precision. The default trainer remains PyTorch. Use it for media, other recipes, merged exports or continuing from an existing adapter.

For a 4-bit run, keep a held-out split and check actual responses to unseen prompts. If accuracy drops, compare against native MLX with the same split. When memory requires 4-bit weights, try separate runs with `--lr-scale 0.5` and `--lr-scale 1.5`, changing only the run name and learning rate. Choose using validation results and check the winner on fresh examples. Token accuracy alone can hide a model that always answers with the same label.

### Chat, serve and launch coding agents

```sh
MODEL=qwen/qwen3.5-0.8b
grad chat "$MODEL" --local
grad chat --list --search hello
grad chat --resume --local
grad serve "$MODEL" --detach
grad ps
grad logs "$MODEL"
grad stop "$MODEL"
grad launch codex --model "$MODEL" --local
```

`grad chat` saves completed turns in a private local SQLite database. Use `--ephemeral` to skip history. Pipe a single turn to stdin for scripts and use `--resume ID` to continue one conversation. With no ID, `--resume` continues the latest chat on the selected target. The target must match the original chat. `grad launch` also accepts `claude` and `opencode`. Install the client first. Grad sets up a temporary authenticated connection for the child process. The client controls its own history, tool permissions and network access. Select `--cloud` for hosted chat or coding sessions.

In an interactive terminal, the coding client handles Ctrl+C. To stop an interactive session from a supervisor, send SIGTERM to Grad. Sending SIGINT to the Grad PID alone leaves the client running.

Local inference reuses one worker per model. Chats and coding clients keep their workers loaded. Private workers unload after five idle minutes. A local `.gguf` file also works in place of a model ID.

Text sessions start with 8,192 tokens. `grad launch` raises the context to at least 32,768 tokens for coding agents. Use `--context` to override either default. Subsequent text sessions reuse the loaded context. Set `--quantization q4` for smaller weights or `--quantization q8` for higher precision.

Grad reloads an idle private worker when you change its settings or replace the GGUF. Grad checks file identity, size and change time to catch rewrites that preserve modification time. Changing file permissions or hard links can also trigger a reload. For a model in use or exposed by `grad serve`, finish the session or run `grad stop MODEL` before changing settings. Stop the worker to change device or library settings for a custom runtime.

Grad estimates memory use before downloading catalog weights for inference and checks again before loading. Use `grad models pull` to download weights even if the model won't fit on this machine.

`grad serve` shares one unauthenticated loopback port (default 8000) across explicitly served models. Other processes on the same host can access it. Omit `--detach` to serve until Ctrl+C. Use `grad stop --all` to unload every model. For Cloud serving use `grad deploy`.

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen/qwen3.5-0.8b","messages":[{"role":"user","content":"Hi"}],"stream":true}'
```

The API supports `GET /health`, `GET /v1/models` and streaming or nonstreaming text and tool requests at `POST /v1/chat/completions`, `POST /v1/responses` and `POST /v1/messages`. Send the full conversation each time. Server-side response storage, background responses and media inputs are unsupported. Tool quality depends on the model.

### Use your trained model locally

A completed local SFT run makes its final adapter or merged model available under the run name. Direct training registers the original bundle in place. The SQLite workspace exposes queued artifacts without starting the dashboard. To bring in an older or downloaded bundle, run `grad models add support ./artifact.grad.tar.gz`. Keep that file in place.

```sh
grad train --local --name support --recipe sft --dataset ./support.jsonl --model qwen/qwen3.5-0.8b
grad models list --local
grad models get support --local --json
grad infer support --local "How do I reset my password?"
grad chat support --local
grad serve support --detach
grad ps
grad stop support
```

`grad ps` shows active and queued requests. On Apple Silicon the bundled llama.cpp worker reports how many layers loaded on Metal when its startup log contains placement information.

On Apple Silicon, managed llama.cpp workers can run up to four requests concurrently for known Qwen models. Grad budgets a full context and recurrent state for each slot. Unknown models or limited memory keep a single slot. Check `grad ps` during a batch to see active and queued requests.

A name follows the newest successful version with a nonempty bundle on disk. Explicit pins and saved chats never fall back to another version. Run `grad models search support --local` for full version IDs, or `grad models list --local --json` for every version. Copy the full version ID into `grad models use VERSION` to pin it. Use `grad models use support@latest` to follow new runs again. Saved chats retain their exact version. A running endpoint keeps its original version when you switch the name for new sessions. Use `grad stop support` to stop the named endpoint or `grad stop VERSION` for one specific worker. Use the same name or version with `grad launch codex --model support --local` or `grad optimize support`.

Grad prepares weights on first use, or ahead of time with `grad models pull support`. The managed converter runs locally. A compatible LoRA uses a small adapter file with the exact catalog base in the shared GGUF cache. Other bundles can require full-precision weights, substantial RAM and temporary disk for merging and quantization. Trained versions use llama.cpp. Use `--offline` once the required files and runtime are cached. If the managed converter is missing offline, Grad can merge with the original training weights and an installed `convert_hf_to_gguf.py` and `llama-quantize`. Preview removal with `grad models remove support` and add `--yes` to delete prepared copies while retaining the original run and shared base.

Plain `grad serve BUNDLE.grad.tar.gz` preserves the Python server and its `local` alias. Use a trained name or add `--detach`, `--context` or `--quantization` for native serving.

## Train locally

Install the Grad release. The Rust CLI includes the training planner and Python trainer sources. Grad reuses uv when available. On Linux and macOS (x86-64 or arm64), it downloads a checksum-verified copy if needed, then caches Python and the dependencies for the selected device. A direct run needs no login, Docker, Node.js or Grad server.

Use `grad train --local` (also available as `--direct`) with `--plan` to see device selection, estimated memory fit, record counts and steps. Add `--json` for `data.device` and Cloud pricing. Grad detects one local device automatically. Pin it with `--device cpu`, `--device mps`, `--device cuda:0` or `--device rocm:0`. The flag overrides `GRAD_TRAINER_DEVICE` and fails if the device is unavailable. GPU indices follow the runtime's visible device order. Use the same selection when starting the run.

For direct SFT, `--plan` also shows estimated memory, sequence length, truncation and the micro-batch choice. Memory estimates are approximate. Local plans omit duration because setup time and training speed vary by machine and workload. The effective batch stays fixed as Grad varies how many tokens it processes at once. Override the PyTorch budget with `--micro-batch-tokens 1024`. One long example can exceed that budget. Grad streams JSONL through a temporary snapshot and spills large token caches to temporary disk. Leave space for the input snapshot, encoded examples and checkpoint.

Once the PyTorch runtime and original model weights are installed, run `grad optimize qwen/qwen3.5-0.8b --training` on an idle machine. It uses synthetic text, a zero learning rate and no network. The selected token budget applies to matching short local SFT workloads (batch up to four and estimated length up to 256). Explicit overrides take priority. On CPU, matching runs also inform peak memory estimates. The local measurements database stores hashed settings and numbers only. Read `data.local_plan` and `data.local_data` with `--json`.

For SFT on a supported CUDA GPU, add `--qlora` to train a LoRA adapter on a frozen 4-bit NF4 base. This requires the CUDA dependencies and a compatible model. For Cloud, use `grad train --cloud` with a registered dataset and a Cloud login. Cloud assigns hardware automatically and estimates duration and cost. Explicit remote SFT submissions can stage a local file in the selected workspace. Use `--plan` to preview the transfer.

Try a full training and export cycle with a tiny randomly initialized test model. Its outputs only check the pipeline.

```bash
echo '{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]}' > demo.jsonl
grad datasets inspect demo.jsonl
grad datasets validate demo.jsonl --recipe sft --model test/tiny-qwen3
grad datasets preview demo.jsonl --model test/tiny-qwen3 --limit 1
grad train --local --dataset demo.jsonl --recipe sft --name demo --model test/tiny-qwen3 --plan
grad train --local --dataset demo.jsonl --recipe sft --name demo --model test/tiny-qwen3 --export peft_dir
```

Signed-in local text SFT also saves recovery checkpoints when your account has artifact upload access. If you signed in before checkpoint backup was added, run `grad login` once to refresh permissions. While offline, Grad keeps up to three pending recovery steps per run. Once the run ends, Grad keeps the newest verified workspace checkpoint. If you repair a newer backup, the previous checkpoint returns to its original expiry unless you changed its retention. Leave space for those snapshots and the next save. Use `grad runs sync` to finish transfers. If a previously uploaded step has expired, Grad skips that step and prints the directory containing the retained local recovery files. On another machine signed into the same account, run `grad runs checkpoints RUN_ID`, then `grad checkpoints restore CHECKPOINT_ID --output ./resume`. Repeat the original local training command with `--resume ./resume`, the same input records, settings and engine. This starts a new run. Only the original account can restore the optimizer state. Other members can use the validated final model.

Pass a JSONL file of Grad records or `hf://owner/dataset@revision` for the default configuration's train split. Records must fit in memory. Server-side labeling, checkpoint eval jobs and Cloud budgets require a queued run. The JSON plan includes Cloud pricing for comparison. Direct training incurs no Grad charges.

The trainer prints the run directory before starting. After an interruption, repeat the same command with `--resume .grad/runs/<run-id>`. Grad checks the resolved configuration and ordered records, then starts a new run from the latest complete checkpoint. The original run stays intact. A successful export of the canonical bundle releases the new run's optimizer checkpoint.

Every completed run writes `plan.json`, `metrics.jsonl` and a canonical `artifact.grad.tar.gz` under `.grad/runs/<run-id>/`. Copy the printed archive path into `BUNDLE`. For a LoRA bundle, merging or serving also needs access to its base weights.

```bash
grad serve "$BUNDLE"                       # loopback /v1/chat/completions, model local
grad artifacts export "$BUNDLE" --format merged_hf --output ./merged
grad artifacts export support@latest --format peft_dir --output ./adapter
grad artifacts export "$BUNDLE" --format ollama --quant q4_k_m --output ./ollama
```

The development server accepts non-streaming text requests on port 8000 by default. It uses a 512-token context and generates up to 64 tokens. Exports read a local bundle or a registry reference and write a new directory. `gguf` and `ollama` need llama.cpp's executable `convert_hf_to_gguf.py` and `llama-quantize` on PATH. Ollama exports include a Modelfile. To publish an export, add `--push-to owner/new-repo` with Hugging Face authentication configured. This creates a new private repo and uploads the exported files.

The managed macOS training environment requires Apple silicon. Intel Macs can use the CLI, dashboard, and Cloud.

Set `GRAD_TRAINER_PYTHON` to the absolute path of an existing trainer interpreter to bypass uv.

### Run a local queue and dashboard

The release includes the CLI, API and dashboard. Choose the local profile to keep work on this machine. A first workspace request starts the loopback API automatically. It stays available after the command exits.

```bash
export GRADIATED_PROFILE=local
grad datasets import file ./demo.jsonl --dataset mini
grad train --dataset mini --recipe sft --model test/tiny-qwen3 --name demo --wait
grad ui
grad artifacts download demo@latest --output ./adapter
```

Local projects, versioned records, runs, events and artifact metadata live in SQLite. Files such as model weights and artifact bundles stay on disk. Training starts Python on demand. The dashboard and SDK share the API. Run `grad ui --stop` to stop it once jobs finish. It refuses to stop with queued or active jobs. Use `grad ui --stop --force` only if you accept interrupting the active job. Direct file training with `grad train --local` and local inference work independently.

Existing PostgreSQL workspaces stay in their original directory. See the [upgrade notes](docs/SELF_HOSTING.md#local-workspace) before switching. Interactive trainer sessions, hosted evals and connected imports need a hosted endpoint.

Save a run with `grad runs get NAME --yaml > replay.yaml`. New exports pin the dataset ID and version so `grad train -f replay.yaml` uses the original rows after an append. Use `--dataset NAME` to explicitly choose the latest version. Older files without a snapshot still resolve by name. A dataset referenced by any run, including a failed or completed run, is protected from deletion. Local workspaces currently retain that history indefinitely. Export a copy with `grad datasets download NAME --output backup.jsonl` before moving to another workspace.

To build from source, build the dashboard first. Compile the CLI and server separately so each uses the same JSON parsing settings as its release binary.

```bash
pnpm -C server/ui install --frozen-lockfile
pnpm -C server/ui exec vite build
cargo build --locked -p grad-cli --bin grad
cargo build --locked -p grad-server --bin grad-server
```

A CLI-only installation needs a matching `grad-server` beside it or `GRAD_SERVER_BIN` set to its path for the workspace API.

## Self-hosting

Self-hosted `grad` keeps all prompts, traces, checkpoints, and weights inside your own infrastructure.

The self-hosted server uses PostgreSQL and S3-compatible storage. Configure shared Valkey for multiple API replicas. The trainer runs in Python.

Read through the [self-hosting guide](https://gradiated.com/docs/training/self-hosting/) to get `grad` set up in your Kubernetes cluster. We want to make this as easy as possible to do, so if you run into any problems please file an issue in the repo.

## SDKs and CLI

Run `grad login` once. The Python, Node.js, Go and Rust SDKs use your workspace for training and evaluation and ask the CLI to renew access automatically. For CI, set `GRADIATED_API_KEY` instead.

| Client | Install | Docs |
| --- | --- | --- |
| Python | `pip install grad-sdk` ([PyPI](https://pypi.org/project/grad-sdk/)) | [`sdks/python/README.md`](sdks/python/README.md) |
| TypeScript | `npm install @gradiated/grad` ([npm](https://www.npmjs.com/package/@gradiated/grad)) | [`sdks/typescript/README.md`](sdks/typescript/README.md) |
| Go | `go get github.com/Gradiated/grad/sdks/go@latest` ([pkg.go.dev](https://pkg.go.dev/github.com/Gradiated/grad/sdks/go)) | [`sdks/go/README.md`](sdks/go/README.md) |
| Rust | `cargo add grad-sdk` ([crates.io](https://crates.io/crates/grad-sdk)) | [`sdks/rust/README.md`](sdks/rust/README.md) |
| CLI | [Standalone installer](#1-install-the-cli), `brew install gradiated/tap/grad`, `cargo install --locked grad-cli`, or [GitHub Releases](https://github.com/Gradiated/grad/releases) | [CLI reference](https://gradiated.com/docs/reference/cli/) |

The CLI is designed to be agent friendly, all commands support `--json` for scripts and running `--help` on any command will explain how to use it. The docs are also built in at `grad docs list`.

## Documentation

| Guide | What it covers |
| --- | --- |
| [Training overview](https://gradiated.com/docs/training/) | Quickstart, installing the CLI, and running your first job |
| [Model router](https://gradiated.com/docs/training/recipes/router/) | Train a router that picks the cheapest model for each prompt |
| [Decision models](https://gradiated.com/docs/training/recipes/decision-model/) | Train a fast model for categories, yes/no checks, and scores |
| [Supervised fine-tuning (SFT)](https://gradiated.com/docs/training/recipes/sft/) | Fine-tune a small model on curated input/output examples |
| [Trajectories & datasets](https://gradiated.com/docs/training/trajectories/) | Push chat logs, import from Hugging Face, and format datasets |
| [Integrations](https://gradiated.com/docs/training/integrations/) | Sync traces and feedback from Langfuse, LangSmith, Braintrust, and PostHog |
| [Deploying](https://gradiated.com/docs/training/deploying/) | Deploy to Gradiated Cloud or download weights for vLLM and SGLang |
| [Trainer API](https://gradiated.com/docs/training/trainer-api/) | Custom training loops, sampling, RL losses, distillation, and checkpoints |
| [Self-hosting](https://gradiated.com/docs/training/self-hosting/) | Run `grad` natively or on Kubernetes with Helm |
| [Paper library](https://gradiated.com/papers/) | Runnable implementations of GRPO, DAPO, Dr. GRPO, GKD, SDFT, and more |
| [CLI reference](https://gradiated.com/docs/reference/cli/) | Commands for datasets, runs, trainers, integrations, and artifacts |

## Contributing

If you're a fan, the number one way you contribute is to give us feedback! What was good, what was bad, what was missing, and what was broken. See community section below.

We welcome ideas, bug reports, and feature requests via [issues](https://github.com/Gradiated/grad/issues) — we prefer an issue over a PR as it's easier to review. See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, codegen, and test commands.

Release history is in [CHANGELOG.md](CHANGELOG.md).

## Community

Ideas, feedback, and bug reports are welcome — [open an issue](https://github.com/Gradiated/grad/issues) on the repo. We prefer an issue over a PR as it's easier to review.

[Community discord](https://discord.gg/RbpyBCX29q) - to chat to us informally, give us feedback, feature requests or just to meet others using the platform

## License

MIT. See [LICENSE](LICENSE).
