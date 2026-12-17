# grad-trainer

Training runtime for `grad-server`: the nine v0 recipes on torch + transformers + peft, the
`.grad.tar.gz` artifact bundle format, the import runner, file formats (`grad_trainer/formats.py`)
and the observability source providers (`grad_trainer/providers/`, see its README).
Every artifact bundle format is specified in [`docs/ARTIFACT_FORMATS.md`](../../docs/ARTIFACT_FORMATS.md),
validated by `grad_trainer/artifact_formats.py` against the JSON Schemas in
`grad_trainer/artifact_schemas/` (linked as `spec/artifacts/`).

| Recipe      | Trains                                                          | Artifact (`format`)                                                         |
| ----------- | --------------------------------------------------------------- | --------------------------------------------------------------------------- |
| `sft`       | LoRA on a causal LM, assistant-only thinking-aware loss, packed | PEFT adapter (`peft_lora`), or merged safetensors (`merged_safetensors`)    |
| `dpo`       | LoRA, sigmoid DPO against the base with the adapter disabled    | PEFT adapter (`peft_lora`)                                                  |
| `router`    | Per-candidate success head on frozen `qwen/qwen3.5-2b`, layer 12 (fixed) | `router_head.safetensors` + `router_config.json` (`router_bundle`) |
| `decision`  | Frozen linden-1 + one residual MLP head per question, fitted on cached features | `decision_head.safetensors` + `decision_config.json` (`decision_bundle` v3) |
| `cartridge` | Input embeddings distilled from the model reading the context   | `cartridge.safetensors`, `gradiated.cartridge/1` (`cartridge`)              |
| `embedding` | Full encoder fine-tune with in-batch-negative InfoNCE           | transformers + sentence-transformers directory (`encoder_safetensors`)      |
| `distill`   | LoRA student: on-policy top-k KL to a local teacher, or SFT on its answers | PEFT adapter (`peft_lora`), or merged safetensors (`merged_safetensors`)    |
| `grpo`      | LoRA with group-relative rewards from deterministic validators | PEFT adapter (`peft_lora`) |
| `reward`    | LoRA (or frozen) backbone + scalar head, Bradley-Terry and pointwise | adapter + `reward_head.safetensors` + `reward_config.json` (`reward_bundle`) |

Each module docstring in `grad_trainer/recipes/` describes the data it accepts, the loss and
the eval report. `scripts/gpu-smoke/{distill,reward}.py` run the distillation and reward-model
recipes for a few steps on real Qwen3 weights on one GPU and print a JSON summary. All recipes share one loop (`grad_trainer/trainer.py`) for batching, LR
schedule (warmup, then linear/cosine decay to zero), real-token metering, the budget stop,
checkpoints with full resumable state, resume and best-checkpoint selection.

Trainers (docs/TRAINER_API.md) run on `grad_trainer/engine.py`'s `LoraEngine`, the engine SFT trains
through (forward, backward and optimizer steps, sampling, saved state), and `grad_trainer/session.py`, the op
loop a `trainer` job runs: `Session.run(op, request)` without HTTP, `serve()` around it in the worker. Losses
are strategy objects in `grad_trainer/losses.py`.

## Worker seam

```python
from grad_trainer.recipes import get_recipe_runner
from grad_trainer import import_runner
from grad_trainer.runner_types import Budget, ResumeState, RunCallbacks

out = get_recipe_runner(kind).run(config, records, budget=Budget(max_cost_usd, price), callbacks=RunCallbacks(on_step, on_checkpoint), resume=ResumeState(step, dir) | None, workdir=path)
summary = import_runner.run(source, connector, emit_batch=post_records, workdir=path, source_page=page_fn)
```

- Import `source` kinds: `file`, `hf` and `provider` (a source sync; `summary.watermark` is the
  watermark to store when the job completes). Records are dataset parts; the worker folds them
  into a `records.MergedDataset` (one record per id, score updates applied, exactly as
  `records.merge_records`) before training. It keeps the records in a JSONL file in the job
  directory and only a small head per record (id, split keys, scores, offset) in memory.
  SFT and DPO encode records as they read them, so they hold tokens (int32 ids and a bool
  mask), not raw records: measured on 100k SFT rows (50.7M tokens), 403 MiB for the data path where a
  fully loaded dataset with tuple tokens took 2.4 GiB. Budget about 1 KB of RAM per record
  plus 5 bytes per token, and the uncompressed dataset on disk. The other recipes build their
  examples (prompt groups, questions, trajectories) from the records first, so they peak near
  the raw size.

- `RunOutput.tokens_processed` counts tokens metered during this call; metrics carry the
  run's cumulative `tokens` and `cost_usd` (a resume continues the checkpoint's meter).
  Training tokens are tokenizer tokens of every training sequence forwarded (DPO counts
  chosen + rejected; the cartridge teacher's prompts and answers are metered once per call).
  Held-out evaluation is not metered.
- `on_checkpoint(step, eval_score, checkpoint_dir, metadata)`: the directory holds the
  artifact files plus `trainer_state/` and is valid only during the call. Bundle it with
  `bundles.bundle_directory(checkpoint_dir, out, manifest={**metadata["manifest"], "kind": "checkpoint", "step": step})`. To resume,
  `bundles.extract_bundle(downloaded, dir)` and pass `ResumeState(step, dir)`.
- The final artifact is `bundles.bundle_directory(out.artifact_dir, path, manifest=out.manifest, eval_report=out.eval_report)`.
  `bundle_directory` stamps `format_version` and `created_by`, and raises `ValueError` when the
  manifest or the format's config file breaks its schema; the worker then fails the job.

## Running the worker

`grad-trainer` (the image's command) polls `GRAD_SERVER_URL` (default `GRADIATED_BASE_URL`, else
`http://127.0.0.1:8787`), authenticating with `GRAD_WORKER_TOKEN`, else the file in `GRAD_WORKER_TOKEN_FILE`
(re-read on every request, so a rotated token needs no restart), else `TRAINER_API_KEY` (then `GRAD_API_KEY`,
`GRADIATED_API_KEY`), and claims
the job kinds in `GRAD_WORKER_KINDS` (default `train,import,trainer,dataset`; `import` implies `dataset`, the
folds that make dataset versions readable, docs/DATASET_STORAGE.md). Run GPU pools with `train` and a
CPU pool with `import`: imports and source syncs are the only jobs that carry workspace secrets.
Also: `GRAD_WORKER_ID` (a name prefix, default host-pid; every process appends a random suffix), `GRAD_LEASE_SECONDS` (180),
`GRAD_POLL_INTERVAL_S` (1.0), `GRAD_WORKDIR` (a temp dir; each job gets a locked directory in it,
and a restarted worker deletes the ones a killed worker left, so a crash loop can't fill the disk).
`GRAD_WORKER_GPU` (default: detected; `"none"` or `{"name": ..., "memory_gb": ...}` to declare it),
`GRAD_RECLAIM_GRACE_SECONDS` (25: how long a reclaimed worker may spend saving a checkpoint; the Helm chart sets the pod's grace less 30 s),
`GRAD_TERMINATION_NOTICE` (`aws` polls the spot interruption notice) and `GRAD_WORKER_METRICS_HOST` (`0.0.0.0`).

A GPU worker in the GPU image compiles the Gated DeltaNet kernels of Qwen3.5+ in the background
when it starts (`grad_trainer/prewarm.py`). On an H100 that takes 10 min, after which the first
step of every catalog Qwen3.5 model takes about 3 s instead of 137 s. The worker keeps polling
while the prewarm runs, on the worker's own GPU (`GRAD_TRAINER_DEVICE`). A claimed train job lets
it continue through its downloads and stops it before loading the model, a trainer session stops
it at once, and imports and dataset folds leave it running. A stopped prewarm starts again when the
worker is idle, keeping what it had compiled. A marker in `TRITON_CACHE_DIR` ends it for good on
that cache. Keep the cache on a volume that outlives the container (the
image's `/home/grad/.cache/huggingface/triton`, the Helm chart's model cache). `GRAD_KERNEL_PREWARM=0` turns
it off. Local workers (`grad train --local`) never prewarm.

A training step that hasn't finished in 10 times the run's step time (at least 30 min) is hung (a
wedged GPU, a stuck read): the worker hands the attempt back with a warning event and exits with
code 70, so the container restarts and the run resumes from its last checkpoint elsewhere. Model
loading, preparation and evals are not timed.
A finished attempt retries its last requests (the artifact's upload ticket and PUT, `/complete`)
through a grad-server outage for up to 30 min, then hands the attempt back as a worker error, so a
server that keeps refusing one result can't hold the GPU; a SIGTERM meanwhile hands it back as a
preemption. Waiting on another worker's sync of a model into a shared cache gives up after an hour.

`GRAD_WORKER_METRICS_PORT` serves Prometheus metrics (`grad_trainer_*`: phase, step time,
tokens/s, GPU utilisation and memory, checkpoint and upload times) on that port. Every
heartbeat also carries the phase, tokens/s and GPU numbers, which grad-server aggregates into
its `grad_worker_*` gauges, so pools that can't be scraped still show up.

## Dev inference (`grad-dev-inference`)

The optional Compose development profile runs `grad-dev-inference` (`grad_trainer/dev_inference.py`):
a stdlib HTTP server with an OpenAI-compatible `POST /v1/chat/completions` for the local stack's evals. It
serves the dev models by catalog id, `peft_lora`/`merged_safetensors` artifacts trained on them by artifact
id (downloaded from `GRAD_SERVER_URL` with `GRADIATED_API_KEY`, checked against `X-Grad-Workspace`), and the
deterministic `test/tiny-judge`. CPU only, one completion at a time, models loaded on first use. Settings:
`GRAD_DEV_INFERENCE_HOST`/`_PORT` (`127.0.0.1`/`8000`), `GRAD_DEV_INFERENCE_CACHE` (loaded models, 4),
`GRAD_DEV_INFERENCE_MAX_TOKENS` (64). See docs/SELF_HOSTING.md, "Container deployments".

## Models

Catalog ids map to Hugging Face repos (`qwen/qwen3-8b` -> `Qwen/Qwen3-8B`, ...). Override with
`GRAD_MODEL_PATHS='{"qwen/qwen3-8b": "/models/qwen3-8b"}'` or point `GRAD_MODELS_MIRROR` at a
directory or `s3://bucket/prefix` holding `<id>/` or `<repo>/` (air-gapped installs; S3 objects
are cached in `GRAD_MODELS_CACHE`). With `HF_HUB_OFFLINE=1` or `GRAD_OFFLINE=1` the trainer
never downloads and fails with `model_unavailable` instead. `gradiated/linden-1` (the decision
recipe's backbone, pinned to its BF16 commit) is a gated repo: give the trainer an `HF_TOKEN` with
access, or provide the weights this way.

The decision recipe (`recipes/decision.py`, heads in `decision_heads.py`) runs one frozen forward
per (record, answered question), then fits the heads on the cached features in seconds. On a GPU,
`grad_trainer.recipes.decision.train_bundle(records_jsonl, out_dir)` runs the whole recipe without
a server (it writes `decision.grad.tar.gz` and `eval_report.json`), and `extract_features(records)`
returns the features for `decision_heads.fit_head`. linden-1 in BF16 is 62 GB of weights, so it
needs an 80 GB GPU; feature extraction batches `ENCODE_BATCH_TOKENS` (4,096) padded tokens, a longer
prompt runs alone, and the peak reserved memory is logged (`extract_features` returns it).

Other settings: `GRAD_TRAINER_DEVICE` (default `cuda` when available), `GRAD_TORCH_THREADS`.
v0 trains on one device.

Base families and what the trainer does differently for each (`backends/torch_common.py`,
`templates.py`; `tests/test_architectures.py` checks each on a tiny random model):

| Family | Catalog ids | Template | Loaded as | Batches |
| --- | --- | --- | --- | --- |
| Qwen3 | `qwen/qwen3-{0.6b,1.7b,4b,8b,14b}` (+ `32b` eval-only) | `qwen3@3` | `Qwen3ForCausalLM` | packed (varlen) |
| Qwen3.5 / 3.6 / 3.8 | `qwen/qwen3.5-{0.8b,2b,4b,9b}`, `qwen/qwen3.8-27b`, `qwen/qwen3.6-35b-a3b` | `qwen3.5@1`, `qwen3.8@1`, `qwen3.6@1` | the checkpoint's `*ForConditionalGeneration` | padded: 3 in 4 layers are Gated DeltaNet linear attention, whose state and conv would cross a packed row |
| Gemma 4 | `google/gemma-4-{e2b,e4b,12b,26b-a4b}-it` (+ `31b-it` eval-only) | `gemma4-e@1` (E2B/E4B), `gemma4@1` | the checkpoint's `*ForConditionalGeneration` | packed (varlen), each layer's sliding window kept; the final-logit soft cap (30) applied in the loss |

Multimodal checkpoints train their language model only: LoRA goes to the modules under
`get_decoder()` (`exclude_modules` keeps the vision and audio towers out), so the adapter's keys
are the served checkpoint's (`model.language_model.layers.*`). MoE experts are 3-D parameters,
not Linear modules, so LoRA on Qwen3.6-35B-A3B / Gemma 4 26B-A4B reaches attention, the shared
expert (Qwen) and the dense MLP (Gemma). On CPU, and with `GRAD_TRAINER_VARLEN=0`, every model
trains padded rows. On CUDA, linear attention runs fla-core's kernels (the GPU image ships them;
CPU runs transformers' PyTorch version, which is correct and slower).

### Local SFT memory estimates

`grad train --local --plan` estimates training-step memory for text-only LoRA on the five catalog Qwen3.5 and Qwen3.8 models. It uses the longest eligible rendered row across both splits. The runtime repeats the sizing after tokenization. A manual `--micro-batch-tokens` takes precedence. The device-dependent choice stays outside the saved training configuration so automatic runs can resume on different hardware.

The target is 90% of the scheduling budget. CUDA also limits it to free memory plus this process's PyTorch reservations. Grad chooses the largest whole number of longest rows within that target and the existing model-size ceiling. A single row always runs intact. When one row exceeds the target, Grad warns and chooses a smaller cap for the remaining rows. Shorter rows can share a pass, so the actual number of passes per step can differ from the preview.

The model includes frozen weights, FP32 trainable parameters and gradients, two AdamW moments, saved activations and a chunked cross-entropy workspace (three FP32 vocabulary buffers for up to 1,024 positions). The unsplit estimate assumes every row is as long as the longest one. These are planning estimates, not a fit guarantee or an estimate for export.

- **Metal** uses FP32 weights. For each pinned decoder shape, a CPU probe counts distinct non-parameter tensor storage retained for backward in the reference linear and full attention layers. It takes the larger per-token count at widths 128 and 512 and weights the layers 3 to 1. The estimate adds a dense attention matrix per full attention layer and charges rows in 64-token DeltaNet chunks. These storage counts do not measure Metal allocator peaks.
- **BF16 CUDA** uses the [H100 measurements below](#gpu-memory-and-throughput) as reference points. It subtracts rank-32 state, weights and loss workspace, then scales the residual with padded tokens relative to the default token ceiling, with a floor for checkpointed layer inputs. The original padding distribution is unknown. Different kernels and GPU models can change the peak.

To reproduce the CPU storage counts or compare estimates to real hardware, run from `server/trainer` with the pinned trainer dependencies.

```bash
GRAD_SFT_STORAGE_PROBE=1 PYTHONPATH=. python -m unittest discover -s tests -p test_sft_memory_hardware.py
GRAD_SFT_MEMORY_CALIBRATE=1 GRAD_TRAINER_DEVICE=mps PYTHONPATH=. python -m unittest discover -s tests -p test_sft_memory_hardware.py
```

The second command uses cached Qwen3.5-0.8B weights and synthetic examples. Set `GRAD_SFT_MEMORY_MODEL` to change the catalog model or use `GRAD_TRAINER_DEVICE=cuda:0`. It reports one JSON line per shape, including estimated and measured GiB and signed error. CUDA reports peak reserved memory. Metal samples driver allocations every 5 ms and can miss brief peaks.

### GPU memory and throughput

Measured on one H100 80 GB with SFT (LoRA rank 32, batch 128, gradient
checkpointing, chunked cross-entropy, varlen packing, `micro_batch_tokens` by model size,
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`). Peak is torch's reserved memory; the
catalog's `min_gpu_memory_gb` adds headroom, and `runs.plan` refuses a run that needs more
than one 80 GB GPU. Tokens/s is the median SFT step rate; `core/data/catalog.json`
holds the same numbers for `estimated_duration_s`. The planner uses these batch-128 rates
for smaller SFT batches too. More optimizer steps per token can make those runs take
longer than estimated.

| Base | Peak reserved | `min_gpu_memory_gb` | SFT tokens/s | Load to first step |
| --- | --- | --- | --- | --- |
| Qwen3-0.6B | 4.7 GiB | 8 | 19,700 | 13 s |
| Qwen3-1.7B | 9.1 GiB | 12 | 13,700 | 17 s |
| Qwen3-4B | 16.7 GiB | 20 | 7,500 | 28 s |
| Qwen3-8B | 28.5 GiB (29.2 GiB on nvidia-smi over a full run) | 36 | 5,500 | 37 s |
| Qwen3-14B | 45.5 GiB (46.7 GiB over a full run) | 56 | 3,600 | 55 s |
| Qwen3-32B | 76.6 GiB | not trainable in v0 | 1,600 | 117 s |

| Qwen3.5-0.8B | 6.9 GiB | 12 | 15,600 | 20 s |
| Qwen3.5-2B | 11.3 GiB | 16 | 13,200 | 6 s |
| Qwen3.5-4B | 20.8 GiB (17.5 GiB with fla-core) | 28 | 6,200 | 13 s |
| Qwen3.5-9B | 33.1 GiB (30.1 with fla-core; 33.7 GiB on nvidia-smi over a DPO run) | 40 | 4,900 | 14 s |
| Qwen3.8-27B | 60.1 GiB (63.0 GB on nvidia-smi over a full run) | 76 | 1,650 | 37 s |
| Qwen3.6-35B-A3B (MoE, 3B active) | 69.8 GiB (72.8 GB on nvidia-smi over a full run) | 76 (an "80 GB" H100 reports 79.6) | 4,400 | 38 s |
| Gemma 4 E2B | 18.4 GiB | 24 | 8,000 | 15 s |
| Gemma 4 E4B | 26.4 GiB | 32 | 5,500 | 15 s |
| Gemma 4 12B | 37.9 GiB | 48 | 2,900 | 23 s |
| Gemma 4 26B-A4B | 55.4 GiB | 68 | 4,600 | 21 s |
| Gemma 4 31B | 73.5 GiB | not trainable in v0 | 1,350 | 145 s |

**Router (frozen Qwen3.5-2B, first 12 layers, MLP head, fla-core 0.6.0, bf16).** The recipe encodes
prompts once, forward only, in length-sorted batches of at most 65,536 padded tokens / 64 rows,
then trains the head on the cached states. Measured 2026-12-03 on one H100 80 GB with
`expandable_segments:True`, after warm-up (fla autotunes per batch size and compiles long widths
on first use); GB as torch reports them:

| Read | 1k-token prompts | 8k-token prompts | Peak reserved | Batch-1 forward (1k / 8k) |
| --- | --- | --- | --- | --- |
| Layer 12 (the router) | 182,600 tokens/s | 178,700 tokens/s | 7.7 GB | 16 ms / 44 ms |
| Layer 12 without fla-core | 115,900 tokens/s | | 11.3 GB | 35 ms / |
| All 24 layers | 91,800 tokens/s | 89,800 tokens/s | 9.1 GB | 32 ms / 88 ms |

End to end through `RouterRunner` (two candidates; synthetic prompts of p50 ~1,570 and p95
~5,600-6,000 tokens, 1-2% left-truncated at 8,192):

| Prompt groups | Wall | Metered training tokens | Head fit | Peak GPU reserved | Peak host RSS |
| --- | --- | --- | --- | --- | --- |
| 1,000 | 83 s | 1.8M | 1.0 s | 8.3 GB | 3.6 GB |
| 25,000 | 494 s | 44.8M | 17.4 s (100 epochs x 2 learning rates) | 8.3 GB | 4.9 GB |

The rest of the wall time is model load, tokenization (CPU) and encoding, including the held-out
folds.

The Qwen3.5+ and Gemma 4 rows (p4): peak from in-process probes at batch 128; tokens/s and
load to first step from runs through the stack (grad-server, Postgres, S3, one worker; batch 32,
warm page cache). Qwen3.5+ trains on padded rows with fla-core's Gated DeltaNet kernels; without
them (transformers' PyTorch fallback) 4B ran at 3,459 tokens/s and 9B at 2,999. Triton compiles
those kernels at a node's first Qwen3.5 run (measured in the GPU image: 187 s to the first step
cold, 43 s with the cache, which sits in the model cache volume via `TRITON_CACHE_DIR`; an idle
worker compiles them ahead of time, see [Running the worker](#running-the-worker)).

Qwen3-32B and Gemma 4 31B leave under 7 GB of an 80 GB GPU free, so they are eval and judge
models only. Qwen3.6-35B-A3B leaves 9 GiB (its 67 GiB of weights are mostly experts, which LoRA
doesn't touch), so it trains, on a whole 80 GB GPU. A held-out eval costs about 20 s at 8B (285 records), against
under 2 s of training pause for a checkpoint, which is why evals default to every 25% of the
run while checkpoints are taken every 10% of steps or 5 minutes. Writing a checkpoint
(snapshot files, bundle, upload) runs beside training; a periodic one that falls due while the
previous one is still being written is taken at the first step after it, never waited for, so
short steps with big checkpoints (Qwen3-0.6B: 0.5 s steps, 374 MB checkpoints) keep the GPU busy.
The last step and every eval step are always saved.

`GRAD_TRAINER_BACKEND=reference` selects a stdlib-only **test double** that runs the same loop
over a hashed bag-of-words model. Its artifacts are `format: reference`, `deployable: false`.

## Colocated vLLM sampler

Trainer sessions (`grad_trainer/sampler.py`, `grad_trainer/_vllm_worker.py`) default to
`GRAD_SAMPLER=auto`: on CUDA they spawn a colocated vLLM subprocess on the same GPU to serve
`sample` ops with hot-swapped LoRA adapters exported over `/dev/shm` (`VLLMSampler`), and fall
back to in-process Hugging Face `generate` (`HFSampler`) on CPU or unsupported checkpoints.
Set `GRAD_SAMPLER=vllm` to fail closed if vLLM is unavailable, or `GRAD_SAMPLER=hf` to force
in-process sampling.

- **Isolated interpreter (`GRAD_VLLM_PYTHON`):** `vllm==0.34.0` pins `torch==2.14.0`,
  `transformers<5.23`, and `numpy<2.5`, and pulls `tilelang` + `nvidia-cu13` headers that break
  `fla-core==0.6.0` on Qwen3.5+ CUDA training. The `--target gpu` image therefore installs vLLM in
  a separate `/opt/vllm-venv` (`requirements-vllm.lock`) and sets
  `GRAD_VLLM_PYTHON=/opt/vllm-venv/bin/python`, leaving `/opt/venv` (`requirements-gpu.lock`,
  `torch==2.15.0`, `transformers==5.23.0`, `fla-core==0.6.0`) untouched.
- **Sampling-only trainers** (`mode="sample"`) on NVIDIA GPUs can plan vLLM from
  checkpoint metadata and read the starting adapter directly from disk. This leaves up to
  90% of GPU memory for vLLM. A forward pass, scaled prompt scoring or a Hugging Face
  fallback shuts down the worker before loading PyTorch. Subsequent sampling can use
  Hugging Face if both copies no longer fit. Strict vLLM sessions keep both copies
  when possible. Otherwise they release PyTorch before restarting the worker. Checkpoints
  with saved snapshots or missing architecture or weight metadata load PyTorch on startup.
- **Memory modes:** `VLLMSampler` selects `coresident` (trainer and vLLM stay resident side by
  side) when the GPU has room for both, and `sleep` (`sleep(level=1)` before training, `wake_up()`
  before sampling) on tighter GPUs or larger models.
- **Persistent compile caches:** `VLLM_CACHE_ROOT=/home/grad/.cache/vllm` and
  `FLASHINFER_WORKSPACE_DIR=/home/grad/.cache/flashinfer` live under the `hf-cache` volume mount
  (`/home/grad/.cache`), cutting warm vLLM `torch.compile` time from ~25 s to ~0.2 s. Telemetry is
  disabled (`VLLM_NO_USAGE_STATS=1`, `DO_NOT_TRACK=1`).
- **Measured H100 80 GB throughput:** on `qwen/qwen3-1.7b`, batch-128 sampling rises from
  `1,520 tok/s` (`HFSampler`) to `17,880 tok/s` (`VLLMSampler`, `11.8×`), and a 30-step multi-turn
  GSM8K + calculator sync PPO run drops from `2,269 s` (`75.6 s/step`, `528 tok/s` sampling) to
  `455 s` (`15.2 s/step`, `5,257 tok/s` sampling, `4.98×` end-to-end speedup) at the same reward
  gain (`+0.381` vs `+0.383`) and staleness-0 bf16 KL (`|kl_v1| = 7.6e-4`).

## Install and test

```bash
cd server/trainer
python3 -m venv .venv && . .venv/bin/activate
pip install --require-hashes --no-deps -r requirements-cpu.lock   # CPU torch; use requirements-gpu.lock on CUDA hosts
pip install -r requirements-dev.txt
PYTHONPATH=. python -m coverage run -m unittest discover -s tests && python -m coverage report
```

To test one device, install its torch build and run the following command from this directory.
Use `mps`, `rocm:0`, `cuda:0`, `xpu:0` or `cpu`. The suite requires the requested device
and trains each recipe on tiny models built locally. It also exercises interactive optimizer
steps, sampling and checkpoint reload.

```bash
PYTHONPATH=.:tests GRAD_TRAINER_DEVICE=mps HF_HUB_OFFLINE=1 python -m unittest -v device_suite
```

The full suite also includes tests that require the native server and test harness. `tests/test_torch_*.py` and the parity checks
skip when torch is not installed, so `PYTHONPATH=server/trainer python3 -m unittest discover -s server/trainer/tests`
still runs the other tests anywhere `jsonschema` is installed. The trainer and Rust planner share split fixtures. With Cargo available, the plan tests also compare optimizer steps and billed tokens against `grad-core`.

All three locks are hash-pinned and resolve from PyPI only; installs use `--require-hashes`, so
a package with the same name and version on another index can't be substituted. The one
exception, CPU torch, is pinned in `requirements-cpu-override.txt` to its exact x86_64 and
aarch64 wheels on download.pytorch.org (and hashed like the rest); the CPU lock is universal,
because the CPU image is built for linux/amd64 and linux/arm64. Regenerate the locks after changing
`requirements.txt` or `requirements-vllm.txt`:

```bash
uv pip compile requirements-gpu.txt --python-version 3.12 --python-platform x86_64-manylinux_2_28 --no-header --annotation-style line --index-url https://pypi.org/simple --generate-hashes --emit-index-url -o requirements-gpu.lock
uv pip compile requirements-vllm.txt --python-version 3.12 --python-platform x86_64-manylinux_2_28 --no-header --annotation-style line --index-url https://pypi.org/simple --generate-hashes --emit-index-url -o requirements-vllm.lock
uv pip compile requirements.txt --universal --python-version 3.13 --no-header --annotation-style line --override requirements-cpu-override.txt --index-url https://pypi.org/simple --generate-hashes --emit-index-url -o requirements-cpu.lock
```

A torch upgrade also updates both wheel URLs in `requirements-cpu-override.txt`.

`docker build --target gpu` (default) builds the CUDA 13 image; `--target cpu` the CPU one.
Both run as uid 10001.

### Portable trainer locks

The macOS and ROCm environments omit NVML. Regenerate their locks from this directory.

```bash
sed '/^nvidia-ml-py/d' requirements.txt | MACOSX_DEPLOYMENT_TARGET=14.0 uv pip compile --python-version 3.13 --python-platform aarch64-apple-darwin --generate-hashes --no-header --no-annotate - -o requirements-mps.lock
sed -e '/^nvidia-ml-py/d' -e 's/^torch==2.15.0$/torch==2.15.0+rocm7.14/' requirements.txt | uv pip compile --python-version 3.12 --python-platform x86_64-manylinux_2_28 --index https://download.pytorch.org/whl/rocm7.14 --index-strategy unsafe-best-match --generate-hashes --no-header --no-annotate --emit-index-url - -o requirements-rocm.lock
```
