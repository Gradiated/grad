# `grad-sdk` (Python)

Python SDK for `grad`: push datasets, plan and launch managed fine-tuning runs, stream lifecycle events, evaluate models, manage verified artifacts, and drive interactive GPU trainers and RL environments.

- **Python 3.11+** with one required dependency (`httpx`).
- **Optional extras:** `grad-sdk[torch]` (PyTorch `CustomLoss`), `grad-sdk[inspect]` (`inspect-ai` model provider), `grad-sdk[verifiers]` (`verifiers` v1 environment adapter).
- Blocking `Grad` client (call via `asyncio.to_thread` from async code, or `await fut` directly on trainer futures). Fully typed (`py.typed`) with a `.raw` escape hatch on every model.

```bash
pip install grad-sdk
grad local up --dev-models        # local stack with tiny CPU test models (brew install gradiated/tap/grad)
export GRADIATED_PROFILE=local    # or run `grad login` / set GRADIATED_BASE_URL + GRADIATED_API_KEY
```

## Quickstart

```python
from grad import Grad
from grad.recipes import SFTRecipe

client = Grad()  # resolves GRADIATED_PROFILE, env vars, or `grad login`
dataset = client.datasets.push("sql-quickstart", [
    {"messages": [{"role": "user", "content": "Count active users."}, {"role": "assistant", "content": "SELECT count(*) FROM users WHERE active;"}]},
    {"messages": [{"role": "user", "content": "Revenue by plan."}, {"role": "assistant", "content": "SELECT plan, sum(amount_usd) FROM invoices GROUP BY plan;"}]},
])
recipe = SFTRecipe(model="test/tiny-qwen3")  # CPU dev model; on GPUs use e.g. "qwen/qwen3-8b"
print(client.runs.plan(dataset=dataset, name="sql-helper", recipe=recipe))  # $0 preview: defaults, warnings, cost
run = client.runs.create(dataset=dataset, name="sql-helper", recipe=recipe, max_cost_usd=5).wait()
print(run.status, run.artifact)  # completed sql-helper@2026-11-28-1
run.artifact.download("./sql-helper-bundle.grad.tar.gz", format="bundle")
```

To extract a SHA-256-verified PEFT directory (`adapter_config.json` + `adapter_model.safetensors`) ready for `vllm serve --enable-lora`, call `run.artifact.download("./sql-helper")` (the default `format="peft"`).

Bring externally trained weights into `grad` with `client.artifacts.upload("./my-lora", base="qwen/qwen3-8b").wait()` or `client.artifacts.from_hf("hf://acme/support-lora@main", base="qwen/qwen3-8b").wait()`. Invalid weights fail with `grad.ArtifactImportFailedError` (`code="invalid_artifact"`, status `422`) naming the offending file.

## Integrations and sources

Connect a provider once as an integration, then sync its traces into datasets (or use it for HF imports and training loggers). Credentials are write-only:

```python
import os

lf = client.integrations.create(
    "langfuse",
    credentials={"public_key": os.environ["LANGFUSE_PUBLIC_KEY"], "secret_key": os.environ["LANGFUSE_SECRET_KEY"]},
)
lf.test()  # lf.status: "active" or "failing"

dataset = client.datasets.get("support-prod")
dataset.add_source(integration=lf, filters={"tags": ["prod"], "has_feedback": True}, schedule="*/15 * * * *")

# Rotating credentials resumes every paused source that uses the integration.
client.integrations.update("langfuse", credentials={"secret_key": os.environ["LANGFUSE_SECRET_KEY"]})
```

`integration=` is optional when the workspace has exactly one integration of that provider. Deleting an integration that is in use raises `ConflictError` whose `used_by` lists the sources, imports and runs.

## Following a run

`run.wait()` blocks until the run completes and renders a live progress bar on stderr in interactive terminals (and an in-place sparkline widget in Jupyter). Pass `progress=False` or set `GRAD_NO_PROGRESS=1` to disable it.

Iterate typed lifecycle events directly (automatic `Last-Event-ID` reconnects, stops after `CompletedEvent`) or attach an `on_event` callback:

```python
import grad

for ev in run.events(follow=True):
    if isinstance(ev, grad.PhaseEvent):
        print(ev.phase, ev.workers_online, ev.gpu)
    elif isinstance(ev, grad.MetricEvent):
        print(ev.step, ev.metric.loss)
    elif isinstance(ev, grad.AttemptEvent):  # started | interrupted | gave_up
        print(ev.message)

run.wait(on_event=lambda ev: print(ev.type, ev.seq), progress=False)
```

Event types are `PhaseEvent`, `MetricEvent`, `CheckpointEvent`, `AttemptEvent`, `WarningEvent`, `LogEvent`, and `CompletedEvent`. Calling `run.events()` without `follow=True` returns events recorded so far.

## Continued training and idempotency

Pass any completed `peft_lora` artifact as `model=` to chain stages (such as SFT → DPO). Supply `idempotency_key=` so retries across processes return the original run instead of starting a duplicate:

```python
from grad import Grad
from grad.recipes import DPORecipe, SFTRecipe

client = Grad()
sft = client.runs.create(dataset="sql-sft", name="sql-helper", recipe=SFTRecipe()).wait()
dpo = client.runs.create(
    dataset="sql-prefs",
    name="sql-helper",
    recipe=DPORecipe(model=sft.artifact),
    idempotency_key="sql-helper-dpo-1",
).wait()
```

## Interactive trainers, RL, and custom losses

A trainer is a LoRA on a GPU worker driven op by op ([docs/TRAINER_API.md](../../docs/TRAINER_API.md)). Every op returns a `Future` immediately and executes strictly in submission order, so pipeline the next op before awaiting `.result()`:

```python
from grad import Datum, Grad, Record, losses, optim

client = Grad()
batch = [Record(messages=[{"role": "user", "content": "Count users."}, {"role": "assistant", "content": "SELECT count(*) FROM users;"}])]
with client.trainers.create(model="qwen/qwen3-8b", max_cost_usd=20) as trainer:
    fb = trainer.forward_backward(batch, loss=losses.CrossEntropy())
    trainer.optim_step(optim.AdamW(lr=5e-4))
    print(fb.result().loss)
    out = trainer.sample([batch[0].messages[:1]], max_tokens=64).result()
    prompt = out.results[0]
    trainer.forward_backward([Datum.from_sample(prompt, prompt.samples[0])])
    checkpoint = trainer.save_state().result().checkpoint
    artifact = trainer.export("sql-lora").result().artifact
```

- **Built-in losses:** `CrossEntropy`, `Linear`, `PPO`, `StableReinforce`, `ImportanceSampling`, `CISPO`, and `DRO`.
- **Sampling & streaming:** use `trainer.sample_stream(...)` for token-by-token SSE deltas, `trainer.snapshot()` for frozen concurrent rollouts, and `client.open_sampler(model=...)` for a sample-only session with adapter hot-swap.
- **RL environments & distillation:** pair a trainer with `grad.environments.Tools`, `grad.MCP`, `grad.ContextCompactor`, `snap.endpoint()` (`TrainerEndpoint`), and `grad.distillation` (`OnPolicyDistiller`, `PromptDistiller`, `SelfDistiller`). See [docs/ENVIRONMENTS.md](../../docs/ENVIRONMENTS.md) and [`examples/README.md`](../../examples/README.md).
- **Context manager cleanup:** exiting the `with` block drains queued ops, saves the final checkpoint (`trainer.last_checkpoint`), and releases the GPU; exiting on an exception aborts pending ops.

### Custom losses (`grad-sdk[torch]`)

Subclass `losses.CustomLoss` to compute any differentiable PyTorch loss over per-token log-probs locally — no user code runs on GPU workers:

```python
import grad
from grad import Grad, losses, optim

class MeanLogprob(losses.CustomLoss):
    """Maximize each datum's mean log-prob over its trained tokens."""

    def compute(self, data, out):
        return -sum(grad.masked_mean(lp, out.mask(i)) for i, lp in enumerate(out.logprobs)) / len(out)

client = Grad()
with client.trainers.create(model="qwen/qwen3-8b", max_cost_usd=20) as trainer:
    fb = trainer.forward_backward(batch, loss=MeanLogprob())
    trainer.optim_step(optim.AdamW(lr=5e-4))
    print(fb.result().loss)
```

## Routing with a published router

A router trained with `RouterRecipe` and published on Gradiated Cloud tells you which model to call; you call it with your own client, keys and billing:

```python
router = client.router("acme/support-router", fallback="openai/gpt-5.5")  # no network call
pick = router.select(messages)                 # 300 ms default timeout
resp = openai.chat.completions.create(model=pick.model, messages=messages)
```

`select(messages, candidates=None, timeout=None, strict=False)` returns `RouterSelection(model, confidence, probabilities, decision_id, router_version, fallback)`. `candidates` restricts one call to some of the trained candidates (for example while a provider is down). Without `candidates`, the trained candidates come from the router's metadata, which loads in the background under its own 5-second budget, never inside `select`'s timeout. It is refreshed every 5 minutes while the cached copy keeps serving, and re-read after the router rejects a request. Until the first load finishes, `select` falls back. Requests then name the exact version whose candidates are offered (`org/name/<version>`). **Pass `candidates` to the handle for a single round trip per call and no metadata reads.** It never raises on a router failure (timeout, busy, unknown candidate, a server that isn't Cloud): it returns the fallback with `fallback` set and logs a warning, unless you ask for strict mode. Probabilities are each candidate's calibrated success probability, independent of each other (not a distribution). To join decisions to the traces your observability tool records, put the decision ID and router version in your LLM call's metadata; it's optional. Routers are served on Gradiated Cloud only; self-hosted, load the bundle with `RouterPolicy` and the reference loader in [docs/ARTIFACT_FORMATS.md](https://github.com/Gradiated/grad/blob/main/docs/ARTIFACT_FORMATS.md#router_bundle).

## Configuration

Configuration resolves in the same order across all SDKs and the CLI:

1. Explicit arguments: `Grad(api_key=..., base_url=...)`
2. Selected profile: `Grad(profile=...)` or `GRADIATED_PROFILE`
3. Environment variables: `GRADIATED_API_KEY` and `GRADIATED_BASE_URL`
4. `default` profile in `$XDG_CONFIG_HOME/gradiated/config.json` (saved by `grad login` via OAuth 2.1 or API key)
5. `https://api.gradiated.com`

A saved profile credential is only sent to its own base URL. Missing credentials for a non-loopback server raise `GradConfigError` before sending any request (pass `api_key=""` for an unauthenticated dev server). Optional client settings: `timeout=` (default 60 s per attempt) and `max_retries=` (default 2).

## Errors

All exceptions inherit from `grad.GradError`. HTTP errors subclass `grad.GradAPIError` and expose `status`, `code`, `detail`, and `request_id`:

| Exception | When |
| --- | --- |
| `AuthenticationError` / `PermissionDeniedError` | 401 / 403 |
| `NotFoundError` / `ConflictError` | 404 / 409 (`used_by` for `integration_in_use`) |
| `ValidationError` | 422 (includes per-field `errors`; `integrations` for `integration_ambiguous`) |
| `RateLimitError` / `QueueLimitError` | 429 (`QueueLimitError` fails immediately without retry) |
| `FeatureUnavailableError` / `InferenceUnavailableError` | 501 (or unavailable inference endpoint) |
| `ServerError` | 5xx |
| `APIConnectionError` / `APITimeoutError` | Network or timeout failure |
| `RunFailedError` / `EvalFailedError` / `ImportFailedError` / `ArtifactImportFailedError` / `WaitTimeoutError` | Terminal failure or timeout during `.wait()` |
| `TrainerOpError` | Trainer op failed on the worker (e.g. `trainer_lost`, `op_failed`) |
| `PaginationLoopError` | Server repeated a pagination cursor |
