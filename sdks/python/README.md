# grad-sdk (Python)

The Python SDK for the Gradiated training platform: push datasets, preview and launch managed
fine-tuning runs, evaluate models, download PEFT adapters, and upload or import weights trained elsewhere.

- Python 3.11+, one dependency (`httpx`; `grad-sdk[torch]` adds PyTorch for custom losses); a blocking `Grad` client (from asyncio, call it via `asyncio.to_thread`).
- Typed objects with a `.raw` escape hatch, `py.typed`, typed errors, retries with backoff.
- Works against a self-hosted `grad-server`, and Gradiated Cloud once it opens.

```bash
pip install grad-sdk
grad local up --dev-models        # a server on this machine with tiny CPU test models (brew install gradiated/tap/grad)
export GRADIATED_PROFILE=local    # or GRADIATED_BASE_URL + GRADIATED_API_KEY for your own server
```

## Quickstart

```python
from grad import Grad
from grad.recipes import SFTRecipe

client = Grad()  # GRADIATED_PROFILE, else GRADIATED_API_KEY and GRADIATED_BASE_URL, else `grad login`
dataset = client.datasets.push("sql-quickstart", [
    {"messages": [{"role": "user", "content": "Count active users."}, {"role": "assistant", "content": "SELECT count(*) FROM users WHERE active;"}]},
    {"messages": [{"role": "user", "content": "Revenue by plan."}, {"role": "assistant", "content": "SELECT plan, sum(amount_usd) FROM invoices GROUP BY plan;"}]},
])
recipe = SFTRecipe(model="test/tiny-qwen3")  # a dev model; on a GPU server e.g. "qwen/qwen3-8b"
print(client.runs.plan(dataset=dataset, name="sql-helper", recipe=recipe))  # $0 preview: defaults, warnings, cost
run = client.runs.create(dataset=dataset, name="sql-helper", recipe=recipe, max_cost_usd=5).wait()
print(run.status, run.artifact)  # completed sql-helper@2026-11-28-1
run.artifact.download("./sql-helper-bundle.grad.tar.gz", format="bundle")
```

This runs in about 10 seconds on `grad local up --dev-models` (the test suite runs this block
verbatim against a real server: `tests/test_live.py`, `test_readme_snippets_run`). `test/tiny-qwen3`
has random weights, so its adapter is for trying the workflow; the same code on a GPU server with a
real base model trains a real adapter.

`run.artifact.download("./sql-helper")` (the default `format="peft"`) extracts a verified PEFT
directory (`adapter_config.json` + `adapter_model.safetensors`) that `vllm serve <base>
--enable-lora --max-lora-rank 32 --lora-modules sql-helper=./sql-helper` loads directly.

Weights trained elsewhere become artifacts too: `client.artifacts.upload("./my-lora",
base="qwen/qwen3-8b").wait()` uploads a directory (tarred first in `TMPDIR`, so it needs that much free disk there) or a `.tar.gz`, and
`client.artifacts.from_hf("hf://acme/support-lora@main", base="qwen/qwen3-8b").wait()` imports a
Hugging Face repo at a pinned commit. An import worker checks the files against the artifact
format spec and the base model; a failure raises `grad.ArtifactImportFailedError` (`code`
`invalid_artifact`, `status` 422) naming the file. The result is a normal `Artifact` (with
`provenance.source` `upload` or `import`) that you can download, evaluate or pass as `model=`.
`artifact.delete()` deletes one (a `ConflictError` while a published Cloud model version pins it).

## Following a run

`run.wait()` blocks until the run ends. In a terminal it draws one live line on stderr (phase,
step/total, loss, ETA, cost against `max_cost_usd`; "Waiting for a GPU (0 workers online) — 2m 10s"
while queued), with interruptions and warnings printed above it as they happen:

```text
⚠ attempt 1 interrupted at step 120: the GPU was reclaimed; resuming from step 120 on a new worker
Training  attempt 2  180/400 [█████       ] 45%  loss 0.412  ETA 3m 20s  $0.42/$5.00
```

In Jupyter it is a small display updated in place, with a loss sparkline. It is silent when
nothing is watching (not a TTY, `CI`, `TERM=dumb`); `wait(progress=False)` or `GRAD_NO_PROGRESS=1`
turns it off, `progress=True` forces it.

Every lifecycle event is typed. Iterate them (a plain sync iterator; reconnects with
`Last-Event-ID` are invisible), or pass a callback:

```python
import grad

for ev in run.events(follow=True):            # stops after the CompletedEvent
    if isinstance(ev, grad.PhaseEvent):
        print(ev.phase, ev.workers_online, ev.gpu)
    elif isinstance(ev, grad.MetricEvent):
        print(ev.step, ev.metric.loss)
    elif isinstance(ev, grad.AttemptEvent):     # started | interrupted | gave_up
        print(ev.message)

run.wait(on_event=lambda ev: print(ev.type, ev.seq), progress=False)
```

Events are `PhaseEvent`, `MetricEvent`, `CheckpointEvent`, `AttemptEvent`, `WarningEvent`,
`LogEvent` and `CompletedEvent` (the final `run`), each with `type`, `run_id`, `seq`, `attempt` and
`timestamp`. `run.events()` without `follow` returns the events stored so far. The run itself
carries `phase`, `phase_since`, `last_interruption`, and `workers_online`/`autoscaling` while queued.

## Configuration

Every SDK and the CLI resolve configuration the same way (highest first):

1. explicit arguments: `Grad(api_key=..., base_url=...)`;
2. the selected profile: `Grad(profile=...)` or `GRADIATED_PROFILE` (e.g. `local` after `grad local up`);
3. `GRADIATED_API_KEY` / `GRADIATED_BASE_URL`;
4. the `default` profile in `$XDG_CONFIG_HOME/gradiated/config.json` (written by `grad login`);
5. `https://api.gradiated.com`.

A key saved in a profile is only sent to that profile's base URL, and a selected profile that
doesn't exist is an error. Without a key for a non-loopback server, `Grad()` raises
`GradConfigError` before sending anything (`api_key=""` talks to a server without
authentication). A trailing `/v1` on the base URL is dropped with a warning. Also: `timeout=`
(per request), `max_retries=` (default 2).

## Errors

Every error subclasses `grad.GradError`. HTTP errors are `grad.GradAPIError` subclasses carrying
`status`, `code`, `detail`, `request_id`, the method and URL: `AuthenticationError` (401),
`PermissionDeniedError` (403), `NotFoundError` (404), `ConflictError` (409), `ValidationError`
(422, with field `errors`), `RateLimitError` (429; its subclass `QueueLimitError` is the
workspace's queued-jobs cap, raised at once and never retried), `InferenceUnavailableError` and
`FeatureUnavailableError` (501), `ServerError` (5xx). Network failures raise
`APIConnectionError` / `APITimeoutError`; `wait()` raises `RunFailedError` (code `run_failed`,
`run_cancelled`, `run_stopped_budget` or, on Gradiated Cloud, `run_stopped_balance`: anything but `completed`), `EvalFailedError`,
`ImportFailedError`, `ArtifactImportFailedError` or `WaitTimeoutError`; a list endpoint that repeats its cursor raises
`PaginationLoopError` instead of looping. Features documented for later waves raise
`NotAvailableInV0Error` with an alternative.

## Continued training and idempotent calls

```python
from grad import Grad
from grad.recipes import DPORecipe, SFTRecipe

client = Grad()
sft = client.runs.create(dataset="sql-sft", name="sql-helper", recipe=SFTRecipe()).wait()
dpo = client.runs.create(dataset="sql-prefs", name="sql-helper", recipe=DPORecipe(model=sft.artifact),
                         idempotency_key="sql-helper-dpo-1").wait()
```

`runs.create`, `evals.create` and the artifact uploads and imports send a fresh `Idempotency-Key` per call (reused by
its retries); pass `idempotency_key=` to make a retry from another process return the first call's
result instead of starting a second run.

## Custom training loops (Trainer)

A trainer is a LoRA on one GPU worker that you drive op by op ([docs/TRAINER_API.md](../../docs/TRAINER_API.md)).
Every op returns a `Future` at once and the ops run in the order you send them, so queue the next op
before you read a result:

```python
from grad import Datum, Grad, Record, losses, optim

client = Grad()
batch = [Record(messages=[{"role": "user", "content": "Count users."}, {"role": "assistant", "content": "SELECT count(*) FROM users;"}])]
with client.trainers.create(model="qwen/qwen3-8b", max_cost_usd=20) as trainer:
    fb = trainer.forward_backward(batch, loss=losses.CrossEntropy())  # queued
    trainer.optim_step(optim.AdamW(lr=5e-4))                          # queued right behind it
    print(fb.result().loss)                                           # one long-poll
    out = trainer.sample([batch[0].messages[:1]], max_tokens=64).result()
    prompt = out.results[0]
    trainer.forward_backward([Datum.from_sample(prompt, prompt.samples[0])])  # train on what it sampled
    checkpoint = trainer.save_state().result().checkpoint                    # resume with client.trainers.resume(...)
    artifact = trainer.export("sql-lora").result().artifact
```

- Data: `Record(messages=...)` or `{"messages": ..., "train_on": ..., "thinking": ...}` (rendered on the
  worker with the base's template; `trainer.render(...)` shows the tokens and weights), or token datums
  `Datum(tokens=, weights=, coefficients=)` taking lists, numpy or torch arrays. Results decode
  per-token arrays to numpy arrays when numpy is installed, else to lists.
- Losses: `losses.CrossEntropy(scale=)` (default scale `1/sum(weights)` of the call) and
  `losses.Linear(scale=)` (reads `coefficients`). `optim.AdamW` maps `betas`, `eps`, `weight_decay` and
  `grad_clip` (the global norm clip); a trainer needs a number for `lr`.
- Errors raise at `.result()`: a failed op as `TrainerOpError` (its `code`, such as `trainer_lost` with
  the `checkpoint_id` to resume from), a refused op as the API error (`budget_exceeded`, `datum_too_long`).
  Both are `grad.GradError`s with a `code`.
- Gradient accumulation: `CrossEntropy()` is the mean of each call. For the exact mean over several calls,
  render the chats once (`trainer.render(batch).result().data`) and pass
  `losses.CrossEntropy(scale=1 / total_weight)` to each call.
- Dataset records (`dataset.records()`) train as their chats; `sample` takes one prompt (a token array or
  a chat) or a list of them.
- Leaving the `with` block closes the trainer after the ops already sent and waits for its final
  checkpoint (`trainer.last_checkpoint`); an exception closes it with `abort=True`.

**Custom losses** (`pip install 'grad-sdk[torch]'`): subclass `losses.CustomLoss` and return a scalar
torch tensor from the per-token log-probs. The SDK runs `forward`, calls `compute()` locally with
autograd and sends `forward_backward` with a linear loss whose coefficients are your loss's gradient
(exact for any loss of the datum tokens' log-probs). It blocks until the `forward` result is back.

```python
import grad
from grad import Grad, losses, optim

class MeanLogprob(losses.CustomLoss):
    """Maximize each datum's mean log-prob over its trained tokens."""

    def compute(self, data, out):
        return -sum(grad.masked_mean(lp, out.mask(i)) for i, lp in enumerate(out.logprobs)) / len(out)

client = Grad()
with client.trainers.create(model="qwen/qwen3-8b", max_cost_usd=20) as trainer:
    fb = trainer.forward_backward(batch, loss=MeanLogprob())  # forward, compute() here, forward_backward
    trainer.optim_step(optim.AdamW(lr=5e-4))
    print(fb.result().loss)                                    # the custom loss's value
```

## Development

```bash
PYTHONPATH=sdks/python python3 -m unittest discover -s sdks/python/tests
```

Unit tests use a scripted fake `httpx` transport and the shared wire fixtures in `tests/fixtures/wire`.
`test_live.py` runs these snippets against `tests/harness/stack.ts`; it skips unless
`server/api/node_modules` exists (`pnpm -C server/api install --frozen-lockfile`), and the
torch-worker tests (continued training, artifact uploads, `test_live_trainers.py`) also need `GRAD_TRAINER_PYTHON` (a Python with torch, transformers and peft). The
transport in `grad/_generated/client.py` is generated from `spec/openapi.yaml` by
`node scripts/generate-sdks.mjs`.
