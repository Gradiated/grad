# `grad-sdk` (Python)

Python SDK for `grad`: push datasets, plan and launch managed fine-tuning runs, stream lifecycle events, evaluate models, manage verified artifacts, and drive interactive GPU trainers and RL environments.

- **Python 3.11+** with one required dependency (`httpx`).
- **Optional extras:** `grad-sdk[torch]` (PyTorch `CustomLoss`), `grad-sdk[inspect]` (`inspect-ai` model provider), `grad-sdk[verifiers]` (`verifiers` v1 environment adapter).
- Blocking `Grad` client (call via `asyncio.to_thread` from async code, or `await fut` directly on trainer futures). Fully typed (`py.typed`) with a `.raw` escape hatch on every model.

```bash
pip install grad-sdk
```

## Train on this machine

Put the Grad CLI on your `PATH`. Grad downloads uv, Python, and the training
packages on first use if needed. Direct training needs no server, profile or
Grad API key. Try the tiny test model to check the workflow on a CPU.

```python
from grad import Record, local
from grad.recipes import SFTRecipe

rows = [
    Record(prompt="What is two plus two?", completion="Four."),
    Record(prompt="What is three plus three?", completion="Six."),
]
recipe = SFTRecipe(model="test/tiny-qwen3")
plan = local.plan(rows, name="arithmetic", recipe=recipe, device="cpu")
print(plan.device.name, plan.estimated_steps, plan.warnings)

run = local.train(rows, name="arithmetic", recipe=recipe, device="cpu", export="peft_dir")
print(run.artifact, run.sha256, run.export)
```

For real training, choose a trainable model or use `SFTRecipe()` for the default.
Omit `device` for automatic selection, or choose a device such as `"mps"`,
`"cuda:0"` or `"rocm:0"`. On CUDA, pass `qlora=True` to both calls to train an
SFT adapter against a frozen NF4 base. The duration and price estimates refer to
Cloud. Local runs incur no Grad charges.

Both functions accept a local dataset path, an `hf://` URI or an iterable of records.
Iterables are consumed once per call and written to a private temporary directory.
Local training runs synchronously and saves artifacts and metrics under
`.grad/runs/` in the current directory. If interrupted after a checkpoint, repeat
the call with the original inputs and `resume=".grad/runs/run_..."` using the
directory printed by the CLI. The resumed run writes to a new directory.

## Managed runs

Sign in once with `grad login` for Cloud. For a local server, run the following commands instead.

```bash
grad --profile local ui --no-open
export GRADIATED_PROFILE=local
```

```python
from grad import Grad
from grad.recipes import SFTRecipe

client = Grad()  # resolves api_key=, GRADIATED_PROFILE, GRADIATED_API_KEY, or a saved profile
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

## Workspace projects

Use `grad projects link reasoning` once in your repository and launch with `grad run train.py`. The CLI reads `grad.toml` and passes `GRAD_PROJECT` to the script. Existing `Grad()` clients pick it up automatically.

When using Python directly, set `GRAD_PROJECT` or pass the name explicitly. The explicit slug takes precedence. Use 1–200 lowercase ASCII letters and digits with single hyphens between words. The SDK itself does not search the filesystem. Plans, runs and trainers carry the same selection, including during rolling upgrades. By default an environment selection needs no separate project lookup. Only for a server known to predate projects, set `GRAD_ALLOW_LEGACY_PROJECTS=1` to warn and omit an implicit selection if project lookup returns 404 or 501. An explicit `Grad(project=...)` or `grad run --project` requires project support.

```python
from grad import Grad

client = Grad(project="reasoning")
```

Grad assigns the project when it creates the run or trainer. Local, self-hosted and Cloud servers select the only project automatically. With several projects, specify one by name. An unknown name stops submission. Use `grad projects move <id> reasoning` to regroup an existing run. Previously created artifacts keep their source project.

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

### Compose a training loop

[grad.training](grad/training.py) works with an open trainer and ordinary Python functions. For example, change the examples a task produces without changing how Grad batches them or updates the model.

```python
from grad.training import supervise

def examples(task):
    yield task.prompt, task.expected_output

def train(trainer, tasks, *, steps=4):
    supervise(trainer, tasks, steps, examples)
```

For more control, call `rollouts` and `update` inside your own loop. Subclass `grad.Environment` for stateful interactions or `grad.losses.CustomLoss` for a new differentiable loss. [Paper forks](https://github.com/Gradiated/OpenFrontier/tree/main/papers) import these helpers from `grad.training`. Replace any helper with a local function.

### Custom losses (`grad-sdk[torch]`)

Subclass `losses.CustomLoss` to compute any differentiable PyTorch loss over per-token log-probs locally - no user code runs on GPU workers:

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

## Use your model in production

Deploy a trained decision model or router on Gradiated Cloud, then call it with a handle typed by your own types ([docs/production/python.md](https://github.com/Gradiated/grad/blob/main/docs/production/python.md)):

```python
dep = client.deploy(run, model="support-triage")              # waits for serving, promotes; dep.status == "serving"

class Triage(BaseModel):                                       # pydantic: each field is a question
    escalate: bool = Field(description="Does this ticket need a human right now?")
    category: Literal["billing", "technical", "account"] = Field(description="Which team should handle it?")

r = client.decision("support-triage", schema=Triage).decide(ticket)
r.escalate, r.category, r.answers.category.confidence, r.id    # raises typed errors; default= opts into a fallback

router = client.router("support-router", candidates=Literal["openai/gpt-5-mini", "openai/gpt-5.5"])
pick = router.select(messages)                                 # fails open to the fallback; 3 s default timeout
```

`decide` sends the deployed version's trained wording and checks your schema against its contract first (`grad.ContractMismatch`); `grad.check(Triage, "support-triage")` and `grad check` do the same in CI. Deployed models are served on Gradiated Cloud only; self-hosted, load the bundle with the reference loaders in [docs/ARTIFACT_FORMATS.md](https://github.com/Gradiated/grad/blob/main/docs/ARTIFACT_FORMATS.md).

## Configuration

Configuration resolves in the same order across all SDKs and the CLI:

1. Explicit arguments: `Grad(api_key=..., base_url=...)`
2. Selected profile: `Grad(profile=...)` or `GRADIATED_PROFILE`
3. Environment variables: `GRADIATED_API_KEY` and `GRADIATED_BASE_URL`
4. `default` profile in `$XDG_CONFIG_HOME/gradiated/config.json`
5. `https://api.gradiated.com`

Run `grad login` once and keep `grad` on your PATH. `Grad()` uses your selected CLI profile for training and evaluation. The SDK caches short-lived grants in memory. The CLI renews the login automatically. Set `GRADIATED_PROFILE` to choose another profile before starting the script.

A CLI login gives the SDK read and write access to datasets, runs and artifacts. To list data sources, use an API key with `sources:read`.

Explicit API keys, environment keys and saved profile keys take precedence over login. Use `GRADIATED_API_KEY` for CI. A saved credential stays bound to its server. Local stacks still work without a Cloud login. If a local profile selects a CLI login, keep `grad` on PATH or choose a profile without a saved login. Pass `api_key=""` for an unauthenticated server.

The HTTP options are `timeout=` (default 60 seconds per connect or read) and `max_retries=` (default 2). The SDK renews grants in the background during their last 30 seconds. Requests can keep using the current grant until five seconds before expiry. Without a usable grant, ordinary requests wait for CLI login. Deployed models, version discovery and router selection require a workspace API key. Set `GRADIATED_API_KEY` before creating the client. A training login alone cannot authorize inference. Use the matching Grad CLI for login. Python confirms each launch before the CLI can refresh your login. If process creation stalls for 70 seconds, another request can retry. The original caller can remain blocked in the operating system, but its late helper cannot refresh the login.

The Grad CLI shipped in v0.14.0 and earlier cannot provide SDK login credentials. Check `grad --version` and upgrade the CLI on your PATH alongside the SDK. For development builds, use the same revision for both.

Install `grad` in a trusted directory listed on PATH by absolute path. The SDK skips the working directory, its subdirectories and links into that tree. When you run from your home directory or a local filesystem root, subdirectories are allowed unless that directory contains `.git` or `grad.toml`. On Windows the target must be an `.exe` file.

A confirmed helper has 65 seconds to finish. Other callers can wait up to 70 seconds for startup. Once the CLI confirms, they can wait up to 65 seconds for the exchange plus five seconds for the SDK to finish cleanup and share the result. When an ordinary request runs the CLI inline, Ctrl-C or Python `SystemExit` gives it the rest of its timeout to save the login. Allow for this delay when setting a service shutdown timeout. A third Ctrl-C, another interrupt during exit, or a `SystemExit` during that save forces a stop. If that interrupts a save you may need to run `grad login` again.

If a local I/O operation fails or the CLI reports a temporary outage during renewal, the SDK can reuse an existing grant until five seconds before expiry. While the grant remains usable, the SDK waits five seconds before trying another background renewal. A 401 or an explicit CLI refusal stops reuse immediately.

If the client has only a training login, `router.select()` raises `RouterError` with code `api_key_required` even when you provide a fallback. Set `GRADIATED_API_KEY` before creating the client.

When the router has no known fallback, its first `select()` can spend up to five seconds loading metadata before the selection timer starts. Pass `fallback=` to skip that initial wait.

`client.imports.wait(id, timeout=seconds)` shares one deadline across status requests, dataset readiness checks, retries and polling delays. A zero or negative timeout now raises `WaitTimeoutError` without making a request. Use `client.imports.get(id)` for a single status check. On timeout, `error.resource` holds the last known import job, or `None` if no status arrived.

Run, eval, dataset readiness, dataset export and artifact import waits allow one final status check when a scheduled polling sleep reaches the deadline. This check can take up to one extra second, capped by the client HTTP timeout. It cannot retry, start scoring or submit scores. A nonpositive timeout skips status polling. A completed artifact import still needs a separate artifact read within the original budget. If that times out, check the last import status on `error.resource` and fetch the artifact separately with `client.artifacts.get(artifact_id)`.

When `evals.wait()` scores outputs locally, a score batch must acquire a request slot before the wait deadline. Once admitted, the batch gets its normal HTTP timeout. Any retry or later batch must meet the original deadline.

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

### Tasks and attempts

```python
import grad

tasks = grad.load_tasks("datasets/math-reasoning/train.jsonl")
env = grad.Environment(tasks=tasks, max_turns=1, rubric=grad.Rubric([
    grad.Scorer("exact", fn=lambda t: float(t.text.strip() == t.expected_output))
]))
groups = env.rollout_groups(policy, env.tasks, group_size=8)
```

Supply a policy such as an open trainer. A row can be as small as
`{"prompt":"2+2?","answer":"4"}`. Only the prompt or messages become input turns.
Use `seed` for starting conditions, for example a fixture ID and a pinned Git
commit or database snapshot. The loader leaves these references inert. An
environment's trusted `setup(task, rollout_id)` restores the public fixture into
a fresh handle per attempt. Copy files or create a separate database per attempt.
Use copyable task data. Open connections and other live resources in `setup`.
Custom fixture descriptors can implement Python's `__deepcopy__` to produce
independent state for each attempt.
A task that cannot be copied produces a failed attempt and leaves other tasks running.
A copied path still points to the same file. Never reuse a writable checkout,
database, host bind or named volume between attempts.

When you pass local tasks to a benchmark, Grad uploads them as JSON. Paths,
dates, times, UUIDs and finite decimals become strings. Convert custom objects
explicitly and sort sets into lists. The SDK rejects unsupported values and
keys that collide in JSON (such as `1` and `"1"`) before uploading any rows.

Keep grading data in `expected_output` and `metadata` (including extra columns).
Only return public state from setup. Tools and `step` operate on that handle
across turns. `evaluate(handle, trajectory)` has the reference and runs before
teardown on a completed attempt. Clean up partial allocations if setup raises.
The runner tears down returned handles on completion, failure, cancellation
and timeout, including late synchronous setup returns. Python cannot force a
hung thread to finish or guarantee cleanup after process death.

For a self-contained Harbor package use the same rollout call with
`env = grad.HarborEnvironment.from_source("path/to/task-or-suite")`.
Pass a directory to discover editable tasks, even if it contains a manifest.
To enforce a local export, install `harbor==0.30.0` and pass the file itself
(`grad.load_harbor("path/to/dataset.toml")`). Grad checks manifest
order, names and digests against sibling directories or `tasks/<short-name>`.
Fetch registry tasks first. Pass no separate training rows. Grad holds back
`tests/` until grading and reserves `solution/` for the oracle.

Run only trusted Python, images and task packages. The prompt boundary does
not sandbox Python, shell tools, persistent background processes or the code
under test. Keep datasets, credentials, tests and solutions outside agent
mounts and image build contexts. For hostile agents use a separate verifier
sandbox with a restricted output handoff. In-container Harbor tests assume
the agent has stopped and the container is trusted during grading.

### Reuse an evaluation

A dataset holds records. An environment defines what an agent can do and how to score a trajectory. A benchmark fixes a set of evaluation choices. Each call to `run` starts a separate eval against those choices.

~~~python
from dataclasses import replace
import grad

math = grad.Benchmark("math", dataset="math500", dataset_version=1)
short = replace(math, max_tokens=256)
with grad.Grad() as client:
    result = short.run(client, ["qwen/qwen3.5-2b"], limit=8).wait()
~~~

For an agent, supply `env` and a list of held-out `tasks` instead of `dataset`. Pass `solver` to construct a policy for each model, or pass ready policies to `run`. Keep the process running through `wait()` for local scoring.

Local task selections are uploaded to your workspace as a separate dataset per
evaluation, including references and metadata. The eval pins the version returned
by the upload. Reuse an `idempotency_key` for an identical request on the same
SDK version. To share a fixed test set across evaluations, pass a named dataset
and version.

The Grad 0.8 Python SDK pins `thinking="auto"` and `preserve_thinking=False`
by default. Resume reuses the saved turn limit and reasoning settings.
If you pass `max_turns` again, it must match the saved limit. To change
these settings, start a new eval.
Raw clients must confirm both fields on each output for a pinned eval.

In pinned evals, `policies.OpenAI` uses the endpoint’s thinking mode (`"auto"`). It forwards
`reasoning_content` for the current user request, including intermediate tool
calls, and leaves inline text in `content` untouched. An OpenAI-compatible
endpoint can discard earlier reasoning when rendering the chat. This policy
rejects forced thinking modes on every evaluation, including legacy resumes.
Pinned evaluations also reject `preserve_thinking=True` before sampling.
Use a trainer snapshot or a custom policy that implements
those settings if your comparison depends on them.

**Upgrading from 0.7** — The new fields change the create request. Replaying a
pre-upgrade idempotency key with `create` can return a conflict. Resume by ID
instead, passing the original settings if you supplied them.

```python
client.evals.resume(eval_id, env=env, models=models).wait()
```

**Baseline compatibility** — Older evaluations with only missing or `null`
settings can pair only with other unpinned evaluations. One valid setting
pins both when the other is absent or `null`, using the default for that
counterpart. A malformed setting lets an older evaluation finish without
confirmations but disqualifies it as a baseline. If you see
`baseline_mismatch`, rerun the baseline with a fresh idempotency key and
the same settings as the candidate.

Unverified evaluations omit both confirmations on every upload. If an
evaluation already has outputs and its settings cannot be verified,
`wait()` on a replayed creation stops before sampling. Resume by ID with
the original options. If a proxy hides the entire `env` field, the SDK
checks again when `wait()` refreshes the evaluation. If neither response
includes the environment, you can still read completed results. To sample
missing cells, restore the complete response and resume by ID so the SDK
can recover the saved settings, including reasoning effort. After a failed
`wait()`, use `resume` with the original models to acquire fresh snapshots.

With `policies.OpenAI`, omitting
`preserve_thinking` on a visible unpinned eval forwards all prior reasoning as in 0.7.
Passing `True` does the same. Explicit `False` removes reasoning from earlier
user turns.

**Finishing a preview eval with saved `preserve_thinking=True`** — Verify that
the original endpoint retained reasoning across turns. Use the same resume
call above with an endpoint adapter in `models` that uses the original model,
label and settings. An `OpenAI` subclass can override
`validate_eval_settings(*, thinking, preserve_thinking, pinned)`
to check the settings its endpoint implements and use `extra_body` or `turn`
to send any required options. Grad reuses the saved settings and runs only
missing cells. If you cannot confirm how the endpoint handled earlier samples,
start a fresh eval with endpoint defaults.

**Updating a preview adapter** — If your override took only `thinking` and
`preserve_thinking`, add the `pinned` keyword argument before upgrading.
For unpinned resumes, `pinned=False` and either omitted option arrives as
`None`. Handle those values according to your endpoint’s original behavior.
If the adapter requires explicit options, pass the original values to
`resume`. For pinned evaluations the hook gets a mode and a boolean.

## Running an editable example

Install Git, uv and the Grad CLI. Run `grad papers list` to browse the public catalog.
The CLI reads the Git tree and caches the names for five minutes. Pass `--source DIR`
to read the latest commit in a local OpenFrontier clone instead.

```sh
grad fork openfrontier/dr-grpo
cd dr-grpo
grad run train.py --check
grad run ablation.py --plan
```

`grad run` launches a trusted Python file. Everything after its path goes to the script,
including `--check` and `--plan`. These OpenFrontier scripts use synthetic responses
for the check and bind Python arguments for the plan. Both execute local code.
Review scripts and dependencies before running them. An ordinary script without
these safeguards can start paid work even if you pass it a flag called `--plan`.

Grad uses uv for inline script dependencies, a project or a requirements file.
Otherwise it prefers a nearby virtual environment, then the active one. If neither
exists, a standalone `uv.toml` selects uv. Without one Grad uses system Python.
Set `GRAD_PYTHON` to use a specific interpreter with dependencies already installed.
From an activated environment, `python train.py --check` works too.

Use `grad datasets pull openfrontier/preferences`, `grad envs pull openfrontier/math-reasoning`
or `grad benchmarks pull openfrontier/math500` independently. Inspect `benchmark.py` and
its grader before running it. For old preview forks, start with a fresh fork and
copy your edits to the Python functions and training rows. Use Git to track changes.
`grad runs` manages existing runs. `grad train` and `grad eval` keep their managed workflows.
