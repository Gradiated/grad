# Environments, RL Loops, and Agent Evals

An **environment** runs your multi-turn task, tools, and verifiers **locally on your own machine or in your CI** (`Environment` classes / `mode="env"`, where only model turns and finished eval outputs cross the wire) - including containerized Harbor and sandbox benchmarks backed by local Docker (`DockerProvider`) and shared via the versioned environments registry ([Harbor environments & registry](#harbor-environments--registry)).

- **RL training loops:** roll out against a live [`Trainer`](TRAINER_API.md) or frozen `trainer.snapshot()`, compute group advantages, and update with `losses.PPO` (recommended default for async/stale rollouts), `losses.StableReinforce`, `losses.ImportanceSampling`, `losses.CISPO`, or `losses.DRO`.
- **Agent evals (`mode="env"`):** roll out one or more policies against the same environment, post trajectories to `grad-server`, score any server-side `Judge` items, and gate pull requests in CI with 95% confidence intervals and exit codes.
- **5-minute local BYO evals & GEPA prompt optimization:** keep your existing agent harness and local secrets on your machine with `RolloutProxy` / `createRolloutProxy` / `grad proxy`, proxy-optional `start_rollout`, `run_byo_eval`, and `optimize_prompt` - see [docs/BYO_EVALS.md](BYO_EVALS.md).

The `Environment` classes, rollout runner, advantage estimators, and `grad eval --env` runner are **Python-only** because your tool and environment code executes in-process. TypeScript, Go, and Rust provide full wire parity for RL losses, snapshots, `continue` prompts, `ops/wait`, and env-eval endpoints (see [TRAINER_API.md](TRAINER_API.md)).

## Defining an environment

### Tool-calling agents (`environments.Tools`)

Wrap regular or `async def` Python functions in `environments.Tools`:

```python
import grad
from grad import Rubric, Scorer, Trajectory, environments

def calculator(expression: str) -> str:
    """Evaluate a safe arithmetic expression."""
    ...

def correct(traj: Trajectory) -> float:
    return 1.0 if traj.text.strip().endswith(str(traj.expected_output)) else 0.0

env = environments.Tools(
    [calculator],
    rubric=Rubric([Scorer("correct", fn=correct)]),
    max_turns=4,
    version="1",  # bump when tools or grading change so old baselines aren't mixed
)
```

- Function type annotations and docstrings automatically become OpenAI tool JSON schemas.
- **Per-rollout state:** pass `setup=lambda task: ...` and `teardown=lambda state: ...`. Any tool parameter named `state` receives that rollout's handle and is hidden from the model's tool schema.
- **Tool error recovery:** exceptions raised inside a tool function are returned to the model as tool error messages so it can retry.
- **Fast dependency checks:** pass `requirements=["sympy>=1.12"]` to fail before rollouts begin if a package is missing.

### MCP tool servers (`MCP.stdio` and `MCP.http`)

Mount Model Context Protocol (MCP) servers directly in `ToolsEnvironment` with zero extra dependencies:

```python
from grad import MCP, Rubric, Scorer, ToolsEnvironment

with (
    MCP.stdio("python", ["fs_server.py"], prefix="fs_", deny=["delete_all"]) as fs_mcp,
    MCP.http("https://tools.internal/mcp", headers={"Authorization": "Bearer ..."}, prefix="kb_") as kb_mcp,
):
    env = ToolsEnvironment(
        [my_local_tool],
        mcp=[fs_mcp, kb_mcp],
        rubric=Rubric([Scorer("ok", fn=grade)]),
        max_turns=8,
    )
    groups = env.rollout_groups(trainer, tasks, group_size=8)
```

- **Transports:** `MCP.stdio(command, args=(), *, env=None, cwd=None, timeout_s=30.0)` speaks newline-delimited JSON-RPC 2.0 over stdin/stdout (thread-safe, clean shutdown on exit). `MCP.http(url, *, headers=None, timeout_s=30.0)` speaks Streamable HTTP with `Mcp-Session-Id` negotiation and JSON/SSE responses.
- **Controls:** filter tools with `allow`, `deny`, and `prefix` (preventing name collisions), and bound tool output size with `max_output_chars` (default `16_000`). MCP errors are returned to the model as structured `{"error": ...}` messages so rollouts never crash.
- **Direct reuse:** `server.as_tools()` returns callable `MCPTool` objects usable in both `rollout_groups(...)` and `evals.create(env=...)`.

### Context compaction (`ContextCompactor`)

Keep long-horizon rollouts inside the model's context window automatically:

```python
from grad import ContextCompactor, ToolsEnvironment

compactor = ContextCompactor(
    max_context_tokens=8192,
    compact_at=0.8,
    keep_recent_turns=4,
    max_tool_output_chars=1000,
    strategy="truncate_tools",  # or "sliding_window" | "summarize"
)
env = ToolsEnvironment([search, read_file], compaction=compactor, rubric=rubric, max_turns=16)
```

- **Strategies:** `truncate_tools` (default; trims verbose older tool outputs while keeping system/user prompts and recent turns intact), `sliding_window` (collapses older middle turns while keeping assistant/tool-call pairs valid), and `summarize` (calls your `summarizer(older_messages)` with automatic fallback to `sliding_window`).
- **RL alignment:** whenever compaction triggers, the runner opens a clean new `TokenSegment` instead of an invalid `continue`, preserving exact `sampling_logprobs` for `Datum.from_trajectory` and `PPO`.

### Custom environments (`Environment[H]`)

Subclass `grad.Environment[H]` for browsers, shells, databases, or custom simulators:

```python
from grad import Action, Environment, Observation, StatefulScorer, Task, Trajectory

class TicketEnv(Environment[TicketStore]):
    max_turns = 6
    version = "1"

    def setup(self, task: Task, rollout_id: str) -> TicketStore:
        return TicketStore(task.metadata["seed_tickets"])

    def step(self, handle: TicketStore, action: Action) -> Observation:
        ...

    def evaluate(self, handle: TicketStore, trajectory: Trajectory) -> dict[str, float]:
        return self.rubric.score_local(trajectory, handle, skip_judges=True)

    def teardown(self, handle: TicketStore) -> None:
        handle.close()
```

- **Sync or async:** `setup`, `step`, `evaluate`, and `teardown` can each be regular functions or `async def`.
- **Stateful & group scorers:**
  - `StatefulScorer(name, fn=lambda traj, handle: ...)` scores against the live handle before `teardown`.
  - `GroupScorer(fn, name=None, weight=1.0)` scores a task's entire rollout group together (for consensus, diversity, or relative ranking). `fn` (sync or `async def`) accepts `(trajectories,)` or `(task, trajectories)` and returns one finite float per trajectory.
- **Step rewards:** `Observation(reward=...)` sums into `step_reward`. Include `"step_reward"` in your rubric to weight it, or omit the rubric to weight all scores equally.
- **Consistent scoring:** `grad.combine(rubric, scores)` matches `grad-server`'s weighted score combination identically across training and evals.

## Policies

Rollouts and agent evals accept any `Policy`:

| Policy | Execution | Token-aligned for RL? |
| --- | --- | --- |
| `trainer` (`grad.Trainer`) | Takes a snapshot, samples on the sample lane, releases it on finish | Yes |
| `trainer.snapshot()` (`grad.Snapshot`) | Samples against frozen snapshot weights | Yes |
| `policies.OpenAI(model, base_url=..., api_key=...)` | Any OpenAI-compatible `/chat/completions` server (vLLM, SGLang, Cloud gateway) | No (evals only) |

For pinned agent evaluations, `policies.OpenAI` uses the endpoint’s thinking mode
(`"auto"`). It forwards `reasoning_content` within the current user request so
the model can finish tool calls. The endpoint controls how it renders earlier
turns. For `preserve_thinking=True` or a forced thinking mode, use a trainer
snapshot or a custom policy that implements the requested behavior. Direct
rollouts pass options to the policy without validating an eval protocol.

## RL training loop

```python
import grad
from grad import Grad, Rubric, Scorer, Trajectory, advantages, environments, losses, optim

def correct(traj: Trajectory) -> float:
    return 1.0 if traj.text.strip().endswith(str(traj.expected_output)) else 0.0

env = environments.Tools([calculator], rubric=Rubric([Scorer("correct", fn=correct)]), max_turns=4)

client = Grad()
with client.trainers.create(model="qwen/qwen3-1.7b", max_cost_usd=25) as trainer:
    for step, batch in enumerate(tasks.batches(16)):
        groups = env.rollout_groups(
            trainer, batch, group_size=8, max_tokens=512, temperature=1.0, max_concurrency=64
        )
        data = grad.with_advantages(groups, advantages.GroupStd(), skip_zero_var=1e-6)
        fb = trainer.forward_backward(data, loss=losses.PPO(clip_low=0.2, clip_high=0.28))
        trainer.optim_step(optim.AdamW(lr=4e-5))
        print(step, grad.rollout_metrics(groups), fb.result().metrics["kl_sample_train"])
```

- **Streaming groups:** use `env.iter_rollout_groups(...)` to yield each task's group as soon as its rollouts complete.
- **Advantage estimators:** `advantages.GroupStd(min_std=1e-6)`, `advantages.GroupMean()`, `advantages.RLOO()`, or any `list[float] -> list[float]` callable.
- **KL-to-reference shaping:** pass `kl=grad.KL(trainer, coef=0.05, weights="initial", discount=0.0)` to `grad.with_advantages(...)`. It runs one `trainer.forward(...)` call on the same GPU (`"base"`, `"initial"`, `"snapshot:<seq>"`, or a `Snapshot`), applies a zero-centered per-token KL penalty, and records `kl_policy_ref` and `kl_policy_ref_v2` in `batch.metrics`.
- **Exact PPO denominators:** call `grad.recompute_logprobs(trainer, batch)` to recompute `sampling_logprobs` with the trainer's own forward kernel.
- **Async overlap:** create the trainer with `max_snapshots >= 2`, take `snap = trainer.snapshot()`, run `env.rollout_groups(snap, next_batch)` in a thread pool while training the current batch, and release `snap` when finished. `forward_backward` reports `staleness_mean` and `staleness_max`.
- **Local rewards only:** `rollout_groups` refuses rubrics with `Judge` items; keep `Judge` items for agent evals.

See [`examples/README.md`](../examples/README.md) for runnable RL recipes (`rl_math.py`, `rl_tools_calculator.py`, `rl_mcp_agent.py`, `proxy_coding_agent.py`).

## Rollout failure semantics

| Event | Behavior |
| --- | --- |
| Environment hang (`timeout_s`) | `timeout_s` counts only time inside `setup`/`step`/`evaluate` (never model wait time). Ends with `finish_reason="timeout"` (dropped from RL, scored `0` in evals, tracked in `timeout_rate`). Raises `EnvironmentHung` if abandoned threads exhaust all concurrency slots. |
| `setup` raises | Retried once (unbiased; no model call occurred), then `finish_reason="error"`. |
| `step` / `evaluate` raises | Not retried; `finish_reason="error"` (dropped from RL, scored `0` in evals). |
| Tool raises (`ToolsEnvironment`) | Returned to the model as a tool error message so it can recover. |
| Malformed tool call (`parsed=False`) | Passed to the environment as plain text and trained on; tracked in `parse_fail_rate`. |
| Fatal policy error (`budget_exceeded`, `trainer_lost`, auth) | Halts scheduling, tears down active handles, and raises once. |
| `SIGINT` / process crash | Cancels pending work, tears down live handles, and releases snapshots. Queued trainer samples expire unbilled at `deadline_s`; agent evals resume from already-posted outputs. |

## Agent evals and CI regression gates

Agent evals use the same `grad` eval system as single-turn evals - same datasets, server-side `Judge` workers, 95% bootstrap CIs, pass@k, paired deltas, and Web UI:

```python
import os
from grad import Gate, Grad, policies

client = Grad()
ev = client.evals.create(
    env=env,
    dataset="calc-holdout",
    models=[
        policies.OpenAI("qwen/qwen3-8b", base_url=INFERENCE_URL, api_key=INFERENCE_KEY),
        policies.OpenAI("calc-agent@latest", base_url=INFERENCE_URL, api_key=INFERENCE_KEY),
    ],
    baseline="qwen/qwen3-8b",
    samples=3,
    gate=Gate(max_drop=0.02, rule="significant", max_error_rate=0.05),
    idempotency_key=os.environ.get("GITHUB_RUN_ID"),
).wait()

print(ev.summary_table())
print("Gate passed:", ev.gate.passed, "exit code:", ev.gate.exit_code)
```

### Execution lifecycle

1. **Preflight check:** `create` validates `requirements`, builds tool schemas, and runs `setup` + `teardown` on the first task before creating the server eval (`awaiting_outputs`).
2. **Local rollouts & upload:** `ev.wait()` executes missing `(model, task_index, sample_index)` cells, runs local scorers (`Scorer`, `StatefulScorer`, `GroupScorer`, validators), and posts outputs and trajectories in batches.
3. **Finalization & judges:** once all cells arrive, `grad-server` either finalizes immediately or runs any `Judge` items over the posted trajectories on eval workers.
4. **Resuming:** repeating an identical request with the same `idempotency_key` (automatically `$GITHUB_RUN_ID` in GitHub Actions) or calling `client.evals.resume(eval_id, env=env, models=...)` / `grad eval --env ... --resume EVAL_ID` runs only missing cells.

Grad 0.8 includes thinking settings in the Python SDK’s creation request, even
for defaults. After upgrading, use `--resume EVAL_ID` for a 0.7 run. Reusing the
old creation key with a different request returns a conflict. A baseline without
recorded settings must be rerun before pairing it with a pinned evaluation.

When resuming an unpinned 0.7 eval, `policies.OpenAI` forwards all prior
reasoning if `preserve_thinking` is omitted or true. For a preview eval that
saved `preserve_thinking=True`, resume with an adapter for the same model and
label that enforces the saved settings. If the original endpoint’s behavior
is unknown, start a new eval. See the [Python upgrade guide](../sdks/python/README.md).

### Regression gates

Gates work on both agent evals and single-turn evals against an in-eval `baseline` or a previous `baseline_eval` (pinning an explicit `eval_id` is recommended for CI reproducibility):

- **`rule="significant"` (default):** fails when the paired-difference 95% CI upper bound falls below `-max_drop` (requires ≥ 30 paired tasks; reports `min_detectable_drop`).
- **`rule="delta"`:** fails when the point estimate `vs_baseline.delta < -max_drop`.
- **`baseline_eval`:** pass `(eval_id, model)`, `"eval_id@model"`, or `"name:EVAL_NAME@model"`. Dataset, version, rubric hash, env fingerprint, `samples`, `max_turns`, and `temperature` must match (`422 baseline_mismatch` otherwise).
- **`max_error_rate` (default `0.05`):** checked before regression so a broken tool or endpoint exits **`9`** instead of **`8`**.

### Running in CI (`grad eval --env`)

`grad eval --env` runs your Python environment in-process using your active CLI profile and credentials, appends a summary table to `$GITHUB_STEP_SUMMARY` in GitHub Actions, and returns deterministic exit codes:

```bash
grad eval \
  --env agent/env.py:env \
  --dataset agent-evals \
  --models "$AGENT_MODEL" \
  --inference-url "$INFERENCE_URL" \
  --inference-key-env INFERENCE_KEY \
  --baseline-eval name:agent-evals-main \
  --max-drop 0.02 \
  --max-error-rate 0.05 \
  --samples 3 \
  --wait \
  --json > eval.json
```

| Exit code | Meaning |
| --- | --- |
| `0` | Passed (or no gate set and error rate within `--max-error-rate`) |
| `8` | Regression gate failed (`eval_regressed`) |
| `9` | Rollout error rate exceeded `--max-error-rate` (`eval_error_rate`) |
| `2` | Usage or configuration error (e.g. missing `grad-sdk` in `$GRAD_PYTHON`) |
| `3` | Authentication or permission error |
| `4` | Resource or baseline eval not found |
| `5` | Validation or conflict error (`baseline_mismatch`, `insufficient_paired_tasks`, etc.) |
| `6` | Feature or inference endpoint unavailable |
| `7` | Server-side eval failed |
| `1` | Other API or runtime error |
| `130` | Interrupted (`SIGINT`) |

See [`examples/workflows/agent-eval.yml`](../examples/workflows/agent-eval.yml) for a ready-to-use GitHub Actions workflow.

## External harnesses and ecosystem integrations

### Live OpenAI + Anthropic capturing proxy (`SnapshotProxy`)

Point unmodified agent harnesses (Claude Code, Codex, OpenCode, OpenAI SDK, Anthropic SDK, LangGraph) at a live `Snapshot` to capture token-aligned RL trajectories with exact `sampling_logprobs`:

```python
with trainer.snapshot() as snap, snap.proxy(thinking="auto", preserve_thinking=False) as proxy:
    # OpenAI clients:    OPENAI_BASE_URL=proxy.openai_url       (http://127.0.0.1:<port>/v1)
    # Anthropic clients: ANTHROPIC_BASE_URL=proxy.anthropic_url (http://127.0.0.1:<port>)
    run_external_agent(base_url=proxy.anthropic_url, session_id="ep-1")

    trajs = proxy.trajectories()
    for t in trajs:
        t.reward = grade(t)
    batch = grad.with_advantages([trajs])
    trainer.forward_backward(batch, loss=losses.PPO())
```

- Supports `GET /v1/models`, `POST /v1/chat/completions` (OpenAI non-streaming & SSE), and `POST /v1/messages` (Anthropic non-streaming & SSE, including `system`, `thinking`, `tool_use`, `tool_result`).
- Tracks sessions by `X-Grad-Session` / `X-Session-Id` and automatically uses `continue` prompts to preserve exact sampled tokens across turns.
- Launch standalone from a terminal with `python -m grad.cli proxy --trainer trn_... [--snapshot SEQ] [--port 0] [--json]`.

### `inspect-ai` (`grad-sdk[inspect]`)

Run UK AISI `inspect-ai` tasks against a live `Snapshot`, `Trainer`, or `grad` endpoint:

```python
from inspect_ai import eval
from grad.integrations.inspect_ai import grad_model

with trainer.snapshot() as snap:
    eval(my_task, model=grad_model(snap))
```

Also registers `@modelapi(name="grad")` when `inspect-ai` is installed.

### `verifiers` v1 (`grad-sdk[verifiers]`)

Wrap any `verifiers.v1` environment (`Env`, `SingleTurnEnv`, `MultiTurnEnv`, `ToolEnv`, sync or async) as a native `grad.Environment` - including automatic `GroupScorer` mapping for `score_group` rubrics:

```python
import verifiers.v1 as vf
from grad.integrations.verifiers import from_verifiers, run_verifiers_via_proxy

env = from_verifiers(vf_env)
groups = env.rollout_groups(trainer, group_size=8)
batch = grad.with_advantages(groups)
ev = client.evals.create(env=env, models=[trainer], samples=3).wait()

# For custom vf_env.rollout() / a_rollout() loops driving their own OpenAI client:
proxy_groups = run_verifiers_via_proxy(vf_env, trainer, group_size=8)
trainer.forward_backward(grad.with_advantages(proxy_groups), loss=losses.PPO())
```

## Harbor environments & registry

Package reproducible containerized coding and research benchmarks as versioned Harbor or sandbox bundles on `grad-server` (`/v1/environments`), and run them locally with Docker via `grad envs` or `DockerProvider` (`HarborEnvironment` / `SandboxEnvironment`).

### 1. Scaffold, convert, verify, debug, and share an environment

```bash
# Greenfield Harbor templates (`minimal`, `python-uv`, or `node-ts`; add --compose for multi-container)
grad envs init fix-bug
grad envs init py-task --template python-uv
grad envs init ts-task --template node-ts

# Auto-detect stack (Python/uv, Node/TS, Rust, Go, devcontainer, Compose) from an existing repo (read-only)
grad envs init --from ./my-repo

# Scope a large monorepo to one package/subdir and override the Docker base image
grad envs init --from ./my-monorepo --subdir apps/studio --base-image node:22-slim

# Turn a Git commit or PR range into a leak-free Harbor task (base tree via `git archive`, zero `.git/` history)
grad envs from-git ./my-repo --commit <SHA>
grad envs from-git https://github.com/org/repo --base main --head fix-branch --test-glob "tests/**"
grad envs from-git ./my-monorepo --commit <SHA> --subdir packages/agent --base-image python:3.12-slim

# Structural validation (pure Rust, zero Docker/Python required)
grad envs verify ./fix-bug

# Verify baseline (reward == 0 before solve.sh) + oracle (reward == 1 after solve.sh) locally in Docker
grad envs verify ./fix-bug --oracle --check-baseline

# --task selects one unique name. For duplicate names, pass the task directory directly.
grad envs verify ./suite --task fix-bug --oracle
grad envs verify ./suite/fix-bug --oracle

# Open an interactive shell inside a local Docker sandbox (cleaned up on exit)
grad envs shell ./fix-bug
grad envs shell fix-bug@v1

# Push and pull immutable versioned bundles (honors `.dockerignore`, preserves `+x` bits, 64 MiB compressed cap)
grad envs push ./fix-bug --name fix-bug
grad envs import harbor ./benchmarks/terminal-bench --name terminal-bench
grad envs pull fix-bug@v1 --out ./fix-bug-local

# Inspect registered environments
grad envs list
grad envs get fix-bug@v1
```

In Python:

```python
from grad import DockerProvider, Grad, policies

client = Grad()
registered = client.environments.push("./fix-bug", name="fix-bug")

# Pull to a local directory, or load directly (cached by SHA-256) with local DockerProvider:
client.environments.pull("fix-bug@v1", "./fix-bug-local")
loaded = client.environments.load("fix-bug@latest")  # uses local DockerProvider by default

# Run RL rollouts or local agent evals against the loaded HarborEnvironment:
ev = client.evals.create(
    env=loaded,
    models=[policies.OpenAI("qwen/qwen3-8b", base_url=INFERENCE_URL, api_key=INFERENCE_KEY)],
).wait()
```

### 2. `task.toml` schema reference

Each Harbor task directory contains `task.toml`, `instruction.md`, `environment/` (`Dockerfile` and/or `docker-compose.yaml`), `tests/test.sh`, and optionally `solution/solve.sh`:

```toml
version = "1.0"

[metadata]
name = "fix-bug"

[agent]
timeout_sec = 600

[verifier]
timeout_sec = 300

[environment]
cpus = 2
memory_mb = 2048
disk_mb = 10240
shm_size_mb = 2048          # optional; recommended for headless Chromium / Playwright
gpu = 0
allow_internet = false      # sets network = "none" (default); set true or network = "full" / "allowlist"
# network = "allowlist"
# egress_allowlist = ["pypi.org", "registry.npmjs.org"]
workdir = "/workspace"
# docker_image = "python:3.12-slim"  # optional alternative to environment/Dockerfile
```

Use integer MiB for resource limits. Docker requires at least 6 MiB of RAM.
Harbor truncates numeric limits and rounds quoted sizes such as "512k" to the
nearest MiB, with ties going to the even integer. Both forms have a 1 MiB
minimum for disk and shared memory. Unrecognized strings such as "2 gigabytes"
use the SDK defaults of 2048 MiB for RAM, 10240 MiB for disk and 64 MiB for
shared memory. Omit the shared memory setting to leave it to Docker.

Keep credentials out of `task.toml`. Grad includes the file in shared bundles,
and for Dockerfile and image tasks `grad envs shell` passes environment values
on the Docker command line where other local users may see them.

Review Compose projects before running them locally. Task variables take
precedence over shell variables for project settings such as a build directory.
The host keeps control of executable lookup, the dynamic loader and Docker
configuration. Set container-specific values such as `PATH` directly in the
service's `environment` block. For Compose interpolation use scalar values in
`[environment.env]`. Quote lists and tables if you need their exact text.
Grad rejects reserved host settings in Compose tasks before launch, even
when a setting looks unused. Otherwise an imported service could silently
pick up a different value from the host. For example, rename a task's
`DOCKER_PRIVATE` to `APP_PRIVATE` in both `task.toml` and the manifest.

The Docker, Compose, BuildKit, Buildx, Git, SSH, XDG and loader prefixes are
reserved with these exceptions. The CLI checks the minimum SDK policy before
training, evaluation and oracle verification. Newer policies include earlier
ones. Set `GRAD_PYTHON` to the interpreter with the updated Grad SDK.

- **v2** supports `DOCKER_IMAGE`, `DOCKER_IMAGE_TAG`, `DOCKER_IMAGE_NAME`,
  `GIT_SHA`, `GIT_COMMIT`, `GIT_BRANCH`, `GIT_TAG`, `COMPOSE_VERSION` and
  variable names containing dots or dashes.
- **v3** adds `DOCKER_REGISTRY`, `DOCKER_TAG`, `GIT_REPO`, `GIT_REF` and `SSH_PORT`.

#### Migrating an existing Compose task

Upgrade the Grad CLI and Python SDK together. In particular, the preview CLI
at `463d6ba` accepted only policy v2 and needs an update to run with v3.
Run `grad envs verify ./suite` to check every task for reserved settings.
If any task fails this check, Grad exits with code 2. In JSON mode, find all
task paths and individual errors under `error.details.tasks`. Older
versions could ignore the task value and use a host value instead. Execution
now stops on those settings, including in the Python SDK.

Move container-only settings such as `PATH` from `[environment.env]` to the
service's `environment` block. For a configurable proxy, name the task setting
`APP_PROXY` and set `HTTPS_PROXY: "${APP_PROXY}"` in the service. For a
registered task, pull the bundle, edit it, run `grad envs verify ./task --oracle`,
then push a new version and update the run to use it. Existing versions are immutable.

`grad envs shell` passes every Compose task setting to Docker. Most settings
work without Python, including tables, lists and dates. A list or table
containing a date, time, non-ASCII text or control character needs Python
3.11+ for the SDK's exact formatting. Set `GRAD_PYTHON` or provide `python3`
on your path. Grad checks even apparently unused settings because Compose
can refer to them through other files. Quote these settings as strings for
a Python-free shell or when using them in build paths that Grad fingerprints
offline.

`grad envs shell` can use a sibling Compose project on your machine.
For a portable train or eval plan, keep imported manifests inside the project
so Grad can fingerprint them with the task.

- **Context packing:** `grad envs push` and `DockerProvider` honor `.dockerignore` (root and `environment/.dockerignore`), strip `.git/`, `node_modules/`, `.venv/`, `__pycache__/`, and secrets (`.env`, `*.pem`, `*.key`), preserve executable `+x` mode bits on all files, and cap compressed bundles at **64 MiB**.
- **Non-root `USER` images:** `DockerProvider` creates target directories (`/solution`, `/tests`, `/logs/verifier`) as root with world-readable/writable permissions so non-root container users execute verifiers reliably.

### 3. Strict `reward.json` verifier contract

`tests/test.sh` writes either `/logs/verifier/reward.txt` (a single float in `[0, 1]`) or `/logs/verifier/reward.json`:

```json
{
  "reward": 1.0,
  "scores": {
    "unit_tests": 1.0,
    "lint": 1.0
  },
  "metrics": {
    "tests_passed": 12,
    "tests_failed": 0,
    "duration_ms": 842
  }
}
```

- `reward` (float in `[0, 1]`) is the primary scalar reward.
- `scores` (optional object) holds named sub-scores in `[0, 1]` that are surfaced in eval tables and rubrics.
- `metrics` and `metadata` (and any arbitrary sibling counters) are **never** flattened or clamped into `scores`.

### 4. Python sandbox & harness environments

- **`DockerProvider`**: local single-container and multi-container Docker Compose `SandboxProvider` (default provider for `HarborEnvironment`, `SandboxEnvironment`, and `client.environments.load(...)`).
- **`HarborEnvironment.from_source(path, provider=...)`**: loads a Harbor task or suite directory (with automatic anti-cheating holdback: `tests/` and `solution/` are never mounted during agent rollouts and are uploaded only during `evaluate()`) for RL rollouts (`rollout_groups`) or local evals (`client.evals.create(env=...)`).
- **`SandboxEnvironment(spec=..., provider=...)`**: wraps any `SandboxSpec` (image, Dockerfile, or Compose) with built-in coding tools (`bash`, `read_file`, `write_file`, `edit_file`, `list_files`, `grep` - with relative paths resolved against `workdir` and `node_modules`/`.git` excluded by default).
- **`HarnessEnvironment`**: runs external CLI coding harnesses inside an isolated local Docker sandbox with `expose_proxy()` pointing at a live `SnapshotProxy` (works across `python3`, `node`, and `perl` base images and with `network="none"` via an exec bridge).

See [`examples/harbor_local_eval.py`](../examples/harbor_local_eval.py) for a complete runnable script.
