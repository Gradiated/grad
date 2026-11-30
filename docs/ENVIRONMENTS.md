# Environments, RL loops, and agent evals

An **environment** runs your multi-turn task, tools, and local scorers **on your own machine or in your CI** — never on `grad`'s servers. Only model turns and finished eval outputs cross the wire.

- **RL training loops:** roll out against a live [`Trainer`](TRAINER_API.md) or frozen `trainer.snapshot()`, compute group advantages, and train with `losses.PPO` (recommended default for async/stale rollouts), `losses.StableReinforce` (Clip-Higher + optional k3 KL penalty), `losses.ImportanceSampling`, `losses.CISPO`, or `losses.DRO` (all reporting per-step `entropy`, and clipped losses reporting `clip_fraction`).
- **Agent evals (`mode: "env"`):** roll out one or more policies against the same environment, post outputs and trajectories to `grad-server`, let the eval worker run any `Judge` items over the trajectories, and gate pull requests in CI with confidence intervals and exit codes.

The `Environment` classes, rollout runner, advantage estimators, and `grad eval --env` runner are **Python-only** because your environment and tool functions execute in-process. TypeScript, Go, and Rust ship full wire parity for RL losses, snapshots, `continue` prompts, `ops/wait`, and the env-eval / gate endpoints (see [docs/TRAINER_API.md](TRAINER_API.md) for a 20-line TypeScript multi-turn loop).

## Defining an environment

### `environments.Tools`

For tool-calling agents, wrap plain (or `async def`) Python functions in `environments.Tools`:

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
    version="1",  # bump when tools or grading change so old eval baselines aren't paired
)
```

- Each function's type hints and docstring become its OpenAI tool JSON schema.
- **Per-rollout state:** pass `setup=lambda task: ...` and `teardown=lambda state: ...`. Any tool with a parameter named `state` receives that rollout's handle (it is omitted from the tool schema).
- **Flaky tools:** exceptions raised inside a tool function are returned to the model as a tool error message so the model can recover or retry.
- **Requirements:** pass `requirements=["sympy>=1.12"]` to fail fast before rollouts start when a dependency is missing.

### MCP tool binding (`MCP.stdio` and `MCP.http`)

Mount Model Context Protocol (MCP) servers directly in `ToolsEnvironment` with zero extra mandatory dependencies (stdlib subprocess + `httpx` JSON-RPC 2.0):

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

- **Transports:** `MCP.stdio(command, args=(), *, env=None, cwd=None, timeout_s=30.0)` speaks newline-delimited JSON-RPC 2.0 over stdin/stdout, drains stderr on a background thread without deadlocking, supports concurrent thread-safe calls, and terminates (`terminate` → wait → `kill`) on `close()` / context exit. `MCP.http(url, *, headers=None, timeout_s=30.0)` speaks Streamable HTTP with `Mcp-Session-Id` negotiation and parses both `application/json` and `text/event-stream` (SSE) responses.
- **Filtering & safety:** `allow`, `deny`, `prefix` (avoids tool-name collisions across servers), and `max_output_chars` (default `16_000`, truncating oversized tool outputs cleanly). Tool `isError` responses and MCP transport errors are returned to the model as structured `{"error": ...}` tool messages so RL rollouts never crash.
- **Direct reuse:** `server.as_tools()` returns callable `MCPTool` objects preserving each MCP tool's JSON Schema, compatible with both `env.rollout_groups(...)` and `client.evals.create(env=...)`.

### Context compaction (`ContextCompactor`)

Long-horizon multi-turn rollouts can automatically compact older history before hitting the model's context window:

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

- **Strategies:** `truncate_tools` (default; replaces verbose older `role="tool"` messages with concise previews while keeping system prompt, initial user prompt, and the last `keep_recent_turns` turns intact), `sliding_window` (collapses older middle turns into one compact history marker while preserving assistant/tool-call pairing), and `summarize` (calls `summarizer(older_messages)` with automatic fallback to `sliding_window` on failure).
- **Exact RL alignment:** whenever compaction triggers before a turn, the rollout runner sends a fresh prompt render (`tokens=None`) instead of an invalid `continue` and opens a clean new `TokenSegment` (incrementing `traj.metrics["compactions"]` and `traj.metrics["resets"]`). Every generated segment keeps exact `sampling_logprobs` for `Datum.from_trajectory` and `PPO`.
- **Runnable recipes:** see [`examples/README.md`](../examples/README.md) (including `rl_mcp_agent.py`, `rl_tools_calculator.py`, `rl_math.py`, and `proxy_coding_agent.py`).

### Custom `Environment[H]`

Subclass `grad.Environment[H]` for arbitrary multi-turn interaction (browsers, terminals, simulated APIs):

```python
from grad import Action, Environment, Observation, Rubric, StatefulScorer, Task, Trajectory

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

- Every method (`setup`, `step`, `evaluate`, `teardown`) may be a regular function or an `async def`; async methods run on one shared background event-loop thread.
- `StatefulScorer(name, fn=lambda traj, handle: ...)` scores against the live handle before `teardown` runs, and serializes as a local code item in agent evals.
- `GroupScorer(fn, name=None, weight=1.0)` scores a task's whole rollout group together (e.g., diversity, consensus, relative ranking). `fn` may be sync or `async def` and takes either `(trajectories,)` or `(task, trajectories)` (detected from its signature; `task` is a mapping with attribute access), returning one finite float (or `None`, treated as 0 by `combine`) per trajectory. It runs after all rollouts for a task finish on the non-error trajectories (skipped if all failed), merges into `traj.scores`, and recomputes `traj.reward = combine(rubric, traj.scores)`. It works in `rollout_groups`, `iter_rollout_groups`, and `evals.create(env=...)` (across the `samples` trajectories of each `(model, task)`, serializing as a local code item).
- Step rewards (`Observation(reward=...)`) sum into the `step_reward` score (in `[0, 1]`). When using a `rubric`, include a `"step_reward"` item if you want `combine` to weight it; without a rubric, every score returned by `evaluate()` plus `step_reward` is weighted equally.
- The single reward definition for both training and evals is `grad.combine(rubric, scores)`: the weighted mean rounded to 4 decimals using JavaScript half-up semantics, matching the server's `combineScores` bit for bit (verified against `tests/fixtures/wire/combine-scores.json`).

## Policies

Rollouts and agent evals accept any `Policy`:

| Policy | Where it runs | Token-aligned segments for RL? |
| --- | --- | --- |
| `trainer` (`grad.Trainer`) | Takes a snapshot, samples on the sample lane, releases it at the end | Yes |
| `trainer.snapshot()` (`grad.Snapshot`) | Samples on the sample lane against frozen weights | Yes |
| `policies.OpenAI(model, base_url=..., api_key=...)` | Any OpenAI-compatible `/chat/completions` server (vLLM, SGLang, `grad-dev-inference`, Cloud gateway) | No (evals only; `with_advantages` refuses token-less trajectories) |

`policies.OpenAI` forwards `X-Grad-Workspace` and `X-Grad-Eval` headers when running inside an agent eval.

## RL training loop

```python
import grad
from grad import Grad, Rubric, Scorer, Trajectory, advantages, environments, losses, optim

def correct(traj: Trajectory) -> float:
    return 1.0 if traj.text.strip().endswith(str(traj.expected_output)) else 0.0

env = environments.Tools(
    [calculator],
    rubric=Rubric([Scorer("correct", fn=correct)]),
    max_turns=4,
)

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

- **Streaming groups:** `env.iter_rollout_groups(...)` yields each task's group as soon as its `group_size` rollouts finish.
- **Estimators:** `advantages.GroupStd(min_std=1e-6)`, `advantages.GroupMean()`, `advantages.RLOO()`, or any callable `list[float] -> list[float]`.
- **`Batch`:** `grad.with_advantages` returns a `Batch` (`list[Datum]` + `.temperature` + `.sources` + `.metrics`). `forward_backward` reads `batch.temperature` automatically, refuses mismatches, and resolves an empty batch without posting an op. It refuses `top_p != 1`, mixed temperatures, and token-less trajectories.
- **KL-to-reference advantage shaping:** pass `kl=grad.KL(trainer, coef=0.05, weights="initial", discount=0.0)` (also exported as `advantages.KL`) to `grad.with_advantages`. It runs a single `trainer.forward(batch, weights=kl.weights, temperature=batch.temperature)` call on the same GPU (`"base"`, `"initial"`, `"snapshot:<seq>"`, or a `Snapshot`), adds the zero-centered per-token penalty `coef * (E[d] - d_t)` (`d_t = sampling_logprob_t - ref_logprob_t`) to action-token advantages (or its reverse discounted sum across action positions when `0 < discount < 1`), and records `kl_policy_ref` and `kl_policy_ref_v2` in `batch.metrics`. `coef=0.0` or an empty batch makes zero server calls.
- **Exact PPO denominators:** `grad.recompute_logprobs(trainer, batch)` replaces `sampling_logprobs` with `forward(weights="snapshot:<seq>", temperature=batch.temperature)`.
- **One-step overlap:** create the trainer with `max_snapshots >= 2`, take `snap = trainer.snapshot()`, submit `env.rollout_groups(snap, next_batch)` on a thread pool while training the current batch, and release `snap` when done. `forward_backward(batch)` reports `staleness_mean` and `staleness_max` (steps between the snapshot and the update).
- **Judges in training:** `rollout_groups` refuses rubrics with `Judge` items (training rewards are computed locally; keep `Judge` items for agent evals).

## Failure semantics

Every rollout runs on its own thread supervised by the runner:

| Failure | Behaviour |
| --- | --- |
| Environment hang (`timeout_s`) | `timeout_s` counts **only time inside environment calls** (`setup`, `step`, `evaluate`); waiting for the policy never counts. Timed-out rollouts end `finish_reason="timeout"`, drop from training, score 0 in evals, and report in `timeout_rate`. Async calls are cancelled; teardown runs in a fresh thread (bounded at 30 s). Abandoned hung threads still hold their concurrency slot until they return; if all `max_concurrency` slots are held by abandoned threads, `EnvironmentHung` is raised. |
| Environment `setup` raises | Retried once (no model call happened yet, so unbiased), then `finish_reason="error"`. |
| Environment `step` or `evaluate` raises | Not retried; `finish_reason="error"`, dropped from training (`error_rate`), posted as an error output with score 0 in evals. |
| Flaky tool (`ToolsEnvironment`) | Returned to the model as a tool error message so the model can retry. |
| Malformed tool call (`parsed=False`) | Passed to the environment as plain assistant text and **trained on** (it is the policy's mistake); tracked in `parse_fail_rate`. |
| Policy transient error / sample timeout | Rollout ends `finish_reason="error"` (sample-lane retries are idempotent via `request_key`). |
| Fatal policy error (`budget_exceeded`, `trainer_failed`, `trainer_closed`, `trainer_lost`, `snapshot_released`, auth) | Stops scheduling new rollouts, tears down all live handles, raises once. |
| `SIGINT` / early iterator close | Cancels pending rollouts, tears down live handles (bounded), releases owned snapshot, re-raises. |
| Client crash (`kill -9`) mid-rollout | Queued trainer samples expire at `deadline_s` (unrun, unbilled, reservation released). An agent eval retains already-posted outputs and resumes cleanly via `Idempotency-Key` or `evals.resume`. |

## Agent evals and CI gates

An agent eval is a standard `grad` eval with `mode: "env"`. It uses the same dataset versions, `Judge` workers, bootstrap confidence intervals, pass@k, paired differences, and web UI as single-turn evals — there is no second eval system.

```python
import os
import grad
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

### How it executes

1. **Dry run before create:** `create` checks requirements, builds tool schemas, and runs `setup` + `teardown` on the first task before creating the eval on the server.
2. **`awaiting_outputs` status:** the server creates the eval without claiming an eval worker or billing model tokens (tokens are already billed where they run: the trainer or the inference server). If no output arrives for 24 h, the server fails it cleanly.
3. **Rollouts and batched posting:** `ev.wait()` runs every missing `(model, task_index, sample_index)` cell, scores every local `Scorer`, `StatefulScorer`, and validator before teardown (and any `GroupScorer` across each `(model, task)` group's non-error trajectories once its `samples` finish), and posts outputs + trajectories in batches of up to 256 (`POST /v1/evals/{id}/outputs`). Trajectories over 16 KiB are stored in S3 and served via `trajectory_url`.
4. **Complete and judges:** `POST /v1/evals/{id}/complete` verifies every cell is present and either finalizes immediately or queues the eval for the eval worker to score any `Judge` items over the posted trajectories (billed as judge calls).
5. **Resume:** re-running with the same `Idempotency-Key` (CI: `$GITHUB_RUN_ID`) returns the same eval, checks `GET /v1/evals/{id}/outputs?fields=key`, and runs only the missing cells. You can also resume explicitly with `client.evals.resume(eval_id, env=env, models=...)` or `grad eval --env ... --resume EVAL_ID`.

### Regression gates

Gates work on both agent evals and single-turn evals, against either an in-eval `baseline` model or a stored `baseline_eval`:

- **`rule="significant"` (default, `max_drop=0.0`):** a model regresses when the paired-difference 95% CI upper bound is below `-max_drop`. Keeps CI false alarms low; reports `paired_tasks` and `min_detectable_drop`. Refuses to gate on fewer than 30 paired tasks.
- **`rule="delta"`:** a model regresses when the point estimate `vs_baseline.delta < -max_drop`.
- **`baseline_eval`:** pass `(eval_id, model)`, `"eval_id@model"`, or `"name:EVAL_NAME@model"` (resolves to the newest completed eval with that name). **Pinning an explicit `eval_id`** is recommended for reproducible CI baselines. The baseline eval must match dataset, version, rubric hash, env fingerprint, `samples`, `max_turns`, and `temperature` (else `422 baseline_mismatch`).
- **`max_error_rate` (default `0.05`):** checked client-side before regression so a broken environment or endpoint fails with exit code **9**, not exit code **8**.

### CLI (`grad eval --env`) and GitHub Actions

The Rust `grad` binary execs `${GRAD_PYTHON:-python3} -m grad.cli env-eval ...` so your Python environment runs in-process with the CLI's profile and credentials:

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

**Exit codes:**

| Code | Meaning |
| --- | --- |
| `0` | Passed (or no gate configured and error rate within `--max-error-rate`) |
| `8` | Gate failed: a model regressed against the baseline (`eval_regressed`) |
| `9` | Too many failed rollouts: error rate exceeded `--max-error-rate` (`eval_error_rate`) |
| `2` | Usage or config error (including missing `grad-sdk` in `$GRAD_PYTHON`) |
| `3` | Authentication or permission error |
| `4` | Resource or baseline eval not found |
| `5` | Validation or conflict error |
| `6` | Feature or inference endpoint unavailable |
| `7` | Server-side eval failed |
| `1` | Other API or runtime error |
| `130` | Interrupted (`SIGINT`) |

In GitHub Actions, the runner automatically uses `$GITHUB_RUN_ID` as the `Idempotency-Key` (so re-running a cancelled or failed job resumes from stored outputs) and appends a Markdown table with the verdict, confidence intervals, paired deltas, and error rates to `$GITHUB_STEP_SUMMARY`.

See [`examples/workflows/agent-eval.yml`](../examples/workflows/agent-eval.yml) for a complete, action-pinned workflow that gates pull requests and publishes baselines on `main`.

### Eval error codes

| Code | Status | When |
| --- | --- | --- |
| `eval_not_client_driven` | 409 | Calling `/outputs` or `/complete` on an eval whose mode is not `env`. |
| `eval_incomplete` | 409 | Calling `/complete` before all `tasks × models × samples` outputs are posted. |
| `baseline_mismatch` | 422 | `baseline_eval` differs in dataset, version, rubric hash, env fingerprint, `samples`, `max_turns`, or `temperature`. |
| `insufficient_paired_tasks` | 422 | Gating on fewer than 30 paired tasks. |

## External harnesses and ecosystem integrations

### Live Snapshot OpenAI + Anthropic capturing proxy

Run unmodified agent harnesses (Claude Code, Codex, OpenCode, OpenAI SDK, Anthropic SDK, LangGraph) against a live training `Snapshot` and automatically capture token-aligned RL `Trajectory` objects with exact `sampling_logprobs`:

```python
with trainer.snapshot() as snap, snap.proxy(thinking="auto", preserve_thinking=False) as proxy:
    # OpenAI clients:   OPENAI_BASE_URL=proxy.openai_url     (http://127.0.0.1:<port>/v1)
    # Anthropic clients: ANTHROPIC_BASE_URL=proxy.anthropic_url (http://127.0.0.1:<port>)
    run_external_agent(base_url=proxy.anthropic_url, session_id="ep-1")

    trajs = proxy.trajectories()
    for t in trajs:
        t.reward = grade(t)
    batch = grad.with_advantages([trajs])
    trainer.forward_backward(batch, loss=losses.PPO())
```

- **Endpoints:** `GET /v1/models`, `POST /v1/chat/completions` (OpenAI non-streaming + SSE streaming, `n >= 1` capturing all branches, `top_k`, and HTTP/1.1 `Transfer-Encoding: chunked`), and `POST /v1/messages` (Anthropic non-streaming + SSE streaming, translating `system`, `thinking`, `tool_use`, `tool_result`, and `top_k`).
- **Automatic `continue` alignment:** sessions are keyed by `X-Grad-Session` or `X-Session-Id` (default `"default"`). Whenever a request's messages extend a session's previous turn (including any branch from an `n > 1` call), the proxy sends a `continue` prompt with the prior token segment and appends exact `(prompt_tokens, tokens, logprobs)` into `Trajectory.segments` (starting a new segment on `reset=True`). Starting a non-extending conversation archives the previous trajectory in that session.
- **Zero extra dependencies:** runs on stdlib `ThreadingHTTPServer` bound to `127.0.0.1` by default (emitting a warning if bound to a non-loopback address), with a 16 MiB request body limit and OpenAI/Anthropic error envelopes. `trainer.proxy(...)` takes a fresh snapshot and releases it on exit (`grad.cli proxy` handles both `SIGINT` and `SIGTERM`).
- **CLI:** launch from a terminal with `python -m grad.cli proxy --trainer trn_... [--snapshot SEQ] [--port 0] [--json]`.

### `inspect-ai` model provider (`grad-sdk[inspect]`)

Run UK AISI `inspect-ai` evaluations against a live `Snapshot`, `Trainer`, or deployed `grad` endpoint:

```python
from inspect_ai import eval
from grad.integrations.inspect_ai import grad_model

with trainer.snapshot() as snap:
    eval(my_task, model=grad_model(snap))
```

- Install the optional extra with `pip install 'grad-sdk[inspect]'` (`inspect-ai>=0.3.0`).
- `GradInspectModel` also registers `@modelapi(name="grad")` when `inspect_ai` is installed and accepts a `Snapshot`, `Trainer`, `policies.OpenAI(...)`, `base_url=...`, or a trainer id (`trn_...`).

### `verifiers` v1 environment adapter (`grad-sdk[verifiers]`)

Wrap any Prime `verifiers.v1` environment (`Env`, `SingleTurnEnv`, `MultiTurnEnv`, `ToolEnv`, sync or `async def`) as a native `grad.Environment`:

```python
import verifiers.v1 as vf
from grad.integrations.verifiers import from_verifiers, run_verifiers_via_proxy

env = from_verifiers(vf_env)
groups = env.rollout_groups(trainer, group_size=8)
batch = grad.with_advantages(groups)
ev = client.evals.create(env=env, models=[trainer], samples=3).wait()

# For custom vf_env.rollout() / a_rollout() loops that drive their own OpenAI client:
proxy_groups = run_verifiers_via_proxy(vf_env, trainer, group_size=8)
# (or env.run_via_proxy(trainer, group_size=8))
batch = grad.with_advantages(proxy_groups)
trainer.forward_backward(batch, loss=losses.PPO())
```

- **Group-level rubrics (`score_group` → `grad.GroupScorer`):** when a `verifiers.v1` rubric defines a custom `score_group(...)` method or group-scoped rubric functions taking plural arguments (`completions`, `states`, `answers`, `infos`, `prompts`, `tasks`), `VerifiersEnvironment` automatically exposes them as `GroupScorer` items on `env.rubric` (and `env.group_scorer()`), scoring entire groups natively in both `env.rollout_groups(...)` and `client.evals.create(env=...)` while preserving 100% backward compatibility with single-rollout `score_rollout` / `funcs` rubrics.
- **Custom `rollout()` / `a_rollout()` proxy runner:** `run_verifiers_via_proxy(vf_env, snapshot, tasks=..., group_size=...)` (and `VerifiersProxyRunner` / `env.run_via_proxy(...)`) opens a loopback `SnapshotProxy`, isolates each rollout with its own `X-Grad-Session`, passes `openai.AsyncOpenAI`/`openai.OpenAI` when installed (or a zero-dependency `httpx` OpenAI-compatible client shim otherwise), captures exact `continue`-aligned `Trajectory` objects with `sampling_logprobs`, and attaches both per-rollout and group-level rubric scores.
- **Structural `verifiers.v1` guard:** install the optional extra with `pip install 'grad-sdk[verifiers]'`. Legacy `verifiers<0.4.0` (removed v0 API) and missing/incompatible `verifiers.v1` modules are rejected with a clear `RuntimeError`; newer `verifiers>=0.5.0` releases that expose a compatible `verifiers.v1` interface emit a `UserWarning` and proceed without crashing.


