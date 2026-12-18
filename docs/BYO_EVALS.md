# 5-Minute Local BYO Evals, Rollout Proxy & GEPA Prompt Optimization

Before using private records, review [Data Handling](DATA_HANDLING.md) for trace storage, uploads, and model/judge routing.

Keep your existing agent, harness, and local secrets on your own machine. `grad` gives you a zero-dependency local loopback proxy (`RolloutProxy` / `createRolloutProxy` / `grad proxy`) and proxy-optional rollout sessions (`start_rollout` / `startRollout`) so you can:

1. **Run local BYO evals in < 5 minutes** - compare frontier models (BYOK at 0% markup or personal-subscription CLIs like Claude Code / Codex CLI) side-by-side against Gradiated base or fine-tuned models, with crisp terminal tables and standard `grad.trajectory/1` JSONL logs.
2. **Optimize prompts automatically (GEPA / Reflective Prompt Optimization)** - iterate on system prompts over the exact same `{ reward, scores, feedback }` contract via `prompt_overrides` injection, with **zero changes to your agent code**.
3. **Graduate eval trajectories directly into training** - convert captured trajectories into SFT, DPO, or GRPO datasets (`to_sft_records`, `to_dpo_pairs`, `to_grpo_groups`) or route against a live `grad.Snapshot` for exact token IDs and `sampling_logprobs`.

---

## 1. TypeScript BYO Eval (5-Minute Quickstart)

`createRolloutProxy` uses pure Node stdlib (`node:http`, `node:crypto`, `node:fs/promises`) with zero extra dependencies. Frontier API keys pass straight through to OpenAI/Anthropic and are never logged, stored, or uploaded.

```ts
import {
  createRolloutProxy,
  fromBraintrustScorer,
  fromLangSmithFeedback,
  runByoEval,
  toDpoPairs,
  toSftRecords,
} from "@gradiated/grad";

const proxy = await createRolloutProxy({
  // Optional: route Gradiated base/LoRA models while keeping OpenAI/Anthropic BYOK pass-through
  gradiatedBaseUrl: process.env.GRADIATED_INFERENCE_BASE_URL,
  gradiatedApiKey: process.env.GRADIATED_API_KEY,
  gradiatedModels: ["qwen/qwen3-8b", "sql-helper@latest"],
});

try {
  const tasks = [
    { id: "count-users", prompt: "Write a SQL query to count active users." },
    { id: "top-orgs", prompt: "Write a SQL query for the top 5 orgs by revenue." },
  ];

  const report = await runByoEval({
    tasks,
    models: ["gpt-4o-mini", "qwen/qwen3-8b"],
    proxy,
    concurrency: 4,
    fn: async (task, rollout) => {
      // Point your existing OpenAI / Anthropic / Vercel AI SDK client at rollout.openaiUrl or rollout.anthropicUrl
      const res = await fetch(`${rollout.openaiUrl}/chat/completions`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          authorization: `Bearer ${process.env.OPENAI_API_KEY ?? ""}`,
        },
        body: JSON.stringify({
          model: rollout.model,
          messages: [{ role: "user", content: task.prompt }],
        }),
      });
      const json = (await res.json()) as { choices: Array<{ message: { content: string } }> };
      const answer = json.choices[0]?.message.content ?? "";

      // Or wrap an existing Braintrust / LangSmith scorer:
      const scored = fromBraintrustScorer({
        name: "has_select",
        score: /\bSELECT\b/i.test(answer) ? 1 : 0,
        metadata: { rationale: /\bSELECT\b/i.test(answer) ? "Valid SELECT" : "Missing SELECT clause" },
      });

      return rollout.finish(scored);
    },
  });

  console.log(report.formatTable());
  await report.saveJsonl("./eval-trajectories.jsonl");

  // Convert directly into training data:
  const sftData = toSftRecords(report.trajectories, { minReward: 0.8 });
  const dpoPairs = toDpoPairs(report.trajectories, { minMargin: 0.2 });
  console.log({ sft: sftData.length, dpo: dpoPairs.length });
} finally {
  await proxy.close();
}
```

You can also normalize LangSmith feedback objects with `fromLangSmithFeedback({ key, score, comment })` (or an array of feedback items) and pass `uploadDataset: "sql-evals", client: new Grad()` to `runByoEval` to push `grad.trajectory/1` records straight to your `grad` server.

---

## 2. Python BYO Eval (`RolloutProxy` + `run_byo_eval`)

`RolloutProxy` speaks OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/models`) and Anthropic (`/v1/messages`) - both at root and path-scoped per rollout (`/s/<session_id>/v1/...`) - supporting non-streaming JSON, live SSE streaming, BYOK pass-through, Gradiated inference, custom `routes`, and live `grad.Snapshot` delegation in one loopback server.

```python
import os
import httpx
from grad import RolloutProxy, from_braintrust_score, run_byo_eval

tasks = [
    {"id": "q1", "prompt": "Return JSON {\"status\": \"ok\"}"},
    {"id": "q2", "prompt": "Return JSON {\"count\": 3}"},
]

with RolloutProxy(
    gradiated_base_url=os.environ.get("GRADIATED_INFERENCE_BASE_URL"),
    gradiated_models=["qwen/qwen3-8b", "json-agent@latest"],
) as proxy:
    def eval_agent(task, rollout):
        resp = httpx.post(
            f"{rollout.openai_url}/chat/completions",
            headers={"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"},
            json={
                "model": rollout.model,
                "messages": [{"role": "user", "content": task["prompt"]}],
            },
            timeout=60.0,
        )
        text = resp.json()["choices"][0]["message"]["content"]
        ok = text.strip().startswith("{") and text.strip().endswith("}")
        scored = from_braintrust_score(
            {"name": "valid_json", "score": 1.0 if ok else 0.0, "metadata": {"rationale": "ok" if ok else "Not JSON"}}
        )
        return rollout.finish(scored["reward"], scores=scored["scores"], feedback=scored["feedback"])

    report = run_byo_eval(
        tasks,
        eval_agent,
        models=["gpt-4o-mini", "qwen/qwen3-8b"],
        proxy=proxy,
        max_concurrency=4,
    )

print(report.format_table())
report.save_jsonl("./eval-trajectories.jsonl")
```

### Proxy-Optional Baselines (Personal-Subscription CLIs: Claude Code / Codex CLI)

When benchmarking a personal-subscription CLI where you do not want to override `OPENAI_BASE_URL` or `ANTHROPIC_BASE_URL`, omit `proxy=` and pass the captured transcript directly to `rollout.finish(...)`:

```python
from grad import start_rollout

with start_rollout(task_id="fix-42", model="claude-code-personal") as rollout:
    # Run your CLI or agent subprocess directly under your personal subscription
    transcript = [
        {"role": "user", "content": "Fix the failing pagination test."},
        {"role": "assistant", "content": "Updated offset calculation in src/paginate.py; pytest passes."},
    ]
    traj = rollout.finish(
        1.0,
        scores={"pytest": 1.0},
        feedback="All 14 tests green.",
        transcript=transcript,
    )
```

---

## 3. GEPA / Reflective Prompt Optimization (`optimize_prompt`)

Optimize your agent's system prompt over the exact same `run_byo_eval` + `RolloutProxy` callback. `optimize_prompt` injects candidate prompts via `prompt_overrides` (replacing/prepending OpenAI `system`/`developer`, OpenAI Responses `instructions`, or Anthropic `system`), reflects on failing trajectories and their `feedback`, maintains a task/metric **Pareto frontier**, and returns a unified diff:

```python
from grad import RolloutProxy, optimize_prompt

with RolloutProxy() as proxy:
    result = optimize_prompt(
        seed_prompt="You are a helpful SQL assistant.",
        train_tasks=train_tasks,
        val_tasks=val_tasks,
        fn=eval_agent,
        model="gpt-4o-mini",
        proxy=proxy,
        reflection_model="gpt-4o",  # or pass reflector_fn=my_custom_reflector
        max_iterations=4,
        minibatch_size=3,
    )

print(result.format_summary())
print(result.best_prompt)
```

---

## 4. From Captured Trajectories to SFT, DPO, and GRPO

Once you have trajectories from `run_byo_eval`, `RolloutProxy`, or `optimize_prompt`, turn them straight into training datasets:

```python
from grad import Grad, to_dpo_pairs, to_grpo_groups, to_sft_records
from grad.recipes import DPORecipe, SFTRecipe

# 1. SFT: keep only high-reward trajectories
sft_records = to_sft_records(report.trajectories, min_reward=0.8)

# 2. DPO: pair best vs worst attempt per task_id
dpo_pairs = to_dpo_pairs(report.trajectories, min_margin=0.2)

# 3. GRPO: group by task_id with group-normalized advantages
grpo_groups = to_grpo_groups(report.trajectories)

client = Grad()
client.datasets.push("agent-sft", sft_records)
client.datasets.push("agent-dpo", dpo_pairs)
```

For exact on-policy RL (`losses.PPO`, `losses.StableReinforce`), pass a live `snapshot=trainer.snapshot()` into `RolloutProxy(snapshot=snap)` - matching requests delegate to `SnapshotProxy`, preserving exact `TokenSegment` token IDs and `sampling_logprobs` on every recorded trajectory.

---

## 5. Standalone CLI Proxy (`grad proxy`)

Use `grad proxy` with any language, test runner, or shell harness:

```bash
# Capture OpenAI & Anthropic traffic locally to grad.trajectory/1 JSONL (keys never logged)
grad proxy --out ./trajectories.jsonl

# Inject a candidate system prompt from disk without touching your agent code
grad proxy --port 8787 --system-prompt-file ./candidate-prompt.txt --out ./candidate.jsonl

# Route specific Gradiated models to your grad server while passing frontier calls through BYOK
grad proxy --gradiated-models qwen/qwen3-8b,sql-agent@latest --out ./compare.jsonl
```

On startup `grad proxy` prints ready-to-paste `export OPENAI_BASE_URL=...` and `export ANTHROPIC_BASE_URL=...` lines (or a machine-readable JSON envelope with `--json`). Isolate concurrent rollouts using path prefixes (`/s/<session_id>/v1/...`) or the `X-Grad-Session` header (`--session-header`).

---

## Runnable Examples

- Python BYO eval (offline `--dry-run` included): [`examples/byo_eval_python.py`](../examples/byo_eval_python.py)
- GEPA prompt optimization (offline `--dry-run` included): [`examples/gepa_prompt_opt.py`](../examples/gepa_prompt_opt.py)
- TypeScript BYO eval (offline runnable): [`examples/byo_eval_typescript.ts`](../examples/byo_eval_typescript.ts)
