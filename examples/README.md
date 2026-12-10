# `grad` Python SDK Cookbook

Runnable, self-contained recipes for RL, multi-turn tool agents, MCP, context compaction, on-policy distillation, preference learning, external harness proxying, multimodal training, and RL numerics verification.

Every script accepts `--dry-run` so you can verify syntax, wiring, and advantage/loss math locally with zero GPU cost, or omit `--dry-run` with `GRADIATED_API_KEY` set to run against a live `grad` server.

| Recipe | What it demonstrates |
| --- | --- |
| [`rl_math.py`](rl_math.py) | GSM8K / MATH-500 multi-step RL loop with `Environment`, `Rubric`, `GroupScorer`, `advantages.GroupStd()`, optional `grad.KL`, and `losses.StableReinforce()` / `losses.PPO()`. |
| [`rl_tools_calculator.py`](rl_tools_calculator.py) | Multi-turn `ToolsEnvironment` with a safe Python calculator tool, `Rubric` + `GroupScorer`, and GRPO/PPO training. |
| [`rl_mcp_agent.py`](rl_mcp_agent.py) | Multi-turn tool agent backed by `MCP.stdio(...)` (with prefixing and allow/deny filtering) + `ContextCompactor` for long-horizon trajectories. |
| [`on_policy_distillation.py`](on_policy_distillation.py) | On-Policy Distillation (`OnPolicyDistiller`), Prompt Distillation (`PromptDistiller`), and Self-Distillation Fine-Tuning (`SelfDistiller`) with `TrainerTeacher`, `SnapshotTeacher`, and `OpenAITeacher`. |
| [`multi_teacher_on_policy_distillation.py`](multi_teacher_on_policy_distillation.py) | Route student rollouts to same-base specialist adapters, compare held-out scores, and export one student. Supply your artifact references in a copy of the [sample configuration](multi_teacher_on_policy_distillation.json) with `--config`. |
| [`preference_dpo.py`](preference_dpo.py) | DPO preference training on the interactive Trainer API using `trainer.forward(..., weights="base")` and exact per-token gradients via `losses.Linear()` (no PyTorch required). |
| [`proxy_coding_agent.py`](proxy_coding_agent.py) | Running external harnesses (Claude Code, Codex, OpenCode, OpenAI/Anthropic SDKs) against the server-side `snap.endpoint()` and training PPO on captured token-aligned trajectories. |
| [`vlm_multimodal.py`](vlm_multimodal.py) | Multimodal chat records using OpenAI `image_url` and `input_audio` content parts for SFT and RL on the Trainer API. |
| [`rl_numerics_check.py`](rl_numerics_check.py) | Sampler-vs-trainer KL (`kl_sample_train`, `kl_sample_train_v2`, `sample_train_max_diff`), `recompute_logprobs`, and `top_logprobs` token entropy diagnostic check. |
| [`byo_eval_python.py`](byo_eval_python.py) | 5-minute local BYO eval using `RolloutProxy`, `run_byo_eval`, Braintrust scorer adapter, and `to_sft_records` / `to_dpo_pairs` / `to_grpo_groups`. |
| [`gepa_prompt_opt.py`](gepa_prompt_opt.py) | GEPA / Reflective Prompt Optimization (`optimize_prompt`) over `RolloutProxy` `prompt_overrides` with Pareto frontier tracking and unified diff output. |
| [`byo_eval_typescript.ts`](byo_eval_typescript.ts) | TypeScript local BYO eval using `createRolloutProxy`, `runByoEval`, `fromBraintrustScorer`, and `toSftRecords` / `toDpoPairs`. |

## Quick start

```bash
# Run any recipe offline (no GPU or API key required)
python examples/rl_math.py --dry-run
python examples/rl_mcp_agent.py --dry-run
python examples/on_policy_distillation.py --dry-run

# Run against a live grad server
export GRADIATED_API_KEY="grad_..."
python examples/rl_math.py --model qwen/qwen3-8b --steps 10
```
