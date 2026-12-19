<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING</sub>

# Value-based Augmented Proximal Policy Optimization (VAPO)

VAPO uses a critic to estimate how likely a partial solution is to end in a correct answer.

Yue et al. · ByteDance Seed

<p>
  <a href="https://console.gradiated.com/papers/vapo/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2504.05118"><img src="../../docs/assets/vapo-arxiv.svg" alt="arXiv 2504.05118"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can a partial solution predict the final reward?

A small critic remembers how often each token prefix led to a correct answer. The actor learns from errors in those predictions with a length-dependent advantage trace. This is a teaching adaptation with a tabular critic. It omits neural critic pretraining and the auxiliary language modeling objective.

**Try an ablation.** Change the trace decay to a constant and compare the advantages on short and long solutions.

## Quickstart

Install [uv](https://docs.astral.sh/uv/) for the isolated Python driver. Forking uses Git. Planning needs neither an account nor a GPU.

```sh
brew install gradiated/tap/grad
grad papers fork vapo && cd vapo && grad train --plan
```

Read [train.py](train.py) and [paper.toml](paper.toml), then run `grad papers check` to exercise the update with synthetic responses. The [math environment](../../environments/math-reasoning/) includes 16 example questions. Replace its [tasks.jsonl](../../environments/math-reasoning/tasks.jsonl) with your own training data for a meaningful comparison.

**Grad Cloud.** Configure an SDK API key in `GRADIATED_API_KEY` or an API-key profile. Browser login alone only authenticates the CLI. Review the budget and run `grad train`. Keep your terminal open while the driver runs.

**Local GPU.** Run `grad local up -d`, then `grad train --local --plan` and `grad train --local`. Both targets use the interactive Trainer. The driver writes run IDs and exported artifact references to `.grad/runs/`.

## Benchmarks

Import [MATH500](../../benchmarks/math500/) once per workspace. Preview the exact checkpoints from your last successful training run, then compare them on the same eight questions.

```sh
grad datasets import benchmark math500
grad eval --latest --limit 8 --plan
grad eval --latest --limit 8 --wait
```

Remove `--limit 8` for the full set. To switch to [GSM8K](../../benchmarks/gsm8k/), import `gsm8k` and add `--benchmark gsm8k`. Use `--models name@version --benchmark math500` instead of `--latest` to revisit an older checkpoint.

Evaluation has a separate sampler budget. Keep the terminal open. For local runs use `grad --profile local` for both import and eval.

## Models and datasets

This small-model example uses Qwen3.5-2B and synthetic math tasks. It demonstrates the method and makes no claim to reproduce the published scores.

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt python train.py --check`.
