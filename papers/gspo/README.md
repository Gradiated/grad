<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING</sub>

# Group Sequence Policy Optimization (GSPO)

GSPO makes one clipping decision for the whole answer when individual token probabilities are noisy.

Zheng et al. · Qwen Team

<p>
  <a href="https://console.gradiated.com/papers/gspo/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2507.18071"><img src="../../docs/assets/gspo-arxiv.svg" alt="arXiv 2507.18071"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Should a whole answer be clipped together?

A single token can have a large probability change even when the answer as a whole barely changed. This custom loss averages log ratios across the answer and clips the resulting sequence ratio once. A second update on each batch compares the changed policy to the sampling policy.

**Try an ablation.** Change the clipping bounds. Set updates_per_batch to 1 to isolate the effect of reusing rollouts.

## Quickstart

Install [uv](https://docs.astral.sh/uv/) for the isolated Python driver. Forking uses Git. Planning needs neither an account nor a GPU.

```sh
brew install gradiated/tap/grad
grad papers fork gspo && cd gspo && grad train --plan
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

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt --with numpy --with torch python train.py --check`.
