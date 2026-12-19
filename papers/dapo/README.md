<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING</sub>

# Decoupled Clip and Dynamic Sampling Policy Optimization (DAPO)

DAPO trains on questions with mixed outcomes and gives promising rare tokens more room to gain probability.

Yu et al. · ByteDance Seed

<p>
  <a href="https://console.gradiated.com/papers/dapo/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2503.14476"><img src="../../docs/assets/dapo-arxiv.svg" alt="arXiv 2503.14476"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What if an entire group gets the same score?

Draw more questions until the batch contains groups with mixed outcomes or you run out of tasks. Let the probability of useful tokens rise further than it can fall. This example isolates dynamic sampling and asymmetric clipping with a token-averaged loss. It uses two updates per batch and omits the paper’s length shaping.

**Try an ablation.** Set clip_high to 0.2 while keeping dynamic sampling on. Compare tokens generated per successful update.

## Quickstart

Install [uv](https://docs.astral.sh/uv/) for the isolated Python driver. Forking uses Git. Planning needs neither an account nor a GPU.

```sh
brew install gradiated/tap/grad
grad papers fork dapo && cd dapo && grad train --plan
```

Read [train.py](train.py) and [paper.toml](paper.toml), then run `grad papers check` to exercise the update with synthetic responses. The [math environment](../../environments/math-reasoning/) includes 16 example questions. Replace its [tasks.jsonl](../../environments/math-reasoning/tasks.jsonl) with your own training data for a meaningful comparison.

**Grad Cloud.** Configure an SDK API key in `GRADIATED_API_KEY` or an API-key profile. Browser login alone only authenticates the CLI. Review the budget and run `grad train`. Keep your terminal open while the driver runs.

**Local GPU.** Run `grad local up -d`, then `grad train --local --plan` and `grad train --local`. Both targets use the interactive Trainer. The driver writes run IDs and exported artifact references to `.grad/runs/`.

## Benchmarks

Import [MATH500](../../benchmarks/math500/) once in the same workspace. For local evaluation, set `GRADIATED_PROFILE=local`. The benchmark opens a Grad sampler and records an eval in your workspace. Keep this terminal open. Set MODEL to an exported artifact reference, or two comma-separated references.

```sh
grad datasets import benchmark math500
grad eval --benchmark benchmarks/math500 --models "$MODEL" --plan
grad eval --benchmark benchmarks/math500 --models "$MODEL" --wait
```

Add `--limit 8` to both eval commands for a quick check. Try [GSM8K](../../benchmarks/gsm8k/) with the same checkpoints. Keep the data version fixed across comparisons. Evaluation is separate from the training budget.

## Models and datasets

This small-model example uses Qwen3.5-2B and synthetic math tasks. It demonstrates the method and makes no claim to reproduce the published scores.
