<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING</sub>

# GRPO Done Right (Dr. GRPO)

Dr. GRPO keeps **long mistakes** from getting a lighter penalty per token.

Liu et al. · Sea AI Lab · [Authors’ code](https://github.com/sail-sg/understand-r1-zero)

<p>
  <a href="https://console.gradiated.com/papers/dr-grpo/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2503.20783"><img src="../../docs/assets/dr-grpo-arxiv.svg" alt="arXiv 2503.20783"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Why do wrong answers get longer?

Imagine a model makes the same mistake in 100 tokens and again in 400. GRPO divides the penalty by the answer length. With the same penalty, each token in the longer answer gets only a quarter of the weight. Dr. GRPO divides by a fixed token budget, so both answers get the same weight per token.

The other change is how Dr. GRPO compares answers to the same question. It subtracts the average reward and skips the division by the group’s standard deviation.

```diff
- advantage = (reward - group_mean) / group_std
+ advantage = reward - group_mean

- token_weight = advantage / response_length
+ token_weight = advantage / max_tokens
```

In [Figure 8](https://arxiv.org/pdf/2503.20783#page=15), the two variants that used a fixed divisor produced shorter answers. Both also beat GRPO on average benchmark accuracy.

**Does that hold for a 2B model?** Compare GRPO and Dr. GRPO on the same [MATH500](../../benchmarks/math500/) problems. Look for shorter mistakes without a drop in accuracy.

## Which change matters?

The default comparison trains two models from the same starting weights. The four-run ablation changes one term at a time. If the two middle runs move in different directions, the headline comparison alone would hide it.

| Run | Divide by reward spread | Divide by answer length |
| --- | --- | --- |
| `grpo` | Yes | Yes |
| `fixed-length` | Yes | No |
| `center-only` | No | Yes |
| `dr-grpo` | No | No |

Inside the fork, run `grad train --experiment ablation --plan` to preview all four. Remove `--plan` to train. Later, `grad eval --latest --experiment ablation --limit 8 --plan` selects those exports even if you have run another experiment since.

For a second question, try `grad train --experiment long-answers --plan`. Does length bias get worse when the model has 1,024 tokens to spend?

## Quickstart

Install [uv](https://docs.astral.sh/uv/) for the isolated Python driver. Forking uses Git. Planning needs neither an account nor a GPU.

```sh
brew install gradiated/tap/grad
grad papers fork dr-grpo && cd dr-grpo && grad train --plan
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

This small-model example uses Qwen3.5-2B and synthetic math tasks. It demonstrates the method and makes no claim to reproduce the published scores. The authors used Qwen2.5-1.5B and a mix of ASDiv, MATH and AIME problems for Figure 8.

## When to use it

Try Dr. GRPO when your model spends more tokens on problems it still gets wrong. Compare lengths on the problems both models missed and count answers that hit the token limit.

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt python train.py --check`. Edit the named runs in [experiments.py](experiments.py). The group-size comparison uses ordinary Python. Run `uv run --with-requirements requirements.txt python experiments.py --plan` to see the arguments for groups of 4, 8 and 16.
