<sub>2023 &nbsp; / &nbsp; REASONING</sub>

# Scaling Mathematical Reasoning

Zheng Yuan et al.

<p>
  <a href="https://console.gradiated.com/papers/math-scaling/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2308.01825"><img src="../../docs/assets/math-scaling-arxiv.svg" alt="arXiv 2308.01825"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## How much does the next worked example buy?

Doubling the examples changes two things if you train for one epoch. The model sees more problems and it gets more updates. Freeze the update count to separate those effects.

## What the fork runs

Three nested subsets use the same shuffle and number of batches. This single-model comparison covers the supervised data axis of the scaling study.

**Try this.** Plot held-out accuracy against the log of the number of unique problems.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork math-scaling && cd math-scaling
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Change the comparison in [experiments.py](experiments.py). Start with the synthetic [worked-math tasks](../../environments/worked-math/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.

## Compare runs

[gsm8k](../../benchmarks/gsm8k/), [math500](../../benchmarks/math500/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark gsm8k
grad eval --latest --limit 8 --plan
```
