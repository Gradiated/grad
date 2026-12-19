<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING</sub>

# Tülu

Yizhong Wang et al.

<p>
  <a href="https://console.gradiated.com/papers/tulu/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2306.04751"><img src="../../docs/assets/tulu-arxiv.svg" alt="arXiv 2306.04751"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes when the training mix gets broader?

Four versions of a formatting request may teach less than four different tasks. Keep the update budget and vary the number of task families.

## What the fork runs

The narrow run draws a single category from the same synthetic collection as the mixed run. It substitutes categories for whole corpora and uses one base model.

**Try this.** Change the narrow category and compare transfer to a held-out family.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork tulu && cd tulu
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Change the comparison in [experiments.py](experiments.py). Start with the synthetic [instructions tasks](../../environments/instructions/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.

## Compare runs

[ifeval](../../benchmarks/ifeval/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark ifeval
grad eval --latest --limit 8 --plan
```
