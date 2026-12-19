<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# RLAIF vs. RLHF

Lee, Harrison et al.

<p>
  <a href="https://console.gradiated.com/papers/rlaif/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2309.00267"><img src="../../docs/assets/rlaif-arxiv.svg" alt="arXiv 2309.00267"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## How often does an AI reviewer change the training target?

Take the same two answers and ask another reviewer to choose. Each disagreement changes which response the next update will favor.

## What the fork runs

The initial model scores verbal judgments on supplied preference pairs. Compare supervised fitting of the AI winner with fitting the provided winner. This isolates label source before reinforcement learning.

**Try this.** Measure agreement on a held-out set and reverse the candidate order.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork rlaif && cd rlaif
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Change the comparison in [experiments.py](experiments.py). Start with the synthetic [preferences tasks](../../environments/preferences/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.

## Compare runs

[ifeval](../../benchmarks/ifeval/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark ifeval
grad eval --latest --limit 8 --plan
```
