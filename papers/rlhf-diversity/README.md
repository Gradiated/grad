<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# RLHF Generalisation and Diversity

Robert Kirk et al.

<p>
  <a href="https://console.gradiated.com/papers/rlhf-diversity/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2310.06452"><img src="../../docs/assets/rlhf-diversity-arxiv.svg" alt="arXiv 2310.06452"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Do more helpful answers also sound more alike?

Sample several answers to the same question. A model that repeats a single good response can improve on preference tests and lose variety at the same time.

## What the fork runs

Log the fraction of unique sampled strings on training prompts before each supervised or DPO update. This compares two training stages with a cheap diversity measure and omits the original PPO arm.

**Try this.** Keep decoding fixed and measure diversity again on a different task family.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork rlhf-diversity && cd rlhf-diversity
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Change the comparison in [experiments.py](experiments.py). Start with the synthetic [preferences tasks](../../environments/preferences/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt --with torch --with numpy python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.

## Compare runs

[ifeval](../../benchmarks/ifeval/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark ifeval
grad eval --latest --limit 8 --plan
```
