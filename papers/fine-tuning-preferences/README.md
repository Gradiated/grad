<sub>2019 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# Fine-Tuning Language Models from Human Preferences

Daniel M. Ziegler et al.

<p>
  <a href="https://console.gradiated.com/papers/fine-tuning-preferences/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/1909.08593"><img src="../../docs/assets/fine-tuning-preferences-arxiv.svg" alt="arXiv 1909.08593"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## How far should feedback move the model?

A policy can make a preferred answer more likely while falling far out of character elsewhere. A penalty for drifting from the initial policy competes with the feedback.

## What the fork runs

A small offline policy update uses signed feedback and a sampled log-ratio penalty on supplied pairs. It omits online human labeling and PPO rollout collection.

**Try this.** Increase the penalty and measure the change in log odds on held-out pairs.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork fine-tuning-preferences && cd fine-tuning-preferences
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [preferences tasks](../../environments/preferences/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt --with torch --with numpy python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
