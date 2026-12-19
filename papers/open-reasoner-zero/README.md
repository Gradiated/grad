<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING</sub>

# Open-Reasoner-Zero

Jingcheng Hu et al.

<p>
  <a href="https://console.gradiated.com/papers/open-reasoner-zero/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2503.24290"><img src="../../docs/assets/open-reasoner-zero-arxiv.svg" alt="arXiv 2503.24290"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What changes if you stop comparing siblings?

A correct answer still carries information when all its siblings are correct. A critic can ask how well the policy usually does from this prefix, even when the current group has no contrast.

## What the fork runs

This is a PPO update with unit discount and unit GAE decay. A running table of prefix returns stands in for a learned neural critic. There is no reference penalty.

**Try this.** Inspect a prefix shared by several answers and watch its baseline change.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork open-reasoner-zero && cd open-reasoner-zero
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [math-reasoning tasks](../../environments/math-reasoning/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.

## Compare runs

[math500](../../benchmarks/math500/), [gsm8k](../../benchmarks/gsm8k/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark math500
grad eval --latest --limit 8 --plan
```
