<sub>2025 &nbsp; / &nbsp; REASONING</sub>

# rStar-Math

Xinyu Guan et al.

<p>
  <a href="https://console.gradiated.com/papers/rstar-math/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2501.04519"><img src="../../docs/assets/rstar-math-arxiv.svg" alt="arXiv 2501.04519"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Would you rather rank two steps or assign each one a grade?

A partly correct step is hard to score in isolation. If one prefix leads to more successful answers than the other, we can still learn their relative order.

## What the fork runs

A process preference judge compares two supplied branches by rollout success. Ties are explicit. Code execution and multi-round tree construction are omitted.

**Try this.** Keep only large value gaps and measure how much training data survives.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork rstar-math && cd rstar-math
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [worked-math tasks](../../environments/worked-math/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
