<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# AlpacaFarm

Yann Dubois et al.

<p>
  <a href="https://console.gradiated.com/papers/alpacafarm/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2305.14387"><img src="../../docs/assets/alpacafarm-arxiv.svg" alt="arXiv 2305.14387"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## How much does the simulated reviewer matter?

Ask one reviewer to value precision and another to prefer brevity. On a question with a strict format they may agree, even if they disagree about nearly everything else.

## What the fork runs

Three rubric prompts simulate an annotator pool with the same frozen model. The majority choice trains a preference-filtered student. All candidates are supplied.

**Try this.** Try a single reviewer and measure disagreement after swapping the candidates.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork alpacafarm && cd alpacafarm
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [preferences tasks](../../environments/preferences/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.

## Compare runs

[ifeval](../../benchmarks/ifeval/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark ifeval
grad eval --latest --limit 8 --plan
```
