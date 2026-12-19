<sub>2024 &nbsp; / &nbsp; REASONING</sub>

# ReST-MCTS*

Dan Zhang et al.

<p>
  <a href="https://console.gradiated.com/papers/rest-mcts/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2406.03816"><img src="../../docs/assets/rest-mcts-arxiv.svg" alt="arXiv 2406.03816"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Which branch deserves the next rollout?

A promising first step can look bad after one unlucky continuation. An exploration bonus lets a less visited branch compete for the next sample.

## What the fork runs

Start with two ways to finish a calculation. An upper confidence bound picks which one to try again. Train on the branch with the higher success rate, breaking ties in favor of the reference. At least one continuation has to be correct.

**Try this.** Change the exploration coefficient and count visits to each branch.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork rest-mcts && cd rest-mcts
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [worked-math tasks](../../environments/worked-math/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.

## Compare runs

[gsm8k](../../benchmarks/gsm8k/), [math500](../../benchmarks/math500/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark gsm8k
grad eval --latest --limit 8 --plan
```
