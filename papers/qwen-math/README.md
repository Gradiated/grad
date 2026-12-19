<sub>2024 &nbsp; / &nbsp; REASONING</sub>

# Qwen2.5-Math

An Yang et al.

<p>
  <a href="https://console.gradiated.com/papers/qwen-math/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2409.12122"><img src="../../docs/assets/qwen-math-arxiv.svg" alt="arXiv 2409.12122"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can a model improve the examples it trains on?

Sample several solutions, rank them and teach the best one back to the model. The next batch comes from the updated model, so a good early answer can change what the learner sees later.

## What the fork runs

This isolates iterative supervised data improvement. A mathematical verifier and a length tie-break replace the learned reward model.

**Try this.** Keep all correct solutions and compare with choosing the shortest.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork qwen-math && cd qwen-math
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
