<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING</sub>

# Reasoning Beyond the Base Model?

Zhiqi Chen et al.

<p>
  <a href="https://console.gradiated.com/papers/rlvr-capacity/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2504.13837"><img src="../../docs/assets/rlvr-capacity-arxiv.svg" alt="arXiv 2504.13837"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Did training teach a solution or make it easier to sample?

Suppose the first attempt improves but one of thirty attempts already worked before training. Measuring both success rates helps distinguish a new solution from a more likely one.

## What the fork runs

This run logs empirical pass at one and at the group size on live training batches. To test the claim, compare the frozen base with its export on the same held-out prompts and much larger groups.

**Try this.** Increase group size. Count problems solved by just one of the two models.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork rlvr-capacity && cd rlvr-capacity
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
