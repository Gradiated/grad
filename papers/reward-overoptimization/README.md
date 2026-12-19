<sub>2022 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# Reward Overoptimization

Leo Gao et al.

<p>
  <a href="https://console.gradiated.com/papers/reward-overoptimization/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2210.10760"><img src="../../docs/assets/reward-overoptimization-arxiv.svg" alt="arXiv 2210.10760"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can more samples make the chosen answer worse?

A grader that rewards elaborate formatting may like the longest answer in the group. With more attempts, the model gets more chances to impress that grader while missing the answer.

## What the fork runs

Compare best-of-one with best-of-four using a deliberately imperfect proxy. Track the selected answer’s math reward separately, then fit that answer. Both scores are rules in place of neural reward models.

**Try this.** Remove the length bonus and inspect the gap between the proxy and the verifier.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork reward-overoptimization && cd reward-overoptimization
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Change the comparison in [experiments.py](experiments.py). Start with the synthetic [math-reasoning tasks](../../environments/math-reasoning/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.

## Compare runs

[math500](../../benchmarks/math500/), [gsm8k](../../benchmarks/gsm8k/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark math500
grad eval --latest --limit 8 --plan
```
