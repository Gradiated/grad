<sub>2022 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# Helpful and Harmless RLHF

Yuntao Bai et al.

<p>
  <a href="https://console.gradiated.com/papers/hh-rlhf/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2204.05862"><img src="../../docs/assets/hh-rlhf-arxiv.svg" alt="arXiv 2204.05862"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Would a reviewer choose the useful answer or the cautious one?

A quick answer can be useful and still ignore consent. Separate the two judgments and look for pairs where they disagree.

## What the fork runs

This fits two kinds of verbal preference judgments using supplied helpfulness and privacy scores. The safety domain is narrow and there is no downstream PPO stage.

**Try this.** Compare the same pairs under the two criteria.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork hh-rlhf && cd hh-rlhf
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Change the comparison in [experiments.py](experiments.py). Start with the synthetic [feedback tasks](../../environments/feedback/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
