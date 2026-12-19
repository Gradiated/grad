<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING</sub>

# Beyond the 80/20 Rule

Shenzhi Wang et al.

<p>
  <a href="https://console.gradiated.com/papers/high-entropy/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2506.01939"><img src="../../docs/assets/high-entropy-arxiv.svg" alt="arXiv 2506.01939"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Which tokens deserve a gradient?

After a common prefix, some continuations are nearly unanimous. Others take different paths. Count how often each path appears to estimate the uncertainty at that fork.

## What the fork runs

Estimate next-token entropy empirically across sampled answers with identical prefixes. Retain the highest-entropy fifth of positions per answer. This sparse estimate differs from exact full-vocabulary entropy.

**Try this.** Double the number of completions and inspect how many prefixes have more than one continuation.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork high-entropy && cd high-entropy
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
