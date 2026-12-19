<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING</sub>

# The Entropy Mechanism

Ganqu Cui et al.

<p>
  <a href="https://console.gradiated.com/papers/entropy-mechanism/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2505.22617"><img src="../../docs/assets/entropy-mechanism-arxiv.svg" alt="arXiv 2505.22617"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Which updates make the next answer more predictable?

A likely token with a large positive advantage gets pushed in a direction the policy already favors. Estimate which positions contribute most to that tendency and remove a small fraction.

## What the fork runs

A Clip-Cov style mask ranks sampled tokens by the centered product of log probability and advantage. Sample statistics approximate distribution-level covariance.

**Try this.** Measure the next batch’s mean token surprise with and without masking.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork entropy-mechanism && cd entropy-mechanism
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
