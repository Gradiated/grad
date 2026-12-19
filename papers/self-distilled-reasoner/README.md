<sub>2026 &nbsp; / &nbsp; REASONING</sub>

# Self-Distilled Reasoner

Siyan Zhao et al.

<p>
  <a href="https://console.gradiated.com/papers/self-distilled-reasoner/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2601.18734"><img src="../../docs/assets/self-distilled-reasoner-arxiv.svg" alt="arXiv 2601.18734"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What does the teacher see that the student misses?

Give the teacher a verified worked solution while the student sees just the problem. Score the tokens the student actually wrote. The two distributions now disagree exactly where the extra context changes a prediction.

## What the fork runs

A frozen copy of the starting policy gets the full solution. Grad estimates reverse KL from sampled token log probabilities.

**Try this.** Give the teacher the final answer alone and compare token efficiency.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork self-distilled-reasoner && cd self-distilled-reasoner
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
