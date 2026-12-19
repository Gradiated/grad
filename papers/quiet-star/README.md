<sub>2024 &nbsp; / &nbsp; REASONING</sub>

# Quiet-STaR

Eric Zelikman et al.

<p>
  <a href="https://console.gradiated.com/papers/quiet-star/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2403.09629"><img src="../../docs/assets/quiet-star-arxiv.svg" alt="arXiv 2403.09629"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Does thinking first make the next words easier to predict?

Suppose you know how a paragraph ends. Ask for a thought halfway through and score the same ending with and without that thought. The change in likelihood tells you whether the thought helped.

## What the fork runs

The fork samples a thought at one boundary and gives it the change in answer log probability as an advantage. The paper’s parallel attention masks and learned mixing head are omitted.

**Try this.** Move the boundary to the middle of the worked solution. Track how often the thought makes the ending less likely.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork quiet-star && cd quiet-star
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
