<sub>2025 &nbsp; / &nbsp; AGENT TRAINING</sub>

# ReTool

Jiazhan Feng et al.

<p>
  <a href="https://console.gradiated.com/papers/retool/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2504.11536"><img src="../../docs/assets/retool-arxiv.svg" alt="arXiv 2504.11536"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## When is it worth calling a calculator?

A wrong expression can give a perfectly accurate number for the wrong question. Score the final answer and train the decisions on both sides of the tool call.

## What the fork runs

The policy gets one calculator call with a bounded grammar in place of a Python interpreter. Only generated tokens receive policy gradients.

**Try this.** Compare the first expression with the reference calculation even on successful answers.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork retool && cd retool
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [arithmetic-tool tasks](../../environments/arithmetic-tool/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.

## Compare runs

[gsm8k](../../benchmarks/gsm8k/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark gsm8k
grad eval --latest --limit 8 --plan
```
