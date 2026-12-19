<sub>2023 &nbsp; / &nbsp; AGENT TRAINING</sub>

# Toolformer

Timo Schick et al.

<p>
  <a href="https://console.gradiated.com/papers/toolformer/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2302.04761"><img src="../../docs/assets/toolformer-arxiv.svg" alt="arXiv 2302.04761"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## How can the model tell whether a tool helped?

Hide the last number in a calculation. Compare how surprising that number is with and without a calculator result. A useful call makes the rest of the text easier to predict.

## What the fork runs

For supplied candidate expressions, score the answer with the result, with the call alone and with neither. Keep calls that clear the loss-improvement threshold. The calculator grammar replaces arbitrary tools.

**Try this.** Raise the minimum gain and count how many calls survive.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork toolformer && cd toolformer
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
