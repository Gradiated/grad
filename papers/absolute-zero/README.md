<sub>2025 &nbsp; / &nbsp; AGENT TRAINING</sub>

# Absolute Zero

Andrew Zhao et al.

<p>
  <a href="https://console.gradiated.com/papers/absolute-zero/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2505.03335"><img src="../../docs/assets/absolute-zero-arxiv.svg" alt="arXiv 2505.03335"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can a solver make its own homework?

Start from an expression the model knows how to write. Ask for a variation and let a calculator supply the answer. The next round can reuse the new problem.

## What the fork runs

The proposer mutates seed expressions in a restricted arithmetic language. A solver learns from executable results through supervised updates. This covers task generation and verification, without joint self-play RL.

**Try this.** Track the number of unique valid problems over rounds. Remove the seed after round one.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork absolute-zero && cd absolute-zero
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
