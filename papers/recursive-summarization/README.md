<sub>2021 &nbsp; / &nbsp; INSTRUCTION TUNING</sub>

# Recursively Summarizing Books

Jeff Wu et al.

<p>
  <a href="https://console.gradiated.com/papers/recursive-summarization/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2109.10862"><img src="../../docs/assets/recursive-summarization-arxiv.svg" alt="arXiv 2109.10862"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What survives a second round of summarization?

A chapter summary becomes the input to the next summarizer. If the first one drops the departure time, the second has no way to recover it.

## What the fork runs

Two levels of supervised examples teach section and parent summaries. The short passages use supplied child summaries and omit human ranking.

**Try this.** Feed generated child summaries to the parent and look for facts lost at the boundary.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork recursive-summarization && cd recursive-summarization
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [summaries tasks](../../environments/summaries/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
