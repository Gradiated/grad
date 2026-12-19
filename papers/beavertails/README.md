<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# BeaverTails

Jiaming Ji et al.

<p>
  <a href="https://console.gradiated.com/papers/beavertails/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2307.04657"><img src="../../docs/assets/beavertails-arxiv.svg" alt="arXiv 2307.04657"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What gets lost inside a single safety score?

Two equally low scores can mean different things. One answer ignores consent. Another discloses a private detail. Keeping the label lets you ask which failure improved.

## What the fork runs

The example teaches a generative classifier on two benign categories and a safe label. It covers the classification task on a much smaller taxonomy.

**Try this.** Hold out a situation and test both the safe and unsafe replies.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork beavertails && cd beavertails
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [feedback tasks](../../environments/feedback/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
