<sub>2021 &nbsp; / &nbsp; AGENT TRAINING</sub>

# WebGPT

Reiichiro Nakano et al.

<p>
  <a href="https://console.gradiated.com/papers/webgpt/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2112.09332"><img src="../../docs/assets/webgpt-arxiv.svg" alt="arXiv 2112.09332"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can a reader check where an answer came from?

A one-word answer gives the reader little to check. A supporting quote makes a mistake visible and gives a reviewer something concrete to assess.

## What the fork runs

Train the browsing demonstration stage with search actions and quoted evidence from a tiny local corpus. Human ranking and web browsing are outside this example.

**Try this.** Remove the quote from half the targets and measure exact citation recall.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork webgpt && cd webgpt
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [search tasks](../../environments/search/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
