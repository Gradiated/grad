<sub>2025 &nbsp; / &nbsp; AGENT TRAINING</sub>

# ReSearch

Mingyang Chen et al.

<p>
  <a href="https://console.gradiated.com/papers/research-rl/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2503.19470"><img src="../../docs/assets/research-rl-arxiv.svg" alt="arXiv 2503.19470"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What happens when search becomes a step in the solution?

An answer can be correct even after a useless search. Reward the search format separately and you can see which skill is improving.

## What the fork runs

One search action and one answer get a combined format and outcome reward. The fork uses local notes and a short action grammar.

**Try this.** Set the format weight to zero and compare the fraction of valid search actions.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork research-rl && cd research-rl
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [search tasks](../../environments/search/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
