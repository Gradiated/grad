<sub>2025 &nbsp; / &nbsp; AGENT TRAINING</sub>

# Search-R1

Bowen Jin et al.

<p>
  <a href="https://console.gradiated.com/papers/search-r1/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2503.09516"><img src="../../docs/assets/search-r1-arxiv.svg" alt="arXiv 2503.09516"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can the right answer teach a model what to search for?

A name hidden in a note is hard to guess and easy to look up. Give credit for the final name and the model gets a signal on the query it wrote a turn earlier.

## What the fork runs

Two turns share one reward. Grad masks the retrieved note. The search engine here is a repeatable four-document word index.

**Try this.** Add a distracting note that shares the bridge name. Count good queries as well as right answers.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork search-r1 && cd search-r1
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [search tasks](../../environments/search/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
