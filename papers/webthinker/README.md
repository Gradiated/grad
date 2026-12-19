<sub>2025 &nbsp; / &nbsp; AGENT TRAINING</sub>

# WebThinker

Xiaoxi Li et al.

<p>
  <a href="https://console.gradiated.com/papers/webthinker/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2504.21776"><img src="../../docs/assets/webthinker-arxiv.svg" alt="arXiv 2504.21776"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What makes a useful research note?

A report that names the right person without evidence is difficult to audit. Compare two drafts that differ in whether the source supports their claim.

## What the fork runs

This is a draft preference update over local evidence. It uses constructed negatives and omits the online navigation and report-generation loop.

**Try this.** Replace the mismatched name with a subtler error in the month.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork webthinker && cd webthinker
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [search tasks](../../environments/search/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt --with torch --with numpy python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
