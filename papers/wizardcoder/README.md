<sub>2023 &nbsp; / &nbsp; DATA GENERATION</sub>

# WizardCoder

Ziyang Luo et al.

<p>
  <a href="https://console.gradiated.com/papers/wizardcoder/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2306.08568"><img src="../../docs/assets/wizardcoder-arxiv.svg" alt="arXiv 2306.08568"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can a small coding exercise grow a second constraint?

Ask for a function, then ask what should happen for an empty list. A rewrite can turn a trivial task into a useful edge case.

## What the fork runs

The same model rewrites the instruction and attempts a solution. Generated code is training text only. Review it before using it as a reference.

**Try this.** Ask for an explicit input example in the rewrite and inspect whether the answer handles it.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork wizardcoder && cd wizardcoder
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [code-edits tasks](../../environments/code-edits/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
