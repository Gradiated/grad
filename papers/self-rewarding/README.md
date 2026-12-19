<sub>2024 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# Self-Rewarding Language Models

Weizhe Yuan et al.

<p>
  <a href="https://console.gradiated.com/papers/self-rewarding/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2401.10020"><img src="../../docs/assets/self-rewarding-arxiv.svg" alt="arXiv 2401.10020"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can a model improve using its own verdicts?

Ask the current model for a new answer. Then give it the much easier job of comparing two answers. A preference update changes both the writer and the next judge.

## What the fork runs

Each step compares a new completion with a supplied candidate. The same evolving model scores both and learns a DPO preference against its initial weights. Prompt synthesis is omitted.

**Try this.** Freeze the judge at the initial weights and measure how often the winner changes.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork self-rewarding && cd self-rewarding
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [preferences tasks](../../environments/preferences/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt --with torch --with numpy python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.

## Compare runs

[ifeval](../../benchmarks/ifeval/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark ifeval
grad eval --latest --limit 8 --plan
```
