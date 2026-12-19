<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# Weak-to-Strong Generalization

Collin Burns et al.

<p>
  <a href="https://console.gradiated.com/papers/weak-to-strong/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2312.09390"><img src="../../docs/assets/weak-to-strong-arxiv.svg" alt="arXiv 2312.09390"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can the student beat the labels it was given?

A weak judge might use a shortcut such as “choose the shorter answer.” A stronger model can bring prior knowledge about when that shortcut fails. Keep the clean labels hidden from the weak training arm.

## What the fork runs

The weak supervisor is a length heuristic on balanced answer order. The clean arm uses the supplied rankings. These test label quality without a separate pretrained weak language model.

**Try this.** Evaluate both on pairs where the longer answer is correct. Compare with the heuristic itself.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork weak-to-strong && cd weak-to-strong
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Change the comparison in [experiments.py](experiments.py). Start with the synthetic [preferences tasks](../../environments/preferences/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
