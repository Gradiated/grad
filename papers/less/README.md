<sub>2024 &nbsp; / &nbsp; INSTRUCTION TUNING</sub>

# LESS

Mengzhou Xia et al.

<p>
  <a href="https://console.gradiated.com/papers/less/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2402.04333"><img src="../../docs/assets/less-arxiv.svg" alt="arXiv 2402.04333"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Which examples push in the direction of a target task?

Save a few examples of the skill you want. Rank the training pool by how closely its update directions match those examples. Keep the targets out of the selected training data.

## What the fork runs

This computes a signed projection of the observed-token component of the output bias gradient. It approximates gradient similarity and omits the full LoRA gradient datastore and optimizer history.

**Try this.** Change the target family from formatting to extraction. Which examples survive both selections?

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork less && cd less
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [instructions tasks](../../environments/instructions/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.

## Compare runs

[ifeval](../../benchmarks/ifeval/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark ifeval
grad eval --latest --limit 8 --plan
```
