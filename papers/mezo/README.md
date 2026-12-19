<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# MeZO

Sadhika Malladi et al.

<p>
  <a href="https://console.gradiated.com/papers/mezo/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2305.17333"><img src="../../docs/assets/mezo-arxiv.svg" alt="arXiv 2305.17333"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What can two forward evaluations tell you?

Take a tiny step in a random direction, then the same step backwards. The difference in the two losses estimates whether to follow that direction. Reusing the random seed saves storing the direction.

## What the fork runs

The fork runs a two-sided zeroth-order optimizer on a local two-feature ranking head. Grad exposes scores without direct adapter perturbations, so a separate supervised update distills the ranker’s choices. The language model itself still uses backpropagation.

**Try this.** Call the optimizer on a quadratic function and vary the perturbation size.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork mezo && cd mezo
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [preferences tasks](../../environments/preferences/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.

## Compare runs

[ifeval](../../benchmarks/ifeval/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark ifeval
grad eval --latest --limit 8 --plan
```
