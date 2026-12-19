<sub>2024 &nbsp; / &nbsp; INSTRUCTION TUNING</sub>

# Aya

Ahmet Üstün et al.

<p>
  <a href="https://console.gradiated.com/papers/aya/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2402.07827"><img src="../../docs/assets/aya-arxiv.svg" alt="arXiv 2402.07827"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Does another language help with the same instruction?

A model can know the days of the week and still miss a request written in German. Parallel questions let you separate the two skills.

## What the fork runs

Two equal-budget runs use English alone or four languages. The multilingual set is tiny and the English transfer benchmark cannot measure multilingual quality.

**Try this.** Hold out a fifth language and write parallel test questions.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork aya && cd aya
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Change the comparison in [experiments.py](experiments.py). Start with the synthetic [multilingual tasks](../../environments/multilingual/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.

## Compare runs

[ifeval](../../benchmarks/ifeval/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark ifeval
grad eval --latest --limit 8 --plan
```
