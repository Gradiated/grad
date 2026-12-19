<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING</sub>

# SFT Memorizes, RL Generalizes

Tianzhe Chu et al.

<p>
  <a href="https://console.gradiated.com/papers/sft-vs-rl/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2501.17161"><img src="../../docs/assets/sft-vs-rl-arxiv.svg" alt="arXiv 2501.17161"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What happens when the test questions look different?

One student sees worked solutions. Another tries the questions and gets credit for correct answers. Give both the same starting weights, then change the test distribution. A familiar benchmark alone cannot tell you which one transfers better.

Two runs compare SFT with GRPO on the same questions. The original study included rule-based games. This is a math transfer test. Equal steps do not imply equal sampling cost.

**Try this.** Train on GSM8K and compare both exports on GSM8K and MATH500. Report the two gaps separately.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork sft-vs-rl && cd sft-vs-rl
grad train --plan
```

Open [train.py](train.py) to change the method and [paper.toml](paper.toml) to set the budget. The [worked-math environment](../../environments/worked-math/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) and run `grad papers check` to test an update without a GPU.

To try real training data, inspect [the pinned openai/gsm8k split](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) and its terms. Prepare a small sample from `train`. Review `train.jsonl` before replacing [tasks.jsonl](../../environments/worked-math/tasks.jsonl).

```sh
uv run prepare.py gsm8k --limit 128
cp -i train.jsonl environments/worked-math/tasks.jsonl
grad train --plan
```

Run `grad train` with a Grad SDK key to train in the cloud. For a local GPU use `grad local up -d`, `grad train --local --plan`, then `grad train --local`. The driver saves the plan and export references under `.grad/runs/`. Keep the terminal open.

## Compare runs

[gsm8k](../../benchmarks/gsm8k/), [math500](../../benchmarks/math500/)

These are small-model transfer checks. They use Grad’s decoding settings and graders. They cannot establish the paper’s reported scores. Import the benchmark once per workspace, then preview the same questions for every export. Replace `--plan` with `--wait` to run the evaluation.

```sh
grad datasets import benchmark gsm8k
grad eval --latest --limit 8 --plan
```

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt python train.py --check`. Edit the named runs in [experiments.py](experiments.py).
