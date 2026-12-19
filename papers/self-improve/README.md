<sub>2022 &nbsp; / &nbsp; REINFORCEMENT LEARNING</sub>

# Large Language Models Can Self-Improve

Jiaxin Huang et al.

<p>
  <a href="https://console.gradiated.com/papers/self-improve/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2210.11610"><img src="../../docs/assets/self-improve-arxiv.svg" alt="arXiv 2210.11610"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can agreement stand in for an answer key?

Ask the same question five times. If three attempts reach 42, train on the paths that got there. The answer key stays out of the selection rule. That also means a confident majority can teach the same mistake repeatedly.

This run groups boxed final answers by text. It uses the reference only for reporting accuracy.

**Try this.** Require four votes instead of three. Count how many wrong majorities you remove and how much data you lose.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork self-improve && cd self-improve
grad train --plan
```

Open [train.py](train.py) to change the method and [paper.toml](paper.toml) to set the budget. The [math-reasoning environment](../../environments/math-reasoning/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) and run `grad papers check` to test an update without a GPU.

To try real training data, inspect [the pinned openai/gsm8k split](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) and its terms. Prepare a small sample from `train`. Review `train.jsonl` before replacing [tasks.jsonl](../../environments/math-reasoning/tasks.jsonl).

```sh
uv run prepare.py gsm8k --limit 128
cp -i train.jsonl environments/math-reasoning/tasks.jsonl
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

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt python train.py --check`.
