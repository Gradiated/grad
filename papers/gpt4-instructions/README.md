<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING</sub>

# Instruction Tuning with GPT-4

Baolin Peng et al.

<p>
  <a href="https://console.gradiated.com/papers/gpt4-instructions/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2304.03277"><img src="../../docs/assets/gpt4-instructions-arxiv.svg" alt="arXiv 2304.03277"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What if you keep the questions and change the teacher?

Two teachers can answer the same instruction with different levels of detail. Holding the question fixed lets you study what the student picks up from the answer alone. The paper released GPT-4 responses to an existing instruction set.

Use the pinned Alpaca GPT-4 conversion for teacher targets. The small starter file only checks that the training loop works.

**Try this.** Prepare `alpaca` and `gpt4` separately. Match prompts before training and compare responses to the same held-out questions.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork gpt4-instructions && cd gpt4-instructions
grad train --plan
```

Open [train.py](train.py) to change the method and [paper.toml](paper.toml) to set the budget. The [instructions environment](../../environments/instructions/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) and run `grad papers check` to test an update without a GPU.

To try real training data, inspect [the pinned vicgalle/alpaca-gpt4 split](https://huggingface.co/datasets/vicgalle/alpaca-gpt4/tree/f7e3ded725cb81e8e564e32feb12860f376f2b51) and its terms. Prepare a small sample from `train`. Review `train.jsonl` before replacing [tasks.jsonl](../../environments/instructions/tasks.jsonl).

```sh
uv run prepare.py gpt4 --limit 128
cp -i train.jsonl environments/instructions/tasks.jsonl
grad train --plan
```

Run `grad train` with a Grad SDK key to train in the cloud. For a local GPU use `grad local up -d`, `grad train --local --plan`, then `grad train --local`. The driver saves the plan and export references under `.grad/runs/`. Keep the terminal open.

## Compare runs

[ifeval](../../benchmarks/ifeval/), [truthfulqa_mc1](../../benchmarks/truthfulqa_mc1/), [mmlu](../../benchmarks/mmlu/)

These are small-model transfer checks. They use Grad’s decoding settings and graders. They cannot establish the paper’s reported scores. Import the benchmark once per workspace, then preview the same questions for every export. Replace `--plan` with `--wait` to run the evaluation.

```sh
grad datasets import benchmark ifeval
grad eval --latest --limit 8 --plan
```

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt python train.py --check`.
