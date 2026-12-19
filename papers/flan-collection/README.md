<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING</sub>

# The Flan Collection

Shayne Longpre et al.

<p>
  <a href="https://console.gradiated.com/papers/flan-collection/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2301.13688"><img src="../../docs/assets/flan-collection-arxiv.svg" alt="arXiv 2301.13688"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can a task teach something in reverse?

Given “January” as the answer, many questions would work. One is “What month starts the year?” Swapping inputs and outputs gives the model a second task, but the reverse direction can be ambiguous.

This isolates input inversion. The paper also studied task balancing, prompt diversity and mixtures of zero-shot and few-shot examples.

**Try this.** Remove inversions for ambiguous outputs such as “yes.” Keep them for outputs that identify the question more precisely.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork flan-collection && cd flan-collection
grad train --plan
```

Open [train.py](train.py) to change the method and [paper.toml](paper.toml) to set the budget. The [instructions environment](../../environments/instructions/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) and run `grad papers check` to test an update without a GPU.

To try real training data, inspect [the pinned databricks/databricks-dolly-15k split](https://huggingface.co/datasets/databricks/databricks-dolly-15k/tree/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a) and its terms. Prepare a small sample from `train`. Review `train.jsonl` before replacing [tasks.jsonl](../../environments/instructions/tasks.jsonl).

```sh
uv run prepare.py dolly --limit 128
cp -i train.jsonl environments/instructions/tasks.jsonl
grad train --plan
```

Run `grad train` with a Grad SDK key to train in the cloud. For a local GPU use `grad local up -d`, `grad train --local --plan`, then `grad train --local`. The driver saves the plan and export references under `.grad/runs/`. Keep the terminal open.

## Compare runs

[arc_challenge](../../benchmarks/arc_challenge/), [boolq](../../benchmarks/boolq/), [mmlu](../../benchmarks/mmlu/), [hellaswag](../../benchmarks/hellaswag/), [winogrande](../../benchmarks/winogrande/), [arc_easy](../../benchmarks/arc_easy/), [openbookqa](../../benchmarks/openbookqa/), [commonsense_qa](../../benchmarks/commonsense_qa/)

These are small-model transfer checks. They use Grad’s decoding settings and graders. They cannot establish the paper’s reported scores. Import the benchmark once per workspace, then preview the same questions for every export. Replace `--plan` with `--wait` to run the evaluation.

```sh
grad datasets import benchmark arc_challenge
grad eval --latest --limit 8 --plan
```

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt python train.py --check`.
