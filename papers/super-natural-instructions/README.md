<sub>2022 &nbsp; / &nbsp; INSTRUCTION TUNING</sub>

# Super-NaturalInstructions

Yizhong Wang et al.

<p>
  <a href="https://console.gradiated.com/papers/super-natural-instructions/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2204.07705"><img src="../../docs/assets/super-natural-instructions-arxiv.svg" alt="arXiv 2204.07705"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What information belongs in a task definition?

“Return a label” leaves a lot open. Naming the category and specifying what the output should contain gives the model a rule it can apply across examples. The useful test is a task whose definition it has never read before.

The fork creates a definition from each task category. Dolly supplies labeled categories for a small transfer experiment.

**Try this.** Remove the category name but keep the output instruction. Measure which part was doing the work.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork super-natural-instructions && cd super-natural-instructions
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

[boolq](../../benchmarks/boolq/), [arc_easy](../../benchmarks/arc_easy/), [ifeval](../../benchmarks/ifeval/)

These are small-model transfer checks. They use Grad’s decoding settings and graders. They cannot establish the paper’s reported scores. Import the benchmark once per workspace, then preview the same questions for every export. Replace `--plan` with `--wait` to run the evaluation.

```sh
grad datasets import benchmark boolq
grad eval --latest --limit 8 --plan
```

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt python train.py --check`.
