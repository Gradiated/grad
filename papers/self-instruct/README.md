<sub>2022 &nbsp; / &nbsp; DATA GENERATION</sub>

# Self-Instruct

Yizhong Wang et al.

<p>
  <a href="https://console.gradiated.com/papers/self-instruct/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2212.10560"><img src="../../docs/assets/self-instruct-arxiv.svg" alt="arXiv 2212.10560"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## How far can a few seed instructions take you?

Start with “Sort these numbers.” Ask for another task that uses the same skill. Perhaps the model writes “Put these months in calendar order.” Now ask it to solve that new task. The new instruction and its answer become a training example.

Each round removes duplicate prompts and exact seed matches. It omits the paper’s more expensive similarity screen and separate classification pipeline.

**Try this.** Record ten generated tasks. How many teach a different skill, and how many just change the numbers?

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork self-instruct && cd self-instruct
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

[ifeval](../../benchmarks/ifeval/), [truthfulqa_mc1](../../benchmarks/truthfulqa_mc1/), [mmlu](../../benchmarks/mmlu/)

These are small-model transfer checks. They use Grad’s decoding settings and graders. They cannot establish the paper’s reported scores. Import the benchmark once per workspace, then preview the same questions for every export. Replace `--plan` with `--wait` to run the evaluation.

```sh
grad datasets import benchmark ifeval
grad eval --latest --limit 8 --plan
```

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt python train.py --check`.
