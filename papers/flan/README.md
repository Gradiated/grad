<sub>2021 &nbsp; / &nbsp; INSTRUCTION TUNING</sub>

# FLAN

Jason W. Wei et al.

<p>
  <a href="https://console.gradiated.com/papers/flan/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2109.01652"><img src="../../docs/assets/flan-arxiv.svg" alt="arXiv 2109.01652"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can a model recognize a task it has never seen?

A sentiment classifier can learn that one column contains text and another contains a label. A language model also gets the instruction “Was this review positive?” Teaching several tasks that way lets the model use the wording when it meets a new one.

The example renders each task two ways. The original study held out entire task clusters. ARC and BoolQ give you separate question sets for a smaller transfer test.

**Try this.** Hold out one category from training. Test both a familiar wording and one that never appeared in the examples.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork flan && cd flan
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
