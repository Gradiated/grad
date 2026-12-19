<sub>2021 &nbsp; / &nbsp; INSTRUCTION TUNING</sub>

# T0

Victor Sanh et al.

<p>
  <a href="https://console.gradiated.com/papers/t0/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2110.08207"><img src="../../docs/assets/t0-arxiv.svg" alt="arXiv 2110.08207"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## How much does the wording of a prompt matter?

“Is this true?” and “Choose yes or no” can ask for the same decision. T0 trains on several ways of asking, then tests on tasks left out of training. One useful result is the spread between prompt wordings.

The fork applies three templates to each example. It uses a small decoder-only model in place of the original encoder-decoder.

**Try this.** Keep the number of updates fixed and replace all three templates with one. Compare the worst-performing wording.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork t0 && cd t0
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

[boolq](../../benchmarks/boolq/), [winogrande](../../benchmarks/winogrande/), [hellaswag](../../benchmarks/hellaswag/), [arc_challenge](../../benchmarks/arc_challenge/)

These are small-model transfer checks. They use Grad’s decoding settings and graders. They cannot establish the paper’s reported scores. Import the benchmark once per workspace, then preview the same questions for every export. Replace `--plan` with `--wait` to run the evaluation.

```sh
grad datasets import benchmark boolq
grad eval --latest --limit 8 --plan
```

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt python train.py --check`.
