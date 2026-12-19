<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING</sub>

# AlpaGasus

Lichang Chen et al.

<p>
  <a href="https://console.gradiated.com/papers/alpagasus/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2307.08701"><img src="../../docs/assets/alpagasus-arxiv.svg" alt="arXiv 2307.08701"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What if half the demonstrations are dragging the model down?

A rating gives you a way to remove weak demonstrations before paying to train on them. The catch is that an automatic judge may also filter out unusual or difficult requests.

The example keeps answers rated at least 4.5. UltraFeedback provides a scored substitute for the paper’s rated Alpaca data.

**Try this.** Compare the filtered set with a random sample of the same size. This separates selection from dataset size.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork alpagasus && cd alpagasus
grad train --plan
```

Open [train.py](train.py) to change the method and [paper.toml](paper.toml) to set the budget. The [preferences environment](../../environments/preferences/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) and run `grad papers check` to test an update without a GPU.

To try real training data, inspect [the pinned HuggingFaceH4/ultrafeedback_binarized split](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized/tree/3949bf5f8c17c394422ccfab0c31ea9c20bdeb85) and its terms. Prepare a small sample from `train_prefs`. Review `train.jsonl` before replacing [tasks.jsonl](../../environments/preferences/tasks.jsonl).

```sh
uv run prepare.py ultrafeedback --limit 128
cp -i train.jsonl environments/preferences/tasks.jsonl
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
