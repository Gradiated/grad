<sub>2025 &nbsp; / &nbsp; REASONING</sub>

# LIMO

Yixin Ye et al.

<p>
  <a href="https://console.gradiated.com/papers/limo/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2502.03387"><img src="../../docs/assets/limo-arxiv.svg" alt="arXiv 2502.03387"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## How much reasoning can a small set of solutions teach?

One solution checks its work and explains a false start. Another gets to the answer in two lines. Counting examples treats them as equal, even though they expose very different reasoning moves.

Use the public LIMO solutions for the closer experiment. The starter selection takes eight long traces. Length alone cannot reproduce the authors’ curation process.

**Try this.** Compare the long traces against eight random solutions. Match total training tokens as closely as possible.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork limo && cd limo
grad train --plan
```

Open [train.py](train.py) to change the method and [paper.toml](paper.toml) to set the budget. The [worked-math environment](../../environments/worked-math/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) and run `grad papers check` to test an update without a GPU.

To try real training data, inspect [the pinned GAIR/LIMO split](https://huggingface.co/datasets/GAIR/LIMO/tree/b60f4462da9d927930b9c9bd43399cf875564416) and its terms. Prepare a small sample from `train`. Review `train.jsonl` before replacing [tasks.jsonl](../../environments/worked-math/tasks.jsonl).

```sh
uv run prepare.py limo --limit 128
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

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt python train.py --check`.
