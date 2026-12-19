<sub>2025 &nbsp; / &nbsp; REASONING</sub>

# s1

Niklas Muennighoff et al.

<p>
  <a href="https://console.gradiated.com/papers/s1/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2501.19393"><img src="../../docs/assets/s1-arxiv.svg" alt="arXiv 2501.19393"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What does a reasoning trace teach beyond the answer?

Two students get the same answer key. One also sees where a solver paused, checked a calculation and changed course. The s1 training data keeps that work. Here the trace goes between thinking tags before the final response.

This covers supervised trace tuning on s1K. The separate inference-time budget forcing experiment needs a decoding controller. Check context length before using long traces.

**Try this.** Strip the thinking span from each target. Compare accuracy and answer length at the same decoding limit.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork s1 && cd s1
grad train --plan
```

Open [train.py](train.py) to change the method and [paper.toml](paper.toml) to set the budget. The [worked-math environment](../../environments/worked-math/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) and run `grad papers check` to test an update without a GPU.

To try real training data, inspect [the pinned simplescaling/s1K split](https://huggingface.co/datasets/simplescaling/s1K/tree/278d72baaa2b887a7e76a70a0ae254a5a45536e4) and its terms. Prepare a small sample from `train`. Review `train.jsonl` before replacing [tasks.jsonl](../../environments/worked-math/tasks.jsonl).

```sh
uv run prepare.py s1k --limit 128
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
