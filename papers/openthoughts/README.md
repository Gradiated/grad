<sub>2025 &nbsp; / &nbsp; REASONING</sub>

# OpenThoughts

Etash Guha et al.

<p>
  <a href="https://console.gradiated.com/papers/openthoughts/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2506.04178"><img src="../../docs/assets/openthoughts-arxiv.svg" alt="arXiv 2506.04178"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What should go into a reasoning dataset?

A final number takes a handful of tokens. A detailed solution can take thousands. Training on the same number of examples can therefore mean very different amounts of compute. OpenThoughts makes the data recipe itself an experimental variable.

The adapter reads the first user and assistant turn from the public 114k release. It skips synthetic data generation. Long examples may require a larger context window.

**Try this.** Compare short and long traces at a matched token budget. Record the fraction that fit the model’s context.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork openthoughts && cd openthoughts
grad train --plan
```

Open [train.py](train.py) to change the method and [paper.toml](paper.toml) to set the budget. The [instructions environment](../../environments/instructions/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) and run `grad papers check` to test an update without a GPU.

To try real training data, inspect [the pinned open-thoughts/OpenThoughts-114k split](https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k/tree/bd093c3994fd54d2390985b66988ddf282a55eb6) and its terms. Prepare a small sample from `train`. Review `train.jsonl` before replacing [tasks.jsonl](../../environments/instructions/tasks.jsonl).

```sh
uv run prepare.py openthoughts --limit 128
cp -i train.jsonl environments/instructions/tasks.jsonl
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
