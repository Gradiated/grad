<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING</sub>

# LIMA

Chunting Zhou et al.

<p>
  <a href="https://console.gradiated.com/papers/lima/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2305.11206"><img src="../../docs/assets/lima-arxiv.svg" alt="arXiv 2305.11206"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## How much can a handful of good answers teach?

If a model already knows the capital of France, a demonstration can teach it when to stop after “Paris.” LIMA asks how far carefully selected demonstrations can take a pretrained model. Which answers you keep becomes the experiment.

The included examples are short and synthetic. For a closer run, supply curated conversations from the LIMA training split under its access terms.

**Try this.** Replace half the concise answers with long ones. Does verbosity spread to unrelated questions?

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork lima && cd lima
grad train --plan
```

Open [train.py](train.py) to change the method and [paper.toml](paper.toml) to set the budget. The [instructions environment](../../environments/instructions/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) and run `grad papers check` to test an update without a GPU.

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
