<sub>2023 &nbsp; / &nbsp; DATA GENERATION</sub>

# WizardLM

Can Xu et al.

<p>
  <a href="https://console.gradiated.com/papers/wizardlm/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2304.12244"><img src="../../docs/assets/wizardlm-arxiv.svg" alt="arXiv 2304.12244"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can you make a dataset harder without changing its subject?

“List three cities” is easy. “List three coastal cities in different countries, ordered by population” requires several decisions. WizardLM turns that edit into a data generation step, then trains on answers to the revised instructions.

This fork uses one round of constraint addition. The same small model writes the tasks and the answers. Review whether the new constraints are satisfiable.

**Try this.** Change the rewrite prompt to require a second reasoning step. Compare the resulting tasks side by side.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork wizardlm && cd wizardlm
grad train --plan
```

Open [train.py](train.py) to change the method and [paper.toml](paper.toml) to set the budget. The [instructions environment](../../environments/instructions/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) and run `grad papers check` to test an update without a GPU.

To try real training data, inspect [the pinned tatsu-lab/alpaca split](https://huggingface.co/datasets/tatsu-lab/alpaca/tree/dce01c9b08f87459cf36a430d809084718273017) and its terms. Prepare a small sample from `train`. Review `train.jsonl` before replacing [tasks.jsonl](../../environments/instructions/tasks.jsonl).

```sh
uv run prepare.py alpaca --limit 128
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
