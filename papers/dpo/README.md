<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# Direct Preference Optimization

Rafael Rafailov et al.

<p>
  <a href="https://console.gradiated.com/papers/dpo/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2305.18290"><img src="../../docs/assets/dpo-arxiv.svg" alt="arXiv 2305.18290"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What can you learn from two answers to one question?

Suppose the prompt asks for a one-word answer. A reviewer picks “Paris” over a paragraph. DPO measures how the odds of those two answers change relative to the starting model. The starting odds matter. If the model already favored “Paris” ten to one, keeping that ratio earns no improvement.

The fork uses the initial trainer weights as its reference. Try the helpfulness split from Anthropic for a public preference task used in DPO.

**Try this.** Run `grad train --experiment beta --plan`. Compare β values of 0.01, 0.1 and 0.5. Which one moves the odds furthest?

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork dpo && cd dpo
grad train --plan
```

Open [train.py](train.py) to change the method and [paper.toml](paper.toml) to set the budget. The [preferences environment](../../environments/preferences/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) and run `grad papers check` to test an update without a GPU. This objective also loads PyTorch.

To try real training data, inspect [the pinned Anthropic/hh-rlhf split](https://huggingface.co/datasets/Anthropic/hh-rlhf/tree/09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa) and its terms. Prepare a small sample from `train`. Review `train.jsonl` before replacing [tasks.jsonl](../../environments/preferences/tasks.jsonl).

```sh
uv run prepare.py hh-helpful --limit 128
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

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt --with numpy --with torch python train.py --check`. Edit the named runs in [experiments.py](experiments.py).
