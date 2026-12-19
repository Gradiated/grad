<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# RRHF

Hongyi Yuan et al.

<p>
  <a href="https://console.gradiated.com/papers/rrhf/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2304.05302"><img src="../../docs/assets/rrhf-arxiv.svg" alt="arXiv 2304.05302"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## When should a ranking loss stop pushing?

Suppose a reviewer prefers A and the model already scores A above B. The ranking penalty can stop there. A separate imitation term still teaches A. If the model swaps their order, the ranking term turns back on.

Each example uses a two-answer ranking. The paper also compared larger candidate lists.

**Try this.** Remove the imitation term. Inspect how often a correctly ordered pair now contributes no gradient.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork rrhf && cd rrhf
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

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt --with numpy --with torch python train.py --check`.
