<sub>2024 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# ORPO

Jiwoo Hong et al.

<p>
  <a href="https://console.gradiated.com/papers/orpo/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2403.07691"><img src="../../docs/assets/orpo-arxiv.svg" alt="arXiv 2403.07691"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What if the preferred answer becomes less likely too?

A model can widen a gap by lowering the probability of both answers. ORPO still asks it to imitate the chosen response. A second term compares the answers’ odds, so the rejected response influences the same update.

The implementation uses length-normalized log probabilities and computes the log odds without a reference model.

**Try this.** Set the odds term’s weight to zero. Compare that supervised baseline with the combined loss.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork orpo && cd orpo
grad train --plan
```

Open [train.py](train.py) to change the method and [paper.toml](paper.toml) to set the budget. The [preferences environment](../../environments/preferences/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) and run `grad papers check` to test an update without a GPU. This objective also loads PyTorch.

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

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt --with numpy --with torch python train.py --check`.
