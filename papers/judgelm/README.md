<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# JudgeLM

Lianghui Zhu et al.

<p>
  <a href="https://console.gradiated.com/papers/judgelm/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2310.17631"><img src="../../docs/assets/judgelm-arxiv.svg" alt="arXiv 2310.17631"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Does the judge prefer the first answer?

Put the better answer first, then repeat the same question with the answers reversed. A judge that always picks A now gets exactly half right. Training on both orderings makes position a poor shortcut.

This is binary verdict training on preference pairs. The original judges also predicted richer scores and explanations.

**Try this.** Hold out several pairs and score both orderings. Count how often the verdict follows the answer when it moves.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork judgelm && cd judgelm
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

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt python train.py --check`.
