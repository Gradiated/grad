<sub>2024 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# Contrastive Preference Optimization

Haoran Xu et al.

<p>
  <a href="https://console.gradiated.com/papers/cpo/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2401.08417"><img src="../../docs/assets/cpo-arxiv.svg" alt="arXiv 2401.08417"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can one changed word teach a translator?

“The door is open” and “The door is closed” are both fluent. Only one translates the source correctly. CPO trains the preferred translation and directly penalizes the competing one.

The small English–French pairs illustrate the reference-free objective. Grad’s bundled graders do not implement the paper’s WMT evaluation. Supply a translation evaluation separately.

**Try this.** Replace the fluent mistranslations with nonsense. Check whether the model still catches subtle changes in meaning.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork cpo && cd cpo
grad train --plan
```

Open [train.py](train.py) to change the method and [paper.toml](paper.toml) to set the budget. The [translation-pairs environment](../../environments/translation-pairs/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) and run `grad papers check` to test an update without a GPU. This objective also loads PyTorch.

Run `grad train` with a Grad SDK key to train in the cloud. For a local GPU use `grad local up -d`, `grad train --local --plan`, then `grad train --local`. The driver saves the plan and export references under `.grad/runs/`. Keep the terminal open.

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt --with numpy --with torch python train.py --check`.
