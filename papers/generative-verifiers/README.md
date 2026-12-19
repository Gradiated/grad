<sub>2024 &nbsp; / &nbsp; REASONING</sub>

# Generative Verifiers

Lunjun Zhang et al.

<p>
  <a href="https://console.gradiated.com/papers/generative-verifiers/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2408.15240"><img src="../../docs/assets/generative-verifiers-arxiv.svg" alt="arXiv 2408.15240"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can a verifier explain its verdict?

“Wrong” gives a single training target. Writing the calculation that contradicts a proposed solution gives the model several more tokens to learn from. The verdict comes at the end.

The verifier writes a reference calculation before judging two candidate solutions. These are synthetic critiques. A solver benchmark alone cannot evaluate this model.

**Try this.** Swap the order and predict the verdict first. Compare held-out verdict accuracy on problems with new numbers.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork generative-verifiers && cd generative-verifiers
grad train --plan
```

Open [train.py](train.py) to change the method and [paper.toml](paper.toml) to set the budget. The [worked-math environment](../../environments/worked-math/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) and run `grad papers check` to test an update without a GPU.

Run `grad train` with a Grad SDK key to train in the cloud. For a local GPU use `grad local up -d`, `grad train --local --plan`, then `grad train --local`. The driver saves the plan and export references under `.grad/runs/`. Keep the terminal open.

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt python train.py --check`.
