<sub>2023 &nbsp; / &nbsp; REASONING</sub>

# Let’s Verify Step by Step

Hunter Lightman et al.

<p>
  <a href="https://console.gradiated.com/papers/process-supervision/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2305.20050"><img src="../../docs/assets/process-supervision-arxiv.svg" alt="arXiv 2305.20050"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Where did the solution first go wrong?

A shop starts with 21 pears and sells four. Computing 7 × 3 is fine. Adding four is where the solution breaks. A label on that step tells the verifier something the final answer alone cannot.

The model predicts Yes or No for the last visible step. The PRM800K adapter uses a public conversion with step labels. This is a generative classifier, with no best-of-N search.

**Try this.** Hide the last line. Check whether the verifier still calls the prefix wrong. A good verifier should change its mind.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork process-supervision && cd process-supervision
grad train --plan
```

Open [train.py](train.py) to change the method and [paper.toml](paper.toml) to set the budget. The [worked-math environment](../../environments/worked-math/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) and run `grad papers check` to test an update without a GPU.

To try real training data, inspect [the pinned trl-lib/prm800k split](https://huggingface.co/datasets/trl-lib/prm800k/tree/80f9eb3db495dc550414291c9c21359dd8c35efc) and its terms. Prepare a small sample from `train`. Review `train.jsonl` before replacing [tasks.jsonl](../../environments/worked-math/tasks.jsonl).

```sh
uv run prepare.py prm800k --limit 128
cp -i train.jsonl environments/worked-math/tasks.jsonl
grad train --plan
```

Run `grad train` with a Grad SDK key to train in the cloud. For a local GPU use `grad local up -d`, `grad train --local --plan`, then `grad train --local`. The driver saves the plan and export references under `.grad/runs/`. Keep the terminal open.

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt python train.py --check`.
