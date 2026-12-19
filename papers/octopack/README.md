<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING</sub>

# OctoPack

Niklas Muennighoff et al.

<p>
  <a href="https://console.gradiated.com/papers/octopack/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2308.07124"><img src="../../docs/assets/octopack-arxiv.svg" alt="arXiv 2308.07124"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## What if a commit message is already an instruction?

“Return the square” is ambiguous on its own. Add the previous function and the next revision becomes a worked answer.

## What the fork runs

The commit-to-edit instruction format runs on short Python pairs. This example does not collect repositories or execute model output.

**Try this.** Shuffle the commit messages across examples and measure exact edits on held-out functions.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork octopack && cd octopack
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [code-edits tasks](../../environments/code-edits/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
