<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# Safe RLHF

Josef Dai et al.

<p>
  <a href="https://console.gradiated.com/papers/safe-rlhf/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2310.12773"><img src="../../docs/assets/safe-rlhf-arxiv.svg" alt="arXiv 2310.12773"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## When should the model give up a little utility?

If a policy keeps exceeding its cost allowance, the next update should care more about cost. A multiplier turns the size of that overshoot into pressure on the next decision.

## What the fork runs

A constrained two-action policy uses fixed helpfulness and privacy labels and an adaptive multiplier. The fork replaces separately trained reward and cost models with those labels.

**Try this.** Tighten the cost allowance and track the multiplier over several updates.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork safe-rlhf && cd safe-rlhf
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [feedback tasks](../../environments/feedback/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt --with torch --with numpy python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
