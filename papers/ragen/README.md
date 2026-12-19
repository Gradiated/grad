<sub>2025 &nbsp; / &nbsp; AGENT TRAINING</sub>

# RAGEN

Zihan Wang et al.

<p>
  <a href="https://console.gradiated.com/papers/ragen/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2504.20073"><img src="../../docs/assets/ragen-arxiv.svg" alt="arXiv 2504.20073"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can a short game teach recovery from a wrong move?

Going right twice is enough to reach two. Going left first changes which goals are still reachable. Training on the whole path lets the first move share credit for where the player ends up.

## What the fork runs

A three-turn line game uses group-relative trajectory rewards and skips groups with no reward variation. This isolates stateful training from the larger game suite.

**Try this.** Extend the move limit by two. How many successful paths now include a reversal?

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork ragen && cd ragen
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [line-world tasks](../../environments/line-world/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
