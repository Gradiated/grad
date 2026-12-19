<sub>2024 &nbsp; / &nbsp; REASONING</sub>

# OmegaPRM

Liangchen Luo et al.

<p>
  <a href="https://console.gradiated.com/papers/automatic-process-supervision/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2406.06592"><img src="../../docs/assets/automatic-process-supervision-arxiv.svg" alt="arXiv 2406.06592"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can you locate the first mistake with fewer samples?

If a solution has sixteen steps, checking every prefix can be expensive. Probe the midpoint and use the success of its continuations to choose the next half.

## What the fork runs

A binary search probes the supplied erroneous trace for a drop in recoverability. This is the boundary search inside OmegaPRM, without a global tree of candidates.

**Try this.** Compare the number of sampled prefixes with a linear scan. Increase the rollout count to check if the boundary moves.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork automatic-process-supervision && cd automatic-process-supervision
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [worked-math tasks](../../environments/worked-math/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
