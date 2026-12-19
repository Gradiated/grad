<sub>2023 &nbsp; / &nbsp; REASONING</sub>

# Math-Shepherd

Peiyi Wang et al.

<p>
  <a href="https://console.gradiated.com/papers/math-shepherd/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2312.08935"><img src="../../docs/assets/math-shepherd-arxiv.svg" alt="arXiv 2312.08935"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## How would you grade one step without a teacher?

Pause halfway through a solution. If a student can still reach the answer from that point, the prefix may be useful. Try several continuations before labeling it.

## What the fork runs

Sample completions of successive sentence prefixes and use any success as the process label. This trains a step judge and stops before policy reinforcement.

**Try this.** Require a majority of correct continuations and compare the resulting labels.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork math-shepherd && cd math-shepherd
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [worked-math tasks](../../environments/worked-math/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
