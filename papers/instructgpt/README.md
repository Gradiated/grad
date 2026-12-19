<sub>2022 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# InstructGPT

Long Ouyang et al.

<p>
  <a href="https://console.gradiated.com/papers/instructgpt/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2203.02155"><img src="../../docs/assets/instructgpt-arxiv.svg" alt="arXiv 2203.02155"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## How do you teach a model which answer a person would pick?

A good answer to “one word, please” may be a terrible answer to “explain why.” The reward model sees the question alongside each answer. It learns from the gap between two scores for the same question.

## What the fork runs

This is the pairwise reward fitting stage. A language model scores each candidate by the log probability of a positive verdict. The fork omits human collection, a separate scalar head and the PPO policy stage.

**Try this.** Reverse one pair and inspect the change in its score gap.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork instructgpt && cd instructgpt
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [preferences tasks](../../environments/preferences/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt --with torch --with numpy python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
