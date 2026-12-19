<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING</sub>

# Kimi k1.5

Kimi Team et al.

<p>
  <a href="https://console.gradiated.com/papers/kimi-k1-5/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2501.12599"><img src="../../docs/assets/kimi-k1-5-arxiv.svg" alt="arXiv 2501.12599"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can a long solution teach a shorter one?

Consider four answers to the same problem. Three are wrong. The correct one is worth keeping even if it is long. Once there are several correct answers, length becomes a useful tie-break.

## What the fork runs

This text-only run isolates a group-relative length reward with a correctness floor. It leaves out multimodal data, long-context scaling and the full training schedule.

**Try this.** Set the length weight to zero and track the length of successful solutions.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork kimi-k1-5 && cd kimi-k1-5
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [math-reasoning tasks](../../environments/math-reasoning/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.

## Compare runs

[math500](../../benchmarks/math500/), [gsm8k](../../benchmarks/gsm8k/) can check transfer to other tasks. These scores answer a different question from the original study.

```sh
grad datasets import benchmark math500
grad eval --latest --limit 8 --plan
```
