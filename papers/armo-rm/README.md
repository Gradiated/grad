<sub>2024 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# ArmoRM

Haoxiang Wang et al.

<p>
  <a href="https://console.gradiated.com/papers/armo-rm/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2406.12845"><img src="../../docs/assets/armo-rm-arxiv.svg" alt="arXiv 2406.12845"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can a question decide which reward matters most?

One reviewer values usefulness, another privacy. A gate can learn how much to trust each signal by seeing which combinations predict the winning answer.

## What the fork runs

A two-way gate learns from pair rankings using fixed attribute labels. The probability of a verbal routing token supplies the mixture weight. The original model also learns attribute heads.

**Try this.** Reverse the preference on high-utility pairs and inspect the routing probabilities.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork armo-rm && cd armo-rm
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [feedback tasks](../../environments/feedback/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt --with torch --with numpy python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
