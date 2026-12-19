<sub>2020 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# Learning to Summarize from Human Feedback

Nisan Stiennon et al.

<p>
  <a href="https://console.gradiated.com/papers/summarize-feedback/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2009.01325"><img src="../../docs/assets/summarize-feedback-arxiv.svg" alt="arXiv 2009.01325"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Can an accurate summary lose to a fluent mistake?

The club sold ten tickets online and two at the door. A summary that says ten tickets sold sounds perfectly natural. Put it beside the correct account and the missing two tickets become the training signal.

## What the fork runs

The fork trains an order-balanced comparison judge on short passages. It stops before reward optimization and human evaluation.

**Try this.** Swap the order at evaluation time and count how often the verdict changes.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork summarize-feedback && cd summarize-feedback
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [summaries tasks](../../environments/summaries/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
