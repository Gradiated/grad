<sub>2023 &nbsp; / &nbsp; PREFERENCE LEARNING</sub>

# Fine-Grained Human Feedback

Zeqiu Wu et al.

<p>
  <a href="https://console.gradiated.com/papers/fine-grained-rlhf/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2306.01693"><img src="../../docs/assets/fine-grained-rlhf-arxiv.svg" alt="arXiv 2306.01693"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Which part of an answer needs a correction?

A review that says “missing consent” tells the writer where to intervene. An overall thumbs down leaves that work to the writer.

## What the fork runs

Train a critique and a revision with explicit error categories. These are whole-reply annotations in place of the paper’s span-level reward networks.

**Try this.** Remove the issue label from the revision prompt. Does the revision still fix the problem?

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork fine-grained-rlhf && cd fine-grained-rlhf
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [feedback tasks](../../environments/feedback/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
