<sub>2025 &nbsp; / &nbsp; AGENT TRAINING</sub>

# Memory-R1

Sikuan Yan et al.

<p>
  <a href="https://console.gradiated.com/papers/memory-r1/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2508.19828"><img src="../../docs/assets/memory-r1-arxiv.svg" alt="arXiv 2508.19828"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Which detail belongs in memory?

After a meeting moves, a note that says only “Monday” can be worse than no note. A later question lets us score the note through its effect on the answer.

## What the fork runs

A shared policy writes a note and answers a follow-up. Both turns must contain the updated fact. The original conversation remains visible, and there is no persistent external store or separate reader.

**Try this.** Train only the writer by selecting its segment. Test updates that reverse a previous fact.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork memory-r1 && cd memory-r1
grad train --plan
grad papers check
```

Open [train.py](train.py) to change the method. Start with the synthetic [memory tasks](../../environments/memory/tasks.jsonl) and replace them before drawing conclusions. The example uses Qwen3.5-2B and a short training budget. It does not reproduce the published scores.

Install [uv](https://docs.astral.sh/uv/) for the offline check. To run from Python with the fork’s dependencies, use `uv run --with-requirements requirements.txt python train.py --check`. Review the total budget in [paper.toml](paper.toml) before using `grad train` with a Grad SDK key. For a local GPU use `grad local up -d`, `grad train --local --plan` and `grad train --local`.
