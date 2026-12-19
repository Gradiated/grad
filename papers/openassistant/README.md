<sub>2023 &nbsp; / &nbsp; INSTRUCTION TUNING</sub>

# OpenAssistant Conversations

Andreas Köpf et al.

<p>
  <a href="https://console.gradiated.com/papers/openassistant/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2304.07327"><img src="../../docs/assets/openassistant-arxiv.svg" alt="arXiv 2304.07327"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Which parts of a conversation should the model learn to write?

The user asks a question. An assistant answers. Both messages are needed to understand the exchange, but only the second should contribute to the answer loss. OpenAssistant adds another choice because one question can have several replies.

The OASST1 adapter joins root questions to direct assistant replies. It skips deleted records and leaves deeper branches for a follow-up experiment.

**Try this.** Keep one reply per root. Does reducing repeated prompts change the model’s style?

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork openassistant && cd openassistant
grad train --plan
```

Open [train.py](train.py) to change the method and [paper.toml](paper.toml) to set the budget. The [instructions environment](../../environments/instructions/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) and run `grad papers check` to test an update without a GPU.

To try real training data, inspect [the pinned OpenAssistant/oasst1 split](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/fdf72ae0827c1cda404aff25b6603abec9e3399b) and its terms. Prepare a small sample from `train`. Review `train.jsonl` before replacing [tasks.jsonl](../../environments/instructions/tasks.jsonl).

```sh
uv run prepare.py oasst --limit 128
cp -i train.jsonl environments/instructions/tasks.jsonl
grad train --plan
```

Run `grad train` with a Grad SDK key to train in the cloud. For a local GPU use `grad local up -d`, `grad train --local --plan`, then `grad train --local`. The driver saves the plan and export references under `.grad/runs/`. Keep the terminal open.

## Compare runs

[ifeval](../../benchmarks/ifeval/), [truthfulqa_mc1](../../benchmarks/truthfulqa_mc1/), [mmlu](../../benchmarks/mmlu/)

These are small-model transfer checks. They use Grad’s decoding settings and graders. They cannot establish the paper’s reported scores. Import the benchmark once per workspace, then preview the same questions for every export. Replace `--plan` with `--wait` to run the evaluation.

```sh
grad datasets import benchmark ifeval
grad eval --latest --limit 8 --plan
```

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt python train.py --check`.
