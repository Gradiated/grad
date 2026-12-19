# Dr. GRPO

Which change keeps wrong answers shorter?

Train four policies on the same math problems. Remove length normalization and reward scaling separately, then together. Check whether shorter answers come at the expense of accuracy.

[**⑂ Fork paper in Grad**](http://127.0.0.1:3000/paper-projects.html?paper=dr-grpo#fork) · [Paper page](http://127.0.0.1:5173/papers/dr-grpo/) · [Original paper, Figure 8](https://arxiv.org/pdf/2503.20783#page=15)

Local design preview. The first two links require the Gradiated development servers. Runs and scores are simulated.

## Changes from the paper

We use Qwen3.5-2B with LoRA and a 1,024-token limit. The authors used Qwen2.5-1.5B with a 3,000-token limit.

## What to change

[train.py](train.py) shows how token weights change. [project.toml](project.toml) sets the four variants, three seeds and shared dependencies. Try holding the reward scaling constant and changing only the loss divisor.

| Variant | Loss divisor | Scale by group standard deviation |
| --- | --- | --- |
| GRPO | Response length | Yes |
| Fixed length only | Token budget | Yes |
| Center only | Response length | No |
| Dr. GRPO | Token budget | No |

## Shared resources

Use the [math reasoning environment](../../environments/math-reasoning/) for training. Evaluate with [MATH500](../../benchmarks/math500/), then try [GSM8K](../../benchmarks/gsm8k/) to test transfer.

## Inspect locally

From the repository root, run `python papers/dr-grpo/train.py` to print the four coefficient examples. This CPU illustration performs no training.
