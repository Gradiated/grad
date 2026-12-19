# Dr. GRPO

Which change keeps wrong answers shorter?

Train four policies on the same math problems. Remove length normalization and reward scaling separately, then together. Check whether shorter answers come at the expense of accuracy.

<p>
  <a href="http://127.0.0.1:3000/paper-projects.html?paper=dr-grpo#fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad" align="middle"></a>
  &nbsp;&nbsp;<a href="https://arxiv.org/abs/2503.20783">arXiv:2503.20783</a>
</p>

## Quickstart

Design preview. The badge opens the local Gradiated console mock. The paper commands and automatic setup below are proposed. This branch only runs the CPU check at the end of this guide.

### 1. Install Grad and fork the paper

```sh
brew install gradiated/tap/grad
grad papers fork dr-grpo
cd dr-grpo
```

The fork would fetch the latest code, math environment and benchmarks into one editable folder and record the source commit for reruns.

### 2. Preview the training plan

Sign in to Grad Cloud and review the training settings and estimated cost before starting either run.

```sh
grad login
grad train --plan
```

To use your own GPU, skip sign-in and run `grad train --local --plan` to check your device and preview the downloads.

### 3. Train GRPO and Dr. GRPO

Compare both methods on the same math problems using Qwen3.5-2B with LoRA. Follow both runs in the console.

```sh
grad train
```

If you chose local training, run `grad train --local`. Grad would set up Python, cache the model and data, and save results in `.grad/runs/`.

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

## Working CPU check

From the repository root with Python 3.11 or newer, run `python3 papers/dr-grpo/train.py`. This calculates per-token coefficients on a correct 128-token answer and an incorrect 512-token answer. Double `max_tokens` in [project.toml](project.toml) and rerun. The coefficients for **Fixed length only** and **Dr. GRPO** should halve. The other two rows should stay unchanged. No model is trained.
