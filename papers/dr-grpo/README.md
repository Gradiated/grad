# Dr. GRPO

Which change keeps wrong answers shorter?

Train four policies on the same math problems. Remove length normalization and reward scaling separately, then together. Check whether shorter answers come at the expense of accuracy.

[Original paper, Figure 8](https://arxiv.org/pdf/2503.20783#page=15) · [Local quickstart preview](http://127.0.0.1:3000/paper-projects.html?paper=dr-grpo#fork)

This branch is a design preview. The CPU check below runs with Python 3.11+ and the standard library. It checks the update coefficients for a pair of sample answers. Training and benchmark runs are outside this preview. Only the quickstart link requires a local console.

## Give this to your coding agent

```text
Set up Dr. GRPO from https://github.com/Gradiated/grad on the design/dr-grpo-paper-library branch. Work in a fresh checkout and record the commit. Read papers/dr-grpo/README.md and project.toml. Include the environment and benchmark folders referenced there.

Run the local CPU check. Keep its output, change only max_tokens from 1024 to 2048 in project.toml, and rerun. Compare the four variants in a table and explain which coefficients changed. Show the diff. Keep everything local and do not start training.
```

## Get the files with Git

From a fresh directory, use Git and a POSIX shell. This creates a local branch without a hosted fork, Grad account or API key.

```sh
git clone --filter=blob:none --sparse --single-branch \
  --branch design/dr-grpo-paper-library \
  https://github.com/Gradiated/grad.git dr-grpo &&
cd dr-grpo &&
git sparse-checkout set papers/dr-grpo environments/math-reasoning \
  benchmarks/math500 benchmarks/gsm8k &&
git switch -c my-dr-grpo
```

## Check the four variants

```sh
python3 papers/dr-grpo/train.py
```

The example uses a correct 128-token answer and an incorrect 512-token answer. Double `max_tokens` in [project.toml](project.toml) and rerun. The coefficients for **Fixed length only** and **Dr. GRPO** should halve. The other two rows should stay unchanged. Use `git diff` to see your edit.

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
