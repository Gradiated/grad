# Dr. GRPO

Which change keeps wrong answers shorter?

Train four policies on the same math problems. Remove length normalization and reward scaling separately, then together. Check whether shorter answers come at the expense of accuracy.

<p>
  <a href="http://127.0.0.1:3000/paper-projects.html?paper=dr-grpo#fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad" align="middle"></a>
  &nbsp;&nbsp;<a href="https://arxiv.org/abs/2503.20783">arXiv:2503.20783</a>
</p>

## Local quickstart

Design preview. The link opens the local Gradiated console mock. The paper commands and automatic setup below are proposed. This branch only runs the CPU check at the end of this guide.

```sh
grad papers fork dr-grpo
cd dr-grpo
grad train --local
```

The fork would fetch the latest paper code, the math environment and both benchmark definitions into an editable directory. Grad would record the source commit for reruns. No account or hosted environment is needed.

On the first run, Grad would check the GPU, set up an isolated Python environment and cache weights and datasets locally. To preview the setup and downloads before training, run `grad train --local --plan`.

The quick test compares GRPO and Dr. GRPO for 16 steps each on one seed. Use it to check the pipeline. Inspect the metrics and saved weights under `.grad/runs/`, edit `project.toml` and rerun to compare changes.

To test each change separately, preview the longer comparison first. The Figure 8 profile runs all four variants at 240 steps with three seeds each. It is a small-model adaptation.

```sh
grad train --local --profile figure-8 --plan
grad train --local --profile figure-8
```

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
