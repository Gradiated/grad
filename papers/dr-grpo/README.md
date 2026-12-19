<h1 align="center">Dr. GRPO</h1>
<h3 align="center">Why does GRPO go easier on longer wrong answers?</h3>

<p align="center">
  <a href="http://127.0.0.1:3000/paper-projects.html?paper=dr-grpo#fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad" align="middle"></a>
  &nbsp;&nbsp;<a href="https://arxiv.org/abs/2503.20783">arXiv:2503.20783</a>
  &nbsp;·&nbsp;<a href="https://github.com/sail-sg/understand-r1-zero">Authors’ code</a>
  &nbsp;·&nbsp;<a href="#quickstart">Quickstart</a>
</p>

<p align="center">
  <img src="../../docs/assets/dr-grpo-length.svg" alt="With equal negative advantages, a 400-token mistake gets one quarter of the per-token penalty of a 100-token mistake under GRPO. Dr. GRPO gives each token the same weight at either length." width="840">
</p>

A model makes the same mistake in 100 tokens and again in 400. Give both answers the same negative advantage. GRPO divides by each answer’s length, so every token in the longer answer gets just a quarter of the penalty. Dr. GRPO uses the same divisor for both.

[Zichen Liu and colleagues](https://arxiv.org/abs/2503.20783) found that wrong answers grew especially long during training. In [Figure 8](https://arxiv.org/pdf/2503.20783#page=15), the two variants that removed length normalization produced shorter responses. Both also beat standard GRPO on average benchmark accuracy.

**Can a 2B model make shorter mistakes without losing correct answers?** Fork the experiment to test that on [MATH500](../../benchmarks/math500/), then try it on your own problems.

## Quickstart

> **Preview** · The fork button opens the local mock. The commands below show the proposed workflow. Training and evaluation are still in development.

### 1. Install Grad and fork the paper

```sh
brew install gradiated/tap/grad
grad papers fork dr-grpo
cd dr-grpo
```

Start with [train.py](train.py) for the math, [project.toml](project.toml) for the settings or the [math environment](../../environments/math-reasoning/) to change how answers are graded.

### 2. Preview the training plan

Sign in to Grad Cloud to review the model, training settings and estimated cost.

```sh
grad login
grad train --plan
```

Using your own GPU? Skip sign-in and run `grad train --local --plan` to check your device and preview downloads.

### 3. Train GRPO and Dr. GRPO

```sh
grad train
```

Follow both runs in the console. For local training, use `grad train --local` and inspect the results in `.grad/runs/`.

## Which change matters?

Dr. GRPO also changes how it scores a group of answers. Both methods subtract the group’s mean reward. GRPO then divides by the group’s standard deviation. Dr. GRPO skips that step.

To isolate the effect of length, compare **GRPO** with **Fixed length only** in [project.toml](project.toml). Then compare **Center only** with **Dr. GRPO**. Does the effect survive when you turn reward scaling off?

| Variant | Divide by | Scale by reward standard deviation |
| --- | --- | --- |
| GRPO | Response length | Yes |
| Fixed length only | Token budget | Yes |
| Center only | Response length | No |
| Dr. GRPO | Token budget | No |

## What to measure

Start with accuracy on all 500 problems. Then look at **the problems both models got wrong**. Comparing lengths on that same set keeps a change in problem difficulty from looking like a change in verbosity.

- **Check for cutoffs.** Count answers that hit the token limit. A shorter answer can still be an unfinished one.
- **Test transfer.** Run the same checkpoints on [GSM8K](../../benchmarks/gsm8k/). Does the gap shrink on elementary arithmetic?
- **Share a counterexample.** Link your fork and commit, include the model, seeds and token budget, and show one problem where the two methods behaved differently. Include both answers alongside the aggregate scores.

## Changes from the paper

The Grad experiment uses Qwen3.5-2B with LoRA, MATH training problems and a 1,024-token limit. The authors used Qwen2.5-1.5B and a mix of ASDiv, MATH and AIME problems for Figure 8.

The default run checks the setup. The [`figure-8` profile](project.toml) compares all four variants across three seeds. We haven’t measured this adaptation yet.
