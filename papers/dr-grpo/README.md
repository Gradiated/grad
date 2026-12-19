<sub>2025 &nbsp; / &nbsp; REINFORCEMENT LEARNING</sub>

# GRPO Done Right (Dr. GRPO)

Dr. GRPO keeps **long mistakes** from getting a lighter penalty per token.

Liu et al. · Sea AI Lab · [Authors’ code](https://github.com/sail-sg/understand-r1-zero)

<p>
  <a href="http://127.0.0.1:3000/paper-projects.html?paper=dr-grpo#fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2503.20783"><img src="../../docs/assets/dr-grpo-arxiv.svg" alt="arXiv 2503.20783"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Why do wrong answers get longer?

Imagine a model makes the same mistake in 100 tokens and again in 400. GRPO divides the penalty by the answer length. With the same penalty, each token in the longer answer gets only a quarter of the weight. Dr. GRPO divides by a fixed token budget, so both answers get the same weight per token.

The other change is how Dr. GRPO compares answers to the same question. It subtracts the average reward and skips the division by the group’s standard deviation.

```diff
- advantage = (reward - group_mean) / group_std
+ advantage = reward - group_mean

- token_weight = advantage / response_length
+ token_weight = advantage / max_tokens
```

In [Figure 8](https://arxiv.org/pdf/2503.20783#page=15), the two variants that used a fixed divisor produced shorter answers. Both also beat GRPO on average benchmark accuracy.

**Does that hold for a 2B model?** Compare GRPO and Dr. GRPO on the same [MATH500](../../benchmarks/math500/) problems. Look for shorter mistakes without a drop in accuracy.

## Quickstart

> **Preview** · The badge opens the local mock. The paper commands below are still in development.

### 1. Install Grad and fork the paper

```sh
brew install gradiated/tap/grad
grad papers fork dr-grpo
cd dr-grpo
```

Edit the [loss](train.py), [training settings](project.toml) or [math environment](../../environments/math-reasoning/) in your checkout.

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

## When to use it

Try Dr. GRPO when your model spends more and more tokens on problems it still gets wrong. Track correct and incorrect answers separately. A single average can hide which answers are getting longer.

## Benchmarks

- **[MATH500](../../benchmarks/math500/)** · Score all 500 problems. Then compare answer lengths on the problems both models missed, so the two averages cover the same questions.
- **[GSM8K](../../benchmarks/gsm8k/)** · Test the same checkpoints on grade-school math. Does the difference shrink on easier questions?

Check how often each model hits the token limit. A shorter answer can still be an unfinished one.

## Models and datasets

The Grad experiment uses Qwen3.5-2B with LoRA, MATH training problems and a 1,024-token limit. The authors used Qwen2.5-1.5B and a mix of ASDiv, MATH and AIME problems for Figure 8.

The default run checks the setup. The [`figure-8` profile](project.toml) compares all four variants across three seeds. We haven’t measured this adaptation yet.

## Which change matters?

Compare the first two rows to isolate the effect of length. Repeat with the last two rows to see if the effect holds when reward scaling is off.

| Variant | Divide by | Scale by reward standard deviation |
| --- | --- | --- |
| GRPO | Response length | Yes |
| Fixed length only | Token budget | Yes |
| Center only | Response length | No |
| Dr. GRPO | Token budget | No |

If you find a counterexample, share the question and both answers alongside the scores. Include a link to your fork, the commit, seeds and token budget so someone else can try it.
