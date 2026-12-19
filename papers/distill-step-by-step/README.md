<sub>2023 &nbsp; / &nbsp; REASONING</sub>

# Distilling Step-by-Step

Cheng-Yu Hsieh et al.

<p>
  <a href="https://console.gradiated.com/papers/distill-step-by-step/fork"><img src="../../docs/assets/fork-with-grad.svg" alt="Fork with Grad"></a>
  <a href="https://arxiv.org/abs/2305.02301"><img src="../../docs/assets/distill-step-by-step-arxiv.svg" alt="arXiv 2305.02301"></a>
  <a href="#quickstart"><img src="../../docs/assets/quickstart.svg" alt="Quickstart"></a>
</p>

## Should a student always have to show its work?

Give the same problem two labels. One is the answer, the other is a teacher’s explanation. A short prefix tells the student which one to produce. At test time you can ask for just the prediction.

The example uses a causal model and worked math solutions as a substitute for the paper’s classification and reasoning datasets.

**Try this.** Remove the explanation examples. At the same number of updates, compare answer-only accuracy.

## Quickstart

```sh
brew install gradiated/tap/grad
grad papers fork distill-step-by-step && cd distill-step-by-step
grad train --plan
```

Open [train.py](train.py) to change the method and [paper.toml](paper.toml) to set the budget. The [worked-math environment](../../environments/worked-math/) starts with synthetic examples. Install [uv](https://docs.astral.sh/uv/) and run `grad papers check` to test an update without a GPU.

To try real training data, inspect [the pinned openai/gsm8k split](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866) and its terms. Prepare a small sample from `train`. Review `train.jsonl` before replacing [tasks.jsonl](../../environments/worked-math/tasks.jsonl).

```sh
uv run prepare.py gsm8k --limit 128
cp -i train.jsonl environments/worked-math/tasks.jsonl
grad train --plan
```

Run `grad train` with a Grad SDK key to train in the cloud. For a local GPU use `grad local up -d`, `grad train --local --plan`, then `grad train --local`. The driver saves the plan and export references under `.grad/runs/`. Keep the terminal open.

## Compare runs

[gsm8k](../../benchmarks/gsm8k/), [math500](../../benchmarks/math500/)

These are small-model transfer checks. They use Grad’s decoding settings and graders. They cannot establish the paper’s reported scores. Import the benchmark once per workspace, then preview the same questions for every export. Replace `--plan` with `--wait` to run the evaluation.

```sh
grad datasets import benchmark gsm8k
grad eval --latest --limit 8 --plan
```

## Edit the Python

Import `train` from [train.py](train.py) to use your own trainer and tasks. To exercise your edits with synthetic responses inside the fork, run `uv run --with-requirements requirements.txt python train.py --check`.
