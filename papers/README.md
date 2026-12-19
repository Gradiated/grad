# Fork a paper

Start with a working training loop and change one thing. Each example isolates a post-training idea on a small model. Each fork starts with a few synthetic examples. Replace them before drawing conclusions about the method. These examples do not reproduce the published scores.

```sh
brew install gradiated/tap/grad
grad papers list
grad papers fork dr-grpo && cd dr-grpo && grad train --plan
```

Git fetches the latest Grad tree. Planning reads local files without signing in or running Python. Review the code, then run `grad papers check` with [uv](https://docs.astral.sh/uv/) installed. It exercises the update with synthetic responses and the Python SDK. The fork’s `requirements.txt` pins the published SDK used to test that revision. Examples marked `torch = true` use PyTorch for the loss.

## One paper, several experiments

The [citation index](CITATIONS.md) links to the methods and explains which studies need more infrastructure. Each paper is a folder. An experiment picks the settings and variants to compare. Each variant trains independently and exports its own checkpoint.

Inside the Dr. GRPO fork, try these in order.

```sh
grad train --plan
grad train --experiment ablation --plan
grad papers check --experiment ablation
grad train --experiment ablation
grad datasets import benchmark math500
grad eval --latest --experiment ablation --limit 8 --plan
```

The first plan compares two runs. The second isolates both changes in four runs. For a different question try `--experiment long-answers`. The top-level budget covers the whole selected experiment, including any teacher. Training runs sequentially. Results appear in `.grad/runs/`. Grad updates the per-experiment and overall latest references only after all variants export. Use `--experiment default` to retrieve the main comparison.

To add a comparison, append a section such as this to Dr. GRPO’s `paper.toml`. Names in `variants` must exist in the training code. All remaining settings inherit from the paper. You can override the model, environment, benchmarks, step count, group size, token limit and seed. The fork pulls dependencies for every experiment.

```toml
[experiments.only-length]
variants = ["grpo", "fixed-length"]
max_tokens = 512
seed = 42
```

## Bring real data

Each fork includes `uv run prepare.py --help` for public training splits pinned to a revision. The paper README recommends a compatible source where available. Review its terms, inspect the converted rows, then replace the environment’s tasks. Grad hashes the exact training file at plan time. Use a held-out evaluation split and record the dataset version, decoding settings, input hashes, seeds and checkpoints.

## Pick an experiment

| Paper | What to change |
| --- | --- |
| [DPO](dpo/) | Change how strongly a preference pair moves the model away from its starting weights. |
| [FLAN](flan/) | Hold out a whole task family and compare prompt wordings. |
| [STaR](star/) | Let the student retry a missed problem after seeing the answer. |
| [SimPO](simpo/) | Vary the gap between the scores of two responses. |
| [Constitutional AI](constitutional-ai/) | Change a principle and inspect how the model revises its own drafts. |
| [Dr. GRPO](dr-grpo/) | Separate the length divisor from reward standardization across four variants. |
| [GRPO](grpo/) | Change how many answers compete within a question. |
| [DAPO](dapo/) | Vary asymmetric clipping while resampling groups with uniform rewards. |
| [GSPO](gspo/) | Clip one importance ratio per answer. |
| [CISPO](cispo/) | Clip the weight while preserving the gradient through the token. |
| [RLOO](rloo/) | Compare each answer to the other answers in its group. |
| [VAPO](vapo/) | Change how a small tabular critic assigns credit along an answer. |
| [GKD](gkd/) | Score student rollouts with a larger teacher using sampled JSD. |
| [MiniLLM](minillm/) | Test the reverse-KL signal on student rollouts. |
| [SDFT](sdft/) | Give a frozen copy of the student a private hint. |

## Train and compare

The short examples disable extended thinking so the student can finish an answer within 256 tokens. An RL batch can be skipped if all answers in each group receive the same reward. Watch the terminal for truncation counts. Raise `max_tokens` or change the task difficulty if needed. A training step budget is an upper bound on updates.

- **Grad Cloud** requires an SDK API key in `GRADIATED_API_KEY` or an API-key profile. Run `grad train` after reviewing the total trainer cap. Keep the driver running in your terminal.
- **Your machine** uses `grad local up -d`, `grad train --local --plan` and `grad train --local`. GKD and MiniLLM load a teacher on CPU. Allow enough RAM for the teacher's weights.
- **Share your work** by committing the folder to Git after checking it for private data. Keep `grad.lock` with the original Git revision and file hashes. Each run writes its input hashes, settings and exported artifact references under `.grad/runs/`. Share the exact references and dataset version with collaborators who have workspace access.

## Continue from a result

Set `model` in `paper.toml` to an exported `name@version` in the same workspace to start from those weights with a fresh optimizer. To compare against the original baseline, keep the same base model and change only the variant. Run `grad eval --latest --limit 8 --plan` inside the fork. Grad reads the last complete set of exports in `.grad/latest.json`, checks your workspace, and previews the first benchmark in `paper.toml`. Add `--benchmark gsm8k` to switch benchmarks, or replace `--plan` with `--wait` to run. Remove the limit for the full benchmark.

## Swap one component

The fork puts the paper's method in `train.py` and settings in `paper.toml`. It copies the [shared driver](_shared/paper_runtime.py) and the selected [environments](../environments/) and [benchmarks](../benchmarks/) from the same commit.

- **Training environment** — Change `tasks.jsonl` or the reward in `environment.py`. To add a task, copy the folder, keep `load_tasks(path)` and `build(tasks)`, and set `environment` in the manifest to the new folder name. Distillation uses the task prompts and teacher scores.
- **Benchmark** — Edit the dataset and decoding defaults in `benchmark.toml`. The dataset import supplies the grader. An eval measures named models using that protocol. Command-line settings override the defaults. Pin the version with `--dataset-version` for repeated comparisons.
- **Agent workflow** — Use `--json` on list, fork, check, plan and train. Use `--source /path/to/grad` on list, fork and pull to read a local Git checkout's HEAD. Set `GRAD_PYTHON` to an interpreter with the SDK installed to skip uv.

You can also pull just the pieces you need from any directory.

```sh
grad envs pull grad/math-reasoning
grad benchmarks pull grad/math500
grad datasets import benchmark math500
grad eval --benchmark math500 --models "$MODEL" --plan
```

Set `MODEL` to a model ID or comma-separated artifact references. Replace `--plan` with `--wait` to run the eval. Evaluation costs are separate. These benchmarks use Grad samplers, sharing one per base model. Keep the terminal open. Set `GRADIATED_PROFILE=local` to evaluate artifacts in your local workspace. Use `--limit 8` for a quick check.
