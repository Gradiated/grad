# Working in this fork

- Read README.md and paper.toml. The editable method lives in train.py. Add named keyword arguments in experiments.py or write a loop using the functions in training.py. Keep experiments.py importable without side effects. Keep a baseline when testing a change.
- Use `--experiment NAME` on check, train and eval --latest to keep separate comparisons. Run `grad train --plan --json` for a static plan. Python entrypoints use the installed grad CLI for planning. Run `grad papers check` to exercise local code on synthetic inputs after reviewing it.
- Replace training tasks in environments/ or select a different environment in paper.toml. Keep held-out benchmark data out of training.
- Check the target and total trainer cap before training. Run only within the user's budget. Evaluation and sampling by external services can have separate costs.
- Preview the last complete comparison with `grad eval --latest --limit 8 --plan --json`. Check the models, dataset version and sampler budget before using `--wait`.
- Share the source commit, grad.lock, settings and exact artifact versions. Never commit credentials or private tasks.
