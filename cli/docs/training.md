# Train and diagnose a model

```sh
grad runs plan -f recipe.yaml --json
grad train -f recipe.yaml --json
grad runs watch RUN_ID --progress-jsonl
grad runs get RUN_ID --json
grad runs examples RUN_ID --fold report --limit 10 --json
grad runs examples RUN_ID --id EXAMPLE_ID --json
grad runs metrics RUN_ID --json
grad runs events RUN_ID --json
grad runs checkpoints RUN_ID --json
grad runs deployments RUN_ID --json
```

Planning resolves defaults and estimates cost without creating a run. Use a cost cap when starting a paid run. The report fold estimates final quality. The selection fold tunes the configuration. In the shared tools, pass
`fold: "report"` for final examples and `example_id` for a single prediction.

For SFT, Grad chooses the largest multiple of 8 up to 128 that gives at least 100 optimizer steps across the requested epochs. If none does, it uses 8. With 900 training examples after the split, one epoch gives 113 steps at batch 8. Two epochs give 114 steps at batch 16. Use `--batch-size` to override the automatic choice.

Local plans show the step count and omit the duration. In JSON, `estimated_duration_s: 0` means the duration is unknown. Use `--wait` to follow training progress.

The Cloud duration estimate uses SFT throughput measured on one H100 at batch 128. Smaller batches can take longer than estimated because the same number of tokens requires more optimizer steps.

For a metrics chart in an MCP client with Apps support, call `grad_runs_metrics` with `{"id":"RUN_ID","max_points":200}`. The CLI accepts the same input and can write it as CSV:

```sh
printf '%s\n' '{"id":"RUN_ID","max_points":200}' |
  grad tools call grad_runs_metrics --input - --format csv
```

Use `grad runs view RUN_ID --no-open` to print the console URL. To publish a version without promoting it, run `grad deploy RUN_ID --no-promote`. Use `grad deploy --help` for the version, smoke state, wait and promotion options.

## Hyperparameter sweeps

Use a named workspace dataset. A mapping under `sweep` tries every combination of its lists. A sequence of mappings lets you pick pairs or define small grids separately. For example, save this as `study.yaml`.

```yaml
name: study
dataset: support
recipe: sft
model: qwen/qwen3.5-0.8b
split: {seed: 7}
sweep:
  - {adapter.rank: 8, lr: [0.0001, 0.0002]}
  - {adapter.rank: 16, lr: 0.0002}
```

Multiply the list lengths within each row and add the rows. Here rank 8 has two rates and rank 16 has one. With three training seeds the total is **(2 + 1) × 3 = 9**.

```sh
grad train -f study.yaml --seeds 42,123,999 --count
grad train -f study.yaml --seeds 42,123,999 --count --json
grad train -f study.yaml --seeds 42,123,999 --plan --max-cost-usd 9
grad train -f study.yaml --seeds 42,123,999 --max-cost-usd 9 --idempotency-key study-v1 --wait
```

- `--count` expands locally and checks that explicit file paths exist. You can count before uploading a local dataset. Sweeps reject `hf://` URLs even with `--count`. Import the dataset with `grad datasets import hf` and use its workspace name. Add `--json` to inspect `data.run_count` and `data.runs[].parameters`. Planning and submission require a named workspace dataset.
- `--plan` checks each run on one dataset snapshot without starting training. Submission repeats this check before the first create. The planner must confirm any explicit training and split seeds, including zero. If a new trial would duplicate another trial's settings and seed after defaults or rounding, Grad rejects the sweep before submission.
- `--max-cost-usd` or YAML `max_cost_usd` is the total training limit. Each run gets an equal share rounded down to whole nano-USD. A run can stop at its own cap. Unused budget stays unspent. Cloud requires a positive limit. The reported `cost_usd` includes the entire last step, even when billing stops at the cap. In JSON, `runs[].cost_usd` is `null` until the server reports a cost. An explicit zero is a known cost. Cost accumulates across attempts, so Grad keeps the highest amount the server has reported.
- `--wait` submits all runs before waiting. `--timeout` applies to the whole wait. Failed runs produce a nonzero exit. With `--json`, inspect `error.details.runs` for the latest known states, `error.details.metrics` for completed results and `error.details.warnings` for any warnings.
- Run names use the base name plus `-001`, `-002` and so on, in YAML order with the last list varying fastest. Use a base name up to 60 characters and at most 100 distinct runs.

For scoped API keys, planning requires `runs:read` and submission also requires `runs:write`. Grad needs `datasets:read` to look up the snapshot unless the run file already pins `dataset_snapshot`. Offline `--count` needs no API key.

Grad displays the server's total estimate, including a quoted zero. Cloud rounds to six decimal places. On other endpoints, a positive training estimate without a teacher or cost breakdown may come from an older planner. If the token cost rounds to that estimate at two to five decimal places but exceeds the run's share, Grad warns that training may stop early. This check leaves the estimate and spending cap unchanged.

Use `--seeds` on its own or alongside a sweep, or set a `seed` axis in the YAML. Training seeds vary example order independently of `split.seed`, which controls held-out records. If the training seed is omitted it defaults to the split seed. Swept fields override base YAML values. For example, `--seeds 1,2` overrides a YAML `seed: 5` with a warning. A conflicting command-line override such as `--set seed=5` together with `--seeds 1,2` is an error.

The summary groups completed runs by the resolved settings, including the split, and reports the selection metric's mean and sample standard deviation across training seeds. Each group shows the resolved values of the swept fields, including defaults. For `lr: auto` or `lr_scale`, the summary shows the actual learning rate as `lr`. In JSON, `data.metrics[].run_ids` lists the runs that contributed to each summary. Each run's `parameters` keeps the original sweep values. Grad reports the `learning_rate` alias as `lr` in JSON, including `--count --json`.

For DPO, the summary also shows `rule_version` and groups runs with different rules separately. For example, `auto@5` excludes blank preference responses, so it can score different pairs than `auto@2` even with the same split and learning rate.

A `null` summary value means the server did not provide a usable value for that setting. Grad uses the expanded request, including inherited settings, to keep different values in separate groups. It lists the contributing run IDs alongside incomplete or ambiguous summaries.

If a later status update omits the value for the same selection metric, Grad keeps the last reported value. An explicit `null` or a change of metric clears it. When an update identifies a selected checkpoint, Grad can reuse only a value reported for that same step.

Grad requires a run ID and status at submission. With `--wait`, a later poll that omits the status keeps the last known state and counts toward that run’s transient retry limit. Grad still records the cost, settings and artifact ID returned by the poll. An omitted artifact ID preserves the last known ID. A response with a status and a null or blank artifact ID clears it. Grad keeps the last error when a progress update omits it. An explicit `error: null` or a terminal status without an error clears it.

Omitted fields and interim nulls preserve earlier settings. A final null clears optional settings such as `max_seq_len` or `reasoning_effort`. Nulls never erase saved seeds, optimizer or adapter values, or required fields. Grad keeps each reported optimizer beta until the server supplies a new number for that position. To disable gradient clipping, set `optimizer.grad_clip: 0`.

Grad matches checkpoint evaluations by name first. It can recover a missing name when exactly one unmatched evaluation uses the reported dataset. An empty or all-null list in a progress update preserves the saved evaluations or rubric. Grad remembers changes to the evaluation limit and dataset version even while a rubric is incomplete. Only a fresh submission or a final status can confirm that `limit: null` means no limit. If the server marks a submission as a replay of an active run, Grad treats it as a progress update.

If a progress update suggests a change to a rubric rule’s kind, null placeholders leave that change unresolved. A weight reported with just the rule’s name applies to whichever kind is confirmed. A weight reported with a specific kind applies only to that kind.

Grad waits until a run completes to warn about incomplete evaluations. If the run still lacks an evaluation’s name, dataset, version, limit or complete rubric, Grad shows the individual run with a warning and excludes it from group statistics. Logger settings do not affect grouping. Lists inside recipe parameters are complete values.

Grad fills missing seeds from the checked plan. If a replay has a different default split and no explicit training seed, the training seed follows the saved split.

If the saved learning rate is missing, Grad needs the saved model, epochs, batch size, split seed and either the calibration rule version or learning rate source to summarize a run. Otherwise the result stays in `runs` only. Groups with `lr: null` stay separate from groups with a known rate. Grad compares saved settings and calibration information as well as requested rates and multipliers, treating omitted values as `lr: auto` and `lr_scale: 1`. Actual rates in an unknown-rate group can differ.

A saved seed that conflicts with an explicit request stops further submissions. Inspect the accepted run and resolve any seed mismatch before retrying. Reusing the same key replays the conflicting run.

Grad checks up to five runs at a time. If a status check fails permanently, Grad stops starting new checks and collects responses already in flight until the timeout. Of the failures received, the earliest trial in sweep order determines the exit code. Grad includes other failures and their recovery hints in the warnings (`error.details.warnings` in JSON). Other submitted runs continue on the server.

### Retrying a sweep

Grad pins the selected project or the workspace’s only project. If you have several projects, select one with `--project NAME`, `GRAD_PROJECT` or `grad.toml`. In an empty workspace, submission creates `default-project` after all plans pass and before sending the first run. The project remains if the first run fails. Neither `--count` nor `--plan` creates a project.

The plan and retry details include `project` when available. On retry, pass that name with `--project NAME` even if you have since added more projects. With an idempotency key, Grad sends the explicit name to the run planner even if the project is no longer listed. Replaying a run returns its current status and any artifact ID, even without `--wait`.

If project lookup was unavailable and you did not select a project, Grad omitted the project from the original requests. In that case the retry hint includes `--omit-project`. Use it with the original key, seeds and budget to keep the requests identical even if lookup works again. For the example above, after applying the retry hint to `study.yaml`, run

```sh
grad train -f study.yaml --seeds 42,123,999 --max-cost-usd 9 --idempotency-key study-v1 --omit-project --wait
```

`--omit-project` skips project lookup and ignores `GRAD_PROJECT` and `grad.toml`. If the workspace now has multiple projects, the server may reject a plan without an explicit project.

When you supply `--idempotency-key`, planning checks each trial against its original submission. Grad compares saved settings for accepted trials with current plans for the remaining ones. For example, an accepted `lr: auto` run at 0.0001 stays distinct from a pending 0.0002 run even if today's automatic rate is 0.0002. A new trial that would duplicate an accepted run still stops the sweep before submission. Older servers that omit `existing_run_config` compare only current plans. Estimates use current prices and defaults.

On retry, `estimated_cost_usd` quotes the full sweep at current prices. Use `estimated_new_cost_usd` for the cost of starting the remaining runs. Grad excludes trials marked `already_accepted` from that estimate and from budget warnings. An accepted run can still incur charges while it finishes. Older servers that cannot identify accepted trials count every trial as new.

If the pinned dataset expires or is deleted, you can recover a fully accepted sweep with the original key, dataset snapshot, project and settings. **For a continuation, replace `model: base@latest` with the original versioned reference** (for example `model: base@1`) from `data.model` or the retry hint. The submitted request used that version. Resolving `@latest` again requires the dataset and could select different weights.

Grad marks these runs as `replay only`. No new training starts. The CLI reports `estimated_cost_usd: null` for these runs and the sweep total because a fresh quote is unavailable. Use `cost_usd` for the recorded cost. If any trial still needs the missing dataset, preflight stops the sweep before any submissions. Older servers that hashed the resolved plan require the original data to verify a retry. If that data is gone, inspect the saved run IDs with `grad runs get RUN_ID`.

If two accepted trials have the same settings and training seed, Grad names both in a warning during planning, even without `--wait`. Retrying replays both runs. All trials remain visible in `data.runs`.

With `--wait`, Grad groups results using the settings saved with each run. If the automatic learning rate changes between attempts, the summary shows a separate group for each rate, even when you varied only the training seed. Within a group, only the first completed result for each seed contributes to each metric.

For unattended runs, supply `--idempotency-key` before starting. If you omit it, Grad generates a key. JSON output returns that key in `data.retry_key` or `error.details.retry_key`, so a process killed before printing its result can lose the generated key.

To resume a partial submission, reuse the same key, trial order, budget and settings. Copy `dataset`, `dataset_snapshot` and the versioned `model` (if present) from the retry hint into the run file. Then remove any `--dataset`, `--model` or `--set model=…` flags. Passing `--dataset` clears the snapshot, even when the name matches. These fields also appear in the JSON plan and error details. They keep the requests identical if the dataset or an `@latest` artifact advances. Changed requests can cause a conflict. Use a fresh key to start a new experiment.

For a starting artifact such as `model: base@latest`, the first plan resolves the version for the whole sweep. Subsequent plans and all submissions use the pinned ID. This works with the same permissions as planning and submitting an ordinary run.

### Sweep parameters

Supported axes are `seed`, `split.seed`, `lr` (alias `learning_rate`), `lr_scale`, `epochs`, `batch_size`, `warmup`, `schedule`, `adapter.rank`, `adapter.alpha`, `optimizer.weight_decay`, `optimizer.grad_clip`, `beta`, `temperature`, `group_size` and `kl_coef`. Recipe restrictions still apply. Sweep one learning-rate field at a time.

Use the local workspace profile for local queueing. Direct file training, registered workers, router and decision recipes, separately billed checkpoint evaluations and labeling, and `--progress-jsonl` are unavailable for sweeps.

## Choose a local training device

Preview a direct run with a local JSONL file. The plan shows the CPU or GPU model and reports total GPU memory when available. Run the same command without `--plan` to train.

```sh
grad train --local --dataset demo.jsonl --recipe sft --name demo --model test/tiny-qwen3 --device auto --plan
```

Choose `--device cpu`, `--device mps`, `--device cuda:0` or `--device rocm:0` to override automatic placement. Add `--qlora` for direct SFT with a frozen NF4 base on CUDA. After an interruption, repeat the original command with `--resume .grad/runs/<run-id>` to restore the most recent complete checkpoint into a new run. The records and resolved configuration must match.

The `local` profile starts a SQLite workspace on demand. Use `grad --profile local ui` for the dashboard or add `--no-open` to start the API for SDK clients. Set `GRAD_TRAINER_DEVICE=cuda:0` before launch to pin training to one device. The API stays available until `grad ui --stop` or shutdown.

Use `grad train --cloud` with a registered Cloud dataset for automatic placement and time and cost estimates. Import local files separately before switching to Cloud.

## Train and try a local model

```sh
grad train --local --recipe sft --model qwen/qwen3.5-0.8b --dataset ./support.jsonl --name support --plan
grad train --local --recipe sft --model qwen/qwen3.5-0.8b --dataset ./support.jsonl --name support
grad models get support --local
grad chat support --local
```

Check the estimated memory and truncation in the plan. Use `--micro-batch-tokens` to set the PyTorch chunk size independently of the optimizer batch. With the original weights installed, `grad optimize qwen/qwen3.5-0.8b --training` calibrates short PyTorch SFT batches offline. Apple Silicon users can try `--engine mlx --mlx-bits 4` for Qwen3.5 text SFT. Keep the same precision when resuming.

Use `grad models list --local` to see trained versions. Pin one with `grad models use VERSION` or follow new successful runs with `grad models use support@latest`. Existing chats retain their original version. Register an existing bundle with `grad models add support ./artifact.grad.tar.gz`. Keep the bundle in place.
