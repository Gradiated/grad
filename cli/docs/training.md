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
