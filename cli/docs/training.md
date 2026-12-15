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

For a metrics chart in an MCP client with Apps support, call `grad_runs_metrics` with `{"id":"RUN_ID","max_points":200}`. The CLI accepts the same input and can write it as CSV:

```sh
printf '%s\n' '{"id":"RUN_ID","max_points":200}' |
  grad tools call grad_runs_metrics --input - --format csv
```

Use `grad runs view RUN_ID --no-open` to print the console URL. To publish a version without promoting it, run `grad deploy RUN_ID --no-promote`. Use `grad deploy --help` for the version, smoke state, wait and promotion options.

## Choose a local training device

On Linux, preview a direct run with a local JSONL file. The plan shows the CPU or GPU model and reports total GPU memory when available. Run the same command without `--plan` to train.

```sh
grad train --direct --dataset demo.jsonl --recipe sft --name demo --model test/tiny-qwen3 --device auto --plan
```

Use `--device cpu` or pin a visible GPU with `--device cuda:0`. The default `auto` picks the first available CUDA device and falls back to CPU. For a local queue, select the host worker's device at startup with `grad local up --native-trainer --device cuda:0`. Cloud placement is automatic.
