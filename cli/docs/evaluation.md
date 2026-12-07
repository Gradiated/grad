# Evaluate and inspect results

Use `grad commands evals plan --json` to discover the inputs for a cost estimate
and `grad commands evals create --json` for starting an evaluation.

```sh
grad evals list --limit 10 --json
grad evals get EVAL_ID --by-scorer --json
grad evals outputs EVAL_ID --failed-only --limit 10 --json
grad evals results EVAL_ID --model MODEL --limit 10 --json
grad evals failures EVAL_ID --threshold 0.8 --limit 10 --json
```

For CSV, use the matching `grad_evals_results` tool. Pin model versions when
comparing runs or reproducing a regression.

```sh
printf '%s\n' '{"id":"EVAL_ID","limit":10}' |
  grad tools call grad_evals_results --input - --format csv
```
