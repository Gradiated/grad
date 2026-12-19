# GSM8K

Evaluate arithmetic reasoning on 1,319 held-out grade-school word problems. Score one greedy answer per problem and report the fraction correct.

## Protocol

Use the Grad GSM8K benchmark import with its default prompt and answer check. Pin the resulting dataset version. Generate at most 1,024 tokens per problem with temperature zero. Compare models on exactly the same questions.

## Run an evaluation

Import the dataset once. From this directory, plan the eval, then remove the plan flag to run it. Set MODEL to a catalog ID or an exported name@version. Use a comma-separated pair for a comparison.

```sh
grad datasets import benchmark gsm8k
grad eval --benchmark . --models "$MODEL" --plan
grad eval --benchmark . --models "$MODEL" --wait
```

Edit [benchmark.toml](benchmark.toml) to change decoding. Use `--dataset-version` for repeat comparisons. The dataset import supplies the grader.
