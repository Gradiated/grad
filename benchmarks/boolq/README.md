# BOOLQ

[Source and revision](https://huggingface.co/datasets/google/boolq/tree/35b264d03638db9f4ce671b711558bf7ff0f80d5) · default · validation

Score the generated answer letter against the correct option. This measures zero-shot generation accuracy. It can differ from likelihood-based or few-shot scores. Grad pins the import and validator in the server's benchmark registry. Keep this split out of training.

```sh
grad benchmarks pull grad/boolq
grad datasets import benchmark boolq
grad eval --models qwen/qwen3.5-2b --benchmark boolq --limit 8 --plan
```

Replace `--plan` with `--wait` to run. Remove the limit for the full split.
